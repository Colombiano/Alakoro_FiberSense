"""
Alakoro FiberSense — Testes C++20 da CL-09 (morfologia de fraturamento).

Cobre o cálculo de dε/dt (`compute_strain_rate_d`), os seis detectores de
padrões em strain geomecânico (`detect_fracture_patterns_d`), a integração
aditiva com `CanonicalInferenceEngine` / `infer_events_d`, a retrocompatibilidade
de chamadas sem `strain` e a rejeição de entradas inválidas, ruído, canais
mortos, NaN/Inf e bandas incompatíveis com o gauge length.
"""

import math

import numpy as np
import pytest

try:
    from alakoro_core import (
        CanonicalInferenceEngine,
        FractureMorphologyConfig,
        InferenceMetadata,
        compute_strain_rate_d,
        detect_fracture_patterns_d,
        infer_events_d,
    )
    _CPP_DISPONIVEL = True
except ImportError:  # pragma: no cover - extensão opcional
    _CPP_DISPONIVEL = False

pytestmark = pytest.mark.skipif(
    not _CPP_DISPONIVEL, reason="extensão C++ alakoro_core indisponível"
)

# Grade sintética enxuta e determinística: 14 s a 10 Hz, 80 canais de 1 m.
FS = 10.0
DT = 1.0 / FS
N_T = 140
N_Z = 80
DZ = 1.0
GAUGE = 5.0
Z = np.arange(N_Z, dtype=np.float64) * DZ
T = np.arange(N_T, dtype=np.float64) * DT

PADROES_VALIDOS = {
    "convergence_band",
    "heart_shape",
    "blue_wings",
    "antenna",
    "break_line",
    "post_shutin_reversal",
}

CHAVES_CONTRATO = {
    "pattern",
    "confidence",
    "depth_md",
    "time_s",
    "width_m",
    "height_m",
    "top_md",
    "bottom_md",
}


def _meta(shutin=np.nan, fs=FS, dz=DZ, gauge=GAUGE):
    """Monta InferenceMetadata com dt real derivado de fs."""
    m = InferenceMetadata()
    m.sampling_rate_hz = float(fs)
    m.depth_step_m = float(dz)
    m.gauge_length_m = float(gauge)
    m.shutin_time_s = float(shutin)
    return m


def _strain_a_partir_da_taxa(rate, seed=0, ruido=0.001):
    """Integra dε/dt no tempo e soma ruído gaussiano determinístico.

    Gerar `strain` por integração mantém strain e strain rate fisicamente
    consistentes: o núcleo recebe apenas o strain e recalcula dε/dt.
    """
    rng = np.random.default_rng(seed)
    return np.cumsum(rate, axis=0) * DT + rng.normal(0.0, ruido, rate.shape)


def _por_padrao(deteccoes, padrao):
    return [d for d in deteccoes if d["pattern"] == padrao]


def _cenario_heart(t_hit=8.0, z_hit=40.0, vel=4.0, amp=0.5, duracao=5.0):
    """Dois lóbulos gaussianos convergindo de profundidades opostas ao hit."""
    rate = np.zeros((N_T, N_Z), dtype=np.float64)
    t_ini = t_hit - duracao
    for it in range(int(round(t_ini * FS)), int(round(t_hit * FS)) + 1):
        t = T[it]
        z_sup = z_hit - vel * (t_hit - t)
        z_inf = z_hit + vel * (t_hit - t)
        rate[it] = amp * (
            np.exp(-0.5 * ((Z - z_sup) / 0.8) ** 2)
            + np.exp(-0.5 * ((Z - z_inf) / 0.8) ** 2)
        )
    return rate


def _cenario_blue_wings(t_hit=8.0, z_hit=40.0, vel=3.0, amp=0.4):
    """Hit central em tração seguido de flancos compressivos divergentes."""
    rate = np.zeros((N_T, N_Z), dtype=np.float64)
    rate += 2.0 * np.exp(-0.5 * ((T[:, None] - t_hit) / 0.4) ** 2) * np.exp(
        -0.5 * ((Z[None, :] - z_hit) / 1.5) ** 2
    )
    for it in range(int(round((t_hit + 0.3) * FS)), N_T - 5):
        t = T[it]
        z_esq = z_hit - vel * (t - t_hit)
        z_dir = z_hit + vel * (t - t_hit)
        rate[it] -= amp * (
            np.exp(-0.5 * ((Z - z_esq) / 0.9) ** 2)
            + np.exp(-0.5 * ((Z - z_dir) / 0.9) ** 2)
        )
    return rate


class TestComputeStrainRate:
    """Contrato de `compute_strain_rate_d(strain, dt_s, smoothing=0)`."""

    def test_rampa_linear_conhecida_interior_e_bordas(self):
        dt = 0.25
        t = np.arange(40, dtype=np.float64) * dt
        inclinacoes = np.array([2.0, -0.5, 0.0, 10.0, -3.25])
        offsets = np.array([100.0, -20.0, 7.5, 0.0, 3.0])
        strain = offsets[None, :] + t[:, None] * inclinacoes[None, :]

        for suav in (0, 1, 3):
            taxa = compute_strain_rate_d(strain, dt, suav)
            assert isinstance(taxa, np.ndarray)
            assert taxa.dtype == np.float64
            assert taxa.shape == strain.shape
            assert taxa.flags["C_CONTIGUOUS"]
            np.testing.assert_allclose(
                taxa, np.broadcast_to(inclinacoes, strain.shape), atol=1e-12
            )

    def test_degrau_preserva_variacao_total_e_simetria(self):
        dt = 0.5
        strain = np.zeros((30, 3), dtype=np.float64)
        strain[12:, :] = 4.0  # salto de 4 unidades em t = 6 s

        bruta = compute_strain_rate_d(strain, dt, smoothing=0)
        # Diferença central em um degrau entre 11 e 12 distribui o salto nos dois instantes.
        esperado_pico = 4.0 / (2.0 * dt)
        assert bruta[10, 0] == 0.0
        assert bruta[11, 0] == pytest.approx(esperado_pico)
        assert bruta[12, 0] == pytest.approx(esperado_pico)
        assert bruta[13, 0] == 0.0
        assert np.count_nonzero(bruta) == 2 * strain.shape[1]
        assert np.sum(bruta) * dt == pytest.approx(3.0 * 4.0)

        suave = compute_strain_rate_d(strain, dt, smoothing=2)
        assert np.isfinite(suave).all()
        # A suavização conserva a integral temporal do salto em cada canal.
        np.testing.assert_allclose(np.sum(suave, axis=0) * dt, 4.0, atol=1e-12)
        assert suave[11, 0] == pytest.approx(suave[12, 0])

    def test_float32_e_fatia_nao_contigua(self):
        base = np.zeros((40, 12), dtype=np.float32)
        t = np.arange(40, dtype=np.float32) * 0.1
        base[:, 0:6:2] = (3.0 * t)[:, None]  # colunas 0, 2, 4 com rampa; 6, 8, 10 nulas
        fatia = base[::2, ::2]  # view strided float32
        taxa = compute_strain_rate_d(fatia, 0.2)
        assert taxa.dtype == np.float64
        assert taxa.shape == fatia.shape
        # Tolerância compatível com a precisão de máquina do float32 de entrada.
        np.testing.assert_allclose(taxa[:, :3], 3.0, atol=1e-5)
        np.testing.assert_allclose(taxa[:, 3:], 0.0, atol=1e-12)

    def test_nan_inf_e_canais_mortos_sem_propagar_lixo(self):
        dt = 0.2
        t = np.arange(30, dtype=np.float64) * dt
        strain = np.zeros((30, 6), dtype=np.float64)
        strain[:, 0] = 5.0 * t + 1.0       # rampa válida
        strain[:, 1] = 2.0 * t             # rampa com falhas não finitas
        strain[7, 1] = np.nan
        strain[15, 1] = np.inf
        strain[22, 1] = -np.inf
        strain[:, 2] = 42.0                # canal morto constante
        strain[:, 3] = 0.0                 # canal morto zerado
        strain[:, 4] = np.nan              # canal totalmente inválido
        strain[:, 5] = -np.inf             # canal totalmente não finito

        for suav in (0, 2):
            taxa = compute_strain_rate_d(strain, dt, suav)
            assert np.isfinite(taxa).all(), "saída não pode conter NaN nem Inf"
            np.testing.assert_allclose(taxa[:, 0], 5.0, atol=1e-12)
            np.testing.assert_allclose(taxa[10:13, 1], 2.0, atol=1e-12)
            np.testing.assert_allclose(taxa[:, 2:], 0.0, atol=0.0)

    def test_suavizacao_maior_que_a_serie(self):
        t = np.arange(12, dtype=np.float64) * 0.5
        strain = (4.0 * t)[:, None] * np.ones((1, 3))
        taxa = compute_strain_rate_d(strain, 0.5, smoothing=10**6)
        np.testing.assert_allclose(taxa, 4.0, atol=1e-12)

    @pytest.mark.parametrize("dt_ruim", [0.0, -0.1, np.nan, np.inf, -np.inf])
    def test_dt_invalido_rejeitado(self, dt_ruim):
        with pytest.raises(ValueError, match="dt_s"):
            compute_strain_rate_d(np.zeros((10, 4)), dt_ruim)

    @pytest.mark.parametrize("smoothing_ruim", [-1, -10])
    def test_smoothing_negativo_rejeitado(self, smoothing_ruim):
        with pytest.raises(ValueError, match="smoothing"):
            compute_strain_rate_d(np.zeros((10, 4)), 0.1, smoothing_ruim)

    @pytest.mark.parametrize("smoothing_ruim", [1.5, "2", None])
    def test_smoothing_nao_inteiro_rejeitado(self, smoothing_ruim):
        with pytest.raises(TypeError):
            compute_strain_rate_d(np.zeros((10, 4)), 0.1, smoothing_ruim)

    @pytest.mark.parametrize("shape_ruim", [(20,), (2, 3, 4), (0, 5), (5, 0)])
    def test_shape_invalido_rejeitado(self, shape_ruim):
        with pytest.raises(ValueError):
            compute_strain_rate_d(np.zeros(shape_ruim), 0.1)


class TestMetadadosERetrocompatibilidade:
    """Defaults inertes e preservação exata das chamadas sem `strain`."""

    def test_defaults_de_inference_metadata(self):
        m = InferenceMetadata()
        assert m.gauge_length_m == pytest.approx(5.0)
        assert math.isnan(m.shutin_time_s)
        assert m.sampling_rate_hz == 0.0
        assert m.depth_step_m == pytest.approx(1.0)

    def test_defaults_de_inference_result_em_regra_existente(self):
        dts = np.zeros((10, 60), dtype=np.float64)
        dts[:, 25:35] += 8.0  # anomalia térmica localizada (Joule-Thomson)
        engine = CanonicalInferenceEngine()
        resultados = engine.infer(dts, None, _meta(fs=100.0))
        assert resultados, "cenário térmico deve produzir ao menos um resultado"
        for r in resultados:
            assert r.morphology == "none"
            assert math.isnan(r.morphology_time_s)
            assert math.isnan(r.convergence_width_m)
            assert math.isnan(r.affected_height_m)

    def test_chamadas_antigas_sem_strain_sao_identicas(self):
        dts = np.full((N_T, N_Z), 50.0)
        dts[:, 35:45] -= 4.0
        das = np.random.default_rng(4).normal(0.0, 0.05, (N_T, N_Z))
        meta = _meta(fs=FS)
        engine = CanonicalInferenceEngine()

        def _assinatura(resultados):
            def _norm(v):
                # NaN != NaN em Python: normaliza para comparar bit a bit o restante.
                return "NaN" if isinstance(v, float) and math.isnan(v) else v

            return [
                (
                    r.event_type,
                    _norm(r.confidence),
                    _norm(r.depth_md),
                    r.severity,
                    _norm(float(r.apparent_velocity_ms)),
                    r.flow_direction,
                    r.discrimination,
                    r.morphology,
                )
                for r in resultados
            ]

        antiga_posicional = engine.infer(dts, das, meta)
        sem_das = engine.infer(dts, None, meta)
        com_none = engine.infer(dts, das, meta, strain=None)
        com_vazio = engine.infer(dts, das, meta, strain=np.empty((0, 0)))
        helper_antigo = infer_events_d(dts, das, meta)
        helper_sem_strain = infer_events_d(dts, metadata=meta)

        assert _assinatura(antiga_posicional) == _assinatura(com_none)
        assert _assinatura(antiga_posicional) == _assinatura(com_vazio)
        assert _assinatura(antiga_posicional) == _assinatura(helper_antigo)
        assert _assinatura(sem_das) == _assinatura(helper_sem_strain)
        assert all(r.morphology == "none" for r in antiga_posicional)
        assert all(r.event_type != "frac_morphology" for r in antiga_posicional)

    def test_engine_emite_frac_morphology_quando_strain_presente(self):
        rate = _cenario_heart()
        rate[30:120, 38:43] += 0.15  # banda persistente de 5 m em torno do hit
        strain = _strain_a_partir_da_taxa(rate, seed=11)
        dts = np.zeros_like(strain)
        meta = _meta(fs=FS)
        engine = CanonicalInferenceEngine()

        resultados = engine.infer(dts, None, meta, strain=strain)
        morf = [r for r in resultados if r.event_type == "frac_morphology"]
        assert morf, "esperado ao menos um InferenceResult de frac_morphology"
        for r in morf:
            assert r.morphology in PADROES_VALIDOS
            assert 0.0 < r.confidence <= 1.0
            assert math.isfinite(r.morphology_time_s)
            assert math.isfinite(r.convergence_width_m)
            assert math.isfinite(r.affected_height_m)
            assert r.convergence_width_m >= 0.0
            assert r.affected_height_m >= 0.0
            assert r.recommendation

        padroes = {r.morphology for r in morf}
        assert "heart_shape" in padroes
        assert "convergence_band" in padroes

        helper = infer_events_d(dts, None, meta, strain)
        padroes_helper = {r.morphology for r in helper if r.event_type == "frac_morphology"}
        assert padroes_helper == padroes

    def test_engine_rejeita_strain_com_shape_incompativel(self):
        dts = np.zeros((20, 30), dtype=np.float64)
        meta = _meta(fs=FS)
        engine = CanonicalInferenceEngine()
        with pytest.raises(ValueError, match="shape"):
            engine.infer(dts, None, meta, strain=np.zeros((20, 29)))
        with pytest.raises(ValueError):
            infer_events_d(dts, None, meta, strain=np.zeros((20,)))


class TestDetectoresSinteticos:
    """Cenários sintéticos pequenos com verdade-base conhecida para cada padrão."""

    def _validar_contrato(self, deteccoes):
        for d in deteccoes:
            assert CHAVES_CONTRATO <= set(d.keys())
            assert d["pattern"] in PADROES_VALIDOS
            assert 0.0 < d["confidence"] <= 1.0
            assert d["top_md"] <= d["bottom_md"]
            assert d["height_m"] == pytest.approx(d["bottom_md"] - d["top_md"])
            for chave in CHAVES_CONTRATO - {"pattern"}:
                assert math.isfinite(d[chave])

    def test_convergence_band_largura_compativel_com_gauge(self):
        rate = np.zeros((N_T, N_Z), dtype=np.float64)
        rate[20:120, 38:43] = 0.2  # 5 canais × 1 m = 5 m ≈ gauge_length_m
        strain = _strain_a_partir_da_taxa(rate, seed=1)
        dets = detect_fracture_patterns_d(strain, _meta())
        self._validar_contrato(dets)

        bandas = _por_padrao(dets, "convergence_band")
        assert len(bandas) == 1
        b = bandas[0]
        assert b["depth_md"] == pytest.approx(40.0, abs=0.6)
        assert b["width_m"] == pytest.approx(5.0, abs=1.0)
        assert b["top_md"] == pytest.approx(38.0, abs=1.0)
        assert b["bottom_md"] == pytest.approx(42.0, abs=1.0)
        assert b["confidence"] > 0.7

    def test_heart_shape_convergencia_de_dois_lobulos(self):
        # Lóbulos partem de ~16 m e ~64 m em t=4 s e se encontram em z=40 m, t=10 s.
        rate = _cenario_heart(t_hit=10.0, z_hit=40.0, vel=4.0, duracao=6.0)
        strain = _strain_a_partir_da_taxa(rate, seed=2)
        dets = detect_fracture_patterns_d(strain, _meta())
        self._validar_contrato(dets)

        hearts = _por_padrao(dets, "heart_shape")
        assert len(hearts) == 1
        h = hearts[0]
        assert h["depth_md"] == pytest.approx(40.0, abs=1.5)
        assert h["time_s"] == pytest.approx(10.0, abs=0.4)
        assert h["top_md"] < 22.0
        assert h["bottom_md"] > 58.0
        assert h["width_m"] > 30.0
        # Os dois lóbulos convergentes formam um heart, não uma antena isolada.
        assert not _por_padrao(dets, "antenna")

    def test_blue_wings_flancos_compressivos_pos_hit(self):
        strain = _strain_a_partir_da_taxa(_cenario_blue_wings(), seed=3)
        dets = detect_fracture_patterns_d(strain, _meta())
        self._validar_contrato(dets)

        asas = _por_padrao(dets, "blue_wings")
        assert len(asas) == 1
        w = asas[0]
        assert w["depth_md"] == pytest.approx(40.0, abs=1.5)
        assert w["time_s"] == pytest.approx(8.0, abs=0.4)
        assert w["height_m"] > 20.0
        assert w["top_md"] < 32.0
        assert w["bottom_md"] > 48.0

    def test_cenario_combinado_antena_heart_e_blue_wings(self):
        """Sequência completa pré-hit → hit → pós-hit num mesmo campo.

        Antena, heart shape e blue wings compartilham a mesma anatomia temporal
        de um fraturamento: testá-los em conjunto verifica que o núcleo separa
        o ridge oblíquo prévio (antena), o par convergente no hit (heart) e os
        flancos divergentes posteriores (blue wings) sem confundir os papéis.
        """
        rate = np.zeros((N_T, N_Z), dtype=np.float64)
        # Antena: ridge oblíquo único entre t=0,3 s (z=10 m) e t=2,0 s (z=15 m).
        for it in range(3, 21):
            z_ant = 10.0 + 3.0 * (T[it] - 0.3)
            rate[it] += 0.4 * np.exp(-0.5 * ((Z - z_ant) / 0.8) ** 2)

        rate += _cenario_heart(t_hit=8.0, z_hit=40.0, vel=4.0, duracao=5.0)
        rate += _cenario_blue_wings(t_hit=8.0, z_hit=40.0, vel=3.0)
        strain = _strain_a_partir_da_taxa(rate, seed=42)
        dets = detect_fracture_patterns_d(strain, _meta())
        self._validar_contrato(dets)

        antenas = _por_padrao(dets, "antenna")
        hearts = _por_padrao(dets, "heart_shape")
        asas = _por_padrao(dets, "blue_wings")
        assert len(antenas) == 1
        assert len(hearts) == 1
        assert len(asas) == 1

        ant, hrt, win = antenas[0], hearts[0], asas[0]
        assert ant["depth_md"] == pytest.approx(12.5, abs=2.0)
        assert ant["top_md"] < 12.0 and ant["bottom_md"] > 13.0
        assert ant["time_s"] < hrt["time_s"]
        assert hrt["depth_md"] == pytest.approx(40.0, abs=1.5)
        assert hrt["time_s"] == pytest.approx(8.0, abs=0.4)
        assert win["depth_md"] == pytest.approx(40.0, abs=1.5)
        assert win["time_s"] == pytest.approx(8.0, abs=0.4)
        assert win["time_s"] == pytest.approx(hrt["time_s"], abs=0.4)

    def test_break_line_inversao_local_durante_injecao(self):
        rate = np.zeros((N_T, N_Z), dtype=np.float64)
        rate[30:90, 36:45] = 0.10
        rate[30:90, 39:42] = -0.10  # inversão local de 3 m dentro da banda ativa
        strain = _strain_a_partir_da_taxa(rate, seed=5)
        dets = detect_fracture_patterns_d(strain, _meta(shutin=9.0))
        self._validar_contrato(dets)

        rupturas = _por_padrao(dets, "break_line")
        assert len(rupturas) == 1, "não deve duplicar detecção entre domínio ε e dε/dt"
        br = rupturas[0]
        assert br["depth_md"] == pytest.approx(40.0, abs=0.5)
        assert br["top_md"] == pytest.approx(39.0, abs=0.5)
        assert br["bottom_md"] == pytest.approx(41.0, abs=0.5)
        assert br["width_m"] == pytest.approx(3.0, abs=0.5)

    def test_post_shutin_reversal_preservando_strain_acumulado(self):
        rate = np.zeros((N_T, N_Z), dtype=np.float64)
        rate[20:80, 36:45] = 0.10   # injeção até t=8 s: ε sobe até +0,6
        rate[80:, 36:45] = -0.05    # pós-shut-in: dε/dt inverte, ε permanece > 0 (+0,3)
        strain = _strain_a_partir_da_taxa(rate, seed=6)
        assert np.all(strain[:, 36:45].mean(axis=1)[80:] > 0.0)

        dets = detect_fracture_patterns_d(strain, _meta(shutin=8.0))
        self._validar_contrato(dets)
        revs = _por_padrao(dets, "post_shutin_reversal")
        assert len(revs) == 1
        rv = revs[0]
        assert rv["time_s"] == pytest.approx(8.0)
        assert rv["depth_md"] == pytest.approx(40.0, abs=1.0)
        assert rv["top_md"] >= 35.0
        assert rv["bottom_md"] <= 45.0

    def test_consistencia_entre_taxas_de_amostragem(self):
        """O mesmo experimento físico em 1 Hz, 10 Hz e 100 Hz deve localizar
        a banda de 5 m e a reversão em t = 8 s usando o dt real de sampling_rate_hz."""
        for fs in (1.0, 10.0, 100.0):
            dt = 1.0 / fs
            nt = int(round(14.0 * fs))
            rate = np.zeros((nt, N_Z), dtype=np.float64)
            rate[int(round(2.0 * fs)):int(round(8.0 * fs)), 38:43] = 0.2
            rate[int(round(8.0 * fs)):, 38:43] = -0.1
            rng = np.random.default_rng(7)
            strain = np.cumsum(rate, axis=0) * dt + rng.normal(0.0, 0.0005, rate.shape)

            dets = detect_fracture_patterns_d(strain, _meta(shutin=8.0, fs=fs))
            self._validar_contrato(dets)
            bandas = _por_padrao(dets, "convergence_band")
            revs = _por_padrao(dets, "post_shutin_reversal")
            assert len(bandas) == 1, f"fs={fs}: {dets}"
            assert len(revs) == 1, f"fs={fs}: {dets}"
            assert bandas[0]["depth_md"] == pytest.approx(40.0, abs=0.6)
            assert bandas[0]["width_m"] == pytest.approx(5.0, abs=1.0)
            assert revs[0]["time_s"] == pytest.approx(8.0, abs=dt)
            assert revs[0]["depth_md"] == pytest.approx(40.0, abs=1.0)

    def test_config_customizado_altera_sensibilidade(self):
        rate = np.zeros((N_T, N_Z), dtype=np.float64)
        rate[20:120, 38:43] = 0.2
        strain = _strain_a_partir_da_taxa(rate, seed=1)

        cfg = FractureMorphologyConfig()
        cfg.band_max_gauge_ratio = 0.5  # exige banda ≤ 2,5 m (rejeita os 5 m)
        dets = detect_fracture_patterns_d(strain, _meta(), cfg)
        assert not _por_padrao(dets, "convergence_band")

    def test_determinismo_da_saida(self):
        strain = _strain_a_partir_da_taxa(_cenario_heart(), seed=2)
        a = detect_fracture_patterns_d(strain, _meta())
        b = detect_fracture_patterns_d(strain, _meta())
        assert a == b


class TestValidacaoENegativos:
    """Rejeição de parâmetros inválidos, ruído, canais mortos e padrões espúrios."""

    def test_validacao_de_parametros_da_deteccao(self):
        strain = np.zeros((40, 20), dtype=np.float64)
        with pytest.raises(ValueError):
            detect_fracture_patterns_d(strain[:, 0], _meta())
        with pytest.raises(ValueError):
            detect_fracture_patterns_d(np.zeros((0, 20)), _meta())
        with pytest.raises(ValueError, match="sampling_rate_hz"):
            detect_fracture_patterns_d(strain, _meta(fs=0.0))
        with pytest.raises(ValueError, match="sampling_rate_hz"):
            detect_fracture_patterns_d(strain, _meta(fs=np.nan))
        with pytest.raises(ValueError, match="depth_step_m"):
            detect_fracture_patterns_d(strain, _meta(dz=0.0))
        with pytest.raises(ValueError, match="gauge_length_m"):
            detect_fracture_patterns_d(strain, _meta(gauge=-1.0))
        with pytest.raises(ValueError, match="shutin_time_s"):
            detect_fracture_patterns_d(strain, _meta(shutin=-2.0))
        with pytest.raises(ValueError, match="shutin_time_s"):
            detect_fracture_patterns_d(strain, _meta(shutin=np.inf))

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_ruido_puro_nao_gera_eventos(self, seed):
        rng = np.random.default_rng(seed)
        ruido = rng.normal(0.0, 0.02, (N_T, N_Z))
        assert detect_fracture_patterns_d(ruido, _meta(shutin=8.0)) == []

    def test_ruido_com_nan_inf_e_canais_mortos_nao_gera_eventos(self):
        rng = np.random.default_rng(12)
        campo = rng.normal(0.0, 0.01, (N_T, N_Z))
        campo[:, 5] = np.nan
        campo[:, 6] = np.inf
        campo[:, 7] = -np.inf
        campo[:, 8] = 3.3
        campo[:, 9] = 0.0
        campo[10:15, 20] = np.nan
        assert detect_fracture_patterns_d(campo, _meta(shutin=8.0)) == []

    def test_campos_constantes_ou_zerados_nao_geram_eventos(self):
        assert detect_fracture_patterns_d(np.zeros((N_T, N_Z)), _meta(shutin=8.0)) == []
        assert detect_fracture_patterns_d(np.full((N_T, N_Z), 17.5), _meta(shutin=8.0)) == []

    @pytest.mark.parametrize("largura_m", [1, 25, 30, 45])
    def test_banda_com_largura_incompativel_com_gauge_rejeitada(self, largura_m):
        rate = np.zeros((N_T, N_Z), dtype=np.float64)
        c0 = 40 - largura_m // 2
        rate[20:120, c0:c0 + largura_m] = 0.25
        strain = _strain_a_partir_da_taxa(rate, seed=8)
        dets = detect_fracture_patterns_d(strain, _meta())
        assert not _por_padrao(dets, "convergence_band")

    @pytest.mark.parametrize("largura_m", [2, 3, 8, 12])
    def test_banda_dentro_da_faixa_do_gauge_aceita(self, largura_m):
        # Para gauge = 5 m, a faixa aceita padrão é [1,75 m, 15,0 m].
        rate = np.zeros((N_T, N_Z), dtype=np.float64)
        c0 = 40 - largura_m // 2
        rate[20:120, c0:c0 + largura_m] = 0.25
        strain = _strain_a_partir_da_taxa(rate, seed=8)
        dets = detect_fracture_patterns_d(strain, _meta())
        bandas = _por_padrao(dets, "convergence_band")
        assert len(bandas) == 1
        assert bandas[0]["width_m"] == pytest.approx(float(largura_m))

    def test_banda_uniforme_sem_inversao_rejeita_break_line(self):
        rate = np.zeros((N_T, N_Z), dtype=np.float64)
        rate[30:90, 36:45] = 0.10
        strain = _strain_a_partir_da_taxa(rate, seed=5)
        dets = detect_fracture_patterns_d(strain, _meta(shutin=9.0))
        assert not _por_padrao(dets, "break_line")

    def test_reversao_rejeitada_sem_shutin_ou_sem_mudanca_de_sinal(self):
        rate = np.zeros((N_T, N_Z), dtype=np.float64)
        rate[20:80, 36:45] = 0.10
        rate[80:, 36:45] = -0.05
        strain = _strain_a_partir_da_taxa(rate, seed=6)

        # Sem shutin_time_s (NaN padrão) não há referência para pós-shut-in.
        sem_shutin = detect_fracture_patterns_d(strain, _meta(shutin=np.nan))
        assert not _por_padrao(sem_shutin, "post_shutin_reversal")

        # Com shut-in informado, mas taxa mantém o mesmo sinal: não há reversão.
        rate_mono = np.zeros((N_T, N_Z), dtype=np.float64)
        rate_mono[20:, 36:45] = 0.10
        strain_mono = _strain_a_partir_da_taxa(rate_mono, seed=6)
        mono = detect_fracture_patterns_d(strain_mono, _meta(shutin=8.0))
        assert not _por_padrao(mono, "post_shutin_reversal")

    def test_ridges_paralelos_nao_formam_heart_nem_blue_wings(self):
        rate = np.zeros((N_T, N_Z), dtype=np.float64)
        for it in range(30, 100):
            z_centro = 20.0 + 3.0 * (T[it] - 3.0)
            rate[it] = 0.5 * (
                np.exp(-0.5 * ((Z - z_centro) / 0.8) ** 2)
                + np.exp(-0.5 * ((Z - (z_centro + 20.0)) / 0.8) ** 2)
            )
        strain = _strain_a_partir_da_taxa(rate, seed=9)
        dets = detect_fracture_patterns_d(strain, _meta())
        assert not _por_padrao(dets, "heart_shape")
        assert not _por_padrao(dets, "blue_wings")
