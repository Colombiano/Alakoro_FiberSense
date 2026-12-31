"""
Alakoro FiberSense — Testes da camada Python de processamento da CL-09.

Cobre `compute_strain_rate`, `LFDASProcessor.compute_strain_rate`,
`FractureSignatureDetector`, `fracture_signature_detection`, calibração via
`aplica_calibracao`, validações de entrada, determinismo, exportações do pacote
e independência de dependências opcionais (Lua e Qt).
"""

from __future__ import annotations

import importlib
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import alakoro.processing as proc_pkg
from alakoro.processing import (
    FractureSignatureDetector,
    LFDASProcessor,
    compute_strain_rate,
    fracture_signature_detection,
)
from alakoro.processing.calibration import aplica_calibracao

# importlib evita o sombreamento do submódulo pelo atributo de função homônima
# exportado em alakoro.processing.__init__.
fsd = importlib.import_module("alakoro.processing.fracture_signature_detection")

# Grade sintética determinística: 14 s a 10 Hz, 80 canais de 1 m.
FS = 10.0
DT = 1.0 / FS
N_T = 140
N_Z = 80
DZ = 1.0
GAUGE = 5.0
Z = np.arange(N_Z, dtype=np.float64) * DZ
T = np.arange(N_T, dtype=np.float64) * DT

CHAVES_DETECCAO = {
    "pattern",
    "confidence",
    "depth_md",
    "time_s",
    "width_m",
    "height_m",
    "top_md",
    "bottom_md",
    "snr",
    "label_pt",
}

CAMPOS_FLUTUANTES = (
    "confidence",
    "depth_md",
    "time_s",
    "width_m",
    "height_m",
    "top_md",
    "bottom_md",
    "snr",
)


def _integrar_taxa(rate: np.ndarray, seed: int = 1, ruido: float = 0.001) -> np.ndarray:
    """Integra dε/dt no tempo com ruído gaussiano determinístico."""
    rng = np.random.default_rng(seed)
    return np.cumsum(rate, axis=0) * DT + rng.normal(0.0, ruido, rate.shape)


def _cenario_banda(largura: int = 5, amp: float = 0.2, seed: int = 1) -> np.ndarray:
    """Banda retilínea persistente centrada em z = 40 m a partir de t = 2 s."""
    rate = np.zeros((N_T, N_Z), dtype=np.float64)
    c0 = 40 - largura // 2
    rate[20:120, c0 : c0 + largura] = amp  # noqa: E203
    return _integrar_taxa(rate, seed=seed)


def _cenario_reversao(seed: int = 6, amp_pre: float = 0.10, amp_pos: float = -0.05) -> np.ndarray:
    """Injeção até t = 8 s seguida de relaxamento com strain acumulado > 0."""
    rate = np.zeros((N_T, N_Z), dtype=np.float64)
    rate[20:80, 36:45] = amp_pre
    rate[80:, 36:45] = amp_pos
    return _integrar_taxa(rate, seed=seed)


def _lfdas_rapido(**kwargs) -> LFDASProcessor:
    kwargs.setdefault("sampling_rate_hz", 10.0)
    kwargs.setdefault("refresh_rate_target_s", 0.1)
    kwargs.setdefault("spatial_smooth_sigma", 0.0)
    return LFDASProcessor(**kwargs)


class TestComputeStrainRatePython:
    """Rampa conhecida, bordas, delegação ao C++ e validações."""

    def test_rampa_linear_interior_e_bordas(self):
        dt = 0.25
        t = np.arange(40, dtype=np.float64) * dt
        inclinacoes = np.array([2.5, -1.0, 0.0, 7.25])
        offsets = np.array([10.0, 0.0, -3.0, 100.0])
        strain = offsets[None, :] + t[:, None] * inclinacoes[None, :]

        for suav in (0, 1, 3):
            taxa = compute_strain_rate(strain, dt, smoothing=suav)
            assert isinstance(taxa, np.ndarray)
            assert taxa.dtype == np.float64
            assert taxa.shape == strain.shape
            # Inclui explicitamente as bordas t=0 e t=n_times-1 (diferenças unilaterais).
            np.testing.assert_allclose(taxa[0], inclinacoes, atol=1e-12)
            np.testing.assert_allclose(taxa[-1], inclinacoes, atol=1e-12)
            np.testing.assert_allclose(taxa, np.broadcast_to(inclinacoes, strain.shape), atol=1e-12)

    def test_serie_de_duas_amostras_usa_diferenca_unilateral(self):
        strain = np.array([[1.0, 5.0], [3.5, 5.0]], dtype=np.float64)
        taxa = compute_strain_rate(strain, dt_s=0.5)
        np.testing.assert_allclose(taxa, [[5.0, 0.0], [5.0, 0.0]], atol=1e-12)

    def test_degrau_e_suavizacao_preservam_integral(self):
        dt = 0.5
        strain = np.zeros((30, 2), dtype=np.float64)
        strain[12:, :] = 4.0
        bruta = compute_strain_rate(strain, dt)
        assert bruta[10, 0] == 0.0
        assert bruta[11, 0] == pytest.approx(4.0)
        assert bruta[12, 0] == pytest.approx(4.0)
        assert bruta[13, 0] == 0.0

        suave = compute_strain_rate(strain, dt, smoothing=2)
        np.testing.assert_allclose(np.sum(suave, axis=0) * dt, 4.0, atol=1e-12)
        assert np.isfinite(suave).all()

    def test_suavizacao_maior_que_serie(self):
        t = np.arange(10, dtype=np.float64) * 0.2
        strain = (3.0 * t)[:, None] * np.ones((1, 3))
        taxa = compute_strain_rate(strain, 0.2, smoothing=10**6)
        np.testing.assert_allclose(taxa, 3.0, atol=1e-12)

    def test_nan_inf_e_canais_mortos(self):
        t = np.arange(25, dtype=np.float64) * 0.2
        strain = np.zeros((25, 4), dtype=np.float64)
        strain[:, 0] = 4.0 * t
        strain[6, 1] = np.nan
        strain[12, 1] = np.inf
        strain[:, 2] = 8.0
        strain[:, 3] = np.nan
        taxa = compute_strain_rate(strain, 0.2, smoothing=1)
        assert np.isfinite(taxa).all()
        np.testing.assert_allclose(taxa[:, 0], 4.0, atol=1e-12)
        np.testing.assert_allclose(taxa[:, 2:], 0.0)

    def test_resultado_identico_ao_nucleo_cpp(self):
        from alakoro_core import compute_strain_rate_d

        rng = np.random.default_rng(0)
        strain = np.cumsum(rng.normal(0.0, 0.1, (50, 12)), axis=0)
        esperado = compute_strain_rate_d(strain, 0.1, 2)
        obtido = compute_strain_rate(strain, 0.1, smoothing=2)
        np.testing.assert_array_equal(obtido, esperado)

    @pytest.mark.parametrize("shape_ruim", [(10,), (2, 3, 4), (0, 4), (4, 0)])
    def test_shape_invalido_rejeitado(self, shape_ruim):
        with pytest.raises(ValueError, match="strain"):
            compute_strain_rate(np.zeros(shape_ruim), 0.1)

    @pytest.mark.parametrize("dt_ruim", [0.0, -0.5, np.nan, np.inf, -np.inf, True, "0.1"])
    def test_dt_invalido_rejeitado(self, dt_ruim):
        with pytest.raises(ValueError, match="dt_s"):
            compute_strain_rate(np.zeros((10, 4)), dt_ruim)

    @pytest.mark.parametrize("smoothing_ruim", [-1, -5])
    def test_smoothing_negativo_rejeitado(self, smoothing_ruim):
        with pytest.raises(ValueError, match="smoothing"):
            compute_strain_rate(np.zeros((10, 4)), 0.1, smoothing_ruim)

    @pytest.mark.parametrize("smoothing_ruim", [1.5, 2.0, "1", None, True])
    def test_smoothing_nao_inteiro_rejeitado(self, smoothing_ruim):
        with pytest.raises(TypeError, match="smoothing"):
            compute_strain_rate(np.zeros((10, 4)), 0.1, smoothing_ruim)

    def test_erro_claro_quando_nucleo_cpp_indisponivel(self, monkeypatch):
        monkeypatch.setattr(fsd, "_cpp_detect_fracture_patterns_d", None)
        with pytest.raises(ImportError, match="CL-09"):
            compute_strain_rate(np.zeros((10, 4)), 0.1)


class TestLFDASProcessorStrainRate:
    """Delegação do método de instância e preservação das rotas térmicas."""

    def test_delegacao_identica_a_funcao_e_ao_cpp(self):
        from alakoro_core import compute_strain_rate_d

        rng = np.random.default_rng(3)
        strain = np.cumsum(rng.normal(0.0, 0.05, (60, 10)), axis=0)
        proc = _lfdas_rapido()
        for suav in (0, 2):
            obtido = proc.compute_strain_rate(strain, 0.1, smoothing=suav)
            np.testing.assert_array_equal(obtido, compute_strain_rate(strain, 0.1, suav))
            np.testing.assert_array_equal(obtido, compute_strain_rate_d(strain, 0.1, suav))

    def test_nao_aplica_conversao_termica(self):
        proc = _lfdas_rapido(thermal_coefficient_c_per_rad=0.0042)
        t = np.arange(20, dtype=np.float64) * 0.5
        strain = (2.5 * t)[:, None] * np.ones((1, 4))
        taxa = proc.compute_strain_rate(strain, dt_s=0.5)
        # A inclinação física é 2.5 µε/s — não 2.5 × 0.0042.
        np.testing.assert_allclose(taxa, 2.5, atol=1e-12)

    @pytest.mark.parametrize(
        "strain_ruim,dt_ruim",
        [
            (np.zeros(10), 0.1),
            (np.zeros((2, 3, 4)), 0.1),
            (np.zeros((0, 4)), 0.1),
            (np.zeros((10, 4)), 0.0),
            (np.zeros((10, 4)), -1.0),
            (np.zeros((10, 4)), np.nan),
            (np.zeros((10, 4)), np.inf),
        ],
    )
    def test_validacao_de_array_e_dt(self, strain_ruim, dt_ruim):
        proc = _lfdas_rapido()
        with pytest.raises(ValueError):
            proc.compute_strain_rate(strain_ruim, dt_ruim)

    def test_metodos_existentes_permanecem_intactos(self):
        proc = _lfdas_rapido()
        dados = np.ones((60, 6))
        assert proc.process(dados, trace_interval_s=0.1)["temperature"].shape[1] == 6
        lf = proc.process_lf(dados, trace_interval_s=0.1)
        assert lf["n_channels"] == 6
        assert lf["metadata"]["route"] == "lf"
        assert proc.process_hf(dados)["n_channels"] == 6


class TestFractureSignatureDetector:
    """Atributos calibráveis, config C++ por chamada, relatório e validações."""

    def test_atributos_de_classe_padrao(self):
        esperados = {
            "min_confidence": 0.35,
            "min_snr": 4.5,
            "convergence_width_min_ratio": 0.35,
            "convergence_width_max_ratio": 3.0,
            "antenna_max_rms_residual_m": 2.0,
            "shutin_reversal_min_snr": 3.5,
            "smoothing": 1,
        }
        for nome, valor in esperados.items():
            # hasattr(na classe) é o requisito de _aplica_thresholds em calibration.py.
            assert hasattr(FractureSignatureDetector, nome)
            assert getattr(FractureSignatureDetector, nome) == pytest.approx(valor)

    def test_construtor_config_extra_e_prioridade_dos_atributos(self):
        from alakoro_core import FractureMorphologyConfig

        det = FractureSignatureDetector(config={"heart_min_corr": 0.88, "min_snr": 99.0})
        cfg = det._montar_config(5.0, None)
        assert cfg.heart_min_corr == pytest.approx(0.88)
        # Atributo de classe (4.5) prevalece sobre o config do construtor (99.0).
        assert cfg.min_snr == pytest.approx(4.5)

        det.min_snr = 7.5
        assert det._montar_config(5.0, None).min_snr == pytest.approx(7.5)

        base_cpp = FractureMorphologyConfig()
        base_cpp.wings_min_corr = 0.81
        det_cpp = FractureSignatureDetector(config=base_cpp)
        assert det_cpp._montar_config(5.0, None).wings_min_corr == pytest.approx(0.81)
        # O objeto C++ passado ao construtor não é mutado por detect().
        det_cpp.detect(np.zeros((30, 20)), dt_s=DT, dx_m=DZ)
        assert base_cpp.gauge_length_m == pytest.approx(5.0)

        # Nenhuma chamada altera os defaults de novas instâncias C++ (sem estado global).
        assert FractureMorphologyConfig().min_snr == pytest.approx(4.5)
        assert FractureMorphologyConfig().band_min_gauge_ratio == pytest.approx(0.35)

    def test_construtor_rejeita_config_invalido(self):
        with pytest.raises(ValueError, match="desconhecido"):
            FractureSignatureDetector(config={"limiar_inexistente": 1.0})
        with pytest.raises(TypeError):
            FractureSignatureDetector(config=[1, 2, 3])

    def test_detect_banda_e_contrato_do_relatorio(self):
        strain = _cenario_banda(largura=5, amp=0.2, seed=1)
        det = FractureSignatureDetector()
        rel = det.detect(strain, dt_s=DT, dx_m=DZ, gauge_length_m=GAUGE)

        assert {"patterns", "by_pattern", "strain_rate", "metadata"} <= set(rel.keys())
        assert rel["strain_rate"].shape == strain.shape
        assert rel["strain_rate"].dtype == np.float64
        assert set(rel["by_pattern"].keys()) == set(fsd.PADROES_FRATURAMENTO)
        assert all(isinstance(v, list) for v in rel["by_pattern"].values())

        bandas = rel["by_pattern"]["convergence_band"]
        assert len(bandas) == 1
        b = bandas[0]
        assert b is rel["patterns"][0]
        assert CHAVES_DETECCAO <= set(b.keys())
        assert type(b["pattern"]) is str
        assert type(b["label_pt"]) is str
        for campo in CAMPOS_FLUTUANTES:
            assert type(b[campo]) is float, f"{campo} deveria ser float nativo"
        assert 0.0 < b["confidence"] <= 1.0
        assert b["depth_md"] == pytest.approx(40.0, abs=0.6)
        assert b["width_m"] == pytest.approx(5.0, abs=1.0)

        meta = rel["metadata"]
        assert meta["dt_s"] == pytest.approx(DT)
        assert meta["dx_m"] == pytest.approx(DZ)
        assert meta["gauge_length_m"] == pytest.approx(GAUGE)
        assert meta["shutin_time_s"] is None
        assert meta["smoothing"] == 1
        assert type(meta["smoothing"]) is int

    def test_detect_shutin_none_versus_informado(self):
        strain = _cenario_reversao()
        det = FractureSignatureDetector()
        sem = det.detect(strain, dt_s=DT, dx_m=DZ, shutin_time_s=None)
        assert sem["by_pattern"]["post_shutin_reversal"] == []
        assert sem["metadata"]["shutin_time_s"] is None

        com = det.detect(strain, dt_s=DT, dx_m=DZ, shutin_time_s=8.0)
        assert len(com["by_pattern"]["post_shutin_reversal"]) == 1
        assert com["metadata"]["shutin_time_s"] == pytest.approx(8.0)
        assert com["by_pattern"]["post_shutin_reversal"][0]["time_s"] == pytest.approx(8.0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"dt_s": 0.0, "dx_m": 1.0},
            {"dt_s": -0.1, "dx_m": 1.0},
            {"dt_s": np.nan, "dx_m": 1.0},
            {"dt_s": DT, "dx_m": 0.0},
            {"dt_s": DT, "dx_m": -1.0},
            {"dt_s": DT, "dx_m": np.inf},
            {"dt_s": DT, "dx_m": 1.0, "gauge_length_m": 0.0},
            {"dt_s": DT, "dx_m": 1.0, "gauge_length_m": np.nan},
            {"dt_s": DT, "dx_m": 1.0, "shutin_time_s": -1.0},
            {"dt_s": DT, "dx_m": 1.0, "shutin_time_s": np.nan},
            {"dt_s": DT, "dx_m": 1.0, "shutin_time_s": np.inf},
            {"dt_s": DT, "dx_m": 1.0, "shutin_time_s": True},
        ],
    )
    def test_detect_valida_parametros_fisicos(self, kwargs):
        det = FractureSignatureDetector()
        with pytest.raises(ValueError):
            det.detect(np.zeros((30, 20)), **kwargs)

    @pytest.mark.parametrize("shape_ruim", [(20,), (2, 3, 4), (0, 10), (10, 0)])
    def test_detect_valida_strain_2d_nao_vazio(self, shape_ruim):
        det = FractureSignatureDetector()
        with pytest.raises(ValueError):
            det.detect(np.zeros(shape_ruim), dt_s=DT, dx_m=DZ)

    @pytest.mark.parametrize(
        "attr,valor",
        [
            ("min_confidence", 0.0),
            ("min_confidence", 1.2),
            ("min_snr", -1.0),
            ("convergence_width_min_ratio", 0.0),
            ("antenna_max_rms_residual_m", 0.0),
            ("shutin_reversal_min_snr", np.nan),
            ("smoothing", -1),
            ("smoothing", 1.5),
            ("smoothing", True),
        ],
    )
    def test_detect_rejeita_limiares_calibrados_invalidos(self, attr, valor):
        det = FractureSignatureDetector()
        setattr(det, attr, valor)
        with pytest.raises((ValueError, TypeError)):
            det.detect(np.zeros((30, 20)), dt_s=DT, dx_m=DZ)

    def test_faixa_de_largura_invertida_rejeitada(self):
        det = FractureSignatureDetector()
        det.convergence_width_min_ratio = 3.0
        det.convergence_width_max_ratio = 1.0
        with pytest.raises(ValueError, match="convergence_width"):
            det.detect(np.zeros((30, 20)), dt_s=DT, dx_m=DZ)


class TestCalibracaoDoDetector:
    """`aplica_calibracao` altera atributos de classe e afeta config e resultado."""

    def test_calibracao_inline_lua_afeta_config_e_deteccao(self):
        pytest.importorskip("lupa")
        from alakoro.processing.calibration import carrega_calibracao_lua

        # SNR da banda neste cenário é ~17,8: passa em 4.5 e falha em 30.0.
        strain = _cenario_banda(largura=5, amp=0.06, seed=1)
        det = FractureSignatureDetector()
        antes = det.detect(strain, dt_s=DT, dx_m=DZ)
        assert len(antes["by_pattern"]["convergence_band"]) == 1

        cal = carrega_calibracao_lua(
            lua=("return { thresholds = { " "min_snr = 30.0, smoothing = 2, convergence_width_max_ratio = 2.0 } }")
        )
        aplicados = aplica_calibracao(det, cal)
        assert aplicados == {
            "min_snr": pytest.approx(30.0),
            "smoothing": 2,
            "convergence_width_max_ratio": pytest.approx(2.0),
        }
        depois = det.detect(strain, dt_s=DT, dx_m=DZ)
        assert depois["by_pattern"]["convergence_band"] == []
        assert depois["thresholds"]["min_snr"] == pytest.approx(30.0)
        assert depois["thresholds"]["convergence_width_max_ratio"] == pytest.approx(2.0)
        assert depois["metadata"]["smoothing"] == 2

    def test_calibracao_nao_vaza_entre_instancias_nem_para_classe(self):
        det1 = FractureSignatureDetector()
        det2 = FractureSignatureDetector()
        aplica_calibracao(det1, {"thresholds": {"min_snr": 12.0, "smoothing": 3}})
        assert det1.min_snr == pytest.approx(12.0)
        assert det1.smoothing == 3
        assert det2.min_snr == pytest.approx(4.5)
        assert det2.smoothing == 1
        assert FractureSignatureDetector.min_snr == pytest.approx(4.5)
        assert FractureSignatureDetector.smoothing == 1

    def test_calibracao_largura_maxima_rejeita_banda_larga(self):
        # Banda de 12 m é válida no padrão (máx 15 m), mas não com máx = 1.5·gauge (7,5 m).
        strain = _cenario_banda(largura=12, amp=0.2, seed=8)
        det = FractureSignatureDetector()
        assert len(det.detect(strain, dt_s=DT, dx_m=DZ)["by_pattern"]["convergence_band"]) == 1

        aplica_calibracao(det, {"thresholds": {"convergence_width_max_ratio": 1.5}})
        rel = det.detect(strain, dt_s=DT, dx_m=DZ)
        assert rel["by_pattern"]["convergence_band"] == []
        assert rel["thresholds"]["convergence_width_max_ratio"] == pytest.approx(1.5)

    def test_calibracao_residuo_da_antena_rejeita_trajetoria_ondulada(self):
        # Grade com dx = 0,1 m (piso C++ 2·dx = 0,2 m) e antena com ondulação
        # senoidal de amplitude 0,4 m: RMSE do ajuste reto fica entre 0,1 e 2,0 m.
        dx = 0.1
        nz = 400
        z = np.arange(nz, dtype=np.float64) * dx
        rate = np.zeros((N_T, nz), dtype=np.float64)
        for it in range(10, 61):
            t = T[it]
            z_ant = 10.0 + 2.0 * (t - 1.0) + 0.4 * math.sin(2.0 * math.pi * (t - 1.0) / 2.5)
            rate[it] = 0.5 * np.exp(-0.5 * ((z - z_ant) / 0.25) ** 2)
        rate += 2.0 * np.exp(-0.5 * ((T[:, None] - 9.0) / 0.5) ** 2) * np.exp(-0.5 * ((z[None, :] - 25.0) / 0.6) ** 2)
        strain = _integrar_taxa(rate, seed=4)

        det = FractureSignatureDetector()
        com_folga = det.detect(strain, dt_s=DT, dx_m=dx, gauge_length_m=2.0)
        assert len(com_folga["by_pattern"]["antenna"]) == 1

        aplica_calibracao(det, {"thresholds": {"antenna_max_rms_residual_m": 0.1}})
        estrito = det.detect(strain, dt_s=DT, dx_m=dx, gauge_length_m=2.0)
        assert estrito["by_pattern"]["antenna"] == []
        assert estrito["thresholds"]["antenna_max_rms_residual_m"] == pytest.approx(0.1)

    def test_calibracao_snr_da_reversao_pos_shutin(self):
        # SNR da reversão neste cenário moderado é ~6,0: passa em 3.5 e falha em 8.0.
        strain = _cenario_reversao(seed=6, amp_pre=0.03, amp_pos=-0.02)
        det = FractureSignatureDetector()
        base = det.detect(strain, dt_s=DT, dx_m=DZ, shutin_time_s=8.0)
        assert len(base["by_pattern"]["post_shutin_reversal"]) == 1

        aplica_calibracao(det, {"thresholds": {"shutin_reversal_min_snr": 8.0}})
        calibrado = det.detect(strain, dt_s=DT, dx_m=DZ, shutin_time_s=8.0)
        assert calibrado["by_pattern"]["post_shutin_reversal"] == []
        assert calibrado["thresholds"]["shutin_reversal_min_snr"] == pytest.approx(8.0)

    def test_calibracao_min_confidence_e_min_snr_afetam_relatorio(self):
        strain = _cenario_banda(largura=5, amp=0.2, seed=1)
        det = FractureSignatureDetector()
        aplica_calibracao(det, {"thresholds": {"min_confidence": 0.99, "min_snr": 5.5}})
        rel = det.detect(strain, dt_s=DT, dx_m=DZ)
        assert rel["thresholds"]["min_confidence"] == pytest.approx(0.99)
        assert rel["thresholds"]["min_snr"] == pytest.approx(5.5)


class TestFractureSignatureDetectionFuncao:
    """Relatório determinístico, `strain_rate` fornecido e exportações."""

    def test_relatorio_deterministico(self):
        strain = _cenario_reversao(seed=6)
        a = fracture_signature_detection(strain, dt_s=DT, dx_m=DZ, shutin_time_s=8.0)
        b = fracture_signature_detection(strain, dt_s=DT, dx_m=DZ, shutin_time_s=8.0)
        assert a["patterns"] == b["patterns"]
        assert a["by_pattern"] == b["by_pattern"]
        assert a["metadata"] == b["metadata"]
        np.testing.assert_array_equal(a["strain_rate"], b["strain_rate"])

    def test_strain_rate_fornecido_e_reutilizado(self):
        strain = _cenario_banda(largura=5, amp=0.2, seed=1)
        taxa = compute_strain_rate(strain, DT, smoothing=1)
        rel = fracture_signature_detection(strain, strain_rate=taxa, dt_s=DT, dx_m=DZ)
        np.testing.assert_array_equal(rel["strain_rate"], taxa)

        sem_taxa = fracture_signature_detection(strain, dt_s=DT, dx_m=DZ)
        assert rel["patterns"] == sem_taxa["patterns"]

    def test_strain_rate_como_view_nao_contigua(self):
        strain = _cenario_banda(largura=5, amp=0.2, seed=1)
        base = np.zeros((N_T * 2, N_Z * 2), dtype=np.float64)
        base[::2, ::2] = strain
        view = base[::2, ::2]
        assert not view.flags["C_CONTIGUOUS"]
        rel = fracture_signature_detection(strain, strain_rate=view, dt_s=DT, dx_m=DZ)
        assert rel["strain_rate"].shape == strain.shape
        assert np.isfinite(rel["strain_rate"]).all()

    @pytest.mark.parametrize("shape_ruim", [(N_T,), (2, 3, 4), (N_T, N_Z - 1), (N_T - 1, N_Z), (0, N_Z)])
    def test_strain_rate_fornecido_com_shape_invalido(self, shape_ruim):
        strain = np.zeros((N_T, N_Z), dtype=np.float64)
        with pytest.raises(ValueError, match="strain_rate"):
            fracture_signature_detection(strain, strain_rate=np.zeros(shape_ruim), dt_s=DT, dx_m=DZ)

    def test_detector_invalido_rejeitado(self):
        with pytest.raises(TypeError, match="detector"):
            fracture_signature_detection(np.zeros((20, 10)), dt_s=DT, dx_m=DZ, detector=object())

    def test_validacoes_da_funcao(self):
        with pytest.raises(ValueError):
            fracture_signature_detection(np.zeros(10), dt_s=DT, dx_m=DZ)
        with pytest.raises(ValueError, match="dt_s"):
            fracture_signature_detection(np.zeros((20, 10)), dt_s=0.0, dx_m=DZ)

    def test_exportacoes_do_pacote_processing(self):
        assert proc_pkg.FractureSignatureDetector is FractureSignatureDetector
        assert proc_pkg.compute_strain_rate is compute_strain_rate
        assert proc_pkg.fracture_signature_detection is fracture_signature_detection
        for nome in (
            "FractureSignatureDetector",
            "compute_strain_rate",
            "fracture_signature_detection",
            "LFDASProcessor",
            "DTSThermalProcessor",
            "HybridPipeline",
            "calibration",
            "multimodal_alignment",
        ):
            assert nome in proc_pkg.__all__
            assert hasattr(proc_pkg, nome)


class TestAusenciaDependenciasOpcionais:
    """A camada de processamento da CL-09 não depende de Lua nem de Qt."""

    def test_subprocesso_bloqueando_lua_e_qt(self):
        """Importa e executa a CL-09 num interpretador limpo sem Lua nem Qt.

        Usa subprocesso para não depender de `sys.modules` já populado por
        plugins do pytest (como pytest-qt) no processo principal.
        """
        codigo = r"""
import sys

class _BloqueiaOpcionais:
    BLOQUEADOS = ("lupa", "PySide6", "PyQt5", "PyQt6", "pyqtgraph")

    def find_spec(self, fullname, path=None, target=None):
        raiz = fullname.split(".")[0]
        if raiz in self.BLOQUEADOS:
            raise ImportError(f"dependência opcional bloqueada no teste: {fullname}")
        return None

sys.meta_path.insert(0, _BloqueiaOpcionais())

import numpy as np
from alakoro.processing import (
    FractureSignatureDetector,
    LFDASProcessor,
    compute_strain_rate,
    fracture_signature_detection,
)

strain = np.zeros((40, 20), dtype=np.float64)
strain[10:, 8:13] = np.arange(30, dtype=np.float64)[:, None] * 0.05
taxa = compute_strain_rate(strain, 0.1)
assert taxa.shape == strain.shape and np.isfinite(taxa).all()
taxa_lfdas = LFDASProcessor(sampling_rate_hz=10.0, refresh_rate_target_s=0.1).compute_strain_rate(strain, 0.1)
assert np.allclose(taxa, taxa_lfdas)
rel = fracture_signature_detection(strain, dt_s=0.1, dx_m=1.0, detector=FractureSignatureDetector())
assert rel["by_pattern"]["convergence_band"], rel["patterns"]

importados = {nome.split(".")[0] for nome in sys.modules}
assert not (importados & set(_BloqueiaOpcionais.BLOQUEADOS)), importados & set(_BloqueiaOpcionais.BLOQUEADOS)
print("OK_SEM_LUA_NEM_QT")
"""
        raiz_repo = Path(__file__).resolve().parents[1]
        proc = subprocess.run(
            [sys.executable, "-c", codigo],
            cwd=str(raiz_repo),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        assert "OK_SEM_LUA_NEM_QT" in proc.stdout
