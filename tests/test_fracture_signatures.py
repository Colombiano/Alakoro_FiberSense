"""
Alakoro FiberSense — Testes de simulação, validação e calibração Lua da CL-09.

Cobre `EventSignatureType.FRAC_INTERFERENCE`, `SignatureGenerator.generate_frac_interference`,
a validação morfológica real em `SignatureValidator` (incluindo negativos e
preservação das 15 assinaturas antigas) e o script `examples/calibracao_fracture_morphology.lua`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from alakoro.processing import FractureSignatureDetector, fracture_signature_detection
from alakoro.processing.fracture_signature_detection import compute_strain_rate
from alakoro.simulation import (
    AcquisitionConfig,
    EventSignatureType,
    SignatureGenerator,
    WellGeometry,
)
from alakoro.validation import SignatureValidator

RAIZ_REPO = Path(__file__).resolve().parents[1]
LUA_CL09 = RAIZ_REPO / "examples" / "calibracao_fracture_morphology.lua"

CODIGOS_15_ORIGINAIS = [
    ("JOULE_THOMSON", "dipolo_thermal_jt"),
    ("SLOPE_VELOCITY", "slope_velocity_tracking"),
    ("WARM_BACK", "warm_back_recovery"),
    ("VALVE_CHATTER", "valve_chatter_multipointing"),
    ("SLUGGING_CYCLE", "slugging_cyclic"),
    ("LEAK_PATH", "leak_path_tubing_annulus"),
    ("GLV_BELLOW_RUPTURE", "glv_bellow_rupture"),
    ("PERFORATION_EFFECTIVENESS", "perforation_effectiveness"),
    ("FRAC_SCREENOUT", "frac_screenout"),
    ("FRAC_PROPPANT_DISTRIBUTION", "frac_proppant_distribution"),
    ("FRAC_HEIGHT_GROWTH", "frac_height_growth"),
    ("CEMENT_BOND_EVALUATION", "cement_bond_evaluation"),
    ("RE_CEMENTING_ASSESSMENT", "re_cementing_assessment"),
    ("CROSSFLOW_ZONAL", "crossflow_zonal"),
    ("CEMENT_CHANNELING", "cement_channeling"),
]

SETE_ATRIBUTOS_CALIBRAVEIS = {
    "min_confidence",
    "min_snr",
    "convergence_width_min_ratio",
    "convergence_width_max_ratio",
    "antenna_max_rms_residual_m",
    "shutin_reversal_min_snr",
    "smoothing",
}


def _gerador_e_validador(dx_m: float = 1.0, dt_s: float = 0.5, duracao_s: float = 120.0, seed: int = 42):
    n_channels = int(round(200.0 / dx_m)) + 1
    well = WellGeometry(depth_top=1200.0, depth_bottom=1400.0, n_channels=n_channels)
    acq = AcquisitionConfig(
        sampling_rate_hz=1000.0,
        trace_interval_s=dt_s,
        duration_s=duracao_s,
        gauge_length_m=5.0,
    )
    return SignatureGenerator(well, acq, seed=seed), SignatureValidator(well, acq)


def _detectar_da_assinatura(sig: dict) -> dict:
    meta = sig["metadata"]
    return fracture_signature_detection(
        sig["strain"],
        strain_rate=sig["strain_rate"],
        dt_s=meta["dt_s"],
        dx_m=meta["dx_m"],
        gauge_length_m=meta["gauge_length_m"],
        shutin_time_s=meta["shutin_time_s"],
    )


class TestEventSignatureTypeCL09:
    def test_frac_interference_adicionado_sem_alterar_os_15_codigos(self):
        for nome, codigo in CODIGOS_15_ORIGINAIS:
            membro = getattr(EventSignatureType, nome)
            assert membro.code == codigo
        assert EventSignatureType.FRAC_INTERFERENCE.code == "frac_interference"
        assert EventSignatureType.FRAC_INTERFERENCE.pt
        assert EventSignatureType.FRAC_INTERFERENCE.en
        assert EventSignatureType.WATER_BREAKTHROUGH.code == "water_breakthrough"
        assert EventSignatureType.WATER_BREAKTHROUGH.pt
        assert EventSignatureType.WATER_BREAKTHROUGH.en
        assert EventSignatureType.HYDRAULIC_FRACTURE_KGD.code == "hydraulic_fracture_kgd"
        assert EventSignatureType.HYDRAULIC_FRACTURE_KGD.pt
        assert EventSignatureType.HYDRAULIC_FRACTURE_KGD.en
        assert len(EventSignatureType) == 18


class TestGeracaoFracInterference:
    def test_estrutura_shape_unidades_metadata_e_ground_truth(self):
        gen, _ = _gerador_e_validador(dx_m=1.0, dt_s=0.5)
        sig = gen.generate_frac_interference()

        assert sig["signature_type"] == EventSignatureType.FRAC_INTERFERENCE
        for chave in ("dts", "das", "strain", "strain_rate"):
            arr = sig[chave]
            assert isinstance(arr, np.ndarray)
            assert arr.dtype == np.float64
            assert arr.shape == (240, 201)
            assert np.all(np.isfinite(arr))

        meta = sig["metadata"]
        assert meta["dt_s"] == pytest.approx(0.5)
        assert meta["dx_m"] == pytest.approx(1.0)
        assert meta["gauge_length_m"] == pytest.approx(5.0)
        assert meta["shutin_time_s"] == pytest.approx(86.0)

        # strain_rate é consistente com a derivada temporal de strain na grade real.
        taxa_ref = compute_strain_rate(sig["strain"], dt_s=0.5, smoothing=0)
        np.testing.assert_allclose(sig["strain_rate"], taxa_ref, rtol=1e-9, atol=1e-12)

        # DTS preserva baseline geotérmico válido (gradiente ~0,03 °C/m).
        perfil_medio = sig["dts"][:20].mean(axis=0)
        gradiente = np.polyfit(gen.depth, perfil_medio, 1)[0]
        assert gradiente == pytest.approx(0.03, abs=0.005)

        gt = sig["ground_truth"]
        assert gt["expected_patterns"] == [
            "heart_shape",
            "convergence_band",
            "blue_wings",
            "break_line",
            "post_shutin_reversal",
        ]
        assert gt["hit_depth_m"] == pytest.approx(1300.0)
        assert gt["hit_time_s"] == pytest.approx(56.0)
        assert gt["hit_depth_rel_m"] == pytest.approx(100.0)
        assert gt["band_width_m"] == pytest.approx(5.0)
        assert gt["shutin_time_s"] == pytest.approx(86.0)
        assert all(gt["flags"][k] is True for k in ("include_heart", "include_break_line", "include_shutin_reversal"))
        assert gt["flags"]["include_antenna"] is False

        # `parameters` contém os parâmetros físicos e temporais relevantes.
        params = sig["parameters"]
        assert params["perf_depth_m"] == pytest.approx(1300.0)
        assert params["hit_time_s"] == pytest.approx(56.0)
        assert params["dt_s"] == pytest.approx(0.5)
        assert params["dx_m"] == pytest.approx(1.0)

    @pytest.mark.parametrize("dx_m,dt_s", [(2.0, 0.5), (0.5, 0.25)])
    def test_dx_nao_unitario_usa_espacamento_real(self, dx_m, dt_s):
        gen, val = _gerador_e_validador(dx_m=dx_m, dt_s=dt_s)
        sig = gen.generate_frac_interference()
        dx_real = float(np.mean(np.diff(gen.depth)))
        assert sig["metadata"]["dx_m"] == pytest.approx(dx_real)
        assert sig["ground_truth"]["dx_m" if "dx_m" in sig["ground_truth"] else "gauge_length_m"] == pytest.approx(5.0)
        assert sig["ground_truth"]["band_width_m"] == pytest.approx(5.0, abs=2.0 * dx_real)

        res = val.validate_signature(sig)
        assert res["failed"] == 0, [t["message"] for t in res["tests"] if not t["passed"]]
        assert res["passed"] == res["total"] == 19

    def test_grade_padrao_3000_canais_dt_2s(self):
        well = WellGeometry()
        acq = AcquisitionConfig()
        gen = SignatureGenerator(well, acq, seed=42)
        val = SignatureValidator(well, acq)
        sig = gen.generate_frac_interference()
        assert sig["strain"].shape == (1800, 3000)
        assert sig["metadata"]["dt_s"] == pytest.approx(2.0)
        res = val.validate_signature(sig)
        assert res["failed"] == 0, [t["message"] for t in res["tests"] if not t["passed"]]
        assert res["passed"] == res["total"] == 19

    def test_determinismo_por_seed_e_isolamento_do_rng_global(self):
        estado_antes = np.random.get_state()[1].copy()
        gen1, _ = _gerador_e_validador(seed=7)
        gen2, _ = _gerador_e_validador(seed=7)
        gen3, _ = _gerador_e_validador(seed=8)

        s1 = gen1.generate_frac_interference()
        s2 = gen2.generate_frac_interference()
        s3 = gen3.generate_frac_interference()

        np.testing.assert_array_equal(s1["strain"], s2["strain"])
        np.testing.assert_array_equal(s1["strain_rate"], s2["strain_rate"])
        np.testing.assert_array_equal(s1["dts"], s2["dts"])
        assert s1["ground_truth"] == s2["ground_truth"]
        assert not np.array_equal(s1["strain"], s3["strain"])
        assert s1["ground_truth"] == s3["ground_truth"]

        # O RNG global do NumPy não foi consumido pelo gerador.
        np.testing.assert_array_equal(estado_antes, np.random.get_state()[1])

    def test_deteccao_real_dos_cinco_padroes_no_cenario_default(self):
        gen, val = _gerador_e_validador()
        sig = gen.generate_frac_interference()
        rel = _detectar_da_assinatura(sig)
        gt = sig["ground_truth"]

        for codigo in gt["expected_patterns"]:
            cands = rel["by_pattern"][codigo]
            assert cands, f"{codigo} não detectado: {rel['patterns']}"
            assert max(d["confidence"] for d in cands) >= 0.50

        heart = min(rel["by_pattern"]["heart_shape"], key=lambda d: abs(d["time_s"] - gt["hit_time_s"]))
        assert heart["time_s"] == pytest.approx(gt["hit_time_s"], abs=1.5)
        assert heart["depth_md"] == pytest.approx(gt["hit_depth_rel_m"], abs=2.0)

        banda = rel["by_pattern"]["convergence_band"][0]
        assert banda["width_m"] == pytest.approx(5.0, abs=1.0)

        br = rel["by_pattern"]["break_line"][0]
        rv = rel["by_pattern"]["post_shutin_reversal"][0]
        assert br["time_s"] < gt["shutin_time_s"]
        assert rv["time_s"] == pytest.approx(gt["shutin_time_s"], abs=0.5)

        res = val.validate_signature(sig)
        assert res["failed"] == 0
        assert res["success_rate"] == pytest.approx(100.0)

    def test_antena_isolada_sem_heart_previo(self):
        gen, val = _gerador_e_validador()
        sig = gen.generate_frac_interference(include_heart=False, include_antenna=True)
        gt = sig["ground_truth"]
        assert "antenna" in gt["expected_patterns"]
        assert "heart_shape" not in gt["expected_patterns"]

        rel = _detectar_da_assinatura(sig)
        assert rel["by_pattern"]["heart_shape"] == []
        antenas = rel["by_pattern"]["antenna"]
        assert antenas, f"antena não detectada: {rel['patterns']}"
        ant = min(antenas, key=lambda d: abs(d["time_s"] - gt["antenna_time_s"]))
        assert ant["time_s"] == pytest.approx(gt["antenna_time_s"], abs=3.0)
        # Converte a profundidade relativa do C++ (canal × dx_m) para MD físico.
        canal_ant = int(round(ant["depth_md"] / sig["metadata"]["dx_m"]))
        md_ant = float(gen.depth[canal_ant])
        assert md_ant == pytest.approx(gt["antenna_depth_m"], abs=4.0)

        res = val.validate_signature(sig)
        assert res["failed"] == 0, [t["message"] for t in res["tests"] if not t["passed"]]
        assert res["passed"] == res["total"] == 19

    def test_flags_desligadas_removem_heart_break_e_reversao(self):
        gen, val = _gerador_e_validador()
        sig = gen.generate_frac_interference(
            include_heart=False,
            include_break_line=False,
            include_shutin_reversal=False,
        )
        gt = sig["ground_truth"]
        assert gt["expected_patterns"] == ["convergence_band", "blue_wings"]
        assert sig["metadata"]["shutin_time_s"] is None

        rel = _detectar_da_assinatura(sig)
        assert rel["by_pattern"]["heart_shape"] == []
        assert rel["by_pattern"]["break_line"] == []
        assert rel["by_pattern"]["post_shutin_reversal"] == []
        assert rel["by_pattern"]["convergence_band"]

        res = val.validate_signature(sig)
        assert res["failed"] == 0, [t["message"] for t in res["tests"] if not t["passed"]]
        assert res["passed"] == res["total"] == 11

    def test_espectro_sem_aliasing_de_alta_frequencia(self):
        # Mede o sinal determinístico (sem ruído branco) na grade real dt_s = 0,5 s.
        gen, _ = _gerador_e_validador(dx_m=1.0, dt_s=0.5)
        sig = gen.generate_frac_interference(strain_noise_ustrain=0.0)
        freqs = np.fft.rfftfreq(sig["strain"].shape[0], d=0.5)
        nyquist = 1.0 / (2.0 * 0.5)

        strain_ac = sig["strain"] - sig["strain"].mean(axis=0, keepdims=True)
        psd_strain = np.mean(np.abs(np.fft.rfft(strain_ac, axis=0)) ** 2, axis=1)
        assert psd_strain[freqs <= 0.25 * nyquist].sum() / psd_strain.sum() > 0.99

        taxa_ac = sig["strain_rate"] - sig["strain_rate"].mean(axis=0, keepdims=True)
        psd_taxa = np.mean(np.abs(np.fft.rfft(taxa_ac, axis=0)) ** 2, axis=1)
        assert psd_taxa[freqs <= 0.5 * nyquist].sum() / psd_taxa.sum() > 0.90
        # Sem linha espectral de alta frequência dobrada (aliasing) junto a Nyquist.
        pico_alta = psd_taxa[freqs >= 0.75 * nyquist].max()
        assert pico_alta / psd_taxa.max() < 0.01

    def test_parametros_invalidos_rejeitados(self):
        gen, _ = _gerador_e_validador()
        with pytest.raises(ValueError, match="strain_amplitude"):
            gen.generate_frac_interference(strain_amplitude_ustrain=-1.0)
        with pytest.raises(ValueError, match="perf_depth"):
            gen.generate_frac_interference(perf_depth=900.0)
        with pytest.raises(ValueError, match="Instantes"):
            gen.generate_frac_interference(hit_time_s=100.0, shutin_time_s=50.0)
        gen_curto = SignatureGenerator(
            WellGeometry(1200, 1400, 50), AcquisitionConfig(duration_s=4.0, trace_interval_s=0.5)
        )
        with pytest.raises(ValueError, match="n_t"):
            gen_curto.generate_frac_interference()


class TestValidadorFracInterference:
    def test_rejeita_cenario_sem_sinal(self):
        gen, val = _gerador_e_validador()
        sig = gen.generate_frac_interference(strain_amplitude_ustrain=0.0)
        res = val.validate_signature(sig)
        assert res["failed"] > 0
        assert res["success_rate"] < 100.0
        morf_falhas = [t for t in res["tests"] if "FRAC_INTERFERENCE" in t["message"] and not t["passed"]]
        assert len(morf_falhas) >= 4

    def test_rejeita_ruido_puro_no_lugar_do_strain(self):
        gen, val = _gerador_e_validador()
        sig = gen.generate_frac_interference()
        sig["strain"] = np.random.default_rng(123).normal(0.0, 0.05, sig["strain"].shape)
        res = val.validate_signature(sig)
        assert res["failed"] >= 4
        falhas = [t["message"] for t in res["tests"] if not t["passed"]]
        assert any("não detectado" in m for m in falhas)

    def test_rejeita_strain_ausente_e_strain_rate_inconsistente(self):
        gen, val = _gerador_e_validador()
        sig_sem = gen.generate_frac_interference()
        del sig_sem["strain"]
        res = val.validate_signature(sig_sem)
        assert any("ausente" in t["message"] and not t["passed"] for t in res["tests"])

        sig_ruim = gen.generate_frac_interference()
        sig_ruim["strain_rate"] = np.zeros_like(sig_ruim["strain_rate"])
        res2 = val.validate_signature(sig_ruim)
        assert any("strain_rate" in t["message"] and not t["passed"] for t in res2["tests"])

    def test_detecta_ground_truth_adulterado_de_largura_e_hit(self):
        gen, val = _gerador_e_validador()
        sig_larg = gen.generate_frac_interference()
        sig_larg["ground_truth"]["band_width_m"] = 40.0
        res_larg = val.validate_signature(sig_larg)
        assert any("banda/largura" in t["message"] and not t["passed"] for t in res_larg["tests"])

        sig_hit = gen.generate_frac_interference()
        sig_hit["ground_truth"]["hit_time_s"] += 30.0
        res_hit = val.validate_signature(sig_hit)
        assert any("hit/tempo" in t["message"] and not t["passed"] for t in res_hit["tests"])

    def test_assinaturas_antigas_preservadas_sem_checks_morfologicos(self):
        gen, val = _gerador_e_validador(dx_m=1.0, dt_s=2.0, duracao_s=3600.0)
        antigas = [
            gen.generate_joule_thomson(),
            gen.generate_slope_velocity(),
            gen.generate_warm_back(),
            gen.generate_valve_chatter(),
            gen.generate_slugging_cycle(),
            gen.generate_leak_path(),
            gen.generate_glv_bellow_rupture(),
            gen.generate_perforation_effectiveness(),
            gen.generate_frac_screenout(),
            gen.generate_frac_proppant_distribution(),
            gen.generate_frac_height_growth(),
            gen.generate_cement_bond_evaluation(),
            gen.generate_re_cementing_assessment(),
            gen.generate_crossflow_zonal(),
            gen.generate_cement_channeling(),
        ]
        assert len(antigas) == 15
        for sig in antigas:
            for chave_nova in ("strain", "strain_rate", "metadata", "ground_truth"):
                assert chave_nova not in sig
            res = val.validate_signature(sig)
            assert all("FRAC_INTERFERENCE" not in t["message"] for t in res["tests"])


class TestCalibracaoLuaFracInterference:
    def test_exemplo_lua_contem_exatamente_os_sete_atributos(self):
        pytest.importorskip("lupa")
        from alakoro.processing.calibration import carrega_calibracao_lua

        cal = carrega_calibracao_lua(str(LUA_CL09))
        thresholds = cal["thresholds"]
        assert set(thresholds.keys()) == SETE_ATRIBUTOS_CALIBRAVEIS
        assert 0.0 < thresholds["min_confidence"] <= 1.0
        assert thresholds["min_snr"] > 0.0
        assert 0.0 < thresholds["convergence_width_min_ratio"] < thresholds["convergence_width_max_ratio"]
        assert thresholds["antenna_max_rms_residual_m"] > 0.0
        assert thresholds["shutin_reversal_min_snr"] > 0.0
        assert isinstance(thresholds["smoothing"], int) and thresholds["smoothing"] >= 0

    def test_aplica_calibracao_lua_no_detector_e_valida_assinatura(self):
        pytest.importorskip("lupa")
        from alakoro.processing.calibration import aplica_calibracao, carrega_calibracao_lua

        gen, _ = _gerador_e_validador()
        sig = gen.generate_frac_interference()
        det = FractureSignatureDetector()
        cal = carrega_calibracao_lua(str(LUA_CL09))
        aplicados = aplica_calibracao(det, cal)
        assert set(aplicados.keys()) == SETE_ATRIBUTOS_CALIBRAVEIS
        assert det.min_snr == pytest.approx(4.5)
        assert det.smoothing == 1

        meta = sig["metadata"]
        rel = fracture_signature_detection(sig["strain"], detector=det, **meta)
        for codigo in sig["ground_truth"]["expected_patterns"]:
            assert rel["by_pattern"][codigo], f"{codigo} ausente após calibração Lua padrão"

        # Apertar a razão máxima de largura via Lua rejeita a banda de 5 m (máx = 0,5·5 = 2,5 m).
        cal_estrita = carrega_calibracao_lua(lua="return { thresholds = { convergence_width_max_ratio = 0.5 } }")
        aplica_calibracao(det, cal_estrita)
        rel_estrito = fracture_signature_detection(sig["strain"], detector=det, **meta)
        assert rel_estrito["by_pattern"]["convergence_band"] == []
        assert rel_estrito["thresholds"]["convergence_width_max_ratio"] == pytest.approx(0.5)
