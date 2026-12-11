"""
Testes da CL-01 (J-03): validação de finitude (NaN/±Inf), proteção contra
divisão por zero/UB nos kernels C++20 e políticas de qualidade em Python.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import alakoro_core as core
from alakoro.gui.workers.processing_worker import ProcessingWorker
from alakoro.io.alakoro_spool import AlakoroPatch
from alakoro.io.dasdae import DASDAEAdapter
from alakoro.ontology.inference_engine import InferenceEngine
from alakoro.processing import advanced_processors as adv
from alakoro.processing.dts_processor import DTSThermalProcessor
from alakoro.processing.hybrid_pipeline import HybridPipeline
from alakoro.processing.lfdas_processor import LFDASProcessor
from alakoro.processing.quality import inspect_channel_validity, sanitize_nonfinite


def _dados_limpos(n_t: int = 64, n_c: int = 4, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 1.0, n_t)
    sinal = np.sin(2.0 * np.pi * 10.0 * t)[:, None]
    return sinal + 0.1 * rng.standard_normal((n_t, n_c))


def _para_sensing(arr: np.ndarray, modality: str = "das"):
    cls = {"das": core.DASData, "dts": core.DTSData, "dss": core.DSSData}[modality]
    obj = cls(n_times=arr.shape[0], n_channels=arr.shape[1])
    np.array(obj, copy=False)[:, :] = arr
    return obj


def _para_patch(arr: np.ndarray, modality: str = "das", dt_s: float = 0.001, dx_m: float = 1.0) -> AlakoroPatch:
    patch = DASDAEAdapter.array_to_patch(arr, modality=modality.upper(), dt_s=dt_s, dx_m=dx_m)
    return AlakoroPatch(patch, well_id="poco-teste", modality=modality)


class TestQualityHelpers:
    def test_inspect_dados_limpos(self):
        arr = _dados_limpos()
        flags = inspect_channel_validity(arr)
        assert flags["n_nonfinite"] == 0
        assert flags["n_invalid_channels"] == 0
        assert flags["n_dead_channels"] == 0
        assert not flags["nonfinite_mask"].any()
        assert not flags["invalid_channel_mask"].any()
        assert not flags["dead_channel_mask"].any()

    def test_inspect_conta_nan_inf_e_canais_mortos(self):
        arr = _dados_limpos(32, 5)
        arr[3, 1] = np.nan
        arr[4, 2] = np.inf
        arr[5, 2] = -np.inf
        arr[:, 3] = 7.5
        arr[:, 4] = np.nan
        copia = arr.copy()

        flags = inspect_channel_validity(arr)
        assert flags["n_nan"] == 33
        assert flags["n_inf"] == 2
        assert flags["n_nonfinite"] == 35
        assert flags["invalid_channel_mask"].tolist() == [False, True, True, False, True]
        assert flags["n_invalid_channels"] == 3
        assert flags["dead_channel_mask"].tolist() == [False, False, False, True, True]
        assert flags["n_dead_channels"] == 2
        assert np.isnan(arr[3, 1]) and np.array_equal(np.isnan(arr), np.isnan(copia))

    def test_sanitize_raise_e_politica_invalida(self):
        arr = _dados_limpos(16, 2)
        arr[5, 1] = np.nan
        with pytest.raises(ValueError, match=r"\(5, 1\)"):
            sanitize_nonfinite(arr)
        with pytest.raises(ValueError, match="nan_policy desconhecida"):
            sanitize_nonfinite(arr, policy="inexistente")
        with pytest.raises(ValueError, match="2D"):
            sanitize_nonfinite(arr[:, 0])

    def test_sanitize_zero_e_preserve(self):
        arr = _dados_limpos(16, 2)
        arr[2, 0] = np.nan
        arr[3, 1] = -np.inf
        zeros = sanitize_nonfinite(arr, policy="zero")
        assert np.all(np.isfinite(zeros))
        assert zeros[2, 0] == 0.0 and zeros[3, 1] == 0.0
        assert np.isnan(arr[2, 0])

        preservado = sanitize_nonfinite(arr, policy="preserve")
        assert np.isnan(preservado[2, 0]) and np.isinf(preservado[3, 1])

    def test_sanitize_interpolate_por_canal(self):
        t = np.arange(8, dtype=np.float64)
        arr = np.column_stack([2.0 * t, np.full(8, 5.0), np.full(8, np.nan)])
        arr[3, 0] = np.nan
        arr[0, 1] = np.inf
        arr[7, 1] = np.nan
        arr[4, 1] = np.nan

        out = sanitize_nonfinite(arr, policy="interpolate")
        assert np.all(np.isfinite(out[:, :2]))
        assert out[3, 0] == pytest.approx(6.0)
        assert out[0, 1] == pytest.approx(5.0)
        assert out[7, 1] == pytest.approx(5.0)
        assert np.all(np.isnan(out[:, 2]))

        preenchido = sanitize_nonfinite(arr, policy="interpolate", invalid_value=0.0)
        assert np.all(preenchido[:, 2] == 0.0)

    def test_inspect_rejeita_parametros_invalidos(self):
        arr = _dados_limpos(8, 2)
        with pytest.raises(ValueError):
            inspect_channel_validity(arr, dead_channel_eps=np.nan)
        with pytest.raises(ValueError):
            inspect_channel_validity(arr, dead_channel_eps=-1.0)
        with pytest.raises(ValueError):
            inspect_channel_validity(arr[0])


class TestCppRejeitaNaoFinitos:
    @staticmethod
    def _casos():
        return [
            ("butterworth_lowpass_d", (1000.0, 50.0)),
            ("butterworth_highpass_d", (1000.0, 5.0)),
            ("butterworth_bandpass_d", (1000.0, 5.0, 50.0)),
            ("median_filter_1d_d", (5,)),
            ("median_filter_2d_d", (3, 3)),
            ("svd_denoise_d", (2,)),
            ("wavelet_denoise_d", ([1.0, 2.0, 4.0], 1000.0, 0.5, "soft")),
            ("spectrogram_d", (16, 8, 16)),
            ("cross_correlation_d", (5,)),
            ("coherence_d", (16, 8, 16)),
            ("lms_filter_d", (0.01, 4)),
            ("rls_filter_d", (0.99, 1.0, 4)),
            ("emd_d", (3,)),
            ("eemd_d", (3, 0.1, 3)),
            ("nmf_d", (2, 10)),
            ("cwt_d", ([1.0, 2.0], 1000.0, "morlet")),
            ("sta_lta_d", (4, 16)),
            ("hilbert_envelope_d", ()),
            ("teager_kaiser_d", ()),
        ]

    @pytest.mark.parametrize("valor", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("nome,args", _casos())
    def test_kernels_rejeitam_nan_e_inf(self, nome, args, valor):
        arr = _dados_limpos(64, 4)
        arr[31, 2] = valor
        obj = _para_sensing(arr)
        with pytest.raises(ValueError):
            getattr(core, nome)(obj, *args)

    def test_escalares_nao_finitos_rejeitados(self):
        obj = _para_sensing(_dados_limpos(64, 4))
        with pytest.raises(ValueError):
            core.butterworth_lowpass_d(obj, np.nan, 50.0)
        with pytest.raises(ValueError):
            core.butterworth_lowpass_d(obj, 1000.0, np.nan)
        with pytest.raises(ValueError):
            core.butterworth_lowpass_d(obj, np.inf, 50.0)
        with pytest.raises(ValueError):
            core.lms_filter_d(obj, np.nan, 4)
        with pytest.raises(ValueError):
            core.lms_filter_d(obj, 0.0, 4)
        with pytest.raises(ValueError):
            core.rls_filter_d(obj, np.nan, 1.0, 4)
        with pytest.raises(ValueError):
            core.eemd_d(obj, 3, np.nan, 3)
        with pytest.raises(ValueError):
            core.eemd_d(obj, 3, -0.1, 3)
        with pytest.raises(ValueError):
            core.cwt_d(obj, [1.0, np.nan], 1000.0, "morlet")
        with pytest.raises(ValueError):
            core.cwt_d(obj, [1.0, -1.0], 1000.0, "morlet")
        with pytest.raises(ValueError):
            core.cwt_d(obj, [], 1000.0, "morlet")
        with pytest.raises(ValueError):
            core.cwt_d(obj, [1.0], np.inf, "morlet")
        with pytest.raises(ValueError):
            core.wavelet_denoise_d(obj, [1.0], 1000.0, np.nan, "soft")
        with pytest.raises(ValueError):
            core.wavelet_denoise_d(obj, [1.0], np.nan, 0.5, "soft")
        with pytest.raises(ValueError):
            core.taper_d(obj, np.nan)

    def test_rls_delta_zero_nao_divide_por_zero(self):
        obj = _para_sensing(_dados_limpos(64, 4))
        with pytest.raises(ValueError, match="delta"):
            core.rls_filter_d(obj, 0.99, 0.0, 4)

    def test_sta_lta_parametros_invalidos(self):
        obj = _para_sensing(_dados_limpos(64, 4))
        with pytest.raises(ValueError):
            core.sta_lta_d(obj, 0, 16)
        with pytest.raises(ValueError):
            core.sta_lta_d(obj, 20, 10)

    def test_processadores_basicos_rejeitam_nan(self):
        arr = _dados_limpos(32, 4)
        arr[10, 1] = np.nan
        obj = _para_sensing(arr)
        with pytest.raises(ValueError):
            core.demean_d(obj)
        with pytest.raises(ValueError):
            core.detrend_d(obj)
        with pytest.raises(ValueError):
            core.taper_d(obj, 0.1)
        with pytest.raises(ValueError):
            core.decimate_d(obj, 2)


class TestCppProtecaoDivisaoZeroEUb:
    def test_stft_janela_1_sem_divisao_zero(self):
        arr = np.full((16, 2), 3.0)
        specs = core.spectrogram_d(_para_sensing(arr), 1, 1, 4)
        assert len(specs) == 2
        for spec in specs:
            assert spec.shape == (16, 3)
            assert np.all(np.isfinite(spec))
            assert np.allclose(spec[:, 0], 9.0)

    def test_thermal_gradient_exige_dois_canais(self):
        obj = _para_sensing(_dados_limpos(16, 1), modality="dts")
        with pytest.raises(ValueError, match="n_channels"):
            core.thermal_gradient_d(obj, 1.0)

    def test_thermal_anomaly_exige_n_times_positivo(self):
        with pytest.raises(ValueError):
            core.thermal_anomaly_detection_d(_para_sensing(np.zeros((0, 4)), "dts"), 3.0)

    def test_mask_trailing_meters_rejeita_nao_finitos_e_overflow(self):
        arr = _dados_limpos(8, 5)
        with pytest.raises(ValueError):
            core.mask_trailing_meters_d(arr, np.inf, 2.0)
        with pytest.raises(ValueError):
            core.mask_trailing_meters_d(arr, 1.0, np.nan)
        with pytest.raises(ValueError):
            core.mask_trailing_meters_d(arr, np.nan, 2.0)

        mascarado = core.mask_trailing_meters_d(arr, 1.0, 2.0)
        assert np.all(np.isfinite(mascarado[:, :3]))
        assert np.all(np.isnan(mascarado[:, 3:]))

        tudo = core.mask_trailing_meters_d(arr, 1e-300, 1e300)
        assert np.all(np.isnan(tudo))

    def test_attenuation_reference_zone_exige_finitude(self):
        arr = _dados_limpos(16, 8)
        arr[:, 0] += np.linspace(0.0, 5.0, 16)
        arr[2, 6] = np.nan
        out = core.attenuation_correct_single_ended_d(arr, 1.0, 0.0, 4.0)
        assert math.isfinite(out["slope_per_m"])
        assert np.all(np.isfinite(out["corrected"][:, :6]))
        assert np.isnan(out["corrected"][2, 6])
        assert np.all(np.isfinite(np.delete(out["corrected"], 2, axis=0)))

        arr[5, 2] = np.nan
        with pytest.raises(ValueError, match="reference_zone"):
            core.attenuation_correct_single_ended_d(arr, 1.0, 0.0, 4.0)
        with pytest.raises(ValueError):
            core.attenuation_correct_single_ended_d(_dados_limpos(8, 8), np.nan, 0.0, 4.0)
        with pytest.raises(ValueError):
            core.attenuation_correct_single_ended_d(_dados_limpos(8, 8), 1.0, np.nan, 4.0)
        with pytest.raises(ValueError):
            core.attenuation_correct_single_ended_d(_dados_limpos(8, 8), 1.0, 0.0, np.inf)

    def test_cross_correlation_extremos_sem_overflow(self):
        rng = np.random.default_rng(7)
        base = rng.standard_normal(128)
        ref = core.cross_correlation_d(_para_sensing(np.column_stack([base, np.roll(base, 3)])), 6)
        for escala in (1e200, 1e-200):
            x = base * escala
            y = np.roll(x, 3)
            obj = _para_sensing(np.column_stack([x, y]))
            corr = core.cross_correlation_d(obj, 6)
            assert np.all(np.isfinite(corr))
            pico = int(np.argmax(corr))
            assert pico == 6 + 3
            assert corr[pico] == pytest.approx(ref[pico], rel=1e-9)

    def test_sta_lta_sinal_grande_sem_overflow(self):
        arr = np.full((64, 1), 1e200)
        arr[40:, 0] = 1e201
        razao = core.sta_lta_d(_para_sensing(arr), 4, 16)
        assert np.all(np.isfinite(razao))
        assert razao.max() > 1.0


class TestInferenceEngineComNaoFinitos:
    def test_infer_nao_lanca_e_conta_canais_invalidos(self):
        from alakoro.simulation import AcquisitionConfig, SignatureGenerator, WellGeometry

        well = WellGeometry(depth_top=0, depth_bottom=3000, n_channels=3000)
        acq = AcquisitionConfig(sampling_rate_hz=1000, trace_interval_s=2.0, duration_s=120)
        sig = SignatureGenerator(well, acq).generate_joule_thomson()
        dts = np.array(sig["dts"], dtype=np.float64)
        das = np.array(sig["das"], dtype=np.float64)
        dts[:, 10] = np.nan
        das[:, 7] = -np.inf

        engine = InferenceEngine()
        eventos = engine.infer(dts, das, sampling_rate_hz=1000.0, depth_step_m=1.0)
        assert isinstance(eventos, list)
        assert engine.quality_flags["canais_invalidos"] == 2
        for ev in eventos:
            assert math.isfinite(ev.depth_md)
            assert math.isfinite(ev.confidence)


class TestWrappersPythonPoliticas:
    def test_raise_padrao_preserva_compatibilidade(self):
        arr = _dados_limpos(64, 4)
        arr[10, 2] = np.nan
        patch = _para_patch(arr)
        with pytest.raises(ValueError, match="NaN/Inf"):
            adv.butterworth_lowpass(patch, 1000.0, 50.0)
        with pytest.raises(ValueError):
            adv.hilbert_envelope(patch)
        with pytest.raises(ValueError):
            adv.nmf(patch, 2)

    def test_politica_zero_preserva_coords_dims_attrs(self):
        arr = _dados_limpos(64, 4)
        arr[10, 2] = np.inf
        patch = _para_patch(arr, dt_s=0.002, dx_m=2.5)
        out, flags = adv.butterworth_lowpass(
            patch, 500.0, 50.0, nan_policy="zero", return_quality=True
        )
        assert isinstance(out, AlakoroPatch)
        assert out.shape == (64, 4)
        assert np.all(np.isfinite(out.data))
        assert out.attrs.time_step == patch.attrs.time_step
        assert out.attrs.distance_step == 2.5
        assert float(out.attrs.time_step / np.timedelta64(1, "s")) == pytest.approx(0.002)
        assert np.array_equal(out.coords.get_array("distance"), patch.coords.get_array("distance"))
        assert out.attrs["n_nonfinite"] == 1
        assert out.attrs["n_invalid_channels"] == 1
        assert out.attrs["nan_policy"] == "zero"
        assert out.quality_flags["n_nonfinite"] == 1
        assert flags["invalid_channel_mask"].tolist() == [False, False, True, False]

    def test_politica_interpolate_parcial_e_canal_morto(self):
        arr = _dados_limpos(64, 3)
        arr[10:13, 1] = np.nan
        patch = _para_patch(arr)
        env_interp = adv.hilbert_envelope(patch, nan_policy="interpolate")
        esperado = np.nan_to_num(sanitize_nonfinite(arr, policy="interpolate"), nan=0.0)
        env_ref = adv.hilbert_envelope(_para_patch(esperado))
        assert np.allclose(env_interp, env_ref)

        morto = _dados_limpos(64, 3)
        morto[:, 1] = np.nan
        with pytest.raises(ValueError):
            adv.butterworth_lowpass(_para_patch(morto), 1000.0, 50.0, nan_policy="interpolate")

    def test_politica_invalida_rejeitada(self):
        patch = _para_patch(_dados_limpos(32, 3))
        with pytest.raises(ValueError, match="nan_policy"):
            adv.psd(patch, 1000.0, nan_policy="errado")

    def test_return_quality_em_arrays_listas_e_nmf(self):
        patch = _para_patch(_dados_limpos(64, 4))
        ratio, f1 = adv.sta_lta(patch, 4, 16, return_quality=True)
        assert ratio.ndim == 1 and f1["n_nonfinite"] == 0

        coefs, f2 = adv.cwt(patch, [1.0, 2.0], 1000.0, return_quality=True)
        assert isinstance(coefs, list) and len(coefs) == 4 and f2["nan_policy"] == "raise"

        (w, h), f3 = adv.nmf(patch, 2, return_quality=True)
        assert w.size == 64 * 2 and h.size == 2 * 4 and f3["n_dead_channels"] == 0

    def test_wrappers_tolerantes_preservam_sanitizacao_legada(self):
        arr = _dados_limpos(64, 6)
        arr[5, 2] = np.nan
        patch = _para_patch(arr)
        for func, kwargs in (
            (adv.gauge_length_compensation, {"gauge_length_m": 2.0, "channel_spacing_m": 1.0}),
            (adv.fk_filter, {"v_min": 100.0, "sampling_rate_hz": 1000.0, "channel_spacing_m": 1.0}),
        ):
            out, flags = func(patch, return_quality=True, **kwargs)
            assert np.all(np.isfinite(out.data))
            assert flags["n_nonfinite"] == 1
            with pytest.raises(ValueError):
                func(patch, nan_policy="raise", **kwargs)


class TestPipelineWorkerEProcessadores:
    def test_hybrid_pipeline_acumula_quality_flags(self):
        pipe = (
            HybridPipeline(_para_patch(_dados_limpos(64, 4)))
            .cpp("median_filter_1d", window_size=3)
            .cpp("butterworth_lowpass", sample_rate_hz=1000.0, cutoff_hz=50.0)
        )
        assert pipe.history == ["cpp.median_filter_1d", "cpp.butterworth_lowpass"]
        assert pipe.quality_flags["median_filter_1d"]["n_nonfinite"] == 0
        assert pipe.quality_flags["butterworth_lowpass"]["n_invalid_channels"] == 0
        assert pipe.to_patch().quality_flags["n_nonfinite"] == 0

        copia = pipe.clone()
        assert copia.quality_flags == pipe.quality_flags
        copia.quality_flags["median_filter_1d"]["n_nonfinite"] = 99
        assert pipe.quality_flags["median_filter_1d"]["n_nonfinite"] == 0

    def test_hybrid_pipeline_erro_continua_runtime_error(self):
        arr = _dados_limpos(64, 4)
        arr[0, 0] = np.nan
        with pytest.raises(RuntimeError, match="median_filter_1d"):
            HybridPipeline(_para_patch(arr)).cpp("median_filter_1d", window_size=3)
        pipe = HybridPipeline(_para_patch(arr)).cpp("median_filter_1d", window_size=3, nan_policy="zero")
        assert pipe.quality_flags["median_filter_1d"]["n_nonfinite"] == 1

    def test_cache_key_distingue_nan_inf_e_limpo(self):
        base = _dados_limpos(64, 4)
        com_nan = base.copy()
        com_nan[40, 2] = np.nan
        com_inf_par = base.copy()
        com_inf_par[40, 2] = np.inf
        com_inf_par[41, 2] = -np.inf

        k_limpo = ProcessingWorker(_para_patch(base), "demean", {})._cache_key()
        k_nan = ProcessingWorker(_para_patch(com_nan), "demean", {})._cache_key()
        k_inf = ProcessingWorker(_para_patch(com_inf_par), "demean", {})._cache_key()
        assert len({k_limpo, k_nan, k_inf}) == 3

    def test_dts_e_lfdas_expoem_invalid_channel_mask(self):
        dts = _dados_limpos(32, 6) + 20.0
        dts[:, 4] = 20.0
        res_dts = DTSThermalProcessor(spatial_median_window=3).process(dts)
        flags_dts = res_dts["quality_flags"]
        assert flags_dts["n_nonfinite"] == 0
        assert flags_dts["invalid_channel_mask"].tolist() == [False] * 6
        assert bool(flags_dts["dead_channel_mask"][4]) is True

        lf = LFDASProcessor(sampling_rate_hz=1000.0, use_cpp_backend=False, spatial_smooth_sigma=0.0)
        res_lf = lf.process_lf(_dados_limpos(4000, 3))
        assert res_lf["quality_flags"]["n_nonfinite"] == 0
        assert res_lf["quality_flags"]["invalid_channel_mask"].tolist() == [False, False, False]
