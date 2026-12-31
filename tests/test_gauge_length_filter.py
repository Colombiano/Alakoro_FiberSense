"""
Alakoro FiberSense — Testes da deconvolução de Tikhonov de gauge length (CL-10).

Cobre o núcleo C++20 (`gauge_length_deconvolve_tikhonov_d` e
`gauge_length_compensation_d`), o wrapper Python (`gauge_length_compensation` e
`GaugeLengthCompensator`), a calibração via Lua (`examples/calibracao_gauge_length.lua`)
e a integração com o filtro espacial do `SignatureGenerator`.
"""

import numpy as np
import pytest
from scipy.ndimage import uniform_filter1d

from alakoro_core import (
    DASData,
    gauge_length_compensation_d,
    gauge_length_compensation_d_dts,
    gauge_length_deconvolve_tikhonov_d,
)
from alakoro.io.alakoro_spool import AlakoroPatch
from alakoro.processing.advanced_processors import (
    GaugeLengthCompensator,
    gauge_length_compensation,
)
from alakoro.simulation import AcquisitionConfig, SignatureGenerator, WellGeometry
from alakoro.validation import SignatureValidator


def _sinal_teste(n_z: int = 200, dx_m: float = 0.5) -> np.ndarray:
    z = np.arange(n_z) * dx_m
    return (
        np.sin(2.0 * np.pi * z / 40.0)
        + 0.8 * np.exp(-0.5 * ((z - 50.0) / 3.0) ** 2)
        - 0.6 * np.exp(-0.5 * ((z - 25.0) / 1.5) ** 2)
    )


def _boxcar_espelhado(sinal: np.ndarray, m_canais: int) -> np.ndarray:
    """Aplica o boxcar centrado [i − M/2, i + M/2 − 1] com reflexão mirror 2·(n_z−1)."""
    n_z = sinal.shape[-1]
    periodo = 2 * (n_z - 1)
    idx = np.array([min(r, periodo - 1 - r) for r in (np.arange(512) % periodo)])
    return uniform_filter1d(sinal[idx], size=m_canais, mode="wrap")[:n_z]


class TestTikhonovCpp:
    @pytest.mark.parametrize("m_canais", [10, 11])
    def test_deconvolucao_reduz_erro_rms_em_sinal_limpo(self, m_canais):
        limpo = _sinal_teste()
        borrado = _boxcar_espelhado(limpo, m_canais)[None, :].repeat(4, axis=0)
        deconv = gauge_length_deconvolve_tikhonov_d(
            borrado,
            m_canais * 0.5,
            0.5,
            regularization=0.3,
            diff_order=1,
        )
        interior = (slice(None), slice(30, -30))
        rms_borrado = np.sqrt(np.mean((borrado[interior] - limpo[None, :][interior]) ** 2))
        rms_deconv = np.sqrt(np.mean((deconv[interior] - limpo[None, :][interior]) ** 2))
        assert rms_deconv < 0.5 * rms_borrado
        assert deconv.shape == borrado.shape

    def test_deconvolucao_supera_borrado_e_unsharp_em_sinal_ruidoso(self):
        limpo = _sinal_teste()
        borrado = _boxcar_espelhado(limpo, 10)[None, :].repeat(8, axis=0)
        ruidoso = borrado + np.random.default_rng(1).normal(0.0, 0.15, borrado.shape)
        tikh = gauge_length_deconvolve_tikhonov_d(ruidoso, 5.0, 0.5, regularization=0.3, diff_order=1)

        das = DASData(n_times=8, n_channels=200)
        np.array(das, copy=False)[:, :] = ruidoso
        unsharp = gauge_length_compensation_d(das, 5.0, 0.5, 0.1, method="unsharp").reshape(8, 200)

        interior = (slice(None), slice(30, -30))
        rms_entrada = np.sqrt(np.mean((ruidoso[interior] - limpo[None, :][interior]) ** 2))
        rms_tikh = np.sqrt(np.mean((tikh[interior] - limpo[None, :][interior]) ** 2))
        rms_unsharp = np.sqrt(np.mean((unsharp[interior] - limpo[None, :][interior]) ** 2))
        assert rms_tikh < rms_entrada
        assert rms_tikh < rms_unsharp

    def test_preserva_nivel_dc_e_gauge_subamostral_e_identidade(self):
        const = np.full((3, 64), 7.5)
        out = gauge_length_deconvolve_tikhonov_d(const, 5.0, 0.5)
        np.testing.assert_allclose(out, 7.5, atol=1e-9)
        sinal = _sinal_teste(64)[None, :]
        np.testing.assert_allclose(gauge_length_deconvolve_tikhonov_d(sinal, 0.5, 0.5), sinal)

    def test_nan_inf_sanitizados_e_dts_suportado(self):
        limpo = _sinal_teste(64)[None, :].repeat(3, axis=0)
        com_nan = limpo.copy()
        com_nan[1, 20] = np.nan
        com_nan[2, 40] = np.inf
        out = gauge_length_deconvolve_tikhonov_d(com_nan, 4.0, 0.5)
        assert np.all(np.isfinite(out))

        from alakoro_core import DTSData

        dts = DTSData(n_times=3, n_channels=64)
        np.array(dts, copy=False)[:, :] = limpo
        out_dts = gauge_length_compensation_d_dts(dts, 4.0, 0.5, 0.3).reshape(3, 64)
        assert out_dts.shape == (3, 64)
        assert np.all(np.isfinite(out_dts))

    @pytest.mark.parametrize(
        "gauge, dz, lam, ordem",
        [
            (-1.0, 0.5, 0.3, 1),
            (5.0, 0.0, 0.3, 1),
            (5.0, -0.5, 0.3, 1),
            (5.0, 0.5, -0.1, 1),
            (5.0, 0.5, np.nan, 1),
            (5.0, 0.5, 0.3, 3),
        ],
    )
    def test_validacao_de_argumentos_cpp(self, gauge, dz, lam, ordem):
        with pytest.raises(ValueError):
            gauge_length_deconvolve_tikhonov_d(np.zeros((4, 32)), gauge, dz, lam, ordem)

    def test_unsharp_reproduz_formula_legada(self):
        sinal = _sinal_teste(32)[None, :]
        das = DASData(n_times=1, n_channels=32)
        np.array(das, copy=False)[:, :] = sinal
        out = gauge_length_compensation_d(das, 3.0, 1.0, 0.2, method="unsharp").reshape(32)
        media = np.array([np.mean(sinal[0, max(0, c - 1) : min(32, c + 2)]) for c in range(32)])  # noqa: E203
        np.testing.assert_allclose(out, sinal[0] + 0.2 * (sinal[0] - media))

    def test_fallback_para_metadata_no_binding_cpp(self):
        limpo = _sinal_teste(100)[None, :].repeat(2, axis=0)
        borrado = uniform_filter1d(limpo, size=10, mode="reflect")
        das = DASData(n_times=2, n_channels=100)
        np.array(das, copy=False)[:, :] = borrado
        das.metadata.gauge_length_m = 5.0
        das.metadata.spatial_resolution_m = 0.5
        out = gauge_length_compensation_d(das).reshape(2, 100)
        assert np.std(out) > np.std(borrado)

        vazio = DASData(n_times=2, n_channels=100)
        with pytest.raises(ValueError, match="gauge_length_m"):
            gauge_length_compensation_d(vazio)


class TestWrapperPythonELua:
    def _patch_com_gauge(self, dados: np.ndarray, gauge: float = 5.0) -> AlakoroPatch:
        from dascore import Patch
        from dascore.core.attrs import PatchAttrs

        n_t, n_z = dados.shape
        attrs = PatchAttrs(
            data_category="das",
            data_units="1/s",
            time_step=np.timedelta64(500_000_000, "ns"),
            distance_step=0.5,
            gauge_length_m=gauge,
        )
        patch = Patch(
            data=dados,
            coords={"time": (np.arange(n_t) * 0.5 * 1e9).astype("timedelta64[ns]"), "distance": np.arange(n_z) * 0.5},
            dims=("time", "distance"),
            attrs=attrs,
        )
        return AlakoroPatch(patch, well_id="W-CL10", modality="das")

    def test_wrapper_usa_attrs_e_preserva_metadados(self):
        limpo = _sinal_teste(100)[None, :].repeat(4, axis=0)
        borrado = uniform_filter1d(limpo, size=10, mode="reflect")
        patch = self._patch_com_gauge(borrado)
        out = gauge_length_compensation(patch)
        assert out.shape == patch.shape
        assert out.well_id == "W-CL10"
        assert out.attrs.gauge_length_m == 5.0
        assert out.attrs.distance_step == 0.5
        assert float(out.attrs.time_step / np.timedelta64(1, "s")) == 0.5
        assert np.allclose(out.data, gauge_length_deconvolve_tikhonov_d(borrado, 5.0, 0.5))

    def test_wrapper_valida_ausencia_de_gauge_e_metodo_invalido(self):
        patch = self._patch_com_gauge(np.zeros((4, 50)))
        from dascore import Patch
        from dascore.core.attrs import PatchAttrs

        p_sem = AlakoroPatch(
            Patch(
                data=patch.data,
                coords=patch.coords,
                dims=patch.dims,
                attrs=PatchAttrs(data_category="das", time_step=np.timedelta64(1, "s"), distance_step=0.5),
            ),
            modality="das",
        )
        with pytest.raises(ValueError, match="gauge_length_m"):
            gauge_length_compensation(p_sem)
        with pytest.raises(ValueError, match="method"):
            gauge_length_compensation(patch, method="inexistente")

    def test_calibracao_lua_aplica_limiares_no_compensador(self):
        lupa = pytest.importorskip("lupa")  # noqa: F841
        from alakoro.processing.calibration import aplica_calibracao, carrega_calibracao_lua

        cal = carrega_calibracao_lua("examples/calibracao_gauge_length.lua")
        compensador = GaugeLengthCompensator()
        aplicados = aplica_calibracao(compensador, cal)
        assert aplicados["regularization"] == 0.3
        assert aplicados["diff_order"] == 1
        assert compensador.method == "tikhonov"

        limpo = _sinal_teste(100)[None, :].repeat(2, axis=0)
        borrado = uniform_filter1d(limpo, size=10, mode="reflect")
        out = compensador.apply(self._patch_com_gauge(borrado))
        assert out.shape == borrado.shape

        cal_custom = {"thresholds": {"regularization": 0.5, "diff_order": 2}}
        aplica_calibracao(compensador, cal_custom)
        assert compensador.regularization == 0.5
        assert compensador.diff_order == 2


class TestIntegracaoSimuladorDeconvolucao:
    def test_ida_e_volta_filtro_simulador_e_deconvolucao_tikhonov(self):
        well = WellGeometry(depth_top=0.0, depth_bottom=100.0, n_channels=101)
        base = dict(duration_s=1200.0, trace_interval_s=2.0, gauge_length_m=5.0)
        chatter = dict(valve_depth=50.0, start_time_s=60.0, multipointing_cycle_min=5.0)
        sem = SignatureGenerator(well, AcquisitionConfig(**base), seed=11).generate_valve_chatter(**chatter)
        com = SignatureGenerator(
            well,
            AcquisitionConfig(**base, apply_gauge_filter=True),
            seed=11,
        ).generate_valve_chatter(**chatter)

        pico_sem = float(np.max(np.abs(sem["das"])))
        pico_com = float(np.max(np.abs(com["das"])))
        assert pico_com < pico_sem

        deconv = gauge_length_deconvolve_tikhonov_d(
            com["das"],
            gauge_length_m=5.0,
            channel_spacing_m=well.dx_m,
            regularization=0.3,
            diff_order=1,
        )
        # A deconvolução recupera parte da amplitude perdida pelo filtro de gauge.
        assert float(np.max(np.abs(deconv))) > pico_com

        validacao = SignatureValidator(well, AcquisitionConfig(**base))
        checks_gauge = validacao._check_gauge_resolution(com)
        assert len(checks_gauge) == 2
        assert all(c["passed"] for c in checks_gauge)
