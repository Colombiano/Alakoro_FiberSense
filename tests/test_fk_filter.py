"""
Alakoro FiberSense — Testes do filtro 2D f-k / dip-velocity (CL-14 / C-02).

Valida a remoção de ruído coerente de baixa velocidade e de eventos horizontais,
a seletividade de direção de propagação, a ausência de *notches* periódicos de
número de onda (comparação com o filtro boxcar de gauge length), o ajuste de
`fft.hpp` para tamanhos não-potência-de-2 e a calibração Lua de `FKFilter`.
"""

import numpy as np
import pytest

from alakoro_core import (
    DASData,
    dip_velocity_filter_d,
    fk_filter_d_das,
    magnitude_spectrum_d_das,
    mse_gauge_sinc_d,
    psd_d_das,
)
from alakoro.io.alakoro_spool import AlakoroPatch
from alakoro.processing.advanced_processors import FKFilter, dip_velocity_filter, fk_filter


def _grade(n_t: int = 512, n_z: int = 128, fs: float = 1000.0, dz: float = 1.0):
    t = np.arange(n_t) / fs
    z = np.arange(n_z) * dz
    return np.meshgrid(t, z, indexing="ij")


def _patch_de(dados: np.ndarray, dt_s: float = 0.001, dx_m: float = 1.0) -> AlakoroPatch:
    from dascore import Patch
    from dascore.core.attrs import PatchAttrs

    n_t, n_z = dados.shape
    attrs = PatchAttrs(data_category="das", data_units="1/s",
                       time_step=np.timedelta64(int(dt_s * 1e9), "ns"), distance_step=dx_m)
    patch = Patch(
        data=dados,
        coords={"time": (np.arange(n_t) * dt_s * 1e9).astype("timedelta64[ns]"),
                "distance": np.arange(n_z) * dx_m},
        dims=("time", "distance"),
        attrs=attrs,
    )
    return AlakoroPatch(patch, well_id="W-FK", modality="das")


class TestFisicaFkFilter:
    def test_remove_ruido_lento_e_horizontal_preservando_refratado(self):
        T, Z = _grade()
        refratado = np.sin(2.0 * np.pi * 40.0 * (T - Z / 400.0))      # v = +400 m/s
        ruido_lento = 0.8 * np.sin(2.0 * np.pi * 40.0 * (T - Z / 40.0))  # v = +40 m/s
        ruido_horizontal = 0.5 * np.sin(2.0 * np.pi * 25.0 * T)       # kx = 0 (|v| = inf)
        painel = refratado + ruido_lento + ruido_horizontal

        filtrado = fk_filter(_patch_de(painel), v_min=100.0, v_max=1500.0).data
        interior = (slice(50, -50), slice(15, -15))
        rms_antes = np.sqrt(np.mean((painel[interior] - refratado[interior]) ** 2))
        rms_depois = np.sqrt(np.mean((filtrado[interior] - refratado[interior]) ** 2))
        assert rms_depois < 0.20 * rms_antes

    def test_direcao_positiva_e_negativa(self):
        T, Z = _grade()
        onda_pos = np.sin(2.0 * np.pi * 30.0 * (T - Z / 300.0))  # v = +300 m/s
        onda_neg = np.sin(2.0 * np.pi * 30.0 * (T + Z / 300.0))  # v = -300 m/s
        patch_pos = _patch_de(onda_pos)
        patch_neg = _patch_de(onda_neg)

        so_pos = fk_filter(patch_pos, 100.0, 1000.0, direction="positive").data
        rejeita_pos = fk_filter(patch_pos, 100.0, 1000.0, direction="negative").data
        so_neg = fk_filter(patch_neg, 100.0, 1000.0, direction="negative").data
        rejeita_neg = fk_filter(patch_neg, 100.0, 1000.0, direction="positive").data

        interior = (slice(50, -50), slice(15, -15))
        assert np.sqrt(np.mean((so_pos[interior] - onda_pos[interior]) ** 2)) < 0.15
        assert np.sqrt(np.mean(rejeita_pos[interior] ** 2)) < 0.15
        assert np.sqrt(np.mean((so_neg[interior] - onda_neg[interior]) ** 2)) < 0.15
        assert np.sqrt(np.mean(rejeita_neg[interior] ** 2)) < 0.15

    def test_nao_introduz_notches_periodicos_como_filtro_de_gauge(self):
        rng = np.random.default_rng(7)
        painel = rng.normal(0.0, 1.0, (512, 256))
        filtrado_fk = fk_filter(_patch_de(painel), 10.0, 100000.0, velocity_taper_ms=5.0).data
        filtrado_gl = mse_gauge_sinc_d(painel, 1.0, 10.0)

        esp_fk = np.mean(np.abs(np.fft.rfft(filtrado_fk, axis=1)) ** 2, axis=0)
        esp_gl = np.mean(np.abs(np.fft.rfft(filtrado_gl, axis=1)) ** 2, axis=0)
        # Nulos do boxcar de largura 10 canais caem nos bins múltiplos de 256/10 = 25.6.
        bins_nulos = [26, 51, 77, 102, 128]
        piso_fk = float(np.min(esp_fk[bins_nulos]))
        piso_gl = float(np.min(esp_gl[bins_nulos]))
        assert piso_fk > 50.0 * piso_gl

    def test_taper_suave_limita_overshoot(self):
        T, Z = _grade(256, 128)
        pulso = np.exp(-0.5 * ((Z - 64.0) / 1.5) ** 2) * np.sin(2.0 * np.pi * 30.0 * T)
        filtrado = fk_filter(_patch_de(pulso), 100.0, 1500.0, velocity_taper_ms=80.0).data
        assert np.all(np.isfinite(filtrado))
        assert np.max(np.abs(filtrado)) <= 1.5 * np.max(np.abs(pulso))


class TestContratosFkFilter:
    def test_fallback_metadata_cpp_e_alias(self):
        T, Z = _grade(128, 64)
        painel = np.sin(2.0 * np.pi * 20.0 * (T - Z / 200.0))
        das = DASData(n_times=128, n_channels=64)
        np.array(das, copy=False)[:, :] = painel
        das.metadata.sampling_rate_hz = 1000.0
        das.metadata.spatial_resolution_m = 1.0
        out = fk_filter_d_das(das, 50.0, 1000.0)
        assert out.shape == (128, 64)
        out_alias = dip_velocity_filter_d(das, 50.0, 1000.0)
        np.testing.assert_allclose(out, out_alias)

    def test_sanitiza_nan_inf(self):
        T, Z = _grade(64, 32)
        painel = np.sin(2.0 * np.pi * 20.0 * (T - Z / 200.0))
        painel[10, 5] = np.nan
        painel[20, 8] = np.inf
        out = fk_filter(_patch_de(painel), 50.0, 1000.0).data
        assert np.all(np.isfinite(out))

    def test_wrapper_preserva_coords_dims_e_attrs(self):
        T, Z = _grade(64, 32)
        patch = _patch_de(np.sin(2.0 * np.pi * 20.0 * (T - Z / 200.0)), dt_s=0.002, dx_m=2.0)
        out = dip_velocity_filter(patch, 50.0, 1000.0)
        assert out.shape == patch.shape
        assert out.well_id == "W-FK"
        assert out.dims == patch.dims
        assert out.attrs.time_step == patch.attrs.time_step
        assert out.attrs.distance_step == 2.0
        assert np.allclose(out.data, fk_filter(patch, 50.0, 1000.0).data)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"v_min": -1.0},
            {"v_min": 100.0, "v_max": 50.0},
            {"v_min": 100.0, "v_max": float("nan")},
            {"v_min": 100.0, "sampling_rate_hz": 0.0},
            {"v_min": 100.0, "channel_spacing_m": -1.0},
            {"v_min": 100.0, "direction": "diagonal"},
            {"v_min": 100.0, "velocity_taper_ms": -5.0},
        ],
    )
    def test_validacao_de_argumentos(self, kwargs):
        patch = _patch_de(np.zeros((64, 32)))
        with pytest.raises(ValueError):
            fk_filter(patch, **kwargs)

    def test_painel_pequeno_rejeitado_cpp(self):
        das = DASData(n_times=2, n_channels=32)
        with pytest.raises(ValueError):
            fk_filter_d_das(das, 10.0, 100.0, 1000.0, 1.0)

    def test_calibracao_lua_fk_filter(self):
        pytest.importorskip("lupa")
        from alakoro.processing.calibration import aplica_calibracao, carrega_calibracao_lua

        cal = carrega_calibracao_lua("examples/calibracao_edge_reduction.lua")
        fk = FKFilter()
        aplicados = aplica_calibracao(fk, cal["fk_filter"])
        assert aplicados["v_min"] == 100.0
        assert aplicados["v_max"] == 1500.0
        assert fk.direction == "both"

        T, Z = _grade(128, 64)
        refratado = np.sin(2.0 * np.pi * 30.0 * (T - Z / 300.0))
        patch = _patch_de(refratado + 0.5 * np.sin(2.0 * np.pi * 30.0 * (T - Z / 30.0)))
        out = fk.apply(patch)
        assert out.shape == patch.shape


class TestAjusteFftNaoPotenciaDeDois:
    def test_magnitude_e_psd_sem_overshoot_para_nao_potencia_de_2(self):
        rng = np.random.default_rng(3)
        dados = rng.normal(0.0, 1.0, (100, 4))
        das = DASData(n_times=100, n_channels=4)
        np.array(das, copy=False)[:, :] = dados
        esp = magnitude_spectrum_d_das(das)
        # n_fft = bit_ceil(100) = 128 -> 65 bins/canal (antes do ajuste usava 256 -> 129 bins/canal).
        assert esp.size == (128 // 2 + 1) * 4
        pot = psd_d_das(das, 1000.0)
        assert pot.size == 65 * 4
        assert np.all(pot >= 0.0)

    def test_potencia_de_2_permanece_inalterada(self):
        das = DASData(n_times=256, n_channels=4)
        assert magnitude_spectrum_d_das(das).size == 129 * 4
