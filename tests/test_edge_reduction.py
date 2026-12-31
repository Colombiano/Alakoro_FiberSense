"""
Alakoro FiberSense — Testes do pipeline de redução edge DAS (CL-14 / J-01).

Cobre a decimação anti-aliasing zero-phase em C++20, o isolamento espectral por
bandas STFT, o cálculo do fator de redução nos metadados, a detecção STA/LTA com
máscara de canais mortos, a guarda de Nyquist pós-decimação e a calibração Lua.
"""

import numpy as np
import pytest

from alakoro_core import DASData, das_reduction_d_das
from alakoro.io.alakoro_spool import AlakoroPatch
from alakoro.processing import DASReductionPipeline, das_reduction_pipeline


def _patch_de(dados: np.ndarray, fs_hz: float = 1000.0) -> AlakoroPatch:
    from dascore import Patch
    from dascore.core.attrs import PatchAttrs

    n_t, n_z = dados.shape
    dt_s = 1.0 / fs_hz
    attrs = PatchAttrs(
        data_category="das", data_units="1/s", time_step=np.timedelta64(int(round(dt_s * 1e9)), "ns"), distance_step=1.0
    )
    patch = Patch(
        data=dados,
        coords={
            "time": (np.arange(n_t) * dt_s * 1e9).astype("timedelta64[ns]"),
            "distance": np.arange(n_z, dtype=float),
        },
        dims=("time", "distance"),
        attrs=attrs,
    )
    return AlakoroPatch(patch, well_id="W-EDGE", modality="das")


class TestDecimacaoZeroPhase:
    def test_anti_aliasing_e_preservacao_de_fase(self):
        fs = 1000.0
        n_t = 4000
        t = np.arange(n_t) / fs
        # 10 Hz (dentro da banda pós-decimação de 50 Hz) + 200 Hz (fora; aliasaria em 0 Hz).
        sinal = np.sin(2.0 * np.pi * 10.0 * t) + 0.8 * np.sin(2.0 * np.pi * 200.0 * t)
        dados = sinal[:, None] * np.ones((1, 16))
        das = DASData(n_times=n_t, n_channels=16)
        np.array(das, copy=False)[:, :] = dados

        bruto = das_reduction_d_das(das, [(0.0, 40.0)], 10, 256, 128, 256, fs)
        quick = bruto["quicklook"]
        assert quick.shape == (400, 16)

        ref_10 = np.sin(2.0 * np.pi * 10.0 * t[::10])
        interior = slice(30, -30)
        # Sem atraso de fase: correlação quase perfeita com o tom de 10 Hz no instante decimado.
        corr = np.corrcoef(quick[interior, 0], ref_10[interior])[0, 1]
        assert corr > 0.98
        # O tom de 200 Hz (amplitude 0.8) é fortemente atenuado antes de subamostrar.
        residuo = quick[interior, 0] - ref_10[interior]
        assert np.sqrt(np.mean(residuo**2)) < 0.05

    def test_fator_1_preserva_sinal(self):
        dados = np.random.default_rng(0).normal(0.0, 1.0, (128, 8))
        das = DASData(n_times=128, n_channels=8)
        np.array(das, copy=False)[:, :] = dados
        bruto = das_reduction_d_das(das, [(0.0, 100.0)], 1, 64, 32, 64, 1000.0)
        np.testing.assert_allclose(bruto["quicklook"], dados)


class TestIsolamentoEspectralEMetadados:
    def test_tons_concentram_energia_em_suas_bandas(self):
        fs = 1000.0
        n_t = 16384  # 16,384 s -> df = 0,0625 Hz com janela de 16 s
        t = np.arange(n_t) / fs
        freqs = [0.5, 5.0, 50.0, 200.0]
        dados = np.column_stack([np.sin(2.0 * np.pi * f * t) for f in freqs])
        pipe = DASReductionPipeline(
            bands_hz=[(0.0, 1.0), (1.0, 10.0), (10.0, 100.0), (100.0, 500.0)],
            decimation_factor=1,
            window_s=16.0,
            hop_s=8.0,
            sta_lta_window_s=None,
        )
        res = pipe.process(_patch_de(dados, fs))
        cubo = res["energy_cube"]
        assert cubo.shape == (4, 1, 4)
        for ch in range(4):
            banda_dominante = int(np.argmax(cubo[:, 0, ch]))
            assert banda_dominante == ch, f"Canal {ch} ({freqs[ch]} Hz) caiu na banda {banda_dominante}"

    def test_metadados_de_reducao_e_quicklook_consistentes(self):
        fs = 500.0
        rng = np.random.default_rng(5)
        dados = rng.normal(0.0, 1.0, (5000, 80))
        pipe = DASReductionPipeline(
            bands_hz=[(0.0, 1.0), (1.0, 5.0), (5.0, 15.0), (15.0, 24.0)],
            decimation_factor=10,
            window_s=2.0,
            hop_s=1.0,
            sta_lta_window_s=None,
        )
        res = pipe.process(_patch_de(dados, fs))
        meta = res["metadata"]
        cubo = res["energy_cube"]
        quick = res["quicklook"]

        assert cubo.shape == (4, 9, 80)
        assert quick.shape == (500, 80)
        assert meta["original_samples"] == 5000 * 80
        assert meta["output_samples"] == cubo.size + quick.data.size
        assert meta["sample_reduction_factor"] == pytest.approx(meta["original_samples"] / meta["output_samples"])
        assert meta["sample_reduction_factor"] > 5.0
        assert meta["reduction_factor_total"] == pytest.approx(meta["original_bytes"] / meta["output_bytes"])
        assert float(quick.attrs.time_step / np.timedelta64(1, "s")) == pytest.approx(10.0 / fs)
        assert len(quick.patch.coords.get_array("time")) == 500
        assert quick.well_id == "W-EDGE"

    def test_eventos_sta_lta_ignoram_canal_morto(self):
        fs = 200.0
        n_t = 4000  # 20 s
        dados = np.random.default_rng(9).normal(0.0, 0.1, (n_t, 12))
        dados[1000:1040, 3] += 8.0  # burst em t = 5,0 s no canal 3
        dados[:, 7] = 0.0  # canal morto
        pipe = DASReductionPipeline(
            bands_hz=[(0.0, 20.0), (20.0, 40.0)],
            decimation_factor=2,
            window_s=2.0,
            hop_s=1.0,
            sta_lta_window_s=(0.2, 2.0),
            sta_lta_threshold=3.5,
        )
        res = pipe.process(_patch_de(dados, fs))
        assert bool(res["quality_flags"]["dead_channel_mask"][7]) is True
        assert int(res["quality_flags"]["dead_channel_mask"].sum()) == 1
        canais_eventos = {ev["channel"] for ev in res["events"]}
        assert 3 in canais_eventos
        assert 7 not in canais_eventos
        ev3 = [ev for ev in res["events"] if ev["channel"] == 3][0]
        assert abs(ev3["time_s"] - 5.0) < 0.3


class TestValidacaoELua:
    def test_guarda_de_nyquist_pos_decimacao(self):
        pipe = DASReductionPipeline(bands_hz=[(0.0, 400.0)], decimation_factor=10)
        with pytest.raises(ValueError, match="Nyquist"):
            pipe.process(_patch_de(np.zeros((2000, 8)), fs_hz=1000.0))

    def test_banda_acima_do_nyquist_da_aquisicao_rejeitada(self):
        pipe = DASReductionPipeline(bands_hz=[(0.0, 600.0)], decimation_factor=1)
        with pytest.raises(ValueError, match="Nyquist"):
            pipe.process(_patch_de(np.zeros((2000, 8)), fs_hz=1000.0))

    def test_painel_menor_que_janela_rejeitado(self):
        pipe = DASReductionPipeline(bands_hz=[(0.0, 10.0)], decimation_factor=1, window_s=5.0)
        with pytest.raises(ValueError, match="window_s"):
            pipe.process(_patch_de(np.zeros((500, 8)), fs_hz=1000.0))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"decimation_factor": 0},
            {"window_s": 0.0},
            {"hop_s": -1.0},
            {"sta_lta_threshold": 0.0},
            {"bands_hz": []},
            {"bands_hz": [(10.0, 5.0)]},
        ],
    )
    def test_parametros_invalidos(self, kwargs):
        with pytest.raises(ValueError):
            DASReductionPipeline(**kwargs)

    def test_calibracao_lua_reduction_e_funcao_conveniencia(self):
        pytest.importorskip("lupa")
        from alakoro.processing.calibration import aplica_calibracao, carrega_calibracao_lua

        cal = carrega_calibracao_lua("examples/calibracao_edge_reduction.lua")
        pipe = DASReductionPipeline()
        aplicados = aplica_calibracao(pipe, cal["reduction"])
        assert aplicados["decimation_factor"] == 10
        assert pipe.bands_hz == ((0.0, 1.0), (1.0, 10.0), (10.0, 100.0), (100.0, 500.0))

        # fs = 2000 Hz -> decimação 10 dá Nyquist = 100 Hz; ajusta banda superior para 80 Hz.
        pipe.bands_hz = ((0.0, 1.0), (1.0, 10.0), (10.0, 40.0), (40.0, 80.0))
        fs = 2000.0
        dados = np.random.default_rng(1).normal(0.0, 1.0, (4000, 16))
        res = pipe.process(_patch_de(dados, fs))
        assert res["metadata"]["decimation_factor"] == 10
        assert res["quicklook"].shape == (400, 16)

        res_fn = das_reduction_pipeline(
            _patch_de(dados, fs),
            bands_hz=[(0.0, 10.0), (10.0, 80.0)],
            decimation_factor=10,
            window_s=0.5,
            hop_s=0.25,
        )
        assert res_fn["energy_cube"].shape[0] == 2
