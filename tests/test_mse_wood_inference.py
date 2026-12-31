"""
Alakoro FiberSense — Testes de inferência MSE para madeira e estruturas mistas.

Reproduz os cenários de falha identificados na avaliação para igrejas coloniais:
(A) falso positivo higroscópico em madeira sadia;
(B) falso recalque por creep de fissura em madeira;
(C) falso negativo de emissão acústica localizada numa viga;
(D) falso positivo modal por medição de ruído quando f1 está fora da banda.
"""

import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from alakoro.mse import ConfigAquisicaoMSE, GeometriaEstrutura, MotorInferenciaMSE
from alakoro.mse.signatures import OMEGA_DIURNO_RAD_S
from alakoro.mse.structures import TrechoExposicao
from alakoro.ontology import (
    AberturaFissuraTermicaEvento,
    DanoModalEvento,
    EventoAcusticoFissura,
    PropagacaoFissuraEvento,
    RecalqueEvento,
)


@pytest.fixture
def geom_mista():
    return GeometriaEstrutura(
        comprimento_fibra_m=50.0,
        trechos=[
            TrechoExposicao(0.0, 15.0, 1.0, material="tijolo"),
            TrechoExposicao(15.0, 50.0, 0.4, material="madeira_tropical", orientacao="longitudinal"),
        ],
    )


@pytest.fixture
def acq():
    return ConfigAquisicaoMSE(n_posicoes=200, passo_espacial_m=0.25, duracao_s=86400.0, fs_das_hz=1000.0)


@pytest.fixture
def ciclo_diario(acq):
    t = np.arange(acq.n_amostras_dts) * 60.0
    dts = 22.0 + 8.0 * np.sin(OMEGA_DIURNO_RAD_S * t)[:, None] * np.ones((1, acq.n_posicoes))
    ur = 65.0 + 1.5 * np.sin(OMEGA_DIURNO_RAD_S * t)
    return t, dts, ur


def _dss_base_com_inchamento(rng, dts, z):
    base = 20e-6 * (dts - np.median(dts)) * 1e6 + rng.normal(0.0, 3.0, dts.shape)
    inchamento = (
        180.0
        * np.exp(-0.5 * ((z - 25.0) / 0.6) ** 2)[None, :]
        * np.sin(OMEGA_DIURNO_RAD_S * np.arange(dts.shape[0]) * 60.0)[:, None]
    )
    return base + inchamento


class TestDecomposicaoHigrotermica:
    def test_madeira_sadia_com_inchamento_diario_nao_gera_falso_positivo(self, geom_mista, acq, ciclo_diario):
        t, dts, ur = ciclo_diario
        z = geom_mista.eixo_posicoes(acq.n_posicoes)
        dss = _dss_base_com_inchamento(np.random.default_rng(42), dts, z)
        motor = MotorInferenciaMSE(geometria=geom_mista, acq=acq)

        # Sem UR, a oscilação de 180 µε é ambígua (comportamento de triagem legado).
        assert motor.inferir(dts=dts, dss=dss)
        # Com UR e material de madeira, a higroexpansão é removida antes das regras.
        eventos = motor.inferir(dts=dts, dss=dss, ur_pct=ur)
        assert eventos == []

    def test_beta_fixo_com_tau_coerente_remove_higroexpansao(self, geom_mista, acq, ciclo_diario):
        t, dts, ur = ciclo_diario
        z = geom_mista.eixo_posicoes(acq.n_posicoes)
        motor = MotorInferenciaMSE(geometria=geom_mista, acq=acq)
        dss = _dss_base_com_inchamento(np.random.default_rng(1), dts, z)
        dec = motor.decompoe_dss(dss, dts=dts, ur_pct=ur, beta_ue_rh=120.0, tau_higro_s=0.0)
        residuo_pico = dec.mecanico_ue[:, 100] - np.median(dec.mecanico_ue[:, 100])
        assert np.max(np.abs(residuo_pico)) < 15.0
        assert motor.inferir(dts=dts, dss=dss, ur_pct=ur, beta_ue_rh=120.0, tau_higro_s=0.0) == []

    def test_fissura_real_em_viga_detectada_sem_falso_recalque(self, geom_mista, acq, ciclo_diario):
        t, dts, ur = ciclo_diario
        z = geom_mista.eixo_posicoes(acq.n_posicoes)
        dss = _dss_base_com_inchamento(np.random.default_rng(42), dts, z)
        dss = dss + (2500.0 + 8.0 * (t / 86400.0))[:, None] * np.exp(-0.5 * ((z - 35.0) / 0.15) ** 2)[None, :]
        motor = MotorInferenciaMSE(geometria=geom_mista, acq=acq)
        eventos = motor.inferir(dts=dts, dss=dss, ur_pct=ur)

        fissuras = [e for e in eventos if isinstance(e, PropagacaoFissuraEvento)]
        assert len(fissuras) == 1
        assert abs(fissuras[0].posicao_fissura_m - 35.0) < 1.0
        assert 5.0 < fissuras[0].taxa_ue_dia < 15.0
        assert not [e for e in eventos if isinstance(e, RecalqueEvento)]

    def test_recalque_real_em_alvenaria_mista_continua_detectado(self, geom_mista, acq):
        t = np.arange(acq.n_amostras_dts) * 60.0
        z = geom_mista.eixo_posicoes(acq.n_posicoes)
        dss = np.random.default_rng(2).normal(0.0, 1.0, (t.size, z.size))
        # Recalque real de 6 µε/dia concentrado na alvenaria (x < 12 m).
        taxa_alv = 6.0 * np.exp(-0.5 * ((z - 5.0) / 4.0) ** 2)
        dss += (t / 86400.0)[:, None] * taxa_alv[None, :]
        motor = MotorInferenciaMSE(geometria=geom_mista, acq=acq)
        recalques = [e for e in motor.inferir(dss=dss) if isinstance(e, RecalqueEvento)]
        assert recalques
        assert all(e.posicao_m < 15.0 for e in recalques)

    def test_abertura_termica_madeira_transversal_aceita_cte_ampliado(self, acq):
        t = np.arange(acq.n_amostras_dts) * 60.0
        dts = 22.0 + 10.0 * np.sin(OMEGA_DIURNO_RAD_S * t)[:, None] * np.ones((1, acq.n_posicoes))
        dss = np.zeros_like(dts)
        # Abertura térmica com CTE transversal de cedro (~33 µε/K > teto de alvenaria 12 µε/K).
        dss[:, 98:103] = 1500.0 + 33.0 * (dts[:, 98:103] - 22.0)
        geom = GeometriaEstrutura(
            comprimento_fibra_m=50.0,
            trechos=[TrechoExposicao(0.0, 50.0, 0.3, material="madeira_conifera", orientacao="transversal")],
        )
        motor = MotorInferenciaMSE(geometria=geom, acq=acq)
        eventos = motor.inferir(dts=dts, dss=dss, material="madeira_conifera", orientacao="transversal")
        assert [e for e in eventos if isinstance(e, AberturaFissuraTermicaEvento)]

    def test_ur_com_shape_incompativel_rejeitada(self, geom_mista, acq, ciclo_diario):
        _, dts, _ = ciclo_diario
        motor = MotorInferenciaMSE(geometria=geom_mista, acq=acq)
        with pytest.raises(ValueError, match="ur_pct"):
            motor.inferir(dss=np.zeros_like(dts), ur_pct=np.zeros((dts.shape[0], 50)))
        with pytest.raises(ValueError, match="ur_pct"):
            motor.inferir(dss=np.zeros_like(dts), ur_pct=np.zeros((10, 10, 10)))


class TestEmissaoAcusticaMadeira:
    @staticmethod
    def _das_localizado(seed=42):
        rng = np.random.default_rng(seed)
        z = np.linspace(0.0, 50.0, 200)
        t = np.arange(60000) / 1000.0
        das = rng.normal(0.0, 0.5, (t.size, z.size))
        sos = butter(4, [80, 350], btype="bandpass", fs=1000.0, output="sos")
        burst = sosfiltfilt(sos, rng.normal(0.0, 1.0, t.size)) * 40.0
        perfil = np.exp(-0.5 * ((z - 25.0) / 0.5) ** 2)[None, :]
        for tc in (10.0, 30.0, 45.0):
            idx = (t >= tc) & (t <= tc + 0.08)
            das[idx, :] += burst[idx][:, None] * perfil
        return das

    def test_janela_local_detecta_evento_que_media_global_dilui(self, geom_mista, acq):
        das = self._das_localizado()
        motor = MotorInferenciaMSE(geometria=geom_mista, acq=acq)
        assert motor.inferir(das=das, fs_das_hz=1000.0) == []

        motor.JANELA_ESPACIAL_AE_M = 1.0
        acusticos = [e for e in motor.inferir(das=das, fs_das_hz=1000.0) if isinstance(e, EventoAcusticoFissura)]
        assert len(acusticos) == 3
        assert all(abs(e.posicao_m - 25.0) < 1.5 for e in acusticos)

    def test_janela_local_com_ruido_puro_nao_dispara(self, geom_mista, acq):
        das = np.random.default_rng(7).normal(0.0, 0.5, (60000, 200))
        motor = MotorInferenciaMSE(geometria=geom_mista, acq=acq)
        motor.JANELA_ESPACIAL_AE_M = 1.0
        motor.FILTRAR_BANDA_DAS = True
        assert motor.inferir(das=das, fs_das_hz=1000.0) == []


class TestDanoModalMadeira:
    @staticmethod
    def _das_modal(f1=0.4, deriva=0.97, n_z=200, seed=0):
        fs = 1000.0
        n_d = 200_000
        td = np.arange(n_d) / fs
        das = np.random.default_rng(seed).normal(0.0, 0.2, (n_d, n_z))
        if f1 is not None:
            osc = np.concatenate(
                [
                    np.sin(2.0 * np.pi * f1 * td[: n_d // 3]),
                    np.sin(2.0 * np.pi * f1 * td[n_d // 3 : 2 * n_d // 3]),  # noqa: E203
                    np.sin(2.0 * np.pi * (f1 * deriva) * td[2 * n_d // 3 :]),  # noqa: E203
                ]
            )
            das[:, 90:111] += osc[:, None] * 3.0
        return das

    def test_modo_fora_da_banda_nao_gera_falso_positivo_de_ruido(self, geom_mista, acq):
        motor = MotorInferenciaMSE(geometria=geom_mista, acq=acq)
        motor.JANELA_MODAL_M = (20.0, 30.0)
        for seed in range(3):
            das = self._das_modal(f1=0.4, seed=seed)  # 0.4 Hz < 0.5 Hz da banda legada
            assert motor.inferir(das=das, fs_das_hz=1000.0) == []

    def test_modo_lento_de_torre_detectado_em_banda_ampliada(self, geom_mista, acq):
        motor = MotorInferenciaMSE(geometria=geom_mista, acq=acq)
        motor.FAIXA_MODAL_HZ = (0.2, 35.0)
        motor.JANELA_MODAL_M = (20.0, 30.0)
        danos = [
            e for e in motor.inferir(das=self._das_modal(f1=0.4), fs_das_hz=1000.0) if isinstance(e, DanoModalEvento)
        ]
        assert len(danos) == 1
        assert danos[0].variacao_relativa_pct == pytest.approx(-3.0, abs=0.3)
        assert 0.35 < danos[0].frequencia_hz < 0.42
        assert danos[0].posicao_m == pytest.approx(25.0)
        assert danos[0].snr_pico_db >= motor.SNR_MIN_PICO_MODAL_DB
        assert danos[0].fwhm_hz > 0.0

    def test_ruido_puro_em_banda_ampliada_nao_gera_dano(self, geom_mista, acq):
        motor = MotorInferenciaMSE(geometria=geom_mista, acq=acq)
        motor.FAIXA_MODAL_HZ = (0.2, 35.0)
        motor.JANELA_MODAL_M = (20.0, 30.0)
        assert motor.inferir(das=self._das_modal(f1=None), fs_das_hz=1000.0) == []

    def test_dano_modal_participa_da_fusao_espacial(self, geom_mista, acq):
        t = np.arange(acq.n_amostras_dts) * 60.0
        z = geom_mista.eixo_posicoes(acq.n_posicoes)
        dss = np.zeros((t.size, z.size))
        dss[:, 98:103] = 2000.0
        dss[:, 40:45] = 1800.0  # fissura próxima da torre (10–11 m), longe do modo
        das = self._das_modal(f1=2.0)
        motor = MotorInferenciaMSE(geometria=geom_mista, acq=acq)
        motor.FAIXA_MODAL_HZ = (0.2, 35.0)
        motor.JANELA_MODAL_M = (20.0, 30.0)
        eventos = motor.inferir(dss=dss, das=das, fs_das_hz=1000.0)
        danos = [e for e in eventos if isinstance(e, DanoModalEvento)]
        fissuras = [e for e in eventos if isinstance(e, PropagacaoFissuraEvento)]
        assert danos and danos[0].correlation_id
        corroboradas = [e for e in fissuras if e.correlation_id == danos[0].correlation_id]
        assert corroboradas and corroboradas[0].confidence >= 0.9
        distantes = [e for e in fissuras if e.correlation_id != danos[0].correlation_id]
        assert distantes
