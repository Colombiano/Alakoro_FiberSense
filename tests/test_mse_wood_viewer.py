"""
Testes do visualizador Qt MSE para estruturas mistas (alvenaria + madeira).

Cobre construção legada, extração de fissuras de alvenaria/madeira, legenda de
materiais, lista e realces de eventos do motor, alternância do DSS mecânico e
limpeza das marcas. Roda headless com QT_QPA_PLATFORM=offscreen.
"""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")
pytest.importorskip("pyqtgraph")

import pyqtgraph as pg  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QCheckBox, QListWidget  # noqa: E402

from alakoro.mse import (  # noqa: E402
    ConfigAquisicaoMSE,
    GeometriaEstrutura,
    GeradorAssinaturasMSE,
    MotorInferenciaMSE,
    TrechoExposicao,
)
from alakoro.mse.viewer import JanelaVisualizacaoMSE  # noqa: E402
from alakoro.ontology import (  # noqa: E402
    AnomaliaTermicaEvento,
    DanoModalEvento,
    EventoAcusticoFissura,
)


@pytest.fixture
def geom_mista():
    return GeometriaEstrutura(
        comprimento_fibra_m=60.0,
        trechos=[
            TrechoExposicao(0.0, 25.0, 1.0, material="tijolo"),
            TrechoExposicao(25.0, 60.0, 0.4, material="madeira_tropical", orientacao="longitudinal"),
        ],
    )


@pytest.fixture
def cenario_misto(geom_mista):
    acq = ConfigAquisicaoMSE(n_posicoes=120, passo_espacial_m=0.5,
                             duracao_s=3600.0, fs_das_hz=500.0)
    gerador = GeradorAssinaturasMSE(geom_mista, acq, seed=7)
    res = gerador.cenario_igreja_colonial_mista(
        posicao_fissura_alvenaria_m=12.0,
        posicao_fissura_madeira_m=45.0,
        duracao_janela_das_s=2.0,
    )
    motor = MotorInferenciaMSE(geometria=geom_mista, acq=acq)
    eventos = motor.inferir(
        dts=res["dts"], dss=res["dss"], das=res["das"],
        fs_das_hz=acq.fs_das_hz, fs_dss_hz=acq.fs_dss_hz,
        ur_pct=res["parameters"]["ur_pct"],
    )
    return gerador, res, eventos


def test_construcao_legada_inalterada(qtbot):
    acq = ConfigAquisicaoMSE(n_posicoes=60, passo_espacial_m=1.0,
                             duracao_s=3600.0, fs_das_hz=500.0)
    gerador = GeradorAssinaturasMSE(GeometriaEstrutura(comprimento_fibra_m=60.0), acq, seed=7)
    res = gerador.cenario_fissura_multimodal(30.0, n_eventos_das=3, duracao_janela_das_s=1.0)

    janela = JanelaVisualizacaoMSE(res, posicoes_fissura_m=[30.0],
                                   eixo_espacial_m=gerador.posicoes)
    qtbot.addWidget(janela)
    janela.show()

    assert janela.viewer_dts.plot_item.titleLabel.text == "Temperatura (DTS)"
    assert janela.viewer_dss.plot_item.titleLabel.text == "Deformação (DSS)"
    assert janela.viewer_das.plot_item.titleLabel.text == "Acústica (DAS)"
    assert "30.0 m" in janela.legenda.text()
    assert "Materiais:" not in janela.legenda.text()

    assert isinstance(janela.check_mecanico, QCheckBox)
    assert not janela.check_mecanico.isEnabled()
    assert not janela.check_mecanico.isChecked()
    assert isinstance(janela.lista_eventos, QListWidget)
    assert janela.lista_eventos.count() == 1
    assert "Nenhum evento informado" in janela.lista_eventos.item(0).text()

    for viewer in janela.viewers().values():
        assert len(viewer._linhas_mse) == 1
        assert viewer._linhas_eventos_mse == []
        assert viewer._faixas_material_mse == []

    janela_posicional = JanelaVisualizacaoMSE(res, [30.0], gerador.posicoes)
    qtbot.addWidget(janela_posicional)
    assert "30.0 m" in janela_posicional.legenda.text()


def test_cenario_misto_extrai_ambas_fissuras_e_legenda_materiais(qtbot, cenario_misto):
    gerador, res, _ = cenario_misto
    janela = JanelaVisualizacaoMSE(res, eixo_espacial_m=gerador.posicoes,
                                   geometria=gerador.geometria)
    qtbot.addWidget(janela)

    texto_legenda = janela.legenda.text()
    assert "12.0 m" in texto_legenda
    assert "45.0 m" in texto_legenda
    assert "Materiais:" in texto_legenda
    assert "0–25 m Tijolo" in texto_legenda
    assert "25–60 m Madeira tropical" in texto_legenda

    idx_alv = int(np.argmin(np.abs(gerador.posicoes - 12.0)))
    idx_mad = int(np.argmin(np.abs(gerador.posicoes - 45.0)))
    idx_ini_mad = int(np.argmin(np.abs(gerador.posicoes - 25.0)))
    idx_fim_mad = int(np.argmin(np.abs(gerador.posicoes - 60.0)))

    for viewer in janela.viewers().values():
        assert len(viewer._linhas_mse) == 2
        ys = sorted(linha.pos().y() for linha in viewer._linhas_mse)
        assert ys[0] == pytest.approx(idx_alv, abs=1.0)
        assert ys[1] == pytest.approx(idx_mad, abs=1.0)

        assert len(viewer._faixas_material_mse) == 1
        faixa = viewer._faixas_material_mse[0]
        assert isinstance(faixa, pg.LinearRegionItem)
        assert faixa.orientation == pg.LinearRegionItem.Horizontal
        r0, r1 = faixa.getRegion()
        assert r0 == pytest.approx(idx_ini_mad, abs=1.0)
        assert r1 == pytest.approx(idx_fim_mad, abs=1.0)
        assert faixa in viewer.plot_item.items


def test_extracao_parametros_mistos_sem_geometria_e_aliases_madeira(qtbot, cenario_misto):
    _, res, _ = cenario_misto
    janela = JanelaVisualizacaoMSE(res)
    qtbot.addWidget(janela)
    assert "12.0 m" in janela.legenda.text()
    assert "45.0 m" in janela.legenda.text()
    assert "Fissuras: —" not in janela.legenda.text()

    for alias in ("madeira", "madeira_conifera", "madeira_tropical", "cedro", "ipê"):
        assert JanelaVisualizacaoMSE._eh_madeira(alias)
    assert not JanelaVisualizacaoMSE._eh_madeira("tijolo")
    assert not JanelaVisualizacaoMSE._eh_madeira("pedra")
    assert not JanelaVisualizacaoMSE._eh_madeira(None)


def test_lista_eventos_popula_eventos_reais_do_motor(qtbot, cenario_misto):
    gerador, res, eventos = cenario_misto
    assert eventos, "O cenário misto deve gerar eventos reais no motor"
    eventos_com_corr = [ev for ev in eventos if ev.correlation_id]
    assert eventos_com_corr, "A fusão multimodal deve atribuir correlation_id"

    extras = [
        EventoAcusticoFissura(posicao_m=45.0, energia=120.0, confidence=0.85,
                              correlation_id="abcdef1234567890"),
        DanoModalEvento(frequencia_hz=2.1, variacao_relativa_pct=-2.5,
                        posicao_m=45.0, confidence=0.80),
        AnomaliaTermicaEvento(posicao_m=12.0, offset_k=3.0, confidence=0.75),
        DanoModalEvento(frequencia_hz=2.0, variacao_relativa_pct=-1.5, confidence=0.70),
    ]
    todos = list(eventos) + extras
    janela = JanelaVisualizacaoMSE(res, eixo_espacial_m=gerador.posicoes,
                                   geometria=gerador.geometria, eventos=todos)
    qtbot.addWidget(janela)

    assert janela.lista_eventos.count() == len(todos)
    textos = [janela.lista_eventos.item(i).text() for i in range(janela.lista_eventos.count())]
    for ev in eventos_com_corr:
        assert any(ev.correlation_id[:8] in t for t in textos)
    assert any("abcdef12" in t and "abcdef123" not in t for t in textos)
    assert any("Propagação de Fissura" in t and "PropagacaoFissuraEvento" in t for t in textos)
    assert any("Emissão Acústica de Fissura" in t for t in textos)
    assert any("Dano Modal" in t for t in textos)
    assert all("conf=" in t for t in textos)

    # Evento sem posição (último DanoModalEvento) fica na lista, mas não vira linha espacial.
    for viewer in janela.viewers().values():
        assert len(viewer._linhas_eventos_mse) == len(todos) - 1
        assert len(viewer._linhas_mse) == 2
        estilos = {linha.pen.style() for linha in viewer._linhas_eventos_mse}
        assert estilos == {Qt.PenStyle.DotLine}
        cores = {linha.pen.color().name() for linha in viewer._linhas_eventos_mse}
        assert len(cores) >= 3


def test_alternar_check_mecanico_troca_dados_dss(qtbot, cenario_misto):
    gerador, res, _ = cenario_misto
    mecanico_esperado = res["parameters"]["componentes_dss"]["mecanico_ue"]

    janela = JanelaVisualizacaoMSE(res, eixo_espacial_m=gerador.posicoes,
                                   geometria=gerador.geometria)
    qtbot.addWidget(janela)
    janela.show()

    assert janela.check_mecanico.isVisible()
    assert janela.check_mecanico.isEnabled()
    assert not janela.check_mecanico.isChecked()
    np.testing.assert_allclose(janela.viewer_dss._data, res["dss"])
    assert janela.viewer_dss.plot_item.titleLabel.text == "Deformação (DSS)"

    janela.check_mecanico.click()
    assert janela.check_mecanico.isChecked()
    np.testing.assert_allclose(janela.viewer_dss._data, mecanico_esperado)
    assert janela.viewer_dss.plot_item.titleLabel.text == "Deformação Mecânica (DSS − T − UR)"
    assert len(janela.viewer_dss._linhas_mse) == 2

    janela.check_mecanico.click()
    assert not janela.check_mecanico.isChecked()
    np.testing.assert_allclose(janela.viewer_dss._data, res["dss"])
    assert janela.viewer_dss.plot_item.titleLabel.text == "Deformação (DSS)"

    janela_mec = JanelaVisualizacaoMSE(res, eixo_espacial_m=gerador.posicoes,
                                       geometria=gerador.geometria, mostrar_mecanico=True)
    qtbot.addWidget(janela_mec)
    assert janela_mec.check_mecanico.isChecked()
    np.testing.assert_allclose(janela_mec.viewer_dss._data, mecanico_esperado)


def test_check_mecanico_calcula_decomposicao_quando_so_ha_ur(qtbot, cenario_misto):
    gerador, res, _ = cenario_misto
    params = {k: v for k, v in res["parameters"].items() if k != "componentes_dss"}
    res_sem_comp = dict(res, parameters=params)

    janela = JanelaVisualizacaoMSE(res_sem_comp, eixo_espacial_m=gerador.posicoes,
                                   geometria=gerador.geometria)
    qtbot.addWidget(janela)
    assert janela.check_mecanico.isEnabled()

    esperado = MotorInferenciaMSE(geometria=gerador.geometria).decompoe_dss(
        res["dss"], dts=res["dts"], ur_pct=params["ur_pct"], fs_dss_hz=params["fs_dss_hz"]
    ).mecanico_ue
    janela.check_mecanico.setChecked(True)
    np.testing.assert_allclose(janela.viewer_dss._data, esperado)


def test_atualizar_resultado_atualiza_eventos_geometria_e_mecanico(qtbot, cenario_misto):
    gerador, res, eventos = cenario_misto
    janela = JanelaVisualizacaoMSE()
    qtbot.addWidget(janela)
    assert janela.lista_eventos.item(0).text() == "Nenhum evento informado"
    assert not janela.check_mecanico.isEnabled()

    janela.atualizar_resultado(res, eventos=eventos, geometria=gerador.geometria)
    assert janela.lista_eventos.count() == len(eventos)
    assert janela.check_mecanico.isEnabled()
    assert "Madeira tropical" in janela.legenda.text()
    assert len(janela.viewer_dss._linhas_eventos_mse) == len(eventos)
    assert len(janela.viewer_dss._faixas_material_mse) == 1

    so_dts = {
        "dts": res["dts"],
        "dss": None,
        "das": None,
        "parameters": {"posicao_fissura_alvenaria_m": 12.0},
    }
    geom_alv = GeometriaEstrutura(
        comprimento_fibra_m=60.0,
        trechos=[TrechoExposicao(0.0, 60.0, 1.0, material="tijolo")],
    )
    janela.atualizar_resultado(so_dts, eventos=[], geometria=geom_alv)
    assert janela.lista_eventos.count() == 1
    assert "Nenhum evento informado" in janela.lista_eventos.item(0).text()
    assert not janela.check_mecanico.isEnabled()
    assert not janela.check_mecanico.isChecked()
    assert janela.viewer_dss._data is None
    assert janela.viewer_dss._linhas_eventos_mse == []
    assert janela.viewer_dss._faixas_material_mse == []
    assert len(janela.viewer_dts._linhas_mse) == 1
    assert janela.viewer_dts._faixas_material_mse == []
    assert "Madeira" not in janela.legenda.text()


def test_remover_marcas_limpa_eventos_e_materiais_sem_erro(qtbot, cenario_misto):
    gerador, res, eventos = cenario_misto
    janela = JanelaVisualizacaoMSE(res, eixo_espacial_m=gerador.posicoes,
                                   geometria=gerador.geometria, eventos=eventos)
    qtbot.addWidget(janela)

    for viewer in janela.viewers().values():
        assert viewer._linhas_mse
        assert viewer._linhas_eventos_mse
        assert viewer._faixas_material_mse
        itens = (list(viewer._linhas_mse)
                 + list(viewer._linhas_eventos_mse)
                 + list(viewer._faixas_material_mse))

        JanelaVisualizacaoMSE._remover_marcas(viewer)
        assert viewer._linhas_mse == []
        assert viewer._linhas_eventos_mse == []
        assert viewer._faixas_material_mse == []
        for item in itens:
            assert item not in viewer.plot_item.items

        JanelaVisualizacaoMSE._remover_marcas(viewer)
        assert viewer._linhas_mse == []

    janela.atualizar_resultado(res, geometria=gerador.geometria, eventos=eventos)
    for viewer in janela.viewers().values():
        assert len(viewer._linhas_mse) == 2
        assert len(viewer._linhas_eventos_mse) == len(eventos)
        assert len(viewer._faixas_material_mse) == 1
