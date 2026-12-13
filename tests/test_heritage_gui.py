"""
Testes da janela de planejamento heritage (etapa 3 — GUI).

Cobrem o fluxo completo da `JanelaPlanejamentoHeritage` usando apenas os
métodos internos (sem QFileDialog): carregar ortofoto sintética (PIL, fundo
claro com risco escuro), detectar fissuras, definir origem/destino por clique
simulado, planejar, exportar GeoJSON e gerar o cenário Lua do módulo MSE.

Roda headless: QT_QPA_PLATFORM=offscreen (padrão de tests/test_gui.py).
"""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json

import numpy as np
import pytest
from PIL import Image

try:
    from PySide6.QtWidgets import QMessageBox

    from alakoro.gui.heritage_planning import JanelaPlanejamentoHeritage

    _QT_DISPONIVEL = True
except ImportError:
    _QT_DISPONIVEL = False

pytestmark = pytest.mark.skipif(not _QT_DISPONIVEL, reason="PySide6/pyqtgraph não instalados")

GSD = 0.01  # m/px da ortofoto sintética


@pytest.fixture
def ortofoto_caminho(tmp_path):
    """Ortofoto sintética: fundo claro com risco escuro vertical de 2 px."""
    img = np.full((120, 160), 235, dtype=np.uint8)
    img[10:110, 79:81] = 30
    caminho = tmp_path / "ortofoto.png"
    Image.fromarray(img).save(caminho)
    return caminho


@pytest.fixture
def termal_caminho(tmp_path):
    """Radiometria térmica sintética 16-bit com mancha quente."""
    dn = np.full((120, 160), 30000, dtype=np.uint16)
    dn[40:70, 60:90] = 31234
    caminho = tmp_path / "termal.png"
    Image.fromarray(dn).save(caminho)
    return caminho


@pytest.fixture
def janela(qtbot):
    janela = JanelaPlanejamentoHeritage()
    qtbot.addWidget(janela)
    janela.show()
    return janela


def _detectar(janela, qtbot):
    with qtbot.waitSignal(janela.deteccao_concluida, timeout=30000):
        assert janela._detectar(mostrar_progresso=False) is not None


def _planejar(janela, qtbot, origem=(60, 5), destino=(60, 150)):
    janela._ao_clique_celula(*origem)
    assert janela._origem == origem
    with qtbot.waitSignal(janela.planejamento_concluido, timeout=30000):
        janela._ao_clique_celula(*destino)
    assert janela._destino == destino


def test_janela_abre_e_fecha(qtbot):
    janela = JanelaPlanejamentoHeritage()
    qtbot.addWidget(janela)
    janela.show()
    assert janela.isVisible()
    # Degradação graciosa: sem térmica o overlay fica desabilitado
    assert not janela._check_termal.isEnabled()
    janela.close()
    assert not janela.isVisible()


def test_fluxo_deteccao_e_planejamento(janela, ortofoto_caminho, qtbot):
    info = janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    assert info is not None
    assert janela._cinza is not None and janela._gsd == pytest.approx(GSD)
    assert "0.0100" in janela._rotulo_gsd.text()
    assert janela._botao_detectar.isEnabled()
    assert not janela._botao_planejar.isEnabled()

    _detectar(janela, qtbot)
    assert janela._resultado_deteccao["mascara"].any()
    assert janela._resultado_deteccao["esqueleto"].any()
    assert janela._criticidade is not None
    assert janela._botao_planejar.isEnabled()
    assert janela._check_mascara.isEnabled()
    assert janela._item_esqueleto.isVisible()

    _planejar(janela, qtbot)
    assert len(janela._plano["rota"]) >= 2
    assert janela._plano["comprimento_m"] > 0
    # Legenda (view + painel de camadas) com comprimento em metros e trechos
    assert "m" in janela._view._legenda.text()
    assert "m" in janela._rotulo_rota.text()
    assert "trechos" in janela._rotulo_rota.text()
    assert "m" in janela.statusBar().currentMessage()


def test_clique_sem_deteccao_ignorado(janela, ortofoto_caminho):
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    janela._ao_clique_celula(60, 5)  # não define origem sem criticidade
    assert janela._origem is None


def test_limpar_rota(janela, ortofoto_caminho, qtbot):
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    _detectar(janela, qtbot)
    _planejar(janela, qtbot)
    assert janela._plano is not None and len(janela._view._rota) >= 2

    janela._limpar_rota()
    assert janela._origem is None and janela._destino is None
    assert janela._plano is None and len(janela._view._rota) == 0
    assert janela._rotulo_rota.text() == "Rota / Route: —"

    # Novo ciclo de cliques após limpar: origem redefinida e replanejamento
    _planejar(janela, qtbot, origem=(100, 5), destino=(100, 150))
    assert len(janela._plano["rota"]) >= 2


def test_replaneja_ao_mudar_parametro(janela, ortofoto_caminho, qtbot):
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    _detectar(janela, qtbot)
    _planejar(janela, qtbot)
    plano_antes = janela._plano
    rota_antes = list(janela._plano["rota"])
    # Mudar um peso recombina a criticidade e dispara novo planejamento
    with qtbot.waitSignal(janela.planejamento_concluido, timeout=30000):
        janela._spin_peso_crit.setValue(0.2)
    assert janela._plano is not plano_antes  # plano recalculado
    assert len(janela._plano["rota"]) >= 2
    assert janela._plano["comprimento_m"] > 0
    # Na ortofoto sintética a linha reta é ótima para qualquer peso, mas a
    # rota deve ao menos cobrir origem→destino.
    assert janela._plano["rota"][0] == rota_antes[0]
    assert janela._plano["rota"][-1] == rota_antes[-1]


def test_exportar_geojson(janela, ortofoto_caminho, tmp_path, qtbot):
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    _detectar(janela, qtbot)
    _planejar(janela, qtbot)

    saida = tmp_path / "rota.geojson"
    dados = janela._exportar_geojson(str(saida))
    assert dados is not None and saida.exists()

    lido = json.loads(saida.read_text(encoding="utf-8"))
    assert lido["type"] == "FeatureCollection"
    geometria = lido["features"][0]["geometry"]
    assert geometria["type"] == "LineString"
    assert len(geometria["coordinates"]) >= 2
    assert all(len(ponto) == 2 for ponto in geometria["coordinates"])
    assert lido["crs"]["properties"]["name"] == "local"
    assert lido["features"][0]["properties"]["comprimento_m"] > 0


def test_gerar_cenario_lua(janela, ortofoto_caminho, tmp_path, qtbot, monkeypatch):
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    _detectar(janela, qtbot)
    _planejar(janela, qtbot)

    saida = tmp_path / "cenario.lua"
    codigo = janela._gerar_cenario_lua(str(saida))
    assert codigo is not None and saida.exists()

    texto = saida.read_text(encoding="utf-8")
    assert "geometria" in texto
    assert "trechos" in texto

    pytest.importorskip("lupa")
    from alakoro.mse.cenarios import carrega_cenario_lua

    cenario = carrega_cenario_lua(lua=texto)
    assert "geometria" in cenario
    assert cenario["geometria"]["comprimento_fibra_m"] > 0
    assert len(cenario["geometria"]["trechos"]) >= 1


def test_termica_habilita_overlay_e_criticidade(
    janela, ortofoto_caminho, termal_caminho, qtbot
):
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    _detectar(janela, qtbot)
    assert not janela._check_termal.isEnabled()

    anomalia = janela._carregar_termal(str(termal_caminho))
    assert anomalia is not None and janela._anomalia is not None
    assert janela._check_termal.isEnabled()

    janela._check_termal.setChecked(True)
    assert janela._item_termal.isVisible()
    # Térmica entra na recombinação da criticidade sem quebrar o mapa
    assert janela._criticidade is not None
    assert np.isfinite(janela._criticidade).all()


def test_menu_principal_abre_janela_heritage(qtbot):
    from alakoro.gui.main_window import AlakoroMainWindow

    principal = AlakoroMainWindow()
    qtbot.addWidget(principal)
    principal.show()
    principal._open_heritage_planning()
    assert principal._heritage_window is not None
    assert principal._heritage_window.isVisible()
