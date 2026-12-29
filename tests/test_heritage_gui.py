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
from pathlib import Path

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


# ─── Geração de ortofoto pelo método "malha" (ortofoto da malha, sem Docker) ──


@pytest.fixture
def fotos_dir(tmp_path):
    """Diretório com o mínimo fotogramétrico: 3 fotos de extensões mistas."""
    diretorio = tmp_path / "fotos"
    diretorio.mkdir()
    for nome in ("a.JPG", "b.png", "c.jpeg"):
        (diretorio / nome).write_bytes(b"")
    return diretorio


def _exec_aceita_selecionando_malha(dialogo):
    """`QDialog.exec` de teste: escolhe o método 'malha' e um GSD, e aceita."""
    from PySide6.QtWidgets import QComboBox, QDoubleSpinBox

    for combo in dialogo.findChildren(QComboBox):
        textos = [combo.itemText(i) for i in range(combo.count())]
        if "malha" in textos:
            combo.setCurrentText("malha")
    for spin in dialogo.findChildren(QDoubleSpinBox):
        spin.setValue(0.015)
    from PySide6.QtWidgets import QDialog

    return QDialog.DialogCode.Accepted


def test_dialogo_geracao_oferece_metodo_malha(janela, monkeypatch):
    """O diálogo de geração expõe o método 'malha' e devolve as opções."""
    from PySide6.QtWidgets import QDialog

    monkeypatch.setattr(QDialog, "exec", _exec_aceita_selecionando_malha)
    opcoes = janela._dialogo_opcoes_geracao("/tmp/fotos")
    assert opcoes is not None
    assert opcoes["metodo"] == "malha"
    assert opcoes["gsd_alvo_m_px"] == pytest.approx(0.015)


def _fakes_malha(monkeypatch, tmp_path, resolucoes, cfgs):
    """Substitutos de gerar_reconstrucao_colmap/gera_ortofoto_da_malha p/ GUI."""

    def _fake_reconstrucao(cfg, executar=True):
        assert executar
        assert cfg.texturizar, "o método malha deve texturizar a malha"
        cfgs.append(cfg)

    def _fake_malha(cfg, resolucao_m_px=0.02, progresso=None):
        resolucoes.append(float(resolucao_m_px))
        saida = Path(cfg.dir_saida) / "mvs"
        saida.mkdir(parents=True, exist_ok=True)
        ortofoto = saida / "ortofoto_da_malha.png"
        Image.new("RGB", (24, 16), (220, 200, 180)).save(ortofoto)
        if progresso is not None:
            progresso(0.2, "carregando malha")
            progresso(1.0, "ortofoto pronta")
        return {
            "caminho_ortofoto": ortofoto,
            "gsd_m_px": float(resolucao_m_px),
            "crs": None,
            "metodo": "colmap-malha",
            "transformacao": {
                "umin": 0.0, "vmin": 0.0, "resolucao_m_px": float(resolucao_m_px)
            },
        }

    monkeypatch.setattr(
        "alakoro.gui.heritage_planning.gerar_reconstrucao_colmap", _fake_reconstrucao
    )
    monkeypatch.setattr(
        "alakoro.gui.heritage_planning.gera_ortofoto_da_malha", _fake_malha
    )


def test_gerar_ortofoto_malha_carrega_na_janela(
    janela, fotos_dir, tmp_path, qtbot, monkeypatch
):
    """Método malha: reconstrução texturizada → PNG projetado entra no canvas."""
    resolucoes, cfgs = [], []
    _fakes_malha(monkeypatch, tmp_path, resolucoes, cfgs)
    avisos = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: avisos.append(a))

    fracoes = []
    janela.geracao_ortofoto_progresso.connect(
        lambda fracao, msg: fracoes.append(fracao)
    )
    with qtbot.waitSignal(janela.geracao_ortofoto_concluida, timeout=15000):
        thread = janela._gerar_ortofoto_das_fotos(
            str(fotos_dir),
            {
                "metodo": "malha",
                "gsd_alvo_m_px": 0.015,
                "dir_saida": str(tmp_path / "saida"),
            },
        )
        assert thread is not None

    assert len(cfgs) == 1 and cfgs[0].texturizar
    assert resolucoes == [pytest.approx(0.015)]
    assert janela._cinza is not None  # mesmo caminho de _aplicar_ortofoto
    assert janela._item_ortofoto.image is not None
    assert janela._gsd == pytest.approx(0.015)
    assert "0.0150" in janela._rotulo_gsd.text()
    assert fracoes and fracoes[-1] == 1.0
    assert avisos  # QMessageBox.information com método/fotos/GSD


def test_gerar_ortofoto_malha_gsd_zero_usa_default(
    janela, fotos_dir, tmp_path, qtbot, monkeypatch
):
    """GSD 0 (automático) no método malha → resolução default 0,02 m/px."""
    resolucoes, cfgs = [], []
    _fakes_malha(monkeypatch, tmp_path, resolucoes, cfgs)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)

    with qtbot.waitSignal(janela.geracao_ortofoto_concluida, timeout=15000):
        janela._gerar_ortofoto_das_fotos(
            str(fotos_dir), {"metodo": "malha", "dir_saida": str(tmp_path / "saida")}
        )
    assert resolucoes == [pytest.approx(0.02)]
    assert janela._gsd == pytest.approx(0.02)


def test_gerar_ortofoto_malha_erro_mostra_warning_pt(
    janela, fotos_dir, tmp_path, qtbot, monkeypatch
):
    """Executáveis externos ausentes (mockados) → aviso PT orientando instalação."""
    from alakoro.heritage import fotogrametria

    monkeypatch.setattr(
        fotogrametria, "dependencias_disponiveis",
        lambda: {"docker": False, "colmap": False, "openmvs": False},
    )
    avisos = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *a, **k: avisos.append(str(a[2] if len(a) > 2 else a))
    )

    janela._gerar_ortofoto_das_fotos(
        str(fotos_dir),
        {"metodo": "malha", "dir_saida": str(tmp_path / "saida")},
    )
    qtbot.waitUntil(lambda: len(avisos) > 0, timeout=15000)
    assert "Falha na geração da ortofoto" in avisos[0]
    assert "COLMAP" in avisos[0]
