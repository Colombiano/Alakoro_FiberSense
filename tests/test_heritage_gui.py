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


# ─── Painel Modal/OSP (Fase 1b) ──────────────────────────────────────────────


_PONTOS_MODAIS_FAKE = np.array(
    [[0.4, 0.3], [0.8, 0.6], [1.2, 0.9], [0.6, 1.0]]
)


def _fake_analise_modal(pontos=None):
    """Substituto de analise_modal_fachada: resposta mínima e determinística."""

    def _fake(**kwargs):
        _fake.chamadas.append(kwargs)
        return {
            "pontos_otimos_xy": (pontos if pontos is not None else _PONTOS_MODAIS_FAKE),
            "frequencias_hz": np.array([12.6, 15.2, 21.0, 25.4]),
            "pares_mn": [(1, 1), (2, 1), (1, 2), (2, 2)],
            "mac": np.eye(4),
            "detectabilidade_gauge": np.ones(4),
            "modos": np.zeros((2, 2, 4)),
            "coords_xy": np.zeros((2, 2, 2)),
            "config": None,
        }

    _fake.chamadas = []
    return _fake


def test_modal_calcula_e_exibe_pontos(janela, ortofoto_caminho, qtbot, monkeypatch):
    """'Calcular' roda a análise em worker e exibe pontos no overlay 2D."""
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    fake = _fake_analise_modal()
    monkeypatch.setattr(
        "alakoro.gui.heritage_planning.analise_modal_fachada", fake
    )

    with qtbot.waitSignal(janela.modal_concluido, timeout=15000):
        assert janela._ao_clicar_calcular_modal() is not None

    # dimensões u/v vieram da cena (160×120 px @ 0,01 m/px), não dos spins
    assert fake.chamadas[0]["largura_m"] == pytest.approx(1.6)
    assert fake.chamadas[0]["altura_m"] == pytest.approx(1.2)
    assert fake.chamadas[0]["material"] == "tijolo"
    # n_modos vem do painel (default da API, 10, excederia n_sensores=8)
    assert fake.chamadas[0]["n_modos"] == 6
    assert janela._pontos_modal_uv is not None
    assert len(janela._marcadores_modal_2d.points()) == len(_PONTOS_MODAIS_FAKE)
    # pontos dentro do domínio u/v da fachada [m]
    u, v = janela._pontos_modal_uv[:, 0], janela._pontos_modal_uv[:, 1]
    assert (u >= 0).all() and (u <= 1.6).all()
    assert (v >= 0).all() and (v <= 1.2).all()
    assert janela._botao_aplicar_modal.isEnabled()
    assert "12.60" in janela._rotulo_modal.text()


def test_modal_aplicar_recombina_criticidade_e_replaneja(
    janela, ortofoto_caminho, qtbot, monkeypatch
):
    """'Aplicar' vira máscara de regiões, recombina a criticidade e replaneja."""
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    _detectar(janela, qtbot)
    monkeypatch.setattr(
        "alakoro.gui.heritage_planning.analise_modal_fachada",
        _fake_analise_modal(),
    )
    with qtbot.waitSignal(janela.modal_concluido, timeout=15000):
        janela._ao_clicar_calcular_modal()

    criticidade_antes = janela._criticidade.copy()
    _planejar(janela, qtbot)
    plano_antes = janela._plano
    janela._spin_modal_raio.setValue(0.25)

    with qtbot.waitSignal(janela.planejamento_concluido, timeout=30000):
        janela._ao_aplicar_regioes_modal()

    assert janela._regioes_prioritarias is not None
    assert janela._regioes_prioritarias.shape == criticidade_antes.shape
    assert janela._regioes_prioritarias.any()
    # criticidade recombina incluindo o peso das regiões prioritárias
    assert not np.allclose(janela._criticidade, criticidade_antes)
    # replanejamento automático disparou (novo planejamento, não o mesmo objeto)
    assert janela._plano is not None and janela._plano is not plano_antes


def test_modal_dimensoes_com_e_sem_cena(janela, ortofoto_caminho):
    """Sem cena os spins alimentam u/v; com ortofoto vêm da transformação."""
    assert janela._spin_modal_largura.isEnabled()
    assert janela._extensoes_fachada_m() == (pytest.approx(8.0), pytest.approx(6.0))
    janela._spin_modal_largura.setValue(12.0)
    assert janela._extensoes_fachada_m()[0] == pytest.approx(12.0)

    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    assert not janela._spin_modal_largura.isEnabled()
    assert not janela._spin_modal_altura.isEnabled()
    largura, altura = janela._extensoes_fachada_m()
    assert largura == pytest.approx(160 * GSD)
    assert altura == pytest.approx(120 * GSD)


def test_modal_contorno_da_nuvem_e_criterio_curvatura(
    janela, ortofoto_caminho, qtbot, monkeypatch
):
    """Checkbox 'contorno da nuvem' passa a máscara de domínio; critério vai na chamada."""
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    # nuvem simulada: máscara 'valida' com uma abertura
    valida = np.ones((60, 80), dtype=bool)
    valida[24:36, 32:48] = False
    janela._imagem_nuvem = {
        "valida": valida,
        "profundidade": np.zeros((60, 80)),
        "transformacao": {"umin": 0.0, "vmin": 0.0, "resolucao_m_px": GSD},
    }
    fake = _fake_analise_modal()
    monkeypatch.setattr(
        "alakoro.gui.heritage_planning.analise_modal_fachada", fake
    )
    janela._check_modal_contorno.setChecked(True)
    janela._combo_modal_criterio.setCurrentText("curvatura")

    with qtbot.waitSignal(janela.modal_concluido, timeout=15000):
        janela._ao_clicar_calcular_modal()

    chamada = fake.chamadas[0]
    assert chamada["criterio"] == "curvatura"
    assert chamada["mascara_dominio"].shape == (19, 25)
    assert chamada["mascara_dominio"].dtype == bool
    assert not chamada["mascara_dominio"].all()  # abertura presente

    # sem nuvem e com o check marcado → aviso e nada roda
    janela._imagem_nuvem = None
    avisos = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *a, **k: avisos.append(str(a[2] if len(a) > 2 else a))
    )
    assert janela._ao_clicar_calcular_modal() is None
    assert any("nuvem" in a for a in avisos)


def test_modal_erro_analise_mostra_warning_pt(
    janela, ortofoto_caminho, qtbot, monkeypatch
):
    """Falha da análise modal → QMessageBox.warning PT e botão reabilitado."""

    def _falha(**kwargs):
        raise ValueError("n_sensores deve ser >= n_modos (EffI preserva k modos)")

    monkeypatch.setattr("alakoro.gui.heritage_planning.analise_modal_fachada", _falha)
    avisos = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *a, **k: avisos.append(str(a[2] if len(a) > 2 else a))
    )
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)

    janela._ao_clicar_calcular_modal()
    qtbot.waitUntil(lambda: len(avisos) > 0, timeout=15000)
    assert "Falha na análise modal" in avisos[0]
    assert "n_sensores" in avisos[0]
    assert janela._botao_calcular_modal.isEnabled()


def test_modal_aplicar_sem_pontos_nem_deteccao_avisa(janela, ortofoto_caminho, monkeypatch):
    """'Aplicar' sem pontos calculados (e sem detecção) → avisos PT orientados."""
    avisos = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *a, **k: avisos.append(str(a[2] if len(a) > 2 else a))
    )
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    janela._ao_aplicar_regioes_modal()  # sem pontos
    assert any("Calcule os pontos ótimos" in a for a in avisos)


# ─── Exportação georreferenciada (Fase 2: GeoTIFF/GeoPackage via GDAL) ───────

from alakoro.heritage.georef import HAS_GDAL  # noqa: E402

precisa_gdal_gui = pytest.mark.skipif(not HAS_GDAL, reason="GDAL não instalado")


@precisa_gdal_gui
def test_exportar_geotiff_da_cena(janela, ortofoto_caminho, tmp_path):
    """Exportar a ortofoto da cena como GeoTIFF e reler (GSD/CRS) de verdade."""
    from alakoro.heritage.io_ortofoto import carrega_ortofoto

    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    saida = janela._exportar_geotiff_atual(str(tmp_path / "cena.tif"), "EPSG:31983")
    assert saida is not None and Path(saida).is_file()
    info = carrega_ortofoto(saida)
    assert info["gsd_m_px"] == pytest.approx(GSD, abs=1e-9)
    assert info["crs"] == "EPSG:31983"
    assert info["imagem"].shape == (120, 160)
    assert "GeoTIFF" in janela.statusBar().currentMessage()


@precisa_gdal_gui
def test_exportar_geopackage_da_rota(janela, ortofoto_caminho, tmp_path, qtbot):
    """Planejar e exportar a rota como GeoPackage (relê via OGR)."""
    from osgeo import ogr

    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    _detectar(janela, qtbot)
    _planejar(janela, qtbot)
    saida = janela._exportar_geopackage_rota(str(tmp_path / "rota.gpkg"), "EPSG:31983")
    assert saida is not None and Path(saida).is_file()
    fonte = ogr.Open(str(saida))
    camada = fonte.GetLayerByName("rota_fibra")
    assert camada.GetFeatureCount() == 1
    assert camada.GetSpatialRef().GetAuthorityCode(None) == "31983"
    fonte = None
    assert "GeoPackage" in janela.statusBar().currentMessage()


def test_exportar_georreferenciado_sem_gdal_avisa_pt(
    janela, ortofoto_caminho, monkeypatch
):
    """GDAL ausente (mock) → diálogo de exportação avisa PT orientando instalar."""
    import alakoro.gui.heritage_planning as gui_hp

    monkeypatch.setattr(gui_hp, "HAS_GDAL", False)
    avisos = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *a, **k: avisos.append(str(a[2] if len(a) > 2 else a))
    )
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    janela._exportar_georreferenciado()
    assert avisos and "GDAL" in avisos[0]


# ─── Fase 3 — Regiões desenhadas, mapa de materiais e classificação ML ───────


_VERTICES_REGIAO = [(20, 20), (20, 90), (90, 90), (90, 20)]


def _desenhar_regiao(janela):
    """Simula o desenho de uma região: modo + 4 cliques + concluir."""
    janela._combo_peso_regiao.setCurrentText("2.0")
    janela._iniciar_desenho_regiao()
    assert janela._modo_edicao == "regiao"
    for linha, coluna in _VERTICES_REGIAO:
        janela._ao_clique_celula(linha, coluna)
    janela._concluir_desenho_regiao()


def test_regiao_desenhada_recombina_criticidade_e_replaneja(
    janela, ortofoto_caminho, qtbot
):
    """Polígono desenhado vira máscara ponderada, recombina e replaneja."""
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    _detectar(janela, qtbot)
    _planejar(janela, qtbot)
    plano_antes = janela._plano
    criticidade_antes = janela._criticidade.copy()

    plano = {}
    janela.planejamento_concluido.connect(lambda r: plano.update({"r": r}))
    _desenhar_regiao(janela)
    qtbot.waitUntil(lambda: bool(plano), timeout=30000)

    assert janela._modo_edicao is None
    assert janela._mascara_regioes_desenhadas is not None
    assert janela._mascara_regioes_desenhadas.max() == pytest.approx(1.0)  # peso 2/2
    assert janela._regioes_prioritarias is not None
    assert janela._regioes_prioritarias[50, 50] == pytest.approx(1.0)
    assert not np.allclose(janela._criticidade, criticidade_antes)
    assert janela._plano is not plano_antes
    assert "Regiões / Regions: 1" in janela._rotulo_regioes.text()


def test_regioes_osp_e_desenhadas_coexistem(
    janela, ortofoto_caminho, qtbot, monkeypatch
):
    """Máscara final = OSP modal + regiões desenhadas (clip da soma)."""
    from alakoro.heritage.modal import mascara_regioes_prioritarias

    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    _detectar(janela, qtbot)
    monkeypatch.setattr(
        "alakoro.gui.heritage_planning.analise_modal_fachada",
        _fake_analise_modal(pontos=np.array([[0.5, 0.4]])),
    )
    with qtbot.waitSignal(janela.modal_concluido, timeout=15000):
        janela._ao_clicar_calcular_modal()
    janela._spin_modal_raio.setValue(0.1)
    janela._ao_aplicar_regioes_modal()
    osp = janela._mascara_osp.copy()
    assert osp.any()

    _desenhar_regiao(janela)
    combinada = janela._regioes_prioritarias
    assert combinada is not None
    # ambas as fontes presentes na máscara combinada
    assert (combinada[osp] > 0).any()
    assert combinada[50, 50] > 0
    assert combinada.max() <= 1.0


def test_salvar_e_carregar_mascara_png(
    janela, ortofoto_caminho, tmp_path, monkeypatch
):
    """Persistência: salvar a máscara (PNG), limpar e carregar de volta."""
    from PySide6.QtWidgets import QFileDialog

    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    _desenhar_regiao(janela)
    mascara_antes = janela._mascara_regioes_desenhadas.copy()

    png = tmp_path / "regioes.png"
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName",
        staticmethod(lambda *a, **k: (str(png), "PNG (*.png)")),
    )
    janela._salvar_mascara_regioes()
    assert png.is_file()

    janela._limpar_regioes()
    assert janela._mascara_regioes_desenhadas is None

    monkeypatch.setattr(
        QFileDialog, "getOpenFileName",
        staticmethod(lambda *a, **k: (str(png), "PNG (*.png)")),
    )
    janela._carregar_mascara_regioes()
    assert janela._mascara_regioes_desenhadas is not None
    assert np.max(np.abs(janela._mascara_regioes_desenhadas - mascara_antes)) <= (
        1.0 / 255.0 + 1e-12
    )


def test_pintar_material_entra_na_geometria_mse(
    janela, ortofoto_caminho, tmp_path, qtbot, monkeypatch
):
    """Paint brush pinta a rota; o cenário Lua recebe o mapa de materiais."""
    import alakoro.gui.heritage_planning as gui_hp
    from alakoro.heritage.mse_integracao import rota_para_geometria as real

    capturado = {}
    def _espia(*args, **kwargs):
        capturado.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(gui_hp, "rota_para_geometria", _espia)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    _detectar(janela, qtbot)
    _planejar(janela, qtbot)

    # pinta sobre a rota (linha 60) com raio 0,35 m = 35 px
    janela._spin_brush_raio.setValue(0.35)
    janela._alternar_modo_pintura()
    assert janela._modo_edicao == "material"
    janela._ao_clique_celula(60, 80)
    assert janela._mapa_material is not None
    assert janela._mapa_material[60, 80] == "tijolo"

    janela._combo_material.setCurrentText("madeira_tropical")
    janela._ao_clique_celula(60, 100)
    assert janela._mapa_material[60, 100] == "madeira_tropical"

    saida = janela._gerar_cenario_lua(str(tmp_path / "cenario.lua"))
    assert saida is not None
    assert capturado["mapa_material"] is janela._mapa_material
    assert "madeira_tropical" in capturado["mapa_material"]


def test_classificacao_ml_sugere_com_revisao_e_aceita(
    janela, ortofoto_caminho, qtbot, monkeypatch
):
    """ML nunca promove sozinho: sugere com confiança; 'Aceitar' é o que aplica."""
    avisos, infos = [], []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *a, **k: avisos.append(str(a[2] if len(a) > 2 else a))
    )
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: infos.append(a))
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)

    def _fake_classifica(cinza):
        return {
            "rotulo": "indeterminado",
            "confianca": 0.10,
            "scores": {"alvenaria": 0.03, "madeira": 0.02},
            "features": {},
        }

    import alakoro.gui.heritage_planning as gui_hp

    monkeypatch.setattr(gui_hp, "classifica_fachada", _fake_classifica)
    janela._classificar_material_ml()
    qtbot.waitUntil(lambda: janela._sugestao_classificacao is not None, timeout=15000)
    # ambíguo → nada promovível
    assert not janela._botao_classificar_aceitar.isEnabled()
    janela._aceitar_classificacao()
    assert janela._mapa_material is None
    assert any("Nada para aceitar" in a or "Nothing to accept" in a for a in avisos)

    # agora uma sugestão confiante de madeira
    def _fake_classifica2(cinza):
        return {
            "rotulo": "madeira",
            "confianca": 0.90,
            "scores": {"alvenaria": 0.02, "madeira": 0.40},
            "features": {},
        }

    monkeypatch.setattr(gui_hp, "classifica_fachada", _fake_classifica2)
    janela._classificar_material_ml()
    qtbot.waitUntil(
        lambda: (janela._sugestao_classificacao or {}).get("rotulo") == "madeira",
        timeout=15000,
    )
    assert janela._botao_classificar_aceitar.isEnabled()
    assert infos, "diálogo de confiança/aviso de falso positivo exibido"
    janela._aceitar_classificacao()
    assert (janela._mapa_material == "madeira_conifera").all()
    assert janela._sugestao_classificacao is None


# ─── Fase 4 — Relatório PDF/SVG e tiling gigapixel ───────────────────────────


def _prepara_rota(janela, ortofoto_caminho, qtbot):
    janela._carregar_ortofoto(str(ortofoto_caminho), gsd_m_px=GSD)
    _detectar(janela, qtbot)
    _planejar(janela, qtbot)


def test_exportar_relatorio_svg(janela, ortofoto_caminho, tmp_path, qtbot):
    """Relatório SVG: contém ortofoto embutida, rota e legenda com métricas."""
    _prepara_rota(janela, ortofoto_caminho, qtbot)
    saida = janela._gerar_relatorio("svg", str(tmp_path / "relatorio.svg"))
    assert saida is not None and saida.is_file()
    conteudo = saida.read_text(encoding="utf-8")
    assert conteudo.startswith("<svg xmlns=")
    assert "data:image/png;base64," in conteudo
    assert "<polyline" in conteudo
    assert "Comprimento da fibra / Fiber length" in conteudo
    assert "passo_m / step" in conteudo


def test_exportar_relatorio_pdf_nao_vazio(
    janela, ortofoto_caminho, tmp_path, qtbot
):
    """Relatório PDF: header %PDF e conteúdo não trivial."""
    _prepara_rota(janela, ortofoto_caminho, qtbot)
    saida = janela._gerar_relatorio("pdf", str(tmp_path / "relatorio.pdf"))
    assert saida is not None and saida.is_file()
    dados = saida.read_bytes()
    assert dados.startswith(b"%PDF")
    assert len(dados) > 1000


def test_ortofoto_grande_usa_tiling(janela, tmp_path, monkeypatch, qtbot):
    """Imagem > LIMITE_DIRETO → item tiled com pirâmide em cache; pequena → direto."""
    from PIL import Image as _Img

    from alakoro.heritage.tiling import LIMITE_DIRETO

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))

    grande = tmp_path / "grande.png"
    _Img.fromarray(
        np.random.default_rng(4).integers(0, 256, (LIMITE_DIRETO + 200, 3000), dtype=np.uint8)
    ).save(grande)
    info = janela._carregar_ortofoto(str(grande), gsd_m_px=0.01)
    assert info is not None
    assert janela._item_tiled is not None, "imagem grande deveria usar tiling"
    assert janela._item_tiled.boundingRect().width() == 3000.0
    assert janela._item_tiled.boundingRect().height() == LIMITE_DIRETO + 200
    assert (tmp_path / "cache" / "alakoro" / "piramides").is_dir()

    # caminho pequeno: nova cena → fluxo direto sem tiled (regressão)
    pequena = tmp_path / "pequena.png"
    _Img.fromarray(np.zeros((120, 160), dtype=np.uint8)).save(pequena)
    janela._carregar_ortofoto(str(pequena), gsd_m_px=0.01)
    assert janela._item_tiled is None
    assert janela._item_ortofoto.image is not None


def test_exportar_relatorio_sem_ortofoto_avisa(janela, monkeypatch):
    """Exportar relatório sem cena → aviso PT."""
    avisos = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *a, **k: avisos.append(str(a[2] if len(a) > 2 else a))
    )
    janela._exportar_relatorio()
    assert avisos and "ortofoto" in avisos[0]
