"""
Visualizador e editor Qt (PySide6 + PyQtGraph) do planejamento de instalação
heritage — etapa 3 (GUI) do pipeline ortofoto → fissuras → criticidade →
rota de fibra → cenário MSE.

Conteúdo / Contents:
- ``HeritagePlanningView``: widget de mapa de calor + rota de fibra (heatmap,
  rota, clique emite célula, legenda em metros);
- ``JanelaPlanejamentoHeritage``: janela editora do fluxo completo
  (abertura de ortofoto/térmica, detecção de fissuras, combinação de
  criticidade, planejamento da rota com cliques de origem/destino, exportação
  GeoJSON e geração do cenário Lua para o módulo MSE).

Uso offscreen nos testes: QT_QPA_PLATFORM=offscreen.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

try:
    import pyqtgraph as pg
    from PySide6.QtCore import QObject, QPointF, QRectF, Qt, QThread, Signal
    from PySide6 import QtGui
    from PySide6.QtWidgets import (
        QCheckBox,
        QComboBox,
        QDialog,
        QDialogButtonBox,
        QDockWidget,
        QDoubleSpinBox,
        QFileDialog,
        QFormLayout,
        QGroupBox,
        QInputDialog,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMessageBox,
        QProgressDialog,
        QPushButton,
        QSpinBox,
        QToolBar,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:  # pragma: no cover - depende do ambiente
    raise ImportError(
        "O planejamento heritage precisa das dependências de GUI (PySide6/pyqtgraph). "
        "Instale-as com: pip install alakoro-fibersense[gui]"
    ) from exc

from ..heritage.criticidade import PesosCriticidade, combina_criticidade
from ..heritage.deteccao import detecta_fissuras
from ..heritage.fotogrametria import (
    ConfigFotogrametria,
    gera_ortofoto,
    gera_ortofoto_da_malha,
    gerar_reconstrucao_colmap,
    valida_fotos,
)
from ..heritage.georef import (
    HAS_GDAL,
    _MENSAGEM_GDAL,
    grava_geopackage,
    grava_geotiff,
)
from ..heritage.classificacao import classifica_fachada
from ..heritage.relatorio import gera_svg_relatorio, metricas_para_legenda
from ..heritage.tiling import (
    LIMITE_DIRETO,
    carrega_tile,
    constroi_piramide,
    tiles_visiveis,
)
from ..heritage.regioes import (
    PESOS_REGIAO,
    carrega_mascara_geotiff,
    carrega_mascara_png,
    grava_mascara_geotiff,
    grava_mascara_png,
    mascara_com_peso,
    poligono_para_mascara,
    une_mascaras,
)
from ..mse.materials import CATALOGO_MATERIAIS
from ..heritage.io_ortofoto import carrega_ortofoto
from ..heritage.modal import (
    CATÁLOGO_MECÂNICO,
    analise_modal_fachada,
    mascara_dominio_da_valida,
    mascara_regioes_prioritarias,
)
from ..heritage.mse_integracao import gera_cenario_lua, rota_para_geometria
from ..heritage.nuvem import (
    ajusta_plano,
    carrega_ply,
    cola_na_superficie,
    imagem_de_profundidade,
    projeta_para_plano,
)
from ..heritage.planejamento import (
    ConfigPlanejamentoHeranca,
    planejar_instalacao,
    rota_para_geojson,
)
from ..heritage.rota3d import (
    ConfigRota3D,
    geometria_3d_para_lua,
    ponto_mais_proximo_do_raio,
    raio_a_partir_do_pixel,
    rota_para_geojson_3d,
)
from ..heritage.termografia import carrega_termal, mapa_anomalia_termal

try:  # extra heritage3d (PyOpenGL) — opcional, degradação graciosa
    from pyqtgraph.opengl import (
        GLLinePlotItem,
        GLScatterPlotItem,
        GLViewWidget,
    )

    HAS_GL = True
    _MENSAGEM_GL = ""
except ImportError:  # pragma: sem cobertura (depende do ambiente)
    GLLinePlotItem = GLScatterPlotItem = GLViewWidget = None
    HAS_GL = False
    _MENSAGEM_GL = (
        "Vista 3D (OpenGL) indisponível: instale o extra heritage3d "
        "(pip install 'alakoro-fibersense[heritage3d]' ou pip install PyOpenGL). "
        "O restante do fluxo (projeção, planejamento 2D, rota 3D, exportações) "
        "funciona sem a vista 3D."
    )

if HAS_GL:

    class _Vista3D(GLViewWidget):
        """GLViewWidget com picking: clique esquerdo escolhe ponto da nuvem.

        Emite ``ponto_escolhido`` com ``(índice, posição (3,))`` referentes
        à nuvem de picking registrada em `definir_nuvem_pick` (a subamostra
        exibida). A matemática do raio fica em
        `alakoro.heritage.rota3d.raio_a_partir_do_pixel`; aqui só se pega as
        matrizes do pyqtgraph e o evento de mouse. Sem nuvem registrada, o
        clique comporta-se como o padrão (apenas move a câmera).
        """

        ponto_escolhido = Signal(object)

        def __init__(self, parent: Optional[QWidget] = None) -> None:
            super().__init__(parent)
            self._pontos_pick: Optional[np.ndarray] = None

        def definir_nuvem_pick(self, pontos: Optional[np.ndarray]) -> None:
            """Registra a nuvem (N, 3) [m] usada no picking; None desativa."""
            self._pontos_pick = (
                None if pontos is None else np.asarray(pontos, dtype=float)
            )

        def mousePressEvent(self, ev) -> None:  # noqa: N802 (assinatura Qt)
            super().mousePressEvent(ev)
            if self._pontos_pick is None or ev.button() != Qt.MouseButton.LeftButton:
                return
            try:
                pos = ev.position()
                viewport = self.getViewport()
                projecao = np.asarray(
                    self.projectionMatrix(viewport, viewport).data(), dtype=float
                ).reshape(4, 4).T  # QMatrix4x4.data() é column-major
                visualizacao = np.asarray(
                    self.viewMatrix().data(), dtype=float
                ).reshape(4, 4).T
                origem, direcao = raio_a_partir_do_pixel(
                    pos.x(), pos.y(), max(self.width(), 1), max(self.height(), 1),
                    projecao, visualizacao,
                )
                indice = ponto_mais_proximo_do_raio(
                    self._pontos_pick, origem, direcao
                )
            except Exception:  # GL ainda não exposto/matrizes inválidas: ignora
                return
            self.ponto_escolhido.emit((indice, self._pontos_pick[indice]))


class HeritagePlanningView(QWidget):
    """Widget de mapa de calor + rota de fibra para o heritage planning."""

    # (linha, coluna) do clique esquerdo no mapa (seleção manual de origem/destino)
    celula_clicada = Signal(int, int)

    def __init__(self, parent: Optional[QWidget] = None):
        self._criticidade: Optional[np.ndarray] = None
        self._passo_m: float = 1.0
        self._rota: List[Tuple[int, int]] = []
        super().__init__(parent)
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self._canvas = pg.PlotWidget()
        self._canvas.setAspectLocked(True)
        self._canvas.invertY(True)  # convenção de imagem: linha 0 no topo
        self._imagem = pg.ImageItem()
        self._canvas.addItem(self._imagem)
        self._curva_rota = self._canvas.plot(
            pen=pg.mkPen((255, 60, 60), width=3), symbol="o", symbolSize=4,
            symbolBrush=(255, 60, 60),
        )
        self._marcador_origem = self._canvas.plot(
            pen=None, symbol="s", symbolSize=12, symbolBrush=(60, 220, 60)
        )
        self._marcador_destino = self._canvas.plot(
            pen=None, symbol="t", symbolSize=12, symbolBrush=(60, 120, 255)
        )
        proxy = pg.SignalProxy(
            self._canvas.scene().sigMouseClicked, rateLimit=60, slot=self._ao_clicar
        )
        self._proxy_clique = proxy  # mantém referência viva
        self._legenda = QLabel("Criticidade: — | Rota: —")
        layout.addWidget(self._canvas, stretch=1)
        layout.addWidget(self._legenda)

    def _ao_clicar(self, evento) -> None:
        if self._criticidade is None:
            return
        scene = self._canvas.scene()
        if scene is None:
            return
        itens = scene.items(evento[0].scenePos())
        if self._imagem not in itens:
            return
        # MapPyQtGraph → índices de dados da ImageItem.
        ponto = self._imagem.mapFromScene(evento[0].scenePos())
        linhas, colunas = self._criticidade.shape
        linha = int(np.clip(int(ponto.y()), 0, linhas - 1))
        coluna = int(np.clip(int(ponto.x()), 0, colunas - 1))
        self.celula_clicada.emit(linha, coluna)

    def definir_criticidade(self, criticidade: np.ndarray, passo_m: float = 1.0) -> None:
        """Define o mapa de criticidade (H, W) e o passo real [m] por célula."""
        grade = np.asarray(criticidade, dtype=float)
        if grade.ndim != 2 or grade.size == 0:
            raise ValueError("criticidade deve ser um array 2D não vazio")
        if not np.isfinite(passo_m) or passo_m <= 0:
            raise ValueError("passo_m deve ser finito e > 0")
        self._criticidade = grade
        self._passo_m = float(passo_m)
        self._imagem.setImage(grade, autoLevels=True)
        self._imagem.setRect(0, 0, grade.shape[1], grade.shape[0])
        self._canvas.setRange(
            xRange=(0, grade.shape[1]), yRange=(0, grade.shape[0]), padding=0.02
        )
        self._atualizar_legenda()

    def definir_rota(
        self,
        rota: Sequence[Tuple[int, int]],
        origem: Optional[Tuple[int, int]] = None,
        destino: Optional[Tuple[int, int]] = None,
    ) -> None:
        """Sobrepõe a rota planejada (células) e opcionalmente origem/destino."""
        self._rota = list(rota)
        if self._rota:
            cols = [c + 0.5 for _, c in self._rota]
            lins = [l + 0.5 for l, _ in self._rota]
            self._curva_rota.setData(cols, lins)
        else:
            self._curva_rota.setData([], [])
        self._marcador_origem.setData(
            [origem[1] + 0.5] if origem else [], [origem[0] + 0.5] if origem else []
        )
        self._marcador_destino.setData(
            [destino[1] + 0.5] if destino else [], [destino[0] + 0.5] if destino else []
        )
        self._atualizar_legenda()

    def limpar(self) -> None:
        """Remove rota e mapa (estado inicial)."""
        self._rota = []
        self._criticidade = None
        self._imagem.clear()
        self._curva_rota.setData([], [])
        self._marcador_origem.setData([], [])
        self._marcador_destino.setData([], [])
        self._atualizar_legenda()

    @property
    def comprimento_rota_m(self) -> float:
        """Comprimento da rota sobreposta [m] (polilinha em metros)."""
        from alakoro_core import comprimento_polilinha

        if len(self._rota) < 2:
            return 0.0
        pontos = np.array(
            [(float(c) * self._passo_m, float(l) * self._passo_m) for (l, c) in self._rota]
        )
        return float(comprimento_polilinha(pontos))

    def _atualizar_legenda(self) -> None:
        if self._criticidade is None:
            self._legenda.setText("Criticidade: — | Rota: —")
            return
        if len(self._rota) >= 2:
            self._legenda.setText(
                f"Criticidade: max {float(np.nanmax(self._criticidade)):.2f} | "
                f"Rota: {len(self._rota) - 1} passos, "
                f"{self.comprimento_rota_m:.2f} m"
            )
        else:
            self._legenda.setText(
                f"Criticidade: max {float(np.nanmax(self._criticidade)):.2f} | Rota: —"
            )


# Paleta fixa do overlay de mapa de materiais (RGB) — Fase 3.
_CORES_MATERIAL: Dict[str, Tuple[int, int, int]] = {
    "tijolo": (215, 95, 60),
    "pedra": (150, 150, 155),
    "argamassa": (205, 190, 150),
    "concreto": (120, 135, 160),
    "madeira_conifera": (190, 145, 85),
    "madeira_tropical": (125, 80, 40),
}


class _ItemOrtofotoTiled(pg.GraphicsObject):
    """QGraphicsItem que pinta só os tiles visíveis da pirâmide (Fase 4).

    Para ortofotos gigapixel (> `LIMITE_DIRETO` px no maior lado): decodifica
    apenas os tiles que intersectam a câmera atual (cache em memória limitado
    a `_MAX_TILES_MEM`), com nível de zoom escolhido por
    `alakoro.heritage.tiling.tiles_visiveis`. Imagens menores seguem o
    `ImageItem` direto existente (sem regressão de fluxo).
    """

    _MAX_TILES_MEM = 64

    def __init__(
        self, raiz_piramide: Path, meta: Dict[str, Any], parent=None
    ):
        super().__init__(parent)
        self._raiz = Path(raiz_piramide)
        self._meta = meta
        self._cache: Dict[tuple, "QtGui.QImage"] = {}
        self._visivel = True

    def boundingRect(self):  # noqa: N802 (assinatura Qt)
        altura, largura = self._meta["shape_original"]
        return QRectF(0.0, 0.0, float(largura), float(altura))

    def setVisible(self, visivel: bool):  # noqa: N802 (assinatura Qt)
        self._visivel = visivel
        super().setVisible(visivel)

    def paint(self, p, option, widget):  # noqa: N802 (assinatura Qt)
        if not self._visivel or self.scene() is None or not self.scene().views():
            return
        view = self.scene().views()[0]
        try:
            rect = view.viewRect()
            escala = abs(view.viewportTransform().m11()) or 1e-9
        except Exception:  # noqa: BLE001 - vista ainda não exposta: nada a pintar
            return
        pedidos = tiles_visiveis(
            self._meta,
            float(rect.left()),
            float(rect.top()),
            float(rect.right()),
            float(rect.bottom()),
            escala,
        )
        for nivel, linha, coluna in pedidos:
            chave = (nivel, linha, coluna)
            img = self._cache.get(chave)
            if img is None:
                if len(self._cache) >= self._MAX_TILES_MEM:
                    self._cache.pop(next(iter(self._cache)))
                dados = carrega_tile(self._raiz, nivel, linha, coluna)
                altura, largura = dados.shape
                img = QtGui.QImage(
                    dados.data, largura, altura, largura,
                    QtGui.QImage.Format.Format_Grayscale8,
                ).copy()
                self._cache[chave] = img
            fator = 2 ** nivel
            destino = QRectF(
                coluna * 256 * fator, linha * 256 * fator,
                img.width() * fator, img.height() * fator,
            )
            p.drawImage(destino, img)


class _WorkerHeritage(QObject):
    """Executa uma tarefa do pipeline heritage fora da thread da UI.

    O contrato de sinais espelha `alakoro.gui.workers.processing_worker`
    (QObject + Signal movido para QThread — não subclasse QThread).
    """

    finalizado = Signal(object)  # resultado da tarefa
    erro = Signal(str)           # mensagem já prefixada (PT)

    def __init__(self, tarefa: Callable[[], Any], titulo_erro: str):
        super().__init__()
        self._tarefa = tarefa
        self._titulo_erro = titulo_erro

    def run(self) -> None:
        try:
            self.finalizado.emit(self._tarefa())
        except Exception as exc:  # noqa: BLE001 - relatado à GUI via sinal
            self.erro.emit(f"{self._titulo_erro}: {exc}")


class JanelaPlanejamentoHeritage(QMainWindow):
    """Janela editora do planejamento heritage (ortofoto → rota → GeoJSON/Lua).

    Fluxo / Workflow:
    1. abrir ortofoto (PNG/TIFF/JPG; GeoTIFF georreferenciado resolve GSD/CRS
       via GDAL quando instalado) e informar o GSD [m/px] se não derivável;
    2. (opcional) abrir radiometria térmica 16-bit — o overlay e o peso
       térmico só entram no mapa de criticidade quando carregada
       (degradação graciosa sem térmica);
    3. detectar fissuras (blackhat + Otsu + Zhang-Suen, em thread de trabalho);
    4. clicar no mapa para definir origem (1º clique) e destino (2º clique) —
       o planejamento é recalculado automaticamente; botão direito ou ação
       "Limpar rota" reseta origem/destino;
    5. exportar a rota em GeoJSON ou gerar o cenário Lua do módulo MSE.

    Detecção e planejamento rodam em `QThread` (worker `QObject` + sinais);
    erros são relatados em `QMessageBox.warning` com mensagem em PT.
    """

    deteccao_concluida = Signal(object)     # dict de `detecta_fissuras`
    planejamento_concluido = Signal(object)  # dict de `planejar_instalacao`
    # Geração de ortofoto a partir de fotos (fotogrametria ODM/COLMAP):
    geracao_ortofoto_progresso = Signal(float, str)  # (fração 0..1, mensagem PT)
    geracao_ortofoto_concluida = Signal(object)      # dict de `gera_ortofoto`
    # Análise modal (OSP): dict de `analise_modal_fachada`
    modal_concluido = Signal(object)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._cinza: Optional[np.ndarray] = None
        self._gsd: Optional[float] = None
        self._crs: Optional[str] = None
        self._anomalia: Optional[np.ndarray] = None
        self._resultado_deteccao: Optional[Dict[str, Any]] = None
        self._criticidade: Optional[np.ndarray] = None
        self._origem: Optional[Tuple[int, int]] = None
        self._destino: Optional[Tuple[int, int]] = None
        self._plano: Optional[Dict[str, Any]] = None
        self._thread: Optional[QThread] = None
        self._worker: Optional[_WorkerHeritage] = None
        self._progresso: Optional[QProgressDialog] = None
        self._progresso_geracao: Optional[QProgressDialog] = None
        # Extensão 3D (nuvem de pontos → projeção → rota 3D):
        self._nuvem: Optional[np.ndarray] = None
        self._uv_nuvem: Optional[np.ndarray] = None
        self._plano_nuvem: Optional[Dict[str, Any]] = None
        self._imagem_nuvem: Optional[Dict[str, Any]] = None
        self._rota_3d: Optional[np.ndarray] = None
        self._view_3d: Optional["GLViewWidget"] = None
        self._origem_3d: Optional[np.ndarray] = None
        self._destino_3d: Optional[np.ndarray] = None
        self._camera_3d_enquadrada = False
        # Extensão 3D/OSP modal (pontos ótimos → regiões prioritárias):
        self._pontos_modal_uv: Optional[np.ndarray] = None
        self._resultado_modal: Optional[Dict[str, Any]] = None
        self._regioes_prioritarias: Optional[np.ndarray] = None
        self._mascara_osp: Optional[np.ndarray] = None
        # Fase 3 — regiões desenhadas, mapa de materiais e classificação ML:
        self._modo_edicao: Optional[str] = None  # "regiao" | "material" | None
        self._regioes_desenhadas: List[Dict[str, Any]] = []
        self._mascara_regioes_desenhadas: Optional[np.ndarray] = None
        self._vertices_em_desenho: List[Tuple[int, int]] = []
        self._mapa_material: Optional[np.ndarray] = None
        self._sugestao_classificacao: Optional[Dict[str, Any]] = None
        self._ocupado = False
        self._em_atualizacao = False  # guard contra cascata de spins

        self.setWindowTitle("🏛️ Planejamento Heritage / Heritage Planning")
        self.resize(1240, 820)

        self._montar_central()
        self._montar_docks()
        self._montar_toolbar()
        self.geracao_ortofoto_progresso.connect(self._ao_progresso_geracao)
        self.statusBar().showMessage(
            "Abra uma ortofoto para iniciar / Open an orthophoto to start"
        )

    # ── Montagem da UI ──────────────────────────────────────────────────────

    def _montar_central(self) -> None:
        self._view = HeritagePlanningView()
        self.setCentralWidget(self._view)

        # Estilo da rota: verde, origem em círculo azul, destino em quadrado
        # vermelho (convenção do editor; o widget mantém seus defaults).
        self._view._curva_rota.setPen(pg.mkPen((60, 220, 60), width=3))
        self._view._curva_rota.setSymbolBrush(pg.mkBrush(60, 220, 60))
        self._view._marcador_origem.setSymbol("o")
        self._view._marcador_origem.setBrush(pg.mkBrush(60, 120, 255))
        self._view._marcador_destino.setSymbol("s")
        self._view._marcador_destino.setBrush(pg.mkBrush(255, 60, 60))
        self._view._imagem.setOpacity(0.65)  # heatmap de criticidade translúcido

        # Camadas sobre o canvas do widget (z-order via ZValue de
        # QGraphicsItem): ortofoto abaixo do heatmap; esqueleto/térmica acima;
        # rota e marcadores sempre no topo.
        canvas = self._view._canvas
        self._item_ortofoto = pg.ImageItem()
        self._item_ortofoto.setZValue(-10)
        canvas.addItem(self._item_ortofoto)
        self._item_tiled: Optional[_ItemOrtofotoTiled] = None  # Fase 4 (gigapixel)
        self._item_esqueleto = pg.ImageItem()
        self._item_esqueleto.setZValue(10)
        canvas.addItem(self._item_esqueleto)
        self._item_termal = pg.ImageItem()
        self._item_termal.setZValue(11)
        canvas.addItem(self._item_termal)
        self._view._curva_rota.setZValue(20)
        self._view._marcador_origem.setZValue(21)
        self._view._marcador_destino.setZValue(21)
        # Pontos ótimos do OSP modal (scatter azul em cima de tudo):
        self._marcadores_modal_2d = pg.ScatterPlotItem(
            pen=None, symbol="x", size=12, brush=pg.mkBrush(60, 120, 255)
        )
        self._marcadores_modal_2d.setZValue(22)
        canvas.addItem(self._marcadores_modal_2d)
        # Fase 3 — preenchimento translúcido das regiões desenhadas,
        # overlay RGBA do mapa de materiais e da sugestão de classificação:
        self._item_regioes = pg.ImageItem()
        self._item_regioes.setZValue(12)
        canvas.addItem(self._item_regioes)
        self._item_materiais = pg.ImageItem()
        self._item_materiais.setZValue(13)
        canvas.addItem(self._item_materiais)
        self._item_sugestao = pg.ImageItem()
        self._item_sugestao.setZValue(14)
        canvas.addItem(self._item_sugestao)
        # Linha de prévia do polígono em desenho (Fase 3a):
        self._curva_desenho = self._view._canvas.plot(
            pen=pg.mkPen((255, 170, 40), width=2, style=Qt.PenStyle.DashLine)
        )
        self._curva_desenho.setZValue(24)

        self._view.celula_clicada.connect(self._ao_clique_celula)
        proxy = pg.SignalProxy(
            canvas.scene().sigMouseClicked, rateLimit=60, slot=self._ao_clique_direito
        )
        self._proxy_clique_direito = proxy  # mantém referência viva

    def _montar_docks(self) -> None:
        # Dock de parâmetros / Parameters dock
        painel = QWidget()
        forma = QVBoxLayout(painel)
        forma.setContentsMargins(8, 8, 8, 8)

        grupo_dados = QGroupBox("🗺️ Ortofoto / Orthophoto")
        form_dados = QFormLayout(grupo_dados)
        self._spin_gsd = self._criar_spin(0.01, 0.0001, 10.0, 4, " m/px")
        self._spin_gsd.setToolTip(
            "Resolução espacial usada quando o arquivo não a fornece (ex.: PNG "
            "sem GDAL) / Spatial resolution used when the file does not provide "
            "it (e.g. PNG without GDAL)"
        )
        form_dados.addRow("GSD [m/px]:", self._spin_gsd)
        self._rotulo_gsd = QLabel("GSD efetivo / Effective: —")
        form_dados.addRow(self._rotulo_gsd)
        self._rotulo_crs = QLabel("CRS: —")
        form_dados.addRow(self._rotulo_crs)
        forma.addWidget(grupo_dados)

        grupo_det = QGroupBox("🔬 Detecção / Detection")
        form_det = QVBoxLayout(grupo_det)
        self._rotulo_detecao = QLabel("Fissuras / Cracks: —")
        form_det.addWidget(self._rotulo_detecao)
        forma.addWidget(grupo_det)

        grupo_plano = QGroupBox("🧭 Planejamento / Planning")
        form_plano = QFormLayout(grupo_plano)
        self._spin_passo = self._criar_spin(0.01, 0.001, 100.0, 4)
        self._spin_comprimento_max = self._criar_spin(1000.0, 1.0, 100000.0, 1, " m")
        self._spin_raio = self._criar_spin(0.35, 0.01, 100.0, 2, " m")
        self._spin_peso_crit = self._criar_spin(0.8, 0.0, 10.0, 2)
        self._spin_peso_perp = self._criar_spin(0.5, 0.0, 10.0, 2)
        form_plano.addRow("passo_m / step [m]:", self._spin_passo)
        form_plano.addRow("comprimento_max_m / max length [m]:", self._spin_comprimento_max)
        form_plano.addRow("raio_min_curvatura_m / min bend radius [m]:", self._spin_raio)
        form_plano.addRow("peso_criticidade / criticality weight:", self._spin_peso_crit)
        form_plano.addRow("peso_perpendicularidade / perp. weight:", self._spin_peso_perp)
        forma.addWidget(grupo_plano)

        grupo_pesos = QGroupBox("🎯 Criticidade / Criticality")
        form_pesos = QFormLayout(grupo_pesos)
        self._spin_p_fissura = self._criar_spin(0.7, 0.0, 10.0, 2)
        self._spin_p_termal = self._criar_spin(0.2, 0.0, 10.0, 2)
        self._spin_p_regiao = self._criar_spin(0.2, 0.0, 10.0, 2)
        self._spin_fator_diag = self._criar_spin(1.5, 1.0, 10.0, 2)
        form_pesos.addRow("peso_fissura / crack weight:", self._spin_p_fissura)
        form_pesos.addRow("peso_termal / thermal weight:", self._spin_p_termal)
        form_pesos.addRow("peso_regiao / region weight:", self._spin_p_regiao)
        form_pesos.addRow("fator_diagonal / diagonal factor:", self._spin_fator_diag)
        forma.addWidget(grupo_pesos)
        forma.addStretch(1)

        self._dock_params = QDockWidget("⚙️ Parâmetros / Parameters", self)
        self._dock_params.setWidget(painel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._dock_params)

        for spin in (
            self._spin_p_fissura, self._spin_p_termal, self._spin_p_regiao,
            self._spin_fator_diag,
        ):
            spin.valueChanged.connect(self._ao_mudar_pesos)
        for spin in (
            self._spin_passo, self._spin_comprimento_max, self._spin_raio,
            self._spin_peso_crit, self._spin_peso_perp,
        ):
            spin.valueChanged.connect(self._ao_mudar_plano)

        # Dock de camadas / Layers dock
        painel_camadas = QWidget()
        forma_camadas = QVBoxLayout(painel_camadas)
        forma_camadas.setContentsMargins(8, 8, 8, 8)
        self._check_ortofoto = QCheckBox("🖼️ Ortofoto / Orthophoto")
        self._check_ortofoto.setChecked(True)
        self._check_crit = QCheckBox("🗺️ Criticidade / Criticality map")
        self._check_crit.setChecked(True)
        self._check_crit.setEnabled(False)
        self._check_mascara = QCheckBox("🔍 Esqueleto de fissuras / Crack skeleton")
        self._check_mascara.setChecked(True)
        self._check_mascara.setEnabled(False)
        self._check_termal = QCheckBox("🌡️ Anomalia térmica / Thermal anomaly")
        self._check_termal.setEnabled(False)
        for check in (
            self._check_ortofoto, self._check_crit,
            self._check_mascara, self._check_termal,
        ):
            check.toggled.connect(self._atualizar_overlays)
            forma_camadas.addWidget(check)
        forma_camadas.addSpacing(8)
        self._rotulo_rota = QLabel("Rota / Route: —")
        forma_camadas.addWidget(self._rotulo_rota)
        forma_camadas.addStretch(1)

        self._dock_camadas = QDockWidget("👁️ Camadas / Layers", self)
        self._dock_camadas.setWidget(painel_camadas)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._dock_camadas)
        self.tabifyDockWidget(self._dock_params, self._dock_camadas)
        self._dock_params.raise_()

        # Dock modal/OSP (Fase 1b): pontos ótimos de sensores via FEA modal.
        painel_modal = QWidget()
        forma_modal = QVBoxLayout(painel_modal)
        forma_modal.setContentsMargins(8, 8, 8, 8)

        grupo_dim = QGroupBox("📐 Fachada / Façade")
        form_dim = QFormLayout(grupo_dim)
        self._spin_modal_largura = self._criar_spin(8.0, 0.1, 10000.0, 2, " m")
        self._spin_modal_altura = self._criar_spin(6.0, 0.1, 10000.0, 2, " m")
        self._spin_modal_largura.setToolTip(
            "Extensões u/v usadas SÓ quando não há ortofoto/nuvem carregada "
            "(senão vêm da transformação da cena) / u/v extents used ONLY "
            "when no orthophoto/cloud is loaded"
        )
        form_dim.addRow("largura_u / width [m]:", self._spin_modal_largura)
        form_dim.addRow("altura_v / height [m]:", self._spin_modal_altura)
        forma_modal.addWidget(grupo_dim)

        grupo_placa = QGroupBox("🧱 Placa / Plate")
        form_placa = QFormLayout(grupo_placa)
        self._spin_modal_espessura = self._criar_spin(0.4, 0.01, 10.0, 2, " m")
        self._combo_modal_material = QComboBox()
        self._combo_modal_material.addItems(sorted(CATÁLOGO_MECÂNICO))
        self._combo_modal_material.setCurrentText("tijolo")
        self._combo_modal_apoios = QComboBox()
        self._combo_modal_apoios.addItems(["simples", "engastado"])
        self._spin_modal_n_sensores = self._criar_spin_int(8, 1, 500)
        self._spin_modal_n_modos = self._criar_spin_int(6, 1, 100)
        self._spin_modal_n_modos.setToolTip(
            "Nº de modos alvo do autoproblema (<= nº de pontos) / Number of "
            "target modes (<= number of points)"
        )
        self._spin_modal_gauge = self._criar_spin(10.0, 0.0, 1000.0, 2, " m")
        self._spin_modal_gauge.setToolTip(
            "Gauge length do DAS/DSS (0 desativa a detectabilidade) / DAS/DSS "
            "gauge length (0 disables detectability)"
        )
        self._combo_modal_criterio = QComboBox()
        self._combo_modal_criterio.addItems(["deslocamento", "curvatura"])
        self._combo_modal_criterio.setToolTip(
            "Observável do EffI: deslocamento (acelerômetro) ou ‖κx‖ "
            "(curvatura, DAS puro) / EffI observable: displacement "
            "(accelerometer) or ‖κx‖ (curvature, pure DAS)"
        )
        self._check_modal_contorno = QCheckBox(
            "usar contorno da nuvem / use cloud outline"
        )
        self._check_modal_contorno.setToolTip(
            "Domínio mascarado pela 'valida' da projeção da nuvem (furos e "
            "contorno real) / Masked domain from the cloud projection "
            "('valida'): openings and real outline"
        )
        self._spin_modal_raio = self._criar_spin(0.5, 0.01, 100.0, 2, " m")
        self._spin_modal_raio.setToolTip(
            "Raio de influência de cada ponto ao virar região prioritária / "
            "Influence radius when applying as priority region"
        )
        form_placa.addRow("espessura / thickness:", self._spin_modal_espessura)
        form_placa.addRow("material:", self._combo_modal_material)
        form_placa.addRow("apoios / supports:", self._combo_modal_apoios)
        form_placa.addRow("nº pontos / points:", self._spin_modal_n_sensores)
        form_placa.addRow("nº modos / modes:", self._spin_modal_n_modos)
        form_placa.addRow("gauge_length:", self._spin_modal_gauge)
        form_placa.addRow("critério / criterion:", self._combo_modal_criterio)
        form_placa.addRow(self._check_modal_contorno)
        form_placa.addRow("raio_região / region radius:", self._spin_modal_raio)
        forma_modal.addWidget(grupo_placa)

        self._botao_calcular_modal = QPushButton("🧮 Calcular pontos ótimos / Calculate optimal points")
        self._botao_aplicar_modal = QPushButton("✅ Aplicar como regiões prioritárias / Apply as priority regions")
        self._botao_aplicar_modal.setEnabled(False)
        self._botao_calcular_modal.clicked.connect(self._ao_clicar_calcular_modal)
        self._botao_aplicar_modal.clicked.connect(self._ao_aplicar_regioes_modal)
        forma_modal.addWidget(self._botao_calcular_modal)
        forma_modal.addWidget(self._botao_aplicar_modal)
        self._rotulo_modal = QLabel("Pontos / Points: —")
        self._rotulo_modal.setWordWrap(True)
        forma_modal.addWidget(self._rotulo_modal)
        forma_modal.addStretch(1)

        self._dock_modal = QDockWidget("🧊 Modal/OSP", self)
        self._dock_modal.setWidget(painel_modal)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._dock_modal)
        self.tabifyDockWidget(self._dock_params, self._dock_modal)
        self._dock_params.raise_()

        # Dock Regiões & Materiais (Fase 3): desenho de regiões prioritárias,
        # paint brush de material e classificação automática (regras, MVP).
        painel_rm = QWidget()
        forma_rm = QVBoxLayout(painel_rm)
        forma_rm.setContentsMargins(8, 8, 8, 8)

        grupo_reg = QGroupBox("🖌️ Regiões prioritárias / Priority regions")
        form_reg = QFormLayout(grupo_reg)
        self._combo_peso_regiao = QComboBox()
        self._combo_peso_regiao.addItems([f"{p:.1f}" for p in PESOS_REGIAO])
        self._combo_peso_regiao.setCurrentText("1.0")
        form_reg.addRow("peso / weight:", self._combo_peso_regiao)
        self._botao_regiao_desenhar = QPushButton("➕ Desenhar região / Draw region")
        self._botao_regiao_concluir = QPushButton("✔ Concluir região / Finish region")
        self._botao_regiao_concluir.setEnabled(False)
        self._botao_regiao_limpar = QPushButton("🧹 Limpar regiões / Clear regions")
        self._botao_regiao_salvar = QPushButton("💾 Salvar máscara... / Save mask...")
        self._botao_regiao_carregar = QPushButton("📂 Carregar máscara... / Load mask...")
        for botao in (
            self._botao_regiao_desenhar, self._botao_regiao_concluir,
            self._botao_regiao_limpar, self._botao_regiao_salvar,
            self._botao_regiao_carregar,
        ):
            form_reg.addRow(botao)
        self._rotulo_regioes = QLabel("Regiões / Regions: 0")
        self._rotulo_regioes.setWordWrap(True)
        form_reg.addRow(self._rotulo_regioes)
        forma_rm.addWidget(grupo_reg)

        grupo_mat = QGroupBox("🧱 Mapa de materiais / Material map")
        form_mat = QFormLayout(grupo_mat)
        self._combo_material = QComboBox()
        self._combo_material.addItems(sorted(CATALOGO_MATERIAIS))
        self._combo_material.setCurrentText("tijolo")
        form_mat.addRow("material:", self._combo_material)
        self._spin_brush_raio = self._criar_spin(0.3, 0.01, 100.0, 2, " m")
        form_mat.addRow("raio do pincel / brush radius:", self._spin_brush_raio)
        self._botao_material_pintar = QPushButton("🖌 Pintar / Paint")
        self._botao_material_limpar = QPushButton("🧹 Limpar pintura / Clear paint")
        form_mat.addRow(self._botao_material_pintar)
        form_mat.addRow(self._botao_material_limpar)
        self._botao_classificar = QPushButton("🔎 Classificar (ML) / Classify")
        self._botao_classificar.setToolTip(
            "Sugestão por regras de textura (GLCM/LBP) — NÃO é modelo treinado; "
            "exige revisão antes de virar mapa / Rule-based texture suggestion "
            "(not a trained model); requires review before applying"
        )
        self._botao_classificar_aceitar = QPushButton(
            "✅ Aceitar sugestão / Accept suggestion"
        )
        self._botao_classificar_aceitar.setEnabled(False)
        form_mat.addRow(self._botao_classificar)
        form_mat.addRow(self._botao_classificar_aceitar)
        forma_rm.addWidget(grupo_mat)
        forma_rm.addStretch(1)

        self._dock_regioes = QDockWidget("🎨 Regiões & Materiais", self)
        self._dock_regioes.setWidget(painel_rm)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._dock_regioes)
        self.tabifyDockWidget(self._dock_params, self._dock_regioes)
        self._dock_params.raise_()

        self._botao_regiao_desenhar.clicked.connect(self._iniciar_desenho_regiao)
        self._botao_regiao_concluir.clicked.connect(self._concluir_desenho_regiao)
        self._botao_regiao_limpar.clicked.connect(self._limpar_regioes)
        self._botao_regiao_salvar.clicked.connect(self._salvar_mascara_regioes)
        self._botao_regiao_carregar.clicked.connect(self._carregar_mascara_regioes)
        self._botao_material_pintar.clicked.connect(self._alternar_modo_pintura)
        self._botao_material_limpar.clicked.connect(self._limpar_mapa_material)
        self._botao_classificar.clicked.connect(self._classificar_material_ml)
        self._botao_classificar_aceitar.clicked.connect(self._aceitar_classificacao)

        # Vista 3D (extra heritage3d/PyOpenGL) — ausente: degradação graciosa.
        self._dock_3d: Optional[QDockWidget] = None
        if HAS_GL:
            try:
                self._view_3d = _Vista3D()
                self._nuvem_gl = GLScatterPlotItem()
                self._rota_gl = GLLinePlotItem()
                self._origem_gl = GLScatterPlotItem(
                    size=14, color=(0.24, 0.47, 1.0, 1.0), pxMode=True
                )
                self._destino_gl = GLScatterPlotItem(
                    size=14, color=(1.0, 0.24, 0.24, 1.0), pxMode=True
                )
                self._pontos_modal_gl = GLScatterPlotItem(
                    size=10, color=(0.24, 0.47, 1.0, 1.0), pxMode=True
                )
                self._view_3d.addItem(self._nuvem_gl)
                self._view_3d.addItem(self._rota_gl)
                self._view_3d.addItem(self._origem_gl)
                self._view_3d.addItem(self._destino_gl)
                self._view_3d.addItem(self._pontos_modal_gl)
                self._view_3d.ponto_escolhido.connect(self._ao_ponto_3d_escolhido)
                dock_3d = QDockWidget("🧊 Vista 3D / 3D view", self)
                dock_3d.setWidget(self._view_3d)
                dock_3d.hide()
                self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock_3d)
                self._dock_3d = dock_3d
            except Exception:  # GL não inicializou (driver/offscreen)
                self._view_3d = None
                self._pontos_modal_gl = None

    def _montar_toolbar(self) -> None:
        toolbar = QToolBar("Heritage", self)
        self.addToolBar(toolbar)

        acao_ortofoto = toolbar.addAction("📂 Abrir ortofoto / Open orthophoto...")
        acao_ortofoto.triggered.connect(lambda: self._abrir_ortofoto_dialogo())
        acao_termal = toolbar.addAction("🌡️ Abrir térmica / Open thermal...")
        acao_termal.triggered.connect(lambda: self._abrir_termal_dialogo())

        acao_gerar = toolbar.addAction(
            "📷 Gerar ortofoto das fotos / Generate orthophoto from photos..."
        )
        acao_gerar.triggered.connect(lambda: self._abrir_dialogo_geracao_ortofoto())

        toolbar.addSeparator()

        acao_nuvem = toolbar.addAction(
            "🧊 Abrir nuvem de pontos / Open point cloud (PLY)..."
        )
        acao_nuvem.triggered.connect(lambda: self._abrir_nuvem_dialogo())
        self._acao_reerguer_3d = toolbar.addAction(
            "⤴️ Reerguer para 3D / Lift route to 3D"
        )
        self._acao_reerguer_3d.setEnabled(False)
        self._acao_reerguer_3d.triggered.connect(self._reerguer_para_3d)
        self._acao_exportar_3d = toolbar.addAction(
            "🗺️ Exportar GeoJSON 3D / Export GeoJSON-Z..."
        )
        self._acao_exportar_3d.setEnabled(False)
        self._acao_exportar_3d.triggered.connect(lambda: self._exportar_geojson_3d())
        self._acao_lua_3d = toolbar.addAction(
            "🌙 Gerar cenário MSE 3D (Lua) / Generate MSE 3D scenario (Lua)..."
        )
        self._acao_lua_3d.setEnabled(False)
        self._acao_lua_3d.triggered.connect(lambda: self._gerar_cenario_lua_3d())

        toolbar.addSeparator()

        self._botao_detectar = toolbar.addAction("🔍 Detectar fissuras / Detect cracks")
        self._botao_detectar.setEnabled(False)
        self._botao_detectar.triggered.connect(lambda: self._detectar())
        self._botao_planejar = toolbar.addAction("🧭 Planejar rota / Plan route")
        self._botao_planejar.setEnabled(False)
        self._botao_planejar.triggered.connect(lambda: self._planejar())

        toolbar.addSeparator()

        acao_exportar = toolbar.addAction("🗺️ Exportar GeoJSON / Export GeoJSON...")
        acao_exportar.triggered.connect(lambda: self._exportar_geojson())
        acao_geo = toolbar.addAction(
            "🌐 Exportar georreferenciado (GDAL) / Export georeferenced (GDAL)..."
        )
        acao_geo.triggered.connect(lambda: self._exportar_georreferenciado())
        acao_relatorio = toolbar.addAction("📄 Exportar relatório / Export report...")
        acao_relatorio.triggered.connect(lambda: self._exportar_relatorio())
        acao_lua = toolbar.addAction("🌙 Gerar cenário MSE (Lua) / Generate MSE scenario (Lua)...")
        acao_lua.triggered.connect(lambda: self._gerar_cenario_lua())
        acao_limpar = toolbar.addAction("🧹 Limpar rota / Clear route")
        acao_limpar.triggered.connect(self._limpar_rota)

    @staticmethod
    def _criar_spin(
        valor: float, minimo: float, maximo: float, decimais: int, sufixo: str = ""
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimo, maximo)
        spin.setDecimals(decimais)
        spin.setValue(valor)
        if sufixo:
            spin.setSuffix(sufixo)
        return spin

    def _criar_spin_int(
        self, valor: int, minimo: int, maximo: int
    ) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(minimo, maximo)
        spin.setValue(valor)
        return spin

    # ── Configurações atuais (spins → dataclasses) ──────────────────────────

    def _config_planejamento(self) -> ConfigPlanejamentoHeranca:
        return ConfigPlanejamentoHeranca(
            passo_m=self._spin_passo.value(),
            comprimento_max_m=self._spin_comprimento_max.value(),
            raio_minimo_curvatura_m=self._spin_raio.value(),
            peso_criticidade=self._spin_peso_crit.value(),
            peso_perpendicularidade=self._spin_peso_perp.value(),
        )

    def _pesos_criticidade(self) -> PesosCriticidade:
        return PesosCriticidade(
            peso_fissura=self._spin_p_fissura.value(),
            peso_termal=self._spin_p_termal.value(),
            peso_regiao=self._spin_p_regiao.value(),
            fator_diagonal=self._spin_fator_diag.value(),
        )

    # ── Carregamento de dados ───────────────────────────────────────────────

    def _carregar_ortofoto(
        self, caminho: str, gsd_m_px: Optional[float] = None
    ) -> Optional[Dict[str, Any]]:
        """Carrega a ortofoto e prepara a visualização base.

        Tenta primeiro sem GSD explícito (GeoTIFF georreferenciado resolve via
        GDAL quando instalado); se não for derivável, usa o valor do campo GSD
        do painel. Exibe o GSD efetivo e o CRS (quando houver).
        """
        try:
            info = carrega_ortofoto(caminho, gsd_m_px=gsd_m_px)
        except ValueError:
            if gsd_m_px is not None:
                QMessageBox.warning(
                    self, "Erro / Error",
                    f"Falha ao carregar ortofoto: GSD inválido ({gsd_m_px})",
                )
                return None
            try:
                info = carrega_ortofoto(caminho, gsd_m_px=self._spin_gsd.value())
            except (ValueError, OSError) as exc:
                QMessageBox.warning(
                    self, "Erro / Error", f"Falha ao carregar ortofoto: {exc}"
                )
                return None
        except OSError as exc:
            QMessageBox.warning(self, "Erro / Error", f"Falha ao carregar ortofoto: {exc}")
            return None
        self._aplicar_ortofoto(info, str(caminho))
        return info

    def _aplicar_ortofoto(self, info: Dict[str, Any], caminho: str) -> None:
        self._cinza = np.asarray(info["imagem"], dtype=float)
        self._gsd = float(info["gsd_m_px"])
        self._crs = info.get("crs")
        # Nova cena: descarta térmica, detecção e rota anteriores (shapes e
        # escalas podem não corresponder).
        self._anomalia = None
        self._resultado_deteccao = None
        self._criticidade = None
        self._plano = None
        self._origem = None
        self._destino = None
        self._limpar_resultado_modal()
        self._limpar_edicao_fase3()
        self._atualizar_campos_modal()

        self._em_atualizacao = True
        self._spin_gsd.setValue(self._gsd)
        self._spin_passo.setValue(self._gsd)  # passo da grade = resolução da ortofoto
        self._em_atualizacao = False

        self._rotulo_gsd.setText(f"GSD efetivo / Effective: {self._gsd:.4f} m/px")
        self._rotulo_crs.setText(f"CRS: {self._crs or '—'}")
        self._rotulo_detecao.setText("Fissuras / Cracks: —")
        self._rotulo_rota.setText("Rota / Route: —")

        self._atualizar_item_ortofoto()
        linhas, colunas = self._cinza.shape
        self._view.limpar()
        self._view._canvas.setRange(
            xRange=(0, colunas), yRange=(0, linhas), padding=0.02
        )

        self._check_mascara.setEnabled(False)
        self._check_termal.setEnabled(False)
        self._check_termal.setChecked(False)
        self._check_crit.setEnabled(False)
        self._botao_detectar.setEnabled(True)
        self._botao_planejar.setEnabled(False)
        self._atualizar_overlays()
        self.statusBar().showMessage(
            f"Ortofoto carregada / Orthophoto loaded: {Path(caminho).name} "
            f"({colunas}×{linhas}, GSD {self._gsd:.4f} m/px"
            f"{f', CRS {self._crs}' if self._crs else ''})"
        )

    def _atualizar_item_ortofoto(self) -> None:
        """Exibe a ortofoto: direta (pequena) ou tiled (gigapixel, Fase 4).

        Imagens com max(shape) <= `LIMITE_DIRETO` px usam o `ImageItem`
        existente (fluxo sem regressão); maiores constroem/reusam a pirâmide
        de tiles no cache em disco e usam `_ItemOrtofotoTiled` — só os tiles
        visíveis na câmera são decodificados.
        """
        if self._item_tiled is not None:
            self._view._canvas.removeItem(self._item_tiled)
            self._item_tiled = None
        if self._cinza is None:
            return
        if max(self._cinza.shape) <= LIMITE_DIRETO:
            self._item_ortofoto.setImage(self._cinza, levels=(0.0, 1.0))
            self._item_ortofoto.setRect(0, 0, self._cinza.shape[1], self._cinza.shape[0])
            return
        try:
            dados = np.round(
                np.clip(np.nan_to_num(self._cinza, nan=0.0), 0.0, 1.0) * 255.0
            ).astype(np.uint8)
            cache = Path(
                os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))
            ) / "alakoro" / "piramides"
            meta = constroi_piramide(dados, cache, nome=f"cena_{dados.shape[0]}x{dados.shape[1]}")
            self._item_tiled = _ItemOrtofotoTiled(
                cache / f"cena_{dados.shape[0]}x{dados.shape[1]}", meta
            )
            self._item_tiled.setZValue(-10)
            self._view._canvas.addItem(self._item_tiled)
            self._item_ortofoto.clear()
        except (TypeError, ValueError, OSError) as exc:
            self._item_ortofoto.setImage(self._cinza, levels=(0.0, 1.0))
            self.statusBar().showMessage(
                f"Tiling indisponível ({exc}); usando imagem direta / "
                f"direct image fallback"
            )

    def _carregar_termal(
        self,
        caminho: str,
        escala_c_por_dn: float = 0.01,
        offset_c: float = 0.0,
    ) -> Optional[np.ndarray]:
        """Carrega radiometria térmica 16-bit e derivaa anomalia [0,1].

        Sem térmica a GUI segue funcional: o overlay e o peso térmico só são
        habilitados após o carregamento bem-sucedido.
        """
        try:
            temperatura = carrega_termal(caminho, escala_c_por_dn, offset_c)
            self._anomalia = mapa_anomalia_termal(temperatura)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(
                self, "Erro / Error", f"Falha ao carregar térmica: {exc}"
            )
            return None
        self._anomalia_para_item()
        self._check_termal.setEnabled(True)
        self._atualizar_criticidade()  # recombina incluindo a anomalia
        self._atualizar_overlays()
        self.statusBar().showMessage(
            f"Térmica carregada / Thermal loaded: {Path(caminho).name} "
            f"({escala_c_por_dn} °C/DN, offset {offset_c} °C)"
        )
        return self._anomalia

    def _anomalia_para_item(self) -> None:
        if self._anomalia is None:
            return
        dados = np.nan_to_num(np.asarray(self._anomalia, dtype=float), nan=0.0)
        self._item_termal.setImage(dados, levels=(0.0, 1.0))
        self._item_termal.setColorMap(pg.colormap.get("plasma"))

    def _abrir_ortofoto_dialogo(self) -> None:
        caminho, _ = QFileDialog.getOpenFileName(
            self,
            "Abrir ortofoto / Open orthophoto",
            "",
            "Imagens / Images (*.png *.tif *.tiff *.jpg *.jpeg);;Todos / All (*)",
        )
        if caminho:
            self._carregar_ortofoto(caminho)

    def _abrir_termal_dialogo(self) -> None:
        caminho, _ = QFileDialog.getOpenFileName(
            self,
            "Abrir térmica / Open thermal",
            "",
            "Radiometria 16-bit / Radiometry 16-bit (*.png *.tif *.tiff);;Todos / All (*)",
        )
        if not caminho:
            return
        dialogo = QDialog(self)
        dialogo.setWindowTitle("🌡️ Conversão térmica / Thermal conversion (DN → °C)")
        forma = QFormLayout(dialogo)
        spin_escala = self._criar_spin(0.01, 0.0001, 10.0, 4, " °C/DN")
        spin_offset = self._criar_spin(0.0, -10000.0, 10000.0, 2, " °C")
        spin_escala.setToolTip(
            "Escala de conversão T = DN·escala + offset. Padrão FLIR-type: "
            "0.01 °C/DN (use offset −273.15 se os DN estiverem em kelvin×100) / "
            "Conversion scale T = DN·scale + offset. FLIR-type default: 0.01 "
            "°C/DN (use offset −273.15 if DNs are in kelvin×100)"
        )
        forma.addRow("Escala / Scale:", spin_escala)
        forma.addRow("Offset:", spin_offset)
        botoes = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        botoes.accepted.connect(dialogo.accept)
        botoes.rejected.connect(dialogo.reject)
        forma.addRow(botoes)
        if dialogo.exec() == QDialog.DialogCode.Accepted:
            self._carregar_termal(caminho, spin_escala.value(), spin_offset.value())

    # ── Geração de ortofoto a partir de fotos (fotogrametria) ────────────────

    def _abrir_dialogo_geracao_ortofoto(self) -> None:
        """Pede o diretório de fotos e as opções, e inicia a geração."""
        diretorio = QFileDialog.getExistingDirectory(
            self, "Diretório com as fotos / Photos directory", ""
        )
        if not diretorio:
            return
        opcoes = self._dialogo_opcoes_geracao(diretorio)
        if opcoes is None:
            return
        self._gerar_ortofoto_das_fotos(diretorio, opcoes)

    def _dialogo_opcoes_geracao(self, dir_fotos: str) -> Optional[Dict[str, Any]]:
        """Diálogo simples de opções fotogramétricas (GSD alvo, qualidade, GPU, método).

        Returns
        -------
        dict | None
            Kwargs para :meth:`_gerar_ortofoto_das_fotos` (``gsd_alvo_m_px``
            None quando 0 = automático), ou None se cancelado. O método
            "malha" usa o GSD alvo como resolução da projeção ortográfica
            (default 0,02 m/px quando 0 = automático).
        """
        dialogo = QDialog(self)
        dialogo.setWindowTitle("📷 Geração de ortofoto / Orthophoto generation")
        forma = QFormLayout(dialogo)
        rotulo_dir = QLabel(f"Fotos / Photos: {dir_fotos}")
        rotulo_dir.setWordWrap(True)
        forma.addRow(rotulo_dir)

        spin_gsd = self._criar_spin(0.0, 0.0, 10.0, 4, " m/px")
        spin_gsd.setToolTip(
            "0 = automático: deixa o ODM decidir a resolução / let ODM pick; "
            "no método 'malha' 0 usa 0,02 m/px / in the 'mesh' method 0 "
            "uses 0.02 m/px"
        )
        forma.addRow("GSD alvo [m/px] (0 = automático):", spin_gsd)

        combo_qualidade = QComboBox()
        combo_qualidade.addItems(["high", "medium", "low"])
        combo_qualidade.setCurrentText("medium")
        forma.addRow("Qualidade / Quality:", combo_qualidade)

        check_gpu = QCheckBox("Usar GPU (CUDA) / Use GPU (CUDA)")
        forma.addRow(check_gpu)

        combo_metodo = QComboBox()
        combo_metodo.addItems(["auto", "odm", "colmap", "malha"])
        combo_metodo.setToolTip(
            "auto = ODM (Docker) quando disponível, senão COLMAP+OpenMVS; "
            "odm = OpenDroneMap via Docker; colmap = só reconstrução densa, "
            "sem ortofoto (mensagem orientada ao final); malha = COLMAP+OpenMVS "
            "texturizado + projeção ortográfica própria — ortofoto SEM Docker / "
            "mesh = textured COLMAP+OpenMVS reconstruction + own orthographic "
            "projection — orthophoto WITHOUT Docker"
        )
        forma.addRow("Método / Method:", combo_metodo)

        botoes = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        botoes.accepted.connect(dialogo.accept)
        botoes.rejected.connect(dialogo.reject)
        forma.addRow(botoes)

        if dialogo.exec() != QDialog.DialogCode.Accepted:
            return None
        gsd = spin_gsd.value()
        return {
            "gsd_alvo_m_px": gsd if gsd > 0 else None,
            "qualidade": combo_qualidade.currentText(),
            "usar_gpu": check_gpu.isChecked(),
            "metodo": combo_metodo.currentText(),
        }

    def _gerar_ortofoto_das_fotos(
        self, dir_fotos: str, cfg_kwargs: Dict[str, Any]
    ) -> Optional[QThread]:
        """Gera a ortofoto a partir de um diretório de fotos (worker em thread).

        Roda :func:`alakoro.heritage.fotogrametria.gera_ortofoto` (ou, com
        ``metodo="malha"``, :func:`~alakoro.heritage.fotogrametria.gerar_reconstrucao_colmap`
        com texturização seguida de
        :func:`~alakoro.heritage.fotogrametria.gera_ortofoto_da_malha`) fora da
        thread da UI, com progresso reportado por sinal (thread-safe) e erros
        exibidos em ``QMessageBox.warning`` (padrão `_ao_erro_worker`).

        Parameters
        ----------
        dir_fotos : str | Path
            Diretório com pelo menos 3 fotos (.jpg/.jpeg/.tif/.tiff/.png).
        cfg_kwargs : dict
            Argumentos opcionais de ``ConfigFotogrametria``
            (``gsd_alvo_m_px``, ``qualidade``, ``usar_gpu``,
            ``sistema_referencia``, ``dir_saida``) mais ``metodo``
            ("auto"/"odm"/"colmap"/"malha"; padrão "auto"). No método "malha",
            ``gsd_alvo_m_px`` (ou 0,02 m/px quando ausente/0) é a resolução
            da projeção ortográfica da malha texturizada.

        Returns
        -------
        QThread | None
            Thread do worker, ou None se não foi possível iniciar.
        """
        dir_fotos = Path(dir_fotos)
        kwargs = dict(cfg_kwargs)
        metodo = kwargs.pop("metodo", "auto")
        saida = Path(kwargs.pop("dir_saida", dir_fotos.parent / f"{dir_fotos.name}_alakoro"))
        if metodo == "malha":
            kwargs["texturizar"] = True
        try:
            cfg = ConfigFotogrametria(dir_fotos=dir_fotos, dir_saida=saida, **kwargs)
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(
                self, "Erro / Error", f"Opções de geração inválidas: {exc}"
            )
            return None

        self._progresso_geracao = QProgressDialog(
            "Gerando ortofoto a partir das fotos / Generating orthophoto from photos...",
            "", 0, 100, self,
        )
        self._progresso_geracao.setCancelButton(None)  # MVP: sem cancelamento
        self._progresso_geracao.setWindowModality(Qt.WindowModality.ApplicationModal)
        self._progresso_geracao.setMinimumDuration(0)
        self._progresso_geracao.setValue(0)
        self._progresso_geracao.show()

        if metodo == "malha":
            gsd = cfg.gsd_alvo_m_px if (cfg.gsd_alvo_m_px or 0.0) > 0 else 0.02
            tarefa = self._tarefa_ortofoto_da_malha(cfg, gsd)
        else:
            def tarefa() -> Dict[str, Any]:
                return gera_ortofoto(
                    cfg, metodo=metodo, progresso=self._emite_progresso_geracao
                )

        thread = self._iniciar_worker(
            tarefa=tarefa,
            ao_finalizar=self._ao_geracao_concluida,
            titulo_progresso="Gerando ortofoto / Generating orthophoto...",
            titulo_erro="Falha na geração da ortofoto",
            mostrar_progresso=False,
        )
        if thread is None:
            self._fechar_progresso_geracao()
            return None
        # Garante o fechamento do progresso dedicado também no caminho de erro.
        self._worker.erro.connect(self._fechar_progresso_geracao)
        return thread

    def _tarefa_ortofoto_da_malha(
        self, cfg: ConfigFotogrametria, resolucao_m_px: float
    ) -> Callable[[], Dict[str, Any]]:
        """Monta a tarefa do método "malha": reconstrução texturizada → projeção.

        Executa :func:`~alakoro.heritage.fotogrametria.gerar_reconstrucao_colmap`
        com ``cfg.texturizar=True`` (COLMAP + OpenMVS, sem Docker) e projeta a
        malha texturizada com
        :func:`~alakoro.heritage.fotogrametria.gera_ortofoto_da_malha` na
        resolução solicitada. O progresso da reconstrução ocupa [0, 0,7] e o
        da projeção [0,7, 1,0] (frações emissão por sinal, thread-safe).

        Parameters
        ----------
        cfg : ConfigFotogrametria
            Configuração já com ``texturizar=True``.
        resolucao_m_px : float
            Resolução da ortofoto projetada [m/pixel] (> 0).

        Returns
        -------
        callable
            Tarefa sem argumentos, adequada ao `_WorkerHeritage`.
        """

        def tarefa() -> Dict[str, Any]:
            n_fotos = len(valida_fotos(cfg.dir_fotos, cfg.sistema_referencia))
            self._emite_progresso_geracao(
                0.0, f"{n_fotos} fotos válidas — método MALHA (COLMAP+OpenMVS, sem Docker)"
            )
            gerar_reconstrucao_colmap(cfg, executar=True)
            self._emite_progresso_geracao(
                0.7, "Reconstrução densa concluída — projetando malha texturizada / "
                "dense reconstruction done — projecting textured mesh"
            )
            resultado = gera_ortofoto_da_malha(
                cfg,
                resolucao_m_px=resolucao_m_px,
                progresso=lambda fracao, mensagem: self._emite_progresso_geracao(
                    0.7 + 0.3 * fracao, mensagem
                ),
            )
            resultado["n_fotos"] = n_fotos
            return resultado

        return tarefa

    def _emite_progresso_geracao(self, fracao: float, mensagem: str) -> None:
        """Callback de progresso chamado na thread do worker (emite sinal)."""
        self.geracao_ortofoto_progresso.emit(fracao, mensagem)

    def _ao_progresso_geracao(self, fracao: float, mensagem: str) -> None:
        progresso = self._progresso_geracao  # referência local: blinda contra
        if progresso is None:                # eventos pós-fechamento/destruição
            return
        fracao = max(0.0, min(1.0, float(fracao)))
        progresso.setValue(int(fracao * 100))
        progresso.setLabelText(mensagem)

    def _fechar_progresso_geracao(self, *_args) -> None:
        if self._progresso_geracao is not None:
            self._progresso_geracao.close()
            self._progresso_geracao = None

    def _ao_geracao_concluida(self, resultado: Dict[str, Any]) -> None:
        """Carrega a ortofoto gerada (pede o GSD se não derivável) e avisa."""
        self._fechar_progresso_geracao()
        gsd = resultado.get("gsd_m_px")
        if gsd is None:
            gsd, ok = QInputDialog.getDouble(
                self,
                "GSD da ortofoto gerada / Generated orthophoto GSD",
                "Resolução espacial [m/px]:",
                0.01, 0.0001, 1000.0, 4,
            )
            if not ok or gsd <= 0:
                self.statusBar().showMessage(
                    "GSD não informado — ortofoto gerada mas não carregada / "
                    "GSD missing — orthophoto generated but not loaded"
                )
                self.geracao_ortofoto_concluida.emit(resultado)
                return
        info = self._carregar_ortofoto(
            str(resultado["caminho_ortofoto"]), gsd_m_px=float(gsd)
        )
        if info is not None:
            QMessageBox.information(
                self, "Ortofoto gerada / Orthophoto generated",
                f"Método / Method: {resultado['metodo'].upper()}\n"
                f"Fotos / Photos: {resultado['n_fotos']}\n"
                f"GSD: {float(gsd):.4f} m/px",
            )
        self.geracao_ortofoto_concluida.emit(resultado)

    # ── Extensão 3D: nuvem de pontos → projeção → rota 3D ──────────────────

    def _abrir_nuvem_dialogo(self) -> None:
        caminho, _ = QFileDialog.getOpenFileName(
            self,
            "Abrir nuvem de pontos / Open point cloud",
            "",
            "PLY (*.ply);;Todos / All (*)",
        )
        if caminho:
            self._abrir_nuvem(caminho)

    def _abrir_nuvem(
        self, caminho: str, resolucao_m_px: Optional[float] = None
    ) -> bool:
        """Carrega um PLY, projeta no plano da fachada e abre como "ortofoto".

        A imagem de profundidade normalizada [0,1] vira a ortofoto da janela
        (GSD = resolução da projeção [m/px]), permitindo planejar com o fluxo
        2D existente e depois "reerguer" a rota para 3D. Nuvem volumétrica
        demais (variância fora do plano > 30%) é recusada com aviso orientado.

        Parameters
        ----------
        caminho : str
            Arquivo ``.ply`` (ver limitações do parser em
            `alakoro.heritage.nuvem`).
        resolucao_m_px : float, opcional
            Resolução da projeção [m/pixel]; padrão `ConfigRota3D`.

        Returns
        -------
        bool
            True se a nuvem foi carregada e projetada.
        """
        cfg3d = ConfigRota3D()
        resolucao = float(resolucao_m_px) if resolucao_m_px else cfg3d.resolucao_m_px
        try:
            nuvem = carrega_ply(caminho)
            pontos = nuvem["pontos"]
            plano = ajusta_plano(pontos)
            fora = float(plano["explica_variancia"]["fora_do_plano"])
            if fora > cfg3d.max_variancia_fora_plano:
                QMessageBox.warning(
                    self, "Aviso / Warning",
                    f"Nuvem volumétrica demais para o MVP 3D (variância fora do "
                    f"plano {fora:.1%} > {cfg3d.max_variancia_fora_plano:.0%}). "
                    f"Recorte a fachada (torre/abside) na nuvem e tente novamente. / "
                    f"Crop the façade region and try again.",
                )
                return False
            uv, profundidade = projeta_para_plano(pontos, plano)
            imagem = imagem_de_profundidade(uv, profundidade, resolucao)
        except (OSError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(
                self, "Erro / Error", f"Falha ao abrir nuvem de pontos: {exc}"
            )
            return False

        self._nuvem = pontos
        self._uv_nuvem = uv
        self._plano_nuvem = plano
        self._imagem_nuvem = imagem
        self._rota_3d = None
        self._origem_3d = None
        self._destino_3d = None
        self._camera_3d_enquadrada = False
        self._limpar_resultado_modal()
        self._atualizar_campos_modal()

        profundidade_img = imagem["profundidade"]
        pmin = float(np.nanmin(profundidade_img))
        pmax = float(np.nanmax(profundidade_img))
        cinza = (profundidade_img - pmin) / max(pmax - pmin, 1.0e-12)
        info = {"imagem": cinza, "gsd_m_px": resolucao, "crs": None}
        self._aplicar_ortofoto(info, str(caminho))
        if self._dock_3d is not None:
            self._dock_3d.show()
        self._acao_reerguer_3d.setEnabled(True)
        self._atualizar_vista_3d()
        self.statusBar().showMessage(
            f"Nuvem 3D carregada / Point cloud loaded: {len(pontos)} pontos, "
            f"projeção {imagem['profundidade'].shape[1]}×{imagem['profundidade'].shape[0]} "
            f"@ {resolucao:.3f} m/px"
        )
        return True

    def _celulas_para_uv_m(self, rota) -> np.ndarray:
        """Converte células (linha, coluna) da grade projetada em uv [m]."""
        transformacao = self._imagem_nuvem["transformacao"]
        umin = float(transformacao["umin"])
        vmin = float(transformacao["vmin"])
        res = float(transformacao["resolucao_m_px"])
        uv = np.empty((len(rota), 2), dtype=float)
        for i, (linha, coluna) in enumerate(rota):
            uv[i, 0] = umin + (float(coluna) + 0.5) * res
            uv[i, 1] = vmin + (float(linha) + 0.5) * res
        return uv

    def _reerguer_para_3d(self) -> bool:
        """Retro-projeta a rota 2D planejada colando-a na superfície 3D.

        Requer uma nuvem aberta e uma rota 2D válida (`self._plano`). Gera
        `self._rota_3d` ((N, 3) [m]) e habilita as exportações 3D.
        """
        if self._nuvem is None or self._imagem_nuvem is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Abra uma nuvem de pontos (PLY) antes de reerguer / "
                "Open a point cloud (PLY) before lifting",
            )
            return False
        rota_2d = (self._plano or {}).get("rota", [])
        if len(rota_2d) < 2:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Planeje uma rota 2D na projeção antes de reerguer para 3D / "
                "Plan a 2D route on the projection before lifting to 3D",
            )
            return False
        uv_rota = self._celulas_para_uv_m(rota_2d)
        pontos_3d = cola_na_superficie(uv_rota, self._nuvem, self._uv_nuvem)
        self._rota_3d = pontos_3d
        diferencas = np.diff(pontos_3d, axis=0)
        comprimento = float(np.sum(np.linalg.norm(diferencas, axis=1)))
        self._rotulo_rota.setText(
            f"Rota 3D / 3D route: {comprimento:.2f} m • {len(pontos_3d)} vértices"
        )
        self._acao_exportar_3d.setEnabled(True)
        self._acao_lua_3d.setEnabled(True)
        self._atualizar_vista_3d()
        self.statusBar().showMessage(f"Rota reerguida para 3D / Lifted to 3D: {comprimento:.2f} m")
        return True

    def _exportar_geojson_3d(self, caminho: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Exporta a rota 3D como GeoJSON (LineString Z, metros)."""
        if self._rota_3d is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Reerguer a rota para 3D antes de exportar / Lift the route to 3D first"
            )
            return None
        if caminho is None:
            caminho, _ = QFileDialog.getSaveFileName(
                self, "Exportar GeoJSON 3D / Export GeoJSON-Z",
                "rota_fibra_3d.geojson", "GeoJSON (*.geojson *.json)",
            )
            if not caminho:
                return None
        dados = rota_para_geojson_3d(
            self._rota_3d, sistema_referencia=self._crs or "local"
        )
        Path(caminho).write_text(
            json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.statusBar().showMessage(f"GeoJSON 3D exportado / Exported: {caminho}")
        return dados

    def _gerar_cenario_lua_3d(self, caminho: Optional[str] = None) -> Optional[str]:
        """Gera o cenário Lua MSE 3D (rota colada na superfície + fixação)."""
        if self._rota_3d is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Reerguer a rota para 3D antes de gerar o cenário / Lift the route first"
            )
            return None
        if caminho is None:
            caminho, _ = QFileDialog.getSaveFileName(
                self, "Gerar cenário MSE 3D (Lua) / Generate MSE 3D scenario (Lua)",
                "cenario_heritage_3d.lua", "Lua (*.lua)",
            )
            if not caminho:
                return None
        try:
            transformacao = (self._imagem_nuvem or {}).get("transformacao") or {}
            cfg3d = ConfigRota3D(
                resolucao_m_px=float(transformacao.get("resolucao_m_px", 0.02))
            )
            codigo = geometria_3d_para_lua(
                self._rota_3d,
                config=cfg3d,
                mapa_criticidade=self._criticidade,
            )
            try:
                from alakoro.mse.cenarios import carrega_cenario_lua

                carrega_cenario_lua(lua=codigo)
            except ImportError:
                pass  # lupa indisponível: salva sem validação
            Path(caminho).write_text(codigo, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 - relatado à GUI
            QMessageBox.warning(
                self, "Erro / Error", f"Falha ao gerar cenário Lua 3D: {exc}"
            )
            return None
        QMessageBox.information(
            self, "Cenário MSE 3D / MSE 3D scenario",
            f"Cenário salvo / Scenario saved: {caminho}",
        )
        self.statusBar().showMessage(f"Cenário MSE 3D salvo / MSE 3D scenario saved: {caminho}")
        return codigo

    def _atualizar_vista_3d(self) -> None:
        """Atualiza a vista OpenGL (nuvem subamostrada + rota 3D), se houver GL.

        Na primeira nuvem carregada enquadra a câmera no centro da nuvem
        (distância proporcional à extensão) — sem isso a vista fica aparentemente
        vazia, pois a câmera padrão mira a origem do sistema de coordenadas.
        """
        if self._view_3d is None:
            return
        try:
            if self._nuvem is not None:
                pontos = self._nuvem
                max_pontos = 50_000
                if len(pontos) > max_pontos:
                    indices = np.linspace(0, len(pontos) - 1, max_pontos).astype(int)
                    pontos = pontos[indices]
                self._nuvem_gl.setData(
                    pos=pontos, size=2, color=(0.7, 0.7, 0.75, 0.5), pxMode=True
                )
                self._view_3d.definir_nuvem_pick(pontos)
                if not self._camera_3d_enquadrada:
                    centro = self._nuvem.mean(axis=0)
                    extensao = float(
                        np.linalg.norm(self._nuvem.max(0) - self._nuvem.min(0))
                    )
                    self._view_3d.setCameraPosition(
                        pos=pg.Vector(*centro.tolist()),
                        distance=max(2.0 * extensao, 1.0e-3),
                        elevation=25,
                        azimuth=-60,
                    )
                    self._camera_3d_enquadrada = True
            if self._rota_3d is not None:
                self._rota_gl.setData(
                    pos=self._rota_3d, color=(1.0, 0.25, 0.25, 1.0), width=3
                )
            self._origem_gl.setData(
                pos=np.asarray(self._origem_3d).reshape(1, 3)
                if self._origem_3d is not None
                else np.empty((0, 3))
            )
            self._destino_gl.setData(
                pos=np.asarray(self._destino_3d).reshape(1, 3)
                if self._destino_3d is not None
                else np.empty((0, 3))
            )
            if self._pontos_modal_gl is not None:
                self._pontos_modal_gl.setData(pos=self._pontos_modal_3d())
        except Exception:
            pass  # falha de renderização (offscreen/driver): degradação silenciosa

    def _pontos_modal_3d(self) -> np.ndarray:
        """Pontos ótimos do OSP modal "colados" na superfície 3D (vazio se s/nuvem)."""
        if (
            self._pontos_modal_uv is None
            or self._nuvem is None
            or self._uv_nuvem is None
        ):
            return np.empty((0, 3))
        try:
            return cola_na_superficie(self._pontos_modal_uv, self._nuvem, self._uv_nuvem)
        except Exception:  # noqa: BLE001 - degradação: sem marcadores 3D
            return np.empty((0, 3))

    # ── Overlays ────────────────────────────────────────────────────────────

    def _atualizar_overlays(self) -> None:
        self._item_ortofoto.setVisible(
            self._check_ortofoto.isChecked() and self._cinza is not None
        )
        self._view._imagem.setVisible(
            self._check_crit.isChecked() and self._criticidade is not None
        )
        self._item_esqueleto.setVisible(
            self._check_mascara.isChecked() and self._resultado_deteccao is not None
        )
        self._item_termal.setVisible(
            self._check_termal.isChecked() and self._anomalia is not None
        )

    def _atualizar_criticidade(self) -> None:
        """Recombina o mapa de criticidade com os pesos atuais do painel."""
        if self._resultado_deteccao is None or self._gsd is None:
            return
        kwargs: Dict[str, Any] = {
            "densidade": self._resultado_deteccao["densidade"],
            "orientacao_rad": self._resultado_deteccao["orientacao_rad"],
        }
        if self._anomalia is not None:
            kwargs["anomalia_termal"] = self._anomalia
        if self._regioes_prioritarias is not None:
            kwargs["regioes_prioritarias"] = self._regioes_prioritarias
        self._criticidade = combina_criticidade(pesos=self._pesos_criticidade(), **kwargs)
        self._view.definir_criticidade(self._criticidade, passo_m=self._gsd)

    def _atualizar_metricas_deteccao(self) -> None:
        if self._resultado_deteccao is None:
            self._rotulo_detecao.setText("Fissuras / Cracks: —")
            return
        resultado = self._resultado_deteccao
        largura = float(resultado["largura_media_m"])
        texto_largura = f"{largura:.3f} m" if np.isfinite(largura) else "—"
        self._rotulo_detecao.setText(
            f"Fissuras / Cracks: {float(resultado['comprimento_total_m']):.2f} m | "
            f"largura média / mean width: {texto_largura}"
        )

    # ── Modal/OSP: pontos ótimos → regiões prioritárias (Fase 1b) ───────────

    def _transformacao_atual(self) -> Optional[Dict[str, Any]]:
        """`transformacao` pixel ↔ uv [m] da cena carregada (nuvem → ortofoto).

        Returns
        -------
        dict | None
            ``umin``/``vmin``/``resolucao_m_px`` (+ ``n_linhas``/``n_colunas``
            para a ortofoto 2D) ou None se nenhuma cena estiver aberta.
        """
        if self._imagem_nuvem is not None:
            transf = dict(self._imagem_nuvem["transformacao"])
            transf["n_linhas"], transf["n_colunas"] = np.asarray(
                self._imagem_nuvem["profundidade"]
            ).shape
            return transf
        if self._cinza is not None and self._gsd is not None:
            linhas, colunas = self._cinza.shape
            return {
                "umin": 0.0,
                "vmin": 0.0,
                "resolucao_m_px": float(self._gsd),
                "n_linhas": linhas,
                "n_colunas": colunas,
            }
        return None

    def _extensoes_fachada_m(self) -> Tuple[float, float]:
        """Extensões u/v da fachada [m] (transformação da cena ou spins do painel).

        Returns
        -------
        (float, float)
            ``(largura_u, altura_v)`` [m]. Com nuvem/ortofoto carregada vêm da
            transformação da cena; caso contrário dos spins do painel Modal.
        """
        transf = self._transformacao_atual()
        if transf is not None:
            res = float(transf["resolucao_m_px"])
            return float(transf["n_colunas"]) * res, float(transf["n_linhas"]) * res
        return (
            float(self._spin_modal_largura.value()),
            float(self._spin_modal_altura.value()),
        )

    def _atualizar_campos_modal(self) -> None:
        """Habilita os spins de dimensão só quando não há cena carregada."""
        tem_cena = self._transformacao_atual() is not None
        self._spin_modal_largura.setEnabled(not tem_cena)
        self._spin_modal_altura.setEnabled(not tem_cena)

    def _limpar_resultado_modal(self) -> None:
        """Descarta pontos/máscara do OSP modal (mantém regiões desenhadas)."""
        self._pontos_modal_uv = None
        self._resultado_modal = None
        self._mascara_osp = None
        self._regioes_prioritarias = None
        self._botao_aplicar_modal.setEnabled(False)
        self._rotulo_modal.setText("Pontos / Points: —")
        self._marcadores_modal_2d.setData([], [])
        self._recalcula_regioes_prioritarias()
        self._atualizar_vista_3d()

    def _limpar_edicao_fase3(self) -> None:
        """Descarta regiões desenhadas, mapa de materiais e sugestão ML."""
        self._modo_edicao = None
        self._vertices_em_desenho = []
        self._curva_desenho.setData([], [])
        self._botao_regiao_concluir.setEnabled(False)
        for regiao in self._regioes_desenhadas:
            item = regiao.get("item")
            if item is not None and item is not self._curva_desenho:
                self._view._canvas.removeItem(item)
        self._regioes_desenhadas = []
        self._mascara_regioes_desenhadas = None
        self._item_regioes.clear()
        self._rotulo_regioes.setText("Regiões / Regions: 0")
        self._mapa_material = None
        self._item_materiais.clear()
        self._item_sugestao.clear()
        self._sugestao_classificacao = None
        self._botao_classificar_aceitar.setEnabled(False)

    def _ao_clicar_calcular_modal(self) -> Optional[QThread]:
        """Roda `analise_modal_fachada` em thread de trabalho (não trava a UI)."""
        largura, altura = self._extensoes_fachada_m()
        if not np.isfinite(largura) or largura <= 0 or not np.isfinite(altura) or altura <= 0:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Dimensões da fachada inválidas (u/v devem ser > 0) / "
                "Invalid façade dimensions (u/v must be > 0)",
            )
            return None
        kwargs = dict(
            largura_m=float(largura),
            altura_m=float(altura),
            espessura_m=self._spin_modal_espessura.value(),
            material=self._combo_modal_material.currentText(),
            apoios=self._combo_modal_apoios.currentText(),
            n_sensores=int(self._spin_modal_n_sensores.value()),
            n_modos=int(self._spin_modal_n_modos.value()),
            gauge_length_m=self._spin_modal_gauge.value(),
            criterio=self._combo_modal_criterio.currentText(),
        )
        if self._check_modal_contorno.isChecked():
            if self._imagem_nuvem is None:
                QMessageBox.warning(
                    self, "Aviso / Warning",
                    "Abra uma nuvem de pontos antes de usar o contorno / "
                    "Open a point cloud before using the outline",
                )
                return None
            valida = np.asarray(self._imagem_nuvem["valida"], dtype=bool)
            kwargs["mascara_dominio"] = mascara_dominio_da_valida(
                valida, 24, 18
            )
        thread = self._iniciar_worker(
            tarefa=lambda: analise_modal_fachada(**kwargs),
            ao_finalizar=self._ao_modal_concluido,
            titulo_progresso="Calculando pontos ótimos (modal/OSP) / "
                             "Computing optimal points...",
            titulo_erro="Falha na análise modal",
            mostrar_progresso=True,
        )
        if thread is not None:
            self._botao_calcular_modal.setEnabled(False)
            self._worker.erro.connect(
                lambda *_args: self._botao_calcular_modal.setEnabled(True)
            )
        return thread

    def _ao_modal_concluido(self, resultado: Dict[str, Any]) -> None:
        """Exibe os pontos ótimos (overlay 2D + marcadores 3D) e habilita 'Aplicar'."""
        self._botao_calcular_modal.setEnabled(True)
        self._resultado_modal = resultado
        pontos = np.asarray(resultado["pontos_otimos_xy"], dtype=float)
        self._pontos_modal_uv = pontos
        self._botao_aplicar_modal.setEnabled(True)
        freq = np.asarray(resultado["frequencias_hz"], dtype=float)
        primeira = f"{float(freq[0]):.2f} Hz" if freq.size else "—"
        self._rotulo_modal.setText(
            f"Pontos / Points: {len(pontos)} | 1º modo / 1st mode: {primeira}"
        )
        self._atualizar_overlay_modal_2d()
        self._atualizar_vista_3d()
        self.statusBar().showMessage(
            f"OSP modal: {len(pontos)} pontos ótimos / optimal points calculados"
        )
        self.modal_concluido.emit(resultado)

    def _atualizar_overlay_modal_2d(self) -> None:
        """Sobrepõe os pontos ótimos no canvas 2D (scatter azul)."""
        transf = self._transformacao_atual()
        if self._pontos_modal_uv is None or transf is None:
            self._marcadores_modal_2d.setData([], [])
            return
        res = float(transf["resolucao_m_px"])
        umin = float(transf["umin"])
        vmin = float(transf["vmin"])
        cols = (self._pontos_modal_uv[:, 0] - umin) / res - 0.5
        lins = (self._pontos_modal_uv[:, 1] - vmin) / res - 0.5
        self._marcadores_modal_2d.setData(cols, lins)

    def _ao_aplicar_regioes_modal(self) -> None:
        """Rasteriza os pontos ótimos em máscara e recombina a criticidade.

        Replaneja automaticamente se origem/destino já estiverem definidos
        (mesmo padrão `_ao_mudar_pesos`).
        """
        if self._pontos_modal_uv is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Calcule os pontos ótimos antes de aplicar / "
                "Compute the optimal points before applying",
            )
            return
        if self._resultado_deteccao is None or self._gsd is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Detecte as fissuras antes de aplicar regiões prioritárias / "
                "Detect cracks before applying priority regions",
            )
            return
        transf = self._transformacao_atual()
        if transf is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Abra uma ortofoto ou nuvem antes de aplicar / "
                "Open an orthophoto or cloud before applying",
            )
            return
        densidade = np.asarray(self._resultado_deteccao["densidade"])
        try:
            self._mascara_osp = mascara_regioes_prioritarias(
                self._pontos_modal_uv,
                transf,
                n_linhas=densidade.shape[0],
                n_colunas=densidade.shape[1],
                raio_m=self._spin_modal_raio.value(),
            )
        except (TypeError, ValueError) as exc:
            QMessageBox.warning(
                self, "Erro / Error",
                f"Falha ao rasterizar regiões prioritárias: {exc}",
            )
            return
        self._recalcula_regioes_prioritarias()
        self._atualizar_overlays()
        self.statusBar().showMessage(
            f"Regiões do OSP aplicadas / OSP regions applied: "
            f"{int(self._mascara_osp.sum())} células / cells"
        )

    # ── Fase 3a — Regiões prioritárias desenhadas (polígono no canvas) ──────

    def _recalcula_regioes_prioritarias(self) -> None:
        """Junta as fontes de regiões (desenhadas + OSP modal) e recombina.

        Cada fonte é uma máscara float em [0, 1] (pesos/2 normalizados); a
        combinação é clip(soma, 0, 1) — sobreposição não acumula contribuição.
        Replaneja automaticamente se origem/destino estiverem definidos.
        """
        fontes = [
            m
            for m in (self._mascara_regioes_desenhadas, self._mascara_osp)
            if m is not None
        ]
        self._regioes_prioritarias = (
            une_mascaras(fontes) if fontes else None
        )
        self._atualizar_criticidade()
        if self._origem is not None:
            self._planejar(mostrar_progresso=False)

    def _iniciar_desenho_regiao(self) -> None:
        """Entra no modo de desenho: cliques no canvas adicionam vértices."""
        if self._cinza is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Abra uma ortofoto ou nuvem antes de desenhar / "
                "Open an orthophoto or cloud before drawing",
            )
            return
        self._modo_edicao = "regiao"
        self._vertices_em_desenho = []
        self._botao_regiao_concluir.setEnabled(True)
        self.statusBar().showMessage(
            "Clique no canvas para adicionar vértices da região / "
            "Click the canvas to add region vertices"
        )

    def _atualizar_preview_desenho(self) -> None:
        """Atualiza a linha de prévia do polígono em desenho."""
        if not self._vertices_em_desenho:
            self._curva_desenho.setData([], [])
            return
        lins = [l + 0.5 for l, _ in self._vertices_em_desenho]
        cols = [c + 0.5 for _, c in self._vertices_em_desenho]
        if len(self._vertices_em_desenho) > 2:
            lins = lins + [lins[0]]
            cols = cols + [cols[0]]
        self._curva_desenho.setData(cols, lins)

    def _concluir_desenho_regiao(self) -> None:
        """Rasteriza o polígono, adiciona como região ponderada e recombina."""
        if len(self._vertices_em_desenho) < 3:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "A região precisa de pelo menos 3 vértices / "
                "The region needs at least 3 vertices",
            )
            return
        peso = float(self._combo_peso_regiao.currentText().replace(",", "."))
        try:
            mascara = poligono_para_mascara(
                self._vertices_em_desenho, *self._cinza.shape
            )
        except ValueError as exc:
            QMessageBox.warning(self, "Erro / Error", f"Polígono inválido: {exc}")
            return
        if not mascara.any():
            QMessageBox.warning(
                self, "Aviso / Warning",
                "O polígono não cobre nenhuma célula da cena / "
                "The polygon covers no scene cell",
            )
            return
        nova = mascara_com_peso(mascara, peso)
        self._mascara_regioes_desenhadas = (
            nova
            if self._mascara_regioes_desenhadas is None
            else une_mascaras([self._mascara_regioes_desenhadas, nova])
        )
        fechada = self._vertices_em_desenho + [self._vertices_em_desenho[0]]
        item = self._view._canvas.plot(
            [c + 0.5 for _, c in fechada],
            [l + 0.5 for l, _ in fechada],
            pen=pg.mkPen((255, 170, 40), width=2),
        )
        item.setZValue(23)
        self._regioes_desenhadas.append(
            {"vertices": list(self._vertices_em_desenho), "peso": peso, "item": item}
        )
        self._modo_edicao = None
        self._vertices_em_desenho = []
        self._curva_desenho.setData([], [])
        self._botao_regiao_concluir.setEnabled(False)
        self._atualizar_overlay_regioes()
        pesos = ", ".join(f"{r['peso']:.1f}" for r in self._regioes_desenhadas)
        self._rotulo_regioes.setText(
            f"Regiões / Regions: {len(self._regioes_desenhadas)} "
            f"(pesos / weights: {pesos})"
        )
        self._recalcula_regioes_prioritarias()
        self.statusBar().showMessage(
            f"Região adicionada / Region added: peso / weight {peso:.1f}, "
            f"{int(mascara.sum())} células / cells"
        )

    def _atualizar_overlay_regioes(self) -> None:
        """Preenche o overlay translúcido com a máscara combinada de regiões."""
        if self._mascara_regioes_desenhadas is None:
            self._item_regioes.clear()
            return
        mascara = np.asarray(self._mascara_regioes_desenhadas, dtype=float)
        rgba = np.zeros((*mascara.shape, 4), dtype=np.uint8)
        rgba[..., 0] = 255
        rgba[..., 1] = 170
        rgba[..., 3] = (np.clip(mascara, 0.0, 1.0) * 90).astype(np.uint8)
        self._item_regioes.setImage(rgba, levels=(0, 255))
        self._item_regioes.setRect(0, 0, mascara.shape[1], mascara.shape[0])

    def _limpar_regioes(self) -> None:
        """Remove todas as regiões desenhadas (mantém as do OSP modal)."""
        for regiao in self._regioes_desenhadas:
            self._view._canvas.removeItem(regiao["item"])
        self._regioes_desenhadas = []
        self._mascara_regioes_desenhadas = None
        self._item_regioes.clear()
        self._rotulo_regioes.setText("Regiões / Regions: 0")
        self._recalcula_regioes_prioritarias()
        self.statusBar().showMessage("Regiões removidas / Regions cleared")

    def _salvar_mascara_regioes(self) -> None:
        """Persiste a máscara combinada de regiões (PNG uint8 ou GeoTIFF)."""
        mascara = (
            self._regioes_prioritarias
            if self._regioes_prioritarias is not None
            else self._mascara_regioes_desenhadas
        )
        if mascara is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Desenhe regiões ou aplique o OSP modal antes de salvar / "
                "Draw regions or apply modal OSP before saving",
            )
            return
        filtro = "PNG (*.png);;GeoTIFF (*.tif)" if HAS_GDAL else "PNG (*.png)"
        caminho, selecionado = QFileDialog.getSaveFileName(
            self, "Salvar máscara de regiões / Save regions mask",
            "regioes_prioritarias.png", filtro,
        )
        if not caminho:
            return
        try:
            if selecionado.startswith("GeoTIFF"):
                transf = self._transformacao_atual()
                if transf is None:
                    raise ValueError("cena sem transformacao (u/v [m])")
                crs, ok = QInputDialog.getText(
                    self, "CRS da máscara / Mask CRS",
                    "Sistema de referência / Reference system:",
                    text=self._crs or "EPSG:31983",
                )
                if not ok:
                    return
                saida = grava_mascara_geotiff(mascara, transf, crs.strip(), caminho)
            else:
                saida = grava_mascara_png(mascara, caminho)
        except (TypeError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(
                self, "Erro / Error", f"Falha ao salvar máscara: {exc}"
            )
            return
        self.statusBar().showMessage(f"Máscara salva / Mask saved: {saida}")

    def _carregar_mascara_regioes(self) -> None:
        """Carrega uma máscara (PNG/GeoTIFF) como regiões ponderadas (peso 1,0)."""
        if self._cinza is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Abra uma ortofoto ou nuvem antes de carregar / "
                "Open an orthophoto or cloud before loading",
            )
            return
        filtro = "Máscaras / Masks (*.png *.tif *.tiff)" if HAS_GDAL else "PNG (*.png)"
        caminho, _ = QFileDialog.getOpenFileName(
            self, "Carregar máscara de regiões / Load regions mask", "", filtro
        )
        if not caminho:
            return
        try:
            if str(caminho).lower().endswith((".tif", ".tiff")):
                mascara, _ = carrega_mascara_geotiff(caminho)
                if mascara.shape != self._cinza.shape:
                    from PIL import Image as _Img

                    mascara = (
                        np.asarray(
                            _Img.fromarray(
                                (np.clip(mascara, 0, 1) * 255).astype(np.uint8)
                            ).resize(
                                (self._cinza.shape[1], self._cinza.shape[0]),
                                _Img.NEAREST,
                            ),
                            dtype=float,
                        )
                        / 255.0
                    )
            else:
                mascara = carrega_mascara_png(caminho, *self._cinza.shape)
        except (TypeError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(
                self, "Erro / Error", f"Falha ao carregar máscara: {exc}"
            )
            return
        self._mascara_regioes_desenhadas = (
            np.clip(mascara, 0.0, 1.0)
            if self._mascara_regioes_desenhadas is None
            else une_mascaras([self._mascara_regioes_desenhadas, mascara])
        )
        self._regioes_desenhadas.append(
            {"vertices": [], "peso": 1.0, "item": self._curva_desenho}
        )
        self._atualizar_overlay_regioes()
        self._recalcula_regioes_prioritarias()
        self.statusBar().showMessage(f"Máscara carregada / Mask loaded: {caminho}")

    # ── Fase 3b/3c — Mapa de materiais (brush) e classificação (ML honesto) ──

    def _alternar_modo_pintura(self) -> None:
        """Liga/desliga o modo pintura (cliques pintam células do mapa)."""
        if self._modo_edicao == "material":
            self._modo_edicao = None
            self._botao_material_pintar.setText("🖌 Pintar / Paint")
            return
        if self._cinza is None or self._gsd is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Abra uma ortofoto ou nuvem antes de pintar / "
                "Open an orthophoto or cloud before painting",
            )
            return
        self._modo_edicao = "material"
        self._botao_material_pintar.setText("🖌 Pintando… (clique para pintar)")

    def _pintar_material(self, linha: int, coluna: int) -> None:
        """Pinta um círculo de raio configurado com o material selecionado."""
        if self._cinza is None or self._gsd is None:
            return
        material = self._combo_material.currentText()
        raio_px = max(1, int(round(self._spin_brush_raio.value() / self._gsd)))
        if self._mapa_material is None:
            self._mapa_material = np.full(
                self._cinza.shape, "", dtype=object
            )
        linhas, colunas = np.ogrid[: self._cinza.shape[0], : self._cinza.shape[1]]
        circulo = (linhas - linha) ** 2 + (colunas - coluna) ** 2 <= raio_px**2
        self._mapa_material[circulo] = material
        self._atualizar_overlay_materiais()
        self.statusBar().showMessage(
            f"Material pintado / Painted: {material} em ({linha}, {coluna})"
        )

    def _atualizar_overlay_materiais(self) -> None:
        """Overlay RGBA do mapa de materiais (paleta fixa, alfa 110)."""
        if self._mapa_material is None:
            self._item_materiais.clear()
            return
        rgba = np.zeros((*self._mapa_material.shape, 4), dtype=np.uint8)
        for nome, cor in _CORES_MATERIAL.items():
            selecao = self._mapa_material == nome
            rgba[..., 0][selecao] = cor[0]
            rgba[..., 1][selecao] = cor[1]
            rgba[..., 2][selecao] = cor[2]
            rgba[..., 3][selecao] = 110
        self._item_materiais.setImage(rgba, levels=(0, 255))
        self._item_materiais.setRect(0, 0, rgba.shape[1], rgba.shape[0])

    def _limpar_mapa_material(self) -> None:
        self._mapa_material = None
        self._item_materiais.clear()
        self.statusBar().showMessage("Pintura de materiais limpa / Paint cleared")

    def _classificar_material_ml(self) -> Optional[QThread]:
        """Sugere o material por regras de textura (worker; NÃO promove sozinho).

        A sugestão é exibida como overlay + QMessageBox com confiança e o
        aviso de falso positivo (Feng et al. 2026); "Aceitar" é o que promove.
        """
        if self._cinza is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Abra uma ortofoto antes de classificar / "
                "Open an orthophoto before classifying",
            )
            return None
        imagem = np.asarray(self._cinza, dtype=float)
        return self._iniciar_worker(
            tarefa=lambda: classifica_fachada(imagem),
            ao_finalizar=self._ao_classificacao_concluida,
            titulo_progresso="Classificando material (textura) / "
                             "Classifying material (texture)...",
            titulo_erro="Falha na classificação de material",
            mostrar_progresso=True,
        )

    def _ao_classificacao_concluida(self, resultado: Dict[str, Any]) -> None:
        """Exibe a sugestão (overlay + diálogo) e habilita 'Aceitar'."""
        self._sugestao_classificacao = resultado
        rotulo = resultado["rotulo"]
        confianca = float(resultado["confianca"])
        self._atualizar_overlay_sugestao(rotulo)
        self._botao_classificar_aceitar.setEnabled(rotulo != "indeterminado")
        QMessageBox.information(
            self, "Classificação sugerida / Suggested classification",
            f"Material sugerido / Suggested material: {rotulo}\n"
            f"Confiança / Confidence: {confianca:.0%}\n\n"
            "Heurística de textura (GLCM/LBP), NÃO modelo treinado — texturas "
            "de junta/veio podem gerar falsos positivos (Feng et al. 2026). "
            "Revise antes de aceitar. / Rule-based heuristic, not a trained "
            "model — review before accepting.",
        )
        self.statusBar().showMessage(
            f"Classificação sugerida / Suggested: {rotulo} "
            f"({confianca:.0%} de confiança / confidence)"
        )

    def _atualizar_overlay_sugestao(self, rotulo: str) -> None:
        """Overlay verde (alvenaria) ou marrom (madeira) sobre toda a cena."""
        if self._cinza is None:
            return
        cor = {"alvenaria": (220, 90, 60), "madeira": (150, 100, 40)}.get(rotulo)
        if cor is None:
            self._item_sugestao.clear()
            return
        rgba = np.zeros((*self._cinza.shape, 4), dtype=np.uint8)
        rgba[..., 0], rgba[..., 1], rgba[..., 2] = cor
        rgba[..., 3] = 40
        self._item_sugestao.setImage(rgba, levels=(0, 255))
        self._item_sugestao.setRect(0, 0, rgba.shape[1], rgba.shape[0])

    def _aceitar_classificacao(self) -> None:
        """Promove a sugestão (após revisão do usuário) em mapa de materiais."""
        sugestao = self._sugestao_classificacao
        if sugestao is None or sugestao["rotulo"] == "indeterminado":
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Sem sugestão promovível — classifique novamente ou pinte "
                "manualmente / Nothing to accept — classify again or paint manually",
            )
            return
        if self._cinza is None:
            return
        material = (
            "tijolo" if sugestao["rotulo"] == "alvenaria" else "madeira_conifera"
        )
        self._mapa_material = np.full(self._cinza.shape, material, dtype=object)
        self._item_sugestao.clear()
        self._sugestao_classificacao = None
        self._botao_classificar_aceitar.setEnabled(False)
        self._atualizar_overlay_materiais()
        self.statusBar().showMessage(
            f"Sugestão aceita / Suggestion applied: {material} "
            "(revise o mapa / review the map)"
        )

    # ── Interação (origem/destino por clique) ───────────────────────────────

    def _ao_clique_celula(self, linha: int, coluna: int) -> None:
        if self._cinza is None:
            return
        # Fase 3 — modos de edição têm prioridade sobre origem/destino:
        if self._modo_edicao == "regiao":
            self._vertices_em_desenho.append((linha, coluna))
            self._atualizar_preview_desenho()
            return
        if self._modo_edicao == "material":
            self._pintar_material(linha, coluna)
            return
        if self._criticidade is None:
            self.statusBar().showMessage(
                "Detecte as fissuras antes de definir a rota / "
                "Detect cracks before setting the route"
            )
            return
        self._definir_origem_destino(linha, coluna)

    def _definir_origem_destino(self, linha: int, coluna: int) -> None:
        """Ciclo origem→destino compartilhado pelo clique 2D e pelo picking 3D."""
        if self._origem is None or self._destino is not None:
            # Primeiro clique (ou novo ciclo após rota completa): define origem.
            self._origem = (linha, coluna)
            self._destino = None
            self._plano = None
            self._view.definir_rota([], origem=self._origem, destino=None)
            self._rotulo_rota.setText("Rota / Route: —")
            self.statusBar().showMessage(
                f"Origem / Origin: ({linha}, {coluna}) — "
                f"clique no destino / click the destination"
            )
            return
        # Segundo clique: define destino e replaneja automaticamente.
        self._destino = (linha, coluna)
        self.statusBar().showMessage(f"Destino / Destination: ({linha}, {coluna})")
        self._planejar(mostrar_progresso=False)

    def _ao_ponto_3d_escolhido(self, payload: Tuple[int, np.ndarray]) -> None:
        """Converte o ponto 3D clicado na vista GL em célula e alimenta o ciclo.

        O índice/posição vêm da subamostra exibida; localiza-se o ponto
        correspondente na nuvem completa (mesmo ordenamento da subamostra
        por `np.linspace`), projeta-se seu uv na grade e reutiliza-se o mesmo
        ciclo de origem/destino do clique 2D.
        """
        if self._criticidade is None:
            self.statusBar().showMessage(
                "Detecte as fissuras antes de definir a rota / "
                "Detect cracks before setting the route"
            )
            return
        if self._nuvem is None or self._uv_nuvem is None or self._imagem_nuvem is None:
            return
        _, ponto = payload
        indice = int(np.argmin(np.sum((self._nuvem - ponto) ** 2, axis=1)))
        uv = self._uv_nuvem[indice]
        transf = self._imagem_nuvem["transformacao"]
        res = float(transf["resolucao_m_px"])
        forma = np.asarray(self._imagem_nuvem["profundidade"]).shape
        linha = int(np.clip((uv[1] - float(transf["vmin"])) / res, 0, forma[0] - 1))
        coluna = int(np.clip((uv[0] - float(transf["umin"])) / res, 0, forma[1] - 1))
        eh_origem = self._origem is None or self._destino is not None
        if eh_origem:
            self._origem_3d = self._nuvem[indice].copy()
            self._destino_3d = None
        else:
            self._destino_3d = self._nuvem[indice].copy()
        self._atualizar_vista_3d()
        self._definir_origem_destino(linha, coluna)

    def _ao_clique_direito(self, evento) -> None:
        if evento[0].button() == Qt.MouseButton.RightButton:
            self._limpar_rota()

    def _limpar_rota(self) -> None:
        self._origem = None
        self._destino = None
        self._plano = None
        self._origem_3d = None
        self._destino_3d = None
        self._view.definir_rota([], origem=None, destino=None)
        self._rotulo_rota.setText("Rota / Route: —")
        self._atualizar_vista_3d()
        self.statusBar().showMessage("Rota limpa / Route cleared")

    # ── Detecção e planejamento (thread de trabalho) ────────────────────────

    def _detectar(self, mostrar_progresso: bool = True) -> Optional[QThread]:
        """Roda `detecta_fissuras` em thread de trabalho (não trava a UI)."""
        if self._cinza is None or self._gsd is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Abra uma ortofoto antes de detectar fissuras / "
                "Open an orthophoto before detecting cracks",
            )
            return None
        cinza = self._cinza
        gsd = self._gsd
        return self._iniciar_worker(
            tarefa=lambda: detecta_fissuras(cinza, gsd),
            ao_finalizar=self._ao_deteccao_concluida,
            titulo_progresso="Detectando fissuras / Detecting cracks...",
            titulo_erro="Falha na detecção de fissuras",
            mostrar_progresso=mostrar_progresso,
        )

    def _ao_deteccao_concluida(self, resultado: Dict[str, Any]) -> None:
        self._resultado_deteccao = resultado
        esqueleto = np.asarray(resultado["esqueleto"], dtype=bool)
        rgba = np.zeros(esqueleto.shape + (4,), dtype=np.uint8)
        rgba[esqueleto] = (255, 80, 80, 255)
        self._item_esqueleto.setImage(rgba)
        self._check_mascara.setEnabled(True)
        self._check_crit.setEnabled(True)
        self._botao_planejar.setEnabled(True)
        self._atualizar_criticidade()
        self._atualizar_overlays()
        self._atualizar_metricas_deteccao()
        self.statusBar().showMessage(
            f"Detecção concluída / Detection done: "
            f"{float(resultado['comprimento_total_m']):.2f} m de fissuras / of cracks"
        )
        self.deteccao_concluida.emit(resultado)

    def _planejar(self, mostrar_progresso: bool = True) -> Optional[QThread]:
        """Roda `combina_criticidade` + `planejar_instalacao` em thread."""
        if self._criticidade is None or self._origem is None:
            self.statusBar().showMessage(
                "Defina a origem (clique) após a detecção / "
                "Set the origin (click) after detection"
            )
            return None
        criticidade = self._criticidade
        origem = self._origem
        destino = self._destino
        resultado_deteccao = self._resultado_deteccao or {}
        # O contrato da detecção usa NaN fora do esqueleto; o roteador C++
        # exige orientação finita em toda a grade (o bônus de
        # perpendicularidade é ponderado pela densidade, ~0 longe da fissura).
        orientacao = resultado_deteccao.get("orientacao_rad")
        if orientacao is not None:
            orientacao = np.nan_to_num(np.asarray(orientacao, dtype=float), nan=0.0)

        def tarefa() -> Tuple[ConfigPlanejamentoHeranca, Dict[str, Any]]:
            cfg = self._config_planejamento()
            res = planejar_instalacao(
                criticidade, origem, destino, cfg,
                orientacao_fissuras=orientacao,
                densidade_fissuras=resultado_deteccao.get("densidade"),
            )
            return cfg, res

        return self._iniciar_worker(
            tarefa=tarefa,
            ao_finalizar=self._ao_plano_concluido,
            titulo_progresso="Planejando rota / Planning route...",
            titulo_erro="Falha no planejamento da rota",
            mostrar_progresso=mostrar_progresso,
        )

    def _ao_plano_concluido(self, payload: Tuple[ConfigPlanejamentoHeranca, Dict[str, Any]]) -> None:
        _cfg, res = payload
        rota = list(res["rota"])
        if len(rota) < 2:
            # O roteador pode devolver só a origem (ex.: sem caminho válido
            # até o destino nas restrições atuais) — trata como falha suave.
            self._plano = None
            QMessageBox.warning(
                self, "Aviso / Warning",
                "O roteador não encontrou um caminho válido até o destino / "
                "The router found no valid path to the destination.\n"
                "Ajuste os parâmetros do planejamento ou escolha outro "
                "destino. / Adjust the planning parameters or pick another "
                "destination.",
            )
            self.statusBar().showMessage(
                "Planejamento sem rota válida / Planning returned no valid route"
            )
            self.planejamento_concluido.emit(res)
            return
        self._plano = res
        self._view.definir_rota(rota, origem=self._origem, destino=self._destino)
        self._rotulo_rota.setText(
            f"Rota / Route: {float(res['comprimento_m']):.2f} m • "
            f"{int(res['n_passos'])} trechos / segments"
        )
        modo = (
            "origem → destino / origin → destination"
            if self._destino is not None
            else "máxima cobertura / max coverage"
        )
        self.statusBar().showMessage(
            f"Rota planejada / Planned route: {float(res['comprimento_m']):.2f} m, "
            f"{int(res['n_passos'])} trechos ({modo})"
        )
        self.planejamento_concluido.emit(res)

    # ── Workers / threads ───────────────────────────────────────────────────

    def _criar_progresso(self, titulo: str) -> QProgressDialog:
        progresso = QProgressDialog(titulo, "", 0, 0, self)
        progresso.setCancelButton(None)  # MVP: sem cancelamento
        progresso.setWindowModality(Qt.WindowModality.ApplicationModal)
        progresso.setMinimumDuration(0)
        progresso.setValue(0)
        progresso.show()
        return progresso

    def _iniciar_worker(
        self,
        tarefa: Callable[[], Any],
        ao_finalizar: Callable[[Any], None],
        titulo_progresso: str,
        titulo_erro: str,
        mostrar_progresso: bool,
    ) -> Optional[QThread]:
        if self._ocupado:
            QMessageBox.warning(
                self, "Ocupado / Busy",
                "Aguarde o processamento atual terminar / "
                "Wait for the current processing to finish",
            )
            return None
        self._ocupado = True
        if mostrar_progresso:
            self._progresso = self._criar_progresso(titulo_progresso)

        self._thread = QThread(self)
        self._worker = _WorkerHeritage(tarefa, titulo_erro)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finalizado.connect(self._thread.quit)
        self._worker.erro.connect(self._thread.quit)
        # Libera o estado "ocupado" ANTES do slot de conclusão do usuário, para
        # que um replanejamento encadeado (spin/parâmetro) não seja barrado.
        self._worker.finalizado.connect(self._encerrar_worker)
        self._worker.erro.connect(self._encerrar_worker)
        self._worker.finalizado.connect(ao_finalizar)
        self._worker.erro.connect(self._ao_erro_worker)
        self._thread.start()
        return self._thread

    def _encerrar_worker(self, *_args) -> None:
        self._ocupado = False
        if self._progresso is not None:
            self._progresso.close()
            self._progresso = None

    def _ao_erro_worker(self, mensagem: str) -> None:
        QMessageBox.warning(self, "Erro / Error", mensagem)
        self.statusBar().showMessage("Erro no processamento / Processing error")

    def closeEvent(self, event) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(5000)
        super().closeEvent(event)

    # ── Resposta a mudanças de parâmetro (replanejar) ───────────────────────

    def _ao_mudar_pesos(self, *_args) -> None:
        if self._em_atualizacao:
            return
        self._atualizar_criticidade()
        if self._origem is not None:
            self._planejar(mostrar_progresso=False)

    def _ao_mudar_plano(self, *_args) -> None:
        if self._em_atualizacao:
            return
        if self._origem is not None:
            self._planejar(mostrar_progresso=False)

    # ── Exportação ──────────────────────────────────────────────────────────

    def _exportar_geojson(self, caminho: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Exporta a rota planejada como GeoJSON (LineString em metros)."""
        if self._plano is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Planeje a rota antes de exportar / Plan the route before exporting"
            )
            return None
        if caminho is None:
            caminho, _ = QFileDialog.getSaveFileName(
                self,
                "Exportar GeoJSON / Export GeoJSON",
                "rota_fibra.geojson",
                "GeoJSON (*.geojson *.json)",
            )
            if not caminho:
                return None
        dados = rota_para_geojson(
            self._plano["pontos_m"], sistema_referencia=self._crs or "local"
        )
        dados["features"][0]["properties"]["comprimento_m"] = float(
            self._plano["comprimento_m"]
        )
        Path(caminho).write_text(
            json.dumps(dados, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        self.statusBar().showMessage(f"GeoJSON exportado / Exported: {caminho}")
        return dados

    # ── Exportação georreferenciada (GDAL: GeoTIFF da cena, GeoPackage da rota)

    def _exportar_georreferenciado(self) -> None:
        """Diálogo de exportação georreferenciada (Fase 2): conteúdo + CRS.

        Oferece "Ortofoto (GeoTIFF)" quando há cena carregada e "Rota
        (GeoPackage)" quando há rota planejada; pede o CRS (default o da
        ortofoto, senão EPSG:31983 — SIRGAS 2000 / UTM 23S).
        """
        if not HAS_GDAL:
            QMessageBox.warning(self, "Aviso / Warning", _MENSAGEM_GDAL)
            return
        opcoes = []
        if self._cinza is not None:
            opcoes.append("Ortofoto (GeoTIFF)")
        if self._plano is not None:
            opcoes.append("Rota (GeoPackage)")
        if not opcoes:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Abra uma ortofoto e/ou planeje a rota antes de exportar / "
                "Open an orthophoto and/or plan the route before exporting",
            )
            return

        dialogo = QDialog(self)
        dialogo.setWindowTitle(
            "🌐 Exportar georreferenciado / Export georeferenced (GDAL)"
        )
        forma = QFormLayout(dialogo)
        combo = QComboBox()
        combo.addItems(opcoes)
        forma.addRow("Conteúdo / Content:", combo)
        edicao_crs = QLineEdit(self._crs or "EPSG:31983")
        edicao_crs.setToolTip(
            "Sistema de referência de saída / Output CRS "
            "(SIRGAS 2000 / UTM 23S = EPSG:31983)"
        )
        forma.addRow("CRS (ex.: EPSG:31983):", edicao_crs)
        botoes = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        botoes.accepted.connect(dialogo.accept)
        botoes.rejected.connect(dialogo.reject)
        forma.addRow(botoes)
        if dialogo.exec() != QDialog.DialogCode.Accepted:
            return
        crs = edicao_crs.text().strip() or "EPSG:31983"
        if combo.currentText().startswith("Ortofoto"):
            caminho, _ = QFileDialog.getSaveFileName(
                self, "Exportar GeoTIFF / Export GeoTIFF",
                "ortofoto.tif", "GeoTIFF (*.tif *.tiff)",
            )
            if caminho:
                self._exportar_geotiff_atual(caminho, crs)
        else:
            caminho, _ = QFileDialog.getSaveFileName(
                self, "Exportar GeoPackage / Export GeoPackage",
                "rota_fibra.gpkg", "GeoPackage (*.gpkg)",
            )
            if caminho:
                self._exportar_geopackage_rota(caminho, crs)

    def _exportar_geotiff_atual(
        self, caminho: Union[str, Path], crs: str
    ) -> Optional[Path]:
        """Grava a ortofoto/nuvem da cena como GeoTIFF (transformacao atual).

        Parameters
        ----------
        caminho : str | Path
            Arquivo ``.tif`` de saída.
        crs : str
            CRS de saída (ex.: "EPSG:31983").

        Returns
        -------
        Path | None
            Caminho gravado, ou None em falha (aviso PT exibido).
        """
        transf = self._transformacao_atual()
        if self._cinza is None or transf is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Abra uma ortofoto ou nuvem antes de exportar / "
                "Open an orthophoto or cloud before exporting",
            )
            return None
        try:
            saida = grava_geotiff(self._cinza, transf, crs, caminho)
        except (TypeError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(
                self, "Erro / Error", f"Falha ao exportar GeoTIFF: {exc}"
            )
            return None
        self.statusBar().showMessage(f"GeoTIFF exportado / Exported: {saida}")
        return saida

    def _exportar_geopackage_rota(
        self, caminho: Union[str, Path], crs: str
    ) -> Optional[Path]:
        """Grava a rota planejada como GeoPackage vetorial (LineString).

        Parameters
        ----------
        caminho : str | Path
            Arquivo ``.gpkg`` de saída.
        crs : str
            CRS de saída (ex.: "EPSG:31983").

        Returns
        -------
        Path | None
            Caminho gravado, ou None em falha (aviso PT exibido).
        """
        if self._plano is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Planeje a rota antes de exportar / Plan the route before exporting"
            )
            return None
        dados = rota_para_geojson(
            self._plano["pontos_m"], sistema_referencia=crs
        )
        dados["features"][0]["properties"]["comprimento_m"] = float(
            self._plano["comprimento_m"]
        )
        try:
            saida = grava_geopackage(dados, crs, caminho)
        except (TypeError, ValueError, RuntimeError) as exc:
            QMessageBox.warning(
                self, "Erro / Error", f"Falha ao exportar GeoPackage: {exc}"
            )
            return None
        self.statusBar().showMessage(f"GeoPackage exportado / Exported: {saida}")
        return saida

    # ── Fase 4 — Relatório do projeto (PDF via Qt / SVG puro) ───────────────

    def _exportar_relatorio(self) -> None:
        """Diálogo de exportação do relatório (PDF ou SVG)."""
        if self._cinza is None or self._gsd is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Abra uma ortofoto antes de exportar o relatório / "
                "Open an orthophoto before exporting the report",
            )
            return
        formato, ok = QInputDialog.getItem(
            self, "Formato do relatório / Report format",
            "Formato / Format:", ["PDF", "SVG"], 0, False,
        )
        if not ok:
            return
        extensao = formato.lower()
        caminho, _ = QFileDialog.getSaveFileName(
            self, "Exportar relatório / Export report",
            f"relatorio_heritage.{extensao}",
            f"{formato} (*.{extensao})",
        )
        if not caminho:
            return
        self._gerar_relatorio(extensao, caminho)

    def _parametros_relatorio(self) -> Dict[str, Any]:
        """Parâmetros atuais do painel para a legenda do relatório."""
        return {
            "passo_m / step": f"{self._spin_passo.value():.4g}",
            "raio_min_curvatura_m / min bend radius":
                f"{self._spin_raio.value():.4g}",
            "peso_criticidade / criticality weight":
                f"{self._spin_peso_crit.value():.4g}",
            "peso_perpendicularidade / perp. weight":
                f"{self._spin_peso_perp.value():.4g}",
        }

    def _metricas_relatorio(self) -> Dict[str, str]:
        """Métricas atuais do planejamento para a legenda do relatório."""
        criticidade_max = (
            float(np.nanmax(self._criticidade)) if self._criticidade is not None else None
        )
        return metricas_para_legenda(
            comprimento_m=float((self._plano or {}).get("comprimento_m", 0.0)),
            n_pontos_osp=(
                len(self._pontos_modal_uv) if self._pontos_modal_uv is not None else None
            ),
            criticidade_max=criticidade_max,
            n_regioes=(
                len(self._regioes_desenhadas) if self._regioes_desenhadas else None
            ),
        )

    def _gerar_relatorio(
        self, formato: str, caminho: Union[str, Path]
    ) -> Optional[Path]:
        """Gera o relatório (SVG puro ou PDF via QPdfWriter) e grava em disco."""
        rota = (self._plano or {}).get("pontos_m")
        parametros = self._parametros_relatorio()
        metricas = self._metricas_relatorio()
        try:
            if formato == "svg":
                gera_svg_relatorio(
                    self._cinza, rota, float(self._gsd), parametros, metricas, caminho
                )
            elif formato == "pdf":
                self._render_pdf(caminho, rota, parametros, metricas)
            else:
                raise ValueError(f"formato inválido: {formato!r} (use 'pdf' ou 'svg')")
        except (TypeError, ValueError, OSError) as exc:
            QMessageBox.warning(
                self, "Erro / Error", f"Falha ao exportar relatório: {exc}"
            )
            return None
        self.statusBar().showMessage(f"Relatório exportado / Report exported: {caminho}")
        return Path(caminho)

    def _render_pdf(
        self,
        caminho: Union[str, Path],
        rota_m: Optional[np.ndarray],
        parametros: Dict[str, Any],
        metricas: Dict[str, str],
    ) -> None:
        """Renderiza o relatório em PDF com QPdfWriter (A4, 150 dpi).

        A ortofoto é reduzida a no máximo ~1600 px no maior lado (a página A4
        a 150 dpi tem ~1240×1754 px); a rota é desenhada em coordenadas de
        pixel da página (escala = px da página / px da imagem reduzida).
        """
        dados = np.round(
            np.clip(np.nan_to_num(self._cinza, nan=0.0), 0.0, 1.0) * 255.0
        ).astype(np.uint8)
        maior = max(dados.shape)
        if maior > 1600:
            fator = 1600.0 / maior
            from PIL import Image as _Img

            dados = np.asarray(
                _Img.fromarray(dados).resize(
                    (
                        max(1, int(round(dados.shape[1] * fator))),
                        max(1, int(round(dados.shape[0] * fator))),
                    ),
                    _Img.BILINEAR,
                )
            )
        escritor = QtGui.QPdfWriter(str(caminho))
        escritor.setPageSize(QtGui.QPageSize(QtGui.QPageSize.PageSizeId.A4))
        escritor.setResolution(150)
        pintor = QtGui.QPainter(escritor)
        try:
            pagina = pintor.window()
            margem = 24
            area_w = pagina.width() - 2 * margem
            # Ortofoto (largura total da área útil, altura proporcional)
            escala = area_w / dados.shape[1]
            img_altura = int(dados.shape[0] * escala)
            altura, largura = dados.shape
            imagem = QtGui.QImage(
                dados.data, largura, altura, largura,
                QtGui.QImage.Format.Format_Grayscale8,
            ).copy()
            pintor.drawImage(QRectF(margem, margem, area_w, img_altura), imagem)
            y = margem + img_altura + 30
            # Rota (pixels de página; y cresce para baixo → inverte v)
            if rota_m is not None and len(rota_m) >= 2:
                rota = np.asarray(rota_m, dtype=float)
                gsd = float(self._gsd)
                pontos = [
                    QPointF(
                        margem + p[0] / gsd * escala,
                        margem + (dados.shape[0] - p[1] / gsd) * escala,
                    )
                    for p in rota
                ]
                pena = QtGui.QPen(QtGui.QColor(60, 220, 60))
                pena.setWidth(2)
                pintor.setPen(pena)
                for a, b in zip(pontos, pontos[1:]):
                    pintor.drawLine(a, b)
            # Legenda
            pintor.setPen(QtGui.QColor(40, 40, 40))
            fonte = QtGui.QFont("sans-serif", 10)
            pintor.setFont(fonte)
            for nome, valor in parametros.items():
                pintor.drawText(margem, y, f"{nome}: {valor}")
                y += 16
            y += 8
            for nome, valor in metricas.items():
                pintor.drawText(margem, y, f"{nome}: {valor}")
                y += 16
        finally:
            pintor.end()

    def _gerar_cenario_lua(self, caminho: Optional[str] = None) -> Optional[str]:
        """Converte a rota em `GeometriaEstrutura` MSE e salva o cenário Lua.

        Quando `alakoro.mse.cenarios` (e `lupa`) estão disponíveis, o código é
        validado com `carrega_cenario_lua` antes de salvar.
        """
        if self._plano is None:
            QMessageBox.warning(
                self, "Aviso / Warning",
                "Planeje a rota antes de gerar o cenário / "
                "Plan the route before generating the scenario"
            )
            return None
        if caminho is None:
            caminho, _ = QFileDialog.getSaveFileName(
                self,
                "Gerar cenário MSE (Lua) / Generate MSE scenario (Lua)",
                "cenario_heritage.lua",
                "Lua (*.lua)",
            )
            if not caminho:
                return None
        try:
            cfg = self._config_planejamento()
            geometria = rota_para_geometria(
                self._plano["pontos_m"],
                gsd_m_px=float(self._gsd),
                passo_m=cfg.passo_m,
                mapa_criticidade=self._criticidade,
                mapa_material=self._mapa_material,
            )
            codigo = gera_cenario_lua(geometria)
            try:
                from alakoro.mse.cenarios import carrega_cenario_lua

                carrega_cenario_lua(lua=codigo)
            except ImportError:
                pass  # lupa indisponível: salva sem validação
            Path(caminho).write_text(codigo, encoding="utf-8")
        except Exception as exc:  # noqa: BLE001 - relatado à GUI
            QMessageBox.warning(
                self, "Erro / Error", f"Falha ao gerar cenário Lua: {exc}"
            )
            return None
        QMessageBox.information(
            self, "Cenário MSE / MSE scenario",
            f"Cenário salvo / Scenario saved: {caminho}\n"
            f"Comprimento da fibra / Fiber length: "
            f"{float(geometria.comprimento_fibra_m):.2f} m",
        )
        self.statusBar().showMessage(f"Cenário MSE salvo / MSE scenario saved: {caminho}")
        return codigo


__all__ = ["HeritagePlanningView", "JanelaPlanejamentoHeritage"]
