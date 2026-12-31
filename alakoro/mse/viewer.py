"""
Alakoro FiberSense — Visualizador Qt do Módulo MSE
MSE Module Qt Viewer

Janela de visualização lado a lado das três modalidades DFOS
(DTS/DSS/DAS) a partir do dicionário canônico do gerador de assinaturas,
reutilizando o `HeatmapView` da GUI desktop (pyqtgraph).

Side-by-side viewer of the three DFOS modalities (DTS/DSS/DAS) from the
canonical signature dict, reusing the desktop GUI's `HeatmapView`
(pyqtgraph).

Autor/Author: Luiz Paulo Colombiano
Licença/License: MIT
"""

from collections.abc import Mapping
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    import pyqtgraph as pg
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import (
        QApplication,
        QCheckBox,
        QLabel,
        QListWidget,
        QListWidgetItem,
        QMainWindow,
        QSplitter,
        QVBoxLayout,
        QWidget,
    )
except ImportError as exc:  # pragma: no cover - depende do ambiente
    raise ImportError(
        "O visualizador MSE precisa das dependências de GUI (PySide6/pyqtgraph). "
        "Instale-as com: pip install alakoro-fibersense[gui]"
    ) from exc

from ..gui.viewers.heatmap_view import HeatmapView
from .inference import MotorInferenciaMSE
from .materials import normaliza_nome_material, resolver_material
from .signatures import GeradorAssinaturasMSE
from .structures import GeometriaEstrutura


class JanelaVisualizacaoMSE(QMainWindow):
    """Janela DTS+DSS+DAS lado a lado para assinaturas MSE /
    Side-by-side DTS+DSS+DAS window for MSE signatures.

    Parameters
    ----------
    resultado : dict, opcional
        Dicionário canônico do `GeradorAssinaturasMSE` (chaves 'dts',
        'dss', 'das'). Modalidades None ficam com o heatmap vazio.
    posicoes_fissura_m : list[float], opcional
        Posições de fissuras a marcar (linhas tracejadas no eixo espacial
        e legenda). Quando omitido, usa `resultado['parameters']
        ['posicao_fissura_m']`, `['posicao_fissura_alvenaria_m']`,
        `['posicao_fissura_madeira_m']` (ou dos componentes), se presentes.
    eixo_espacial_m : np.ndarray, opcional
        Eixo espacial em metros (uma entrada por canal), usado para
        converter posições de fissura em índices de canal. Sem ele, usa
        `geometria.eixo_posicoes(n_z)` quando `geometria` é informada, ou
        assume eixo uniforme 0..n_z−1 em metros (comportamento legado).
    parent : QWidget, opcional
        Widget pai Qt.
    eventos : Sequence, opcional
        Eventos do `MotorInferenciaMSE` (ou mapeamentos com campos
        equivalentes) listados abaixo dos heatmaps e marcados no eixo
        espacial com linhas pontilhadas coloridas por modalidade/tipo.
    geometria : GeometriaEstrutura, opcional
        Geometria da estrutura monitorada; trechos de madeira recebem
        realce âmbar/verde no eixo espacial e legenda de materiais.
    mostrar_mecanico : bool, opcional
        Quando True e houver decomposição DSS disponível, inicia o heatmap
        DSS exibindo a parcela mecânica (sem térmico/umidade).

    Notes
    -----
    O `HeatmapView` exibe o eixo espacial na vertical (linhas = canais),
    de modo que a marcação de uma posição de fissura é uma linha
    horizontal tracejada sobre o eixo da fibra, acompanhada de legenda.
    """

    TITULOS = (
        ("dts", "Temperatura (DTS)"),
        ("dss", "Deformação (DSS)"),
        ("das", "Acústica (DAS)"),
    )

    TITULO_DSS_BRUTO = "Deformação (DSS)"
    TITULO_DSS_MECANICO = "Deformação Mecânica (DSS − T − UR)"
    TEXTO_CHECK_MECANICO = "Mostrar DSS mecânico (sem térmico/umidade)"

    ROTULOS_MATERIAIS: Dict[str, str] = {
        "tijolo": "Tijolo",
        "pedra": "Pedra",
        "argamassa": "Argamassa",
        "concreto": "Concreto",
        "madeira_conifera": "Madeira conífera",
        "madeira_tropical": "Madeira tropical",
    }

    #: Cores RGB das linhas pontilhadas de eventos por modalidade/tipo.
    CORES_EVENTOS: Dict[str, Tuple[int, int, int]] = {
        "das": (0, 210, 255),
        "modal": (190, 100, 255),
        "dss": (100, 230, 120),
        "termico": (255, 165, 60),
        "outro": (230, 230, 120),
    }

    COR_MATERIAL_MADEIRA: Tuple[int, int, int] = (255, 190, 60)

    def __init__(
        self,
        resultado: Optional[Dict] = None,
        posicoes_fissura_m: Optional[Sequence[float]] = None,
        eixo_espacial_m: Optional[np.ndarray] = None,
        parent: Optional[QWidget] = None,
        eventos: Optional[Sequence] = None,
        geometria: Optional[GeometriaEstrutura] = None,
        mostrar_mecanico: bool = False,
    ):
        super().__init__(parent)
        self.setWindowTitle("Alakoro FiberSense — Visualização MSE (DTS / DSS / DAS)")

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(6, 6, 6, 6)

        self.legenda = QLabel("Fissuras: —")
        self.legenda.setWordWrap(True)
        layout.addWidget(self.legenda)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.viewer_dts = HeatmapView()
        self.viewer_dss = HeatmapView()
        self.viewer_das = HeatmapView()
        self._viewers = {
            "dts": self.viewer_dts,
            "dss": self.viewer_dss,
            "das": self.viewer_das,
        }
        for viewer in self._viewers.values():
            self.splitter.addWidget(viewer)
        self.splitter.setSizes([400, 400, 400])

        self.check_mecanico = QCheckBox(self.TEXTO_CHECK_MECANICO)
        self.check_mecanico.setEnabled(False)
        self.check_mecanico.toggled.connect(self._ao_alternar_mecanico)

        self.lista_eventos = QListWidget()
        self.lista_eventos.setMinimumHeight(80)

        painel_inferior = QWidget()
        layout_inferior = QVBoxLayout(painel_inferior)
        layout_inferior.setContentsMargins(0, 0, 0, 0)
        layout_inferior.addWidget(self.check_mecanico)
        layout_inferior.addWidget(self.lista_eventos)

        self.splitter_vertical = QSplitter(Qt.Orientation.Vertical)
        self.splitter_vertical.addWidget(self.splitter)
        self.splitter_vertical.addWidget(painel_inferior)
        self.splitter_vertical.setStretchFactor(0, 4)
        self.splitter_vertical.setStretchFactor(1, 1)
        self.splitter_vertical.setSizes([480, 160])
        layout.addWidget(self.splitter_vertical)

        self.setCentralWidget(central)
        self._eixo_espacial_m = None if eixo_espacial_m is None else np.asarray(eixo_espacial_m, dtype=float)
        self._geometria: Optional[GeometriaEstrutura] = geometria
        self._eventos: List = list(eventos) if eventos is not None else []
        self._resultado: Optional[Dict] = None
        self._dss_mecanico_ue: Optional[np.ndarray] = None
        self._mostrar_mecanico: bool = bool(mostrar_mecanico)
        self._atualizar_lista_eventos()

        if resultado is not None:
            self.atualizar_resultado(resultado, posicoes_fissura_m=posicoes_fissura_m)

    # ─────────────────────────────────────────────────────────
    # API PÚBLICA / PUBLIC API
    # ─────────────────────────────────────────────────────────

    def atualizar_resultado(
        self,
        resultado: Dict,
        posicoes_fissura_m: Optional[Sequence[float]] = None,
        eventos: Optional[Sequence] = None,
        geometria: Optional[GeometriaEstrutura] = None,
    ) -> None:
        """Atualiza heatmaps, eventos, materiais, modo mecânico e legenda /
        Refreshes heatmaps, events, material bands, mechanical mode and legend."""
        if geometria is not None:
            self._geometria = geometria
        if eventos is not None:
            self._eventos = list(eventos)
        self._resultado = resultado
        self._dss_mecanico_ue = self._resolver_dss_mecanico(resultado)
        disponivel = self._dss_mecanico_ue is not None

        self.check_mecanico.blockSignals(True)
        self.check_mecanico.setEnabled(disponivel)
        self.check_mecanico.setVisible(disponivel)
        self.check_mecanico.setChecked(bool(disponivel and self._mostrar_mecanico))
        self.check_mecanico.blockSignals(False)

        posicoes = self._extrair_posicoes_fissura(resultado, posicoes_fissura_m)
        for chave, titulo in self.TITULOS:
            viewer = self._viewers[chave]
            dados = resultado.get(chave)
            self._remover_marcas(viewer)
            if dados is None:
                viewer.clear()
                viewer.plot_item.setTitle("")
                continue
            if chave == "dss" and self.check_mecanico.isChecked():
                viewer.set_data(self._dss_mecanico_ue, title=self.TITULO_DSS_MECANICO)
            else:
                viewer.set_data(np.asarray(dados, dtype=float), title=titulo)
            for pos_m in posicoes:
                self._marcar_fissura(viewer, dados, pos_m)
            for evento in self._eventos:
                self._marcar_evento(viewer, dados, evento)
            self._marcar_trechos_madeira(viewer, dados)
        self._atualizar_legenda(posicoes)
        self._atualizar_lista_eventos()

    def set_eixo_espacial(self, eixo_espacial_m: np.ndarray) -> None:
        """Define o eixo espacial (m) usado para marcar posições de fissura /
        Sets the spatial axis (m) used for crack-position markers."""
        self._eixo_espacial_m = np.asarray(eixo_espacial_m, dtype=float)

    # ─────────────────────────────────────────────────────────
    # DSS MECÂNICO E EVENTOS / MECHANICAL DSS AND EVENTS
    # ─────────────────────────────────────────────────────────

    def _resolver_dss_mecanico(self, resultado: Dict) -> Optional[np.ndarray]:
        """Obtém `mecanico_ue` de `componentes_dss` ou via `MotorInferenciaMSE.decompoe_dss`."""
        dss = resultado.get("dss")
        if dss is None:
            return None
        params = resultado.get("parameters") or {}
        componentes = params.get("componentes_dss") or {}
        mecanico = componentes.get("mecanico_ue")
        if mecanico is not None:
            arr = np.asarray(mecanico, dtype=float)
            return arr if arr.shape == np.asarray(dss).shape else None
        ur_pct = params.get("ur_pct")
        if ur_pct is None:
            return None
        try:
            motor = MotorInferenciaMSE(geometria=self._geometria)
            dec = motor.decompoe_dss(
                np.asarray(dss, dtype=float),
                dts=resultado.get("dts"),
                ur_pct=ur_pct,
                fs_dss_hz=params.get("fs_dss_hz"),
            )
        except (ValueError, TypeError):
            return None
        return np.asarray(dec.mecanico_ue, dtype=float)

    def _ao_alternar_mecanico(self, marcado: bool) -> None:
        """Alterna o heatmap DSS entre o sinal bruto e a parcela mecânica."""
        self._mostrar_mecanico = bool(marcado)
        if self._resultado is None or self._resultado.get("dss") is None:
            return
        if marcado and self._dss_mecanico_ue is not None:
            self.viewer_dss.set_data(self._dss_mecanico_ue, title=self.TITULO_DSS_MECANICO)
        else:
            self.viewer_dss.set_data(np.asarray(self._resultado["dss"], dtype=float), title=self.TITULO_DSS_BRUTO)

    @staticmethod
    def _campo_evento(evento: Any, campo: str) -> Any:
        if isinstance(evento, Mapping):
            return evento.get(campo)
        return getattr(evento, campo, None)

    @classmethod
    def _posicao_evento(cls, evento: Any) -> Optional[float]:
        for campo in ("posicao_m", "posicao_fissura_m"):
            valor = cls._campo_evento(evento, campo)
            if valor is not None:
                try:
                    pos = float(valor)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(pos):
                    return pos
        return None

    _MAP_TIPOS_EVENTO: Dict[str, str] = {
        "EventoAcusticoFissura": "das",
        "CrackAcousticEmission": "das",
        "DanoModalEvento": "modal",
        "ModalDamage": "modal",
        "PropagacaoFissuraEvento": "dss",
        "CrackPropagation": "dss",
        "RecalqueEvento": "dss",
        "DifferentialSettlement": "dss",
        "AberturaFissuraTermicaEvento": "termico",
        "ThermalCrackOpening": "termico",
        "AnomaliaTermicaEvento": "termico",
        "ThermalAnomaly": "termico",
    }

    @classmethod
    def _modalidade_evento(cls, evento: Any) -> str:
        nome_classe = type(evento).__name__
        if nome_classe in cls._MAP_TIPOS_EVENTO:
            return cls._MAP_TIPOS_EVENTO[nome_classe]
        tipo = cls._campo_evento(evento, "event_type") or cls._campo_evento(evento, "tipo")
        if str(tipo) in cls._MAP_TIPOS_EVENTO:
            return cls._MAP_TIPOS_EVENTO[str(tipo)]
        texto = f"{nome_classe} {tipo or ''}".lower()
        if "modal" in texto:
            return "modal"
        if "acustic" in texto or "acoustic" in texto or "das" in texto:
            return "das"
        if "termic" in texto or "thermal" in texto or "dts" in texto:
            return "termico"
        if any(t in texto for t in ("fissura", "crack", "recalque", "settlement", "dss")):
            return "dss"
        return "outro"

    @classmethod
    def _rotulo_evento(cls, evento: Any) -> str:
        nome_classe = type(evento).__name__
        nome = cls._campo_evento(evento, "name")
        if isinstance(evento, Mapping):
            rotulo = str(nome or evento.get("tipo") or evento.get("event_type") or "Evento")
        else:
            rotulo = str(nome or nome_classe)
        return rotulo if rotulo == nome_classe else f"{rotulo} ({nome_classe})"

    @classmethod
    def _formatar_evento(cls, evento: Any) -> str:
        partes = [cls._rotulo_evento(evento)]
        pos = cls._posicao_evento(evento)
        if pos is not None:
            partes.append(f"posição={pos:.1f} m")
        conf = cls._campo_evento(evento, "confidence")
        if conf is not None:
            try:
                conf_val = float(conf)
            except (TypeError, ValueError):
                conf_val = float("nan")
            if np.isfinite(conf_val):
                partes.append(f"conf={conf_val:.2f}")
        corr = cls._campo_evento(evento, "correlation_id")
        if corr:
            partes.append(f"corr={str(corr)[:8]}")
        return " | ".join(partes)

    def _atualizar_lista_eventos(self) -> None:
        self.lista_eventos.clear()
        if not self._eventos:
            self.lista_eventos.addItem("Nenhum evento informado")
            return
        for evento in self._eventos:
            item = QListWidgetItem(self._formatar_evento(evento))
            item.setData(Qt.ItemDataRole.UserRole, evento)
            self.lista_eventos.addItem(item)

    # ─────────────────────────────────────────────────────────
    # MARCAS DE FISSURA, EVENTOS E MATERIAIS / CRACK, EVENT & MATERIAL MARKERS
    # ─────────────────────────────────────────────────────────

    @staticmethod
    def _extrair_posicoes_fissura(resultado: Dict, posicoes_fissura_m: Optional[Sequence[float]]) -> List[float]:
        """Resolve a lista de posições de fissura (argumento > parâmetros) /
        Resolves the crack-position list (argument > parameters)."""
        if posicoes_fissura_m is not None:
            return [float(p) for p in posicoes_fissura_m]
        params = resultado.get("parameters") or {}
        if params.get("posicao_fissura_m") is not None:
            return [float(params["posicao_fissura_m"])]
        posicoes: List[float] = []
        for chave in ("posicao_fissura_alvenaria_m", "posicao_fissura_madeira_m"):
            valor = params.get(chave)
            if valor is not None and float(valor) not in posicoes:
                posicoes.append(float(valor))
        for params_componente in (params.get("componentes") or {}).values():
            valor = (params_componente or {}).get("posicao_fissura_m")
            if valor is not None and float(valor) not in posicoes:
                posicoes.append(float(valor))
        return posicoes

    def _indice_espacial(self, n_z: int, pos_m: float) -> int:
        """Converte posição em metros para o índice de canal mais próximo (limitado a 0..n_z−1)."""
        if n_z <= 1:
            return 0
        if self._eixo_espacial_m is not None and self._eixo_espacial_m.shape[0] == n_z:
            idx = int(np.argmin(np.abs(self._eixo_espacial_m - pos_m)))
        elif self._geometria is not None:
            idx = int(np.argmin(np.abs(self._geometria.eixo_posicoes(n_z) - pos_m)))
        else:
            idx = int(round(pos_m))
        return min(max(idx, 0), n_z - 1)

    def _marcar_fissura(self, viewer: HeatmapView, dados: np.ndarray, pos_m: float) -> None:
        """Adiciona linha tracejada na posição da fissura (eixo espacial) /
        Adds a dashed line at the crack position (spatial axis).

        A posição em metros é convertida no índice de canal mais próximo;
        sem eixo espacial nem geometria definidos, assume-se eixo uniforme
        0..n_z−1 em metros (índice = posição).
        """
        idx = self._indice_espacial(dados.shape[1], pos_m)
        linha = pg.InfiniteLine(
            pos=idx,
            angle=0,
            pen=pg.mkPen((255, 60, 60), width=2, style=Qt.PenStyle.DashLine),
        )
        viewer.plot_item.addItem(linha)
        viewer._linhas_mse = getattr(viewer, "_linhas_mse", [])
        viewer._linhas_mse.append(linha)

    def _marcar_evento(self, viewer: HeatmapView, dados: np.ndarray, evento: Any) -> None:
        """Adiciona linha pontilhada colorida por modalidade/tipo na posição do evento."""
        pos_m = self._posicao_evento(evento)
        if pos_m is None:
            return
        idx = self._indice_espacial(dados.shape[1], pos_m)
        cor = self.CORES_EVENTOS[self._modalidade_evento(evento)]
        linha = pg.InfiniteLine(
            pos=idx,
            angle=0,
            pen=pg.mkPen(cor, width=1.5, style=Qt.PenStyle.DotLine),
        )
        linha.setToolTip(self._formatar_evento(evento))
        viewer.plot_item.addItem(linha)
        viewer._linhas_eventos_mse = getattr(viewer, "_linhas_eventos_mse", [])
        viewer._linhas_eventos_mse.append(linha)

    @staticmethod
    def _eh_madeira(material: Optional[str]) -> bool:
        if not material:
            return False
        try:
            return bool(resolver_material(material, usar_cpp=False).is_ortotropico)
        except ValueError:
            nome = str(material).strip().lower()
            return any(
                termo in nome
                for termo in (
                    "madeira",
                    "cedro",
                    "ipê",
                    "ipe",
                    "pinho",
                    "peroba",
                    "jatobá",
                    "jatoba",
                    "maçaranduba",
                    "macaranduba",
                )
            )

    @classmethod
    def _rotulo_material(cls, material: Optional[str]) -> str:
        if not material:
            return cls.ROTULOS_MATERIAIS["tijolo"]
        try:
            chave = normaliza_nome_material(material)
        except ValueError:
            return str(material).replace("_", " ").capitalize()
        rotulo = cls.ROTULOS_MATERIAIS.get(chave, str(material).replace("_", " ").capitalize())
        original = str(material).strip()
        if original.lower() != chave and original.lower() not in ("madeira", "tijolo_macico"):
            return f"{rotulo} ({original})"
        return rotulo

    def _marcar_trechos_madeira(self, viewer: HeatmapView, dados: np.ndarray) -> None:
        """Realça trechos de madeira com faixa horizontal (eixo Y = posição) âmbar/verde."""
        if self._geometria is None:
            return
        n_z = dados.shape[1]
        if n_z < 2:
            return
        r, g, b = self.COR_MATERIAL_MADEIRA
        for trecho in self._geometria.trechos:
            if not self._eh_madeira(trecho.material):
                continue
            i_ini = self._indice_espacial(n_z, float(trecho.inicio_m))
            i_fim = self._indice_espacial(n_z, float(trecho.fim_m))
            if i_fim <= i_ini:
                i_fim = min(n_z - 1, i_ini + 1)
                i_ini = min(i_ini, i_fim - 1)
            faixa = pg.LinearRegionItem(
                values=[i_ini, i_fim],
                orientation=pg.LinearRegionItem.Horizontal,
                brush=pg.mkBrush(r, g, b, 28),
                pen=pg.mkPen((r, g, b, 200), width=1.5, style=Qt.PenStyle.DashLine),
                hoverPen=pg.mkPen((r, g, b, 255), width=2, style=Qt.PenStyle.DashLine),
                movable=False,
            )
            faixa.setToolTip(
                f"Trecho de madeira: {float(trecho.inicio_m):g}–{float(trecho.fim_m):g} m "
                f"({self._rotulo_material(trecho.material)})"
            )
            viewer.plot_item.addItem(faixa)
            viewer._faixas_material_mse = getattr(viewer, "_faixas_material_mse", [])
            viewer._faixas_material_mse.append(faixa)

    @staticmethod
    def _remover_marcas(viewer: HeatmapView) -> None:
        """Remove fissuras, eventos e faixas de material adicionados ao viewer /
        Removes previously added crack lines, event markers and material bands."""
        for atributo in ("_linhas_mse", "_linhas_eventos_mse", "_faixas_material_mse"):
            for item in getattr(viewer, atributo, []):
                if item in viewer.plot_item.items:
                    viewer.plot_item.removeItem(item)
            setattr(viewer, atributo, [])

    def _atualizar_legenda(self, posicoes: Sequence[float]) -> None:
        if posicoes:
            texto = "Fissuras: " + " · ".join(f"{p:.1f} m" for p in posicoes)
        else:
            texto = "Fissuras: —"
        if self._geometria is not None and self._geometria.trechos:
            trechos = " | ".join(
                f"{float(t.inicio_m):g}–{float(t.fim_m):g} m {self._rotulo_material(t.material)}"
                for t in self._geometria.trechos
            )
            texto += f"\nMateriais: {trechos}"
        self.legenda.setText(texto)

    # ─────────────────────────────────────────────────────────
    # ACESSO AOS VIEWERS / VIEWER ACCESS
    # ─────────────────────────────────────────────────────────

    def viewers(self) -> Dict[str, HeatmapView]:
        """Retorna os três viewers indexados por modalidade /
        Returns the three viewers keyed by modality."""
        return dict(self._viewers)


def main() -> None:
    """Ponto de entrada do visualizador MSE / MSE viewer entry point."""
    import sys

    app = QApplication.instance() or QApplication(sys.argv)
    gerador = GeradorAssinaturasMSE(seed=42)
    resultado = gerador.cenario_fissura_multimodal(50.0, n_eventos_das=6)
    posicoes = [resultado["parameters"]["posicao_fissura_m"]]
    janela = JanelaVisualizacaoMSE(resultado, posicoes_fissura_m=posicoes, eixo_espacial_m=gerador.posicoes)
    janela.resize(1500, 620)
    janela.show()
    sys.exit(app.exec())


def main_mixed_church() -> None:  # pragma: no cover - demonstração interativa
    """Demonstração do visualizador MSE para igreja colonial mista (alvenaria + madeira)."""
    import sys

    from .structures import ConfigAquisicaoMSE, TrechoExposicao

    app = QApplication.instance() or QApplication(sys.argv)
    geometria = GeometriaEstrutura(
        comprimento_fibra_m=80.0,
        trechos=[
            TrechoExposicao(0.0, 35.0, 1.0, material="tijolo"),
            TrechoExposicao(35.0, 80.0, 0.4, material="madeira_tropical", orientacao="longitudinal"),
        ],
    )
    acq = ConfigAquisicaoMSE(n_posicoes=320, passo_espacial_m=0.25, duracao_s=86400.0, fs_das_hz=1000.0)
    gerador = GeradorAssinaturasMSE(geometria, acq, seed=42)
    resultado = gerador.cenario_igreja_colonial_mista(
        posicao_fissura_alvenaria_m=15.0,
        posicao_fissura_madeira_m=60.0,
    )
    motor = MotorInferenciaMSE(geometria=geometria, acq=acq)
    eventos = motor.inferir(
        dts=resultado["dts"],
        dss=resultado["dss"],
        das=resultado["das"],
        fs_das_hz=acq.fs_das_hz,
        fs_dss_hz=acq.fs_dss_hz,
        ur_pct=resultado["parameters"]["ur_pct"],
    )
    janela = JanelaVisualizacaoMSE(
        resultado,
        eixo_espacial_m=gerador.posicoes,
        eventos=eventos,
        geometria=geometria,
        mostrar_mecanico=True,
    )
    janela.resize(1500, 760)
    janela.show()
    sys.exit(app.exec())


if __name__ == "__main__":  # pragma: no cover
    main()


__all__ = ["JanelaVisualizacaoMSE", "main", "main_mixed_church"]
