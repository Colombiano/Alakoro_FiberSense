"""
Alakoro FiberSense — Janela de Análise de Fraturamento (CL-09)
Fracture Morphology Analysis Window (CL-09)

Visualização lado a lado de strain geomecânico (ε) e taxa de strain (dε/dt)
com painel de padrões morfológicos detectados pelo núcleo C++20
(`heart_shape`, `convergence_band`, `blue_wings`, `antenna`, `break_line`,
`post_shutin_reversal`).

Os overlays desenhados sobre os heatmaps são **realces visuais suaves da
localização reportada** pelo detector (profundidade/canal e instante escalados
por `dx_m` e `dt_s`), e NÃO uma reconstituição geomecânica nem uma máscara
pixel a pixel do algoritmo C++.

Requer o extra `gui` (PySide6 + PyQtGraph): pip install alakoro-fibersense[gui]
Este módulo depende de Qt; os módulos de processamento não dependem de Qt.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Dict

import numpy as np

try:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import (
        QLabel,
        QListWidget,
        QMainWindow,
        QSplitter,
        QVBoxLayout,
        QWidget,
    )

    from alakoro.gui.viewers.heatmap_view import HeatmapView
except ImportError as exc:  # pragma: no cover - extra opcional
    raise ImportError(
        "Dependências de GUI não instaladas. Instale com: "
        "pip install alakoro-fibersense[gui]   (PySide6 + PyQtGraph)"
    ) from exc


#: Rótulos em português dos seis padrões morfológicos da CL-09.
ROTULOS_PADROES: Dict[str, str] = {
    "convergence_band": "Banda de Convergência",
    "heart_shape": "Coração de Convergência (Hit)",
    "blue_wings": "Asas Azuis (Flancos Compressivos)",
    "antenna": "Antena (Ridge Oblíquo)",
    "break_line": "Linha de Ruptura (Inversão Local)",
    "post_shutin_reversal": "Reversão Pós-Shut-In",
}

#: Cores RGBA distintas para o realce em strain (âmbar) e strain_rate (ciano).
COR_OVERLAY_STRAIN = (255, 176, 46, 170)
COR_OVERLAY_TAXA = (0, 210, 255, 170)


def _numero_finito(valor: Any, padrao: float) -> float:
    """Converte `valor` para float finito; usa `padrao` se None/inválido/NaN/Inf."""
    if valor is None or isinstance(valor, (bool, np.bool_)):
        return float(padrao)
    try:
        v = float(valor)
    except (TypeError, ValueError):
        return float(padrao)
    return v if math.isfinite(v) else float(padrao)


def _como_campo_2d(valor: Any, nome: str) -> np.ndarray:
    """Valida e normaliza campo 2D não vazio `(tempo, canal)` em float64.

    Converte ±Inf em NaN (sem mutar a entrada) para não corromper a escala
    automática de cores do PyQtGraph.
    """
    try:
        arr = np.asarray(valor, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{nome} deve ser conversível para array float64 2D: {exc}") from exc
    if arr.ndim != 2:
        raise ValueError(f"{nome} deve ser um array 2D (tempo, canal); recebido ndim={arr.ndim}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"{nome} não pode ter dimensão vazia (shape={arr.shape})")
    if np.isinf(arr).any():
        arr = np.where(np.isinf(arr), np.nan, arr)
    return arr


def _perfil_faixa_suave(canais: np.ndarray, c_topo: float, c_base: float) -> np.ndarray:
    """Perfil 1D chapéu-chato em [0, 1] entre `c_topo` e `c_base`, com bordas gaussianas."""
    centro = 0.5 * (c_topo + c_base)
    meia = max(0.25, 0.5 * (c_base - c_topo))
    borda = max(0.4, 0.35 * meia)
    excesso = np.maximum(0.0, np.abs(canais - centro) - meia)
    return np.exp(-0.5 * (excesso / borda) ** 2)


def construir_mascara_deteccao(
    det: Mapping[str, Any],
    n_times: int,
    n_channels: int,
    dt_s: float,
    dx_m: float,
) -> np.ndarray:
    """Constrói máscara suave `(n_times, n_channels)` em [0, 1] para uma detecção.

    **Natureza do realce**: é uma representação visual aproximada da região
    reportada em `depth_md` / `[top_md, bottom_md]` e `time_s`, usando
    `dt_s` e `dx_m` para converter segundos/metros em índices de grade
    (na convenção do núcleo C++, `depth_md = canal × dx_m`). Não reconstitui
    o campo geomecânico nem reproduz o limiar interno do detector C++.
    """
    t_idx = _numero_finito(det.get("time_s"), 0.5 * (n_times - 1) * dt_s) / dt_s
    t_idx = float(np.clip(t_idx, 0.0, max(0.0, n_times - 1.0)))

    c_centro = _numero_finito(det.get("depth_md"), 0.5 * (n_channels - 1) * dx_m) / dx_m
    c_centro = float(np.clip(c_centro, 0.0, max(0.0, n_channels - 1.0)))

    topo_m = det.get("top_md")
    base_m = det.get("bottom_md")
    if topo_m is not None and base_m is not None:
        z0 = _numero_finito(topo_m, c_centro * dx_m) / dx_m
        z1 = _numero_finito(base_m, c_centro * dx_m) / dx_m
        c_topo, c_base = min(z0, z1), max(z0, z1)
    else:
        largura_m = max(dx_m, _numero_finito(det.get("width_m"), dx_m))
        c_topo = c_centro - 0.5 * largura_m / dx_m
        c_base = c_centro + 0.5 * largura_m / dx_m
    c_topo = float(np.clip(c_topo, 0.0, max(0.0, n_channels - 1.0)))
    c_base = float(np.clip(c_base, c_topo, max(0.0, n_channels - 1.0)))

    largura_ch = max(1.0, _numero_finito(det.get("width_m"), (c_base - c_topo) * dx_m) / dx_m)
    sigma_z = max(0.6, min(2.5, 0.25 * (c_base - c_topo)))

    t = np.arange(n_times, dtype=np.float64)[:, None]
    c = np.arange(n_channels, dtype=np.float64)[None, :]
    padrao = str(det.get("pattern", ""))

    if padrao == "convergence_band":
        perfil_z = _perfil_faixa_suave(c, c_topo, c_base)
        sigma_t = max(2.0, 0.25 * n_times)
        perfil_t = np.exp(-0.5 * ((t - t_idx) / sigma_t) ** 2)
        mascara = perfil_z * perfil_t
    elif padrao == "post_shutin_reversal":
        perfil_z = _perfil_faixa_suave(c, c_topo, c_base)
        transicao = max(0.5, 0.02 * n_times)
        perfil_t = 1.0 / (1.0 + np.exp(-np.clip((t - t_idx) / transicao, -60.0, 60.0)))
        mascara = perfil_z * perfil_t
    elif padrao == "heart_shape":
        janela_t = max(3.0, min(t_idx if t_idx > 0 else 3.0, 0.30 * n_times))
        v_ch = max(0.25, 0.5 * largura_ch / janela_t)
        atraso = np.maximum(0.0, t_idx - t)
        ramo_sup = np.exp(-0.5 * ((c - (c_centro - v_ch * atraso)) / sigma_z) ** 2)
        ramo_inf = np.exp(-0.5 * ((c - (c_centro + v_ch * atraso)) / sigma_z) ** 2)
        corte_pos = np.exp(-0.5 * (np.maximum(0.0, t - t_idx) / 1.5) ** 2)
        mascara = 0.5 * (ramo_sup + ramo_inf) * corte_pos
    elif padrao == "blue_wings":
        janela_t = max(3.0, min(max(0.0, n_times - 1.0 - t_idx) or 3.0, 0.30 * n_times))
        v_ch = max(0.25, 0.5 * largura_ch / janela_t)
        avanco = np.maximum(0.0, t - t_idx)
        ramo_esq = np.exp(-0.5 * ((c - (c_centro - v_ch * avanco)) / sigma_z) ** 2)
        ramo_dir = np.exp(-0.5 * ((c - (c_centro + v_ch * avanco)) / sigma_z) ** 2)
        corte_pre = np.exp(-0.5 * (np.maximum(0.0, t_idx - t) / 1.5) ** 2)
        mascara = 0.5 * (ramo_esq + ramo_dir) * corte_pre
    elif padrao == "antenna":
        janela_t = max(4.0, 0.25 * n_times)
        inclinacao = (c_base - c_topo) / janela_t
        c_linha = c_centro + inclinacao * (t - t_idx)
        sigma_t = max(2.0, 0.15 * n_times)
        mascara = np.exp(-0.5 * ((c - c_linha) / sigma_z) ** 2) * np.exp(-0.5 * ((t - t_idx) / sigma_t) ** 2)
    elif padrao == "break_line":
        perfil_z = _perfil_faixa_suave(c, c_topo, c_base)
        sigma_t = max(2.0, 0.20 * n_times)
        mascara = perfil_z * np.exp(-0.5 * ((t - t_idx) / sigma_t) ** 2)
    else:
        sigma_t = max(2.0, 0.10 * n_times)
        sigma_z_generico = max(1.0, 0.10 * n_channels)
        mascara = np.exp(-0.5 * ((t - t_idx) / sigma_t) ** 2) * np.exp(-0.5 * ((c - c_centro) / sigma_z_generico) ** 2)

    return np.clip(np.nan_to_num(mascara, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1.0)


class JanelaAnaliseFraturamento(QMainWindow):
    """Janela Qt de análise de padrões morfológicos de fraturamento (CL-09).

    Componentes públicos:
      - ``viewer_strain``: `HeatmapView` do campo de strain geomecânico ε;
      - ``viewer_strain_rate``: `HeatmapView` da taxa de strain dε/dt;
      - ``lista_resultados``: `QListWidget` com padrão, profundidade, instante,
        largura, altura e confiança de cada detecção;
      - ``mascaras_por_padrao``: dict `código_do_padrão -> máscara 2D` da última
        atualização (realces visuais de localização, não reconstituição física).

    Ao selecionar um item em ``lista_resultados``, o overlay passa a destacar
    somente o padrão selecionado com a cor da categoria; ao limpar a seleção
    (ou chamar `limpar_overlays`), os dados permanecem intactos.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Alakoro FiberSense — Análise de Fraturamento (CL-09)")

        self.mascaras_por_padrao: Dict[str, np.ndarray] = {}
        self.ultimo_relatorio: Dict[str, Any] = {"patterns": [], "metadata": {}}

        central = QWidget()
        layout = QVBoxLayout(central)

        splitter = QSplitter(Qt.Horizontal)
        self.viewer_strain = HeatmapView()
        self.viewer_strain_rate = HeatmapView()
        for viewer, titulo in (
            (self.viewer_strain, "Strain Geomecânico (ε)"),
            (self.viewer_strain_rate, "Taxa de Strain (dε/dt)"),
        ):
            holder = QWidget()
            vbox = QVBoxLayout(holder)
            vbox.setContentsMargins(0, 0, 0, 0)
            vbox.addWidget(viewer)
            splitter.addWidget(holder)
        splitter.setSizes([1, 1])
        layout.addWidget(splitter, stretch=3)

        self.lbl_legenda = QLabel(
            "Realces visuais de localização reportada (não reconstituem o campo geomecânico). "
            "Selecione um padrão na lista para isolá-lo; clique novamente para limpar a seleção."
        )
        self.lbl_legenda.setWordWrap(True)
        layout.addWidget(self.lbl_legenda)

        self.lista_resultados = QListWidget()
        self.lista_resultados.setSelectionMode(QListWidget.SingleSelection)
        self.lista_resultados.itemClicked.connect(self._ao_clicar_item)
        layout.addWidget(self.lista_resultados, stretch=1)

        self.setCentralWidget(central)
        self.resize(1200, 720)

    # ─── API pública ───

    def atualizar(
        self,
        strain: np.ndarray,
        strain_rate: np.ndarray,
        relatorio: dict,
    ) -> None:
        """Atualiza os dois heatmaps, os overlays e a lista de padrões.

        Parameters
        ----------
        strain : np.ndarray
            Campo 2D `(n_times, n_channels)` de strain geomecânico não vazio.
        strain_rate : np.ndarray
            Campo 2D `(n_times, n_channels)` de taxa de strain, com o mesmo
            shape de `strain`.
        relatorio : dict
            Relatório contendo `"patterns"` (lista de dicts de detecção) e,
            opcionalmente, `"metadata"` com `dt_s` e `dx_m` para converter as
            coordenadas das detecções em índices de grade.

        Raises
        ------
        ValueError
            Se os arrays não forem 2D não vazios de mesmo shape, ou se
            `relatorio` não tiver `"patterns"` em formato de lista.
        TypeError
            Se `relatorio` não for um mapeamento (dict).
        """
        strain_arr = _como_campo_2d(strain, "strain")
        taxa_arr = _como_campo_2d(strain_rate, "strain_rate")
        if strain_arr.shape != taxa_arr.shape:
            raise ValueError(
                f"strain e strain_rate devem ter o mesmo shape; "
                f"recebido {strain_arr.shape} e {taxa_arr.shape}"
            )
        if not isinstance(relatorio, Mapping):
            raise TypeError("relatorio deve ser um dicionário com a chave 'patterns'")
        if "patterns" not in relatorio:
            raise ValueError("relatorio deve conter a chave 'patterns' (lista de detecções)")
        padroes = relatorio["patterns"]
        if not isinstance(padroes, list):
            raise ValueError("relatorio['patterns'] deve ser uma lista de detecções")

        meta = relatorio.get("metadata") or {}
        if not isinstance(meta, Mapping):
            meta = {}
        n_times, n_channels = strain_arr.shape
        dt_s = _numero_finito(meta.get("dt_s"), 1.0)
        dx_m = _numero_finito(meta.get("dx_m"), 1.0)
        if dt_s <= 0.0:
            dt_s = 1.0
        if dx_m <= 0.0:
            dx_m = 1.0

        self.viewer_strain.set_data(strain_arr, title="Strain Geomecânico (ε)")
        self.viewer_strain_rate.set_data(taxa_arr, title="Taxa de Strain (dε/dt)")

        self.mascaras_por_padrao = {}
        for det in padroes:
            if not isinstance(det, Mapping):
                raise ValueError("cada item de relatorio['patterns'] deve ser um dicionário")
            codigo = str(det.get("pattern", "desconhecido"))
            self.mascaras_por_padrao[codigo] = construir_mascara_deteccao(
                det, n_times, n_channels, dt_s, dx_m
            )

        self.ultimo_relatorio = dict(relatorio)
        self.lista_resultados.blockSignals(True)
        self.lista_resultados.clear()
        for det in padroes:
            self.lista_resultados.addItem(self._formata_deteccao(det))
        self.lista_resultados.blockSignals(False)
        self.lista_resultados.clearSelection()

        self._aplicar_overlay_combinado()

    def atualizar_assinatura(self, signature: dict, detector=None) -> dict:
        """Detecta padrões em uma assinatura do `SignatureGenerator` e atualiza a GUI.

        Utiliza `signature['strain']` e `signature['metadata']` (com fallback em
        `parameters`) chamando `alakoro.processing.fracture_signature_detection`,
        reutilizando `signature['strain_rate']` quando presente.

        Returns
        -------
        dict
            Relatório produzido por `fracture_signature_detection`.
        """
        if not isinstance(signature, Mapping):
            raise TypeError("signature deve ser um dicionário")
        if "strain" not in signature:
            raise ValueError("signature deve conter a chave 'strain'")

        from alakoro.processing.fracture_signature_detection import fracture_signature_detection

        meta = signature.get("metadata") or {}
        params = signature.get("parameters") or {}

        relatorio = fracture_signature_detection(
            signature["strain"],
            strain_rate=signature.get("strain_rate"),
            dt_s=meta.get("dt_s", params.get("dt_s", 1.0)),
            dx_m=meta.get("dx_m", params.get("dx_m", 1.0)),
            gauge_length_m=meta.get("gauge_length_m", params.get("gauge_length_m", 5.0)),
            shutin_time_s=meta.get("shutin_time_s", params.get("shutin_time_s", None)),
            detector=detector,
        )
        self.atualizar(signature["strain"], relatorio["strain_rate"], relatorio)
        return relatorio

    def limpar_overlays(self) -> None:
        """Limpa os overlays visuais dos dois viewers sem apagar os dados carregados."""
        self.viewer_strain.set_overlay(None)
        self.viewer_strain_rate.set_overlay(None)

    # ─── Formatação e overlays internos ───

    @staticmethod
    def _formata_deteccao(det: Mapping[str, Any]) -> str:
        """Formata uma detecção em português com os campos disponíveis."""
        codigo = str(det.get("pattern", "desconhecido"))
        rotulo = ROTULOS_PADROES.get(codigo, codigo)
        partes = [f"{rotulo} ({codigo})"]

        prof = det.get("depth_md")
        if prof is not None and math.isfinite(_numero_finito(prof, float("nan"))):
            partes.append(f"z={float(prof):.1f} m")
        else:
            topo, base = det.get("top_md"), det.get("bottom_md")
            if topo is not None and base is not None:
                partes.append(f"z=[{float(topo):.1f}–{float(base):.1f}] m")

        instante = det.get("time_s")
        if instante is not None and math.isfinite(_numero_finito(instante, float("nan"))):
            partes.append(f"t={float(instante):.2f} s")

        largura = det.get("width_m")
        altura = det.get("height_m")
        if largura is not None and math.isfinite(_numero_finito(largura, float("nan"))):
            partes.append(f"larg={float(largura):.1f} m")
        if altura is not None and math.isfinite(_numero_finito(altura, float("nan"))):
            partes.append(f"alt={float(altura):.1f} m")

        conf = det.get("confidence")
        if conf is not None and math.isfinite(_numero_finito(conf, float("nan"))):
            partes.append(f"conf={float(conf):.2f}")

        return " | ".join(partes)

    def _aplicar_overlay_combinado(self) -> None:
        """Aplica a união (máximo) das máscaras com cor distinta por viewer."""
        if not self.mascaras_por_padrao:
            self.limpar_overlays()
            return
        combinada = np.maximum.reduce(list(self.mascaras_por_padrao.values()))
        self.viewer_strain.set_overlay(combinada, color=COR_OVERLAY_STRAIN)
        self.viewer_strain_rate.set_overlay(combinada, color=COR_OVERLAY_TAXA)

    def _ao_clicar_item(self, item) -> None:
        """Isola o overlay do padrão clicado; clicar no item já selecionado limpa o filtro."""
        linha = self.lista_resultados.row(item)
        selecionadas = self.lista_resultados.selectedItems()
        if len(selecionadas) == 1 and getattr(self, "_ultima_linha_clicada", None) == linha:
            self.lista_resultados.clearSelection()
            self._ultima_linha_clicada = None
            self._aplicar_overlay_combinado()
            return
        self._ultima_linha_clicada = linha

        padroes = self.ultimo_relatorio.get("patterns") or []
        if not (0 <= linha < len(padroes)):
            self._aplicar_overlay_combinado()
            return
        codigo = str(padroes[linha].get("pattern", ""))
        mascara = self.mascaras_por_padrao.get(codigo)
        if mascara is None:
            self.limpar_overlays()
            return
        self.viewer_strain.set_overlay(mascara, color=COR_OVERLAY_STRAIN)
        self.viewer_strain_rate.set_overlay(mascara, color=COR_OVERLAY_TAXA)


def main_fracture_analysis() -> None:  # pragma: no cover - demonstração interativa
    """Demonstração interativa com `generate_frac_interference` (CL-09)."""
    from PySide6.QtWidgets import QApplication

    from alakoro.simulation import AcquisitionConfig, SignatureGenerator, WellGeometry

    app = QApplication.instance() or QApplication([])
    gen = SignatureGenerator(
        WellGeometry(depth_top=1200.0, depth_bottom=1400.0, n_channels=201),
        AcquisitionConfig(trace_interval_s=0.5, duration_s=120.0, gauge_length_m=5.0),
        seed=42,
    )
    assinatura = gen.generate_frac_interference(include_antenna=True)

    janela = JanelaAnaliseFraturamento()
    janela.atualizar_assinatura(assinatura)
    janela.show()
    app.exec()


if __name__ == "__main__":  # pragma: no cover
    main_fracture_analysis()


__all__ = ["JanelaAnaliseFraturamento", "construir_mascara_deteccao", "main_fracture_analysis"]
