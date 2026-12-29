"""
Alakoro FiberSense — Relatório do projeto heritage em SVG (XML puro) e dados p/ PDF.
Project report generation (pure-XML SVG; PDF is rendered by the GUI via Qt).

Fase 4 do plano de pendências: exportar um relatório visual do planejamento —
ortofoto embutida (PNG base64), polilinha da rota, legenda com parâmetros e
métricas (comprimento da fibra, nº de pontos OSP, criticidade máxima).

Sem deps novas: XML é montado com f-strings + ``xml.sax.saxutils.escape``;
a ortofoto é codificada em PNG via Pillow (já dependência do núcleo heritage).
A renderização em PDF usa ``QPdfWriter`` (PySide6, extra `gui`) na camada GUI —
esta função só produz o SVG, que o Qt converte via ``QSvgRenderer``/pintura
direta, mas o SVG também é um produto final por si só.

Semântica honesta: o relatório é um **resumo do projeto preliminar** para
validação de engenheiro — não substitui laudo técnico.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union
from xml.sax.saxutils import escape

import numpy as np
from PIL import Image

__all__ = ["gera_svg_relatorio", "metricas_para_legenda"]

# Escala do SVG: 1 unidade = 1 pixel da ortofoto (a legenda fica fora da
# imagem, à direita, em uma faixa de largura fixa em unidades de pixel).
_LARGURA_LEGENDA = 360
_FONTE = "font-family='sans-serif' font-size='13'"


def _cinza_para_rgb(imagem: np.ndarray) -> np.ndarray:
    """Converte o cinza [0,1] da cena em RGB uint8 (requantiza 255 níveis)."""
    dados = np.clip(np.asarray(imagem, dtype=float), 0.0, 1.0)
    if not np.all(np.isfinite(dados)):
        dados = np.nan_to_num(dados, nan=0.0)
    cinza = np.round(dados * 255.0).astype(np.uint8)
    return np.stack([cinza] * 3, axis=-1)


def _png_base64(rgb: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def metricas_para_legenda(
    *,
    comprimento_m: float,
    n_pontos_osp: Optional[int] = None,
    criticidade_max: Optional[float] = None,
    n_regioes: Optional[int] = None,
) -> Dict[str, str]:
    """Formata as métricas do planejamento para a legenda do relatório.

    Parameters
    ----------
    comprimento_m : float
        Comprimento da fibra planejada [m].
    n_pontos_osp : int, opcional
        Nº de pontos ótimos de sensores (OSP modal) aplicados.
    criticidade_max : float, opcional
        Valor máximo do mapa de criticidade [adimensional].
    n_regioes : int, opcional
        Nº de regiões prioritárias desenhadas/aplicadas.

    Returns
    -------
    dict
        Pares rótulo (PT/EN) → valor formatado.
    """
    linhas = {"Comprimento da fibra / Fiber length": f"{float(comprimento_m):.2f} m"}
    if n_pontos_osp is not None:
        linhas["Pontos ótimos OSP / Optimal OSP points"] = str(int(n_pontos_osp))
    if criticidade_max is not None:
        linhas["Criticidade máxima / Max criticality"] = f"{float(criticidade_max):.2f}"
    if n_regioes is not None:
        linhas["Regiões prioritárias / Priority regions"] = str(int(n_regioes))
    return linhas


def gera_svg_relatorio(
    imagem: np.ndarray,
    pontos_rota_m: Optional[np.ndarray],
    gsd_m_px: float,
    parametros: Dict[str, Any],
    metricas: Dict[str, str],
    caminho: Optional[Union[str, Path]] = None,
) -> str:
    """Gera o relatório do projeto em SVG (ortofoto + rota + legenda).

    Parameters
    ----------
    imagem : np.ndarray
        Ortofoto da cena (H, W) [0, 1] (float; NaN vira 0).
    pontos_rota_m : np.ndarray, opcional
        Polilinha da rota (N, 2) [m] (colunas x, y — mesmo contrato de
        `planejar_instalacao`); None omite a rota.
    gsd_m_px : float
        Resolução da ortofoto [m/pixel] (> 0) — converte a rota [m] em
        coordenadas do SVG [pixel].
    parametros : dict
        Parâmetros do planejamento para a legenda (ex.:
        ``passo_m``, ``raio_minimo_curvatura_m``, ``peso_criticidade``).
    metricas : dict
        Métricas formatadas (ver :func:`metricas_para_legenda`).
    caminho : str | Path, opcional
        Se informado, grava o SVG neste arquivo (codificação UTF-8).

    Returns
    -------
    str
        Conteúdo SVG (XML) — também gravado em ``caminho`` quando dado.

    Raises
    ------
    ValueError
        Se a imagem não for 2D não vazia ou ``gsd_m_px`` inválido.
    """
    raster = np.asarray(imagem)
    if raster.ndim != 2 or raster.size == 0:
        raise ValueError("imagem deve ser um raster 2D não vazio (H, W)")
    gsd = float(gsd_m_px)
    if not np.isfinite(gsd) or gsd <= 0.0:
        raise ValueError(f"gsd_m_px deve ser finito e > 0 [m] (recebido: {gsd})")

    altura, largura = raster.shape
    largura_total = largura + _LARGURA_LEGENDA
    altura_total = altura
    partes = [
        f"<svg xmlns='http://www.w3.org/2000/svg' "
        f"xmlns:xlink='http://www.w3.org/1999/xlink' "
        f"width='{largura_total}' height='{altura_total}' "
        f"viewBox='0 0 {largura_total} {altura_total}'>",
        f"<rect x='0' y='0' width='{largura_total}' height='{altura_total}' "
        f"fill='white'/>",
        f"<image x='0' y='0' width='{largura}' height='{altura}' "
        f"xlink:href='data:image/png;base64,{_png_base64(_cinza_para_rgb(raster))}'/>",
    ]
    if pontos_rota_m is not None:
        rota = np.asarray(pontos_rota_m, dtype=float)
        if rota.ndim != 2 or rota.shape[0] < 2 or rota.shape[1] != 2:
            raise ValueError(
                "pontos_rota_m deve ser (N>=2, 2) [m] (ou None para omitir)"
            )
        if not np.all(np.isfinite(rota)):
            raise ValueError("pontos_rota_m deve ser (N>=2, 2) finito [m]")
        # y cresce para baixo no SVG: v [m] vem do rodapé → inverte.
        pontos = " ".join(
            f"{p[0] / gsd:.1f},{altura - p[1] / gsd:.1f}" for p in rota
        )
        partes.append(
            f"<polyline points='{pontos}' fill='none' stroke='#3cdc3c' "
            f"stroke-width='{max(2, int(round(0.02 / gsd)))}'/>"
        )
    # Legenda (faixa à direita da ortofoto)
    x0 = largura + 14
    partes.append(f"<text x='{x0}' y='26' {_FONTE} font-weight='bold'>"
                  f"Alakoro FiberSense — Planejamento Heritage / Heritage Planning</text>")
    y = 52
    partes.append(
        f"<text x='{x0}' y='{y}' {_FONTE} font-weight='bold' fill='#555'>"
        f"Parâmetros / Parameters</text>"
    )
    y += 22
    for nome, valor in parametros.items():
        partes.append(
            f"<text x='{x0}' y='{y}' {_FONTE} fill='#333'>"
            f"{escape(str(nome))}: {escape(str(valor))}</text>"
        )
        y += 20
    y += 14
    partes.append(
        f"<text x='{x0}' y='{y}' {_FONTE} font-weight='bold' fill='#555'>"
        f"Métricas / Metrics</text>"
    )
    y += 22
    for nome, valor in metricas.items():
        partes.append(
            f"<text x='{x0}' y='{y}' {_FONTE} fill='#333'>"
            f"{escape(str(nome))}: {escape(str(valor))}</text>"
        )
        y += 20
    partes.append(
        f"<text x='{x0}' y='{altura_total - 12}' {_FONTE} fill='#888'>"
        f"GSD {gsd:.4f} m/px • projeto preliminar — exige validação de "
        f"engenheiro / preliminary design</text>"
    )
    partes.append("</svg>")
    svg = "\n".join(partes)
    if caminho is not None:
        caminho = Path(caminho)
        caminho.parent.mkdir(parents=True, exist_ok=True)
        caminho.write_text(svg, encoding="utf-8")
    return svg
