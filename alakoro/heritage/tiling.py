"""
Alakoro FiberSense — Pirâmide de tiles para ortofotos gigapixel (cache em disco).
Tile pyramid for gigapixel orthophotos (on-disk cache).

Fase 4 do plano de pendências: o canvas 2D carrega a imagem inteira em
memória (limite prático ~50–100 MPix). Esta função constroi uma pirâmide de
zoom levels em tiles ``TAMANHO_TILE``×``TAMANHO_TILE`` px (PNG em disco —
formato escolhido por compressão sem perda e leitura rápida via Pillow) e o
GUI só decodifica os tiles que intersectam a câmera atual
(`tiles_visiveis`). Imagens pequenas (<= `LIMITE_DIRETO` px no maior lado)
seguem o fluxo direto existente — não regredir o comportamento atual.

Complexidade: a pirâmide completa tem ~4/3 dos pixels da imagem original
(soma geométrica 1 + 1/4 + 1/16 + …) — o custo é O(n) na memória de pico
(nível corrente) e O(n) em disco total.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

__all__ = [
    "TAMANHO_TILE",
    "LIMITE_DIRETO",
    "constroi_piramide",
    "carrega_tile",
    "tiles_visiveis",
    "niveis_para",
]

TAMANHO_TILE = 256  # [pixels] lado de cada tile (formato PNG, sem perda)
LIMITE_DIRETO = 4096  # [pixels] imagens com max(shape) <= isto usam o fluxo direto


def niveis_para(shape: Tuple[int, int]) -> int:
    """Número de níveis da pirâmide (0 = imagem original) para um shape.

    Parameters
    ----------
    shape : (int, int)
        Shape (H, W) [pixels] da imagem original.

    Returns
    -------
    int
        Nº de níveis — o nível mais grosseiro tem max(shape) <= TAMANHO_TILE.
    """
    maior = max(int(shape[0]), int(shape[1]))
    niveis = 0
    while maior > TAMANHO_TILE:
        maior = (maior + 1) // 2
        niveis += 1
    return niveis


def constroi_piramide(
    imagem: np.ndarray,
    diretorio: Path,
    nome: str = "piramide",
) -> Dict[str, Any]:
    """Constrói a pirâmide de tiles PNG em disco e devolve os metadados.

    Parameters
    ----------
    imagem : np.ndarray
        Raster uint8 (H, W) — a cena já quantizada (a GUI converte de [0,1]).
    diretorio : Path
        Diretório de cache (criado se ausente). Layout::
            <dir>/<nome>/nivel_<L>/tile_<linha>_<coluna>.png
            <dir>/<nome>/meta.json
    nome : str
        Nome da pirâmide (um diretório por cena).

    Returns
    -------
    dict
        ``nome``, ``shape_original``, ``niveis`` (int), ``tiles_por_nivel``
        (list de (n_linhas, n_colunas)) e ``tiles_total`` (int).

    Raises
    ------
    ValueError
        Se a imagem não for uint8 2D não vazia.
    """
    raster = np.asarray(imagem)
    if raster.ndim != 2 or raster.size == 0:
        raise ValueError("imagem deve ser uint8 2D não vazio (H, W)")
    if raster.dtype != np.uint8:
        raise ValueError("imagem deve ser uint8 (converta de [0,1] antes)")
    raiz = Path(diretorio) / nome
    raiz.mkdir(parents=True, exist_ok=True)
    niveis = niveis_para(raster.shape)
    corrente = raster
    tiles_por_nivel: List[Tuple[int, int]] = []
    tiles_total = 0
    for nivel in range(niveis + 1):
        dir_nivel = raiz / f"nivel_{nivel}"
        dir_nivel.mkdir(parents=True, exist_ok=True)
        n_linhas = int(np.ceil(corrente.shape[0] / TAMANHO_TILE))
        n_colunas = int(np.ceil(corrente.shape[1] / TAMANHO_TILE))
        for linha in range(n_linhas):
            faixa = corrente[
                linha * TAMANHO_TILE:(linha + 1) * TAMANHO_TILE, :
            ]
            for coluna in range(n_colunas):
                tile = faixa[:, coluna * TAMANHO_TILE:(coluna + 1) * TAMANHO_TILE]
                Image.fromarray(tile).save(
                    dir_nivel / f"tile_{linha}_{coluna}.png", optimize=False
                )
        tiles_por_nivel.append((n_linhas, n_colunas))
        tiles_total += n_linhas * n_colunas
        if nivel < niveis:
            nova_largura = max(1, int(np.ceil(corrente.shape[1] / 2)))
            nova_altura = max(1, int(np.ceil(corrente.shape[0] / 2)))
            corrente = np.asarray(
                Image.fromarray(corrente).resize(
                    (nova_largura, nova_altura), Image.BILINEAR
                )
            )
    meta = {
        "nome": nome,
        "shape_original": [int(raster.shape[0]), int(raster.shape[1])],
        "niveis": niveis,
        "tamanho_tile": TAMANHO_TILE,
        "tiles_por_nivel": tiles_por_nivel,
        "tiles_total": tiles_total,
    }
    (raiz / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def carrega_tile(raiz: Path, nivel: int, linha: int, coluna: int) -> np.ndarray:
    """Decodifica um tile da pirâmide (uint8 (h, w); tile de borda pode ser menor)."""
    with Image.open(Path(raiz) / f"nivel_{nivel}" / f"tile_{linha}_{coluna}.png") as img:
        return np.asarray(img)


def tiles_visiveis(
    meta: Dict[str, Any],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    escala_px_por_unidade: float,
) -> List[Tuple[int, int, int]]:
    """Tiles que intersectam o retângulo visível na escala atual.

    Parameters
    ----------
    meta : dict
        Metadados de :func:`constroi_piramide`.
    x0, y0, x1, y1 : float
        Retângulo visível em coordenadas de pixel do nível 0
        (y0 < y1; o canvas pyqtgraph usa y crescente para baixo com
        ``invertY`` — o item trata a conversão).
    escala_px_por_unidade : float
        Pixels do nível 0 por unidade de tela (zoom: > 1 = aproximado).

    Returns
    -------
    list of (nivel, linha, coluna)
        Tiles a decodificar — nível escolhido para ~1 tile por
        ``TAMANHO_TILE // 2`` pixels de tela (subamostra ao afastar).
    """
    altura0, largura0 = (float(v) for v in meta["shape_original"])
    if escala_px_por_unidade <= 0.0:
        escala_px_por_unidade = 1e-9
    # Nível alvo: telas de < TAMANHO_TILE//2 px por tile usam nível mais grosseiro.
    alvo = 0
    while (
        alvo < meta["niveis"]
        and escala_px_por_unidade * (2 ** (alvo + 1)) * (TAMANHO_TILE // 2)
        < TAMANHO_TILE
    ):
        alvo += 1
    fator = 2 ** alvo
    n_linhas, n_colunas = meta["tiles_por_nivel"][alvo]
    c0 = max(0, int(np.floor(min(x0, x1) / fator / TAMANHO_TILE)))
    c1 = min(n_colunas - 1, int(np.floor(max(x0, x1) / fator / TAMANHO_TILE)))
    l0 = max(0, int(np.floor(min(y0, y1) / fator / TAMANHO_TILE)))
    l1 = min(n_linhas - 1, int(np.floor(max(y0, y1) / fator / TAMANHO_TILE)))
    return [(alvo, l, c) for l in range(l0, l1 + 1) for c in range(c0, c1 + 1)]
