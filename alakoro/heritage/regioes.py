"""
Alakoro FiberSense — Regiões prioritárias desenhadas (rasterização e persistência).
User-drawn priority regions (rasterization and persistence).

Fase 3 do plano de pendências: polígono/lasso desenhado no canvas 2D da GUI
vira máscara 0/1 (ráster) que alimenta `combina_criticidade` como
``regioes_prioritarias`` — coexistindo com as regiões do OSP modal (Fase 1b,
que a GUI soma a estas antes de recombinar).

Convenções de peso: a GUI permite pesos discretos 0,5 / 1,0 / 2,0 por região.
Como `combina_criticidade` clipa a máscara em [0, 1], a GUI normaliza internamente
para ``peso / 2`` (0,25 / 0,5 / 1,0), preservando a distinção dos três pesos na
contribuição ``peso_regiao · máscara``. A persistência (PNG uint8 / GeoTIFF
float32) armazenam a máscara normalizada (``peso/2`` ∈ {0,25; 0,5; 1,0}) na
MESMA escala da memória — a carga é direta, sem transformação.

Semântica honesta: regiões desenhadas são **evidência de prioridade do
usuário** (engenheiro marca vergas, arcos, bases de torre) — não é detecção
automática de dano.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

import numpy as np

try:  # extra opcional — persistência GeoTIFF (float32)
    from osgeo import gdal, osr

    HAS_GDAL = True
except ImportError:  # pragma: sem cobertura (depende do ambiente)
    gdal = osr = None
    HAS_GDAL = False

__all__ = [
    "HAS_GDAL",
    "PESOS_REGIAO",
    "poligono_para_mascara",
    "mascara_com_peso",
    "une_mascaras",
    "grava_mascara_png",
    "carrega_mascara_png",
    "grava_mascara_geotiff",
    "carrega_mascara_geotiff",
]

# Pesos discretos oferecidos pela GUI por região (0,5/1,0/2,0). A máscara
# combinada armazena peso/2 para distinguir os três níveis dentro de [0, 1].
PESOS_REGIAO: Tuple[float, float, float] = (0.5, 1.0, 2.0)


def poligono_para_mascara(
    vertices: Sequence[Sequence[float]],
    n_linhas: int,
    n_colunas: int,
) -> np.ndarray:
    """Rasteriza um polígono (vértices em linha/coluna) em máscara bool.

    Parameters
    ----------
    vertices : sequence de (float, float)
        Vértices do polígono em coordenadas de pixel ``(linha, coluna)``
        (mesma convenção das células do canvas; o centro do pixel (l, c) é
        (l + 0,5, c + 0,5) — aqui os vértices são tratados como coordenadas
        contínuas no mesmo espaço). Fecha o polígono implicitamente.
    n_linhas, n_colunas : int
        Shape da grade de saída [pixels] (> 0).

    Returns
    -------
    np.ndarray
        Máscara (n_linhas, n_colunas) bool — True dentro do polígono.

    Raises
    ------
    ValueError
        Menos de 3 vértices ou shape inválido.
    """
    if n_linhas <= 0 or n_colunas <= 0:
        raise ValueError("n_linhas/n_colunas devem ser > 0 [pixels]")
    pontos = np.asarray(list(vertices), dtype=float)
    if pontos.ndim != 2 or pontos.shape[0] < 3 or pontos.shape[1] != 2:
        raise ValueError(
            f"polígono precisa de >= 3 vértices (linha, coluna); recebido: "
            f"{pontos.shape}"
        )
    # Ray casting vetorizado: para cada linha y, conta interseções das arestas
    # com a semirreta à direita; ímpar → dentro. y = coluna da grade.
    y = np.arange(n_colunas, dtype=float) + 0.5
    x = np.arange(n_linhas, dtype=float) + 0.5
    dentro = np.zeros((n_linhas, n_colunas), dtype=bool)
    n = len(pontos)
    for i in range(n):
        x1, y1 = pontos[i]
        x2, y2 = pontos[(i + 1) % n]
        # aresta cruza a faixa horizontal do pixel e à direita de x
        cruzando = (y1 <= y) != (y2 <= y)
        if not cruzando.any():
            continue
        xi = x1 + (y - y1) * (x2 - x1) / np.where(np.abs(y2 - y1) < 1e-12, 1e-12, y2 - y1)
        mascara_linha = cruzando & (xi[None, :] > x[:, None])
        dentro ^= mascara_linha
    return dentro


def mascara_com_peso(mascara: np.ndarray, peso: float) -> np.ndarray:
    """Máscara ponderada: ``peso / 2`` onde True, 0 fora (pesos 0,5/1,0/2,0)."""
    if peso not in PESOS_REGIAO:
        raise ValueError(
            f"peso deve ser um de {PESOS_REGIAO} (recebido: {peso})"
        )
    return np.where(np.asarray(mascara, dtype=bool), peso / 2.0, 0.0)


def une_mascaras(mascaras: Sequence[np.ndarray]) -> np.ndarray:
    """Soma máscaras ponderadas e clipa em [0, 1] (sobreposição não acumula)."""
    listas = [np.asarray(m, dtype=float) for m in mascaras if m is not None]
    if not listas:
        raise ValueError("ao menos uma máscara deve ser fornecida")
    forma = listas[0].shape
    if any(m.shape != forma for m in listas):
        raise ValueError(f"todas as máscaras devem ter o mesmo shape {forma}")
    return np.clip(np.sum(listas, axis=0), 0.0, 1.0)


# ─── Persistência ────────────────────────────────────────────────────────────


def grava_mascara_png(
    mascara: np.ndarray, caminho: Union[str, Path]
) -> Path:
    """Grava a máscara ponderada como PNG uint8 (convenção ``clip(peso/2)``·255).

    Parameters
    ----------
    mascara : np.ndarray
        Máscara float (H, W) em [0, 1] (pesos/2 normalizados).
    caminho : str | Path
        Arquivo ``.png`` de saída.

    Returns
    -------
    Path
        Caminho gravado.
    """
    from PIL import Image

    dados = np.round(np.clip(np.asarray(mascara, dtype=float), 0.0, 1.0) * 255.0)
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(dados.astype(np.uint8), mode="L").save(caminho)
    return caminho


def carrega_mascara_png(
    caminho: Union[str, Path],
    n_linhas: Optional[int] = None,
    n_colunas: Optional[int] = None,
) -> np.ndarray:
    """Carrega uma máscara PNG (escala normalizada peso/2) e reamostra.

    Parameters
    ----------
    caminho : str | Path
        PNG gravado por :func:`grava_mascara_png`.
    n_linhas, n_colunas : int, opcional
        Shape alvo [pixels]; shape diferente é reamostrado por vizinho mais
        próximo (PIL ``resize`` com NEAREST).

    Returns
    -------
    np.ndarray
        Máscara float (H, W) em [0, 1] (mesma escala normalizada da memória).
    """
    from PIL import Image

    with Image.open(caminho) as imagem:
        dados = np.asarray(imagem.convert("L"), dtype=float) / 255.0
    mascara = dados  # arquivo e memória usam a mesma escala normalizada (peso/2)
    if n_linhas is not None and n_colunas is not None:
        if mascara.shape != (int(n_linhas), int(n_colunas)):
            from PIL import Image as _Img

            mascara = (
                np.asarray(
                    _Img.fromarray((np.clip(mascara, 0, 1) * 255).astype(np.uint8))
                    .resize((int(n_colunas), int(n_linhas)), _Img.NEAREST),
                    dtype=float,
                )
                / 255.0
            )
    return np.clip(mascara, 0.0, 1.0)


def grava_mascara_geotiff(
    mascara: np.ndarray,
    transformacao: Dict[str, Any],
    crs: str,
    caminho: Union[str, Path],
) -> Path:
    """Grava a máscara ponderada como GeoTIFF float32 georreferenciado.

    Parameters
    ----------
    mascara : np.ndarray
        Máscara float (H, W) em [0, 1] (pesos/2 normalizados).
    transformacao : dict
        Mesmo contrato de `imagem_de_profundidade` (``umin``/``vmin``/
        ``resolucao_m_px`` [m]).
    crs : str
        CRS de saída (ex.: "EPSG:31983").
    caminho : str | Path
        Arquivo ``.tif`` de saída.

    Returns
    -------
    Path
        Caminho gravado.

    Raises
    ------
    RuntimeError
        GDAL ausente (mensagem PT orientando a instalação).
    """
    if not HAS_GDAL:
        raise RuntimeError(
            "Persistência GeoTIFF indisponível: instale GDAL no sistema "
            "(apt install libgdal-dev) e no venv (pip install GDAL). O PNG "
            "local continua funcionando sem GDAL."
        )
    dados = np.clip(np.asarray(mascara, dtype=np.float32), 0.0, 1.0)
    umin = float(transformacao["umin"])
    vmin = float(transformacao["vmin"])
    res = float(transformacao["resolucao_m_px"])
    if res <= 0.0:
        raise ValueError(f"resolucao_m_px deve ser > 0 [m] (recebido: {res})")
    sistema = osr.SpatialReference()
    if sistema.SetFromUserInput(str(crs)) != 0:
        raise ValueError(f"CRS inválido: {crs!r} (use o formato 'EPSG:31983')")

    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    n_linhas, n_colunas = dados.shape
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(
        str(caminho), n_colunas, n_linhas, bands=1, eType=gdal.GDT_Float32
    )
    if dataset is None:
        raise RuntimeError(f"GDAL não criou o dataset: {caminho}")
    dataset.SetGeoTransform((umin, res, 0.0, vmin + n_linhas * res, 0.0, -res))
    dataset.SetProjection(sistema.ExportToWkt())
    faixa = dataset.GetRasterBand(1)
    faixa.SetNoDataValue(0.0)
    faixa.WriteArray(dados)
    faixa.FlushCache()
    dataset.FlushCache()
    dataset = None
    return caminho


def carrega_mascara_geotiff(
    caminho: Union[str, Path],
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Carrega uma máscara GeoTIFF (float32) e sua transformação.

    Returns
    -------
    (np.ndarray, dict)
        Máscara float (H, W) em [0, 1] (mesma escala da memória) e
        ``transformacao`` (``umin``/``vmin``/``resolucao_m_px`` [m]).
    """
    if not HAS_GDAL:
        raise RuntimeError(
            "Leitura GeoTIFF indisponível: instale GDAL (apt install "
            "libgdal-dev + pip install GDAL)."
        )
    dataset = gdal.Open(str(caminho))
    if dataset is None:
        raise ValueError(f"arquivo inválido ou corrompido: {caminho}")
    faixa = dataset.GetRasterBand(1)
    dados = np.asarray(faixa.ReadAsArray(), dtype=float)
    gt = dataset.GetGeoTransform()
    transformacao = {
        "umin": float(gt[0]),
        "vmin": float(gt[3] + gt[5] * dataset.RasterYSize),  # gt[3] é o topo
        "resolucao_m_px": abs(float(gt[1])),
    }
    dataset = None
    return np.clip(dados, 0.0, 1.0), transformacao
