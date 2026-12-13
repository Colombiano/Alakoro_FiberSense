"""
Alakoro FiberSense — Carregamento de ortofotos para o heritage planning.
Orthophoto loading for heritage planning.

Ponto de entrada do pipeline: lê arquivos de imagem (PNG/TIFF/JPG) via
Pillow e normaliza para escala de cinza float [0,1]:

- 8-bit ('L') → /255; 16-bit ('I;16'/'I') → /65535; 'F' → clip [0,1];
- RGB/RGBA/P → luminância Rec.601 (0.299R + 0.587G + 0.114B), alpha
  composto sobre branco.

Se GDAL (`osgeo`) estiver disponível E o arquivo for um GeoTIFF
georreferenciado, o GeoTransform deriva o GSD automaticamente [m/pixel] e a
projeção fornece o CRS (ex.: "EPSG:31983"). GDAL é extra opcional — sem ele,
informe `gsd_m_px` explicitamente.

Pipeline entry point: Pillow-based loader to float grayscale [0,1]; GDAL
(optional extra) derives GSD/CRS from georeferenced GeoTIFFs.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np
from PIL import Image

try:  # extra opcional — GeoTIFF georreferenciado (GSD + CRS automáticos)
    from osgeo import gdal, osr

    HAS_GDAL = True
except ImportError:  # pragma: sem cobertura (depende do ambiente)
    gdal = None
    osr = None
    HAS_GDAL = False

_LUMINANCIA_REC601 = (0.299, 0.587, 0.114)


def _gdal_deriva_georreferencia(caminho: Path) -> tuple:
    """Extrai (gsd_m_px, crs) de um GeoTIFF via GDAL; (None, None) se indisponível."""
    if not HAS_GDAL:
        return None, None
    try:
        dataset = gdal.Open(str(caminho))
        if dataset is None:
            return None, None
        gsd = None
        transformacao = dataset.GetGeoTransform(can_return_null=True)
        if transformacao is not None:
            gsd_x = abs(float(transformacao[1]))
            gsd_y = abs(float(transformacao[5]))
            if gsd_x > 0.0 and gsd_y > 0.0:
                gsd = 0.5 * (gsd_x + gsd_y)
        crs = None
        projecao = dataset.GetProjection()
        if projecao:
            sistema = osr.SpatialReference(wkt=projecao)
            sistema.AutoIdentifyEPSG()
            codigo = sistema.GetAuthorityCode(None)
            if codigo:
                crs = f"EPSG:{codigo}"
            elif sistema.GetAttrValue("PROJCS") or sistema.GetAttrValue("GEOGCS"):
                crs = sistema.GetAttrValue("PROJCS") or sistema.GetAttrValue("GEOGCS")
        return gsd, crs
    except Exception:  # GDAL quebrado/não é GeoTIFF: cai no caminho PIL puro
        return None, None


def _para_cinza_float(imagem: Image.Image) -> np.ndarray:
    """Converte um PIL.Image aberto para float 2D [0,1] (luminância Rec.601)."""
    modo = imagem.mode
    if modo in ("I;16", "I;16B", "I;16L", "I"):
        return np.clip(np.asarray(imagem, dtype=np.float64) / 65535.0, 0.0, 1.0)
    if modo == "F":
        return np.clip(np.asarray(imagem, dtype=np.float64), 0.0, 1.0)
    if modo == "RGBA" or (modo == "LA"):
        rgba = np.asarray(imagem.convert("RGBA"), dtype=np.float64) / 255.0
        alfa = rgba[..., 3:4]
        rgb = rgba[..., :3] * alfa + (1.0 - alfa)  # composto sobre branco
        return np.clip(rgb @ np.array(_LUMINANCIA_REC601), 0.0, 1.0)
    rgb = np.asarray(imagem.convert("RGB"), dtype=np.float64) / 255.0
    return np.clip(rgb @ np.array(_LUMINANCIA_REC601), 0.0, 1.0)


def carrega_ortofoto(
    caminho: Union[str, Path],
    gsd_m_px: Optional[float] = None,
) -> Dict[str, Any]:
    """Carrega uma ortofoto e devolve cinza [0,1], GSD [m/pixel] e CRS.

    Parameters
    ----------
    caminho : str | Path
        Arquivo de imagem (PNG/TIFF/JPG); GeoTIFFs georreferenciados dão
        GSD/CRS automáticos quando GDAL está instalado (`HAS_GDAL`).
    gsd_m_px : float, opcional
        Resolução espacial explícita [m/pixel] (> 0); obrigatória quando o
        GSD não pode ser derivado do arquivo (ex.: PNG sem GDAL).

    Returns
    -------
    dict
        ``imagem`` (np.ndarray float (H, W) em [0,1], luminância Rec.601),
        ``gsd_m_px`` (float [m/pixel]) e ``crs`` (str tipo "EPSG:31983", ou
        None quando ausente/indisponível).

    Raises
    ------
    ValueError
        Se ``gsd_m_px`` não for fornecido nem derivável, ou for <= 0.
    """
    caminho = Path(caminho)
    if not caminho.exists():
        raise ValueError(f"arquivo de ortofoto não encontrado: {caminho}")

    gsd_derivado, crs = _gdal_deriva_georreferencia(caminho)
    gsd_final = float(gsd_m_px) if gsd_m_px is not None else gsd_derivado
    if gsd_final is None or not np.isfinite(gsd_final) or gsd_final <= 0.0:
        raise ValueError(
            "gsd_m_px não fornecido e não derivável do arquivo; informe a "
            "resolução espacial [m/pixel] da ortofoto explicitamente"
        )

    with Image.open(caminho) as imagem:
        cinza = _para_cinza_float(imagem)

    return {
        "imagem": cinza.astype(float),
        "gsd_m_px": float(gsd_final),
        "crs": crs,
    }


__all__ = ["HAS_GDAL", "carrega_ortofoto"]
