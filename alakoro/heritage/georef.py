"""
Alakoro FiberSense — Escrita georreferenciada (GeoTIFF/GeoPackage) do heritage.
Georeferenced export (GeoTIFF/GeoPackage) for heritage planning.

Par da leitura de `alakoro.heritage.io_ortofoto` (que deriva GSD/CRS de
GeoTIFFs via GDAL): aqui a cena atual da GUI — ortofoto raster [0,1] +
`transformacao` pixel ↔ uv [m] — é gravada como GeoTIFF com GeoTransform e
CRS (ex.: SIRGAS 2000 / UTM 23S, EPSG:31983), e a rota planejada como
GeoPackage vetorial.

GDAL (`osgeo`) é extra opcional — sem ele as funções levantam `RuntimeError`
com mensagem PT orientando a instalação (mesmo padrão de `HAS_GL`).

Semântica honesta: sem GCP/EXIF de uma captura real, a cena está em um
sistema **local** (u/v [m], origem conforme a `transformacao`). Exportar em
um CRS projetado assume que esse sistema local coincide com o CRS informado
(âncora (0, 0) no datum) — válido para mockups e interoperabilidade de
ferramentas, **não** para posicionamento absoluto em campo (Fase 13: GCP).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np

try:  # extra opcional — escrita GeoTIFF/GeoPackage
    from osgeo import gdal, ogr, osr

    HAS_GDAL = True
except ImportError:  # pragma: sem cobertura (depende do ambiente)
    gdal = ogr = osr = None
    HAS_GDAL = False

_MENSAGEM_GDAL = (
    "Escrita georreferenciada (GeoTIFF/GeoPackage) indisponível: instale GDAL "
    "no sistema (apt install libgdal-dev) e no venv (pip install GDAL). As "
    "exportações locais (GeoJSON/PNG/Lua) continuam funcionando sem GDAL."
)

__all__ = ["HAS_GDAL", "grava_geotiff", "grava_geopackage"]


def _exige_gdal() -> None:
    if not HAS_GDAL:
        raise RuntimeError(_MENSAGEM_GDAL)


def _sistema_referencia(crs: str) -> Any:
    """Constrói osr.SpatialReference a partir de 'EPSG:nnnn' (ou string WKT)."""
    sistema = osr.SpatialReference()
    if sistema.SetFromUserInput(str(crs)) != 0:
        raise ValueError(
            f"CRS inválido: {crs!r} (use o formato 'EPSG:31983' ou WKT)"
        )
    return sistema


def _transformacao_valida(transformacao: Dict[str, Any]) -> tuple:
    """Extrai e valida (umin, vmax, resolucao_m_px) da transformacao da cena."""
    try:
        umin = float(transformacao["umin"])
        vmin = float(transformacao["vmin"])
        res = float(transformacao["resolucao_m_px"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "transformacao deve conter umin/vmin/resolucao_m_px numéricos "
            f"[m] (recebido: {transformacao!r})"
        ) from exc
    if not (np.isfinite(umin) and np.isfinite(vmin) and np.isfinite(res)):
        raise ValueError("transformacao com valores não finitos [m]")
    if res <= 0.0:
        raise ValueError(f"resolucao_m_px deve ser > 0 [m] (recebido: {res})")
    return umin, vmin, res


def grava_geotiff(
    imagem: np.ndarray,
    transformacao: Dict[str, Any],
    crs: str,
    caminho: Union[str, Path],
) -> Path:
    """Grava a ortofoto da cena como GeoTIFF georreferenciado (1 banda, uint8).

    Parameters
    ----------
    imagem : np.ndarray
        Raster (H, W) da ortofoto; valores em [0, 1] (float) ou uint8 —
        float é quantizado para uint8 (escala 255, arredondamento).
    transformacao : dict
        Mesmo contrato de `imagem_de_profundidade`/`_transformacao_atual`:
        ``umin``/``vmin`` [m] (origem do canto inferior esquerdo em u/v) e
        ``resolucao_m_px`` [m/pixel] (> 0).
    crs : str
        Sistema de referência de saída (ex.: "EPSG:31983" — SIRGAS 2000 /
        UTM 23S). Aceita qualquer string parseável por
        ``osr.SetFromUserInput``.
    caminho : str | Path
        Arquivo de saída ``.tif``.

    Returns
    -------
    Path
        Caminho do GeoTIFF gravado.

    Raises
    ------
    RuntimeError
        GDAL ausente (mensagem PT orientando a instalação).
    ValueError
        Raster vazio/ não finito, transformação incompleta ou CRS inválido.
    """
    _exige_gdal()
    raster = np.asarray(imagem)
    if raster.ndim != 2 or raster.size == 0:
        raise ValueError("imagem deve ser um raster 2D não vazio (H, W)")
    if raster.dtype == np.uint8:
        dados = raster
    else:
        dados_f = np.asarray(raster, dtype=float)
        if not np.all(np.isfinite(dados_f)):
            raise ValueError("imagem contém valores não finitos (NaN/inf)")
        dados = np.round(np.clip(dados_f, 0.0, 1.0) * 255.0).astype(np.uint8)
    umin, vmin, res = _transformacao_valida(transformacao)
    if not str(crs).strip():
        raise ValueError("crs não informado (use o formato 'EPSG:31983')")
    sistema = _sistema_referencia(crs)

    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    driver = gdal.GetDriverByName("GTiff")
    n_linhas, n_colunas = dados.shape
    dataset = driver.Create(
        str(caminho), n_colunas, n_linhas, bands=1, eType=gdal.GDT_Byte
    )
    if dataset is None:
        raise RuntimeError(f"GDAL não criou o dataset: {caminho}")
    # GeoTransform: origem (u min, v max), pixel (res, −res) — norte para cima.
    dataset.SetGeoTransform((umin, res, 0.0, vmin + n_linhas * res, 0.0, -res))
    dataset.SetProjection(sistema.ExportToWkt())
    faixa = dataset.GetRasterBand(1)
    faixa.SetNoDataValue(0.0)
    faixa.WriteArray(dados)
    faixa.FlushCache()
    dataset.FlushCache()
    dataset = None  # fecha o arquivo (GDAL ≤ 3.x)
    return caminho


def grava_geopackage(
    geojson: Dict[str, Any],
    crs: str,
    caminho: Union[str, Path],
) -> Path:
    """Grava um GeoJSON de rota (FeatureCollection) como GeoPackage vetorial.

    Parameters
    ----------
    geojson : dict
        FeatureCollection com ao menos uma Feature; a geometria da primeira
        deve ser LineString (XY) ou LineString Z (coordenadas 2D/3D [m]).
        As propriedades viram campos da camada (tipos int/float/str).
    crs : str
        CRS de saída (ex.: "EPSG:31983"); mesmo contrato de
        :func:`grava_geotiff`.
    caminho : str | Path
        Arquivo de saída ``.gpkg``.

    Returns
    -------
    Path
        Caminho do GeoPackage gravado.

    Raises
    ------
    RuntimeError
        GDAL ausente (mensagem PT orientando a instalação).
    ValueError
        GeoJSON sem features, geometria não suportada ou CRS inválido.
    """
    _exige_gdal()
    features = (geojson or {}).get("features") or []
    if not features:
        raise ValueError("geojson deve conter ao menos uma feature (rota)")
    geometria = features[0].get("geometry") or {}
    if geometria.get("type") != "LineString":
        raise ValueError(
            f"geometria da rota deve ser LineString (recebido: "
            f"{geometria.get('type')!r})"
        )
    coordenadas = geometria.get("coordinates") or []
    if not coordenadas or len(coordenadas[0]) not in (2, 3):
        raise ValueError("coordenadas da rota devem ser 2D [x, y] ou 3D [x, y, z] [m]")
    if not str(crs).strip():
        raise ValueError("crs não informado (use o formato 'EPSG:31983')")
    sistema = _sistema_referencia(crs)

    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    if caminho.exists():  # GPKG não sobrescreve: recria do zero
        caminho.unlink()
    driver = ogr.GetDriverByName("GPKG")
    fonte = driver.CreateDataSource(str(caminho))
    if fonte is None:
        raise RuntimeError(f"GDAL não criou o GeoPackage: {caminho}")
    tipo_geometria = (
        ogr.wkbLineString25D if len(coordenadas[0]) == 3 else ogr.wkbLineString
    )
    camada = fonte.CreateLayer("rota_fibra", sistema, geom_type=tipo_geometria)
    if camada is None:
        raise RuntimeError(f"falha ao criar a camada 'rota_fibra' em {caminho}")

    def _define_campos(propriedades: Dict[str, Any]) -> Dict[str, Any]:
        campos: Dict[str, Any] = {}
        for nome, valor in propriedades.items():
            if isinstance(valor, bool):
                campos[nome] = ogr.OFTInteger
            elif isinstance(valor, int):
                campos[nome] = ogr.OFTInteger
            elif isinstance(valor, float):
                campos[nome] = ogr.OFTReal
            else:
                campos[nome] = ogr.OFTString
            camada.CreateField(ogr.FieldDefn(str(nome), campos[nome]))
        return campos

    for indice, feature in enumerate(features):
        props = feature.get("properties") or {}
        if indice == 0:
            campos = _define_campos(props)
        geometria_json = json.dumps(feature.get("geometry") or {})
        objeto = ogr.CreateGeometryFromJson(geometria_json)
        if objeto is None:
            raise ValueError("geometria da feature inválida (JSON não parseou)")
        registro = ogr.Feature(camada.GetLayerDefn())
        registro.SetGeometry(objeto)
        for nome, valor in props.items():
            registro.SetField(str(nome), valor)
        camada.CreateFeature(registro)
        registro = None
    camada = None
    fonte = None
    return caminho
