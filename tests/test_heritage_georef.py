"""
Alakoro FiberSense — Testes da escrita georreferenciada (GeoTIFF/GeoPackage).

Roundtrip: gravar a cena com `grava_geotiff` e reler com `carrega_ortofoto`
(GSD/CRS automáticos), conferindo GeoTransform e quantização; GeoPackage da
rota relido via OGR (geometria, CRS e campos); guard sem GDAL (mock) com
mensagem PT; validações de entrada.

Os testes de roundtrip pulam sem GDAL (`HAS_GDAL=False`) — no ambiente do
usuário GDAL 3.10.3 está ativo e eles rodam de verdade.

Roda headless: QT_QPA_PLATFORM=offscreen (não usado aqui, mas padrão da suíte).
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from alakoro.heritage import georef
from alakoro.heritage.georef import HAS_GDAL, grava_geopackage, grava_geotiff
from alakoro.heritage.io_ortofoto import carrega_ortofoto

precisa_gdal = pytest.mark.skipif(not HAS_GDAL, reason="GDAL não instalado")


# ─── Fixtures ────────────────────────────────────────────────────────────────


@pytest.fixture
def cena():
    """Raster 50×40 [0,1] + transformacao u/v com origem fora de zero."""
    rng = np.random.default_rng(7)
    imagem = rng.uniform(0.0, 1.0, (50, 40))
    transformacao = {"umin": -0.4, "vmin": -0.25, "resolucao_m_px": 0.02}
    return imagem, transformacao


def _geojson_rota(n=5):
    coords = [[float(i), float(i) * 0.5] for i in range(n)]
    return {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {"comprimento_m": 3.25, "nome": "rota-teste"},
            }
        ],
    }


# ─── grava_geotiff ───────────────────────────────────────────────────────────


@precisa_gdal
def test_geotiff_roundtrip_gsd_crs_e_imagem(tmp_path, cena):
    """Roundtrip completo: grava e relê com carrega_ortofoto (GSD/CRS/imagem)."""
    imagem, transformacao = cena
    saida = grava_geotiff(imagem, transformacao, "EPSG:31983", tmp_path / "cena.tif")

    info = carrega_ortofoto(saida)
    assert info["gsd_m_px"] == pytest.approx(0.02, abs=1e-9)
    assert info["crs"] == "EPSG:31983"
    assert info["imagem"].shape == imagem.shape
    # quantização uint8: erro máximo 1/255 + arredondamento
    assert np.max(np.abs(info["imagem"] - imagem)) <= (1.0 / 255.0) + 1e-12


@precisa_gdal
def test_geotiff_geotransform_origem_vmax_e_pixel(tmp_path, cena):
    """GeoTransform: origin (umin, vmin + H·res), pixel (res, −res)."""
    from osgeo import gdal

    imagem, transformacao = cena
    saida = grava_geotiff(imagem, transformacao, "EPSG:31983", tmp_path / "cena.tif")

    ds = gdal.Open(str(saida))
    gt = ds.GetGeoTransform()
    n_linhas = imagem.shape[0]
    assert gt[0] == pytest.approx(-0.4)  # umin
    assert gt[1] == pytest.approx(0.02)  # res (x)
    assert gt[3] == pytest.approx(-0.25 + n_linhas * 0.02)  # vmax
    assert gt[5] == pytest.approx(-0.02)  # −res (y)
    ds = None


@precisa_gdal
def test_geotiff_uint8_preserved_byte_a_byte(tmp_path, cena):
    """Raster uint8 de entrada é gravado sem requantização (roundtrip exato)."""
    _, transformacao = cena
    dados = np.arange(2000, dtype=np.uint8).reshape(50, 40)
    saida = grava_geotiff(dados, transformacao, "EPSG:31983", tmp_path / "u8.tif")

    info = carrega_ortofoto(saida, gsd_m_px=0.02)
    esperado = dados.astype(float) / 255.0
    assert np.max(np.abs(info["imagem"] - esperado)) <= 1e-12


def test_geotiff_sem_gdal_erro_orientado(tmp_path, cena, monkeypatch):
    """Guard HAS_GDAL=False → RuntimeError PT orientando instalar GDAL."""
    imagem, transformacao = cena
    monkeypatch.setattr(georef, "HAS_GDAL", False)
    with pytest.raises(RuntimeError, match="GDAL"):
        grava_geotiff(imagem, transformacao, "EPSG:31983", tmp_path / "x.tif")


@pytest.mark.parametrize(
    "imagem,transformacao,crs",
    [
        (np.full((4, 4), np.nan), {"umin": 0.0, "vmin": 0.0, "resolucao_m_px": 0.1}, "EPSG:31983"),
        (np.ones((4, 4)), {"umin": 0.0, "vmin": 0.0, "resolucao_m_px": 0.0}, "EPSG:31983"),
        (np.ones((4, 4)), {"umin": 0.0, "vmin": 0.0}, "EPSG:31983"),
        (np.ones((4, 4)), {"umin": 0.0, "vmin": 0.0, "resolucao_m_px": 0.1}, "EPSG:999999999"),
        (np.ones((4, 4)), {"umin": 0.0, "vmin": 0.0, "resolucao_m_px": 0.1}, ""),
    ],
)
def test_geotiff_validacoes_entrada(tmp_path, imagem, transformacao, crs):
    """Entradas inválidas → ValueError PT (NaN, res <= 0, transform incompleta, CRS)."""
    if not HAS_GDAL:
        pytest.skip("GDAL não instalado")
    with pytest.raises(ValueError):
        grava_geotiff(imagem, transformacao, crs, tmp_path / "x.tif")


# ─── grava_geopackage ────────────────────────────────────────────────────────


@precisa_gdal
def test_geopackage_roundtrip_geometria_crs_campos(tmp_path):
    """GeoPackage da rota: relê via OGR (1 feição LineString, CRS, campos)."""
    from osgeo import ogr

    saida = grava_geopackage(_geojson_rota(6), "EPSG:31983", tmp_path / "rota.gpkg")
    fonte = ogr.Open(str(saida))
    assert fonte is not None
    camada = fonte.GetLayerByName("rota_fibra")
    assert camada is not None
    assert camada.GetFeatureCount() == 1
    assert camada.GetSpatialRef().GetAuthorityCode(None) == "31983"
    feature = camada.GetNextFeature()
    geometria = feature.GetGeometryRef()
    assert geometria.GetGeometryName() == "LINESTRING"
    assert geometria.GetPointCount() == 6
    assert feature.GetField("comprimento_m") == pytest.approx(3.25)
    assert feature.GetField("nome") == "rota-teste"
    fonte = None


@precisa_gdal
def test_geopackage_sobrescreve_arquivo_existente(tmp_path):
    """Gravar duas vezes no mesmo caminho recria o arquivo (sem erro OGR)."""
    saida = grava_geopackage(_geojson_rota(3), "EPSG:31983", tmp_path / "rota.gpkg")
    saida2 = grava_geopackage(_geojson_rota(4), "EPSG:31983", saida)
    assert saida2 == saida
    from osgeo import ogr

    fonte = ogr.Open(str(saida2))
    assert fonte.GetLayerByName("rota_fibra").GetFeatureCount() == 1
    fonte = None


def test_geopackage_sem_gdal_erro_orientado(tmp_path, monkeypatch):
    """Guard HAS_GDAL=False → RuntimeError PT orientando instalar GDAL."""
    monkeypatch.setattr(georef, "HAS_GDAL", False)
    with pytest.raises(RuntimeError, match="GDAL"):
        grava_geopackage(_geojson_rota(), "EPSG:31983", tmp_path / "r.gpkg")


@pytest.mark.parametrize(
    "geojson",
    [
        {"type": "FeatureCollection", "features": []},
        {
            "type": "FeatureCollection",
            "features": [
                {"type": "Feature", "geometry": {"type": "Point", "coordinates": [0.0, 0.0]}, "properties": {}}
            ],
        },
        {
            "type": "FeatureCollection",
            "features": [{"type": "Feature", "geometry": {"type": "LineString", "coordinates": []}, "properties": {}}],
        },
    ],
)
def test_geopackage_validacoes_entrada(tmp_path, geojson):
    """GeoJSON sem feição / geometria não-LineString / coordenadas vazias → ValueError."""
    if not HAS_GDAL:
        pytest.skip("GDAL não instalado")
    with pytest.raises(ValueError):
        grava_geopackage(geojson, "EPSG:31983", tmp_path / "r.gpkg")


@precisa_gdal
def test_geopackage_json_invalido_cai_em_valueerror(tmp_path):
    """Geometria que o OGR não parseia (valores não numéricos) → ValueError."""
    geojson = json.loads(json.dumps(_geojson_rota(3)))
    geojson["features"][0]["geometry"]["coordinates"] = [["a", "b"]]
    with pytest.raises(ValueError):
        grava_geopackage(geojson, "EPSG:31983", tmp_path / "r.gpkg")
