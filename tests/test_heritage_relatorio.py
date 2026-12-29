"""
Alakoro FiberSense — Testes do relatório do projeto em SVG (Fase 4).

O SVG é XML puro gerado por `alakoro/heritage/relatorio.py` — testável sem
Qt: conteúdo (imagem embutida base64, polilinha da rota com coordenadas
corretas, legenda com parâmetros/métricas), escape XML e validações.
"""

from __future__ import annotations

import base64
import io

import numpy as np
import pytest
from PIL import Image

from alakoro.heritage.relatorio import gera_svg_relatorio, metricas_para_legenda


@pytest.fixture
def cena():
    rng = np.random.default_rng(2)
    imagem = rng.uniform(0.0, 1.0, (80, 120))
    rota = np.array([[0.0, 0.0], [0.6, 0.0], [0.6, 0.4]])  # [m]
    return imagem, rota


class TestSvg:
    def test_estrutura_e_conteudo(self, cena):
        imagem, rota = cena
        svg = gera_svg_relatorio(
            imagem, rota, gsd_m_px=0.01,
            parametros={"passo_m": "0.01"},
            metricas=metricas_para_legenda(comprimento_m=1.0),
        )
        assert svg.startswith("<svg xmlns=")
        assert svg.rstrip().endswith("</svg>")
        assert "<image" in svg and "data:image/png;base64," in svg
        assert "<polyline" in svg
        assert "passo_m: 0.01" in svg
        assert "Comprimento da fibra / Fiber length: 1.00 m" in svg

    def test_imagem_embutida_decodeia_para_o_raster(self, cena):
        imagem, rota = cena
        svg = gera_svg_relatorio(
            imagem, rota, 0.01, {}, metricas_para_legenda(comprimento_m=1.0)
        )
        payload = svg.split("base64,")[1].split("'")[0]
        decodificada = np.asarray(
            Image.open(io.BytesIO(base64.b64decode(payload)))
        )
        esperado = np.round(np.clip(imagem, 0, 1) * 255).astype(np.uint8)
        assert decodificada.shape == (80, 120, 3)
        assert np.max(np.abs(decodificada[..., 0].astype(int) - esperado)) <= 1

    def test_coordenadas_da_rota_convertem_metros_para_pixels(self, cena):
        imagem, rota = cena
        svg = gera_svg_relatorio(
            imagem, rota, 0.01, {}, metricas_para_legenda(comprimento_m=1.0)
        )
        pontos = svg.split("<polyline points='")[1].split("'")[0].split()
        # primeiro vértice (0, 0) m → px (0, H); último (0.6, 0.4) → (60, 80-40)
        x0, y0 = pontos[0].split(",")
        assert float(x0) == pytest.approx(0.0) and float(y0) == pytest.approx(80.0)
        x1, y1 = pontos[-1].split(",")
        assert float(x1) == pytest.approx(60.0) and float(y1) == pytest.approx(40.0)

    def test_escape_xml_na_legenda(self, cena):
        imagem, rota = cena
        svg = gera_svg_relatorio(
            imagem, None, 0.01,
            {"observação & <nota>": "\"aspas\""},
            metricas_para_legenda(comprimento_m=1.0),
        )
        assert "<nota>" not in svg
        assert "&lt;nota&gt;" in svg
        assert "&amp;" in svg
        assert "polyline" not in svg  # sem rota → sem polyline

    def test_grava_arquivo_quando_caminho_informado(self, cena, tmp_path):
        imagem, rota = cena
        saida = tmp_path / "relatorio.svg"
        svg = gera_svg_relatorio(
            imagem, rota, 0.01, {}, metricas_para_legenda(comprimento_m=1.0), saida
        )
        assert saida.is_file()
        assert saida.read_text(encoding="utf-8") == svg

    def test_sem_rota_omite_polyline(self, cena):
        imagem, _ = cena
        svg = gera_svg_relatorio(
            imagem, None, 0.01, {}, metricas_para_legenda(comprimento_m=2.5)
        )
        assert "polyline" not in svg
        assert "2.50 m" in svg

    def test_nan_na_imagem_vira_zero_sem_erro(self):
        imagem = np.full((30, 40), 0.5)
        imagem[5, 5] = np.nan
        svg = gera_svg_relatorio(
            imagem, None, 0.02, {}, metricas_para_legenda(comprimento_m=1.0)
        )
        assert svg.startswith("<svg")

    def test_validacoes(self, cena):
        imagem, rota = cena
        with pytest.raises(ValueError, match="raster 2D"):
            gera_svg_relatorio(
                np.zeros((0, 4)), rota, 0.01, {}, {}
            )
        with pytest.raises(ValueError, match="gsd"):
            gera_svg_relatorio(
                imagem, rota, 0.0, {}, metricas_para_legenda(comprimento_m=1.0)
            )
        with pytest.raises(ValueError, match="\(N>=2, 2\)"):
            gera_svg_relatorio(
                imagem, np.array([[0.0, 0.1]]), 0.01, {},
                metricas_para_legenda(comprimento_m=1.0),
            )


class TestMetricas:
    def test_formato_e_campos_opcionais(self):
        m = metricas_para_legenda(comprimento_m=12.345, n_pontos_osp=8)
        assert m["Comprimento da fibra / Fiber length"] == "12.35 m"
        assert m["Pontos ótimos OSP / Optimal OSP points"] == "8"
        assert "Criticidade" not in m  # None omite o campo

    def test_todos_os_campos(self):
        m = metricas_para_legenda(
            comprimento_m=1.0, n_pontos_osp=4, criticidade_max=0.73, n_regioes=2
        )
        assert m["Criticidade máxima / Max criticality"] == "0.73"
        assert m["Regiões prioritárias / Priority regions"] == "2"
