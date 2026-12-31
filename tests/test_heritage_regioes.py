"""
Alakoro FiberSense — Testes das regiões prioritárias desenhadas (Fase 3a).

Cobrem a rasterização de polígonos (ray casting), os pesos discretos
(0,5/1,0/2,0 normalizados para [0, 1] como peso/2), a união com clip, a
persistência PNG (convenção ·2/255) e GeoTIFF float32 (pula sem GDAL) e a
integração com `combina_criticidade`.
"""

from __future__ import annotations

import numpy as np
import pytest

from alakoro.heritage.criticidade import PesosCriticidade, combina_criticidade
from alakoro.heritage.regioes import (
    HAS_GDAL,
    PESOS_REGIAO,
    carrega_mascara_geotiff,
    carrega_mascara_png,
    grava_mascara_geotiff,
    grava_mascara_png,
    mascara_com_peso,
    poligono_para_mascara,
    une_mascaras,
)

precisa_gdal = pytest.mark.skipif(not HAS_GDAL, reason="GDAL não instalado")


class TestRasterizacao:
    def test_triangulo_cobre_interior_e_nao_exterior(self):
        mascara = poligono_para_mascara([(10, 20), (30, 20), (20, 45)], 60, 60)
        assert mascara.shape == (60, 60)
        assert mascara.dtype == bool
        assert mascara.sum() > 0
        assert mascara[20, 25]  # centro do triângulo
        assert not mascara[5, 5]
        assert not mascara[59, 59]

    def test_quadrado_cobre_quarto_da_grade(self):
        mascara = poligono_para_mascara([(0, 0), (0, 30), (30, 30), (30, 0)], 60, 60)
        assert mascara.sum() == pytest.approx(30 * 30, rel=0.02)
        assert not mascara[0, 59] and not mascara[59, 0]

    def test_menos_de_tres_vertices_rejeitado(self):
        with pytest.raises(ValueError, match=">= 3"):
            poligono_para_mascara([(1, 1), (2, 2)], 10, 10)

    def test_shape_invalido_rejeitado(self):
        with pytest.raises(ValueError):
            poligono_para_mascara([(1, 1), (2, 2), (3, 3)], 0, 10)


class TestPesosEUniao:
    def test_pesos_discretos_normalizados_para_meio(self):
        mascara = np.zeros((6, 6), dtype=bool)
        mascara[2:4, 2:4] = True
        for peso, esperado in zip(PESOS_REGIAO, (0.25, 0.5, 1.0)):
            ponderada = mascara_com_peso(mascara, peso)
            assert ponderada.max() == pytest.approx(esperado)
            assert (ponderada[~mascara] == 0.0).all()

    def test_peso_fora_do_catalogo_rejeitado(self):
        mascara = np.zeros((4, 4), dtype=bool)
        with pytest.raises(ValueError, match="peso"):
            mascara_com_peso(mascara, 1.7)

    def test_uniao_clip_sobreposicao(self):
        a = np.zeros((6, 6))
        a[1:4, 1:4] = 1.0
        b = np.zeros((6, 6))
        b[3:5, 3:5] = 0.5
        uniao = une_mascaras([a, b])
        assert uniao.max() <= 1.0
        assert uniao[1, 1] == pytest.approx(1.0)
        assert uniao[3, 3] == pytest.approx(1.0)  # 1.0 + 0.5 clipado
        assert uniao[4, 4] == pytest.approx(0.5)

    def test_uniao_shapes_diferentes_rejeitado(self):
        with pytest.raises(ValueError, match="mesmo shape"):
            une_mascaras([np.zeros((4, 4)), np.zeros((5, 5))])

    def test_uniao_vazia_rejeitada(self):
        with pytest.raises(ValueError):
            une_mascaras([])


class TestPersistenciaPng:
    def test_png_roundtrip_aproximado(self, tmp_path):
        mascara = np.zeros((30, 40))
        mascara[5:15, 5:20] = 1.0
        mascara[20:25, 25:35] = 0.25
        caminho = grava_mascara_png(mascara, tmp_path / "m.png")
        carregada = carrega_mascara_png(caminho, 30, 40)
        # quantização uint8 em escala normalizada: tolerância de 1 nível
        assert np.max(np.abs(carregada - mascara)) <= (1.0 / 255.0) + 1e-12

    def test_png_reamostra_shape_alvo(self, tmp_path):
        mascara = np.zeros((30, 40))
        mascara[5:15, 5:20] = 1.0
        caminho = grava_mascara_png(mascara, tmp_path / "m.png")
        carregada = carrega_mascara_png(caminho, 60, 80)
        assert carregada.shape == (60, 80)
        assert carregada.max() == pytest.approx(1.0, abs=0.02)


class TestPersistenciaGeoTIFF:
    @precisa_gdal
    def test_geotiff_roundtrip_float32_exato(self, tmp_path):
        mascara = np.zeros((25, 30), dtype=float)
        mascara[3:8, 4:9] = 0.5
        mascara[15:20, 20:28] = 1.0
        transformacao = {"umin": -0.3, "vmin": -0.1, "resolucao_m_px": 0.02}
        caminho = grava_mascara_geotiff(mascara, transformacao, "EPSG:31983", tmp_path / "m.tif")
        carregada, transf = carrega_mascara_geotiff(caminho)
        assert np.array_equal(carregada, mascara)  # float32: exato
        assert transf["resolucao_m_px"] == pytest.approx(0.02)
        assert transf["umin"] == pytest.approx(-0.3)
        assert transf["vmin"] == pytest.approx(-0.1)

    @precisa_gdal
    def test_geotiff_sem_gdal_erro_pt(self, tmp_path, monkeypatch):
        from alakoro.heritage import regioes

        monkeypatch.setattr(regioes, "HAS_GDAL", False)
        with pytest.raises(RuntimeError, match="GDAL"):
            grava_mascara_geotiff(
                np.zeros((4, 4)),
                {"umin": 0.0, "vmin": 0.0, "resolucao_m_px": 0.1},
                "EPSG:31983",
                tmp_path / "m.tif",
            )


class TestIntegracaoCriticidade:
    def test_mascara_ponderada_recombina_criticidade(self):
        rng = np.random.default_rng(3)
        densidade = rng.uniform(0.0, 0.3, (40, 50))
        orientacao = np.full((40, 50), np.pi / 4)
        base = combina_criticidade(
            densidade=densidade,
            orientacao_rad=orientacao,
            pesos=PesosCriticidade(peso_regiao=0.2),
        )
        mascara = np.zeros((40, 50))
        mascara[10:20, 10:30] = 0.5  # região de peso 1,0 (normalizado /2)
        com_regiao = combina_criticidade(
            densidade=densidade,
            orientacao_rad=orientacao,
            regioes_prioritarias=mascara,
            pesos=PesosCriticidade(peso_regiao=0.2),
        )
        assert not np.allclose(base, com_regiao)
        assert (com_regiao >= base).all()
        assert com_regiao[15, 15] > base[15, 15]
        assert com_regiao[0, 0] == pytest.approx(base[0, 0])
