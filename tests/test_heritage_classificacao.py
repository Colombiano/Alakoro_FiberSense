"""
Alakoro FiberSense — Testes da classificação alvenaria-vs-madeira (Fase 3c).

Casos sintéticos calibrados: xadrez de junta (alvenaria regular, contraste
isotrópico), veios horizontais (madeira, alta anisotropia) e patch ambíguo
(textura fraca) → "indeterminado" (a GUI nunca deve promovê-lo sem revisão).

Semântica honesta: as regras são uma heurística com priors — não um modelo
treinado; os testes fixam o contrato de comportamento conservador.
"""

from __future__ import annotations

import numpy as np
import pytest

from alakoro.heritage.classificacao import (
    LIMIAR_CONFIANCA,
    classifica_fachada,
    glcm_caracteristicas,
    lbp_uniforme,
)


def _tijolo_sintetico(tam=256):
    """Tijolos com tom aleatório por bloco (padrão do exemplo do repo) —
    juntas quebram a uniformidade LBP; tom varia por tijolo."""
    rng = np.random.default_rng(42)
    base = np.clip(rng.normal(0.55, 0.06, (tam, tam)), 0.0, 1.0)
    altura, largura = tam // 10, tam // 5
    for lin in range(0, tam, altura):
        off = (largura // 2) if (lin // altura) % 2 else 0
        for col in range(off, tam, largura):
            tom = rng.uniform(0.35, 0.8)
            base[lin + 2 : lin + altura - 2, col + 2 : col + largura - 2] = tom  # noqa: E203
    return np.clip(base + rng.normal(0, 0.02, (tam, tam)), 0.0, 1.0)


def _madeira_sintetica(tam=256):
    """Veios horizontais suaves: alta correlação ao longo de x (anisotrópico)."""
    yy, xx = np.meshgrid(np.arange(tam), np.arange(tam), indexing="ij")
    return np.clip(0.5 + 0.4 * np.sin(yy / 6.0), 0.0, 1.0)


def _ambiguo(tam=256):
    """Textura fraca quase plana: nenhuma regra deve disparar com confiança."""
    rng = np.random.default_rng(11)
    return np.clip(np.full((tam, tam), 0.5) + rng.normal(0, 0.01, (tam, tam)), 0, 1)


class TestClassificacao:
    def test_tijolo_regular_classificado_alvenaria(self):
        r = classifica_fachada(_tijolo_sintetico())
        assert r["rotulo"] == "alvenaria"
        assert r["confianca"] >= LIMIAR_CONFIANCA
        assert r["scores"]["alvenaria"] > r["scores"]["madeira"]

    def test_madeira_com_veios_classificada_madeira(self):
        r = classifica_fachada(_madeira_sintetica())
        assert r["rotulo"] == "madeira"
        assert r["confianca"] >= LIMIAR_CONFIANCA
        assert r["scores"]["madeira"] > r["scores"]["alvenaria"]

    def test_patch_ambiguo_nao_promove(self):
        r = classifica_fachada(_ambiguo())
        assert r["rotulo"] == "indeterminado"
        assert r["confianca"] < LIMIAR_CONFIANCA

    def test_features_presentes(self):
        r = classifica_fachada(_tijolo_sintetico(128))
        for chave in (
            "contraste",
            "homogeneidade",
            "energia",
            "correlacao",
            "anisotropia_energia",
            "fracao_uniforme",
            "entropia",
        ):
            assert chave in r["features"]
            assert np.isfinite(r["features"][chave])

    def test_imagem_pequena_rejeitada(self):
        with pytest.raises(ValueError):
            classifica_fachada(np.ones((3, 3)) * 0.5)

    def test_nan_rejeitado(self):
        img = np.full((32, 32), 0.5)
        img[5, 5] = np.nan
        with pytest.raises(ValueError, match="não finitos"):
            classifica_fachada(img)


class TestFeatures:
    def test_glcm_isotropico_vs_anisotropico(self):
        iso = glcm_caracteristicas(_tijolo_sintetico(128))
        aniso = glcm_caracteristicas(_madeira_sintetica(128))
        # veios concentram energia GLCM em uma direção → anisotropia maior
        assert aniso["anisotropia_energia"] > iso["anisotropia_energia"]

    def test_lbp_histograma_somatorio_normalizado(self):
        lbp = lbp_uniforme(_tijolo_sintetico(128))
        assert 0.0 <= lbp["fracao_uniforme"] <= 1.0
        assert lbp["entropia"] >= 0.0
