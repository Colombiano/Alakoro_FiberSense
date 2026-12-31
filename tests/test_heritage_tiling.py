"""
Alakoro FiberSense — Testes da pirâmide de tiles gigapixel (Fase 4).

Cobrem a contagem de níveis, a construção com cache em disco (PNG + meta.json),
o roundtrip de tile (nível 0 = crop exato da imagem), a seleção de tiles
visíveis por retângulo/escala e as validações de entrada. Inclui um caso
grande sintético (64 MPix) medindo tempo e complexidade (~4/3 de n em tiles).
"""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from alakoro.heritage.tiling import (
    LIMITE_DIRETO,
    TAMANHO_TILE,
    carrega_tile,
    constroi_piramide,
    niveis_para,
    tiles_visiveis,
)


class TestNiveis:
    def test_niveis_shape_pequeno_sem_reducao(self):
        assert niveis_para((256, 256)) == 0
        assert niveis_para((100, 200)) == 0

    def test_niveis_dobram_ate_limite_do_tile(self):
        assert niveis_para((512, 512)) == 1
        assert niveis_para((1024, 1024)) == 2
        assert niveis_para((4096, 4096)) == 4


class TestConstrucao:
    def test_piramide_1024_meta_e_arquivos(self, tmp_path):
        rng = np.random.default_rng(5)
        imagem = rng.integers(0, 256, (1024, 1024), dtype=np.uint8)
        meta = constroi_piramide(imagem, tmp_path, nome="t")

        assert meta["niveis"] == 2
        assert meta["tiles_por_nivel"] == [(4, 4), (2, 2), (1, 1)]
        assert meta["tiles_total"] == 16 + 4 + 1
        raiz = tmp_path / "t"
        assert (raiz / "meta.json").is_file()
        disco = json.loads((raiz / "meta.json").read_text())
        assert disco["shape_original"] == [1024, 1024]
        for nivel, (nl, nc) in enumerate(meta["tiles_por_nivel"]):
            for lin in range(nl):
                for c in range(nc):
                    assert (raiz / f"nivel_{nivel}" / f"tile_{lin}_{c}.png").is_file()

    def test_tile_nivel0_e_crop_exato(self, tmp_path):
        imagem = np.arange(512 * 512, dtype=np.uint8).reshape(512, 512)
        meta = constroi_piramide(imagem, tmp_path, nome="t")
        tile = carrega_tile(tmp_path / "t", 0, 1, 1)
        assert np.array_equal(tile, imagem[256:512, 256:512])
        assert meta["tiles_por_nivel"][0] == (2, 2)

    def test_nivel_grosseiro_e_reducao_pela_metade(self, tmp_path):
        imagem = np.full((1024, 1024), 200, dtype=np.uint8)
        imagem[:512, :512] = 30
        constroi_piramide(imagem, tmp_path, nome="t")
        topo = carrega_tile(tmp_path / "t", 2, 0, 0)
        assert topo.shape == (256, 256)
        assert topo[0, 0] == 30 and topo[-1, -1] == 200

    def test_entrada_nao_uint8_rejeitada(self, tmp_path):
        with pytest.raises(ValueError, match="uint8"):
            constroi_piramide(np.zeros((64, 64)), tmp_path, nome="t")

    def test_entrada_vazia_rejeitada(self, tmp_path):
        with pytest.raises(ValueError):
            constroi_piramide(np.zeros((0, 10), dtype=np.uint8), tmp_path, nome="t")


class TestTilesVisiveis:
    @pytest.fixture
    def meta(self, tmp_path):
        imagem = np.zeros((1024, 1024), dtype=np.uint8)
        return constroi_piramide(imagem, tmp_path, nome="t")

    def test_retangulo_pequeno_no_canto_poucos_tiles(self, meta):
        pedidos = tiles_visiveis(meta, 0, 0, 300, 300, escala_px_por_unidade=1.0)
        assert all(n == 0 for n, _, _ in pedidos)
        assert len(pedidos) <= 4
        assert (0, 0, 0) in pedidos

    def test_zoom_out_usa_nivel_grosseiro(self, meta):
        pedidos = tiles_visiveis(meta, 0, 0, 1024, 1024, escala_px_por_unidade=0.1)
        niveis = {n for n, _, _ in pedidos}
        assert max(niveis) >= 1
        assert len(pedidos) <= 9

    def test_escala_invalida_nao_quebra(self, meta):
        pedidos = tiles_visiveis(meta, 0, 0, 100, 100, escala_px_por_unidade=0.0)
        assert pedidos  # degenera para escala mínima sem exceção


class TestCasoGrande:
    def test_piramide_64_mpix_tempo_e_complexidade(self, tmp_path):
        rng = np.random.default_rng(9)
        # 8192×8192 = 64 MPix uint8 (~64 MB em memória — viável na máquina)
        imagem = rng.integers(0, 256, (8192, 8192), dtype=np.uint8)
        t0 = time.time()
        meta = constroi_piramide(imagem, tmp_path, nome="grande")
        dt = time.time() - t0

        assert meta["niveis"] == 5
        tiles_primeiro = meta["tiles_por_nivel"][0]
        assert tiles_primeiro == (32, 32)
        # complexidade ~4/3 da base: soma geométrica sobre os níveis
        base = tiles_primeiro[0] * tiles_primeiro[1]
        assert meta["tiles_total"] == pytest.approx(base * (4 / 3), rel=0.05)
        assert dt < 120.0, f"pirâmide lenta demais: {dt:.1f}s"
        # roundtrip de um crop do nível 0
        tile = carrega_tile(tmp_path / "grande", 0, 5, 7)
        assert np.array_equal(tile, imagem[5 * 256 : 6 * 256, 7 * 256 : 8 * 256])  # noqa: E203
        print(f"\n64 MPix: {meta['tiles_total']} tiles em {dt:.1f}s " f"(~{meta['tiles_total'] / dt:.0f} tiles/s)")


class TestLimiteDireto:
    def test_limite_documentado(self):
        assert LIMITE_DIRETO == 4096
        assert TAMANHO_TILE == 256
