"""
Alakoro FiberSense — Testes da extensão 3D do heritage planning.

Cobrem o parser PLY (ascii roundtrip, binary_little_endian construído na mão,
recusas PT: big-endian/malformado/elemento face/nuvem esparsa), o ajuste de
plano PCA e a rasterização de profundidade em nuvem sintética (plano 10×6 m
com ondulação + "torno" cilíndrico), o pipeline ponta-a-ponta
`planeja_fibra_3d` (rota 3D colada na superfície, GeoJSON Z, métricas,
cenário Lua com `profundidade_posicoes`) e a integração GUI (abrir nuvem
projeta como "ortofoto", reerguer a rota 3D, vista GL opcional).

Roda headless: QT_QPA_PLATFORM=offscreen.
"""

from __future__ import annotations

import os
import struct
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

from alakoro.heritage.nuvem import (
    ajusta_plano,
    carrega_ply,
    cola_na_superficie,
    grava_ply,
    imagem_de_profundidade,
    projeta_para_plano,
    retro_projeta,
    voxeliza,
)
from alakoro.heritage.rota3d import (
    ConfigRota3D,
    geometria_3d_para_lua,
    planeja_fibra_3d,
    ponto_mais_proximo_do_raio,
    raio_a_partir_do_pixel,
    rota_para_geojson_3d,
)

try:
    from PySide6.QtWidgets import QMessageBox

    from alakoro.gui.heritage_planning import JanelaPlanejamentoHeritage

    _QT_DISPONIVEL = True
except ImportError:
    _QT_DISPONIVEL = False

try:  # extra heritage3d (PyOpenGL) — opcional
    import pyqtgraph.opengl  # noqa: F401

    _GL_IMPORTAVEL = True
except ImportError:
    _GL_IMPORTAVEL = False


# ─── Nuvem sintética: fachada 10×6 m, ondulação + torno cilíndrico ──────────

def _nuvem_fachada(
    largura_m: float = 10.0,
    altura_m: float = 6.0,
    passo_m: float = 0.04,
    seed: int = 7,
    com_cores: bool = False,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    eixo_u = np.arange(0.0, largura_m + passo_m / 2, passo_m)
    eixo_v = np.arange(0.0, altura_m + passo_m / 2, passo_m)
    U, V = np.meshgrid(eixo_u, eixo_v)
    ondulacao = 0.05 * np.sin(2.0 * np.pi * U / 3.0) + 0.03 * np.cos(2.0 * np.pi * V / 2.0)
    raio = np.hypot(U - 7.0, V - 3.0)
    torno = 0.40 * np.exp(-0.5 * (raio / 0.5) ** 2)  # protuberância cilíndrica
    z = ondulacao + torno + rng.normal(0.0, 0.002, U.shape)
    pontos = np.column_stack([U.ravel(), V.ravel(), z.ravel()])
    if com_cores:
        cinza = rng.integers(120, 200, size=(len(pontos), 3))
        return np.column_stack([pontos, cinza.astype(float)])
    return pontos


# ─── PLY: roundtrip, binário e recusas PT ────────────────────────────────────

class TestPly:
    def test_ascii_roundtrip_preserva_xyz_cores_normais(self, tmp_path):
        rng = np.random.default_rng(3)
        pontos = rng.uniform(-2.0, 5.0, size=(150, 3))
        cores = rng.integers(0, 256, size=(150, 3))
        normais = rng.normal(size=(150, 3))
        normais /= np.linalg.norm(normais, axis=1, keepdims=True)
        caminho = grava_ply(tmp_path / "nuvem.ply", pontos, cores=cores, normais=normais)

        lido = carrega_ply(caminho)
        assert lido["n_pontos"] == 150
        np.testing.assert_allclose(lido["pontos"], pontos, atol=1e-6)
        np.testing.assert_array_equal(lido["cores"], cores.astype(np.uint8))
        np.testing.assert_allclose(lido["normais"], normais, atol=1e-4)

    def test_ascii_minimo_sem_opcionais(self, tmp_path):
        pontos = np.tile(np.linspace(0.0, 1.0, 120)[:, None], (1, 3))
        caminho = grava_ply(tmp_path / "min.ply", pontos)
        lido = carrega_ply(caminho)
        assert lido["cores"] is None and lido["normais"] is None
        np.testing.assert_allclose(lido["pontos"], pontos, atol=1e-6)

    def test_binary_little_endian_carregado(self, tmp_path):
        rng = np.random.default_rng(11)
        pontos = rng.uniform(0.0, 4.0, size=(120, 3)).astype(np.float32)
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            "element vertex 120\n"
            "property float x\nproperty float y\nproperty float z\n"
            "end_header\n"
        ).encode("ascii")
        dados = b"".join(struct.pack("<fff", *p) for p in pontos)
        caminho = tmp_path / "nuvem_bin.ply"
        caminho.write_bytes(header + dados)

        lido = carrega_ply(caminho)
        np.testing.assert_allclose(lido["pontos"], pontos, atol=1e-6)

    def test_binary_big_endian_recusado_pt(self, tmp_path):
        caminho = tmp_path / "be.ply"
        caminho.write_bytes(
            b"ply\nformat binary_big_endian 1.0\nelement vertex 120\n"
            b"property float x\nproperty float y\nproperty float z\nend_header\n"
            + b"\x00" * 120 * 12
        )
        with pytest.raises(ValueError, match="binary_big_endian"):
            carrega_ply(caminho)

    def test_elemento_face_recusado_pt(self, tmp_path):
        caminho = tmp_path / "face.ply"
        caminho.write_text(
            "ply\nformat ascii 1.0\nelement vertex 120\n"
            "property float x\nproperty float y\nproperty float z\n"
            "element face 10\nproperty list uchar int vertex_indices\nend_header\n"
            + "\n".join("0 0 0" for _ in range(120)) + "\n",
            encoding="ascii",
        )
        with pytest.raises(ValueError, match="face|elemento"):
            carrega_ply(caminho)

    def test_arquivo_inexistente_e_malformado(self, tmp_path):
        with pytest.raises(ValueError, match="não encontrado"):
            carrega_ply(tmp_path / "ausente.ply")
        malformado = tmp_path / "mal.ply"
        malformado.write_text("isso não é um ply\n", encoding="utf-8")
        with pytest.raises(ValueError, match="PLY"):
            carrega_ply(malformado)

    def test_nuvem_esparsa_recusada(self, tmp_path):
        pontos = np.tile(np.linspace(0.0, 1.0, 50)[:, None], (1, 3))
        caminho = grava_ply(tmp_path / "sparsa.ply", pontos)
        with pytest.raises(ValueError, match="esparsa demais"):
            carrega_ply(caminho)

    def test_ascii_com_propriedades_extras_scalar_e_list(self, tmp_path):
        # Schema-driven: scalar extra (confidence) e list (view_indices) são
        # consumidas/puladas; só xyz/rgb/normal são extraídos — normais DEPOIS
        # da list no header, exercitando o cursor de leitura.
        rng = np.random.default_rng(13)
        n = 150
        pontos = rng.uniform(0.0, 2.0, size=(n, 3))
        cores = rng.integers(0, 256, size=(n, 3))
        normais = rng.normal(size=(n, 3))
        conf = rng.uniform(0.0, 1.0, size=n)
        views = [rng.integers(0, 5, size=k).tolist() for k in rng.integers(0, 4, size=n)]
        linhas = ["ply", "format ascii 1.0", f"element vertex {n}",
                  "property float x", "property float y", "property float z",
                  "property uchar red", "property uchar green", "property uchar blue",
                  "property float confidence",
                  "property list uchar int view_indices",
                  "property float nx", "property float ny", "property float nz",
                  "end_header"]
        for i in range(n):
            linhas.append(
                f"{pontos[i,0]} {pontos[i,1]} {pontos[i,2]} "
                f"{cores[i,0]} {cores[i,1]} {cores[i,2]} {conf[i]:.4f} "
                f"{len(views[i])} " + " ".join(str(int(v)) for v in views[i]) + " "
                f"{normais[i,0]:.5f} {normais[i,1]:.5f} {normais[i,2]:.5f}"
            )
        caminho = tmp_path / "extras_ascii.ply"
        caminho.write_text("\n".join(linhas) + "\n", encoding="ascii")

        lido = carrega_ply(caminho)
        assert lido["n_pontos"] == n
        np.testing.assert_allclose(lido["pontos"], pontos, atol=1e-6)
        np.testing.assert_array_equal(lido["cores"], cores.astype(np.uint8))
        np.testing.assert_allclose(lido["normais"], normais, atol=1e-4)

    def test_binario_com_propriedades_extras_scalar_e_list(self, tmp_path):
        # binary_little_endian com list no meio do registro (como o
        # scene_dense.ply do OpenMVS: view_indices/view_weights).
        rng = np.random.default_rng(17)
        n = 150
        pontos = rng.uniform(0.0, 3.0, size=(n, 3)).astype(np.float32)
        cores = rng.integers(0, 256, size=(n, 3)).astype(np.uint8)
        normais = rng.normal(size=(n, 3)).astype(np.float32)
        views = [rng.integers(0, 6, size=k).astype(np.uint32) for k in rng.integers(0, 4, size=n)]
        pesos = [rng.uniform(0.0, 1.0, size=k).astype(np.float32) for k in map(len, views)]

        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float32 x\nproperty float32 y\nproperty float32 z\n"
            "property uint8 red\nproperty uint8 green\nproperty uint8 blue\n"
            "property float32 nx\nproperty float32 ny\nproperty float32 nz\n"
            "property list uint8 uint32 view_indices\n"
            "property list uint8 float32 view_weights\n"
            "end_header\n"
        ).encode("ascii")
        corpo = b""
        for i in range(n):
            corpo += struct.pack("<fff", *pontos[i])
            corpo += struct.pack("<BBB", *cores[i])
            corpo += struct.pack("<fff", *normais[i])
            corpo += struct.pack("<B", len(views[i])) + struct.pack(
                "<" + "I" * len(views[i]), *views[i])
            corpo += struct.pack("<B", len(pesos[i])) + struct.pack(
                "<" + "f" * len(pesos[i]), *pesos[i])
        caminho = tmp_path / "extras_bin.ply"
        caminho.write_bytes(header + corpo)

        lido = carrega_ply(caminho)
        assert lido["n_pontos"] == n
        np.testing.assert_allclose(lido["pontos"], pontos, atol=1e-6)
        np.testing.assert_array_equal(lido["cores"], cores)
        np.testing.assert_allclose(lido["normais"], normais, atol=1e-6)

    def test_xyz_int_e_double_convertem(self, tmp_path):
        rng = np.random.default_rng(23)
        n = 120
        xi = rng.integers(-50, 50, size=n)
        yd = rng.uniform(-2.0, 2.0, size=n)
        zf = rng.uniform(0.0, 1.0, size=n).astype(np.float32)
        linhas = ["ply", "format ascii 1.0", f"element vertex {n}",
                  "property int x", "property double y", "property float z",
                  "end_header"]
        linhas += [f"{xi[i]} {yd[i]:.10f} {zf[i]}" for i in range(n)]
        caminho = tmp_path / "tipos_mistos.ply"
        caminho.write_text("\n".join(linhas) + "\n", encoding="ascii")

        lido = carrega_ply(caminho)
        np.testing.assert_allclose(lido["pontos"][:, 0], xi.astype(float), atol=1e-6)
        np.testing.assert_allclose(lido["pontos"][:, 1], yd, atol=1e-9)
        np.testing.assert_allclose(lido["pontos"][:, 2], zf, atol=1e-6)
        assert lido["cores"] is None and lido["normais"] is None

    def test_coordenada_list_recusada_pt(self, tmp_path):
        caminho = tmp_path / "xyz_list.ply"
        caminho.write_text(
            "ply\nformat ascii 1.0\nelement vertex 120\n"
            "property list uchar float x\nproperty float y\nproperty float z\n"
            "end_header\n",
            encoding="ascii",
        )
        with pytest.raises(ValueError, match="list"):
            carrega_ply(caminho)


# ─── Plano PCA, projeção e imagem de profundidade ────────────────────────────

class TestGeometria3D:
    def test_ajusta_plano_acha_normal_z_e_variancia(self):
        pontos = _nuvem_fachada()
        plano = ajusta_plano(pontos)
        assert plano["explica_variancia"]["fora_do_plano"] < 0.30
        cosseno = abs(float(plano["normal"] @ np.array([0.0, 0.0, 1.0])))
        assert cosseno > np.cos(np.radians(5.0)), "normal do plano longe de +z"

    def test_projeta_e_retro_projeta_sao_consistentes(self):
        pontos = _nuvem_fachada()
        plano = ajusta_plano(pontos)
        uv, profundidade = projeta_para_plano(pontos[:50], plano)
        assert uv.shape == (50, 2) and profundidade.shape == (50,)
        retro = retro_projeta(uv, plano, profundidade)
        np.testing.assert_allclose(retro, pontos[:50], atol=1e-9)

    def test_voxeliza_reduz_e_mantem_colunas(self):
        pontos = _nuvem_fachada(com_cores=True)
        reduzido = voxeliza(pontos, 0.08)
        assert len(reduzido) < len(pontos)
        assert reduzido.shape[1] == 6  # xyz + rgb preservados

    def test_imagem_de_profundidade_shape_valida_e_coerente(self):
        pontos = _nuvem_fachada()
        plano = ajusta_plano(pontos)
        uv, profundidade = projeta_para_plano(pontos, plano)
        imagem = imagem_de_profundidade(uv, profundidade, 0.05)

        assert imagem["profundidade"].shape == (120, 200)
        assert imagem["densidade"].shape == (120, 200)
        assert imagem["valida"].all(), "grade densa deve cobrir todas as células"
        assert 0.0 <= float(imagem["densidade"].min()) and float(imagem["densidade"].max()) <= 1.0
        # Profundidade coerente com a ondulação sintética (± resolução da célula).
        assert np.nanmax(imagem["profundidade"]) - np.nanmin(imagem["profundidade"]) > 0.2

    def test_imagem_com_rgb_media(self):
        pontos = _nuvem_fachada(com_cores=True)
        plano = ajusta_plano(pontos[:, :3])
        uv, profundidade = projeta_para_plano(pontos[:, :3], plano)
        imagem = imagem_de_profundidade(uv, profundidade, 0.05, rgb=pontos[:, 3:6])
        assert imagem["rgb"].shape == (120, 200, 3)
        assert 0.0 <= float(imagem["rgb"].min()) and float(imagem["rgb"].max()) <= 1.0

    def test_cola_na_superficie_pega_torno(self):
        pontos = _nuvem_fachada()
        plano = ajusta_plano(pontos)
        uv, _ = projeta_para_plano(pontos, plano)
        # Sistema centrado no centróide (~(5, 3) na fachada): o torno em
        # (u=7, v=3) da fachada fica em ~(2, 0) no plano.
        rota_uv = np.array([[2.0, 0.0], [3.0, 0.0]])
        colada = cola_na_superficie(rota_uv, pontos, uv)
        assert colada.shape == (2, 3)
        assert colada[0, 2] > 0.25, "rota deve colar no torno (z alto no topo)"


# ─── Pipeline ponta-a-ponta 3D ───────────────────────────────────────────────

@pytest.fixture(scope="module")
def nuvem_fachada_ply(tmp_path_factory):
    caminho = tmp_path_factory.mktemp("nuvem3d") / "fachada.ply"
    return grava_ply(caminho, _nuvem_fachada())


@pytest.fixture(scope="module")
def resultado_3d(nuvem_fachada_ply):
    progresso = []
    res = planeja_fibra_3d(
        nuvem_fachada_ply,
        origem_uv=(-4.5, 0.0),  # sistema centrado no centróide (~(5,3) na fachada)
        destino_uv=(4.5, 0.0),
        config=ConfigRota3D(resolucao_m_px=0.05, resolucao_voxel_m=0.04),
        progresso=lambda f, m: progresso.append((f, m)),
    )
    res["_progresso"] = progresso
    return res


class TestPipeline3D:
    def test_rota_cola_na_superficie_com_z_variando(self, resultado_3d):
        pontos = resultado_3d["pontos_3d"]
        assert pontos.ndim == 2 and pontos.shape[1] == 3
        assert pontos.shape[0] >= 2
        assert float(np.std(pontos[:, 2])) > 0.01, "z deve variar (colou na superfície)"
        assert float(pontos[:, 2].max()) > 0.25  # subiu o torno

    def test_comprimento_3d_e_metricas_coerentes(self, resultado_3d):
        metricas = resultado_3d["metricas"]
        plano = metricas["comprimento_plano_m"]
        real = metricas["comprimento_3d_m"]
        assert real >= plano - 1e-9, "superfície ondulada não encurta o caminho"
        assert real > plano + 0.1, "torno deve alongar a rota 3D"
        assert metricas["desnivel_max_m"] > 0.3
        esperado = int(np.ceil(real / 0.03))
        assert metricas["n_fixacoes"] == esperado

    def test_geojson_tem_coordenadas_xyz(self, resultado_3d):
        geo = resultado_3d["geojson"]
        assert geo["type"] == "FeatureCollection"
        coords = geo["features"][0]["geometry"]["coordinates"]
        assert len(coords) >= 2 and all(len(c) == 3 for c in coords)
        assert np.allclose(
            np.array(coords), resultado_3d["pontos_3d"], atol=1e-9
        )

    def test_progresso_crescente_0_a_1(self, resultado_3d):
        fracoes = [f for f, _ in resultado_3d["_progresso"]]
        assert fracoes[0] == 0.05 and fracoes[-1] == 1.0
        assert all(a <= b for a, b in zip(fracoes, fracoes[1:]))

    def test_geojson_3d_valida_entrada(self):
        with pytest.raises(ValueError):
            rota_para_geojson_3d(np.zeros((1, 3)))

    def test_nuvem_volumetrica_rejeitada_com_recorte(self):
        rng = np.random.default_rng(5)
        esfera = rng.normal(size=(4000, 3))  # variância ~igual nas 3 direções
        with pytest.raises(RuntimeError, match="recorte"):
            planeja_fibra_3d(
                esfera,
                origem_uv=(0.0, 0.0),
                config=ConfigRota3D(resolucao_m_px=0.05, resolucao_voxel_m=0.1),
            )

    def test_pontos_diretos_sem_arquivo(self):
        pontos = _nuvem_fachada(passo_m=0.05)
        res = planeja_fibra_3d(
            pontos,
            origem_uv=(-4.5, 0.0),
            destino_uv=(4.5, 0.0),
            config=ConfigRota3D(resolucao_m_px=0.05, resolucao_voxel_m=0.05),
        )
        assert res["pontos_3d"].shape[1] == 3
        assert res["metricas"]["comprimento_3d_m"] > 0.0

    def test_cenario_lua_tem_profundidade_posicoes(self, resultado_3d):
        pytest.importorskip("lupa")
        from alakoro.mse.cenarios import carrega_cenario_lua

        codigo = geometria_3d_para_lua(
            resultado_3d["pontos_3d"],
            config=resultado_3d["config"],
            mapa_criticidade=resultado_3d["criticidade"]["criticidade"],
        )
        assert "profundidade_posicoes" in codigo
        cenario = carrega_cenario_lua(lua=codigo)
        profundidades = cenario["geometria"]["profundidade_posicoes"]
        assert len(profundidades) == len(resultado_3d["pontos_3d"])
        assert all(abs(p - 0.03) < 1e-9 for p in profundidades)
        assert cenario["geometria"]["comprimento_fibra_m"] > 0.0


# ─── GUI: nuvem → ortofoto projetada → reerguer 3D ───────────────────────────

@pytest.mark.skipif(not _QT_DISPONIVEL, reason="PySide6/pyqtgraph não instalados")
class TestGUI3D:
    @pytest.fixture
    def janela(self, qtbot):
        janela = JanelaPlanejamentoHeritage()
        qtbot.addWidget(janela)
        janela.show()
        return janela

    @pytest.fixture
    def ply_pequeno(self, tmp_path):
        caminho = tmp_path / "fachada.ply"
        return grava_ply(caminho, _nuvem_fachada(passo_m=0.05))

    def test_abrir_nuvem_projeta_como_ortofoto(self, janela, ply_pequeno, qtbot):
        assert janela._abrir_nuvem(str(ply_pequeno), resolucao_m_px=0.05) is True
        assert janela._cinza is not None
        assert janela._gsd == pytest.approx(0.05)
        assert janela._nuvem is not None and janela._plano_nuvem is not None
        assert janela._acao_reerguer_3d is not None

    def test_reerguer_rota_para_3d(
        self, janela, ply_pequeno, qtbot, monkeypatch
    ):
        monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
        assert janela._abrir_nuvem(str(ply_pequeno), resolucao_m_px=0.05) is True
        # Criticidade = proxy geométrico da própria projeção (mesma semântica do 3D).
        janela._criticidade = janela._imagem_nuvem["densidade"]
        janela._origem = (30, 10)
        janela._destino = (30, 190)
        with qtbot.waitSignal(janela.planejamento_concluido, timeout=15000):
            janela._planejar(mostrar_progresso=False)

        assert janela._reerguer_para_3d() is True
        rota = janela._rota_3d
        assert rota is not None and rota.shape[1] == 3
        assert float(np.std(rota[:, 2])) > 0.005, "rota 3D deve ondular"
        assert "Rota 3D" in janela._rotulo_rota.text() or "3D" in janela.statusBar().currentMessage()

    def test_reerguer_sem_rota_2d_avisa(self, janela, ply_pequeno, qtbot, monkeypatch):
        avisos = []
        monkeypatch.setattr(
            QMessageBox, "warning", lambda *a, **k: avisos.append(str(a[2] if len(a) > 2 else a))
        )
        assert janela._abrir_nuvem(str(ply_pequeno), resolucao_m_px=0.05) is True
        assert janela._reerguer_para_3d() is False
        assert avisos and "rota 2D" in avisos[0]

    def test_nuvem_volumetrica_avisa_e_nao_abre(self, janela, tmp_path, monkeypatch):
        avisos = []
        monkeypatch.setattr(
            QMessageBox, "warning", lambda *a, **k: avisos.append(str(a[2] if len(a) > 2 else a))
        )
        rng = np.random.default_rng(5)
        caminho = tmp_path / "esfera.ply"
        grava_ply(caminho, rng.normal(size=(4000, 3)))
        assert janela._abrir_nuvem(str(caminho), resolucao_m_px=0.05) is False
        assert janela._cinza is None
        assert any("recorte" in a.lower() for a in avisos)

    def test_painel_3d_condicional_ao_extra(self, janela):
        # Com PyOpenGL instalado o dock pode existir; sem ele, a janela segue
        # funcional (degradação graciosa documentada). O invariante é: abrir e
        # atualizar a vista 3D nunca levanta.
        janela._atualizar_vista_3d()
        assert janela.isVisible()


# ─── Picking 3D: pixel → raio → ponto da nuvem (matemática pura) ─────────────


def _perspectiva(fov_graus=60.0, aspecto=1.5, near=0.1, far=100.0) -> np.ndarray:
    """Projeção OpenGL padrão (row-major) para testes do unproject."""
    f = 1.0 / np.tan(np.radians(fov_graus) / 2.0)
    return np.array(
        [
            [f / aspecto, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, (far + near) / (near - far), 2.0 * far * near / (near - far)],
            [0.0, 0.0, -1.0, 0.0],
        ]
    )


class TestPickingRaio3D:
    def test_pixel_central_aponta_para_frente(self):
        # Câmera na origem olhando -z (visualização identidade): o pixel
        # central da viewport deve gerar um raio paralelo ao eixo -z, com a
        # origem no plano near (near=0.1 m à frente da câmera).
        origem, direcao = raio_a_partir_do_pixel(
            400, 300, 800, 600, _perspectiva(), np.eye(4)
        )
        assert np.allclose(origem, [0.0, 0.0, -0.1], atol=1e-9)
        assert np.allclose(direcao, [0.0, 0.0, -1.0], atol=1e-9)
        assert np.isclose(np.linalg.norm(direcao), 1.0)

    def test_pixel_no_canto_tem_direcao_inclinada(self):
        _, direcao = raio_a_partir_do_pixel(
            0, 0, 800, 600, _perspectiva(), np.eye(4)
        )
        assert direcao[0] < -0.3, "canto esquerdo deve inclinar para -x"
        assert direcao[1] > 0.3, "canto superior deve inclinar para +y"
        assert direcao[2] < 0.0, "raio sempre aponta para a cena (-z)"

    def test_visualizacao_transladada_move_origem(self):
        # Câmera deslocada para (0, 0, 5) olhando a origem: a origem do raio
        # deve sair do eixo da câmera, não do mundo.
        visualizacao = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, -5.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        origem, direcao = raio_a_partir_do_pixel(
            400, 300, 800, 600, _perspectiva(), visualizacao
        )
        assert np.allclose(origem, [0.0, 0.0, 4.9], atol=1e-6)  # 5 - near(0.1)
        assert np.allclose(direcao, [0.0, 0.0, -1.0], atol=1e-6)

    def test_eixo_y_da_viewport_e_invertido(self):
        # y_px cresce para baixo (convenção Qt): pixels acima e abaixo do
        # centro devem espelhar o sinal de y da direção.
        _, cima = raio_a_partir_do_pixel(400, 100, 800, 600, _perspectiva(), np.eye(4))
        _, baixo = raio_a_partir_do_pixel(400, 500, 800, 600, _perspectiva(), np.eye(4))
        assert cima[1] > 0.0 > baixo[1]
        assert np.isclose(cima[1], -baixo[1], rtol=1e-9)

    def test_validacoes_de_entrada(self):
        with pytest.raises(ValueError, match="positivas"):
            raio_a_partir_do_pixel(0, 0, 0, 600, _perspectiva(), np.eye(4))
        with pytest.raises(ValueError, match="4x4"):
            raio_a_partir_do_pixel(0, 0, 800, 600, np.eye(3), np.eye(4))
        with pytest.raises(ValueError, match="não finitos"):
            ruim = np.eye(4)
            ruim[0, 0] = np.nan
            raio_a_partir_do_pixel(0, 0, 800, 600, ruim, np.eye(4))

    def test_ponto_exatamente_no_raio_e_escolhido(self):
        rng = np.random.default_rng(7)
        nuvem = rng.normal(size=(500, 3)) + np.array([0.0, 0.0, -5.0])
        alvo = nuvem[123]
        # Raio da câmera (origem) diretamente ao alvo.
        direcao = alvo / np.linalg.norm(alvo)
        assert ponto_mais_proximo_do_raio(nuvem, np.zeros(3), direcao) == 123

    def test_ponto_atras_da_camera_e_penalizado(self):
        rng = np.random.default_rng(8)
        nuvem = rng.normal(size=(500, 3)) + np.array([0.0, 0.0, -5.0])
        nuvem[:, 2] = -5.0  # todos alinhados à frente
        atras = nuvem[0].copy()
        atras[2] = 5.0  # espelhado, atrás da câmera
        nuvem[0] = atras
        direcao = np.array([0.0, 0.0, -1.0])
        escolhido = ponto_mais_proximo_do_raio(nuvem, np.zeros(3), direcao)
        assert escolhido != 0

    def test_picking_valida_entrada(self):
        with pytest.raises(ValueError, match="N>0, 3"):
            ponto_mais_proximo_do_raio(np.zeros((0, 3)), np.zeros(3), np.zeros(3))
        with pytest.raises(ValueError, match="não finitos"):
            ponto_mais_proximo_do_raio(
                np.full((4, 3), np.nan), np.zeros(3), np.array([0.0, 0.0, -1.0])
            )


# ─── GUI: picking 3D alimenta o ciclo origem→destino ─────────────────────────

@pytest.mark.skipif(not _QT_DISPONIVEL, reason="PySide6/pyqtgraph não instalados")
class TestGUI3DPicking:
    @pytest.fixture
    def janela(self, qtbot):
        janela = JanelaPlanejamentoHeritage()
        qtbot.addWidget(janela)
        janela.show()
        return janela

    @pytest.fixture
    def janela_com_nuvem(self, janela, tmp_path):
        caminho = tmp_path / "fachada.ply"
        grava_ply(caminho, _nuvem_fachada(passo_m=0.05))
        assert janela._abrir_nuvem(str(caminho), resolucao_m_px=0.05) is True
        # Criticidade = proxy geométrico (mesma semântica dos testes 3D).
        janela._criticidade = janela._imagem_nuvem["densidade"]
        return janela

    def _celula_esperada(self, janela, indice):
        uv = janela._uv_nuvem[indice]
        transf = janela._imagem_nuvem["transformacao"]
        res = float(transf["resolucao_m_px"])
        forma = np.asarray(janela._imagem_nuvem["profundidade"]).shape
        linha = int(np.clip((uv[1] - float(transf["vmin"])) / res, 0, forma[0] - 1))
        coluna = int(np.clip((uv[0] - float(transf["umin"])) / res, 0, forma[1] - 1))
        return linha, coluna

    def test_pick_3d_define_origem_e_destino(
        self, janela_com_nuvem, qtbot
    ):
        janela = janela_com_nuvem
        alvo_o, alvo_d = 200, 4000
        janela._ao_ponto_3d_escolhido((0, janela._nuvem[alvo_o]))
        assert janela._origem == self._celula_esperada(janela, alvo_o)
        assert janela._origem_3d is not None
        assert janela._destino is None and janela._destino_3d is None

        with qtbot.waitSignal(janela.planejamento_concluido, timeout=15000):
            janela._ao_ponto_3d_escolhido((0, janela._nuvem[alvo_d]))
        assert janela._destino == self._celula_esperada(janela, alvo_d)
        assert janela._destino_3d is not None
        assert janela._plano is not None, "segundo pick deve replanejar"

    def test_pick_3d_sem_deteccao_ignorado(self, janela, tmp_path):
        caminho = tmp_path / "fachada.ply"
        grava_ply(caminho, _nuvem_fachada(passo_m=0.05))
        assert janela._abrir_nuvem(str(caminho), resolucao_m_px=0.05) is True
        janela._ao_ponto_3d_escolhido((0, janela._nuvem[0]))
        assert janela._origem is None
        assert "Detecte as fissuras" in janela.statusBar().currentMessage()

    def test_limpar_rota_reseta_marcadores_3d(self, janela_com_nuvem):
        janela = janela_com_nuvem
        janela._ao_ponto_3d_escolhido((0, janela._nuvem[100]))
        assert janela._origem_3d is not None
        janela._limpar_rota()
        assert janela._origem_3d is None
        assert janela._destino_3d is None
        assert janela._origem is None

    def test_abrir_nuvem_reenquadra_camera(self, janela_com_nuvem, tmp_path, monkeypatch):
        janela = janela_com_nuvem
        if janela._view_3d is None:
            pytest.skip("GL indisponível nesta plataforma de teste")
        chamadas = []
        original = janela._view_3d.setCameraPosition
        monkeypatch.setattr(
            janela._view_3d,
            "setCameraPosition",
            lambda *a, **k: (chamadas.append(k), original(*a, **k)),
        )
        caminho = tmp_path / "outra.ply"
        grava_ply(caminho, _nuvem_fachada(passo_m=0.05))
        assert janela._abrir_nuvem(str(caminho), resolucao_m_px=0.05) is True
        assert len(chamadas) == 1, "nova nuvem deve reenquadrar a câmera"
