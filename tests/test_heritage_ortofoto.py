"""
Alakoro FiberSense — Testes da ortofoto própria a partir da malha texturizada
do OpenMVS (`alakoro/heritage/ortofoto.py` + `gera_ortofoto_da_malha` em
`fotogrametria.py`).

Cobrem o parser PLY de malha (ascii roundtrip, binary_little_endian construído
na mão, recusas PT: big-endian/sem xyz/sem faces/sem texcoord/face não
triangular), a rasterização ortográfica (cores por face, z-buffer escolhendo
UMA superfície consistentemente, contrato de transformacao igual ao de
`imagem_de_profundidade`) e a integração com `fotogrametria` (happy path em
diretório temporário, erro orientado sem a malha, flags novas dos comandos
COLMAP/OpenMVS).

Validação real (fora da suíte, 2026-12-28): malha `scene_dense_mesh_texture.ply`
de 20.466 vértices/40.895 faces (8 fotos → COLMAP+OpenMVS) projetada em ~5 s;
descobertas documentadas no doc mestre: `--archive-type 2` + `-p` obrigatórios
para o save do projeto, seam leveling (global E local) colapsa em cenas
planares (~99% de textura preta) e `--orthographic-image-resolution` do
TextureMesh é top-down (terreno) e segfaulta em fachadas.
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from alakoro.heritage.ortofoto import (
    carrega_malha_texturizada,
    gera_ortofoto_da_malha,
)


# ─── Helpers: malhas PLY sintéticas ──────────────────────────────────────────


def _quad_ascii(
    caminho: Path,
    atlas: str = "atlas.png",
    profundidades: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
) -> Path:
    """Quad 2×1 m (2 triângulos) no plano z=0 com UVs cobrindo o atlas."""
    z0, z1, z2, z3 = profundidades
    linhas = [
        "ply",
        "format ascii 1.0",
        f"comment TextureFile {atlas}",
        "element vertex 4",
        "property float x",
        "property float y",
        "property float z",
        "element face 2",
        "property list uchar int vertex_indices",
        "property list uchar float texcoord",
        "end_header",
        f"0 0 {z0}",
        f"2 0 {z1}",
        f"2 1 {z2}",
        f"0 1 {z3}",
        "3 0 1 2  6  0.0 0.0  1.0 0.0  1.0 1.0",
        "3 0 2 3  6  0.0 0.0  1.0 1.0  0.0 1.0",
    ]
    caminho.write_text("\n".join(linhas) + "\n", encoding="ascii")
    return caminho


def _atlas_duas_cores(caminho: Path) -> Path:
    """Atlas 2×1: coluna esquerda vermelha, direita azul."""
    img = np.zeros((1, 2, 3), dtype=np.uint8)
    img[0, 0] = (255, 0, 0)
    img[0, 1] = (0, 0, 255)
    Image.fromarray(img).save(caminho)
    return caminho


# ─── Parser PLY da malha ──────────────────────────────────────────────────────


class TestParserMalha:
    def test_ascii_roundtrip_vertices_faces_uv(self, tmp_path):
        ply = _quad_ascii(tmp_path / "m.ply")
        m = carrega_malha_texturizada(ply)
        assert m["vertices"].shape == (4, 3)
        assert m["faces"].shape == (2, 3)
        assert m["texcoords"].shape == (2, 3, 2)
        assert np.allclose(m["vertices"][1], [2.0, 0.0, 0.0])
        assert np.allclose(m["texcoords"][0, 2], [1.0, 1.0])
        assert m["textura"] == tmp_path / "atlas.png"
        assert m["caminho"] == ply

    def test_binary_little_endian_carregado(self, tmp_path):
        # 1 triângulo + atlas, header ascii e corpo binário construído na mão.
        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4")
        idx = np.array([3, 0, 1, 2], dtype=np.uint8)  # count=3 como uchar
        corpo = verts.tobytes()
        corpo += struct.pack("<B3I", 3, 0, 1, 2)
        corpo += struct.pack("<B6f", 6, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0)
        header = (
            "ply\nformat binary_little_endian 1.0\ncomment TextureFile a.png\n"
            "element vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
            "element face 1\nproperty list uchar uint vertex_indices\n"
            "property list uchar float texcoord\nend_header\n"
        ).encode("ascii")
        ply = tmp_path / "m.ply"
        ply.write_bytes(header + corpo)
        m = carrega_malha_texturizada(ply)
        assert m["faces"][0].tolist() == [0, 1, 2]
        assert np.allclose(m["texcoords"][0, 1], [1.0, 0.0], atol=1e-6)
        assert np.allclose(m["vertices"][2], [0.0, 1.0, 0.0], atol=1e-6)

    def test_big_endian_recusado_pt(self, tmp_path):
        ply = tmp_path / "m.ply"
        ply.write_text(
            "ply\nformat binary_big_endian 1.0\nelement vertex 1\n"
            "property float x\nend_header\n",
            encoding="ascii",
        )
        with pytest.raises(ValueError, match="big-endian"):
            carrega_malha_texturizada(ply)

    def test_sem_texcoord_recusado_pt(self, tmp_path):
        ply = tmp_path / "m.ply"
        ply.write_text(
            "ply\nformat ascii 1.0\nelement vertex 3\n"
            "property float x\nproperty float y\nproperty float z\n"
            "element face 1\nproperty list uchar int vertex_indices\nend_header\n"
            "0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n",
            encoding="ascii",
        )
        with pytest.raises(ValueError, match="texcoord"):
            carrega_malha_texturizada(ply)

    def test_sem_faces_recusado_pt(self, tmp_path):
        ply = tmp_path / "m.ply"
        ply.write_text(
            "ply\nformat ascii 1.0\nelement vertex 3\n"
            "property float x\nproperty float y\nproperty float z\nend_header\n"
            "0 0 0\n1 0 0\n0 1 0\n",
            encoding="ascii",
        )
        with pytest.raises(ValueError, match="vertex.*face|nuvem não é malha"):
            carrega_malha_texturizada(ply)

    def test_face_nao_triangular_recusada(self, tmp_path):
        ply = tmp_path / "m.ply"
        ply.write_text(
            "ply\nformat ascii 1.0\nelement vertex 4\n"
            "property float x\nproperty float y\nproperty float z\n"
            "element face 1\nproperty list uchar int vertex_indices\n"
            "property list uchar float texcoord\nend_header\n"
            "0 0 0\n1 0 0\n1 1 0\n0 1 0\n"
            "4 0 1 2 3  0 0  1 0  1 1  0 1\n",
            encoding="ascii",
        )
        with pytest.raises(ValueError, match="triângulos"):
            carrega_malha_texturizada(ply)


# ─── Ortofoto: rasterização ortográfica ───────────────────────────────────────


class TestOrtofotoDaMalha:
    def test_cores_por_face_e_contrato(self, tmp_path):
        _quad_ascii(tmp_path / "m.ply")
        _atlas_duas_cores(tmp_path / "atlas.png")
        res = gera_ortofoto_da_malha(tmp_path / "m.ply", resolucao_m_px=0.5)
        assert res["imagem"].shape == (2, 4, 3)
        assert res["valida"].all(), "quad deve cobrir toda a grade"
        transf = res["transformacao"]
        assert transf["resolucao_m_px"] == pytest.approx(0.5)
        assert transf["n_colunas"] == 4 and transf["n_linhas"] == 2
        # Duas faces, cores distintas, ~metade da área cada (split na diagonal).
        cores = res["imagem"].reshape(-1, 3)
        vermelho = int(np.all(cores == (255, 0, 0), axis=1).sum())
        azul = int(np.all(cores == (0, 0, 255), axis=1).sum())
        assert vermelho + azul == len(cores)
        assert 0.3 <= vermelho / len(cores) <= 0.7

    def test_zbuffer_escolhe_superficie_mais_proxima(self, tmp_path):
        # Duas camadas paralelas cobrindo o mesmo domínio: a mais próxima do
        # observador (menor profundidade ao longo da normal) vence TUDO.
        from alakoro.heritage.nuvem import ajusta_plano, projeta_para_plano

        _quad_ascii(tmp_path / "frente.ply", profundidades=(0.0, 0.0, 0.0, 0.0))
        _quad_ascii(tmp_path / "tras.ply", profundidades=(0.8, 0.8, 0.8, 0.8))
        atlas = np.zeros((1, 1, 3), dtype=np.uint8)
        atlas[0, 0] = (0, 200, 0)
        Image.fromarray(atlas).save(tmp_path / "atlas.png")
        res_f = gera_ortofoto_da_malha(tmp_path / "frente.ply", resolucao_m_px=0.5)
        res_t = gera_ortofoto_da_malha(tmp_path / "tras.ply", resolucao_m_px=0.5)
        prof_f = np.nanmean(res_f["profundidade"])
        prof_t = np.nanmean(res_t["profundidade"])
        vencedora, cor_esperada = (
            (tmp_path / "frente.ply", (0, 200, 0)) if prof_f < prof_t
            else (tmp_path / "tras.ply", (0, 200, 0))
        )
        res = gera_ortofoto_da_malha(vencedora, resolucao_m_px=0.5)
        assert np.all(res["imagem"] == cor_esperada)

    def test_resolucao_invalida_recusada(self, tmp_path):
        _quad_ascii(tmp_path / "m.ply")
        _atlas_duas_cores(tmp_path / "atlas.png")
        with pytest.raises(ValueError, match="resolucao"):
            gera_ortofoto_da_malha(tmp_path / "m.ply", resolucao_m_px=0.0)
        with pytest.raises(ValueError, match="resolucao"):
            gera_ortofoto_da_malha(tmp_path / "m.ply", resolucao_m_px=np.nan)

    def test_atlas_ausente_recusado_pt(self, tmp_path):
        _quad_ascii(tmp_path / "m.ply")  # comment aponta atlas.png inexistente
        with pytest.raises(ValueError, match="atlas"):
            gera_ortofoto_da_malha(tmp_path / "m.ply", resolucao_m_px=0.5)

    def test_contrato_espelha_imagem_de_profundidade(self, tmp_path):
        # transformacao usa as mesmas chaves de nuvem.imagem_de_profundidade.
        _quad_ascii(tmp_path / "m.ply")
        _atlas_duas_cores(tmp_path / "atlas.png")
        res = gera_ortofoto_da_malha(tmp_path / "m.ply", resolucao_m_px=0.25)
        for chave in ("umin", "vmin", "resolucao_m_px", "n_linhas", "n_colunas"):
            assert chave in res["transformacao"]
        assert res["profundidade"].shape == res["valida"].shape
        assert np.all(np.isfinite(res["profundidade"][res["valida"]]))
        assert not np.any(res["valida"] & np.isnan(res["profundidade"]))


# ─── Integração com fotogrametria ─────────────────────────────────────────────


class TestIntegracaoFotogrametria:
    def test_gera_ortofoto_da_malha_happy_path(self, tmp_path):
        from alakoro.heritage.fotogrametria import (
            ConfigFotogrametria,
            gera_ortofoto_da_malha,
        )

        (tmp_path / "fotos").mkdir()
        (tmp_path / "mvs").mkdir()
        _quad_ascii(tmp_path / "mvs" / "scene_dense_mesh_texture.ply")
        _atlas_duas_cores(tmp_path / "mvs" / "atlas.png")
        cfg = ConfigFotogrametria(
            dir_fotos=tmp_path / "fotos", dir_saida=tmp_path / "saida"
        )
        # dir_saida distinto: a função deve usar <dir_saida>/mvs padrão do
        # pipeline — então colocamos a malha lá.
        (tmp_path / "saida" / "mvs").mkdir(parents=True)
        (tmp_path / "mvs" / "scene_dense_mesh_texture.ply").rename(
            tmp_path / "saida" / "mvs" / "scene_dense_mesh_texture.ply"
        )
        (tmp_path / "mvs" / "atlas.png").rename(
            tmp_path / "saida" / "mvs" / "atlas.png"
        )
        progresso = []
        res = gera_ortofoto_da_malha(
            cfg, resolucao_m_px=0.5, progresso=lambda f, m: progresso.append((f, m))
        )
        assert res["caminho_ortofoto"].is_file()
        assert res["metodo"] == "colmap-malha"
        assert res["gsd_m_px"] == pytest.approx(0.5)
        assert res["crs"] is None
        assert progresso[0][0] == 0.2 and progresso[-1][0] == 1.0
        img = np.asarray(Image.open(res["caminho_ortofoto"]))
        assert img.shape == (2, 4, 3)

    def test_gera_ortofoto_da_malha_sem_malha_erro_orientado(self, tmp_path):
        from alakoro.heritage.fotogrametria import (
            ConfigFotogrametria,
            gera_ortofoto_da_malha,
        )

        cfg = ConfigFotogrametria(
            dir_fotos=tmp_path / "fotos", dir_saida=tmp_path / "saida"
        )
        with pytest.raises(RuntimeError, match="texturizar=True"):
            gera_ortofoto_da_malha(cfg)

    def test_comandos_colmap_forcam_save_do_projeto(self, tmp_path):
        from alakoro.heritage.fotogrametria import (
            ConfigFotogrametria,
            comandos_colmap,
        )

        (tmp_path / "fotos").mkdir()
        cfg = ConfigFotogrametria(
            dir_fotos=tmp_path / "fotos", dir_saida=tmp_path / "saida"
        )
        cmds = comandos_colmap(cfg)
        rec = next(c for c in cmds if c[0] == "ReconstructMesh")
        assert "--archive-type" in rec and rec[rec.index("--archive-type") + 1] == "2"
        assert "-p" in rec and rec[rec.index("-p") + 1].endswith("scene_dense.ply")

    def test_comandos_colmap_mapper_modelo_unico(self, tmp_path):
        """O mapper roda com multiple_models=0: sparse/0 é sempre o modelo
        bem-sucedido (com múltiplos modelos o undistort podia consumir um
        modelo degenerado e o InterfaceCOLMAP caía com bad_alloc — quirk
        validado em execução real em 2026-12-29)."""
        from alakoro.heritage.fotogrametria import (
            ConfigFotogrametria,
            comandos_colmap,
        )

        (tmp_path / "fotos").mkdir()
        cfg = ConfigFotogrametria(
            dir_fotos=tmp_path / "fotos", dir_saida=tmp_path / "saida"
        )
        mapper = next(c for c in comandos_colmap(cfg) if c[1] == "mapper")
        assert "--Mapper.multiple_models" in mapper
        assert mapper[mapper.index("--Mapper.multiple_models") + 1] == "0"
        undistort = next(c for c in comandos_colmap(cfg) if c[1] == "image_undistorter")
        # todas as etapas COLMAP usam o mesmo binário escolhido
        cmds = comandos_colmap(cfg)
        binarios = {c[0] for c in cmds if c[1] in (
            "feature_extractor", "exhaustive_matcher", "mapper", "image_undistorter"
        )}
        assert len(binarios) == 1
        assert str(tmp_path / "saida" / "colmap" / "sparse" / "0") in undistort

    def test_comandos_colmap_texturizar_desliga_seam_leveling(self, tmp_path):
        from alakoro.heritage.fotogrametria import (
            ConfigFotogrametria,
            comandos_colmap,
        )

        (tmp_path / "fotos").mkdir()
        cfg = ConfigFotogrametria(
            dir_fotos=tmp_path / "fotos", dir_saida=tmp_path / "saida", texturizar=True
        )
        tex = next(c for c in comandos_colmap(cfg) if c[0] == "TextureMesh")
        assert tex[tex.index("--global-seam-leveling") + 1] == "0"
        assert tex[tex.index("--local-seam-leveling") + 1] == "0"
