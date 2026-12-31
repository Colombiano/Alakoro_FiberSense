"""
Alakoro FiberSense — Testes do módulo heritage (fotogrametria ODM/COLMAP,
inferência ONNX/OpenCV, integração ortofoto→roteamento e widget Qt).

Os construtores de comando são testados sem as ferramentas externas
(docker/COLMAP/OpenMVS ausentes é cenário esperado); a inferência ONNX é
validada com um modelo convolucional mínimo exportado do PyTorch em tempo de
teste; a integração fecha a cadeia máscara de fissuras → mapas de
orientação/densidade → rota perpendicular do núcleo C++20.
"""

from __future__ import annotations

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from alakoro.heritage import fotogrametria  # noqa: E402
from alakoro.heritage.fotogrametria import (  # noqa: E402
    ConfigFotogrametria,
    comandos_colmap,
    comandos_odm,
    dependencias_disponiveis,
    gerar_ortofoto_odm,
    gerar_reconstrucao_colmap,
)
from alakoro.heritage.inferencia import (  # noqa: E402
    InferenciaFissurasONNX,
    exportar_unet_torch_para_onnx,
    mapa_orientacao_densidade,
    preprocessar_tiles,
)
from alakoro.heritage.planejamento import (  # noqa: E402
    ConfigPlanejamentoHeranca,
    planejar_instalacao,
    rota_para_geojson,
)


def _cfg(tmp_path, **kwargs) -> ConfigFotogrametria:
    fotos = tmp_path / "fotos"
    saida = tmp_path / "saida"
    fotos.mkdir()
    return ConfigFotogrametria(dir_fotos=fotos, dir_saida=saida, **kwargs)


class TestFotogrametria:
    def test_comandos_odm_monta_docker_com_volumes_e_gsd(self, tmp_path):
        cfg = _cfg(tmp_path, gsd_alvo_m_px=0.02, qualidade="high")
        (cmds,) = comandos_odm(cfg)
        assert cmds[0:2] == ["docker", "run"]
        assert f"{cfg.dir_fotos.resolve()}:/datasets/fotos:ro" in cmds
        assert f"{cfg.dir_saida.resolve()}:/datasets/saida" in cmds
        assert "opendronemap/odm" in cmds
        assert "--quality" in cmds and cmds[cmds.index("--quality") + 1] == "high"
        assert cmds[cmds.index("--orthophoto-resolution") + 1] == "2.0"  # 0,02 m/px → 2 cm/px

    def test_comandos_colmap_tem_etapas_sfm_e_openmvs(self, tmp_path):
        cfg = _cfg(tmp_path)
        cmds = comandos_colmap(cfg)
        assert len(cmds) == 7  # sem TextureMesh por padrão (texturizar=False)
        binario, _ = fotogrametria.escolhe_binario_colmap(cfg)
        assert cmds[0][:2] == [binario, "feature_extractor"]
        assert cmds[1][:2] == [binario, "exhaustive_matcher"]
        assert cmds[2][:2] == [binario, "mapper"]
        assert cmds[3][:2] == [binario, "image_undistorter"]
        assert cmds[4][0] == "InterfaceCOLMAP"  # COLMAP -> scene.mvs do OpenMVS
        assert cmds[5][0] == "DensifyPointCloud"
        assert cmds[6][0] == "ReconstructMesh"
        banco = str(cfg.dir_saida.resolve() / "colmap" / "database.db")
        assert banco in cmds[0]

    def test_comandos_colmap_texturizar_acrescenta_texture_mesh(self, tmp_path):
        cfg = _cfg(tmp_path, texturizar=True)
        cmds = comandos_colmap(cfg)
        assert len(cmds) == 8
        assert cmds[7][0] == "TextureMesh"
        assert str(cfg.dir_saida.resolve() / "mvs" / "scene_dense_mesh.mvs") in cmds[7]

    def test_qualidade_invalida_rejeitada(self, tmp_path):
        with pytest.raises(ValueError, match="qualidade"):
            _cfg(tmp_path, qualidade="ultra")

    def test_dependencias_retorna_dicionario_de_bools(self):
        deps = dependencias_disponiveis()
        assert set(deps) == {"docker", "colmap", "openmvs"}
        assert all(isinstance(v, bool) for v in deps.values())

    def test_gerar_ortofoto_sem_docker_erro_informativo(self, tmp_path):
        if dependencias_disponiveis()["docker"]:
            pytest.skip("docker disponível; cenário de ausência não se aplica")
        with pytest.raises(RuntimeError, match="OpenDroneMap|Docker"):
            gerar_ortofoto_odm(_cfg(tmp_path))

    def test_gerar_colmap_sem_binario_erro_informativo(self, tmp_path):
        if dependencias_disponiveis()["colmap"]:
            pytest.skip("colmap disponível; cenário de ausência não se aplica")
        with pytest.raises(RuntimeError, match="COLMAP"):
            gerar_reconstrucao_colmap(_cfg(tmp_path))


class TestInferenciaOnnx:
    def _modelo_onnx(self, tmp_path):
        torch = pytest.importorskip("torch")
        pytest.importorskip("onnx")  # exportador TorchScript do torch exige o pacote onnx
        pytest.importorskip("onnxruntime")

        class MiniUNet(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(1, 1, 3, padding=1)

            def forward(self, x):
                return self.conv(x)

        return exportar_unet_torch_para_onnx(
            MiniUNet().eval(), tmp_path / "mini_unet.onnx", tamanho_entrada=(1, 1, 64, 64)
        )

    def test_export_onnx_e_prever_mesmo_shape(self, tmp_path):
        caminho = self._modelo_onnx(tmp_path)
        assert caminho.exists()
        rede = InferenciaFissurasONNX(caminho, tamanho_tile=(64, 64), usa_clahe=False)
        imagem = np.random.default_rng(0).integers(0, 255, (100, 150), dtype=np.uint8)
        prob = rede.prever(imagem)
        assert prob.shape == (100, 150)
        assert np.all(np.isfinite(prob))
        assert np.all(prob >= 0.0) and np.all(prob <= 1.0)

    def test_preprocessar_tiles_padded_com_clahe(self):
        pytest.importorskip("cv2")
        imagem = np.random.default_rng(1).integers(0, 255, (100, 100), dtype=np.uint8)
        tiles, (h, w) = preprocessar_tiles(imagem, tamanho_tile=(64, 64), clahe=True)
        assert (h, w) == (100, 100)
        assert tiles.shape == (4, 64, 64, 1)  # 2x2 tiles após zeropad para 128x128
        assert tiles.dtype == np.float32
        assert np.all(tiles >= 0.0) and np.all(tiles <= 1.0)

    @staticmethod
    def _dist_angular(a, b):
        d = abs(a - b) % np.pi
        return min(d, np.pi - d)

    def test_orientacao_tangente_de_fissura_vertical_e_horizontal(self):
        yy, xx = np.mgrid[0:60, 0:60]
        vertical = np.exp(-0.5 * ((xx - 30) / 1.5) ** 2)
        vertical[:5, :] = 0.0
        vertical[55:, :] = 0.0
        orient_v, dens_v = mapa_orientacao_densidade(vertical)
        assert self._dist_angular(float(orient_v[30, 30]), np.pi / 2) < 0.15
        assert 0.7 < float(dens_v[30, 30]) <= 1.0
        assert float(dens_v[5, 5]) < 0.1  # longe da fissura

        horizontal = np.exp(-0.5 * ((yy - 30) / 1.5) ** 2)
        horizontal[:, :5] = 0.0
        horizontal[:, 55:] = 0.0
        orient_h, _ = mapa_orientacao_densidade(horizontal)
        assert self._dist_angular(float(orient_h[30, 30]), 0.0) < 0.15


class TestIntegracaoOrtofotoParaRota:
    def test_mascara_para_mapas_e_rota_ao_longo_da_fissura(self):
        yy, xx = np.mgrid[0:40, 0:60]
        mascara = np.exp(-0.5 * ((xx - 30) / 1.5) ** 2)  # fissura vertical na col 30
        mascara[:10, :] = 0.0
        mascara[30:, :] = 0.0
        orientacao, densidade = mapa_orientacao_densidade(mascara)

        res = planejar_instalacao(
            densidade,  # criticidade = densidade de fissuras
            origem=(20, 2),
            destino=(20, 57),
            config=ConfigPlanejamentoHeranca(
                passo_m=0.05,
                peso_criticidade=0.9,
                peso_perpendicularidade=0.5,
                comprimento_max_m=10.0,
            ),
            orientacao_fissuras=orientacao,
            densidade_fissuras=densidade,
        )
        celulas_fissura = {c for (_, c) in res["rota"] if densidade[20, c] > 0.5}
        assert len(celulas_fissura) >= 2, "rota não cruzou a fissura de alta criticidade"
        assert res["comprimento_m"] == pytest.approx(res["n_passos"] * 0.05, abs=0.05)

    def test_geojson_da_rota(self):
        pontos = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
        geo = rota_para_geojson(pontos, sistema_referencia="EPSG:31983")
        assert geo["type"] == "FeatureCollection"
        geometria = geo["features"][0]["geometry"]
        assert geometria["type"] == "LineString"
        assert geometria["coordinates"] == [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
        assert geo["crs"]["properties"]["name"] == "EPSG:31983"


class TestWidgetQtHeritage:
    def test_widget_mostra_rota_e_comprimento(self, qtbot):
        from alakoro.gui.heritage_planning import HeritagePlanningView

        crit = np.zeros((30, 30))
        crit[14:17, :] = 1.0
        visao = HeritagePlanningView()
        qtbot.addWidget(visao)
        visao.definir_criticidade(crit, passo_m=0.5)
        res = planejar_instalacao(
            crit,
            origem=(15, 0),
            destino=(15, 29),
            config=ConfigPlanejamentoHeranca(passo_m=0.5, peso_criticidade=0.9),
        )
        visao.definir_rota(res["rota"], origem=(15, 0), destino=(15, 29))
        assert visao.comprimento_rota_m == pytest.approx(res["comprimento_m"])
        assert "m" in visao._legenda.text()
        visao.limpar()
        assert visao.comprimento_rota_m == 0.0

    def test_widget_valida_entrada(self, qtbot):
        from alakoro.gui.heritage_planning import HeritagePlanningView

        visao = HeritagePlanningView()
        qtbot.addWidget(visao)
        with pytest.raises(ValueError):
            visao.definir_criticidade(np.zeros((0, 5)))
        with pytest.raises(ValueError):
            visao.definir_criticidade(np.ones((5, 5)), passo_m=0.0)
