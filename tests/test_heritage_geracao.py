"""
Alakoro FiberSense — Testes da geração EXECUTÁVEL de ortofotos (etapa
fotogrametria): validação de fotos, escolha de método, execução com
subprocess mockado (sucesso, falha com log, assimetria COLMAP) e integração
GUI (worker em thread, progresso por sinal, GSD pedido ao usuário quando não
derivável). Nenhuma ferramenta externa (docker/COLMAP/OpenMVS) é necessária —
todas ausentes no ambiente de teste, por mocks.

Roda headless: QT_QPA_PLATFORM=offscreen.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PIL import Image

from alakoro.heritage import fotogrametria
from alakoro.heritage.fotogrametria import (
    ConfigFotogrametria,
    escolhe_metodo,
    gera_ortofoto,
    valida_fotos,
)

try:
    from PySide6.QtWidgets import QInputDialog, QMessageBox

    from alakoro.gui.heritage_planning import JanelaPlanejamentoHeritage

    _QT_DISPONIVEL = True
except ImportError:
    _QT_DISPONIVEL = False


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture
def fotos_dir(tmp_path) -> Path:
    """Diretório com o mínimo fotogramétrico: 3 fotos de extensões mistas."""
    diretorio = tmp_path / "fotos"
    diretorio.mkdir()
    for nome in ("a.JPG", "b.png", "c.jpeg"):
        (diretorio / nome).write_bytes(b"")
    return diretorio


@pytest.fixture
def cfg(fotos_dir, tmp_path) -> ConfigFotogrametria:
    return ConfigFotogrametria(dir_fotos=fotos_dir, dir_saida=tmp_path / "saida")


# ─── valida_fotos ────────────────────────────────────────────────────────────

class TestValidaFotos:
    def test_diretorio_inexistente_rejeitado(self, tmp_path):
        with pytest.raises(ValueError, match="não encontrado"):
            valida_fotos(tmp_path / "nao_existe")

    def test_diretorio_vazio_rejeitado(self, tmp_path):
        vazio = tmp_path / "vazio"
        vazio.mkdir()
        with pytest.raises(ValueError, match="pelo menos 3"):
            valida_fotos(vazio)

    def test_duas_fotos_rejeitadas_sfM_instavel(self, tmp_path):
        diretorio = tmp_path / "duas"
        diretorio.mkdir()
        (diretorio / "a.jpg").write_bytes(b"")
        (diretorio / "b.jpg").write_bytes(b"")
        with pytest.raises(ValueError, match="SfM estável|geometria SfM"):
            valida_fotos(diretorio)

    def test_tres_fotos_aceitas_extensoes_mistas(self, fotos_dir):
        fotos = valida_fotos(fotos_dir)
        assert len(fotos) == 3
        assert [p.name for p in fotos] == ["a.JPG", "b.png", "c.jpeg"]

    def test_erro_menciona_gcp_quando_sistema_referencia(self, tmp_path):
        diretorio = tmp_path / "duas"
        diretorio.mkdir()
        (diretorio / "a.jpg").write_bytes(b"")
        (diretorio / "b.jpg").write_bytes(b"")
        with pytest.raises(ValueError, match="gcp_list.txt"):
            valida_fotos(diretorio, sistema_referencia="EPSG:31983")


# ─── escolhe_metodo ──────────────────────────────────────────────────────────

class TestEscolheMetodo:
    @pytest.mark.parametrize(
        "deps,esperado",
        [
            ({"docker": True, "colmap": True, "openmvs": True}, "odm"),
            ({"docker": True, "colmap": False, "openmvs": False}, "odm"),
            ({"docker": False, "colmap": True, "openmvs": True}, "colmap"),
            ({"docker": False, "colmap": True, "openmvs": False}, "colmap"),
        ],
    )
    def test_auto_escolhe_conforme_deps(self, monkeypatch, deps, esperado):
        monkeypatch.setattr(fotogrametria, "dependencias_disponiveis", lambda: deps)
        assert escolhe_metodo("auto") == esperado

    def test_preferencia_odm_sem_docker_erro_instalacao(self, monkeypatch):
        monkeypatch.setattr(
            fotogrametria, "dependencias_disponiveis",
            lambda: {"docker": False, "colmap": True, "openmvs": True},
        )
        with pytest.raises(RuntimeError, match="Docker|opendronemap"):
            escolhe_metodo("odm")

    def test_preferencia_colmap_sem_colmap_erro_instalacao(self, monkeypatch):
        monkeypatch.setattr(
            fotogrametria, "dependencias_disponiveis",
            lambda: {"docker": False, "colmap": False, "openmvs": True},
        )
        with pytest.raises(RuntimeError, match="COLMAP"):
            escolhe_metodo("colmap")

    def test_preferencia_colmap_sem_openmvs_erro_instalacao(self, monkeypatch):
        monkeypatch.setattr(
            fotogrametria, "dependencias_disponiveis",
            lambda: {"docker": False, "colmap": True, "openmvs": False},
        )
        with pytest.raises(RuntimeError, match="OpenMVS"):
            escolhe_metodo("colmap")

    def test_preferencia_invalida_rejeitada(self):
        with pytest.raises(ValueError, match="auto"):
            escolhe_metodo("pix4d")


# ─── gera_ortofoto (subprocess mockado) ──────────────────────────────────────

def _fake_run_odm(tmp_path, chamadas, gravar=True):
    """Simula o docker do ODM gravando a ortofoto esperada."""

    def _run(cmd, check, capture_output, text):
        chamadas.append(list(cmd))
        if gravar:
            saida = tmp_path / "saida" / "odm_orthophoto"
            saida.mkdir(parents=True, exist_ok=True)
            Image.new("L", (16, 12), 200).save(saida / "odm_orthophoto.tif")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    return _run


class TestGeraOrtofoto:
    def test_odm_sucesso_progresso_crescente_e_retorno(self, cfg, monkeypatch):
        monkeypatch.setattr(
            fotogrametria, "dependencias_disponiveis",
            lambda: {"docker": True, "colmap": False, "openmvs": False},
        )
        chamadas = []
        monkeypatch.setattr(
            fotogrametria.subprocess, "run", _fake_run_odm(cfg.dir_saida.parent, chamadas)
        )
        fracoes: list[float] = []
        mensagens: list[str] = []

        def progresso(fracao, mensagem):
            fracoes.append(fracao)
            mensagens.append(mensagem)

        resultado = gera_ortofoto(cfg, metodo="odm", progresso=progresso)

        assert resultado["metodo"] == "odm"
        assert resultado["n_fotos"] == 3
        assert resultado["caminho_ortofoto"].exists()
        assert resultado["gsd_m_px"] is None  # GDAL ausente ou arquivo não-GeoTIFF
        assert chamadas and chamadas[0][0] == "docker"
        # Progresso: não decrescente, inicia em 0 e encerra em 1.
        assert fracoes[0] == 0.0 and fracoes[-1] == 1.0
        assert all(a <= b + 1e-12 for a, b in zip(fracoes, fracoes[1:]))
        assert any("OpenDroneMap" in m for m in mensagens)

    def test_odm_sem_arquivo_de_saida_erro_orientado(self, cfg, monkeypatch):
        monkeypatch.setattr(
            fotogrametria, "dependencias_disponiveis",
            lambda: {"docker": True, "colmap": False, "openmvs": False},
        )
        monkeypatch.setattr(
            fotogrametria.subprocess, "run",
            _fake_run_odm(cfg.dir_saida.parent, [], gravar=False),
        )
        with pytest.raises(RuntimeError, match="odm_orthophoto"):
            gera_ortofoto(cfg, metodo="odm")

    def test_falha_de_etapa_relata_comando_e_log(self, cfg, monkeypatch):
        monkeypatch.setattr(
            fotogrametria, "dependencias_disponiveis",
            lambda: {"docker": True, "colmap": False, "openmvs": False},
        )

        def _run_falha(cmd, check, capture_output, text):
            raise subprocess.CalledProcessError(
                returncode=137,
                cmd=cmd,
                stderr="boom: memória insuficiente\n" * 40,
                output="",
            )

        monkeypatch.setattr(fotogrametria.subprocess, "run", _run_falha)
        with pytest.raises(RuntimeError) as excinfo:
            gera_ortofoto(cfg, metodo="odm")
        mensagem = str(excinfo.value)
        assert "docker" in mensagem                      # comando que falhou
        assert "137" in mensagem                         # código de retorno
        assert "boom: memória insuficiente" in mensagem  # trecho do stderr

    def test_colmap_conclui_densa_sem_ortofoto(self, cfg, monkeypatch):
        monkeypatch.setattr(
            fotogrametria, "dependencias_disponiveis",
            lambda: {"docker": False, "colmap": True, "openmvs": True},
        )
        chamadas = []
        run_real = subprocess.run

        def _run(cmd, **kwargs):
            if cmd and cmd[0] == "ldd":  # detecção CUDA: delega ao real
                return run_real(cmd, **kwargs)
            chamadas.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, "", "")

        monkeypatch.setattr(fotogrametria.subprocess, "run", _run)
        with pytest.raises(RuntimeError) as excinfo:
            gera_ortofoto(cfg, metodo="colmap")
        mensagem = str(excinfo.value)
        assert "scene_dense.ply" in mensagem
        assert "ODM" in mensagem
        binario, _ = fotogrametria.escolhe_binario_colmap(cfg)
        assert chamadas and chamadas[0][:2] == [binario, "feature_extractor"]
        assert len(chamadas) == 7  # pipeline COLMAP + InterfaceCOLMAP + OpenMVS (sem TextureMesh)

    def test_fotos_insuficientes_antes_de_executar(self, tmp_path, monkeypatch):
        diretorio = tmp_path / "fotos"
        diretorio.mkdir()
        (diretorio / "sozinha.jpg").write_bytes(b"")
        cfg = ConfigFotogrametria(dir_fotos=diretorio, dir_saida=tmp_path / "saida")
        chamadas = []
        monkeypatch.setattr(
            fotogrametria, "dependencias_disponiveis",
            lambda: {"docker": True, "colmap": True, "openmvs": True},
        )
        monkeypatch.setattr(
            fotogrametria.subprocess, "run",
            lambda *a, **k: chamadas.append(a),
        )
        with pytest.raises(ValueError, match="pelo menos 3"):
            gera_ortofoto(cfg, metodo="odm")
        assert chamadas == []  # nada executado


# ─── Integração GUI ──────────────────────────────────────────────────────────

@pytest.mark.skipif(not _QT_DISPONIVEL, reason="PySide6/pyqtgraph não instalados")
class TestGeracaoOrtofotoGUI:
    @pytest.fixture
    def janela(self, qtbot):
        janela = JanelaPlanejamentoHeritage()
        qtbot.addWidget(janela)
        janela.show()
        return janela

    @staticmethod
    def _fake_gera_ortofoto(tmp_path, gsd=None):
        """Substituto de gera_ortofoto: grava PNG válido e reporta progresso."""

        def _fake(cfg, metodo="auto", progresso=None):
            assert cfg.dir_fotos.is_dir()
            saida = Path(cfg.dir_saida) / "odm_orthophoto"
            saida.mkdir(parents=True, exist_ok=True)
            ortofoto = saida / "odm_orthophoto.tif"
            Image.new("L", (24, 16), 220).save(ortofoto)
            if progresso is not None:
                progresso(0.0, "validação")
                progresso(0.5, "processando")
                progresso(1.0, "concluído")
            return {
                "caminho_ortofoto": ortofoto,
                "gsd_m_px": gsd,
                "crs": None,
                "metodo": "odm",
                "n_fotos": 3,
            }

        return _fake

    def test_gerar_ortofoto_carrega_na_janela(
        self, janela, fotos_dir, tmp_path, qtbot, monkeypatch
    ):
        monkeypatch.setattr(
            "alakoro.gui.heritage_planning.gera_ortofoto",
            self._fake_gera_ortofoto(tmp_path, gsd=0.02),
        )
        avisos = []
        monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: avisos.append(a))

        fracoes = []
        janela.geracao_ortofoto_progresso.connect(
            lambda fracao, msg: fracoes.append(fracao)
        )
        with qtbot.waitSignal(janela.geracao_ortofoto_concluida, timeout=15000):
            thread = janela._gerar_ortofoto_das_fotos(
                str(fotos_dir), {"metodo": "odm", "dir_saida": str(tmp_path / "saida")}
            )
            assert thread is not None

        assert janela._cinza is not None
        assert janela._gsd == pytest.approx(0.02)
        assert "0.0200" in janela._rotulo_gsd.text()
        assert fracoes and fracoes[-1] == 1.0
        assert avisos  # QMessageBox.information com método/fotos/GSD

    def test_gerar_ortofoto_pede_gsd_quando_nao_derivado(
        self, janela, fotos_dir, tmp_path, qtbot, monkeypatch
    ):
        monkeypatch.setattr(
            "alakoro.gui.heritage_planning.gera_ortofoto",
            self._fake_gera_ortofoto(tmp_path, gsd=None),
        )
        monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
        monkeypatch.setattr(
            QInputDialog, "getDouble", staticmethod(lambda *a, **k: (0.01, True))
        )

        with qtbot.waitSignal(janela.geracao_ortofoto_concluida, timeout=15000):
            janela._gerar_ortofoto_das_fotos(
                str(fotos_dir), {"metodo": "odm", "dir_saida": str(tmp_path / "saida")}
            )
        assert janela._cinza is not None
        assert janela._gsd == pytest.approx(0.01)

    def test_gerar_ortofoto_cancelamento_do_gsd_nao_carrega(
        self, janela, fotos_dir, tmp_path, qtbot, monkeypatch
    ):
        monkeypatch.setattr(
            "alakoro.gui.heritage_planning.gera_ortofoto",
            self._fake_gera_ortofoto(tmp_path, gsd=None),
        )
        monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
        monkeypatch.setattr(
            QInputDialog, "getDouble", staticmethod(lambda *a, **k: (0.0, False))
        )

        with qtbot.waitSignal(janela.geracao_ortofoto_concluida, timeout=15000):
            janela._gerar_ortofoto_das_fotos(
                str(fotos_dir), {"metodo": "odm", "dir_saida": str(tmp_path / "saida")}
            )
        assert janela._cinza is None
        assert "GSD" in janela.statusBar().currentMessage()

    def test_gerar_ortofoto_erro_mostra_warning_pt(
        self, janela, fotos_dir, tmp_path, qtbot, monkeypatch
    ):
        def _falha(cfg, metodo="auto", progresso=None):
            raise RuntimeError(
                "falha ao executar 'docker run ...' (código de retorno 137). "
                "Últimas linhas do log:\ndocker: erro simulado"
            )

        monkeypatch.setattr("alakoro.gui.heritage_planning.gera_ortofoto", _falha)
        avisos = []
        monkeypatch.setattr(
            QMessageBox, "warning", lambda *a, **k: avisos.append(str(a[2] if len(a) > 2 else a))
        )

        janela._gerar_ortofoto_das_fotos(
            str(fotos_dir), {"metodo": "odm", "dir_saida": str(tmp_path / "saida")}
        )
        qtbot.waitUntil(lambda: len(avisos) > 0, timeout=15000)
        assert "Falha na geração da ortofoto" in avisos[0]
        assert "docker" in avisos[0]

    def test_opcoes_invalidas_nao_iniciam_worker(
        self, janela, fotos_dir, monkeypatch
    ):
        avisos = []
        monkeypatch.setattr(
            QMessageBox, "warning", lambda *a, **k: avisos.append(str(a[2] if len(a) > 2 else a))
        )
        thread = janela._gerar_ortofoto_das_fotos(
            str(fotos_dir), {"qualidade": "ultra"}
        )
        assert thread is None
        assert avisos and "Opções de geração inválidas" in avisos[0]
