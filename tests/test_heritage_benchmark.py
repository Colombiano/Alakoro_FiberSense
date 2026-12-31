"""
Alakoro FiberSense — Testes do benchmark fotogramétrico GPU (Fase 6).

Cobrem: flag `--gpus all` no docker run do ODM quando `usar_gpu=True`, a
escolha do binário COLMAP (preferência por build CUDA, heurística de
strings, caminho CPU-only preservado), o cronômetro C++20 (bindings:
início automático, pausa/retoma, unidades s/ms/min, estatísticas) e a
configuração Lua do benchmark (parse, defaults, guard sem lupa, relatório
com métodos pulados e runner fake).

Os testes do cronômetro exigem o rebuild do núcleo (`pip install -e .
--no-deps`) — pulam se as bindings novas ainda não existem no `.so`.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pytest

from alakoro.heritage import benchmark_fotogrametria as bench
from alakoro.heritage import fotogrametria
from alakoro.heritage.fotogrametria import (
    ConfigFotogrametria,
    comandos_odm,
    detecta_cuda_no_binario,
    escolhe_binario_colmap,
)

try:
    from alakoro_core import BenchmarkCronometro, benchmark_estatisticas_d

    _TEM_BINDINGS_BENCHMARK = True
except ImportError:
    _TEM_BINDINGS_BENCHMARK = False

precisa_bindings = pytest.mark.skipif(
    not _TEM_BINDINGS_BENCHMARK, reason="bindings de benchmark ausentes (rebuild pendente)"
)


# ─── Item 1 — ODM com GPU (flag --gpus all) ──────────────────────────────────


class TestOdmGpu:
    def test_gpus_all_quando_usar_gpu(self, tmp_path):
        cfg = ConfigFotogrametria(dir_fotos=tmp_path / "fotos", dir_saida=tmp_path / "saida", usar_gpu=True)
        cmd = comandos_odm(cfg)[0]
        assert "--gpus" in cmd and cmd[cmd.index("--gpus") + 1] == "all"

    def test_sem_gpu_sem_gpus_all(self, tmp_path):
        cfg = ConfigFotogrametria(dir_fotos=tmp_path / "fotos", dir_saida=tmp_path / "saida", usar_gpu=False)
        cmd = comandos_odm(cfg)[0]
        assert "--gpus" not in cmd


# ─── Item 2 — binário COLMAP com CUDA ─────────────────────────────────────────


class TestBinarioColmap:
    @staticmethod
    def _mock_ldd(monkeypatch, com_cuda: bool):
        """Simula `ldd` reportando (ou não) libcudart para binários fake."""
        saida = (
            "\tlibcudart.so.12 => /lib/x86_64-linux-gnu/libcudart.so.12\n"
            "\tlibstdc++.so.6 => /lib/x86_64-linux-gnu/libstdc++.so.6\n"
            if com_cuda
            else "\tlibstdc++.so.6 => /lib/x86_64-linux-gnu/libstdc++.so.6\n"
        )

        class _Proc:
            stdout = saida

        monkeypatch.setattr(fotogrametria.subprocess, "run", lambda *a, **k: _Proc())

    def test_detecta_cuda_por_ldd(self, tmp_path, monkeypatch):
        binario = tmp_path / "colmap_fake"
        binario.write_bytes(b"fake")
        self._mock_ldd(monkeypatch, com_cuda=True)
        assert detecta_cuda_no_binario(str(binario)) is True
        self._mock_ldd(monkeypatch, com_cuda=False)
        assert detecta_cuda_no_binario(str(binario)) is False

    def test_detecta_cuda_binario_inexistente(self, tmp_path):
        assert detecta_cuda_no_binario(str(tmp_path / "nao_existe")) is False

    def test_prefere_colmap_cuda_no_path(self, tmp_path, monkeypatch):
        cuda = tmp_path / "colmap-cuda"
        cuda.write_bytes(b"fake build")
        self._mock_ldd(monkeypatch, com_cuda=True)
        monkeypatch.setattr(fotogrametria.shutil, "which", lambda nome: str(cuda) if nome == "colmap-cuda" else None)
        binario, cuda_ok = escolhe_binario_colmap(ConfigFotogrametria(dir_fotos=".", dir_saida="."))
        assert binario == str(cuda) and cuda_ok

    def test_caminho_padrao_fora_do_path(self, tmp_path, monkeypatch):
        """/usr/local/colmap-cuda/bin/colmap é usado quando existe e tem CUDA."""
        padrao = tmp_path / "colmap-cuda" / "bin" / "colmap"
        padrao.parent.mkdir(parents=True)
        padrao.write_bytes(b"fake build")
        self._mock_ldd(monkeypatch, com_cuda=True)
        monkeypatch.setattr(fotogrametria.shutil, "which", lambda nome: None)
        monkeypatch.setattr(fotogrametria.Path, "is_file", lambda self: True)
        binario, cuda_ok = escolhe_binario_colmap(ConfigFotogrametria(dir_fotos=".", dir_saida="."))
        assert binario.endswith("/usr/local/colmap-cuda/bin/colmap") and cuda_ok

    def test_caminho_padrao_sem_cuda_cai_no_cpu(self, tmp_path, monkeypatch):
        self._mock_ldd(monkeypatch, com_cuda=False)
        monkeypatch.setattr(fotogrametria.shutil, "which", lambda nome: None)
        monkeypatch.setattr(fotogrametria.Path, "is_file", lambda self: True)
        binario, cuda_ok = escolhe_binario_colmap(ConfigFotogrametria(dir_fotos=".", dir_saida="."))
        assert binario == "colmap" and cuda_ok is False

    def test_colmap_bin_explicito_vence(self, tmp_path, monkeypatch):
        meu = tmp_path / "meu_colmap"
        meu.write_bytes(b"custom build")
        self._mock_ldd(monkeypatch, com_cuda=True)
        cfg = ConfigFotogrametria(dir_fotos=".", dir_saida=".", colmap_bin=str(meu))
        binario, cuda_ok = escolhe_binario_colmap(cfg)
        assert binario == str(meu) and cuda_ok

    def test_fallback_cpu_preservado(self, tmp_path, monkeypatch):
        # binário 'colmap-cuda' no PATH mas SEM libcudart → não é escolhido
        falso = tmp_path / "colmap-cuda"
        falso.write_bytes(b"fake cpu")
        self._mock_ldd(monkeypatch, com_cuda=False)
        monkeypatch.setattr(
            fotogrametria.shutil,
            "which",
            lambda nome: str(falso) if nome == "colmap-cuda" else None,
        )
        binario, cuda_ok = escolhe_binario_colmap(ConfigFotogrametria(dir_fotos=".", dir_saida="."))
        assert binario == "colmap" and cuda_ok is False

    def test_comandos_colmap_usam_binario_alternativo(self, tmp_path, monkeypatch):
        meu = tmp_path / "colmap_gpu"
        meu.write_bytes(b"custom")
        self._mock_ldd(monkeypatch, com_cuda=True)
        cfg = ConfigFotogrametria(
            dir_fotos=tmp_path / "fotos",
            dir_saida=tmp_path / "saida",
            colmap_bin=str(meu),
            usar_gpu=True,
        )
        cmds = fotogrametria.comandos_colmap(cfg)
        etapas_colmap = [
            c
            for c in cmds
            if c[1]
            in (
                "feature_extractor",
                "exhaustive_matcher",
                "mapper",
                "image_undistorter",
            )
        ]
        assert etapas_colmap and all(c[0] == str(meu) for c in etapas_colmap)
        # GPU ligada no SIFT porque o binário tem CUDA
        fe = next(c for c in cmds if c[1] == "feature_extractor")
        assert fe[fe.index("--SiftExtraction.use_gpu") + 1] == "1"

    def test_gpu_desligada_sem_cuda_no_binario(self, tmp_path, monkeypatch):
        """usar_gpu=True mas binário sem CUDA → use_gpu=0 (não quebra o CPU)."""
        meu = tmp_path / "colmap_cpu_custom"
        meu.write_bytes(b"cpu")
        self._mock_ldd(monkeypatch, com_cuda=False)
        cfg = ConfigFotogrametria(
            dir_fotos=tmp_path / "fotos",
            dir_saida=tmp_path / "saida",
            colmap_bin=str(meu),
            usar_gpu=True,
        )
        cmds = fotogrametria.comandos_colmap(cfg)
        fe = next(c for c in cmds if c[1] == "feature_extractor")
        assert fe[fe.index("--SiftExtraction.use_gpu") + 1] == "0"


# ─── Item 3a — cronômetro C++20 (bindings) ────────────────────────────────────


@precisa_bindings
class TestCronometroCpp:
    def test_inicia_automatico_e_unidades(self):
        cron = BenchmarkCronometro()
        time.sleep(0.02)
        s = cron.decorrido_s()
        ms = cron.decorrido_ms()
        min_ = cron.decorrido_min()
        assert 0.015 <= s <= 1.0
        assert 15 <= ms <= 1.0e3
        assert min_ == pytest.approx(s / 60.0, rel=1e-3)
        assert cron.rodando()

    def test_pausa_retoma_acumula(self):
        cron = BenchmarkCronometro()
        time.sleep(0.01)
        cron.pausa()
        acumulado = cron.decorrido_ms()
        assert not cron.rodando()
        time.sleep(0.02)  # pausado: não conta
        assert cron.decorrido_ms() == pytest.approx(acumulado, abs=1.0)
        cron.retoma()
        assert cron.rodando()
        time.sleep(0.01)
        assert cron.decorrido_ms() > acumulado

    def test_reinicia_zera(self):
        cron = BenchmarkCronometro()
        time.sleep(0.02)
        cron.reinicia()
        assert cron.decorrido_s() < 0.02
        assert cron.rodando()

    def test_context_manager_pausa_ao_sair(self):
        with BenchmarkCronometro() as cron:
            time.sleep(0.01)
        assert not cron.rodando()
        assert cron.decorrido_ms() >= 8.0

    def test_estatisticas(self):
        est = benchmark_estatisticas_d(np.array([1.0, 2.0, 3.0]))
        assert est["media"] == pytest.approx(2.0)
        assert est["desvio_padrao"] == pytest.approx(1.0)  # amostral n-1
        assert est["minimo"] == 1.0 and est["maximo"] == 3.0 and est["n"] == 3

    def test_estatisticas_uma_amostra_sem_desvio(self):
        est = benchmark_estatisticas_d(np.array([5.0]))
        assert est["desvio_padrao"] == 0.0 and est["media"] == 5.0

    def test_estatisticas_vazio_rejeitado(self):
        with pytest.raises(ValueError, match="amostra"):
            benchmark_estatisticas_d(np.array([]))


# ─── Item 3b — config Lua + módulo de benchmark ──────────────────────────────


class TestConfigLua:
    def test_parse_lua(self, tmp_path):
        script = tmp_path / "bench.lua"
        script.write_text(
            "return {\n"
            '  dataset = "fotos",\n'
            "  repeticoes = 2,\n"
            '  metodos = { "colmap-cpu", "colmap-cuda" },\n'
            '  saida = "saida_bench",\n'
            "  usar_gpu_odm = true,\n"
            "}\n",
            encoding="utf-8",
        )
        cfg = bench.carrega_config_benchmark(str(script))
        assert cfg["dataset"] == "fotos"
        assert cfg["repeticoes"] == 2
        assert list(cfg["metodos"]) == ["colmap-cpu", "colmap-cuda"]
        assert cfg["usar_gpu_odm"] is True

    def test_sem_tabela_rejeitado(self, tmp_path):
        script = tmp_path / "bench.lua"
        script.write_text("return 42\n", encoding="utf-8")
        with pytest.raises(ValueError, match="tabela"):
            bench.carrega_config_benchmark(str(script))

    def test_guard_sem_lupa(self, tmp_path, monkeypatch):
        script = tmp_path / "bench.lua"
        script.write_text("return {}\n", encoding="utf-8")
        monkeypatch.setitem(sys.modules, "lupa", None)
        with pytest.raises(ImportError, match="lupa|benchmark"):
            bench.carrega_config_benchmark(str(script))


class TestMedeEtapa:
    def test_mede_com_cronometro_real(self):
        chamadas = []

        def tarefa():
            chamadas.append(1)
            time.sleep(0.005)

        rel = bench.mede_etapa(tarefa, repeticoes=3, unidade="ms")
        assert len(chamadas) == 3
        assert rel["n"] == 3 and rel["unidade"] == "ms"
        assert rel["media"] >= 4.0
        assert rel["minimo"] <= rel["media"] <= rel["maximo"]

    def test_validacoes(self):
        with pytest.raises(ValueError, match="repeticoes"):
            bench.mede_etapa(lambda: None, repeticoes=0)
        with pytest.raises(ValueError, match="unidade"):
            bench.mede_etapa(lambda: None, repeticoes=1, unidade="h")


class TestBenchmarkReconstrucao:
    def test_metodos_pulados_sem_deps(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            fotogrametria,
            "dependencias_disponiveis",
            lambda: {"docker": False, "colmap": False, "openmvs": False},
        )
        rel = bench.benchmark_reconstrucao(
            str(tmp_path / "fotos"),
            repeticoes=1,
            dir_saida=str(tmp_path / "s"),
            metodos=("colmap-cpu", "colmap-cuda", "odm-cpu", "odm-gpu"),
        )
        assert rel["metodos"] == {}
        assert "colmap-cpu" in rel["pulados"] and "odm-gpu" in rel["pulados"]
        assert rel["speedup_gpu_cpu"] is None

    def test_dataset_ausente_rejeitado(self):
        with pytest.raises(ValueError, match="dataset"):
            bench.benchmark_reconstrucao()

    def test_fluxo_com_runner_fake(self, tmp_path, monkeypatch):
        """Runner fake: colmap-cpu roda; colmap-cuda é pulado (sem CUDA)."""
        fotos = tmp_path / "fotos"
        fotos.mkdir()
        for nome in ("a.jpg", "b.jpg", "c.jpg"):
            (fotos / nome).write_bytes(b"")
        deps = {"docker": False, "colmap": True, "openmvs": True}
        monkeypatch.setattr(fotogrametria, "dependencias_disponiveis", lambda: deps)
        monkeypatch.setattr(fotogrametria, "detecta_cuda_no_binario", lambda exe: False)
        chamadas = []

        def fake_reconstrucao(cfg, executar=True):
            chamadas.append((cfg.dir_saida.name, cfg.colmap_bin))
            return cfg.dir_saida / "mvs" / "scene_dense.ply"

        monkeypatch.setattr(fotogrametria, "gerar_reconstrucao_colmap", fake_reconstrucao)
        medidas = iter(
            [
                {
                    "tempos": [10.0],
                    "media": 10.0,
                    "desvio_padrao": 0.0,
                    "minimo": 10.0,
                    "maximo": 10.0,
                    "n": 1,
                    "unidade": "s",
                },
            ]
        )

        def _mede_fake(tarefa, repeticoes=1, unidade="s"):
            tarefa()  # executa para exercitar o runner
            return next(medidas)

        monkeypatch.setattr(bench, "mede_etapa", _mede_fake)
        rel = bench.benchmark_reconstrucao(
            str(fotos),
            metodos=("colmap-cpu", "colmap-cuda"),
            repeticoes=1,
            dir_saida=str(tmp_path / "s"),
        )
        assert "colmap-cpu" in rel["metodos"]
        assert rel["metodos"]["colmap-cpu"]["media"] == 10.0
        assert "colmap-cuda" in rel["pulados"]
        assert "CUDA" in rel["pulados"]["colmap-cuda"]
        assert len(chamadas) == 1
