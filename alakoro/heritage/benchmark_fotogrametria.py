"""
Alakoro FiberSense — Benchmark do pipeline fotogramétrico (CPU vs GPU, Fase 6).
Photogrammetry pipeline benchmark (CPU vs GPU).

Mede o pipeline heritage (COLMAP CPU vs CUDA; ODM CPU vs GPU via Docker) com
N repetições por método e relatório PT: tempos individuais, média, desvio-
padrão e speedup GPU/CPU. O timing usa o cronômetro C++20 do núcleo
(`BenchmarkCronometro`/`benchmark_estatisticas_d` — RAII move-only, steady
clock monotônico) e a configuração do benchmark vem de um script Lua
(`examples/benchmark_fotogrametria.lua` — mesmo padrão dos cenários MSE).

Semântica honesta: o speedup depende da cena (fachadas pequenas saturam em
I/O e SfM CPU); o relatório é o que vale, não um número mágico. Métodos cujas
dependências estão ausentes (binário CUDA, Docker/nvidia-container-toolkit)
são pulados com aviso registrado — nunca falham o benchmark inteiro.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from . import fotogrametria
from .fotogrametria import ConfigFotogrametria  # dataclass pura (sem mocks)

__all__ = [
    "carrega_config_benchmark",
    "mede_etapa",
    "benchmark_reconstrucao",
]

_MENSAGEM_LUA = (
    "Configuração de benchmark em Lua requer o extra 'mse' (lupa): "
    "pip install 'alakoro-fibersense[mse]'. Alternativa: passe a configuração "
    "como dict Python para benchmark_reconstrucao(cfg=...)."
)

METODOS_PADRAO = ("colmap-cpu", "colmap-cuda")


def carrega_config_benchmark(caminho: str) -> Dict[str, Any]:
    """Carrega a configuração do benchmark de um script Lua.

    O script deve terminar com ``return { ... }`` contendo as chaves
    ``dataset`` (diretório com as fotos), ``repeticoes`` (int > 0),
    ``metodos`` (lista: "colmap-cpu", "colmap-cuda", "odm-cpu", "odm-gpu"),
    ``saida`` (diretório de trabalho) e ``usar_gpu_odm`` (bool) — ver
    `examples/benchmark_fotogrametria.lua`.

    Parameters
    ----------
    caminho : str
        Arquivo ``.lua`` de configuração.

    Returns
    -------
    dict
        Configuração convertida (dict Python aninhado).

    Raises
    ------
    ImportError
        Se `lupa` não estiver instalado (mensagem PT orientando o extra).
    ValueError
        Se o script não retornar uma tabela Lua.
    """
    from ..mse.cenarios import _runtime_lua, tabela_para_dict

    try:
        runtime = _runtime_lua()
    except ImportError as exc:
        raise ImportError(_MENSAGEM_LUA) from exc
    codigo = Path(caminho).read_text(encoding="utf-8")
    tabela = runtime.execute(codigo)
    if not isinstance(tabela, (dict, list, int, float, str, bool, type(None))):
        # tabela Lua crua: converte recursivamente
        try:
            from lupa import lua_type

            if lua_type(tabela) != "table":
                raise ValueError(
                    "o script de benchmark deve retornar uma tabela Lua "
                    "(return { ... })"
                )
            tabela = tabela_para_dict(tabela)
        except ImportError:
            raise
    if not isinstance(tabela, dict):
        raise ValueError("o script de benchmark deve retornar uma tabela Lua")
    return dict(tabela)


def mede_etapa(
    tarefa: Callable[[], Any],
    repeticoes: int = 3,
    unidade: str = "s",
) -> Dict[str, Any]:
    """Mede uma tarefa N vezes com o cronômetro C++20 do núcleo.

    Parameters
    ----------
    tarefa : callable
        Função sem argumentos a medir (o retorno é preservado da última
        chamada em ``resultado``).
    repeticoes : int
        Nº de repetições [adimensional] (>= 1).
    unidade : str
        "s" (padrão), "ms" ou "min" — unidade dos tempos do relatório.

    Returns
    -------
    dict
        ``tempos`` (list [unidade]), ``media``, ``desvio_padrao``,
        ``minimo``, ``maximo``, ``n``, ``unidade`` e ``resultado``.
    """
    if repeticoes < 1:
        raise ValueError("repeticoes deve ser >= 1 [adimensional]")
    fator = {"s": 1.0, "ms": 1.0e3, "min": 1.0 / 60.0}.get(unidade)
    if fator is None:
        raise ValueError(f"unidade inválida: {unidade!r} (use 's', 'ms' ou 'min')")
    Cronometro, estatisticas = benchmark_bindings()
    tempos: List[float] = []
    resultado: Any = None
    for _ in range(int(repeticoes)):
        cron = Cronometro()
        resultado = tarefa()
        tempos.append(cron.decorrido_s() * fator)
    est = estatisticas(np.asarray(tempos, dtype=float))
    return {
        "tempos": tempos,
        "media": float(est["media"]),
        "desvio_padrao": float(est["desvio_padrao"]),
        "minimo": float(est["minimo"]),
        "maximo": float(est["maximo"]),
        "n": int(est["n"]),
        "unidade": unidade,
        "resultado": resultado,
    }


def benchmark_bindings() -> tuple:
    """(Classe Cronometro, função estatísticas) do núcleo C++ (cache)."""
    from alakoro_core import BenchmarkCronometro, benchmark_estatisticas_d

    return BenchmarkCronometro, benchmark_estatisticas_d


def _disponibilidade_metodo(metodo: str) -> Optional[str]:
    """None se o método pode rodar; senão a razão PT do pulo."""
    if metodo.startswith("colmap"):
        deps = fotogrametria.dependencias_disponiveis()
        if not deps["colmap"]:
            return "COLMAP não está no PATH"
        if not deps["openmvs"]:
            return "OpenMVS (DensifyPointCloud) não está no PATH"
        if metodo == "colmap-cuda":
            binario, cuda = fotogrametria.escolhe_binario_colmap(
                ConfigFotogrametria(dir_fotos=".", dir_saida=".")
            )
            if not cuda:
                return f"binário COLMAP com CUDA indisponível (usando '{binario}')"
    elif metodo.startswith("odm"):
        deps = fotogrametria.dependencias_disponiveis()
        if not deps["docker"]:
            return "Docker indisponível"
        if metodo == "odm-gpu" and not _docker_gpu_disponivel():
            return "docker --gpus all indisponível (nvidia-container-toolkit?)"
    else:
        return f"método desconhecido: {metodo!r}"
    return None


def _docker_gpu_disponivel() -> bool:
    """True se `docker run --gpus all` é aceito pelo daemon (cache de 1 chamada)."""
    if _docker_gpu_disponivel._cache is not None:
        return _docker_gpu_disponivel._cache
    import subprocess

    try:
        proc = subprocess.run(
            ["docker", "run", "--rm", "--gpus", "all", "alpine", "true"],
            capture_output=True, text=True, timeout=120,
        )
        ok = proc.returncode == 0
    except (OSError, subprocess.SubprocessError):
        ok = False
    _docker_gpu_disponivel._cache = ok
    return ok


_docker_gpu_disponivel._cache = None  # type: ignore[attr-defined]


def benchmark_reconstrucao(
    dir_fotos: Optional[str] = None,
    *,
    cfg: Optional[Dict[str, Any]] = None,
    metodos: Optional[Sequence[str]] = None,
    repeticoes: int = 1,
    dir_saida: Optional[str] = None,
    cfg_fotogrametria: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Roda o benchmark do pipeline fotogramétrico e devolve o relatório PT.

    Parameters
    ----------
    dir_fotos : str, opcional
        Diretório com as fotos (padrão: ``cfg['dataset']`` do Lua).
    cfg : dict, opcional
        Configuração vinda de :func:`carrega_config_benchmark` (chaves
        ``dataset``/``repeticoes``/``metodos``/``saida``/``usar_gpu_odm``).
    metodos : sequence, opcional
        Substitui ``cfg['metodos']``.
    repeticoes : int
        Substitui ``cfg['repeticoes']`` (>= 1).
    dir_saida : str, opcional
        Substitui ``cfg['saida']`` (diretório de trabalho dos métodos).
    cfg_fotogrametria : dict, opcional
        Kwargs extras de ``ConfigFotogrametria`` (qualidade, gsd_alvo_m_px…).

    Returns
    -------
    dict
        Relatório: ``metodos`` (dict por método com ``media``/``desvio_padrao``/
        ``tempos``/``unidade``), ``pulados`` (motivo PT por método pulado),
        ``speedup_gpu_cpu`` (float ou None) e ``dataset``.
    """
    cfg = dict(cfg or {})
    dir_fotos = str(dir_fotos or cfg.get("dataset") or "")
    if not dir_fotos:
        raise ValueError("informe 'dir_fotos' ou cfg['dataset'] (diretório com as fotos)")
    metodos = tuple(metodos or cfg.get("metodos") or METODOS_PADRAO)
    repeticoes = int(cfg.get("repeticoes", repeticoes) or repeticoes)
    dir_saida = str(dir_saida or cfg.get("saida") or Path(dir_fotos).parent / "benchmark")

    relatorio: Dict[str, Any] = {"dataset": dir_fotos, "metodos": {}, "pulados": {}}
    for metodo in metodos:
        razao = _disponibilidade_metodo(metodo)
        if razao is not None:
            relatorio["pulados"][metodo] = razao
            continue
        saida = Path(dir_saida) / metodo.replace("-", "_")
        kwargs = dict(cfg_fotogrametria or {})
        usar_gpu_odm = bool(cfg.get("usar_gpu_odm", True))
        if metodo.startswith("colmap"):
            if metodo == "colmap-cuda":
                binario, _ = fotogrametria.escolhe_binario_colmap(
                    ConfigFotogrametria(dir_fotos=dir_fotos, dir_saida=saida)
                )
                kwargs["colmap_bin"] = binario
            tarefa = lambda: fotogrametria.gerar_reconstrucao_colmap(  # noqa: E731
                ConfigFotogrametria(
                    dir_fotos=dir_fotos, dir_saida=saida, usar_gpu=True, **kwargs
                ),
                executar=True,
            )
        else:  # odm-cpu / odm-gpu
            tarefa = lambda: fotogrametria.gera_ortofoto(  # noqa: E731
                ConfigFotogrametria(
                    dir_fotos=dir_fotos,
                    dir_saida=saida,
                    usar_gpu=usar_gpu_odm and metodo == "odm-gpu",
                    **kwargs,
                ),
                metodo="odm",
            )
        try:
            medida = mede_etapa(tarefa, repeticoes=repeticoes)
            medida.pop("resultado", None)
            relatorio["metodos"][metodo] = medida
        except Exception as exc:  # noqa: BLE001 - um método não derruba o resto
            relatorio["pulados"][metodo] = f"falhou: {exc}"

    cpu = relatorio["metodos"].get("colmap-cpu", {}).get("media")
    gpu = relatorio["metodos"].get("colmap-cuda", {}).get("media")
    relatorio["speedup_gpu_cpu"] = (
        float(cpu) / float(gpu) if cpu and gpu and gpu > 0 else None
    )
    return relatorio
