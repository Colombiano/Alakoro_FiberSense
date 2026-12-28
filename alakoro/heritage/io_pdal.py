"""
Alakoro FiberSense — Leitura de nuvens via PDAL (extra opcional).
PDAL-based point cloud reading (optional extra).

A frente 4.3 previa avaliar o PDAL para formatos além de PLY (LAS/LAZ, XYZ,
E57). **Avaliação (2026-12-28, Debian 13 trixie):** o PDAL **não é empacotado**
no Debian (`apt search pdal` vazio) e o wheel do PyPI (`pip install pdal`)
falha no build por não encontrar `libPDAL` no sistema (`find_package(PDAL)`
do CMake) — instalar exigiria compilar o PDAL do source ( GDAL/GEOS/Ceres,
~1 h+). Mantemos o módulo pronto atrás do guard `HAS_PDAL` (mesmo padrão do
GDAL/Lua): quando o libPDAL estiver presente (conda-forge, build próprio ou
distro que empacote), a leitura de LAS/LAZ/XYZ/E57 passa a funcionar sem
mudança de código; sem ele, erro PT orientando a instalação. O parser PLY
próprio (`alakoro.heritage.nuvem.carrega_ply`) continua sendo o caminho
zero-dependency padrão.

Uso:
    from alakoro.heritage.io_pdal import carrega_nuvem_pdal, HAS_PDAL
    if HAS_PDAL:
        pontos = carrega_nuvem_pdal("nuvem.laz")  # (N, 3) [m]
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np

try:  # extra opcional — mesma filosofia do GDAL/Lua
    import pdal

    HAS_PDAL = True
    _MENSAGEM_PDAL = ""
except ImportError:  # pragma: sem cobertura (depende do ambiente)
    pdal = None
    HAS_PDAL = False
    _MENSAGEM_PDAL = (
        "PDAL não instalado. Para ler LAS/LAZ/XYZ/E57, instale o libPDAL "
        "(https://pdal.io) — no Debian 13 não há pacote apt; opções: "
        "conda-forge (conda install -c conda-forge pdal python-pdal) ou "
        "compilação do source. Enquanto isso, converta para PLY "
        "(alakoro.heritage.nuvem.carrega_ply, zero dependências) ou XYZ "
        "e use pdal externamente."
    )

_LEITORES = {
    ".las": "readers.las",
    ".laz": "readers.las",
    ".xyz": "readers.text",
    ".txt": "readers.text",
    ".csv": "readers.text",
    ".e57": "readers.e57",
    ".ply": "readers.ply",
}


def carrega_nuvem_pdal(caminho: Union[str, Path]) -> np.ndarray:
    """Carrega uma nuvem de pontos (LAS/LAZ/XYZ/E57/PLY) via PDAL.

    Parameters
    ----------
    caminho : str | Path
        Arquivo de nuvem em formato suportado pelo PDAL. O leitor é inferido
        da extensão (``.las/.laz/.xyz/.txt/.csv/.e57/.ply``).

    Returns
    -------
    np.ndarray
        Pontos (N, 3) [m] — colunas X, Y, Z do PDAL, NaN removidos.

    Raises
    ------
    ImportError
        Se o PDAL não estiver instalado (mensagem PT orientando a instalação).
    ValueError
        Em extensão não suportada ou falha do pipeline (arquivo corrompido).
    """
    if not HAS_PDAL:
        raise ImportError(_MENSAGEM_PDAL)
    caminho = Path(caminho)
    leitor = _LEITORES.get(caminho.suffix.lower())
    if leitor is None:
        raise ValueError(
            f"extensão '{caminho.suffix}' não suportada; opções: "
            f"{sorted(_LEITORES)}"
        )
    pipeline = pdal.Pipeline(
        '[{"type": "%s", "filename": "%s"}]' % (leitor, caminho)
    )
    try:
        pipeline.execute()
    except Exception as exc:  # noqa: BLE001 - relatado em PT
        raise ValueError(f"falha ao ler a nuvem com o PDAL: {exc}") from exc
    arrays = pipeline.arrays
    if not arrays:
        raise ValueError(f"PDAL não retornou pontos de '{caminho}' (arquivo vazio?)")
    pontos = np.concatenate(
        [np.column_stack([a["X"], a["Y"], a["Z"]]) for a in arrays]
    )
    finitos = np.all(np.isfinite(pontos), axis=1)
    return pontos[finitos]


__all__ = ["HAS_PDAL", "carrega_nuvem_pdal", "_MENSAGEM_PDAL"]
