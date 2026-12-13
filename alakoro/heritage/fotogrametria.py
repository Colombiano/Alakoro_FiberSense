"""
Alakoro FiberSense — Fotogrametria para ortofotos de patrimônio (ODM/COLMAP).

Orquestração de ferramentas externas open source para gerar a ortofoto (e a
nuvem de pontos 3D, etapa futura de fachadas não planares) a partir de fotos
de drone ou de fachada:

- **OpenDroneMap (ODM)**: pipeline completo (SfM + MVS + geração de
  ortofoto/DSM). Executado via Docker (`opendronemap/odm`), a forma oficial
  de distribuição — é o caminho que produz a ortofoto diretamente;
- **COLMAP + OpenMVS**: reconstrução densa (nuvem de pontos + malha texturizada).
  Não gera ortofoto sozinho; é a base da extensão 3D do planejamento (ver
  `docs/planejamento_heritage_ortofotos.md`).

Os construtores de comando (`comandos_odm` / `comandos_colmap`) são puros e
testáveis sem as ferramentas instaladas; a execução valida as dependências e
falha com mensagem em português indicando como instalá-las.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

_MENSAGEM_DOCKER = (
    "OpenDroneMap não encontrado. Instale o Docker e use a imagem "
    "opendronemap/odm (https://github.com/OpenDroneMap/ODM), ou gere a "
    "ortofoto em outro software e informe a imagem + GSD diretamente."
)
_MENSAGEM_COLMAP = (
    "COLMAP não encontrado no PATH. Instale-o com: "
    "https://colmap.github.io/install.html (ou apt install colmap)."
)
_MENSAGEM_OPENMVS = (
    "OpenMVS não encontrado no PATH. Instale-o com: "
    "https://github.com/cdcseacave/openMVS (necessário para a reconstrução "
    "densa a partir do COLMAP)."
)


@dataclass
class ConfigFotogrametria:
    """Configuração do pipeline fotogramétrico.

    Parameters
    ----------
    dir_fotos : Path
        Diretório com as fotos (JPG/TIFF) do drone/fachada.
    dir_saida : Path
        Diretório de saída (criado se inexistente).
    gsd_alvo_m_px : float, opcional
        GSD alvo [m/pixel]; ODM usa ``--dem-resolution``/``--orthophoto-resolution``
        quando informado.
    sistema_referencia : str, opcional
        CRS da saída (ex.: "EPSG:31983" para SIRGAS 2000 / UTM 23S).
    qualidade : str
        Perfil ODM: "high" | "medium" | "low".
    usar_gpu : bool
        Habilita o uso de GPU no ODM/COLMAP (CUDA).
    """

    dir_fotos: Path
    dir_saida: Path
    gsd_alvo_m_px: Optional[float] = None
    sistema_referencia: Optional[str] = None
    qualidade: str = "medium"
    usar_gpu: bool = False

    def __post_init__(self) -> None:
        self.dir_fotos = Path(self.dir_fotos)
        self.dir_saida = Path(self.dir_saida)
        if self.qualidade not in ("high", "medium", "low"):
            raise ValueError("qualidade deve ser 'high', 'medium' ou 'low'")


def dependencias_disponiveis() -> Dict[str, bool]:
    """Verifica quais ferramentas externas estão no PATH (docker/colmap/OpenMVS)."""
    return {
        "docker": shutil.which("docker") is not None,
        "colmap": shutil.which("colmap") is not None,
        "openmvs": shutil.which("DensifyPointCloud") is not None,
    }


def comandos_odm(cfg: ConfigFotogrametria) -> List[List[str]]:
    """Constrói o comando Docker do ODM que gera a ortofoto.

    Saída esperada em ``<dir_saida>/odm_orthophoto/odm_orthophoto.tif``.
    """
    cmd: List[str] = [
        "docker", "run", "--rm",
        "-v", f"{cfg.dir_fotos.resolve()}:/datasets/fotos:ro",
        "-v", f"{cfg.dir_saida.resolve()}:/datasets/saida",
    ]
    if cfg.usar_gpu:
        cmd += ["--gpus", "all"]
    cmd += ["opendronemap/odm", "--project-path", "/datasets", "saida"]
    cmd += ["--quality", cfg.qualidade]
    if cfg.gsd_alvo_m_px is not None and cfg.gsd_alvo_m_px > 0:
        # ODM trabalha com resolução em cm/pixel para ortofoto.
        cmd += ["--orthophoto-resolution", str(round(cfg.gsd_alvo_m_px * 100.0, 2))]
    if cfg.sistema_referencia:
        cmd += ["--gcp", "/datasets/fotos/gcp_list.txt"]
    return [cmd]


def comandos_colmap(cfg: ConfigFotogrametria) -> List[List[str]]:
    """Constrói os comandos COLMAP + OpenMVS da reconstrução densa.

    Etapas: extração de features → pareamento exaustivo → mapeamento (SfM) →
    undistort → MVS denso (OpenMVS). A saída fica em ``<dir_saida>/colmap/``
    (nuvem esparsa) e ``<dir_saida>/mvs/`` (nuvem densa/malha).
    """
    fotos = cfg.dir_fotos.resolve()
    saida = cfg.dir_saida.resolve()
    esparsa = saida / "colmap"
    densa = saida / "mvs"
    gpu = "1" if cfg.usar_gpu else "0"
    return [
        ["colmap", "feature_extractor",
         "--database_path", str(esparsa / "database.db"),
         "--image_path", str(fotos),
         "--SiftExtraction.use_gpu", gpu],
        ["colmap", "exhaustive_matcher",
         "--database_path", str(esparsa / "database.db"),
         "--SiftMatching.use_gpu", gpu],
        ["colmap", "mapper",
         "--database_path", str(esparsa / "database.db"),
         "--image_path", str(fotos),
         "--output_path", str(esparsa / "sparse")],
        ["colmap", "image_undistorter",
         "--image_path", str(fotos),
         "--input_path", str(esparsa / "sparse" / "0"),
         "--output_path", str(densa),
         "--output_type", "COLMAP", "--max_image_size", "2000"],
        ["DensifyPointCloud", str(densa / "scene.mvs")],
        ["ReconstructMesh", str(densa / "scene_dense.mvs")],
        ["TextureMesh", str(densa / "scene_dense_mesh.mvs")],
    ]


def _executar(cmds: List[List[str]], executar: bool) -> None:
    for cmd in cmds:
        if executar:
            subprocess.run(cmd, check=True)
        else:
            print(" ".join(cmd))


def gerar_ortofoto_odm(cfg: ConfigFotogrametria, executar: bool = True) -> Path:
    """Gera a ortofoto via OpenDroneMap (Docker).

    Parameters
    ----------
    cfg : ConfigFotogrametria
        Fotos, saída, GSD alvo e CRS.
    executar : bool
        Se False, apenas imprime o comando (dry-run para inspeção).

    Returns
    -------
    Path
        ``<dir_saida>/odm_orthophoto/odm_orthophoto.tif``.

    Raises
    ------
    RuntimeError
        Se o Docker não estiver disponível (e executar=True).
    """
    if executar and not dependencias_disponiveis()["docker"]:
        raise RuntimeError(_MENSAGEM_DOCKER)
    cfg.dir_saida.mkdir(parents=True, exist_ok=True)
    _executar(comandos_odm(cfg), executar)
    return cfg.dir_saida / "odm_orthophoto" / "odm_orthophoto.tif"


def gerar_reconstrucao_colmap(cfg: ConfigFotogrametria, executar: bool = True) -> Path:
    """Gera a nuvem de pontos densa (COLMAP + OpenMVS) — base da extensão 3D.

    Returns
    -------
    Path
        ``<dir_saida>/mvs/scene_dense.ply``.

    Raises
    ------
    RuntimeError
        Se COLMAP ou OpenMVS não estiverem no PATH (e executar=True).
    """
    if executar:
        deps = dependencias_disponiveis()
        if not deps["colmap"]:
            raise RuntimeError(_MENSAGEM_COLMAP)
        if not deps["openmvs"]:
            raise RuntimeError(_MENSAGEM_OPENMVS)
    cfg.dir_saida.mkdir(parents=True, exist_ok=True)
    (cfg.dir_saida / "colmap").mkdir(parents=True, exist_ok=True)
    (cfg.dir_saida / "mvs").mkdir(parents=True, exist_ok=True)
    _executar(comandos_colmap(cfg), executar)
    return cfg.dir_saida / "mvs" / "scene_dense.ply"


__all__ = [
    "ConfigFotogrametria",
    "dependencias_disponiveis",
    "comandos_odm",
    "comandos_colmap",
    "gerar_ortofoto_odm",
    "gerar_reconstrucao_colmap",
]
