"""
Alakoro FiberSense — Fotogrametria para ortofotos de patrimônio (ODM/COLMAP).
Photogrammetry for heritage orthophotos (ODM/COLMAP).

Orquestração EXECUTÁVEL de ferramentas externas open source para gerar a
ortofoto (e a nuvem de pontos 3D, etapa futura de fachadas não planares) a
partir de fotos de drone ou de fachada:

- **OpenDroneMap (ODM)**: pipeline completo (SfM + MVS + geração de
  ortofoto/DSM). Executado via Docker (`opendronemap/odm`), a forma oficial
  de distribuição — é o caminho que produz a ortofoto diretamente;
- **COLMAP + OpenMVS**: reconstrução densa (nuvem de pontos + malha texturizada).
  **Assimetria documentada:** `gera_ortofoto(metodo="colmap")` executa a
  reconstrução densa e encerra com `RuntimeError` orientado — a ortofoto
  propriamente dita sai de `gera_ortofoto_da_malha()` (extensão 3D do
  planejamento: projeta a malha texturizada `scene_dense_mesh_texture.ply` no
  plano PCA próprio, sem Docker). A nuvem densa (`<saida>/mvs/scene_dense.ply`)
  é a base da extensão 3D (ver `docs/planejamento_heritage_ortofotos.md`).

Fluxo da geração (`gera_ortofoto`): valida as fotos (`valida_fotos`, mínimo
fotogramétrico de 3 imagens), escolhe o método (`escolhe_metodo`, respeitando
Docker/COLMAP/OpenMVS instalados), executa as etapas sequencialmente via
`subprocess.run` capturando o log (em falha, o `RuntimeError` inclui o
comando, o código de retorno e as últimas ~20 linhas de stderr/stdout) e
reporta o progresso por callback `(fração 0..1, mensagem PT)`. Ao final,
deriva GSD/CRS do GeoTIFF via GDAL quando instalado (reuse de
`alakoro.heritage.io_ortofoto`).

Os construtores de comando (`comandos_odm` / `comandos_colmap`) continuam
puros e testáveis sem as ferramentas instaladas; a execução valida as
dependências e falha com mensagem em português indicando exatamente o que
instalar.
"""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .io_ortofoto import HAS_GDAL, _gdal_deriva_georreferencia

_MENSAGEM_DOCKER = (
    "OpenDroneMap não encontrado. Instale o Docker e use a imagem "
    "opendronemap/odm (https://github.com/OpenDroneMap/ODM), ou gere a "
    "ortofoto em outro software e informe a imagem + GSD diretamente."
)
_MENSAGEM_COLMAP = (
    "COLMAP não encontrado no PATH. Instale-o com: " "https://colmap.github.io/install.html (ou apt install colmap)."
)
_MENSAGEM_OPENMVS = (
    "OpenMVS não encontrado no PATH. Instale-o com: "
    "https://github.com/cdcseacave/openMVS (necessário para a reconstrução "
    "densa a partir do COLMAP)."
)

# Extensões de imagem aceitas (case-insensitive) na validação fotogramétrica.
_EXTENSOES_FOTOS = (".jpg", ".jpeg", ".tif", ".tiff", ".png")
# Nº mínimo de fotos para SfM confiável (2 imagens não produzem geometria estável).
_MINIMO_FOTOS = 3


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
    texturizar : bool
        Roda também o ``TextureMesh`` (malha texturizada). Por padrão False:
        o objetivo do pipeline COLMAP no Alakoro é a **nuvem densa**
        (``scene_dense.ply``), entrada da extensão 3D. A texturização depende
        do ``ReconstructMesh`` gravar o projeto ``scene_dense_mesh.mvs`` —
        comportamento que varia entre builds do OpenMVS (o binário Linux
        v2.4.0 oficial só grava o PLY da malha); quando o projeto não
        aparece, a etapa é ignorada com aviso e a nuvem densa é entregue.
    """

    dir_fotos: Path
    dir_saida: Path
    gsd_alvo_m_px: Optional[float] = None
    sistema_referencia: Optional[str] = None
    qualidade: str = "medium"
    usar_gpu: bool = False
    texturizar: bool = False
    colmap_bin: Optional[str] = None  # executável alternativo (ex.: build CUDA)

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


def detecta_cuda_no_binario(executavel: str) -> bool:
    """Heurística de suporte CUDA: binário linkado contra `libcudart`.

    Parameters
    ----------
    executavel : str
        Caminho do executável COLMAP (ou nome no PATH).

    Returns
    -------
    bool
        True se o binário existe, é um executável dinâmico e o `ldd` mostra
        `libcudart` entre as bibliotecas linkadas (build com CUDA). O COLMAP
        CPU do Debian também contém *strings* "CUDA" — por isso strings
        genéricas NÃO são usadas (validado em 2026-12-29: a heurística
        anterior produzia falso positivo no binário CPU do apt).
    """
    caminho = shutil.which(executavel) or executavel
    try:
        proc = subprocess.run(["ldd", caminho], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    saida = proc.stdout or ""
    return "libcudart" in saida


def escolhe_binario_colmap(cfg: ConfigFotogrametria) -> Tuple[str, bool]:
    """Escolhe o executável COLMAP, preferindo uma build CUDA quando houver.

    Ordem de preferência: ``cfg.colmap_bin`` (explícito) → ``colmap-cuda`` no
    PATH → ``/usr/local/colmap-cuda/bin/colmap`` (destino convencional da
    build CUDA, fora do PATH para conviver com o ``colmap`` CPU do apt) →
    ``colmap``. O caminho CPU-only atual é preservado quando não há build
    CUDA — a detecção nunca quebra o fluxo existente.

    Parameters
    ----------
    cfg : ConfigFotogrametria
        Configuração (usa ``cfg.colmap_bin`` quando informado).

    Returns
    -------
    (str, bool)
        Executável a usar e True se ele tem suporte CUDA (heurística do
        ``ldd``; ver :func:`detecta_cuda_no_binario`).
    """
    if cfg.colmap_bin:
        return cfg.colmap_bin, detecta_cuda_no_binario(cfg.colmap_bin)
    candidato_path = shutil.which("colmap-cuda")
    if candidato_path and detecta_cuda_no_binario(candidato_path):
        return candidato_path, True
    candidato_padrao = Path("/usr/local/colmap-cuda/bin/colmap")
    if candidato_padrao.is_file() and detecta_cuda_no_binario(str(candidato_padrao)):
        return str(candidato_padrao), True
    return "colmap", detecta_cuda_no_binario("colmap")


def comandos_odm(cfg: ConfigFotogrametria) -> List[List[str]]:
    """Constrói o comando Docker do ODM que gera a ortofoto.

    Saída esperada em ``<dir_saida>/odm_orthophoto/odm_orthophoto.tif``.
    """
    cmd: List[str] = [
        "docker",
        "run",
        "--rm",
        "-v",
        f"{cfg.dir_fotos.resolve()}:/datasets/fotos:ro",
        "-v",
        f"{cfg.dir_saida.resolve()}:/datasets/saida",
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
    undistort → conversão COLMAP→OpenMVS (InterfaceCOLMAP) → MVS denso
    (OpenMVS). A saída fica em ``<dir_saida>/colmap/`` (nuvem esparsa) e
    ``<dir_saida>/mvs/`` (nuvem densa/malha).

    O ``colmap mapper`` exige que ``--output_path`` já exista como diretório
    (a partir do COLMAP 3.9), e o OpenMVS não lê diretamente o formato COLMAP
    — daí a etapa ``InterfaceCOLMAP`` que gera o ``scene.mvs``. O pipeline
    termina no ``ReconstructMesh`` (nuvem densa + malha PLY); o ``TextureMesh``
    só entra com ``cfg.texturizar=True``.

    Quirk do COLMAP ≥ 3.9 (validado em execução real em 2026-12-29): com o
    default ``Mapper.multiple_models=1``, o mapper grava vários modelos em
    ``sparse/0..N`` quando há reinicializações, e o ``sparse/0`` — o único
    consumido pelo undistort — pode sair degenerado (ex.: 4 imagens, 0 pontos
    em cenas quase planares), derrubando o ``InterfaceCOLMAP`` com
    ``std::bad_alloc``. Por isso o mapper roda com ``--Mapper.multiple_models
    0``: reinicializações descartam o modelo ruim e o último bem-sucedido
    permanece em ``sparse/0``.

    Quirks do OpenMVS v2.4.0 (validados em execução real — ver o doc mestre):
    o ``ReconstructMesh`` só grava o projeto ``scene_dense_mesh.mvs`` quando
    ``--archive-type != -1`` (ou o projeto de entrada não é INTERFACE), e com
    ``--archive-type 2`` o ``--pointcloud-file`` deixa de ter default — por
    isso ``--archive-type 2`` **e** ``-p scene_dense.ply`` explícitos. O
    ``TextureMesh`` roda com ``--global-seam-leveling 0 --local-seam-leveling
    0``: o seam leveling colapsa em cenas quase planares (fachadas) e gera
    textura ~99% preta (validado A/B em 2026-12-28); sem ele as emendas de
    vista ficam visíveis, aceitável para o MVP.
    """
    fotos = cfg.dir_fotos.resolve()
    saida = cfg.dir_saida.resolve()
    esparsa = saida / "colmap"
    densa = saida / "mvs"
    binario, cuda = escolhe_binario_colmap(cfg)
    gpu = "1" if (cfg.usar_gpu and cuda) else "0"
    cmds = [
        [
            binario,
            "feature_extractor",
            "--database_path",
            str(esparsa / "database.db"),
            "--image_path",
            str(fotos),
            "--SiftExtraction.use_gpu",
            gpu,
        ],
        [binario, "exhaustive_matcher", "--database_path", str(esparsa / "database.db"), "--SiftMatching.use_gpu", gpu],
        [
            binario,
            "mapper",
            "--database_path",
            str(esparsa / "database.db"),
            "--image_path",
            str(fotos),
            "--output_path",
            str(esparsa / "sparse"),
            # Quirk validado em execução real (2026-12-29): com múltiplos
            # modelos, o mapper grava sparse/0..N e o PRIMEIRO pode ser
            # degenerado (poucas imagens, 0 pontos) — o undistort consome
            # sparse/0 e o InterfaceCOLMAP segue adiante com nuvem vazia
            # (bad_alloc). Modelo único: reinicializações descartam o modelo
            # ruim e o último (bem-sucedido) permanece em sparse/0.
            "--Mapper.multiple_models",
            "0",
        ],
        [
            binario,
            "image_undistorter",
            "--image_path",
            str(fotos),
            "--input_path",
            str(esparsa / "sparse" / "0"),
            "--output_path",
            str(densa),
            "--output_type",
            "COLMAP",
            "--max_image_size",
            "2000",
        ],
        [
            "InterfaceCOLMAP",
            "--working-folder",
            str(densa),
            "--input-file",
            str(densa),
            "--output-file",
            str(densa / "scene.mvs"),
            "--image-folder",
            str(densa / "images"),
        ],
        ["DensifyPointCloud", "--working-folder", str(densa), str(densa / "scene.mvs")],
        # Quirks v2.4.0: sem --archive-type o projeto .mvs não é gravado, e o
        # -p é obrigatório com --archive-type (o default deixa de se aplicar).
        [
            "ReconstructMesh",
            "--working-folder",
            str(densa),
            str(densa / "scene_dense.mvs"),
            "-p",
            str(densa / "scene_dense.ply"),
            "--archive-type",
            "2",
        ],
    ]
    if cfg.texturizar:
        # Seam leveling (global/local) colapsa em cenas planares → textura
        # preta; desligado por padrão no pipeline (validação A/B real).
        cmds.append(
            [
                "TextureMesh",
                "--working-folder",
                str(densa),
                str(densa / "scene_dense_mesh.mvs"),
                "--global-seam-leveling",
                "0",
                "--local-seam-leveling",
                "0",
            ]
        )
    return cmds


def valida_fotos(dir_fotos: str | Path, sistema_referencia: Optional[str] = None) -> List[Path]:
    """Valida o diretório de fotos para a fotogrametria.

    Verifica a existência do diretório e a presença de pelo menos 3 imagens
    (``.jpg``/``.jpeg``/``.tif``/``.tiff``/``.png``, case-insensitive). O
    mínimo fotogramétrico é 3 fotos: 2 imagens com *warning* não produzem
    geometria SfM estável (triangulação degenerada).

    Parameters
    ----------
    dir_fotos : str | Path
        Diretório com as fotos do drone/fachada.
    sistema_referencia : str, opcional
        CRS de saída (ex.: "EPSG:31983"). Quando informado, a mensagem de
        erro orienta sobre o arquivo de pontos de controle ``gcp_list.txt``.

    Returns
    -------
    list of Path
        Fotos válidas, ordenadas por nome.

    Raises
    ------
    ValueError
        Se o diretório não existir ou houver menos de 3 imagens válidas.
    """
    pasta = Path(dir_fotos)
    if not pasta.is_dir():
        raise ValueError(f"diretório de fotos não encontrado: {pasta}")
    fotos = sorted(p for p in pasta.iterdir() if p.is_file() and p.suffix.lower() in _EXTENSOES_FOTOS)
    if len(fotos) < _MINIMO_FOTOS:
        dica_gcp = ""
        if sistema_referencia:
            dica_gcp = (
                f" Como sistema_referencia='{sistema_referencia}' foi informado, nomeie o "
                "arquivo de pontos de controle como gcp_list.txt na raiz do diretório "
                "de fotos (formato ODM: easting northing height lat lon alt img_name)."
            )
        raise ValueError(
            f"são necessárias pelo menos {_MINIMO_FOTOS} fotos "
            f"({'/'.join(_EXTENSOES_FOTOS)}) para uma reconstrução fotogramétrica "
            f"confiável (SfM); encontradas {len(fotos)} em '{pasta}'. Duas imagens "
            f"não produzem geometria SfM estável.{dica_gcp}"
        )
    return fotos


def escolhe_metodo(preferencia: str = "auto") -> str:
    """Escolhe o método de geração conforme as dependências instaladas.

    Parameters
    ----------
    preferencia : str
        "auto" (padrão) → "odm" quando o Docker está disponível, senão
        "colmap"; "odm"/"colmap" exigem as respectivas dependências.

    Returns
    -------
    str
        "odm" ou "colmap".

    Raises
    ------
    ValueError
        Se a preferência for desconhecida.
    RuntimeError
        Se a preferência exigir ferramentas ausentes — a mensagem diz
        exatamente o que instalar (Docker/ODM ou COLMAP/OpenMVS).
    """
    if preferencia not in ("auto", "odm", "colmap"):
        raise ValueError("preferencia deve ser 'auto', 'odm' ou 'colmap'")
    deps = dependencias_disponiveis()
    if preferencia == "auto":
        return "odm" if deps["docker"] else "colmap"
    if preferencia == "odm":
        if not deps["docker"]:
            raise RuntimeError(_MENSAGEM_DOCKER)
        return "odm"
    faltantes = [nome for nome, ok in (("colmap", deps["colmap"]), ("openmvs", deps["openmvs"])) if not ok]
    if faltantes:
        mensagens = {
            "colmap": _MENSAGEM_COLMAP,
            "openmvs": _MENSAGEM_OPENMVS,
        }
        raise RuntimeError(
            "método 'colmap' indisponível (faltando: "
            + ", ".join(faltantes)
            + "). "
            + " ".join(mensagens[n] for n in faltantes)
        )
    return "colmap"


def _ultimas_linhas_log(exc: subprocess.CalledProcessError, n_linhas: int = 20) -> str:
    """Extrai as últimas `n_linhas` de stderr (ou stdout) para o relatório de falha."""
    saida = (exc.stderr or "").strip() or (exc.stdout or "").strip()
    if not saida:
        return "(sem saída capturada)"
    linhas = saida.splitlines()[-n_linhas:]
    trecho = "\n".join(linhas)
    return trecho[-1500:]


def _executar_etapas(
    cmds: List[List[str]],
    progresso: Optional[Callable[[float, str], None]],
    descricao: str,
) -> None:
    """Executa as etapas sequencialmente, reportando progresso e falhas com log.

    Raises
    ------
    RuntimeError
        Em `subprocess.CalledProcessError`, incluindo o comando, o código de
        retorno e as últimas ~20 linhas de stderr/stdout (truncadas).
    """
    total = len(cmds)
    for i, cmd in enumerate(cmds):
        if progresso is not None:
            progresso(i / total, f"{descricao} — etapa {i + 1}/{total}: {' '.join(cmd[:3])}")
        try:
            subprocess.run(cmd, check=True, capture_output=True, text=True)
        except subprocess.CalledProcessError as exc:
            comando = " ".join(cmd)
            raise RuntimeError(
                f"falha ao executar '{comando}' (código de retorno {exc.returncode}). "
                f"Últimas linhas do log:\n{_ultimas_linhas_log(exc)}"
            ) from exc


def gera_ortofoto(
    cfg: ConfigFotogrametria,
    metodo: str = "auto",
    progresso: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Gera a ortofoto a partir das fotos (ODM via Docker), ou a reconstrução
    densa (COLMAP + OpenMVS) quando só este estiver disponível.

    Parameters
    ----------
    cfg : ConfigFotogrametria
        Diretórios de fotos/saída, GSD alvo [m/px], CRS, qualidade e GPU.
    metodo : str
        "auto" (padrão), "odm" ou "colmap" (ver `escolhe_metodo`).
    progresso : callable, opcional
        ``progresso(fracao, mensagem)`` com ``fracao`` em [0, 1] — chamado
        antes de cada etapa e ao final (mensagens em português).

    Returns
    -------
    dict
        ``caminho_ortofoto`` (Path), ``gsd_m_px`` (float [m/px] derivado do
        GeoTIFF via GDAL, ou None), ``crs`` (str tipo "EPSG:31983", ou None),
        ``metodo`` ("odm") e ``n_fotos`` (int).

    Raises
    ------
    ValueError
        Diretório de fotos inválido ou com menos de 3 imagens.
    RuntimeError
        Dependências ausentes (mensagem orientando a instalação), falha em
        alguma etapa (com comando, código de retorno e log) — ou, no método
        "colmap", conclusão da reconstrução densa SEM ortofoto (assimetria
        documentada: a ortofoto exige ODM/Docker ou exportação externa).

    Notes
    -----
    Sem GDAL instalado, ``gsd_m_px`` e ``crs`` vêm como None e o chamador
    deve solicitar o GSD ao usuário (é o que a GUI faz).
    """
    fotos = valida_fotos(cfg.dir_fotos, cfg.sistema_referencia)
    metodo_efetivo = escolhe_metodo(metodo)
    cfg.dir_saida.mkdir(parents=True, exist_ok=True)
    if progresso is not None:
        progresso(0.0, f"{len(fotos)} fotos válidas — método {metodo_efetivo.upper()}")

    if metodo_efetivo == "odm":
        _executar_etapas(comandos_odm(cfg), progresso, "OpenDroneMap")
        candidatos = [
            cfg.dir_saida / "odm_orthophoto" / "odm_orthophoto.tif",
            cfg.dir_saida / "odm_orthophoto" / "odm_orthophoto.png",
        ]
        ortofoto = next((c for c in candidatos if c.exists()), None)
        if ortofoto is None:
            raise RuntimeError(
                "ODM concluiu sem gerar a ortofoto esperada; verifique o log acima. "
                f"Caminhos conferidos: {'; '.join(str(c) for c in candidatos)}"
            )
        gsd, crs = (None, None)
        if HAS_GDAL:
            gsd, crs = _gdal_deriva_georreferencia(ortofoto)
        if progresso is not None:
            progresso(1.0, f"Ortofoto pronta: {ortofoto.name}")
        return {
            "caminho_ortofoto": ortofoto,
            "gsd_m_px": gsd,
            "crs": crs,
            "metodo": "odm",
            "n_fotos": len(fotos),
        }

    # COLMAP + OpenMVS: reconstrução densa (nuvem de pontos + malha texturizada).
    # Não gera ortofoto aqui — use gera_ortofoto_da_malha() após texturizar.
    _executar_etapas(comandos_colmap(cfg), progresso, "COLMAP + OpenMVS")
    nuvem = cfg.dir_saida / "mvs" / "scene_dense.ply"
    raise RuntimeError(
        f"reconstrução densa concluída em '{nuvem}', mas COLMAP+OpenMVS não gera "
        "ortofoto sozinho. Para obter a ortofoto: (1) instale o Docker e use o "
        "método 'odm' (ODM/OpenDroneMap); ou (2) rode a reconstrução com "
        "texturizar=True e projete a malha texturizada com "
        "gera_ortofoto_da_malha() — caminho sem Docker da extensão 3D "
        "(scene_dense_mesh_texture.ply → ortofoto no plano PCA próprio). "
        "Na GUI do planejamento heritage, o caminho (2) já está integrado: "
        "escolha o método 'malha' (ortofoto da malha, sem Docker)."
    )


def gera_ortofoto_da_malha(
    cfg: ConfigFotogrametria,
    resolucao_m_px: float = 0.02,
    progresso: Optional[Callable[[float, str], None]] = None,
) -> Dict[str, Any]:
    """Gera a ortofoto projetando a malha texturizada do OpenMVS (sem Docker).

    Caminho COLMAP+OpenMVS completo de ortofoto **sem ODM/Docker**: consome o
    ``scene_dense_mesh_texture.ply`` (+ atlas PNG) produzido pelo pipeline com
    ``texturizar=True`` e renderiza a projeção ortográfica no plano PCA da
    malha (z-buffer; partes não planares como tornos saíem corretas). A
    projeção é própria porque a flag ``--orthographic-image-resolution`` do
    ``TextureMesh`` é top-down (pensada para terreno de drone) e segfaulta no
    binário Linux v2.4.0 com fachadas — ver `alakoro/heritage/ortofoto.py`.

    Parameters
    ----------
    cfg : ConfigFotogrametria
        Usa ``cfg.dir_saida/mvs/`` (saída padrão do `comandos_colmap`).
    resolucao_m_px : float
        Resolução da ortofoto [m/pixel] (> 0).
    progresso : callable, opcional
        ``progresso(fracao, mensagem)`` em [0, 1] (mensagens em português).

    Returns
    -------
    dict
        ``caminho_ortofoto`` (Path do PNG), ``gsd_m_px`` (float [m/px]),
        ``crs`` (None — coordenadas locais do modelo SfM), ``metodo``
        ("colmap-malha") e ``transformacao`` (mapeamento pixel ↔ uv [m]).

    Raises
    ------
    RuntimeError
        Se a malha texturizada não existir — a mensagem orienta rodar a
        reconstrução com ``texturizar=True``.
    ValueError
        Se a resolução for inválida ou a malha/atlas estiverem corrompidos.
    """
    densa = Path(cfg.dir_saida) / "mvs"
    malha = densa / "scene_dense_mesh_texture.ply"
    if not malha.is_file():
        raise RuntimeError(
            f"malha texturizada não encontrada em '{malha}'. Rode primeiro a "
            "reconstrução densa com texturizar=True "
            "(gerar_reconstrucao_colmap(cfg, executar=True) com cfg.texturizar=True, "
            "ou gera_ortofoto(cfg, metodo='colmap') com a mesma flag) — o "
            "TextureMesh produz o scene_dense_mesh_texture.ply consumido aqui."
        )
    if progresso is not None:
        progresso(0.2, f"Carregando malha texturizada: {malha.name}")
    from .ortofoto import gera_ortofoto_da_malha as _projeta

    resultado = _projeta(malha, resolucao_m_px=resolucao_m_px)
    if progresso is not None:
        progresso(0.8, "Rasterizando projeção ortográfica no plano PCA")
    from PIL import Image

    saida = densa / "ortofoto_da_malha.png"
    Image.fromarray(resultado["imagem"]).save(saida)
    if progresso is not None:
        progresso(1.0, f"Ortofoto da malha pronta: {saida.name}")
    return {
        "caminho_ortofoto": saida,
        "gsd_m_px": float(resolucao_m_px),
        "crs": None,
        "metodo": "colmap-malha",
        "transformacao": resultado["transformacao"],
    }


def gerar_ortofoto_odm(cfg: ConfigFotogrametria, executar: bool = True) -> Path:
    """[DEPRECADO] Use :func:`gera_ortofoto` com ``metodo="odm"``.

    Mantido para compatibilidade com versões anteriores do módulo.

    Parameters
    ----------
    cfg : ConfigFotogrametria
        Fotos, saída, GSD alvo [m/px] e CRS.
    executar : bool
        Se False, apenas valida as dependências (dry-run; a impressão do
        comando agora é feita diretamente com :func:`comandos_odm`).

    Returns
    -------
    Path
        ``<dir_saida>/odm_orthophoto/odm_orthophoto.tif`` (ou ``.png``).

    Raises
    ------
    RuntimeError
        Se o Docker não estiver disponível (e executar=True).
    """
    if executar and not dependencias_disponiveis()["docker"]:
        raise RuntimeError(_MENSAGEM_DOCKER)
    if not executar:
        cfg.dir_saida.mkdir(parents=True, exist_ok=True)
        for cmd in comandos_odm(cfg):
            print(" ".join(cmd))
        return cfg.dir_saida / "odm_orthophoto" / "odm_orthophoto.tif"
    return gera_ortofoto(cfg, metodo="odm")["caminho_ortofoto"]


def gerar_reconstrucao_colmap(cfg: ConfigFotogrametria, executar: bool = True) -> Path:
    """[DEPRECADO] Geração executável orientada em :func:`gera_ortofoto`.

    Mantido para compatibilidade: executa a reconstrução densa COLMAP+OpenMVS
    (sem ortofoto — ver a assimetria documentada no docstring do módulo).

    Parameters
    ----------
    cfg : ConfigFotogrametria
        Fotos e diretórios de saída.
    executar : bool
        Se False, apenas valida as dependências e imprime os comandos.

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
        # O `colmap mapper` exige que o --output_path já exista (COLMAP ≥ 3.9).
        (cfg.dir_saida / "colmap" / "sparse").mkdir(parents=True, exist_ok=True)
        (cfg.dir_saida / "mvs").mkdir(parents=True, exist_ok=True)
        _executar_etapas(comandos_colmap(cfg), None, "COLMAP + OpenMVS")
        nuvem = cfg.dir_saida / "mvs" / "scene_dense.ply"
        if not nuvem.is_file():
            raise RuntimeError(
                f"reconstrução densa concluída, mas a nuvem não foi encontrada em "
                f"{nuvem} — verifique o log do DensifyPointCloud acima."
            )
        if cfg.texturizar and not (cfg.dir_saida / "mvs" / "scene_dense_mesh_texture.ply").is_file():
            # Nosso comando do ReconstructMesh força o save do projeto via
            # --archive-type 2; este aviso cobre builds/versões diferentes do
            # OpenMVS em que o save falhe — a nuvem densa já está entregue.
            import warnings

            warnings.warn(
                "OpenMVS não entregou scene_dense_mesh_texture.ply; "
                "texturização indisponível (o save do projeto .mvs depende do "
                "build — ver os quirks de --archive-type em comandos_colmap). "
                "Nuvem densa entregue normalmente.",
                stacklevel=2,
            )
        return nuvem
    cfg.dir_saida.mkdir(parents=True, exist_ok=True)
    for cmd in comandos_colmap(cfg):
        print(" ".join(cmd))
    return cfg.dir_saida / "mvs" / "scene_dense.ply"


__all__ = [
    "ConfigFotogrametria",
    "dependencias_disponiveis",
    "valida_fotos",
    "escolhe_metodo",
    "gera_ortofoto",
    "comandos_odm",
    "comandos_colmap",
    "gerar_ortofoto_odm",
    "gerar_reconstrucao_colmap",
]
