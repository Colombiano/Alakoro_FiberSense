"""
Alakoro FiberSense — Nuvem de pontos 3D para o heritage planning.
Point clouds for heritage planning (3D extension, MVP).

Estratégia do MVP 3D — "achatar para planejar, reerguer para instalar":

1. **Achatar:** o melhor plano local é ajustado por PCA (`ajusta_plano`) e a
   nuvem é projetada nele (`projeta_para_plano`), gerando uma imagem de
   profundidade/densidade (`imagem_de_profundidade`) com resolução em [m/px] —
   a "ortofoto" geométrica da fachada;
2. **Planejar (2D):** a imagem projetada alimenta o pipeline 2D existente
   (`combina_criticidade` + `planejar_instalacao` — roteador C++20 sem
   mudanças). **Semântica honesta do MVP:** sem cor/fotos, a "fissura" é um
   *proxy geométrico* — gradiente alto de profundidade indica ressalto,
   descontinuidade ou desagregação da superfície, não trinca de argamassa;
3. **Reerguer:** `cola_na_superficie` retro-projeta a rota 2D nos pontos 3D
   mais próximos (vizinho mais próximo no plano), produzindo a polilinha 3D
   que cola no relevo real (subidas/descidas em tornos) para exportação
   GeoJSON-Z e cenário Lua MSE com `profundidade_posicoes`.

Pressuposto do MVP (CL-15): a nuvem representa UMA fachada ~plana (torre,
abside, pano de muro). Nuvem volumétrica demais (fração de variância fora do
plano > 30% em `ajusta_plano`) deve ser recortada antes do planejamento —
`planeja_fibra_3d` rejeita com `RuntimeError` orientado.

Limitações do parser PLY (`carrega_ply`): NÃO é um parser geral — aceita
apenas o elemento `vertex` (x, y, z obrigatórios; opcionais red/green/blue,
Limitações do parser PLY (`carrega_ply`): NÃO é um parser geral — aceita apenas o
elemento `vertex` nos formatos `ascii` e `binary_little_endian`, extraindo as
propriedades suportadas (x, y, z obrigatórios; opcionais red/green/blue,
nx/ny/nz). O parser é **schema-driven**: demais propriedades declaradas no
header — scalars extras (ex.: `confidence`) e list properties (ex.:
`view_indices`/`view_weights` do OpenMVS v2.4, visibilidade por câmera) — são
toleradas e consumidas/puladas corretamente nos dois formatos (CL-15).
Recusadas com mensagem em português: `binary_big_endian`, elementos além de
`vertex` (faces etc.), x/y/z ausentes ou do tipo `list` e tipos desconhecidos.
Para nuvens em outros formatos (LAS/LAZ, E57) use a futura integração PDAL.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.spatial import cKDTree

# Mínimo de pontos para uma "nuvem densa" utilizável (guia de recusa CL-01).
_MINIMO_PONTOS_NUVEM = 100

# Tipos de propriedade PLY → (código struct, nº de bytes) para little-endian.
_TIPOS_PLY = {
    "char": ("b", 1),
    "int8": ("b", 1),
    "uchar": ("B", 1),
    "uint8": ("B", 1),
    "short": ("h", 2),
    "int16": ("h", 2),
    "ushort": ("H", 2),
    "uint16": ("H", 2),
    "int": ("i", 4),
    "int32": ("i", 4),
    "uint": ("I", 4),
    "uint32": ("I", 4),
    "float": ("f", 4),
    "float32": ("f", 4),
    "double": ("d", 8),
    "float64": ("d", 8),
}

_MENSAGEM_PLY_LIMITADO = (
    "formato PLY não suportado por este MVP: suportado apenas o elemento "
    "'vertex' nos formatos 'ascii' e 'binary_little_endian' (recusado: {motivo}). "
    "Converta a nuvem para PLY ascii/little-endian sem faces (ex.: OpenMVS, "
    "CloudCompare, PDAL)."
)

# Slots extraídos do elemento vertex (ordem canônica da saída).
_SLOTS_SUPORTADOS = ("x", "y", "z", "red", "green", "blue", "nx", "ny", "nz")
# Alias curtos aceitos como alternativa aos nomes canônicos de cor.
_ALIAS_CORES = {"r": "red", "g": "green", "b": "blue"}


def _canon(nome: str) -> str:
    """Nome canônico de uma propriedade ('r' → 'red')."""
    return _ALIAS_CORES.get(nome, nome)


def _parse_header(arquivo) -> Tuple[str, List[Dict[str, Any]], int]:
    """Lê o header PLY até 'end_header'.

    Returns
    -------
    (formato, propriedades, n_vertices)
        Cada propriedade do elemento ``vertex`` é um dict — scalar:
        ``{"nome", "tipo", "is_list": False}``; list:
        ``{"nome", "count_tipo", "item_tipo", "is_list": True}``. Propriedades
        fora do conjunto suportado (ex.: ``view_indices`` do OpenMVS) são
        toleradas e consumidas/puladas na leitura dos dados.
    """
    primeira = arquivo.readline()
    if not primeira.startswith(b"ply"):
        raise ValueError("arquivo não é PLY (falta a assinatura 'ply' no início)")
    formato = None
    n_vertices = None
    propriedades: List[Dict[str, Any]] = []
    em_vertex = False
    for linha_bruta in arquivo:
        linha = linha_bruta.decode("ascii", errors="replace").strip()
        if linha == "end_header":
            break
        if not linha or linha.startswith("comment") or linha.startswith("obj_info"):
            continue
        tokens = linha.split()
        if tokens[0] == "format":
            formato = tokens[1]
        elif tokens[0] == "element":
            em_vertex = tokens[1] == "vertex"
            if em_vertex:
                n_vertices = int(tokens[2])
            else:
                raise ValueError(
                    _MENSAGEM_PLY_LIMITADO.format(
                        motivo=f"elemento '{tokens[1]}' presente (somente 'vertex' é suportado)"
                    )
                )
        elif tokens[0] == "property" and em_vertex:
            if tokens[1] == "list":
                count_tipo, item_tipo, nome = tokens[2], tokens[3], tokens[4]
                for rotulo, tipo in (("count", count_tipo), ("item", item_tipo)):
                    if tipo not in _TIPOS_PLY:
                        raise ValueError(
                            _MENSAGEM_PLY_LIMITADO.format(
                                motivo=f"tipo '{tipo}' desconhecido na list '{nome}' ({rotulo})"
                            )
                        )
                propriedades.append(
                    {
                        "nome": nome,
                        "is_list": True,
                        "count_tipo": count_tipo,
                        "item_tipo": item_tipo,
                    }
                )
            else:
                tipo, nome = tokens[1], tokens[2]
                if tipo not in _TIPOS_PLY:
                    raise ValueError(_MENSAGEM_PLY_LIMITADO.format(motivo=f"tipo '{tipo}'"))
                propriedades.append({"nome": nome, "tipo": tipo, "is_list": False})
    else:
        raise ValueError("PLY malformado: 'end_header' não encontrado")
    if formato is None or n_vertices is None:
        raise ValueError("PLY malformado: faltam 'format' ou 'element vertex' no header")
    if formato not in ("ascii", "binary_little_endian"):
        raise ValueError(_MENSAGEM_PLY_LIMITADO.format(motivo=f"formato '{formato}'"))

    por_nome: Dict[str, Dict[str, Any]] = {}
    for prop in propriedades:
        por_nome.setdefault(prop["nome"], prop)
    for obrigatorio in ("x", "y", "z"):
        if obrigatorio not in por_nome:
            raise ValueError(
                _MENSAGEM_PLY_LIMITADO.format(motivo=f"propriedade '{obrigatorio}' ausente no elemento vertex")
            )
        if por_nome[obrigatorio]["is_list"]:
            raise ValueError(
                _MENSAGEM_PLY_LIMITADO.format(motivo=f"coordenada '{obrigatorio}' não pode ser do tipo 'list'")
            )
    return formato, propriedades, n_vertices


def carrega_ply(caminho: Union[str, Path]) -> Dict[str, Any]:
    """Carrega uma nuvem de pontos PLY (ascii ou binary_little_endian).

    Parameters
    ----------
    caminho : str | Path
        Arquivo ``.ply`` com o elemento ``vertex``. São extraídas as
        propriedades suportadas — obrigatórias ``x``, ``y``, ``z`` [m] (aceitos
        em qualquer tipo numérico: int/uint/float/double, convertidos para
        float); opcionais ``red``/``green``/``blue`` (ou alias ``r``/``g``/``b``)
        e ``nx``/``ny``/``nz``. Demais propriedades declaradas no header —
        scalars (ex.: ``confidence``) e **lists** (ex.: ``view_indices`` e
        ``view_weights`` do OpenMVS v2.4) — são toleradas e consumidas/puladas
        corretamente em ambos os formatos (CL-15: convenção documentada).

    Returns
    -------
    dict
        ``pontos`` ((N, 3) float [m]), ``cores`` ((N, 3) uint8 0–255, ou
        None) e ``normais`` ((N, 3) float, ou None).

    Raises
    ------
    ValueError
        Arquivo inexistente/malformado, formato não suportado
        (``binary_big_endian`` ou desconhecido), elementos além de ``vertex``
        (faces etc.), ``x``/``y``/``z`` ausentes ou do tipo ``list``, tipo
        desconhecido em alguma propriedade, ou nuvem esparsa demais (< 100
        pontos — recusa orientada: nuvem densa necessária para o plano PCA).
    """
    caminho = Path(caminho)
    if not caminho.is_file():
        raise ValueError(f"arquivo de nuvem não encontrado: {caminho}")
    with caminho.open("rb") as arquivo:
        formato, propriedades, n_vertices = _parse_header(arquivo)

        # Slot de cada propriedade suportada (ordem canônica da saída).
        colunas: Dict[str, int] = {}
        for prop in propriedades:
            nome = _canon(prop["nome"])
            if nome in _SLOTS_SUPORTADOS and nome not in colunas:
                colunas[nome] = len(colunas)
        n_cols = len(colunas)
        tem_list = any(p["is_list"] for p in propriedades)

        if formato == "ascii":
            dados = np.empty((n_vertices, n_cols), dtype=float)
            for i in range(n_vertices):
                tokens = arquivo.readline().decode("ascii", errors="replace").split()
                cursor = 0
                for prop in propriedades:
                    if prop["is_list"]:
                        if cursor >= len(tokens):
                            raise ValueError(f"PLY malformado: linha {i + 1} truncada na list " f"'{prop['nome']}'")
                        count = int(tokens[cursor])
                        cursor += 1 + count
                    else:
                        if cursor >= len(tokens):
                            raise ValueError(f"PLY malformado: linha {i + 1} truncada em " f"'{prop['nome']}'")
                        nome = _canon(prop["nome"])
                        if nome in colunas:
                            dados[i, colunas[nome]] = float(tokens[cursor])
                        cursor += 1
        else:  # binary_little_endian
            if not tem_list:
                # Caminho vetorizado: registro de tamanho fixo, unpack em bloco.
                codigos = "".join(_TIPOS_PLY[p["tipo"]][0] for p in propriedades)
                nbytes = sum(_TIPOS_PLY[p["tipo"]][1] for p in propriedades)
                buffer = arquivo.read(nbytes * n_vertices)
                if len(buffer) < nbytes * n_vertices:
                    raise ValueError("PLY malformado: dados binários truncados")
                brutos = np.array(struct.unpack("<" + codigos * n_vertices, buffer)).reshape(
                    n_vertices, len(propriedades)
                )
                indice_header = {_canon(p["nome"]): k for k, p in enumerate(propriedades)}
                dados = brutos[:, [indice_header[n] for n in colunas]]
            else:
                # Caminho com list properties: consumir registro a registro.
                dados = np.empty((n_vertices, n_cols), dtype=float)
                plano = []
                for prop in propriedades:
                    if prop["is_list"]:
                        plano.append(
                            (
                                True,
                                None,
                                None,
                                _TIPOS_PLY[prop["count_tipo"]],
                                _TIPOS_PLY[prop["item_tipo"]],
                            )
                        )
                    else:
                        plano.append(
                            (
                                False,
                                _canon(prop["nome"]),
                                _TIPOS_PLY[prop["tipo"]],
                                None,
                                None,
                            )
                        )
                for i in range(n_vertices):
                    for is_list, alvo, info, count_info, item_info in plano:
                        if is_list:
                            bloco = arquivo.read(count_info[1])
                            if len(bloco) < count_info[1]:
                                raise ValueError("PLY malformado: dados binários truncados " f"(vertex {i})")
                            count = struct.unpack("<" + count_info[0], bloco)[0]
                            arquivo.seek(count * item_info[1], 1)  # pula os itens
                        else:
                            bloco = arquivo.read(info[1])
                            if len(bloco) < info[1]:
                                raise ValueError("PLY malformado: dados binários truncados " f"(vertex {i})")
                            if alvo in colunas:
                                dados[i, colunas[alvo]] = float(struct.unpack("<" + info[0], bloco)[0])

    if n_vertices < _MINIMO_PONTOS_NUVEM:
        raise ValueError(
            f"nuvem densa esparsa demais ({n_vertices} pontos < {_MINIMO_PONTOS_NUVEM}); "
            "o ajuste de plano PCA exige uma nuvem mais densa — gere com OpenMVS/ODM "
            "ou reduza a resolução de decimação da reconstrução"
        )

    pontos = dados[:, [colunas["x"], colunas["y"], colunas["z"]]].astype(float)
    if not np.all(np.isfinite(pontos)):
        raise ValueError("nuvem contém coordenadas não finitas (NaN/inf)")

    cores = None
    if "red" in colunas:
        faltantes = [n for n in ("green", "blue") if n not in colunas]
        if faltantes:
            raise ValueError(
                _MENSAGEM_PLY_LIMITADO.format(motivo=f"canal(es) de cor ausente(s): {', '.join(faltantes)}")
            )
        cores = dados[:, [colunas["red"], colunas["green"], colunas["blue"]]]
        if float(cores.max()) <= 1.0:  # cores float 0..1 → uint8
            cores = np.clip(cores * 255.0, 0, 255).astype(np.uint8)
        else:
            cores = np.clip(cores, 0, 255).astype(np.uint8)
    normais = None
    if all(n in colunas for n in ("nx", "ny", "nz")):
        normais = dados[:, [colunas["nx"], colunas["ny"], colunas["nz"]]].astype(float)

    return {"pontos": pontos, "cores": cores, "normais": normais, "n_pontos": int(n_vertices)}


def grava_ply(
    caminho: Union[str, Path],
    pontos: np.ndarray,
    cores: Optional[np.ndarray] = None,
    normais: Optional[np.ndarray] = None,
) -> Path:
    """Grava uma nuvem de pontos em PLY ascii (x, y, z [m] + opcionais rgb/normais).

    Parameters
    ----------
    caminho : str | Path
        Destino do arquivo ``.ply``.
    pontos : np.ndarray
        Pontos (N, 3) [m], finitos (guard CL-01).
    cores : np.ndarray, opcional
        Cores (N, 3) em 0–255 (uint8 ou float).
    normais : np.ndarray, opcional
        Normais (N, 3) unitárias aproximadas.

    Returns
    -------
    Path
        Caminho gravado.
    """
    pontos = np.asarray(pontos, dtype=float)
    if pontos.ndim != 2 or pontos.shape[1] != 3 or len(pontos) == 0:
        raise ValueError("pontos deve ter shape (N>=1, 3)")
    if not np.all(np.isfinite(pontos)):
        raise ValueError("pontos contém valores não finitos (NaN/inf)")
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)

    linhas_header = [
        "ply",
        "format ascii 1.0",
        "comment Alakoro FiberSense - heritage (grava_ply)",
        f"element vertex {len(pontos)}",
        "property float x",
        "property float y",
        "property float z",
    ]
    tem_cores = cores is not None
    tem_normais = normais is not None
    if tem_cores:
        linhas_header += ["property uchar red", "property uchar green", "property uchar blue"]
    if tem_normais:
        linhas_header += ["property float nx", "property float ny", "property float nz"]
    linhas_header.append("end_header")

    cores_u8 = np.clip(np.asarray(cores, dtype=float), 0, 255).astype(np.uint8) if tem_cores else None
    if tem_cores and cores_u8.shape != (len(pontos), 3):
        raise ValueError("cores deve ter shape (N, 3)")
    if tem_normais and np.asarray(normais).shape != (len(pontos), 3):
        raise ValueError("normais deve ter shape (N, 3)")

    with caminho.open("w", encoding="ascii") as arquivo:
        arquivo.write("\n".join(linhas_header) + "\n")
        for i, ponto in enumerate(pontos):
            valores = [f"{ponto[0]:.6f}", f"{ponto[1]:.6f}", f"{ponto[2]:.6f}"]
            if tem_cores:
                valores += [str(int(v)) for v in cores_u8[i]]
            if tem_normais:
                valores += [f"{v:.4f}" for v in np.asarray(normais, dtype=float)[i]]
            arquivo.write(" ".join(valores) + "\n")
    return caminho


def voxeliza(pontos: np.ndarray, resolucao_m: float) -> np.ndarray:
    """Reduz a nuvem por grade voxel: mantém, por voxel ocupado, o ponto mais
    próximo do centróide (preserva xyz e eventuais colunas extras, ex.: rgb).

    Parameters
    ----------
    pontos : np.ndarray
        Pontos (N, >= 3) [m]; colunas além de xyz (ex.: cores) são carregadas.
    resolucao_m : float
        Lado do voxel [m] (> 0).

    Returns
    -------
    np.ndarray
        Pontos voxelizados (M, >= 3), M <= N, ordenados por índice de voxel.
    """
    pontos = np.asarray(pontos, dtype=float)
    if pontos.ndim != 2 or pontos.shape[1] < 3 or len(pontos) == 0:
        raise ValueError("pontos deve ter shape (N>=1, >=3)")
    if not np.isfinite(resolucao_m) or resolucao_m <= 0.0:
        raise ValueError("resolucao_m deve ser finita e > 0 [m]")
    chaves = np.floor(pontos[:, :3] / resolucao_m).astype(np.int64)
    _, inversos = np.unique(chaves, axis=0, return_inverse=True)
    # Vetorizado: centróide por voxel (np.add.at), depois o ponto mais próximo
    # de cada centróide via ordenação lexsort por (rótulo, distância) — O(N log N).
    n_voxels = int(inversos.max()) + 1
    somas = np.zeros((n_voxels, 3), dtype=float)
    np.add.at(somas, inversos, pontos[:, :3])
    contagens = np.bincount(inversos).astype(float)
    centroides = somas / np.maximum(contagens[:, None], 1.0)
    distancias = np.linalg.norm(pontos[:, :3] - centroides[inversos], axis=1)
    ordem = np.lexsort((distancias, inversos))
    inversos_ordenados = inversos[ordem]
    primeiros = np.flatnonzero(np.diff(np.concatenate(([-1], inversos_ordenados))) != 0)
    return pontos[ordem[primeiros]]


def ajusta_plano(pontos: np.ndarray, minimo_pontos: int = _MINIMO_PONTOS_NUVEM) -> Dict[str, Any]:
    """Ajusta o melhor plano local da nuvem por PCA.

    Parameters
    ----------
    pontos : np.ndarray
        Pontos (N, 3) [m], N >= ``minimo_pontos`` (guard CL-01).
    minimo_pontos : int
        Mínimo de pontos exigido [adimensional]. Padrão 100 (nuvens densas);
        malhas usam 3 (PCA precisa de ao menos 3 pontos não colineares).

    Returns
    -------
    dict
        ``centroide`` ((3,) [m]), ``normal`` ((3,) unitária — autovetor do
        MENOR autovalor, com z >= 0), ``u``/``v`` (base do plano, autovetores
        dos maiores autovalores), ``autovalores`` ((3,) decrescentes),
        ``explica_variancia`` (dict com ``fora_do_plano`` = fração w3/Σw e
        ``plano`` = (w1+w2)/Σw) e ``n_pontos``.

    Notes
    -----
    Pressuposto do MVP: fachada ~plana. ``explica_variancia['fora_do_plano']``
    > 0.30 indica nuvem volumétrica — recorte a fachada antes de planejar
    (`planeja_fibra_3d` rejeita nesse caso).
    """
    pontos = np.asarray(pontos, dtype=float)
    if minimo_pontos < 3:
        raise ValueError("minimo_pontos deve ser >= 3 (PCA exige não colinearidade)")
    if pontos.ndim != 2 or pontos.shape[1] != 3 or len(pontos) < minimo_pontos:
        raise ValueError(f"nuvem densa esparsa demais ({len(pontos)} pontos < {minimo_pontos})")
    if not np.all(np.isfinite(pontos)):
        raise ValueError("pontos contém valores não finitos (NaN/inf)")
    centroide = pontos.mean(axis=0)
    centralizados = pontos - centroide
    covariancia = (centralizados.T @ centralizados) / max(len(pontos) - 1, 1)
    autovalores, autovetores = np.linalg.eigh(covariancia)
    ordem = np.argsort(autovalores)[::-1]  # decrescente
    autovalores = autovalores[ordem]
    autovetores = autovetores[:, ordem]
    u, v, normal = autovetores[:, 0], autovetores[:, 1], autovetores[:, 2]
    # Convenções de sinal (autovetores vêm com sinal arbitrário do eigh):
    # normal "para fora" (z >= 0) e u com x >= 0 — o sistema (u, v) fica
    # alinhado ao da fachada (aumenta x → aumenta u). u e v flipam juntos
    # para preservar a mão direita (u × v = normal).
    if normal[2] < 0.0:
        normal = -normal
        v = -v
    if u[0] < 0.0 or (u[0] == 0.0 and u[1] < 0.0):
        u = -u
        v = -v
    soma = float(autovalores.sum())
    fora = float(autovalores[2] / soma) if soma > 0.0 else 0.0
    return {
        "centroide": centroide,
        "normal": normal,
        "u": u,
        "v": v,
        "autovalores": autovalores,
        "explica_variancia": {"fora_do_plano": fora, "plano": 1.0 - fora},
        "n_pontos": int(len(pontos)),
    }


def projeta_para_plano(pontos: np.ndarray, plano: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Projeta pontos no plano: coordenadas (u, v) [m] + profundidade [m].

    A profundidade é a distância ao longo da normal (positiva do lado para o
    qual a normal aponta, i.e. "para fora" da fachada por convenção).
    """
    pontos = np.asarray(pontos, dtype=float)
    relativo = pontos - np.asarray(plano["centroide"], dtype=float)
    uv = np.column_stack(
        [
            relativo @ np.asarray(plano["u"], dtype=float),
            relativo @ np.asarray(plano["v"], dtype=float),
        ]
    )
    profundidade = relativo @ np.asarray(plano["normal"], dtype=float)
    return uv, profundidade


def retro_projeta(
    uv: np.ndarray,
    plano: Dict[str, Any],
    profundidade: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Retro-projeta coordenadas (u, v) [m] para o espaço 3D [m].

    Sem ``profundidade``, os pontos caem no plano; para colar na superfície
    real (torres, ondulações), use `cola_na_superficie` (vizinho mais próximo
    na nuvem) em vez de uma profundidade constante.
    """
    uv = np.asarray(uv, dtype=float)
    if uv.ndim != 2 or uv.shape[1] != 2:
        raise ValueError("uv deve ter shape (N, 2) [m]")
    base = (
        np.asarray(plano["centroide"], dtype=float)
        + uv[:, 0:1] * np.asarray(plano["u"], dtype=float)
        + uv[:, 1:2] * np.asarray(plano["v"], dtype=float)
    )
    if profundidade is None:
        return base
    profundidade = np.asarray(profundidade, dtype=float).reshape(-1)
    if len(profundidade) != len(uv):
        raise ValueError("profundidade deve ter um valor por vértice de uv")
    return base + profundidade[:, None] * np.asarray(plano["normal"], dtype=float)


def imagem_de_profundidade(
    uv: np.ndarray,
    profundidade: np.ndarray,
    resolucao_m_px: float,
    rgb: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Rasteriza a projeção da nuvem em uma grade regular [m/px].

    Parameters
    ----------
    uv : np.ndarray
        Coordenadas (N, 2) [m] da projeção no plano.
    profundidade : np.ndarray
        Profundidade (N,) [m] ao longo da normal.
    resolucao_m_px : float
        Resolução da grade [m/pixel] (> 0).
    rgb : np.ndarray, opcional
        Cores (N, 3) em 0–255 (média por célula).

    Returns
    -------
    dict
        ``profundidade`` ((H, W) [m]), ``densidade`` ((H, W) em [0,1],
        contagem de pontos por célula normalizada pela máxima), ``rgb``
        ((H, W, 3) float [0,1], ou None), ``valida`` ((H, W) bool — True nas
        células com pontos reais) e ``transformacao`` (dict com ``umin``,
        ``vmin``, ``resolucao_m_px`` para mapear pixel ↔ uv [m]).

    Notes
    -----
    Células sem pontos são preenchidas pelo vizinho mais próximo
    (``scipy.spatial.cKDTree``) e marcadas ``valida = False``.
    """
    uv = np.asarray(uv, dtype=float)
    profundidade = np.asarray(profundidade, dtype=float).reshape(-1)
    if uv.ndim != 2 or uv.shape[1] != 2 or len(uv) == 0:
        raise ValueError("uv deve ter shape (N>=1, 2) [m]")
    if len(profundidade) != len(uv):
        raise ValueError("profundidade deve ter um valor por ponto de uv")
    if not np.all(np.isfinite(uv)) or not np.all(np.isfinite(profundidade)):
        raise ValueError("uv/profundidade contêm valores não finitos (NaN/inf)")
    if not np.isfinite(resolucao_m_px) or resolucao_m_px <= 0.0:
        raise ValueError("resolucao_m_px deve ser finita e > 0 [m/pixel]")

    umin, vmin = uv.min(axis=0)
    umax, vmax = uv.max(axis=0)
    largura = max(umax - umin, resolucao_m_px)
    altura = max(vmax - vmin, resolucao_m_px)
    # floor + clip: evita uma coluna/linha extra por ruído float na extensão
    # (pontos além de W·res são clipados para a borda da grade).
    W = max(1, int(np.floor(largura / resolucao_m_px + 1.0e-6)))
    H = max(1, int(np.floor(altura / resolucao_m_px + 1.0e-6)))

    colunas = np.clip(((uv[:, 0] - umin) / resolucao_m_px).astype(int), 0, W - 1)
    linhas = np.clip(((uv[:, 1] - vmin) / resolucao_m_px).astype(int), 0, H - 1)

    soma_prof = np.zeros((H, W), dtype=float)
    soma_rgb = np.zeros((H, W, 3), dtype=float)
    contagem = np.zeros((H, W), dtype=int)
    np.add.at(soma_prof, (linhas, colunas), profundidade)
    if rgb is not None:
        np.add.at(soma_rgb, (linhas, colunas), np.asarray(rgb, dtype=float).reshape(-1, 3))
    np.add.at(contagem, (linhas, colunas), 1)

    valida = contagem > 0
    profundidade_img = np.full((H, W), np.nan)
    profundidade_img[valida] = soma_prof[valida] / contagem[valida]
    densidade = contagem.astype(float) / max(float(contagem.max()), 1.0)
    rgb_img = None
    if rgb is not None:
        rgb_img = np.zeros((H, W, 3), dtype=float)
        rgb_img[valida] = soma_rgb[valida] / contagem[valida][:, None]
        if float(rgb_img.max()) > 1.0:  # entrada 0..255 → [0,1]
            rgb_img = np.clip(rgb_img / 255.0, 0.0, 1.0)

    # Preenche células vazias pelo vizinho mais próximo (centros das válidas).
    if not valida.all():
        linhas_v, colunas_v = np.nonzero(valida)
        centros_validos = np.column_stack(
            [
                umin + (colunas_v + 0.5) * resolucao_m_px,
                vmin + (linhas_v + 0.5) * resolucao_m_px,
            ]
        )
        arvore = cKDTree(centros_validos)
        linhas_f, colunas_f = np.nonzero(~valida)
        consulta = np.column_stack(
            [
                umin + (colunas_f + 0.5) * resolucao_m_px,
                vmin + (linhas_f + 0.5) * resolucao_m_px,
            ]
        )
        _, vizinhos = arvore.query(consulta)
        origem = (linhas_v[vizinhos], colunas_v[vizinhos])
        profundidade_img[~valida] = profundidade_img[origem]
        densidade[~valida] = densidade[origem]
        if rgb_img is not None:
            rgb_img[~valida] = rgb_img[origem]

    return {
        "profundidade": profundidade_img,
        "densidade": densidade,
        "rgb": rgb_img,
        "valida": valida,
        "transformacao": {
            "umin": float(umin),
            "vmin": float(vmin),
            "resolucao_m_px": float(resolucao_m_px),
            "n_linhas": H,
            "n_colunas": W,
        },
    }


def cola_na_superficie(rota_uv: np.ndarray, pontos: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Retro-projeta a rota 2D colando-a na superfície real da nuvem.

    Para cada vértice (u, v) [m] da rota, devolve o ponto 3D [m] mais próximo
    da nuvem em coordenadas de plano (vizinho mais próximo via cKDTree) — a
    polilinha resultante "cola" no relevo (subidas/descidas em tornos e
    ondulações), respeitando a geometria real da fachada.

    Parameters
    ----------
    rota_uv : np.ndarray
        Vértices (N, 2) [m] no plano da projeção — mesmo sistema de `uv`
        (centrado no centróide do plano PCA, base ortonormal u/v; ver
        `projeta_para_plano`).
    pontos : np.ndarray
        Nuvem (M, 3) [m].
    uv : np.ndarray
        Coordenadas (M, 2) [m] da nuvem no plano (de `projeta_para_plano`).

    Returns
    -------
    np.ndarray
        Polilinha 3D (N, 3) [m] sobre a superfície.
    """
    rota_uv = np.asarray(rota_uv, dtype=float)
    pontos = np.asarray(pontos, dtype=float)
    uv = np.asarray(uv, dtype=float)
    if rota_uv.ndim != 2 or rota_uv.shape[1] != 2 or len(rota_uv) == 0:
        raise ValueError("rota_uv deve ter shape (N>=1, 2) [m]")
    if not np.all(np.isfinite(rota_uv)):
        raise ValueError("rota_uv contém valores não finitos (NaN/inf)")
    arvore = cKDTree(uv)
    _, indices = arvore.query(rota_uv)
    return pontos[indices].astype(float)


__all__ = [
    "carrega_ply",
    "grava_ply",
    "voxeliza",
    "ajusta_plano",
    "projeta_para_plano",
    "retro_projeta",
    "imagem_de_profundidade",
    "cola_na_superficie",
]
