"""
Alakoro FiberSense — Ortofoto própria a partir da malha texturizada do OpenMVS.
Orthophoto from the OpenMVS textured mesh (no Docker/ODM).

Motivação (frente 4.2): a flag ``--orthographic-image-resolution`` do
``TextureMesh`` é **top-down** — pensada para terreno em voo de drone — e
segfaulta no binário Linux v2.4.0 com malhas verticais (fachadas). Em vez de
recompilar o OpenMVS, o Alakoro gera a ortofoto **com a própria malha
texturizada** (``scene_dense_mesh_texture.ply`` + atlas PNG):

1. parser PLY da malha (ascii + binary_little_endian; vértices x/y/z e faces
   com ``vertex_indices`` + ``texcoord``; ``comment TextureFile`` aponta o
   atlas) — parser separado do de nuvens de propósito: malha **tem** faces;
2. plano PCA da malha (reutiliza `ajusta_plano`/`projeta_para_plano` de
   `nuvem.py`, com as mesmas convenções de sinal);
3. rasterização ortográfica com z-buffer: cada face é projetada no plano e
   varrida por bounding-box com coordenadas baricêntricas — a cor vem do
   atlas via UV interpolada (vizinho mais próximo), a profundidade interpola
   a distância ao plano (partes não planares como tornos ficam corretas);
4. saída com o mesmo contrato de `imagem_de_profundidade`
   (``transformacao`` com ``umin``/``vmin``/``resolucao_m_px``), pronta para
   o fluxo 2D do planejamento (detecção de fissuras etc.) e para a GUI.

Resultado: COLMAP+OpenMVS vira caminho **completo de ortofoto sem Docker**
para fachadas (o ODM continua disponível e é o padrão quando o Docker existe).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from .nuvem import ajusta_plano, projeta_para_plano

__all__ = ["carrega_malha_texturizada", "gera_ortofoto_da_malha"]


# ─── Parser PLY da malha texturizada ─────────────────────────────────────────


def _ler_cabecalho(arquivo) -> Tuple[str, Dict[str, Any]]:
    """Lê o cabeçalho PLY e retorna (formato, schema) — malha com faces+UV."""
    primeira = arquivo.readline().decode("ascii", "strict").strip()
    if primeira != "ply":
        raise ValueError("arquivo não é PLY (falta o cabeçalho 'ply')")
    fmt = ""
    elementos: Dict[str, Dict[str, Any]] = {}
    textura: Optional[str] = None
    atual: Optional[str] = None
    while True:
        linha = arquivo.readline()
        if not linha:
            raise ValueError("PLY malformado: cabeçalho sem 'end_header'")
        texto = linha.decode("ascii", "strict").strip()
        if texto == "end_header":
            break
        if not texto or texto.startswith("comment"):
            if texto.startswith("comment TextureFile"):
                textura = texto.split(None, 2)[2].strip()
            continue
        partes = texto.split()
        if partes[0] == "format":
            fmt = partes[1]
        elif partes[0] == "element":
            atual = partes[1]
            elementos[atual] = {"contagem": int(partes[2]), "props": []}
        elif partes[0] == "property" and atual is not None:
            if partes[1] == "list":
                elementos[atual]["props"].append(
                    ("list", partes[2], partes[3], partes[4])
                )
            else:
                elementos[atual]["props"].append(("scalar", partes[1], partes[2]))
    return fmt, {"elementos": elementos, "textura": textura}


_TIPOS = {
    "char": (np.int8, 1), "int8": (np.int8, 1), "uchar": (np.uint8, 1),
    "uint8": (np.uint8, 1), "short": (np.int16, 2), "int16": (np.int16, 2),
    "ushort": (np.uint16, 2), "uint16": (np.uint16, 2),
    "int": (np.int32, 4), "int32": (np.int32, 4), "uint": (np.uint32, 4),
    "uint32": (np.uint32, 4), "float": (np.float32, 4), "float32": (np.float32, 4),
    "double": (np.float64, 8), "float64": (np.float64, 8),
}


def _ler_registro_bin(arquivo, props) -> List[Any]:
    valores = []
    for prop in props:
        if prop[0] == "scalar":
            dtype = _TIPOS[prop[1]][0]
            valores.append(np.frombuffer(arquivo.read(_TIPOS[prop[1]][1]), dtype, 1)[0])
        else:
            _, tipo_n, tipo_v, _ = prop
            n = int(np.frombuffer(arquivo.read(_TIPOS[tipo_n][1]), _TIPOS[tipo_n][0], 1)[0])
            dtype = _TIPOS[tipo_v][0]
            dados = np.frombuffer(arquivo.read(n * _TIPOS[tipo_v][1]), dtype, n)
            valores.append(dados)
    return valores


def carrega_malha_texturizada(caminho: Union[str, Path]) -> Dict[str, Any]:
    """Carrega uma malha texturizada PLY do OpenMVS (vértices + faces + UV).

    Parameters
    ----------
    caminho : str | Path
        Arquivo ``.ply`` com ``element vertex`` (x/y/z), ``element face`` com
        ``vertex_indices`` e ``texcoord`` (3 pares uv por face), e o comentário
        ``TextureFile <atlas>`` que nomeia a imagem da textura (mesma pasta).

    Returns
    -------
    dict
        ``vertices`` ((N, 3) [m]), ``faces`` ((M, 3) índices int),
        ``texcoords`` ((M, 3, 2) uv float em [0,1]),
        ``textura`` (Path do atlas, ou None) e ``caminho`` (Path do PLY).

    Raises
    ------
    ValueError
        Em formato não suportado (big-endian), ausência de x/y/z, de faces,
        de ``texcoord`` ou de ``vertex_indices`` — mensagens PT orientadas.
    """
    caminho = Path(caminho)
    with caminho.open("rb") as f:
        fmt, schema = _ler_cabecalho(f)
        if fmt not in ("ascii", "binary_little_endian"):
            raise ValueError(
                f"formato PLY '{fmt}' não suportado (use ascii ou "
                "binary_little_endian; big-endian é recusado)"
            )
        elementos = schema["elementos"]
        if "vertex" not in elementos or "face" not in elementos:
            raise ValueError("malha sem elementos 'vertex'/'face' (nuvem não é malha)")
        props_v = elementos["vertex"]["props"]
        nomes_v = [p[2] for p in props_v if p[0] == "scalar"]
        for eixo in ("x", "y", "z"):
            if eixo not in nomes_v:
                raise ValueError(f"malha sem coordenada '{eixo}' no elemento vertex")
        props_f = elementos["face"]["props"]
        tem_indices = any(p[0] == "list" and p[3] == "vertex_indices" for p in props_f)
        tem_uv = any(p[0] == "list" and p[3] == "texcoord" for p in props_f)
        if not tem_indices:
            raise ValueError("malha sem 'vertex_indices' nas faces")
        if not tem_uv:
            raise ValueError(
                "malha sem 'texcoord' (UV) nas faces — ortofoto precisa da "
                "malha TEXTURIZADA (rode o TextureMesh; texturizar=True)"
            )

        nomes_v = [p[2] for p in elementos["vertex"]["props"] if p[0] == "scalar"]
        ix, iy, iz = (nomes_v.index(e) for e in ("x", "y", "z"))
        ordem_f = elementos["face"]["props"]
        idx_i = next(i for i, p in enumerate(ordem_f) if p[0] == "list" and p[3] == "vertex_indices")
        idx_t = next(i for i, p in enumerate(ordem_f) if p[0] == "list" and p[3] == "texcoord")
        nv = elementos["vertex"]["contagem"]
        nf = elementos["face"]["contagem"]
        vertices = np.empty((nv, 3), dtype=float)
        faces = np.empty((nf, 3), dtype=np.int64)
        uvs = np.empty((nf, 3, 2), dtype=float)
        ascii_mode = fmt == "ascii"
        v_atual = 0
        f_atual = 0
        for elem, dados in elementos.items():
            for _ in range(dados["contagem"]):
                if ascii_mode:
                    campos = f.readline().decode("ascii", "strict").split()
                    valores = []
                    i = 0
                    for prop in dados["props"]:
                        if prop[0] == "scalar":
                            valores.append(float(campos[i]))
                            i += 1
                        else:
                            n = int(campos[i])
                            i += 1
                            valores.append(np.array(campos[i:i + n], dtype=float))
                            i += n
                else:
                    valores = _ler_registro_bin(f, dados["props"])
                if elem == "vertex":
                    vertices[v_atual] = [valores[ix], valores[iy], valores[iz]]
                    v_atual += 1
                elif elem == "face":
                    vi = np.asarray(valores[idx_i], dtype=np.int64).reshape(-1)
                    if vi.size != 3:
                        raise ValueError(
                            f"face com {vi.size} vértices (triângulos esperados)"
                        )
                    faces[f_atual] = vi
                    uv = np.asarray(valores[idx_t], dtype=float).reshape(-1, 2)
                    if uv.shape != (3, 2):
                        raise ValueError("texcoord da face não tem 3 pares uv")
                    uvs[f_atual] = uv
                    f_atual += 1
    textura = schema["textura"]
    return {
        "vertices": vertices,
        "faces": faces,
        "texcoords": uvs,
        "textura": (caminho.parent / textura) if textura else None,
        "caminho": caminho,
    }


# ─── Ortofoto: rasterização ortográfica com z-buffer ─────────────────────────


def gera_ortofoto_da_malha(
    ply_malha: Union[str, Path],
    resolucao_m_px: float = 0.02,
    imagem_textura: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Gera a ortofoto de uma malha texturizada (projeção ortográfica própria).

    Substitui a flag ``--orthographic-image-resolution`` do TextureMesh
    (top-down, pensada para terreno de drone — e que segfaulta no binário
    Linux v2.4.0 com fachadas). A projeção é feita no plano PCA da malha
    (mesmas convenções de `projeta_para_plano`), com z-buffer para partes
    não planares (tornos, cantos) saírem corretas.

    Parameters
    ----------
    ply_malha : str | Path
        Malha texturizada (``scene_dense_mesh_texture.ply`` do OpenMVS).
    resolucao_m_px : float
        Resolução da grade de saída [m/pixel] (> 0).
    imagem_textura : str | Path, opcional
        Atlas de textura (PNG/JPG). None → lê do ``comment TextureFile``
        do PLY (procurado na mesma pasta).

    Returns
    -------
    dict
        ``imagem`` ((H, W, 3) uint8), ``profundidade`` ((H, W) [m], NaN fora
        da malha), ``valida`` ((H, W) bool), ``textura`` (Path do atlas) e
        ``transformacao`` (``umin``/``vmin``/``resolucao_m_px``/``n_linhas``/
        ``n_colunas`` — mesmo contrato de `imagem_de_profundidade`).

    Raises
    ------
    ValueError
        Se a resolução for inválida, a malha vazia/degenerada ou o atlas
        não for encontrado.
    """
    if not np.isfinite(resolucao_m_px) or resolucao_m_px <= 0.0:
        raise ValueError("resolucao_m_px deve ser finita e > 0 [m/pixel]")
    malha = carrega_malha_texturizada(ply_malha)
    vertices, faces, texcoords = malha["vertices"], malha["faces"], malha["texcoords"]
    if len(vertices) < 3 or len(faces) == 0:
        raise ValueError("malha vazia demais para gerar ortofoto (< 3 vértices ou 0 faces)")
    caminho_textura = Path(imagem_textura) if imagem_textura else malha["textura"]
    if caminho_textura is None or not caminho_textura.is_file():
        raise ValueError(
            f"atlas de textura não encontrado: {caminho_textura} — ortofoto "
            "precisa da malha texturizada do TextureMesh"
        )
    atlas = np.asarray(Image.open(caminho_textura).convert("RGB"), dtype=np.uint8)
    ah, aw = atlas.shape[:2]

    plano = ajusta_plano(vertices, minimo_pontos=3)
    uv, profundidade = projeta_para_plano(vertices, plano)
    if not np.all(np.isfinite(uv)) or not np.all(np.isfinite(profundidade)):
        raise ValueError("malha com coordenadas não finitas após projeção no plano")

    umin, vmin = uv.min(axis=0)
    umax, vmax = uv.max(axis=0)
    if (umax - umin) <= 0.0 or (vmax - vmin) <= 0.0:
        raise ValueError("malha degenerada: extensão nula no plano da ortofoto")
    W = max(1, int(np.floor((umax - umin) / resolucao_m_px + 1.0e-6)))
    H = max(1, int(np.floor((vmax - vmin) / resolucao_m_px + 1.0e-6)))

    # Coordenadas dos vértices em "pixels de grade" (centros em +0.5).
    cu = (uv[:, 0] - umin) / resolucao_m_px
    cv = (uv[:, 1] - vmin) / resolucao_m_px

    imagem = np.zeros((H, W, 3), dtype=np.uint8)
    zbuffer = np.full((H, W), np.inf)
    valida = np.zeros((H, W), dtype=bool)

    for f in range(len(faces)):
        a, b, c = faces[f]
        x0, x1 = cu[a], cu[b]
        y0, y1 = cv[a], cv[b]
        x2, y2 = cu[c], cv[c]
        col_min = max(int(np.floor(min(x0, x1, x2))), 0)
        col_max = min(int(np.ceil(max(x0, x1, x2))), W - 1)
        lin_min = max(int(np.floor(min(y0, y1, y2))), 0)
        lin_max = min(int(np.ceil(max(y0, y1, y2))), H - 1)
        if col_min > col_max or lin_min > lin_max:
            continue  # triângulo fora da grade
        cols = np.arange(col_min, col_max + 1) + 0.5
        lins = np.arange(lin_min, lin_max + 1) + 0.5
        gg_col, gg_lin = np.meshgrid(cols, lins)
        # Coordenadas baricêntricas (funções de aresta; cobre as duas orientações).
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if den == 0.0:
            continue  # triângulo degenerado em projeção
        w0 = ((y1 - y2) * (gg_col - x2) + (x2 - x1) * (gg_lin - y2)) / den
        w1 = ((y2 - y0) * (gg_col - x2) + (x0 - x2) * (gg_lin - y2)) / den
        w2 = 1.0 - w0 - w1
        dentro = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
        if not dentro.any():
            continue
        prof_tri = w0 * profundidade[a] + w1 * profundidade[b] + w2 * profundidade[c]
        uv_tri = (
            w0[..., None] * texcoords[f, 0]
            + w1[..., None] * texcoords[f, 1]
            + w2[..., None] * texcoords[f, 2]
        )
        # Amostragem vizinho mais próximo no atlas. Convenção do OpenMVS: UV
        # com origem embaixo (OpenGL), PIL com origem no topo → v invertido.
        am_col = np.clip(np.rint(uv_tri[..., 0] * (aw - 1)).astype(int), 0, aw - 1)
        am_lin = np.clip(np.rint((1.0 - uv_tri[..., 1]) * (ah - 1)).astype(int), 0, ah - 1)
        cor = atlas[am_lin, am_col]

        faixa_z = zbuffer[lin_min:lin_max + 1, col_min:col_max + 1]
        faixa_v = valida[lin_min:lin_max + 1, col_min:col_max + 1]
        vence = dentro & (prof_tri < faixa_z)
        if not vence.any():
            continue
        faixa_z[vence] = prof_tri[vence]
        faixa_v[vence] = True
        imagem[lin_min:lin_max + 1, col_min:col_max + 1][vence] = cor[vence]

    prof_img = np.where(valida, zbuffer, np.nan)
    return {
        "imagem": imagem,
        "profundidade": prof_img,
        "valida": valida,
        "textura": caminho_textura,
        "transformacao": {
            "umin": float(umin),
            "vmin": float(vmin),
            "resolucao_m_px": float(resolucao_m_px),
            "n_linhas": H,
            "n_colunas": W,
        },
    }
