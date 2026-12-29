"""
Alakoro FiberSense — Classificação alvenaria-vs-madeira por textura (MVP honesto).
Texture-based masonry-vs-wood classification (honest MVP).

Fase 3 do plano de pendências: **regras conservadoras** sobre features
clássicas de textura (GLCM de Haralick simplificado + LBP uniforme, NumPy
puro — sem deps novas de ML) que sugerem o material provável de uma fachada.

Semântica honesta (requisito do projeto):
- **Não é um modelo treinado.** Sem dataset rotulado, as regras usam priors
  do catálogo e da literatura (Feng et al. 2026 alertam para falsos positivos
  de textura: juntas de alvenaria regular confundem-se com veios/assuelas de
  madeira). A saída é uma **sugestão com confiança**; a GUI exige revisão do
  usuário antes de promovê-la a mapa de material (nunca promove sozinha).
- Caso ambíguo (confiança < limiar) devolve "indeterminado" — a GUI não deve
  promover.

Features (todas adimensionais, extraídas do cinza [0,1] quantizado):
- **GLCM** (distância 1, ângulos 0/45/90/135): contraste, homogeneidade,
  energia e correlação médios;
- **anisotropia**: desvio-padrão da energia GLCM entre ângulos (veios da
  madeira concentram energia em uma direção; juntas de tijolo isotrópicas
  distribuem);
- **LBP uniforme** (raio 1, 8 vizinhos): fração de padrões uniformes e
  entropia do histograma (textura fina da madeira vs blocos da alvenaria).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

__all__ = [
    "glcm_caracteristicas",
    "lbp_uniforme",
    "classifica_fachada",
    "LIMIAR_CONFIANCA",
]

# Confiança mínima para sugerir um rótulo (abaixo → "indeterminado").
LIMIAR_CONFIANCA = 0.25

# Pesos das regras (heurística calibrada em casos sintéticos E na ortofoto
# real da Fase 1a — tijolo reconstruído; documentados como priors, não como
# parâmetros de modelo treinado).
# Alvenaria: contraste GLCM das juntas (escala típ. 0–3 com niveis=16) +
# fração baixa de padrões LBP uniformes (juntas quebram a uniformidade).
# Madeira: anisotropia da energia GLCM (veios direcionais) + fração ALTA de
# padrões LBP uniformes (grão contínuo).
_W_CONTRASTE = 0.6
_W_LBP_BAIXO = 0.4
_W_ANISOTROPIA = 0.7
_W_LBP_ALTO = 0.3
_CONTRASTE_REF = 3.0    # contraste GLCM típico de juntas de tijolo (niveis=16)
_ANISOTROPIA_REF = 0.25  # anisotropia típica de veios de madeira
_FRACAO_REF = 0.7       # separação: madeira tem fração uniforme alta


def _quantiza(cinza: np.ndarray, niveis: int = 16) -> np.ndarray:
    dados = np.clip(np.asarray(cinza, dtype=float), 0.0, 1.0)
    if not np.all(np.isfinite(dados)):
        raise ValueError("cinza contém valores não finitos (NaN/inf)")
    return np.floor(dados * (niveis - 1e-9)).astype(np.int32)


def glcm_caracteristicas(
    cinza: np.ndarray, niveis: int = 16
) -> Dict[str, float]:
    """GLCM (distância 1, 4 ângulos) → contraste/homogeneidade/energia/correlação.

    Parameters
    ----------
    cinza : np.ndarray
        Imagem 2D [0, 1] (qualquer shape >= 4×4).
    niveis : int
        Níveis de quantização [adimensional] (>= 4).

    Returns
    -------
    dict
        ``contraste``/``homogeneidade``/``energia``/``correlacao`` (médias
        sobre os 4 ângulos) e ``anisotropia_energia`` (desvio-padrão da
        energia entre ângulos / energia média; 0 quando isotrópico).
    """
    if niveis < 4:
        raise ValueError("niveis deve ser >= 4")
    q = _quantiza(cinza, niveis)
    if q.shape[0] < 4 or q.shape[1] < 4:
        raise ValueError("cinza deve ser ao menos 4×4 [pixels]")
    i = np.arange(niveis, dtype=float)
    ii, jj = np.meshgrid(i, i, indexing="ij")
    contrastes, homogeneidades, energias, correlacoes = [], [], [], []
    for dx, dy in ((0, 1), (1, 1), (1, 0), (1, -1)):
        a = q[max(0, -dx):q.shape[0] - max(0, dx), max(0, -dy):q.shape[1] - max(0, dy)]
        b = q[max(0, dx):q.shape[0] - max(0, -dx), max(0, dy):q.shape[1] - max(0, -dy)]
        glcm = np.bincount(
            a.ravel() * niveis + b.ravel(), minlength=niveis * niveis
        ).reshape(niveis, niveis).astype(float)
        glcm += glcm.T  # simetria da co-ocorrência não direcionada
        total = glcm.sum()
        if total <= 0.0:
            continue
        p = glcm / total
        energias.append(float(np.sum(p**2)))
        contrastes.append(float(np.sum(p * (ii - jj) ** 2)))
        homogeneidades.append(float(np.sum(p / (1.0 + (ii - jj) ** 2))))
        media_i = float(np.sum(p * ii))
        media_j = float(np.sum(p * jj))
        variancia = float(np.sum(p * (ii - media_i) ** 2))
        if variancia > 1e-12:
            correlacoes.append(
                float(np.sum(p * (ii - media_i) * (jj - media_j)) / variancia)
            )
    if not energias:
        raise ValueError("GLCM vazia — imagem muito pequena")
    energia_media = float(np.mean(energias))
    anisotropia = (
        float(np.std(energias) / energia_media) if energia_media > 1e-12 else 0.0
    )
    return {
        "contraste": float(np.mean(contrastes)),
        "homogeneidade": float(np.mean(homogeneidades)),
        "energia": energia_media,
        "correlacao": float(np.mean(correlacoes)) if correlacoes else 0.0,
        "anisotropia_energia": anisotropia,
    }


def lbp_uniforme(cinza: np.ndarray) -> Dict[str, float]:
    """LBP uniforme (raio 1, 8 vizinhos) → fração uniforme e entropia.

    Parameters
    ----------
    cinza : np.ndarray
        Imagem 2D [0, 1] (>= 5×5).

    Returns
    -------
    dict
        ``fracao_uniforme`` [adimensional] e ``entropia`` [bits] do histograma
        dos 58 padrões uniformes + 1 bin de "não-uniforme".
    """
    q = _quantiza(cinza, niveis=256)
    if q.shape[0] < 5 or q.shape[1] < 5:
        raise ValueError("cinza deve ser ao menos 5×5 [pixels]")
    centro = q[1:-1, 1:-1].astype(np.int32)
    vizinhos = [
        q[1:-1, 2:], q[2:, 2:], q[2:, 1:-1], q[2:, :-2],
        q[1:-1, :-2], q[:-2, :-2], q[:-2, 1:-1], q[:-2, 2:],
    ]
    codigo = np.zeros(centro.shape, dtype=np.int32)
    for potencia, vizinho in enumerate(vizinhos):
        codigo |= (vizinho.astype(np.int32) >= centro) << potencia
    # uniforme: <= 2 transições circulares 0→1/1→0
    bits = ((codigo[:, :, None] >> np.arange(8)) & 1).astype(np.int32)
    transicoes = np.sum(bits != np.roll(bits, 1, axis=2), axis=2)
    uniforme = transicoes <= 2
    # índice: 0..57 para uniformes (58 padrões), 58 para não-uniforme
    indice = np.where(
        uniforme,
        np.minimum(codigo, 255 - codigo),  # padrões rotacionais duplos
        58,
    )
    contagem = np.bincount(indice.ravel(), minlength=59).astype(float)
    p = contagem / max(contagem.sum(), 1.0)
    entropia = float(-np.sum(p[p > 0] * np.log2(p[p > 0])))
    return {
        "fracao_uniforme": float(contagem[:58].sum() / max(contagem.sum(), 1.0)),
        "entropia": entropia,
    }


def classifica_fachada(cinza: np.ndarray) -> Dict[str, Any]:
    """Classifica alvenaria-vs-madeira por regras de textura (MVP honesto).

    Parameters
    ----------
    cinza : np.ndarray
        Ortofoto 2D [0, 1] (float, finita, >= 5×5 [pixels]).

    Returns
    -------
    dict
        ``rotulo`` ("alvenaria" | "madeira" | "indeterminado"),
        ``confianca`` [0, 1] (|score_alvenaria − score_madeira| normalizado),
        ``scores`` (brutos das regras), ``features`` (GLCM + LBP extraídas).

    Notes
    -----
    Heurística com priors do catálogo — **não é modelo treinado** (ver
    docstring do módulo). A GUI não deve promover o resultado sem revisão do
    usuário, e nunca deve promover quando ``rotulo == "indeterminado"``.
    """
    glcm = glcm_caracteristicas(cinza)
    lbp = lbp_uniforme(cinza)
    # Scores brutos das regras (ver constantes acima; calibração documentada).
    # A evidência de alvenaria é ponderada pela FORÇA do contraste: ruído fino
    # (sem juntas) tem correlação ~0 mas contraste baixo — não é alvenaria.
    forca = min(glcm["contraste"] / 1.0, 1.0)
    score_alvenaria = (
        _W_CONTRASTE * min(glcm["contraste"] / _CONTRASTE_REF, 1.0)
        + _W_LBP_BAIXO * max(0.0, (_FRACAO_REF - lbp["fracao_uniforme"]) / _FRACAO_REF)
    ) * forca
    score_madeira = (
        _W_ANISOTROPIA * min(glcm["anisotropia_energia"] / _ANISOTROPIA_REF, 1.0)
        + _W_LBP_ALTO * max(0.0, (lbp["fracao_uniforme"] - _FRACAO_REF) / (1.0 - _FRACAO_REF))
    )
    diferenca = abs(score_alvenaria - score_madeira)
    denominador = max(score_alvenaria + score_madeira, 1e-12)
    # Confiança = separação relativa × força da evidência máxima. Scores ~0 dos
    # dois lados dariam separação 1,0 pelo quociente — sem o fator de evidência
    # classificações sem sinal seriam promovidas.
    evidencia = max(score_alvenaria, score_madeira)
    confianca = float(
        np.clip(diferenca / denominador, 0.0, 1.0)
        * min(evidencia / 0.5, 1.0)
    )
    # Evidência mínima absoluta: abaixo dela não há textura suficiente para
    # qualquer rótulo (ex.: ruído fino quase plano).
    if evidencia < 0.2 or confianca < LIMIAR_CONFIANCA:
        rotulo = "indeterminado"
    else:
        rotulo = "alvenaria" if score_alvenaria > score_madeira else "madeira"
    return {
        "rotulo": rotulo,
        "confianca": confianca,
        "scores": {
            "alvenaria": float(score_alvenaria),
            "madeira": float(score_madeira),
        },
        "features": {**glcm, **lbp},
    }
