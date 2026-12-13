"""
Alakoro FiberSense — Detecção clássica de fissuras em ortofotos (heritage).
Classic crack detection on orthophotos (NumPy/SciPy only).

Segmentação de fissuras por métodos clássicos de processamento de imagem,
sem OpenCV/ONNX (complemento executável do caminho de rede neural de
`alakoro.heritage.inferencia` em ambientes sem os extras `heritage`):

1. suavização Gaussiana leve (σ ~ 1 px) que suprime o ruído do sensor
   antes do realce (0 desativa);
2. realce top-hat morfológico escuro (blackhat) com
   `scipy.ndimage.grey_erosion`/`grey_dilation` (elemento estruturante
   dimensionado pelo GSD, ~5 mm [m/pixel]) e limiarização de Otsu do mapa
   de realce (histograma, NumPy puro) com piso absoluto de contraste;
3. remoção de objetos pequenos (`scipy.ndimage.label`, área mínima [mm²]
   convertida para pixels via GSD);
4. esqueletização Zhang-Suen iterativa (vizinhança por convolução scipy);
5. por pixel do esqueleto: tangente [rad] e densidade [0,1] com o MESMO
   contrato de `alakoro.heritage.inferencia.mapa_orientacao_densidade`
   (tensor de estrutura com gradientes Sobel suavizados por Gaussiana).

Pipeline inputs/outputs use SI units documented per function (GSD [m/pixel],
áreas [mm²], comprimentos [m]).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy import ndimage

_EPS = 1.0e-12

# Vizinhos-8 (3x3 sem o centro) para contagens locais no esqueleto.
_KERNEL_8 = np.ones((3, 3), dtype=int)
_KERNEL_8[1, 1] = 0


def limiar_otsu(valores: np.ndarray, n_bins: int = 256) -> float:
    """Limiar de Otsu por maximização da variância entre classes / Otsu threshold.

    Implementação clássica sobre histograma (NumPy puro), adequada a mapas de
    realce (blackhat) cuja distribuição é unimodal com cauda de fissuras.

    Parameters
    ----------
    valores : np.ndarray
        Amostras em qualquer escala finita [adimensional]; valores não
        finitos (NaN/±inf) são ignorados (guard CL-01).
    n_bins : int
        Número de bins do histograma [adimensional], mínimo 2.

    Returns
    -------
    float
        Limiar no mesmo eixo dos dados de entrada. Se todas as amostras
        forem idênticas, devolve ``max + eps`` (nada ultrapassa o limiar).

    Raises
    ------
    ValueError
        Se não houver nenhuma amostra finita ou ``n_bins`` < 2.
    """
    if n_bins < 2:
        raise ValueError("n_bins deve ser >= 2")
    amostras = np.asarray(valores, dtype=float).ravel()
    amostras = amostras[np.isfinite(amostras)]
    if amostras.size == 0:
        raise ValueError("limiar_otsu: nenhuma amostra finita disponível")
    vmin = float(amostras.min())
    vmax = float(amostras.max())
    if vmax - vmin < _EPS:
        return vmax + _EPS
    hist, bordas = np.histogram(amostras, bins=n_bins, range=(vmin, vmax))
    centros = 0.5 * (bordas[:-1] + bordas[1:])
    pesos = hist.astype(float)
    pesos /= pesos.sum()
    omega = np.cumsum(pesos)                     # P(classe <= k)
    mu = np.cumsum(pesos * centros)              # momento acumulado
    mu_t = mu[-1]
    denominador = omega * (1.0 - omega)
    sigma_b2 = np.where(
        denominador > _EPS,
        (mu_t * omega - mu) ** 2 / np.maximum(denominador, _EPS),
        -1.0,
    )
    return float(centros[int(np.argmax(sigma_b2))])


def _tamanho_elemento_estruturante(raio_mm: float, gsd_m_px: float) -> int:
    """Converte um raio físico [mm] em tamanho de kernel [pixel], ímpar e >= 3."""
    tamanho = int(round(raio_mm / (1000.0 * gsd_m_px)))
    tamanho = max(3, tamanho)  # piso absoluto [pixel] para GSDs muito finos
    if tamanho % 2 == 0:
        tamanho += 1           # centro simétrico no pixel central
    return tamanho


def _blackhat(imagem: np.ndarray, tamanho: int) -> np.ndarray:
    """Top-hat morfológico escuro: fechamento menos a imagem (>= 0) / blackhat.

    O padding por repetição de borda ('edge') evita resposta espúria do
    top-hat nas bordas da imagem (efeito do modo 'reflect' padrão do scipy).
    """
    raio = tamanho // 2
    padded = np.pad(imagem, raio, mode="edge")
    fechamento = ndimage.grey_erosion(
        ndimage.grey_dilation(padded, size=tamanho), size=tamanho
    )
    return np.clip(fechamento[raio:-raio, raio:-raio] - imagem, 0.0, None)


def _mantem_por_contraste(
    mascara: np.ndarray, realce: np.ndarray, contraste_min: float
) -> np.ndarray:
    """Aplica o piso absoluto de contraste do blackhat (guard do Otsu degenerado).

    Sem fissuras, o histograma do blackhat é unimodal (só ruído) e o limiar
    de Otsu degenera, fatiando o modo do ruído (~1/3 dos pixels acima do
    limiar). O piso ``realce >= contraste_min`` [fração da escala [0,1]]
    impõe contraste mínimo físico: blobs de ruído (~3σ do ruído pós-suavização)
    ficam abaixo; fissuras reais (contraste tipico > 0.1) passam com folga.
    """
    return mascara & (realce >= float(contraste_min))


def _remove_objetos_pequenos(mascara: np.ndarray, area_min_px: float) -> np.ndarray:
    """Remove componentes 8-conectivos menores que `area_min_px` [pixel²]."""
    rotulos, _ = ndimage.label(mascara, structure=np.ones((3, 3)))
    if rotulos.max() == 0:
        return mascara.astype(bool)
    tamanhos = np.bincount(rotulos.ravel())
    mantem = tamanhos >= max(1.0, float(area_min_px))
    mantem[0] = False  # fundo
    return mantem[rotulos]


def _esqueletiza_zhang_suen(mascara: np.ndarray, max_iteracoes: int = 200) -> np.ndarray:
    """Esqueletização Zhang-Suen iterativa (NumPy + convolução scipy).

    Dois sub-passos por iteração (condições p2·p4·p6 / p4·p6·p8 e o simétrico
    p2·p4·p8 / p2·p6·p8), com contagem de vizinhos B e transições 0→1 A pela
    vizinhança-8 ordenada no sentido horário a partir do Norte.
    """
    img = np.pad(mascara.astype(np.uint8), 1, mode="constant")
    for _ in range(max(1, int(max_iteracoes))):
        removeu = False
        for passo in (1, 2):
            p = img
            p2 = p[0:-2, 1:-1]   # N
            p3 = p[0:-2, 2:]     # NE
            p4 = p[1:-1, 2:]     # E
            p5 = p[2:, 2:]       # SE
            p6 = p[2:, 1:-1]     # S
            p7 = p[2:, 0:-2]     # SW
            p8 = p[1:-1, 0:-2]   # W
            p9 = p[0:-2, 0:-2]   # NW
            vizinhos = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            sequencia = (p2, p3, p4, p5, p6, p7, p8, p9)
            transicoes = sum(
                (sequencia[i] == 0) & (sequencia[(i + 1) % 8] == 1)
                for i in range(8)
            )
            if passo == 1:
                cond3 = (p2 * p4 * p6) == 0
                cond4 = (p4 * p6 * p8) == 0
            else:
                cond3 = (p2 * p4 * p8) == 0
                cond4 = (p2 * p6 * p8) == 0
            remover = (
                (p[1:-1, 1:-1] == 1)
                & (vizinhos >= 2)
                & (vizinhos <= 6)
                & (transicoes == 1)
                & cond3
                & cond4
            )
            if remover.any():
                img[1:-1, 1:-1][remover] = 0
                removeu = True
        if not removeu:
            break
    return img[1:-1, 1:-1].astype(bool)


def _comprimento_esqueleto_m(
    esqueleto: np.ndarray, gsd_m_px: float, corrige_diagonal: bool
) -> float:
    """Comprimento do esqueleto [m] com convenção de passos explícita.

    Convenção: cada par de pixels do esqueleto 4-conectados soma ``gsd_m_px``;
    pares 8-conectados (diagonais) somam ``gsd_m_px·√2`` quando
    ``corrige_diagonal`` (senão ``gsd_m_px``, subestimando diagonais em até
    ~29%); pixels isolados (sem vizinho no esqueleto) somam ``gsd_m_px``.
    """
    e = esqueleto
    pares_ortogonais = int(np.count_nonzero(e[:, :-1] & e[:, 1:])) + int(
        np.count_nonzero(e[:-1, :] & e[1:, :])
    )
    pares_diagonais = int(np.count_nonzero(e[:-1, :-1] & e[1:, 1:])) + int(
        np.count_nonzero(e[:-1, 1:] & e[1:, :-1])
    )
    n_vizinhos = ndimage.convolve(e.astype(int), _KERNEL_8, mode="constant")
    isolados = int(np.count_nonzero(e & (n_vizinhos == 0)))
    passo_diagonal = np.sqrt(2.0) if corrige_diagonal else 1.0
    return (pares_ortogonais + isolados + passo_diagonal * pares_diagonais) * gsd_m_px


def _largura_media_m(mascara: np.ndarray, esqueleto: np.ndarray, gsd_m_px: float) -> float:
    """Largura média [m] por círculo tangente máximo aproximado.

    Estimativa simples: o dobro da mediana da transformada de distância
    (maior círculo inscrito) da máscara avaliada nos pixels do esqueleto.
    Limitação: para fissuras de 1 px de largura superestima em até ~2×, pois
    a distância ao fundo nunca fica abaixo de ~1 px — usar como ordem de
    grandeza, não como medida de abertura de fissura (DSS).
    """
    if not np.any(mascara) or not np.any(esqueleto):
        return float("nan")
    distancia = ndimage.distance_transform_edt(mascara)
    raio_px = float(np.median(distancia[esqueleto]))
    return 2.0 * raio_px * gsd_m_px


def _orientacao_densidade_esqueleto(
    esqueleto: np.ndarray, sigma_tensor_px: float, sigma_densidade_px: float
) -> tuple:
    """Tangente [rad] e densidade [0,1] do esqueleto (contrato do roteador).

    Orientação: tensor de estrutura J = Gaussiana([∇f∇fᵀ]) dos gradientes
    Sobel do esqueleto; a tangente da fissura é a MENOR direção principal
    (mod π), i.e. o gradiente dominante girado de 90° — a mesma semântica de
    `alakoro.heritage.inferencia.mapa_orientacao_densidade` (tangente em
    [0, π), não o ângulo do gradiente).
    Densidade: esqueleto suavizado por Gaussiana e normalizado pelo máximo.
    """
    massa = esqueleto.astype(float)
    gx = ndimage.sobel(massa, axis=1)
    gy = ndimage.sobel(massa, axis=0)
    jxx = ndimage.gaussian_filter(gx * gx, sigma_tensor_px)
    jxy = ndimage.gaussian_filter(gx * gy, sigma_tensor_px)
    jyy = ndimage.gaussian_filter(gy * gy, sigma_tensor_px)
    orientacao = (0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + np.pi / 2.0) % np.pi
    densidade = ndimage.gaussian_filter(massa, sigma_densidade_px)
    dmax = float(densidade.max())
    if dmax > _EPS:
        densidade = densidade / dmax
    return orientacao, np.clip(densidade, 0.0, 1.0)


def detecta_fissuras(
    imagem_cinza: np.ndarray,
    gsd_m_px: float,
    *,
    raio_realce_mm: float = 5.0,
    area_min_mm2: float = 4.0,
    contraste_min: float = 0.05,
    sigma_suavizacao_px: float = 1.0,
    sigma_tensor_px: float = 3.0,
    sigma_densidade_px: float = 3.0,
    corrige_diagonal: bool = True,
    max_iteracoes_esqueleto: int = 200,
) -> Dict[str, Any]:
    """Detecta fissuras por métodos clássicos e deriva mapas SHM da ortofoto.

    Encadeia blackhat morfológico (realce de estruturas escuras menores que
    o elemento estruturante), limiar de Otsu, remoção de objetos pequenos e
    esqueletização Zhang-Suen; a orientação da tangente e a densidade seguem
    o contrato de `alakoro.heritage.inferencia.mapa_orientacao_densidade`
    (mesma semântica exigida por `alakoro_core.planeja_rota_heranca`).

    Parameters
    ----------
    imagem_cinza : np.ndarray
        Ortofoto em escala de cinza, float 2D em [0,1] (0 = escuro). Para
        arquivos (8/16-bit, RGB, GeoTIFF) use `alakoro.heritage.io_ortofoto`.
    gsd_m_px : float
        Resolução espacial [m/pixel] (> 0); escala todas as grandezas físicas.
    raio_realce_mm : float
        Tamanho aproximado do elemento estruturante do blackhat [mm],
        convertido para pixels via GSD (piso absoluto de 3 px).
    area_min_mm2 : float
        Área mínima [mm²] de um componente conectado para não ser removido
        como ruído (convertida para pixels² via GSD).
    contraste_min : float
        Contraste mínimo absoluto [adimensional, fração da escala [0,1]] do
        blackhat por pixel, combinado com o limiar de Otsu por máximo
        (``realce > otsu`` E ``realce >= contraste_min``). Protege imagens
        SEM fissuras, nas quais o Otsu degenera ao fatiar o modo único do
        ruído. Calibre em campo para fissuras de contraste muito baixo.
    sigma_suavizacao_px : float
        Largura da suavização Gaussiana de entrada [pixel] antes do
        blackhat (0 desativa). Suprime o ruído do sensor (σ ~ 0.03 →
        blackhat máx. ~0.03, abaixo do piso de contraste) ao custo de
        espalhar fissuras de 1 px em ~3–5 px (o esqueleto e o comprimento
        são preservados; ``largura_media_m`` superestima fissuras estreitas).
    sigma_tensor_px, sigma_densidade_px : float
        Larguras de suavização Gaussiana [pixel] do tensor de estrutura e do
        mapa de densidade (idênticos a `mapa_orientacao_densidade`).
    corrige_diagonal : bool
        Se True, passos diagonais do esqueleto somam ``√2·gsd_m_px`` [m] no
        comprimento total; se False, todo passo soma ``gsd_m_px`` (limite
        inferior da métrica).
    max_iteracoes_esqueleto : int
        Teto de iterações do Zhang-Suen [adimensional]; converte antes em
        imagens bem comportadas (tipicamente < 30).

    Returns
    -------
    dict
        ``mascara`` (bool (H, W)), ``esqueleto`` (bool (H, W)),
        ``orientacao_rad`` (float (H, W), tangente em [0, π), NaN fora do
        esqueleto), ``densidade`` (float (H, W) em [0,1]),
        ``comprimento_total_m`` (float [m], convenção de passos de
        `_comprimento_esqueleto_m`) e ``largura_media_m`` (float [m],
        estimativa por círculo inscrito — ver limitação documentada).

    Raises
    ------
    ValueError
        Se a imagem não for 2D/finita/em [0,1] ou ``gsd_m_px`` <= 0
        (guards CL-01).
    """
    imagem = np.asarray(imagem_cinza, dtype=float)
    if imagem.ndim != 2 or imagem.size == 0:
        raise ValueError("imagem_cinza deve ser um array 2D não vazio")
    if not np.all(np.isfinite(imagem)):
        raise ValueError("imagem_cinza contém valores não finitos (NaN/inf)")
    if float(imagem.min()) < -_EPS or float(imagem.max()) > 1.0 + _EPS:
        raise ValueError("imagem_cinza deve estar normalizada em [0,1]")
    gsd = float(gsd_m_px)
    if not np.isfinite(gsd) or gsd <= 0.0:
        raise ValueError("gsd_m_px deve ser finito e > 0 [m/pixel]")

    # 1) Suavização leve do ruído de sensor (opcional) e realce blackhat.
    if float(sigma_suavizacao_px) > 0.0:
        imagem = ndimage.gaussian_filter(
            imagem, float(sigma_suavizacao_px), mode="nearest"
        )
    tamanho = _tamanho_elemento_estruturante(float(raio_realce_mm), gsd)
    realce = _blackhat(imagem, tamanho)

    # 2) Limiar de Otsu sobre o realce + piso absoluto de contraste
    #    (Otsu degenera em imagens sem fissura: histograma unimodal de ruído).
    limiar = limiar_otsu(realce)
    mascara = _mantem_por_contraste(realce > limiar, realce, contraste_min)

    # 3) Remoção de objetos pequenos (área mínima [mm²] -> [pixel²]).
    area_px_min = float(area_min_mm2) / (gsd * 1000.0) ** 2
    mascara = _remove_objetos_pequenos(mascara, area_px_min)

    # 4) Esqueleto Zhang-Suen.
    esqueleto = _esqueletiza_zhang_suen(mascara, max_iteracoes_esqueleto)

    # 5) Tangente [rad] e densidade [0,1] — mesmo contrato da inferência ONNX.
    orientacao, densidade = _orientacao_densidade_esqueleto(
        esqueleto, float(sigma_tensor_px), float(sigma_densidade_px)
    )
    orientacao = np.where(esqueleto, orientacao, np.nan)

    return {
        "mascara": mascara.astype(bool),
        "esqueleto": esqueleto,
        "orientacao_rad": orientacao.astype(float),
        "densidade": densidade.astype(float),
        "comprimento_total_m": _comprimento_esqueleto_m(esqueleto, gsd, corrige_diagonal),
        "largura_media_m": _largura_media_m(mascara, esqueleto, gsd),
    }


__all__ = ["limiar_otsu", "detecta_fissuras"]
