"""
Alakoro FiberSense — Termografia de patrimônio (entrada de câmera térmica).
Heritage thermography input (16-bit radiometric camera).

A ortofoto só vê a superfície; o complemento térmico revela dano oculto:
infiltração/umidade e desagregações internas alteram a emissividade e a
condutividade térmica do material, produzindo anomalias ΔT [°C] frente ao
campo térmico de fundo. Este módulo carrega radiometria 16-bit (PNG/TIFF)
das câmeras FLIR-type e a converte em um mapa de anomalia normalizado [0,1]
pronto para o mapa de criticidade SHM (`alakoro.heritage.criticidade`).

Orthophotos only see the surface; thermal input reveals hidden damage:
moisture/infiltration and internal decohesion change emissivity and thermal
conductivity, producing ΔT anomalies that feed the SHM criticality map.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image

_EPS = 1.0e-12

_MENSAGEM_16BIT = (
    "espera-se radiometria térmica 16-bit (PNG/TIFF grayscale); a imagem "
    "{nome!r} tem modo {modo!r} (8-bit ou colorido), que não preserva a "
    "resolução radiométrica — exporte os DN 16-bit da câmera térmica"
)


def carrega_termal(
    caminho: Union[str, Path],
    escala_c_por_dn: float = 0.01,
    offset_c: float = 0.0,
) -> np.ndarray:
    """Carrega radiometria térmica 16-bit e converte para temperatura [°C].

    Parameters
    ----------
    caminho : str | Path
        Arquivo PNG/TIFF grayscale 16-bit (modo PIL ``I;16``/``I``/``F``),
        típico de câmeras FLIR-type exportadas em DN (digital number).
    escala_c_por_dn : float
        Escala de conversão [°C/DN] aplicada como ``T = DN·escala + offset``.
        Default 0.01 °C/DN (centésimo de grau por DN).
    offset_c : float
        Deslocamento [°C] da conversão linear (ex.: 0.01/DN com DN = 27315 →
        0.0 °C quando offset = −273.15).

    Returns
    -------
    np.ndarray
        Campo de temperatura (H, W) [°C], float64.

    Raises
    ------
    ValueError
        Se a imagem for 8-bit ou colorida: a resolução radiométrica de um
        canal único 16-bit é obrigatória para anomalias ΔT sub-grau.
    """
    with Image.open(caminho) as imagem:
        modo = imagem.mode
        if modo in ("I;16", "I;16B", "I;16L", "I"):
            dn = np.asarray(imagem, dtype=np.float64)
        elif modo == "F":
            dn = np.asarray(imagem, dtype=np.float64)
        else:
            raise ValueError(_MENSAGEM_16BIT.format(nome=str(caminho), modo=modo))
    escala = float(escala_c_por_dn)
    if not np.isfinite(escala):
        raise ValueError("escala_c_por_dn deve ser finita [°C/DN]")
    return dn * escala + float(offset_c)


def mapa_anomalia_termal(
    temperatura_c: np.ndarray, percentile: float = 95.0
) -> np.ndarray:
    """Normaliza desvios térmicos em anomalia [0,1] com estatística robusta.

    Física: infiltração/umidade e desagregações internas mudam a emissividade
    e a condução térmica, gerando ΔT anômalos — zonas de provável dano
    oculto invisíveis na ortofoto (que só registra a superfície).

    Parameters
    ----------
    temperatura_c : np.ndarray
        Campo de temperatura (H, W) [°C]; valores não finitos produzem NaN
        na saída (a anomalia é indefinida onde não há medição).
    percentile : float
        Percentil [0,100] da distribuição de |T − mediana| [°C] que define
        a escala robusta: ``escala = P_percentile(|desvio|) − mediana(|desvio|)``
        e ``anomalia = clip(|T − mediana| / escala, 0, 1)``. Comportamento
        degenerado (ex.: > 95% dos pixels exatamente na mediana, fachada
        quase uniforme ⇒ P95 = 0): o fallback usa o desvio máximo finito
        [°C] como escala, de modo que a anomalia mais forte do mapa marque
        ≈ 1,0 em vez de ser apagada; imagem totalmente constante (desvio
        máximo = 0) gera mapa legitimamente todo zero (escala 1.0, no-op).

    Returns
    -------
    np.ndarray
        Mapa (H, W) em [0,1] (float64); NaN apenas onde a entrada não é
        finita. Fundo térmico uniforme ≈ 0; manchas anômalas → 1.

    Raises
    ------
    ValueError
        Se a entrada não for 2D, não tiver valores finitos, ou o percentil
        estiver fora de (0, 100].
    """
    t = np.asarray(temperatura_c, dtype=float)
    if t.ndim != 2 or t.size == 0:
        raise ValueError("temperatura_c deve ser um array 2D não vazio")
    if not (0.0 < float(percentile) <= 100.0):
        raise ValueError("percentile deve estar em (0, 100]")
    valido = np.isfinite(t)
    if not np.any(valido):
        raise ValueError("temperatura_c não possui valores finitos [°C]")

    mediana = float(np.median(t[valido]))
    desvio = np.abs(t - mediana)
    desvios_validos = desvio[valido]
    percentil = float(np.percentile(desvios_validos, float(percentile)))
    mediana_desvio = float(np.median(desvios_validos))
    # Escala robusta: patamar de corte menos a mediana dos desvios (remove o
    # "chão" térmico). Caso degenerado (> `percentile`% dos pixels exatamente
    # na mediana — fachada quase uniforme, típico em patrimônio): o percentil
    # dos desvios zera e a escala robusta degenera. O fallback é o desvio
    # máximo finito [°C], para que a anomalia mais forte do mapa marque ~1,0
    # em vez de ser apagada por uma escala nula. Se o desvio máximo também
    # for 0 (imagem totalmente constante), a escala vira 1.0 (no-op) e o mapa
    # é legítimamente todo zero — sem divisão por zero e sem NaN.
    escala = percentil - mediana_desvio
    if not np.isfinite(escala) or escala <= _EPS:
        desvio_max = float(desvios_validos.max())
        escala = desvio_max if desvio_max > _EPS else 1.0

    anomalia = np.full(t.shape, np.nan, dtype=float)
    anomalia[valido] = np.clip(desvio[valido] / escala, 0.0, 1.0)
    return anomalia


__all__ = ["carrega_termal", "mapa_anomalia_termal"]
