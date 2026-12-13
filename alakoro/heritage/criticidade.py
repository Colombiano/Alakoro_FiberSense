"""
Alakoro FiberSense — Mapa de criticidade SHM para heritage planning.
SHM criticality map for heritage fiber planning.

Combina as evidências de dano disponíveis na etapa 2 em um único mapa
normalizado [0,1] para o roteador C++20 (`alakoro_core.planeja_rota_heranca`):

- densidade de fissuras [0,1] (detecção clássica ou inferência ONNX),
  ponderada pela orientação da tangente: fissuras DIAGONAIS (|sin(2θ)| alto,
  θ a ~45°) indicam cortes de bordo/esquina e pesam mais que fissuras
  horizontais/verticais (juntas de argamassa planejadas);
- anomalia térmica [0,1] (`alakoro.heritage.termografia`) — dano oculto;
- regiões prioritárias (máscara 0/1) — bases de torre, vergas, arcos.

Combines crack density (orientation-weighted: diagonals weigh more than
planned mortar joints), thermal anomalies and priority structural regions
into one [0,1] criticality map for the C++ router.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy import ndimage

_EPS = 1.0e-12


@dataclass
class PesosCriticidade:
    """Pesos calibráveis do mapa de criticidade (aplicável via `aplica_calibracao`).

    Os campos com default viram atributos de classe, de modo que
    `alakoro.processing.calibration.aplica_calibracao` aplica uma calibração
    Lua ponto a ponto — mesmo padrão de `ConfigPlanejamentoHeranca`.

    Parameters
    ----------
    peso_fissura : float
        Peso da contribuição base (densidade de fissuras) [adimensional];
        com o padrão 0.7, há folga para as demais fontes antes do clip em 1.
    peso_termal : float
        Peso da anomalia térmica [adimensional] (dano oculto/umidade).
    peso_regiao : float
        Peso das regiões prioritárias [adimensional] (máscara 0/1 de
        elementos estruturais críticos: base de torre, vergas, arcos).
    fator_diagonal : float
        Fator multiplicativo máximo [adimensional] da contribuição de
        fissuras quando |sin(2θ)| = 1 (tangente a ~45°); fissuras
        horizontais/verticais (θ = 0 ou π/2) mantêm fator 1 (juntas de
        argamassa). Pode ser sobrescrito por `regras` em `combina_criticidade`.
    """

    peso_fissura: float = 0.7
    peso_termal: float = 0.2
    peso_regiao: float = 0.2
    fator_diagonal: float = 1.5


def _grade_referencia(*mapas: Optional[np.ndarray]) -> tuple:
    """Shape 2D do primeiro mapa não nulo (define a grade da criticidade)."""
    for mapa in mapas:
        if mapa is not None:
            shape = np.asarray(mapa).shape
            if len(shape) != 2:
                raise ValueError("mapas de entrada devem ser 2D")
            return shape
    raise ValueError("forneça ao menos um mapa de entrada (densidade, anomalia térmica ou regiões)")


def _reamostra(mapa: np.ndarray, shape: tuple) -> np.ndarray:
    """Reamostragem bilinear (scipy `zoom` ordem 1) para a grade de destino."""
    a = np.asarray(mapa, dtype=float)
    if a.ndim != 2:
        raise ValueError("mapas de entrada devem ser 2D")
    if a.shape == shape:
        return a
    fator = (shape[0] / a.shape[0], shape[1] / a.shape[1])
    return ndimage.zoom(a, fator, order=1)


def combina_criticidade(
    *,
    densidade: Optional[np.ndarray] = None,
    orientacao_rad: Optional[np.ndarray] = None,
    anomalia_termal: Optional[np.ndarray] = None,
    regioes_prioritarias: Optional[np.ndarray] = None,
    pesos: Optional[PesosCriticidade] = None,
    regras: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """Combina evidências de dano em um mapa de criticidade normalizado [0,1].

    Modelo aditivo com regra de orientação multiplicativa::

        crit = peso_fissura · densidade · (1 + (fator_diagonal − 1)·|sin 2θ|)
             + peso_termal · anomalia_termal
             + peso_regiao · regioes_prioritarias
        crit ← clip(crit, 0, 1)

    Parameters
    ----------
    densidade : np.ndarray, opcional
        Mapa 2D [0,1] de densidade de fissuras (mesmo contrato de
        `mapa_orientacao_densidade`). Obrigatório se `orientacao_rad` for
        fornecido (a regra de orientação pondera a contribuição da fissura).
    orientacao_rad : np.ndarray, opcional
        Mapa 2D da tangente da fissura [rad] em [0, π) (mesma semântica do
        backend ONNX); pixels não finitos são tratados como fator 1.
    anomalia_termal : np.ndarray, opcional
        Mapa 2D [0,1] de anomalia térmica (°C → [0,1]); NaN é tratado como
        0 (sem evidência). Shape diferente da grade é reamostrado por
        interpolação bilinear.
    regioes_prioritarias : np.ndarray, opcional
        Máscara 2D 0/1 dos elementos estruturais críticos (base de torre,
        vergas, arcos); clipada para [0,1] após reamostragem se necessário.
    pesos : PesosCriticidade, opcional
        Pesos do modelo aditivo (padrão: dataclass).
    regras : dict, opcional
        Sobrescritas pontuais das regras; aceita ``fator_diagonal`` (mesma
        unidade [adimensional] do campo homônimo de `PesosCriticidade`).

    Returns
    -------
    np.ndarray
        Mapa 2D (grade de `densidade`, ou do primeiro mapa fornecido) em
        [0,1], float64. Levanta ValueError se restar qualquer valor não
        finito (guard CL-01 equivalente a std::isfinite).

    Raises
    ------
    ValueError
        Se nenhum mapa for fornecido, `orientacao_rad` vier sem `densidade`,
        ou o resultado contiver valores não finitos.
    """
    pw = pesos or PesosCriticidade()
    regras = dict(regras or {})
    fator_diagonal = float(regras.get("fator_diagonal", pw.fator_diagonal))
    if fator_diagonal < 1.0:
        raise ValueError("fator_diagonal deve ser >= 1 (1 desativa a regra de orientação)")

    shape = _grade_referencia(densidade, anomalia_termal, regioes_prioritarias)
    criticidade = np.zeros(shape, dtype=float)

    if densidade is not None:
        d = np.clip(_reamostra(densidade, shape), 0.0, 1.0)
        d = np.where(np.isfinite(d), d, 0.0)
        fator = np.ones(shape, dtype=float)
        if orientacao_rad is not None:
            o = _reamostra(orientacao_rad, shape)
            o_limpo = np.where(np.isfinite(o), o, 0.0)
            sin2 = np.abs(np.sin(2.0 * o_limpo))
            fator = 1.0 + (fator_diagonal - 1.0) * np.where(np.isfinite(o), sin2, 0.0)
        criticidade += float(pw.peso_fissura) * d * fator
    elif orientacao_rad is not None:
        raise ValueError("orientacao_rad exige densidade para ponderar a regra de orientação")

    if anomalia_termal is not None:
        a = _reamostra(anomalia_termal, shape)
        a = np.where(np.isfinite(a), np.clip(a, 0.0, 1.0), 0.0)
        criticidade += float(pw.peso_termal) * a

    if regioes_prioritarias is not None:
        r = _reamostra(regioes_prioritarias, shape)
        criticidade += float(pw.peso_regiao) * np.clip(np.nan_to_num(r, nan=0.0), 0.0, 1.0)

    criticidade = np.clip(criticidade, 0.0, 1.0)
    if not np.all(np.isfinite(criticidade)):
        raise ValueError("mapa de criticidade contém valores não finitos (NaN/inf)")
    return criticidade


__all__ = ["PesosCriticidade", "combina_criticidade"]
