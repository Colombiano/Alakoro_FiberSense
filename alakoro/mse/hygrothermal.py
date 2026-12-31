"""
Alakoro FiberSense — Decomposição higrotérmica de deformação DSS (MSE)

Separa a deformação Brillouin (DSS) em três parcelas físicas:
    ε_DSS(t, z) = ε_cabo_termico(t, z) + ε_higroscopico(t, z) + ε_mecanico(t, z)

1. ε_cabo_termico: cross-sensibilidade Brillouin do cabo (≈ 20 µε/°C,
   Lalam et al., 2016), estimada a partir do DTS.
2. ε_higroscopico: higroexpansão da madeira em resposta à umidade relativa
   (UR), com atraso de difusão na peça (Glass & Zelinka, 2021; Anaf et al.,
   2020, *Sensors* 20:305). Usa base conjunta [EMC_efetivo, ΔUR] por canal,
   que abrange tanto a resposta defasada de longo prazo quanto a componente
   diária em quadratura — evitando que oscilações de umidade sejam confundidas
   com abertura de fissura ou creep/recalque.
3. ε_mecanico: residual contendo degraus estáticos de fissura, creep real e
   eventos mecânicos, preservando o nível DC e a tendência linear não enviesada.

Em alvenaria isotrópica (β_higro = 0), a parcela higroscópica é nula.
"""

from dataclasses import dataclass
from typing import List, Optional, Union

import numpy as np

from .materials import (
    D_EMC_D_UR_PADRAO,
    beta_higro_ue_rh,
    calcular_strain_higroscopico,
    resolver_material,
)

_SEGUNDOS_POR_DIA: float = 86400.0


@dataclass
class DecomposicaoDSS:
    """Componentes físicos da deformação DSS e coeficientes higroscópicos por canal."""

    termico_cabo_ue: np.ndarray
    higroscopico_ue: np.ndarray
    termico_substrato_ue: np.ndarray
    mecanico_ue: np.ndarray
    beta_ur_por_canal: np.ndarray


def _interpola_temporal(arr: np.ndarray, n_alvo: int) -> np.ndarray:
    """Interpola linearmente um array 1D ou 2D para `n_alvo` amostras temporais."""
    if arr.shape[0] == n_alvo:
        return arr
    eixo_origem = np.linspace(0.0, 1.0, arr.shape[0])
    eixo_alvo = np.linspace(0.0, 1.0, n_alvo)
    if arr.ndim == 1:
        return np.interp(eixo_alvo, eixo_origem, arr)
    return np.apply_along_axis(lambda col: np.interp(eixo_alvo, eixo_origem, col), 0, arr)


def _preencher_nans(y: np.ndarray) -> Optional[np.ndarray]:
    """Interpola lacunas NaN/Inf de uma série 1D; retorna None se < 25% válido."""
    valido = np.isfinite(y)
    if int(valido.sum()) < max(8, y.shape[0] // 4):
        return None
    if int(valido.sum()) == y.shape[0]:
        return y.copy()
    t = np.arange(y.shape[0], dtype=float)
    out = y.copy()
    out[~valido] = np.interp(t[~valido], t[valido], y[valido])
    return out


def estima_componente_higroscopico(
    serie: np.ndarray,
    ur_col: np.ndarray,
    dt_s: float,
    tau_s: float,
    beta_max_ue_rh: float,
) -> tuple[np.ndarray, float]:
    """Estima ε_hig(t) de um canal por mínimos quadrados conjuntos com tendência.

    Ajusta `y = γ0 + γ1·t + β1·EMC_eff + β2·ΔUR + r`, onde `EMC_eff` é a UR
    filtrada pelo atraso de difusão `tau_s` e `ΔUR` é a UR instantânea centrada.
    Juntos, `EMC_eff` e `ΔUR` formam uma base de duas quadraturas que remove
    integralmente a oscilação higroscópica diária e semanal, sem absorver o
    degrau estático nem a taxa linear de creep mecânico.

    Retorna `(higro_1d, beta_efetivo_ue_rh)`. Se a série for inválida ou o
    ajuste for degenerado, retorna `(zeros, 0.0)`.
    """
    n = serie.shape[0]
    y = _preencher_nans(serie)
    ur = _preencher_nans(ur_col)
    if y is None or ur is None or beta_max_ue_rh <= 0.0:
        return np.zeros(n), 0.0

    # EMC_eff unitário (β = 1 µε/%UR), centrado na primeira UR válida.
    emc_eff = calcular_strain_higroscopico(ur, dt_s, tau_s, 1.0)
    ur_centrada = ur - float(np.mean(ur))
    t_dias = np.arange(n, dtype=float) * (dt_s / _SEGUNDOS_POR_DIA)

    A = np.column_stack([np.ones(n), t_dias, emc_eff, ur_centrada])
    with np.errstate(invalid="ignore", divide="ignore"):
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    if not np.all(np.isfinite(coef)):
        return np.zeros(n), 0.0

    beta1 = float(np.clip(coef[2], -beta_max_ue_rh, beta_max_ue_rh))
    beta2 = float(np.clip(coef[3], -beta_max_ue_rh, beta_max_ue_rh))
    higro = beta1 * emc_eff + beta2 * ur_centrada
    # magnitude efetiva do acoplamento UR -> strain (µε/%UR)
    beta_efetivo = float(np.hypot(beta1, beta2))
    return higro, beta_efetivo


def decompoe_deformacao_dss(
    dss: np.ndarray,
    dts: Optional[np.ndarray] = None,
    ur_pct: Optional[Union[np.ndarray, List[float]]] = None,
    coef_termico_cabo_ue_k: float = 20.0,
    material: Union[str, List[str]] = "madeira_tropical",
    orientacao: Union[str, List[str]] = "longitudinal",
    tau_higro_s: float = 12.0 * 3600.0,
    fs_dss_hz: float = 1.0 / 60.0,
    beta_ue_rh: Optional[float] = None,
    beta_ur_max: float = 800.0,
) -> DecomposicaoDSS:
    """Decompõe o campo DSS `(n_t, n_z)` em parcelas térmica, higroscópica e mecânica.

    Parameters
    ----------
    dss : np.ndarray
        Deformação Brillouin 2D `(n_t, n_z)` em µε.
    dts : np.ndarray, opcional
        Temperatura 2D `(n_t, n_z)` em °C (ou `(n_t,)` ambiental) para remover
        a cross-sensibilidade Brillouin do cabo.
    ur_pct : array-like, opcional
        Umidade relativa [%] 1D `(n_t,)` ou 2D `(n_t, n_z)`. Quando ausente,
        nenhuma remoção higroscópica é feita (comportamento legado).
    coef_termico_cabo_ue_k : float
        Sensibilidade térmica do cabo [µε/°C]. Default: 20.0.
    material, orientacao : str ou list[str]
        Material e orientação fibra-veio (escalar ou lista por canal). Alvenaria
        tem β_higro = 0 e não recebe remoção higroscópica.
    tau_higro_s : float
        Constante de tempo de difusão de umidade [s]. Default: 12 h.
    fs_dss_hz : float
        Taxa de amostragem do DSS [Hz].
    beta_ue_rh : float, opcional
        Se informado (> 0), fixa o ganho higroscópico [µε/%UR] em vez de
        estimá-lo por regressão conjunta (modo prior + atraso causal).
    beta_ur_max : float
        Teto físico para o ganho higroscópico estimado [µε/%UR]. Default: 800.
    """
    dss_arr = np.asarray(dss, dtype=float)
    if dss_arr.ndim != 2:
        raise ValueError(f"dss deve ser 2D (n_t, n_z); recebido shape {dss_arr.shape}")
    n_t, n_z = dss_arr.shape
    dt_s = 1.0 / float(fs_dss_hz)

    if dts is not None:
        dts_arr = np.asarray(dts, dtype=float)
        if dts_arr.ndim == 1:
            dts_arr = _interpola_temporal(dts_arr, n_t)[:, None] * np.ones((1, n_z))
        elif dts_arr.ndim == 2:
            if dts_arr.shape[1] != n_z:
                raise ValueError("dts e dss devem ter o mesmo número de canais")
            dts_arr = _interpola_temporal(dts_arr, n_t)
        else:
            raise ValueError("dts deve ser 1D (n_t,) ou 2D (n_t, n_z)")
        delta_t = dts_arr - np.nanmedian(dts_arr, axis=0, keepdims=True)
        termico_cabo = coef_termico_cabo_ue_k * delta_t
        termico_cabo = np.where(np.isfinite(termico_cabo), termico_cabo, 0.0)
    else:
        termico_cabo = np.zeros_like(dss_arr)

    dss_sem_cabo = dss_arr - termico_cabo
    higro = np.zeros_like(dss_arr)
    betas = np.zeros(n_z)

    if ur_pct is not None:
        ur_arr = np.asarray(ur_pct, dtype=float)
        if ur_arr.ndim == 1:
            ur_2d = _interpola_temporal(ur_arr, n_t)[:, None] * np.ones((1, n_z))
        elif ur_arr.ndim == 2 and ur_arr.shape[1] == n_z:
            ur_2d = _interpola_temporal(ur_arr, n_t)
        else:
            raise ValueError(f"ur_pct deve ter shape ({n_t},) ou ({n_t}, {n_z}); recebido {ur_arr.shape}")

        materiais = [material] * n_z if isinstance(material, str) else list(material)
        if not isinstance(orientacao, str) and len(orientacao) != n_z:
            raise ValueError(f"orientacao por canal deve ter {n_z} elementos")
        for z in range(n_z):
            props = resolver_material(materiais[z], usar_cpp=False)
            if not props.is_ortotropico:
                continue
            if beta_ue_rh is not None and beta_ue_rh > 0.0:
                col_ur = _preencher_nans(ur_2d[:, z])
                if col_ur is not None:
                    higro[:, z] = calcular_strain_higroscopico(col_ur, dt_s, tau_higro_s, float(beta_ue_rh))
                    betas[z] = float(beta_ue_rh)
            else:
                # Juntas restringidas amplificam o ganho local além do campo livre
                # (Anaf et al., 2020: 45–85 µε/%UR sazonal; degraus de 60–70 µε/%UR).
                beta_catalogo = beta_higro_ue_rh(props, "transversal", D_EMC_D_UR_PADRAO)
                beta_teto = min(float(beta_ur_max), max(250.0, 1.5 * beta_catalogo))
                higro[:, z], betas[z] = estima_componente_higroscopico(
                    dss_sem_cabo[:, z],
                    ur_2d[:, z],
                    dt_s,
                    tau_higro_s,
                    beta_teto,
                )

    mecanico = dss_sem_cabo - higro
    return DecomposicaoDSS(
        termico_cabo_ue=termico_cabo,
        higroscopico_ue=higro,
        termico_substrato_ue=np.zeros_like(dss_arr),
        mecanico_ue=mecanico,
        beta_ur_por_canal=betas,
    )
