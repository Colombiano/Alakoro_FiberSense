"""
Alakoro FiberSense — Inspeção e políticas de qualidade de dados (CL-01 / J-03).

Centraliza a detecção de amostras não finitas (NaN/±Inf) e canais mortos, além
das políticas explícitas de tratamento (``nan_policy``) usadas pelos wrappers
Python antes de chamar os kernels C++20, que rejeitam NaN/Inf por padrão.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Tuple

import numpy as np

POLITICAS_NAN: Tuple[str, ...] = ("raise", "interpolate", "zero", "preserve")


def inspect_channel_validity(
    data: np.ndarray,
    dead_channel_eps: float = 1e-9,
) -> Dict[str, Any]:
    """Inspeciona amostras não finitas e canais inválidos/mortos de um array 2D.

    Parameters
    ----------
    data : np.ndarray
        Array 2D `(n_times, n_channels)` (tempo × canais/profundidade).
    dead_channel_eps : float, opcional
        Limiar de desvio-padrão temporal (entre amostras finitas) abaixo do
        qual um canal é considerado morto (padrão: 1e-9). Canais sem nenhuma
        amostra finita também são marcados como mortos.

    Returns
    -------
    dict
        Dicionário com:
        - ``nonfinite_mask`` (`np.ndarray` bool 2D): amostras NaN ou ±Inf;
        - ``n_nonfinite``, ``n_nan``, ``n_inf`` (`int`): contagens de amostras;
        - ``invalid_channel_mask`` (`np.ndarray` bool 1D): canais com ao menos
          uma amostra não finita;
        - ``n_invalid_channels`` (`int`): total de canais inválidos;
        - ``dead_channel_mask`` (`np.ndarray` bool 1D): canais sem amostras
          finitas ou com variância nula/desprezível;
        - ``n_dead_channels`` (`int`): total de canais mortos.
    """
    arr = np.asarray(data)
    if arr.ndim != 2:
        raise ValueError(
            f"inspect_channel_validity espera array 2D (time, channels); recebido {arr.ndim}D"
        )
    if not np.issubdtype(arr.dtype, np.number):
        raise TypeError("inspect_channel_validity requer array numérico")
    if isinstance(dead_channel_eps, (bool, np.bool_)):
        raise ValueError("dead_channel_eps deve ser numérico finito e >= 0")
    eps = float(dead_channel_eps)
    if not np.isfinite(eps) or eps < 0.0:
        raise ValueError("dead_channel_eps deve ser finito e >= 0")

    finite = np.isfinite(arr)
    nonfinite_mask = ~finite
    n_nan = int(np.count_nonzero(np.isnan(arr)))
    n_inf = int(np.count_nonzero(np.isinf(arr)))
    invalid_channel_mask = ~finite.all(axis=0)

    n_valid = finite.sum(axis=0)
    std = np.zeros(arr.shape[1], dtype=np.float64)
    enough = n_valid >= 2
    if np.any(enough):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            std[enough] = np.nanstd(arr[:, enough].astype(np.float64, copy=False), axis=0)
    dead_channel_mask = (n_valid == 0) | (std <= eps)

    return {
        "nonfinite_mask": nonfinite_mask,
        "n_nonfinite": n_nan + n_inf,
        "n_nan": n_nan,
        "n_inf": n_inf,
        "invalid_channel_mask": invalid_channel_mask,
        "n_invalid_channels": int(np.count_nonzero(invalid_channel_mask)),
        "dead_channel_mask": dead_channel_mask,
        "n_dead_channels": int(np.count_nonzero(dead_channel_mask)),
    }


def sanitize_nonfinite(
    data: np.ndarray,
    policy: str = "raise",
    invalid_value: float = np.nan,
) -> np.ndarray:
    """Aplica a política ``policy`` sobre amostras NaN/±Inf de um array 2D.

    Nunca modifica ``data`` in-place; sempre retorna um array `float64` novo.

    Parameters
    ----------
    data : np.ndarray
        Array 2D `(n_times, n_channels)`.
    policy : str, opcional
        - ``"raise"`` (padrão): lança ``ValueError`` se houver NaN/±Inf;
        - ``"interpolate"``: interpola linearmente ao longo do tempo em cada
          canal que tenha amostras finitas; canais 100% inválidos recebem
          ``invalid_value`` (NaN por padrão) e permanecem sinalizados;
        - ``"zero"``: substitui NaN/±Inf por ``0.0``;
        - ``"preserve"``: apenas copia os dados sem alterar NaN/±Inf (para
          rotinas que mascaram caudas intencionalmente com NaN).
    invalid_value : float, opcional
        Valor usado em canais sem nenhuma amostra finita quando
        ``policy="interpolate"`` (padrão: ``np.nan``).

    Returns
    -------
    np.ndarray
        Array `float64` 2D tratado conforme ``policy``.
    """
    if policy not in POLITICAS_NAN:
        raise ValueError(f"nan_policy desconhecida: {policy!r}; use uma de {POLITICAS_NAN}")
    arr = np.asarray(data, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(
            f"sanitize_nonfinite espera array 2D (time, channels); recebido {arr.ndim}D"
        )

    finite = np.isfinite(arr)
    if finite.all():
        return arr.copy()

    if policy == "raise":
        primeiro = np.argwhere(~finite)[0]
        raise ValueError(
            f"Dados contêm {int(np.count_nonzero(~finite))} amostra(s) NaN/Inf "
            f"(primeira no índice {tuple(int(i) for i in primeiro)}); "
            "use nan_policy='interpolate', 'zero' ou 'preserve' para tratá-las"
        )
    if policy == "preserve":
        return arr.copy()
    if policy == "zero":
        return np.where(finite, arr, 0.0)

    fill = float(invalid_value)
    out = arr.copy()
    t = np.arange(out.shape[0], dtype=np.float64)
    for c in range(out.shape[1]):
        col = out[:, c]
        valid = finite[:, c]
        n_valid = int(np.count_nonzero(valid))
        if n_valid == 0:
            col[:] = fill
        elif n_valid == 1:
            col[:] = col[valid][0]
        elif n_valid < out.shape[0]:
            col[~valid] = np.interp(t[~valid], t[valid], col[valid])
    return out


def resumir_quality_flags(flags: Dict[str, Any], nan_policy: str) -> Dict[str, Any]:
    """Extrai contadores escalares JSON-safe para `PatchAttrs` e `quality_flags`."""
    return {
        "n_nonfinite": int(flags["n_nonfinite"]),
        "n_invalid_channels": int(flags["n_invalid_channels"]),
        "n_dead_channels": int(flags["n_dead_channels"]),
        "nan_policy": str(nan_policy),
    }


__all__ = [
    "POLITICAS_NAN",
    "inspect_channel_validity",
    "sanitize_nonfinite",
    "resumir_quality_flags",
]
