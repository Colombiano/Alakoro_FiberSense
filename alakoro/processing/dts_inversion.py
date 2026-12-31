"""
Alakoro FiberSense — Inversão Térmica DTS (Fase 7, achado F-01 da auditoria)
DTS Thermal Inversion / Inversão térmica DTS

Camada Python do problema inverso de estimar forças térmicas por intervalo
perfurado a partir de perfis de temperatura DTS: modelo direto 1D transiente
de condução (Euler implícito, Neumann homogêneo espelhado, fontes boxcar
normalizadas), operador direto G, inversão de Tikhonov por equações normais
e escolha de λ pela curva L (Hansen, 1992). Delega ao núcleo C++20 do
`alakoro_core` quando as bindings estão disponíveis e oferece fallback NumPy
puro (mesmo esquema numérico) quando não estão. Unidades: temperatura [°C],
forças térmicas [°C/s], profundidades [m], difusividade [m²/s], tempo [s].

Python layer for the DTS thermal inverse problem — per-interval thermal force
estimation from DTS temperature profiles. Delegates to the C++20 core
(`alakoro_core`) when available, with a pure-NumPy fallback (same numerical
scheme) otherwise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:  # núcleo C++20 (Fase 7) — inversão térmica DTS
    from alakoro_core import (
        dts_forward_model_1d_d as _cpp_forward,
        monta_operador_g_d as _cpp_monta_g,
        aplica_operador_g_d as _cpp_aplica_g,
        inversao_tikhonov_d as _cpp_tikhonov,
        curva_l_d as _cpp_curva_l,
        inverte_perfil_termico_d as _cpp_inverte,
    )

    _CPP_INVERSAO_DISPONIVEL = True
except ImportError:  # pragma: no cover - extensão C++ opcional
    _cpp_forward = None
    _cpp_monta_g = None
    _cpp_aplica_g = None
    _cpp_tikhonov = None
    _cpp_curva_l = None
    _cpp_inverte = None
    _CPP_INVERSAO_DISPONIVEL = False

__all__ = [
    "modelo_direto_1d",
    "monta_operador_g",
    "aplica_operador_g",
    "inversao_tikhonov",
    "curva_l",
    "invert_thermal_flow_profile",
    "carrega_config_inversao",
]

_MENSAGEM_LUA = (
    "Configuração de inversão em Lua requer o extra 'mse' (lupa): "
    "pip install 'alakoro-fibersense[mse]'. Alternativa: passe a configuração "
    "como dict Python para invert_thermal_flow_profile(cfg=...)."
)

_FAIXA_LAMBDA_PADRAO = (1.0e-4, 1.0e2)


# ─── validações comuns (CL-01: finitude explícita) ───


def _exige_finito(valor: float, nome: str) -> float:
    """Converte para float e exige finitude, com mensagem PT (CL-01)."""
    v = float(valor)
    if not np.isfinite(v):
        raise ValueError(f"{nome} deve ser finito; recebido {v!r}")
    return v


def _valida_malha_tempo(dz_m, alpha_m2_s, dt_s, n_z, n_passos) -> Tuple[float, float, float, int, int]:
    """Valida parâmetros de malha/tempo comuns ao forward model e a G."""
    dz = _exige_finito(dz_m, "dz_m")
    alpha = _exige_finito(alpha_m2_s, "alpha_m2_s")
    dt = _exige_finito(dt_s, "dt_s")
    if dz <= 0.0:
        raise ValueError(f"dz_m deve ser > 0 [m]; recebido {dz!r}")
    if alpha <= 0.0:
        raise ValueError(f"alpha_m2_s deve ser > 0 [m²/s]; recebido {alpha!r}")
    if dt <= 0.0:
        raise ValueError(f"dt_s deve ser > 0 [s]; recebido {dt!r}")
    n_z = int(n_z)
    n_passos = int(n_passos)
    if n_z < 3:
        raise ValueError(f"n_z deve ser >= 3; recebido {n_z}")
    if n_passos < 1:
        raise ValueError(f"n_passos deve ser >= 1; recebido {n_passos}")
    return dz, alpha, dt, n_z, n_passos


def _valida_fontes(fonte_centros_m, fonte_meias_larguras_m) -> Tuple[np.ndarray, np.ndarray]:
    """Valida centros/meias-larguras das fontes; retorna arrays float64."""
    centros = np.asarray(fonte_centros_m, dtype=np.float64)
    meias = np.asarray(fonte_meias_larguras_m, dtype=np.float64)
    if centros.ndim != 1 or meias.ndim != 1:
        raise ValueError("fonte_centros_m e fonte_meias_larguras_m devem ser arrays 1D")
    if centros.size == 0:
        raise ValueError("pelo menos uma fonte (intervalo perfurado) é necessária")
    if centros.shape != meias.shape:
        raise ValueError(
            "fonte_centros_m e fonte_meias_larguras_m devem ter o mesmo tamanho; "
            f"recebidos {centros.shape} e {meias.shape}"
        )
    if not np.all(np.isfinite(centros)):
        raise ValueError("fonte_centros_m contém valores NaN/Inf (CL-01)")
    if not np.all(np.isfinite(meias)):
        raise ValueError("fonte_meias_larguras_m contém valores NaN/Inf (CL-01)")
    if np.any(meias <= 0.0):
        raise ValueError("fonte_meias_larguras_m deve ser > 0 [m] em todas as fontes")
    return centros, meias


def _valida_indices_observacao(indices_observacao, n_passos: int) -> np.ndarray:
    """Valida índices de observação: inteiros, ordenados, em [0, n_passos)."""
    indices = np.asarray(indices_observacao)
    if indices.size == 0:
        raise ValueError("indices_observacao não pode ser vazio")
    if not np.issubdtype(indices.dtype, np.integer):
        if np.issubdtype(indices.dtype, np.floating) and np.all(np.isfinite(indices) & (indices == np.floor(indices))):
            indices = indices.astype(np.int64)
        else:
            raise ValueError("indices_observacao deve conter apenas inteiros")
    indices = indices.astype(np.int64, copy=False)
    if np.any(indices < 0) or np.any(indices >= n_passos):
        raise ValueError(
            f"indices_observacao deve estar em [0, n_passos={n_passos}); "
            f"recebido min={int(indices.min())}, max={int(indices.max())}"
        )
    if np.any(np.diff(indices) <= 0):
        raise ValueError("indices_observacao deve ser estritamente crescente")
    return indices


def _valida_g_d(G, dados) -> Tuple[np.ndarray, np.ndarray]:
    """Valida o operador G (2D) e o vetor de dados d; retorna ambos float64."""
    G_arr = np.asarray(G, dtype=np.float64)
    d_arr = np.asarray(dados, dtype=np.float64)
    if G_arr.ndim != 2:
        raise ValueError(f"G deve ser uma matriz 2D (n_obs_total, n_fontes); recebido {G_arr.ndim}D")
    n_obs_total, n_fontes = G_arr.shape
    if n_obs_total < 1 or n_fontes < 1:
        raise ValueError("G deve ter n_obs_total e n_fontes >= 1")
    if d_arr.ndim != 1:
        raise ValueError(f"dados deve ser um vetor 1D; recebido {d_arr.ndim}D")
    if d_arr.size != n_obs_total:
        raise ValueError(
            f"dados deve ter tamanho n_obs_total (= n_obs * n_z = {n_obs_total}); " f"recebido {d_arr.size}"
        )
    if not np.all(np.isfinite(G_arr)):
        raise ValueError("G contém valores NaN/Inf (CL-01)")
    if not np.all(np.isfinite(d_arr)):
        raise ValueError("dados contém valores NaN/Inf (CL-01)")
    return G_arr, d_arr


def _valida_diff_order(diff_order: int) -> int:
    """Valida a ordem do operador de diferenças L."""
    ordem = int(diff_order)
    if ordem not in (0, 1, 2):
        raise ValueError(f"diff_order deve ser 0, 1 ou 2; recebido {diff_order!r}")
    return ordem


# ─── fallback NumPy puro (mesmo esquema do C++20) ───


def _sistema_implicito_numpy(n_z: int, r: float) -> np.ndarray:
    """Matriz densa A = tridiag(−r, 1+2r, −r), simétrica, com Neumann
    espelhado (2ª ordem): o coeficiente da diagonal secundária é dobrado nas
    duas extremidades (mesma convenção simétrica do C++20, que usa um único
    vetor de off-diagonal para ambos os lados)."""
    A = np.zeros((n_z, n_z), dtype=np.float64)
    i = np.arange(n_z)
    A[i, i] = 1.0 + 2.0 * r
    A[i[:-1], i[:-1] + 1] = -r
    A[i[:-1] + 1, i[:-1]] = -r
    A[0, 1] = A[1, 0] = -2.0 * r  # Neumann 2ª ordem no nó 0
    A[n_z - 1, n_z - 2] = A[n_z - 2, n_z - 1] = -2.0 * r  # Neumann no nó n_z−1
    return A


def _fonte_boxcar_dt_numpy(
    z0_m: float,
    dz_m: float,
    n_z: int,
    centro_m: float,
    meia_largura_m: float,
    forca: float,
    dt_s: float,
) -> np.ndarray:
    """Termo fonte boxcar normalizado (integral 1 em z) multiplicado por Δt."""
    s_dt = np.zeros(n_z, dtype=np.float64)
    altura_dt = forca * dt_s / (2.0 * meia_largura_m)
    tol = meia_largura_m * np.finfo(np.float64).eps * 8.0 + dz_m * np.finfo(np.float64).eps * 8.0
    z = z0_m + np.arange(n_z, dtype=np.float64) * dz_m
    s_dt[np.abs(z - centro_m) <= meia_largura_m + tol] = altura_dt
    return s_dt


def _forward_model_numpy(
    z0_m,
    n_z,
    dz_m,
    alpha_m2_s,
    dt_s,
    n_passos,
    fonte_centros_m,
    fonte_meias_larguras_m,
    forcas,
    indices_observacao,
) -> np.ndarray:
    """Forward model 1D em NumPy: Euler implícito, Neumann, boxcar."""
    dz, alpha, dt, n_z, n_passos = _valida_malha_tempo(dz_m, alpha_m2_s, dt_s, n_z, n_passos)
    centros, meias = _valida_fontes(fonte_centros_m, fonte_meias_larguras_m)
    forcas = np.asarray(forcas, dtype=np.float64)
    if forcas.ndim != 1 or forcas.size != centros.size:
        raise ValueError(f"forcas deve ter tamanho n_fontes (= {centros.size}); recebido {forcas.shape}")
    if not np.all(np.isfinite(forcas)):
        raise ValueError("forcas contém valores NaN/Inf (CL-01)")
    indices = _valida_indices_observacao(indices_observacao, n_passos)

    r = alpha * dt / (dz * dz)
    A = _sistema_implicito_numpy(n_z, r)
    # Fonte total Δt·s(z): soma das boxcars (linear nas forças).
    fonte_dt = np.zeros(n_z, dtype=np.float64)
    for j in range(centros.size):
        fonte_dt += _fonte_boxcar_dt_numpy(z0_m, dz, n_z, centros[j], meias[j], forcas[j], dt)

    T = np.zeros(n_z, dtype=np.float64)
    saida = np.zeros((indices.size, n_z), dtype=np.float64)
    cursor = 0
    for k in range(n_passos):
        T = np.linalg.solve(A, T + fonte_dt)
        if cursor < indices.size and indices[cursor] == k:
            saida[cursor] = T
            cursor += 1
    return saida


def _acumula_ltl_numpy(n_f: int, lambda2: float, diff_order: int) -> np.ndarray:
    """LᵀL montado por bandas (ordem 0/1/2), espelhando o C++20."""
    L = np.zeros((n_f, n_f), dtype=np.float64)
    if diff_order == 0:
        L[np.arange(n_f), np.arange(n_f)] = 1.0
    elif diff_order == 1:
        if n_f < 2:
            raise ValueError("inversao_tikhonov: diff_order=1 exige n_fontes >= 2")
        for i in range(n_f):
            L[i, i] = 2.0 if 0 < i < n_f - 1 else 1.0
            if i + 1 < n_f:
                L[i, i + 1] = -1.0
                L[i + 1, i] = -1.0
    else:
        if n_f < 3:
            raise ValueError("inversao_tikhonov: diff_order=2 exige n_fontes >= 3")
        for i in range(n_f):
            if i == 0 or i == n_f - 1:
                d = 1.0
            elif i == 1 or i == n_f - 2:
                d = 5.0
            else:
                d = 6.0
            L[i, i] = d
            if i + 1 < n_f:
                o1 = -2.0 if (i == 0 or i == n_f - 2) else -4.0
                L[i, i + 1] = o1
                L[i + 1, i] = o1
            if i + 2 < n_f:
                L[i, i + 2] = 1.0
                L[i + 2, i] = 1.0
    return lambda2 * L


def _tikhonov_numpy(G, dados, lambda_, diff_order) -> np.ndarray:
    """Tikhonov por equações normais: (GᵀG + λ²LᵀL) m = Gᵀd via NumPy."""
    n_obs_total, n_f = G.shape
    A = G.T @ G
    A += _acumula_ltl_numpy(n_f, lambda_ * lambda_, diff_order)
    b = G.T @ dados
    try:
        return np.linalg.solve(A, b)
    except np.linalg.LinAlgError as exc:
        raise ValueError(
            "matriz do sistema (GᵀG + λ²LᵀL) é singular ou mal condicionada; " "aumente lambda ou verifique as fontes"
        ) from exc


def _norma_operador_l(m: np.ndarray, diff_order: int) -> float:
    """‖L·m‖₂ para os operadores de diferenças de ordem 0/1/2."""
    if diff_order == 0:
        return float(np.linalg.norm(m))
    if diff_order == 1:
        if m.size < 2:
            raise ValueError("diff_order=1 exige n_fontes >= 2")
        return float(np.linalg.norm(np.diff(m)))
    if m.size < 3:
        raise ValueError("diff_order=2 exige n_fontes >= 3")
    return float(np.linalg.norm(m[2:] - 2.0 * m[1:-1] + m[:-2]))


def _curvaturas_loglog(rho: np.ndarray, eta: np.ndarray) -> Tuple[np.ndarray, int]:
    """Curvatura da polilinha (log ρ, log η) por triplas (círculo circumscrito)."""
    n = rho.size
    curvaturas = np.zeros(n, dtype=np.float64)
    x = np.log(rho)
    y = np.log(eta)
    indice_otimo = 0
    kappa_max = 0.0
    for i in range(1, n - 1):
        a = float(np.hypot(x[i] - x[i - 1], y[i] - y[i - 1]))
        b = float(np.hypot(x[i + 1] - x[i], y[i + 1] - y[i]))
        c = float(np.hypot(x[i + 1] - x[i - 1], y[i + 1] - y[i - 1]))
        cruz = abs((x[i] - x[i - 1]) * (y[i + 1] - y[i]) - (y[i] - y[i - 1]) * (x[i + 1] - x[i]))
        if a * b * c > 0.0:
            curvaturas[i] = 2.0 * cruz / (a * b * c)
        if curvaturas[i] > kappa_max:
            kappa_max = curvaturas[i]
            indice_otimo = i
    return curvaturas, indice_otimo


def _curva_l_numpy(G, dados, lambdas, diff_order) -> Dict[str, Any]:
    """Curva L em NumPy: ρ, η e curvatura log-log por λ (Hansen, 1992)."""
    lambdas_arr = np.asarray(lambdas, dtype=np.float64)
    if lambdas_arr.ndim != 1 or lambdas_arr.size < 3:
        raise ValueError("lambdas deve ser um vetor com pelo menos 3 pontos")
    if not np.all(np.isfinite(lambdas_arr)):
        raise ValueError("lambdas contém valores NaN/Inf (CL-01)")
    if np.any(lambdas_arr <= 0.0):
        raise ValueError("todos os lambdas devem ser > 0")
    if np.any(np.diff(lambdas_arr) <= 0.0):
        raise ValueError("lambdas deve ser estritamente crescente")

    n_l = lambdas_arr.size
    rho = np.zeros(n_l, dtype=np.float64)
    eta = np.zeros(n_l, dtype=np.float64)
    for i in range(n_l):
        m = _tikhonov_numpy(G, dados, float(lambdas_arr[i]), diff_order)
        residuo = G @ m - dados
        rho[i] = float(np.linalg.norm(residuo))
        eta[i] = _norma_operador_l(m, diff_order)
    curvaturas, indice_otimo = _curvaturas_loglog(rho, eta)
    return {
        "lambdas": lambdas_arr,
        "rho": rho,
        "eta": eta,
        "curvaturas": curvaturas,
        "indice_otimo": int(indice_otimo),
    }


# ─── API pública ───


def modelo_direto_1d(
    z0_m: float,
    n_z: int,
    dz_m: float,
    alpha_m2_s: float,
    dt_s: float,
    n_passos: int,
    fonte_centros_m,
    fonte_meias_larguras_m,
    forcas,
    indices_observacao,
) -> np.ndarray:
    """
    Modelo direto 1D transiente de condução com termo fonte por intervalo.

    Resolve ∂T/∂t = α·∂²T/∂z² + s(z) por Euler implícito em malha uniforme
    z = z0 + i·Δz, com contorno de Neumann homogêneo (dT/dz = 0 nas duas
    pontas, nós fantasmas espelhados de 2ª ordem) e condição inicial nula.
    Cada fonte j contribui um boxcar normalizado (integral 1 em z) nos nós
    com |z − z_j| ≤ w_j, escalado pela força e ativo em todos os passos.
    Delega ao núcleo C++20 quando disponível; caso contrário usa fallback
    NumPy puro com o mesmo esquema numérico.

    1D transient heat conduction forward model (implicit Euler, zero-flux
    Neumann BC, boxcar sources), C++20 core with a pure-NumPy fallback.

    Parameters
    ----------
    z0_m : float
        Posição inicial da malha [m].
    n_z : int
        Número de nós espaciais (>= 3).
    dz_m : float
        Espaçamento Δz da malha [m] (> 0).
    alpha_m2_s : float
        Difusividade térmica α [m²/s] (> 0).
    dt_s : float
        Passo temporal Δt [s] (> 0).
    n_passos : int
        Número de passos de tempo (>= 1).
    fonte_centros_m : array_like
        Centro z_j de cada intervalo perfurado [m] [n_fontes] (>= 1 fonte).
    fonte_meias_larguras_m : array_like
        Meia-largura w_j de cada intervalo [m] (> 0) [n_fontes].
    forcas : array_like
        Força térmica de cada fonte [°C/s] [n_fontes] (finitas).
    indices_observacao : array_like
        Passos em que amostrar T (inteiros, estritamente crescentes,
        em [0, n_passos)).

    Returns
    -------
    np.ndarray
        Temperatura T empilhada por observação, shape (n_obs, n_z) [°C].

    Raises
    ------
    ValueError
        Se dz_m, alpha_m2_s ou dt_s não forem > 0 e finitos, n_z < 3,
        n_passos < 1, fontes vazias ou com shapes incompatíveis, forcas com
        NaN/Inf, ou índices de observação fora de [0, n_passos).
    """
    dz, alpha, dt, n_z, n_passos = _valida_malha_tempo(dz_m, alpha_m2_s, dt_s, n_z, n_passos)
    centros, meias = _valida_fontes(fonte_centros_m, fonte_meias_larguras_m)
    forcas_arr = np.asarray(forcas, dtype=np.float64)
    if forcas_arr.ndim != 1 or forcas_arr.size != centros.size:
        raise ValueError(f"forcas deve ter tamanho n_fontes (= {centros.size}); recebido {forcas_arr.shape}")
    if not np.all(np.isfinite(forcas_arr)):
        raise ValueError("forcas contém valores NaN/Inf (CL-01)")
    indices = _valida_indices_observacao(indices_observacao, n_passos)

    if _CPP_INVERSAO_DISPONIVEL:
        return np.asarray(
            _cpp_forward(
                float(z0_m),
                n_z,
                dz,
                alpha,
                dt,
                n_passos,
                centros,
                meias,
                forcas_arr,
                indices,
            ),
            dtype=np.float64,
        )
    return _forward_model_numpy(
        float(z0_m),
        n_z,
        dz,
        alpha,
        dt,
        n_passos,
        centros,
        meias,
        forcas_arr,
        indices,
    )


def monta_operador_g(
    z0_m: float,
    n_z: int,
    dz_m: float,
    alpha_m2_s: float,
    dt_s: float,
    n_passos: int,
    fonte_centros_m,
    fonte_meias_larguras_m,
    indices_observacao,
) -> np.ndarray:
    """
    Monta o operador direto G (respostas a fontes unitárias).

    A coluna j de G é a resposta do modelo direto 1D com força unitária na
    fonte j e zero nas demais, achatada por observação: G tem shape
    (n_obs·n_z, n_fontes), de modo que ``G @ forcas`` reproduz o dado
    predito no layout de :func:`modelo_direto_1d` achatado. Delega ao núcleo
    C++20 (tridiagonal fatorada uma única vez) quando disponível; caso
    contrário monta coluna a coluna via :func:`modelo_direto_1d` em NumPy.

    Builds the forward operator G (unit-source responses), shape
    (n_obs·n_z, n_fontes); C++20 core with a pure-NumPy fallback.

    Parameters
    ----------
    z0_m : float
        Posição inicial da malha [m].
    n_z : int
        Número de nós espaciais (>= 3).
    dz_m : float
        Espaçamento Δz da malha [m] (> 0).
    alpha_m2_s : float
        Difusividade térmica α [m²/s] (> 0).
    dt_s : float
        Passo temporal Δt [s] (> 0).
    n_passos : int
        Número de passos de tempo (>= 1).
    fonte_centros_m : array_like
        Centro z_j de cada intervalo perfurado [m] [n_fontes].
    fonte_meias_larguras_m : array_like
        Meia-largura w_j de cada intervalo [m] (> 0) [n_fontes].
    indices_observacao : array_like
        Passos em que amostrar T (inteiros, estritamente crescentes,
        em [0, n_passos)).

    Returns
    -------
    np.ndarray
        Operador G com shape (n_obs·n_z, n_fontes) [°C por (°C/s)].

    Raises
    ------
    ValueError
        Mesmas validações de :func:`modelo_direto_1d` (malha, fontes e
        índices de observação).
    """
    dz, alpha, dt, n_z, n_passos = _valida_malha_tempo(dz_m, alpha_m2_s, dt_s, n_z, n_passos)
    centros, meias = _valida_fontes(fonte_centros_m, fonte_meias_larguras_m)
    indices = _valida_indices_observacao(indices_observacao, n_passos)

    if _CPP_INVERSAO_DISPONIVEL:
        return np.asarray(
            _cpp_monta_g(
                float(z0_m),
                n_z,
                dz,
                alpha,
                dt,
                n_passos,
                centros,
                meias,
                indices,
            ),
            dtype=np.float64,
        )

    n_fontes = centros.size
    n_obs = indices.size
    G = np.zeros((n_obs * n_z, n_fontes), dtype=np.float64)
    for j in range(n_fontes):
        e_j = np.zeros(n_fontes, dtype=np.float64)
        e_j[j] = 1.0
        coluna = _forward_model_numpy(
            float(z0_m),
            n_z,
            dz,
            alpha,
            dt,
            n_passos,
            centros,
            meias,
            e_j,
            indices,
        )
        G[:, j] = coluna.reshape(-1)
    return G


def aplica_operador_g(G, forcas) -> np.ndarray:
    """
    Aplica o operador direto G às forças (d = G·m).

    Applies the forward operator to the force vector (d = G·m).

    Parameters
    ----------
    G : array_like
        Operador direto 2D com shape (n_obs_total, n_fontes).
    forcas : array_like
        Vetor de forças [n_fontes] [°C/s] (finito).

    Returns
    -------
    np.ndarray
        Dado predito d com shape (n_obs_total,) [°C].

    Raises
    ------
    ValueError
        Se G não for 2D, as shapes forem incompatíveis ou forcas contiver
        NaN/Inf.
    """
    G_arr = np.asarray(G, dtype=np.float64)
    if G_arr.ndim != 2:
        raise ValueError(f"G deve ser uma matriz 2D (n_obs_total, n_fontes); recebido {G_arr.ndim}D")
    m = np.asarray(forcas, dtype=np.float64)
    if m.ndim != 1 or m.size != G_arr.shape[1]:
        raise ValueError(f"forcas deve ter tamanho n_fontes (= {G_arr.shape[1]}); recebido {m.shape}")
    if not np.all(np.isfinite(m)):
        raise ValueError("forcas contém valores NaN/Inf (CL-01)")
    if _CPP_INVERSAO_DISPONIVEL:
        return np.asarray(_cpp_aplica_g(G_arr, m), dtype=np.float64)
    return G_arr @ m


def inversao_tikhonov(G, dados, lambda_, diff_order: int = 1) -> np.ndarray:
    """
    Inversão de Tikhonov por equações normais.

    Resolve min ‖Gm − d‖² + λ²‖Lm‖² via sistema (GᵀG + λ²LᵀL) m = Gᵀd,
    com L operador de diferenças de ordem ``diff_order`` (0 = identidade,
    1 = primeira diferença, 2 = segunda diferença). Delega ao núcleo C++20
    (Cholesky denso com pivoteamento diagonal) quando disponível; caso
    contrário resolve com ``numpy.linalg.solve``.

    Tikhonov inversion via normal equations (C++20 core, NumPy fallback).

    Parameters
    ----------
    G : array_like
        Operador direto 2D com shape (n_obs_total, n_fontes).
    dados : array_like
        Vetor de dados observados d [n_obs_total] [°C] (finito).
    lambda_ : float
        Parâmetro de regularização λ [adimensional] (>= 0, finito).
    diff_order : int, opcional
        Ordem do operador L: 0 (identidade), 1 (padrão) ou 2.

    Returns
    -------
    np.ndarray
        Vetor de forças estimadas m com shape (n_fontes,) [°C/s].

    Raises
    ------
    ValueError
        Se lambda_ < 0 ou não finito, diff_order fora de {0, 1, 2}, shapes
        incompatíveis, dados com NaN/Inf, ou o sistema singular.
    """
    G_arr, d_arr = _valida_g_d(G, dados)
    lam = _exige_finito(lambda_, "lambda_")
    if lam < 0.0:
        raise ValueError(f"lambda_ deve ser >= 0; recebido {lam!r}")
    ordem = _valida_diff_order(diff_order)

    if _CPP_INVERSAO_DISPONIVEL:
        return np.asarray(_cpp_tikhonov(G_arr, d_arr, lam, ordem), dtype=np.float64)
    return _tikhonov_numpy(G_arr, d_arr, lam, ordem)


def curva_l(G, dados, lambdas, diff_order: int = 1) -> Dict[str, Any]:
    """
    Curva L: resíduo ρ(λ), seminorma η(λ) e curvatura log-log.

    Para cada λ resolve a inversão de Tikhonov e registra o par
    (ρ, η) = (‖Gmλ−d‖₂, ‖Lmλ‖₂). A curvatura κ_i é a da polilinha
    (log ρ, log η) medida pela fórmula do círculo circumscrito por triplas
    de pontos (Hansen, 1992); o índice ótimo é o argmax de κ (o "canto" da
    curva L). Delega ao núcleo C++20 quando disponível; caso contrário usa
    fallback NumPy puro.

    L-curve: residual ρ(λ), solution seminorm η(λ) and log-log curvature
    (circumscribed-circle triples, Hansen 1992); C++20 core, NumPy fallback.

    Parameters
    ----------
    G : array_like
        Operador direto 2D com shape (n_obs_total, n_fontes).
    dados : array_like
        Vetor de dados observados d [n_obs_total] [°C] (finito).
    lambdas : array_like
        Grade de λ (> 0, estritamente crescente, >= 3 pontos) [adimensional].
    diff_order : int, opcional
        Ordem do operador L: 0, 1 (padrão) ou 2.

    Returns
    -------
    dict
        ``lambdas`` (np.ndarray), ``rho`` (np.ndarray, resíduo ‖Gmλ−d‖₂ [°C]),
        ``eta`` (np.ndarray, seminorma ‖Lmλ‖₂ [°C/s]), ``curvaturas``
        (np.ndarray, κ log-log; extremos = 0) e ``indice_otimo`` (int,
        argmax da curvatura).

    Raises
    ------
    ValueError
        Se lambdas tiver < 3 pontos, não for estritamente crescente e > 0,
        diff_order fora de {0, 1, 2}, ou G/dados inválidos.
    """
    G_arr, d_arr = _valida_g_d(G, dados)
    ordem = _valida_diff_order(diff_order)

    if _CPP_INVERSAO_DISPONIVEL:
        saida = _cpp_curva_l(G_arr, d_arr, np.asarray(lambdas, dtype=np.float64), ordem)
        return {
            "lambdas": np.asarray(saida["lambdas"], dtype=np.float64),
            "rho": np.asarray(saida["rho"], dtype=np.float64),
            "eta": np.asarray(saida["eta"], dtype=np.float64),
            "curvaturas": np.asarray(saida["curvaturas"], dtype=np.float64),
            "indice_otimo": int(saida["indice_otimo"]),
        }
    return _curva_l_numpy(G_arr, d_arr, lambdas, ordem)


def _extrai_intervalos(intervalos) -> Tuple[np.ndarray, np.ndarray]:
    """Normaliza `intervalos` (tuplas ou dicts) em (centros, meias-larguras)."""
    if intervalos is None:
        raise ValueError(
            "intervalos é obrigatório: liste de (centro_m, meia_largura_m) ou "
            "de dicts com chaves 'centro_m'/'meia_largura_m'"
        )
    itens = list(intervalos)
    if not itens:
        raise ValueError("intervalos não pode ser vazio (pelo menos um intervalo perfurado)")
    centros = []
    meias = []
    for item in itens:
        if isinstance(item, dict):
            try:
                centros.append(float(item["centro_m"]))
                meias.append(float(item["meia_largura_m"]))
            except KeyError as exc:
                raise ValueError(
                    "dicts de intervalo precisam das chaves 'centro_m' e " f"'meia_largura_m'; faltou {exc}"
                ) from exc
        else:
            par = tuple(item)
            if len(par) != 2:
                raise ValueError("cada intervalo deve ser (centro_m, meia_largura_m) ou um " f"dict; recebido {item!r}")
            centros.append(float(par[0]))
            meias.append(float(par[1]))
    return _valida_fontes(centros, meias)


def invert_thermal_flow_profile(
    dados,
    *,
    z0_m: float = None,
    n_z: int = None,
    dz_m: float = None,
    alpha_m2_s: float = None,
    dt_s: float = None,
    n_passos: int = None,
    intervalos=None,
    indices_observacao=None,
    diff_order: int = 1,
    faixa_lambda=None,
    n_lambdas: int = 40,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Inversão térmica completa de um perfil DTS (função-norte da Fase 7).

    Monta o operador direto G para os intervalos perfurados informados,
    avalia a curva L numa grade log-uniforme de λ, escolhe o λ do canto da
    curva (Hansen, 1992) e devolve as forças térmicas estimadas por
    intervalo junto com a curva completa e o operador usado.

    Full DTS thermal-flow inversion (Phase 7 north-star function): builds G,
    scans the L-curve over a log-uniform λ grid, picks the corner λ and
    returns the per-interval thermal forces with the full curve and G.

    Parameters
    ----------
    dados : array_like
        Dados observados achatados d [n_obs·n_z] [°C] (finitos).
    z0_m : float, opcional
        Posição inicial da malha [m]. Também aceito via ``cfg['z0_m']``.
    n_z : int, opcional
        Número de nós espaciais (>= 3). Também aceito via ``cfg['n_z']``.
    dz_m : float, opcional
        Espaçamento Δz da malha [m] (> 0). Também aceito via ``cfg['dz_m']``.
    alpha_m2_s : float, opcional
        Difusividade térmica α [m²/s] (> 0). Também aceito via ``cfg``.
    dt_s : float, opcional
        Passo temporal Δt [s] (> 0). Também aceito via ``cfg['dt_s']``.
    n_passos : int, opcional
        Número de passos de tempo (>= 1). Também aceito via ``cfg``.
    intervalos : sequence, opcional
        Intervalos perfurados: lista de ``(centro_m, meia_largura_m)`` [m]
        ou de dicts com chaves ``centro_m``/``meia_largura_m`` [m]. Também
        aceito via ``cfg['intervalos']``.
    indices_observacao : array_like, opcional
        Passos em que amostrar T (em [0, n_passos)). Também aceito via
        ``cfg['indices_observacao']``.
    diff_order : int, opcional
        Ordem do operador de regularização L (0, 1 ou 2; padrão 1).
    faixa_lambda : tuple, opcional
        Intervalo (lo, hi) da grade log de λ [adimensional]; padrão
        (1e-4, 1e2).
    n_lambdas : int, opcional
        Número de pontos da grade de λ (>= 3; padrão 40).
    cfg : dict, opcional
        Configuração alternativa em dict (ex.: vinda de
        :func:`carrega_config_inversao`); as kwargs explícitas vencem as
        chaves equivalentes de ``cfg``.

    Returns
    -------
    dict
        ``forcas`` (np.ndarray [n_fontes] [°C/s]), ``lambda_otimo`` (float),
        ``indice_lambda_otimo`` (int), ``lambdas``, ``rho``, ``eta`` e
        ``curvaturas`` (np.ndarrays da curva L), ``G`` (np.ndarray, operador
        usado) e ``metadados`` (dict com os parâmetros efetivos e o
        ``backend`` "cpp" ou "numpy").

    Raises
    ------
    ValueError
        Se parâmetros obrigatórios faltarem (em kwargs e em cfg), a grade de
        λ for inválida, ou G/dados/intervalos falharem nas validações.
    """
    base = dict(cfg or {})
    # kwargs explícitas vencem cfg; valores iguais ao default caem para cfg.
    parametros = {
        "z0_m": float(z0_m) if z0_m is not None else base.get("z0_m"),
        "n_z": int(n_z) if n_z is not None else base.get("n_z"),
        "dz_m": float(dz_m) if dz_m is not None else base.get("dz_m"),
        "alpha_m2_s": float(alpha_m2_s) if alpha_m2_s is not None else base.get("alpha_m2_s"),
        "dt_s": float(dt_s) if dt_s is not None else base.get("dt_s"),
        "n_passos": int(n_passos) if n_passos is not None else base.get("n_passos"),
        "intervalos": intervalos if intervalos is not None else base.get("intervalos"),
        "indices_observacao": (
            indices_observacao if indices_observacao is not None else base.get("indices_observacao")
        ),
        "diff_order": diff_order if diff_order != 1 else int(base.get("diff_order", 1)),
        "faixa_lambda": (faixa_lambda if faixa_lambda is not None else base.get("faixa_lambda")),
        "n_lambdas": n_lambdas if n_lambdas != 40 else int(base.get("n_lambdas", 40)),
    }
    faltantes = [
        chave
        for chave in ("z0_m", "n_z", "dz_m", "alpha_m2_s", "dt_s", "n_passos", "intervalos", "indices_observacao")
        if parametros[chave] is None
    ]
    if faltantes:
        raise ValueError("parâmetros obrigatórios ausentes (nem em kwargs nem em cfg): " + ", ".join(faltantes))

    dados_arr = np.asarray(dados, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(dados_arr)):
        raise ValueError("dados contém valores NaN/Inf (CL-01)")

    centros, meias = _extrai_intervalos(parametros["intervalos"])
    n_lambdas = int(parametros["n_lambdas"])
    if n_lambdas < 3:
        raise ValueError(f"n_lambdas deve ser >= 3; recebido {n_lambdas}")
    ordem = _valida_diff_order(parametros["diff_order"])

    lo, hi = _FAIXA_LAMBDA_PADRAO
    if parametros["faixa_lambda"] is not None:
        faixa = tuple(parametros["faixa_lambda"])
        if len(faixa) != 2:
            raise ValueError("faixa_lambda deve ser (lo, hi)")
        lo = _exige_finito(faixa[0], "faixa_lambda[0]")
        hi = _exige_finito(faixa[1], "faixa_lambda[1]")
        if lo <= 0.0 or hi <= 0.0 or not hi > lo:
            raise ValueError("faixa_lambda deve ser (lo, hi) com 0 < lo < hi")

    G = monta_operador_g(
        parametros["z0_m"],
        parametros["n_z"],
        parametros["dz_m"],
        parametros["alpha_m2_s"],
        parametros["dt_s"],
        parametros["n_passos"],
        centros,
        meias,
        parametros["indices_observacao"],
    )
    n_obs_total, n_fontes = G.shape
    if dados_arr.size != n_obs_total:
        raise ValueError(f"dados deve ter n_obs*n_z = {n_obs_total} elementos; recebido {dados_arr.size}")

    lambdas = lo * np.power((hi / lo), np.arange(n_lambdas, dtype=np.float64) / (n_lambdas - 1))
    curva = curva_l(G, dados_arr, lambdas, diff_order=ordem)
    indice_otimo = int(curva["indice_otimo"])
    lambda_otimo = float(curva["lambdas"][indice_otimo])
    forcas = inversao_tikhonov(G, dados_arr, lambda_otimo, diff_order=ordem)

    return {
        "forcas": forcas,
        "lambda_otimo": lambda_otimo,
        "indice_lambda_otimo": indice_otimo,
        "lambdas": curva["lambdas"],
        "rho": curva["rho"],
        "eta": curva["eta"],
        "curvaturas": curva["curvaturas"],
        "G": G,
        "metadados": {
            "z0_m": float(parametros["z0_m"]),
            "n_z": int(parametros["n_z"]),
            "dz_m": float(parametros["dz_m"]),
            "alpha_m2_s": float(parametros["alpha_m2_s"]),
            "dt_s": float(parametros["dt_s"]),
            "n_passos": int(parametros["n_passos"]),
            "indices_observacao": np.asarray(parametros["indices_observacao"], dtype=np.int64),
            "fonte_centros_m": centros,
            "fonte_meias_larguras_m": meias,
            "diff_order": ordem,
            "backend": "cpp" if _CPP_INVERSAO_DISPONIVEL else "numpy",
        },
    }


def carrega_config_inversao(caminho: str) -> Dict[str, Any]:
    """Carrega a configuração da inversão térmica de um script Lua.

    O script deve terminar com ``return { ... }`` contendo as chaves do
    problema inverso — ``z0_m`` [m], ``n_z``, ``dz_m`` [m], ``alpha_m2_s``
    [m²/s], ``dt_s`` [s], ``n_passos``, ``intervalos`` (lista de
    ``{centro_m=..., meia_largura_m=...}`` [m]), ``indices_observacao`` e
    opcionalmente ``diff_order``, ``faixa_lambda`` e ``n_lambdas`` — ver
    `examples/inversao_dts.lua`. As forças térmicas estimadas saem em
    [°C/s] (temperatura em [°C]).

    Parameters
    ----------
    caminho : str
        Arquivo ``.lua`` de configuração.

    Returns
    -------
    dict
        Configuração convertida (dict Python aninhado), pronta para
        ``invert_thermal_flow_profile(cfg=...)``.

    Raises
    ------
    ImportError
        Se `lupa` não estiver instalado (mensagem PT orientando o extra
        ``mse``).
    ValueError
        Se o script não retornar uma tabela Lua.
    """
    from ..mse.cenarios import _runtime_lua, tabela_para_dict

    try:
        runtime = _runtime_lua()
    except ImportError as exc:
        raise ImportError(_MENSAGEM_LUA) from exc
    codigo = Path(caminho).read_text(encoding="utf-8")
    tabela = runtime.execute(codigo)
    if not isinstance(tabela, (dict, list, int, float, str, bool, type(None))):
        # tabela Lua crua: converte recursivamente
        try:
            from lupa import lua_type

            if lua_type(tabela) != "table":
                raise ValueError("o script de configuração deve retornar uma tabela Lua " "(return { ... })")
            tabela = tabela_para_dict(tabela)
        except ImportError:
            raise
    if not isinstance(tabela, dict):
        raise ValueError("o script de configuração deve retornar uma tabela Lua")
    return dict(tabela)
