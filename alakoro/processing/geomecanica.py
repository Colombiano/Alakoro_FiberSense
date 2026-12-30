"""
Alakoro FiberSense — Geomecânica KGD (Fase 8, fratura hidráulica)
KGD Geomechanics / Hydraulic Fracture KGD

Camada Python do propagador de fratura hidráulica KGD lumped pseudo-3D:
altura H constante, duas asas simétricas (half-length L(t) por asa),
elasticidade plano-deformação não-local de Sneddon/Griffith e sistema
lumped self-similar resolvido fechado a cada passo. Vértices de regime:
'tenacidade' (L ∝ t^{2/3}) e 'viscosidade' (K_IC→0, L ∝ t^{4/5} — escala
da família PKN/radial, convenção do projeto documentada no cabeçalho C++);
leakoff de Carter opcional ('nenhum'|'carter'). Delega ao núcleo C++20 do
`alakoro_core` quando as bindings estão disponíveis e oferece fallback
NumPy puro (mesmo esquema numérico: passo exato da lei de potência com
leakoff desligado, Euler explícito com Carter ligado) quando não estão.

Unidades: pressão [Pa], módulo [Pa], comprimento [m], tempo [s],
vazão [m³/s] (TOTAL, q = Q/2 por asa), viscosidade [Pa·s],
tenacidade [MPa·m^0.5] (K_IC em [Pa·m^{1/2}] na API).

Python layer for the KGD lumped pseudo-3D hydraulic-fracture propagator.
Delegates to the C++20 core (`alakoro_core`) when available, with a pure
NumPy fallback (same numerical scheme) otherwise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

try:  # núcleo C++20 (Fase 8) — geomecânica KGD
    from alakoro_core import (
        propaga_kgd_d as _cpp_propaga_kgd,
        valida_kgd_d as _cpp_valida_kgd,
        abertura_sneddon_d as _cpp_abertura_sneddon,
        comprimento_kgd_analitico_d as _cpp_comprimento_analitico,
    )

    _CPP_GEOMEC_DISPONIVEL = True
except ImportError:  # pragma: no cover - extensão C++ opcional
    _cpp_propaga_kgd = None
    _cpp_valida_kgd = None
    _cpp_abertura_sneddon = None
    _cpp_comprimento_analitico = None
    _CPP_GEOMEC_DISPONIVEL = False

__all__ = [
    "modulo_plano_deformacao",
    "abertura_sneddon",
    "comprimento_kgd_analitico",
    "propaga_fratura_kgd",
    "valida_kgd",
    "carrega_config_geomecanica",
]

_MENSAGEM_LUA = (
    "Configuração geomecânica em Lua requer o extra 'mse' (lupa): "
    "pip install 'alakoro-fibersense[mse]'. Alternativa: passe a configuração "
    "como dict Python para propaga_fratura_kgd(cfg=...)."
)

_REGIMES_ACEITOS = {
    "tenacidade": "tenacidade", "toughness": "tenacidade", "K": "tenacidade",
    "viscosidade": "viscosidade", "viscosity": "viscosidade", "M": "viscosidade",
}
_LEAKOFFS_ACEITOS = {
    "nenhum": "nenhum", "none": "nenhum", "off": "nenhum",
    "carter": "carter", "Carter": "carter",
}

# Constante de calibração lumped do vértice viscoso (γ_v), espelhando o C++20.
_GAMA_VISCOSO = 0.616


# ─── validações comuns (CL-01: finitude explícita, mensagens PT) ───


def _exige_finito(valor: float, nome: str) -> float:
    """Converte para float e exige finitude, com mensagem PT (CL-01)."""
    v = float(valor)
    if not np.isfinite(v):
        raise ValueError(f"{nome} deve ser finito; recebido {v!r}")
    return v


def _exige_positivo(valor: float, nome: str) -> float:
    """Converte para float e exige > 0 e finito, com mensagem PT (CL-01)."""
    v = _exige_finito(valor, nome)
    if v <= 0.0:
        raise ValueError(f"{nome} deve ser > 0; recebido {v!r}")
    return v


def _exige_nao_negativo(valor: float, nome: str) -> float:
    """Converte para float e exige >= 0 e finito, com mensagem PT (CL-01)."""
    v = _exige_finito(valor, nome)
    if v < 0.0:
        raise ValueError(f"{nome} deve ser >= 0; recebido {v!r}")
    return v


def _normaliza_regime(regime: str) -> str:
    """Normaliza o nome do regime (PT/EN) para 'tenacidade'/'viscosidade'."""
    chave = str(regime)
    if chave not in _REGIMES_ACEITOS:
        raise ValueError(
            f"regime desconhecido {regime!r} (use 'tenacidade' ou 'viscosidade')"
        )
    return _REGIMES_ACEITOS[chave]


def _normaliza_leakoff(leakoff: str) -> str:
    """Normaliza o nome do leakoff para 'nenhum'/'carter'."""
    chave = str(leakoff)
    if chave not in _LEAKOFFS_ACEITOS:
        raise ValueError(
            f"leakoff desconhecido {leakoff!r} (use 'nenhum' ou 'carter')"
        )
    return _LEAKOFFS_ACEITOS[chave]


def _monta_parametros(
    *, e_pascal, poisson, k1c_pam_sqrt, viscosidade_pa_s, vazao_m3_s,
    altura_m, tempo_total_s, n_passos, n_x, regime, leakoff, leakoff_m_s_sqrt,
) -> Dict[str, Any]:
    """Valida os parâmetros do propagador (guards PT, espelhando o C++20)."""
    regime = _normaliza_regime(regime)
    leakoff = _normaliza_leakoff(leakoff)

    e = _exige_positivo(e_pascal, "e_pascal")
    nu = _exige_finito(poisson, "poisson")
    if not (0.0 <= nu < 0.5):
        raise ValueError(f"poisson deve ser em [0, 0.5); recebido {nu!r}")
    if regime == "tenacidade":
        k1c = _exige_positivo(k1c_pam_sqrt, "k1c_pam_sqrt")
    else:
        k1c = _exige_finito(k1c_pam_sqrt, "k1c_pam_sqrt")
    mu = _exige_positivo(viscosidade_pa_s, "viscosidade_pa_s")
    q_total = _exige_positivo(vazao_m3_s, "vazao_m3_s")
    h = _exige_positivo(altura_m, "altura_m")
    t_total = _exige_positivo(tempo_total_s, "tempo_total_s")
    dois_cl = _exige_nao_negativo(leakoff_m_s_sqrt, "leakoff_m_s_sqrt")
    n_passos = int(n_passos)
    n_x = int(n_x)
    if n_passos < 50:
        raise ValueError(f"n_passos deve ser >= 50; recebido {n_passos}")
    if n_x < 64:
        raise ValueError(f"n_x deve ser >= 64; recebido {n_x}")

    return {
        "e_pascal": e,
        "poisson": nu,
        "k1c_pam_sqrt": k1c,
        "viscosidade_pa_s": mu,
        "vazao_m3_s": q_total,
        "altura_m": h,
        "tempo_total_s": t_total,
        "leakoff_m_s_sqrt": dois_cl,
        "n_passos": n_passos,
        "n_x": n_x,
        "regime": regime,
        "leakoff": leakoff,
    }


# ─── fallback NumPy puro (mesmo esquema do C++20) ───


def _propaga_kgd_numpy(p: Dict[str, Any]) -> Dict[str, Any]:
    """Propagador KGD em NumPy: réplica exata do `geomecanica::propaga_kgd`.

    Marcha temporal explícita em t ∈ (0, t_total] com n_passos uniformes.
    Com leakoff desligado a ODE em L é de variáveis separadas e é integrada
    EXATAMENTE em cada passo (a trajetória amostrada coincide com a lei de
    potência fechada); com leakoff Carter ligado usa-se Euler explícito com
    a taxa lumped (exposição precoce, documentada no cabeçalho C++).
    """
    regime = p["regime"]
    leakoff = p["leakoff"]
    e_linha = p["e_pascal"] / (1.0 - p["poisson"] ** 2)
    q = p["vazao_m3_s"] / 2.0                      # por asa
    Q = p["vazao_m3_s"]                            # total
    H = p["altura_m"]
    mu = p["viscosidade_pa_s"]
    mu_linha = 12.0 * mu                           # convenção Detournay
    k1c = p["k1c_pam_sqrt"]
    dois_cl = p["leakoff_m_s_sqrt"]                # 2·c_l
    t_total = p["tempo_total_s"]
    com_leakoff = leakoff == "carter"
    n_passos = p["n_passos"]
    n_x = p["n_x"]
    dt = t_total / n_passos

    tempos = np.zeros(n_passos, dtype=np.float64)
    comprimentos = np.zeros(n_passos, dtype=np.float64)
    aberturas = np.zeros(n_passos, dtype=np.float64)
    pressoes = np.zeros(n_passos, dtype=np.float64)

    # Constante da lei de potência por asa (sem leakoff), para o passo exato.
    c_tenacidade = q * e_linha / (2.0 * np.sqrt(np.pi) * H * k1c)
    c_viscosidade = _GAMA_VISCOSO * (
        e_linha * q ** 3 / (mu_linha * H ** 4)
    ) ** (1.0 / 5.0)

    V_leak = 0.0  # acumulado total nas duas asas (Euler explícito com Carter)

    def estado(t: float, L: float):
        # Leakoff Carter lumped com exposição precoce (fechamento, não taxa):
        # V = 4·(2c_l)·H·L·√t (2 asas × 2 faces × área H·L exposta desde t≈0).
        v_leak = 4.0 * dois_cl * H * L * np.sqrt(t) if com_leakoff else 0.0
        if regime == "tenacidade":
            # Fechamento do vértice K: critério K_I = K_IC.
            p_bar = k1c / np.sqrt(np.pi * L)
            w_max = 4.0 * p_bar * L / e_linha
        else:
            # Fechamento do vértice M: balanço de volume por asa
            # (π/2)·H·w_max·L = q·t − V_leak/2.
            inj_asas = q * t - v_leak / 2.0
            if not inj_asas > 0.0:
                raise ValueError(
                    "propaga_fratura_kgd: volume injetado insuficiente para o "
                    "armazenamento (leakoff Carter excessivo)"
                )
            w_max = 2.0 * inj_asas / (np.pi * H * L)
            p_bar = e_linha * w_max / (4.0 * L)
        # Pressão de entrada: Sneddon + queda de lubrificação de Poiseuille
        # com largura média w̄ = (π/4)·w_max (crescente com L).
        w_medio = (np.pi / 4.0) * w_max
        dp_lub = 12.0 * mu * q * L / (H * w_medio ** 3)
        return w_max, p_bar, p_bar + dp_lub

    L = 0.0
    for k in range(1, n_passos + 1):
        t = k * dt
        # Avanço dL/dt (ODE tipo Kanninen do cabeçalho C++).
        if com_leakoff:
            if k == 1:
                # Semente: lei fechada sem leakoff avaliada em t_1 (aproximação
                # explícita documentada; evita a singularidade L=0 do Euler).
                L = (c_tenacidade * t) ** (2.0 / 3.0) if regime == "tenacidade" \
                    else c_viscosidade * t ** (4.0 / 5.0)
            else:
                # Euler explícito com taxa de leakoff por asa (despreza dL/dt).
                rate = dois_cl * H * L / np.sqrt(t - dt)
                if regime == "tenacidade":
                    den = 3.0 * np.sqrt(np.pi) * H * k1c * np.sqrt(L)
                    L = L + dt * (q - rate) * e_linha / den
                else:
                    inj = Q * t - V_leak
                    passo = dt * (8.0 / 5.0) * (q - rate) * L / inj if inj > 0.0 else 0.0
                    L = L + passo
            # Taxa explícita do passo para acumular o leakoff (duas asas).
            rate = dois_cl * H * L / np.sqrt(t)
            V_leak += 2.0 * rate * dt
        elif regime == "tenacidade":
            # Passo exato: L^{3/2} avança linearmente; semente L(dt) exata.
            L = (c_tenacidade * t) ** (2.0 / 3.0) if k == 1 else \
                (L ** 1.5 + c_tenacidade * dt) ** (2.0 / 3.0)
        else:
            # Passo exato da lei L ∝ t^{4/5}; semente L(dt) exata.
            L = c_viscosidade * t ** (4.0 / 5.0) if k == 1 else \
                L * (t / (t - dt)) ** (4.0 / 5.0)

        w_max, _, p_entrada = estado(t, L)
        tempos[k - 1] = t
        comprimentos[k - 1] = L
        aberturas[k - 1] = w_max
        pressoes[k - 1] = p_entrada

    # Referências analíticas (leakoff desligado) no instante final.
    L_f = comprimentos[-1]
    if regime == "tenacidade":
        L_ref = (Q * e_linha * t_total /
                 (4.0 * np.sqrt(np.pi) * H * k1c)) ** (2.0 / 3.0)
        w_max_analitico = 4.0 * k1c * np.sqrt(L_ref) / (e_linha * np.sqrt(np.pi))
        p_net_analitico = k1c / np.sqrt(np.pi * L_ref)
    else:
        L_ref = c_viscosidade * t_total ** (4.0 / 5.0)
        w_ref = 2.0 * q * t_total / (np.pi * H * L_ref)
        w_max_analitico = w_ref
        p_net_analitico = e_linha * w_ref / (4.0 * L_ref)

    # Perfil de abertura: malha estática [0, L_final], forma de Sneddon com a
    # pressão líquida equivalente p̄ do instante final.
    w_f, p_bar_f, _ = estado(t_total, L_f)
    perfil_x = L_f * np.arange(n_x, dtype=np.float64) / (n_x - 1)
    raiz = np.sqrt(np.maximum(L_f * L_f - perfil_x ** 2, 0.0))
    perfil_abertura = (4.0 * p_bar_f / e_linha) * raiz

    return {
        "tempos_s": tempos,
        "comprimento_m": comprimentos,
        "abertura_max_m": aberturas,
        "pressao_net_pa": pressoes,
        "perfil_x_m": perfil_x,
        "perfil_abertura_m": perfil_abertura,
        "e_linha_pa": float(e_linha),
        "w_max_analitico_m": float(w_max_analitico),
        "p_net_analitico_pa": float(p_net_analitico),
        "n_passos_efetivos": int(n_passos),
    }


def _valida_kgd_numpy(resultado: Dict[str, Any], p: Dict[str, Any]) -> Dict[str, Any]:
    """Validação KGD em NumPy: réplica do `geomecanica::valida_kgd`.

    Fechamento de volume no instante final, fechamento de tenacidade
    (vértice K apenas; NaN no vértice M) e regressão log-log L × t na janela
    [0.1, 1.0]·t_total por ``np.polyfit``.
    """
    regime = p["regime"]
    tempos = np.asarray(resultado["tempos_s"], dtype=np.float64)
    comprimentos = np.asarray(resultado["comprimento_m"], dtype=np.float64)
    aberturas = np.asarray(resultado["abertura_max_m"], dtype=np.float64)
    n = tempos.size
    if n == 0 or comprimentos.size != n or aberturas.size != n:
        raise ValueError(
            "valida_kgd: séries temporais vazias ou com tamanhos inconsistentes"
        )
    for nome, arr in (("tempos_s", tempos), ("comprimento_m", comprimentos),
                      ("abertura_max_m", aberturas)):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"valida_kgd: {nome} contém NaN/Inf (CL-01)")

    e_linha = p["e_pascal"] / (1.0 - p["poisson"] ** 2)
    Q = p["vazao_m3_s"]
    H = p["altura_m"]
    t_total = p["tempo_total_s"]
    L_f = float(comprimentos[-1])
    w_f = float(aberturas[-1])
    if not (np.isfinite(L_f) and L_f > 0.0):
        raise ValueError("valida_kgd: L_final deve ser finito e > 0")
    if not (np.isfinite(w_f) and w_f > 0.0):
        raise ValueError("valida_kgd: w_max_final deve ser finito e > 0")

    # Fechamento de volume no instante final: 2·H·(π/2)·w_max·L = Q·t − V_leak.
    v_leak = (4.0 * p["leakoff_m_s_sqrt"] * H * L_f * np.sqrt(t_total)
              if p["leakoff"] == "carter" else 0.0)
    armazenamento = 2.0 * H * (np.pi / 2.0) * w_f * L_f
    injetado = Q * t_total - v_leak
    if not injetado > 0.0:
        raise ValueError(
            "valida_kgd: volume injetado menos leakoff deve ser > 0"
        )
    erro_volume = abs(armazenamento - injetado) / injetado

    # Fechamento de tenacidade (vértice K apenas).
    if regime == "tenacidade":
        p_bar = e_linha * w_f / (4.0 * L_f)
        ki = p_bar * np.sqrt(np.pi * L_f)
        erro_tenacidade = abs(ki - p["k1c_pam_sqrt"]) / p["k1c_pam_sqrt"]
    else:
        erro_tenacidade = float("nan")

    # Regressão log-log L × t na janela [0.1, 1.0]·t_total (np.polyfit).
    mascara = ((tempos >= 0.1 * t_total) & (tempos <= t_total)
               & (comprimentos > 0.0))
    if int(np.count_nonzero(mascara)) < 8:
        raise ValueError(
            "valida_kgd: janela [0.1, 1.0]*t_total com menos de 8 pontos"
        )
    lx = np.log(tempos[mascara])
    ly = np.log(comprimentos[mascara])
    expoente, intercepto = np.polyfit(lx, ly, 1)
    residuos = ly - (intercepto + expoente * lx)
    sse = float(residuos @ residuos)
    sst = float(np.sum((ly - ly.mean()) ** 2))
    r2 = 1.0 if sst <= np.finfo(np.float64).eps * max(float(ly @ ly), 1.0) \
        else 1.0 - sse / sst

    return {
        "erro_volume": float(erro_volume),
        "erro_tenacidade": float(erro_tenacidade),
        "expoente_loglog": float(expoente),
        "r2_loglog": float(r2),
    }


# ─── API pública ───


def modulo_plano_deformacao(e_pascal: float, poisson: float) -> float:
    """
    Módulo de elasticidade de plano de deformação E′ = E/(1−ν²) [Pa].

    Plane-strain modulus E′ = E/(1−ν²) [Pa].

    Parameters
    ----------
    e_pascal : float
        Módulo de Young E [Pa] (> 0, finito).
    poisson : float
        Coeficiente de Poisson ν [adimensional] (0 ≤ ν < 0.5, finito).

    Returns
    -------
    float
        Módulo de plano de deformação E′ [Pa].

    Raises
    ------
    ValueError
        Se E não for finito/positivo ou ν não for finito e em [0, 0.5).
    """
    e = _exige_positivo(e_pascal, "e_pascal")
    nu = _exige_finito(poisson, "poisson")
    if not (0.0 <= nu < 0.5):
        raise ValueError(f"poisson deve ser finito e em [0, 0.5); recebido {nu!r}")
    return e / (1.0 - nu * nu)


def abertura_sneddon(
    x_m: float,
    p_net_pa: float,
    meio_comprimento_m: float,
    e_linha_pa: float,
) -> float:
    """
    Abertura Sneddon/Griffith w(x) = (4·p̄/E′)·√(L² − x²) [m].

    Sneddon/Griffith crack opening under uniform net pressure
    w(x) = (4·p̄/E′)·√(L² − x²) [m]; zero em |x| = L.

    Parameters
    ----------
    x_m : float
        Posição ao longo da asa [m], |x| ≤ L (finita).
    p_net_pa : float
        Pressão líquida uniforme equivalente p̄ [Pa] (≥ 0, finita;
        p̄ = 0 representa a fratura fechada, abertura nula).
    meio_comprimento_m : float
        Half-length L da asa [m] (> 0, finito).
    e_linha_pa : float
        Módulo de plano de deformação E′ [Pa] (> 0, finito).

    Returns
    -------
    float
        Abertura local w(x) [m]; zero em |x| = L.

    Raises
    ------
    ValueError
        Se L ou E′ não forem positivos/finitos, p̄ não for finito e ≥ 0,
        ou |x| > L.
    """
    x = _exige_finito(x_m, "x_m")
    p_bar = _exige_nao_negativo(p_net_pa, "p_net_pa")
    L = _exige_positivo(meio_comprimento_m, "meio_comprimento_m")
    e_linha = _exige_positivo(e_linha_pa, "e_linha_pa")
    if abs(x) > L:
        raise ValueError(
            f"abertura_sneddon: |x_m| deve ser <= meio_comprimento_m; "
            f"recebido |{x!r}| > {L!r}"
        )
    if p_bar == 0.0:
        return 0.0  # fratura fechada: abertura nula
    if _CPP_GEOMEC_DISPONIVEL:
        return float(_cpp_abertura_sneddon(x, p_bar, L, e_linha))
    raiz = np.sqrt(max(L * L - x * x, 0.0))
    return float((4.0 * p_bar / e_linha) * raiz)


def comprimento_kgd_analitico(
    e_linha_pa: float,
    k1c_pam_sqrt: float,
    viscosidade_pa_s: float,
    vazao_total_m3_s: float,
    altura_m: float,
    t_s: float,
) -> float:
    """
    Comprimento analítico do vértice de tenacidade (sem leakoff) [m].

    L(t) = [Q·E′·t/(4√π·H·K_IC)]^{2/3} ∝ t^{2/3}, com q = Q/2 por asa;
    a constante lumped (4√π)^{−2/3} = 0,2712 coincide com a solução
    auto-similar clássica (Detournay 2004) em ~0,3%.

    Toughness-vertex fracture length (closed form, no leakoff) [m]:
    L(t) = [Q·E′·t/(4√π·H·K_IC)]^{2/3}.

    Parameters
    ----------
    e_linha_pa : float
        Módulo de plano de deformação E′ [Pa] (> 0, finito).
    k1c_pam_sqrt : float
        Tenacidade K_IC [Pa·m^{1/2}] (> 0, finito).
    viscosidade_pa_s : float
        Viscosidade do fluido μ [Pa·s] (> 0, finito; não usada no vértice K,
        validada por completude).
    vazao_total_m3_s : float
        Vazão TOTAL Q [m³/s] (> 0, finito; q = Q/2 por asa).
    altura_m : float
        Altura constante H da fratura [m] (> 0, finito).
    t_s : float
        Instante t [s] (> 0, finito).

    Returns
    -------
    float
        Half-length por asa L(t) [m].

    Raises
    ------
    ValueError
        Se qualquer parâmetro não for positivo/finito.
    """
    e_linha = _exige_positivo(e_linha_pa, "e_linha_pa")
    k1c = _exige_positivo(k1c_pam_sqrt, "k1c_pam_sqrt")
    mu = _exige_positivo(viscosidade_pa_s, "viscosidade_pa_s")
    Q = _exige_positivo(vazao_total_m3_s, "vazao_total_m3_s")
    h = _exige_positivo(altura_m, "altura_m")
    t = _exige_positivo(t_s, "t_s")
    if _CPP_GEOMEC_DISPONIVEL:
        return float(_cpp_comprimento_analitico(e_linha, k1c, mu, Q, h, t))
    arg = (Q / 2.0) * e_linha * t / (2.0 * np.sqrt(np.pi) * h * k1c)
    return float(np.power(arg, 2.0 / 3.0))


def propaga_fratura_kgd(
    *,
    e_pascal: Optional[float] = None,
    poisson: Optional[float] = None,
    k1c_pam_sqrt: Optional[float] = None,
    viscosidade_pa_s: Optional[float] = None,
    vazao_m3_s: Optional[float] = None,
    altura_m: Optional[float] = None,
    tempo_total_s: Optional[float] = None,
    n_passos: Optional[int] = None,
    n_x: Optional[int] = None,
    regime: str = "tenacidade",
    leakoff: str = "nenhum",
    leakoff_m_s_sqrt: float = 0.0,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Propaga uma fratura hidráulica KGD lumped (duas asas, altura H constante).

    Função-norte da Fase 8: vértices de regime 'tenacidade' (critério
    K_I = K_IC, L ∝ t^{2/3}) e 'viscosidade' (K_IC→0, L ∝ t^{4/5} — escala
    da família PKN/radial, convenção do projeto documentada no cabeçalho C++);
    leakoff de Carter opcional ('nenhum'|'carter'). Vazão TOTAL Q (q = Q/2 por
    asa). Delega ao núcleo C++20 quando disponível; caso contrário usa
    fallback NumPy puro com o mesmo esquema numérico (passo exato da lei de
    potência com leakoff desligado; Euler explícito com Carter ligado).

    Propagates a KGD lumped hydraulic fracture (two wings, constant height).
    C++20 core with a pure-NumPy fallback (same numerical scheme).

    Parameters
    ----------
    e_pascal : float
        Módulo de Young E [Pa] (> 0, finito). Também aceito via ``cfg``.
    poisson : float
        Coeficiente de Poisson ν [adimensional] (0 ≤ ν < 0.5, finito).
        Também aceito via ``cfg``.
    k1c_pam_sqrt : float
        Tenacidade K_IC [Pa·m^{1/2}] (> 0 no vértice K; finito no vértice M).
        Também aceito via ``cfg``.
    viscosidade_pa_s : float
        Viscosidade do fluido μ [Pa·s] (> 0, finito). Também aceito via ``cfg``.
    vazao_m3_s : float
        Vazão TOTAL Q [m³/s] (> 0, finito; q = Q/2 por asa). Também aceito
        via ``cfg``.
    altura_m : float
        Altura constante H da fratura [m] (> 0, finito). Também aceito via
        ``cfg``.
    tempo_total_s : float
        Horizonte da simulação [s] (> 0, finito). Também aceito via ``cfg``.
    n_passos : int
        Número de passos temporais (>= 50). Também aceito via ``cfg``.
    n_x : int
        Pontos da malha do perfil de abertura (>= 64). Também aceito via
        ``cfg``.
    regime : str, opcional
        Vértice de regime: 'tenacidade' (padrão) ou 'viscosidade'. Também
        aceito via ``cfg['regime']``.
    leakoff : str, opcional
        Modelo de leakoff: 'nenhum' (padrão) ou 'carter'. Também aceito via
        ``cfg['leakoff']``.
    leakoff_m_s_sqrt : float, opcional
        Parâmetro de Carter 2·c_l [m/s^{1/2}] (>= 0; padrão 0.0 = desligado).
        Também aceito via ``cfg['leakoff_m_s_sqrt']``.
    cfg : dict, opcional
        Configuração alternativa em dict (ex.: vinda de
        :func:`carrega_config_geomecanica`); as kwargs explícitas vencem as
        chaves equivalentes de ``cfg``.

    Returns
    -------
    dict
        ``tempos_s`` [s], ``comprimento_m`` [m] (half-length por asa),
        ``abertura_max_m`` [m], ``pressao_net_pa`` [Pa] (entrada),
        ``perfil_x_m`` [m], ``perfil_abertura_m`` [m], ``e_linha_pa`` [Pa],
        ``w_max_analitico_m`` [m], ``p_net_analitico_pa`` [Pa] (referências
        analíticas no instante final), ``n_passos_efetivos`` (int) e
        ``metadados`` (dict com os parâmetros efetivos e o ``backend``
        "cpp" ou "numpy").

    Raises
    ------
    ValueError
        Se parâmetros obrigatórios faltarem (nem em kwargs nem em cfg),
        forem não finitos, fora das faixas (ν ∉ [0, 0.5), n_passos < 50,
        n_x < 64, valores negativos) ou regime/leakoff desconhecidos.
    """
    base = dict(cfg or {})
    # kwargs explícitas vencem cfg; valores iguais ao default caem para cfg.
    parametros = {
        "e_pascal": float(e_pascal) if e_pascal is not None else base.get("e_pascal"),
        "poisson": float(poisson) if poisson is not None else base.get("poisson"),
        "k1c_pam_sqrt": (
            float(k1c_pam_sqrt) if k1c_pam_sqrt is not None else base.get("k1c_pam_sqrt")
        ),
        "viscosidade_pa_s": (
            float(viscosidade_pa_s)
            if viscosidade_pa_s is not None
            else base.get("viscosidade_pa_s")
        ),
        "vazao_m3_s": (
            float(vazao_m3_s) if vazao_m3_s is not None else base.get("vazao_m3_s")
        ),
        "altura_m": float(altura_m) if altura_m is not None else base.get("altura_m"),
        "tempo_total_s": (
            float(tempo_total_s)
            if tempo_total_s is not None
            else base.get("tempo_total_s")
        ),
        "n_passos": int(n_passos) if n_passos is not None else base.get("n_passos"),
        "n_x": int(n_x) if n_x is not None else base.get("n_x"),
        "regime": regime if regime != "tenacidade" else str(base.get("regime", "tenacidade")),
        "leakoff": leakoff if leakoff != "nenhum" else str(base.get("leakoff", "nenhum")),
        "leakoff_m_s_sqrt": (
            float(leakoff_m_s_sqrt)
            if leakoff_m_s_sqrt != 0.0
            else float(base.get("leakoff_m_s_sqrt", 0.0))
        ),
    }
    faltantes = [
        chave
        for chave in ("e_pascal", "poisson", "k1c_pam_sqrt", "viscosidade_pa_s",
                      "vazao_m3_s", "altura_m", "tempo_total_s", "n_passos", "n_x")
        if parametros[chave] is None
    ]
    if faltantes:
        raise ValueError(
            "parâmetros obrigatórios ausentes (nem em kwargs nem em cfg): "
            + ", ".join(faltantes)
        )

    p = _monta_parametros(**parametros)

    if _CPP_GEOMEC_DISPONIVEL:
        params_cpp = {
            "e_pascal": p["e_pascal"],
            "poisson": p["poisson"],
            "k1c_pam_sqrt": p["k1c_pam_sqrt"],
            "viscosidade_pa_s": p["viscosidade_pa_s"],
            "vazao_m3_s": p["vazao_m3_s"],
            "altura_m": p["altura_m"],
            "tempo_total_s": p["tempo_total_s"],
            "leakoff_m_s_sqrt": p["leakoff_m_s_sqrt"],
            "n_passos": p["n_passos"],
            "n_x": p["n_x"],
        }
        saida = _cpp_propaga_kgd(params_cpp, p["regime"], p["leakoff"])
        resultado = {chave: np.asarray(valor, dtype=np.float64)
                     if isinstance(valor, np.ndarray) else valor
                     for chave, valor in saida.items()}
        backend = "cpp"
    else:
        resultado = _propaga_kgd_numpy(p)
        backend = "numpy"

    resultado["metadados"] = {
        "e_pascal": p["e_pascal"],
        "poisson": p["poisson"],
        "k1c_pam_sqrt": p["k1c_pam_sqrt"],
        "viscosidade_pa_s": p["viscosidade_pa_s"],
        "vazao_m3_s": p["vazao_m3_s"],
        "altura_m": p["altura_m"],
        "tempo_total_s": p["tempo_total_s"],
        "n_passos": p["n_passos"],
        "n_x": p["n_x"],
        "regime": p["regime"],
        "leakoff": p["leakoff"],
        "leakoff_m_s_sqrt": p["leakoff_m_s_sqrt"],
        "backend": backend,
    }
    return resultado


def valida_kgd(
    resultado: Dict[str, Any],
    parametros: Optional[Dict[str, Any]] = None,
    *,
    regime: Optional[str] = None,
    leakoff: Optional[str] = None,
    **kwargs,
) -> Dict[str, Any]:
    """
    Valida o resultado da propagação contra os fechamentos analíticos.

    - ``erro_volume``: |2·H·(π/2)·w_max·L − (Q·t − V_leak)|/(Q·t − V_leak)
      no instante final (V_leak lumped de Carter; 0 sem leakoff).
    - ``erro_tenacidade``: |p̄·√(πL) − K_IC|/K_IC com p̄ = E′·w_max/(4L)
      (NaN no regime viscoso, que ignora K_IC).
    - ``expoente_loglog`` / ``r2_loglog``: regressão log-log L × t na janela
      t ∈ [0.1, 1.0]·t_total (esperado 2/3 no vértice K, 4/5 no vértice M).

    Validates the propagation result against the analytical closures
    (volume balance, toughness closure, log-log window regression).

    Parameters
    ----------
    resultado : dict
        Dict devolvido por :func:`propaga_fratura_kgd`.
    parametros : dict, opcional
        Parâmetros do propagador (mesmas chaves de ``propaga_fratura_kgd``).
        Alternativamente, passe os parâmetros como kwargs.
    regime : str, opcional
        Vértice de regime ('tenacidade'|'viscosidade'); se ``None``, lê de
        ``parametros['regime']`` (padrão 'tenacidade').
    leakoff : str, opcional
        Modelo de leakoff ('nenhum'|'carter'); se ``None``, lê de
        ``parametros['leakoff']`` (padrão 'nenhum').
    **kwargs
        Parâmetros do propagador aceitos também como kwargs (vencem as
        chaves equivalentes de ``parametros``).

    Returns
    -------
    dict
        ``erro_volume`` [adimensional], ``erro_tenacidade`` [adimensional;
        NaN no regime viscoso], ``expoente_loglog`` [adimensional] e
        ``r2_loglog`` [adimensional].

    Raises
    ------
    ValueError
        Se as séries forem vazias/não finitas, a janela log-log tiver menos
        de 8 pontos ou os parâmetros efetivos forem inválidos.
    """
    base = dict(parametros or {})
    base.update(kwargs)  # kwargs explícitas vencem o dict
    regime_eff = _normaliza_regime(regime if regime is not None
                                   else base.get("regime", "tenacidade"))
    leakoff_eff = _normaliza_leakoff(leakoff if leakoff is not None
                                     else base.get("leakoff", "nenhum"))

    chaves_necessarias = ("e_pascal", "poisson", "vazao_m3_s", "altura_m",
                          "tempo_total_s", "k1c_pam_sqrt")
    if leakoff_eff == "carter":
        chaves_necessarias += ("leakoff_m_s_sqrt",)
    faltantes = [chave for chave in chaves_necessarias if chave not in base]
    if faltantes:
        raise ValueError(
            "valida_kgd: parâmetros ausentes: " + ", ".join(faltantes)
        )
    p = {
        "e_pascal": _exige_positivo(base["e_pascal"], "e_pascal"),
        "poisson": _exige_finito(base["poisson"], "poisson"),
        "vazao_m3_s": _exige_positivo(base["vazao_m3_s"], "vazao_m3_s"),
        "altura_m": _exige_positivo(base["altura_m"], "altura_m"),
        "tempo_total_s": _exige_positivo(base["tempo_total_s"], "tempo_total_s"),
        "k1c_pam_sqrt": _exige_finito(base["k1c_pam_sqrt"], "k1c_pam_sqrt"),
        "leakoff_m_s_sqrt": _exige_nao_negativo(
            base.get("leakoff_m_s_sqrt", 0.0), "leakoff_m_s_sqrt"
        ),
        "regime": regime_eff,
        "leakoff": leakoff_eff,
    }

    if _CPP_GEOMEC_DISPONIVEL:
        return {
            chave: float(valor)
            for chave, valor in _cpp_valida_kgd(resultado, base, regime_eff,
                                                leakoff_eff).items()
        }
    return _valida_kgd_numpy(resultado, p)


def carrega_config_geomecanica(caminho: str) -> Dict[str, Any]:
    """Carrega a configuração geomecânica de um script Lua.

    O script deve terminar com ``return { ... }`` contendo as seções
    ``rocha`` (e_pascal [Pa], poisson, k1c_pam_sqrt [Pa·m^{1/2}], altura_m
    [m]), ``fluido`` (viscosidade_pa_s [Pa·s], vazao_m3_s [m³/s]),
    ``propagacao`` (regime, leakoff, tempo_total_s [s], n_passos, n_x) e
    opcionalmente ``validacao`` (erro_max_volume, erro_max_tenacidade) —
    ver `examples/calibracao_geomecanica.lua`. As seções são achatadas num
    dict único (``regime``/``leakoff`` como str), pronto para
    ``propaga_fratura_kgd(cfg=...)``.

    Parameters
    ----------
    caminho : str
        Arquivo ``.lua`` de configuração.

    Returns
    -------
    dict
        Configuração achatada e normalizada (dict Python), pronta para
        ``propaga_fratura_kgd(cfg=...)``; a seção ``validacao``, quando
        presente, fica sob a chave ``validacao``.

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
                raise ValueError(
                    "o script de configuração deve retornar uma tabela Lua "
                    "(return { ... })"
                )
            tabela = tabela_para_dict(tabela)
        except ImportError:
            raise
    if not isinstance(tabela, dict):
        raise ValueError("o script de configuração deve retornar uma tabela Lua")

    cfg: Dict[str, Any] = {}
    for secao in ("rocha", "fluido", "propagacao"):
        conteudo = tabela.get(secao)
        if isinstance(conteudo, dict):
            cfg.update(conteudo)
    # chaves avulsas no topo que correspondam a parâmetros do propagador
    for chave in ("e_pascal", "poisson", "k1c_pam_sqrt", "viscosidade_pa_s",
                  "vazao_m3_s", "altura_m", "tempo_total_s", "n_passos", "n_x",
                  "regime", "leakoff", "leakoff_m_s_sqrt"):
        if chave in tabela and chave not in cfg:
            cfg[chave] = tabela[chave]
    if "validacao" in tabela:
        cfg["validacao"] = dict(tabela["validacao"])
    if "regime" in cfg:
        cfg["regime"] = str(cfg["regime"])
    if "leakoff" in cfg:
        cfg["leakoff"] = str(cfg["leakoff"])
    return cfg
