"""
Alakoro FiberSense — Catálogo higrotérmico de materiais históricos (MSE)

Propriedades físicas de alvenaria (pedra, tijolo, cal, concreto) e madeira
(ortotrópica) presentes em igrejas coloniais brasileiras de inspiração
luso-brasileira.

Referências
-----------
- Glass & Zelinka (2021), *Wood Handbook* USDA FPL-GTR-282, Cap. 4
  (Eqs. 4–9, 4–17 a 4–23: difusividade, CTE longitudinal/transversal e
  contração higroscópica com MC_fs ≈ 30%).
- Chudnoff (1984), *Tropical Timbers of the World*, USDA Agric. Handbook 607
  (ipê / *Tabebuia* spp. e maçaranduba / *Manilkara bidentata*).
- Anaf et al. (2020), *Sensors* 20(1):305 (deformação higroscópica medida
  in situ em igreja histórica: ~10 µε/%UR diário, 45–85 µε/%UR sazonal).
"""

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

#: Razão dEMC/dUR (%UC por %UR) na faixa de 40–80% UR e 20–30 °C (Glass & Zelinka, 2021).
D_EMC_D_UR_PADRAO: float = 0.16

#: Constantes de tempo típicas de difusão de umidade em vigas (s): 12 h (conífera) e 24 h (densa).
TAU_HIGRO_CONIFERA_S: float = 12.0 * 3600.0
TAU_HIGRO_TROPICAL_S: float = 24.0 * 3600.0


@dataclass(frozen=True)
class PropriedadesMaterial:
    """Propriedades higrotérmicas de um material estrutural histórico."""

    nome: str
    rotulo_pt: str
    difusividade_m2_s: float
    coef_dilatacao_1_c: float
    difusividade_transversal_m2_s: float
    difusividade_longitudinal_m2_s: float
    coef_dilatacao_transv_1_c: float
    coef_higro_long_ue_pct_uc: float
    coef_higro_transv_ue_pct_uc: float
    is_ortotropico: bool
    tau_higro_padrao_s: float = 0.0


CATALOGO_MATERIAIS: Dict[str, PropriedadesMaterial] = {
    "tijolo": PropriedadesMaterial(
        nome="tijolo",
        rotulo_pt="Tijolo cerâmico com argamassa de cal",
        difusividade_m2_s=5.0e-7,
        coef_dilatacao_1_c=5.6e-6,
        difusividade_transversal_m2_s=5.0e-7,
        difusividade_longitudinal_m2_s=5.0e-7,
        coef_dilatacao_transv_1_c=5.6e-6,
        coef_higro_long_ue_pct_uc=0.0,
        coef_higro_transv_ue_pct_uc=0.0,
        is_ortotropico=False,
    ),
    "pedra": PropriedadesMaterial(
        nome="pedra",
        rotulo_pt="Alvenaria de pedra aparente",
        difusividade_m2_s=1.2e-6,
        coef_dilatacao_1_c=6.5e-6,
        difusividade_transversal_m2_s=1.2e-6,
        difusividade_longitudinal_m2_s=1.2e-6,
        coef_dilatacao_transv_1_c=6.5e-6,
        coef_higro_long_ue_pct_uc=0.0,
        coef_higro_transv_ue_pct_uc=0.0,
        is_ortotropico=False,
    ),
    "argamassa": PropriedadesMaterial(
        nome="argamassa",
        rotulo_pt="Argamassa de cal e areia",
        difusividade_m2_s=3.0e-7,
        coef_dilatacao_1_c=4.5e-6,
        difusividade_transversal_m2_s=3.0e-7,
        difusividade_longitudinal_m2_s=3.0e-7,
        coef_dilatacao_transv_1_c=4.5e-6,
        coef_higro_long_ue_pct_uc=0.0,
        coef_higro_transv_ue_pct_uc=0.0,
        is_ortotropico=False,
    ),
    "concreto": PropriedadesMaterial(
        nome="concreto",
        rotulo_pt="Concreto (reforços/etapas modernas)",
        difusividade_m2_s=5.0e-6,
        coef_dilatacao_1_c=10.0e-6,
        difusividade_transversal_m2_s=5.0e-6,
        difusividade_longitudinal_m2_s=5.0e-6,
        coef_dilatacao_transv_1_c=10.0e-6,
        coef_higro_long_ue_pct_uc=0.0,
        coef_higro_transv_ue_pct_uc=0.0,
        is_ortotropico=False,
    ),
    "madeira_conifera": PropriedadesMaterial(
        nome="madeira_conifera",
        rotulo_pt="Madeira de conífera ou densidade leve (cedro, pinho, peroba)",
        difusividade_m2_s=1.6e-7,
        coef_dilatacao_1_c=3.8e-6,
        difusividade_transversal_m2_s=1.6e-7,
        difusividade_longitudinal_m2_s=2.9e-7,
        coef_dilatacao_transv_1_c=33.0e-6,
        coef_higro_long_ue_pct_uc=50.0,
        coef_higro_transv_ue_pct_uc=2000.0,
        is_ortotropico=True,
        tau_higro_padrao_s=TAU_HIGRO_CONIFERA_S,
    ),
    "madeira_tropical": PropriedadesMaterial(
        nome="madeira_tropical",
        rotulo_pt="Madeira tropical densa (ipê, maçaranduba, jatobá)",
        difusividade_m2_s=1.4e-7,
        coef_dilatacao_1_c=3.8e-6,
        difusividade_transversal_m2_s=1.4e-7,
        difusividade_longitudinal_m2_s=2.5e-7,
        coef_dilatacao_transv_1_c=46.0e-6,
        coef_higro_long_ue_pct_uc=50.0,
        coef_higro_transv_ue_pct_uc=2900.0,
        is_ortotropico=True,
        tau_higro_padrao_s=TAU_HIGRO_TROPICAL_S,
    ),
}

ALIAS_MATERIAIS: Dict[str, str] = {
    "madeira": "madeira_conifera",
    "cedro": "madeira_conifera",
    "pinho": "madeira_conifera",
    "peroba": "madeira_conifera",
    "ipe": "madeira_tropical",
    "ipê": "madeira_tropical",
    "macaranduba": "madeira_tropical",
    "maçaranduba": "madeira_tropical",
    "jatoba": "madeira_tropical",
    "jatobá": "madeira_tropical",
    "tijolo_macico": "tijolo",
    "tijolo maciço": "tijolo",
    "pedra_aparente": "pedra",
    "cal": "argamassa",
    "concreto_armado": "concreto",
}

ORIENTACOES_VALIDAS = ("longitudinal", "radial", "tangencial", "transversal")


def normaliza_nome_material(nome: Optional[str]) -> str:
    """Resolve aliases e valida o nome canônico do material (default 'tijolo')."""
    if nome is None:
        return "tijolo"
    chave = str(nome).strip().lower()
    chave = ALIAS_MATERIAIS.get(chave, chave)
    if chave not in CATALOGO_MATERIAIS:
        raise ValueError(f"material desconhecido: {nome!r}; opções: {sorted(CATALOGO_MATERIAIS)}")
    return chave


def resolver_material(nome: Optional[str], usar_cpp: bool = True) -> PropriedadesMaterial:
    """Retorna as propriedades do material, preferindo os traits C++20 quando disponíveis."""
    chave = normaliza_nome_material(nome)
    base = CATALOGO_MATERIAIS[chave]
    if usar_cpp:
        try:
            from alakoro_core import mse_material_hygro_traits_d

            d = mse_material_hygro_traits_d(chave)
            return PropriedadesMaterial(
                nome=chave,
                rotulo_pt=base.rotulo_pt,
                difusividade_m2_s=float(d["difusividade_m2_s"]),
                coef_dilatacao_1_c=float(d["coef_dilatacao_1_c"]),
                difusividade_transversal_m2_s=float(d["difusividade_transversal_m2_s"]),
                difusividade_longitudinal_m2_s=float(d["difusividade_longitudinal_m2_s"]),
                coef_dilatacao_transv_1_c=float(d["coef_dilatacao_transv_1_c"]),
                coef_higro_long_ue_pct_uc=float(d["coef_higro_long_ue_pct_uc"]),
                coef_higro_transv_ue_pct_uc=float(d["coef_higro_transv_ue_pct_uc"]),
                is_ortotropico=bool(d["is_ortotropico"]),
                tau_higro_padrao_s=base.tau_higro_padrao_s,
            )
        except (ImportError, AttributeError, ValueError):
            pass
    return base


def difusividade_por_orientacao(props: PropriedadesMaterial, orientacao: str = "transversal") -> float:
    """Difusividade térmica efetiva conforme a orientação da fibra em relação aos veios."""
    if not props.is_ortotropico:
        return props.difusividade_m2_s
    if orientacao == "longitudinal":
        return props.difusividade_longitudinal_m2_s
    return props.difusividade_transversal_m2_s


def cte_por_orientacao(props: PropriedadesMaterial, orientacao: str = "longitudinal") -> float:
    """Coeficiente de dilatação térmica [1/°C] conforme a orientação da fibra."""
    if not props.is_ortotropico:
        return props.coef_dilatacao_1_c
    if orientacao == "longitudinal":
        return props.coef_dilatacao_1_c
    return props.coef_dilatacao_transv_1_c


def beta_higro_ue_rh(
    props: PropriedadesMaterial, orientacao: str = "longitudinal", d_emc_d_ur: float = D_EMC_D_UR_PADRAO
) -> float:
    """Coeficiente higroscópico efetivo [µε / %UR] para a orientação da fibra."""
    if not props.is_ortotropico:
        return 0.0
    beta_mc = props.coef_higro_long_ue_pct_uc if orientacao == "longitudinal" else props.coef_higro_transv_ue_pct_uc
    return float(beta_mc * d_emc_d_ur)


def constroi_serie_ur(
    n_t: int,
    fs_hz: float,
    ur_base_pct: float = 65.0,
    amplitude_diaria_pct: float = 8.0,
    amplitude_semanal_pct: float = 12.0,
    fase_diaria_rad: float = 0.0,
    frentes_umidade: Optional[np.ndarray] = None,
    rng: Optional[np.random.Generator] = None,
    ruido_pct: float = 0.5,
) -> np.ndarray:
    """Gera série temporal sintética de UR [%] com ciclo diário, semanal e frentes úmidas.

    Em igrejas coloniais sem barreira de vapor, o sótão/cobertura de madeira
    apresenta oscilação diária de UR muito maior que a nave (Paevere et al., 2009),
    além de degraus de vários dias em frentes de chuva (Anaf et al., 2020).
    """
    if n_t <= 0 or fs_hz <= 0.0:
        raise ValueError("constroi_serie_ur: n_t e fs_hz devem ser positivos")
    t = np.arange(n_t, dtype=float) / fs_hz
    omega_d = 2.0 * np.pi / 86400.0
    omega_sem = 2.0 * np.pi / (7.0 * 86400.0)
    ur = (
        ur_base_pct
        + amplitude_diaria_pct * np.sin(omega_d * t + fase_diaria_rad)
        + amplitude_semanal_pct * np.sin(omega_sem * t)
    )
    if frentes_umidade is not None:
        ur = ur + np.asarray(frentes_umidade, dtype=float) * np.ones(n_t)
    if rng is not None and ruido_pct > 0.0:
        ur = ur + rng.normal(0.0, ruido_pct, n_t)
    return np.clip(ur, 5.0, 100.0)


def calcular_strain_higroscopico(
    ur_pct: np.ndarray, dt_s: float, tau_s: float, beta_ue_rh: float, ur_referencia_pct: float = np.nan
) -> np.ndarray:
    """Calcula ε_hig(t) [µε] via núcleo C++20 (`mse_hygro_strain_d`) ou fallback NumPy."""
    ur = np.asarray(ur_pct, dtype=float)
    if ur.ndim != 1 or ur.size == 0:
        raise ValueError("calcular_strain_higroscopico: ur_pct deve ser um array 1D não vazio")
    try:
        from alakoro_core import mse_hygro_strain_d

        return np.asarray(
            mse_hygro_strain_d(ur, float(dt_s), float(tau_s), float(beta_ue_rh), float(ur_referencia_pct)),
            dtype=float,
        )
    except (ImportError, AttributeError):
        pass
    if dt_s <= 0.0 or tau_s < 0.0 or beta_ue_rh < 0.0:
        raise ValueError("calcular_strain_higroscopico: dt_s > 0, tau_s >= 0 e beta_ue_rh >= 0 são exigidos")
    peso = 1.0 if tau_s == 0.0 else 1.0 - float(np.exp(-dt_s / tau_s))
    tem_ref = bool(np.isfinite(ur_referencia_pct))
    ref = float(ur_referencia_pct) if tem_ref else float("nan")
    saida = np.full(ur.shape, np.nan)
    estado = float("nan")
    iniciado = False
    for k, valor in enumerate(ur):
        if not np.isfinite(valor):
            continue
        if not iniciado:
            estado = float(valor)
            if not tem_ref:
                ref = float(valor)
            iniciado = True
        else:
            estado += peso * (float(valor) - estado)
        saida[k] = beta_ue_rh * (estado - ref)
    return saida
