"""
Alakoro FiberSense — Análise modal FEA simplificada para OSP (MAC/EffI).
Simplified modal FEA for optimal sensor placement (heritage façades).

Frente 4.3 (frentes de avaliação da sessão 2026-12-13): posicionamento ótimo
de sensores para SHM de alvenaria com métricas formais de OSP — MAC (Modal
Assurance Criterion) e EffI (Effective Independence, Kammer) — fundamentado em
Chaves et al. (2023/2025, citados no doc mestre). **Não é OpenFOAM**: CFD não
serve para análise modal estrutural; o MVP usa um **modelo reduzido próprio**:

- **Placa fina de Kirchhoff** (elemento retangular ACM não conforme, 4 nós,
  12 GDL [w, ∂w/∂x, ∂w/∂y] por nó) discretizada em grade regular; rigidez e
  massa **consistentes** integradas por Gauss 4×4 (exatas para o integrando
  polinomial — sem matrizes copiadas de memória);
- **Condições de contorno** "simples" (w=0 nas bordas — fachada emoldurada
  por vigas de amarração) ou "engastado" (w e rotações nulos) — condições
  essenciais eliminadas, K reduzida positiva definida;
- **Autoproblema** `scipy.sparse.linalg.eigsh` (sigma=0, k ~ 10–20 modos);
- **Validação contra a solução analítica** da placa simplesmente apoiada
  (frequências e modos senoidais exatos — ver `tests/test_heritage_modal.py`);
- **Detectabilidade com gauge length** via o filtro espacial C++20 do próprio
  núcleo (`mse_gauge_sinc_d`, H(kx) = sinc(kx·Lg/2)) — conexão pedida entre
  OSP e o `filtra_gauge_sinc` do `mse.hpp`.

Saída: pontos ótimos de instalação (coordenadas xy [m] da fachada) que
alimentam `combina_criticidade` como `regioes_prioritarias` (ver
`mascara_regioes_prioritarias`), mais frequências, matriz MAC e
detectabilidade por modo.

Limitações honestas do MVP: a montagem é de placa plana retangular com
domínio mascarado opcional (Fase 5: furos/aberturas/contorno da nuvem via
`mascara_dominio`; apoios de contato via `mascara_apoio` — sem extração
automática de BC do contato com o solo); material isotrópico homogeneizado
(alvenaria histórica como meio equivalente — valores típicos de literatura,
sem homogeneização de juntas); gauge avaliado ao longo de x (fibra
predominantemente horizontal); EffI sobre deslocamentos ou sobre ‖κx‖
(`criterio="curvatura"`, observável DAS puro — Fase 5).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import eigsh

__all__ = [
    "CATÁLOGO_MECÂNICO",
    "ConfigModalPlaca",
    "modos_placa",
    "frequencias_teoricas_placa",
    "identifica_pares_mn",
    "matriz_mac",
    "efii_seleciona",
    "atenuacao_gauge_modos",
    "curvatura_x_modos",
    "mascara_dominio_da_valida",
    "analise_modal_fachada",
    "mascara_regioes_prioritarias",
]

try:  # filtro espacial de gauge length do núcleo C++20 (mse.hpp)
    import alakoro_core._alakoro_core as _nucleo

    _TEM_FILTRO_GAUGE = hasattr(_nucleo, "mse_gauge_sinc_d")
except Exception:  # pragma: sem cobertura (núcleo sempre presente no projeto)
    _nucleo = None
    _TEM_FILTRO_GAUGE = False


# Propriedades MECÂNICAS homogeneizadas (o catálogo higrotérmico de
# `alakoro.mse.materials` não tem E/ρ/ν). Valores típicos de literatura para
# alvenaria histórica e madeira (Lourenço; Glass & Zelinka 2021, USDA
# FPL-GTR-282): ordem de grandeza para projeto preliminar, NÃO para
# verificação estrutural.
CATÁLOGO_MECÂNICO: Dict[str, Dict[str, float]] = {
    "tijolo": {"young_pa": 4.5e9, "densidade_kg_m3": 1900.0, "poisson": 0.20},
    "pedra": {"young_pa": 6.0e9, "densidade_kg_m3": 2200.0, "poisson": 0.22},
    "argamassa": {"young_pa": 2.0e9, "densidade_kg_m3": 1700.0, "poisson": 0.20},
    "concreto": {"young_pa": 25.0e9, "densidade_kg_m3": 2400.0, "poisson": 0.20},
    "madeira_conifera": {"young_pa": 9.0e9, "densidade_kg_m3": 480.0, "poisson": 0.35},
    "madeira_tropical": {"young_pa": 16.0e9, "densidade_kg_m3": 900.0, "poisson": 0.40},
}


@dataclass
class ConfigModalPlaca:
    """Configuração da análise modal da placa (fachada de alvenaria).

    Parameters
    ----------
    largura_m, altura_m : float
        Dimensões em planta da fachada [m] (> 0). Na análise de uma nuvem
        real, use as extensões u/v da projeção no plano PCA.
    espessura_m : float
        Espessura da parede [m] (> 0) — parâmetro do modelo (não extraído
        automaticamente da nuvem).
    material : str
        Chave de `CATÁLOGO_MECÂNICO` ("tijolo" padrão). Sobrescritas pelos
        campos ``young_pa``/``densidade_kg_m3``/``poisson`` quando informados.
    apoios : str
        "simples" (w=0 nas 4 bordas; rotações livres — fachada emoldurada)
        ou "engastado" (w e rotações nulos nas bordas).
    n_elementos_x, n_elementos_y : int
        Discretização da grade [elementos] (>= 2 por eixo).
    n_modos : int
        Número de modos a extrair no autoproblema [adimensional] (>= 1).
    gauge_length_m : float
        Comprimento de medição (gauge) do DAS/DSS [m] (>= 0; 0 desativa a
        avaliação de detectabilidade).
    young_pa, densidade_kg_m3, poisson : float, opcional
        Sobrescritas explícitas das propriedades mecânicas [Pa],
        [kg/m³] e [adimensional] em [0, 0.5).
    """

    largura_m: float = 8.0
    altura_m: float = 6.0
    espessura_m: float = 0.4
    material: str = "tijolo"
    apoios: str = "simples"
    n_elementos_x: int = 24
    n_elementos_y: int = 18
    n_modos: int = 10
    gauge_length_m: float = 10.0
    young_pa: Optional[float] = None
    densidade_kg_m3: Optional[float] = None
    poisson: Optional[float] = None
    # Fase 5 — extensões de geometria/BC:
    mascara_dominio: Optional[np.ndarray] = None  # bool (ny+1, nx+1): False elimina o nó
    mascara_apoio: Optional[np.ndarray] = None    # bool (ny+1, nx+1): True fixa w=0 no nó

    def __post_init__(self) -> None:
        if self.largura_m <= 0.0 or self.altura_m <= 0.0 or self.espessura_m <= 0.0:
            raise ValueError("largura_m/altura_m/espessura_m devem ser > 0 [m]")
        if self.n_elementos_x < 2 or self.n_elementos_y < 2:
            raise ValueError("n_elementos_x/n_elementos_y devem ser >= 2")
        if self.n_modos < 1:
            raise ValueError("n_modos deve ser >= 1")
        if self.gauge_length_m < 0.0:
            raise ValueError("gauge_length_m deve ser >= 0 [m]")
        if self.apoios not in ("simples", "engastado"):
            raise ValueError("apoios deve ser 'simples' ou 'engastado'")
        if self.material not in CATÁLOGO_MECÂNICO:
            raise ValueError(
                f"material desconhecido: {self.material!r}; opções: "
                f"{sorted(CATÁLOGO_MECÂNICO)}"
            )
        props = CATÁLOGO_MECÂNICO[self.material]
        if self.young_pa is None:
            self.young_pa = float(props["young_pa"])
        if self.densidade_kg_m3 is None:
            self.densidade_kg_m3 = float(props["densidade_kg_m3"])
        if self.poisson is None:
            self.poisson = float(props["poisson"])
        if self.young_pa <= 0.0 or self.densidade_kg_m3 <= 0.0:
            raise ValueError("young_pa/densidade_kg_m3 devem ser > 0")
        if not (0.0 <= self.poisson < 0.5):
            raise ValueError("poisson deve estar em [0, 0.5)")


# ─── Elemento de placa (Kirchhoff ACM, integração de Gauss 4×4) ─────────────


def _hermite(t: np.ndarray) -> Dict[str, np.ndarray]:
    """Funções de Hermite cúbicas no intervalo ξ ∈ [-1, 1] e derivadas.

    Retorna dicionário com Nw1/Na1/Nw2/Na2 e as derivadas de 1ª e 2ª ordem
    (d, dd) — shape broadcast do argumento ``t``.
    """
    t2 = t * t
    t3 = t2 * t
    return {
        "Nw1": (2.0 - 3.0 * t + t3) / 4.0,
        "Na1": (1.0 - t - t2 + t3) / 4.0,
        "Nw2": (2.0 + 3.0 * t - t3) / 4.0,
        "Na2": (-1.0 - t + t2 + t3) / 4.0,
        "dNw1": (-3.0 + 3.0 * t2) / 4.0,
        "dNa1": (-1.0 - 2.0 * t + 3.0 * t2) / 4.0,
        "dNw2": (3.0 - 3.0 * t2) / 4.0,
        "dNa2": (-1.0 + 2.0 * t + 3.0 * t2) / 4.0,
        "ddNw1": 6.0 * t / 4.0,
        "ddNa1": (-2.0 + 6.0 * t) / 4.0,
        "ddNw2": -6.0 * t / 4.0,
        "ddNa2": (2.0 + 6.0 * t) / 4.0,
    }


def _elemento_placa(
    a: float, b: float, rigidez: float, poisson: float, rho_h: float
) -> Tuple[np.ndarray, np.ndarray]:
    """K_e (12×12) e M_e (12×12) do elemento retangular de placa fina.

    GDL locais por nó (ordem (-1,-1), (+1,-1), (+1,+1), (-1,+1)):
    [w, ∂w/∂x, ∂w/∂y]. Integração de Gauss 4×4 (exata: o integrando é
    polinomial de grau <= 6 em cada variável).
    """
    # Pontos e pesos de Gauss-Legendre (4 pontos) em [-1, 1].
    pontos, pesos = np.polynomial.legendre.leggauss(4)
    hx = _hermite(pontos)
    D = rigidez * np.array(
        [[1.0, poisson, 0.0], [poisson, 1.0, 0.0], [0.0, 0.0, (1.0 - poisson) / 2.0]]
    )
    # Funções de forma e derivadas por nó local: [(base_ξ, base_η), ...]
    nos = [("1", "1"), ("2", "1"), ("2", "2"), ("1", "2")]
    K_e = np.zeros((12, 12))
    M_e = np.zeros((12, 12))
    for i in range(4):
        xi = pontos[i]
        hx_i = {k: v[i] for k, v in hx.items()}
        for j in range(4):
            eta = pontos[j]
            hx_j = {k: v[j] for k, v in hx.items()}
            peso = pesos[i] * pesos[j] * (a * b / 4.0)
            # Monta S (1×12), B (3×12) avaliados em (xi, eta).
            S = np.zeros(12)
            B = np.zeros((3, 12))
            for k, (bx, by) in enumerate(nos):
                Nwx, Nax = hx_i["Nw" + bx], hx_i["Na" + bx]
                Nwy, Nay = hx_j["Nw" + by], hx_j["Na" + by]
                dNwx, dNax = hx_i["dNw" + bx], hx_i["dNa" + bx]
                dNwy, dNay = hx_j["dNw" + by], hx_j["dNa" + by]
                ddNwx, ddNax = hx_i["ddNw" + bx], hx_i["ddNa" + bx]
                ddNwy, ddNay = hx_j["ddNw" + by], hx_j["ddNa" + by]
                S[3 * k] = Nwx * Nwy
                S[3 * k + 1] = (a / 2.0) * Nax * Nwy
                S[3 * k + 2] = (b / 2.0) * Nwx * Nay
                # Curvaturas: κx = 4/a² w_ξξ; κy = 4/b² w_ηη; κxy = 8/(ab) w_ξη.
                B[0, 3 * k] = (4.0 / a**2) * ddNwx * Nwy
                B[0, 3 * k + 1] = (4.0 / a**2) * (a / 2.0) * ddNax * Nwy
                B[0, 3 * k + 2] = (4.0 / a**2) * (b / 2.0) * ddNwx * Nay
                B[1, 3 * k] = (4.0 / b**2) * Nwx * ddNwy
                B[1, 3 * k + 1] = (4.0 / b**2) * (a / 2.0) * Nax * ddNwy
                B[1, 3 * k + 2] = (4.0 / b**2) * (b / 2.0) * Nwx * ddNay
                w_xi_eta = (
                    dNwx * dNwy,
                    (a / 2.0) * dNax * dNwy,
                    (b / 2.0) * dNwx * dNay,
                )
                B[2, 3 * k] = (8.0 / (a * b)) * w_xi_eta[0]
                B[2, 3 * k + 1] = (8.0 / (a * b)) * w_xi_eta[1]
                B[2, 3 * k + 2] = (8.0 / (a * b)) * w_xi_eta[2]
            K_e += peso * (B.T @ D @ B)
            M_e += peso * rho_h * np.outer(S, S)
    return K_e, M_e


def _monta_grade(
    cfg: ConfigModalPlaca,
) -> Tuple[Any, Any, np.ndarray, Tuple[int, int]]:
    """Monta K e M esparsas e o mapa de GDL livres.

    Returns
    -------
    K, M : scipy.sparse.csr
        Matrizes reduzidas (GDL livres apenas).
    livres : np.ndarray
        Índices dos GDL livres no vetor global (3 por nó).
    """
    nx, ny = cfg.n_elementos_x, cfg.n_elementos_y
    a = cfg.largura_m / nx
    b = cfg.altura_m / ny
    rigidez = cfg.young_pa * cfg.espessura_m**3 / (12.0 * (1.0 - cfg.poisson**2))
    rho_h = cfg.densidade_kg_m3 * cfg.espessura_m
    K_e, M_e = _elemento_placa(a, b, rigidez, cfg.poisson, rho_h)

    n_nos = (nx + 1) * (ny + 1)
    n_gdl = 3 * n_nos

    def gdl_no(i: int, j: int) -> np.ndarray:
        """GDLs do nó (i, j), i ∈ [0, nx] (x), j ∈ [0, ny] (y)."""
        base = 3 * (j * (nx + 1) + i)
        return np.array([base, base + 1, base + 2])

    # Condições de contorno essenciais nas 4 bordas.
    fixos: List[int] = []
    for i in range(nx + 1):
        for j in (0, ny):
            g = gdl_no(i, j)
            fixos.append(g[0])
            if cfg.apoios == "engastado":
                fixos.extend([g[1], g[2]])
    for j in range(1, ny):
        for i in (0, nx):
            g = gdl_no(i, j)
            fixos.append(g[0])
            if cfg.apoios == "engastado":
                fixos.extend([g[1], g[2]])
    # Fase 5 — máscara de apoio (contato real): nós marcados ficam com w=0
    # (vigas de amarração/tirantes), além das condições de borda usuais.
    if cfg.mascara_apoio is not None:
        apoio = np.asarray(cfg.mascara_apoio, dtype=bool)
        if apoio.shape != (ny + 1, nx + 1):
            raise ValueError(
                f"mascara_apoio deve ter shape {(ny + 1, nx + 1)} "
                f"[bool]; recebido: {apoio.shape}"
            )
        for j in range(ny + 1):
            for i in range(nx + 1):
                if apoio[j, i]:
                    fixos.append(int(gdl_no(i, j)[0]))
    # Fase 5 — domínio mascarado (furos/aberturas/contorno real): nós fora
    # da máscara são ELIMINADOS (todos os GDL prescritos), como se w, θx e
    # θy valessem 0 ali — aproximação de condição essencial do FEM.
    if cfg.mascara_dominio is not None:
        dominio = np.asarray(cfg.mascara_dominio, dtype=bool)
        if dominio.shape != (ny + 1, nx + 1):
            raise ValueError(
                f"mascara_dominio deve ter shape {(ny + 1, nx + 1)} "
                f"[bool]; recebido: {dominio.shape}"
            )
        fora = np.argwhere(~dominio)
        for j, i in fora:
            g = gdl_no(int(i), int(j))
            fixos.extend([int(g[0]), int(g[1]), int(g[2])])
    fixos_arr = np.unique(np.asarray(fixos, dtype=int))
    mascara = np.ones(n_gdl, dtype=bool)
    mascara[fixos_arr] = False
    livres = np.nonzero(mascara)[0]
    if len(livres) < 3:
        raise ValueError(
            "máscara de domínio/apoio elimina nós demais: restam menos de 3 "
            "GDL livres — refine a grade ou revise as máscaras"
        )
    redutor = np.full(n_gdl, -1, dtype=int)
    redutor[livres] = np.arange(len(livres))

    linhas: List[np.ndarray] = []
    colunas: List[np.ndarray] = []
    dados_k: List[np.ndarray] = []
    dados_m: List[np.ndarray] = []
    for j in range(ny):
        for i in range(nx):
            nos_elem = [gdl_no(i, j), gdl_no(i + 1, j), gdl_no(i + 1, j + 1), gdl_no(i, j + 1)]
            elem = np.concatenate(nos_elem)
            ee = redutor[elem]
            ok = ee >= 0
            ee_l, ee_c = ee[ok], ee[ok]
            li, ci = np.meshgrid(ee_l, ee_c, indexing="ij")
            sub = np.ix_(ok, ok)
            linhas.append(li.ravel())
            colunas.append(ci.ravel())
            dados_k.append(K_e[sub].ravel())
            dados_m.append(M_e[sub].ravel())
    K = coo_matrix(
        (np.concatenate(dados_k), (np.concatenate(linhas), np.concatenate(colunas))),
        shape=(len(livres), len(livres)),
    ).tocsr()
    M = coo_matrix(
        (np.concatenate(dados_m), (np.concatenate(linhas), np.concatenate(colunas))),
        shape=(len(livres), len(livres)),
    ).tocsr()
    return K, M, livres, (nx, ny)


def modos_placa(cfg: ConfigModalPlaca) -> Dict[str, Any]:
    """Resolve o autoproblema modal da placa e identifica os modos.

    Parameters
    ----------
    cfg : ConfigModalPlaca
        Geometria, material, apoios, discretização e nº de modos.

    Returns
    -------
    dict
        ``frequencias_hz`` ((k,)), ``modos`` ((ny+1, nx+1, k) — deslocamento
        w em cada nó; bordas com w prescrito vêm 0), ``coords_xy`` ((ny+1,
        nx+1, 2) [m]), ``n_gdl_livres`` (int) e ``config`` (cfg).

    Raises
    ------
    RuntimeError
        Se o autoproblema não convergir.
    """
    K, M, livres, (nx, ny) = _monta_grade(cfg)
    k = min(cfg.n_modos, K.shape[0] - 2)
    if k < 1:
        raise RuntimeError("discretização pequena demais para extrair modos")
    try:
        autovalores, autovetores = eigsh(K, k=k, M=M, sigma=0.0, which="LM")
    except Exception as exc:  # noqa: BLE001 - relatado em PT
        raise RuntimeError(f"autoproblema modal não convergiu: {exc}") from exc
    ordem = np.argsort(autovalores)
    autovalores = autovalores[ordem]
    autovetores = autovetores[:, ordem]
    frequencias = np.sqrt(np.clip(autovalores, 0.0, None)) / (2.0 * np.pi)

    n_nos = (nx + 1) * (ny + 1)
    modos = np.zeros((ny + 1, nx + 1, k))
    xs = np.linspace(0.0, cfg.largura_m, nx + 1)
    ys = np.linspace(0.0, cfg.altura_m, ny + 1)
    coords = np.stack(np.meshgrid(xs, ys, indexing="xy"), axis=-1)
    for modo in range(k):
        w_nos = np.zeros(n_nos)
        for no in range(n_nos):
            gdl_w = 3 * no
            pos = livres.searchsorted(gdl_w)
            if pos < len(livres) and livres[pos] == gdl_w:
                w_nos[no] = autovetores[pos, modo]
        modos[:, :, modo] = w_nos.reshape(ny + 1, nx + 1)
    return {
        "frequencias_hz": frequencias,
        "modos": modos,
        "coords_xy": coords,
        "n_gdl_livres": int(len(livres)),
        "config": cfg,
    }


# ─── Validação analítica (placa simplesmente apoiada) ─────────────────────────


def frequencias_teoricas_placa(
    cfg: ConfigModalPlaca, pares: Sequence[Tuple[int, int]]
) -> np.ndarray:
    """Frequências exatas da placa simplesmente apoiada (Navier) [Hz].

    f_mn = (π/2) √(D/(ρh)) · [(m/a)² + (n/b)²], com
    D = E h³/(12(1-ν²)). Válido apenas para ``apoios="simples"``.

    Parameters
    ----------
    cfg : ConfigModalPlaca
        Geometria/material do modelo.
    pares : sequence of (int, int)
        Pares (m, n) de meias-ondas (>= 1).

    Returns
    -------
    np.ndarray
        Frequências [Hz] na ordem de ``pares``.
    """
    if cfg.apoios != "simples":
        raise ValueError("solução analítica só existe para apoios='simples'")
    D = cfg.young_pa * cfg.espessura_m**3 / (12.0 * (1.0 - cfg.poisson**2))
    fator = (np.pi / 2.0) * np.sqrt(D / (cfg.densidade_kg_m3 * cfg.espessura_m))
    saida = []
    for m, n in pares:
        if m < 1 or n < 1:
            raise ValueError("pares (m, n) devem ser >= 1")
        saida.append(fator * ((m / cfg.largura_m) ** 2 + (n / cfg.altura_m) ** 2))
    return np.asarray(saida)


def identifica_pares_mn(
    cfg: ConfigModalPlaca, resultado: Dict[str, Any], m_max: int = 6, n_max: int = 6
) -> List[Tuple[int, int]]:
    """Identifica o par (m, n) de cada modo por correlação com senos de Navier.

    Parameters
    ----------
    cfg : ConfigModalPlaca
        Configuração usada em `modos_placa`.
    resultado : dict
        Saída de `modos_placa`.
    m_max, n_max : int
        Buscas em 1..m_max / 1..n_max.

    Returns
    -------
    list of (int, int)
        Par (m, n) mais correlacionado por modo (ordem ascendente de
        frequência). Só é fisicamente significativo para apoios="simples".
    """
    xs = np.linspace(0.0, cfg.largura_m, cfg.n_elementos_x + 1)
    ys = np.linspace(0.0, cfg.altura_m, cfg.n_elementos_y + 1)
    senos: List[Tuple[Tuple[int, int], np.ndarray]] = []
    for m in range(1, m_max + 1):
        for n in range(1, n_max + 1):
            # Modo (m, n): m meias-ondas em x, n em y.
            forma = np.outer(
                np.sin(n * np.pi * ys / cfg.altura_m),
                np.sin(m * np.pi * xs / cfg.largura_m),
            )
            senos.append(((m, n), forma))
    pares: List[Tuple[int, int]] = []
    modos = resultado["modos"]
    for k in range(modos.shape[2]):
        melhor, melhor_corr = (1, 1), -1.0
        for par, forma in senos:
            a = modos[:, :, k].ravel()
            b = forma.ravel()
            denominador = np.linalg.norm(a) * np.linalg.norm(b)
            corr = float(abs(a @ b) / denominador) if denominador > 0.0 else 0.0
            if corr > melhor_corr:
                melhor, melhor_corr = par, corr
        pares.append(melhor)
    return pares


# ─── MAC e Effective Independence (Kammer) ────────────────────────────────────


def matriz_mac(modos_a: np.ndarray, modos_b: Optional[np.ndarray] = None) -> np.ndarray:
    """Matriz MAC (Modal Assurance Criterion) entre conjuntos de modos.

    MAC_ij = |φᵢᵀ ψⱼ|² / [(φᵢᵀφᵢ)(ψⱼᵀψⱼ)] — 1 indica modos proporcionais
    (mesma forma modal), ~0 indica ortogonalidade.

    Parameters
    ----------
    modos_a : np.ndarray
        Modos (N, k1) — colunas são as formas modais.
    modos_b : np.ndarray, opcional
        Modos (N, k2); None → MAC entre os próprios modos de ``modos_a``.

    Returns
    -------
    np.ndarray
        Matriz (k1, k2) em [0, 1].
    """
    A = np.asarray(modos_a, dtype=float)
    if A.ndim != 2 or A.shape[0] < 2 or A.shape[1] < 1:
        raise ValueError("modos_a deve ter shape (N>=2, k>=1)")
    B = A if modos_b is None else np.asarray(modos_b, dtype=float)
    if B.shape[0] != A.shape[0]:
        raise ValueError("modos_a e modos_b devem ter o mesmo N")
    if not (np.all(np.isfinite(A)) and np.all(np.isfinite(B))):
        raise ValueError("modos contêm valores não finitos (NaN/inf)")
    num = (A.T @ B) ** 2
    den = np.outer((A * A).sum(axis=0), (B * B).sum(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        mac = np.where(den > 0.0, num / np.maximum(den, 1.0e-300), 0.0)
    return np.clip(mac, 0.0, 1.0)


def efii_seleciona(modos_candidatos: np.ndarray, n_sensores: int) -> np.ndarray:
    """Seleciona pontos ótimos por Effective Independence (Kammer).

    Algoritmo: com Φ (n_cand × k) avaliada nos candidatos, E = diag(Φ G⁻¹ Φᵀ)
    com G = ΦᵀΦ (independente da seleção); iterativamente remove-se o
    candidato de menor E até restarem ``n_sensores``. Preserva a
    identificabilidade linear dos k modos com o menor nº de sensores.

    Parameters
    ----------
    modos_candidatos : np.ndarray
        Formas modais avaliadas nos pontos candidatos (n_cand, k).
    n_sensores : int
        Nº de sensores desejado [adimensional] (k <= n_sensores < n_cand).

    Returns
    -------
    np.ndarray
        Índices (ordem de remoção inversa — não ordenados por importância)
        dos pontos selecionados em ``modos_candidatos``.

    Raises
    ------
    ValueError
        Em shapes inválidas ou n_sensores fora de [k, n_cand).
    """
    phi = np.asarray(modos_candidatos, dtype=float)
    if phi.ndim != 2 or phi.shape[0] < 3 or phi.shape[1] < 1:
        raise ValueError("modos_candidatos deve ter shape (n_cand>=3, k>=1)")
    n_cand, k = phi.shape
    if not k <= n_sensores < n_cand:
        raise ValueError("n_sensores deve estar em [k, n_cand)")
    if not np.all(np.isfinite(phi)):
        raise ValueError("modos contêm valores não finitos (NaN/inf)")
    ativos = np.arange(n_cand)
    G = phi.T @ phi
    G_inv = np.linalg.inv(G)
    while len(ativos) > n_sensores:
        pa = phi[ativos]
        E = np.einsum("ij,jk,ik->i", pa, G_inv, pa)
        ativos = np.delete(ativos, int(np.argmin(E)))
    return ativos


# ─── Detectabilidade com gauge length ─────────────────────────────────────────


def atenuacao_gauge_modos(
    modos: np.ndarray,
    dx_m: float,
    gauge_length_m: float,
) -> np.ndarray:
    """Detectabilidade de cada modo sob o filtro espacial de gauge length.

    Aplica o filtro DAS H(kx) = sinc(kx·Lg/2) do núcleo C++20
    (`mse_gauge_sinc_d`, eixo x = colunas da grade, como a fibra
    predominantemente horizontal) e devolve ‖Hφ‖₂/‖φ‖₂ por modo — fração da
    energia modal que sobrevive à média espacial do gauge.

    Parameters
    ----------
    modos : np.ndarray
        Formas modais (ny+1, nx+1, k).
    dx_m : float
        Espaçamento da grade [m] (> 0).
    gauge_length_m : float
        Comprimento de medição [m] (>= 0; 0 → sem atenuação, retorna 1s).

    Returns
    -------
    np.ndarray
        Fração (k,) em [0, 1] por modo (ordem ascendente de frequência).
    """
    formas = np.asarray(modos, dtype=float)
    if formas.ndim != 3 or formas.shape[2] < 1:
        raise ValueError("modos deve ter shape (ny+1, nx+1, k>=1)")
    if dx_m <= 0.0 or not np.isfinite(dx_m):
        raise ValueError("dx_m deve ser finito e > 0 [m]")
    if gauge_length_m < 0.0:
        raise ValueError("gauge_length_m deve ser >= 0 [m]")
    k = formas.shape[2]
    if gauge_length_m == 0.0 or not _TEM_FILTRO_GAUGE:
        return np.ones(k)
    fracoes = np.empty(k)
    for i in range(k):
        entrada = np.ascontiguousarray(formas[:, :, i], dtype=np.float64)
        saida = _nucleo.mse_gauge_sinc_d(entrada, dx_m, gauge_length_m)
        num = float(np.linalg.norm(saida))
        den = float(np.linalg.norm(entrada))
        fracoes[i] = num / den if den > 0.0 else 0.0
    return np.clip(fracoes, 0.0, 1.0)


# ─── Análise de fachada de alto nível ─────────────────────────────────────────


def curvatura_x_modos(modos: np.ndarray, largura_m: float, n_elementos_x: int) -> np.ndarray:
    """Curvatura κx = ∂²w/∂x² dos modos nos nós internos (dif. finitas centrais).

    Parameters
    ----------
    modos : np.ndarray
        Deslocamentos w ((ny+1, nx+1, k)).
    largura_m : float
        Extensão em x da placa [m] (> 0).
    n_elementos_x : int
        Nº de elementos em x (nx+1 nós).

    Returns
    -------
    np.ndarray
        |κx| ((ny-1, nx-1, k)) [1/m] — valor absoluto (observável DAS: a fibra
        responde à magnitude da curvatura, não ao sinal).
    """
    dx = float(largura_m) / int(n_elementos_x)
    if dx <= 0.0:
        raise ValueError("largura_m/n_elementos_x devem dar dx > 0 [m]")
    kappa = (
        modos[1:-1, :-2, :]
        - 2.0 * modos[1:-1, 1:-1, :]
        + modos[1:-1, 2:, :]
    ) / dx**2
    return np.abs(kappa)


def mascara_dominio_da_valida(
    valida: np.ndarray, n_elementos_x: int, n_elementos_y: int
) -> np.ndarray:
    """Reamostra a máscara `valida` do raster da projeção nos nós da grade.

    Parameters
    ----------
    valida : np.ndarray
        Máscara bool (H, W) de `imagem_de_profundidade` — True onde há nuvem.
    n_elementos_x, n_elementos_y : int
        Discretização da grade (a grade tem nx+1 × ny+1 nós).

    Returns
    -------
    np.ndarray
        Máscara bool (ny+1, nx+1) — True = nó dentro do domínio da nuvem.
    """
    mascara = np.asarray(valida, dtype=bool)
    if mascara.ndim != 2 or mascara.size == 0:
        raise ValueError("valida deve ser uma máscara 2D não vazia [bool]")
    n_linhas, n_colunas = int(n_elementos_y) + 1, int(n_elementos_x) + 1
    # Amostragem por centro de célula: cada nó (j, i) mapeia para o pixel
    # central da célula correspondente no raster (coordenadas normalizadas).
    linhas = np.clip(
        np.round(
            (np.arange(n_linhas) + 0.5) / n_linhas * mascara.shape[0] - 0.5
        ).astype(int),
        0, mascara.shape[0] - 1,
    )
    colunas = np.clip(
        np.round(
            (np.arange(n_colunas) + 0.5) / n_colunas * mascara.shape[1] - 0.5
        ).astype(int),
        0, mascara.shape[1] - 1,
    )
    return mascara[linhas][:, colunas]


def analise_modal_fachada(
    largura_m: float,
    altura_m: float,
    espessura_m: float = 0.4,
    material: str = "tijolo",
    apoios: str = "simples",
    n_sensores: int = 8,
    gauge_length_m: float = 10.0,
    n_modos: int = 10,
    n_elementos_x: int = 24,
    n_elementos_y: int = 18,
    mascara_dominio: Optional[np.ndarray] = None,
    mascara_apoio: Optional[np.ndarray] = None,
    criterio: str = "deslocamento",
) -> Dict[str, Any]:
    """Pipeline completo de OSP modal para uma fachada (retangular ou mascarada).

    Resolve os modos da placa, identifica (m, n), calcula MAC, seleciona os
    pontos ótimos por EffI e avalia a detectabilidade de cada modo com o
    gauge length. Os pontos ótimos alimentam `combina_criticidade` via
    `mascara_regioes_prioritarias`.

    Parameters
    ----------
    largura_m, altura_m : float
        Extensões da fachada [m]. Com nuvem real: extensões u/v da projeção
        no plano PCA (`transformacao` de `imagem_de_profundidade`).
    espessura_m : float
        Espessura da parede [m].
    material : str
        Chave de `CATÁLOGO_MECÂNICO`.
    apoios : str
        "simples" (padrão) ou "engastado".
    n_sensores : int
        Nº de pontos ótimos de instalação [adimensional] (>= nº de modos).
    gauge_length_m : float
        Gauge do DAS/DSS [m] (0 desativa detectabilidade).
    n_modos : int
        Nº de modos alvo (<= n_sensores recomendado).
    n_elementos_x, n_elementos_y : int
        Discretização.
    mascara_dominio : np.ndarray, opcional (Fase 5)
        Máscara bool (ny+1, nx+1): False elimina o nó (furos de janelas,
        contorno real da fachada — ver `mascara_dominio_da_valida`).
    mascara_apoio : np.ndarray, opcional (Fase 5)
        Máscara bool (ny+1, nx+1): True fixa w=0 no nó (contato real com
        vigas de amarração/tirantes).
    criterio : str
        "deslocamento" (padrão — observável acelerométrico) ou "curvatura"
        (‖κx‖ dos modos — observável DAS puro, fibra colada à superfície).

    Returns
    -------
    dict
        ``pontos_otimos_xy`` ((n_sensores, 2) [m]), ``frequencias_hz``,
        ``pares_mn``, ``mac``, ``detectabilidade_gauge``, ``modos``,
        ``coords_xy``, ``config`` e ``criterio``.
    """
    if criterio not in ("deslocamento", "curvatura"):
        raise ValueError(
            f"criterio deve ser 'deslocamento' ou 'curvatura'; recebido: "
            f"{criterio!r}"
        )
    cfg = ConfigModalPlaca(
        largura_m=largura_m,
        altura_m=altura_m,
        espessura_m=espessura_m,
        material=material,
        apoios=apoios,
        n_elementos_x=n_elementos_x,
        n_elementos_y=n_elementos_y,
        n_modos=n_modos,
        gauge_length_m=gauge_length_m,
        mascara_dominio=mascara_dominio,
        mascara_apoio=mascara_apoio,
    )
    resultado = modos_placa(cfg)
    modos = resultado["modos"]
    nx, ny = cfg.n_elementos_x, cfg.n_elementos_y

    coords = resultado["coords_xy"]
    # Candidatos: nós estritamente internos, fora das bordas, do domínio e
    # fora dos apoios (candidatos prescritos têm observável nulo — o EffI
    # naturalmente não os escolheria, mas a filtragem deixa isso explícito).
    internos = coords[1:-1, 1:-1, :].reshape(-1, 2)
    validos = np.ones(len(internos), dtype=bool)
    if cfg.mascara_dominio is not None:
        validos &= np.asarray(cfg.mascara_dominio, dtype=bool)[1:-1, 1:-1].ravel()
    if cfg.mascara_apoio is not None:
        validos &= ~np.asarray(cfg.mascara_apoio, dtype=bool)[1:-1, 1:-1].ravel()
    if criterio == "curvatura":
        phi = curvatura_x_modos(modos, cfg.largura_m, nx).reshape(-1, modos.shape[2])
    else:
        phi = modos[1:-1, 1:-1, :].reshape(-1, modos.shape[2])
    internos = internos[validos]
    phi = phi[validos]
    if len(internos) == 0:
        raise ValueError(
            "máscaras eliminam todos os candidatos internos — refine a grade "
            "ou revise as máscaras de domínio/apoio"
        )
    if n_sensores > len(internos):
        raise ValueError(
            f"n_sensores ({n_sensores}) excede os nós internos disponíveis "
            f"({len(internos)}) — refine a grade"
        )
    if n_sensores < cfg.n_modos:
        raise ValueError("n_sensores deve ser >= n_modos (EffI preserva k modos)")
    selecionados = efii_seleciona(phi, n_sensores)
    pontos = internos[selecionados]

    dx = cfg.largura_m / nx
    detectabilidade = (
        atenuacao_gauge_modos(modos, dx, cfg.gauge_length_m)
        if cfg.gauge_length_m > 0.0
        else np.ones(modos.shape[2])
    )
    pares = (
        identifica_pares_mn(cfg, resultado)
        if cfg.apoios == "simples"
        else [None] * modos.shape[2]
    )
    return {
        "pontos_otimos_xy": pontos,
        "frequencias_hz": resultado["frequencias_hz"],
        "pares_mn": pares,
        "mac": matriz_mac(modos.reshape(-1, modos.shape[2])),
        "detectabilidade_gauge": detectabilidade,
        "modos": modos,
        "coords_xy": coords,
        "config": cfg,
        "criterio": criterio,
    }


def mascara_regioes_prioritarias(
    pontos_xy: np.ndarray,
    transformacao: Dict[str, Any],
    n_linhas: int,
    n_colunas: int,
    raio_m: float,
) -> np.ndarray:
    """Rasteriza pontos ótimos (xy [m]) em máscara 0/1 para `combina_criticidade`.

    Parameters
    ----------
    pontos_xy : np.ndarray
        Pontos (n, 2) [m] no sistema (x=u, y=v) da fachada.
    transformacao : dict
        Mesmo ``transformacao`` de `imagem_de_profundidade`
        (``umin``/``vmin``/``resolucao_m_px``).
    n_linhas, n_colunas : int
        Shape da grade da criticidade [pixels].
    raio_m : float
        Raio de influência de cada ponto [m] (> 0).

    Returns
    -------
    np.ndarray
        Máscara (n_linhas, n_colunas) bool — True nas vizinhanças dos pontos.
        Passe como ``regioes_prioritarias`` em `combina_criticidade`.
    """
    pontos = np.asarray(pontos_xy, dtype=float)
    if pontos.ndim != 2 or pontos.shape[1] != 2 or len(pontos) == 0:
        raise ValueError("pontos_xy deve ter shape (n>0, 2) [m]")
    if raio_m <= 0.0:
        raise ValueError("raio_m deve ser > 0 [m]")
    umin = float(transformacao["umin"])
    vmin = float(transformacao["vmin"])
    res = float(transformacao["resolucao_m_px"])
    mascara = np.zeros((n_linhas, n_colunas), dtype=bool)
    linhas, colunas = np.meshgrid(
        np.arange(n_linhas), np.arange(n_colunas), indexing="ij"
    )
    u = umin + (colunas + 0.5) * res
    v = vmin + (linhas + 0.5) * res
    for x, y in pontos:
        mascara |= (u - x) ** 2 + (v - y) ** 2 <= raio_m**2
    return mascara
