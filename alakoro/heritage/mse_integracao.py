"""
Alakoro FiberSense — Integração do planejamento heritage com o MSE.
Heritage planning → MSE integration (geometry + Lua scenarios).

Converte a rota da fibra (polilinha [m] do `alakoro.heritage.planejamento`)
na `GeometriaEstrutura` do módulo MSE (`alakoro.mse.structures`), dividindo
o percurso em `TrechoExposicao` por material e por orientação do segmento, e
gera o script Lua do cenário no formato de `examples/mse_igreja_colonial_mista.lua`
(tabela com `geometria`, `aquisicao`, `material`, `fissuras` e `gerador`),
pronto para `alakoro.mse.cenarios.carrega_cenario_lua`.

Converts the planned fiber polyline [m] into the MSE `GeometriaEstrutura`
(material/orientation stretch table) and emits a Lua scenario script loadable
by `carrega_cenario_lua`.
"""

from __future__ import annotations

from dataclasses import fields as campos_dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from alakoro_core import comprimento_polilinha

from ..mse.structures import ConfigAquisicaoMSE, GeometriaEstrutura, TrechoExposicao

_EPS = 1.0e-12

# Limites de octante para a classificação da direção do segmento [graus]:
# [0, 22.5] ∪ [157.5, 180) → longitudinal; [67.5, 112.5] → transversal;
# octantes intermediários → diagonal.
_LIMIAR_OCTANTE_GRAUS = 22.5

_ORIENTACOES_VALIDAS = ("longitudinal", "transversal", "diagonal")


def _classifica_orientacao(dx_m: float, dy_m: float) -> str:
    """Classifica a direção de um segmento (Δx, Δy) [m] por octante em graus.

    Retorna 'longitudinal' (0°/180°, ao longo do alinhamento da estrutura),
    'transversal' (90°, perpendicular) ou 'diagonal' (45°/135°). A direção
    é módulo 180° (segmento sem sentido) e módulo simetria de espelho.
    """
    angulo = abs(float(np.degrees(np.arctan2(dy_m, dx_m)))) % 180.0
    if angulo > 90.0:
        angulo = 180.0 - angulo
    if angulo <= _LIMIAR_OCTANTE_GRAUS:
        return "longitudinal"
    if angulo >= 90.0 - _LIMIAR_OCTANTE_GRAUS:
        return "transversal"
    return "diagonal"


def _amostra_mapa(mapa: Optional[np.ndarray], x_m: float, y_m: float, gsd_m_px: float) -> Optional[float]:
    """Vizinho mais próximo de um mapa 2D no ponto (x, y) [m] (clipado nas bordas)."""
    if mapa is None:
        return None
    m = np.asarray(mapa)
    linha = int(np.clip(round(y_m / gsd_m_px), 0, m.shape[0] - 1))
    coluna = int(np.clip(round(x_m / gsd_m_px), 0, m.shape[1] - 1))
    return m[linha, coluna]


def _criticidade_media_segmento(
    mapa_criticidade: np.ndarray, p0: np.ndarray, p1: np.ndarray,
    gsd_m_px: float, passo_m: float,
) -> float:
    """Média da criticidade no segmento, amostrada a cada ~`passo_m` [m]."""
    comprimento = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
    n = max(1, int(np.ceil(comprimento / max(passo_m, _EPS))))
    amostras = [
        float(_amostra_mapa(mapa_criticidade, x, y, gsd_m_px))
        for x, y in (p0 + (p1 - p0) * (i + 0.5) / n for i in range(n))
    ]
    return float(np.mean(amostras))


def rota_para_geometria(
    pontos_m: np.ndarray,
    *,
    mapa_material: Optional[np.ndarray] = None,
    gsd_m_px: float,
    passo_m: float,
    mapa_criticidade: Optional[np.ndarray] = None,
    material_padrao: Optional[str] = None,
    ganho_exposicao: float = 1.0,
    profundidade_posicoes: Optional[np.ndarray] = None,
) -> GeometriaEstrutura:
    """Converte a polilinha da rota [m] em `GeometriaEstrutura` para o MSE.

    O percurso é dividido em `TrechoExposicao` sempre que mudam o material
    (amostrado no ponto médio de cada segmento no `mapa_material`, indexado
    por pixel via `gsd_m_px`) ou a orientação do segmento (classificação por
    octante: 'longitudinal'/'transversal'/'diagonal').

    Parameters
    ----------
    pontos_m : np.ndarray
        Polilinha da rota (N, 2) [m], colunas (x, y) — mesmo formato de
        `planejar_instalacao()["pontos_m"]`; N >= 2.
    mapa_material : np.ndarray, opcional
        Mapa 2D de nomes de material ('tijolo', 'pedra', 'madeira_tropical'…)
        indexado por pixel; None usa `material_padrao` em todo o percurso.
    gsd_m_px : float
        Resolução dos mapas [m/pixel] (> 0); converte coordenadas [m] em
        índices de pixel.
    passo_m : float
        Espaçamento de amostragem [m] da criticidade ao longo de cada
        segmento (> 0).
    mapa_criticidade : np.ndarray, opcional
        Mapa 2D [0,1] da criticidade SHM (saída de `combina_criticidade`);
        None gera trechos com exposição 1.0.
    material_padrao : str, opcional
        Material quando `mapa_material` é None (None preserva o padrão
        'tijolo' de `TrechoExposicao`).
    ganho_exposicao : float
        Ganho [adimensional] da exposição por criticidade: cada trecho recebe
        ``exposicao = 1 + ganho · criticidade_média``. Exposição > 1 marca
        zona crítica (mais "visível" no MSE); note que
        `GeometriaEstrutura.fator_exposicao` clipa o fator em 1.0 — o valor
        bruto (> 1) fica registrado no trecho como prioridade de dano.
    profundidade_posicoes : np.ndarray, opcional
        Profundidade de instalação por posição [m] (mesmo contrato de
        `GeometriaEstrutura.profundidade_posicoes`).

    Returns
    -------
    GeometriaEstrutura
        ``comprimento_fibra_m`` = comprimento real da polilinha [m]
        (`alakoro_core.comprimento_polilinha`), trechos contíguos cobrindo o
        percurso inteiro (soma de ``fim_m − inicio_m`` = comprimento).

    Raises
    ------
    ValueError
        Se a polilinha não for (N>=2, 2), `gsd_m_px`/`passo_m` <= 0 ou os
        mapas não forem 2D (guards CL-01).
    """
    pontos = np.asarray(pontos_m, dtype=float)
    if pontos.ndim != 2 or pontos.shape[0] < 2 or pontos.shape[1] != 2:
        raise ValueError("pontos_m deve ter shape (N, 2) com N >= 2")
    if not np.all(np.isfinite(pontos)):
        raise ValueError("pontos_m contém valores não finitos (NaN/inf)")
    gsd = float(gsd_m_px)
    passo = float(passo_m)
    if not np.isfinite(gsd) or gsd <= 0.0:
        raise ValueError("gsd_m_px deve ser finito e > 0 [m/pixel]")
    if not np.isfinite(passo) or passo <= 0.0:
        raise ValueError("passo_m deve ser finito e > 0 [m]")
    for nome, mapa in (("mapa_material", mapa_material), ("mapa_criticidade", mapa_criticidade)):
        if mapa is not None and np.asarray(mapa).ndim != 2:
            raise ValueError(f"{nome} deve ser um array 2D")

    segmentos: List[Dict[str, Any]] = []
    for i in range(len(pontos) - 1):
        p0, p1 = pontos[i], pontos[i + 1]
        meio = 0.5 * (p0 + p1)
        material = _amostra_mapa(mapa_material, meio[0], meio[1], gsd)
        material = material_padrao if material is None else str(material)
        if not material:  # célula vazia ('') no mapa → padrão
            material = material_padrao
        orientacao = _classifica_orientacao(p1[0] - p0[0], p1[1] - p0[1])
        crit = (
            _criticidade_media_segmento(mapa_criticidade, p0, p1, gsd, passo)
            if mapa_criticidade is not None else 0.0
        )
        segmentos.append(
            {
                "comprimento_m": float(np.hypot(p1[0] - p0[0], p1[1] - p0[1])),
                "material": material,
                "orientacao": orientacao,
                "criticidade": crit,
            }
        )

    # Agrupa segmentos consecutivos de mesmo (material, orientação); a
    # criticidade do trecho é a média ponderada pelo comprimento dos segmentos.
    grupos: List[Dict[str, Any]] = []
    for seg in segmentos:
        chave = (seg["material"], seg["orientacao"])
        if grupos and grupos[-1]["chave"] == chave:
            grupos[-1]["crit_x_len"] += seg["criticidade"] * seg["comprimento_m"]
            grupos[-1]["comprimento_m"] += seg["comprimento_m"]
        else:
            grupos.append(
                {
                    "chave": chave,
                    "material": seg["material"],
                    "orientacao": seg["orientacao"],
                    "comprimento_m": seg["comprimento_m"],
                    "crit_x_len": seg["criticidade"] * seg["comprimento_m"],
                }
            )

    trechos: List[TrechoExposicao] = []
    acumulado = 0.0
    for grupo in grupos:
        criticidade_media = grupo["crit_x_len"] / max(grupo["comprimento_m"], _EPS)
        trechos.append(
            TrechoExposicao(
                inicio_m=acumulado,
                fim_m=acumulado + grupo["comprimento_m"],
                exposicao=1.0 + float(ganho_exposicao) * criticidade_media,
                material=grupo["material"],
                orientacao=grupo["orientacao"],
            )
        )
        acumulado += grupo["comprimento_m"]

    return GeometriaEstrutura(
        comprimento_fibra_m=float(comprimento_polilinha(pontos)),
        trechos=trechos,
        profundidade_posicoes=(
            None if profundidade_posicoes is None
            else np.asarray(profundidade_posicoes, dtype=float)
        ),
    )


# ---------------------------------------------------------------------------
# Serialização Lua (formato de examples/mse_igreja_colonial_mista.lua)
# ---------------------------------------------------------------------------


def _numero_lua(valor: float) -> str:
    """Formata um número em literal Lua (inteiros sem casa decimal).

    Não inteiros usam ``repr()`` (representação curta com round-trip exato do
    double — Lua parseia de volta no mesmo valor).
    """
    v = float(valor)
    if v.is_integer() and abs(v) < 1.0e15:
        return str(int(v))
    return repr(v)


def _str_lua(valor: str) -> str:
    """Escapa uma string como literal Lua entre aspas duplas."""
    return '"' + valor.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def _valor_lua(valor: Any, indent: int) -> str:
    """Serializa um valor Python (dict/list/escalar) em sintaxe Lua."""
    padrao = "  " * indent
    filho = "  " * (indent + 1)
    if isinstance(valor, dict):
        if not valor:
            return "{}"
        itens = [f"{filho}{chave} = {_valor_lua(v, indent + 1)}," for chave, v in valor.items()]
        return "{\n" + "\n".join(itens) + f"\n{padrao}}}"
    if isinstance(valor, (list, tuple)):
        if not valor:
            return "{}"
        return _lista_lua(list(valor), indent)
    if isinstance(valor, bool):
        return "true" if valor else "false"
    if isinstance(valor, (int, float, np.integer, np.floating)):
        return _numero_lua(float(valor))
    if valor is None:
        return "nil"
    return _str_lua(str(valor))


def _lista_lua(valores: List[Any], indent: int) -> str:
    """Lista Lua com quebra de linha a cada 8 itens (legibilidade de longos vetores)."""
    padrao = "  " * indent
    filho = "  " * (indent + 1)
    if len(valores) <= 8:
        return "{ " + ", ".join(_valor_lua(v, indent) for v in valores) + " }"
    linhas = []
    for i in range(0, len(valores), 8):
        bloco = ", ".join(_valor_lua(v, indent) for v in valores[i:i + 8])
        linhas.append(f"{filho}{bloco},")
    return "{\n" + "\n".join(linhas) + f"\n{padrao}}}"


def gera_cenario_lua(
    geometria: GeometriaEstrutura,
    *,
    aquisicao: Optional[Dict[str, Any]] = None,
    materiais: Optional[Dict[str, Any]] = None,
    fissuras: Optional[List[Any]] = None,
    gerador: Optional[Dict[str, Any]] = None,
) -> str:
    """Gera o script Lua do cenário MSE a partir da geometria planejada.

    Produz uma tabela no formato de `examples/mse_igreja_colonial_mista.lua`
    (chaves `geometria`, `aquisicao`, `material`, `fissuras`, `gerador`),
    pronta para `alakoro.mse.cenarios.carrega_cenario_lua`.

    Parameters
    ----------
    geometria : GeometriaEstrutura
        Geometria da rota (tipicamente de `rota_para_geometria`), com trechos
        [m] e opcionalmente `profundidade_posicoes` [m].
    aquisicao : dict, opcional
        Bloco `aquisicao` (n_posicoes, passo_espacial_m [m], fs_dts_hz [Hz],
        fs_dss_hz [Hz], fs_das_hz [Hz], duracao_s [s]); None usa os defaults
        de `ConfigAquisicaoMSE`.
    materiais : dict, opcional
        Bloco `material` (propriedades físicas por material); None emite
        ``material = {}``.
    fissuras : list, opcional
        Lista de fissuras do cenário (posição [m], abertura [mm] etc.);
        None emite ``fissuras = {}``.
    gerador : dict, opcional
        Bloco `gerador` (ex.: ``{"tipo": "cenario_igreja_colonial_mista", ...}``);
        None usa ``{"tipo": "cenario_fissura_multimodal"}``.

    Returns
    -------
    str
        Código Lua terminando em ``return { ... }`` (cenário completo).
    """
    if aquisicao is None:
        aquisicao = {
            campo.name: getattr(ConfigAquisicaoMSE(), campo.name) for campo in campos_dataclass(ConfigAquisicaoMSE)
        }

    trechos = [
        {
            chave: valor
            for chave, valor in (
                ("inicio_m", trecho.inicio_m),
                ("fim_m", trecho.fim_m),
                ("exposicao", trecho.exposicao),
                ("material", trecho.material),
                ("orientacao", trecho.orientacao),
            )
            if valor is not None
        }
        for trecho in geometria.trechos
    ]
    bloco_geometria: Dict[str, Any] = {
        "comprimento_fibra_m": float(geometria.comprimento_fibra_m),
        "trechos": trechos,
    }
    if geometria.profundidade_posicoes is not None:
        bloco_geometria["profundidade_posicoes"] = [
            float(v) for v in np.asarray(geometria.profundidade_posicoes, dtype=float).ravel()
        ]

    cenario: Dict[str, Any] = {
        "geometria": bloco_geometria,
        "aquisicao": dict(aquisicao),
        "material": dict(materiais or {}),
        "fissuras": list(fissuras or []),
        "gerador": dict(gerador or {"tipo": "cenario_fissura_multimodal"}),
    }

    linhas = [
        "-- Cenário MSE gerado por alakoro.heritage.mse_integracao.gera_cenario_lua",
        "-- (rota de fibra planejada por heritage planning -> módulo MSE)",
        "return " + _valor_lua(cenario, 0),
        "",
    ]
    return "\n".join(linhas)


__all__ = ["rota_para_geometria", "gera_cenario_lua"]
