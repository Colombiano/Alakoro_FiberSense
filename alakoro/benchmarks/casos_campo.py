"""
Alakoro FiberSense — Casos de Campo para Benchmarks / Field Benchmark Cases

Módulo da **Fase 11** (fecha o achado H-03 da auditoria técnica
`docs/technical_audit_das_dts_dss.md`: "nenhum notebook/caso de campo").
Padroniza os cinco casos de campo documentados na literatura — Culzean,
White Tiger, Neuquén, Trident e Montney — em dataclasses `CasoCampo`,
para que os notebooks de benchmark (`docs/benchmark_*.ipynb`) e, futuramente,
os dados reais da Fase 13 compartilhem exatamente a mesma configuração.

**Semântica honesta / Honest semantics:** todos os casos usam o
`SignatureGenerator` com parâmetros realistas (profundidades, vazões,
gauge lengths, fases do survey) porém **escalas reduzidas** — poços curtos,
`n_channels` moderado e `duration_s` de segundos a poucos minutos, contra
as horas dos surveys reais. Os notebooks deixam isso explícito em markdown
e comparam os resultados sintéticos com a "nota de campo" (`notas_pt`),
o *ground truth* qualitativo registrado nos papers de referência.

Sem dependências novas: apenas `dataclasses`, `numpy` (tipo) e o simulador
`alakoro.simulation.signature_generator`. Nenhuma mudança em C++ — a fase
é puramente orquestração (módulo Python + notebooks executáveis).

Module of **Phase 11** (closes audit finding H-03). Standardizes the five
field cases as `CasoCampo` dataclasses so the benchmark notebooks and,
later, real field data (Phase 13) share the same configuration. All cases
are **100 % synthetic at reduced scale**; `notas_pt` records the
qualitative field ground truth from the reference papers for comparison.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List

from alakoro.simulation.signature_generator import (
    AcquisitionConfig,
    SignatureGenerator,
    WellGeometry,
)

# Semente fixa e documentada: garante que `gera_caso()` seja determinística
# (duas chamadas com o mesmo caso devolvem arrays idênticos). Valor arbitrário
# estável, escolhido na Fase 11 (YYYYMMDD da fase).
# Fixed, documented seed: makes `gera_caso()` deterministic.
SEMENTE_PADRAO: int = 20261230


@dataclass(frozen=True)
class FaseSurvey:
    """Fase operacional do survey de campo / Operational survey phase.

    Attributes
    ----------
    nome : str
        Nome da fase (ex.: ``"shut-in"``, ``"sangria"``).
    duracao_h : float
        Duração da fase em horas, na escala **real** do survey documentado
        no paper (não a escala reduzida da simulação).
    descricao : str
        Descrição PT do que ocorre na fase e do que se espera observar.
    """

    nome: str
    duracao_h: float
    descricao: str


@dataclass(frozen=True)
class GeradorConfig:
    """Chamada configurada de um gerador do `SignatureGenerator`.

    Attributes
    ----------
    metodo : str
        Nome do método `generate_*` do `SignatureGenerator` (ex.:
        ``"generate_joule_thomson"``).
    kwargs : dict
        Argumentos nomeados da chamada. Devem ser coerentes com a escala
        reduzida do caso (profundidades dentro de
        ``[well.depth_top, well.depth_bottom]``, instantes dentro de
        ``acq.duration_s``).
    """

    metodo: str
    kwargs: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CasoCampo:
    """Caso de campo canônico para benchmark / Canonical field benchmark case.

    Agrega tudo o que um notebook de benchmark precisa: identificação do
    campo, referência SPE, geometria/aquisição enxutas, fases do survey real,
    geradores sintéticos configurados e a nota de campo (ground truth
    qualitativo) para comparação futura com dados reais.

    Attributes
    ----------
    nome : str
        Identificador curto do caso (ex.: ``"culzean"``); chave de
        `obtem_caso`.
    campo : str
        Nome do campo/poço.
    pais : str
        País do campo.
    contexto_pt, contexto_en : str
        Contexto do caso em português e inglês (problema, método, escala).
    referencia_spe : str
        Referência bibliográfica (SPE ou periódico) que documenta o caso real.
    well : WellGeometry
        Geometria enxuta do trecho monitorado (escala reduzida).
    acq : AcquisitionConfig
        Configuração de aquisição enxuta (duração reduzida, traço e gauge
        inspirados no caso real).
    fases : list of FaseSurvey
        Fases do survey **real** (com durações reais em horas), para
        documentação e para interpretação dos transientes sintéticos.
    geradores : list of GeradorConfig
        Geradores sintéticos que reproduzem, em escala reduzida, os eventos
        detectados no caso real.
    notas_pt : str
        O que o caso real detectou (ground truth de campo): profundidades,
        velocidades e conclusões reportadas no paper, para comparação
        qualitativa com os resultados sintéticos.
    """

    nome: str
    campo: str
    pais: str
    contexto_pt: str
    contexto_en: str
    referencia_spe: str
    well: WellGeometry
    acq: AcquisitionConfig
    fases: List[FaseSurvey]
    geradores: List[GeradorConfig]
    notas_pt: str


def _caso_culzean() -> CasoCampo:
    """Caso Culzean: HPHT gás, Mar do Norte (SPE-215512 / SPE-0324-0069-JPT)."""
    well = WellGeometry(depth_top=2200.0, depth_bottom=2400.0, n_channels=201)
    acq = AcquisitionConfig(
        trace_interval_s=600.0,  # DTS real: 1 traço / 10 min
        duration_s=10800.0,  # 3 h reduzidas (survey real: ~20 h)
        gauge_length_m=10.0,  # DAS real: gauge 10 m (amostragem 2,5 m)
        apply_gauge_filter=True,
        sampling_rate_hz=10000.0,  # taxa de pulso 10 kHz (metadado)
    )
    fases = [
        FaseSurvey("shut-in", 1.5, "Baseline geotérmico de referência para a inversão térmica."),
        FaseSurvey("fluxo_30_mmscf_d", 9.0, "Produção a 30 MMscf/d; DTS médio dos últimos 2 h por inversão."),
        FaseSurvey("fluxo_60_mmscf_d", 7.5, "Produção a 60 MMscf/d (máxima segura operacional)."),
        FaseSurvey("warm_back", 2.0, "Pós-fluxo shut-in: recuperação térmica (warm-back)."),
    ]
    geradores = [
        GeradorConfig(
            "generate_joule_thomson",
            {
                "interface_depth": 2300.0,
                "delta_t_cold": -45.0,
                "delta_t_hot": 3.0,
                "pressure_event_times": [7200.0, 9600.0],
            },
        ),
        GeradorConfig(
            "generate_perforation_effectiveness",
            {
                "perf_depths": [(2250.0, 2270.0), (2330.0, 2350.0)],
                "effective_perfs": [True, False],
                "start_time_s": 6000.0,
                "flow_duration_s": 1800.0,
            },
        ),
        GeradorConfig(
            "generate_warm_back",
            {
                "injection_depths": [2260.0, 2340.0],
                "injection_start_s": 600.0,
                "injection_duration_s": 1800.0,
                "warm_back_tau_s": 3600.0,
            },
        ),
    ]
    return CasoCampo(
        nome="culzean",
        campo="Culzean (poço C3)",
        pais="Reino Unido (Mar do Norte)",
        contexto_pt=(
            "Poço de gás HP/HT (936 bar, 170 °C) com fibra óptica em slickline. "
            "O PLT convencional falhou (tool lift limitaria o teste a ~25 % da "
            "vazão); o perfil de produção a 30 e 60 MMscf/d foi obtido por "
            "inversão térmica dos dados DTS complementados por DAS."
        ),
        contexto_en=(
            "HP/HT gas well (936 bar, 170 °C) with slickline-deployed fiber. "
            "Conventional PLT failed; production profiling at 30 and 60 MMscf/d "
            "was obtained by thermal inversion of DTS data with DAS support."
        ),
        referencia_spe="SPE-215512 (destaques em SPE-0324-0069-JPT, JPT 2024)",
        well=well,
        acq=acq,
        fases=fases,
        geradores=geradores,
        notas_pt=(
            "Perfil de vazão por inversão térmica onde o PLT falhou; DTS a 1 m "
            "com traço de 10 min, DAS a 2,5 m com gauge de 10 m; perfil de "
            "fluxo nas etapas de 30 e 60 MMscf/d usando o shut-in como "
            "referência geotérmica."
        ),
    )


def _caso_white_tiger() -> CasoCampo:
    """Caso White Tiger: gas lift offshore, Vietnã (SPE-219546-MS)."""
    well = WellGeometry(depth_top=3000.0, depth_bottom=3620.0, n_channels=311)
    acq = AcquisitionConfig(
        trace_interval_s=2.0,  # LF-DAS real: refresh de 2 s
        duration_s=1800.0,  # 30 min reduzidas (fase real: 4,5–6,5 h)
        gauge_length_m=10.0,
        apply_gauge_filter=True,
    )
    fases = [
        FaseSurvey("baseline", 1.0, "Baseline térmico antes da sangria do anular."),
        FaseSurvey("sangria", 2.0, "Bleed do anular A; observação de influxo e vazamento."),
        FaseSurvey("shut_in", 1.5, "Recuperação térmica após a sangria."),
        FaseSurvey("injecao_gas", 4.5, "Injeção de gás de lift (25 mil m³/d); validação cruzada do diagnóstico."),
        FaseSurvey("shut_in_final", 1.0, "Shut-in final de confirmação."),
    ]
    geradores = [
        GeradorConfig(
            "generate_glv_bellow_rupture",
            {
                "valve_depth": 3200.0,
                "n_valves": 5,
                "rupture_valve_idx": 2,
                "rupture_duration_s": 600.0,
            },
        ),
        GeradorConfig(
            "generate_valve_chatter",
            {
                "valve_depth": 3250.0,
                "chatter_frequency_hz": 0.2,
                "multipointing_cycle_min": 10.0,
                "start_time_s": 300.0,
            },
        ),
        GeradorConfig(
            "generate_leak_path",
            {
                "leak_depth": 3300.0,
                "leak_strength": 25.0,
                "bleed_start_s": 200.0,
                "bleed_duration_s": 600.0,
            },
        ),
        GeradorConfig(
            "generate_joule_thomson",
            {
                "interface_depth": 3400.0,
                "delta_t_cold": -40.0,
                "delta_t_hot": 20.0,
                "pressure_event_times": [600.0, 1200.0],
            },
        ),
    ]
    return CasoCampo(
        nome="white_tiger",
        campo="White Tiger",
        pais="Vietnã (offshore)",
        contexto_pt=(
            "Poço maduro offshore com gas lift e 8 side pocket mandrels; fibra "
            "slickline posicionada a 3606 m, abaixo do intervalo perfurado "
            "mais baixo. DTS Raman (refresh 10 min) + temperatura de baixa "
            "frequência do Rayleigh (refresh 2 s) + DAS."
        ),
        contexto_en=(
            "Mature offshore gas-lifted well with 8 side pocket mandrels; "
            "slickline fiber at 3606 m. Raman DTS (10 min refresh) + "
            "low-frequency Rayleigh temperature (2 s refresh) + DAS."
        ),
        referencia_spe="SPE-219546-MS (SPE Artificial Lift Conference, 2024)",
        well=well,
        acq=acq,
        fases=fases,
        geradores=geradores,
        notas_pt=(
            "SPM3 identificado como único ponto de entrada de gás de lift e "
            "fonte do vazamento tubo-ânulo; velocidades aparentes 0,2–0,23 m/s "
            "(líquido) e 0,78 m/s (gás); isolamento do SPM3 elevou a produção "
            "de óleo em 330 %."
        ),
    )


def _caso_neuquen() -> CasoCampo:
    """Caso Neuquén: pressão sustentada em anular, Argentina (SPE-212919-MS)."""
    well = WellGeometry(depth_top=900.0, depth_bottom=1600.0, n_channels=281)
    acq = AcquisitionConfig(
        trace_interval_s=30.0,  # enxuto (DTS real: refresh de 5 min)
        duration_s=5400.0,  # 1,5 h reduzidas (survey real: 7 h)
        gauge_length_m=5.0,  # DAS real: gauge 5 m (1,25 m espaçamento, 10 kHz)
        apply_gauge_filter=True,
        sampling_rate_hz=10000.0,
    )
    fases = [
        FaseSurvey("baseline", 1.0, "Baseline de 1 h antes de alterar as condições do poço."),
        FaseSurvey("sangria", 2.0, "Bleed do anular com máximo diferencial de pressão."),
        FaseSurvey("shut_in", 1.5, "Shut-in; recuperação térmica e rastreamento da frente."),
        FaseSurvey("producao", 1.5, "Produção; logs diferenciais de temperatura por fase."),
        FaseSurvey("pos_baseline", 1.0, "Pós-baseline de confirmação."),
    ]
    geradores = [
        GeradorConfig(
            "generate_leak_path",
            {
                "leak_depth": 1400.0,
                "leak_strength": 30.0,
                "bleed_start_s": 600.0,
                "bleed_duration_s": 1200.0,
            },
        ),
        GeradorConfig(
            "generate_warm_back",
            {
                "injection_depths": [1400.0],
                "injection_start_s": 600.0,
                "injection_duration_s": 1200.0,
                "warm_back_tau_s": 1500.0,
            },
        ),
        GeradorConfig(
            "generate_slope_velocity",
            {
                "flow_start_depth": 1450.0,
                "flow_velocity_ms": -0.05,
                "flow_duration_s": 1800.0,
                "start_time_s": 2400.0,
            },
        ),
    ]
    return CasoCampo(
        nome="neuquen",
        campo="Bacia Neuquén (SAP, gás úmido)",
        pais="Argentina",
        contexto_pt=(
            "Poço produtor de gás úmido com pressão sustentada em anular "
            "externo (SAP). Slickline habilitada para fibra com pacote de "
            "memória (GR/CCL/P/T); DTS 1 m, DAS 1,25 m com gauge de 5 m a "
            "10 kHz; programa de 7 h em 5 fases operacionais."
        ),
        contexto_en=(
            "Wet-gas producer with sustained annulus pressure (SAP). "
            "Fiber-enabled slickline with a memory gauge package; DTS 1 m, "
            "DAS 1.25 m with 5 m gauge at 10 kHz; 7 h program in 5 phases."
        ),
        referencia_spe="SPE-212919-MS (SPE/ICoTA Well Intervention Conference, 2023)",
        well=well,
        acq=acq,
        fases=fases,
        geradores=geradores,
        notas_pt=(
            "Formação Rayoso identificada como fonte de água, entrando pela "
            "sapata do revestimento de 9 5/8 pol.; movimento ascendente "
            "estimado em ~0,05 m/s a partir do DAS; vazão máxima estimada de "
            "~678 bbl/dia na seção anular aberta."
        ),
    )


def _caso_trident() -> CasoCampo:
    """Caso Trident: comunicação tubing-ânulo, Bacia de Campos (SPE-231683-MS)."""
    well = WellGeometry(depth_top=1500.0, depth_bottom=2200.0, n_channels=351)
    acq = AcquisitionConfig(
        trace_interval_s=10.0,  # enxuto
        duration_s=3600.0,  # 1 h reduzida (survey real: 18,5 h)
        gauge_length_m=10.0,
        apply_gauge_filter=True,
    )
    fases = [
        FaseSurvey("baseline", 2.0, "Baseline multi-regime do survey de 18,5 h (6 fases)."),
        FaseSurvey("sangria", 3.0, "Bleed controlado do anular para estimular o vazamento."),
        FaseSurvey("injecao_gas", 4.0, "Injeção de gás de lift; mandris SPM1 (gás) e SPM2 (líquido) intermitentes."),
        FaseSurvey("producao", 4.0, "Produção com comportamento intermitente dos mandris."),
        FaseSurvey("shut_in", 3.0, "Shut-in; confirmação da comunicação a 1914 m."),
        FaseSurvey("pos_baseline", 2.5, "Pós-baseline de fechamento do survey."),
    ]
    geradores = [
        # leak_depth=1914.0 é exatamente o default do gerador — confere com o
        # vazamento anular→tubing reportado no caso real (docs/.audit_work).
        GeradorConfig(
            "generate_leak_path",
            {
                "leak_depth": 1914.0,
                "leak_strength": 28.0,
                "bleed_start_s": 300.0,
                "bleed_duration_s": 900.0,
            },
        ),
        GeradorConfig(
            "generate_valve_chatter",
            {
                "valve_depth": 1700.0,
                "chatter_frequency_hz": 0.04,
                "multipointing_cycle_min": 20.0,
                "start_time_s": 600.0,
            },
        ),
        GeradorConfig(
            "generate_glv_bellow_rupture",
            {
                "valve_depth": 1600.0,
                "n_valves": 4,
                "rupture_valve_idx": 1,
                "rupture_duration_s": 900.0,
            },
        ),
    ]
    return CasoCampo(
        nome="trident",
        campo="Trident (Bacia de Campos)",
        pais="Brasil (offshore)",
        contexto_pt=(
            "Poço maduro com comunicação tubing-ânulo de profundidade "
            "desconhecida. Survey multi-regime de 18,5 h em 6 fases; o "
            "diagnóstico convencional por snapshots discretos não localizava "
            "os fluxos intermitentes de baixa vazão."
        ),
        contexto_en=(
            "Mature well with tubing-annulus communication at unknown depth. "
            "18.5 h multi-regime survey in 6 phases; conventional discrete "
            "snapshots could not locate the low-rate intermittent flows."
        ),
        referencia_spe="SPE-231683-MS (Aguiar et al., 2026; Trident Energy/Expro)",
        well=well,
        acq=acq,
        fases=fases,
        geradores=geradores,
        notas_pt=(
            "Vazamento anular→tubing dominante localizado a 1914 m; mandris "
            "SPM1 (gás) e SPM2 (líquido) com comportamento intermitente; "
            "diagnóstico de integridade em horas com interpretação onshore em "
            "tempo real."
        ),
    )


def _caso_montney() -> CasoCampo:
    """Caso Montney: LF-DAS de fraturamento, shale Canadá (Chen et al., 2024)."""
    well = WellGeometry(depth_top=2300.0, depth_bottom=2500.0, n_channels=201)
    acq = AcquisitionConfig(
        trace_interval_s=2.0,  # LF-DAS
        duration_s=1200.0,  # 20 min reduzidas (estágios reais: horas)
        gauge_length_m=10.0,
        apply_gauge_filter=False,  # o strain geomecânico não passa pelo gauge
    )
    fases = [
        FaseSurvey("pre_hit", 5.0, "Pré-hit: lóbulos convergentes (heart shape) e antena opcional."),
        FaseSurvey("hit_injecao", 5.0, "Hit da fratura e injeção: banda persistente, break line, blue wings."),
        FaseSurvey("pos_shutin", 10.0, "Pós-shut-in: reversão global do strain rate na banda ativa."),
    ]
    geradores = [
        GeradorConfig(
            "generate_frac_interference",
            {
                "perf_depth": 2400.0,
                "hit_time_s": 480.0,
                "shutin_time_s": 840.0,
                "include_heart": True,
                "include_antenna": True,
                "include_break_line": True,
                "include_shutin_reversal": True,
                "include_blue_wings": True,
                "include_band": True,
            },
        ),
        # Parâmetros do Formação Montney (Chen, Leung & van der Baan 2024):
        # E = 38,6 GPa, ν = 0,22, μ = 0,005 Pa·s; vértice de tenacidade.
        GeradorConfig(
            "generate_hydraulic_fracture_kgd",
            {
                "regime": "tenacidade",
                "e_pascal": 38.6e9,
                "poisson": 0.22,
                "viscosidade_pa_s": 0.005,
                "tempo_total_s": 1200.0,
            },
        ),
    ]
    return CasoCampo(
        nome="montney",
        campo="Montney (membro Coquinal Dolomite)",
        pais="Canadá (shale gas)",
        contexto_pt=(
            "Fibra permanente instalada no exterior do revestimento de "
            "produção em poço monitor de fraturamento hidráulico. LF-DAS de "
            "baixa frequência registra strain/strain rate da propagação e da "
            "interferência de fraturas (heart shapes, blue wings, antennas, "
            "break lines, bandas de convergência)."
        ),
        contexto_en=(
            "Permanent fiber installed outside the production casing in an "
            "offset monitoring well. Low-frequency DAS records strain/strain "
            "rate from fracture growth and interference (heart shapes, blue "
            "wings, antennas, break lines, convergence bands)."
        ),
        referencia_spe=("Chen, Leung & van der Baan (2024), Geomechanics for Energy and " "the Environment 39:100574"),
        well=well,
        acq=acq,
        fases=fases,
        geradores=geradores,
        notas_pt=(
            "Morfologia completa de fraturamento observada em campo (heart "
            "shapes, fracture hits, reativação de fraturas pré-existentes por "
            "antennas, stress shadowing); o modelo acoplado fluxo-geomecânica "
            "foi validado qualitativamente contra soluções analíticas "
            "KGD/Sneddon."
        ),
    )


def _constroi_casos() -> Dict[str, CasoCampo]:
    """Instancia os cinco casos canônicos / Instantiates the five canonical cases."""
    casos = (
        _caso_culzean(),
        _caso_white_tiger(),
        _caso_neuquen(),
        _caso_trident(),
        _caso_montney(),
    )
    return {c.nome: c for c in casos}


_CASOS: Dict[str, CasoCampo] = _constroi_casos()


def lista_casos() -> List[CasoCampo]:
    """Lista os casos de campo canônicos / Lists the canonical field cases.

    Returns
    -------
    list of CasoCampo
        Os cinco casos (Culzean, White Tiger, Neuquén, Trident, Montney),
        na ordem fixa de definição do módulo.
    """
    return list(_CASOS.values())


def obtem_caso(nome: str) -> CasoCampo:
    """Obtém um caso de campo pelo nome / Gets a field case by name.

    A comparação é normalizada (minúsculas, sem espaços nas bordas), de
    modo que ``"Culzean"`` e ``" culzean "`` resolvem para o mesmo caso.

    Parameters
    ----------
    nome : str
        Identificador do caso (ex.: ``"culzean"``).

    Returns
    -------
    CasoCampo
        O caso correspondente.

    Raises
    ------
    ValueError
        Se o nome não corresponder a nenhum caso. A mensagem (em
        português) lista os nomes válidos.
    """
    chave = str(nome).strip().lower()
    if chave in _CASOS:
        return _CASOS[chave]
    nomes_validos = ", ".join(sorted(_CASOS))
    raise ValueError(f"Caso de campo desconhecido: {nome!r}. " f"Casos disponíveis: {nomes_validos}.")


def gera_caso(caso: CasoCampo) -> List[Dict[str, Any]]:
    """Roda os geradores do caso e devolve as assinaturas sintéticas.

    Cria um `SignatureGenerator` novo com a semente fixa documentada
    (`SEMENTE_PADRAO`) a cada chamada, de modo que o resultado é
    **determinístico**: duas chamadas com o mesmo caso devolvem arrays
    idênticos (paridade bit a bit, incluindo o ruído).

    Parameters
    ----------
    caso : CasoCampo
        Caso obtido de `lista_casos()`/`obtem_caso()`.

    Returns
    -------
    list of dict
        Uma assinatura por `GeradorConfig` do caso, nos dicionários
        padrão do `SignatureGenerator` (chaves ``dts``, ``das``,
        ``signature_type`` e ``parameters`` — `generate_fip_pressurization`,
        não usado aqui, é a exceção documentada). Na Fase 13, esta função é
        o único ponto a trocar pela fonte de dados reais; os notebooks não
        mudam.
    """
    if not isinstance(caso, CasoCampo):
        raise TypeError(f"gera_caso espera um CasoCampo; recebido {type(caso).__name__}")
    gerador = SignatureGenerator(caso.well, caso.acq, seed=SEMENTE_PADRAO)
    assinaturas: List[Dict[str, Any]] = []
    for cfg in caso.geradores:
        metodo = getattr(gerador, cfg.metodo, None)
        if metodo is None or not callable(metodo):
            raise ValueError(f"Caso {caso.nome!r}: gerador desconhecido {cfg.metodo!r} " "no SignatureGenerator")
        assinaturas.append(metodo(**dict(cfg.kwargs)))
    return assinaturas
