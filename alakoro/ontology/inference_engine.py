"""
Alakoro FiberSense — Motor de Inferência (wrapper Python)
InferenceEngine wrapper

Autor/Author: Luiz Paulo Colombiano
Licença/License: MIT

Este módulo expõe o InferenceEngine implementado em C++20 (com corrotinas
internas e metaprogramação) de forma Pythonica, convertendo os resultados
cru do C++ em instâncias da ontologia Alakoro (Event).

CL-09: integração opcional do campo de strain geomecânico (`strain`,
`gauge_length_m`, `shutin_time_s`) ao final da API, mapeando a regra
`frac_morphology` para `FractureMorphologyEvent` sem alterar o comportamento
das chamadas antigas sem `strain`.

Fase 9/CL-12: kwargs opcionais `pressao_mpa`/`vazao_m3_min` alimentam a
FIPRule (evento `fip` → `FractureInitiationPressureEvent`) e a regra
`water_breakthrough` → `WaterBreakthroughEvent` passa a integrar os campos
aditivos `delta_t_over_xf`/`cluster_width_m` do InferenceResult.

Fase 8: kwarg opcional `geomec` (dict de parâmetros SI do propagador KGD)
alimenta a GeomecModelRule (evento `hydraulic_fracture_growth` →
`HydraulicFractureGrowthEvent`), com conversões de unidade Pa → MPa e
m → mm em `_result_to_event`.
"""

from datetime import datetime, timezone
import math
from typing import Optional
import warnings

import numpy as np

from alakoro_core import (
    InferenceMetadata as CppInferenceMetadata,
    CanonicalInferenceEngine,
)

try:  # Binding CL-03 pode estar ausente em builds antigos / may be missing in old builds.
    from alakoro_core import decouple_strain_temperature_d as _cpp_decouple
except ImportError:  # pragma: no cover - fallback NumPy puro / pure NumPy fallback
    _cpp_decouple = None

from .events import (
    Event,
    JouleThomsonEvent,
    LeakEvent,
    FlowEvent,
    WarmBackEvent,
    SlopeVelocityEvent,
    GasLiftValveEvent,
    GLVBellowRuptureEvent,
    ValveChatterEvent,
    FracScreenoutEvent,
    FracProppantDistributionEvent,
    FracHeightGrowthEvent,
    PerforationEffectivenessEvent,
    CementBondEvaluationEvent,
    ReCementingAssessmentEvent,
    CrossflowZonalEvent,
    CementChannelingEvent,
    FractureMorphologyEvent,
    FractureInitiationPressureEvent,
    WaterBreakthroughEvent,
    HydraulicFractureGrowthEvent,
)

# Mapeamento de códigos de evento do C++ para classes da ontologia.
# Cobre os 15 eventos canônicos + "flow_discrimination" (16ª regra, CL-04),
# cujos campos cinemáticos (apparent_velocity_ms, flow_direction,
# discrimination) têm casa natural na FlowEvent estendida, +
# "frac_morphology" (17ª regra, CL-09) → FractureMorphologyEvent, +
# "fip" e "water_breakthrough" (18ª/19ª regras, CL-12/Fase 9) →
# FractureInitiationPressureEvent e WaterBreakthroughEvent, +
# "hydraulic_fracture_growth" (20ª regra, Fase 8/GeomecModelRule) →
# HydraulicFractureGrowthEvent.
_EVENT_CLASS_MAP = {
    "joule_thomson": JouleThomsonEvent,
    "slope_velocity": SlopeVelocityEvent,
    "warm_back": WarmBackEvent,
    "valve_chatter": ValveChatterEvent,
    "slugging_cycle": Event,
    "leak_path": LeakEvent,
    "glv_bellow_rupture": GLVBellowRuptureEvent,
    "perforation_effectiveness": PerforationEffectivenessEvent,
    "frac_screenout": FracScreenoutEvent,
    "frac_proppant_distribution": FracProppantDistributionEvent,
    "frac_height_growth": FracHeightGrowthEvent,
    "cement_bond_evaluation": CementBondEvaluationEvent,
    "re_cementing_assessment": ReCementingAssessmentEvent,
    "crossflow_zonal": CrossflowZonalEvent,
    "cement_channeling": CementChannelingEvent,
    "flow_discrimination": FlowEvent,
    "frac_morphology": FractureMorphologyEvent,
    "fip": FractureInitiationPressureEvent,
    "water_breakthrough": WaterBreakthroughEvent,
    "hydraulic_fracture_growth": HydraulicFractureGrowthEvent,
}


def _map_severity(severity: str) -> str:
    """Normaliza severidade para os valores canônicos da ontologia.

    Inclui "Critical" (JSON Schema v1.1.0, payload.diagnosis.severity),
    emitido pelo C++ quando a confiança do glv_bellow_rupture excede 0.95.
    """
    return severity if severity in {"Low", "Medium", "High", "Critical"} else "Low"


def _resolve_sampling_rate_hz(signature: dict) -> float:
    """Deriva a taxa de amostragem temporal (Hz) de um dict de assinatura.

    Estratégia (primeira fonte válida vence):
      1. ``signature['parameters']['sampling_rate_hz']`` (ou alias ``fs_hz``);
      2. ``signature['parameters']['trace_interval_s']`` (ou ``dt_s``) → 1/dt;
      3. ``signature['metadata']['sampling_rate_hz']`` ou ``['dt_s']`` → 1/dt (CL-09);
      4. objeto ou dict em ``signature['acq']``/``signature['acquisition_config']``;
      5. fallback histórico de 1000.0 Hz.

    Returns
    -------
    float
        Taxa em Hz (> 0). Valores não positivos são retornados como estão e
        rejeitados posteriormente por ``InferenceEngine.infer``.
    """
    params = signature.get("parameters") or {}
    for key in ("sampling_rate_hz", "fs_hz", "sample_rate_hz"):
        value = params.get(key)
        if value is not None:
            return float(value)
    for key in ("trace_interval_s", "dt_s"):
        dt = params.get(key)
        if dt is not None:
            return 1.0 / float(dt)

    sig_meta = signature.get("metadata") or {}
    if isinstance(sig_meta, dict):
        fs_meta = sig_meta.get("sampling_rate_hz")
        if fs_meta is not None:
            return float(fs_meta)
        dt_meta = sig_meta.get("dt_s")
        if dt_meta is not None:
            return 1.0 / float(dt_meta)

    acq = signature.get("acq") or signature.get("acquisition_config")
    if acq is not None:
        if isinstance(acq, dict):
            for key in ("sampling_rate_hz", "fs_hz", "sample_rate_hz"):
                value = acq.get(key)
                if value is not None:
                    return float(value)
            dt = acq.get("trace_interval_s") or acq.get("dt_s")
            if dt is not None:
                return 1.0 / float(dt)
        else:
            value = getattr(acq, "sampling_rate_hz", None)
            if value is not None:
                return float(value)
            dt = getattr(acq, "trace_interval_s", None)
            if dt is not None:
                return 1.0 / float(dt)

    return 1000.0


def _finite_or_none(value) -> Optional[float]:
    """Converte um float C++ (possivelmente NaN) em float ou None.

    O contrato do InferenceResult usa NaN para velocidade indeterminada;
    a ontologia usa None (ausência de tripla). / The InferenceResult
    contract uses NaN for an undetermined velocity; the ontology uses
    None (no triple emitted).
    """
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _result_to_event(result, timestamp: Optional[datetime] = None) -> Event:
    """Converte um InferenceResult do C++ em uma instância de Event."""
    event_cls = _EVENT_CLASS_MAP.get(result.event_type, Event)
    kwargs = {
        "event_type": result.event_type,
        "name": result.event_label_pt or result.event_label_en,
        "timestamp": timestamp or datetime.now(timezone.utc),
        "depth_md": result.depth_md,
        "confidence": result.confidence,
        "severity": _map_severity(result.severity),
        "recommendation": result.recommendation,
    }

    if event_cls is JouleThomsonEvent:
        kwargs["interface_depth"] = result.depth_md
    elif event_cls is LeakEvent:
        kwargs["leak_depth"] = result.depth_md
    elif issubclass(event_cls, FlowEvent):
        # CL-04: campos cinemáticos do InferenceResult. NaN → None via
        # _finite_or_none. SlopeVelocityEvent herda de FlowEvent, então
        # "slope_velocity" e "flow_discrimination" passam por aqui.
        # CL-04 kinematic fields from the InferenceResult. NaN → None via
        # _finite_or_none. SlopeVelocityEvent subclasses FlowEvent, so both
        # "slope_velocity" and "flow_discrimination" flow through here.
        kwargs["apparent_velocity_ms"] = _finite_or_none(result.apparent_velocity_ms)
        kwargs["flow_direction"] = result.flow_direction or None
        kwargs["discrimination"] = result.discrimination or None
        # Sem estimativa física de vazão disponível no resultado C++: o campo
        # opcional flow_rate_ms fica None. A confiança da regra já é propagada
        # via kwargs["confidence"]. Uma estimativa metrológica real (ex.:
        # velocidade da SlopeVelocityRule convertida em vazão com PVT do poço)
        # deve preencher flow_rate_ms no futuro — nunca usar confidence como
        # proxy, pois são grandezas distintas (0..1 vs m/s).
        kwargs["flow_rate_ms"] = None
    elif event_cls is WarmBackEvent:
        kwargs["injection_depths"] = [result.depth_md]
    elif event_cls is FractureMorphologyEvent:
        # CL-09: campos morfológicos existem apenas em FractureMorphologyEvent.
        # Sentinela NaN do C++ → None (ausência de tripla RDF) via _finite_or_none.
        kwargs["morphology"] = getattr(result, "morphology", None) or None
        kwargs["morphology_time_s"] = _finite_or_none(getattr(result, "morphology_time_s", None))
        kwargs["convergence_width_m"] = _finite_or_none(getattr(result, "convergence_width_m", None))
        kwargs["affected_height_m"] = _finite_or_none(getattr(result, "affected_height_m", None))
    elif event_cls is FractureInitiationPressureEvent:
        # Fase 9/CL-12 (F-03): FIPRule. Evento de poço inteiro — o C++ reporta
        # depth_md = NaN; NaN → None (sem tripla de profundidade). O C++ não
        # expõe r2_ajuste no InferenceResult: fica None ao vir do motor (o
        # DetectorFIP o preenche quando usado diretamente).
        kwargs["depth_md"] = _finite_or_none(result.depth_md)
        kwargs["fip_pressure_mpa"] = _finite_or_none(getattr(result, "fip_pressure_mpa", None))
        kwargs["fip_flow_m3_min"] = _finite_or_none(getattr(result, "fip_flow_m3_min", None))
        kwargs["r2_ajuste"] = _finite_or_none(getattr(result, "r2_ajuste", None))
    elif event_cls is WaterBreakthroughEvent:
        # Fase 9/CL-12 (F-04): WaterBreakthroughRule. Sentinela NaN → None.
        kwargs["delta_t_over_xf"] = _finite_or_none(getattr(result, "delta_t_over_xf", None))
        largura = _finite_or_none(getattr(result, "cluster_width_m", None))
        kwargs["cluster_width_m"] = largura
        # cluster_depth_range_m NÃO existe no InferenceResult: derivamos
        # depth_md ∓ cluster_width_m/2 quando ambos são finitos; senão None.
        profundidade = _finite_or_none(getattr(result, "depth_md", None))
        if profundidade is not None and largura is not None:
            kwargs["cluster_depth_range_m"] = (
                profundidade - largura / 2.0, profundidade + largura / 2.0)
        else:
            kwargs["cluster_depth_range_m"] = None
    elif event_cls is HydraulicFractureGrowthEvent:
        # Fase 8/GeomecModelRule. Evento de poço inteiro — depth_md = NaN no
        # C++ → None. Conversões de unidade: Pa → MPa (1e-6) e m → mm (1e3).
        kwargs["depth_md"] = _finite_or_none(result.depth_md)
        kwargs["frac_half_length_m"] = _finite_or_none(getattr(result, "frac_half_length_m", None))
        pressao_pa = _finite_or_none(getattr(result, "frac_net_pressure_pa", None))
        kwargs["frac_net_pressure_mpa"] = None if pressao_pa is None else pressao_pa * 1e-6
        largura_m = _finite_or_none(getattr(result, "frac_max_width_m", None))
        kwargs["frac_max_width_mm"] = None if largura_m is None else largura_m * 1e3
        # Sentinela "none" do C++ → None (ausência de tripla RDF).
        regime_geo = getattr(result, "frac_regime", "none")
        kwargs["regime"] = regime_geo if regime_geo not in (None, "", "none") else None

    return event_cls(**kwargs)


class InferenceEngine:
    """
    Wrapper Python do motor de inferência canônica em C++20.

    Atributos de instância / Instance attributes:
        quality_flags : dict
            IE:J-03 — populado a cada chamada de ``infer()`` com as chaves
            ``canais_invalidos`` (nº de canais DTS/DAS — e de strain, quando
            fornecido na CL-09 — com ao menos um valor NaN/Inf na entrada) e
            ``canais_mortos`` (nº de canais sem amostras válidas ou com
            variância nula). A entrada é sanitizada (Inf → NaN) antes de ir
            ao C++. Mantém exatamente essas duas chaves por retrocompatibilidade.
        strain_quality_flags : dict
            CL-09 — contadores ``canais_invalidos`` e ``canais_mortos``
            específicos do array ``strain`` da última chamada (zeros quando
            ``strain`` não é fornecido).

    Exemplo:
        >>> from alakoro.simulation import SignatureGenerator, WellGeometry, AcquisitionConfig
        >>> from alakoro.ontology.inference_engine import InferenceEngine
        >>> gen = SignatureGenerator(WellGeometry(), AcquisitionConfig())
        >>> sig = gen.generate_joule_thomson()
        >>> engine = InferenceEngine()
        >>> events = engine.infer(sig["dts"], sig["das"], sampling_rate_hz=1000.0, depth_step_m=1.0)
    """

    # Limiares das regras Fase 9/CL-12, espelhados das constantes do núcleo C++
    # (FIPRule::confianca_minima = 0.3, WaterBreakthroughRule::limiar_padrao_dc_m
    # = 0.1 °C/m). Expostos como atributos de classe para calibração via
    # aplica_calibracao (thresholds.* de scripts Lua, CL-12) e para pós-processo
    # Python; o motor C++ embute os defaults, então calibrar aqui afeta o
    # pós-processo (ex.: DetectorFIP.confianca_minima) sem reescrever o C++.
    # calibrável (inclusive via Lua, CL-12).
    limiar_delta_t_xf = 0.1       # °C/m — WaterBreakthroughRule
    fip_confianca_minima = 0.3    # adimensional — FIPRule

    def __init__(self):
        self._engine = CanonicalInferenceEngine()
        self.quality_flags: dict = {}
        self.strain_quality_flags: dict = {"canais_invalidos": 0, "canais_mortos": 0}

    def infer(
        self,
        dts: np.ndarray,
        das: Optional[np.ndarray] = None,
        *,
        sampling_rate_hz: float = 1000.0,
        depth_step_m: float = 1.0,
        surface_temp_c: float = 20.0,
        geo_gradient_cpm: float = 0.03,
        timestamp: Optional[datetime] = None,
        low_freq_band_hz: float = 0.05,
        high_freq_band_hz: float = 1.0,
        discrim_low_freq_hz: float = 15.0,
        discrim_high_freq_hz: float = 100.0,
        apply_band_filter: bool = True,
        strain: Optional[np.ndarray] = None,
        gauge_length_m: float = 5.0,
        shutin_time_s: Optional[float] = None,
        pressao_mpa: Optional[np.ndarray] = None,
        vazao_m3_min: Optional[np.ndarray] = None,
        geomec: Optional[dict] = None,
    ) -> list[Event]:
        """
        Executa todas as regras canônicas sobre dados DTS (e opcionalmente DAS e strain).

        Parameters
        ----------
        dts : np.ndarray
            Array 2D com shape (n_times, n_channels).
        das : np.ndarray, optional
            Array 2D com shape (n_times, n_channels). Pode ser None.
        sampling_rate_hz : float
            Taxa de amostragem no tempo (> 0, finita). Para strain, define
            `dt_s = 1 / sampling_rate_hz`.
        depth_step_m : float
            Espaçamento entre canais/profundidades (> 0, finito).
        surface_temp_c : float
            Temperatura superficial para baseline geotérmico.
        geo_gradient_cpm : float
            Gradiente geotérmico em °C/m.
        timestamp : datetime, optional
            Timestamp dos eventos detectados.
        low_freq_band_hz : float
            Banda LF-DAS inferior (Hz) do condicionamento CL-08 aplicado ao
            traço DAS antes das regras quando ``apply_band_filter`` é True.
        high_freq_band_hz : float
            Banda LF-DAS superior (Hz).
        discrim_low_freq_hz : float
            Banda de energia hidráulica inferior (Hz) da discriminação
            ternária de fluxo (CL-04).
        discrim_high_freq_hz : float
            Banda de energia hidráulica superior (Hz).
        apply_band_filter : bool
            Se True, aplica bandpass Butterworth na banda LF-DAS no traço
            DAS antes das regras (CL-08).
        strain : np.ndarray, optional
            CL-09 — campo 2D de strain geomecânico `(n_times, n_channels)` em
            unidades consistentes (ex.: µε), com o mesmo shape de `dts`.
            Quando `None` (padrão), a regra morfológica não emite eventos e o
            comportamento é idêntico ao anterior à CL-09.
        gauge_length_m : float, optional
            CL-09 — comprimento gauge do interrogador em metros (padrão `5.0`,
            finito e `> 0`).
        shutin_time_s : float, optional
            CL-09 — instante de shut-in em segundos (`None` ou finito `>= 0`).
            `None` é repassado ao C++ como `NaN` (shut-in não informado).
        pressao_mpa : sequence of float, optional
            Fase 9/CL-12 — série 1D de pressão downhole [MPa] para a regra
            FIP (F-03). Exige `vazao_m3_min` de mesmo tamanho; todos os
            valores devem ser finitos. Quando `None` (padrão), a regra FIP é
            silenciosa, como antes da Fase 9.
        vazao_m3_min : sequence of float, optional
            Fase 9/CL-12 — série 1D de vazão de injeção [m³/min] (eixo x da
            curva P × Q). Mesmas validações de `pressao_mpa`.
        geomec : dict, optional
            Fase 8 — parâmetros do modelo geomecânico KGD (GeomecModelRule).
            Dict com as chaves numéricas obrigatórias `e_pascal`, `poisson`,
            `k1c_pam_sqrt`, `viscosidade_pa_s`, `vazao_m3_s`, `altura_m`,
            `tempo_total_s`, `n_passos` (>= 50) e `n_x` (>= 64); opcionais
            `regime` ("tenacidade" | "viscosidade"), `leakoff`
            ("nenhum" | "carter") e `leakoff_m_s_sqrt`. Quando `None`
            (padrão), a regra geomecânica é silenciosa, como antes da Fase 8.

        Returns
        -------
        list[Event]
            Eventos da ontologia inferidos pelas regras C++ (incluindo
            `FractureMorphologyEvent` quando `strain` é fornecido e há padrões
            detectados, `FractureInitiationPressureEvent` quando as séries
            P × Q são fornecidas e o ajuste supera a confiança mínima, e
            `HydraulicFractureGrowthEvent` quando `geomec` é fornecido). Flags
            de qualidade ficam em ``self.quality_flags``
            e ``self.strain_quality_flags``.

        Raises
        ------
        ValueError
            Se shapes, taxa de amostragem, espaçamento, gauge, shut-in, as
            séries P × Q ou o dict `geomec` forem inválidos.
        RuntimeError
            Se as séries P × Q ou o dict `geomec` forem fornecidos mas o
            backend C++ for antigo (sem esses kwargs); a mensagem orienta
            o rebuild (`pip install -e . --no-deps`).
        """
        dts = np.asarray(dts, dtype=np.float64)
        if dts.ndim != 2:
            raise ValueError("dts must be a 2D array (time, channel)")

        if not math.isfinite(float(sampling_rate_hz)) or sampling_rate_hz <= 0:
            raise ValueError(
                f"sampling_rate_hz must be > 0, got {sampling_rate_hz}. "
                "The SlopeVelocityRule divides by the sampling rate; a null or "
                "negative rate would silently corrupt velocity estimates."
            )
        if isinstance(depth_step_m, (bool, np.bool_)) or not math.isfinite(float(depth_step_m)) or depth_step_m <= 0:
            raise ValueError(f"depth_step_m deve ser finito e > 0, recebido {depth_step_m!r}")
        if isinstance(gauge_length_m, (bool, np.bool_)) or not math.isfinite(float(gauge_length_m)) or gauge_length_m <= 0:
            raise ValueError(f"gauge_length_m deve ser finito e > 0, recebido {gauge_length_m!r}")
        if shutin_time_s is not None:
            if isinstance(shutin_time_s, (bool, np.bool_)):
                raise ValueError(f"shutin_time_s deve ser None ou finito >= 0, recebido {shutin_time_s!r}")
            shutin_f = float(shutin_time_s)
            if not math.isfinite(shutin_f) or shutin_f < 0.0:
                raise ValueError(f"shutin_time_s deve ser None ou finito >= 0, recebido {shutin_time_s!r}")
        else:
            shutin_f = None

        if low_freq_band_hz < 0 or high_freq_band_hz <= low_freq_band_hz:
            raise ValueError(
                f"Invalid LF band: expected 0 <= low < high, got "
                f"[{low_freq_band_hz}, {high_freq_band_hz}] Hz"
            )
        if discrim_low_freq_hz < 0 or discrim_high_freq_hz <= discrim_low_freq_hz:
            raise ValueError(
                f"Invalid discrimination band: expected 0 <= low < high, got "
                f"[{discrim_low_freq_hz}, {discrim_high_freq_hz}] Hz"
            )

        if das is not None:
            das = np.asarray(das, dtype=np.float64)
            if das.shape != dts.shape:
                raise ValueError("das must have the same shape as dts")

        if strain is not None:
            strain = np.asarray(strain, dtype=np.float64)
            if strain.size == 0:
                strain = None
            else:
                if strain.ndim != 2:
                    raise ValueError("strain must be a 2D array (time, channel)")
                if strain.shape != dts.shape:
                    raise ValueError(
                        f"strain must have the same shape as dts {dts.shape}; got {strain.shape}"
                    )

        # IE:J-03 — validação de entrada DTS/DAS: assinatura de retorno de
        # `_sanitize_and_flag` e chaves de `self.quality_flags` preservadas.
        dts, das, self.quality_flags = self._sanitize_and_flag(dts, das)

        # Fase 9/CL-12 — séries P × Q da regra FIP (validação CL-01: 1D,
        # mesmo tamanho, finitas; ambas ou nenhuma).
        pressao_lista, vazao_lista = self._validar_series_p_q(pressao_mpa, vazao_m3_min)

        # Fase 8 — dict de parâmetros geomecânicos do modelo KGD.
        geomec_dict = self._validar_geomec(geomec)

        # CL-09 — sanitização e contagem de qualidade específicas de strain.
        self.strain_quality_flags = {"canais_invalidos": 0, "canais_mortos": 0}
        if strain is not None:
            strain, n_inv_s, n_dead_s = self._sanitize_strain_and_count(strain)
            self.strain_quality_flags = {
                "canais_invalidos": n_inv_s,
                "canais_mortos": n_dead_s,
            }
            self.quality_flags["canais_invalidos"] += n_inv_s
            self.quality_flags["canais_mortos"] += n_dead_s

        meta = CppInferenceMetadata()
        meta.sampling_rate_hz = float(sampling_rate_hz)
        meta.depth_step_m = float(depth_step_m)
        meta.surface_temp_c = float(surface_temp_c)
        meta.geo_gradient_cpm = float(geo_gradient_cpm)
        meta.low_freq_band_hz = float(low_freq_band_hz)
        meta.high_freq_band_hz = float(high_freq_band_hz)
        meta.discrim_low_freq_hz = float(discrim_low_freq_hz)
        meta.discrim_high_freq_hz = float(discrim_high_freq_hz)
        meta.apply_band_filter = bool(apply_band_filter)
        # CL-09 — parâmetros morfológicos aditivos (shutin None → NaN no C++).
        meta.gauge_length_m = float(gauge_length_m)
        meta.shutin_time_s = float("nan") if shutin_f is None else float(shutin_f)

        # Sem `strain`, mantém a chamada posicional de 3 argumentos para não
        # quebrar subclasses/espias que sobrescrevem `infer(dts, das, meta)`.
        # Fase 9/CL-12: com séries P × Q, repassa os novos kwargs; Fase 8: com
        # geomec, repassa o dict. Um backend C++ antigo (sem esses kwargs)
        # rejeita com TypeError → orientamos o rebuild em vez de expor o erro
        # crú do binding.
        kwargs_chamada = {}
        if strain is not None:
            kwargs_chamada["strain"] = strain
        if pressao_lista is not None:
            kwargs_chamada["pressao_mpa"] = pressao_lista
            kwargs_chamada["vazao_m3_min"] = vazao_lista
        if geomec_dict is not None:
            kwargs_chamada["geomec"] = geomec_dict
        try:
            if kwargs_chamada:
                results = self._engine.infer(dts, das, meta, **kwargs_chamada)
            else:
                results = self._engine.infer(dts, das, meta)
        except TypeError as exc:
            if pressao_lista is None and geomec_dict is None:
                raise
            raise RuntimeError(
                "o backend C++ (alakoro_core) não aceita pressao_mpa/vazao_m3_min/geomec "
                "— o binding é de uma versão anterior à Fase 9 (CL-12)/Fase 8. Rebuilde "
                "o núcleo com: pip install -e . --no-deps"
            ) from exc
        return [_result_to_event(r, timestamp=timestamp) for r in results]

    @staticmethod
    def _validar_series_p_q(pressao_mpa, vazao_m3_min):
        """Valida as séries P × Q da regra FIP (Fase 9/CL-12) → list[float].

        Ambas devem ser fornecidas juntas (ou nenhuma): sequências 1D de mesmo
        tamanho, com todos os valores finitos (CL-01). Retorna ``(None, None)``
        quando ausentes; caso contrário ``(list[float], list[float])``.
        """
        if pressao_mpa is None and vazao_m3_min is None:
            return None, None
        if pressao_mpa is None or vazao_m3_min is None:
            raise ValueError(
                "pressao_mpa e vazao_m3_min devem ser fornecidos juntos "
                "(séries P × Q da regra FIP, Fase 9/CL-12)"
            )
        pressao = np.asarray(pressao_mpa, dtype=np.float64)
        vazao = np.asarray(vazao_m3_min, dtype=np.float64)
        if pressao.ndim != 1 or vazao.ndim != 1:
            raise ValueError(
                f"pressao_mpa e vazao_m3_min devem ser sequências 1D; "
                f"recebidos ndim={pressao.ndim} e {vazao.ndim}"
            )
        if pressao.shape != vazao.shape:
            raise ValueError(
                f"pressao_mpa e vazao_m3_min devem ter o mesmo tamanho; "
                f"recebidos {pressao.size} e {vazao.size}"
            )
        if not np.all(np.isfinite(pressao)) or not np.all(np.isfinite(vazao)):
            raise ValueError(
                "pressao_mpa e vazao_m3_min devem conter apenas valores "
                "finitos (sem NaN/Inf, validação CL-01)"
            )
        return pressao.tolist(), vazao.tolist()

    # Chaves numéricas obrigatórias do dict `geomec` (Fase 8, unidades SI).
    _CHAVES_GEOMEC_NUMERICAS = (
        "e_pascal", "poisson", "k1c_pam_sqrt", "viscosidade_pa_s",
        "vazao_m3_s", "altura_m", "tempo_total_s",
    )
    _REGIMES_GEOMEC = {"tenacidade", "toughness", "k",
                       "viscosidade", "viscosity", "m"}
    _LEAKOFFS_GEOMEC = {"nenhum", "none", "off", "carter"}

    @classmethod
    def _validar_geomec(cls, geomec) -> Optional[dict]:
        """Valida o dict `geomec` da Fase 8 (parâmetros do modelo KGD).

        Obrigatórias as chaves numéricas finitas `e_pascal`, `poisson`,
        `k1c_pam_sqrt`, `viscosidade_pa_s`, `vazao_m3_s`, `altura_m`,
        `tempo_total_s` e os inteiros `n_passos` (>= 50) e `n_x` (>= 64);
        opcionais `regime` ("tenacidade" | "viscosidade"), `leakoff`
        ("nenhum" | "carter") e `leakoff_m_s_sqrt` (>= 0). Retorna ``None``
        quando `geomec` é None; caso contrário devolve uma cópia do dict
        (o backend C++ revalida com as guards do núcleo).
        """
        if geomec is None:
            return None
        if not isinstance(geomec, dict):
            raise ValueError(
                f"geomec deve ser um dict com os parâmetros do modelo KGD "
                f"(e_pascal, poisson, k1c_pam_sqrt, viscosidade_pa_s, "
                f"vazao_m3_s, altura_m, tempo_total_s, n_passos, n_x); "
                f"recebido {type(geomec).__name__}"
            )
        faltantes = [k for k in cls._CHAVES_GEOMEC_NUMERICAS
                     if k not in geomec]
        for k in ("n_passos", "n_x"):
            if k not in geomec:
                faltantes.append(k)
        if faltantes:
            raise ValueError(
                "geomec: chave(s) obrigatória(s) ausente(s): "
                + ", ".join(sorted(faltantes))
            )
        for chave in cls._CHAVES_GEOMEC_NUMERICAS:
            valor = geomec[chave]
            if isinstance(valor, (bool, np.bool_)) or not isinstance(
                    valor, (int, float, np.integer, np.floating)):
                raise ValueError(
                    f"geomec: '{chave}' deve ser um número real, "
                    f"recebido {type(valor).__name__}"
                )
            if not math.isfinite(float(valor)):
                raise ValueError(
                    f"geomec: '{chave}' deve ser finito (sem NaN/Inf)"
                )
        for chave in ("n_passos", "n_x"):
            valor = geomec[chave]
            if isinstance(valor, (bool, np.bool_)) or not isinstance(
                    valor, (int, np.integer)):
                raise ValueError(
                    f"geomec: '{chave}' deve ser um inteiro, "
                    f"recebido {type(valor).__name__}"
                )
        if geomec["n_passos"] < 50:
            raise ValueError("geomec: 'n_passos' deve ser >= 50")
        if geomec["n_x"] < 64:
            raise ValueError("geomec: 'n_x' deve ser >= 64")
        if "leakoff_m_s_sqrt" in geomec:
            valor = geomec["leakoff_m_s_sqrt"]
            if isinstance(valor, (bool, np.bool_)) or not isinstance(
                    valor, (int, float, np.integer, np.floating)):
                raise ValueError(
                    "geomec: 'leakoff_m_s_sqrt' deve ser um número real, "
                    f"recebido {type(valor).__name__}"
                )
            if not math.isfinite(float(valor)) or float(valor) < 0.0:
                raise ValueError(
                    "geomec: 'leakoff_m_s_sqrt' deve ser finito e >= 0"
                )
        if "regime" in geomec:
            regime = geomec["regime"]
            if not isinstance(regime, str) or regime.lower() not in cls._REGIMES_GEOMEC:
                raise ValueError(
                    "geomec: 'regime' desconhecido "
                    f"{regime!r} (use 'tenacidade' ou 'viscosidade')"
                )
        if "leakoff" in geomec:
            leakoff = geomec["leakoff"]
            if not isinstance(leakoff, str) or leakoff.lower() not in cls._LEAKOFFS_GEOMEC:
                raise ValueError(
                    "geomec: 'leakoff' desconhecido "
                    f"{leakoff!r} (use 'nenhum' ou 'carter')"
                )
        return dict(geomec)

    @staticmethod
    def _sanitize_and_flag(dts: np.ndarray, das: Optional[np.ndarray]
                           ) -> tuple[np.ndarray, Optional[np.ndarray], dict]:
        """Sanitiza Inf → NaN e computa quality_flags (IE:J-03).

        ``canais_invalidos``: canais (de dts e das) com ao menos uma
        amostra não-finita na entrada. ``canais_mortos``: canais sem
        nenhuma amostra válida ou com variância nula entre as amostras
        válidas (fibra morta/constante). / Counts channels with non-finite
        samples and dead channels (all-NaN or zero variance).
        """
        dts = np.where(np.isinf(dts), np.nan, dts)
        arrays = [dts]
        if das is not None:
            das = np.where(np.isinf(das), np.nan, das)
            arrays.append(das)

        invalid = 0
        dead = 0
        for arr in arrays:
            finite = np.isfinite(arr)
            invalid += int(np.count_nonzero(~finite.all(axis=0)))
            n_valid = finite.sum(axis=0)
            var = np.zeros(arr.shape[1], dtype=np.float64)
            enough = n_valid >= 2
            if np.any(enough):
                with warnings.catch_warnings():
                    # Colunas quase-NaN (1 amostra válida) → variância 0;
                    # nanvar emitaria RuntimeWarning de graus de liberdade.
                    # Near-NaN columns (1 valid sample) → variance 0; nanvar
                    # would emit a degrees-of-freedom RuntimeWarning.
                    warnings.simplefilter("ignore", RuntimeWarning)
                    var[enough] = np.nanvar(arr[:, enough], axis=0)
            dead_mask = (n_valid == 0) | (var == 0)
            dead += int(np.count_nonzero(dead_mask))

        quality_flags = {
            "canais_invalidos": invalid,
            "canais_mortos": dead,
        }
        return dts, das, quality_flags

    @staticmethod
    def _sanitize_strain_and_count(strain: np.ndarray) -> tuple[np.ndarray, int, int]:
        """Sanitiza Inf → NaN em `strain` e conta canais inválidos e mortos (CL-09).

        Mantido separado de `_sanitize_and_flag` para preservar a assinatura
        de retorno de 3 elementos usada pelos testes e chamadas antigas.

        Returns
        -------
        tuple (np.ndarray, int, int)
            Campo sanitizado, nº de canais com amostra não finita e nº de
            canais mortos (sem amostra finita ou variância nula).
        """
        strain = np.where(np.isinf(strain), np.nan, strain)
        finite = np.isfinite(strain)
        invalid = int(np.count_nonzero(~finite.all(axis=0)))
        n_valid = finite.sum(axis=0)
        var = np.zeros(strain.shape[1], dtype=np.float64)
        enough = n_valid >= 2
        if np.any(enough):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                var[enough] = np.nanvar(strain[:, enough], axis=0)
        dead_mask = (n_valid == 0) | (var == 0)
        dead = int(np.count_nonzero(dead_mask))
        return strain, invalid, dead

    def decouple_strain_temperature(self, strain: np.ndarray, temp: np.ndarray,
                                    win_t: int = 24, win_z: int = 12,
                                    constrain_cs: bool = True) -> dict:
        """Desacoplamento tensão-temperatura (CL-03) sobre campos 2D.

        Usa o binding C++ ``alakoro_core.decouple_strain_temperature_d``
        quando disponível; caso contrário recai num fallback NumPy puro
        (janelas sem sobreposição, Theil-Sen via ``scipy.stats.theilslopes``
        por janela ou mínimos quadrados quando scipy não estiver instalado —
        ver ``_decouple_fallback``). / Uses the C++ binding when available,
        otherwise falls back to a pure NumPy implementation (non-overlapping
        windows; per-window Theil-Sen via scipy, or least squares without
        scipy — see ``_decouple_fallback``).

        Parameters
        ----------
        strain : np.ndarray
            Campo de strain 2D (t × z), float64. / 2D strain field (t × z).
        temp : np.ndarray
            Campo de temperatura 2D (t × z), mesmo shape de ``strain``.
            2D temperature field, same shape as ``strain``.
        win_t : int
            Janela temporal (>= 8). / Temporal window (>= 8).
        win_z : int
            Janela espacial (>= 8). / Spatial window (>= 8).
        constrain_cs : bool
            Se True, impõe a restrição física C <= 0 (coeficiente espúrio
            positivo desviado para zero). / Enforce the physical C <= 0
            constraint.

        Returns
        -------
        dict
            Chaves ``decoupled`` (2D), ``coefficient_map`` (2D t × z — o
            binding C++ devolve o mapa achatado; o wrapper faz reshape),
            ``global_coefficient`` (float) e ``constrained`` (bool).
            Keys ``decoupled`` (2D), ``coefficient_map`` (2D t × z — the C++
            binding returns the flattened map; the wrapper reshapes it),
            ``global_coefficient`` (float) and ``constrained`` (bool).
        """
        strain = np.asarray(strain, dtype=np.float64)
        temp = np.asarray(temp, dtype=np.float64)
        if strain.ndim != 2 or temp.ndim != 2:
            raise ValueError("strain and temp must be 2D arrays (time, channel)")
        if strain.shape != temp.shape:
            raise ValueError("strain and temp must have the same shape (time, channel)")
        if strain.size == 0:
            raise ValueError("strain and temp must not be empty")
        if win_t < 8 or win_z < 8:
            raise ValueError(f"win_t and win_z must be >= 8, got {win_t}, {win_z}")

        if _cpp_decouple is not None:
            out = _cpp_decouple(strain, temp, int(win_t), int(win_z), bool(constrain_cs))
            out["decoupled"] = np.asarray(out["decoupled"], dtype=np.float64).reshape(strain.shape)
            out["coefficient_map"] = np.asarray(out["coefficient_map"], dtype=np.float64).reshape(strain.shape)
            out["global_coefficient"] = float(out["global_coefficient"])
            out["constrained"] = bool(out["constrained"])
            return out

        return _decouple_fallback(strain, temp, int(win_t), int(win_z), bool(constrain_cs))

    def infer_from_signature(self, signature: dict, timestamp: Optional[datetime] = None) -> list[Event]:
        """
        Executa inferência diretamente sobre um dict retornado por
        SignatureGenerator.

        Parameters
        ----------
        signature : dict
            Dict com chaves 'dts', 'das' e 'parameters'. Quando contém
            'strain' e 'metadata' (CL-09), repassa `strain`, `gauge_length_m`,
            `shutin_time_s` e `dx_m` (como `depth_step_m`, se não explícito em
            `parameters`), derivando `sampling_rate_hz = 1 / dt_s` quando a
            taxa não estiver explícita.
        timestamp : datetime, optional
            Timestamp dos eventos.

        Returns
        -------
        list[Event]
            Eventos inferidos.
        """
        dts = signature.get("dts")
        das = signature.get("das")
        params = signature.get("parameters", {})
        depth_step_m = params.get("depth_step_m", 1.0)
        strain = signature.get("strain")
        sig_meta = signature.get("metadata") or {}
        if not isinstance(sig_meta, dict):
            sig_meta = {}

        # CL-09: para a assinatura com strain, usa dx_m de metadata quando
        # depth_step_m não foi explicitamente definido em parameters.
        if strain is not None and "depth_step_m" not in params and "dx_m" in sig_meta:
            depth_step_m = float(sig_meta["dx_m"])

        gauge_length_m = sig_meta.get("gauge_length_m", params.get("gauge_length_m", 5.0))
        shutin_time_s = sig_meta.get("shutin_time_s", params.get("shutin_time_s", None))

        return self.infer(
            dts=dts,
            das=das,
            sampling_rate_hz=_resolve_sampling_rate_hz(signature),
            depth_step_m=depth_step_m,
            timestamp=timestamp,
            strain=strain,
            gauge_length_m=gauge_length_m,
            shutin_time_s=shutin_time_s,
        )


def infer_events(
    dts: np.ndarray,
    das: Optional[np.ndarray] = None,
    *,
    sampling_rate_hz: float = 1000.0,
    depth_step_m: float = 1.0,
    surface_temp_c: float = 20.0,
    geo_gradient_cpm: float = 0.03,
    timestamp: Optional[datetime] = None,
    low_freq_band_hz: float = 0.05,
    high_freq_band_hz: float = 1.0,
    discrim_low_freq_hz: float = 15.0,
    discrim_high_freq_hz: float = 100.0,
    apply_band_filter: bool = True,
    strain: Optional[np.ndarray] = None,
    gauge_length_m: float = 5.0,
    shutin_time_s: Optional[float] = None,
    pressao_mpa: Optional[np.ndarray] = None,
    vazao_m3_min: Optional[np.ndarray] = None,
    geomec: Optional[dict] = None,
) -> list[Event]:
    """Função helper de alto nível. Cria um InferenceEngine e executa inferência.

    Aceita os mesmos argumentos opcionais keyword-only de CL-09 (`strain`,
    `gauge_length_m`, `shutin_time_s`), de Fase 9/CL-12 (`pressao_mpa`,
    `vazao_m3_min`) e de Fase 8 (`geomec`, parâmetros do modelo KGD) ao
    final, preservando chamadas antigas.
    """
    engine = InferenceEngine()
    return engine.infer(
        dts=dts,
        das=das,
        sampling_rate_hz=sampling_rate_hz,
        depth_step_m=depth_step_m,
        surface_temp_c=surface_temp_c,
        geo_gradient_cpm=geo_gradient_cpm,
        timestamp=timestamp,
        low_freq_band_hz=low_freq_band_hz,
        high_freq_band_hz=high_freq_band_hz,
        discrim_low_freq_hz=discrim_low_freq_hz,
        discrim_high_freq_hz=discrim_high_freq_hz,
        apply_band_filter=apply_band_filter,
        strain=strain,
        gauge_length_m=gauge_length_m,
        shutin_time_s=shutin_time_s,
        pressao_mpa=pressao_mpa,
        vazao_m3_min=vazao_m3_min,
        geomec=geomec,
    )


def _robust_slope(x: np.ndarray, y: np.ndarray) -> float:
    """Inclinação robusta y~x: Theil-Sen (scipy) ou mínimos quadrados.

    Preferimos ``scipy.stats.theilslopes`` (mesmo estimador do núcleo C++);
    sem scipy, recai em ``np.polyfit`` de grau 1 (regressão simples —
    simplificação documentada, sensível a outliers). / Robust slope y~x:
    Theil-Sen via scipy (same estimator as the C++ core); without scipy,
    plain least squares (documented simplification, outlier-sensitive).
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if x.size < 2 or np.ptp(x) == 0.0:
        return 0.0
    try:
        from scipy.stats import theilslopes
    except ImportError:  # pragma: no cover - depende do ambiente / environment-dependent
        return float(np.polyfit(x, y, 1)[0])
    return float(theilslopes(y, x).slope)


def _decouple_fallback(strain: np.ndarray, temp: np.ndarray,
                       win_t: int = 24, win_z: int = 12,
                       constrain_cs: bool = True) -> dict:
    """Fallback NumPy puro do desacoplamento tensão-temperatura (CL-03).

    Simplificações em relação ao núcleo C++ (documentado): janelas
    ``win_t × win_z`` NÃO sobrepostas cobrindo o campo todo (o C++ usa
    janelas centradas com ponderação triangular e média suave nas bordas);
    coeficiente local por Theil-Sen das diferenças contra a linha de
    referência ``temp[0]``/``strain[0]``; coeficiente global por Theil-Sen
    sobre o campo inteiro. Com ``constrain_cs=True``, valores positivos de C
    (espúrios fisicamente) são desviados para 0, como o núcleo.

    Pure NumPy fallback for strain-temperature decoupling (CL-03).
    Documented simplifications vs. the C++ core: non-overlapping
    ``win_t × win_z`` windows covering the whole field (the C++ uses
    centered windows with triangular weighting and smooth edge averaging);
    per-window Theil-Sen slope against the reference row; global Theil-Sen
    over the whole field. With ``constrain_cs=True``, positive C values are
    clipped to 0, as the core does.
    """
    n_t, n_z = strain.shape
    dtemp = temp - temp[0, :]
    dstrain = strain - strain[0, :]

    coefficient_map = np.zeros((n_t, n_z), dtype=np.float64)
    constrained = False
    for t0 in range(0, n_t, win_t):
        t1 = min(t0 + win_t, n_t)
        for z0 in range(0, n_z, win_z):
            z1 = min(z0 + win_z, n_z)
            c_local = _robust_slope(dtemp[t0:t1, z0:z1], dstrain[t0:t1, z0:z1])
            if constrain_cs and c_local > 0.0:
                c_local = 0.0
                constrained = True
            coefficient_map[t0:t1, z0:z1] = c_local

    global_coefficient = _robust_slope(dtemp, dstrain)
    if constrain_cs and global_coefficient > 0.0:
        global_coefficient = 0.0

    decoupled = strain - coefficient_map * dtemp
    return {
        "decoupled": decoupled,
        "coefficient_map": coefficient_map,
        "global_coefficient": float(global_coefficient),
        "constrained": constrained,
    }


__all__ = [
    "InferenceEngine",
    "infer_events",
]
