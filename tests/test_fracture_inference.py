"""
Alakoro FiberSense — Testes de integração Python/ontologia da CL-09.

Cobre `FractureMorphologyEvent` (RDF), o wrapper `InferenceEngine.infer` com
`strain`/`gauge_length_m`/`shutin_time_s` opcionais ao final, validações,
sanitização e quality flags de `strain` sem quebrar `_sanitize_and_flag`,
`infer_from_signature` sobre `generate_frac_interference`, conversão NaN→None
e ausência de atributos morfológicos em eventos antigos.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from rdflib import Literal, RDF, XSD

import alakoro.ontology as ont
from alakoro.ontology import (
    ALAKORO,
    Event,
    FractureMorphologyEvent,
    InferenceEngine,
    OntologyModel,
    infer_events,
)
from alakoro.ontology.inference_engine import (
    _EVENT_CLASS_MAP,
    _resolve_sampling_rate_hz,
    _result_to_event,
)
from alakoro.simulation import AcquisitionConfig, SignatureGenerator, WellGeometry


def _gerador(dx_m: float = 1.0, dt_s: float = 0.5, duracao_s: float = 120.0, seed: int = 42):
    n_channels = int(round(200.0 / dx_m)) + 1
    well = WellGeometry(depth_top=1200.0, depth_bottom=1400.0, n_channels=n_channels)
    acq = AcquisitionConfig(
        sampling_rate_hz=1000.0,
        trace_interval_s=dt_s,
        duration_s=duracao_s,
        gauge_length_m=5.0,
    )
    return SignatureGenerator(well, acq, seed=seed)


def _assinatura_eventos(eventos):
    return [(e.event_type, e.confidence, e.depth_md, e.severity) for e in eventos]


class TestFractureMorphologyEventOntologia:
    def test_defaults_e_heranca(self):
        ev = FractureMorphologyEvent()
        assert isinstance(ev, Event)
        assert ev.event_type == "frac_morphology"
        assert ev.name == "Padrão Morfológico de Fraturamento"
        assert ev.morphology is None
        assert ev.morphology_time_s is None
        assert ev.convergence_width_m is None
        assert ev.affected_height_m is None

    def test_exportacao_e_mapeamento(self):
        assert ont.FractureMorphologyEvent is FractureMorphologyEvent
        assert "FractureMorphologyEvent" in ont.__all__
        assert _EVENT_CLASS_MAP["frac_morphology"] is FractureMorphologyEvent

    def test_rdf_publica_apenas_valores_nao_none(self):
        model = OntologyModel()
        ev = FractureMorphologyEvent(
            morphology="heart_shape",
            morphology_time_s=12.5,
            convergence_width_m=30.0,
            affected_height_m=None,
            confidence=0.9,
            depth_md=100.0,
        )
        model.add(ev)

        assert (ev.uri, RDF.type, ALAKORO.FractureMorphologyEvent) in model.graph
        assert (ev.uri, ALAKORO.hasMorphology, Literal("heart_shape")) in model.graph
        assert (ev.uri, ALAKORO.hasMorphologyTimeS, Literal(12.5, datatype=XSD.float)) in model.graph
        assert (ev.uri, ALAKORO.hasConvergenceWidthM, Literal(30.0, datatype=XSD.float)) in model.graph
        # Campo None não publica tripla.
        assert (ev.uri, ALAKORO.hasAffectedHeightM, None) not in model.graph

        ttl = model.to_turtle()
        assert "FractureMorphologyEvent" in ttl
        assert "heart_shape" in ttl
        assert "hasMorphologyTimeS" in ttl
        assert "hasConvergenceWidthM" in ttl
        assert "hasAffectedHeightM" not in ttl
        assert "FractureMorphologyEvent" in model.to_jsonld()
        assert "FractureMorphologyEvent" in model.to_owl()

    def test_evento_sem_campos_opcionais_nao_emite_triplas_morfologicas(self):
        model = OntologyModel()
        ev = FractureMorphologyEvent(confidence=0.8)
        model.add(ev)
        for pred in (
            ALAKORO.hasMorphology,
            ALAKORO.hasMorphologyTimeS,
            ALAKORO.hasConvergenceWidthM,
            ALAKORO.hasAffectedHeightM,
        ):
            assert (ev.uri, pred, None) not in model.graph


class TestRetrocompatibilidadeSemStrain:
    def test_chamada_antiga_sem_strain_inalterada(self):
        gen = _gerador()
        sig = gen.generate_joule_thomson(interface_depth=1300.0)
        eng = InferenceEngine()
        dts, das = sig["dts"], sig["das"]

        antiga = eng.infer(dts, das, sampling_rate_hz=2.0, depth_step_m=1.0)
        flags_antiga = dict(eng.quality_flags)
        com_none = eng.infer(dts, das, sampling_rate_hz=2.0, depth_step_m=1.0, strain=None)
        com_vazio = eng.infer(dts, das, sampling_rate_hz=2.0, depth_step_m=1.0, strain=np.empty((0, 0)))
        helper = infer_events(dts, das, sampling_rate_hz=2.0, depth_step_m=1.0)

        assert _assinatura_eventos(antiga) == _assinatura_eventos(com_none)
        assert _assinatura_eventos(antiga) == _assinatura_eventos(com_vazio)
        assert _assinatura_eventos(antiga) == _assinatura_eventos(helper)
        assert all(not isinstance(e, FractureMorphologyEvent) for e in antiga)
        assert set(eng.quality_flags) == {"canais_invalidos", "canais_mortos"}
        assert eng.quality_flags == flags_antiga
        assert eng.strain_quality_flags == {"canais_invalidos": 0, "canais_mortos": 0}

    def test_sanitize_and_flag_preserva_retorno_de_3_elementos(self):
        dts = np.arange(60, dtype=np.float64).reshape(10, 6)
        dts[0, 1] = np.inf
        das = np.arange(60, dtype=np.float64).reshape(10, 6) + 0.5
        das[:, 2] = 4.0  # único canal constante (morto)
        out = InferenceEngine._sanitize_and_flag(dts, das)
        assert isinstance(out, tuple) and len(out) == 3
        dts_limpo, das_limpo, flags = out
        assert dts_limpo.shape == dts.shape and das_limpo.shape == das.shape
        assert np.isnan(dts_limpo[0, 1])
        assert flags == {"canais_invalidos": 1, "canais_mortos": 1}

    def test_eventos_antigos_nao_recebem_atributos_morfologicos(self):
        gen = _gerador()
        eng = InferenceEngine()
        assinaturas = [
            gen.generate_joule_thomson(interface_depth=1300.0),
            gen.generate_warm_back(injection_depths=[1300.0]),
            gen.generate_frac_screenout(perf_depth=1300.0),
            gen.generate_slope_velocity(flow_start_depth=1250.0, start_time_s=10.0, flow_duration_s=40.0),
        ]
        for sig in assinaturas:
            eventos = eng.infer_from_signature(sig)
            assert eventos, f"esperado eventos para {sig['signature_type']}"
            for ev in eventos:
                assert not isinstance(ev, FractureMorphologyEvent)
                for attr in ("morphology", "morphology_time_s", "convergence_width_m", "affected_height_m"):
                    assert not hasattr(ev, attr)


class TestValidacaoESanitizacaoStrain:
    @pytest.mark.parametrize("shape_ruim", [(240,), (2, 3, 4), (240, 200), (239, 201)])
    def test_shape_invalido_de_strain_rejeitado(self, shape_ruim):
        dts = np.zeros((240, 201))
        with pytest.raises(ValueError, match="strain"):
            InferenceEngine().infer(dts, None, sampling_rate_hz=2.0, strain=np.zeros(shape_ruim))

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"sampling_rate_hz": 0.0},
            {"sampling_rate_hz": -1.0},
            {"sampling_rate_hz": float("nan")},
            {"depth_step_m": 0.0},
            {"depth_step_m": -1.0},
            {"depth_step_m": float("nan")},
            {"gauge_length_m": 0.0},
            {"gauge_length_m": -2.0},
            {"gauge_length_m": float("nan")},
            {"gauge_length_m": float("inf")},
            {"shutin_time_s": -1.0},
            {"shutin_time_s": float("nan")},
            {"shutin_time_s": float("inf")},
            {"shutin_time_s": True},
        ],
    )
    def test_parametros_fisicos_invalidos_rejeitados(self, kwargs):
        gen = _gerador()
        sig = gen.generate_frac_interference()
        params = {"sampling_rate_hz": 2.0, "depth_step_m": 1.0, **kwargs}
        with pytest.raises(ValueError):
            InferenceEngine().infer(sig["dts"], sig["das"], strain=sig["strain"], **params)

    def test_quality_flags_e_sanitizacao_de_strain(self):
        gen = _gerador()
        sig = gen.generate_frac_interference()
        strain = np.array(sig["strain"], dtype=np.float64, copy=True)
        strain[10, 3] = np.nan  # amostra NaN isolada (canal inválido, não morto)
        strain[20, 5] = np.inf  # amostra Inf isolada (canal inválido, não morto)
        strain[:, 8] = 7.5  # canal morto (constante)
        strain[:, 9] = 0.0  # canal morto (zeros)
        original = strain.copy()

        dts = np.array(sig["dts"], dtype=np.float64, copy=True)
        das = np.array(sig["das"], dtype=np.float64, copy=True)
        dts[10, 10] = np.nan  # amostra NaN isolada em DTS (inválido, não morto)

        eng = InferenceEngine()
        eventos = eng.infer(dts, das, sampling_rate_hz=2.0, depth_step_m=1.0, strain=strain)
        assert isinstance(eventos, list)

        assert eng.strain_quality_flags == {"canais_invalidos": 2, "canais_mortos": 2}
        # DAS recebe ruído aditivo em _finalize (todos os canais têm variância > 0),
        # logo DTS+DAS têm 1 canal inválido e 0 mortos; strain soma 2 e 2.
        assert eng.quality_flags["canais_invalidos"] == 1 + 2
        assert eng.quality_flags["canais_mortos"] == 0 + 2
        assert set(eng.quality_flags) == {"canais_invalidos", "canais_mortos"}

        # A entrada original não é mutada in-place (Inf preservado no array do chamador).
        assert np.isinf(original[20, 5])
        assert np.isinf(strain[20, 5])


class TestIntegracaoPontaAPontaFracInterference:
    def test_infer_from_signature_produz_fracture_morphology_events(self):
        gen = _gerador()
        sig = gen.generate_frac_interference()
        eng = InferenceEngine()
        eventos = eng.infer_from_signature(sig)

        morf = [e for e in eventos if isinstance(e, FractureMorphologyEvent)]
        padroes = {e.morphology for e in morf}
        esperados = set(sig["ground_truth"]["expected_patterns"])
        assert (
            padroes
            == esperados
            == {
                "heart_shape",
                "convergence_band",
                "blue_wings",
                "break_line",
                "post_shutin_reversal",
            }
        )

        for ev in morf:
            assert ev.event_type == "frac_morphology"
            assert ev.name
            assert 0.0 < ev.confidence <= 1.0
            assert math.isfinite(ev.morphology_time_s)
            assert math.isfinite(ev.convergence_width_m)
            assert math.isfinite(ev.affected_height_m)
            assert ev.convergence_width_m >= 0.0
            assert ev.affected_height_m >= 0.0

        por_padrao = {e.morphology: e for e in morf}
        # Convenção do núcleo C++: depth_md = canal × dx_m (canal 100 × 1 m = 100 m).
        assert por_padrao["heart_shape"].depth_md == pytest.approx(100.0, abs=2.0)
        assert por_padrao["heart_shape"].morphology_time_s == pytest.approx(56.0, abs=1.5)
        assert por_padrao["convergence_band"].convergence_width_m == pytest.approx(5.0, abs=1.0)
        assert por_padrao["post_shutin_reversal"].morphology_time_s == pytest.approx(86.0, abs=0.5)
        assert por_padrao["break_line"].morphology_time_s < 86.0

        # Eventos não morfológicos não recebem os campos da CL-09.
        for ev in eventos:
            if not isinstance(ev, FractureMorphologyEvent):
                assert not hasattr(ev, "morphology")

    def test_dx_nao_unitario_repassado_de_metadata(self):
        gen = _gerador(dx_m=2.0, dt_s=0.5)
        sig = gen.generate_frac_interference()
        assert "depth_step_m" not in sig["parameters"]
        eng = InferenceEngine()
        eventos = eng.infer_from_signature(sig)
        morf = [e for e in eventos if isinstance(e, FractureMorphologyEvent)]
        assert {e.morphology for e in morf} == set(sig["ground_truth"]["expected_patterns"])
        heart = next(e for e in morf if e.morphology == "heart_shape")
        # Na grade 1200–1400 m com 101 canais, o hit é o canal 50: com dx = 2,0 m
        # o depth_md relativo do C++ é 50 × 2,0 = 100 m (seria 50 m se dx = 1 m).
        assert sig["ground_truth"]["hit_depth_rel_m"] == pytest.approx(100.0)
        assert heart.depth_md == pytest.approx(sig["ground_truth"]["hit_depth_rel_m"], abs=4.0)
        banda = next(e for e in morf if e.morphology == "convergence_band")
        assert banda.convergence_width_m == pytest.approx(sig["ground_truth"]["band_width_m"], abs=2.0)

    def test_dt_s_de_metadata_deriva_sampling_rate_quando_ausente(self):
        gen = _gerador()
        sig = gen.generate_frac_interference()
        sig["parameters"] = {
            k: v for k, v in sig["parameters"].items() if k not in ("sampling_rate_hz", "dt_s", "trace_interval_s")
        }
        assert _resolve_sampling_rate_hz(sig) == pytest.approx(1.0 / sig["metadata"]["dt_s"])
        eventos = InferenceEngine().infer_from_signature(sig)
        padroes = {e.morphology for e in eventos if isinstance(e, FractureMorphologyEvent)}
        assert padroes == set(sig["ground_truth"]["expected_patterns"])

    def test_shutin_none_nao_emite_reversao(self):
        gen = _gerador()
        sig = gen.generate_frac_interference(include_shutin_reversal=False)
        eventos = InferenceEngine().infer_from_signature(sig)
        padroes = {e.morphology for e in eventos if isinstance(e, FractureMorphologyEvent)}
        assert "post_shutin_reversal" not in padroes
        assert "convergence_band" in padroes

    def test_conversao_nan_para_none_em_result_to_event(self):
        stub = SimpleNamespace(
            event_type="frac_morphology",
            event_label_pt="Padrão Morfológico de Fraturamento",
            event_label_en="Fracture Morphology Pattern",
            confidence=0.88,
            depth_md=100.0,
            severity="High",
            recommendation="Validar padrão.",
            morphology="heart_shape",
            morphology_time_s=float("nan"),
            convergence_width_m=float("nan"),
            affected_height_m=float("inf"),
        )
        ev = _result_to_event(stub)
        assert isinstance(ev, FractureMorphologyEvent)
        assert ev.morphology == "heart_shape"
        assert ev.morphology_time_s is None
        assert ev.convergence_width_m is None
        assert ev.affected_height_m is None

        model = OntologyModel()
        model.add(ev)
        assert (ev.uri, ALAKORO.hasMorphologyTimeS, None) not in model.graph
        assert (ev.uri, ALAKORO.hasConvergenceWidthM, None) not in model.graph
        assert (ev.uri, ALAKORO.hasAffectedHeightM, None) not in model.graph

    def test_serializacao_rdf_e_consulta_sparql_ponta_a_ponta(self):
        gen = _gerador()
        sig = gen.generate_frac_interference()
        eventos = InferenceEngine().infer_from_signature(sig)

        model = OntologyModel()
        for ev in eventos:
            model.add(ev)

        ttl = model.to_turtle()
        jld = model.to_jsonld()
        owl = model.to_owl()
        for codigo in sig["ground_truth"]["expected_patterns"]:
            assert codigo in ttl
            assert codigo in jld
        assert "FractureMorphologyEvent" in ttl
        assert "Padrão Morfológico de Fraturamento" in ttl
        assert "FractureMorphologyEvent" in owl

        query = """
        PREFIX alakoro: <https://alakoro.fibersense/ontology#>
        SELECT ?padrao WHERE {
            ?ev a alakoro:FractureMorphologyEvent ;
                alakoro:hasMorphology ?padrao .
        }
        """
        encontrados = {str(row[0]) for row in model.query(query)}
        assert encontrados == set(sig["ground_truth"]["expected_patterns"])
