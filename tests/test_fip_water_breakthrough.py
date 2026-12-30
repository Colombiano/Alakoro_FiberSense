"""
Alakoro FiberSense — Testes da Fase 9 / CL-12 (FIP + water breakthrough)
Fase 9 / CL-12 Tests (FIP + water breakthrough)

Cobertura:
- detect_fip C++ (binding livre `alakoro_core.detect_fip_d`): caso sem ruído
  (joelho exato, R² = 1) e com ruído (seed fixa), validações PT;
- DetectorFIP (processing): paridade C++ vs fallback NumPy (fallback forçado
  por monkeypatch do flag do binding), calibração via `aplica_calibracao`;
- InferenceEngine: eventos `fip` e `water_breakthrough` a partir dos
  geradores sintéticos novos, validações das séries P × Q e mensagem de
  rebuild para backend C++ antigo;
- Ontologia: eventos com/sem campos opcionais, triplas RDF e registro no
  schema;
- Geradores: determinismo (mesma seed → mesmo array), shapes e amplitudes;
- Calibração Lua no exemplo `examples/calibracao_fip_water_breakthrough.lua`.

Nota: unidades de FIP (MPa, m³/min) não constam da tupla UNIDADES do
`tests/test_docstrings_units.py` (°C, Hz, m, s, dB, µε, m/s, amostra) — como
nenhuma unidade da tupla se aplica de fato ao domínio P × Q, o módulo
`alakoro.processing.fip_detector` NÃO entrou na cobertura daquele teste (a
cobertura de docstrings fica aqui, sem exigência de unidade da tupla).
"""

from pathlib import Path

import numpy as np
import pytest

import alakoro_core
from alakoro.ontology import InferenceEngine, infer_events, OntologyModel
from alakoro.ontology.core import ALAKORO
from alakoro.ontology.events import (
    FractureInitiationPressureEvent,
    WaterBreakthroughEvent,
)
from alakoro.processing import DetectorFIP
from alakoro.processing import fip_detector as fip_detector_mod
from alakoro.simulation import (
    AcquisitionConfig,
    EventSignatureType,
    SignatureGenerator,
    WellGeometry,
)

EXEMPLO_LUA = (
    Path(__file__).resolve().parents[1] / "examples"
    / "calibracao_fip_water_breakthrough.lua"
)


def _serie_pq(ruido_mpa=0.0, seed=7):
    """Série P × Q sintética com joelho conhecido em q = 4.0 m³/min."""
    q = np.linspace(0.0, 8.0, 200)
    p = np.where(q <= 4.0, 20.0 + 1.2 * q, 20.0 + 1.2 * 4.0 + 3.0 * (q - 4.0))
    if ruido_mpa > 0.0:
        rng = np.random.default_rng(seed)
        p = p + rng.normal(0.0, ruido_mpa, q.shape)
    return p, q


@pytest.fixture
def generator():
    """Fixture enxuta: dx exatamente 1.0 m para conferir a largura do cluster."""
    well = WellGeometry(depth_top=0, depth_bottom=3000, n_channels=3001)
    acq = AcquisitionConfig(sampling_rate_hz=1000, trace_interval_s=2.0,
                            duration_s=120)
    return SignatureGenerator(well, acq, seed=7)


# =============================================================================
# detect_fip C++ (binding livre alakoro_core.detect_fip_d)
# =============================================================================

class TestDetectFipCpp:
    def test_binding_disponivel(self):
        assert hasattr(alakoro_core, "detect_fip_d")

    def test_sem_ruido_joelho_exato_r2_um(self):
        p, q = _serie_pq()
        r = alakoro_core.detect_fip_d(p, q)
        assert set(r) == {"fip_mpa", "vazao_joelho_m3_min", "sse_total",
                          "r2_ajuste", "confianca"}
        assert r["fip_mpa"] == pytest.approx(24.8, abs=1e-9)
        assert r["vazao_joelho_m3_min"] == pytest.approx(4.0, abs=1e-9)
        assert r["sse_total"] < 1e-6
        assert r["r2_ajuste"] == pytest.approx(1.0, abs=1e-9)
        assert r["confianca"] == pytest.approx(1.0, abs=1e-9)

    def test_com_ruido_seed_fixa(self):
        p, q = _serie_pq(ruido_mpa=0.05, seed=7)
        r = alakoro_core.detect_fip_d(p, q)
        assert r["confianca"] > 0.6
        assert r["r2_ajuste"] > 0.9
        assert abs(r["vazao_joelho_m3_min"] - 4.0) <= 0.5
        assert r["fip_mpa"] == pytest.approx(24.8, abs=0.3)

    @pytest.mark.parametrize(
        "p, q, min_pontos",
        [
            ([1.0, 2.0, 3.0], [1.0, 2.0], 5),                      # tamanhos
            ([np.nan] * 20, list(range(20)), 5),                   # NaN
            (list(range(10)), list(range(10)), 5),                 # n insuficiente
            (list(range(20)), list(range(20)), 1),                 # min_pontos < 2
        ],
    )
    def test_validacoes_value_error(self, p, q, min_pontos):
        with pytest.raises(ValueError):
            alakoro_core.detect_fip_d(p, q, min_pontos_segmento=min_pontos)

    def test_min_pontos_customizado(self):
        p, q = _serie_pq()
        r = alakoro_core.detect_fip_d(p, q, min_pontos_segmento=10)
        assert r["fip_mpa"] == pytest.approx(24.8, abs=1e-9)


# =============================================================================
# DetectorFIP (processing) — delegação C++, fallback NumPy e calibração
# =============================================================================

class TestDetectorFIP:
    def test_defaults_calibraveis(self):
        assert DetectorFIP.min_pontos_segmento == 5
        assert DetectorFIP.confianca_minima == 0.3

    def test_detectar_delega_ao_cpp(self):
        p, q = _serie_pq()
        r = DetectorFIP().detectar(p, q)
        assert r["fip_mpa"] == pytest.approx(24.8, abs=1e-9)
        assert r["confianca"] > 0.99

    def test_parity_fallback_numpy_sem_ruido(self, monkeypatch):
        """Fallback NumPy puro == C++ a 1e-8 no caso sem ruído (flag forçado)."""
        p, q = _serie_pq()
        esperado = alakoro_core.detect_fip_d(p, q)
        assert fip_detector_mod._cpp_detect_fip is not None
        monkeypatch.setattr(fip_detector_mod, "_cpp_detect_fip", None)
        obtido = DetectorFIP().detectar(p, q)
        for chave in esperado:
            assert obtido[chave] == pytest.approx(esperado[chave], abs=1e-8), chave

    def test_fallback_numpy_com_ruido(self, monkeypatch):
        p, q = _serie_pq(ruido_mpa=0.05, seed=7)
        esperado = alakoro_core.detect_fip_d(p, q)
        monkeypatch.setattr(fip_detector_mod, "_cpp_detect_fip", None)
        obtido = DetectorFIP().detectar(p, q)
        assert obtido["confianca"] == pytest.approx(esperado["confianca"], abs=1e-8)
        assert obtido["fip_mpa"] == pytest.approx(esperado["fip_mpa"], abs=1e-8)

    def test_calibracao_altera_atributos(self):
        from alakoro.processing.calibration import aplica_calibracao

        detector = DetectorFIP()
        aplicados = aplica_calibracao(
            detector, {"thresholds": {"min_pontos_segmento": 3,
                                      "confianca_minima": 0.55}})
        assert detector.min_pontos_segmento == 3
        assert detector.confianca_minima == 0.55
        assert aplicados["min_pontos_segmento"] == 3
        # chave sem atributo correspondente é ignorada (nada espúrio)
        aplicados = aplica_calibracao(
            detector, {"thresholds": {"limiar_delta_t_xf": 0.2}})
        assert "limiar_delta_t_xf" not in aplicados
        assert not hasattr(detector, "limiar_delta_t_xf")

    def test_min_pontos_calibrado_respeitado(self, monkeypatch):
        """min_pontos_segmento calibrado limita a varredura (fallback NumPy)."""
        monkeypatch.setattr(fip_detector_mod, "_cpp_detect_fip", None)
        p, q = _serie_pq()
        detector = DetectorFIP()
        detector.min_pontos_segmento = 2
        r = detector.detectar(p, q)
        assert abs(r["vazao_joelho_m3_min"] - 4.0) <= 0.5

    @pytest.mark.parametrize(
        "p, q, min_pontos",
        [
            ([1.0, 2.0, 3.0], [1.0, 2.0], None),                   # tamanhos
            ([1.0, np.inf, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
             [1.0] * 11, None),                                    # Inf
            (list(range(10)), list(range(10)), None),              # n insuficiente
            (list(range(20)), list(range(20)), 1),                 # min_pontos < 2
        ],
    )
    def test_validacoes_value_error(self, p, q, min_pontos):
        detector = DetectorFIP()
        if min_pontos is not None:
            detector.min_pontos_segmento = min_pontos
        with pytest.raises(ValueError):
            detector.detectar(p, q)


# =============================================================================
# InferenceEngine — evento water_breakthrough
# =============================================================================

class TestEngineWaterBreakthrough:
    def test_detecta_cluster_via_gerador(self, generator):
        sig = generator.generate_water_breakthrough(
            depth_center_m=1500.0, cluster_width_m=40.0, delta_t_c=-8.0)
        events = InferenceEngine().infer_from_signature(sig)
        wb = [e for e in events if e.event_type == "water_breakthrough"]
        assert wb, f"water_breakthrough não detectado: {[e.event_type for e in events]}"
        evento = wb[0]
        assert isinstance(evento, WaterBreakthroughEvent)
        assert evento.delta_t_over_xf > 0.0
        assert evento.cluster_width_m == pytest.approx(40.0, abs=2.0)
        assert evento.depth_md == pytest.approx(1500.0, abs=2.0)
        topo, fundo = evento.cluster_depth_range_m
        assert topo == pytest.approx(1500.0 - 40.0 / 2.0, abs=2.0)
        assert fundo == pytest.approx(1500.0 + 40.0 / 2.0, abs=2.0)
        # razão coerente: pico ≈ |delta_t_c|, largura ≈ cluster_width_m
        assert evento.delta_t_over_xf == pytest.approx(8.0 / 40.0, rel=0.15)

    def test_sem_cluster_sem_evento(self, generator):
        dts = np.full((generator.n_t, generator.n_z), 65.0)
        events = InferenceEngine().infer(dts, sampling_rate_hz=1000.0,
                                         depth_step_m=1.0)
        assert not [e for e in events if e.event_type == "water_breakthrough"]

    def test_mapa_de_classes(self):
        from alakoro.ontology.inference_engine import _EVENT_CLASS_MAP

        assert _EVENT_CLASS_MAP["water_breakthrough"] is WaterBreakthroughEvent
        assert _EVENT_CLASS_MAP["fip"] is FractureInitiationPressureEvent


# =============================================================================
# InferenceEngine — evento FIP (séries P × Q)
# =============================================================================

class TestEngineFIP:
    def test_detecta_fip_via_gerador(self, generator):
        sig = generator.generate_fip_pressurization()
        engine = InferenceEngine()
        events = engine.infer(np.zeros((10, 100)),
                              pressao_mpa=sig["pressao_mpa"],
                              vazao_m3_min=sig["vazao_m3_min"],
                              sampling_rate_hz=1000.0)
        fip = [e for e in events if e.event_type == "fip"]
        assert fip, "evento fip não emitido com séries P × Q sem ruído"
        evento = fip[0]
        assert isinstance(evento, FractureInitiationPressureEvent)
        assert evento.fip_pressure_mpa == pytest.approx(
            sig["fip_esperado_mpa"], abs=0.3)
        assert evento.fip_flow_m3_min == pytest.approx(
            sig["q_joelho_esperado"], abs=0.5)
        assert evento.depth_md is None  # evento de poço inteiro (NaN → None)

    def test_sem_kwargs_sem_evento_fip(self, generator):
        sig = generator.generate_joule_thomson()
        events = InferenceEngine().infer(sig["dts"], sig["das"],
                                         sampling_rate_hz=1000.0)
        assert not [e for e in events if e.event_type == "fip"]

    def test_infer_events_repassa_kwargs(self, generator):
        sig = generator.generate_fip_pressurization()
        events = infer_events(np.zeros((10, 100)),
                              pressao_mpa=sig["pressao_mpa"],
                              vazao_m3_min=sig["vazao_m3_min"],
                              sampling_rate_hz=1000.0)
        assert [e for e in events if e.event_type == "fip"]

    def test_kwargs_somente_um_fornecido(self, generator):
        sig = generator.generate_fip_pressurization()
        engine = InferenceEngine()
        with pytest.raises(ValueError, match="juntos"):
            engine.infer(np.zeros((10, 100)), pressao_mpa=sig["pressao_mpa"],
                         sampling_rate_hz=1000.0)
        with pytest.raises(ValueError, match="juntos"):
            engine.infer(np.zeros((10, 100)), vazao_m3_min=sig["vazao_m3_min"],
                         sampling_rate_hz=1000.0)

    @pytest.mark.parametrize(
        "pressao, vazao, match",
        [
            (np.ones(10), np.ones(20), "mesmo tamanho"),
            (np.full(20, np.nan), np.ones(20), "finitos"),
            (np.ones((2, 10)), np.ones((2, 10)), "1D"),
        ],
    )
    def test_validacoes_das_series(self, pressao, vazao, match):
        engine = InferenceEngine()
        with pytest.raises(ValueError, match=match):
            engine.infer(np.zeros((10, 100)), pressao_mpa=pressao,
                         vazao_m3_min=vazao, sampling_rate_hz=1000.0)

    def test_backend_antigo_orienta_rebuild(self, generator):
        """Backend C++ sem os kwargs (TypeError) → RuntimeError PT com rebuild."""
        sig = generator.generate_fip_pressurization()

        class _EngineAntigo:
            def infer(self, dts, das, meta, **kwargs):
                raise TypeError("infer(): incompatible function arguments")

        engine = InferenceEngine()
        engine._engine = _EngineAntigo()
        with pytest.raises(RuntimeError, match="pip install -e . --no-deps"):
            engine.infer(np.zeros((10, 100)),
                         pressao_mpa=sig["pressao_mpa"],
                         vazao_m3_min=sig["vazao_m3_min"],
                         sampling_rate_hz=1000.0)

    def test_limiares_calibraveis_de_classe(self):
        engine = InferenceEngine()
        assert engine.limiar_delta_t_xf == 0.1
        assert engine.fip_confianca_minima == 0.3
        from alakoro.processing.calibration import aplica_calibracao

        aplica_calibracao(engine, {"thresholds": {"limiar_delta_t_xf": 0.15,
                                                  "fip_confianca_minima": 0.5}})
        assert engine.limiar_delta_t_xf == 0.15
        assert engine.fip_confianca_minima == 0.5


# =============================================================================
# Ontologia — eventos Fase 9 com/sem campos opcionais e triplas RDF
# =============================================================================

@pytest.fixture
def model():
    return OntologyModel()


class TestOntologiaFase9:
    def test_fip_event_com_campos(self, model):
        evento = FractureInitiationPressureEvent(
            fip_pressure_mpa=24.8, fip_flow_m3_min=4.0, r2_ajuste=0.999,
            confidence=0.95, severity="High")
        assert evento.event_type == "fip"
        assert evento.depth_md is None
        model.add(evento)
        ttl = model.to_turtle()
        assert "FractureInitiationPressureEvent" in ttl
        assert "fip" in ttl
        assert "hasFipPressureMpa" in ttl
        assert "hasFipFlowM3Min" in ttl
        assert "hasR2Ajuste" in ttl
        assert "24.8" in ttl and "4.0" in ttl and "0.999" in ttl

    def test_fip_event_sem_campos_sem_triplas(self, model):
        evento = FractureInitiationPressureEvent(confidence=0.5)
        assert evento.fip_pressure_mpa is None
        assert evento.fip_flow_m3_min is None
        assert evento.r2_ajuste is None
        model.add(evento)
        assert (evento.uri, ALAKORO.hasFipPressureMpa, None) not in model.graph
        assert (evento.uri, ALAKORO.hasFipFlowM3Min, None) not in model.graph
        assert (evento.uri, ALAKORO.hasR2Ajuste, None) not in model.graph

    def test_water_breakthrough_com_campos(self, model):
        evento = WaterBreakthroughEvent(
            delta_t_over_xf=0.25, cluster_width_m=40.0,
            cluster_depth_range_m=(1480.0, 1520.0),
            confidence=0.95, depth_md=1500.0)
        assert evento.event_type == "water_breakthrough"
        model.add(evento)
        ttl = model.to_turtle()
        assert "WaterBreakthroughEvent" in ttl
        assert "water_breakthrough" in ttl
        assert "hasDeltaTOverXf" in ttl
        assert "hasClusterWidthM" in ttl
        assert "hasClusterDepthRangeM" in ttl
        assert "0.25" in ttl and "40.0" in ttl
        assert "1480.0" in ttl and "1520.0" in ttl

    def test_water_breakthrough_sem_campos_sem_triplas(self, model):
        evento = WaterBreakthroughEvent(confidence=0.4, depth_md=1500.0)
        assert evento.delta_t_over_xf is None
        assert evento.cluster_width_m is None
        assert evento.cluster_depth_range_m is None
        model.add(evento)
        assert (evento.uri, ALAKORO.hasDeltaTOverXf, None) not in model.graph
        assert (evento.uri, ALAKORO.hasClusterWidthM, None) not in model.graph
        assert (evento.uri, ALAKORO.hasClusterDepthRangeM, None) not in model.graph

    def test_registradas_no_schema(self, model):
        for cls in (FractureInitiationPressureEvent, WaterBreakthroughEvent):
            model.add(cls(name=f"inst-{cls.__name__}"))
            assert cls.__name__ in model.to_turtle()


# =============================================================================
# Geradores sintéticos — determinismo, shapes e amplitudes
# =============================================================================

class TestGeradoresFase9:
    def test_water_breakthrough_deterministico(self, generator):
        well = generator.well
        acq = generator.acq
        gen_a = SignatureGenerator(well, acq, seed=11)
        gen_b = SignatureGenerator(well, acq, seed=11)
        sa = gen_a.generate_water_breakthrough()
        sb = gen_b.generate_water_breakthrough()
        assert np.array_equal(sa["dts"], sb["dts"])
        assert sa["signature_type"] is EventSignatureType.WATER_BREAKTHROUGH

    def test_water_breakthrough_shape_e_amplitude(self, generator):
        sig = generator.generate_water_breakthrough(
            depth_center_m=1500.0, cluster_width_m=40.0, delta_t_c=-8.0,
            snr_db=None)  # sem ruído para conferir a amplitude exata
        dts = sig["dts"]
        assert dts.shape == (generator.n_t, generator.n_z)
        assert sig["das"].shape == dts.shape
        assert sig["signature_type"] is EventSignatureType.WATER_BREAKTHROUGH
        assert sig["parameters"]["depth_center_m"] == 1500.0
        assert sig["parameters"]["cluster_width_m"] == 40.0

        temperatura_ref = (generator.T_SURFACE
                           + generator.T_GRADIENT * 1500.0)
        dev = dts - temperatura_ref
        canal_centro = int(np.argmin(np.abs(generator.depth - 1500.0)))
        # platô (último traço): núcleo ≈ delta_t_c, halo ≈ +0.6·|delta_t_c|
        ultimo = dev[-1]
        assert ultimo[canal_centro] == pytest.approx(-8.0, abs=1e-9)
        assert ultimo.max() == pytest.approx(0.6 * 8.0, abs=1e-9)
        assert ultimo.min() == pytest.approx(-8.0, abs=1e-9)
        # fora do cluster não há anomalia
        assert np.allclose(ultimo[:1400], 0.0, atol=1e-12)
        # rampa: primeiro traço sem anomalia, traços crescem em magnitude
        assert np.allclose(dev[0], 0.0, atol=1e-12)
        assert np.abs(dev[-1]).max() > np.abs(dev[len(dev) // 4]).max()

    def test_water_breakthrough_validacoes(self, generator):
        with pytest.raises(ValueError, match="cluster_width_m"):
            generator.generate_water_breakthrough(cluster_width_m=0.0)
        with pytest.raises(ValueError, match="producao_ramp"):
            generator.generate_water_breakthrough(producao_ramp=1.5)
        with pytest.raises(ValueError, match="delta_t_c"):
            generator.generate_water_breakthrough(delta_t_c=0.0)
        # cluster sub-amostral para a grade espacial (dx = 1 m, largura 0.5 m)
        with pytest.raises(ValueError, match="sub-amostral"):
            generator.generate_water_breakthrough(cluster_width_m=0.5)

    def test_fip_pressurization_deterministico(self, generator):
        well, acq = generator.well, generator.acq
        gen_a = SignatureGenerator(well, acq, seed=13)
        gen_b = SignatureGenerator(well, acq, seed=13)
        fa = gen_a.generate_fip_pressurization(ruido_mpa=0.1)
        fb = gen_b.generate_fip_pressurization(ruido_mpa=0.1)
        assert np.array_equal(fa["pressao_mpa"], fb["pressao_mpa"])
        assert np.array_equal(fa["vazao_m3_min"], fb["vazao_m3_min"])

    def test_fip_pressurization_valores_esperados(self, generator):
        sig = generator.generate_fip_pressurization(
            q_break_m3_min=3.0, pre_slope_mpa_per_m3min=1.0,
            post_slope_mpa_per_m3min=2.5, n_pontos=100)
        p, q = sig["pressao_mpa"], sig["vazao_m3_min"]
        assert p.shape == (100,) and q.shape == (100,)
        assert q.min() == 0.0 and q.max() == pytest.approx(6.0)
        # convenção C++: fip = média das ordenadas das duas retas no joelho
        assert sig["fip_esperado_mpa"] == pytest.approx(20.0 + 1.0 * 3.0)
        assert sig["q_joelho_esperado"] == 3.0
        # sem ruído a curva bate com a definição por partes
        esperado = np.where(q <= 3.0, 20.0 + 1.0 * q,
                            20.0 + 1.0 * 3.0 + 2.5 * (q - 3.0))
        assert np.allclose(p, esperado, atol=1e-12)

    def test_fip_pressurization_base_customizada(self, generator):
        sig = generator.generate_fip_pressurization(p_q_mpa=35.0)
        assert sig["fip_esperado_mpa"] == pytest.approx(35.0 + 1.2 * 4.0)
        assert sig["pressao_mpa"][0] == pytest.approx(35.0, abs=1e-12)

    def test_fip_pressurization_validacoes(self, generator):
        with pytest.raises(ValueError, match="n_pontos"):
            generator.generate_fip_pressurization(n_pontos=10)
        with pytest.raises(ValueError, match="q_break_m3_min"):
            generator.generate_fip_pressurization(q_break_m3_min=0.0)
        with pytest.raises(ValueError, match="ruido_mpa"):
            generator.generate_fip_pressurization(ruido_mpa=-1.0)
        with pytest.raises(ValueError, match="p_q_mpa"):
            generator.generate_fip_pressurization(p_q_mpa=np.nan)


# =============================================================================
# Calibração Lua (extra `calibration`) no exemplo novo
# =============================================================================

class TestCalibracaoLuaFIP:
    @pytest.fixture()
    def cal(self):
        pytest.importorskip("lupa")
        from alakoro.processing.calibration import carrega_calibracao_lua

        return carrega_calibracao_lua(str(EXEMPLO_LUA))

    def test_carrega_exemplo(self, cal):
        thresholds = cal["thresholds"]
        assert thresholds["limiar_delta_t_xf"] == pytest.approx(0.12)
        assert thresholds["fip_confianca_minima"] == pytest.approx(0.35)
        assert thresholds["min_pontos_segmento"] == 6

    def test_aplica_em_detector_fip(self, cal):
        from alakoro.processing.calibration import aplica_calibracao

        detector = DetectorFIP()
        aplicados = aplica_calibracao(detector, cal)
        # min_pontos_segmento existe em DetectorFIP: aplicado
        assert detector.min_pontos_segmento == 6
        assert aplicados["min_pontos_segmento"] == 6
        # limiar_delta_t_xf/fip_confianca_minima são do InferenceEngine:
        # ignorados no detector, nada espúrio é criado
        assert "limiar_delta_t_xf" not in aplicados
        assert "fip_confianca_minima" not in aplicados
        assert not hasattr(detector, "limiar_delta_t_xf")

    def test_aplica_em_inference_engine(self, cal):
        from alakoro.processing.calibration import aplica_calibracao

        engine = InferenceEngine()
        aplicados = aplica_calibracao(engine, cal)
        assert engine.limiar_delta_t_xf == pytest.approx(0.12)
        assert engine.fip_confianca_minima == pytest.approx(0.35)
        # min_pontos_segmento não existe no engine: ignorado
        assert "min_pontos_segmento" not in aplicados


# =============================================================================
# Docstrings do DetectorFIP (fora da tupla UNIDADES — ver docstring do módulo)
# =============================================================================

class TestDocstringsFIPDetector:
    def test_docstrings_presentes(self):
        import inspect

        for obj in (DetectorFIP, DetectorFIP.detectar):
            assert inspect.getdoc(obj), f"{obj!r} está sem docstring"
