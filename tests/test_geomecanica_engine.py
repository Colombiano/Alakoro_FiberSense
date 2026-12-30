"""
Alakoro FiberSense — Testes da Fase 8 (geomecânica KGD no motor de inferência)
Phase 8 Tests (KGD geomechanics in the inference engine)

Cobertura:
- GeomecModelRule (20ª regra canônica): evento `hydraulic_fracture_growth`
  com L(t_f) [m], p̄(t_f) → MPa, w_max(t_f) → mm e regime ("tenacidade" |
  "viscosidade"), confidence fixa 0.7 e severity "Medium" (molde FIPRule);
- Regressão: sem o kwarg `geomec`, o comportamento é idêntico ao pré-Fase 8
  (regra silenciosa, nenhum evento geomecânico);
- Regime "viscosidade": L maior que no regime de tenacidade;
- Validações PT do dict `geomec` (chave ausente, regime desconhecido,
  n_passos < 50) — e o caminho C++ (quirk 21: corrotina não propaga exceção)
  silencia sem terminar o processo quando parâmetros inválidos chegam ao
  backend;
- Ontologia: triplas RDF dos campos, ausência de evento sem `geomec` e
  `_EVENT_CLASS_MAP` com 20 entradas;
- Coexistência: evento geomecânico coexiste com os eventos CL-09
  (`frac_morphology`) a partir do mesmo `infer`;
- `infer_events` (helper de alto nível) também aceita `geomec=`.
"""

import math

import numpy as np
import pytest

import alakoro_core
from alakoro.ontology import (
    HydraulicFractureGrowthEvent,
    InferenceEngine,
    OntologyModel,
    infer_events,
)
from alakoro.ontology.core import ALAKORO
from alakoro.ontology.inference_engine import _EVENT_CLASS_MAP
from alakoro.ontology.events import FractureMorphologyEvent

# Parâmetros determinísticos da Fase 8 (unidades SI).
GEOMEC_BASE = {
    "e_pascal": 20e9,
    "poisson": 0.20,
    "k1c_pam_sqrt": 1.5e6,
    "viscosidade_pa_s": 0.002,
    "vazao_m3_s": 0.05,
    "altura_m": 30.0,
    "tempo_total_s": 1800.0,
    "n_passos": 600,
    "n_x": 128,
}


def _dts():
    return np.zeros((10, 100), dtype=np.float64)


def _geomec_evento(engine=None, **geomec_kwargs):
    """Executa infer com geomec e devolve o HydraulicFractureGrowthEvent."""
    engine = engine or InferenceEngine()
    geomec = dict(GEOMEC_BASE)
    geomec.update(geomec_kwargs)
    eventos = engine.infer(
        _dts(), sampling_rate_hz=1000.0, depth_step_m=1.0, geomec=geomec)
    geo = [e for e in eventos if isinstance(e, HydraulicFractureGrowthEvent)]
    assert len(geo) == 1, f"esperado 1 evento geomecânico, obtido {len(geo)}"
    return geo[0]


# =============================================================================
# GeomecModelRule — evento aditivo da Fase 8
# =============================================================================

class TestGeomecModelRule:
    def test_evento_hydraulic_fracture_growth_regime_tenacidade(self):
        evento = _geomec_evento()
        assert evento.event_type == "hydraulic_fracture_growth"
        assert evento.regime == "tenacidade"
        # Half-length terminal do vértice K: L = [q·E′·t/(2√π·H·K_IC)]^{2/3}.
        assert evento.frac_half_length_m == pytest.approx(325.6, abs=2.0)
        assert evento.frac_net_pressure_mpa > 0.0
        assert evento.frac_max_width_mm > 0.0
        # Contrato fixo documentado: modelo determinístico, sem incerteza MVP.
        assert evento.confidence == pytest.approx(0.7)
        assert evento.severity == "Medium"
        # Evento de poço inteiro (padrão FIPRule): sem profundidade associada.
        assert evento.depth_md is None
        assert evento.recommendation

    def test_conversoes_de_unidade_pa_para_mpa_e_m_para_mm(self):
        """Campos da ontologia conferem com o binding C++ bruto (Pa, m)."""
        evento = _geomec_evento()
        bruto = alakoro_core.propaga_kgd_d(GEOMEC_BASE, "tenacidade", "nenhum")
        p_pa = float(bruto["pressao_net_pa"][-1])
        w_m = float(bruto["abertura_max_m"][-1])
        l_m = float(bruto["comprimento_m"][-1])
        assert evento.frac_net_pressure_mpa == pytest.approx(p_pa * 1e-6, rel=1e-12)
        assert evento.frac_max_width_mm == pytest.approx(w_m * 1e3, rel=1e-12)
        assert evento.frac_half_length_m == pytest.approx(l_m, rel=1e-12)

    def test_geomec_none_regressao_sem_evento(self):
        """Padrão retrocompatível: sem geomec, nenhum evento geomecânico."""
        engine = InferenceEngine()
        eventos = engine.infer(_dts(), sampling_rate_hz=1000.0, depth_step_m=1.0)
        assert all(not isinstance(e, HydraulicFractureGrowthEvent) for e in eventos)
        assert all(e.event_type != "hydraulic_fracture_growth" for e in eventos)

    def test_regime_viscosidade_l_maior_que_tenacidade(self):
        evento_k = _geomec_evento()
        evento_m = _geomec_evento(regime="viscosidade")
        assert evento_m.regime == "viscosidade"
        assert evento_m.frac_half_length_m > evento_k.frac_half_length_m
        assert evento_m.frac_net_pressure_mpa > 0.0

    def test_backend_direto_nao_termina_com_parametros_invalidos(self):
        """Quirk 21: a corrotina não propaga exceção — parâmetros inválidos
        (n_passos < 50) silenciam a regra dentro do infer, sem terminate.

        O dict passa pela validação do binding (tipos/chaves), mas o guard
        n_passos >= 50 só existe no núcleo; a GeomecModelRule captura a
        exceção e co_return — o processo segue vivo e sem evento geomecânico.
        """
        engine = InferenceEngine()
        meta = alakoro_core.InferenceMetadata()
        meta.sampling_rate_hz = 1000.0
        meta.depth_step_m = 1.0
        geomec_invalido = dict(GEOMEC_BASE, n_passos=10)
        resultados = engine._engine.infer(
            _dts(), None, meta, geomec=geomec_invalido)
        assert all(r.event_type != "hydraulic_fracture_growth"
                   for r in resultados)


# =============================================================================
# Validações PT do dict geomec (wrapper Python)
# =============================================================================

class TestValidacaoGeomec:
    @pytest.mark.parametrize(
        "geomec, match",
        [
            ({k: v for k, v in GEOMEC_BASE.items() if k != "e_pascal"},
             "e_pascal"),                                   # chave ausente
            (dict(GEOMEC_BASE, regime="banana"), "regime"),  # regime desconhecido
            (dict(GEOMEC_BASE, n_passos=10), "n_passos"),    # n_passos < 50
            (dict(GEOMEC_BASE, n_x=32), "n_x"),              # n_x < 64
            (dict(GEOMEC_BASE, e_pascal="20e9"), "e_pascal"),  # tipo errado
            (dict(GEOMEC_BASE, vazao_m3_s=float("nan")), "finito"),
            (dict(GEOMEC_BASE, poisson=0.6), None),          # passa no wrapper;
                                                             # regra silencia
        ],
    )
    def test_dicts_malformados(self, geomec, match):
        engine = InferenceEngine()
        if match is None:
            # poisson=0.6 é rejeitado pelo núcleo (ν ∈ [0, 0.5)); a regra é
            # silenciosa dentro da corrotina (quirk 21) → nenhum evento,
            # nunca terminate.
            eventos = engine.infer(
                _dts(), sampling_rate_hz=1000.0, geomec=geomec)
            assert all(not isinstance(e, HydraulicFractureGrowthEvent)
                       for e in eventos)
            return
        with pytest.raises(ValueError, match=match):
            engine.infer(_dts(), sampling_rate_hz=1000.0, geomec=geomec)

    def test_geomec_nao_dict(self):
        engine = InferenceEngine()
        with pytest.raises(ValueError, match="dict"):
            engine.infer(_dts(), sampling_rate_hz=1000.0, geomec=[("e_pascal", 1.0)])


# =============================================================================
# Ontologia RDF
# =============================================================================

class TestOntologiaGeomec:
    def test_event_class_map_tem_20_entradas(self):
        assert len(_EVENT_CLASS_MAP) == 20
        assert _EVENT_CLASS_MAP["hydraulic_fracture_growth"] is \
            HydraulicFractureGrowthEvent

    def test_triplas_rdf_com_campos(self):
        evento = _geomec_evento()
        model = OntologyModel()
        model.add(evento)
        grafo = model.graph

        def _valor(predicado):
            objetos = list(grafo.objects(evento.uri, predicado))
            assert len(objetos) == 1, f"tripla {predicado} ausente ou duplicada"
            return objetos[0]

        assert math.isclose(
            float(_valor(ALAKORO.hasFracHalfLengthM)),
            evento.frac_half_length_m, rel_tol=1e-6)
        assert math.isclose(
            float(_valor(ALAKORO.hasFracNetPressureMpa)),
            evento.frac_net_pressure_mpa, rel_tol=1e-6)
        assert math.isclose(
            float(_valor(ALAKORO.hasFracMaxWidthMm)),
            evento.frac_max_width_mm, rel_tol=1e-6)
        assert str(_valor(ALAKORO.hasFracRegime)) == "tenacidade"
        # Evento registrado como classe OWL própria (Fase 8).
        from rdflib import RDF, OWL
        assert (ALAKORO.HydraulicFractureGrowthEvent, RDF.type, OWL.Class) in grafo

    def test_sem_geomec_sem_evento(self):
        engine = InferenceEngine()
        eventos = engine.infer(_dts(), sampling_rate_hz=1000.0, depth_step_m=1.0)
        assert not any(isinstance(e, HydraulicFractureGrowthEvent) for e in eventos)


# =============================================================================
# Coexistência com CL-09 (strain) e helper infer_events
# =============================================================================

# Grade sintética enxuta e determinística (molde tests/test_fracture_morphology_cpp).
_FS = 10.0
_DT = 1.0 / _FS
_N_T = 140
_N_Z = 80
_Z = np.arange(_N_Z, dtype=np.float64)
_T = np.arange(_N_T, dtype=np.float64) * _DT


def _strain_heart(t_hit=8.0, z_hit=40.0, vel=4.0, amp=0.5, duracao=5.0,
                  seed=11):
    """Dois lóbulos gaussianos convergindo (padrão 'heart_shape', CL-09)."""
    rate = np.zeros((_N_T, _N_Z), dtype=np.float64)
    t_ini = t_hit - duracao
    for it in range(int(round(t_ini * _FS)), int(round(t_hit * _FS)) + 1):
        t = _T[it]
        z_sup = z_hit - vel * (t_hit - t)
        z_inf = z_hit + vel * (t_hit - t)
        rate[it] = amp * (
            np.exp(-0.5 * ((_Z - z_sup) / 0.8) ** 2)
            + np.exp(-0.5 * ((_Z - z_inf) / 0.8) ** 2)
        )
    rate[30:120, 38:43] += 0.15  # banda persistente (convergence_band)
    rng = np.random.default_rng(seed)
    return np.cumsum(rate, axis=0) * _DT + rng.normal(0.0, 0.001, rate.shape)


class TestCoexistenciaGeomecCl09:
    def test_geomec_coexiste_com_frac_morphology(self):
        strain = _strain_heart()
        dts = np.zeros_like(strain)
        engine = InferenceEngine()
        eventos = engine.infer(
            dts, sampling_rate_hz=_FS, depth_step_m=1.0, strain=strain,
            geomec=dict(GEOMEC_BASE))
        tipos = {e.event_type for e in eventos}
        # CL-09 presente no mesmo infer:
        assert "frac_morphology" in tipos
        morfologia = [e for e in eventos
                      if isinstance(e, FractureMorphologyEvent)]
        assert morfologia and all(e.morphology != "none" for e in morfologia)
        # Fase 8 presente e intacta:
        geo = [e for e in eventos
               if isinstance(e, HydraulicFractureGrowthEvent)]
        assert len(geo) == 1
        assert geo[0].regime == "tenacidade"
        assert geo[0].frac_half_length_m == pytest.approx(325.6, abs=2.0)

    def test_infer_events_aceita_geomec(self):
        eventos = infer_events(
            _dts(), sampling_rate_hz=1000.0, depth_step_m=1.0,
            geomec=dict(GEOMEC_BASE))
        geo = [e for e in eventos if isinstance(e, HydraulicFractureGrowthEvent)]
        assert len(geo) == 1
        assert geo[0].regime == "tenacidade"
