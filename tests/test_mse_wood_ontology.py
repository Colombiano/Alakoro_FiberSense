"""
Alakoro FiberSense — Testes da Ontologia MSE de Madeira e Dano Modal Estendido
MSE Wood Ontology and Extended Modal Damage Tests

Valida a hierarquia RDF de elementos de madeira em igrejas coloniais, o
round-trip Turtle (serialização/leitura) com campos completos e padrão, o
registro das novas propriedades/eventos no schema e a retrocompatibilidade
de DanoModalEvento.
"""

from datetime import datetime

import pytest
from rdflib import Graph, Literal, RDF, RDFS, XSD
from rdflib.namespace import OWL

from alakoro.ontology import (
    ALAKORO,
    DanoModalEvento,
    EdificioEclesiastico,
    ElementoEstrutural,
    Madeira,
    MadeiraConifera,
    MadeiraTropicalDensa,
    OntologyModel,
)


@pytest.fixture
def model():
    return OntologyModel()


def _round_trip_turtle(model: OntologyModel) -> Graph:
    """Serializa o modelo em Turtle e relê em um novo grafo RDF."""
    ttl = model.to_turtle()
    grafo = Graph()
    grafo.parse(data=ttl, format="turtle")
    return grafo


class TestHierarquiaMadeira:
    """Hierarquia de classes e registro de propriedades/eventos no schema."""

    def test_subclasses_diretas_no_schema(self, model):
        assert (ALAKORO.Madeira, RDF.type, OWL.Class) in model.graph
        assert (ALAKORO.MadeiraConifera, RDF.type, OWL.Class) in model.graph
        assert (ALAKORO.MadeiraTropicalDensa, RDF.type, OWL.Class) in model.graph

        assert (ALAKORO.Madeira, RDFS.subClassOf, ALAKORO.ElementoEstrutural) in model.graph
        assert (ALAKORO.MadeiraConifera, RDFS.subClassOf, ALAKORO.Madeira) in model.graph
        assert (ALAKORO.MadeiraTropicalDensa, RDFS.subClassOf, ALAKORO.Madeira) in model.graph

    def test_subclasse_transitiva_de_elemento_estrutural(self, model):
        subclasse = model.graph.transitive_subjects(RDFS.subClassOf, ALAKORO.ElementoEstrutural)
        assert ALAKORO.Madeira in subclasse
        assert ALAKORO.MadeiraConifera in subclasse
        assert ALAKORO.MadeiraTropicalDensa in subclasse

    def test_hierarquia_consultavel_via_sparql(self, model):
        consulta = """
        PREFIX alakoro: <https://alakoro.fibersense/ontology#>
        PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
        SELECT ?classe WHERE {
            ?classe rdfs:subClassOf+ alakoro:ElementoEstrutural .
        }
        """
        encontradas = {linha[0] for linha in model.query(consulta)}
        assert ALAKORO.Madeira in encontradas
        assert ALAKORO.MadeiraConifera in encontradas
        assert ALAKORO.MadeiraTropicalDensa in encontradas

    def test_novas_propriedades_registradas_com_dominio_e_alcance(self, model):
        esperadas = {
            ALAKORO.hasEspecieMadeira: XSD.string,
            ALAKORO.hasOrientacaoFibra: XSD.string,
            ALAKORO.hasUmidadeRelativaPct: XSD.float,
            ALAKORO.hasCoefHigroscopicoUeRh: XSD.float,
            ALAKORO.hasSnrPicoDb: XSD.float,
            ALAKORO.hasFwhmHz: XSD.float,
            ALAKORO.hasPosicaoM: XSD.float,
        }
        for propriedade, alcance in esperadas.items():
            assert (propriedade, RDF.type, OWL.DatatypeProperty) in model.graph
            assert (propriedade, RDFS.domain, ALAKORO.Entity) in model.graph
            assert (propriedade, RDFS.range, alcance) in model.graph

    def test_eventos_mse_registrados_sem_duplicar_rotulos(self, model):
        eventos = [
            ALAKORO.PropagacaoFissuraEvento,
            ALAKORO.AberturaFissuraTermicaEvento,
            ALAKORO.EventoAcusticoFissura,
            ALAKORO.AnomaliaTermicaEvento,
            ALAKORO.DanoModalEvento,
            ALAKORO.RecalqueEvento,
        ]
        for evento in eventos:
            assert (evento, RDF.type, OWL.Class) in model.graph
            rotulos = list(model.graph.objects(evento, RDFS.label))
            assert len(rotulos) == 2
            assert {rotulo.language for rotulo in rotulos} == {"pt", "en"}


class TestEstruturasMadeira:
    """Instanciação, material padrão e round-trip Turtle das classes de madeira."""

    def test_material_padrao_e_sobrescrita_explicita(self):
        assert MadeiraConifera().material == "madeira_conifera"
        assert MadeiraTropicalDensa().material == "madeira_tropical"
        assert Madeira().material is None
        assert MadeiraConifera(material="pinho_tratado").material == "pinho_tratado"
        assert MadeiraTropicalDensa(material="ipe_roxo").material == "ipe_roxo"

    def test_hierarquia_python(self):
        assert issubclass(Madeira, ElementoEstrutural)
        assert issubclass(MadeiraConifera, Madeira)
        assert issubclass(MadeiraTropicalDensa, Madeira)

    def test_round_trip_tropical_densa_todos_os_campos(self, model):
        igreja = EdificioEclesiastico(
            identifier="Igreja-Colonial-01",
            name="Igreja de Nossa Senhora do Rosário",
            localizacao="Ouro Preto, Mariana/MG",
            ano_construcao=1760,
        )
        viga = MadeiraTropicalDensa(
            identifier="Viga-Madeira-01",
            name="Viga do Forro da Nave",
            description="Viga mestra da cobertura em madeira tropical",
            data_ultima_inspecao=datetime(2026, 4, 12, 14, 30, 0),
            especie="maçaranduba",
            orientacao_fibra="tangencial",
            umidade_referencia_pct=14.5,
            coef_higroscopico_ue_rh=180.0,
        )
        igreja.add_elemento(viga)
        model.add(igreja)

        grafo = _round_trip_turtle(model)
        uri = ALAKORO["Viga-Madeira-01"]

        assert (uri, RDF.type, ALAKORO.MadeiraTropicalDensa) in grafo
        assert (uri, ALAKORO.hasMaterial, Literal("madeira_tropical")) in grafo
        assert (uri, ALAKORO.hasEspecieMadeira, Literal("maçaranduba")) in grafo
        assert (uri, ALAKORO.hasOrientacaoFibra, Literal("tangencial")) in grafo
        assert (uri, ALAKORO.hasUmidadeRelativaPct, Literal(14.5, datatype=XSD.float)) in grafo
        assert (uri, ALAKORO.hasCoefHigroscopicoUeRh, Literal(180.0, datatype=XSD.float)) in grafo
        assert (uri, ALAKORO.hasDataUltimaInspecao,
                Literal("2026-04-12T14:30:00", datatype=XSD.dateTime)) in grafo
        assert (ALAKORO["Igreja-Colonial-01"], ALAKORO.hasElemento, uri) in grafo
        assert (uri, ALAKORO.isElementoOf, ALAKORO["Igreja-Colonial-01"]) in grafo

    def test_round_trip_conifera_campos_default_sem_triplas_none(self, model):
        viga = MadeiraConifera(identifier="Viga-Conifera-Default", especie="pinho")
        model.add(viga)

        assert viga.orientacao_fibra == "longitudinal"
        assert viga.umidade_referencia_pct is None
        assert viga.coef_higroscopico_ue_rh is None

        grafo = _round_trip_turtle(model)
        uri = ALAKORO["Viga-Conifera-Default"]

        assert (uri, RDF.type, ALAKORO.MadeiraConifera) in grafo
        assert (uri, ALAKORO.hasMaterial, Literal("madeira_conifera")) in grafo
        assert (uri, ALAKORO.hasEspecieMadeira, Literal("pinho")) in grafo
        assert (uri, ALAKORO.hasOrientacaoFibra, Literal("longitudinal")) in grafo
        assert (uri, ALAKORO.hasUmidadeRelativaPct, None) not in grafo
        assert (uri, ALAKORO.hasCoefHigroscopicoUeRh, None) not in grafo
        assert (uri, ALAKORO.hasDataUltimaInspecao, None) not in grafo

    def test_round_trip_madeira_base_sem_especie_nem_fibra(self, model):
        elemento = Madeira(identifier="Elemento-Madeira-Base", orientacao_fibra=None)
        model.add(elemento)

        grafo = _round_trip_turtle(model)
        uri = ALAKORO["Elemento-Madeira-Base"]

        assert (uri, RDF.type, ALAKORO.Madeira) in grafo
        assert (uri, ALAKORO.hasMaterial, None) not in grafo
        assert (uri, ALAKORO.hasEspecieMadeira, None) not in grafo
        assert (uri, ALAKORO.hasOrientacaoFibra, None) not in grafo
        assert (uri, ALAKORO.hasUmidadeRelativaPct, None) not in grafo
        assert (uri, ALAKORO.hasCoefHigroscopicoUeRh, None) not in grafo


class TestDanoModalEventoEstendido:
    """Retrocompatibilidade do Turtle legado e novos predicados modais."""

    def test_legado_preserva_conjunto_exato_de_triplas(self):
        evento = DanoModalEvento(
            identifier="Dano-Modal-Legado",
            frequencia_hz=4.25,
            variacao_relativa_pct=-1.8,
            confidence=0.9,
            severity="High",
        )
        assert evento.posicao_m is None
        assert evento.snr_pico_db is None
        assert evento.fwhm_hz is None

        grafo = Graph()
        evento._attach(grafo)
        uri = ALAKORO["Dano-Modal-Legado"]

        esperado = {
            (uri, RDF.type, ALAKORO.DanoModalEvento),
            (uri, ALAKORO.hasIdentifier, Literal("Dano-Modal-Legado")),
            (uri, ALAKORO.hasName, Literal("Dano Modal")),
            (uri, ALAKORO.hasEventType, Literal("ModalDamage")),
            (uri, ALAKORO.hasConfidence, Literal(0.9, datatype=XSD.float)),
            (uri, ALAKORO.hasSeverity, Literal("High")),
            (uri, ALAKORO.hasFrequenciaHz, Literal(4.25, datatype=XSD.float)),
            (uri, ALAKORO.hasVariacaoRelativaPct, Literal(-1.8, datatype=XSD.float)),
        }
        assert set(grafo) == esperado

        ttl = grafo.serialize(format="turtle")
        assert "hasSnrPicoDb" not in ttl
        assert "hasFwhmHz" not in ttl
        assert "hasPosicaoM" not in ttl

    def test_legado_sem_triplas_novas_no_modelo(self, model):
        evento = DanoModalEvento(identifier="Dano-Modal-Sem-Novos", frequencia_hz=3.1)
        model.add(evento)

        assert (evento.uri, ALAKORO.hasPosicaoM, None) not in model.graph
        assert (evento.uri, ALAKORO.hasSnrPicoDb, None) not in model.graph
        assert (evento.uri, ALAKORO.hasFwhmHz, None) not in model.graph
        assert (evento.uri, ALAKORO.hasFrequenciaHz, Literal(3.1, datatype=XSD.float)) in model.graph

    def test_estendido_emite_novos_predicados_no_round_trip(self, model):
        evento = DanoModalEvento(
            identifier="Dano-Modal-Madeira-01",
            frequencia_hz=3.85,
            variacao_relativa_pct=-2.5,
            posicao_m=18.75,
            snr_pico_db=14.2,
            fwhm_hz=0.35,
            confidence=0.88,
        )
        model.add(evento)

        grafo = _round_trip_turtle(model)
        uri = ALAKORO["Dano-Modal-Madeira-01"]

        assert (uri, RDF.type, ALAKORO.DanoModalEvento) in grafo
        assert (uri, ALAKORO.hasEventType, Literal("ModalDamage")) in grafo
        assert (uri, ALAKORO.hasFrequenciaHz, Literal(3.85, datatype=XSD.float)) in grafo
        assert (uri, ALAKORO.hasVariacaoRelativaPct, Literal(-2.5, datatype=XSD.float)) in grafo
        assert (uri, ALAKORO.hasPosicaoM, Literal(18.75, datatype=XSD.float)) in grafo
        assert (uri, ALAKORO.hasSnrPicoDb, Literal(14.2, datatype=XSD.float)) in grafo
        assert (uri, ALAKORO.hasFwhmHz, Literal(0.35, datatype=XSD.float)) in grafo

        assert float(grafo.value(uri, ALAKORO.hasPosicaoM)) == pytest.approx(18.75)
        assert float(grafo.value(uri, ALAKORO.hasSnrPicoDb)) == pytest.approx(14.2)
        assert float(grafo.value(uri, ALAKORO.hasFwhmHz)) == pytest.approx(0.35)

    def test_estendido_parcial_preserva_posicao_posicional_legada(self, model):
        evento = DanoModalEvento(3.6, -1.2, snr_pico_db=9.5)
        model.add(evento)

        assert evento.frequencia_hz == 3.6
        assert evento.variacao_relativa_pct == -1.2
        assert evento.posicao_m is None
        assert evento.snr_pico_db == 9.5
        assert evento.fwhm_hz is None
        assert (evento.uri, ALAKORO.hasPosicaoM, None) not in model.graph
        assert (evento.uri, ALAKORO.hasSnrPicoDb, Literal(9.5, datatype=XSD.float)) in model.graph
        assert (evento.uri, ALAKORO.hasFwhmHz, None) not in model.graph
