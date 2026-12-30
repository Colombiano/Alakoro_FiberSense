"""
Testes da Fase 11 — Benchmarks de campo (alakoro.benchmarks + notebooks).

Fecha o achado H-03 da auditoria técnica (`docs/technical_audit_das_dts_dss.md`):
"nenhum notebook/caso de campo". Cobre:

- o módulo `alakoro/benchmarks/casos_campo.py` (5 casos canônicos,
  `obtem_caso` válido/inválido, `gera_caso` determinístico);
- a execução real dos 5 notebooks `docs/benchmark_*.ipynb` via nbclient
  (kernel python3, timeout 300 s), um teste por notebook para falhas legíveis.
"""
from pathlib import Path

import numpy as np
import pytest

from alakoro.benchmarks import (
    SEMENTE_PADRAO,
    CasoCampo,
    FaseSurvey,
    GeradorConfig,
    gera_caso,
    lista_casos,
    obtem_caso,
)
from alakoro.simulation.signature_generator import (
    AcquisitionConfig,
    SignatureGenerator,
    WellGeometry,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = [
    "benchmark_culzean.ipynb",
    "benchmark_white_tiger.ipynb",
    "benchmark_neuquen.ipynb",
    "benchmark_trident.ipynb",
    "benchmark_montney.ipynb",
]

NOMES_ESPERADOS = {"culzean", "white_tiger", "neuquen", "trident", "montney"}


# ── Módulo de casos ──────────────────────────────────────────────────────

def test_lista_casos_tem_os_cinco_casos():
    casos = lista_casos()
    assert len(casos) == 5
    assert {c.nome for c in casos} == NOMES_ESPERADOS
    assert all(isinstance(c, CasoCampo) for c in casos)


def test_casos_campos_obrigatorios_preenchidos():
    for caso in lista_casos():
        assert caso.nome and caso.campo and caso.pais
        assert len(caso.contexto_pt) > 20 and len(caso.contexto_en) > 20
        assert caso.referencia_spe
        assert len(caso.notas_pt) > 20
        assert isinstance(caso.well, WellGeometry)
        assert isinstance(caso.acq, AcquisitionConfig)
        assert caso.well.depth_bottom > caso.well.depth_top > 0
        assert caso.well.n_channels >= 100
        assert caso.acq.duration_s > 0 and caso.acq.trace_interval_s > 0
        assert caso.acq.n_time_samples >= 10
        assert len(caso.fases) >= 2
        assert all(isinstance(f, FaseSurvey) and f.nome for f in caso.fases)
        assert len(caso.geradores) >= 2
        assert all(isinstance(g, GeradorConfig) and g.metodo.startswith("generate_")
                   for g in caso.geradores)


def test_geradores_configurados_existem_no_simulador():
    for caso in lista_casos():
        for g in caso.geradores:
            assert hasattr(SignatureGenerator, g.metodo), (
                f"{caso.nome}: {g.metodo} não existe no SignatureGenerator"
            )


def test_obtem_caso_valido():
    for nome in NOMES_ESPERADOS:
        caso = obtem_caso(nome)
        assert isinstance(caso, CasoCampo)
        assert caso.nome == nome
    # normalização: maiúsculas/espaços não devem importar
    assert obtem_caso("  CULZEAN ").nome == "culzean"


def test_obtem_caso_invalido_valueerror_pt():
    with pytest.raises(ValueError) as excinfo:
        obtem_caso("campo_inexistente")
    mensagem = str(excinfo.value)
    assert "campo_inexistente" in mensagem
    for nome in NOMES_ESPERADOS:
        assert nome in mensagem  # mensagem PT lista os nomes válidos


def test_gera_caso_devolve_assinaturas_com_dts_das_e_parameters():
    for caso in lista_casos():
        assinaturas = gera_caso(caso)
        assert len(assinaturas) == len(caso.geradores)
        for sig in assinaturas:
            assert set(("dts", "das", "signature_type", "parameters")) <= set(sig)
            dts = np.asarray(sig["dts"])
            das = np.asarray(sig["das"])
            n_t = caso.acq.n_time_samples
            assert dts.shape == (n_t, caso.well.n_channels)
            assert das.shape == dts.shape
            assert np.all(np.isfinite(dts))
            assert np.all(np.isfinite(das))
            assert isinstance(sig["parameters"], dict)


def test_gera_caso_deterministico_seed_fixa():
    for caso in lista_casos():
        a = gera_caso(caso)
        b = gera_caso(caso)
        assert len(a) == len(b)
        for sig_a, sig_b in zip(a, b):
            assert np.array_equal(sig_a["dts"], sig_b["dts"])
            assert np.array_equal(sig_a["das"], sig_b["das"])
            assert sig_a["signature_type"] is sig_b["signature_type"]


def test_gera_caso_rejeita_tipo_invalido():
    with pytest.raises(TypeError):
        gera_caso("culzean")


# ── Execução real dos notebooks via nbclient ─────────────────────────────

def _executa_notebook(nome: str) -> None:
    """Executa um notebook de ponta a ponta com nbclient (kernel python3)."""
    nbclient = pytest.importorskip("nbclient")
    nbformat = pytest.importorskip("nbformat")

    caminho = REPO_ROOT / "docs" / nome
    assert caminho.is_file(), f"notebook não encontrado: {caminho}"
    notebook = nbformat.read(str(caminho), as_version=4)
    client = nbclient.NotebookClient(
        notebook,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(REPO_ROOT)}},
    )
    client.execute()


@pytest.mark.parametrize("nome", NOTEBOOKS, ids=[n.replace(".ipynb", "") for n in NOTEBOOKS])
def test_notebook_executa(nome):
    _executa_notebook(nome)
