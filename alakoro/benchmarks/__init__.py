"""
Alakoro FiberSense — Benchmarks de Campo / Field Benchmarks

Subpacote com os **casos de campo canônicos** usados pelos notebooks de
benchmark (`docs/benchmark_*.ipynb`). Padroniza, em dataclasses imutáveis
de propósito único, os cinco casos documentados na auditoria técnica
(achado H-03): Culzean (SPE-215512 / SPE-0324-0069-JPT), White Tiger
(SPE-219546-MS), Neuquén (SPE-212919-MS), Trident (SPE-231683-MS) e
Montney (Chen, Leung & van der Baan, 2024).

Os dados são **100 % sintéticos**, gerados pelo `SignatureGenerator` com
parâmetros realistas inspirados nos papers de campo e **escalas reduzidas**
(durações de segundos a poucos minutos, contra as horas dos surveys reais)
para que os notebooks rodem rápido. Quando os dados reais chegarem
(Fase 13), basta trocar a fonte de `gera_caso()` pelos dados do poço — a
estrutura do caso e os notebooks não mudam.

Package holding the **canonical field cases** driving the benchmark
notebooks (`docs/benchmark_*.ipynb`). All data is **100 % synthetic**,
produced by `SignatureGenerator` at reduced scales; swapping in real data
(Phase 13) does not change the notebooks.
"""

from .casos_campo import (
    SEMENTE_PADRAO,
    CasoCampo,
    FaseSurvey,
    GeradorConfig,
    gera_caso,
    lista_casos,
    obtem_caso,
)

__all__ = [
    "SEMENTE_PADRAO",
    "CasoCampo",
    "FaseSurvey",
    "GeradorConfig",
    "gera_caso",
    "lista_casos",
    "obtem_caso",
]
