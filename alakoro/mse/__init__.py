"""
Módulo de Monitoramento da Saúde Estrutural (MSE)
Structural Health Monitoring Module

Fibra óptica distribuída (DFOS: DTS/DSS/DAS) aplicada ao monitoramento
da saúde estrutural de edifícios antigos: igrejas históricas, ruínas
coloniais, estruturas de madeira (naves, tesouras, forros e torres) e
patrimônios mistos de alvenaria e madeira.

Distributed fiber optic sensing (DFOS: DTS/DSS/DAS) applied to structural
health monitoring of heritage buildings: historic churches, colonial
ruins, timber structures (naves, trusses, ceilings and towers), and
mixed masonry-timber heritage.

Autor/Author: Luiz Paulo Colombiano
Licença/License: MIT
"""

from .structures import (
    ConfigAquisicaoMSE,
    GeometriaEstrutura,
    TipoAssinaturaMSE,
    TrechoExposicao,
)
from .signatures import (
    GeradorAssinaturasMSE,
    NUCLEO_CPP_ATIVO,
    amplitude_analitica_k,
    defasagem_s,
    delta_penetracao_m,
)
from .inference import MotorInferenciaMSE
from .hygrothermal import DecomposicaoDSS, decompoe_deformacao_dss
from .materials import (
    CATALOGO_MATERIAIS,
    PropriedadesMaterial,
    calcular_strain_higroscopico,
    constroi_serie_ur,
    resolver_material,
)
from .cenarios import (
    aplica_cenario,
    carrega_cenario_lua,
    configura_motor,
    constroi_aquisicao,
    constroi_geometria,
    constroi_motor,
    tabela_para_dict,
)


def __getattr__(name: str):
    """Import lazy do visualizador Qt (não importa PySide6 no `import alakoro.mse`) /
    Lazy import of the Qt viewer (does not import PySide6 on `import alakoro.mse`)."""
    if name == "JanelaVisualizacaoMSE":
        from .viewer import JanelaVisualizacaoMSE

        return JanelaVisualizacaoMSE
    if name == "main_mixed_church":
        from .viewer import main_mixed_church

        return main_mixed_church
    raise AttributeError(f"módulo {__name__!r} não tem atributo {name!r}")


__all__ = [
    "GeradorAssinaturasMSE",
    "ConfigAquisicaoMSE",
    "GeometriaEstrutura",
    "TipoAssinaturaMSE",
    "MotorInferenciaMSE",
    "DecomposicaoDSS",
    "decompoe_deformacao_dss",
    "CATALOGO_MATERIAIS",
    "PropriedadesMaterial",
    "resolver_material",
    "calcular_strain_higroscopico",
    "constroi_serie_ur",
    "TrechoExposicao",
    "JanelaVisualizacaoMSE",
    "main_mixed_church",
    "NUCLEO_CPP_ATIVO",
    "carrega_cenario_lua",
    "aplica_cenario",
    "tabela_para_dict",
    "constroi_geometria",
    "constroi_aquisicao",
    "constroi_motor",
    "configura_motor",
    "delta_penetracao_m",
    "amplitude_analitica_k",
    "defasagem_s",
]
