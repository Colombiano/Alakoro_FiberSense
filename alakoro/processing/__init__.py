"""
Módulo de Processamento / Processing Module
"""

from . import calibration, multimodal_alignment
from .dts_inversion import (
    aplica_operador_g,
    carrega_config_inversao,
    curva_l,
    inversao_tikhonov,
    invert_thermal_flow_profile,
    modelo_direto_1d,
    monta_operador_g,
)
from .dts_processor import DTSThermalProcessor
from .fracture_signature_detection import (
    FractureSignatureDetector,
    compute_strain_rate,
    fracture_signature_detection,
)
from .edge_reduction import DASReductionPipeline, das_reduction_pipeline
from .hybrid_pipeline import HybridPipeline
from .lfdas_processor import LFDASProcessor
from .fip_detector import DetectorFIP
from .geomecanica import (
    abertura_sneddon,
    carrega_config_geomecanica,
    comprimento_kgd_analitico,
    modulo_plano_deformacao,
    propaga_fratura_kgd,
    valida_kgd,
)

__all__ = [
    'HybridPipeline',
    'LFDASProcessor',
    'DTSThermalProcessor',
    'FractureSignatureDetector',
    'DetectorFIP',
    'compute_strain_rate',
    'fracture_signature_detection',
    'DASReductionPipeline',
    'das_reduction_pipeline',
    'calibration',
    'multimodal_alignment',
    'modelo_direto_1d',
    'monta_operador_g',
    'aplica_operador_g',
    'inversao_tikhonov',
    'curva_l',
    'invert_thermal_flow_profile',
    'carrega_config_inversao',
    'modulo_plano_deformacao',
    'abertura_sneddon',
    'comprimento_kgd_analitico',
    'propaga_fratura_kgd',
    'valida_kgd',
    'carrega_config_geomecanica',
]
