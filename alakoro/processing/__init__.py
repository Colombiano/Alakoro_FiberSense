"""
Módulo de Processamento / Processing Module
"""

from . import calibration, multimodal_alignment
from .dts_processor import DTSThermalProcessor
from .fracture_signature_detection import (
    FractureSignatureDetector,
    compute_strain_rate,
    fracture_signature_detection,
)
from .edge_reduction import DASReductionPipeline, das_reduction_pipeline
from .hybrid_pipeline import HybridPipeline
from .lfdas_processor import LFDASProcessor

__all__ = [
    'HybridPipeline',
    'LFDASProcessor',
    'DTSThermalProcessor',
    'FractureSignatureDetector',
    'compute_strain_rate',
    'fracture_signature_detection',
    'DASReductionPipeline',
    'das_reduction_pipeline',
    'calibration',
    'multimodal_alignment',
]
