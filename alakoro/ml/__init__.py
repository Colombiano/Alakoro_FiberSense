"""
Alakoro FiberSense — Módulo de Machine Learning
"""

from .api import load_model_for_inference, predict_event, predict_flow, predict_segmentation
from .bridge import MLOntoBridge
from .data import DASDataset, split_dataset
from .decoupling import decouple_for_pipeline
from .eval import evaluate_classifier, evaluate_regressor
from .features import DASFeatureExtractor, DTSFeatureExtractor, extract_features_batch
from .models import EventCNN, FlowRegressor, UNet2D
from .physics_guard import GuardaFisica
from .train import Trainer

__all__ = [
    "DASDataset",
    "split_dataset",
    "DASFeatureExtractor",
    "DTSFeatureExtractor",
    "extract_features_batch",
    "decouple_for_pipeline",
    "GuardaFisica",
    "EventCNN",
    "UNet2D",
    "FlowRegressor",
    "Trainer",
    "evaluate_classifier",
    "evaluate_regressor",
    "predict_event",
    "predict_segmentation",
    "predict_flow",
    "load_model_for_inference",
    "MLOntoBridge",
]
