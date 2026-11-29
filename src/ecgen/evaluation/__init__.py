"""
Evaluation of generated ECGs.

Real-vs-generated metrics (distribution, fidelity, spectral, rhythm, privacy)
are computed by `ECGEN-Eval <https://vajira.info/ECGEN-Eval/>`_ through
:func:`evaluate`. This package adds the checks that need the model's
conditions, masks or lead layout: heart-rate and label adherence, TSTR, masked
reconstruction, lead consistency and train-set memorisation.
"""

from ecgen.evaluation.classifier import (
    ResNet1dClassifier,
    fit_classifier,
    label_adherence,
    label_metrics,
    predict,
    tstr,
)
from ecgen.evaluation.measure import adherence, detect_r_peaks, heart_rate
from ecgen.evaluation.metrics import (
    einthoven_residual,
    inter_lead_correlation_error,
    memorization_ratio,
    nearest_neighbour_distances,
    reconstruction_metrics,
)
from ecgen.evaluation.suite import (
    DEFAULT_METRICS,
    available_metrics,
    evaluate,
    resolve_metrics,
    summarize,
)

__all__ = [
    "DEFAULT_METRICS",
    "ResNet1dClassifier",
    "adherence",
    "available_metrics",
    "detect_r_peaks",
    "einthoven_residual",
    "evaluate",
    "fit_classifier",
    "heart_rate",
    "inter_lead_correlation_error",
    "label_adherence",
    "label_metrics",
    "memorization_ratio",
    "nearest_neighbour_distances",
    "predict",
    "reconstruction_metrics",
    "resolve_metrics",
    "summarize",
    "tstr",
]
