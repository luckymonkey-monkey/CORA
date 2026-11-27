"""Model-agnostic evaluation utilities for CORA prediction exports."""

from .bootstrap import paired_cluster_bootstrap
from .counterfactual import factorial_interaction, paired_intervention_summary
from .io import audit_prediction_table, load_predictions, write_json
from .metrics import (
    calibration_metrics,
    evaluate_scores,
    select_f1_threshold,
    threshold_for_target_far,
)
from .response_fidelity import evaluate_response_fidelity
from .temporal import evaluate_far_constrained_dlt

__all__ = [
    "audit_prediction_table",
    "calibration_metrics",
    "evaluate_far_constrained_dlt",
    "evaluate_response_fidelity",
    "evaluate_scores",
    "factorial_interaction",
    "load_predictions",
    "paired_cluster_bootstrap",
    "paired_intervention_summary",
    "select_f1_threshold",
    "threshold_for_target_far",
    "write_json",
]

__version__ = "0.1.0"

