import numpy as np

from cora_eval.metrics import (
    calibration_metrics,
    evaluate_scores,
    select_f1_threshold,
    threshold_for_target_far,
)


def test_classification_and_calibration_metrics_are_finite():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.05, 0.20, 0.75, 0.95])
    threshold, validation_f1 = select_f1_threshold(labels, scores)
    result = evaluate_scores(labels, scores, threshold=threshold)

    assert validation_f1 == 1.0
    assert result["ranking"]["average_precision"] == 1.0
    assert result["operating_point"]["recall"] == 1.0
    assert calibration_metrics(labels, scores)["brier"] < 0.05


def test_far_threshold_respects_tied_negative_scores():
    labels = np.array([0, 0, 0, 0, 1])
    scores = np.array([0.8, 0.8, 0.2, 0.1, 0.9])
    threshold = threshold_for_target_far(scores, labels, target_far=0.0)

    assert threshold > 0.8
    assert np.mean(scores[labels == 0] >= threshold) == 0.0

