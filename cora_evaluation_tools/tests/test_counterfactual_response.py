import pandas as pd

from cora_eval.counterfactual import (
    factorial_interaction,
    paired_intervention_summary,
)
from cora_eval.response_fidelity import evaluate_response_fidelity


def test_paired_intervention_and_factorial_interaction():
    interventions = pd.DataFrame(
        {
            "pair_id": [0, 0, 1, 1, 2, 2],
            "condition": [
                "original",
                "alignment_zero",
                "original",
                "alignment_zero",
                "original",
                "alignment_zero",
            ],
            "score": [0.8, 0.5, 0.7, 0.4, 0.6, 0.2],
        }
    )
    summary = paired_intervention_summary(
        interventions, iterations=200, seed=7
    )
    delta = summary["interventions"]["alignment_zero"][
        "mean_intervention_minus_reference"
    ]
    assert delta < 0.0

    factorial = pd.DataFrame(
        {
            "pair_id": list(range(8)),
            "road_demand": [0, 0, 0, 0, 1, 1, 1, 1],
            "response_adequate": [1, 1, 0, 0, 1, 1, 0, 0],
            "outcome": [0, 0, 0, 1, 0, 0, 1, 1],
        }
    )
    result = factorial_interaction(factorial, iterations=200, seed=7)
    assert result["interaction"] > 0.0


def test_response_fidelity_beats_validation_constant():
    rows = []
    for split in ("validation", "test"):
        for sample_id, target in enumerate((0.0, 0.2, 0.8, 1.0)):
            rows.append(
                {
                    "split": split,
                    "sample_id": f"{split}_{sample_id}",
                    "dimension": "gaze",
                    "target": target,
                    "prediction": target + 0.02,
                    "group": "attention",
                }
            )
    result = evaluate_response_fidelity(pd.DataFrame(rows))

    assert result["model_mae"] < result["validation_constant_mae"]
    assert result["skill_vs_validation_constant"] > 0.0

