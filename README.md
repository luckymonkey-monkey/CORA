# CORA · Contextual Response Alignment

*Risk as Expected Response Violation: Conditional Response Models for Contextual Safety Assessment*

A driver glances away for a moment. With a wide following gap, that response may fit the scene. When the lead vehicle is braking and the gap is closing, the same glance can signal risk. CORA uses the road ahead to predict a range of plausible driver responses, then scores the response observed in the cabin.

![Three paired road and cabin views. A brief glance fits a wide gap. When the gap closes, looking forward and braking fits the scene, while glancing away departs from it.](assets/road-response-examples.png)

## How CORA estimates risk

1. **Predict a reference from the road.** Exterior observations and vehicle state up to time *t* determine a four-component Gaussian mixture over 43 driver-monitoring features. Several responses can be plausible in the same scene.
2. **Score the observed response.** The synchronized cabin frame supplies a vector *y* that includes gaze, eye state and fatigue cues. Its negative log-likelihood under the road-conditioned distribution, **A = −log q(y | x)**, measures how unexpected the response is.
3. **Estimate collision risk.** The model combines road evidence and mismatch evidence in the risk logit **f(x) + g(A)**. The cabin observation reaches this prediction through the mismatch score.

![CORA and CORA-Lite architectures. The road branch predicts expected responses, the cabin branch supplies the observed response, and their mismatch contributes to the risk estimate.](assets/cora-architecture.png)

**CORA** uses Qwen3.6-27B with a vision encoder. **CORA-Lite** uses ResNet-50 features and a causal GRU. Both evaluate the driver against a reference predicted from the road.

## Results

| Task | Metric | CORA | CORA-Lite |
| --- | --- | ---: | ---: |
| DAAD-X · driving maneuver recognition | Accuracy | **87.16%** | 80.41% |
| AIDE · driver emotion, driver behavior, traffic context and vehicle behavior | Mean accuracy across four tasks | **94.39%** | 93.56% |
| Internal collision dataset · collision-window prediction | Average precision (AP) | **0.844** | 0.731 |

On the internal collision dataset, CORA reached **0.806 AP** on held-out drivers and **0.759 AP** on held-out collection domains. Qwen direct fusion scored 0.785 and 0.742 on the same splits.

**What did the mismatch capture?** In independently annotated high-demand scenes, collision incidence was **25.2%** with an inadequate driver response and **8.6%** with an adequate response. In low-demand scenes, the corresponding rates were **3.4%** and **2.1%**.

## Train a maneuver-recognition head

The feature CLI trains a seven-class maneuver classifier on paired road and cabin features. Its road and cabin branches estimate expected and observed gaze across 15 classes. Their agreement adjusts the maneuver logits.

```bash
python -m pip install -e .
python -m cora.cli train --train train.npz --val val.npz --output outputs/run
python -m cora.cli infer --checkpoint outputs/run/best.pt --data test.npz --output predictions.npz
```

| NPZ field | Format |
| --- | --- |
| `road`, `cabin` | Paired float arrays with the same shape `[N, T, D]` |
| `ids` | One unique string per example. Use disjoint IDs for training and validation. |
| `labels`, `gaze` | Training and validation targets. Maneuver labels range from 0 to 6 and gaze labels from 0 to 14. |

Inference writes the sample IDs, class probabilities and predicted classes to `predictions.npz`. Use `--family native` for the 41-token readout (8 time bins × 5 region tokens, plus one terminal token), or `--direct-fusion` to run the fusion control.

[Raw-video training, LoRA and full-parameter experiments](reference/README.md) · [AIDE four-view head](cora/aide.py) · [Temporal metrics and paired bootstrap](cora_evaluation_tools/)
