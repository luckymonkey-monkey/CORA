# CORA

Training, inference and evaluation code for context-conditioned driver-response
modeling, including CORA-Lite, VLM-based CORA and I3D motion fusion.

## Contents

| Directory | Scope |
| --- | --- |
| `cora/temporal.py` | CORA-Lite temporal head, direct-fusion control and dual gaze auxiliary losses |
| `cora/native_heads.py` | Native VLM token/readout fusion and CORA relation heads |
| `cora/aide.py` | AIDE four-view task head |
| `cora/cli.py` | Portable feature-head training and checkpoint inference |
| `reference/experiments/` | Selected CNN end-to-end, Qwen LoRA, frozen-head, full-parameter FSDP and I3D-motion implementations |
| `reference/models/` | CNN/VLM risk and response modules |
| `cora_evaluation_tools/` | Model-agnostic metrics, temporal evaluation and paired bootstrap utilities |

The `cora` package provides the research heads and a feature-based training and
inference CLI. Raw-video, LoRA, SFT and distributed implementations are organized
under `reference/`.

## Install and run

```bash
python -m pip install -e .
python -m cora.cli train --train train.npz --val val.npz --output outputs/run
python -m cora.cli infer --checkpoint outputs/run/best.pt --data test.npz --output predictions.npz
python -m pip install -e ./cora_evaluation_tools
```

Input NPZ files must contain paired `road` and `cabin` float features of shape
`[N,T,D]` and unique string `ids`. Training and validation additionally require
integer `labels` (7 maneuver classes) and `gaze` (15 auxiliary classes).
Inference needs neither label nor gaze annotations. Optional inference labels
are used only for reporting metrics. NPZ arrays use numeric or string dtypes.

For native heads, use `--family native`: `T=41`, consisting of 8 time bins x
5 region tokens followed by one terminal readout. The temporal head accepts
ordinary frame feature sequences. `--direct-fusion` disables the relation
correction, retaining gaze auxiliary supervision. Head training uses seed 42,
action CE + 0.2 x (expected-gaze CE + observed-gaze CE), AdamW and cosine decay.
Checkpoint selection uses validation Accuracy, then lower validation NLL.
All epoch validation predictions are saved. Checkpoint files store the model
configuration, parameters and epoch.

## Architecture

The road branch predicts a reference gaze distribution; the cabin branch predicts
an observed distribution. Their detached probabilities form difference, absolute
difference, log-ratio, KL and overlap features. A learned gate produces a
zero-initialized residual correction to direct maneuver logits. Gaze supervision
uses 15 semantic classes.

## Raw-video / parameter-update references

See [reference/README.md](reference/README.md) for the source map and setup
requirements. To use these integrations, configure data manifests and local model
paths, replace `/path/to/local-resource`, and resolve the listed runtime imports.
Datasets and pretrained weights are obtained separately.

LoRA targets/ranks, preprocessing and trainable components differ by experiment.
Each implementation defines its settings. Full-parameter task training updates
the task backbone and CORA head, removes the unused vocabulary projection and
keeps the I3D motion branch frozen. Supervision uses class-label losses.

## Data and protocols

The feature CLI uses disjoint training and validation identities, with a separate
inference command for evaluation. DAAD-X integrations use the available
994/285/148 train/validation/test split; 139 missing pairs are excluded.
The reference tree also contains fitting studies using train-plus-test data and
test-monitored stopping. Their training populations and selection rules are
listed in the implementation map.

## Release checks

`SOURCE_MANIFEST.json` records original/export hashes for allowlisted sources.
`SANITIZATION.md` describes exclusions and checks. Synthetic tests verify head
forward/backward, view isolation and feature-based training/inference.
The repository uses the MIT license. External models, datasets and libraries
retain their own licenses.
