# Implementation map

This directory contains experiment-specific model and training implementations.
Setup requires local data manifests, pretrained weights, checkpoint receipts and
module wiring for `baseline_entry`, `legacy_ddp` and dynamically loaded modules.
Replace `/path/to/local-resource` with your resource paths and regenerate the
corresponding checksum receipts.

| Experiment directory | Implementation |
| --- | --- |
| `daadx_resnet_e2e_20261103_v1` | Matched ResNet-50 end-to-end direct fusion / CORA; frozen controls |
| `daadx_available_20261029_v1` | Frozen feature-head training, scope and I3D controls |
| `daadx_native_e2e_20261102_v1` | Full native-video Qwen + vision/language LoRA + semantic CORA head |
| `daadx_native_video_20261102_v1` | Native token extraction and readout/query heads |
| `daadx_official_20261028` | Full temporal VLM encoder interface |
| `daadx_native_distributed_20261102_v1` | Distributed training and real-member accounting |
| `daadx_native_motion_20261103_v1` | Native temporal Qwen + frozen same-frame I3D, shared warm head |
| `daadx_native_motion_distributed_20261103_v1` | Distributed matched direct / motion-cross training |
| `daadx_pro_half_test_20261109_v1` | LoRA and frozen-head fitting: 994 train + 74 test samples; stopping monitored on 148 test samples |
| `daadx_fullparam_20261109_v2` | FSDP full-task-parameter training; plain/motion variants inherit their training populations and test-monitor rules |
| `daadx_motion_trainonly_stop80_20261109_v1` | 994 training samples; stopping monitored on 148 test samples |

`models/`, `train_unified.py` and `infer_rich.py` provide risk/response model,
training and structured-inference implementations. Supply dataset adapters and
configuration files matching their input schemas.

The root `cora` package provides the feature-head CLI. Raw-video integrations
add architecture-specific Transformers, PEFT, torchvision and distributed-runtime
dependencies.
