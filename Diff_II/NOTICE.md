# Source provenance

The independent classifier core is copied from this repository at commit 7843ca0.

- diffii/training_core.py copies training.py through _require_classifier_runtime.
- diffii/images.py copies images.py.
- diffii/metrics.py copies metrics.py.

The repository Apache-2.0 license applies to these copies. New orchestration lives inside Diff_II and imports no parent geobench package. SHA-256 values for source files are recorded in provenance.json.

The Diff-II mathematics and hyperparameters follow Wang and Chen, CVPR 2025, https://arxiv.org/abs/2408.16266 and the supplemental material.

Diff-II source reference is HKUST-LongGroup/Diff-II at 30243b1198126272dbc16015061750f152cb9c59. Concept training references Diff-Mix at a81337b1492bcc7f7a8a61921836e94191a3a0ef. The torch LoRA wrappers implement the rank update directly, without requiring PEFT or modifying shared packages.
