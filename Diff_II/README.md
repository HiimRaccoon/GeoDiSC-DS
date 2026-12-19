# Diff-II benchmark on GeoGuessr

These documents describe a proposed independent benchmark. The design and adaptations await user approval. Publishing these drafts does not authorize implementation or job submission.

Read in this order.

1. [spec.md](spec.md) defines the pipeline, data boundaries, classifier protocol and evaluation.
2. [plan.md](plan.md) lists source references, proposed hyperparameters, adaptations and aggregate class counts.
3. [classes.csv](classes.csv) records all 124 classes, split counts, eligible pairs and synthetic budgets.
4. [tasks.md](tasks.md) lists implementation dependencies and verification work after approval.

The benchmark uses the existing frozen split. Diff-II augmentation is limited to classes with 2 <= n_train < 20. The proposed budget is 840 images across 21 classes. Singleton train classes receive no Diff-II synthetic images.

This folder hosts benchmark documentation within the GeoDiSC-DS repository. The proposed Diff-II runtime, configuration, environment and outputs remain independent of existing experiment pipelines.

Open design choices include 896x384 diffusion geometry, local suffix summarization, joint concept learning over 124 classes and the source-code interpretation of the long-tail denoising prompt schedule. These are proposals requiring review.

The class counts were read from the existing split on 19 December 2026. They are descriptive metadata. Training and generation must use verified train-only manifests. The CSV contains counts, not source image paths or credentials.

No experiment code, generated images, checkpoints, deployment configuration or credentials are included.
