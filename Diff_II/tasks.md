# Diff-II implementation and execution ledger

User approval on 19 December 2026 covers the full configuration and production execution through three classifier seeds. Gaussian generation for every n_train=1 class supersedes the earlier exclusion. No pilot, dedicated GPU smoke test, overfit analysis or additional benchmark run.

- [x] T01 Update README, spec, plan, per-class policy and task ledger to 916 synthetic and 42,407 train images.
- [x] T02 Implement independent frozen-input preparation and train-only concept/generation readers.
- [x] T03 Implement joint 124-token TI and rank-10 shared U-Net LoRA with checkpoint resume.
- [x] T04 Implement train-only BLIP captions and local suffix summary.
- [x] T05 Implement 210 DDIM inversions, distinct same-country Circle Interpolation and Gaussian generation for all 19 train-singleton classes.
- [x] T06 Correct embedding restoration and pixel postprocessing.
- [x] T07 Vendor fixed classifier training core and geometry, reuse initialization states and implement three-seed evaluation/aggregation.
- [x] T08 Implement idempotent Slurm graph submission with per-stage receipts and matching inference dependencies.
- [x] T09 Pass focused local CPU tests for both upstream corrections, budget, Circle, LoRA and support-aware group metrics. Eight tests passed.
- [x] T10 Deploy isolated source/environment, pass target-runtime tests and submit the production graph. See execution.md for all nine job IDs and source binding.
- [ ] T11 Complete concept, caption, inversion, generation and pool stages with 916 synthetic and 42,407 training images.
- [ ] T12 Complete train/evaluate for 42,123,2026 and publish evaluation locks.
- [ ] T13 Publish per-seed and mean ± sample SD results, frequency subgroups and observed compute cost.

A checked implementation task establishes source implementation and the listed tests. It does not establish real-provider completion or classifier results. Job IDs and current observed state belong in execution.md after submission.
