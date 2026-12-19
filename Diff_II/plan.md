# Approved implementation and production plan

## Sources and fixed settings

- Paper Section 4.2 and algorithm sections at https://arxiv.org/pdf/2408.16266
- Appendix A.1 and A.4 at https://openaccess.thecvf.com/content/CVPR2025/supplemental/Wang_Inversion_Circle_Interpolation_CVPR_2025_supplemental.pdf
- Diff-II source at https://github.com/HKUST-LongGroup/Diff-II/tree/30243b1198126272dbc16015061750f152cb9c59
- Concept training follows the appendix's Diff-Mix reference at https://github.com/Zhicaiwww/Diff-Mix/tree/a81337b1492bcc7f7a8a61921836e94191a3a0ef

| Setting | Reference | Approved GeoGuessr |
|---|---|---|
| Diffusion | SD 1.5 | Pinned existing revision |
| Concepts | Diff-Mix TI and shared LoRA | 124 tokens, rank 10 |
| Optimization | 35k updates, batch 2/device, LR 5e-5, constant | One GPU, effective batch 2, seed 42 |
| Geometry | Concept 224 square with flips, inversion 512 square | Whole image fit 896×384, reflection pad, no flips |
| Inversion | Appendix 25, source default 200 | 25 steps, CFG 1 |
| Circle | Appendix A.1 Eq. A5 | Distinct same-class train pairs, full circle |
| n_train=1 | Paper Section 4.2 uses Gaussian noise | All 19 classes, 76 images |
| Denoising | DDIM 25, CFG 7.5, long-tail s=1 | Source interpretation, suffix at all steps |
| Suffix summary | BLIP and GPT-4-turbo | BLIP and deterministic local extractive summary |
| Budget | 5n and .5 replacement | Concatenate 4n, 916 synthetic images |
| Classifier | Paper ResNet-50 | Frozen EfficientNet-B0 protocol |

## Execution graph

prepare → concept → invert
prepare → caption
invert + caption → generate → pool → train[0–2] → evaluate[0–2] → report

Preparation copies and validates the frozen split and E1 manifest, and validates read-only references to the pinned SD snapshot and initialization states. The independent environment inherits exact installed runtime versions without changing shared packages. Concept learning and captioning may execute concurrently. All three classifier jobs share the same locked synthetic pool. Evaluation uses matching array dependencies and waits for its corresponding training seed.

No pilot, dedicated GPU smoke test, overfit analysis or additional comparator run is scheduled. Focused CPU unit tests verify the upstream fixes, Circle calculation, LoRA initialization, budget and grouped metric behavior.

## Cost reporting

Planned workload is 35,000 concept iterations with batch 2, 39,978 captions, 210 inversions ×25 steps and 916 denoising passes ×25 steps. The two denoising CFG branches process unconditional and conditional batches. There are 60 classifier epochs in total.

Record each production attempt, successful-stage elapsed time, GPU/MIG identity, peak allocated VRAM, artifact sizes and Slurm job accounting. Report GPU-hours only from observed allocated elapsed time. Keep queue wait and failed/retried attempts explicit. Runtime and model quality remain unobserved until jobs execute.

## Deployment and publication

Keep all implementation under Diff_II/ in the same GitHub repository. Use an independent UIT project and output namespace, with private paths and environment settings outside Git. Existing benchmark configs and queued jobs remain bound to their existing files. Commit and push scoped code and documentation on docs/diff-ii-benchmark.

Shared SD weights and classifier initialization files are referenced read-only to avoid duplicating large immutable files. Diff-II writes model updates and outputs only in its independent artifact root.
