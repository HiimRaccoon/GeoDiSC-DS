# Independent Diff-II benchmark on GeoGuessr

The user approved this implementation on 19 December 2026, including Section 4.2 Gaussian generation for every class with one train image. Publication is authorized. Production execution covers one synthetic dataset and classifier seeds 42, 123 and 2026. Additional comparison runs, pilots, dedicated GPU smoke tests and overfit analysis are deferred.

Read [spec.md](spec.md), [plan.md](plan.md), [classes.csv](classes.csv) and [tasks.md](tasks.md), in that order. [NOTICE.md](NOTICE.md) records the independent classifier source copies.

See [execution.md](execution.md) for the active production graph, recovery history and deployed source binding.

## Approved data policy

- Preserve 39,978 train, 5,007 validation and 5,012 test images.
- Train 124 country tokens and one shared U-Net LoRA on real train only.
- Generate 840 images for 21 classes with 2–19 train images using distinct same-class Circle Interpolation pairs.
- Generate 76 images for all 19 classes with one train image from standard Gaussian latent noise, including the 13 original-dataset singleton classes.
- Generate 4n images per tail class. Keep the existing 1,513 E1 medium images and head policy.
- Train on 42,407 images. Reuse the same 916 synthetic images across the three classifier seeds.

## Execution

The independent package imports no geobench package. Its private deployment JSON supplies dataset_root, shared_artifacts, output_root, python, caption_model, run_id and slurm settings. Absolute deployment paths and credentials stay outside Git.

Run from this folder with the independent environment on PYTHONPATH.

```bash
python -m unittest discover -s tests -v
python scripts/submit.py --deployment /path/to/private/deployment.json
```

The production graph runs prepare, concept and caption learning, inversion, generation, pool preparation, train[0–2], evaluate[0–2] and report. The submitter saves each intent and receipt. It refuses to repeat an uncertain sbatch submission until the prior outcome has been reconciled.

The worker never modifies existing Geo-DiSC-DS source, configs, jobs or artifacts. Its pinned input snapshots, LoRA, tokens, inversion pool, synthetic images, checkpoints, logs and reports use an independent artifact root.

## Corrections and adaptations

Embedding restore adds tokens once, validates mapping and shapes, accepts both [768] and [1,768] vectors and copies values to the embedding table device and dtype without altering pretrained rows. Pixel conversion maps VAE [-1,1] output to uint8 exactly once.

The approved diffusion canvas is 896×384 with aspect-preserving resize and reflection padding. For the current Circle Interpolation set, all 210 source images are 1536×662. The crop box must match for each pair. No flip or rotation is used.

Long-tail denoising follows the official source-code interpretation of strength=1, with the suffixed prompt throughout all 25 steps. The paper describes its stage boundary differently. Inversion uses the appendix's 25 steps rather than the source default of 200.

The local suffix summary is deterministic extractive summarization of BLIP captions. It removes explicit country names and retains up to ten frequent complete descriptions. It uses real train images only.

## Results and costs

A stage completion marker certifies only that stage. Test results require runs/seed_<seed>/evaluation_lock.json. report/summary.json aggregates three completed seeds using sample SD and includes all requested train-frequency groups. No counterpart benchmark is launched.

Each stage records elapsed time, GPU model and peak allocated VRAM. Attempt records and Slurm accounting retain failed or interrupted attempts separately. No UIT duration or result is claimed before observation.

Shared SD weights and classifier initialization files are referenced read-only to avoid duplicating large immutable files. Diff-II writes model updates and outputs only in its independent artifact root.
