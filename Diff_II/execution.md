# Diff-II production execution

## Observed state

The active v2 production graph was submitted on 20 December 2026, Asia/Saigon, after the user confirmed disk cleanup and instructed execution to resume. The deployed implementation is commit 89f4ab6 on docs/diff-ii-benchmark. Preparation job 470276 completed successfully in 58 seconds with exit code 0. Its completion marker and statistics confirm 21 Circle classes, 19 Gaussian classes, 916 planned synthetic images and 42,407 planned training samples. At the latest inspection, concept and caption were pending resource allocation. Downstream jobs wait on their declared dependencies.

| Stage | Active Slurm ID | Dependency |
|---|---|---|
| prepare | 470276 | None |
| concept | 470277 | afterok prepare |
| caption | 470278 | afterok prepare |
| invert | 470279 | afterok concept |
| generate | 470280 | afterok invert and caption |
| pool | 470281 | afterok generate |
| train | 470282_[0-2] | afterok pool |
| evaluate | 470283_[0-2] | aftercorr train |
| report | 470284 | afterok evaluate array |

The v1 preparation job 470257 failed while copying immutable SD weights with Disk quota exceeded. Its dependent jobs 470258?470265 were canceled before execution. Only this run's partial model and initialization copies were removed. Recovery uses verified read-only references to the shared SD snapshot and classifier initialization states. The user paused submission while cleaning storage, then explicitly resumed it. All scientific hyperparameters and the 916-image budget remain unchanged. Accounting includes the failed v1 attempt. The v1 graph is superseded and must not be resubmitted.

Array index 0 maps to seed 42, index 1 to 123 and index 2 to 2026. No additional comparator, pilot, dedicated GPU smoke test or overfit run was submitted.

## Verification evidence

- Eight CPU unit tests passed locally and in the target UIT environment.
- The runtime is an independent venv inheriting the existing read-only package installation. The shared environment was not modified.
- BLIP weights were downloaded, validated against their LFS SHA-256 and finalized in a private snapshot. The Hugging Face download helper did not finalize promptly after the payload arrived, so the verified model payload and processor files were finalized independently and the run-owned helper was stopped. No scientific configuration changed.
- BLIP revision is 82a37760796d32b1411fe092ab5d4e227313294b.
- The local source and the deployed source binding have the same SHA-256 digest over the sorted source-file hash map.

```
0fadfef9c543ae3e1ae6f84d6bc24b31dd7eba89599f48aca196abef6ecc2f2c
```

The digest covers diffii/*.py, scripts/*.py, scripts/*.sbatch and configs/*.json. Private deployment paths, credentials and dispatch receipts are not published.

## Artifact layout

Paths below are relative to the private run artifact root, whose location is stored in the UIT private deployment JSON.

- dispatch/graph.json and per-stage JSON receipts identify actual submissions.
- inputs/statistics.json records observed preparation counts.
- concept/progress.json records training progress, with resumable last.pt and fixed-step final.pt.
- captions/suffixes.json records the frozen suffix bank.
- inversions/manifest.json binds the 210 Circle source inversions.
- synthetic/manifest.json records the expected 916 generated images.
- pool/train.json records the expected 42,407 classifier samples.
- runs/seed_<seed>/evaluation_lock.json establishes a completed test evaluation.
- report/summary.json and report/results.md report all three seeds.
- report/accounting.json records allocation costs and attempts.

Submission and CPU tests do not establish GPU execution, image completion or classification results. The current ledger keeps those stages unchecked until their artifact evidence exists.
