# Diff-II production execution

## Observed state

The production graph was submitted on 20 December 2026, Asia/Saigon, after the user's 19 December approval. The deployed implementation is commit fae2292 on docs/diff-ii-benchmark. At the first queue inspection, prepare was pending Priority and every downstream job was pending its declared dependency.

| Stage | Slurm ID | Dependency |
|---|---|---|
| prepare | 470257 | None |
| concept | 470258 | afterok prepare |
| caption | 470259 | afterok prepare |
| invert | 470260 | afterok concept |
| generate | 470261 | afterok invert and caption |
| pool | 470262 | afterok generate |
| train | 470263_[0-2] | afterok pool |
| evaluate | 470264_[0-2] | aftercorr train |
| report | 470265 | afterok evaluate array |

Array index 0 maps to seed 42, index 1 to 123 and index 2 to 2026. No additional comparator, pilot, dedicated GPU smoke test or overfit run was submitted.

## Verification evidence

- Eight CPU unit tests passed locally and in the target UIT environment.
- The runtime is an independent venv inheriting the existing read-only package installation. The shared environment was not modified.
- BLIP weights were downloaded, validated against their LFS SHA-256 and finalized in a private snapshot. The Hugging Face download helper did not finalize promptly after the payload arrived, so the verified model payload and processor files were finalized independently and the run-owned helper was stopped. No scientific configuration changed.
- BLIP revision is 82a37760796d32b1411fe092ab5d4e227313294b.
- The local source and the deployed source binding have the same SHA-256 digest over the sorted source-file hash map.

```
b1eca8a57fb25e4653a016f7f1b21fab3be0ec6ebd947622e7f65608bed033d9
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
