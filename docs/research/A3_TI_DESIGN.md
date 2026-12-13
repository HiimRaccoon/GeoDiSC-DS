# A3 Textual Inversion: approved protocol amendment

Status: user approved on 2026-12-13; the earlier `A3-T1` spelling means **A3-TI**. Keep the proposed configuration with no pilot or hyperparameter sweep. Update specifications, plan, tasks and isolated implementation, verify it, then submit the authorized TI work on UIT. Approval is not implementation, test, deployment or training evidence. Track those separately in [tasks.md](../tasks.md).

## Comparison and execution scope

- Preserve E0, auxiliary E1-only, E1E2, A1 and A2, including prompts, frozen configurations, existing artifacts and completed results.
- Preserve the historical `E3-A3` namespace as **A3-manual**, an immutable supplementary control. Keep its prompt/config/pool/attempt history; do not overwrite or train it.
- Official A3 becomes **E3-A3-TI**. Official A4 becomes **E3-A4-TI**, consuming the exact A3-TI pool with the confirmed Mixup policy. The old `E3-A4` identity is historical and cannot silently resolve to TI.
- All E3 classifier jobs were cancelled. Their cancellation is retained; this amendment authorizes TI preparation, country-token fitting, final embedding freeze and A3-TI generation on UIT after their actual dependencies verify. It does **not** authorize submission or resubmission of A1/A2/A3-manual/A3-TI/A4-TI classifier jobs. Preparing an A4-TI pool alias is allowed; classifier execution remains stopped.
- Pair A3-manual and A3-TI by real source-image assignment, existing generation seed streams, selected strength **0.35**, attempt policy, quotas, frozen reference bank, DINOv3 confusers, CADS/CCFG and technical quality checks. Do not regenerate an unchanged condition to obtain this pairing.
- A2→A3-TI measures the joint Geo-prompt/baseline plus TI addition. A3-manual→A3-TI isolates token learning only if the supplementary comparison is later authorized and all required evidence exists. Do not describe the new official increment as prompt-only.

DA-Fusion supplies the Textual Inversion method and starting settings; this is not exact reproduction of its recipe. [Source review](DA_FUSION_TEXTUAL_INVERSION.md) distinguishes its reported paper LR from effective script LR and documents the Geo adaptations.

## Frozen TI recipe

| Setting | Approved value |
| --- | --- |
| Backbone | Existing pinned SD1.5 snapshot; same tokenizer, text encoder, VAE and U-Net |
| Learned concept | One **new 768-dimensional token embedding** per required country, initialized from the single vocabulary token `the` |
| Targets | `T = {c : n_train(c) < 20 and n_original(c) > 1}` from locked pre-augmentation counts |
| Required countries | Deduplicated `T ∪ {frozen_confuser(c) : c ∈ T}`; deterministic class-ID order |
| Learning corpus | Original real training images of each required country from the locked train manifest only; all its real training images are eligible |
| Optimizer | AdamW, directly fixed LR **0.002**, betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay `0.01`; **no LR scaling** |
| Fixed budget | **1,000 optimizer updates per country**, four image samples/update (4,000 sample presentations); final update is the export checkpoint |
| Batch/loss | Microbatch 1, accumulation 4; average the four per-image MSEs, each itself the mean over that image's noise-prediction tensor; mixed native sizes are never pixel-weighted across images |
| Schedule | Constant LR, no warmup |
| Precision | FP32 throughout; AMP/autocast and TF32 disabled |
| Memory | Gradient checkpointing enabled; no pretrained parameter updates |
| Geometry | Original RGB at native resolution, existing minimal center reflection-pad to multiples of eight; no resize, crop, horizontal/vertical flips, rotation or other image augmentation |
| Training text | `A realistic street-level road photograph in <geo_country>.` with that country's registered token substituted for the placeholder |
| Objective | Snapshot DDPM forward-noise schedule; independently sample training timestep uniformly over its full training-timestep range; standard Gaussian noise and epsilon-prediction MSE |
| Randomness | Fixed TI namespace, base seed **314159**, deterministic country-specific streams independent of classifier seeds and unchanged generation streams |
| Reuse | One frozen final embedding bundle shared across classifier seeds 42/123/2026; no seed-specific fitting |
| Recovery | Save progress, optimizer, sampler/cursor, all RNG states and new embedding at completed optimizer-update boundaries; deterministic replay of an interrupted accumulation group |

Only the current new token row is trainable during its country fit. Freeze VAE, U-Net, text-encoder layers and all original vocabulary embeddings. Keep differentiation through frozen U-Net/text-encoder operations to the new embedding; only VAE encoding may be detached. Ensure original rows remain bitwise unchanged despite AdamW weight decay. Token names/IDs, initializer ID/value and 768-wide exports must be validated and locked. Protocol schema 1 records sorted integer target/required-country IDs and the token mapping. Use `<geo_042>` for class 42 (three-digit minimum width); country directory names are unpadded numeric IDs, e.g. `countries/42/`. Other learned country rows must also remain unchanged during an independent fit.

Sample deterministically from the country's canonical real training corpus and record actual image exposure/order. Four thousand sample presentations do not guarantee every image of a large country is seen. A singleton may supply a required confuser token without becoming eligible for final synthetic augmentation. Reject validation/test, E1, final synthetic and reference images as TI inputs even when their labels match.

TI fitting uses **no CADS, CCFG, img2img strength or DPM-Solver++ generation loop**. After the exact fixed budget, generation uses the unchanged DPM-Solver++ img2img sampler, strength 0.35 and frozen CADS/CCFG policy. Do not select a TI checkpoint or revise its settings using validation/test scores; no pilot sweep is part of this approval.

## Prompt substitution and fairness

Retain the exact Geo-aware positive template, Base confuser template and artifact-negative template in [E3 §7](../specs/03_E3_geodisc_ds.md). In A3-TI generation replace **only** `{country_name}` with the target token in the positive template and the frozen confuser's token in the confuser template. Preserve all other wording and punctuation. Artifact-negative baseline text stays byte-for-byte unchanged; it contains no learned country token. Keep the baseline replacement in Eq. (5)/(8)/(9), CADS statistics/independent noise, CCFG equations and cached confuser IDs unchanged.

Audit the registered tokenizer on every rendered training/positive/confuser/baseline prompt, including special tokens, without truncation. Bind exact token names/IDs and texts to the bundle/generation locks. A prior audit of manual country names does not establish TI token coverage.

Keep classifier architecture, shared initialization pairing, real/E1 membership, splits, seeds, batch size, preprocessing, epochs, checkpoint selection and evaluation unchanged. A4-TI aliases the exact A3-TI real/E1/final-synthetic manifest and file/content hashes; it generates no new images and adds no anchors or optimizer steps. The existing same-class Mixup implementation/policy remains unchanged.

Report TI updates, countries, image exposure, runtime and peak memory separately. Published `seconds` sums final-attempt durations only: it is a lower bound excluding interrupted attempts; peak memory is the maximum observed final-attempt peak. Do not label these observations as total lifetime fitting cost. The new trainable embeddings add method-specific compute; do not claim equal total compute. Do not use test results to tune TI, choose countries, export a checkpoint or change confusers.

## Isolated integration and immutable identities

Public extension code belongs in `experiments/a3_ti.py` and `experiments/textual_inversion.py`, with separate `configs/textual_inversion.json`. Keep frozen `src/geobench/**` and `configs/methods.json` byte-for-byte unchanged. Reuse their public artifact/image/sampling/classifier contracts through the extension; do not edit historical spec/runtime locks to attach TI to old identities.

| Path under artifact root | Purpose |
| --- | --- |
| `augmentation/E3/TI/protocol/` | Approved configuration, required-country/source manifests and immutable protocol lock |
| `augmentation/E3/TI/countries/<class_id>/` | Independent country progress/checkpoint, exposure and optimizer/RNG state, final 1,000-update embedding and lock |
| `augmentation/E3/TI/bundle/` | Complete registered-token mapping, final embeddings, tokenizer/model identity and bundle lock |
| `augmentation/E3/A3-TI/` | Token audit, rendered prompts, generation config/attempt/guidance records and generation lock |
| `pools/E3-A3-TI/` | New full real/E1/TI-final-synthetic membership and pool lock |
| `pools/E3-A4-TI/` | Separate alias binding the exact A3-TI canonical manifest and pool; no regeneration |

The public command family is `python -m experiments.a3_ti prepare-ti|train-token|freeze-embeddings|generate|status`. Detailed arguments are defined by the extension's current help. Preparation verifies locked real data, selected strength, SD1.5, bank and mining identities. Country fitting depends on that protocol; independent countries may run concurrently with one writer per country. Bundle freeze requires **all and only** required countries at update 1,000 with matching identities. Generation requires that bundle plus unchanged real/E1/strength/bank/mining dependencies and a successful registered-token audit. Bind protocol/config, source manifest/content, model/tokenizer/initializer, frozen confusers, extension source/runtime and country/final bundle hashes throughout. Resume rejects drift instead of refreshing a lock.

Amended reporting uses `experiments/ti_reporting.py` through `python -m experiments.a3_ti report --root ROOT`. The frozen core reporter remains legacy v1 with historical A3/A4 names. The extension requires all eighteen amended official evaluation locks, recomputes their raw prediction exports and publishes `reports/A3-TI/report_lock.json`; only a complete three-seed historical A3-manual set can appear supplementary. Preserve raw per-seed/aggregate/per-class/support tables and separate TI learning exposure/runtime/memory, with no equal-total-compute claim or TI validation/test tuning. Reporting source is excluded from fitting-policy hashes; updating the report must not change the learned embeddings.

The scientific design remains three validation-only tuning classifier runs plus eighteen official identities with TI replacing A3/A4; that design is not an authorization to submit the cancelled E3 classifier jobs. Auxiliary E1-only and TI fitting jobs are accounted separately. A3-manual is outside the official matrix; a future authorized three-seed supplementary execution would add three classifier runs.

## Implementation evidence — intermediate result

The final-source UIT CPU suite passed **463 tests in 170.52 seconds**: 395 baseline tests, 66 new public TI/classifier/reporting tests and two private dispatcher fixture tests. Plan/task TI01?TI06 are implementation gates verified with fixtures and CPU integration; their checked state does not assert actual scientific country final locks, a final TI embedding bundle or A3-TI/A4-TI pool completion. Final TI04 extra-country/initializer/training-prompt audit hardening is included. Pinned CLIP uses encoded initializer ID 518 rather than raw vocabulary ID 599; both fitting and bundle verification use the encoded identity.

The tests include a tiny CPU integration with the installed CLIP text encoder and U-Net, exercising gradient checkpointing and gradients to the new embedding without model downloads or GPU use. Fixtures also verify deterministic interruption/resume, train/evaluate metadata recovery and the amended reporter's strict eighteen-identity/raw-prediction recomputation. This evidence does not establish actual full-size pinned SD1.5 GPU readiness or scientific fitting/generation.

Frozen core source under `src/geobench/**`, `configs/methods.json`, historical control artifacts and completed results remain unchanged. No E3 classifier jobs were submitted or resubmitted. Actual deployment/submission evidence and final country/bundle/pool artifacts remain separate: TI07/TI08/G-TI and every combined TI-AC criterion below remain unchecked.

## Acceptance evidence (unchecked until supplied)

- [ ] TI-AC01 — Exact target-plus-frozen-confuser country set and real-train-only content/source audit; singleton confuser handling is correct.
- [ ] TI-AC02 — One new 768-vector initialized from `the` per country; only that row changes; pretrained/original/other learned rows remain bitwise unchanged.
- [ ] TI-AC03 — Approved optimizer, no LR scaling, 1,000 updates, four per-image mean losses/update, constant schedule, FP32/no AMP/TF32, checkpointing and native-only geometry are verified.
- [ ] TI-AC04 — DDPM uniform full-range training timesteps and epsilon MSE are verified; TI fitting contains no generation guidance/strength path.
- [ ] TI-AC05 — Fixed country streams, exposure records and interruption/resume reproduce the uninterrupted final embedding and optimizer/RNG state.
- [ ] TI-AC06 — Complete final bundle binds all identities and rejects missing/extra countries, stale hashes or nonfinal embeddings; all registered-token prompt audits pass.
- [ ] TI-AC07 — Target/confuser token substitution preserves exact templates/baseline, frozen confusers, sampler, strength, paired generation streams, quotas, QC and attempt policy.
- [ ] TI-AC08 — A4-TI uses exactly A3-TI membership/content and unchanged Mixup; immutable controls/core/configs and historical namespaces are preserved.
- [ ] TI-AC09 — Required local tests/review and actual UIT readiness, resource/runtime/recovery observations have separate retained evidence; submitted JobIDs do not count as completed training.
- [ ] TI-AC10 — Submission scope excludes every cancelled E3 classifier job and A3-manual; scientific completion is claimed only from verified final artifacts.
