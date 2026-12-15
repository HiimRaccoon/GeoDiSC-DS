# GeoLocation Geo-DiSC-DS Implementation Checklist

> **Approved amendment (2026-12-13):** Official A3/A4 now mean `E3-A3-TI` / `E3-A4-TI`; historical `E3-A3` is immutable supplementary **A3-manual**. E0, E1-only, E1E2, A1/A2 and their prompts/results remain unchanged. The user approved the fixed TI recipe and UIT TI preparation/fitting/freeze/generation, with no pilot sweep. All E3 classifier jobs remain cancelled and are not authorized for submission. See [approved TI contract](research/A3_TI_DESIGN.md) and [current tasks](tasks.md). Earlier execution authorizations/status statements below are historical where superseded; approval alone supplies no new implementation or runtime evidence.


> **Operator update (2026-12-02):** Storage quota inspection is not required and must not be claimed as verified. V02 checks available bytes/inodes, estimated output requirements, compute visibility, atomic publication and exclusive ownership. Record quota inspection as not performed. Dataset split quotas and augmentation budgets are unchanged. Submit independent ready jobs concurrently; retain only actual data/runtime/model dependencies.

**Historical frozen-core status:** T01–T11 local implementation and protocol/review follow-ups were verified by the then-final-source suite: 351 passed. Strength tuning uses three seed-2027 runs; all 18 official design identities train independently, totaling 21 executions. Current TI implementation evidence and outstanding actual execution gates are recorded below; historical test counts do not verify new TI artifacts.

**Sources:** [Master Markdown](GeoLocation_Benchmark__E0_E1E2_E3_Implementation_Ready.md), [Common v1.5](specs/00_common.md), [E0 v1.2](specs/01_E0_original.md), [E1E2 v1.3](specs/02_E1E2_hybrid_baseline.md), [E3 v1.3](specs/03_E3_geodisc_ds.md), [Evaluation v1.3](specs/04_evaluation.md), [Implementation Plan](plan.md). Follow their precedence and confirmed decisions; this checklist adds no research policy.

Task IDs T01–T11 map directly to plan Tasks 1–11. V IDs track outstanding deployment/runtime evidence; R IDs track scientific execution. Implementation dependencies may use verified fixtures or mocks; scientific execution dependencies require actual verified outputs, not merely successful scheduler exits. Gate IDs group evidence and do not impose a global barrier on independent stages. Artifact paths define the implemented output contracts; they do not assert that scientific outputs have been produced.

## Current A3-TI amendment — 2026-12-13

The user approved keeping the proposed fixed TI recipe, without a pilot sweep, and requested specification/plan/task/code updates followed by UIT submission. `A3-T1` means A3-TI. The new official design uses E3-A3-TI and E3-A4-TI; historical E3-A3 remains immutable supplementary A3-manual. Preserve E0, E1-only, E1E2, A1/A2 and all their prompts, frozen configurations, artifacts and completed results. Earlier E3 dispatch authorization in the history below has been superseded by cancellation of **all E3 classifier jobs**. This amendment authorizes TI preparation/fitting/freeze/generation after verification; it does not authorize classifier submission or resubmission, including A3-manual.

**Current evidence boundary:** TI01–TI06 are implementation gates verified with fixtures and CPU integration on the final tested source; they do not assert that actual scientific country fits, a final embedding bundle or an A3-TI/A4-TI pool exist. The final-source UIT CPU regression passed **463 tests in 170.52 seconds** after TI04 audit hardening. TI07/TI08/G-TI and the combined [TI-AC01–10](research/A3_TI_DESIGN.md#acceptance-evidence-unchecked-until-supplied) remain unchecked. Historical T01–T11 counts remain historical, and submission/readiness/scientific evidence remains separate.

- [x] TI01 — **IMPLEMENTATION / fixture gate; deps:** approved recipe, frozen original train/counts, pinned SD1.5, selected strength 0.35, bank/mining locks. Implement isolated `prepare-ti` in `experiments/a3_ti.py` with separate `configs/textual_inversion.json`. Derive eligible targets `n_train<20,n_original>1` union their frozen confusers; freeze sorted integer countries, source hashes and unique registered tokens (`<geo_042>` for class 42) in `augmentation/E3/TI/protocol/`. Reject holdout/E1/reference/final-synthetic input. Verify complete country mapping and unchanged controls.
- [x] TI02 — **IMPLEMENTATION / fixture gate; deps:** TI01. Implement `experiments/textual_inversion.py`: one new 768-vector/country initialized from `the`; freeze VAE/U-Net/text encoder/original rows and isolate other learned rows. Verify AdamW LR 0.002/no scaling, betas .9/.999, eps 1e-8, wd .01; exactly 1,000 optimizer updates, microbatch 1/accumulation 4 and average of four per-image mean MSEs, constant/no warmup, FP32/no AMP/TF32, gradient checkpointing. Preserve autograd to the new row and bitwise original rows despite weight decay.
- [x] TI03 — **IMPLEMENTATION / fixture gate; deps:** TI02. Verify native reflection-pad /8 without resize/crop/flips/rotation, exact training prompt, DDPM uniform full-range training timestep/epsilon MSE with no CADS/CCFG/strength. Fixed TI base 314159/country streams; record exposure and persist embedding/optimizer/update/sampler/cursor/all RNG states at optimizer boundaries. Interrupted/resumed fitting must match uninterrupted final state; incomplete accumulation groups replay deterministically. Country folders use unpadded numeric IDs.
- [x] TI04 — **IMPLEMENTATION / fixture gate; deps:** all required TI02/TI03 final country locks (represented by fixtures for this implementation gate). Implement `freeze-embeddings`, requiring all and only protocol countries at update 1,000 and matching source/model/tokenizer/initializer/config/runtime hashes. Freeze one bundle in `augmentation/E3/TI/bundle/` shared across classifier seeds; reject stale/nonfinal/missing/extra embeddings. Audit all registered training/positive/confuser/baseline prompt token IDs/counts without truncation.
- [x] TI05 — **IMPLEMENTATION / fixture gate; deps:** TI04, unchanged real/E1/selected-strength/bank/mining inputs. Implement `generate` through public frozen sampler contracts into `augmentation/E3/A3-TI/` and `pools/E3-A3-TI/`. Replace only country placeholders in unchanged Geo positive/Base confuser templates with target/frozen-confuser tokens. Preserve artifact baseline, CADS/CCFG, sampler, 0.35 strength, paired generation streams, quotas, QC and attempt cap. Freeze `pools/E3-A4-TI/` as the exact A3-TI canonical manifest/content alias with unchanged Mixup; no new pool generation.
- [x] TI06 — **IMPLEMENTATION / fixture gate; deps:** TI01–TI05. Run meaningful focused tests and final-source full regression/review; record actual results and source identity. Final-source release verification passed as recorded below. Cover corpus rejection/completeness, only-new-row changes, optimizer/MSE semantics, exact update budget, deterministic interruption/resume, bundle drift rejection, token substitutions/baseline, and exact A4 alias. Verify frozen `src/geobench/**` and `configs/methods.json` byte equality and preservation of historical artifacts. Fixtures do not establish UIT readiness or scientific completion.
- [ ] TI07 — **Deps:** TI06 and actual site/storage/model/runtime/resource/recovery evidence. Deploy isolated extension/config on UIT; verify actual native FP32/checkpointing path, memory, runtime and safe update-boundary recovery. Freeze owner/task/intents and submit authorized independent country fits via Slurm within existing limits; retain actual JobIDs and unknown-outcome protection. Proceed to bundle/generation only when actual dependencies verify. No pilot sweep, E3 classifier submission or manual-control training.
- [ ] TI08 — **Deps:** actual TI07 outputs. Verify every country completed 1,000 updates, final bundle/token audits, full A3-TI quotas/attempt/guidance/provenance and exact A4-TI alias. Record TI countries/updates/image exposure/runtime/memory separately. Keep all E3 classifier jobs cancelled and outside current dispatch scope; do not claim benchmark completion from a bundle or generated pool.
- [ ] G-TI — Close the authorized TI artifact work only when TI01–TI08 and TI-AC01–10 have their corresponding evidence. Implementation/test/deployment/submission/scientific states stay separate; keep failures and incomplete work visible.

### TI implementation evidence — final-source UIT CPU regression

- The final actual UIT CPU suite passed **463 tests in 170.52 seconds**: 395 baseline cases, 66 new public TI/classifier/reporting cases and two private dispatcher fixture cases. This includes final TI04 extra-country rejection, encoded initializer IDs/shared hashes and exported training-prompt audits. Read-only pinned CLIP verification confirmed encoded initializer `the` is ID 518; raw vocabulary lookup is 599. The code uses the encoded ID consistently.
- A tiny integration using the installed CLIP text encoder and U-Net passed on CPU with gradient checkpointing and gradients reaching only the new embedding. It constructed test-sized components without model downloads or GPU use; it does not verify the full pinned SD1.5 native-resolution GPU workload.
- Fixtures verify deterministic interrupted/resumed fitting and exposure/update accounting, row/pretrained-weight isolation, shared classifier training/evaluation and metadata-publication recovery. These fixtures neither create official scientific checkpoints nor authorize classifier jobs.
- The amended reporter verifies all eighteen required TI official evaluation identities, raw FP32 prediction/CSV/per-class/confusion recomputation, checkpoint/support lineage, complete three-seed aggregation and optional complete A3-manual supplementary handling while preserving legacy reports.
- Frozen core source under `src/geobench/**`, `configs/methods.json`, original data/control artifacts and completed results remain unchanged. No E3 classifier jobs were submitted or resubmitted. Actual final country locks, final TI bundle and A3-TI/A4-TI scientific pool evidence remain absent from these implementation claims; TI07/TI08/G-TI and combined acceptance stay open.

**Release verification:** final regression passed with two nonfatal warnings (NVML unavailable in CPU tests and a Transformers checkpointing deprecation). Snapshot inventory/runtime drift and interrupted publication fixes were reviewed. Final-attempt runtime/memory is explicitly labelled as a lower bound excluding interrupted attempts. No actual full-size TI GPU execution or completed scientific artifact is inferred from CPU tests.

### Actual TI deployment and submission — 2026-12-13

- [x] TI07.D — Deploy the isolated extension/config; SHA-256 values match reviewed source commit `1346f01` on branch `feat/a3-textual-inversion`. Frozen core, original method configuration and existing scientific job inputs remain unchanged. Private wrappers/owner/HF/site inputs and submission receipts remain outside Git.
- [x] TI07.S — Slurm accepted CPU preparation **395253**, four CPUs/32G, no GPU request, `afterok:383812` (existing DINO mining). Actual scheduler state is **PENDING (Dependency)**; the reference bank is still awaiting GPU allocation. Preparation verifies actual locks and resolves the needed country set, then submits the country array (MIG 3g.71gb, at most three simultaneous tasks), CPU bundle and GPU A3-TI generation through `afterok` dependencies. Immutable intents/receipts bind source/config/profile bytes and reject unknown-outcome retries.
- [ ] TI07.G — Actual native FP32 TI GPU fitting, memory/time and update-boundary recovery remain pending. Country-array/bundle/generation JobIDs do not yet exist; preparation creates them after mining succeeds. No final country embedding, bundle or TI pool is claimed complete.

The five preserved reference/A1/mining/A2/A3-manual GPU branches and their CPU dependency jobs are unchanged. Every cancelled E3 classifier job remains cancelled; no classifier is submitted or automatically enabled. TI07/TI08/G-TI and combined scientific acceptance remain open. No quota inspection or dataset modification was performed.

### Authorized recovery submission — 2026-12-14

- Reference-bank job 383623 failed with EDQUOT after 1h22m41s; dependency jobs, including TI preparation 395253, were cancelled. Preserve those failed/cancelled attempts and the bank's staged progress.
- A small write/fsync probe succeeded before the user-authorized replacement; no quota inspection, image deletion or staging cleanup was performed. This probe does not establish sufficient capacity for the remaining pools.
- Slurm accepted replacement bank **403893** through the unchanged frozen task/site/latest-predecessor contract. Accepted downstream CPU/GPU pairs are A1 **403894/403895**, mining **403896/403897**, A2 **403898/403899**, and A3-manual **403900/403901**. New TI preparation **403902** waits for mining 403897, then resolves and queues only the needed TI fitting/bundle/generation work. Historical receipts remain unchanged.
- Actual scheduler observation: bank **PENDING (Priority)**, successors **PENDING (Dependency)**. All five scientific GPU branches request MIG 3g.71gb, eight CPUs/64G and the same three-day limit. TI preparation is CPU-only, four CPUs/32G. These are accepted submissions, not completed artifacts or verified GPU results.
- Five private recovery tests passed in 2.43s. The submission client avoids repeated hashing of unchanged settled files using device/inode/size/mtime/ctime; newly modified files are re-read and changes during hashing are rejected. Worker/core/configuration bytes are unchanged. The earlier slow client was stopped before sbatch after confirming no new job or unresolved intent; no duplicate submission was made.
- Every E3 classifier remains cancelled and outside the recovery graph. TI07.G/TI08/G-TI remain open pending actual outputs. No dataset or published scientific artifact was removed or modified.

### Authorized ENFILE inspection and recovery — 2026-12-15

- Bank 403893 failed after 8h14m52s with `OSError: [Errno 23] Too many open files in system`; the downstream graph was cancelled. Preserve its 2,012 complete ledger records and 2,013 staged image files for deterministic recovery. This failure is distinct from the earlier EDQUOT event.
- Actual CPU-only compute-node probe **423820** completed exit 0: system file handles 25,120 / 131,072; per-process soft/hard limit 131,072; 256 file open/close iterations retained process FD count 4 to 4. ENFILE was not reproduced at inspection time. The prior responsible process remains unidentified; this probe does not establish that the full SD1.5 provider has no leak. No system limits were changed.
- Five private recovery tests passed in 5.31s. New immutable receipts use latest bank predecessor 403893 and bind the successful probe. Frozen production source, models, research settings, dataset and published outputs are unchanged; no image/staging deletion or quota inspection occurred.
- Accepted replacement bank **423851** is **PENDING (Priority)**. A1 CPU/GPU **423852/423853** and mining CPU/GPU **423854/423855** independently wait for bank success. A2 **423856/423857**, A3-manual **423858/423859** and TI preparation **423860** independently wait for mining. All scientific GPU requests retain MIG 3g.71gb, eight CPUs/64G; TI preparation is CPU-only. Slurm resources determine actual overlap; actual locks are still verified before computation.
- No classifier training or inference is authorized/submitted by this recovery. TI preparation queues only the previously approved token-fitting/bundle/generation work after its real dependencies exist. Scientific completion gates remain open.

## P0 — Contracts, data and metrics (historical frozen implementation)

### T01 — Bootstrap, configuration and artifact contracts

**Depends on:** Source documents above. **Targets:** `pyproject.toml`, `configs/{benchmark,methods,uit}.json`, `src/geobench/{__init__,__main__,cli,config,artifacts}.py`, `tests/test_config_artifacts.py`.

- [x] T01.1 — Add failing fixtures for strict confirmed-config validation, canonical identities, dependency hashes, root containment, partial publication and competing writer claims; run `pytest tests/test_config_artifacts.py -q`.
- [x] T01.2 — Implement the plan's minimal package/CLI and config/artifact interfaces; separate research configuration from unresolved deployment inputs. Reject silent defaults and research overrides.
- [x] T01.3 — Implement staging → atomic publication → verified lock, persistent ownership and mismatch rejection. Never repair a mismatch by refreshing hashes or reclaim a remote writer merely because its PID is absent locally.
- [x] T01.4 — Re-run the targeted tests. **Acceptance:** no incomplete artifact can appear frozen; changed dependencies invalidate consumers; single-writer claims are enforced. Evidence: 23 passed, including review-driven publication and containment regressions.

### T02 — Cleaned inventory, image geometry and fixed split

**Depends on:** T01; actual publication additionally V01/V02/V04. **Targets:** `src/geobench/{data,images}.py`, `tests/test_data_images.py`; output `splits/` and E0 real-pool artifacts under the new root.

- [x] T02.1 — Test split boundary counts, including singleton, 2, 3, 9, 10 and 15 originals; test feasible duplicate components, infeasible quotas and cross-label duplicates using both file SHA-256 and decoded RGB hashes. Evidence: `tests/test_data_images.py`, 24 passed.
- [x] T02.2 — Implement inventory/class IDs, exact-duplicate audit, deterministic component allocation, support/group manifests and E0 real membership per Common §§3–4 and E0 §§2–3. Do not clean the dataset again or import old splits.
- [x] T02.3 — Implement shared decoding/hash semantics and image interfaces. Test center letterbox output `[3,384,896]`, normalization/padding, native reflection-pad/crop round trips and metadata-insensitive RGB identity; do not change DINO preprocessing. Evidence: `tests/test_data_images.py`, 24 passed.
- [x] T02.4 — Run `pytest tests/test_data_images.py -q`. **Acceptance:** quotas and train/validation/test isolation hold; conflicts block freeze; all later methods reference the same E0 real pool. Evidence: 26 passed using fixture evidence; actual dataset remains V04.

### T03 — Support-aware metrics, ranking and formatting

**Depends on:** T01. **Targets:** `src/geobench/metrics.py`, `tests/test_metrics.py`.

- [x] T03.1 — Add fixtures for supported/unsupported classes, empty groups, full-split confusion counts before group averaging, all-equal logits yielding Top-5 IDs `[0,1,2,3,4]`, and missing-seed rejection.
- [x] T03.2 — Implement only Evaluation §§3–5 metrics: exact descending-logit/ascending-ID ranking, support-aware N/A handling, three-seed mean/sample std and percentage display with two decimals while retaining full-precision raw values.
- [x] T03.3 — Run `pytest tests/test_metrics.py -q`. **Acceptance:** hand-computed fixtures match; seeds `[0.1,0.2,0.3]` render `20.00 ± 10.00%`; no pooling predictions across seeds or masking unsupported output classes. Evidence: 8 passed using Python 3.13, PyTorch 2.8.0 CPU and pytest 9.2.0.

- [x] G-P0 — Close P0 after T01–T03 fixture tests pass and contract review confirms the Common/E0/Evaluation acceptance requirements are represented. Evidence: 72 tests passed in the full suite; independent review findings were addressed. Actual deployment and dataset verification remain V01/V02/V04, not fixture claims.

## P0 review follow-up — 2026-11-27

- [x] Enforce OS-backed active writer leases across claim/resume, staging lifetime and publication; same-token subprocess/thread contention, required recoverable credentials, and abrupt-process-exit recovery have regression coverage.
- [x] Validate explicit/default CLI configurations before data access and bind canonical verified configuration hashes to `splits/configuration.json` under the data lock.
- [x] Validate official condition/seed descriptors, exact dependency roles, lock identities, hashes and upstream lineage; A4 binds the canonical A3 pool.
- [x] Provide `publish_readiness` to import explicit V01/V02 observations and V04 inventory/audit evidence through the same fixture-testable producer contract.
- [x] Reject internal staging locks in authoritative verification; enforce canonical artifact paths and E0 `pool.json`/`pool_lock.json` schemas.
- [x] Preserve current master, specifications, plan and checklist in Git with private deployment identifiers redacted from public copies. Full local originals remain available.

Evidence: full regression suite **72 passed** on 2026-11-27. Metrics/research configuration values are unchanged. Actual UIT V01/V02/V04 evidence remains outstanding; no P1 work or Slurm submission was performed.

## Final targeted P0 fixes — F06–F09

- [x] F06 — Authenticated recovery completes matching prefixes of interrupted staged files, publication copies and temporary locks. Unexpected temporary content and mismatched published artifacts remain unchanged and block publication.
- [x] F07 — File-based CLI inputs and programmatic snapshots share the same strict role/schema/type/research-value validation and canonical configuration-hash checks.
- [x] F08 — Public source and fixtures contain no fixed private UIT host, login or workspace identifiers. Readiness binds a separately verified private-site profile and its supporting evidence by lock dependency.
- [x] F09 — The shared artifact contract publishes and verifies all authoritative lock names required by the confirmed specifications; each is covered by a dependency-consumption regression.

Evidence: full suite **89 passed**, including 17 focused F06–F09 cases and interrupted data/E0 staging recovery. Research configuration files, metrics and working research behavior are unchanged. Actual UIT verification remains outstanding. No P1 implementation, Slurm jobs or history rewrite.

## P1 progress and recovery issue

- Historical P1 checkpoints covered profile validation, seed/source ordering and learning-rate primitives. The completed production integration and current local evidence are recorded below; actual UIT verification remains separate.
- Read-only SSH reached the configured login alias on 2026-11-27; environment and home filesystem were inspected. This does not close V01–V06 or verify project paths, model access, quotas, compute-node access or GPU workloads.
- **T06/T10 recovery hardening:** new writer initialization persists an identity/token intent before creating the claim directory. Matching owner credentials can finish interrupted claim bytes and staging initialization under the OS lease; a different token is rejected. Legacy incomplete claims without ownership evidence remain blocked. Regression: `test_claim_initialization.py`; no PID-based reclamation is used.

## P1 — Runtime, generation and shared training

### T04 progress — fixture interfaces only

- Added the `preflight` CLI and immutable pending inspection report, local interpreter/package and storage observation helpers, pinned snapshot hash/inventory checks, role-scoped evidence integrity checks, prompt-overflow audit, and Slurm-only shared-provider dispatch. Generic locked evidence is recorded as present, not automatically verified; roles remain blocked pending role-specific conformance.
- Fixture tests: `tests/test_preflight.py` **17 passed**; full regression suite **110 passed**. Real login/Conda inspection on 2026-11-27 observed Python 3.11.18 and installed package metadata. No compute-node, model-snapshot, tokenizer, quota or GPU evidence has been verified.
- Site/storage/environment orchestration, model component verification/materialization, scoped reviewed-conformance receipts and shared GPU probe providers are implemented. Model/probe/runtime drift checks and private-site SSH orchestration have fixture tests. Actual site, quota, model compatibility, tokenizer and GPU observations remain V-gates; no fixture closes them.

### T04 — UIT inspection and preflight orchestration

**Implementation dependencies:** T01; use local fixture providers while T02/T05–T08/T10 are in progress. **Actual probe dependencies:** shared production providers and verified site/resources. **Targets:** `src/geobench/preflight.py`, `configs/uit.json`, `tests/{test_config_artifacts,test_slurm_contract}.py`; persistent `deployment/` evidence.

- [x] T04.1 — Implement inspection/probe descriptors with explicit unknown inputs; test invalid QoS/GRES pairs and missing CPU/RAM/root/walltime rejection. Test that profile changes cannot change research settings. Evidence: configuration/preflight regressions and locked probe-input tests.
- [x] T04.2 — Prepare site/environment/storage inspection and immutable snapshot staging using V01–V06. Record unresolved access separately by role; do not make DINO access a global readiness flag.
- [x] T04.3 — Implement probes calling the shared production modules, not duplicate workload implementations. Defer actual GPU probe closure to V08–V10 after providers and Slurm scripts exist.
- [x] T04.4 — Run relevant configuration/preflight tests. **Acceptance:** every pending input has evidence/status and a scoped gate; no unmeasured resource result is marked passing.

### T05 local implementation evidence

- E1 transform selection/numerics, exact-hash holdout/duplicate audit and a fixture-tested shared E1 pool path now exist. The pool verifies common/E0 dependencies and real source hashes, keeps a deterministic per-attempt ledger, resumes matching staged prefixes, and publishes `pools/E1/pool_lock.json` after its generation lock.
- A native-resolution E2 img2img loop is exercised with mock VAE/text/UNet/scheduler providers, including strength-dependent active steps, paired latent noise and untruncated token overflow rejection. A local-snapshot runtime loader and fixture-tested candidate/hybrid pool publication exist; real model conformance remains unverified.
- Shared classifier construction, per-seed initialization, Dataset/DataLoader orchestration, training and checkpoint publication use verified model/runtime locks. Current code/package/GPU/CUDA identities are checked before initialization, training and evaluation; drift blocks compatible-identity reuse.
- Review follow-up: E1 generation records policy/backend identity before candidates and preserves source/config provenance, technical rejection/shortage and locked pool counts. The img2img primitive rejects incompatible scheduler settings and PyTorch modules outside FP32/eval. Tests use mocks and do not establish actual model compatibility. Full local regression: **133 passed**.
- Completed E1/E2 ledger entries are replayed with identity, content and duplicate checks rather than regenerated; partial ledger entries require matching deterministic replay. Production fixtures cover first-valid attempt 2, the five-attempt cap, shortage blocking, holdout blocking and preserved rejected attempts. No scientific jobs have been performed.

### T05 — Deterministic E1 and E2 generation

**Implementation dependencies:** T01/T02 interfaces or faithful fixtures; no actual dataset/model evidence is required. **Targets:** `src/geobench/augmentation/{__init__,traditional,diffusion}.py`, `tests/{test_traditional,test_diffusion_jobs}.py`.

- [x] T05.1 — Test confirmed E1 transform selection/order/numerics and D02 shuffle-cycle selection; assert paired sources, VAE seeds and latent noise across strengths.
- [x] T05.2 — Test D09 first-valid acceptance: attempts 0/1 fail and 2 passes → no attempt 3/4; five failures block quota completion; infrastructure retries preserve attempt identity/cap; holdout collisions block publication.
- [x] T05.3 — Implement E1 plus shared SD1.5 native-resolution img2img loop, scheduler/runtime, lossless outputs, technical-only QC, duplicate checks and deterministic slot ledgers per E1E2 §§3–5/11. No semantic filtering.
- [x] T05.4 — Run `pytest tests/test_traditional.py tests/test_diffusion_jobs.py -q`. **Acceptance:** confirmed budgets/source eligibility hold; partial pools cannot enter training; resume preserves accepted outputs and rejection history. Actual-model checks belong to V08.

### T06 — Shared classifier, initialization and resume

**Implementation dependencies:** T01–T03 interfaces or faithful fixtures; actual model/runtime locks gate official initialization only. **Targets:** `src/geobench/{classifier,training}.py`, `tests/test_training_resume.py`.

- [x] T06.1 — Test shared initialization per seed, anchor traversal including last partial batch, exact optimizer-step/scheduler counts, validation RNG isolation and earliest-epoch checkpoint tie-break. Evidence: classifier, training-data and training-resume fixture suites.
- [x] T06.2 — Implement the full Common runtime without condition-specific defaults; use shared metrics, completed-epoch last/best checkpoints and complete model/optimizer/scheduler/RNG/sampler/history state.
- [x] T06.3 — Compare uninterrupted and interrupted/resumed fixture state and outputs; reject incompatible identities; replay an interrupted epoch from its last completed boundary. Incomplete resumable work must not return completed-stage success. Evidence: deterministic common/A4 replay and interrupted training/publication integration.
- [x] T06.4 — Run `pytest tests/test_training_resume.py -q`. **Acceptance:** deterministic resume matches uninterrupted fixtures; official initialization creation waits for verified model/runtime locks and probe-state reset.

Local evidence: manifest-backed inputs verify membership/content and use confirmed loader settings. Schema 3 checkpoints retain complete best/last epoch state, CPU-stable selected snapshots, model/optimizer/scheduler progress, all RNG and Mixup provenance. Epoch history records sample/step counts and anchor-permutation hashes. Run-scoped leases allow independent processes; authenticated initialization recovery rejects wrong owners and linked temporary files. Fixtures cover interrupted training/publication, the shared tuning/selection path (its protocol follow-up is tracked below), and official A4 training with 620 anchors, 100 updates and exact uninterrupted/resumed weights, history and Mixup decisions. Training/evaluation failure histories persist, and evaluation preserves caller RNG. Actual CUDA/site behavior remains deployment verification.

- [x] G-P1 — Close implementation P1 after T04 inspection machinery and T05/T06 local tests pass; actual UIT findings are tracked separately. Final GPU evidence remains role-specific V08–V10; this gate does not require DINO weights.

## P2 — E3 realization

### Local E3 implementation evidence

- The shared sampler/ledger engine implements reference and A1/A2/A3 final/hybrid pipelines, selected-strength dependencies, paired final RNG streams and separate reference/CADS namespaces. Integration covers retry and replay in both G09 directions, two-class A1/A2/A3 pools and singleton references without final augmentation.
- Pinned official-processor DINO extraction/mining publishes FP32 embeddings/centroids/similarities, row/model/processor-shape metadata and immutable confusers. A 2,480-reference mock checks full/partial batches, ties and cache replay. Actual access/processor/GPU compatibility remains V06/V10.
- CADS/CCFG fixtures check population statistics, schedules, CFG-derived distances, scales/interpolation, branch streams and one scheduler update per active timestep. Strict JSONL traces preserve job/role/step identities and nullable numerical failures; nonfinite predictions or overflowing FP32 norms enter the same five-attempt technical-rejection policy.
- A4 uses the exact A3 pool with unchanged labels/anchors/steps, pre-normalization mixing and independent per-epoch/batch/anchor decisions. Full orchestration replay is covered by `test_a4_pipeline.py`; no scientific pools or results were produced.

### T07 — CADS, CCFG and Geo guidance

**Implementation dependencies:** T05 interface or faithful mocked sampler; no actual diffusion model is required. **Targets:** `src/geobench/augmentation/guidance.py`, extend `augmentation/diffusion.py`, `tests/test_guidance.py`.

- [x] T07.1 — Test E3 Eq. (1)–(11), active-timestep endpoints/N=1, FP32 population statistics across all tokens/features, invalid/zero std rejection and fresh independent condition noise streams.
- [x] T07.2 — Test CFG-derived positive distance with CHW sum: baseline 0, raw positive `[1,1]`, CFG 2 gives `d_pos=8`; test adaptive scales, interpolation and exactly one scheduler step per active timestep. Evidence: explicit scale/interpolation assertions and shared-sampler step-count tests.
- [x] T07.3 — Implement confirmed branch roles, paired E2/A1/A2/A3 source/VAE/latent identities, independent reference/CADS namespaces, unchanged Geo prompts and per-timestep JSONL diagnostics. Preserve G08 Geo-specific conventions rather than upstream differences.
- [x] T07.4 — Run `pytest tests/test_guidance.py -q`. **Acceptance:** numerical fixtures and stream replay pass; prompt overflow is reported before any modification; no extra tuning or semantic filtering. Track real tokenizer audit as V07 and numerical evidence as V11.

### T08 — Reference bank, DINO mining and Mixup

**Implementation dependencies:** T02/T05–T07 interfaces or faithful fixtures; actual DINO access is a deployment gate. **Targets:** `src/geobench/augmentation/{mining,mixup}.py`, extend `diffusion.py` and trainer Mixup hook, `tests/test_mining_mixup.py`.

- [x] T08.1 — Implement/test CADS reference quotas/source cycles for every class and reference-only singleton handling. G09 reference collisions with frozen E2 final images retry the reference slot without mutating E2; final A1/A2/A3 collisions retry under D09.
- [x] T08.2 — Implement/test frozen official DINO processor/CLS extraction, FP32 normalization/centroids/cosines, zero-norm failure, exact-tie smallest other class ID and immutable cached confusers. Use mocks for implementation tests when real access is unavailable.
- [x] T08.3 — Implement/test A4 batch selection, same-class replacement partners, confirmed lambda support, pre-normalization mixing and independent checkpointed RNG. Assert unchanged labels, A3 pool, anchors and optimizer steps.
- [x] T08.4 — Run `pytest tests/test_mining_mixup.py -q`; verify NumPy array shapes/row mappings and strict JSONL diagnostics schemas. **Acceptance:** A1 final acceptance requires only reference-bank hashes, not DINO features/access; actual extraction requires V06/V10. Track real output evidence as V12.

- [x] G-P2 — Close E3 implementation after T07/T08 fixture tests and G08 convention review pass; actual access and runtime checks are deployment gates. Record V06/V07/V10–V12 statuses explicitly; unavailable DINO access blocks dependent scientific stages, not this fixture gate or independent work.

## P3 — Binding, Slurm and reporting integration

### T09 — Three-run strength selection, independent official training and pool identities

**Implementation dependencies:** T01/T03/T05/T06 contracts and T08 for A4, using fixtures where necessary. **Targets:** `src/geobench/{cli,config,artifacts}.py`, `tests/{test_config_artifacts,test_evaluation_reporting}.py`.

- [x] T09.1 — Verify exactly three full 20-epoch seed-2027 strength runs through the shared trainer/init. Score raw Validation Tail Macro F1 at each overall-validation-best checkpoint; earliest epoch ties and smaller strength ties. Missing/duplicate/invalid candidate evidence must block selection.
- [x] T09.2 — Verify full config/model/runtime/source/init/protocol, checkpoint model/optimizer/RNG, epoch traversal/steps, best/last/history and shared-pool fairness before selection. Publish schema 2/current selected-strength records; downstream train/evaluate/E3/freeze-selected-pool revalidate all three runs and reject legacy records. No tuning checkpoint promotion/test; all official E1E2 seeds train independently after selection.
- [x] T09.3 — Implement frozen descriptors for all 18 official identities and A4→A3 canonical pool binding; test no cycles, extra generation or duplicate Base identities. Evidence: 18-descriptor fixture, A4 pool/manifest/anchor-step binding, existing cycle/identity rejection regressions.
- [x] T09.4 — Run revised tuning/selection/config/binding and integrated tests. Acceptance: 3 tuning + 18 independent official = 21 executions excluding retries; initialization orchestration has four states; all tuning checkpoints validation-only; exact pool and report aliases preserved.

### T10 — Slurm templates, submission and recovery

**Implementation dependencies:** T01/T04/T09 descriptor contracts or faithful fixtures. **Actual submissions:** site smoke/probe submissions require V01–V03 and their role inputs; long scientific jobs additionally require V13 and role readiness. **Targets:** `scripts/slurm/{cpu.sbatch,gpu.sbatch,submit.sh}`, `tests/test_slurm_contract.py`, CLI descriptor handling.

- [x] T10.1 — Implement thin module/env/srun wrappers, frozen array-index manifests, resolved resource arguments, persistent logs and JobID/dependency ledger. Use one task/assigned MIG GPU and one writer per pool; no distributed execution framework. Evidence: mocked submission, verified resource/array limits, interpreter-seed dispatch and replacement ledger tests.
- [x] T10.2 — Test array identity stability, unknown resource rejection, single-writer ownership, lock verification despite `afterok`, incomplete-stage non-success and recovery with replacement JobID relationships. Use `afterany` only for incident collection.
- [x] T10.3 — Individually run `bash -n scripts/slurm/cpu.sbatch`; record its exit status and require zero. Evidence: local Git Bash exit 0.
- [x] T10.4 — Individually run `bash -n scripts/slurm/gpu.sbatch`; record its exit status and require zero. Evidence: local Git Bash exit 0.
- [x] T10.5 — Individually run `bash -n scripts/slurm/submit.sh`; record its exit status and require zero. Recheck every added/modified Slurm shell script individually as well. Evidence: local Git Bash exit 0.
- [x] T10.6 — Run `pytest tests/test_slurm_contract.py -q`. **Acceptance:** all three independent syntax checks and contract tests pass; actual compute-node smoke/signal/requeue tests remain V13, not implied by shell parsing.

### T11 — Evaluation, exports and final reporting

**Implementation dependencies:** T02/T03/T06/T09 interfaces or faithful fixtures; actual trained models are not required for local tests. **Targets:** `src/geobench/{evaluation,reporting}.py`, `tests/test_evaluation_reporting.py`.

- [x] T11.1 — Test missing/duplicate IDs, wrong labels, nonfinite logits, row-map mismatch, raw `[N,124]` logits and full `124 × 124` confusion consistency; recompute CSV rankings/metrics from raw outputs. Evidence: prediction export/recomputation tests, including deliberately re-signed fixture files with incorrect labels/row maps.
- [x] T11.2 — Implement Evaluation §§2–8 inference, per-run artifacts, coverage verification, atomic evaluation locks, main/ablation aliases, group/per-class tables and reporting without checkpoint reselection.
- [x] T11.3 — Test full-precision raw values versus two-decimal percentages, sample std, N/A versus incomplete results, exactly three seeds, no unselected-candidate test and per-run test eligibility without an all-18 barrier. Evidence: metrics/reporting fixtures, missing-seed rejection, aliases and individual independent E0/E1E2 evaluation integration.
- [x] T11.4 — Run `pytest tests/test_evaluation_reporting.py -q`, then integrated `pytest tests -q`. **Acceptance:** confirmed acceptance checks across all five specs have test/evidence coverage; templates contain no invented results.

- [x] G-P3 — Reconfirm local implementation integration after revised T09–T11, REV01–REV06, final-source full-suite and shell checks pass. The historical baseline acceptance does not close this revision gate. Deployment separately requires actual V evidence and four pristine initializations after discarding probe state.

## Code-first transition evidence — 2026-11-28

- Consolidated local integration now includes official descriptor, tuning and selected-pool interfaces (current protocol acceptance is tracked by the revision tasks), A4 pool binding, frozen Slurm arrays/submission intents and replacement ledgers, fixed-checkpoint evaluation/raw exports, and recomputed eighteen-run reports. CLI interfaces are in `docs/PIPELINES.md`.
- Training checkpoint schema 3 retains the complete best-epoch optimizer/RNG/history snapshot on CPU for stable publication recovery. Training's frozen validation snapshot is separate from evaluation's finalized `metrics.json`; no locked training artifact is rewritten for test results.
- Shared-provider classifier/diffusion/DINO probe orchestration, model snapshot materialization, environment/runtime freezing, read-only private-site inspection and scoped readiness receipts now exist. Tests use mock site/model observations. They do not verify UIT, model compatibility or actual Slurm behavior.
- Earlier local integration regression: **190 passed**. Each of the three Slurm shell files passed its own `bash -n` invocation with exit 0. No jobs were submitted, no UIT deployment was performed, and no original dataset files were modified.
- Subsequent consolidated conformance work completed those local implementation gaps. Independent read-only review found runtime-enforcement, signal-forwarding, identity/authority, path-containment and reporting gaps; each was fixed and regression-tested. Current implementation gates refer only to local fixture readiness, never actual UIT or scientific completion.

- Documentation aligns implementation, deployment verification and separately approved scientific execution milestones. Existing T01–T11 and V/R/F identifiers and prior test evidence are retained.
- Snapshot staging supports file symlinks only within an explicitly trusted cache root, copies verified bytes into the new model root and rejects escaping links. Actual site/storage/model/GPU evidence remains pending.
- Automatic approval review initially rejected a T05 command by citing the earlier T04-only instruction. The user subsequently reaffirmed broader authorization; no authorization blocker remains for local implementation.

## Historical local implementation acceptance — commit 6f8a070

The pre-revision baseline at **commit `6f8a070`** recorded **219 passed in 126.88 seconds**, exit 0, using Python 3.13 / PyTorch 2.8.0 CPU fixture providers. Command: `python -S -m pytest tests -q --tb=short`, local dependency paths on PYTHONPATH and OMP_NUM_THREADS=1. Its focused generation/feature/reporting checks recorded 12/12 and the three Slurm files each passed `bash -n`. This is historical evidence only; it does not validate the new protocol or review fixes and is not the final-source test count.

Historical fixture coverage included locked data/images/metrics, model staging/runtime checks, shared generation/training/resume, guidance/mining/Mixup, descriptors, Slurm orchestration and raw-output reporting. Tiny CPU providers and synthetic images establish local behavior, never actual EfficientNet/diffusion/DINO compatibility or UIT performance. The A4 fixture retained 20 epochs,620 anchors,100 updates and exact replay comparisons. No deployment/scientific evidence was produced.

## Protocol and review follow-up acceptance — 2026-11-30

- [x] REV01 — Verify config/spec/master/CLI agree on strengths 0.25/0.35/0.50, tuning seed 2027, three full 20-epoch shared-trainer runs, four pristine initializations, independent official 42/123/2026 and total 21 executions. Removed promotion/alternative commands must be unavailable. Preserve shared real/E1/selected-E2, A3/A4 pools and Base aliases.
- [x] REV02 — Verify strict checkpoint/config/model/init/protocol/runtime/source/optimizer/RNG/scheduler/traversal/best-last lineage and fairness at selection; reject malformed/re-signed evidence and invalid RNG restoration. All consumers revalidate current three-run selection; tuning checkpoints never enter official test.
- [x] REV03 — Verify diffusion both native sizes × all strengths × A2/A3 with matched source-country metadata and three branches; classifier 128 + 1 train/inference/A4 path; DINO 32 + 1 FP32/768/official processor. Reject missing dependencies, config/source/package/model/GPU/CUDA/allocation/profile drift and invalid measurements; conformance flags alone cannot open role readiness.
- [x] REV04 — Verify signal before epoch 1 produces no epoch 0 checkpoint, generation drains at slot boundary with resumable ledger/no partial completion, both wrappers forward USR1/TERM safely and preserve worker exit. Reject impossible walltime/signal windows; replacements require same owner/latest compatible unfinished tasks, terminal sacct and no live squeue JobID. Pending/unknown/duplicate intents remain blocked.
- [x] REV05 — Verify diagnostics survive finite/raw/derived numerical failure with nullable invalid fields, first-failure provenance, condition/CADS stream identities and one scheduler update. Log exact cross-variant peer collisions without rejection; final report recomputes `cross_variant_duplicates.json` over all frozen official pools, covering concurrent peers, while G09/reference-final and five-attempt restrictions stay unchanged.
- [x] REV06 — Run final-source full regression, each Slurm shell syntax check, diff/whitespace/docs-protocol consistency and public-identifier checks; record exact command/count/status here and reconcile T/G implementation gates. No local result marks V/R/F or scientific gates complete.

Final-source full regression: **351 passed in 245.51 seconds**, exit 0. Command: `python -S -m pytest tests -q --tb=short`, with `PYTHONPATH=src;../.local_deps;C:/Users/Windows/Downloads/Lib/site-packages` and `OMP_NUM_THREADS=1`. The preceding integrated run also passed 351/351; the final run followed the last source-byte cleanup because runtime receipts hash source files.

Evidence includes the unmocked selection guard in the three-run tuning → selected-pool freeze → independently trained official E1E2 triplet → official evaluation fixture; direct production DataLoader acceptance of seed 2027; corrupted/re-signed checkpoint, optimizer, RNG and sampler rejection; four pristine initialization states; both native sizes × all strengths × A2/A3 shared-provider probe mocks; role-specific runtime/allocation rejection; strict rejected/interrupted G10 traces and same-slot replay; informational cross-variant duplicates, including final concurrent-pool audit; and real local Bash USR1/TERM forwarding fixtures. Isolated A4/generation tests explicitly mock upstream search; the full tuning integration does not. Tiny CPU model/image providers are local implementation evidence only.

Each of `scripts/slurm/cpu.sbatch`, `scripts/slurm/gpu.sbatch` and `scripts/slurm/submit.sh` independently passed `bash -n`, exit 0. Independent review findings were fixed and re-reviewed with no remaining important findings. Diff/whitespace and obsolete-protocol scans passed; known private deployment identifier/key scans returned no matches. `configs/methods.json` and the working metrics implementation are unchanged; the only research configuration revision is the explicitly authorized tuning protocol.

V01–V13, R01–R14, F01–F04 and scientific G-P4/G-P5 remain unchecked. No deployment, live Slurm inspection/submission, scientific run, model download or original-dataset modification was performed. Only public source, configurations, scripts, tests and documentation are published.

## Detailed implementation order — local only

1. Complete T04–T06 shared contracts and functional pipelines using synthetic inputs and mocked or locally available models; missing providers may be implemented in parallel through stable interfaces.
2. Complete T07–T08 against the shared sampler and trainer, testing equations, RNG, references, mining and Mixup with deterministic fixtures.
3. Complete T09–T11 descriptor binding, recovery/Slurm scripts, evaluation and reporting against fixture artifacts. Run every required script syntax check and the integrated regression suite.
4. Review and push the complete implementation. Only then start the separately tracked deployment verification stage below; failures trigger fixes, local regressions, a new commit and server retest. Never infer actual verification from fixtures.

## Deployment and server integration — after implementation

UIT deployment and independent CPU/GPU verification are now authorized. DINOv3 access is pending approval; its dependent stages remain pending. Scientific benchmark runs still require separate approval. Use only verified private workspace/data inputs and retain all deployment outputs under the designated project checkout.

After T01–T11 and local integration tests pass, commit/push the code, deploy a separate checkout to UIT, inspect actual environment/data/storage/model/Slurm inputs and perform CPU/GPU smoke and small shared-code end-to-end tests through Slurm. Diagnose observed failures, add local regression tests, commit/push and retest on server. Actual V-gates stay unchecked until evidence is saved. Full scientific runs require separate user approval.

## Outstanding verification register — actual evidence required

Each item remains unchecked until evidence is saved under the new artifact root. These gates do not block implementation or local mock/fixture tests. These are verification requirements, not permission to revise D01–D10, G01–G10 or EVAL-D01/D02.

- [x] V01 — **Connection/paths; owner T04; blocks server operations.** Verify UIT VPN, SSH alias `uit` → `<PRIVATE_ACCOUNT>@<PRIVATE_UIT_HOST>:22`, key reference `<PRIVATE_SSH_KEY_PATH>`, login identity `<PRIVATE_LOGIN_HOST>` and `/datastore/<PRIVATE_ACCOUNT>/<PRIVATE_WORKSPACE_OWNER>/`. Keep keys/tokens out of artifacts. Confirm the designated project checkout and the separately verified private original-dataset path; read the original dataset without copying or modifying it.
- [ ] V02 — **Storage; owners T01/T04; blocks actual publication.** Confirm new version root under `<PRIVATE_PROJECT_CHECKOUT>/uit-artifacts/`, free bytes/inodes, model-cache paths, compute-node visibility and atomic/ownership semantics. Estimate output/checkpoint/diagnostic storage; never overwrite/reuse old experiment artifacts or delete them to make space.
- [ ] V03 — **Slurm resources; owners T04/T10; blocks submissions.** Load `slurm/slurm/25.05`; verify account `uit`, partition `normal`, H200 MIG compatibility, CPU count/host RAM, array/concurrency limits and effective account/partition/QoS walltime. Revalidate the observed three-day limit and request the maximum permitted walltime, `3-00:00:00` if confirmed; do not substitute an arbitrary shorter limit.
- [x] V04 — **Dataset/decoder; owner T02; blocks data freeze.** Verify actual 49,997 JPG/124-class inventory, readability, decoder identity, both content hashes, duplicate feasibility/labels, split quotas and support sets. Publish audit/data/E0 locks only after all checks pass.
- [ ] V05 — **Environment/base models; owners T04/T05/T06; blocks affected model use.** Inspect existing environment via `source /datastore/<PRIVATE_ACCOUNT>/miniconda3/etc/profile.d/conda.sh` then `conda activate geoguessr-bench`. Record actual Python/package origins, Conda/pip exports, PyTorch/CUDA/cuDNN/driver compatibility and deterministic API behavior. Resolve immutable EfficientNet weights and concrete SD1.5 repository/revision/components/hashes/cache paths. Reuse only if compatible; otherwise validate a version-specific clone rather than silently changing the shared environment.
- [x] V06 — **E3 V01 / DINO access; owners T04/T08; blocks extraction/mining only and their consumers.** Materialize `facebook/dinov3-vitb16-pretrain-lvd1689m` revision `5931719e67bbdb9737e363e781fb0c67687896bc`; verify actual weights/config/official processor contents, hashes, cache path and processor input shape. No checkpoint/processor fallback. Missing access does not block E0, E1E2, CADS reference generation, A1 or mock-based tests.
- [ ] V07 — **E3 V02 / tokenizer audit; owners T04/T07; blocks affected prompt roles.** Audit every rendered base/Geo/confuser/artifact prompt with the actual SD1.5 tokenizer, including special tokens and limit 77. Preserve master strings; report overflow before modification and obtain separate approval for any revision. Geo-only overflow blocks A3/A4, not valid base/A1 stages.
- [x] V08 — **Diffusion GPU probe; owners T04/T05/T07; blocks scientific generation.** Slurm shared sampler must cover both real native sizes 1536 × 662/1030 × 703 × strengths 0.25/0.35/0.50: six A2 workloads verify independent Base/A1/A2; add six A3 workloads only when Geo token audit passes. Geo-only overflow must not block Base/A1/A2, matched source/class/country and three guidance branches. Record padding/output shapes, configured/active/guidance steps, per-workload elapsed time, warmup discard, total throughput/peak allocation and full runtime/model/config/source dependencies. Compare reviewed profile/runtime to V03/submission profile and actual scontrol typed AllocTRES allocation, not flags. Preserve prompts/technical-only QC; no DINO model needed for sampler probe.
- [ ] V09 — **Classifier GPU probe; owners T04/T06/T08; blocks tuning/main training.** Measure actual shared loader/trainer/A4 hook at train/update batches 128 + 1 and inference 128 + 1, inputs[B,3,384,896], logits[B,124], FP32/AMP OFF and real optimizer allocation. Bind actual package/source/model/config/GPU/CUDA/allocation/profile identities, discarded warmup and finite memory/count/time/throughput. Measure worst epoch/checkpoint grace; lock one classifier profile, discard all probe model/optimizer/BatchNorm/RNG and reload pristine initialization. Runtimefreeze rejects probe/runtime/config drift.
- [ ] V10 — **DINO GPU probe; owners T04/T08; blocks actual extraction.** Measure pinned official model/processor, frozen FP32 batches 32 + 1, CLS[B,768], actual processor shapes/dtype. Bind full reviewed runtime/model/source/config and allocated profile identities with valid memory/timing/counts/dependencies. DINO failure does not block independently verified diffusion/classifier/base/A1 work.
- [x] V11 — **E3 V03 / numerical conformance; owners T03/T07/T08; blocks corresponding E3 mechanisms.** Save Eq. (1)–(11), statistics/norm failures, branch/paired RNG, retry and Mixup test evidence. Preserve G08's already-documented static upstream comparison; do not claim untested upstream runtime parity. Evidence: actual UIT job 305589 ran the full suite, 395 passed in 65.27s, and published deployment/verification/V11/lock.json with verbose test evidence, frozen source hashes and runtime dependency. This verifies the confirmed Geo contracts, not upstream runtime parity or completion of E3 scientific artifacts.
- [ ] V12 — **E3 V04 / materialized artifacts; owners T01/T05/T08/T11; blocks each artifact's consumers.** Verify actual bank index/hashes, NumPy arrays/row maps/shapes, strict per-timestep JSONL, candidate ledgers, pool/run/evaluation locks and resume states as each stage publishes them. Fixture outputs do not substitute for production artifacts.
- [ ] V13 — **Recovery/site smoke; owners T06/T10; blocks long workloads.** Verify harmless Slurm compute-node smoke, signal forwarding, requeue permissions, persistent checkpoints, safe writer recovery and downstream rejection of incomplete work. Verify batch-shell B:USR1, safe USR1 forwarding for TERM, child shutdown and nonzero incomplete-stage exits; generation drains at safe slot boundaries and pre-epoch signals create no epoch 0 checkpoint. Set signal grace using measured epoch/checkpoint time and reject a walltime too short for the warning window plus a safe epoch/checkpoint; replacement requires authenticated latest task identity, terminal sacct and no live/requeued squeue job; resume completed epochs/slots under the same identity. If a full epoch cannot fit maximum walltime, report/block rather than change research settings or add mid-epoch policy.

For V08–V10, begin with QoS `mig3-71`, GRES `gpu:3g.71gb:1`; if required, probe unchanged workloads on `mig7-141`, `gpu:7g.141gb:1`. Available `mig1-18`/`gpu:1g.18gb:1` and `mig2-35`/`gpu:2g.35gb:1` are not automatic fallbacks. Lock compatible role profiles before their experiments. GPU workloads run only through Slurm; unresolved constraints block affected work without changing confirmed training/generation settings.

## P4 — Scientific design checklist (amended TI identities; E3 classifiers remain cancelled)

**Targets:** new-root `deployment/jobs/`, `splits/`, `pools/`, `augmentation/`, `initializations/`, `runs/`, `logs/`; use plan §4 stage graph and §5 protocol. Each stage verifies its own lock dependencies; scheduler status alone never opens the next gate.

| Official condition | Seed 42 | Seed 123 | Seed 2026 | Identities |
|---|---|---|---|---:|
| E0 | E0/42 | E0/123 | E0/2026 | 3 |
| E1E2 = Base | E1E2/42 | E1E2/123 | E1E2/2026 | 3 |
| E3-A1 | A1/42 | A1/123 | A1/2026 | 3 |
| E3-A2 | A2/42 | A2/123 | A2/2026 | 3 |
| E3-A3-TI | A3-TI/42 | A3-TI/123 | A3-TI/2026 | 3 |
| E3-A4-TI | A4-TI/42 | A4-TI/123 | A4-TI/2026 | 3 |
| Total | 6 | 6 | 6 | 18 |

- [ ] R01 — **Deps:** T01–T03, V01–V04. Freeze actual new inventory/split/supports and shared E0 real pool. **Gate/test:** verify data locks, hashes, quotas and no file/pixel duplicate leakage; no old split reuse.
- [ ] R02 — **Deps:** R01, T04/T06/T10, V05/V09/V13, applicable G-P3 evidence. Freeze runtime/profile/source locks and create four pristine shared initializations:official 42/123/2026 and independent tuning 2027. **Gate/test:** reload/hash equality per seed; reject residual probe state.
- [ ] R03 — **Deps:** R02. Train E0 for all three seeds using only E0 membership. **Gate/test:** E0 acceptance criteria, full schedules, best/last/history/checkpoint locks and resume evidence. This branch does not wait for diffusion or DINO access.
- [ ] R04 — **Deps:** R01, T05. Generate/freeze the single shared E1 pool. **Gate/test:** exact eligible-class quotas, transform/attempt ledgers, technical QC and unchanged real membership.
- [ ] R05 — **Deps:** R04, T05/T10, V05/V07 base roles/V08/V13. Generate/freeze three E2 candidate pools at strengths `{0.25,0.35,0.50}` and hybrid manifests. **Gate/test:** paired source/VAE/latent identities, same E0/E1/budgets, complete quotas and verified locks; one writer per pool.
- [ ] R06 — **Deps:** R02/R05,T09,V09/V13. Run exactly three strength candidates, strengths 0.25/0.35/0.50 × tuning seed 2027, each full 20-epochs via shared trainer and paired pristine init 2027. **Gate/test:** validate full lineage/fairness, overall-best earliest checkpoint and raw tail score there; every tuning checkpoint remains validation-only and is never tested.
- [ ] R07 — **Deps:** all R06 outputs. Verify all three full-run checkpoint/config/model/init/protocol/optimizer/RNG/traversal/best-last/fairness evidence; select raw validation tail score, exact tie smaller strength. Freeze selected-strength and unchanged selectedpool, then independently train official E1E2 seeds 42/123/2026 from pristine states. **Gate/test:** selection precedes all official augmented training; no tuning promotion/checkpoint reuse/test; three valid official E1E2 checkpoint identities.
- [ ] R08 — **Deps:** selected-strength/selected-pool outputs of R07, T07/T08, V07 base roles/V08/V11; does not wait for official E1E2 training completion. Generate/freeze the CADS-only 124 × 20 reference bank using selected E2 final hashes for G09. **Gate/test:** exact quotas/namespace/isolation and reference–E2 duplicate rejection. No DINO checkpoint dependency and no dependency on A1 final pool.
- [ ] R09 — **Deps:** R08 and selected base locks. Preserve the unchanged A1 final/hybrid pool and its bank-hash QC identity. Its three classifier identities remain part of the design, but all E3 classifier jobs are cancelled and unauthorized for submission. Future training requires a new instruction plus verified own-pool/runtime/initialization evidence.
- [ ] R10 — **Deps:** R08, V06/V10. Extract/cache DINO features, centroids, similarities and Top-1 confusers. **Gate/test:** actual arrays/mappings/FP32 norms/ties and mining locks per E3 §5; no reference images become classifier training inputs.
- [ ] R11 — **Deps:** selected-strength/selected-pool outputs of R07 and completed R10, plus TI01–TI04 for A3-TI. Preserve unchanged A2 and A3-manual artifacts. Generate/freeze A3-TI only through TI05 with final registered bundle and the same bank/confusers/strength 0.35/budgets/paired streams/technical QC/attempt cap. Manual tokenizer evidence does not close TI token audit.
- [ ] R12 — **Deps:** R11 A3-TI pool and TI05. Bind E3-A4-TI to exact E3-A3-TI canonical manifest/content with separate alias lock; generate no new images. Verify same anchors/optimizer-step design and unchanged Mixup. Preserve historical A3-manual/A4 namespaces; classifier execution remains stopped.
- [ ] R13 — **Stopped:** all A1/A2/A3-TI/A4-TI classifier jobs remain cancelled and unauthorized for submission/resubmission. Their twelve independent seed identities are scientific design requirements only. A future explicit instruction plus R02/own-pool/final-bundle lineage is required before execution; then verify the unchanged common full schedule/resume and exact A3-TI/A4-TI pool/step equality.
- [ ] R14 — **Deps:** T11 and each independent frozen official best checkpoint from R03/R07/R09/R13. Export fixed real validation/test and required metrics/artifacts. **Gate/test:** raw coverage/recomputation/full label space, current selection/dependency lineage for augmented runs and strict tuning test isolation. Eligible per-run evaluation need not wait for all 18 official runs.
- [ ] G-P4 — Verify 18 independent official identities/evaluations plus 3 full seed 2027 tuning records:21 executions excluding retries. Verify shared E0/E1,budgets,frozen strength,A2cache,A3/A4pool/steps and all-pool cross-variant diagnostics; record failures/shortages without changing methodology.

## P5 — Final acceptance and handoff

**Depends on:** G-P4, T11 and all applicable verification evidence. **Targets:** new-root `reports/`, evaluation/report locks and deployment/artifact index; follow Evaluation §§6–10 and plan §§8–9.

- [ ] F01 — Recompute official metrics from preserved raw outputs; verify full three-seed aggregation, support tables, per-class/group results and confusion matrices. **Test/gate:** no missing seeds, invented values, unsupported-class zeros or precision loss in raw files.
- [ ] F02 — Publish main E0/E1E2/A4 and ablation Base/A1/A2/A3/A4 tables with confirmed percentage formatting. **Test/gate:** aliases resolve existing official evidence without new runs; all required reporting artifacts and locks, including final all-pool cross_variant_duplicates.json, verify; diagnostics do not add a QC rejection or alter G09.
- [ ] F03 — Audit acceptance criteria in all five specs and close V01–V13 with actual evidence or explicitly report blocked/incomplete stages. **Test/gate:** no unresolved applicable verification can coexist with a benchmark-complete claim.
- [ ] F04 — Assemble source/config/environment/model snapshots, verified UIT resource/max-walltime profile, JobID/dependency ledger, artifact index, checkpoints/resume states and final reports. Preserve unselected/rejected evidence; do not clean or upload artifacts as a side effect.
- [ ] G-P5 — Declare completion only after F01–F04 and actual 18-run evaluation/report locks pass. Passing code tests or writing this checklist alone is not benchmark completion.

## Independent UIT deployment follow-up — 2026-11-30

- [x] Local fixes: Geo-only tokenizer overflow retains Base/A1/A2 diffusion coverage and audit evidence; A3 remains separately gated. Probe reruns publish immutable observation receipts with optional `--receipt-id`; reviewed runtime freeze uses explicit `--probe-lock`. Earlier fixed receipts are preserved, and no latest-pointer selection is inferred.
- [x] Local full regression: **372 passed in 199.26 seconds**, exit 0 (`python -S -m pytest tests -q --tb=short` with the documented local dependency paths). Independent receipt review found no important defects. Research configuration files, prompts and metrics are unchanged.
- [x] Actual read-only SSH/environment/resource inspection and isolated checkout established. Public documentation contains no private host/account/workspace identifiers. Private scripts/logs remain in ignored `.uit/`; owner credentials, caches and published observations are in ignored `uit-artifacts/` under the designated project.
- [x] Historical UIT CPU smoke at the deployed baseline: job 218621 completed with 57 tests passed. Its temporary directory and pending jobs 218633/218644 were removed/cancelled at the user's request; current verification uses the designated project directory.
- [x] Independent pinned SD1.5 and ImageNet classifier model materialization: CPU setup job 218854 completed with exit 0 and published model locks. This does not establish GPU compatibility or close all of V05.
- [ ] Actual read-only full inventory/duplicate/split and compute-storage audit: job 218866 is running; V02/V04 remain open until evidence is reviewed, including quota and ownership semantics.
- [ ] GPU infrastructure smoke on the confirmed 3g and 7g profiles: jobs 218842 and 218843 are queued (resources/priority). V08/V09/V13 remain open; no measured GPU result is inferred from submission.
- [ ] Deploy the reviewed fixes, rerun CPU regression on UIT, then run applicable shared-provider GPU probes once their data/storage/model/resource dependencies are verified. Retain each profile's receipt separately.
- [ ] DINOv3 access: user reports successful Hugging Face authentication; gated-model approval is pending. Keep V06/V10 and dependent extraction/mining stages pending. Do not substitute a model or change research settings.

Actual V01–V13 gates remain individually unchecked until complete, immutable supporting evidence exists. No scientific tuning, official training, full augmentation pools or benchmark evaluation has been launched.

### Actual CPU retest and artifact-root correction

- UIT job 218908 completed with exit 0: **374 tests passed in 66.18 seconds** on the compute-node environment, testing commit `ca603f3`. The platform-specific test count differs from the local 372-test run; neither implies GPU verification.
- Tokenizer observation job 218919 failed because the initial artifact root was beneath a hidden directory, which the authoritative lock contract rejects. The existing artifact tree was moved within the designated project to nonhidden `uit-artifacts/`, preserving its files/locks. A temporary private compatibility link supports the already running read-only inventory audit. No verifier relaxation or dataset change was made.
- Added a regression demonstrating rejection of hidden authoritative roots and successful publication/verification from the prescribed nonhidden project artifact directory; focused receipt regressions **2 passed**.
- Tokenizer retest job 218940 completed with exit 0. The pinned SD1.5 tokenizer audited all 124 actual country names and unchanged prompts: Base maximum 26 tokens, Geo maximum 53, no overflow. Full token IDs/text/counts and model dependency are retained privately. Geo-overflow isolation is covered by regression tests; the actual current prompt set has no overflow.
- GPU smoke jobs 218842/218843 remain queued; V08/V09/V13 are not closed. DINOv3 model access approval remains pending; no substitute is used.

### Current deployment scope update

The user waived quota inspection for the current command. Remove quota inspection from this execution's pending work; do not record quota as verified or change confirmed research settings. Continue the other storage, data, environment and runtime checks. The user reports DINOv3 approval; actual authenticated access and materialization must still be verified before closing V06/V10.

### Authenticated pinned DINO verification — 2026-11-30

- Actual authentication was verified against the user-specified private account without displaying the token. The private project wrapper explicitly loads `HF_HOME`, `HF_TOKEN_PATH` and `HF_HUB_CACHE` for each relevant SSH/Python/Slurm invocation. No token, private HF path or account identifier is committed.
- Slurm setup job 223013 completed with exit 0 and published the exact pinned DINOv3 model/config/official-processor snapshot (three files). CPU component smoke 223024 returned FP32 CLS `[1,768]` with processor input `[1,3,224,224]` on one read-only training image; no features were retained for scientific mining.
- Observed operational issue: `sbatch --wrap` uses POSIX sh, so `source` was unavailable. A private executable Bash wrapper now loads the HF environment independently of inherited shell state. Clean retest job 223035 completed with exit 0; no shared environment or research settings were changed.
- Review job 223046 completed with exit 0 and published immutable `deployment/verification/V04/lock.json` and `deployment/verification/V06/lock.json`. V04 includes full inventory hashes, component isolation, exact per-class quotas and split support evidence; V06 binds pinned weights/config/processor and actual CPU shape evidence. This closes the read-only V04 and model-access/component V06 checks, not the GPU V10 gate or common-data/E0 publication.
- Actual full inventory: 49,997 images / 124 classes; train 39,978, validation 5,007, test 5,012. Source dataset remains unchanged.
- GPU component probe 223081 was submitted for frozen FP32 DINO batches 32 + 1 with the shared extractor, disposable state and explicit private HF environment. It is pending scheduler allocation; V10 remains unchecked. GPU infrastructure jobs 218842/218843 also remain queued. No queued job is counted as verified.
- Storage quota inspection is excluded from the current command per the user's instruction; no quota verification is claimed. No alternative DINO model, reference bank, confuser mining, tuning run, official training or scientific benchmark was launched.

### Parallel remaining checks and observed Slurm/classifier constraints

- Completed checks are reused rather than resubmitted: diffusion job 224497 finished exit 0 with the full native-size/strength/A2/A3 smoke grid; DINO GPU job 223081 finished exit 0 with FP32 batches 32 + 1. These are component observations, not scientific pool/training completion.
- Classifier/A4 probe 224579 used unchanged batch 128, FP32 and confirmed input geometry on 3g.71gb and failed with CUDA OOM at approximately the 69.75 GiB device limit. The identical workload was submitted on the allowed 7g.141gb fallback as job 224644. Keep one shared classifier profile for all tuning/official runs once verified; do not reduce batch size or precision.
- Independent shared-filesystem contract job 224580 completed exit 0: **68 tests passed** on UIT artifact storage. Other users' or unrelated existing jobs were left untouched; scheduler association job limits may serialize otherwise independent checks.
- Actual signal/requeue fixture 224623 failed before launching the worker: installed `srun` **25.05.8** rejects `--ignore-signals=TERM`. Removed the unsupported option from both production wrappers; retained batch USR1/TERM forwarding, early warning and exit-code preservation. Hard scheduler termination may kill a step before its boundary, in which case recovery must replay from the last committed epoch.
- Compatibility regression first reproduced unsupported-option failures with a strict Slurm-25.05 test double. After the fix: **46 Slurm contract tests passed**, and cpu/gpu/submit scripts each passed `bash -n`, exit 0. Actual site requeue retest and final server regression follow deployment; pending jobs do not close V09/V13.

### 2026-12-02 operator-approved storage gate correction

Removed storage-quota inspection from data publication and role readiness; available bytes/inodes and actual filesystem ownership/publication checks remain required. Regression reproduced rejection without quota_ok (two failures before the fix); all 378 local regression tests pass after the fix. No split quotas, augmentation budgets, strengths, seeds, model or training settings changed. Actual full-epoch/checkpoint timing job 248100 is queued; this is a disposable measurement, not an E0 scientific run. E0/tuning checkboxes remain open until their actual locks exist.
### 2026-12-02 queued preparation and automatic approved submissions

- V01 is supported by the published private-site and V01 locks: actual authenticated SSH/login, separate designated checkout and verified original dataset path. Private deployment identifiers remain outside Git.
- Corrected private wrapper startup for Slurm's copied spool script and tested execution from a temporary spool location. Failed initial job 248400 and its affected queued dependents are retained in the private attempt ledger; only those owned jobs were replaced.
- Bootstrap job 248416 is running with actual storage/V02, site/V03 and scoped CPU recovery observations published. Data-readiness and common split/E0 publication are still in progress; these pending locks are not claimed complete.
- Queued independent final-source regression job 248417; canonical classifier/diffusion/DINO probes 248418/248419/248420 wait for bootstrap's actual data inputs. Existing disposable full-epoch/checkpoint timing job 248100 remains queued. Association job limits are enforced by Slurm; no unrelated jobs were cancelled.
- A leased private submission client waits without holding a Slurm allocation. It submits independent ready E0/E1/E2 tasks, measures the actual tuning pool separately, then submits exactly three seed-2027 tuning runs via production frozen-array/readiness/submission contracts. It retains intents and JobIDs, refuses unknown-outcome retries and does not submit official E1E2/E3 runs, tests of tuning checkpoints or full benchmark reporting. E0/tuning are not marked submitted until actual scheduler receipts exist.
- Full local regression: 378 passed. Actual revised server regression is pending job 248417; no pending job closes an evidence gate. Source/settings stay pinned while the dispatcher is active.
### 2026-12-03 Pillow environment inspection fix

- Actual bootstrap 248416 completed in 28m44s and published data-readiness/common split/E0 inputs. Shared E1 job 248724_0 completed in 20m21s and published its pool lock. Actual server regression 248417 passed 380 tests on the preceding source revision.
- Canonical diffusion 248419 and DINO 248420 probes completed, but E2 submission correctly rejected unresolved Pillow import metadata. The distribution is named Pillow and its Python import is PIL; installed version alone did not satisfy runtime readiness. Added a real-package regression which failed with origin=None before correcting the shared inspector. All 379 local regression tests pass with the correction.
- The fix retains strict runtime/source/model/configuration checks. Old published probe/review locks are preserved; fresh source-bound probe receipts and versioned private review/submission-site records are required. No research settings, original dataset or scientific artifact contents are rewritten.
- E0/tuning remain pending actual 7g allocation and their required runtime/initialization/timing evidence. The approved execution scope remains three E0 seeds, necessary shared E1/three E2 candidate pools, and three seed-2027 tuning runs; no automatic official E1E2/E3 or full benchmark launch.
### 2026-12-03 actual post-fix regression and E2 submission

- Full actual UIT regression 254518 passed 381 tests on source ca9185c. Fresh source-bound diffusion probe 254516 completed in 5m01s and DINO probe 254517 in 19s. Prior published receipts remain untouched.
- V08 is supported by canonical diffusion receipt deployment/probes/diffusion/observations/canonical-254516/lock.json and the explicitly selected versioned V08/submission-site review. Production submit_array accepted the complete current runtime/package/source/configuration/model/native-workload/resource evidence; the Pillow-origin rejection is resolved without weakening readiness validation.
- Slurm accepted E2 array 254551, indices 0/1/2 mapped to strengths 0.25/0.35/0.50, mig3-71, GPU 3g.71gb, 8 CPUs and maximum 3-day walltime. Index 0 is running; indices 1/2 are queued. The retained authoritative submission intent matches the frozen E2 array. The private dispatcher continues finalizing the submission receipt and will retain its returned JobID before progressing.
- This is scientific E2 candidate generation, not classifier tuning. R05 remains unchecked until all three complete pool locks and quotas verify. E0 and tuning have not been submitted: disposable epoch timing 248100 and classifier probe 248418 still await 7g resources, and tuning additionally requires all candidate pools and pristine initialization 2027. The active client retains automatic submission within the previously approved scope.
### 2026-12-05 disposable epoch-probe repair

- Classifier probe 248418 completed successfully and the shared runtime/pristine initialization records now exist. All three E2 candidate pools are complete. No tuning checkpoints or selected-strength record exist yet.
- Disposable timing jobs 248100 and 263979 failed at validation because the private measurement wrapper passed class-ID-to-group-name metadata instead of the production group-name-to-class-ID-list contract. The production trainer already builds the correct groups; metrics and research configurations were not changed.
- A private regression failed on the old mapping, then passed after comparing the corrected groups with frozen class_groups.csv and exercising the unchanged production metrics over all 124 classes. A second fixture verifies that the dispatcher prefers the fresh E0 timing receipt rather than waiting permanently for failed job 248100.
- Failed-attempt scripts, submission records and terminal accounting are retained privately. Replacement timing jobs 275314 (E0 scope, seed 42) and 275315 (tuning-pool scope, seed 2027) were submitted; the first is running and the second is pending resources. These are disposable measurements, not scientific E0/tuning runs. The submission client was restarted with the repaired receipt routing. Training and strength-selection gates remain unchecked pending actual successful evidence.
### 2026-12-06 official E1E2 and supplementary E1-only authorization

Selected strength 0.35 is frozen. All three E0 and three seed-2027 tuning runs completed successfully. The user now authorizes official E1E2 plus supplementary E1-only, each at seeds 42/123/2026. Main benchmark conditions and configurations remain unchanged; the supplement is specified in AUXILIARY_E1_ONLY.md and is excluded from the main report.

- [x] AUX-E1.1 — Implement separate auxiliary real+E1 pool, retaining exact real membership for all tail/singleton classes; no E2, references or Mixup. Reuse frozen per-seed initialization, shared loaders/model/train_epochs/metrics and artifact contracts. Snapshot the auxiliary driver and derived shared Slurm wrapper outside the frozen core package.
- [x] AUX-E1.2 — Verify membership/provenance/quota rejection, actual shared-core interrupted/resumed training, isolated publication, strict programmatic configuration validation, immutable submission records, unknown-outcome protection and terminal-only replacements excluding completed seeds. Evidence: 14 focused tests; final full local regression 393 passed. Independent review finding on recovery was reproduced with four failing tests, fixed and re-reviewed with no remaining Important findings.
- [x] AUX-E1.3 — Freeze actual auxiliary pool/protocol/site references and submit three E1-only runs; retain actual JobIDs and pending/completed distinctions. Actual preparation job 291726 completed exit 0; pool contains 39,978 real + 1,513 traditional E1 + 0 synthetic images. Frozen protocol binds the verified classifier site/runtime and all three initializations. Slurm accepted seed 42 as 291789, seed 123 as 291810 and seed 2026 as 291832; these are queued submissions, not completed training.
- [ ] AUX-E1.4 — Verify all three full 20-epoch auxiliary checkpoint locks and compare validation metrics at each overall-best checkpoint with same-seed E0/E1E2. No tuning checkpoint test evaluation.

Official E1E2 preparation/submission job 291505 used the existing freeze-selected-pool, prepare-run, frozen-array and scientific submission interfaces. Slurm accepted array 292108, with indices 0/1/2 mapped to seeds 42/123/2026, using frozen strength 0.35 and independent pristine initializations. Its frozen hybrid pool contains 39,978 real + 1,513 E1 + 864 E2 images. Frozen core source and research configuration files are unchanged; this preserves source identity of already completed scientific runs. R07 and AUX-E1.4 remain unchecked until the respective three full training checkpoint locks verify. Queued jobs are not counted as completed training.

Actual final-source UIT regression job 291725 completed exit 0: 395 tests passed. The two additional server tests exercise the available server runtime. The local final source suite passed 393 tests. E1-only auxiliary preparation completed independently of official E1E2 submission; no E3 jobs were submitted.

### 2026-12-07 authorized E3 dependency dispatch

- The user authorized additional eligible E3 jobs. The private leased client now dispatches the CADS reference bank, DINOv3 mining, A1/A2/A3 final pools and the twelve A1–A4 official runs at seeds 42/123/2026, only when actual upstream locks exist. E3 preparation does not wait for E1E2 classifier completion. A4 generates no images and binds the canonical A3 pool. Evaluation/reporting are outside this additional dispatch scope.
- Preparation job 305589 ran the unchanged frozen production source's full server suite: 395 passed in 65.27s. It published the V11 numerical evidence and frozen bank array using the exact strength-0.35 E2 descriptor, selected E2 final hashes for G09, shared real/E1 inputs and verified SD1.5 snapshot.
- Slurm accepted reference-bank job 305704_0: 2,480 CADS references, 20 for each of 124 classes, MIG 3g.71gb, 8 CPUs, 64G RAM and the verified maximum three-day walltime. Preparation 305589 completed exit 0 in 12m25s and its authoritative submission receipt is published. The bank's initial state is pending scheduler association limits, not completed generation. R08–R13 remain unchecked pending their actual scientific outputs.
- Fourteen focused private-client checks pass locally and on UIT, covering dependency gates, no duplicate submissions, numerical failure rejection, exact A4 seed/initialization/pool bindings, DINO readiness and live-writer waiting without retrying unknown submission outcomes. The DINO site assembly previously requested nonexistent V05 evidence instead of the actual V06 evidence; the private helper was corrected against the unchanged role contract, with a failing regression reproduced before the final passing checks. Frozen research source/configuration and the original dataset remain unchanged. Private deployment inputs and tokens remain outside Git.
- A1 generation and DINO mining wait for the complete reference-bank lock. A2/A3 generation waits for the mining lock, and each classifier branch waits for its own frozen pool and descriptors. The client submits through existing production array/readiness/ownership interfaces and retains actual intents/JobIDs; independent ready branches may run concurrently. The shared classifier profile remains MIG 7g.141gb. Pending downstream stages are not represented as submitted or verified.

### 2026-12-08 storage interruption and authorized resume

- All three E1-only runs completed 20 epochs with published checkpoint locks; E1E2 seeds 42/123 completed likewise. E1E2 seed 2026 (292108_2) failed after its first committed epoch; its checkpoint remains readable. Reference-bank job 305704_0 failed before any accepted image or writer claim was committed, leaving an empty private writer intent. These failures do not close R07/R08 or downstream execution gates.
- A small write reproduced OSError errno 122, Disk quota exceeded; no quota inspection was performed. The user handled cleanup separately. A subsequent create/write/fsync probe succeeded, and the user explicitly authorized replacement submissions. The agent did not delete or deduplicate data, archives, checkpoints or artifact files.
- The private replacement client reuses each predecessor's frozen tasks and verified resource/site profile, excludes completed outputs, and calls the production freeze_array/submit_array replacement contracts. E1E2 recovery includes only seed 2026 and resumes the retained checkpoint; the reference bank retains its original task/input identity and uses existing interrupted-claim recovery. Four focused client checks pass locally and on UIT; 56 existing claim-initialization, training-resume and Slurm regressions pass locally. Frozen research source and configurations remain unchanged.
- CPU-only preparation jobs 321856/321857 were cancelled while still pending, with terminal accounting retained. Their replacements are private submission clients that do not occupy a Slurm allocation while verifying inputs and submitting the actual GPU replacements. Scientific computation remains on Slurm; original failed jobs and authoritative submission records are preserved. Actual replacement GPU JobIDs are recorded only after scheduler acceptance.
