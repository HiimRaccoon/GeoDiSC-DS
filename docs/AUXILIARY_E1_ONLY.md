# E1-only auxiliary experiment

Authorized on 2026-12-06: train official E1E2 at frozen strength 0.35 and a separate E1-only experiment, both with seeds 42, 123 and 2026.

E1-only combines the exact frozen real training manifest with the existing E1 additions. Only classes with 20–99 real training images receive their confirmed E1 additions to reach 100 anchors. Classes below 20 images, including singletons, retain exactly their original real training membership. There are no E2 images, references or Mixup in this experiment. Validation remains the common real validation split.

Reuse the existing pristine initialization for each seed, EfficientNet-B0, full fine-tuning, FP32, batch 128, input 896 by 384, common optimizer and 20-epoch schedule. Select the earliest checkpoint attaining the best overall validation Macro-F1; report Tail Macro-F1 there. The epoch schedule is unchanged; optimizer-step counts follow each pool's actual anchor count. Do not evaluate tuning checkpoints on test.

The main six official conditions and 21-execution protocol remain unchanged. The three supplementary E1-only runs are stored under `auxiliary/E1_only/` and excluded from the eighteen-run main report. The planned main benchmark plus this supplement contains 24 classifier executions, excluding disposable probes and retries. This authorization does not launch E3.

The auxiliary driver lives outside the frozen `src/geobench` package and calls its shared data, model, runtime, training, metrics and artifact implementations. Freeze the driver and derived Slurm wrapper with the auxiliary protocol. Bind data, E0, E1, runtime, initialization and verified classifier-site evidence. Use the same verified 7g classifier resource profile and conservative signal grace measured on the larger E1E2 pool. Require exclusive run writers, immutable completion locks, epoch-boundary checkpoint resume and retained submission intents/JobIDs.

The prepare command takes a verified classifier submission-site lock. After preparation, use the frozen driver under the auxiliary protocol for submission and training. Submit is idempotent; explicit submit --replace permits replacement only after terminal sacct accounting and absence from squeue. Completed seeds are excluded and unknown submission outcomes require inspection. All prior intents and JobIDs remain published.
