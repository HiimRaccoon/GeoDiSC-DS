# DA-Fusion textual inversion: source findings

Research date: 2026-12-13. The source-inspection pass covered the DA-Fusion paper and official repository only and made no experiment/configuration/specification changes. The subsequent user-approved Geo amendment is identified separately below.

## Reported paper setup

The final ICLR 2024 manuscript's indexed Table 1 reports:

| Item | Reported value |
| --- | --- |
| TI initializer | `the` |
| TI batch size | 4 |
| TI learning rate | 0.0005 |
| TI training steps | 1,000 |
| TI generation prompt | `a photo of a ClassX` |
| Backbone | `CompVis/stable-diffusion-v1-4` |
| Resolution | 512 |

Source: [official ICLR PDF, Table 1, p.18](https://openreview.net/pdf?id=ZWzUA9zeAg#page=18), linked by the [official README](https://github.com/brandontrabucco/da-fusion#fine-tuning-tokens). The table was retrieved through the search index; direct PDF retrieval encountered OpenReview's browser challenge. The table does not specify the TI optimizer or image preprocessing.

The [arXiv v2 manuscript](https://arxiv.org/html/2302.07944v2) is dated May 25, 2023; its Table 1 agrees. It learns a word embedding per class from labelled examples, updating only the new embeddings. The [June 10, 2025 v3 manuscript](https://arxiv.org/html/2302.07944v3) also retains that table, but §6 describes class-name initialization while §4.1 describes class-agnostic initialization. Do not silently resolve that inconsistency or treat v3 as an independently verified copy of the final ICLR manuscript.

## Official code and launch settings

Source inspection confirmed `fine_tune.py` blob `ed166e0852f00a27263aba2298dcda84b2ab20d1` and the official launch scripts, with repository commit pinned to `ea784ad0f7481cd4f759a54da8090bb8b0d13764`.

The [official fine-tuning scripts](https://github.com/brandontrabucco/da-fusion/tree/ea784ad0f7481cd4f759a54da8090bb8b0d13764/scripts/fine_tuning) for COCO, PASCAL, Spurge, and ImageNet use SD1.4, resolution 512, batch 4, accumulation 1, 1,000 optimization steps, base LR `5e-4`, **`--scale_lr`**, constant scheduler, warmup 0, fp16, and gradient checkpointing. With one training process, effective LR is **0.002**, because scaling multiplies base LR by batch size, accumulation, and process count. Paper LR and effective script LR must be recorded separately.

In [fine_tune.py](https://github.com/brandontrabucco/da-fusion/blob/ea784ad0f7481cd4f759a54da8090bb8b0d13764/fine_tune.py):

- One independent run learns `<formatted_class>` per class, initialized from `the`. VAE, UNet, and other text-encoder parameters are frozen; original embedding rows are restored after each update.
- Optimizer: AdamW; betas `(0.9, 0.999)`, weight decay `0.01`, epsilon `1e-8`.
- TI preprocessing: RGB; bicubic resize to a 512-square image, horizontal flip probability 0.5, normalization to `[-1,1]`; center crop is optional and defaults false. Square resizing therefore warps nonsquare inputs.
- Object TI randomly chooses among 27 ImageNet templates; it does not train exclusively with the single generation prompt. Dataset repetition defaults to 100.
- Parser defaults differ from launch settings: batch 16, steps 5,000, LR `1e-4`, warmup 500. Defaults are not the reported experimental recipe.
- The extraction loop explicitly requests `split="train"`, using each trial's seed and examples-per-class, then pools extracted images by class. COCO/PASCAL `get_image_by_idx` returns loaded original RGB images, so classifier transforms are bypassed during extraction. Sources: the pinned fine-tuning file above, [COCO dataset](https://github.com/brandontrabucco/da-fusion/blob/ea784ad0f7481cd4f759a54da8090bb8b0d13764/semantic_aug/datasets/coco.py), [PASCAL dataset](https://github.com/brandontrabucco/da-fusion/blob/ea784ad0f7481cd4f759a54da8090bb8b0d13764/semantic_aug/datasets/pascal.py).

## Consequences for the approved Geo adaptation (2026-12-13)

The user has now approved the Geo adaptation in [A3_TI_DESIGN.md](A3_TI_DESIGN.md): pinned SD1.5, FP32, target-plus-frozen-confuser country tokens from original real train only, native minimal reflection-padding /8 without resize/crop/flips, LR directly fixed at 0.002 without scaling, microbatch 1 / accumulation 4 and final export at 1,000 optimizer updates per country. DA-Fusion supplies the method and starting settings; this is not exact reproduction of its SD1.4/512/fp16/template recipe. No pilot sweep is part of the approval.

Historical E3-A3 is immutable supplementary A3-manual. Official A3-TI/A4-TI replace A3/A4 in the scientific design; A4-TI inherits the exact new TI pool and unchanged Mixup. E0/E1-only/E1E2/A1/A2 prompts/results, frozen bank/confusers, CADS/CCFG, strength 0.35, generation streams, quotas and QC remain unchanged. UIT TI preparation/fitting/freeze/generation are authorized after verification; all E3 classifier jobs remain cancelled and unauthorized for submission. Retaining A3-manual does not authorize running it. TI fitting compute is recorded separately from classifier-run accounting.
