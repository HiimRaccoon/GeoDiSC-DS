# Approved Diff-II GeoGuessr specification

Approved by the user on 19 December 2026. The latest instruction supersedes the earlier exclusion of classes with one train image. All other proposed hyperparameters remain fixed.

## Data contract

Use the frozen split with 39,978 train, 5,007 validation and 5,012 test images across 124 classes. Learn concepts, captions, inversions and image generation from real train images only. Verify image IDs, pixel hashes and duplicate groups are disjoint across splits during preparation. Only classification validation and final evaluation access their respective splits.

Learn one 768-dimensional token per country and one shared U-Net LoRA over all 124 classes. Every tail class receives 4n synthetic images.

| Train count | Classes | Sources | Generation | Synthetic |
|---|---:|---:|---|---:|
| 1 | 19 | 19 | Standard Gaussian latent noise | 76 |
| 2–4 | 2 | 6 | Same-class Circle Interpolation | 24 |
| 5–9 | 8 | 59 | Same-class Circle Interpolation | 236 |
| 10–19 | 11 | 145 | Same-class Circle Interpolation | 580 |

There are 40 augmented classes and 84 classes outside diffusion augmentation. All 19 train-singleton classes are included, regardless of their full-dataset count. The Circle branch has 210 inversion sources and 1,135 possible unordered distinct pairs. Head classes keep original images. Medium classes retain E1 to 100/class, adding 1,513 images. The resulting train count is 39,978 + 1,513 + 916 = 42,407. All classifier seeds share one generated dataset.

## Category Concepts Learning

SD 1.5 revision 451f4fe16113bff5a5d2269ed5ad43b0592e9a14. One token/class initialized from tokenizer ID 42170. Prompt template is "a photo of a {token} street scene".

Train new token embeddings and rank-10 LoRA at U-Net attention q/k/v/output projections jointly. Freeze VAE, original U-Net parameters and all text-encoder parameters except new token vectors. Use random DDPM timesteps, Gaussian noise and epsilon MSE. AdamW LR 5e-5 for both TI and LoRA, weight decay .01, betas .9/.999, eps 1e-8, constant LR, no warmup. FP16 mixed precision, batch 2 on one device, 35,000 optimizer iterations, seed 42. Match upstream LoRA clipping at norm 1.0. Sample with replacement using image weights 1/n_class. Save every 5,000 steps, restore optimizer/scaler/RNG and sampler position when resuming, use the final fixed-step checkpoint. No overfit sweep or pilot.

Fit whole images into 896×384 with tensor bilinear antialiasing and centered reflection padding. No flips, rotations or square crops. Record crop boxes and remove padding when saving generated output. Inversion pair members require the same crop box. All currently eligible Circle source images are 1536×662.

## Inversion and generation

Create the inversion pool for the 21 Circle classes only. VAE posterior mean times its .18215 scaling factor, DDIMInverseScheduler 25 steps, CFG 1, plain concept prompt. Store one latent of shape [1,4,48,112] per train image and bind its identity, duplicate group, geometry and content hash.

For each Circle output, sample an unordered same-class pair with distinct image IDs and duplicate groups. Pair reuse across outputs is allowed. In FP32, compute angle θ and sample λ uniformly in [0,2π/θ). Use

Z = [sin((1+λ)θ) I₁ − sin(λθ) I₂] / sin θ.

Reject incompatible shapes, nonfinite inputs, zero norms and degenerate angles. Preserve the whole-circle formula. Do not silently replace a failed Circle pair with noise.

For each of the 19 n_train=1 classes, sample an independent standard normal latent [1,4,48,112]. This follows Section 4.2. Do not require a second image or create a singleton inversion. The single train image participates in concept learning and supplies the output crop geometry.

Denoise with DDIM, 25 steps, CFG 7.5, eta 0, negative prompt empty, FP16 inference, long-tail strength=1 following the official source condition. All 25 steps use the suffixed concept prompt. Generate captions on real train only using BLIP. A deterministic local extractive summary removes country names and selects up to ten frequent scene descriptions. Freeze the bank and sample one suffix per output. Root seed 42 and stable class/slot seeds make generation resumable. Record mode, seed, source IDs, prompt, crop, interpolation values where applicable and output hash.

Do not add CADS, CCFG or Mixup. Use a fixed concatenated training pool, adapting the paper's 5n generation and .5 replacement probability to the approved 4n budget and existing classifier traversal.

## Upstream corrections

Restore all concept tokens in a single resize, validate country-token mapping and vector dimensions, preserve pretrained vectors, and copy restored embeddings to the table's device/dtype. Handle singleton leading dimensions without relying on undefined error-message symbols or normalized country-name remapping.

Convert decoded pixels with clamp((x/2+.5),0,1)×255 followed by rounding and uint8 conversion. Apply the scale exactly once. Crop padding after decoding.

## Classification and evaluation

EfficientNet-B0 ImageNet1K V1, all backbone weights fine-tuned, dropout .2, 124-way head. Load the same stored initialization per seed 42/123/2026. Train all 20 epochs, validate every epoch, choose highest overall Validation Macro-F1 and earliest epoch on ties, evaluate the selected checkpoint once.

Input is RGB fit 896×384 with ImageNet-mean padding and normalization. FP32, AMP/TF32 off, CE without weighting/smoothing. AdamW LR .0003, weight decay .0001, batch 128. One warmup epoch starting at .1× LR, then optimizer-step cosine to 1e-6. Match four loader workers, pin_memory, prefetch 2, no persistent workers, no drop_last and deterministic runtime. The independent package vendors the existing classifier training core and geometry.

Primary metric is test Tail Macro-F1. Secondary metrics are Accuracy, Macro-F1, Head and Medium Macro-F1. Also report n_train=1, 2–4, 5–9, 10–19 and tail n_train≥2. Compute class TP/FP/FN using the full 124-way confusion matrix before selecting group classes with test support. Tail contains 27 evaluable classes and 34 test images. The n_train≥2 subset contains 21 classes and 28 images. Report each seed and mean ± sample SD in percent.

Counterpart benchmark execution is deferred. Existing Geo-DiSC-DS generates 864 images and excludes 13 original singletons, so its train pool remains 52 synthetic images smaller. A future group comparison must disclose this difference.

Shared SD weights and classifier initialization files are referenced read-only to avoid duplicating large immutable files. Diff-II writes model updates and outputs only in its independent artifact root.
