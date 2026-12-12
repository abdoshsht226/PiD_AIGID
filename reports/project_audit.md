# PiD_AIGID: project audit

Audit date: 2026-12-09. Scope: everything on `main` at commit `7dfda48` plus the
local checkpoints. The original implementation is preserved unchanged in
`legacy/original_src/` and `legacy/original_app.py` (and in git history on `main`).

## 1. Existing architecture and workflow

| Stage | Original implementation |
|---|---|
| Data | `src/stream_data.py` streams `nebula/GenImage-arrow` (default config, *train* split) from the HF Hub, `.take(1_280_000)`, then `.shard(200, i)`. Shard 0 = validation, shards 1-19 = "test", shards 20-199 = training. Label = `1 if '/ai/' in image_path`. |
| Pre-processing | `src/pid.py`: crop 256x256 (random in training, centre otherwise; padding for small images), RGB -> YUV, `floor`, YUV -> RGB, `round`, residual = original - re-quantised. No normalisation. |
| Model | `src/model.py`: torchvision ResNet-50, ImageNet weights, `fc = Linear(2048, 2)`, all layers trainable. |
| Training | `src/pipeline.py`: batch 64, `SGD(lr=1e-4)` with no momentum, no weight decay, no LR schedule, no AMP, cross-entropy. Validation after every shard (6,400 images); rolling checkpoint `checkpoint_shard_<n>.pth` (old ones deleted) and `best_model.pth` by validation accuracy. |
| Testing | `src/testing.py`: accuracy over shards 1-19. |
| App | `app.py` (Flask) + `templates/index.html`: upload -> residual -> softmax -> label. |

Trace of one prediction (original app): upload -> `Image.open().convert("RGB")` ->
`apply_pid_algorithm(img)` **(train=True by default -> random crop)** -> residual tensor ->
model loaded with `get_model()` (rolling checkpoint + a new SGD optimizer) ->
softmax -> argmax.

## 2. Checkpoint findings

`checkpoints/checkpoint_shard_81.pth` (the checkpoint named in the brief; sha256
`445883519e7af0a7d373bc15a48c294cdfa770c74631d5690236d0700d466273`):

| Item | Content |
|---|---|
| Format | single-file `torch.save` dict (not distributed/sharded; "shard" refers to the data shard) |
| Keys | `shard=81`, `epoch=0`, `model_state_dict` (320 tensors, ResNet-50 + 2-way fc, loads with `strict=True`), `optimizer_state_dict`, `loss=0.0977` |
| Optimizer state | SGD, lr 1e-4, momentum 0: the state holds no buffers, so there is nothing to restore beyond the hyper-parameters |
| Scheduler / AMP scaler / RNG / config | not saved |
| Training progress | epoch 0, data shards 20-81 = 62 shards. Each Midjourney shard holds ~4,600 images (7 large files), so about 290k images seen once |
| What it was trained on | **Midjourney only** (see section 3) |

The Hugging Face copy (`abdallahelsheshtawy/pid-aigid-checkpoints2`) returns 401 (private repo),
so the local copy was used; it is never modified.
`checkpoints/checkpoint_shard_174.zip` (removed from the repository later; still in git history) was a later checkpoint saved in torch's zip format with a
`.zip` extension (it loads with `torch.load`); it was the only checkpoint tracked in git, while
`get_model()` only globbed `*.pth`, so a fresh clone could not load any model.

## 3. Dataset findings

GenImage (Zhu et al., NeurIPS 2023) as repackaged in `nebula/GenImage-arrow`: 8 generator leaves,
each with ~162k fake and ~160k real (ImageNet) training images and 6k+6k test images
(SD v1.5: 8k+8k). License CC BY-NC-SA 4.0 (non-commercial).

| Generator | train real | train fake | test real | test fake | train size |
|---|---|---|---|---|---|
| ADM | 157,453 | 161,994 | 6,000 | 6,000 | 37 GB |
| BigGAN | 162,000 | 161,996 | 6,000 | 6,000 | 23 GB |
| GLIDE | 162,000 | 161,999 | 6,000 | 6,000 | 31 GB |
| Midjourney | 161,701 | 161,997 | 6,000 | 6,000 | 220 GB |
| SD v1.4 | 162,000 | 161,997 | 6,000 | 6,000 | 93 GB |
| SD v1.5 | 153,274 | 166,000 | 8,000 | 8,000 | 94 GB |
| VQDM | 162,000 | 162,000 | 6,000 | 6,000 | 37 GB |
| Wukong | 160,739 | 162,000 | 6,000 | 6,000 | 94 GB |

(from the repository's `manifest.json`).

Findings, by reconstructing the original `take(...).shard(200, i)` call with the `datasets`
library (1,306 train files split contiguously, ~7 files per shard) and by reading the files:

1. **Every original shard came from one generator.** Shard 0 (validation) = ADM train files;
   shards 1-19 ("test") = ADM, BigGAN and Midjourney *train* files; shards 20-81 = Midjourney.
   Generators beyond the first four (VQDM, GLIDE, SD v1.4/1.5, Wukong) were only reached after
   shard 82. The official test split was never used.
2. Train-leaf files are internally shuffled (both classes in every file; checked on ADM, Midjourney and
   SD v1.4 files), so batches were class-mixed. Test-leaf files are sorted real-then-fake.
3. **Format/size shortcut.** Real images are ImageNet JPEGs of varying size; fakes are PNG
   (256x256 for ADM/BigGAN/..., 512x512 for SD, ~1024 for Midjourney). A detector can score
   well by detecting "was this JPEG-compressed?" (documented for GenImage by Grommelt et al.,
   "Fake or JPEG? Revealing Common Biases in Generated Image Detection Datasets", 2024). The
   PiD residual is computed on decoded pixels and is sensitive to JPEG quantisation, so this
   bias is directly visible to the model. Nothing in the original pipeline counters it.
4. Labels: the original label came from `'/ai/' in path`; the dataset has an explicit `label`
   column (0 real, 1 fake). For the files inspected both agree.
5. Leakage: train real images are ImageNet *train*, test real images are ImageNet *val*, so
   real images do not leak between splits. Validation and "test" in the original pipeline
   were drawn from the training split of other generators, which is not leakage but is not
   an independent test either.
6. Duplicates: checked by hashing the image bytes of every downloaded row (`scripts/dataset_stats.py`,
   results in `results/metrics/dataset_stats.json`).

## 4. Training findings

| Problem | Severity | Impact |
|---|---|---|
| `SGD(lr=1e-4)` with no momentum, no weight decay, no schedule | High | very slow convergence; no annealing; the PiD paper's recipe is not followed |
| No AMP, batch 64 at 256 px | Medium | slower than necessary on the GPU |
| Training data = one generator per shard, read in order | High | the model drifts towards whichever generator it saw last (catastrophic forgetting between generators) |
| Validation = ADM train only; selection of `best_model.pth` by that number | High | model selection is driven by a single, different generator |
| Only accuracy logged; no loss, precision/recall, AUC | Medium | cannot see the precision/recall balance, cannot choose a threshold |
| Rolling checkpoint deletes the previous file before the new one is safely written (the delete happens first) | Medium | a crash between delete and save loses the checkpoint |
| Resume restarts at the beginning of a shard and from `epoch` only; no scheduler/RNG state | Low | non-exact resume |
| `legacy/original_outputs/train_log.txt`/`metrics.txt` val accuracy 99.2-99.6 % | Info | this is ADM-train accuracy for a Midjourney-trained model, not a test result |
| `legacy/original_outputs/test_log.txt` 93-94 % per shard | Info | on train-split ADM/BigGAN/MJ files, with the best checkpoint at the time |

## 5. Code-quality findings

| Location | Issue | Severity |
|---|---|---|
| `app.py` | calls `apply_pid_algorithm(img)` without `train=False` -> random crop, non-deterministic predictions | High |
| `app.py` | loads the rolling checkpoint through `get_model()` (builds an optimizer, globs only `*.pth`) instead of the best model | Medium |
| `app.py` | comment says 224 px, crop is 256; no handling for corrupted files beyond a generic 500 | Low |
| `src/model.py` | `get_model()` takes `checkpoint_files[0]` from an unordered glob | Low |
| `src/model.py` | shard number parsed from the file name although it is stored in the checkpoint | Low |
| `src/stream_data.py` | `load_dataset(...)` runs at import time (network access on `import`) | Medium |
| `src/stream_data.py` | the "val cache" is only valid for the exact `.take/.shard` call that built it | Low |
| `src/pipeline.py` | per-batch `gc.collect()` and single-process PIL decoding: GPU mostly idle | Medium |
| `src/pid.py` | `cv2` only used for gray/RGBA conversion; palette/CMYK/16-bit modes not handled | Low |
| `src/pid.py` | images smaller than 256 px are zero-padded: for BigGAN (128 px) 75 % of the crop is a black border with zero residual, never seen in training (found later with Grad-CAM; BigGAN accuracy of checkpoint 81 61 % -> 98 % with tiled padding) | High |
| `src/testing.py` | shard boundary logic assumes exactly 100 batches per shard; the Midjourney shard (19) has ~76, so its reported number is mixed with nothing/partial data | Low |
| `src/inference.py` | hard-coded `F:/projects/...` path | Low |
| repo | `src/__pycache__/*.pyc` committed; `*.pth` ignored but `.zip` checkpoint committed | Low |

## 6. Application findings

Upload, preview and the probability bars work; the issues are the random crop (the same file
can flip between REAL and AI-GENERATED on re-upload), the training checkpoint, and missing
error handling for corrupted or non-image files and for files over the 20 MB limit (Flask
returns an HTML 413 page that the front-end cannot parse as JSON).

## 7. Plan and priorities (what was implemented is in `reports/final_project_report.md`)

Measured consequence of finding 3 (from `reports/evaluation_report.md`): on the official test
split checkpoint 81 is 99.1 % accurate, but after saving the AI images as JPEG (quality 95) it
labels 99.7 % of them as real.


1. Local, shuffled, balanced data built from whole GenImage-arrow files; official test split
   for all 8 generators; held-out validation files from the training generator.
2. Follow the GenImage/PiD protocol: train on SD v1.4, test on all 8 generators. Continue from
   checkpoint 81 (weights only, since it carries no optimizer/scheduler state worth restoring).
3. AdamW + warm-up + cosine schedule, AMP, gradient clipping, early stopping, fully resumable
   checkpoints (model, optimizer, scheduler, scaler, epoch, step-in-epoch, RNG, config).
4. JPEG re-compression augmentation on both classes to weaken the JPEG/PNG shortcut, with an
   ablation that measures its effect.
5. Full metric set, threshold analysis, per-generator and robustness evaluation, Grad-CAM.
6. Deterministic, eval-mode app with proper error handling.
