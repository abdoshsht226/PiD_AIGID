# Training report

All numbers below come from `logs/training.log`, `logs/training_history.csv` and
`experiments/<run>/training_history.csv`, which the training script writes itself.

## 1. Environment (verified at run time)

| Item | Value |
|---|---|
| Where | Local Windows 11 laptop. Google Colab could not be used: no Colab MCP server or connector was installed or available in the connector registry, so the documented fallback (local GPU) was used. No CPU training was done (`require_cuda: true` makes `train.py` refuse to run without CUDA). |
| GPU | NVIDIA GeForce RTX 3050 6GB Laptop GPU, 6.0 GiB VRAM, driver 621.47 |
| CPU / RAM | Intel i7-13700H (20 logical cores), 16 GB RAM, shared with another user job during training |
| Software | Python 3.12.4, PyTorch 2.11.0+cu128 (CUDA 12.8), torchvision 0.26.0, cuDNN (bundled) |
| Throughput | ~140 training images/s (batch 32, fp16 AMP); mean GPU utilisation per epoch 82-96 % (nvidia-smi sampled every 5 s) |

Two environment issues were found and fixed during set-up:
* `channels_last` memory format made ResNet-50 training 13x slower on this GPU/driver
  (11 vs 147 img/s in a synthetic benchmark) and `cudnn.benchmark=True` raised
  "FIND was unable to find an engine"; both are disabled.
* torch `DataLoader` workers on Windows each commit ~2 GB (torch + CUDA DLLs) and
  exhausted the page file (`WinError 1455`). The data pipeline was made torch-free and is fed
  by a plain `multiprocessing` pool (`src/loader.py`); residuals are shipped as `int8`
  (the PiD residual of 8-bit pixels is an integer in [-3, 3], so this is exact).

## 2. Data used for training

Protocol of GenImage / the PiD paper: **train on Stable Diffusion v1.4, test on all eight
generators.** Bandwidth (~2-3 MB/s) made the full 630 GB training set impossible, so a subset of
whole `.arrow` files was downloaded and verified by SHA-256 (`configs/data_plan.json`,
`scripts/download_data.py`).

| Split | Source | Real | AI-generated |
|---|---|---|---|
| train | 16 SD v1.4 train files spread over the leaf | 13,942 | 13,963 |
| validation | 2 other SD v1.4 train files (held out) | 1,668 | 1,735 |
| test | official GenImage *test* split, 8 generators | 16,000 | 16,000 (2,000 + 2,000 per generator) |

Validation is never used for training; test is never used for training, model selection,
threshold choice or early stopping.

**Validation design.** Every real image in GenImage is a JPEG and every fake a PNG
(`results/metrics/dataset_stats.json`). A clean validation set therefore rewards the
"JPEG = real" shortcut. The validation set used for model selection JPEG-recompresses every
second image (quality 65-100, fixed per image; `EvalTransform(jpeg_mix=True)`), i.e. it follows
the same distribution as the training augmentation.

## 3. Checkpoint restoration

`checkpoints/checkpoint_shard_81.pth` (sha256 `4458835...6273`, never modified) holds
`shard=81, epoch=0, model_state_dict, optimizer_state_dict, loss=0.0977`. It is a plain,
complete single-file checkpoint (not distributed); "81" is the last *data shard* (6,400 images
each) of the first epoch, i.e. ~290k Midjourney images seen once.

| State | Restored? |
|---|---|
| Model weights (ResNet-50 + 2-way fc, 320 tensors) | yes, `strict=True` |
| Optimizer | not meaningful: plain SGD with momentum 0 has no state buffers; the new run uses AdamW |
| LR scheduler, AMP scaler, RNG, config | did not exist in the checkpoint |
| Epoch / step | recorded (`shard 81, epoch 0`) as provenance; the new run counts its own epochs |

Before any update the restored model was evaluated (epoch 0 of the history): on the
JPEG-mixed validation set it has loss 0.736, accuracy 74.1 %, AUC 0.707, **recall on AI
images 49.2 %, specificity 99.9 %**. It recognises PNG fakes but calls almost every
JPEG-compressed fake "real".

## 4. Configuration of the main run (`configs/training_config.yaml`)

| Component | Choice | Why |
|---|---|---|
| Model | ResNet-50 on the PiD residual, fc 2048->2 | unchanged so checkpoint 81 can be continued; residual input = the PiD method |
| Initialisation | checkpoint_shard_81 weights | brief: continue, do not restart; the ablation below measures its value |
| Loss | cross-entropy (2 logits) | standard for binary classification; classes are balanced so no weighting |
| Optimizer | AdamW, lr 1e-4, weight decay 0.05 (not on BN/bias), betas (0.9, 0.999) | adaptive steps work well for fine-tuning a pretrained network; decoupled weight decay regularises |
| Schedule | 200-step linear warm-up, cosine decay to 1 % | avoids a large first update on a converged network, anneals at the end |
| Batch | 32, no accumulation | fits 6 GB with AMP (peak 2.1 GB allocated); larger batches gave no speed-up |
| Precision | fp16 autocast + GradScaler | ~2x faster on Ampere, numerically stable with the scaler |
| Gradient clipping | global norm 1.0 | protects against rare spikes after JPEG augmentation |
| Augmentation | random 256 crop (no resizing), h-flip 0.5, JPEG re-compression p=0.5 q~U[65,100] on both classes, Gaussian blur p=0.1 sigma~U[0.1,1] | crop keeps the residual intact; JPEG on both classes removes the format shortcut; mild blur for robustness. No colour jitter or resizing: both change pixel values and destroy the quantisation residual |
| Early stopping | monitor validation loss, patience 3, min delta 5e-4 | loss is more sensitive than accuracy; 3 epochs of ~4 min each is a cheap wait |
| Checkpoints | `latest` every 250 steps and every epoch, `best` on val-loss improvement, `final` at the end; atomic writes | resume loses at most 250 steps |

## 5. What ran

| Run | Epochs | Wall time | Notes |
|---|---|---|---|
| `improved_jpegaug` | 1-12 | 43.5 min | val loss improved until epoch 12 (0.1948) |
| `improved_jpegaug_ext` | 13-15 | 11.4 min | resumed from `latest_checkpoint.pth` of epoch 12 with `train.epochs=18` (the cosine schedule is recomputed for 18 epochs, so the LR restarts at 2e-5, a warm restart); validation loss did not improve for 3 epochs, early stopping ended it |
| total from checkpoint 81 | 15 epochs, 13,080 optimizer steps | 55 min | best = epoch 12 (step 10,464) |

Per-epoch history (validation = JPEG-mixed SD v1.4 hold-out):

| Epoch | train loss | train acc | val loss | val acc | val P | val R | val F1 | val AUC | LR end | GPU util |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (ckpt 81) | - | - | 0.736 | 0.741 | 0.998 | 0.492 | 0.659 | 0.707 | - | - |
| 1 | 0.380 | 0.808 | 0.284 | 0.868 | 0.885 | 0.851 | 0.868 | 0.950 | 9.9e-5 | 84 % |
| 4 | 0.268 | 0.873 | 0.225 | 0.901 | 0.908 | 0.896 | 0.902 | 0.969 | 7.7e-5 | 92 % |
| 8 | 0.230 | 0.894 | 0.216 | 0.900 | 0.929 | 0.870 | 0.899 | 0.972 | 2.7e-5 | 93 % |
| 10 | 0.222 | 0.899 | 0.196 | 0.909 | 0.907 | 0.915 | 0.911 | 0.976 | 8.0e-6 | 82 % |
| **12** | 0.213 | 0.904 | **0.195** | 0.910 | 0.919 | 0.903 | 0.911 | 0.976 | 1.0e-6 | 96 % |
| 13 | 0.215 | 0.902 | 0.202 | 0.907 | 0.914 | 0.901 | 0.908 | 0.974 | 1.9e-5 | 90 % |
| 14 | 0.220 | 0.899 | 0.199 | 0.912 | 0.931 | 0.895 | 0.912 | 0.975 | 1.3e-5 | 95 % |
| 15 | 0.211 | 0.903 | 0.205 | 0.907 | 0.926 | 0.888 | 0.907 | 0.974 | 7.9e-6 | 88 % |

(all rows in `logs/training_history.csv` / `.json`; figure `results/visualizations/training_curves.png`).
Train and validation loss stay close (0.213 vs 0.195), so there is no sign of over-fitting;
the plateau comes from the task (detecting JPEG-compressed fakes is hard), not from the
optimiser. Training accuracy is measured on augmented images and is therefore lower than the
clean test accuracy.

## 6. Interruption recovery (tested, not assumed)

1. The laptop went to sleep twice during the night; the running processes were suspended and
   continued on wake (no data loss, visible as long epoch times in `abl_label_smoothing`).
2. A deliberate hard kill was tested (`experiments/resume_test/training.log`): the process
   tree was killed with `taskkill /F` after step 18 of epoch 1; `latest_checkpoint.pth` held
   step 15; the resumed run printed `RESUMED ... step-in-epoch 15`, continued at step 16 with
   exactly the learning rate the interrupted run had at step 16 (8.5e-6), replayed the same
   data order and finished normally.
3. The extension run (epochs 13-15) is itself a resume of the epoch-12 checkpoint
   (optimizer, scheduler, scaler, RNG, history and best metric restored).
4. At the end of every run `best_model.pth`, `final_model.pth` and `latest_checkpoint.pth` are
   reloaded into a fresh model and re-validated; the numbers matched the logged ones.

## 7. Final artifacts

| File | Content |
|---|---|
| `results/checkpoints/best_model.pth` | epoch 12, lowest validation loss; used by the app and all reported test numbers |
| `results/checkpoints/final_model.pth` | epoch 15, state when training stopped |
| `results/checkpoints/latest_checkpoint.pth` | epoch 15 with optimizer, scheduler, AMP scaler, RNG, config and history: `python src/train.py --config configs/training_config.yaml --resume results/checkpoints/latest_checkpoint.pth` |
| `logs/training.log`, `logs/training_history.csv/.json` | full log and per-epoch history (epochs 0-15) |

The `.pth` files are not in git (size); they are attached to the GitHub release.
