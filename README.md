# PiD_AIGID: AI-generated image detection with Pixelwise Decomposition residuals

A binary detector, **REAL** photograph vs **AI-GENERATED** image, that implements the residual
of *"PiD: Generalized AI-Generated Images Detection with Pixelwise Decomposition Residuals"*
and classifies it with a ResNet-50. This branch (`deep-learning-improvements`) audits the
original project, fixes its data, training and evaluation pipeline, continues training from
the existing checkpoint on a GPU, and evaluates the result on the official GenImage test split
of eight generators.

Reports: [audit](reports/project_audit.md) · [training](reports/training_report.md) ·
[evaluation](reports/evaluation_report.md) · [technical report](reports/technical_report.md) ·
[final project report](reports/final_project_report.md)

## 1. Problem and objectives

Given an image, decide whether it was captured by a camera (negative class, 0, REAL) or
produced by a generative model (positive class, 1, AI-GENERATED). Objectives of this work:
continue training from `checkpoint_shard_81.pth` instead of starting over, measure
generalisation to generators that were not seen in training, measure robustness to
everyday post-processing (JPEG, resizing, blur), remove dataset shortcuts, and ship a
reproducible pipeline, an inference app and documentation.

## 2. Dataset

[GenImage](https://github.com/GenImage-Dataset/GenImage) (Zhu et al., NeurIPS 2023) in the
Arrow re-packaging [`nebula/GenImage-arrow`](https://huggingface.co/datasets/nebula/GenImage-arrow),
CC BY-NC-SA 4.0 (non-commercial use only). Eight generators (ADM, BigGAN, GLIDE, Midjourney,
SD v1.4, SD v1.5, VQDM, Wukong), each with ~160k real (ImageNet) + ~162k generated training
images and 6k + 6k test images (SD v1.5: 8k + 8k). Total ~630 GB.

Subset used here (download bandwidth ~2-3 MB/s; 20 GB downloaded and SHA-256 verified):

| Split | Source | Real | AI-generated |
|---|---|---|---|
| train | 16 files of the SD v1.4 train leaf | 13,942 | 13,963 |
| validation | 2 other SD v1.4 train files | 1,668 | 1,735 |
| test | official GenImage test split, 2,000 + 2,000 per generator | 16,000 | 16,000 |

Statistics (`results/metrics/dataset_stats.json`): every real image is a JPEG and every
generated image a PNG, in all three splits; real images have varying sizes, generated ones are
fixed (BigGAN 128 px, ADM/GLIDE/VQDM 256 px, SD/Wukong 512 px, Midjourney ~1024 px).
Byte-identical duplicates: 9 among 89,535 rows, of which 4 are ImageNet photos that appear in
both the SD v1.4 training subset and a test subset (listed in `results/metrics/duplicates.json`;
4 of 32,000 test images, negligible).

## 3. Pre-processing and augmentation

RGB conversion -> 256x256 crop (random in training, centre otherwise; **no resizing**, small
images are tiled) -> PiD residual `x - round(M^-1 floor(M x))` with M = RGB->YUV. Training
augmentation: horizontal flip, **JPEG re-compression (p = 0.5, q 65-100) of both classes** to
remove the JPEG-vs-PNG shortcut, mild Gaussian blur (p = 0.1). Details and justification:
[technical report](reports/technical_report.md).

## 4. Model and training

ResNet-50 (ImageNet initialisation, then the user's checkpoint 81) with a `Linear(2048, 2)`
head, cross-entropy, AdamW (lr 1e-4, wd 0.05), 200-step warm-up + cosine decay, fp16 AMP,
gradient clipping 1.0, batch 32, early stopping on validation loss (patience 3), resumable
checkpoints every 250 steps and every epoch.

Trained on an **NVIDIA RTX 3050 6 GB Laptop GPU** (PyTorch 2.11 + CUDA 12.8): 12 epochs, then
3 more resumed epochs that did not improve validation loss (early stop). Best = epoch 12.

**Full-data continuation on Google Colab (final model).** The epoch-12 model was then trained
for 8 more epochs on **~172k SD v1.4 images** (100 train files instead of 16) on a Colab
**NVIDIA L4**: AdamW lr 5e-5, 300-step warm-up + cosine decay, batch 64, same augmentation and
validation set, ~45-50 min per epoch, resumed twice after Colab disconnects. Validation loss
fell every epoch from 0.2055 to **0.1677** (val accuracy 0.904 -> 0.924, val ROC-AUC 0.973 ->
0.983); best = epoch 8. Logs: `experiments/colab_full/`.

### Checkpoint restoration

`checkpoints/checkpoint_shard_81.pth` is a complete single-file checkpoint with the model
weights (loaded with `strict=True`), a stateless SGD optimizer (momentum 0, nothing to restore),
`shard=81` (data shard, not epoch) and `epoch=0`. It has no scheduler, AMP scaler or RNG state.
It was trained on Midjourney images only. The file is never modified. New checkpoints contain
model, optimizer, scheduler, scaler, epoch, step-in-epoch, best metric, config, history and RNG
states.

## 5. Results (official GenImage test split, 32,000 images, threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Acc. JPEG q95 | Acc. JPEG q75 | Acc. resize x0.5 | Acc. blur s1 |
|---|---|---|---|---|---|---|---|---|---|
| original checkpoint 81 | 0.991 | 0.999 | 0.983 | 0.991 | 0.999 | 0.501 | 0.503 | 0.558 | 0.588 |
| fine-tuned, no JPEG augmentation | **0.998** | 1.000 | 0.996 | 0.998 | 1.000 | 0.500 | 0.500 | 0.551 | 0.564 |
| improved (fine-tuned + JPEG aug., 28k images) | 0.973 | 0.981 | 0.963 | 0.972 | 0.996 | 0.702 | 0.656 | 0.797 | 0.863 |
| v2.1: improved + full-data Colab training (172k images) | 0.981 | 0.988 | 0.974 | 0.981 | 0.997 | 0.713 | 0.664 | 0.830 | 0.881 |
| **v2.2: v2.1 + OpenFake + phone photos (332k images)** | **0.982** | 0.980 | 0.983 | **0.982** | **0.998** | **0.729** | 0.656 | **0.841** | 0.876 |

The two models trained without JPEG augmentation score highest on the clean test set because
they detect the file format: re-save the AI images as JPEG (quality 95) and they call
**every one** of them real (AI recall 0.3 % / 0.0 %). The improved model gives up 1.9 points of clean accuracy against checkpoint 81 (2.6 against the no-augmentation model)
and is the only one that still works after JPEG compression, resizing and blur.
Training it on 6x more data (final model) adds 0.9 points of clean accuracy and improves every
robustness condition. Per generator, 28k -> 172k model: SD v1.4 98.9 -> 99.3 %, SD v1.5
99.4 -> 99.4 %, Midjourney 98.8 -> 98.8 %, Wukong 99.2 -> 99.3 %, VQDM 99.0 -> 99.3 %,
**ADM 88.9 -> 96.4 %** (recall on ADM fakes 79.5 -> 93.8 %), GLIDE 96.8 -> 95.9 %,
BigGAN 97.1 -> 96.5 %. Figures of the v2.1 model: `results/colab_full/`; metrics in
`results/eval/colab_full/`.

**v2.2 (current model, used by the app)** adds ~160k OpenFake images and the user's phone photos
(see section 9). It keeps the GenImage results (accuracy 0.982, ROC-AUC 0.998) and is much
better on images unlike GenImage's:

| Test set | v2.1 | v2.2 |
|---|---|---|
| GenImage test (32,000 images, 8 generators) | 0.981 (AUC 0.997) | **0.982** (AUC 0.998) |
| OpenFake test: 21 generators not in training, ImageNet + DOCCI photos (12,248) | 0.661 (AUC 0.784) | **0.832** (AUC 0.920) |
| OpenFake Reddit, in the wild (4,436) | 0.486 (AUC 0.524) | **0.688** (AUC 0.801) |
| User's held-out phone photos, all real (24) | 11 / 24 | **19 / 24** |

Weak spots of v2.2 on OpenFake's unseen generators: Recraft v3 0 %, Seedream 5 35 %,
GPT Image 2 56 %, Flux.2-klein 58 %, Sora 2 59 %; DOCCI real photos 71 %. Metrics:
`results/eval/colab_mix/` (`extra_report.txt` for the non-GenImage sets) and
`results/eval/v2.1_on_mix_tests/`; figures in `results/colab_mix/`.

All experiments (`results/metrics/experiment_comparison.csv`, `cross_generator_results.csv`):
original vs improved, no-JPEG-augmentation, ImageNet instead of checkpoint-81 initialisation,
frozen backbone, lower learning rate, ResNet-18, label smoothing. See the
[evaluation report](reports/evaluation_report.md).

## 6. Visualisations (`results/visualizations/`)

`training_curves.png`, `confusion_matrix.png`, `normalized_confusion_matrix.png`,
`roc_curve.png`, `precision_recall_curve.png`, `roc_pr_curves.png`,
`per_class_performance.png`, `confidence_distribution.png`, `threshold_analysis.png`,
`cross_generator_comparison.png`, `robustness_results.png`, `experiment_comparison.png`,
`gradcam/` (Grad-CAM for correct, false-positive and false-negative examples) and
`results/predictions/` (example galleries). Every figure is regenerated by
`src/visualize.py` / `src/explain.py` from the saved predictions.

## 7. Installation

```bash
git clone https://github.com/abdoshsht226/PiD_AIGID.git
cd PiD_AIGID
python -m venv .venv && .venv/Scripts/activate        # Linux/macOS: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Current model weights are attached to the GitHub release
[`v2.2`](https://github.com/abdoshsht226/PiD_AIGID/releases/tag/v2.2):
save `pid_resnet50_mix_best_epoch3.pth` as `results/checkpoints/best_model.pth` (used by the app).
The GenImage-only model is in release [`v2.1`](https://github.com/abdoshsht226/PiD_AIGID/releases/tag/v2.1)
(`pid_resnet50_colab_full_best_epoch8.pth`). The earlier 28k-image model is in release
[`v2.0-dl-improvements`](https://github.com/abdoshsht226/PiD_AIGID/releases/tag/v2.0-dl-improvements):
to use it instead, save `pid_resnet50_best_epoch12.pth` as `results/checkpoints/best_model.pth` (used by the app),
`pid_resnet50_final_epoch15.pth` as `final_model.pth`, and
`latest_checkpoint_epoch15_resumable.pth` (optimizer, scheduler, scaler, RNG) as
`latest_checkpoint.pth` to resume training.

## 8. Inference and the web app

```bash
python src/inference.py images/                     # every image in a folder
python app.py                                       # http://127.0.0.1:5000
```

The app loads `results/checkpoints/best_model.pth` once (override with `PID_MODEL_PATH`), runs
in eval mode under `torch.inference_mode`, analyses the deterministic centre 256x256 crop with
exactly the evaluation pre-processing, and returns REAL / AI-GENERATED with the probability of
each class (decision threshold 0.5, `PID_THRESHOLD`). Corrupted files, non-images and files over
20 MB get a clear error message. Supported: JPEG, PNG, WebP, BMP, TIFF, GIF.

## 9. Reproducing training and evaluation

```bash
python scripts/download_data.py configs/data_plan.json D:/pid_data/hf val,test,train   # ~20 GB
python src/train.py --config configs/training_config.yaml --set data.root=D:/pid_data/hf
python src/train.py --config configs/training_config.yaml --resume experiments/improved_jpegaug/checkpoints/latest_checkpoint.pth
bash scripts/run_experiments.sh            # main run + all ablations + evaluation
python src/evaluate.py --checkpoint results/checkpoints/best_model.pth --name improved --robustness
python scripts/summarize.py                # experiment_comparison.csv
python src/visualize.py --history logs/training_history.csv --eval results/eval/improved_jpegaug \
       --compare results/eval/original_ckpt81 results/eval/abl_no_jpeg_aug \
       --labels "original ckpt81" "no JPEG aug" "improved (JPEG aug)" --ablation results/metrics/experiment_comparison.csv
python src/explain.py --checkpoint results/checkpoints/best_model.pth --eval results/eval/improved_jpegaug
```

`train.py` refuses to run without a CUDA GPU (`require_cuda: true`).

**Full-data training on Google Colab.** `notebooks/training_colab.ipynb` continues from the
released best model on ~172k SD v1.4 images (100 train files, `configs/data_plan_full.json`,
`configs/training_config_colab.yaml`) with the same validation set. Open it in Colab
(File -> Open notebook -> GitHub -> `abdoshsht226/PiD_AIGID`), choose a GPU runtime and Run all;
checkpoints, logs and history go to Google Drive (`MyDrive/PiD_AIGID/`) and a re-run resumes from
`latest_checkpoint.pth`. `notebooks/evaluation_colab.ipynb` then evaluates the result on the
same test split and compares it with the local model. The starting weights' validation loss is
the reference for `best_model.pth`, so continued training never replaces it with a worse model.

**Mixed-data training (v2.2).** `notebooks/training_mix_colab.ipynb` continues from v2.1 and
adds ~160k images of [OpenFake](https://huggingface.co/datasets/ComplexDataLab/OpenFake)
(CC BY-NC 4.0; real LAION/Pexels photos and ~70 modern generators such as GPT Image, Imagen 4,
DALL-E 3, Midjourney 6 and Flux) plus the user's own phone photos from
`MyDrive/PiD_AIGID/my_phone_photos/` (30 % held out for testing). `scripts/prepare_extra_data.py`
crops every image to at most 512x512 at an 8-aligned offset (no resizing) and stores the pixels
losslessly; `src/evaluate_extra.py` reports results on OpenFake's test split (unseen generators),
its Reddit in-the-wild set and the held-out phone photos. Config: `configs/training_config_mix.yaml`;
plan: `configs/data_plan_mix.json`. Phone photos are de-duplicated (file hash and difference hash)
before the train/test split. The v2.2 run used 332,314 training images (167,010 real, 165,304 AI)
and 3 epochs of ~20 min on an L4; validation loss fell every epoch (0.565 -> 0.283).

**Next run (from v2.2).** `notebooks/training_mix2_colab.ipynb` (`configs/training_config_mix2.yaml`)
trains up to 7 epochs with stronger augmentation (JPEG quality 30-100, a second JPEG pass,
resizing 0.5-1.5x before compression, blur) and adds the 11 OpenFake test files that are not
scored, oversampling the generators v2.2 missed (Recraft, Seedream, GPT Image 2, Sora, Nano
Banana Pro). The scored test images are the same as for v2.2, but for those generators the test
then measures new images of a seen generator. OpenFake's `supplement_t2i` (generators released
after v2.0, none in training) is added as an unseen-generator test (`test_supplement`).

## 10. Repository layout

```
src/        pid.py (residual), data.py, loader.py, model.py, train.py, evaluate.py,
            metrics.py, visualize.py, explain.py, inference.py
app.py, templates/   Flask app
configs/    training_config.yaml, model_config.yaml, data_plan.json
scripts/    plan_downloads.py, download_data.py, dataset_stats.py, run_experiments.sh, summarize.py
experiments/<run>/   config_used.yaml, training.log, training_history.csv/json (weights not in git)
results/    eval/ (per-model metrics, predictions, robustness), eval_zero_pad/, metrics/,
            visualizations/, predictions/ (28k model), colab_full/ (v2.1), colab_mix/ (v2.2)
logs/       training.log, training_history.csv/json of the final model
reports/    audit, training, evaluation, technical and final reports
legacy/     the original implementation, unchanged
notebooks/  Colab notebooks
```

## 11. Limitations

* v2.2 trained for only 3 epochs on 40 of OpenFake's 608 train shards; validation loss was
  still falling, so it is probably under-trained.
* Robustness is still limited: under JPEG q75 v2.2 reaches 65.6 % on GenImage, and strong blur
  (sigma 2) or JPEG q50 bring it close to chance.
* Some modern generators are mostly missed (Recraft v3, Seedream 5, GPT Image 2) and in-the-wild
  Reddit images reach only 68.8 %.
* Only 24 held-out phone photos (19 correct); on the small `images/` set v2.2 still gets 3 / 6
  real photos and 9 / 11 AI images right, with the ChatGPT and Gemini images just below 0.5.
  Treat app outputs on personal photos with care.

## 12. Future work

Train v2.2 longer and on more OpenFake shards and phone photos; add the generators it misses; match JPEG statistics of real and fake images during training instead of
random re-compression; multi-crop test-time averaging; calibrate probabilities; add an
independent benchmark (e.g. Chameleon, WildFake).
