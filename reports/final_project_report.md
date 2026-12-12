# Final project report: PiD_AIGID improvements

Status legend: **done** = executed and verified; **partial** = executed with a stated
limitation; **not done** = not executed.

## A. Original project audit (details: `reports/project_audit.md`)

* **Architecture**: PiD residual of a 256x256 crop -> ResNet-50 (ImageNet init) -> 2 logits.
  Kept unchanged so the existing checkpoint can be continued.
* **Dataset**: GenImage (`nebula/GenImage-arrow`) streamed from the Hub; the original
  `take(1.28M).shard(200)` scheme made every shard a single generator: validation = ADM train
  files, "test" = ADM/BigGAN/Midjourney train files, checkpoint 81 = Midjourney only. The
  official test split was never used.
* **Main problems found**: (1) every real image is JPEG and every fake PNG, and the model
  learned that shortcut; (2) validation and test were neither independent nor per generator;
  (3) SGD without momentum/schedule, no AMP, accuracy-only logging; (4) small images were
  zero-padded (BigGAN 128 px -> 75 % black crop); (5) the app used a random crop and the
  rolling training checkpoint; (6) checkpoint files without scheduler/scaler/RNG state.
* **Implemented**: everything in sections C-H below; original code kept in `legacy/`.

## B. Training environment

| Item | Value |
|---|---|
| Colab connection | **done (second stage)**: the first 15 epochs ran on the local GPU because no Colab integration was available at the time; the full-data continuation (section L) then ran on Google Colab Pro (NVIDIA L4) with `notebooks/training_colab.ipynb` and was evaluated with `notebooks/evaluation_colab.ipynb`. |
| GPU | NVIDIA GeForce RTX 3050 6GB Laptop GPU (verified with `nvidia-smi` and `torch.cuda.get_device_name`) |
| VRAM | 6.0 GiB (peak allocated by training: 2.1 GiB) |
| CUDA | 12.8 (PyTorch wheel), driver 621.47 |
| PyTorch | 2.11.0+cu128, torchvision 0.26.0, Python 3.12.4 (venv `D:/pid_venv`) |
| Runtime | Windows 11, i7-13700H, 16 GB RAM; ~140 img/s training, 82-96 % mean GPU utilisation per epoch |

## C. Checkpoint restoration (done)

* Original: `checkpoints/checkpoint_shard_81.pth`, sha256 `445883519e7a...0466273`, unchanged
  at the end of the project. The Hugging Face copy (`abdallahelsheshtawy/pid-aigid-checkpoints2`)
  is private (HTTP 401), so the identical local file was used.
* Structure: single complete file, keys `shard=81`, `epoch=0`, `model_state_dict` (320
  tensors), `optimizer_state_dict` (SGD lr 1e-4, momentum 0), `loss=0.0977`. Not sharded or
  distributed: "81" is the 81st data shard of epoch 0.
* Restored: model weights (`strict=True`). Not restorable: optimizer state (stateless SGD),
  scheduler, AMP scaler, RNG, config (never saved).
* Verified before training: valid probabilities on the validation set (accuracy 74.1 %,
  AUC 0.707 on the JPEG-mixed validation set; recall 49 % on AI images, 99.9 % on real ones).
* Starting point of the new run: epoch 0 / step 0 of a new AdamW schedule, weights from
  checkpoint 81.

## D. Training (done)

* Configuration: `configs/training_config.yaml` (AdamW lr 1e-4, wd 0.05, warm-up 200 + cosine,
  batch 32, fp16 AMP, clip 1.0, JPEG p 0.5 + blur p 0.1 + flip, early stopping on val loss,
  patience 3). Data: 27,905 SD v1.4 training images, 3,403 validation images.
* Additional epochs: 12 (run `improved_jpegaug`) + 3 resumed (run `improved_jpegaug_ext`, early
  stopped) = **15 epochs, 13,080 optimizer steps** after checkpoint 81 (which itself had seen
  ~290k images in one partial epoch).
* Duration: 43.5 min + 11.4 min of GPU training (plus ~2.7 h for the six ablations, some of it slowed by the laptop sleeping).
* Best validation result: epoch 12, val loss 0.1948, accuracy 0.910, F1 0.911, ROC-AUC 0.976
  (JPEG-mixed validation set).
* History: `logs/training_history.csv` / `.json`, `logs/training.log`;
  per-run copies in `experiments/<run>/`.
* Resume: tested by a hard kill (`experiments/resume_test/training.log`) and used for the
  extension run.

## E. Final evaluation (done)

Official GenImage test split, 32,000 images (8 generators x 2,000 + 2,000), threshold 0.5,
positive class AI-GENERATED:

| Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | FPR | FNR |
|---|---|---|---|---|---|---|---|---|
| 0.9725 | 0.9814 | 0.9633 | 0.9818 | 0.9722 | 0.9961 | 0.9967 | 0.0182 | 0.0367 |

Confusion matrix: TN 15,708, FP 292, FN 588, TP 15,412. Macro/weighted F1 0.9725.
Generalisation: 96.8-99.4 % on 7 of 8 generators, 88.9 % on ADM.
Robustness: JPEG q95 70.2 % (original: 50.1 %), JPEG q75 65.6 % (50.3 %), resize x0.5 79.7 %
(55.8 %), blur sigma 1 86.3 % (58.8 %), blur sigma 2 53.7 % (51.4 %).
Full tables: `reports/evaluation_report.md`, `results/eval/improved_jpegaug/`.

## F. Experiments (done)

| Experiment | Acc (clean) | ROC-AUC | Acc JPEG q95 | Acc blur 1 |
|---|---|---|---|---|
| original checkpoint 81 | 0.9912 | 0.9991 | 0.501 | 0.588 |
| improved (main) | 0.9725 | 0.9961 | 0.702 | 0.863 |
| no JPEG augmentation | 0.9982 | 0.9999 | 0.500 | 0.564 |
| ImageNet init | 0.9616 | 0.9909 | 0.711 | 0.851 |
| frozen backbone | 0.9752 | 0.9969 | 0.623 | 0.650 |
| lr 3e-5 | 0.9784 | 0.9967 | 0.682 | 0.766 |
| ResNet-18 | 0.9631 | 0.9913 | 0.678 | 0.799 |
| label smoothing 0.1 | 0.9773 | 0.9955 | 0.705 | 0.843 |

* Original vs improved: the original wins on the clean test because it detects the file
  format; it fails on every JPEG-compressed fake. The improved model is the only robust one.
* Cross-generator: trained on SD v1.4 only, tested on 8 generators (section E).
* Cross-dataset: **partial**: no second benchmark was available offline; a 17-image check on the
  user's own `images/` folder is reported, with the improved model producing false positives on
  phone photos (evaluation report, section 7).
* Robustness: JPEG, resizing, blur, crop position (section E).
* Thresholds: sweep 0.1-0.9 and a validation-tuned threshold (0.551, same accuracy as 0.5).
* Post-hoc fix: tiled instead of zero padding for small images (+48 points on BigGAN for the
  improved model), found with Grad-CAM; zero-padding results kept in `results/eval_zero_pad/`.

## G. Visualisations (done) - `results/visualizations/`

| File | Observation |
|---|---|
| `training_curves.png` | train/val loss fall together until epoch 10-12, no over-fitting; LR warm restart at epoch 13 visible |
| `confusion_matrix.png`, `normalized_confusion_matrix.png` | errors are mostly false negatives (3.7 %) vs false positives (1.8 %) |
| `roc_curve.png`, `precision_recall_curve.png`, `roc_pr_curves.png` | AUC >= 0.99 on every generator except ADM (0.984) |
| `per_class_performance.png` | balanced precision/recall across the two classes |
| `confidence_distribution.png` | 94 % of predictions have confidence > 0.9 (99.1 % correct) |
| `threshold_analysis.png` | accuracy flat between 0.4 and 0.7 |
| `cross_generator_comparison.png` | original vs no-aug vs improved per generator |
| `robustness_results.png` | the JPEG collapse of the original models vs the improved model |
| `experiment_comparison.png` | all ablations, clean vs JPEG q95 |
| `gradcam/*.png`, `results/predictions/*/gallery.png` | correct / FP / FN examples with residual and Grad-CAM |

## H. Final artifacts

| Artifact | Location |
|---|---|
| Original checkpoint (unchanged) | `checkpoints/checkpoint_shard_81.pth` (local; not in git, `*.pth` ignored) |
| Best model (epoch 12) | `results/checkpoints/best_model.pth`; release asset `pid_resnet50_best_epoch12.pth` |
| Final model (epoch 15) | `results/checkpoints/final_model.pth`; release asset `pid_resnet50_final_epoch15.pth` |
| Latest resumable checkpoint | `results/checkpoints/latest_checkpoint.pth`; release asset `latest_checkpoint_epoch15_resumable.pth` |
| Configs | `configs/training_config.yaml`, `configs/model_config.yaml`, `configs/data_plan.json`, `experiments/*/config_used.yaml` |
| Class mapping / pre-processing | stored inside every new checkpoint (`class_names`, `positive_class`, `preprocessing`) and in `configs/model_config.yaml` |
| Reports | `reports/project_audit.md`, `training_report.md`, `evaluation_report.md`, `technical_report.md`, this file |
| Notebooks | `notebooks/training_colab.ipynb`, `notebooks/evaluation_colab.ipynb` (written, **not executed** on Colab) |
| Logs / history | `logs/`, `experiments/*/training.log`, `experiments/*/training_history.csv` |

The model loads outside any training runtime with `src/model.py::load_model` (verified for all
three files and for the stripped release weights).

## I. GitHub

* Repository: https://github.com/abdoshsht226/PiD_AIGID
* Branch: `deep-learning-improvements` (created from `main` at `7dfda48`; `main` untouched, no
  force-push, nothing merged).
* Commits: pipeline rebuild (code, configs, scripts, notebooks, legacy copy); results, reports
  and README. See `git log main..deep-learning-improvements`.
* Files modified: `app.py`, `src/pid.py`, `src/model.py`, `src/metrics.py`, `src/inference.py`,
  `requirements.txt`, `.gitignore`; moved to `legacy/original_src/`: `pipeline.py`,
  `stream_data.py`, `testing.py`, `__try_out.py`; added: `src/data.py`, `src/loader.py`,
  `src/train.py`, `src/evaluate.py`, `src/visualize.py`, `src/explain.py`, `configs/`,
  `scripts/`, `notebooks/`, `reports/`, `results/` (metrics, figures, predictions), `logs/`,
  `experiments/*/` (logs and histories), `README.md`.
* Release: pre-release `v2.0-dl-improvements` on the branch, with the three model files and
  their SHA-256 sums. The weights inherit GenImage's non-commercial licence terms.

## J. Remaining limitations / not completed

1. The first stage ran on the local laptop GPU; only the full-data continuation ran on Colab.
2. The final model saw 172k of the ~324k SD v1.4 training images (one generator); the test set
   uses 4k of 12-16k test images per generator.
3. Single training seed per configuration; ablations ran 3-5 epochs instead of 12.
4. No independent cross-dataset benchmark; the in-the-wild check has 17 images and shows false
   positives on phone photos.
5. Robustness remains limited under strong JPEG (q50: 56 %) and strong blur (sigma 2: 54 %).
6. The padding fix was chosen after inspecting test-set Grad-CAM maps (documented as post-hoc).
7. ADM, GLIDE and BigGAN remain the hardest generators (95.9-96.5 % for the final model).
8. Under JPEG compression the final model still misses most AI images (q75: 46 % AI recall).

## K. Final assessment

The project is suitable for a university submission as an honest, reproducible study: it has
a documented audit, a working resumable GPU training pipeline continued from the original
checkpoint, evaluation on the official test split of eight generators, ablations, robustness
tests, explainability, a working app and complete documentation. Its strongest contribution is
showing, with measurements, that the original 99 % accuracy came largely from a JPEG/PNG
shortcut, and that JPEG augmentation (plus a padding fix) produces a model that is slightly
less accurate on clean data but substantially more robust. It is **not** a production-grade
detector: it was trained on one generator with limited data, and it misclassifies many
phone-camera photos. A submission should present it that way and cite GenImage, the PiD
paper and the "Fake or JPEG?" bias study.

## L. Full-data training on Colab (done)

* Continued from the epoch-12 model for 8 epochs on ~172k SD v1.4 images on a Colab L4
  (training report, section 8). Validation loss 0.2055 -> 0.1677, accuracy 0.904 -> 0.924,
  ROC-AUC 0.973 -> 0.983, improving every epoch.
* Test set (32,000 images, evaluation report, section 10): accuracy **0.9725 -> 0.9811**,
  F1 0.972 -> 0.981, ROC-AUC 0.9961 -> 0.9970; ADM 88.9 % -> 96.4 %; robustness better in
  almost every condition (JPEG q95 0.702 -> 0.713, resize x0.5 0.798 -> 0.830, blur s1 0.863 -> 0.881).
* Own photos: 3 / 6 real and 9 / 11 AI correct (28k model: 1 / 6 and 10 / 11).
* The final model replaces the 28k model in the app; weights in GitHub release `v2.1`.
* Conclusion: more data of the same generator helps clearly on held-out generators (mostly ADM)
  and a little on robustness, but does not solve JPEG robustness or phone-photo false alarms;
  those need training data with more diverse real photos and JPEG'd fakes.

## M. Mixed-data model v2.2 (done)

* v2.1 continued for 3 epochs on 332k images: GenImage SD v1.4, ~160k OpenFake images (real
  LAION/Pexels photos, ~70 modern generators) and the user's phone photos.
* GenImage test unchanged (accuracy 0.9815, ROC-AUC 0.9983); OpenFake unseen generators
  0.661 -> 0.832; Reddit in-the-wild 0.486 -> 0.688; held-out phone photos 11/24 -> 19/24.
* Still weak: JPEG robustness, Recraft v3 / Seedream / GPT Image 2, small phone test set.
* v2.2 is now the app's model; weights in GitHub release `v2.2`.
