# Evaluation report

Model evaluated: `results/checkpoints/best_model.pth` ("improved": checkpoint 81 fine-tuned 12
epochs on SD v1.4 with JPEG augmentation). Every number comes from `results/eval/<model>/`
(`metrics.json`, `classification_report.txt`, `predictions.csv`, `robustness.csv`) written by
`src/evaluate.py`, and every figure from `src/visualize.py` / `src/explain.py`.

## 1. Set-up

* **Test set**: the official GenImage *test* split (never used for training, model selection,
  early stopping or threshold choice), 2,000 real + 2,000 AI-generated images for each of 8
  generators = **32,000 images**. Real images are ImageNet validation photos.
* **Training generator**: SD v1.4 only. The other seven generators are unseen
  (cross-generator evaluation).
* **Positive class** = AI-GENERATED (1), **negative class** = REAL (0).
  **Decision threshold** = 0.5 on the softmax probability P(AI-GENERATED).
* Pre-processing: RGB, centre 256x256 crop (images smaller than 256 px tiled), PiD residual.
* Hardware: RTX 3050 Laptop GPU, fp16 inference.

## 2. Overall results (threshold 0.5)

| Metric | Improved | Original ckpt 81 | No JPEG aug |
|---|---|---|---|
| Accuracy | **0.9725** | 0.9912 | 0.9982 |
| Precision (AI) | 0.9814 | 0.9992 | 0.9999 |
| Recall = sensitivity (AI) | 0.9633 | 0.9832 | 0.9964 |
| Specificity (real) | 0.9818 | 0.9992 | 0.9999 |
| F1 (AI) | 0.9722 | 0.9911 | 0.9982 |
| ROC-AUC | 0.9961 | 0.9991 | 0.9999 |
| PR-AUC (average precision) | 0.9967 | 0.9993 | 0.9998 |
| False positive rate | 0.0182 | 0.0008 | 0.0001 |
| False negative rate | 0.0367 | 0.0168 | 0.0036 |

Confusion matrix of the improved model (rows = true, columns = predicted):

| | pred. REAL | pred. AI |
|---|---|---|
| **true REAL** | 15,708 (TN) | 292 (FP) |
| **true AI** | 588 (FN) | 15,412 (TP) |

Per class: REAL precision 0.9639 / recall 0.9818 / F1 0.9728; AI-GENERATED precision 0.9814 /
recall 0.9633 / F1 0.9722. Macro average P/R/F1 = 0.9727 / 0.9725 / 0.9725; weighted average is
identical because the classes are balanced (16,000 each).

Figures: `confusion_matrix.png`, `normalized_confusion_matrix.png`, `roc_curve.png`,
`precision_recall_curve.png`, `roc_pr_curves.png`, `per_class_performance.png`.

**Why the clean numbers of the improved model are lower.** Every real image in GenImage is a
JPEG and every fake a PNG. The original checkpoint and the model fine-tuned without JPEG
augmentation exploit that: see section 5, where saving the fakes as JPEG makes both call
*every* fake real. Their clean accuracy measures the file format as much as image
generation. The improved model was trained so the format carries no information; its clean
accuracy is the more honest estimate.

## 3. Cross-generator results (improved model, threshold 0.5)

| Generator | Acc | Real acc (spec.) | AI acc (recall) | Precision | F1 | ROC-AUC | PR-AUC | Acc ckpt81 | Acc no-JPEG-aug |
|---|---|---|---|---|---|---|---|---|---|
| SD v1.4 (train gen.) | 0.9885 | 0.9775 | 0.9995 | 0.9780 | 0.9886 | 0.9998 | 0.9998 | 0.9962 | 1.0000 |
| SD v1.5 | 0.9938 | 0.9880 | 0.9995 | 0.9881 | 0.9938 | 0.9998 | 0.9998 | 0.9938 | 0.9998 |
| Midjourney | 0.9875 | 0.9815 | 0.9935 | 0.9817 | 0.9876 | 0.9991 | 0.9993 | 0.9872 | 0.9940 |
| Wukong | 0.9918 | 0.9845 | 0.9990 | 0.9847 | 0.9918 | 0.9996 | 0.9995 | 0.9908 | 1.0000 |
| VQDM | 0.9900 | 0.9810 | 0.9990 | 0.9813 | 0.9901 | 0.9999 | 0.9999 | 0.9988 | 1.0000 |
| ADM | 0.8892 | 0.9835 | 0.7950 | 0.9797 | 0.8777 | 0.9838 | 0.9843 | 0.9942 | 0.9982 |
| GLIDE | 0.9680 | 0.9795 | 0.9565 | 0.9790 | 0.9676 | 0.9951 | 0.9957 | 0.9858 | 0.9988 |
| BigGAN | 0.9712 | 0.9785 | 0.9640 | 0.9782 | 0.9710 | 0.9916 | 0.9940 | 0.9830 | 0.9948 |

Seven of eight generators are above 96.8 % although only SD v1.4 was used for training.
ADM is the weakest (79.5 % recall on its fakes; its ROC-AUC of 0.984 shows the ranking is still
good and the fixed 0.5 threshold is part of the problem). BigGAN (a GAN at 128 px) reaches
97.1 % only with the tiled padding described in the technical report; with the original zero
padding it was 49.0 % (`results/metrics/padding_comparison.csv`). Figure:
`cross_generator_comparison.png`.

## 4. Threshold analysis and confidence

| Threshold | Accuracy | Precision | Recall | Specificity | F1 |
|---|---|---|---|---|---|
| 0.1 | 0.9565 | 0.9307 | 0.9864 | 0.9266 | 0.9577 |
| 0.2 | 0.9650 | 0.9531 | 0.9782 | 0.9518 | 0.9655 |
| 0.3 | 0.9686 | 0.9648 | 0.9728 | 0.9645 | 0.9688 |
| 0.4 | 0.9716 | 0.9743 | 0.9686 | 0.9745 | 0.9715 |
| 0.5 | 0.9725 | 0.9814 | 0.9633 | 0.9818 | 0.9722 |
| 0.6 | 0.9727 | 0.9865 | 0.9586 | 0.9869 | 0.9723 |
| 0.7 | 0.9724 | 0.9905 | 0.9541 | 0.9908 | 0.9719 |
| 0.8 | 0.9710 | 0.9937 | 0.9481 | 0.9940 | 0.9704 |
| 0.9 | 0.9673 | 0.9970 | 0.9375 | 0.9972 | 0.9663 |

The validation-tuned threshold (Youden's J on the JPEG-mixed validation set, never on test)
is 0.551 and gives 0.9723 test accuracy, the same as 0.5, so 0.5 is kept. Raising the
threshold trades recall for precision almost symmetrically between 0.3 and 0.7
(`threshold_analysis.png`).

Confidence (max class probability): mean 0.985 on correct and 0.782 on wrong predictions;
94.0 % of test images get a confidence above 0.9 and those are 99.1 % correct; only 1.1 % of
images fall in the uncertain band 0.4 < P(AI) < 0.6 (`confidence_distribution.png`).

## 5. Robustness (2,400 test images: 150 real + 150 AI per generator)

Each cell: accuracy / ROC-AUC / recall on AI images / accuracy on real images.

| Condition | ckpt 81 acc / AUC / AI recall / real acc | no JPEG aug acc / AUC / AI recall / real acc | improved acc / AUC / AI recall / real acc |
|---|---|---|---|
| clean | 0.991 / 0.999 / 0.983 / 0.999 | 0.999 / 1.000 / 0.998 / 1.000 | 0.970 / 0.996 / 0.963 / 0.978 |
| jpeg_q95 | 0.501 / 0.475 / 0.003 / 1.000 | 0.500 / 0.603 / 0.000 / 1.000 | 0.702 / 0.761 / 0.589 / 0.815 |
| jpeg_q90 | 0.502 / 0.506 / 0.005 / 1.000 | 0.500 / 0.573 / 0.000 / 1.000 | 0.683 / 0.736 / 0.539 / 0.828 |
| jpeg_q75 | 0.503 / 0.619 / 0.007 / 1.000 | 0.500 / 0.495 / 0.000 / 1.000 | 0.656 / 0.697 / 0.487 / 0.824 |
| jpeg_q50 | 0.502 / 0.644 / 0.006 / 0.999 | 0.500 / 0.460 / 0.000 / 1.000 | 0.561 / 0.617 / 0.198 / 0.923 |
| resize_x0.5 | 0.558 / 0.686 / 0.954 / 0.162 | 0.551 / 0.603 / 0.989 / 0.113 | 0.797 / 0.913 / 0.941 / 0.654 |
| resize_x0.75 | 0.598 / 0.847 / 0.985 / 0.212 | 0.578 / 0.709 / 0.998 / 0.159 | 0.898 / 0.979 / 0.980 / 0.816 |
| resize_x1.5 | 0.649 / 0.782 / 0.959 / 0.339 | 0.620 / 0.703 / 0.984 / 0.257 | 0.890 / 0.950 / 0.919 / 0.861 |
| blur_s0.5 | 0.777 / 0.956 / 0.980 / 0.575 | 0.761 / 0.903 / 0.997 / 0.525 | 0.958 / 0.994 / 0.980 / 0.935 |
| blur_s1.0 | 0.588 / 0.752 / 0.980 / 0.196 | 0.564 / 0.657 / 0.996 / 0.133 | 0.863 / 0.967 / 0.974 / 0.752 |
| blur_s2.0 | 0.514 / 0.502 / 0.913 / 0.115 | 0.514 / 0.506 / 0.976 / 0.052 | 0.537 / 0.657 / 0.908 / 0.166 |
| crop_tl | 0.980 / 0.990 / 0.965 / 0.996 | 0.990 / 1.000 / 0.982 / 0.999 | 0.964 / 0.993 / 0.948 / 0.979 |
| crop_br | 0.988 / 0.997 / 0.978 / 0.999 | 0.995 / 1.000 / 0.990 / 0.999 | 0.967 / 0.995 / 0.956 / 0.978 |

Findings:
* **JPEG**: checkpoint 81 and the no-augmentation model collapse to 50 % at every quality
  (they predict REAL for every compressed fake). The improved model keeps 70 % at q95 and 66 %
  at q75. This is the clearest evidence that the original detector learned the PNG/JPEG
  difference. Robustness to strong compression (q50: 56 %) is still poor.
* **Resizing and blur**: the original models call most *real* images AI after resizing or a
  blur of sigma 1 (real accuracy 11-34 %); the improved model keeps 65-86 % on real images and
  80-90 % overall. Strong blur (sigma 2) defeats all models: it erases the pixel-level residual
  the method relies on.
* **Crop position**: corner crops change accuracy by less than 1 point, so the decision does
  not depend on where in the image the crop is taken.

Figure: `robustness_results.png`.

## 6. Ablation and comparison experiments

All trained on the same data, evaluated on the same 32,000 test images
(`results/metrics/experiment_comparison.csv`, `experiment_comparison.png`):

| Experiment | What changes | Epochs (best) | Acc | F1 | ROC-AUC | Acc JPEG q95 | Acc JPEG q75 | Acc resize 0.5 | Acc blur 1 |
|---|---|---|---|---|---|---|---|---|---|
| original_ckpt81 | no training (baseline) | - | 0.9912 | 0.9911 | 0.9991 | 0.501 | 0.503 | 0.558 | 0.588 |
| **improved_jpegaug** | main run | 12 (12) | 0.9725 | 0.9722 | 0.9961 | 0.702 | 0.656 | **0.797** | **0.863** |
| abl_no_jpeg_aug | no JPEG / blur augmentation | 4 (1) | **0.9982** | **0.9982** | **0.9999** | 0.500 | 0.500 | 0.551 | 0.564 |
| abl_imagenet_init | ImageNet weights instead of ckpt 81 | 5 (5) | 0.9616 | 0.9610 | 0.9909 | **0.711** | 0.670 | 0.787 | 0.851 |
| abl_frozen_backbone | only the fc layer trained (ckpt-81 features) | 3 (2) | 0.9752 | 0.9755 | 0.9969 | 0.623 | 0.604 | 0.625 | 0.650 |
| abl_lr_3e-5 | learning rate 3e-5 instead of 1e-4 | 5 (4) | 0.9784 | 0.9785 | 0.9967 | 0.682 | 0.667 | 0.742 | 0.766 |
| abl_resnet18 | ResNet-18 (ImageNet init) | 5 (5) | 0.9631 | 0.9629 | 0.9913 | 0.678 | 0.664 | 0.769 | 0.799 |
| abl_label_smoothing | label smoothing 0.1 | 5 (5) | 0.9773 | 0.9773 | 0.9955 | 0.705 | **0.675** | 0.778 | 0.843 |

What each shows:
* **JPEG augmentation (no_jpeg_aug vs improved)**: without it the model reaches 100 % training
  accuracy within 4 epochs and near-perfect clean test numbers while failing completely on
  JPEG fakes; its validation loss on the JPEG-mixed set (3.1) is 16x that of the improved model.
  The augmentation is the single most important change.
* **Initialisation (imagenet_init vs improved)**: the final improved model (checkpoint 81, 12
  epochs) is 1.1 points more accurate on clean data than the ImageNet-initialised model
  (5 epochs), with similar robustness. At an equal budget the checkpoint gives no advantage:
  after 5 epochs the validation loss is 0.219 from checkpoint 81 and 0.208 from ImageNet. The
  checkpoint's features were learned on the PNG/JPEG shortcut and have to be partly
  un-learned, so continuing from it saves little.
* **Frozen vs fine-tuned backbone**: a linear probe on checkpoint-81 features scores well on
  clean data but is the least robust trained model (62 % at JPEG q95, 65 % after blur). The
  features learned on PNG fakes are format-dependent; fine-tuning the whole network is needed.
* **Learning rate**: 3e-5 for 5 epochs gives slightly higher clean accuracy (0.978 vs 0.973)
  but lower robustness (blur 0.77 vs 0.86, resize 0.74 vs 0.80) than 1e-4 for 12 epochs; its
  validation loss (0.247) is also higher than the main run's (0.195).
* **Architecture (ResNet-18 vs ResNet-50, both ImageNet-initialised, 5 epochs)**: same clean
  accuracy (0.963 vs 0.962) but 3-5 points less robust (JPEG q95 0.678 vs 0.711, blur 0.799 vs
  0.851); the larger network is kept.
* **Regularisation**: label smoothing gives a model very close to the main run (slightly
  better at JPEG q75, slightly worse after resizing/blur); it was not adopted because the
  difference is within the noise of a single run.
* **Thresholds**: section 4.

Caveat: each configuration was trained once (single seed) and the ablations for 3-5 epochs
instead of 12; differences below ~1 point should not be over-interpreted.

## 7. Cross-dataset / in-the-wild check

No second benchmark dataset was available locally. As a small sanity check the improved model
and the baselines were run on the user's own `images/` folder (`src/inference.py images/`).
Using only the files whose names state the label (real_1/2/3/5/6, the webcam photo WIN_..., and
11 files named fake/ChatGPT/Gemini):

| Model | Real correct | AI correct |
|---|---|---|
| original ckpt 81 | 6 / 6 | 9 / 11 (misses both Gemini images) |
| no JPEG aug | 6 / 6 | 9 / 11 (misses both Gemini images) |
| improved | 1 / 6 (P(AI) 0.50-0.93 on phone photos) | 10 / 11 |

In this folder every real photo is a JPEG and every AI image a PNG, so the two shortcut models
score well for the same reason as on GenImage. The improved model detects more AI images,
including a Gemini image both others miss, but it flags most of the phone photos as AI,
mostly with probabilities only just above 0.5. Phone-camera JPEGs (sharpening, HDR, different
quantisation tables) are outside the ImageNet-only real distribution of GenImage. 17 images
are far too few for a conclusion; this is reported as a limitation, not as a result.

## 8. Explainability

Grad-CAM (layer4) for correct, false-positive and false-negative test images:
`results/visualizations/gradcam/*.png` and `results/predictions/*/gallery.png` (original crop,
PiD residual, heat-map overlay; the CSV next to each gallery lists the images).
* For the original zero padding, false negatives on BigGAN concentrated on the black border,
  which led to the padding fix.
* False positives are dominated by real photos with strong JPEG blocking (low-quality or
  greyscale JPEGs, text overlays, flat backgrounds): their residual shows large flat 8x8
  blocks, and the heat maps sit on those regions. The model associates heavy, uniform
  quantisation with generated content.
* Heat maps are coarse (8x8 cells) and only show where the residual raised the logit; they are
  not proof of the model's reasoning.

## 9. Limitations of the evaluation

Single training seed; a 4k-per-generator test subsample (not the full 6-8k); the real class of
every GenImage subset is ImageNet, so "cross-generator" does not mean "cross-camera"; no
independent dataset; JPEG robustness measured at fixed qualities on both classes at once.

## 10. Final model: full-data Colab training (172k images)

The model of the training report, section 8, evaluated on the same 32,000 official test images
with `notebooks/evaluation_colab.ipynb` (Colab L4). The 28k-image model was re-evaluated in the
same run; its numbers match section 2 to within 0.0001. Files: `results/eval/colab_full/`,
figures and Grad-CAM in `results/colab_full/`.

| Metric (threshold 0.5) | Final (172k) | Improved (28k) |
|---|---|---|
| Accuracy | **0.9811** | 0.9725 |
| Precision (AI) | 0.9875 | 0.9814 |
| Recall (AI) | 0.9744 | 0.9633 |
| Specificity (real) | 0.9877 | 0.9818 |
| F1 (AI) | 0.9809 | 0.9722 |
| ROC-AUC | 0.9970 | 0.9961 |
| PR-AUC | 0.9975 | 0.9967 |
| FP / FN | 197 / 409 | 292 / 587 |

| Generator | Acc final | AI recall final | Acc 28k | AI recall 28k |
|---|---|---|---|---|
| SD v1.4 | 0.993 | 0.999 | 0.989 | 1.000 |
| SD v1.5 | 0.994 | 0.999 | 0.994 | 1.000 |
| Midjourney | 0.988 | 0.990 | 0.988 | 0.994 |
| Wukong | 0.993 | 0.999 | 0.992 | 0.999 |
| VQDM | 0.993 | 1.000 | 0.990 | 0.999 |
| ADM | **0.964** | **0.938** | 0.889 | 0.795 |
| GLIDE | 0.959 | 0.930 | 0.968 | 0.957 |
| BigGAN | 0.965 | 0.943 | 0.971 | 0.964 |

More data mainly fixes ADM (+7.5 points); GLIDE and BigGAN lose 0.6-0.9 points, the other
generators are unchanged or slightly better. Real-image specificity rises on every generator.

Robustness (same 2,400-image protocol as section 5, accuracy):

| Condition | Final (172k) | Improved (28k) |
|---|---|---|
| clean | 0.983 | 0.970 |
| JPEG q95 / q90 / q75 / q50 | 0.713 / 0.693 / 0.664 / 0.580 | 0.702 / 0.683 / 0.656 / 0.561 |
| resize x0.5 / x0.75 / x1.5 | 0.830 / 0.918 / 0.888 | 0.798 / 0.898 / 0.890 |
| blur sigma 0.5 / 1 / 2 | 0.966 / 0.881 / 0.525 | 0.958 / 0.863 / 0.537 |
| crop top-left / bottom-right | 0.976 / 0.979 | 0.964 / 0.968 |

Every condition improves except resize x1.5 and blur sigma 2 (within ~1 point). JPEG
compression of AI images is still the main weakness: at q75 only 46 % of the AI images are
detected.

**Own images** (`images/`, same 17 files as section 7): real 3 / 6 correct (28k model 1 / 6),
AI 9 / 11 (28k model 10 / 11). The final model is less eager to call phone photos AI but now
misses `chatgpt.png` (P(AI) 0.01) as well as the Gemini image. Still far too few images for a
conclusion.

## 11. v2.2: mixed-data model (GenImage + OpenFake + phone photos)

Trained from v2.1 for 3 epochs on 332,314 images (training report, section 9); evaluated with
`notebooks/training_mix_colab.ipynb`. GenImage numbers use the same 32,000 test images as above;
the other sets come from OpenFake (CC BY-NC 4.0, revision v2.0) and the user's photos.

| Test set | v2.1 | v2.2 |
|---|---|---|
| GenImage accuracy / ROC-AUC | 0.9811 / 0.9970 | **0.9815 / 0.9983** |
| GenImage precision / recall (AI) | 0.9875 / 0.9744 | 0.9801 / **0.9829** |
| OpenFake test (12,248; 21 unseen generators; ImageNet + DOCCI reals) accuracy / AUC | 0.661 / 0.784 | **0.832 / 0.920** |
| OpenFake Reddit in-the-wild (4,436) accuracy / AUC | 0.486 / 0.524 | **0.688 / 0.801** |
| Held-out phone photos (24, all real) | 11 / 24 | **19 / 24** |

Robustness on GenImage (2,400 images): JPEG q95 0.713 -> 0.729, q75 0.664 -> 0.656,
resize x0.5 0.830 -> 0.841, blur sigma 1 0.881 -> 0.876: essentially unchanged.

OpenFake test per source (accuracy, v2.1 -> v2.2): ImageNet reals 0.980 -> 0.973,
DOCCI reals 0.456 -> 0.712, Z-Image-Turbo 0.715 -> 0.915, Flux.2-klein 0.243 -> 0.576,
Illustrious 0.537 -> 0.916, GPT Image 1.5 0.711 -> 0.779, Midjourney 7 0.995 -> 1.000,
Veo 3 0.565 -> 0.850, Sora 2 0.376 -> 0.588, GPT Image 2 0.375 -> 0.556,
Seedream 5 0.265 -> 0.353, Nano Banana Pro 0.431 -> 0.745, Recraft v3 0.000 -> 0.000
(full table: `results/eval/colab_mix/extra_report.txt`, `results/eval/v2.1_on_mix_tests/extra_report.txt`).

Own `images/` folder (section 7): unchanged at 3 / 6 real and 9 / 11 AI correct; the ChatGPT
and Gemini images now get P(AI) 0.43 and 0.49 instead of 0.01 and 0.08.

Conclusion: adding modern generators and other real-photo sources generalises much better to
unseen generators and in-the-wild images without losing anything on GenImage. JPEG robustness
did not change, and a few generators (Recraft v3, Seedream) remain undetected.
