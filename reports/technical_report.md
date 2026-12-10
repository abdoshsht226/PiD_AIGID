# Technical report: PiD residuals + ResNet-50 for AI-generated image detection

This report explains the method as it is implemented in `src/`. Results are in
`reports/evaluation_report.md`; the training run is documented in `reports/training_report.md`.

## 1. Problem formulation

Given an RGB image x, predict y in {0 = REAL, 1 = AI-GENERATED}. **AI-GENERATED is the positive
class** in every metric. The model outputs two logits z = f_theta(x); the softmax gives
p = P(y = 1 | x) and the decision is y_hat = 1 if p >= t, with t = 0.5 unless stated
otherwise (a validation-tuned t is reported separately and never fitted on test data).

## 2. Why deep learning

Generated images differ from camera images in low-level statistics (up-sampling layers,
VAE decoders, missing sensor noise, colour-space rounding) that are spatially distributed,
content-dependent and generator-dependent. Hand-written rules on such signals break as soon
as the generator changes. A convolutional network can learn a hierarchy of local filters
over these statistics directly from labelled data, and transfer learning from ImageNet gives
it a good starting set of filters even though the input is not a natural image.

## 3. Input representation: the PiD residual (`src/pid.py`)

1. **RGB conversion** (`to_rgb`): palette, grey, RGBA, CMYK and 16-bit images become 8-bit RGB.
2. **Crop, never resize** (`prepare_crop`): a 256x256 crop (random position in training,
   centre at evaluation). Any interpolation mixes neighbouring pixels and destroys the signal
   below. Images smaller than 256 px are **tiled** (`np.pad(..., mode="wrap")`) instead of
   zero-padded (see section 9).
3. **Pixelwise decomposition residual** (`pid_residual`). With M the BT.601 RGB->YUV matrix
   (no offset) and M^-1 its inverse, for every pixel x in R^3:

       r(x) = x - round( M^-1 * floor( M * x ) )

   The forward transform followed by quantisation (floor) and the inverse transform followed
   by rounding is a lossy round trip; its error pattern depends on how the pixel values were
   produced. Camera images that went through a real YUV/JPEG pipeline and images produced by a
   generator leave different residual statistics. For 8-bit input r is integer-valued in
   [-3, 3]. No normalisation is applied (the original checkpoint was trained that way).

The result is a 3x256x256 tensor that contains almost no semantic content (see the residual
panels in `results/visualizations/gradcam/`), which pushes the classifier towards
low-level evidence instead of objects.

## 4. Architecture and feature extraction (`src/model.py`)

torchvision ResNet-50 (25.6 M parameters, 23.5 M after replacing the head):

* stem: 7x7 conv stride 2 (64 ch) + BN + ReLU + 3x3 max-pool -> 64x64x64
* 4 stages of bottleneck blocks (3, 4, 6, 3 blocks; 1x1 -> 3x3 -> 1x1 convolutions with BN,
  ReLU and identity/projection shortcuts) -> 2048x8x8
* global average pooling -> 2048-d feature vector
* classification head: `Linear(2048, 2)`

Feature extraction is the whole convolutional trunk: early layers respond to local residual
patterns (period-2/period-8 structures, edges of flat regions), deeper layers aggregate them
over larger windows, and global pooling makes the prediction independent of where the evidence
lies in the crop. The network is initialised from ImageNet weights and then from the user's
checkpoint 81. Dropout was not added: the 2-way head on a 2048-d pooled feature has only 4k
parameters, weight decay already regularises it, and an extra dropout layer would change the
state-dict layout of the existing checkpoint. Batch normalisation is kept (in `train()` mode
during full fine-tuning, frozen in the frozen-backbone ablation).

## 5. Forward propagation

For a batch X of B residuals (B x 3 x 256 x 256), under fp16 autocast:

    H = ResNet50_trunk(X)           # B x 2048 x 8 x 8
    h = mean_{8x8}(H)               # B x 2048
    z = W h + b                     # B x 2,  W in R^{2x2048}
    p = softmax(z)[:, 1]            # P(AI-GENERATED)

## 6. Loss function

Cross-entropy on the two logits:

    L = -(1/B) * sum_i log softmax(z_i)[y_i]

The classes are balanced in every split (13,942 vs 13,963 in training), so no class weights
are used. Label smoothing (epsilon = 0.1) was tested as an ablation.

## 7. Backpropagation and optimisation (`src/train.py`)

* `GradScaler` multiplies L by a dynamic scale before `backward()` so that small fp16
  gradients do not underflow; gradients are unscaled before clipping and the step is skipped
  if an inf/NaN appears.
* Back-propagation computes dL/dtheta for all 23.5 M parameters through the head, global
  pooling, the residual blocks (gradients flow through both the convolutional branch and the
  identity shortcut, which keeps them well-conditioned in a 50-layer network) and BN layers.
* Global gradient-norm clipping at 1.0.
* **AdamW** update with decoupled weight decay 0.05 on convolution/linear weights (not on
  BN parameters or biases):

      m <- b1 m + (1-b1) g ;  v <- b2 v + (1-b2) g^2
      theta <- theta - lr * ( m_hat / (sqrt(v_hat) + eps) + wd * theta )

* Learning rate: linear warm-up over 200 steps to 1e-4, then cosine decay to 1e-6 over the
  remaining steps (`LambdaLR`, stepped every optimizer step).

## 8. Training procedure

Per epoch: a seeded permutation of the 27,905 training images; batches of 32 are built by a
multiprocessing pool (decode -> augment -> crop -> residual), each batch seeded by
(seed, epoch, batch) so augmentation is reproducible regardless of the worker that builds it.
After every epoch: full validation (loss, accuracy, precision, recall, F1, specificity,
ROC-AUC), history row (also LR, epoch time, mean GPU utilisation, GPU memory), `latest`
checkpoint; `best` when validation loss improves; early stopping after 3 epochs without
improvement. `latest` is also written every 250 optimizer steps with the position inside the
epoch, so a resume continues mid-epoch with the same data order.

Augmentation and its justification:

| Transform | Used | Reason |
|---|---|---|
| random 256 crop | yes | translation augmentation without resampling |
| horizontal flip | p = 0.5 | label-preserving, pixel values unchanged |
| JPEG re-compression, q in [65, 100], both classes | p = 0.5 | every real image in GenImage is JPEG and every fake PNG; without it the model learns "JPEG = real" (shown by the ablation) |
| Gaussian blur sigma in [0.1, 1] | p = 0.1 | mild robustness to soft images |
| resizing, colour jitter, noise | no | they rewrite every pixel and erase the quantisation residual the method depends on |

## 9. Evaluation procedure (`src/evaluate.py`, `src/metrics.py`)

* Test data: the official GenImage test split, 2,000 real + 2,000 AI images for each of the
  eight generators (32,000 images). Only SD v1.4 is seen in training, so the other seven are
  **cross-generator** tests (different diffusion models, a GAN, a VQ model, Midjourney).
* Deterministic centre crop; metrics at t = 0.5: accuracy, precision, recall/sensitivity,
  specificity, F1, FPR, FNR, balanced accuracy, ROC-AUC, PR-AUC (average precision), confusion
  matrix, per-class/macro/weighted precision-recall-F1, a threshold sweep, and a
  validation-tuned threshold (Youden's J on the validation set).
* Robustness: 150 real + 150 AI images per generator (2,400) re-evaluated after JPEG
  re-compression (q 95/90/75/50), resizing (x0.5/0.75/1.5, bicubic), Gaussian blur
  (sigma 0.5/1/2) and corner crops instead of the centre crop.
* **Padding bug found by Grad-CAM.** BigGAN test images are 128x128 and were zero-padded to
  256 by the original code, so 75 % of the crop was a black border whose residual is exactly
  zero, a pattern never seen in training. Grad-CAM heat maps of the false negatives
  concentrated on that border. Tiling the image instead (every pixel of the crop is a real
  pixel) raised BigGAN accuracy from 49 % to 97 % for the improved model and from 61 % to
  98 % for checkpoint 81 without any retraining. All reported results use tiling; the
  zero-padding numbers are kept in `results/eval_zero_pad/` and
  `results/metrics/padding_comparison.csv`. Because the switch was chosen after looking at
  test-set heat maps, it is reported as a post-hoc preprocessing fix, not as a tuned
  hyper-parameter: it removes an artefact rather than fitting the test set, and it changes
  nothing for images of 256 px or larger.

## 10. Explainability (`src/explain.py`)

Grad-CAM on the last bottleneck block (`layer4[-1]`): the gradient of the predicted logit with
respect to the 2048 feature maps is averaged spatially to give channel weights, the weighted
sum of the maps is passed through ReLU, up-sampled from 8x8 to 256x256 and overlaid on the
crop. Limitations: the resolution is 32 px per cell; the network sees the residual, not the
RGB image, so a highlighted region means "the residual there raised this logit", not "the
object there looks fake"; Grad-CAM is a first-order attribution and can miss evidence that is
spread evenly over the crop. It was useful as a debugging tool (the padding bug), not as proof
of what the model reasons about.

## 11. Limitations

See `reports/final_project_report.md`, section J.
