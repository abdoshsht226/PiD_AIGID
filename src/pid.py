"""PiD (Pixelwise Decomposition) residual.

Implements the residual used in "PiD: Generalized AI-Generated Images Detection
with Pixelwise Decomposition Residuals": an RGB image is mapped to YUV, the YUV
values are quantised (floor), mapped back to RGB and rounded again. The
difference between the original pixels and the re-quantised pixels is the
residual the classifier sees. The numerics below are kept identical to the
original implementation so that the existing checkpoint (checkpoint_shard_81)
stays valid.

Changes against the original file (original version in git history, commit 7dfda48):
  * every input is converted with PIL ``convert("RGB")`` first, so palette (P),
    LA, CMYK and 16-bit images no longer crash or get mis-handled;
  * the crop is split from the residual so that augmentations can run between
    the two, and both pieces are reusable from the dataset, the evaluator and
    the app;
  * ``apply_pid_algorithm`` keeps its old signature for backwards
    compatibility, but ``train`` now defaults to False (deterministic) because
    the app and inference called it without the flag and got random crops.
"""
import os
import random

import numpy as np
from PIL import Image, ImageOps

CROP_SIZE = 256

# RGB -> YUV (BT.601 analog, no offset) and its inverse, exactly as in the original code.
_M = np.array([[0.299, 0.587, 0.114],
               [-0.168736, -0.331264, 0.5],
               [0.5, -0.418688, -0.081312]], dtype=np.float64)
_M_INV = np.array([[1.0, 0.0, 1.402],
                   [1.0, -0.344136, -0.714136],
                   [1.0, 1.772, 0.0]], dtype=np.float64)


def to_rgb(img: Image.Image) -> Image.Image:
    """Return an 8-bit RGB copy of any PIL image (handles P, L, LA, RGBA, CMYK, I;16)."""
    if img.mode == "RGB":
        return img
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        arr = np.asarray(img, dtype=np.float64)
        arr = (arr / max(arr.max(), 1.0) * 255.0).round().astype(np.uint8)
        img = Image.fromarray(arr)
    return img.convert("RGB")


PAD_MODE = os.environ.get("PID_PAD_MODE", "wrap")   # how images smaller than the crop are filled: "wrap" (tile) or "zero" (original)


def prepare_crop(img: Image.Image, size: int = CROP_SIZE, train: bool = False,
                 position: str = "center", pad_mode: str = None) -> Image.Image:
    """Crop (never resample) a ``size`` x ``size`` patch.

    Resampling mixes neighbouring pixels and destroys the quantisation residual,
    so the original author replaced resizing with cropping; that decision is kept.
    Images smaller than ``size`` are padded. The original code zero-padded; Grad-CAM on
    BigGAN (128x128) test images showed the model reacting to the black border, which is
    75% of the crop and never occurs in training (all training images are >= 256 px).
    The default is now "wrap" (periodic tiling): it repeats real pixels, so the PiD residual
    of every pixel is still the residual of an original pixel and no value is invented.

    train=True  -> random location (augmentation)
    train=False -> deterministic; ``position`` in {center, tl, tr, bl, br}
    """
    w, h = img.size
    if w < size or h < size:
        pad_w, pad_h = max(size - w, 0), max(size - h, 0)
        if (pad_mode or PAD_MODE) == "zero":
            img = ImageOps.expand(img, border=(pad_w // 2, pad_h // 2, pad_w - pad_w // 2, pad_h - pad_h // 2), fill=0)
        else:
            a = np.asarray(img)
            a = np.pad(a, ((pad_h // 2, pad_h - pad_h // 2), (pad_w // 2, pad_w - pad_w // 2), (0, 0)), mode="wrap")
            img = Image.fromarray(a)
        w, h = img.size
    if train:
        left, top = random.randint(0, w - size), random.randint(0, h - size)
    else:
        left, top = {
            "center": ((w - size) // 2, (h - size) // 2),
            "tl": (0, 0), "tr": (w - size, 0), "bl": (0, h - size), "br": (w - size, h - size),
        }[position]
    return img.crop((left, top, left + size, top + size))


def pid_residual(rgb: np.ndarray) -> np.ndarray:
    """PiD residual of an HxWx3 uint8/float RGB array -> HxWx3 float32."""
    x = rgb.astype(np.float32)
    pixels = x.reshape(-1, 3).astype(np.float64)
    yuv_q = np.floor(pixels @ _M.T)              # quantisation Q(.) in YUV
    rec = np.round(yuv_q @ _M_INV.T)             # back to RGB, quantised again
    return (x - rec.reshape(x.shape).astype(np.float32)).astype(np.float32)


def apply_pid_algorithm(img_pil: Image.Image, train: bool = False, position: str = "center") -> np.ndarray:
    """Crop + PiD residual (HxWx3 float32). Backwards compatible entry point."""
    img = prepare_crop(to_rgb(img_pil), size=CROP_SIZE, train=train, position=position)
    return pid_residual(np.asarray(img))
