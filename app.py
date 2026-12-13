"""Flask web app: upload an image -> REAL / AI-GENERATED with confidence.

  python app.py                       # http://localhost:5000
  PID_MODEL_PATH=... python app.py    # choose another checkpoint

Fixes against the original app (original version in git history, commit 7dfda48):
  * loads the trained best model (results/checkpoints/best_model.pth), not the
    rolling training checkpoint, and never builds an optimizer;
  * preprocessing is exactly the evaluation pipeline: RGB conversion, a
    deterministic 256x256 centre crop (no resize), PiD residual. The original app
    called the residual function in training mode and got a *random* crop, so the
    same image could get different answers on every upload;
  * the model runs in eval mode under torch.inference_mode;
  * corrupted / non-image / oversized uploads return clear JSON errors.
"""
import base64
import io
import os
import sys

import numpy as np
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
from model import CLASS_NAMES, load_model  # noqa: E402
from pid import CROP_SIZE, pid_residual, prepare_crop, to_rgb  # noqa: E402

app = Flask(__name__, template_folder="templates", static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 100_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF", "GIF", "MPO"}
THRESHOLD = float(os.environ.get("PID_THRESHOLD", 0.5))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CANDIDATES = [os.environ.get("PID_MODEL_PATH"),
              os.path.join(ROOT, "results", "checkpoints", "best_model.pth"),
              os.path.join(ROOT, "checkpoints", "checkpoint_shard_81.pth")]
MODEL_PATH = next(p for p in CANDIDATES if p and os.path.exists(p))
print(f"[INIT] loading {MODEL_PATH} on {DEVICE}")
MODEL, _CK = load_model(MODEL_PATH, DEVICE)
print("[INIT] model ready (eval mode)")


def to_b64(img):
    buf = io.BytesIO(); img.save(buf, format="PNG"); return base64.b64encode(buf.getvalue()).decode()


def residual_b64(res):
    return to_b64(Image.fromarray((np.clip(res * 0.25 + 0.5, 0, 1) * 255).astype(np.uint8)))


@torch.inference_mode()
def predict(pil):
    rgb = to_rgb(pil)
    crop = prepare_crop(rgb, CROP_SIZE, train=False, position="center")
    res = pid_residual(np.asarray(crop))
    x = torch.from_numpy(res).permute(2, 0, 1).unsqueeze(0).to(DEVICE)
    p = torch.softmax(MODEL(x).float(), 1)[0].cpu().numpy()
    return p, crop, res


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "File too large (max 20 MB)."}), 413


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"model": os.path.relpath(MODEL_PATH, ROOT), "device": str(DEVICE), "threshold": THRESHOLD})


@app.route("/analyze", methods=["POST"])
def analyze():
    f = request.files.get("image")
    if f is None or f.filename == "":
        return jsonify({"error": "No image uploaded."}), 400
    data = f.read()
    try:
        Image.open(io.BytesIO(data)).verify()            # detects truncated / corrupted files
        pil = Image.open(io.BytesIO(data))
        if pil.format not in ALLOWED_FORMATS:
            return jsonify({"error": f"Unsupported image format: {pil.format}."}), 400
        pil.load()
    except (UnidentifiedImageError, OSError, SyntaxError, Image.DecompressionBombError) as e:
        return jsonify({"error": f"Not a readable image file ({type(e).__name__})."}), 400
    try:
        w, h = pil.size
        p, crop, res = predict(pil)
        is_ai = bool(p[1] >= THRESHOLD)
        conf = float(p[1] if is_ai else p[0]) * 100
        a = np.abs(res)
        return jsonify({
            "label": "AI-Generated" if is_ai else "Real Photo", "class_name": CLASS_NAMES[int(is_ai)], "is_ai": is_ai,
            "confidence": round(conf, 2), "prob_real": round(float(p[0]) * 100, 2), "prob_fake": round(float(p[1]) * 100, 2),
            "threshold": THRESHOLD,
            "stats": {"mean": round(float(a.mean()), 6), "std": round(float(a.std()), 6), "max": round(float(a.max()), 4), "min": round(float(a.min()), 4)},
            "original_b64": to_b64(crop), "residual_b64": residual_b64(res),
            "image_info": {"width": w, "height": h, "format": pil.format, "analysed_region": f"centre {CROP_SIZE}x{CROP_SIZE} crop",
                           "device": str(DEVICE), "model": os.path.basename(MODEL_PATH)},
        })
    except Exception as e:  # pragma: no cover
        return jsonify({"error": f"Prediction failed: {e}"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
