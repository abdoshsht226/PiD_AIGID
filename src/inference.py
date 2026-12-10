"""Command-line inference on image files or folders.

  python src/inference.py images/                       # every image in a folder
  python src/inference.py images/real_1.jpg --checkpoint results/checkpoints/best_model.pth
Same preprocessing as evaluation and the app: RGB -> centre 256x256 crop -> PiD residual.
"""
import argparse
import glob
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import CLASS_NAMES, load_model  # noqa: E402
from pid import apply_pid_algorithm  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff")


@torch.inference_mode()
def predict_file(model, path, device):
    res = apply_pid_algorithm(Image.open(path), train=False)
    x = torch.from_numpy(res).permute(2, 0, 1).unsqueeze(0).to(device)
    return torch.softmax(model(x).float(), 1)[0, 1].item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--checkpoint", default=os.path.join(ROOT, "results", "checkpoints", "best_model.pth"))
    ap.add_argument("--threshold", type=float, default=0.5)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(a.checkpoint, device)
    files = []
    for p in a.paths:
        files += sorted(f for f in glob.glob(os.path.join(p, "*")) if f.lower().endswith(EXT)) if os.path.isdir(p) else [p]
    for f in files:
        try:
            pf = predict_file(model, f, device)
            print(f"{CLASS_NAMES[int(pf >= a.threshold)]:<13} P(AI)={pf:.4f}  {f}")
        except Exception as e:
            print(f"ERROR {type(e).__name__}: {e}  {f}")


if __name__ == "__main__":
    main()
