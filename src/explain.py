"""Prediction galleries and Grad-CAM for the ResNet-50 PiD detector.

  python src/explain.py --checkpoint results/checkpoints/best_model.pth --eval results/eval/improved

Grad-CAM (Selvaraju et al., 2017) on the last bottleneck block (layer4) of the
ResNet-50. Note what it can and cannot show: the network sees the PiD residual,
not the RGB image, so the heat map says which regions of the *residual* drove the
logit for the predicted class, at 8x8 resolution (256/32) upsampled. It is a
coarse attribution, not proof of what the model "reasons" about.
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import ArrowResidualDataset  # noqa: E402
from model import load_model  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SHORT = {"stable_diffusion_v_1_4": "SDv1.4", "stable_diffusion_v_1_5": "SDv1.5", "Midjourney": "MJ", "wukong": "Wukong",
         "VQDM": "VQDM", "ADM": "ADM", "glide": "GLIDE", "BigGAN": "BigGAN"}


class GradCAM:
    def __init__(self, model, layer):
        self.model, self.acts, self.grads = model, None, None
        def fwd(m, i, o):
            self.acts = o
            o.register_hook(lambda g: setattr(self, "grads", g))
        layer.register_forward_hook(fwd)

    def __call__(self, x, cls=None):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        cls = logits.argmax(1) if cls is None else cls
        logits.gather(1, cls.view(-1, 1)).sum().backward()
        w = self.grads.mean((2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam / (cam.flatten(1).max(1)[0].view(-1, 1, 1) + 1e-8)
        return cam.detach().cpu().numpy(), torch.softmax(logits, 1)[:, 1].detach().cpu().numpy()


def residual_vis(res):
    r = res.transpose(1, 2, 0)
    return np.clip(r * 0.25 + 0.5, 0, 1)   # residual values are in roughly [-2, 2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True); ap.add_argument("--eval", required=True)
    ap.add_argument("--root", default=os.environ.get("PID_DATA_ROOT", "D:/pid_data/hf"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results"))
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(a.checkpoint, device)
    cam = GradCAM(model, model.layer4[-1])
    df = pd.read_csv(os.path.join(a.eval, "predictions.csv"))
    df["path"] = [os.path.join(a.root, "data", "test", g, f) for g, f in zip(df.generator, df.file)]
    df["pred"] = (df.p_fake >= 0.5).astype(int)
    rng = np.random.RandomState(0)
    sets = {
        "correct_predictions/real": df[(df.label == 0) & (df.pred == 0)],
        "correct_predictions/ai_generated": df[(df.label == 1) & (df.pred == 1)],
        "false_positives": df[(df.label == 0) & (df.pred == 1)].sort_values("p_fake", ascending=False),
        "false_negatives": df[(df.label == 1) & (df.pred == 0)].sort_values("p_fake"),
    }
    os.makedirs(os.path.join(a.out, "visualizations", "gradcam"), exist_ok=True)
    for name, sub in sets.items():
        if name.startswith("correct"):
            # spread over generators
            sub = sub.sample(frac=1, random_state=0).drop_duplicates("generator")
        sub = sub.head(a.n)
        if len(sub) == 0:
            print("no examples for", name); continue
        idx = [(p, int(r), int(y), g) for p, r, y, g in zip(sub.path, sub.row, sub.label, sub.generator)]
        ds = ArrowResidualDataset(idx, train=False, return_rgb=True)
        items = [ds[i] for i in range(len(ds))]
        x = torch.stack([torch.from_numpy(it[0]).float() for it in items]).to(device)
        x.requires_grad_(True)
        cams, pf = cam(x)
        n = len(items)
        fig, ax = plt.subplots(3, n, figsize=(2.3 * n, 7.2), squeeze=False)
        for k, it in enumerate(items):
            rgb = it[3]
            ax[0, k].imshow(rgb); ax[0, k].set_title(f"{SHORT[idx[k][3]]} | true {'AI' if idx[k][2] else 'REAL'}\nP(AI)={pf[k]:.3f}", fontsize=8)
            ax[1, k].imshow(residual_vis(it[0].astype(np.float32))); ax[1, k].set_title("PiD residual", fontsize=8)
            ax[2, k].imshow(rgb); ax[2, k].imshow(cams[k], cmap="jet", alpha=0.45); ax[2, k].set_title("Grad-CAM (layer4)", fontsize=8)
            for r in range(3): ax[r, k].axis("off")
        fig.suptitle(name.replace("_", " ").replace("/", ": "), fontsize=11)
        fig.tight_layout()
        d = os.path.join(a.out, "predictions", name); os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, "gallery.png"), dpi=100)
        fig.savefig(os.path.join(a.out, "visualizations", "gradcam", name.replace("/", "_") + ".png"), dpi=150)
        plt.close(fig)
        sub.drop(columns=["path"]).to_csv(os.path.join(d, "examples.csv"), index=False)
        print("wrote", name, len(sub))


if __name__ == "__main__":
    main()
