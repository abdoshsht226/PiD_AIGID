"""Evaluate a checkpoint on the non-GenImage test sets of a mixed data plan.

Roles (written by scripts/prepare_extra_data.py):
  test_openfake  OpenFake core test: generators NOT in OpenFake's train split, real photos from
                 ImageNet and DOCCI (also not in its train split)
  test_reddit    OpenFake in-the-wild set: AI images and photos posted on Reddit
  test_phone     held-out phone photos of the user (all REAL)
  test_supplement  OpenFake supplement_t2i (v2.1): generators released after OpenFake v2.0, AI only

Outputs in <out>/<name>/: extra_metrics.json, extra_report.txt, extra_predictions_<role>.csv.

  python src/evaluate_extra.py --checkpoint best_model.pth --name mix --plan configs/data_plan_mix.json --root /content/hf
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import build_index  # noqa: E402
from evaluate import predict, subsample, write_preds  # noqa: E402
from metrics import binary_metrics  # noqa: E402
from model import load_model  # noqa: E402

ROLES = ["test_openfake", "test_reddit", "test_phone", "test_supplement"]


def summary(y, p):
    """Metrics that stay defined when a subset has only one class."""
    pred = (p >= 0.5).astype(int)
    out = {"n": int(len(y)), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
           "accuracy": float((pred == y).mean()) if len(y) else None}
    if (y == 0).any():
        out["real_acc"] = float((pred[y == 0] == 0).mean())
    if (y == 1).any():
        out["ai_acc"] = float((pred[y == 1] == 1).mean())
    if (y == 0).any() and (y == 1).any():
        m = binary_metrics(y, p, 0.5)
        out.update({k: m[k] for k in ("precision", "recall", "f1", "roc_auc", "pr_auc", "balanced_accuracy")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="results/eval")
    ap.add_argument("--max-per-source", type=int, default=3000, help="images per (source, class)")
    ap.add_argument("--min-per-source", type=int, default=20, help="report sources with at least this many images")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model(a.checkpoint, device)
    out = os.path.join(a.out, a.name)
    os.makedirs(out, exist_ok=True)
    plan = json.load(open(a.plan))
    res = {"checkpoint": a.checkpoint, "checkpoint_epoch": ck.get("epoch")}
    lines = [f"Checkpoint: {a.checkpoint} (epoch {ck.get('epoch')}); threshold 0.5 on P(AI)\n"]
    for role in ROLES:
        if not plan.get(role):
            continue
        idx = subsample(build_index(a.plan, a.root, role), a.max_per_source)
        if not idx:
            continue
        p = predict(model, idx, device, workers=a.workers)
        y = np.array([x[2] for x in idx]); g = np.array([x[3] for x in idx])
        write_preds(os.path.join(out, f"extra_predictions_{role}.csv"), idx, p)
        r = {"overall": summary(y, p), "per_source": {}}
        for src in sorted(set(g)):
            mk = g == src
            if mk.sum() >= (1 if role == "test_phone" else a.min_per_source):
                r["per_source"][src] = summary(y[mk], p[mk])
        res[role] = r
        o = r["overall"]
        lines.append(f"== {role}: {o['n']} images (real {o['n_real']}, AI {o['n_fake']})")
        lines.append("   " + " | ".join(f"{k} {v:.4f}" for k, v in o.items() if isinstance(v, float)))
        lines.append(f"   {'source':<28}{'n':>6}{'acc':>8}{'real acc':>10}{'AI acc':>8}")
        for src, s in sorted(r["per_source"].items(), key=lambda kv: -kv[1]["n"]):
            f = lambda k: f"{s[k]:.3f}" if k in s else "-"
            lines.append(f"   {src:<28}{s['n']:>6}{f('accuracy'):>8}{f('real_acc'):>10}{f('ai_acc'):>8}")
        lines.append("")
    json.dump(res, open(os.path.join(out, "extra_metrics.json"), "w"), indent=1)
    open(os.path.join(out, "extra_report.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
