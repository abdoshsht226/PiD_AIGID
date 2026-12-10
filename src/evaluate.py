"""Evaluate a checkpoint on the official GenImage test split (per generator), plus robustness.

  python src/evaluate.py --checkpoint results/checkpoints/best_model.pth --name improved
  python src/evaluate.py --checkpoint checkpoints/checkpoint_shard_81.pth --name original --robustness

Outputs (results/eval/<name>/):
  predictions.csv            one row per test image: generator, label, p_fake
  val_predictions.csv        same for the validation split (used ONLY to choose the tuned threshold)
  metrics.json               overall + per-generator metrics at threshold 0.5 and at the val-tuned threshold
  classification_report.txt
  robustness.csv             metrics under JPEG / resize / blur / crop-position perturbations
Positive class = 1 = AI-GENERATED. Default decision threshold = 0.5 on P(AI-GENERATED).
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import ArrowResidualDataset, EvalTransform, build_index  # noqa: E402
from loader import PoolLoader  # noqa: E402
from metrics import binary_metrics, threshold_sweep, youden_threshold  # noqa: E402
from model import load_model  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN_ORDER = ["stable_diffusion_v_1_4", "stable_diffusion_v_1_5", "Midjourney", "wukong", "VQDM", "ADM", "glide", "BigGAN"]
SHORT = {"stable_diffusion_v_1_4": "SDv1.4", "stable_diffusion_v_1_5": "SDv1.5", "Midjourney": "Midjourney", "wukong": "Wukong",
         "VQDM": "VQDM", "ADM": "ADM", "glide": "GLIDE", "BigGAN": "BigGAN"}


@torch.no_grad()
def predict(model, index, device, eval_tf=None, bs=64, workers=8):
    ds = ArrowResidualDataset(index, train=False, eval_tf=eval_tf)
    dl = PoolLoader(ds, bs, workers=workers)
    ps = []
    for x, _, _ in dl():
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            ps.append(torch.softmax(model(x).float(), 1)[:, 1].cpu().numpy())
    dl.close()
    return np.concatenate(ps)


def write_preds(path, index, p):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "row", "generator", "label", "p_fake"])
        for (fp, r, y, g), pp in zip(index, p):
            w.writerow([os.path.basename(fp), r, g, y, f"{pp:.6f}"])


def subsample(index, per_class, seed=0):
    rng = np.random.RandomState(seed)
    groups = {}
    for x in index:
        groups.setdefault((x[3], x[2]), []).append(x)
    out = []
    for k in sorted(groups):
        g = groups[k]
        sel = rng.permutation(len(g))[:per_class]
        out += [g[i] for i in sorted(sel)]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--plan", default=os.path.join(ROOT, "configs", "data_plan.json"))
    ap.add_argument("--root", default=os.environ.get("PID_DATA_ROOT", "D:/pid_data/hf"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "eval"))
    ap.add_argument("--max-per-class", type=int, default=2000, help="test images per generator per class")
    ap.add_argument("--robustness", action="store_true")
    ap.add_argument("--robust-per-class", type=int, default=150)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        print("[WARN] CUDA not available: evaluating on CPU (inference only).")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = os.path.join(args.out, args.name)
    os.makedirs(out, exist_ok=True)
    model, ck = load_model(args.checkpoint, device)
    info = {"checkpoint": args.checkpoint, "checkpoint_epoch": ck.get("epoch"), "legacy_shard": ck.get("shard"),
            "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "positive_class": "AI-GENERATED (1)", "negative_class": "REAL (0)"}

    # ---- validation predictions: the only data used to pick a tuned threshold
    va = build_index(args.plan, args.root, "val")
    t0 = time.time()
    pv = predict(model, va, device, eval_tf=EvalTransform(jpeg_mix=True), workers=args.workers)  # same validation set as training
    yv = np.array([x[2] for x in va])
    write_preds(os.path.join(out, "val_predictions.csv"), va, pv)
    thr_tuned = youden_threshold(yv, pv)
    info["val_threshold_youden"] = thr_tuned
    info["val_metrics@0.5"] = binary_metrics(yv, pv, 0.5)

    # ---- official test split, per generator
    te = subsample(build_index(args.plan, args.root, "test"), args.max_per_class)
    p = predict(model, te, device, workers=args.workers)
    y = np.array([x[2] for x in te]); g = np.array([x[3] for x in te])
    write_preds(os.path.join(out, "predictions.csv"), te, p)
    info["eval_seconds"] = time.time() - t0
    res = {"info": info, "overall@0.5": binary_metrics(y, p, 0.5), f"overall@tuned": binary_metrics(y, p, thr_tuned),
           "threshold_sweep": threshold_sweep(y, p), "per_generator": {}}
    for gen in GEN_ORDER:
        mk = g == gen
        if mk.any():
            res["per_generator"][gen] = {"@0.5": binary_metrics(y[mk], p[mk], 0.5), "@tuned": binary_metrics(y[mk], p[mk], thr_tuned)}
    # mean over generators = the usual GenImage headline number
    accs = [v["@0.5"]["accuracy"] for v in res["per_generator"].values()]
    aucs = [v["@0.5"]["roc_auc"] for v in res["per_generator"].values()]
    res["mean_over_generators@0.5"] = {"accuracy": float(np.mean(accs)), "roc_auc": float(np.mean(aucs))}
    json.dump(res, open(os.path.join(out, "metrics.json"), "w"), indent=1)

    with open(os.path.join(out, "classification_report.txt"), "w") as f:
        o = res["overall@0.5"]
        f.write(f"Checkpoint: {args.checkpoint}\nPositive class: AI-GENERATED (1); negative: REAL (0); threshold 0.5 on P(AI)\n")
        f.write(f"Test images: {o['n']} (real {o['n_real']}, AI {o['n_fake']}) from the official GenImage test split\n\n")
        f.write(f"{'class':<14}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}\n")
        for k, v in o["per_class"].items():
            f.write(f"{k:<14}{v['precision']:>10.4f}{v['recall']:>10.4f}{v['f1']:>10.4f}{v['support']:>10}\n")
        for k in ("macro_avg", "weighted_avg"):
            v = o[k]; f.write(f"{k:<14}{v['precision']:>10.4f}{v['recall']:>10.4f}{v['f1']:>10.4f}{o['n']:>10}\n")
        f.write(f"\naccuracy {o['accuracy']:.4f} | balanced acc {o['balanced_accuracy']:.4f} | ROC-AUC {o['roc_auc']:.4f} | PR-AUC {o['pr_auc']:.4f}\n")
        f.write(f"specificity {o['specificity']:.4f} | sensitivity {o['sensitivity']:.4f} | FPR {o['fpr']:.4f} | FNR {o['fnr']:.4f}\n")
        f.write(f"confusion [[TN FP],[FN TP]] = [[{o['tn']} {o['fp']}],[{o['fn']} {o['tp']}]]\n\nPer generator (threshold 0.5):\n")
        f.write(f"{'generator':<12}{'acc':>8}{'real acc':>10}{'AI acc':>8}{'AUC':>8}{'AP':>8}\n")
        for gen, v in res["per_generator"].items():
            m = v["@0.5"]
            f.write(f"{SHORT[gen]:<12}{m['accuracy']:>8.4f}{m['specificity']:>10.4f}{m['recall']:>8.4f}{m['roc_auc']:>8.4f}{m['pr_auc']:>8.4f}\n")
        f.write(f"\nmean over generators: acc {res['mean_over_generators@0.5']['accuracy']:.4f} AUC {res['mean_over_generators@0.5']['roc_auc']:.4f}\n")
        f.write(f"val-tuned threshold (Youden J on validation only) = {thr_tuned:.4f}; overall acc at it = {res['overall@tuned']['accuracy']:.4f}\n")
    print(open(os.path.join(out, "classification_report.txt")).read())

    if args.robustness:
        sub = subsample(te, args.robust_per_class, seed=1)
        ys = np.array([x[2] for x in sub]); gs = np.array([x[3] for x in sub])
        conds = [("clean", EvalTransform())]
        conds += [(f"jpeg_q{q}", EvalTransform(jpeg_quality=q)) for q in (95, 90, 75, 50)]
        conds += [(f"resize_x{s}", EvalTransform(resize_scale=s)) for s in (0.5, 0.75, 1.5)]
        conds += [(f"blur_s{s}", EvalTransform(blur_sigma=s)) for s in (0.5, 1.0, 2.0)]
        conds += [(f"crop_{pos}", EvalTransform(crop_position=pos)) for pos in ("tl", "br")]
        rows = []
        for name, tf in conds:
            pp = predict(model, sub, device, eval_tf=tf, workers=args.workers)
            m = binary_metrics(ys, pp, 0.5)
            row = {"condition": name, "accuracy": m["accuracy"], "real_acc": m["specificity"], "ai_acc": m["recall"],
                   "f1": m["f1"], "roc_auc": m["roc_auc"], "n": m["n"]}
            for gen in GEN_ORDER:
                mk = gs == gen
                if mk.any():
                    row[f"acc_{SHORT[gen]}"] = binary_metrics(ys[mk], pp[mk], 0.5)["accuracy"]
            rows.append(row)
            print(f"[robustness] {name}: acc {m['accuracy']:.4f} AUC {m['roc_auc']:.4f} real {m['specificity']:.4f} AI {m['recall']:.4f}", flush=True)
        with open(os.path.join(out, "robustness.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
