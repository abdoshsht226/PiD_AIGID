"""Build results/metrics/experiment_comparison.csv (+ per-generator table) from results/eval/*/metrics.json.

python scripts/summarize.py
Only experiments that were actually evaluated appear; nothing is filled in by hand.
"""
import csv
import glob
import json
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL = os.path.join(ROOT, "results", "eval")
OUT = os.path.join(ROOT, "results", "metrics")
SHORT = {"stable_diffusion_v_1_4": "SDv1.4", "stable_diffusion_v_1_5": "SDv1.5", "Midjourney": "MJ", "wukong": "Wukong",
         "VQDM": "VQDM", "ADM": "ADM", "glide": "GLIDE", "BigGAN": "BigGAN"}
ORDER = ["original_ckpt81", "improved_jpegaug", "improved_jpegaug_ext", "abl_no_jpeg_aug", "abl_imagenet_init",
         "abl_frozen_backbone", "abl_lr_3e-5", "abl_resnet18", "abl_label_smoothing"]


def describe(name):
    if name == "original_ckpt81":
        return "resnet50", "original checkpoint_shard_81 (Midjourney-trained, SGD lr1e-4), no further training", "-", "-"
    cfg_p = os.path.join(ROOT, "experiments", name.replace("_ext", ""), "config_used.yaml")
    hist_p = os.path.join(ROOT, "experiments", name.replace("_ext", ""), "training_history.csv")
    c = yaml.safe_load(open(cfg_p))
    m, a, o, t = c["model"], c["augmentation"], c["optim"], c["train"]
    init = "ckpt81" if m.get("init_checkpoint") else "ImageNet"
    conf = (f"init={init}; trainable={m.get('trainable', 'full')}; {o['name']} lr={o['lr']} wd={o['weight_decay']}; "
            f"jpeg_p={a['jpeg_p']} blur_p={a['blur_p']}; label_smoothing={o.get('label_smoothing', 0)}; max_epochs={t['epochs']}")
    rows = list(csv.DictReader(open(hist_p)))
    trained = [r for r in rows if int(r["epoch"]) > 0]
    best = min(trained, key=lambda r: float(r["val_loss"])) if trained else None
    return m["arch"], conf, len(trained), (best["epoch"] if best else "-")


def main():
    names = [n for n in ORDER if os.path.exists(os.path.join(EVAL, n, "metrics.json"))]
    names += sorted(set(os.path.basename(d) for d in glob.glob(os.path.join(EVAL, "*"))) - set(names))
    os.makedirs(OUT, exist_ok=True)
    rows, gen_rows = [], []
    for n in names:
        p = os.path.join(EVAL, n, "metrics.json")
        if not os.path.exists(p):
            continue
        m = json.load(open(p))
        o = m["overall@0.5"]
        arch, conf, epochs, best_ep = describe(n)
        row = {"Experiment": n, "Architecture": arch, "Configuration": conf, "Epochs trained": epochs, "Best epoch (val loss)": best_ep,
               "Accuracy": o["accuracy"], "Precision": o["precision"], "Recall": o["recall"], "F1": o["f1"], "ROC-AUC": o["roc_auc"],
               "PR-AUC": o["pr_auc"], "Specificity": o["specificity"],
               "Acc@val-tuned thr": m["overall@tuned"]["accuracy"], "val-tuned thr": m["info"]["val_threshold_youden"]}
        rp = os.path.join(EVAL, n, "robustness.csv")
        if os.path.exists(rp):
            r = {x["condition"]: x for x in csv.DictReader(open(rp))}
            for k in ("jpeg_q95", "jpeg_q75", "resize_x0.5", "blur_s1.0"):
                row[f"Acc {k}"] = float(r[k]["accuracy"])
        rows.append(row)
        g = {"Experiment": n}
        for gen, v in m["per_generator"].items():
            g[f"{SHORT[gen]} acc"] = v["@0.5"]["accuracy"]
            g[f"{SHORT[gen]} AUC"] = v["@0.5"]["roc_auc"]
        g["Mean acc"] = m["mean_over_generators@0.5"]["accuracy"]
        gen_rows.append(g)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(OUT, "experiment_comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    gk = []
    for r in gen_rows:
        gk += [k for k in r if k not in gk]
    with open(os.path.join(OUT, "cross_generator_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=gk); w.writeheader()
        for r in gen_rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})
    for r in rows:
        print(f"{r['Experiment']:<24} acc {r['Accuracy']:.4f} F1 {r['F1']:.4f} AUC {r['ROC-AUC']:.4f} "
              + " ".join(f"{k} {v:.3f}" for k, v in r.items() if k.startswith("Acc j") or k.startswith("Acc r") or k.startswith("Acc b")))


if __name__ == "__main__":
    main()
