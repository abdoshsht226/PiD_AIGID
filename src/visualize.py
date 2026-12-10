"""Reproducible figures from saved histories / predictions (no model needed except for galleries).

  python src/visualize.py --history experiments/improved_jpegaug/training_history.csv \
      --eval results/eval/improved --compare results/eval/original --out results/visualizations
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import auc, confusion_matrix, precision_recall_curve, roc_curve  # noqa: E402

SHORT = {"stable_diffusion_v_1_4": "SDv1.4", "stable_diffusion_v_1_5": "SDv1.5", "Midjourney": "Midjourney", "wukong": "Wukong",
         "VQDM": "VQDM", "ADM": "ADM", "glide": "GLIDE", "BigGAN": "BigGAN"}
ORDER = list(SHORT)
plt.rcParams.update({"figure.dpi": 100, "savefig.dpi": 300, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3})
C_REAL, C_AI, C_ORIG, C_IMP = "#2a78b5", "#d1495b", "#8c8c8c", "#1b9e77"


def save(fig, out, name):
    fig.tight_layout(); fig.savefig(os.path.join(out, name), bbox_inches="tight"); plt.close(fig)


def training_curves(hist_csv, out):
    h = pd.read_csv(hist_csv)
    tr = h[h.epoch > 0]
    fig, ax = plt.subplots(2, 3, figsize=(15, 8))
    a = ax[0, 0]; a.plot(tr.epoch, tr.train_loss, "o-", c=C_AI, label="train"); a.set(title="Training loss vs epoch", xlabel="Epoch", ylabel="Cross-entropy loss"); a.legend()
    a = ax[0, 1]; a.plot(h.epoch, h.val_loss, "o-", c=C_REAL, label="validation"); a.set(title="Validation loss vs epoch (epoch 0 = restored checkpoint)", xlabel="Epoch", ylabel="Cross-entropy loss"); a.legend()
    a = ax[0, 2]; a.plot(tr.epoch, tr.train_acc * 100, "o-", c=C_AI, label="train"); a.set(title="Training accuracy vs epoch", xlabel="Epoch", ylabel="Accuracy (%)"); a.legend()
    a = ax[1, 0]; a.plot(h.epoch, h.val_acc * 100, "o-", c=C_REAL, label="validation"); a.set(title="Validation accuracy vs epoch", xlabel="Epoch", ylabel="Accuracy (%)"); a.legend()
    a = ax[1, 1]; a.plot(tr.epoch, tr.lr, "o-", c="k"); a.set(title="Learning rate (end of epoch)", xlabel="Epoch", ylabel="LR", yscale="log")
    a = ax[1, 2]
    a.plot(tr.epoch, tr.train_loss, "o-", c=C_AI, label="train loss"); a.plot(h.epoch, h.val_loss, "s--", c=C_REAL, label="val loss")
    b = a.twinx(); b.plot(tr.epoch, tr.train_acc * 100, "o:", c=C_AI, alpha=.5, label="train acc"); b.plot(h.epoch, h.val_acc * 100, "s:", c=C_REAL, alpha=.5, label="val acc")
    b.set_ylabel("Accuracy (%)"); b.grid(False)
    a.set(title="Training vs validation", xlabel="Epoch", ylabel="Loss")
    l1, n1 = a.get_legend_handles_labels(); l2, n2 = b.get_legend_handles_labels(); a.legend(l1 + l2, n1 + n2, fontsize=8)
    save(fig, out, "training_curves.png")


def load_preds(d):
    return pd.read_csv(os.path.join(d, "predictions.csv")), json.load(open(os.path.join(d, "metrics.json")))


def eval_figures(eval_dir, out, tag=""):
    df, m = load_preds(eval_dir)
    y, p = df.label.values, df.p_fake.values
    yp = (p >= 0.5).astype(int)
    cm = confusion_matrix(y, yp, labels=[0, 1])
    for norm in (False, True):
        fig, a = plt.subplots(figsize=(5, 4.4))
        mat = cm / cm.sum(1, keepdims=True) if norm else cm
        im = a.imshow(mat, cmap="Blues", vmin=0, vmax=1 if norm else None); fig.colorbar(im, ax=a)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{mat[i, j]:.3f}" if norm else f"{mat[i, j]:d}", ha="center", va="center",
                       color="white" if mat[i, j] > mat.max() / 2 else "black", fontsize=13)
        a.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["REAL", "AI-GEN"], yticklabels=["REAL", "AI-GEN"], xlabel="Predicted", ylabel="True")
        a.set_title(("Normalised confusion matrix" if norm else "Confusion matrix") + f" (test, thr 0.5){tag}"); a.grid(False)
        save(fig, out, "normalized_confusion_matrix.png" if norm else "confusion_matrix.png")

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    for gen in ORDER:
        mk = df.generator.values == gen
        if not mk.any(): continue
        f, t, _ = roc_curve(y[mk], p[mk]); ax[0].plot(f, t, label=f"{SHORT[gen]} (AUC {auc(f, t):.3f})")
        pr, rc, _ = precision_recall_curve(y[mk], p[mk]); ax[1].plot(rc, pr, label=f"{SHORT[gen]} (AP {m['per_generator'][gen]['@0.5']['pr_auc']:.3f})")
    f, t, _ = roc_curve(y, p); ax[0].plot(f, t, "k", lw=2.5, label=f"All (AUC {auc(f, t):.3f})"); ax[0].plot([0, 1], [0, 1], ":", c="gray")
    pr, rc, _ = precision_recall_curve(y, p); ax[1].plot(rc, pr, "k", lw=2.5, label=f"All (AP {m['overall@0.5']['pr_auc']:.3f})")
    ax[0].set(title=f"ROC curve per test generator{tag}", xlabel="False positive rate", ylabel="True positive rate"); ax[0].legend(fontsize=8)
    ax[1].set(title=f"Precision-recall curve per test generator{tag}", xlabel="Recall (AI-generated)", ylabel="Precision"); ax[1].legend(fontsize=8)
    save(fig, out, "roc_pr_curves.png")
    for i, name in enumerate(["roc_curve.png", "precision_recall_curve.png"]):
        fig2, a2 = plt.subplots(figsize=(6, 5))
        for line in ax[i].get_lines():
            a2.plot(*line.get_data(), label=line.get_label(), lw=line.get_linewidth(), ls=line.get_linestyle(), c=line.get_color())
        a2.set(title=ax[i].get_title(), xlabel=ax[i].get_xlabel(), ylabel=ax[i].get_ylabel()); a2.legend(fontsize=8)
        save(fig2, out, name)

    fig, a = plt.subplots(figsize=(7, 4.5))
    bins = np.linspace(0, 1, 41)
    a.hist(p[y == 0], bins, alpha=.6, color=C_REAL, label="true REAL"); a.hist(p[y == 1], bins, alpha=.6, color=C_AI, label="true AI-GENERATED")
    a.axvline(0.5, c="k", ls="--", label="threshold 0.5"); a.set_yscale("log")
    a.set(title=f"Confidence distribution on the test set{tag}", xlabel="P(AI-GENERATED)", ylabel="Images (log scale)"); a.legend()
    save(fig, out, "confidence_distribution.png")

    sw = pd.DataFrame(m["threshold_sweep"])
    fig, a = plt.subplots(figsize=(7, 4.5))
    for k, c in (("accuracy", "k"), ("precision", C_AI), ("recall", "#e08e0b"), ("specificity", C_REAL), ("f1", C_IMP)):
        a.plot(sw.threshold, sw[k], "o-", ms=3, c=c, label=k)
    a.axvline(0.5, c="gray", ls="--"); a.axvline(m["info"]["val_threshold_youden"], c="purple", ls=":", label="val-tuned threshold")
    a.set(title=f"Threshold analysis (test){tag}", xlabel="Decision threshold on P(AI-GENERATED)", ylabel="Metric", ylim=(0, 1.02)); a.legend(fontsize=8)
    save(fig, out, "threshold_analysis.png")

    o = m["overall@0.5"]["per_class"]
    fig, a = plt.subplots(figsize=(6, 4))
    x = np.arange(3); w = .35
    a.bar(x - w / 2, [o["REAL"][k] for k in ("precision", "recall", "f1")], w, color=C_REAL, label="REAL")
    a.bar(x + w / 2, [o["AI-GENERATED"][k] for k in ("precision", "recall", "f1")], w, color=C_AI, label="AI-GENERATED")
    a.set(xticks=x, xticklabels=["precision", "recall", "F1"], ylim=(0, 1.05), title=f"Per-class performance (test){tag}", ylabel="Score"); a.legend()
    save(fig, out, "per_class_performance.png")


def generator_comparison(eval_dirs, labels, out):
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    x = np.arange(len(ORDER)); w = 0.8 / len(eval_dirs)
    colors = [C_ORIG, C_IMP, "#7570b3", "#e7298a", "#66a61e"]
    for i, (d, lab) in enumerate(zip(eval_dirs, labels)):
        m = json.load(open(os.path.join(d, "metrics.json")))["per_generator"]
        acc = [m[g]["@0.5"]["accuracy"] * 100 if g in m else np.nan for g in ORDER]
        au = [m[g]["@0.5"]["roc_auc"] * 100 if g in m else np.nan for g in ORDER]
        ax[0].bar(x + (i - (len(eval_dirs) - 1) / 2) * w, acc, w, label=lab, color=colors[i % 5])
        ax[1].bar(x + (i - (len(eval_dirs) - 1) / 2) * w, au, w, label=lab, color=colors[i % 5])
    for a, t in zip(ax, ("Accuracy per test generator (thr 0.5)", "ROC-AUC per test generator")):
        a.set(xticks=x, xticklabels=[SHORT[g] for g in ORDER], ylabel="%", title=t, ylim=(40, 101)); a.axhline(50, c="gray", ls=":"); a.legend(fontsize=8, loc="lower left")
    save(fig, out, "cross_generator_comparison.png")


def robustness_plot(eval_dirs, labels, out):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    groups = [("JPEG quality", ["clean", "jpeg_q95", "jpeg_q90", "jpeg_q75", "jpeg_q50"], ["none", "95", "90", "75", "50"]),
              ("Resize factor", ["resize_x0.5", "resize_x0.75", "clean", "resize_x1.5"], ["0.5", "0.75", "1.0", "1.5"]),
              ("Gaussian blur sigma / crop position", ["clean", "blur_s0.5", "blur_s1.0", "blur_s2.0", "crop_tl", "crop_br"],
               ["none", "0.5", "1.0", "2.0", "crop TL", "crop BR"])]
    for d, lab, c in zip(eval_dirs, labels, [C_ORIG, C_IMP, "#7570b3", "#e7298a"]):
        p = os.path.join(d, "robustness.csv")
        if not os.path.exists(p): continue
        r = pd.read_csv(p).set_index("condition")
        for a, (t, keys, ticks) in zip(ax, groups):
            a.plot(ticks, [r.loc[k, "accuracy"] * 100 for k in keys], "o-", c=c, label=f"{lab} acc")
            a.plot(ticks, [r.loc[k, "roc_auc"] * 100 for k in keys], "s--", c=c, alpha=.5, label=f"{lab} AUC")
            a.set(title=f"Robustness: {t}", xlabel=t, ylabel="%", ylim=(30, 102)); a.axhline(50, c="gray", ls=":")
    ax[0].legend(fontsize=8)
    save(fig, out, "robustness_results.png")


def ablation_plot(csv_path, out):
    d = pd.read_csv(csv_path)
    fig, ax = plt.subplots(figsize=(11, 4.8))
    x = np.arange(len(d)); w = 0.2
    for i, (k, c) in enumerate((("Accuracy", "k"), ("F1", C_IMP), ("ROC-AUC", C_REAL), ("Acc jpeg_q95", C_AI))):
        if k in d:
            ax.bar(x + (i - 1.5) * w, d[k] * 100, w, label=k + (" (JPEG q95 test)" if "jpeg" in k else " (clean test)"), color=c)
    ax.set(xticks=x, ylabel="%", ylim=(40, 101), title="Experiments on the official GenImage test split (8 generators, 32k images)")
    ax.set_xticklabels(d["Experiment"], rotation=20, ha="right"); ax.axhline(50, c="gray", ls=":"); ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    save(fig, out, "experiment_comparison.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--history"); ap.add_argument("--eval"); ap.add_argument("--out", default="results/visualizations")
    ap.add_argument("--compare", nargs="*", default=[], help="extra eval dirs (e.g. original model)")
    ap.add_argument("--labels", nargs="*", default=None)
    ap.add_argument("--ablation", default=None, help="results/metrics/experiment_comparison.csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.history: training_curves(a.history, a.out)
    if a.eval: eval_figures(a.eval, a.out)
    dirs = a.compare + ([a.eval] if a.eval else [])
    labels = a.labels or [os.path.basename(d.rstrip("/")) for d in dirs]
    if dirs:
        generator_comparison(dirs, labels, a.out); robustness_plot(dirs, labels, a.out)
    if a.ablation: ablation_plot(a.ablation, a.out)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
