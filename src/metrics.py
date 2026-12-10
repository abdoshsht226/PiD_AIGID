"""Binary classification metrics. Positive class = 1 = AI-GENERATED, negative = 0 = REAL.

The original metrics.py only logged accuracy on a validation shard that (as the
audit found) contained real images only. Everything here is computed from
per-image probabilities so any threshold can be analysed afterwards.
"""
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_fscore_support,
                             roc_auc_score, roc_curve)


def binary_metrics(y_true, p_fake, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    p_fake = np.asarray(p_fake, dtype=np.float64)
    y_pred = (p_fake >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    n = len(y_true)
    div = lambda a, b: float(a) / b if b else float("nan")
    out = {
        "n": int(n), "n_real": int((y_true == 0).sum()), "n_fake": int((y_true == 1).sum()),
        "threshold": float(threshold),
        "accuracy": div(tp + tn, n),
        "precision": div(tp, tp + fp),
        "recall": div(tp, tp + fn),             # = sensitivity = TPR on AI-generated
        "sensitivity": div(tp, tp + fn),
        "specificity": div(tn, tn + fp),        # = TNR on real photos
        "fpr": div(fp, fp + tn), "fnr": div(fn, fn + tp),
        "balanced_accuracy": 0.5 * (div(tp, tp + fn) + div(tn, tn + fp)) if (tp + fn) and (tn + fp) else float("nan"),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }
    p, r = out["precision"], out["recall"]
    out["f1"] = 2 * p * r / (p + r) if p == p and r == r and (p + r) > 0 else float("nan")
    both = len(np.unique(y_true)) == 2
    out["roc_auc"] = float(roc_auc_score(y_true, p_fake)) if both else float("nan")
    out["pr_auc"] = float(average_precision_score(y_true, p_fake)) if both else float("nan")
    if both:
        pr, rc, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
        out["per_class"] = {name: {"precision": float(pr[k]), "recall": float(rc[k]), "f1": float(f1[k]), "support": int(sup[k])}
                            for k, name in enumerate(["REAL", "AI-GENERATED"])}
        out["macro_avg"] = {"precision": float(pr.mean()), "recall": float(rc.mean()), "f1": float(f1.mean())}
        w = sup / sup.sum()
        out["weighted_avg"] = {"precision": float((pr * w).sum()), "recall": float((rc * w).sum()), "f1": float((f1 * w).sum())}
    return out


def threshold_sweep(y_true, p_fake, thresholds=None):
    thresholds = np.linspace(0.05, 0.95, 19) if thresholds is None else thresholds
    rows = []
    for t in thresholds:
        m = binary_metrics(y_true, p_fake, t)
        rows.append({k: m[k] for k in ("threshold", "accuracy", "precision", "recall", "specificity", "f1", "balanced_accuracy")})
    return rows


def youden_threshold(y_true, p_fake):
    """Threshold maximising TPR - FPR. Must only be fitted on validation data."""
    fpr, tpr, thr = roc_curve(y_true, p_fake)
    k = int(np.argmax(tpr - fpr))
    return float(min(max(thr[k], 0.0), 1.0))
