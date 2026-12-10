"""Model construction, checkpoint loading and resumable training checkpoints.

Architecture (unchanged from the original project so checkpoint_shard_81 loads):
ResNet-50 (torchvision, ImageNet-pretrained initialisation) whose 1000-way ``fc``
is replaced by ``Linear(2048, 2)``. Input is the 3-channel PiD residual of a
256x256 crop; output logits for [REAL, AI-GENERATED]. Class 1 (AI-GENERATED)
is the positive class everywhere in this project.
"""
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

CLASS_NAMES = ["REAL", "AI-GENERATED"]   # index 0 = negative, index 1 = positive


def build_model(arch="resnet50", pretrained=True, num_classes=2):
    if arch == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
    elif arch == "resnet18":
        m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    elif arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    else:
        raise ValueError(arch)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def set_trainable(model, mode):
    """mode: 'full' (fine-tune everything) or 'head' (frozen backbone, train fc only)."""
    for n, p in model.named_parameters():
        p.requires_grad = (mode == "full") or n.startswith("fc.") or n.startswith("classifier.")


def read_checkpoint(path, map_location="cpu"):
    """Load any checkpoint of this project.

    Handles the legacy rolling checkpoints ({'shard','epoch','model_state_dict',
    'optimizer_state_dict','loss'}), the legacy best_model.pth, the committed
    ``checkpoint_shard_174.zip`` (a torch zip archive that only has a .zip
    extension) and the new checkpoints written by save_training_checkpoint.
    """
    return torch.load(path, map_location=map_location, weights_only=False)


def load_model(path, device="cpu", arch=None):
    ck = read_checkpoint(path)
    arch = arch or ck.get("config", {}).get("model", {}).get("arch", "resnet50")
    m = build_model(arch, pretrained=False)
    m.load_state_dict(ck["model_state_dict"], strict=True)
    m.to(device).eval()
    return m, ck


def capture_rng():
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(s):
    if not s:
        return
    random.setstate(s["python"]); np.random.set_state(s["numpy"]); torch.set_rng_state(s["torch"])
    if s.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save_training_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, epoch=0, step=0,
                             best_metric=None, config=None, history=None, extra=None):
    """Atomic save (tmp file + os.replace) of everything needed to resume."""
    state = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "scaler_state_dict": scaler.state_dict() if scaler else None,
        "epoch": epoch, "global_step": step, "best_metric": best_metric,
        "config": config or {}, "history": history or [], "rng_state": capture_rng(),
        "class_names": CLASS_NAMES, "positive_class": 1,
        "preprocessing": {"crop_size": 256, "crop": "center (eval) / random (train)", "input": "PiD residual, no normalisation"},
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch_version": torch.__version__,
    }
    if extra:
        state.update(extra)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)
