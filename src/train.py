"""Resumable GPU training for the PiD residual detector.

Usage
  python src/train.py --config configs/training_config.yaml
  python src/train.py --config configs/training_config.yaml --resume results/checkpoints/latest_checkpoint.pth
  python src/train.py --config ... --set optim.lr=3e-4 --set run_name=lr3e-4

Every epoch writes latest_checkpoint.pth (model, optimizer, scheduler, AMP
scaler, epoch, global step, position inside the epoch, best metric, config,
history and RNG states). latest is also refreshed every ``save_every_steps``
optimizer steps so an interruption loses at most that many steps; resuming
replays the same per-epoch permutation and skips the batches already done.
"""
import argparse
import csv
import json
import logging
import math
import os
import subprocess
import sys
import threading
import time

import numpy as np
import torch
import torch.nn as nn
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import ArrowResidualDataset, AugConfig, EvalTransform, build_index  # noqa: E402
from loader import PoolLoader  # noqa: E402
from metrics import binary_metrics  # noqa: E402
from model import build_model, read_checkpoint, restore_rng, save_training_checkpoint, set_trainable  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ----------------------------------------------------------------------------- utils
def deep_set(cfg, dotted, value):
    keys = dotted.split(".")
    d = cfg
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    v = yaml.safe_load(value)
    if isinstance(v, str):          # YAML 1.1 reads "1e-3" (no dot) as a string
        try:
            v = float(v)
        except ValueError:
            pass
    d[keys[-1]] = v


class GPUMonitor(threading.Thread):
    """Samples nvidia-smi every few seconds; reports mean utilisation / max memory per window."""

    def __init__(self, every=5.0):
        super().__init__(daemon=True)
        self.every, self.samples, self._stop = every, [], threading.Event()

    def run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
                u, m = [float(x) for x in out.strip().splitlines()[0].split(",")]
                self.samples.append((u, m))
            except Exception:
                pass
            self._stop.wait(self.every)

    def window(self):
        s, self.samples = self.samples, []
        if not s:
            return float("nan"), float("nan")
        return float(np.mean([x[0] for x in s])), float(np.max([x[1] for x in s]))

    def stop(self):
        self._stop.set()


def make_logger(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    log = logging.getLogger("train")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%Y-%m-%d %H:%M:%S")
    for h in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def param_groups(model, wd):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 else decay).append(p)   # no weight decay on BN / biases
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


@torch.no_grad()
def evaluate(model, loader, device, amp=True):
    model.eval()
    crit = nn.CrossEntropyLoss(reduction="sum")
    loss_sum, ys, ps = 0.0, [], []
    for x, y, _ in loader():
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(x)
        loss_sum += crit(logits.float(), y).item()
        ps.append(torch.softmax(logits.float(), 1)[:, 1].cpu().numpy())
        ys.append(y.cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    m = binary_metrics(y, p, 0.5)
    m["loss"] = loss_sum / len(y)
    return m, y, p


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--resume", default=None, help="latest_checkpoint.pth to resume from")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. optim.lr=3e-4")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    for s in args.set:
        k, v = s.split("=", 1)
        deep_set(cfg, k, v)

    out_dir = os.path.join(ROOT, cfg["output_dir"], cfg["run_name"])
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    log = make_logger(os.path.join(out_dir, "training.log"))
    yaml.safe_dump(cfg, open(os.path.join(out_dir, "config_used.yaml"), "w"), sort_keys=False)

    if cfg.get("require_cuda", True) and not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available and require_cuda=true: refusing to train on CPU.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        p = torch.cuda.get_device_properties(0)
        log.info(f"GPU: {p.name} | VRAM {p.total_memory / 2**30:.1f} GiB | CUDA {torch.version.cuda} | torch {torch.__version__}")
        torch.backends.cudnn.benchmark = False  # benchmark=True hit "FIND was unable to find an engine" on this GPU/driver

    seed = cfg.get("seed", 42)
    torch.manual_seed(seed); np.random.seed(seed)
    import random as _r; _r.seed(seed)

    # ---------------- data
    d = cfg["data"]
    plan, root = os.path.join(ROOT, d["plan"]) if not os.path.isabs(d["plan"]) else d["plan"], d["root"]
    tr_idx = build_index(plan, root, "train", max_per_class=d.get("max_train_per_class"), seed=seed)
    va_idx = build_index(plan, root, "val", max_per_class=d.get("max_val_per_class"), seed=seed)
    log.info(f"train images: {len(tr_idx)} (real {sum(1 for x in tr_idx if x[2]==0)}, fake {sum(1 for x in tr_idx if x[2]==1)}) | "
             f"val images: {len(va_idx)} (real {sum(1 for x in va_idx if x[2]==0)}, fake {sum(1 for x in va_idx if x[2]==1)})")
    aug = AugConfig(**cfg.get("augmentation", {}))
    ds_tr = ArrowResidualDataset(tr_idx, train=True, aug=aug)
    # validation mirrors the training distribution: half of the held-out images are JPEG re-compressed
    # (fixed per image), so model selection rewards detectors that do not rely on the PNG/JPEG cue
    ds_va = ArrowResidualDataset(va_idx, train=False, eval_tf=EvalTransform(jpeg_mix=d.get("val_jpeg_mix", True)))
    t = cfg["train"]
    nw = d.get("num_workers", 8)
    tr_pool = PoolLoader(ds_tr, t["batch_size"], workers=nw)
    va_loader = PoolLoader(ds_va, t["eval_batch_size"], workers=max(1, nw // 2))

    # ---------------- model
    mc = cfg["model"]
    model = build_model(mc["arch"], pretrained=mc.get("imagenet_pretrained", True))
    init_info = "ImageNet weights" if mc.get("imagenet_pretrained", True) else "random init"
    if mc.get("init_checkpoint") and not args.resume:
        ck = read_checkpoint(mc["init_checkpoint"])
        model.load_state_dict(ck["model_state_dict"], strict=True)
        init_info = (f"{mc['init_checkpoint']} (legacy keys: {sorted(k for k in ck if not k.endswith('state_dict'))}; "
                     f"shard={ck.get('shard')}, epoch={ck.get('epoch')}, loss={ck.get('loss')})")
    set_trainable(model, mc.get("trainable", "full"))
    model.to(device)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log.info(f"model {mc['arch']} init from {init_info} | trainable params {n_tr:,} ({mc.get('trainable', 'full')})")

    # ---------------- optimisation
    o = cfg["optim"]
    groups = param_groups(model, o.get("weight_decay", 0.0))
    if o["name"] == "adamw":
        opt = torch.optim.AdamW(groups, lr=o["lr"], betas=(0.9, 0.999))
    else:
        opt = torch.optim.SGD(groups, lr=o["lr"], momentum=o.get("momentum", 0.9), nesterov=True)
    accum = t.get("grad_accum_steps", 1)
    steps_per_epoch = math.ceil(len(ds_tr) / t["batch_size"]) // accum
    total_steps = steps_per_epoch * t["epochs"]
    warm = o.get("warmup_steps", 0)

    def lr_lambda(s):
        if s < warm:
            return (s + 1) / warm
        prog = (s - warm) / max(1, total_steps - warm)
        return o.get("min_lr_ratio", 0.01) + (1 - o.get("min_lr_ratio", 0.01)) * 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    use_amp = t.get("amp", True) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.CrossEntropyLoss(label_smoothing=o.get("label_smoothing", 0.0))

    # ---------------- state / resume
    start_epoch, global_step, step_in_epoch, history = 0, 0, 0, []
    es = cfg["early_stopping"]
    sign = 1 if es["mode"] == "min" else -1
    best, bad_epochs = float("inf"), 0
    if args.resume:
        ck = read_checkpoint(args.resume)
        model.load_state_dict(ck["model_state_dict"])
        opt.load_state_dict(ck["optimizer_state_dict"])
        sched.load_state_dict(ck["scheduler_state_dict"])
        scaler.load_state_dict(ck["scaler_state_dict"])
        start_epoch, global_step = ck["epoch"], ck["global_step"]
        step_in_epoch = ck.get("step_in_epoch", 0)
        history = ck.get("history", [])
        best = ck["best_metric"] if ck.get("best_metric") is not None else best
        bad_epochs = ck.get("bad_epochs", 0)
        restore_rng(ck.get("rng_state"))
        log.info(f"RESUMED from {args.resume}: epoch {start_epoch}, step-in-epoch {step_in_epoch}, global step {global_step}, best {best}")

    def ckpt(path, epoch, sie):
        save_training_checkpoint(path, model, opt, sched, scaler, epoch=epoch, step=global_step, best_metric=best,
                                 config=cfg, history=history,
                                 extra={"step_in_epoch": sie, "bad_epochs": bad_epochs, "init": init_info})

    hist_csv = os.path.join(out_dir, "training_history.csv")
    hist_json = os.path.join(out_dir, "training_history.json")

    def write_history():
        json.dump(history, open(hist_json, "w"), indent=1)
        if history:
            with open(hist_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
                w.writeheader(); w.writerows(history)

    gpu = GPUMonitor(); gpu.start()

    # ---- sanity check of the restored weights before any update (epoch "0" row of the history)
    if not history:
        t0 = time.time()
        m0, _, _ = evaluate(model, va_loader, device, use_amp)
        u, mem = gpu.window()
        history.append({"epoch": 0, "train_loss": float("nan"), "train_acc": float("nan"), "val_loss": m0["loss"],
                        "val_acc": m0["accuracy"], "val_precision": m0["precision"], "val_recall": m0["recall"],
                        "val_f1": m0["f1"], "val_specificity": m0["specificity"], "val_roc_auc": m0["roc_auc"],
                        "lr": opt.param_groups[0]["lr"], "epoch_time_s": time.time() - t0, "train_time_s": 0.0,
                        "gpu_util_mean": u, "gpu_mem_used_mb_max": mem,
                        "torch_max_mem_alloc_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0})
        log.info(f"[before training] val loss {m0['loss']:.4f} acc {m0['accuracy']:.4f} AUC {m0['roc_auc']:.4f} "
                 f"recall(AI) {m0['recall']:.4f} specificity(real) {m0['specificity']:.4f}")
        write_history()
        # the starting weights are the reference: best_model.pth is only replaced by an epoch
        # that beats them, so continuing training can never hand back a worse "best" model
        best = m0["loss"] if es["monitor"] == "val_loss" else m0[es["monitor"].replace("val_", "")]
        ckpt(os.path.join(ckpt_dir, "best_model.pth"), 0, 0)
        log.info(f"reference {es['monitor']} of the starting weights = {best:.5f} (saved as best_model.pth, epoch 0)")

    # ---------------- epochs
    for epoch in range(start_epoch, t["epochs"]):
        g = torch.Generator(); g.manual_seed(seed * 1000 + epoch)
        perm = torch.randperm(len(ds_tr), generator=g).tolist()   # same order on resume
        n_batches_done = step_in_epoch * accum
        tr_loader = tr_pool(perm[n_batches_done * t["batch_size"]:], drop_last=True, seed=seed * 1000 + epoch)
        model.train()
        if mc.get("trainable") == "head":
            model.eval()                 # frozen backbone: keep BN statistics fixed
        t0 = time.time(); torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
        run_loss, run_correct, run_n = 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        for b, (x, y, _) in enumerate(tr_loader, start=1):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = model(x)
                loss = crit(logits.float(), y) / accum
            scaler.scale(loss).backward()
            run_loss += loss.item() * accum * len(y); run_n += len(y)
            run_correct += (logits.argmax(1) == y).sum().item()
            if b % accum == 0:
                if t.get("grad_clip"):
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1; step_in_epoch += 1
                if global_step % t.get("log_every_steps", 50) == 0:
                    ips = run_n / (time.time() - t0)
                    log.info(f"epoch {epoch + 1}/{t['epochs']} step {step_in_epoch}/{steps_per_epoch} | loss {run_loss / run_n:.4f} "
                             f"acc {run_correct / run_n:.4f} | lr {opt.param_groups[0]['lr']:.2e} | {ips:.0f} img/s")
                if t.get("save_every_steps") and global_step % t["save_every_steps"] == 0:
                    ckpt(os.path.join(ckpt_dir, "latest_checkpoint.pth"), epoch, step_in_epoch)
        train_time = time.time() - t0
        vm, _, _ = evaluate(model, va_loader, device, use_amp)
        u, mem = gpu.window()
        row = {"epoch": epoch + 1, "train_loss": run_loss / max(run_n, 1), "train_acc": run_correct / max(run_n, 1),
               "val_loss": vm["loss"], "val_acc": vm["accuracy"], "val_precision": vm["precision"], "val_recall": vm["recall"],
               "val_f1": vm["f1"], "val_specificity": vm["specificity"], "val_roc_auc": vm["roc_auc"],
               "lr": opt.param_groups[0]["lr"], "epoch_time_s": time.time() - t0, "train_time_s": train_time,
               "gpu_util_mean": u, "gpu_mem_used_mb_max": mem,
               "torch_max_mem_alloc_mb": torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else 0}
        history.append(row)
        log.info("EPOCH " + " | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))

        cur = vm[es["monitor"].replace("val_", "")] if es["monitor"] != "val_loss" else vm["loss"]
        improved = sign * cur < sign * best - es.get("min_delta", 0.0) if best != float("inf") else True
        if improved:
            best, bad_epochs = cur, 0
            ckpt(os.path.join(ckpt_dir, "best_model.pth"), epoch + 1, 0)
            log.info(f"new best {es['monitor']} = {cur:.5f} -> best_model.pth")
        else:
            bad_epochs += 1
        step_in_epoch = 0
        ckpt(os.path.join(ckpt_dir, "latest_checkpoint.pth"), epoch + 1, 0)
        write_history()
        if bad_epochs >= es["patience"]:
            log.info(f"early stopping: no improvement in {es['monitor']} for {bad_epochs} epochs")
            break

    ckpt(os.path.join(ckpt_dir, "final_model.pth"), len(history) - 1, 0)
    gpu.stop()
    # verify every saved checkpoint loads and gives the same validation numbers as logged
    for name in ("best_model.pth", "final_model.pth", "latest_checkpoint.pth"):
        if not os.path.exists(os.path.join(ckpt_dir, name)):
            log.info(f"verify {name}: not written in this run (no validation improvement after resuming)")
            continue
        ck = read_checkpoint(os.path.join(ckpt_dir, name))
        m = build_model(mc["arch"], pretrained=False); m.load_state_dict(ck["model_state_dict"])
        m.to(device)
        vm, _, _ = evaluate(m, va_loader, device, use_amp)
        log.info(f"verify {name}: epoch {ck['epoch']} val acc {vm['accuracy']:.4f} AUC {vm['roc_auc']:.4f} loss {vm['loss']:.4f}")
    tr_pool.close(); va_loader.close()
    log.info("TRAINING DONE")


if __name__ == "__main__":
    main()
