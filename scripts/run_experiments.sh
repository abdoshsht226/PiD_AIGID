#!/usr/bin/env bash
# Runs the main training run and the ablations one after another, then evaluates each.
# Usage (Git Bash):  PY=D:/pid_venv/Scripts/python.exe bash scripts/run_experiments.sh
set -u
cd "$(dirname "$0")/.."
PY=${PY:-python}
CFG=configs/training_config.yaml
W=${WORKERS:-6}

run() {  # name, extra --set args...
  local name=$1; shift
  if [ -f "experiments/$name/checkpoints/final_model.pth" ]; then echo "skip $name (done)"; else
    local resume=""
    [ -f "experiments/$name/checkpoints/latest_checkpoint.pth" ] && resume="--resume experiments/$name/checkpoints/latest_checkpoint.pth"
    $PY src/train.py --config $CFG --set run_name=$name --set data.num_workers=$W "$@" $resume || { echo "TRAINING FAILED: $name"; exit 1; }
  fi
  [ -f "results/eval/$name/metrics.json" ] || $PY src/evaluate.py --checkpoint experiments/$name/checkpoints/best_model.pth --name $name --workers $W ${ROBUST:-}
}

# 1. main run: continue from checkpoint_shard_81, JPEG+blur augmentation, early stopping (<= 12 epochs)
ROBUST=--robustness run improved_jpegaug
# 2. augmentation ablation: identical but no JPEG / blur augmentation
ROBUST=--robustness run abl_no_jpeg_aug --set train.epochs=5 --set augmentation.jpeg_p=0.0 --set augmentation.blur_p=0.0
# 3. initialisation ablation: ImageNet weights instead of checkpoint 81
run abl_imagenet_init --set train.epochs=5 --set model.init_checkpoint=null
# 4. frozen backbone (linear probe on checkpoint-81 features)
run abl_frozen_backbone --set train.epochs=3 --set model.trainable=head --set optim.lr=1e-3 --set optim.warmup_steps=50
# 5. learning-rate ablation
run abl_lr_3e-5 --set train.epochs=5 --set optim.lr=3e-5
# 6. alternative architecture: ResNet-18 from ImageNet weights
run abl_resnet18 --set train.epochs=5 --set model.arch=resnet18 --set model.init_checkpoint=null
# 7. regularisation: label smoothing 0.1
run abl_label_smoothing --set train.epochs=5 --set optim.label_smoothing=0.1
echo ALL_EXPERIMENTS_DONE
