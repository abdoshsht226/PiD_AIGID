"""Data plan for the full-data (Colab) run.

Keeps exactly the validation and test files of configs/data_plan.json (so results stay
comparable) and uses up to N other files of the SD v1.4 train leaf for training.
Each SD v1.4 train file is ~500 MB / ~1,700 images; the whole leaf is 189 files (93 GB).

  python scripts/make_full_plan.py manifest.json configs/data_plan.json configs/data_plan_full.json --train-files 100
manifest.json: https://huggingface.co/datasets/nebula/GenImage-arrow/resolve/main/manifest.json
"""
import argparse
import json

ap = argparse.ArgumentParser()
ap.add_argument("manifest"); ap.add_argument("base_plan"); ap.add_argument("out")
ap.add_argument("--train-files", type=int, default=100, help="0 = every file of the leaf except validation")
ap.add_argument("--generator", default="stable_diffusion_v_1_4")
a = ap.parse_args()

man = json.load(open(a.manifest))["bundles"]["train"][a.generator]
base = json.load(open(a.base_plan))
val_paths = {f["path"] for f in base["val"]}
files = [s for s in man["shards"] if s["path"] not in val_paths]
if a.train_files:
    step = max(1, len(files) / a.train_files)
    files = [files[int(i * step)] for i in range(min(a.train_files, len(files)))]
train = [{"path": s["path"], "rows": s["rows"], "size": s["size_bytes"], "sha256": s["sha256"],
          "generator": a.generator, "cls": "mixed"} for s in files]
plan = {"train": train, "val": base["val"], "test": base["test"]}
json.dump(plan, open(a.out, "w"), indent=1)
print(f"train files {len(train)}, rows {sum(f['rows'] for f in train)}, {sum(f['size'] for f in train) / 1e9:.1f} GB")
