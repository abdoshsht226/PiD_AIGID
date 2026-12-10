"""Pick which GenImage-arrow files to download under a bandwidth budget.

Test-leaf files are sorted real-first then fake, so each test .arrow file is
(almost always) single-class: we pick pure-real and pure-fake files so every
per-generator test subset has both classes. Train-leaf files are already
shuffled (both classes in every file, verified by reading them), so train/val
files are simply spread across the SD v1.4 train leaf; the "cls" field is
ignored for them by src/data.py.
Output: data_plan.json listing files per role (train / val / test).
"""
import json, sys

manifest = json.load(open(sys.argv[1]))["bundles"]
out = {"train": [], "val": [], "test": []}


def file_classes(info):
    real = info["counts"]["real"]; cum = 0; res = []
    for sh in info["shards"]:
        r = sh["rows"]; nreal = max(0, min(r, real - cum)); cum += r
        res.append({"path": sh["path"], "rows": r, "real": nreal, "fake": r - nreal,
                    "size": sh["size_bytes"], "sha256": sh["sha256"]})
    return res


# ---- official test split: ~1 real + ~1 fake file per generator (more files where files are small)
TEST_TARGET_PER_CLASS = 2000
for g, info in manifest["test"].items():
    fc = file_classes(info)
    for cls in ("real", "fake"):
        pure = [f for f in fc if f[cls] == f["rows"]]
        if cls == "fake":
            pure = pure[::-1]          # take from the far end
        if not pure:                   # e.g. BigGAN: the last file mixes classes; keep it, rows are filtered by label later
            pure = [f for f in fc if f[cls] > 0][::-1]
        got = 0
        for f in pure:
            if got >= TEST_TARGET_PER_CLASS: break
            out["test"].append({**f, "generator": g, "cls": cls}); got += f["rows"]

# ---- training/validation: Stable Diffusion v1.4 train leaf (GenImage / PiD protocol)
fc = file_classes(manifest["train"]["stable_diffusion_v_1_4"])
real_files = [f for f in fc if f["real"] == f["rows"]]
fake_files = [f for f in fc if f["fake"] == f["rows"]]
N_TRAIN, N_VAL = int(sys.argv[2]), 1
# spread picks across the leaf instead of taking neighbours
def spread(lst, k):
    step = max(1, len(lst) // k); return lst[::step][:k]
r_pick = spread(real_files, N_TRAIN + N_VAL); f_pick = spread(fake_files, N_TRAIN + N_VAL)
for f in r_pick[:N_TRAIN]: out["train"].append({**f, "generator": "stable_diffusion_v_1_4", "cls": "real"})
for f in f_pick[:N_TRAIN]: out["train"].append({**f, "generator": "stable_diffusion_v_1_4", "cls": "fake"})
for f in r_pick[N_TRAIN:]: out["val"].append({**f, "generator": "stable_diffusion_v_1_4", "cls": "real"})
for f in f_pick[N_TRAIN:]: out["val"].append({**f, "generator": "stable_diffusion_v_1_4", "cls": "fake"})

for k, v in out.items():
    print(k, len(v), "files", sum(f["rows"] for f in v), "rows", round(sum(f["size"] for f in v) / 1e9, 2), "GB")
json.dump(out, open(sys.argv[3], "w"), indent=1)
