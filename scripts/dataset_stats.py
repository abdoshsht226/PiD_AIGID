"""Statistics + duplicate/leakage check over the downloaded subset.

python scripts/dataset_stats.py configs/data_plan.json D:/pid_data/hf results/metrics/dataset_stats.json
For every row: label, generator, image format and size (decoded header only), sha1 of the bytes.
Reports per-split/generator/class counts, format and resolution distributions, and duplicate
hashes within and across train / val / test.
"""
import collections, hashlib, io, json, os, sys
import pyarrow as pa
from PIL import Image

plan = json.load(open(sys.argv[1])); root = sys.argv[2]; out = sys.argv[3]
stats = {"counts": collections.Counter(), "formats": collections.Counter(), "sizes": collections.Counter()}
hashes = collections.defaultdict(set)
seen = set()
for role in ("train", "val", "test"):
    for f in plan[role]:
        p = os.path.join(root, f["path"])
        if p in seen or not os.path.exists(p) or os.path.getsize(p) != f["size"]:
            continue
        seen.add(p)
        t = pa.ipc.open_stream(pa.memory_map(p)).read_all()
        labels = t.column("label").to_numpy(); imgs = t.column("image")
        for r in range(t.num_rows):
            y = int(labels[r])
            if role == "test" and y != (0 if f["cls"] == "real" else 1):
                continue
            b = imgs[r].as_py(); b = b["bytes"] if isinstance(b, dict) else b
            im = Image.open(io.BytesIO(b))
            cls = "real" if y == 0 else "fake"
            key = f"{role}|{f['generator']}|{cls}"
            stats["counts"][key] += 1
            stats["formats"][f"{role}|{cls}|{im.format}"] += 1
            w, h = im.size
            bucket = "<256" if min(w, h) < 256 else ("256" if max(w, h) == 256 else ("<=512" if max(w, h) <= 512 else ">512"))
            stats["sizes"][f"{role}|{f['generator']}|{cls}|{bucket}"] += 1
            hashes[hashlib.sha1(b).hexdigest()].add(role)
        print("done", f["path"], flush=True)
dup_within = sum(1 for h, r in hashes.items() if len(r) == 1) 
cross = collections.Counter("+".join(sorted(r)) for h, r in hashes.items() if len(r) > 1)
res = {k: dict(sorted(v.items())) for k, v in stats.items()}
res["unique_images"] = len(hashes)
res["total_rows"] = sum(stats["counts"].values())
res["duplicate_rows_total"] = res["total_rows"] - len(hashes)
res["hashes_shared_across_splits"] = dict(cross)
os.makedirs(os.path.dirname(out), exist_ok=True)
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: res[k] for k in ("total_rows", "unique_images", "duplicate_rows_total", "hashes_shared_across_splits")}, indent=1))
