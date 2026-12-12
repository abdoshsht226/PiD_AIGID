"""Prepare extra training/evaluation data beyond GenImage and write a combined data plan.

Sources
  * OpenFake (ComplexDataLab/OpenFake, CC BY-NC 4.0): real photos (LAION, Pexels; ImageNet and
    DOCCI in its test split) and images from ~70 modern generators (GPT Image, Imagen 4,
    DALL-E 3, Midjourney 6/7, Flux, SD 3.5, ...). Its test split uses generators that are not in
    its train split; its `reddit` config is an in-the-wild test set.
  * The user's own phone photos (a folder; JPEG, PNG or HEIC), all labelled REAL.

Images are never resized (resampling destroys the PiD residual). Each image is cropped to at
most CROP x CROP pixels at an offset that is a multiple of 8, so a JPEG's 8x8 block grid stays
aligned, and stored losslessly as PNG: the stored pixels are exactly the original pixels. This
keeps disk use and decoding time per image small. The model sees decoded pixels only, so storing
JPEG photos as PNG does not create a file-format cue; the JPEG traces are still in the pixels.

Output: <out>/extra/<name>.arrow (columns image{bytes,path}, label 0/1, source = generator or
real-photo source per image) and a plan
JSON with the roles train, val, test (GenImage, unchanged), test_openfake, test_reddit, test_phone.
Shards already converted are skipped, so the script can be re-run after a disconnect.

  python scripts/prepare_extra_data.py --base-plan configs/data_plan_full.json --out /content/hf \
      --plan-out configs/data_plan_mix.json --openfake-train 40 --phone-dir /content/drive/MyDrive/PiD_AIGID/my_phone_photos
"""
import argparse
import hashlib
import io
import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 200_000_000
REPO = "ComplexDataLab/OpenFake"
REVISION = "v2.0"          # the frozen benchmark version (core + reddit)
SCHEMA = pa.schema([("image", pa.struct([("bytes", pa.binary()), ("path", pa.string())])),
                    ("label", pa.int64()), ("source", pa.string())])
PHONE_EXT = (".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".tif", ".tiff", ".dng")


def crop_aligned(img, size, rng):
    """Random crop of at most size x size whose offset is a multiple of 8 (no resampling)."""
    w, h = img.size
    cw, ch = min(size, w), min(size, h)
    left = rng.randrange(0, (w - cw) // 8 + 1) * 8
    top = rng.randrange(0, (h - ch) // 8 + 1) * 8
    return img.crop((left, top, left + cw, top + ch))


def png_bytes(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def to_rgb8(img):
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img


def write_arrow(path, records):
    """records: list of (png_bytes, label, generator, name). Atomic write."""
    tbl = pa.table({"image": [{"bytes": b, "path": n} for b, _, _, n in records],
                    "label": [l for _, l, _, _ in records],
                    "source": [g for _, _, g, _ in records]}, schema=SCHEMA)
    tmp = path + ".tmp"
    with pa.OSFile(tmp, "wb") as sink, pa.ipc.new_stream(sink, SCHEMA) as w:
        w.write_table(tbl, max_chunksize=256)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- OpenFake
def _convert_rowgroup(args):
    """Worker: decode one parquet row group, crop, re-encode. Returns records and skip count."""
    parquet_path, rg, size, prefix, focus, focus_crops = args
    t = pq.ParquetFile(parquet_path).read_row_group(rg, columns=["image", "label", "model", "row_id"])
    out, bad = [], 0
    for cell, lab, model, rid in zip(t.column("image").to_pylist(), t.column("label").to_pylist(),
                                      t.column("model").to_pylist(), t.column("row_id").to_pylist()):
        try:
            data = cell["bytes"] if isinstance(cell, dict) else cell
            img = Image.open(io.BytesIO(data))
            img.load()
            img = to_rgb8(img)
            rng = random.Random(int(hashlib.sha1(str(rid).encode()).hexdigest()[:8], 16))
            # generators the model keeps missing get several different crops (oversampling)
            for k in range(focus_crops if model in focus else 1):
                out.append((png_bytes(crop_aligned(img, size, rng)), 0 if lab == "real" else 1,
                            f"{prefix}{model}", f"{rid}#{k}" if k else str(rid)))
        except Exception:
            bad += 1
    return out, bad


def list_files(prefix, revision=REVISION):
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=revision)
    return sorted(f for f in files if f.startswith(prefix) and f.endswith(".parquet"))


def spread(files, n):
    if n <= 0 or n >= len(files):
        return files
    step = len(files) / n
    return [files[int(i * step)] for i in range(n)]


def convert_openfake(files, out_dir, tmp_dir, size, workers, prefix, cache=None, revision=REVISION,
                     focus=(), focus_crops=1):
    """cache: optional folder (e.g. on Google Drive) that keeps converted shards across runtime resets."""
    from huggingface_hub import hf_hub_download
    done = []
    for k, f in enumerate(files):
        name = f.replace("/", "_").replace(".parquet", "")
        dst = os.path.join(out_dir, name + ".arrow")
        cached = os.path.join(cache, name + ".arrow") if cache else None
        if not os.path.exists(dst) and cached and os.path.exists(cached):
            shutil.copyfile(cached, dst + ".tmp"); os.replace(dst + ".tmp", dst)
        if os.path.exists(dst):
            done.append(dst); continue
        t0 = time.time()
        for attempt in range(5):
            try:
                local = hf_hub_download(REPO, f, repo_type="dataset", revision=revision, local_dir=tmp_dir)
                break
            except Exception as e:
                print(f"  download retry {attempt}: {e}", flush=True); time.sleep(20)
        else:
            print(f"FAILED {f}", flush=True); continue
        t1 = time.time()
        n_rg = pq.ParquetFile(local).num_row_groups
        records, bad = [], 0
        with ProcessPoolExecutor(workers) as ex:
            for recs, b in ex.map(_convert_rowgroup, [(local, i, size, prefix, set(focus), focus_crops) for i in range(n_rg)]):
                records += recs; bad += b
        write_arrow(dst, records)
        os.remove(local)
        if cache:
            try:
                shutil.copyfile(dst, cached + ".tmp"); os.replace(cached + ".tmp", cached)
            except OSError as e:
                print(f"  (not cached: {e})", flush=True)
        nr = sum(1 for r in records if r[1] == 0)
        print(f"[{k + 1}/{len(files)}] {f}: {len(records)} images (real {nr}, AI {len(records) - nr}, "
              f"unreadable {bad}) download {t1 - t0:.0f}s convert {time.time() - t1:.0f}s", flush=True)
        done.append(dst)
    return done


# ----------------------------------------------------------------------------- phone photos
def _open_phone(path):
    if path.lower().endswith((".heic", ".heif")):
        import pillow_heif
        pillow_heif.register_heif_opener()
    img = Image.open(path)
    img.load()
    return to_rgb8(img)


def dhash(img, n=8):
    """64-bit difference hash of the (orientation-corrected) image: robust to re-saving,
    recompression and resizing, so copies of the same photo get (almost) the same hash."""
    g = ImageOps.exif_transpose(img).convert("L").resize((n + 1, n), Image.BILINEAR)
    a = np.asarray(g, dtype=np.int16)
    return int("".join("1" if v else "0" for v in (a[:, 1:] > a[:, :-1]).flatten()), 2)


def find_duplicates(files, phone_dir, max_dist=6):
    """Keep one copy per photo: drops byte-identical files and near-identical ones
    (difference hash within ``max_dist`` bits, e.g. the same photo saved or sent twice).
    Returns (kept [(path, content_hash)], dropped [(name, name_of_kept_copy)], unreadable)."""
    kept, dropped, bad, seen_sha = [], [], 0, {}
    for p in files:
        name = os.path.relpath(p, phone_dir)
        data = open(p, "rb").read()
        sha = hashlib.sha256(data).hexdigest()
        if sha in seen_sha:
            dropped.append((name, seen_sha[sha])); continue
        try:
            img = _open_phone(p)
        except Exception as e:
            bad += 1; print(f"[phone] cannot read {name}: {e}"); continue
        h = dhash(img)
        twin = next((k for k in kept if bin(k[2] ^ h).count("1") <= max_dist), None)
        if twin:
            dropped.append((name, os.path.relpath(twin[0], phone_dir))); continue
        seen_sha[sha] = name
        kept.append((p, sha, h))
    return [(p, sha) for p, sha, _ in kept], dropped, bad


def convert_phone(phone_dir, out_dir, size, test_frac, crops_per_photo):
    """Train: several 8-aligned crops per photo. Test: one crop per photo.
    Duplicates are removed first, so no photo can end up in both train and test. The split is
    fixed by a hash of the photo's content, so it never changes between runs."""
    files = sorted(os.path.join(r, f) for r, _, fs in os.walk(phone_dir) for f in fs
                   if f.lower().endswith(PHONE_EXT))
    if not files:
        print(f"[phone] no photos found in {phone_dir}")
        return None, None
    kept, dropped, bad = find_duplicates(files, phone_dir)
    for name, twin in dropped:
        print(f"[phone] duplicate skipped: {name} (same photo as {twin})")
    train, test = [], []
    for p, sha in kept:
        name = os.path.relpath(p, phone_dir)
        h = int(sha[:8], 16)
        img = _open_phone(p)
        rng = random.Random(h)
        if (h % 1000) / 1000 < test_frac:
            test.append((png_bytes(crop_aligned(img, size, rng)), 0, "my_phone", name))
        else:
            for c in range(crops_per_photo):
                train.append((png_bytes(crop_aligned(img, size, rng)), 0, "my_phone", f"{name}#{c}"))
    os.makedirs(out_dir, exist_ok=True)
    tr = te = None
    if train:
        tr = os.path.join(out_dir, "phone_train.arrow"); write_arrow(tr, train)
    if test:
        te = os.path.join(out_dir, "phone_test.arrow"); write_arrow(te, test)
    print(f"[phone] {len(files)} files: {len(dropped)} duplicates removed, {bad} unreadable, "
          f"{len(kept) - len(test)} photos for training ({len(train)} crops), {len(test)} held out for testing")
    return tr, te


def entry(path, root, gen):
    return {"path": os.path.relpath(path, root).replace(os.sep, "/"), "generator": gen, "cls": "mixed"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-plan", default="configs/data_plan_full.json")
    ap.add_argument("--out", required=True, help="data root (same as data.root of the training config)")
    ap.add_argument("--plan-out", default="configs/data_plan_mix.json")
    ap.add_argument("--tmp", default="/content/tmp_openfake")
    ap.add_argument("--cache", default=None, help="keep converted shards here too (e.g. a Drive folder)")
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--openfake-train", type=int, default=40, help="train shards (~3,990 images, ~5.4 GB each)")
    ap.add_argument("--openfake-val", type=int, default=1)
    ap.add_argument("--openfake-test", type=int, default=2)
    ap.add_argument("--reddit-test", type=int, default=1)
    ap.add_argument("--openfake-test-train", type=int, default=0,
                    help="train also on this many OpenFake *test* shards that are not used for test_openfake "
                         "(their generators are then no longer unseen; the scored test images stay separate)")
    ap.add_argument("--focus-models", default="", help="comma list of OpenFake model names to oversample")
    ap.add_argument("--focus-crops", type=int, default=3, help="crops per image of a focus model")
    ap.add_argument("--supplement-test", type=int, default=-1,
                    help="files of OpenFake supplement_t2i (revision v2.1, generators newer than v2.0) "
                         "as an unseen-generator test set; -1 = none, 0 = all")
    ap.add_argument("--phone-dir", default=None)
    ap.add_argument("--phone-test-frac", type=float, default=0.3)
    ap.add_argument("--phone-crops", type=int, default=6, help="crops per training photo")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--only-phone", action="store_true", help="redo only the phone photos and the plan")
    a = ap.parse_args()

    ex_dir = os.path.join(a.out, "extra")
    os.makedirs(ex_dir, exist_ok=True)
    if a.cache:
        os.makedirs(a.cache, exist_ok=True)
    plan = json.load(open(a.base_plan))
    plan = {"train": plan["train"], "val": plan["val"], "test": plan["test"],
            "test_openfake": [], "test_reddit": [], "test_phone": [], "test_supplement": []}

    focus = [m.strip() for m in a.focus_models.split(",") if m.strip()]
    test_all = list_files("core/test-")
    test_eval = spread(test_all, a.openfake_test)           # same files as before -> comparable results
    test_rest = spread([f for f in test_all if f not in test_eval], a.openfake_test_train) if a.openfake_test_train else []
    jobs = [("train", spread(list_files("core/train-"), a.openfake_train), "", REVISION, ()),
            ("train", test_rest, "", REVISION, focus),
            ("val", spread(list_files("core/validation-"), a.openfake_val), "", REVISION, ()),
            ("test_openfake", test_eval, "", REVISION, ()),
            ("test_reddit", spread(list_files("reddit/test-"), a.reddit_test), "reddit:", REVISION, ())]
    if a.supplement_test >= 0:
        jobs.append(("test_supplement", spread(list_files("supplement/t2i/", "v2.1"), a.supplement_test), "new:", "v2.1", ()))
    for role, files, prefix, rev, foc in jobs:
        if not files:
            continue
        if a.only_phone:
            paths = [os.path.join(ex_dir, f.replace("/", "_").replace(".parquet", "") + ".arrow") for f in files]
            paths = [p for p in paths if os.path.exists(p)]
        else:
            print(f"== OpenFake {role}: {len(files)} shards", flush=True)
            paths = convert_openfake(files, ex_dir, a.tmp, a.crop, a.workers, prefix, a.cache, rev, foc,
                                     a.focus_crops if foc else 1)
        plan[role] += [entry(p, a.out, "openfake") for p in paths]

    if a.phone_dir:
        tr, te = convert_phone(a.phone_dir, ex_dir, a.crop, a.phone_test_frac, a.phone_crops)
        if tr:
            plan["train"].append(entry(tr, a.out, "my_phone"))
        if te:
            plan["test_phone"].append(entry(te, a.out, "my_phone"))

    json.dump(plan, open(a.plan_out, "w"), indent=1)
    print("plan:", {k: len(v) for k, v in plan.items()}, "->", a.plan_out)


if __name__ == "__main__":
    sys.exit(main())
