"""Local, shuffle-able datasets built from GenImage-arrow files.

Why this replaces stream_data.py for the improved pipeline
-----------------------------------------------------------
The original loader streamed ``nebula/GenImage-arrow`` (train split only) in
file order, ~7 consecutive .arrow files per "shard". Files are grouped by
generator, so every shard came from a single generator:
  * shard 0 (validation) = ADM train files only;
  * shards 1-19 ("test")  = ADM, BigGAN, Midjourney *train* files (the official
    test split was never used);
  * shards 20-81 (what checkpoint_shard_81 was trained on) = Midjourney only.
Here every split is built from whole downloaded .arrow files, the label comes
from the ``label`` column (not from the path), the generator is kept per row,
validation is a held-out set of files from the training generator, and testing
uses the official test split of all eight generators.
"""
import io
import json
import os
import random
from dataclasses import dataclass

import numpy as np
import pyarrow as pa
from PIL import Image, ImageFile, ImageFilter

from pid import CROP_SIZE, pid_residual, prepare_crop, to_rgb

ImageFile.LOAD_TRUNCATED_IMAGES = False
Image.MAX_IMAGE_PIXELS = 100_000_000  # reject decompression bombs (~10k x 10k)


def _open_table(path):
    """Zero-copy, memory-mapped read of a HF save_to_disk .arrow (IPC stream) file."""
    return pa.ipc.open_stream(pa.memory_map(path, "r")).read_all()


def build_index(plan_path, data_root, role, max_per_class=None, seed=0, generators=None):
    """List of (file, row, label, generator) for one role of data_plan.json.

    Rows are taken by their ``label`` column. ``max_per_class`` subsamples per
    (generator, label) so subsets stay balanced.
    """
    plan = json.load(open(plan_path))
    rows = []
    for f in plan[role]:
        if generators and f["generator"] not in generators:
            continue
        path = os.path.join(data_root, f["path"])
        if not os.path.exists(path) or ("size" in f and os.path.getsize(path) != f["size"]):
            print(f"[data] skipping missing/incomplete file {f['path']}")
            continue
        tbl = _open_table(path)
        labels = tbl.column("label").to_numpy()
        if "source" in tbl.column_names:
            # files made by scripts/prepare_extra_data.py: mixed classes, generator / photo source per row
            gens = tbl.column("source").to_pylist()
            for r, y in enumerate(labels):
                rows.append((path, int(r), int(y), gens[r]))
        elif "/train/" in f["path"] or f.get("cls") == "mixed":
            # train-leaf files are already shuffled (both classes in every file): keep every row
            for r, y in enumerate(labels):
                rows.append((path, int(r), int(y), f["generator"]))
        else:
            # test-leaf files are sorted real-then-fake: keep the class this file was picked for
            want = 0 if f["cls"] == "real" else 1
            for r in np.nonzero(labels == want)[0]:
                rows.append((path, int(r), want, f["generator"]))
    rng = random.Random(seed)
    if max_per_class:
        groups = {}
        for x in rows:
            groups.setdefault((x[3], x[2]), []).append(x)
        rows = []
        for k in sorted(groups):
            g = groups[k]
            rng.shuffle(g)
            rows += g[:max_per_class]
    rows.sort(key=lambda x: (x[0], x[1]))
    return rows


@dataclass
class AugConfig:
    hflip_p: float = 0.5
    jpeg_p: float = 0.0          # probability of JPEG re-compression (applied to both classes)
    jpeg_quality: tuple = (65, 100)
    blur_p: float = 0.0
    blur_sigma: tuple = (0.1, 1.0)
    random_crop: bool = True
    resize_p: float = 0.0        # probability of rescaling (bicubic) before compression, like a re-upload
    resize_scale: tuple = (0.5, 1.5)
    jpeg2_p: float = 0.0         # probability of a second JPEG pass (e.g. re-shared on social media)


@dataclass
class EvalTransform:
    """Deterministic perturbation used by the robustness study."""
    jpeg_quality: int = None
    resize_scale: float = None
    blur_sigma: float = None
    crop_position: str = "center"
    jpeg_mix: bool = False       # validation: JPEG-compress every 2nd image (quality 65-100), fixed per image


def jpeg(img, q):
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(q))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class ArrowResidualDataset:
    """Returns (residual CHW int8 numpy array, label, index[, rgb crop]).

    Deliberately torch-free: on Windows every torch DataLoader worker imports torch
    and its CUDA DLLs (~2 GB of committed memory each), which exhausted the page
    file on the 16 GB training laptop. src/loader.py feeds this class from a plain
    multiprocessing pool instead. The PiD residual of 8-bit pixels is integer-valued
    in [-3, 3], so int8 is exact and 4x smaller to ship between processes.
    """

    def __init__(self, index, train=False, aug: AugConfig = None, eval_tf: EvalTransform = None,
                 return_rgb=False):
        self.index = index
        self.train = train
        self.aug = aug or AugConfig()
        self.eval_tf = eval_tf or EvalTransform()
        self.return_rgb = return_rgb
        self._tables = {}   # opened lazily inside each worker (memory-mapped, cheap)

    def __len__(self):
        return len(self.index)

    def load_image(self, i):
        path, row, label, gen = self.index[i]
        if path not in self._tables:
            self._tables[path] = _open_table(path)
        cell = self._tables[path].column("image")[row].as_py()
        data = cell["bytes"] if isinstance(cell, dict) else cell
        img = Image.open(io.BytesIO(data))
        img.load()
        return to_rgb(img), label

    def _augment(self, img):
        a = self.aug
        if a.resize_p and random.random() < a.resize_p:
            # order follows a real pipeline: resize, (blur), compress, maybe compress again
            s = random.uniform(*a.resize_scale)
            w, h = img.size
            img = img.resize((max(64, round(w * s)), max(64, round(h * s))), Image.BICUBIC)
            if a.blur_p and random.random() < a.blur_p:
                img = img.filter(ImageFilter.GaussianBlur(random.uniform(*a.blur_sigma)))
            if a.jpeg_p and random.random() < a.jpeg_p:
                img = jpeg(img, random.randint(*a.jpeg_quality))
        else:
            if a.jpeg_p and random.random() < a.jpeg_p:
                img = jpeg(img, random.randint(*a.jpeg_quality))
            if a.blur_p and random.random() < a.blur_p:
                img = img.filter(ImageFilter.GaussianBlur(random.uniform(*a.blur_sigma)))
        if a.jpeg2_p and random.random() < a.jpeg2_p:
            img = jpeg(img, random.randint(*a.jpeg_quality))
        if a.hflip_p and random.random() < a.hflip_p:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        return img

    def _perturb(self, img, i=0):
        t = self.eval_tf
        if t.jpeg_mix:
            h = (i * 2654435761) % 2**32          # deterministic per image
            if h % 2:
                img = jpeg(img, 65 + (h >> 8) % 36)
        if t.resize_scale and t.resize_scale != 1.0:
            w, h = img.size
            img = img.resize((max(1, round(w * t.resize_scale)), max(1, round(h * t.resize_scale))), Image.BICUBIC)
        if t.blur_sigma:
            img = img.filter(ImageFilter.GaussianBlur(t.blur_sigma))
        if t.jpeg_quality:
            img = jpeg(img, t.jpeg_quality)
        return img

    def __getitem__(self, i):
        try:
            img, label = self.load_image(i)
        except Exception:
            # corrupted image: fall back to a neighbour of the same split, flagged by index -1
            j = (i + 1) % len(self.index)
            img, label = self.load_image(j)
            i = -1
        if self.train:
            img = self._augment(img)
            crop = prepare_crop(img, CROP_SIZE, train=self.aug.random_crop)
        else:
            img = self._perturb(img, i)
            crop = prepare_crop(img, CROP_SIZE, train=False, position=self.eval_tf.crop_position)
        rgb = np.asarray(crop)
        res = np.ascontiguousarray(pid_residual(rgb).transpose(2, 0, 1)).astype(np.int8)
        if self.return_rgb:
            return res, label, i, rgb.copy()
        return res, label, i


# ----------------------------------------------------------------------------- pool workers (torch-free)
_WORKER_DS = None


def _pool_init(ds):
    global _WORKER_DS
    _WORKER_DS = ds


def _pool_batch(task):
    """task = (indices, seed). Seeding per batch makes augmentation reproducible
    regardless of which worker process handles the batch."""
    idxs, seed = task
    random.seed(seed); np.random.seed(seed % 2**32)
    items = [_WORKER_DS[i] for i in idxs]
    out = (np.stack([it[0] for it in items]), np.array([it[1] for it in items], dtype=np.int64),
           np.array([it[2] for it in items], dtype=np.int64))
    if _WORKER_DS.return_rgb:
        out = out + (np.stack([it[3] for it in items]),)
    return out
