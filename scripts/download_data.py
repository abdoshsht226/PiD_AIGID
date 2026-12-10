"""Download the files listed in a data plan from the HF Hub with resume + sha256 check.

Usage: python scripts/download_data.py data_plan.json OUT_DIR role[,role...] [--jobs N] [--no-verify]
Files already present with the right size are skipped, so the command can be re-run after an
interruption. --jobs downloads several files at once (useful on Colab's fast network).
"""
import argparse
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

BASE = "https://huggingface.co/datasets/nebula/GenImage-arrow/resolve/main/"


def fetch(job):
    role, f, out_dir, verify = job
    dst = os.path.join(out_dir, f["path"])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    ok = os.path.exists(dst) and os.path.getsize(dst) == f["size"]
    for attempt in range(6):
        if ok:
            break
        t = time.time()
        subprocess.call(["curl", "-sL", "-C", "-", "--retry", "5", "-o", dst, BASE + f["path"]])
        ok = os.path.exists(dst) and os.path.getsize(dst) == f["size"]
        print(f"[{role}] {f['path']} attempt {attempt} ok={ok} {time.time() - t:.0f}s", flush=True)
    if not ok:
        print("FAILED", f["path"], flush=True)
        return False
    if verify:
        h = hashlib.sha256()
        with open(dst, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        if h.hexdigest() != f["sha256"]:
            print("SHA MISMATCH", dst, flush=True)
            os.remove(dst)
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("plan"); ap.add_argument("out_dir"); ap.add_argument("roles")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--no-verify", action="store_true")
    a = ap.parse_args()
    plan = json.load(open(a.plan))
    jobs, seen = [], set()
    for role in a.roles.split(","):
        for f in plan[role]:
            if f["path"] not in seen:
                seen.add(f["path"]); jobs.append((role, f, a.out_dir, not a.no_verify))
    with ThreadPoolExecutor(max(1, a.jobs)) as ex:
        res = list(ex.map(fetch, jobs))
    print("DONE", a.roles, f"{sum(res)}/{len(res)} files ok", flush=True)


if __name__ == "__main__":
    main()
