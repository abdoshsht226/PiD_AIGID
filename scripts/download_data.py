"""Download the files listed in data_plan.json from the HF Hub with resume + sha256 check.
Usage: python scripts/download_data.py data_plan.json OUT_DIR role[,role...]"""
import hashlib, json, os, subprocess, sys, time

plan = json.load(open(sys.argv[1])); out_dir = sys.argv[2]; roles = sys.argv[3].split(",")
BASE = "https://huggingface.co/datasets/nebula/GenImage-arrow/resolve/main/"
seen = set()
for role in roles:
    for f in plan[role]:
        if f["path"] in seen: continue
        seen.add(f["path"])
        dst = os.path.join(out_dir, f["path"])
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        ok = os.path.exists(dst) and os.path.getsize(dst) == f["size"]
        for attempt in range(6):
            if ok: break
            t = time.time()
            subprocess.call(["curl", "-sL", "-C", "-", "--retry", "5", "-o", dst, BASE + f["path"]])
            ok = os.path.exists(dst) and os.path.getsize(dst) == f["size"]
            print(f"[{role}] {f['path']} attempt {attempt} ok={ok} {time.time()-t:.0f}s", flush=True)
        if ok:
            h = hashlib.sha256()
            with open(dst, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 24), b""): h.update(chunk)
            if h.hexdigest() != f["sha256"]:
                print("SHA MISMATCH", dst, flush=True); os.remove(dst)
        else:
            print("FAILED", f["path"], flush=True)
print("DONE", roles, flush=True)
