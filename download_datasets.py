import _setup  # noqa: F401
import argparse
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from tta_ocr import paths

READ2016_URL = "https://zenodo.org/record/218236/files/PublicData.tgz?download=1"
DATR_DATA_FID = "1bl4LZYc8IyH6uu1Nnmhrtc60vds8oLXx"
HF_SETS = {"iiit5k": "MiXaiLL76/IIIT5K_OCR",
           "iam": "Teklia/IAM-line",
           "newseye": "Teklia/NewsEye-Austrian-line"}


def fetch_hf(name):
    from datasets import load_dataset
    repo = HF_SETS[name]
    print(f"[data] HF {repo} ...", flush=True)
    for split in ("test", "train", "validation"):
        try:
            ds = load_dataset(repo, split=split)
            print(f"[data] {name}/{split}: {len(ds)} items", flush=True)
        except ValueError:
            pass  # split absent for this set
    print(f"[data] {name} cached", flush=True)


def fetch_read2016():
    dst = paths.DATA / "read2016.tgz"
    if dst.exists() and dst.stat().st_size > 1e8:
        print("[data] read2016.tgz already present", flush=True)
        return
    print(f"[data] zenodo READ2016 -> {dst} ...", flush=True)
    tmp = dst.with_suffix(".part")
    from tqdm.auto import tqdm
    pbar = tqdm(desc="read2016.tgz", unit="B", unit_scale=True, mininterval=2)

    def hook(blocks, bs, total):
        if total > 0:
            pbar.total = total
        pbar.update(blocks * bs - pbar.n)
    urllib.request.urlretrieve(READ2016_URL, tmp, reporthook=hook)
    pbar.close()
    tmp.rename(dst)
    print(f"[data] read2016.tgz OK ({dst.stat().st_size/1e6:.0f} MB)", flush=True)


def fetch_datr():
    out = paths.DATA / "datr"
    if out.exists() and any(out.rglob("data.mdb")):
        print("[data] datr LMDBs already present", flush=True)
        return
    zpath = paths.DATA / "datr_data.zip"
    if not (zpath.exists() and zpath.stat().st_size > 1e6):
        print("[data] gdown DATR data.zip (large, may take a while) ...", flush=True)
        r = subprocess.run([sys.executable, "-m", "gdown", "--id", DATR_DATA_FID,
                            "-O", str(zpath)], capture_output=True, text=True)
        if r.returncode != 0 or not zpath.exists():
            print(f"[data] WARNING: DATR data.zip failed (Drive quota? retry "
                  f"later):\n{r.stderr.strip()[-500:]}", flush=True)
            return
    print(f"[data] extracting {zpath.name} ...", flush=True)
    out.mkdir(exist_ok=True)
    with open(zpath, "rb") as f:
        magic = f.read(6)
    if magic[:4] == b"PK\x03\x04":
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(out)
    elif magic == b"7z\xbc\xaf\x27\x1c":  # the DATR 'data.zip' is actually 7z
        import py7zr
        with py7zr.SevenZipFile(zpath) as zf:
            zf.extractall(out)
    else:
        raise SystemExit(f"{zpath}: unrecognized archive magic {magic!r} "
                         f"(Drive quota page? delete and retry)")
    # flatten a possible single top-level 'data/' dir from the zip
    inner = out / "data"
    if inner.exists() and not (out / "test").exists():
        for p in inner.iterdir():
            p.rename(out / p.name)
        inner.rmdir()
    n = len(list(out.rglob("data.mdb")))
    print(f"[data] datr OK ({n} LMDBs under {out})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="iiit5k,iam,newseye,read2016,datr")
    args = ap.parse_args()
    want = [w for w in args.only.split(",") if w]
    for name in want:
        if name in HF_SETS:
            fetch_hf(name)
        elif name == "read2016":
            fetch_read2016()
        elif name == "datr":
            fetch_datr()
        else:
            raise SystemExit(f"unknown dataset {name}")
    print("[data] done", flush=True)


if __name__ == "__main__":
    main()
