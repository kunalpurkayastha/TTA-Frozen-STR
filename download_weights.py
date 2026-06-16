import _setup  # noqa: F401
import argparse
import subprocess
import sys
import zipfile

from tta_ocr import paths
from tta_ocr.models import CHECKPOINTS, STRHUB_REPO, WEIGHT_FILES

RELEASE_URL = "https://github.com/baudm/parseq/releases/download/v1.0.0/"
REPO_ZIP_URL = "https://github.com/baudm/parseq/zipball/main"
MIN_SIZES = {"crnn": 30e6, "parseq": 90e6, "abinet": 140e6}

DATR_CKPTS = {
    # file ids from https://github.com/kunalpurkayastha/DATR README
    "datr_underwater.ckpt": "143arS2FhvIZx-bxXeqdJ35bg3I5Fj1x3",
    "datr_drone.ckpt": "1GbqFhTAhj1dVLpvAvyKHX0XbqtAJzjo7",
}


def curl(url, dst):
    r = subprocess.run(["curl", "-sL", "--retry", "3", "--max-time", "900",
                        url, "-o", str(dst)])
    return r.returncode == 0 and dst.exists() and dst.stat().st_size > 0


def fetch_pt(names):
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)
    for name in names:
        fname = WEIGHT_FILES[name]
        dst = CHECKPOINTS / fname
        if dst.exists() and dst.stat().st_size >= MIN_SIZES[name]:
            print(f"[weights] {fname} already present "
                  f"({dst.stat().st_size/1e6:.0f} MB)", flush=True)
            continue
        print(f"[weights] curl {fname} ...", flush=True)
        if not curl(RELEASE_URL + fname, dst) or dst.stat().st_size < MIN_SIZES[name]:
            raise SystemExit(f"[weights] {fname} download failed/truncated "
                             f"({dst.stat().st_size if dst.exists() else 0} bytes)")
        print(f"[weights] {fname} OK ({dst.stat().st_size/1e6:.0f} MB)", flush=True)


def fetch_strhub_code():
    import shutil
    if (STRHUB_REPO / "strhub").exists():
        print("[weights] strhub code snapshot already present", flush=True)
        return
    tmp = paths.WEIGHTS / "parseq_src.zip"
    print("[weights] curl strhub code snapshot ...", flush=True)
    if not curl(REPO_ZIP_URL, tmp):
        raise SystemExit("[weights] strhub source zip download failed")
    extract_dir = paths.WEIGHTS / "_src_tmp"
    with zipfile.ZipFile(tmp) as zf:
        top = zf.namelist()[0].rstrip("/")
        zf.extractall(extract_dir)
    if STRHUB_REPO.exists():
        shutil.rmtree(STRHUB_REPO)
    (extract_dir / top).rename(STRHUB_REPO)
    shutil.rmtree(extract_dir, ignore_errors=True)
    tmp.unlink()
    print(f"[weights] strhub code OK -> {STRHUB_REPO}", flush=True)


def fetch_datr():
    out = paths.WEIGHTS / "datr"
    out.mkdir(exist_ok=True)
    for fname, fid in DATR_CKPTS.items():
        dst = out / fname
        if dst.exists() and dst.stat().st_size > 1e6:
            print(f"[weights] {fname} already present", flush=True)
            continue
        print(f"[weights] gdown {fname} ...", flush=True)
        r = subprocess.run([sys.executable, "-m", "gdown", "--id", fid,
                            "-O", str(dst)], capture_output=True, text=True)
        if r.returncode != 0 or not dst.exists() or dst.stat().st_size < 1e6:
            print(f"[weights] WARNING: {fname} failed (Drive quota? retry "
                  f"later):\n{r.stderr.strip()[-300:]}", flush=True)
            if dst.exists():
                dst.unlink()
        else:
            print(f"[weights] {fname} OK ({dst.stat().st_size/1e6:.0f} MB)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="crnn,parseq,abinet,datr")
    args = ap.parse_args()
    want = set(args.only.split(","))
    pts = [n for n in ("crnn", "parseq", "abinet") if n in want]
    if pts:
        fetch_pt(pts)
        fetch_strhub_code()
    if "datr" in want:
        fetch_datr()
    print("[weights] done", flush=True)


if __name__ == "__main__":
    main()
