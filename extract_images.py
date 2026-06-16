import _setup  # noqa: F401
import argparse
import io
import sys
import tarfile
from pathlib import Path

from PIL import Image
from tqdm.auto import tqdm

from tta_ocr import paths

IMAGES = paths.DATA / "images"
DATR_DATA = paths.DATA / "datr"
_DATR_TEST_NATURAL = ("IIIT5k", "SVT", "IC13_1015", "IC15_1811", "SVTP", "CUTE80")


def write_items(domain, split, items_iter, cap):
    out = IMAGES / domain / split
    if (out / "labels.tsv").exists():
        n = sum(1 for _ in open(out / "labels.tsv", encoding="utf-8"))
        print(f"[extract] {domain}/{split}: already extracted ({n} items) — skip",
              flush=True)
        return n
    out.mkdir(parents=True, exist_ok=True)
    rows, n = [], 0
    pbar = tqdm(desc=f"extract {domain}/{split}", unit="img", total=cap or None,
                mininterval=2)
    for img, text in items_iter:
        if cap and n >= cap:
            break
        text = " ".join(str(text).split())  # tab/newline-safe
        if not text:
            continue
        fname = f"{n:06d}.png"
        img.convert("RGB").save(out / fname)
        rows.append(f"{fname}\t{text}")
        n += 1
        pbar.update(1)
    pbar.close()
    (out / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print(f"[extract] {domain}/{split}: {n} images -> {out}", flush=True)
    return n


# HF-backed domains
def hf_iter(repo, split):
    from datasets import load_dataset
    ds = load_dataset(repo, split=split)
    for r in ds:
        yield r["image"], r["text"]


def extract_hf(domain, train_cap, test_cap):
    spec = {"iiit5k": ("MiXaiLL76/IIIT5K_OCR", {"train": "train", "test": "test"}),
            "iam": ("Teklia/IAM-line", {"train": "train", "test": "test"}),
            "newseye": ("Teklia/NewsEye-Austrian-line",
                        {"train": "train", "test": "validation"})}[domain]
    repo, splits = spec
    for split, hf_split in splits.items():
        cap = train_cap if split == "train" else test_cap
        write_items(domain, split, hf_iter(repo, hf_split), cap)


# READ2016 (PAGE XML -> line crops)
def _extract_read2016_archive():
    tgz = paths.DATA / "read2016.tgz"
    out = paths.DATA / "read2016"
    if out.exists() and any(out.iterdir()):
        return out
    if not tgz.exists():
        raise SystemExit(f"missing {tgz} — run download_datasets.py --only read2016")
    out.mkdir(exist_ok=True)
    with tarfile.open(tgz) as tf:
        tf.extractall(out, filter="data")
    return out


def _read2016_xmls(root, sub):
    xmls = sorted(root.rglob(f"{sub}*/**/page/*.xml")) or sorted(root.rglob(f"{sub}*/page/*.xml"))
    if not xmls:
        xmls = sorted(p for p in root.rglob("*.xml")
                      if any(q.lower() == sub.lower() for q in p.parts)
                      and any(q.lower() == "page" for q in p.parts))
    return xmls


def read2016_iter(split):
    import xml.etree.ElementTree as ET
    root = _extract_read2016_archive()
    sub = {"train": "Training", "test": "Validation"}[split]
    xmls = _read2016_xmls(root, sub)
    other = "Validation" if sub == "Training" else "Training"
    overlap = {str(p) for p in xmls} & {str(p) for p in _read2016_xmls(root, other)}
    if overlap:
        raise SystemExit(f"READ2016 split bleed: {len(overlap)} XMLs in both splits")
    print(f"[extract] read2016[{split}]: {len(xmls)} page XMLs", file=sys.stderr, flush=True)
    ns = {"p": "http://schema.primaresearch.org/PAGE/gts/pagecontent/2013-07-15"}
    for xp in xmls:
        try:
            tree = ET.parse(xp)
        except ET.ParseError:
            continue
        page = tree.getroot().find(".//p:Page", ns)
        if page is None:
            continue
        img_path = None
        for cand in xp.parent.parent.rglob(page.get("imageFilename")):
            img_path = cand
            break
        if img_path is None:
            continue
        try:
            page_img = Image.open(img_path).convert("RGB")
        except OSError:
            continue
        for tl in page.findall(".//p:TextLine", ns):
            te = tl.find("./p:TextEquiv/p:Unicode", ns)
            if te is None or not (te.text or "").strip():
                continue
            coords = tl.find("./p:Coords", ns)
            if coords is None:
                continue
            pts = [tuple(map(int, xy.split(","))) for xy in coords.get("points", "").split()]
            if len(pts) < 3:
                continue
            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
            box = (max(0, min(xs)), max(0, min(ys)),
                   min(page_img.width, max(xs)), min(page_img.height, max(ys)))
            if box[2] - box[0] < 32 or box[3] - box[1] < 8:
                continue
            yield page_img.crop(box), te.text


# DATR LMDB domains
def _lmdb_dirs(root: Path):
    return sorted({p.parent for p in Path(root).rglob("data.mdb")})


def _one_lmdb_iter(env_dir):
    import lmdb
    env = lmdb.open(str(env_dir), readonly=True, lock=False,
                    readahead=False, meminit=False, max_readers=64)
    with env.begin() as txn:
        n = int(txn.get("num-samples".encode()))
        for index in range(1, n + 1):
            lab = txn.get(f"label-{index:09d}".encode())
            buf = txn.get(f"image-{index:09d}".encode())
            if lab is None or buf is None:
                continue
            try:
                img = Image.open(io.BytesIO(buf)).convert("RGB")
                img.load()
            except OSError:
                continue
            yield img, lab.decode(errors="ignore")
    env.close()


def lmdb_iter(subdirs):
    its = []
    for sub in subdirs:
        root = DATR_DATA / sub
        if not root.exists():
            continue
        its.extend(_one_lmdb_iter(d) for d in _lmdb_dirs(root))
    while its:
        alive = []
        for it in its:
            try:
                yield next(it)
                alive.append(it)
            except StopIteration:
                pass
        its = alive


DATR_DIRS = {
    "underwater": {"train": ["train/underwater"], "test": ["test/Underwater"]},
    "drone": {"train": ["train/drone"], "test": ["test/Drone"]},
    "natural": {"train": ["train/real"],
                "test": [f"test/{n}" for n in _DATR_TEST_NATURAL]},
}


def extract_datr(domain, train_cap, test_cap):
    for split in ("train", "test"):
        cap = train_cap if split == "train" else test_cap
        write_items(domain, split, lmdb_iter(DATR_DIRS[domain][split]), cap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only",
                    default="iiit5k,iam,newseye,read2016,underwater,drone,natural")
    ap.add_argument("--train-cap", type=int, default=3000,
                    help="max train items per domain (0 = all; experiments "
                         "use at most 2720)")
    ap.add_argument("--test-cap", type=int, default=0, help="0 = all")
    args = ap.parse_args()
    for dom in args.only.split(","):
        if dom in ("iiit5k", "iam", "newseye"):
            extract_hf(dom, args.train_cap, args.test_cap)
        elif dom == "read2016":
            for split in ("train", "test"):
                cap = args.train_cap if split == "train" else args.test_cap
                write_items(dom, split, read2016_iter(split), cap)
        elif dom in DATR_DIRS:
            extract_datr(dom, args.train_cap, args.test_cap)
        else:
            raise SystemExit(f"unknown domain {dom}")
    print("[extract] all done", flush=True)


if __name__ == "__main__":
    main()
