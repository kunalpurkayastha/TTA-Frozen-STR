import random
import re
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from tqdm.auto import tqdm

from . import paths
from .text import normalize_text

IMAGES = paths.DATA / "images"


def load_image_folder(domain, split="test", limit=None, min_chars=1):
    folder = IMAGES / domain / split
    tsv = folder / "labels.tsv"
    if not tsv.exists():
        raise SystemExit(f"{tsv} missing — run scripts/extract_images.py "
                         f"--only {domain}")
    items = []
    lines = tsv.read_text(encoding="utf-8").splitlines()
    for line in tqdm(lines, desc=f"load {domain}/{split}", unit="img",
                     mininterval=2, leave=False, disable=len(lines) < 512):
        if "\t" not in line:
            continue
        fname, text = line.split("\t", 1)
        lab = normalize_text(text)
        if len(lab) < min_chars:
            continue
        img = Image.open(folder / fname).convert("RGB")
        img.load()
        items.append((img, lab))
        if limit and len(items) >= limit:
            break
    return items


def _folder_loader(domain, min_chars):
    def load(split="test", limit=None):
        return load_image_folder(domain, split=split, limit=limit,
                                 min_chars=min_chars)
    return load


# line domains keep the >=4-char filter of the original protocol
DOMAINS = {
    # name: (loader(split, limit), basis, description)
    "iiit5k": (_folder_loader("iiit5k", 1), "word",
               "scene words (source domain / in-domain reference)"),
    "iam": (_folder_loader("iam", 4), "line", "modern handwriting lines"),
    "newseye": (_folder_loader("newseye", 4), "line",
                "historical Austrian print lines"),
    "read2016": (_folder_loader("read2016", 4), "line",
                 "READ2016 Bozen historical lines"),
    "underwater": (_folder_loader("underwater", 1), "word",
                   "DATR underwater word crops"),
    "drone": (_folder_loader("drone", 1), "word", "DATR drone word crops"),
    "natural": (_folder_loader("natural", 1), "word",
                "DATR natural-scene benchmark word crops"),
}

LINE_DOMAINS = [k for k, v in DOMAINS.items() if v[1] == "line"]
WORD_DOMAINS = [k for k, v in DOMAINS.items() if v[1] == "word"]
SHIFT_DOMAINS = ["iam", "newseye", "read2016", "underwater", "drone"]


def load_domain_split(name, split="test", limit=None):
    return DOMAINS[name][0](split=split, limit=limit)


def load_iiit5k(split="test", limit=None):
    return load_domain_split("iiit5k", split=split, limit=limit)


def transcripts_only(items):
    return [t for _, t in items]


# Phantom calibration renderer (visual dial v x language dial l)
PRINT_FONTS = [
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
]
HAND_FONTS = [str(paths.ASSETS / f)
              for f in ("caveat.ttf", "dancing.ttf", "homemade.ttf", "shadows.ttf")]
_RNG = random.Random(0)


def _print_fonts_avail():
    fs = [f for f in PRINT_FONTS if Path(f).exists()]
    if not fs:
        raise SystemExit("no print fonts found — install dejavu/liberation fonts "
                         "or add paths to data.PRINT_FONTS")
    return fs


def _clean_word(w: str) -> str:
    import unicodedata
    tr = {ord("ä"): "ae", ord("ö"): "oe", ord("ü"): "ue", ord("ß"): "ss"}
    w = unicodedata.normalize("NFKC", w.lower()).translate(tr)
    return w if re.fullmatch(r"[a-z]{3,10}", w) else ""


def load_english_words(n=20000):
    words = []
    with open(paths.ASSETS / "english_words.txt", encoding="utf-8", errors="ignore") as f:
        for line in f:
            w = _clean_word(line.strip())
            if w:
                words.append(w)
    _RNG.shuffle(words)
    return words[:n]


def load_german_words(n=20000):
    text = (paths.ASSETS / "simplicissimus_de.txt").read_text(encoding="utf-8", errors="ignore")
    body = text.split("*** START", 1)[-1].split("*** END", 1)[0]
    toks = re.findall(r"[A-Za-zäöüßÄÖÜ]+", body)
    words, seen = [], set()
    for t in toks:
        w = _clean_word(t)
        if w and w not in seen:
            seen.add(w)
            words.append(w)
    _RNG.shuffle(words)
    return words[:n]


def archaize(w: str) -> str:
    if w == "und":
        return "vnd"
    if w.startswith("u"):
        w = "v" + w[1:]
    w = w.replace("ei", "ey")
    if w.endswith("uf") or w.endswith("af"):
        w = w + "f"
    w = re.sub(r"^t([aeiou])", r"th\1", w)
    w = re.sub(r"k(?=[aeiou])", "ck", w, count=1) if _RNG.random() < 0.3 else w
    return w[:10]


def lexicon_for_level(l: int, n: int):
    if l == 0:
        return load_english_words(n)
    de = load_german_words(n)
    if l == 1:
        return de
    return [archaize(w) for w in de]


def render_word(word: str, v: int, rng: random.Random) -> Image.Image:
    fonts = _print_fonts_avail() if v < 2 else HAND_FONTS
    fpath = rng.choice(fonts)
    size = rng.randint(24, 30)
    try:
        font = ImageFont.truetype(fpath, size)
    except OSError:
        font = ImageFont.truetype(_print_fonts_avail()[0], size)
    pad = 8
    bbox = font.getbbox(word)
    w_px = max(bbox[2] - bbox[0] + 2 * pad, 16)
    h_px = max(bbox[3] - bbox[1] + 2 * pad, 16)
    bg = rng.randint(220, 255) if v == 0 else rng.randint(150, 245)
    fg = rng.randint(0, 40) if v == 0 else rng.randint(20, 110)
    img = Image.new("L", (w_px, h_px), bg)
    d = ImageDraw.Draw(img)
    d.text((pad - bbox[0], pad - bbox[1]), word, fill=fg, font=font)
    if v >= 1:
        if rng.random() < 0.7:
            ang = rng.uniform(-3, 3) if v == 1 else rng.uniform(-6, 6)
            img = img.rotate(ang, resample=Image.BICUBIC, expand=True, fillcolor=bg)
        blur = rng.uniform(1.0, 1.9) if v == 1 else rng.uniform(0.8, 1.8)
        img = img.filter(ImageFilter.GaussianBlur(radius=blur))
        arr = np.asarray(img, dtype=np.float32)
        nrng = np.random.default_rng(rng.randint(0, 1 << 31))
        arr = arr + nrng.normal(0, rng.uniform(12, 24), arr.shape)
        c = rng.uniform(0.45, 0.75)
        arr = (arr - arr.mean()) * c + arr.mean()
        if v == 2 and rng.random() < 0.4:
            mask = nrng.random(arr.shape) < 0.008
            arr[mask] = nrng.choice([0.0, 255.0], size=int(mask.sum()))
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img.convert("RGB")


def make_phantom_cell(v: int, l: int, n_train: int, n_test: int, seed: int = 0):
    rng = random.Random(1000 * v + 100 * l + seed)
    lex = lexicon_for_level(l, 20000)
    words = [rng.choice(lex) for _ in range(n_train + n_test)]
    imgs = [(render_word(w, v, rng), w) for w in words]
    corpus = [rng.choice(lex) for _ in range(8000)]
    return imgs[:n_train], imgs[n_train:], corpus
