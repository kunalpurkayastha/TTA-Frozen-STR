import os
import random
from pathlib import Path

_N_CPU = os.environ.get("TTA_CPU_THREADS", "4")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, _N_CPU)
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")

ROOT = Path(__file__).resolve().parent.parent     # diagnose-then-adapt/
DATA = ROOT / "data"
WEIGHTS = ROOT / "weights"
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"
FIGURES = RESULTS / "figures"

for _d in (DATA, WEIGHTS, RESULTS, FIGURES):
    _d.mkdir(parents=True, exist_ok=True)

# Redirect caches into the repo (must happen before torch.hub / datasets use)
os.environ.setdefault("TORCH_HOME", str(WEIGHTS / "torch"))
os.environ.setdefault("HF_HOME", str(WEIGHTS / "hf"))
os.environ.setdefault("HF_DATASETS_CACHE", str(DATA / "hf_datasets"))
# Optional HF token (ungated datasets do not need it)
_tok = Path("/data/113-2/users/kpurkayastha/hf.txt")
if _tok.exists() and "HF_TOKEN" not in os.environ:
    os.environ["HF_TOKEN"] = _tok.read_text().strip()


def get_device(spec: str = "auto"):
    import torch
    n = max(1, int(os.environ.get("TTA_CPU_THREADS", "4")))
    try:
        torch.set_num_threads(n)
        torch.set_num_interop_threads(max(1, n // 2))
    except RuntimeError:
        pass  # interop pool already started; intra-op cap still applies
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def set_seed(seed: int):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_json(name: str, payload: dict):
    import json
    p = RESULTS / f"{name}.json"
    p.write_text(json.dumps(payload, indent=2, default=float))
    print(f"[saved] {p}", flush=True)
    return p
