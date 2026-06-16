# Test-Time Adaptation of Frozen Scene-Text Recognizers to Documents and Handwriting


## 1. Environment

Python 3.10+ and a CUDA GPU.

```bash
python -m venv env && source env/bin/activate
pip install -r requirements.txt
```

`torch`/`torchvision` should match your CUDA. The scene-text checkpoints are
loaded through a snapshot of the `strhub` model code (fetched in
step 2), so `timm` and `pytorch-lightning` are required. CPU thread pools are
capped to 4 per process (`TTA_CPU_THREADS` to override).

## 2. Data and weights

Everything lives under `data/` and `weights/` inside the repo

```bash
python download_weights.py      # recognizer checkpoints + strhub code snapshot
python download_datasets.py     # raw datasets (HF / Zenodo / Google Drive)
python extract_images.py        # -> plain image folders
```

### Sample Directory Structure

```
weights/
  checkpoints/ crnn-679d0e31.pt  parseq-bb5792a6.pt  abinet-1d1e373e.pt
  strhub_repo/ strhub/ ...                 # model code for the checkpoints
  adapters/    <tag>.pt                    
data/
  images/<domain>/<split>/
      000000.png 000001.png ...
      labels.tsv                            # "<filename>\t<text>" per line
results/
  *.json                                    # one per run (the source of truth)
```

## 3. Run a single cell

```bash
# supervised decoder adaptation
CUDA_VISIBLE_DEVICES=6 python adapt.py supervised --domain read2016 --arch crnn --scope decoder

# label-free input adaptation
CUDA_VISIBLE_DEVICES=6 python adapt.py input --domain underwater --arch abinet --mode conf

# label-free self-training
CUDA_VISIBLE_DEVICES=6 python adapt.py selftrain --domain iam --arch crnn

# bottleneck adapter
CUDA_VISIBLE_DEVICES=6 python adapt.py adapter --arch crnn --train iam --tag iam_crnn_r64
```

Each writes a `results/*.json` with before/after metrics, paired-bootstrap
deltas, and per-item arrays. `--scope {norm,decoder,full}` selects the
parameter budget for `supervised`; `--mode {conf,val,mean}` selects the
operator selector for `input`.