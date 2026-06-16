import difflib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.offsetbox import (TextArea, HPacker, VPacker,  # noqa: E402
                                  AnchoredOffsetbox)

from .text import cer  # noqa: E402

COL_GT = "#1a1a1a"
COL_OK = "#1b7837"      # matches GT
COL_BAD = "#c0392b"     # erroneous span
COL_NEUT = "#555555"


def _diff_spans(ref: str, hyp: str):
    marks = [False] * len(hyp)
    sm = difflib.SequenceMatcher(a=ref, b=hyp, autojunk=False)
    for op, _, _, b0, b1 in sm.get_opcodes():
        if op == "equal":
            for j in range(b0, b1):
                marks[j] = True
    return marks


def _runs(ref: str, hyp: str):
    if not hyp:
        return [("(empty)", False)]
    marks = _diff_spans(ref, hyp)
    segs, cur, cur_ok = [], hyp[0], marks[0]
    for ch, ok in zip(hyp[1:], marks[1:]):
        if ok == cur_ok:
            cur += ch
        else:
            segs.append((cur, cur_ok))
            cur, cur_ok = ch, ok
    segs.append((cur, cur_ok))
    return segs


def _text_line(label, content, size, plain_color=None):
    tp = dict(family="monospace", size=size)
    kids = [TextArea(label, textprops=dict(color=COL_NEUT, weight="bold", **tp))]
    if plain_color is not None:
        kids.append(TextArea(content, textprops=dict(color=plain_color, **tp)))
    else:
        for txt, ok in content:
            kids.append(TextArea(txt, textprops=dict(
                color=COL_OK if ok else COL_BAD, **tp)))
    return HPacker(children=kids, align="baseline", sep=0, pad=0)


def before_after_panel(rows, title, out_path, max_rows=8, fig_w=7.2):
    rows = rows[:max_rows]
    n = len(rows)
    LM, RM, TM, BM = 0.5, 0.15, 0.42, 0.12      # margins (inches)
    CW = fig_w - LM - RM                          # content width (inches)
    H_IMG_MAX, TXT_H, GAP, ITEM_GAP = 0.6, 0.86, 0.1, 0.24

    sizes = []
    for row in rows:
        im = row["img"].convert("L")
        w, h = im.size
        ar = w / max(h, 1)
        dw = min(CW, H_IMG_MAX * ar)              # keep native ratio, cap height
        sizes.append((im, dw, dw / ar))
    fig_h = TM + BM + sum(dh + GAP + TXT_H for _, _, dh in sizes) + ITEM_GAP * (n - 1)
    fig = plt.figure(figsize=(fig_w, max(1.2, fig_h)))

    y = fig_h - TM
    for (im, dw, dh), row in zip(sizes, rows):
        ax_im = fig.add_axes([LM / fig_w, (y - dh) / fig_h, dw / fig_w, dh / fig_h])
        ax_im.imshow(np.asarray(im), cmap="gray", aspect="auto")
        ax_im.set_xticks([]); ax_im.set_yticks([])
        for s in ax_im.spines.values():
            s.set_color("#cccccc")
        ty = y - dh - GAP
        ax_tx = fig.add_axes([LM / fig_w, (ty - TXT_H) / fig_h, CW / fig_w, TXT_H / fig_h])
        ax_tx.axis("off")
        gt, hb, ha = row["gt"], row["before"], row["after"]
        long = max(len(gt), len(hb), len(ha)) > 64
        sz = 7 if long else 9
        cb, ca = cer(gt, hb), cer(gt, ha)
        dcol = COL_OK if ca < cb else (COL_NEUT if ca == cb else COL_BAD)
        lines = [
            _text_line("GT   ", gt, sz, plain_color=COL_GT),
            _text_line("pre  ", _runs(gt, hb), sz),
            _text_line("post ", _runs(gt, ha), sz),
            TextArea(f"CER {cb*100:.1f} -> {ca*100:.1f}   (dCER {(ca-cb)*100:+.1f})",
                     textprops=dict(family="monospace", size=sz, color=dcol,
                                    weight="bold")),
        ]
        box = VPacker(children=lines, align="left", sep=3, pad=0)
        ax_tx.add_artist(AnchoredOffsetbox(
            loc="upper left", child=box, frameon=False, pad=0, borderpad=0,
            bbox_to_anchor=(0.0, 1.0), bbox_transform=ax_tx.transAxes))
        y = ty - TXT_H - ITEM_GAP

    fig.text(LM / fig_w, (fig_h - 0.22) / fig_h, title, fontsize=11,
             fontweight="bold", ha="left", va="center")
    fig.savefig(out_path, bbox_inches="tight", dpi=200)
    png = str(out_path).rsplit(".", 1)[0] + ".png"
    if not str(out_path).endswith(".png"):
        fig.savefig(png, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"[viz] saved {out_path} (+ {png})", flush=True)


def pick_showcase_rows(items, before_hyps, after_hyps, n_improved=5,
                       n_unchanged=2, n_regressed=1):
    scored = []
    for (img, gt), hb, ha in zip(items, before_hyps, after_hyps):
        cb, ca = cer(gt, hb), cer(gt, ha)
        scored.append({"img": img, "gt": gt, "before": hb, "after": ha,
                       "delta": ca - cb, "cer_before": cb})
    improved = sorted([s for s in scored if s["delta"] < 0],
                      key=lambda s: s["delta"])[:n_improved]
    unchanged = [s for s in scored if s["delta"] == 0 and s["cer_before"] > 0][:n_unchanged]
    regressed = sorted([s for s in scored if s["delta"] > 0],
                       key=lambda s: -s["delta"])[:n_regressed]
    return improved + unchanged + regressed
