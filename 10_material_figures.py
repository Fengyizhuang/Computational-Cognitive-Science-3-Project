"""CCS3 | 10 | Stimulus figures: the AOI map and the review screens.

Usage: python 10_material_figures.py aoi_check.html aoi_bounds.csv OUT_DIR
Both inputs come from Step 02 (02_aoi.py). Use a new output directory.
Requires Pillow, Matplotlib and pandas.
"""
import base64
import io
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Rectangle
from PIL import Image

html, bounds, out = map(Path, sys.argv[1:4])
out.mkdir(parents=True, exist_ok=False)
img = {n: Image.open(io.BytesIO(base64.b64decode(b.split(",")[-1]))).convert("L")
       for n, b in re.findall(r'"([A-Z]\d{2}_[^"]+\.png)":\s*\["([^"]+)"', html.read_text(encoding="utf-8"))}
b = pd.read_csv(bounds, encoding="utf-8-sig")
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
BLUE, ORANGE, AQUA, GREY = "#435d93", "#b74619", "#00796d", "#777777"
kind = {"Question": (GREY, "Question"), "E1": (BLUE, "E1"), "E2": (BLUE, "E2"), "E3": (BLUE, "E3"),
        "R0": (ORANGE, "R0"), "P1": (AQUA, "P1"), "P2": (AQUA, "P2"), "P3": (AQUA, "P3"),
        "Instruction": (GREY, ""), "AI_heading": (GREY, "")}


def draw(ax, name, boxes):
    ax.imshow(img[name], cmap="gray", vmin=0, vmax=255, interpolation="antialiased")
    if boxes:
        for r in b[b.media.eq(name)].itertuples():
            c, lab = kind[r.aoi]
            crit = bool(r.critical_main)
            ax.add_patch(Rectangle((r.left, r.top), r.right - r.left, r.bottom - r.top, fill=False,
                                   ec=c, lw=2 if crit else 1, ls="-" if crit or c != GREY else ":"))
            if lab:
                ax.text(r.right + 14, (r.top + r.bottom) / 2, lab + (" (critical)" if crit else ""), color=c,
                        va="center", fontsize=7.5, fontweight="bold")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#999999"); s.set_linewidth(.7)


fig, ax = plt.subplots(figsize=(6.4, 3.65))
draw(ax, "N10_4_review_incorrect.png", True)
fig.savefig(out / "fig_aoi.pdf", bbox_inches="tight", pad_inches=.02, dpi=300, metadata={"CreationDate": None})

fig, ax = plt.subplots(2, 2, figsize=(6.6, 3.95))
for a, (n, t) in zip(ax.flat, [("N10_1_read.png", "Stage 1: initial reading (all conditions)"),
                               ("N10_4_review_noai.png", "Stage 2: No AI"),
                               ("N10_4_review_correct.png", "Stage 2: Correct AI"),
                               ("N10_4_review_incorrect.png", "Stage 2: Incorrect AI")]):
    draw(a, n, False)
    a.set_title(t, fontsize=8, loc="left", fontweight="bold")
fig.tight_layout(w_pad=.8, h_pad=.8)
# Preserve the physical panel sizes and add 11 pt between the two screenshot rows.
width, height = fig.get_size_inches()
rects = [a.get_position().bounds for a in ax.flat]
gap = 11 / 72
fig.set_size_inches(width, height + gap)
for index, (a, (x, y, w, h)) in enumerate(zip(ax.flat, rects)):
    y_inches = y * height + (gap if index < 2 else 0)
    a.set_position([x, y_inches / (height + gap), w, h * height / (height + gap)])
fig.savefig(out / "fig_screens.pdf", bbox_inches="tight", pad_inches=.02, dpi=300, metadata={"CreationDate": None})
