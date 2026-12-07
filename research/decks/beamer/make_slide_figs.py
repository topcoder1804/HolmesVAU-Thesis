"""Slide figures for the Beamer decks, read from the benchmark result files.
usage: python make_slide_figs.py   (writes figs/*.pdf)"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "results" / "benchmark"
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)

OURS, BASE, GREY, LIGHT, INK = "#A6192E", "#1F4E79", "#8C8C8C", "#D9D9D9", "#222222"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["cmss10", "DejaVu Sans"], "axes.formatter.use_mathtext": True,
    "mathtext.fontset": "cm", "font.size": 7, "axes.labelsize": 7, "legend.fontsize": 6,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "axes.edgecolor": "#555555", "axes.linewidth": 0.6,
    "axes.grid": True, "grid.color": "#E6E6E6", "grid.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "text.color": INK, "axes.labelcolor": INK,
})
ATS, FD = "ATS (Holmes-VAU)", "Fast-ATS-D"


def det(ds):
    d = pd.read_csv(RES / ds / "detection.csv")
    m = "AUC" if ds == "ucf" else "AP"
    d = d[~d.schedule.str.contains("released")]
    sp = d[d.schedule.str.startswith("Sparse")].sort_values("vit_per_video")
    de = d[d.schedule.str.startswith("Dense")].iloc[0]
    ff = d[d.schedule == "Fast-ATS"].iloc[0]
    fj = d[d.schedule == "Fast-ATS (joint)"].iloc[0]
    fig, ax = plt.subplots(figsize=(2.75, 2.15))
    ax.plot(sp.vit_per_video, sp[m], "-o", color=GREY, ms=3, lw=0.9, label="Sparse grid only (stride 32 to 128)")
    ax.plot([de.vit_per_video], [de[m]], "s", color=BASE, ms=5, label="ATS (dense, stride 16)")
    ax.plot([ff.vit_per_video], [ff[m]], "o", mfc="white", mec=OURS, mew=1.4, ms=4.5, label="Fast-ATS (separate scoring)")
    ax.plot([fj.vit_per_video], [fj[m]], "o", color=OURS, ms=5, label="Fast-ATS (joint scoring)")
    ax.annotate(f"{de[m]:.2f}", (de.vit_per_video, de[m]), xytext=(0, 7), textcoords="offset points", ha="center", color=BASE)
    ax.annotate(f"{fj[m]:.2f}", (fj.vit_per_video, fj[m]), xytext=(0, 7), textcoords="offset points", ha="center", color=OURS)
    ax.annotate(f"{ff[m]:.2f}", (ff.vit_per_video, ff[m]), xytext=(7, -3), textcoords="offset points", color=INK)
    ax.set_xlabel("Encoder calls per video")
    ax.set_ylabel(f"Frame-level {m} (%)")
    ax.set_xlim(0, de.vit_per_video * 1.12)
    ax.set_ylim(np.floor(sp[m].min()) - 0.3, np.ceil(max(de[m], fj[m])) + 0.5)
    ax.legend(loc="lower right", frameon=False)
    fig.savefig(OUT / f"det_{ds}.pdf")


def examples():
    ex = {x["id"]: x for x in json.load(open(RES / "ucf" / "explorer.json"))}
    fig, axes = plt.subplots(2, 1, figsize=(2.95, 2.7), sharex=False)
    for ax, (vid, name) in zip(axes, [("RoadAccidents020_x264", "Road accident"), ("Shoplifting005_x264", "Shoplifting")]):
        e = ex[vid]
        n, fps = e["n"], e["fps"]
        t = np.arange(len(e["score"])) * 16 / fps
        for s, en in e["events"]:
            ax.axvspan(s / fps, en / fps, color="#F3D3D8", lw=0)
        ax.plot(t, e["score"], color=INK, lw=0.9)
        for m, c, y in [("Uniform", GREY, -0.15), ("ATS", BASE, -0.32), ("Fast-ATS-D", OURS, -0.49)]:
            f = np.array(e["sel"][m])
            inside = np.zeros(len(f), bool)
            for s, en in e["events"]:
                inside |= (f >= s) & (f <= en)
            ax.scatter(f[inside] / fps, np.full(inside.sum(), y), s=8, color=c, zorder=3)
            ax.scatter(f[~inside] / fps, np.full((~inside).sum(), y), s=8, facecolor="white", edgecolor=c, zorder=3)
            ax.text(n / fps * 1.015, y, f"{m}  {inside.sum()}/12", va="center", fontsize=5.5, color=c)
        ax.set_xlim(0, n / fps)
        ax.set_ylim(-0.6, 1.05)
        ax.set_yticks([0, 0.5, 1])
        ax.set_title(f"{name} ({vid.split('_')[0]}, {n / fps:.0f} s)", fontsize=6.5, loc="left")
        ax.set_ylabel("Score")
    axes[1].set_xlabel("Time (s)")
    fig.tight_layout(h_pad=0.6)
    fig.savefig(OUT / "examples.pdf")


def sweep():
    s = pd.read_csv(RES / "ucf" / "sweep.csv")
    ev = {r["method"]: r for r in json.load(open(RES / "ucf" / "summary.json"))["evidence"]["12"]}
    fig, ax = plt.subplots(figsize=(2.75, 2.2))
    ax.scatter(s.vit_per_video, s.event_hit, s=5, color=LIGHT, lw=0, label="One Fast-ATS setting (216)")
    pts = [("Uniform", GREY, "D", (8, -3)), ("Coarse-ATS (s=48)", GREY, "^", (-20, 8)),
           (ATS, BASE, "s", (8, -3)), ("Fast-ATS", OURS, "o", (8, 5)), (FD, OURS, "*", (8, -11))]
    for m, c, mk, (dx, dy) in pts:
        r = ev[m]
        ax.scatter([r["vit_per_video"]], [r["event_hit"]], s=40 if mk == "*" else 20, marker=mk, color=c, zorder=3)
        lab = {ATS: "ATS", "Coarse-ATS (s=48)": "Coarse-ATS", "Fast-ATS": "Fast-ATS (default)"}.get(m, m)
        ax.annotate(f"{lab} {r['event_hit']:.1f}", (r["vit_per_video"], r["event_hit"]), xytext=(dx, dy),
                    textcoords="offset points", fontsize=5.5, color=c)
    ax.set_xlabel("Encoder calls per video")
    ax.set_ylabel("Event hit, 12 frames (%)")
    ax.set_xlim(-10, 290)
    ax.set_ylim(76, 96)
    ax.legend(loc="lower left", frameon=False)
    fig.savefig(OUT / "sweep.pdf")


def length():
    v = pd.read_csv(RES / "ucf" / "per_video.csv")
    v = v[v.k == 12]
    fig, ax = plt.subplots(figsize=(2.75, 2.2))
    for m, c, lab in [(ATS, BASE, "ATS"), (FD, OURS, "Fast-ATS-D")]:
        s = v[v.method == m]
        ax.scatter(s.duration_s / 60, s.sel_s, s=5, color=c, alpha=0.6, lw=0, label=lab)
    ax.set_xlabel("Video length (min)")
    ax.set_ylabel("Selection time per video (s, T4)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(frameon=False, loc="upper left", markerscale=2)
    fig.savefig(OUT / "length.pdf")


if __name__ == "__main__":
    det("ucf"); det("xd"); examples(); sweep(); length()
    print(sorted(p.name for p in OUT.glob("*.pdf")))
