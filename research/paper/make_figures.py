"""Figures for the report and the IEEE paper, read straight from the benchmark result files.
usage: python make_figures.py   (writes figs/*.pdf next to this file)"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results" / "benchmark"
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)

BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#6250d6"
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False,
    "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
NAME = {"ucf": "UCF-Crime", "xd": "XD-Violence"}
ATS, FD = "ATS (Holmes-VAU)", "Fast-ATS-D"


def det_cost():
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3))
    for ax, ds in zip(axes, ["ucf", "xd"]):
        d = pd.read_csv(RES / ds / "detection.csv")
        m = "AUC" if ds == "ucf" else "AP"
        d = d[~d.schedule.str.contains("released")]
        sp = d[d.schedule.str.startswith("Sparse")].sort_values("vit_per_video")
        ax.plot(sp.vit_per_video, sp[m], "-o", color=MUTED, ms=3.5, lw=1, label="Sparse grid (stride 32-128)")
        de = d[d.schedule.str.startswith("Dense")].iloc[0]
        ff = d[d.schedule == "Fast-ATS"].iloc[0]
        fj = d[d.schedule == "Fast-ATS (joint)"].iloc[0]
        ax.plot([de.vit_per_video], [de[m]], "s", color=BLUE, ms=6, label="ATS (dense, stride 16)")
        ax.plot([ff.vit_per_video], [ff[m]], "o", mfc="white", mec=ORANGE, mew=1.3, ms=5.5, label="Fast-ATS (faithful)")
        ax.plot([fj.vit_per_video], [fj[m]], "o", color=ORANGE, ms=6, label="Fast-ATS (joint)")
        ax.annotate(f"{de[m]:.2f}", (de.vit_per_video, de[m]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7, color=BLUE)
        ax.annotate(f"{fj[m]:.2f}", (fj.vit_per_video, fj[m]), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7, color=ORANGE)
        ax.annotate(f"{ff[m]:.2f}", (ff.vit_per_video, ff[m]), xytext=(6, -3), textcoords="offset points", fontsize=7, color=INK2)
        ax.set_title(f"{NAME[ds]} ({len(json.load(open(RES / ds / 'selections.json')))} test videos)")
        ax.set_xlabel("Encoder calls per video (selection cost)")
        ax.set_ylabel(f"Frame-level {m} (%)")
        ax.set_xlim(0, de.vit_per_video * 1.12)
        lo = sp[m].min()
        ax.set_ylim(np.floor(lo) - 0.3, np.ceil(max(de[m], fj[m])) + 0.4)
    axes[0].legend(loc="lower right", frameon=False)
    fig.tight_layout(w_pad=2)
    fig.savefig(OUT / "det_cost.pdf")


def evidence():
    meths = [("Uniform", MUTED, "--"), ("Top-k + NMS", AQUA, ":"), (ATS, BLUE, "-"), (FD, ORANGE, "-")]
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 3.6), sharex=True)
    for j, ds in enumerate(["ucf", "xd"]):
        v = pd.read_csv(RES / ds / "per_video.csv")
        a = v[v.anomalous]
        for i, met in enumerate(["event_hit", "precision"]):
            ax = axes[i, j]
            for m, c, ls in meths:
                g = a[a.method == m].groupby("k")[met].mean() * 100
                ax.plot(g.index, g.values, ls, marker="o", ms=3.5, color=c, lw=1.4 if m in (ATS, FD) else 1,
                        label={"Top-k + NMS": "Top-k + min-gap (dense)", ATS: "ATS", FD: "Fast-ATS-D"}.get(m, m))
            ax.set_xticks([8, 12, 16])
            if i == 0:
                ax.set_title(NAME[ds])
            if i == 1:
                ax.set_xlabel("Frame budget K")
            ax.set_ylabel("Event hit (%)" if met == "event_hit" else "Frame precision (%)")
    axes[0, 0].legend(loc="lower right", frameon=False, ncol=2)
    fig.tight_layout(h_pad=0.8, w_pad=2)
    fig.savefig(OUT / "evidence.pdf")


def length():
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for ds, mk in [("ucf", "o"), ("xd", "^")]:
        v = pd.read_csv(RES / ds / "per_video.csv")
        v = v[v.k == 12]
        for m, c in [(ATS, BLUE), (FD, ORANGE)]:
            s = v[v.method == m]
            ax.scatter(s.duration_s / 60, s.sel_s, s=6, marker=mk, color=c, alpha=0.55, lw=0,
                       label=f"{'ATS' if m == ATS else 'Fast-ATS-D'} · {NAME[ds]}")
    ax.set_xlabel("Video length (min)")
    ax.set_ylabel("Selection time per video (s)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(frameon=False, loc="upper left", markerscale=2)
    fig.savefig(OUT / "length.pdf")


def sweep():
    s = pd.read_csv(RES / "ucf" / "sweep.csv")
    ev = {r["method"]: r for r in json.load(open(RES / "ucf" / "summary.json"))["evidence"]["12"]}
    fig, ax = plt.subplots(figsize=(3.4, 2.4))
    for j, c, lab in [(False, "#c9c7c0", "Fast-ATS setting, separate scoring"), (True, "#f2b9a1", "Fast-ATS setting, joint scoring")]:
        t = s[s.joint == j]
        ax.scatter(t.vit_per_video, t.event_hit, s=6, color=c, lw=0, label=lab)
    for m, c, mk, off, lab in [("Uniform", MUTED, "D", (6, -3), "Uniform"), ("Coarse-ATS (s=48)", INK2, "^", (-22, 6), "Coarse-ATS"),
                               (ATS, BLUE, "s", (6, -3), "ATS"), ("Fast-ATS", ORANGE, "o", (6, 4), "Fast-ATS (default)"),
                               (FD, ORANGE, "*", (10, -12), "Fast-ATS-D")]:
        r = ev[m]
        ax.scatter([r["vit_per_video"]], [r["event_hit"]], s=45 if mk == "*" else 22, marker=mk, color=c, zorder=3)
        ax.annotate(f"{lab} {r['event_hit']:.1f}", (r["vit_per_video"], r["event_hit"]), xytext=off,
                    textcoords="offset points", fontsize=6.5, color=c,
                    bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85), zorder=4)
    ax.set_xlabel("Encoder calls per video")
    ax.set_ylabel("Event hit, $K=12$ (%)")
    ax.set_xlim(-10, 290)
    ax.set_ylim(72, 96)
    ax.legend(frameon=False, loc="lower left", fontsize=6.5, markerscale=2)
    fig.savefig(OUT / "sweep.pdf")


def example(vid="RoadAccidents020_x264", out="example.pdf"):
    e = {x["id"]: x for x in json.load(open(RES / "ucf" / "explorer.json"))}[vid]
    n, fps = e["n"], e["fps"]
    t = np.arange(len(e["score"])) * 16 / fps
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for s, en in e["events"]:
        ax.axvspan(s / fps, en / fps, color="#f9e0d4", lw=0, label="Ground-truth anomaly")
    ax.plot(t, e["score"], color=INK2, lw=1, label="Anomaly score (dense)")
    rows = [("Uniform", MUTED, -0.12), ("ATS", BLUE, -0.24), ("Fast-ATS-D", ORANGE, -0.36)]
    ev = e["events"]
    for m, c, y in rows:
        f = np.array(e["sel"][m])
        inside = np.zeros(len(f), bool)
        for s, en in ev:
            inside |= (f >= s) & (f <= en)
        ax.scatter(f[inside] / fps, np.full(inside.sum(), y), s=14, color=c, zorder=3)
        ax.scatter(f[~inside] / fps, np.full((~inside).sum(), y), s=14, facecolor="white", edgecolor=c, zorder=3)
        ax.text(n / fps * 1.01, y, f"{m} {inside.sum()}/12", va="center", fontsize=6.5, color=c)
    ax.set_xlim(0, n / fps)
    ax.set_ylim(-0.45, 1.0)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Score")
    ax.legend(frameon=False, loc="upper right", fontsize=6.5)
    fig.savefig(OUT / out)


if __name__ == "__main__":
    det_cost(); evidence(); length(); example(); example("Shoplifting005_x264", "example2.pdf"); sweep()
    print(sorted(p.name for p in OUT.glob("*.pdf")))
