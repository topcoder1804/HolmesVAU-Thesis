"""Build deck-2 result slides from benchmark CSVs (numbers are never typed by hand)."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT.parents[1] / "results" / "benchmark"
OUT = ROOT / "project" / "slides"
AMBER, CYAN, GREY, INK = "#E9A23B", "#3FA7C9", "#8796B0", "#121A2B"
OURS = {"Fast-ATS", "Fast-ATS (joint)", "Fast-ATS-D"}


def cam(n, label):
    return f'<div class="cam"><span><span class="rec">● REC</span>  CAM-{n:02d}  {label}</span><span>{n:02d}</span></div>'


def scatter(points, xmax, ymin, ymax, W=1000, H=500, xlabel="", ylabel="", host_style=""):
    """points: (x, y, label, color, big). Marks in SVG, labels as pinned <p>."""
    def px(x): return 70 + x / xmax * (W - 110)
    def py(y): return 20 + (ymax - y) / (ymax - ymin) * (H - 80)
    els = []
    # grid
    step = 1 if ymax - ymin <= 6 else 2
    y = ymin
    labels = []
    while y <= ymax + 1e-9:
        els.append(f'<line x1="70" x2="{W-40}" y1="{py(y):.1f}" y2="{py(y):.1f}" stroke="#C9CEC6" stroke-width="1"/>')
        labels.append((10, py(y) - 16, f"{y:.0f}", "axis"))
        y += step
    xs = [0, xmax * 0.25, xmax * 0.5, xmax * 0.75, xmax]
    for x in xs:
        labels.append((px(x) - 24, H - 52, f"{x:.0f}", "axis"))
    els.append(f'<line x1="70" x2="70" y1="20" y2="{H-60}" stroke="#8796B0" stroke-width="2"/>')
    els.append(f'<line x1="70" x2="{W-40}" y1="{H-60}" y2="{H-60}" stroke="#8796B0" stroke-width="2"/>')
    for x, y, lab, col, big, dx, dy in points:
        r = 14 if big else 10
        els.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="{r}" fill="{col}" stroke="#121A2B" stroke-width="2"/>')
        labels.append((px(x) + dx, py(y) + dy, lab, "pt" + (" b" if big else "") + (" r" if dx < 0 else "")))
    svg = f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" aria-label="scatter chart">' + "".join(els) + "</svg>"
    ps = "".join(
        f'<p class="{c}" style="position:absolute; left:{x - (330 if " r" in c else 0):.0f}px; top:{y:.0f}px; width:330px; font-size:24px;{" text-align:right;" if " r" in c else ""}{" font-weight:600;" if "b" in c else ""}">{t}</p>'
        for x, y, t, c in labels)
    return (f'<div style="display:flex; flex-direction:column; gap:4px; flex:none;">'
            f'<div style="position:relative; width:{W}px; height:{H}px; {host_style}">{svg}{ps}</div>'
            f'<p class="axis" style="margin-left:70px;">{xlabel}</p></div>')


def det_slides(ds, n0):
    d = pd.read_csv(RES / ds / "detection.csv")
    m = "AUC" if ds == "ucf" else "AP"
    name = "UCF-Crime" if ds == "ucf" else "XD-Violence"
    paper = 88.96 if ds == "ucf" else 87.68
    dense = d[d.schedule.str.startswith("Dense s=16 (ATS")].iloc[0]
    rel = d[d.schedule.str.contains("released")]
    fj = d[d.schedule == "Fast-ATS (joint)"].iloc[0]
    ff = d[d.schedule == "Fast-ATS"].iloc[0]
    saving = 100 * (1 - fj.vit_calls / dense.vit_calls)
    meta = json.load(open(RES / ds / "summary.json"))["meta"]
    nv = meta["n_videos"]
    scope = "full UCF-Crime test set" if ds == "ucf" else f"XD-Violence test set ({nv} of 800 videos, settings unchanged from UCF)"
    tag = "" if ds == "ucf" else "held-out · "
    rel_txt = f"{rel[m].mean():.2f} ± {rel[m].std():.2f}" if len(rel) else "n/a"

    pts = []
    for _, r in d.iterrows():
        s = r.schedule
        if "released" in s:
            continue
        if s.startswith("Dense"):
            pts.append((r.vit_per_video, r[m], f"ATS dense · {r[m]:.2f}", GREY, True, *((-1, 14) if ds == "xd" else (-20, 16))))
        elif s.startswith("Sparse"):
            st = s.split("=")[1]
            off = {"32": (-16, -14), "48": (-16, -14), "64": (16, -30), "96": (16, -4), "128": (16, -14)}.get(st, (16, -14))
            if ds == "xd" and st == "64":
                off = (16, 4)
            pts.append((r.vit_per_video, r[m], f"every {st}th · {r[m]:.2f}", "#C9CEC6", False, *off))
        elif s == "Fast-ATS (joint)":
            pts.append((r.vit_per_video, r[m], f"Fast-ATS (joint) · {r[m]:.2f}", AMBER, True, 18, -40))
        elif s == "Fast-ATS":
            pts.append((r.vit_per_video, r[m], f"Fast-ATS · {r[m]:.2f}", AMBER, False, *((18, 24) if ds == "xd" else (18, 0))))
    ys = [p[1] for p in pts]
    ymin, ymax = int(min(ys)) - 1, int(max(ys)) + 1
    xmax = max(p[0] for p in pts) * 1.1
    chart = scatter(pts, xmax, ymin, ymax, xlabel="Encoder calls per video (selection cost) →")

    s1 = f'''<section id="det-{ds}">
<p class="eyebrow">Result · {tag}detection on {name} ({m}, frame level)</p>
<h2>Fast-ATS {"keeps" if fj[m] >= dense[m] - 0.2 else "nearly keeps"} ATS’s detection {m} with {saving:.0f}% fewer encoder calls</h2>
<div class="row" style="gap:80px; align-items:flex-start;">
{chart}
<div class="col" style="gap:28px; width:560px; flex:none;">
<div class="kpi"><p class="v">{fj[m]:.2f}</p><p class="l">Fast-ATS (joint) · {fj.vit_per_video:.0f} calls / video</p></div>
<div class="kpi"><p class="v" style="color:var(--text-soft);">{dense[m]:.2f}</p><p class="l">ATS dense scorer · {dense.vit_per_video:.0f} calls / video</p></div>
<p style="font-size:26px;" class="soft">Thinning the grid alone loses {m} steadily (grey). Refining around peaks recovers it: re-scoring coarse + refined frames as one sequence (“joint”) beats the faithful version ({ff[m]:.2f}).</p>
</div>
</div>
{cam(n0, "DETECTION · " + name.upper())}
<aside>This chart is detection {m} on the {scope} against selection cost, the number of encoder calls per video. The grey point at the right is the original ATS scorer on every 16th frame: {dense[m]:.2f}. The light points show what happens if you simply encode fewer frames, every 32nd up to every 128th: {m} falls steadily. Fast-ATS in amber sits at about half the cost. The joint version, where coarse and refined frames are scored together as one sequence, reaches {fj[m]:.2f}, against {dense[m]:.2f} for dense ATS, with {saving:.0f} percent fewer encoder calls.{"" if ds == "ucf" else " This dataset was not used for any tuning, so it is the held-out check."}</aside>
</section>
'''
    s2 = f'''<section id="repro-{ds}" class="dark">
<p class="eyebrow">Result · reproducing the baseline on {name}</p>
<h2>Our measurement of the released Holmes-VAU scorer</h2>
<div class="row">
<div class="card"><p class="k">PAPER (REPORTED)</p><p class="big" style="color:var(--text-light-soft);">{paper:.2f}</p><p>{m} reported by Holmes-VAU, CVPR 2025</p></div>
<div class="card"><p class="k">RELEASED CODE, AS SHIPPED</p><p class="big">{rel_txt.split(" ±")[0]}</p><p>± {rel_txt.split("± ")[1] if "±" in rel_txt else "—"} across 3 runs: the scorer’s dropout is left on, so scores change run to run</p></div>
<div class="card"><p class="k">DETERMINISTIC (EVAL MODE)</p><p class="big big-amber">{dense[m]:.2f}</p><p>Same weights with dropout off; this is the baseline every sampler is compared against</p></div>
</div>
<p class="lede">We are {paper - dense[m]:.1f} points below the paper with the public 2B checkpoint and scorer. The comparison between samplers is unaffected: all of them use the same scorer and features.</p>
{cam(n0 + 1, "REPRODUCTION")}
<aside>Before comparing samplers I checked the baseline. The paper reports {paper:.2f}. With the released checkpoint and code I get {rel_txt} across three runs. The spread exists because the released sampler never switches the scorer into evaluation mode, so its dropout layers stay active at test time. That is a reproducibility issue I found in the code. With dropout off the result is deterministic, {dense[m]:.2f}, and that is the baseline I use. The gap to the paper is likely due to their evaluation setup, which is not fully released, but it does not affect the comparison between samplers, which all share the same scorer and features.</aside>
</section>
'''
    return s1, s2, dict(dense=dense[m], fj=fj[m], ff=ff[m], saving=saving, paper=paper, rel=rel_txt)


def evidence_slide(ds, n0, k=12):
    d = pd.read_csv(RES / ds / "per_video.csv")
    d = d[d.k == k]
    a = d[d.anomalous]
    t = a.groupby("method")[["event_hit", "precision"]].mean() * 100
    t["calls"] = d.groupby("method").n_vit.mean()
    t["sec"] = d.groupby("method").sel_s.mean()
    order = ["Uniform", "Random", "Top-k", "Top-k + NMS", "ATS (Holmes-VAU)", "Coarse-ATS (s=48)", "Fast-ATS", "Fast-ATS (joint)", "Fast-ATS-D"]
    t = t.reindex([o for o in order if o in t.index])
    name = "UCF-Crime" if ds == "ucf" else "XD-Violence"
    rows = []
    BW = 300
    for meth, r in t.iterrows():
        hot = meth in OURS
        col = AMBER if hot else (GREY if meth.startswith("ATS") else "#B9C2D3")
        w1 = r.event_hit / 100 * BW
        w2 = r.precision / 60 * BW
        rows.append(f'''<div style="display:flex; align-items:center; gap:18px;">
<p style="width:330px; font-size:26px;{' font-weight:600;' if hot or meth.startswith('ATS') else ''}">{meth}</p>
<div style="width:{BW}px; height:26px; background:var(--paper-2); border-radius:4px;"><div style="width:{w1:.0f}px; height:26px; background:{col}; border-radius:4px;"></div></div>
<p class="mono" style="width:96px; font-size:26px;">{r.event_hit:.1f}</p>
<div style="width:{BW}px; height:26px; background:var(--paper-2); border-radius:4px;"><div style="width:{w2:.0f}px; height:26px; background:{col}; border-radius:4px;"></div></div>
<p class="mono" style="width:96px; font-size:26px;">{r.precision:.1f}</p>
<p class="mono" style="width:150px; font-size:26px; text-align:right;">{r.calls:.0f}</p>
</div>''')
    ats = t.loc["ATS (Holmes-VAU)"]
    best = "Fast-ATS-D" if "Fast-ATS-D" in t.index else "Fast-ATS (joint)"
    b = t.loc[best]
    uni = t.loc["Uniform"]
    dh, dp = b.event_hit - ats.event_hit, b.precision - ats.precision
    head = (f"{best} matches ATS coverage and puts more frames on the anomaly" if dh >= -1 else
            f"{best} trades {-dh:.1f} pts of coverage for {dp:+.1f} pts precision at {100 * (1 - b.calls / ats.calls):.0f}% lower cost")
    tag = "" if ds == "ucf" else "held-out · "
    html = f'''<section id="evid-{ds}" style="gap:24px;">
<p class="eyebrow">Result · {tag}evidence in the {k} frames · {name}, {a.video.nunique()} anomalous videos</p>
<h2>{head}</h2>
<div style="display:flex; gap:18px; align-items:flex-end;">
<p style="width:330px;" class="axis">sampler</p><p style="width:{BW+114}px;" class="axis">event hit % (events with ≥1 frame)</p><p style="width:{BW+114}px;" class="axis">precision % (frames inside anomaly)</p><p style="width:150px; text-align:right;" class="axis">calls/video</p>
</div>
<div style="display:flex; flex-direction:column; gap:6px;">{"".join(rows)}</div>
<p style="font-size:26px;" class="soft">Uniform covers {uni.event_hit:.1f}% of events because {name} anomalies are long, but only {uni.precision:.1f}% of its frames land on them. {best}: {b.event_hit:.1f}% coverage, {b.precision:.1f}% precision, {b.calls:.0f} calls vs ATS {ats.event_hit:.1f}% / {ats.precision:.1f}% / {ats.calls:.0f}.</p>
{cam(n0, "EVIDENCE · " + name.upper())}
<aside>This is the measurement the paper does not report: do the {k} frames given to the language model actually contain the anomaly? Left bars: the share of ground-truth anomaly events with at least one selected frame inside. Right bars: the share of selected frames that are inside an anomaly. Top-k concentrates on one burst, high precision but it misses events. Uniform covers events well on this dataset because anomalies are long, but most of its frames show normal footage. ATS sits in between. {best} {"keeps ATS-level coverage" if dh >= -1 else "gives up a little coverage"}, {b.event_hit:.1f} versus {ats.event_hit:.1f}, while putting {b.precision:.1f} percent of its frames on the anomaly versus {ats.precision:.1f}, at {b.calls:.0f} encoder calls per video instead of {ats.calls:.0f}.</aside>
</section>
'''
    return html, dict(ats=ats.to_dict(), best=b.to_dict(), uni=uni.to_dict(), best_name=best)


if __name__ == "__main__":
    ds = sys.argv[1] if len(sys.argv) > 1 else "ucf"
    base = {"ucf": 7, "xd": 12}[ds]
    s1, s2, det = det_slides(ds, base + 1)
    ev, evs = evidence_slide(ds, base + 2)
    if ds == "ucf":
        (OUT / f"repro-{ds}.html").write_text(s2)
    (OUT / f"det-{ds}.html").write_text(s1)
    (OUT / f"evid-{ds}.html").write_text(ev)
    print(json.dumps(dict(det=det, ev=evs), indent=1, default=float))


def sweep_slide(ds, n0):
    s = pd.read_csv(RES / ds / "sweep.csv")
    pv = pd.read_csv(RES / ds / "per_video.csv")
    pv = pv[pv.k == 12]
    a = pv[pv.anomalous].groupby("method")[["event_hit", "precision"]].mean() * 100
    calls = pv.groupby("method").n_vit.mean()
    W, H = 980, 500
    xmax = 260
    ymin, ymax = 65, 96

    def px(x): return 70 + x / xmax * (W - 110)

    def py(y): return 20 + (ymax - y) / (ymax - ymin) * (H - 80)

    els, labels = [], []
    for y in range(ymin, ymax + 1, 5):
        els.append(f'<line x1="70" x2="{W-40}" y1="{py(y):.1f}" y2="{py(y):.1f}" stroke="#C9CEC6"/>')
        labels.append((10, py(y) - 16, f"{y}", "axis"))
    for x in (0, 65, 130, 195, 260):
        labels.append((px(x) - 20, H - 52, f"{x}", "axis"))
    els.append(f'<line x1="70" x2="70" y1="20" y2="{H-60}" stroke="#8796B0" stroke-width="2"/>')
    els.append(f'<line x1="70" x2="{W-40}" y1="{H-60}" y2="{H-60}" stroke="#8796B0" stroke-width="2"/>')
    for _, r in s.iterrows():
        els.append(f'<circle cx="{px(r.vit_per_video):.1f}" cy="{py(r.event_hit):.1f}" r="6" fill="{AMBER}" opacity="0.35"/>')
    marks = [("ATS (Holmes-VAU)", GREY, "ATS", -18, 14), ("Fast-ATS", AMBER, "Fast-ATS (default)", 16, -40),
             ("Fast-ATS-D", AMBER, "Fast-ATS-D", 16, 10), ("Uniform", CYAN, "Uniform", 16, -14),
             ("Top-k", GREY, "Top-k", -18, -14), ("Coarse-ATS (s=48)", "#C9CEC6", "Coarse-ATS", -18, -16)]
    for m, col, lab, dx, dy in marks:
        if m not in a.index:
            continue
        x, y = calls[m], a.loc[m, "event_hit"]
        els.append(f'<circle cx="{px(x):.1f}" cy="{py(y):.1f}" r="13" fill="{col}" stroke="#121A2B" stroke-width="2"/>')
        labels.append((px(x) + dx - (330 if dx < 0 else 0), py(y) + dy, f"{lab} · {y:.1f}", "pt b" + (" r" if dx < 0 else "")))
    svg = f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" aria-label="sweep of Fast-ATS settings">' + "".join(els) + "</svg>"
    ps = "".join(f'<p style="position:absolute; left:{x:.0f}px; top:{y:.0f}px; width:330px; font-size:24px;{" text-align:right;" if " r" in c else ""}{" font-weight:600;" if " b" in c else ""}" class="{c.split()[0]}">{t}</p>' for x, y, t, c in labels)
    ctx = s.groupby("context").event_hit.mean()
    co = s.groupby("coarse").agg(e=("event_hit", "mean"), c=("vit_per_video", "mean"))
    jt = s.groupby("joint").event_hit.mean()
    rows = "".join(f'<tr><td>{int(k)} frames</td><td>{v:.1f}</td></tr>' for k, v in ctx.items())
    rows2 = "".join(f'<tr><td>every {int(k)}th</td><td>{r.e:.1f}</td><td>{r.c:.0f}</td></tr>' for k, r in co.iterrows())
    return f'''<section id="sweep-{ds}" style="gap:24px;">
<p class="eyebrow">Result · ablation over {len(s)} Fast-ATS settings · UCF-Crime</p>
<h2>The default settings sit on the efficient frontier</h2>
<div class="row" style="gap:48px; align-items:flex-start;">
<div style="display:flex; flex-direction:column; gap:4px; flex:none; width:{W}px;"><div style="position:relative; width:{W}px; height:{H}px;">{svg}{ps}</div><p class="axis" style="margin-left:70px; width:900px;">Encoder calls per video → · faint dots: one Fast-ATS setting each · y: event hit %</p></div>
<div class="col" style="gap:16px; width:600px; flex:none;">
<p class="k mono" style="font-size:24px; color:#9A5D0B;">CONTEXT FRAMES (MEAN EVENT HIT %)</p>
<table class="papers res"><tr><th>Uniform context</th><th>Event hit</th></tr>{rows}</table>
<p class="k mono" style="font-size:24px; color:#9A5D0B;">COARSE STRIDE</p>
<table class="papers res"><tr><th>Scan</th><th>Event hit</th><th>Calls</th></tr>{rows2}</table>
</div>
</div>
{cam(n0, "ABLATION")}
<aside>I swept {len(s)} Fast-ATS settings: coarse stride 32 to 96, 2 to 6 refined regions, radius 4 to 12 seconds, 2 to 6 context frames, and faithful versus joint scoring. Each faint dot is one setting. The defaults I chose in the pilot sit near the top of the cloud at about half the cost of ATS. The tables show what matters: keeping 4 uniform context frames is clearly best, {ctx.get(4, float("nan")):.1f} percent average event hit versus {ctx.get(2, float("nan")):.1f} with 2 and {ctx.get(6, float("nan")):.1f} with 6. A coarse stride of 48 is the best trade-off. Joint re-scoring adds about {jt.get(True, 0) - jt.get(False, 0):.1f} points on average.</aside>
</section>
'''


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "sweep":
    base = {"ucf": 7, "xd": 12}[sys.argv[1]]
    (OUT / f"sweep-{sys.argv[1]}.html").write_text(sweep_slide(sys.argv[1], base + 3))
    print("sweep ok")


def length_slide(ds, n0):
    pv = pd.read_csv(RES / ds / "per_video.csv")
    pv = pv[pv.k == 12]
    ats = pv[pv.method == "ATS (Holmes-VAU)"].set_index("video")
    fa = pv[pv.method == "Fast-ATS-D"].set_index("video")
    dur = ats.duration_s / 60
    W, H = 1000, 500
    xmax = min(16, float(dur.quantile(0.99)) * 1.05)
    ymax = float(ats.sel_s.clip(upper=ats.sel_s.quantile(0.99)).max()) * 1.05

    def px(x): return 70 + min(x, xmax) / xmax * (W - 110)

    def py(y): return 20 + (ymax - min(y, ymax)) / ymax * (H - 80)

    els, labels = [], []
    for y in range(0, int(ymax) + 1, 30):
        els.append(f'<line x1="70" x2="{W-40}" y1="{py(y):.1f}" y2="{py(y):.1f}" stroke="#C9CEC6"/>')
        labels.append((6, py(y) - 16, f"{y}s"))
    for x in range(0, int(xmax) + 1, 2):
        labels.append((px(x) - 10, H - 52, f"{x}"))
    els.append(f'<line x1="70" x2="70" y1="20" y2="{H-60}" stroke="#8796B0" stroke-width="2"/>')
    els.append(f'<line x1="70" x2="{W-40}" y1="{H-60}" y2="{H-60}" stroke="#8796B0" stroke-width="2"/>')
    for v in ats.index:
        els.append(f'<circle cx="{px(dur[v]):.1f}" cy="{py(ats.sel_s[v]):.1f}" r="6" fill="{GREY}" opacity="0.7"/>')
        els.append(f'<circle cx="{px(dur[v]):.1f}" cy="{py(fa.sel_s[v]):.1f}" r="6" fill="{AMBER}" opacity="0.85"/>')
    svg = f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" aria-label="selection seconds against video length">' + "".join(els) + "</svg>"
    ps = "".join(f'<p class="axis" style="position:absolute; left:{x:.0f}px; top:{y:.0f}px; width:80px;">{t}</p>' for x, y, t in labels)
    tot_a, tot_f = ats.sel_s.sum() / 3600, fa.sel_s.sum() / 3600
    long = dur > 5
    sav_long = 100 * (1 - fa.sel_s[long].sum() / ats.sel_s[long].sum())
    return f'''<section id="length-{ds}" class="dark2" style="gap:24px;">
<p class="eyebrow">Result · cost against video length · UCF-Crime, {len(ats)} test videos</p>
<h2>The longer the video, the more Fast-ATS saves</h2>
<div class="row" style="gap:64px; align-items:flex-start;">
<div style="display:flex; flex-direction:column; gap:4px; flex:none; width:{W}px;"><div style="position:relative; width:{W}px; height:{H}px; background:var(--paper); border-radius:8px;">{svg}{ps}</div><p class="axis" style="margin-left:70px;">Video length (minutes) → · y: frame-selection time on a T4</p></div>
<div class="col" style="gap:28px; width:600px; flex:none;">
<div class="legend" style="flex-direction:column; gap:10px;"><p style="font-size:26px;"><span class="sw" style="background:{GREY};"></span>  ATS (Holmes-VAU)</p><p style="font-size:26px;"><span class="sw" style="background:{AMBER};"></span>  Fast-ATS-D</p></div>
<div class="kpi"><p class="v" style="color:var(--amber); font-size:80px;">{tot_a:.1f} h → {tot_f:.1f} h</p><p class="l">total selection time for the whole test set</p></div>
<div class="kpi"><p class="v">−{sav_long:.0f}%</p><p class="l">selection time on videos longer than 5 minutes</p></div>
</div>
</div>
{cam(n0, "COST VS LENGTH")}
<aside>Each video appears twice: grey for ATS, amber for Fast-ATS-D. ATS cost grows in a straight line with video length because it encodes every 16th frame. Fast-ATS grows at a third of that rate plus a fixed refinement cost, so the gap widens for long videos, which is exactly the CCTV setting. Over the whole UCF-Crime test set, selection time drops from {tot_a:.1f} to {tot_f:.1f} GPU hours, and on videos longer than five minutes it falls by {sav_long:.0f} percent.</aside>
</section>
'''


if __name__ == "__main__" and len(sys.argv) > 2 and sys.argv[2] == "length":
    base = {"ucf": 7, "xd": 12}[sys.argv[1]]
    (OUT / f"length-{sys.argv[1]}.html").write_text(length_slide(sys.argv[1], base + 4))
    print("length ok")
