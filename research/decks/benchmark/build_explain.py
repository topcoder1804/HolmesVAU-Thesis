"""Explanation-quality slide from eval_explanations.py output (numbers never typed by hand).
usage: python build_explain.py <responses.jsonl> <eval_dir>
Cost column = mean encoder calls (k=12) over the same videos, read from replay per_video.csv."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT.parents[1] / "results" / "benchmark"
resp, ev = sys.argv[1], Path(sys.argv[2])
df = pd.read_json(resp, lines=True)
DSN = {"ucf-crime": ("ucf", "UCF-Crime"), "xd-violence": ("xd", "XD-Violence")}
per_ds = df.groupby("dataset").video.nunique().to_dict()
scope = " + ".join(f"{n} {DSN[d][1]}" for d, n in sorted(per_ds.items()))
n_vid = df.video.nunique()

# encoder calls per video for exactly these videos
pv = pd.concat([pd.read_csv(RES / DSN[d][0] / "per_video.csv").assign(dataset=d) for d in per_ds])
pv = pv[(pv.k == 12) & pv.video.isin(set(df.video))]
CALLS = pv.groupby("method").n_vit.mean().to_dict()

j = pd.read_csv(ev / "judgement.csv"); j = j[j.dataset == "all"].set_index("method")
d = pd.read_csv(ev / "description.csv"); d = d[d.dataset == "all"].set_index("method")
ORDER = ["Uniform", "Top-k", "ATS (Holmes-VAU)", "Fast-ATS", "Fast-ATS-D"]
OURS = {"Fast-ATS", "Fast-ATS-D"}
cols = [("Judgement acc.", lambda m: 100 * j.binary_acc[m], "{:.1f}"),
        ("Category acc.", lambda m: 100 * j.category_acc[m], "{:.1f}"),
        ("BLEU-4", lambda m: 100 * d.BLEU4[m], "{:.2f}"),
        ("METEOR", lambda m: 100 * d.METEOR[m], "{:.2f}"),
        ("ROUGE-L", lambda m: 100 * d.ROUGE_L[m], "{:.2f}"),
        ("CIDEr", lambda m: 100 * d.CIDEr[m], "{:.2f}")]
ms = [m for m in ORDER if m in j.index and m in d.index]
best = {c: max(f(m) for m in ms) for c, f, _ in cols}
rows = []
for m in ms:
    tds = []
    for c, f, fmt in cols:
        v = f(m)
        tds.append(f'<td style="{"font-weight:700; color:#9A5D0B;" if abs(v - best[c]) < 1e-9 else ""}">{fmt.format(v)}</td>')
    name = f'<b style="color:#9A5D0B;">{m}</b>' if m in OURS else m
    rows.append(f'<tr><td>{name}</td>{"".join(tds)}<td>{CALLS.get(m, 0):.0f}</td></tr>')
head = "".join(f'<th>{c}</th>' for c, _, _ in cols)

# paired bootstrap, Fast-ATS-D minus ATS, over videos
fd, ats = "Fast-ATS-D", "ATS (Holmes-VAU)"
jr = pd.read_csv(ev / "judgement_rows.csv")
rng = np.random.default_rng(0)


def paired(col, sub):
    p = sub.pivot_table(index="video", columns="method", values=col).dropna(subset=[fd, ats])
    x = (p[fd] - p[ats]).values
    bs = [rng.choice(x, len(x)).mean() for _ in range(5000)]
    lo, hi = np.percentile(bs, [2.5, 97.5]) * 100
    return x.mean() * 100, lo, hi, int((x > 0).sum()), int((x < 0).sum()), len(x)


cat = paired("category_correct", jr[jr.anomalous])
per = {dn: paired("category_correct", jr[jr.anomalous & (jr.dataset == dn)]) for dn in sorted(per_ds)}
per_txt = "; ".join(f"{DSN[dn][1]} {v[0]:+.1f} (CI {v[1]:+.1f} to {v[2]:+.1f})" for dn, v in per.items())
jud = paired("binary_correct", jr)
cid_d = 100 * (d.CIDEr[fd] - d.CIDEr[ats])
prelim = n_vid < 120
sig = cat[1] > 0
pill = ('<span class="mono" style="font-size:22px; color:#9A5D0B; border:2px solid #E9A23B; border-radius:4px; '
        'padding:1px 10px; margin-left:16px; vertical-align:middle;">PRELIMINARY</span>') if prelim else ""
html = f'''<section id="explain" style="gap:22px;">
<p class="eyebrow">Result · explanation quality · {scope} videos</p>
<h2>Same explanation model, different 12 frames: does the answer change?{pill}</h2>
<table class="papers res" style="font-size:25px;">
<tr><th style="width:22%">Sampler</th>{head}<th>Calls / video</th></tr>
{"".join(rows)}
</table>
<div class="implication"><p class="tag">READING IT</p><p>Fast-ATS-D vs ATS at {CALLS.get(fd, 0):.0f} instead of {CALLS.get(ats, 0):.0f} calls/video: category accuracy {cat[0]:+.1f} pts (95% CI {cat[1]:+.1f} to {cat[2]:+.1f}{", not significant" if cat[1] <= 0 else ""}; by dataset: {per_txt}), judgement {jud[0]:+.1f}, CIDEr {cid_d:+.1f}. Answers are as accurate at about half the cost (CIDEr is lower); a clear quality gain is not shown.</p></div>
<p class="small soft">HolmesVAU-2B (fp16, greedy), HIVAU-70k video-level questions, same {n_vid} videos for every sampler. Text metrics ×100; best in amber; CI = paired bootstrap.</p>
<div class="cam"><span><span class="rec">● REC</span>  CAM-00  EXPLANATIONS</span><span>00</span></div>
<aside>The last question is whether the frames change what the model says. I ran HolmesVAU-2B on the HIVAU-70k video-level questions for {scope} test videos, once per sampler, with the same prompt and greedy decoding, so only the 12 frames differ. Judgement accuracy is whether the model correctly says anomalous or normal; category accuracy is whether it names the right anomaly type; the rest are the text-overlap metrics the paper uses. Fast-ATS-D names the right category {cat[0]:.1f} points more often than the original ATS{", and the bootstrap interval excludes zero" if sig else ", but the interval still includes zero"}, while needing about {100 * (1 - CALLS.get(fd, 0) / max(CALLS.get(ats, 1), 1)):.0f} percent fewer encoder calls. CIDEr moves {"down" if cid_d < 0 else "up"} by {abs(cid_d):.1f}; text-overlap metrics reward wording, so I treat category accuracy as the more meaningful number.{" With this few videos the result is preliminary." if prelim else ""}</aside>
</section>
'''
(ROOT / "project" / "slides" / "explain.html").write_text(html)
print(f"videos {n_vid} ({scope}); category {cat}; judgement {jud}; CIDEr {cid_d:+.2f}; calls", {k: round(v) for k, v in CALLS.items() if k in ms})
