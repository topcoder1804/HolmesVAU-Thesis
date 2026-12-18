"""Empirical check of the two Fast-ATS propositions on cached features (C4).

Prop. 1 (cost): c <= ceil(N/48) + R * (floor(2r/16) + 1 - floor(2r/48)),  r = int(radius * fps) frames.
Prop. 2 (refinement): for an annotated event e containing a coarse frame, let f* be its best coarse frame.
  (i)  if fewer than R coarse frames outside e score higher than f*, some peak lies within r of f*;
  (ii) if moreover none of those lies within r of f* and |e| <= r, every stride-16 frame of e is encoded.
The script verifies that the implications always hold and reports how often their premises hold.

usage: python check_propositions.py --dataset ucf --features <dir> --gt <file> --out <dir>
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import replay as R
import samplers as S

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["ucf", "xd"], required=True)
ap.add_argument("--features", required=True)
ap.add_argument("--gt", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--ckpt", default=str(Path(__file__).resolve().parents[2] / "holmesvau/ATS/anomaly_scorer.pth"))
a = ap.parse_args()
COARSE, REG, RAD = 48, 4, 8.0

gt = R.load_gt(a.gt, a.dataset)
files = sorted(Path(a.features).glob("*.npz"))
for p in files:
    if p.stem not in gt and "_label_A" in p.stem:
        gt[p.stem] = []
sc = S.Scorer(a.ckpt)
cost_rows, ev_rows = [], []
for p in files:
    if p.stem not in gt:
        continue
    v = S.Video(p)
    info = {}
    _, n_vit = S.s_fast_ats(v, 12, sc, coarse=COARSE, regions=REG, radius=RAD, context=4, joint=True, info=info)
    r = int(RAD * v.fps)
    n_coarse = math.ceil(v.n / COARSE)
    bound = n_coarse + REG * (2 * r // 16 + 1 - 2 * r // COARSE)
    loose = n_coarse + REG * (2 * r / 16 + 1)
    cost_rows.append(dict(video=v.name, n_frames=v.n, fps=v.fps, n_vit=n_vit, n_dense=len(v.grid),
                          n_coarse=n_coarse, bound=bound, loose_bound=loose, holds=n_vit <= bound))
    cpos = np.arange(0, len(v.grid), COARSE // v.stride)
    cf, cs = v.grid[cpos], sc(v.feats[cpos])
    centers = np.array(info["centers"])
    encoded = set(v.grid[info["scored_pos"]].tolist())
    for s, e in gt[v.name]:
        inside = (cf >= s) & (cf <= e)
        if not inside.any():
            ev_rows.append(dict(video=v.name, start=s, end=e, has_coarse=False))
            continue
        i = np.flatnonzero(inside)[np.argmax(cs[inside])]
        fstar, sstar = int(cf[i]), cs[i]
        higher_out = cf[(~inside) & (cs > sstar)]
        prem1 = len(higher_out) < REG
        near = bool(len(centers)) and bool((np.abs(centers - fstar) < r).any() or (centers == fstar).any())
        prem2 = prem1 and not (np.abs(higher_out - fstar) < r).any() and (e - s) <= r
        g_in = v.grid[(v.grid >= s) & (v.grid <= e)]
        all_enc = all(int(g) in encoded for g in g_in)
        ev_rows.append(dict(video=v.name, start=s, end=e, len_s=(e - s) / v.fps, has_coarse=True,
                            premise_i=prem1, peak_within_r=near, premise_ii=prem2, all_dense_encoded=all_enc,
                            frac_dense_encoded=float(np.mean([int(g) in encoded for g in g_in])) if len(g_in) else 1.0))

out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
c, ev = pd.DataFrame(cost_rows), pd.DataFrame(ev_rows)
c.to_csv(out / f"cost_{a.dataset}.csv", index=False)
ev.to_csv(out / f"refine_{a.dataset}.csv", index=False)
h = ev[ev.has_coarse]
res = dict(
    dataset=a.dataset, videos=len(c), bound_violations=int((~c.holds).sum()),
    mean_cost=c.n_vit.mean(), mean_bound=c.bound.mean(), mean_dense=c.n_dense.mean(),
    max_cost_over_bound=float((c.n_vit / c.bound).max()),
    refinement_term_bound=sorted(set((c.bound - c.n_coarse).tolist())),
    events=len(ev), events_with_coarse_frame=len(h),
    premise_i=float(h.premise_i.mean()), i_violations=int((h.premise_i & ~h.peak_within_r).sum()),
    premise_ii=float(h.premise_ii.mean()), ii_violations=int((h.premise_ii & ~h.all_dense_encoded).sum()),
    peak_within_r_all=float(h.peak_within_r.mean()),
    mean_frac_dense_encoded=float(h.frac_dense_encoded.mean()),
)
(out / f"summary_{a.dataset}.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float))
