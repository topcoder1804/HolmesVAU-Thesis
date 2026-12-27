"""Measured end-to-end run time (GPU): from opening the video file to the finished answer, per sampler.

The replay in replay.py multiplies encoder calls by a mean per-frame time. Here nothing is replayed: every
video is decoded, encoded, scored, sampled and answered from scratch for each sampler, one at a time.
The samplers are the ones in samplers.py; they read features through `LazyFeats`, which decodes and encodes a
frame only when a sampler asks for it, so each sampler pays exactly for the frames it uses.

Timed per run: decode_s (decode + resize), encode_s (InternViT or CLIP), select_s (UR-DMU and the selection rule),
answer_s (re-reading the 12 frames + the language model), total_s (wall clock; includes opening the file).
Not timed: loading the models. Every video file is read once beforehand so that no sampler profits from the disk
cache, the sampler order rotates from video to video, and one warm-up video is run and thrown away.
`agree` is the share of the chosen frames that are also in the cached selections.json (a check on the replay).

Videos: a fixed random sample, stratified by length (under 1 min, 1-5 min, over 5 min) in both test sets.

  python time_pipeline.py --video-dirs <ucf> <xd> --out timing.jsonl          # resumable
  python time_pipeline.py --summarise timing.jsonl                            # tables, no GPU needed
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]

METHODS = ["Uniform", "ATS (Holmes-VAU)", "Fast-ATS-D", "AKS (CLIP)"]
BINS = [("under 1 min", 0, 60), ("1-5 min", 60, 300), ("over 5 min", 300, 1e9)]
PROMPT = "Detect and classify the anomaly events in the video."
STRIDE = 16


def length_bin(seconds):
    return next(b for b, lo, hi in BINS if lo <= seconds < hi)


def pick_videos(per_bin, seed=0):
    """The same videos on every machine: durations come from the committed replay results."""
    out = []
    for ds in ("ucf", "xd"):
        with open(ROOT / "research/results/c1" / ds / "per_video.csv") as f:
            dur = {r["video"]: float(r["duration_s"]) for r in csv.DictReader(f)}
        rng = np.random.default_rng(seed)
        for (b, _, _), n in zip(BINS, per_bin):
            pool = sorted(v for v, s in dur.items() if length_bin(s) == b)
            out += [dict(video=v, dataset=ds, bin=b, duration_s=dur[v])
                    for v in rng.permutation(pool)[:n].tolist()]
    return sorted(out, key=lambda r: r["duration_s"])


# ----------------------------------------------------------------- online pipeline
class Clock:
    def __init__(self, sync):
        self.sync, self.t = sync, {"decode_s": 0.0, "encode_s": 0.0}

    def add(self, name, t0):
        self.sync()
        self.t[name] += time.perf_counter() - t0


class LazyFeats:
    """Looks like the cached feature array, but computes rows on first access."""

    def __init__(self, video, encode):
        self.v, self.encode, self.rows = video, encode, {}

    def __getitem__(self, pos):
        pos = np.arange(len(self.v.grid))[pos]
        new = [int(p) for p in pos if int(p) not in self.rows]
        for i in range(0, len(new), self.v.batch):
            part = new[i:i + self.v.batch]
            for p, r in zip(part, self.encode(self.v.vr, self.v.grid[part].tolist(), self.v.clock)):
                self.rows[p] = r
        return np.stack([self.rows[int(p)] for p in pos])


class OnlineVideo:
    def __init__(self, path, name, encode, clock, batch):
        from decord import VideoReader, cpu
        self.vr = VideoReader(str(path), ctx=cpu(0), num_threads=2)  # 2 threads, as in extract_features.py
        self.name, self.clock, self.batch = name, clock, batch
        self.n, self.fps, self.stride = len(self.vr), float(self.vr.get_avg_fps()), STRIDE
        self.grid = np.arange(0, self.n, STRIDE)
        self.feats = LazyFeats(self, encode)

    def dense_scores(self, scorer):
        return scorer(self.feats[:])


class Pipeline:
    def __init__(self, a):
        import torch
        import samplers as S
        from generate_explanations import InternVL, DEV, sync
        from extract_features import patch_sdpa
        from holmesvau.internvl_utils import build_transform
        self.S, self.torch, self.dev, self.sync, self.batch = S, torch, DEV, sync, a.batch
        self.dtype = torch.float32 if DEV == "cpu" else (
            torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16)
        self.vlm = InternVL(a.model_path, self.dtype)
        self.vision = self.vlm.model.vision_model
        patch_sdpa(self.vision)
        self.transform = build_transform(448)

        class GpuScorer(S.Scorer):
            @torch.no_grad()
            def __call__(s, feats):
                x = torch.from_numpy(np.asarray(feats, np.float32)).unsqueeze(0)
                try:
                    y = s.model(x.to(DEV))
                except torch.cuda.OutOfMemoryError:  # attention over every frame of an hour-long video
                    torch.cuda.empty_cache()
                    y = s.model.cpu()(x)
                    s.model.to(DEV)
                return y["anomaly_scores"][0].cpu().numpy().astype(np.float64)

        self.scorer = GpuScorer(a.scorer)
        self.scorer.model.to(DEV)
        if "AKS (CLIP)" in a.methods:
            from transformers import CLIPModel, CLIPProcessor
            from extract_clip import prompts, _vec
            self._vec = _vec
            self.clip = CLIPModel.from_pretrained(a.clip_model, torch_dtype=self.dtype).to(DEV).eval()
            self.proc = CLIPProcessor.from_pretrained(a.clip_model)
            texts, normal = prompts()
            self.normal = np.array(normal)
            with torch.no_grad():
                tok = self.proc(text=texts, return_tensors="pt", padding=True).to(DEV)
                self.temb = torch.nn.functional.normalize(_vec(self.clip.get_text_features(**tok)).float(), dim=-1)

    def enc_vit(self, vr, frames, clock):
        from PIL import Image
        torch, t0 = self.torch, time.perf_counter()
        px = torch.stack([self.transform(Image.fromarray(f).convert("RGB").resize((448, 448)))
                          for f in vr.get_batch(frames).asnumpy()])
        clock.add("decode_s", t0)
        t0 = time.perf_counter()

        def run(dtype):
            return self.vision(pixel_values=px.to(self.dev, dtype), output_hidden_states=False,
                               return_dict=True).last_hidden_state[:, 0, :].float()
        with torch.no_grad():
            e = run(self.dtype)
            if not torch.isfinite(e).all():  # fp16 overflow: redo this batch in fp32
                self.vision.float()
                e = run(torch.float32)
                self.vision.to(self.dtype)
        e = e.cpu().numpy()
        clock.add("encode_s", t0)
        return e

    def enc_clip(self, vr, frames, clock):
        from PIL import Image
        torch, t0 = self.torch, time.perf_counter()
        px = self.proc(images=[Image.fromarray(f) for f in vr.get_batch(frames).asnumpy()],
                       return_tensors="pt")["pixel_values"]
        clock.add("decode_s", t0)
        t0 = time.perf_counter()
        with torch.no_grad():
            e = self._vec(self.clip.get_image_features(pixel_values=px.to(self.dev, self.dtype))).float()
            sim = (torch.nn.functional.normalize(e, dim=-1) @ self.temb.T).cpu().numpy()
        clock.add("encode_s", t0)
        return sim

    def run(self, path, name, method, k=12):
        S, clock = self.S, Clock(self.sync)
        self.sync()
        t0 = time.perf_counter()
        v = OnlineVideo(path, name, self.enc_clip if method == "AKS (CLIP)" else self.enc_vit, clock, self.batch)
        t1 = time.perf_counter()
        if method == "Uniform":
            sel, _ = S.s_uniform(v, k)
        elif method == "ATS (Holmes-VAU)":
            sel, _ = S.s_ats(v, k, self.scorer)
        elif method == "Fast-ATS-D":
            sel, _ = S.s_fast_ats_d(v, k, self.scorer)
        elif method == "AKS (CLIP)":
            sim = v.feats[:].astype(np.float64)
            rel = sim[:, ~self.normal].max(1) - sim[:, self.normal].max(1)
            sel, _ = S.s_aks(v, k, relevance=rel, thr=0.4, depth=3)  # settings of replay.py
        else:
            raise ValueError(method)
        self.sync()
        t2 = time.perf_counter()
        text = self.vlm.answer(v.vr, [int(i) for i in sel], PROMPT, 96)
        self.sync()
        t3 = time.perf_counter()
        c = clock.t
        return dict(frames=[int(i) for i in sel], n_encoded=len(v.feats.rows), response=text, open_s=t1 - t0, **c,
                    select_s=(t2 - t1) - c["decode_s"] - c["encode_s"], answer_s=t3 - t2, total_s=t3 - t0)


def measure(a):
    paths = {p.stem: p for d in a.video_dirs for p in Path(d).glob("*.mp4")}
    if a.any_videos:  # smoke test on arbitrary files
        videos = [dict(video=n, dataset="any", bin="under 1 min", duration_s=0) for n in sorted(paths)]
    else:
        videos = pick_videos(a.per_bin)
    missing = [v["video"] for v in videos if v["video"] not in paths]
    if missing:
        print("WARNING: missing videos are skipped:", missing)
        videos = [v for v in videos if v["video"] in paths]
    if a.limit:
        videos = videos[:a.limit]
    if not videos:
        raise SystemExit("no videos to time")
    cached = {}
    for ds in ("ucf", "xd"):
        cached.update(json.load(open(ROOT / "research/results/c1" / ds / "selections.json")))
    out = Path(a.out)
    done = {(r["video"], r["method"], r["rep"]) for r in map(json.loads, open(out))} if out.exists() else set()
    print(f"{len(videos)} videos x {len(a.methods)} samplers x {a.repeats} repeat(s); {len(done)} runs already done")
    pipe = Pipeline(a)
    for m in a.methods:  # warm-up: kernels, allocator, tokenizer
        pipe.run(paths[videos[0]["video"]], videos[0]["video"], m)
    gpu = pipe.torch.cuda.get_device_name(0) if pipe.dev == "cuda" else "cpu"
    t_all, f = time.perf_counter(), open(out, "a")
    for i, v in enumerate(videos):
        p = paths[v["video"]]
        with open(p, "rb") as fh:  # bring the file into the disk cache for everyone
            while fh.read(1 << 24):
                pass
        for rep in range(a.repeats):
            shift = (i + rep) % len(a.methods)
            for m in a.methods[shift:] + a.methods[:shift]:
                if (v["video"], m, rep) in done:
                    continue
                if a.deadline_min and (time.perf_counter() - t_all) / 60 > a.deadline_min:
                    print("deadline reached; re-run to resume")
                    return
                try:
                    r = pipe.run(p, v["video"], m)
                except Exception as exc:  # leave this run out; a re-run tries it again
                    print("ERROR", v["video"], m, repr(exc)[:300], flush=True)
                    continue
                ref = cached.get(v["video"], {}).get(m)
                r["agree"] = len(set(r["frames"]) & set(ref)) / len(ref) if ref else None
                r = {k: round(x, 4) if isinstance(x, float) else x for k, x in r.items()}
                f.write(json.dumps({**v, "method": m, "rep": rep, "gpu": gpu, **r}) + "\n")
                f.flush()
        print(f"[{i + 1}/{len(videos)}] {v['video']} {v['duration_s']:.0f}s, "
              f"elapsed {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)


# ----------------------------------------------------------------- tables
def summarise(path, n_boot=5000):
    import pandas as pd
    df = pd.read_json(path, lines=True)
    ms = [m for m in METHODS if m in set(df.method)]
    parts = ["open_s", "decode_s", "encode_s", "select_s", "answer_s", "total_s"]
    df = df.groupby(["dataset", "bin", "video", "method"])[parts + ["n_encoded", "agree"]].mean().reset_index()
    n = df.groupby(["dataset", "video"]).method.nunique()
    keep = set(n[n == len(ms)].index)
    if len(keep) < len(n):
        print(f"{len(n) - len(keep)} video(s) without all samplers are left out")
    df = df[[x in keep for x in zip(df.dataset, df.video)]]
    rows, saved = [], []
    rng = np.random.default_rng(0)
    for ds, gd in df.groupby("dataset"):
        for b, _, _ in BINS:
            g = gd[gd.bin == b]
            if g.empty:
                continue
            mean = g.groupby("method")[parts + ["n_encoded", "agree"]].mean()
            for m in ms:
                rows.append(dict(dataset=ds, length=b, videos=g.video.nunique(), method=m, **mean.loc[m].round(3)))
            p = g.pivot(index="video", columns="method", values="total_s")
            for base in ("ATS (Holmes-VAU)", "AKS (CLIP)"):
                if base not in p or "Fast-ATS-D" not in p:
                    continue
                x, y = p["Fast-ATS-D"].to_numpy(), p[base].to_numpy()
                ix = rng.integers(0, len(x), (n_boot, len(x)))
                boot = 100 * (1 - x[ix].mean(1) / y[ix].mean(1))
                saved.append(dict(dataset=ds, length=b, videos=len(x), baseline=base, fast_ats_d_s=x.mean().round(2),
                                  baseline_s=y.mean().round(2), saved_pct=round(100 * (1 - x.mean() / y.mean()), 1),
                                  median_saved_pct=round(float(np.median(100 * (1 - x / y))), 1),
                                  lo=np.percentile(boot, 2.5).round(1), hi=np.percentile(boot, 97.5).round(1)))
    t, s = pd.DataFrame(rows), pd.DataFrame(saved)
    stem = str(Path(path).with_suffix(""))
    t.to_csv(stem + "_stages.csv", index=False)
    s.to_csv(stem + "_saved.csv", index=False)
    print("Mean seconds per video, by stage\n" + t.to_string(index=False))
    print("\nTotal time saved by Fast-ATS-D (%, 95% bootstrap CI; negative = slower)\n" + s.to_string(index=False))
    # test-set average: length groups weighted by how common they are in the full test set
    for ds in sorted(set(df.dataset) & {"ucf", "xd"}):
        with open(ROOT / "research/results/c1" / ds / "per_video.csv") as f:
            bins = [length_bin(x) for x in {r["video"]: float(r["duration_s"]) for r in csv.DictReader(f)}.values()]
        g = t[t.dataset == ds]
        w = {b: bins.count(b) / len(bins) for b in set(g.length)}
        if len(w) == len(BINS):
            avg = {m: sum(w[r.length] * r.total_s for r in g[g.method == m].itertuples()) for m in ms}
            print(f"\n{ds}: length-weighted mean seconds per video:", {m: round(x, 1) for m, x in avg.items()})
    return t, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summarise", default="", help="print tables for this timing file and exit")
    ap.add_argument("--list", action="store_true", help="print the sampled videos and exit")
    ap.add_argument("--video-dirs", nargs="+", default=[])
    ap.add_argument("--out", default="timing.jsonl")
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--per-bin", type=int, nargs=3, default=[8, 9, 8], help="videos per length group and dataset")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--model-path", default="./ckpts/HolmesVAU-2B")
    ap.add_argument("--clip-model", default="openai/clip-vit-base-patch16")
    ap.add_argument("--scorer", default=str(ROOT / "holmesvau/ATS/anomaly_scorer.pth"))
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--any-videos", action="store_true", help="smoke test: time every .mp4 in --video-dirs")
    ap.add_argument("--deadline-min", type=float, default=0)
    a = ap.parse_args()
    if a.summarise:
        summarise(a.summarise)
    elif a.list:
        for v in pick_videos(a.per_bin):
            print(v["dataset"], v["bin"], round(v["duration_s"]), v["video"])
    else:
        measure(a)


if __name__ == "__main__":
    main()
