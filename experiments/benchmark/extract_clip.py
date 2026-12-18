"""Stage 1b (GPU): CLIP image features and anomaly-prompt similarities on the same dense grid.

Used by the query-free external baselines in replay.py (`--clip <out>`):
  AKS (CLIP)               adaptive keyframe sampling on CLIP relevance (no InternViT calls)
  Cascade (CLIP->UR-DMU)   CLIP picks windows, InternViT + UR-DMU score only those frames

Frames 0, s, 2s, ... are decoded exactly as in extract_features.py, so grid indices match the
InternViT cache (replay.py asserts this). Relevance of a frame = max cosine similarity to the
anomaly prompts minus max similarity to the normal prompts; the raw similarities are stored so the
scoring rule can change without re-extraction.

Output per video: <out>/<video_stem>.npz with
  emb   float16 [T, D]   L2-normalised CLIP image embeddings
  sim   float16 [T, P]   cosine similarity to each prompt in _prompts.json
  idx   int32   [T]      frame indices
  fps, n_frames, decode_s, clip_s
"""

import argparse
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch
from decord import VideoReader, cpu
from PIL import Image

CLASSES = ["abuse", "arrest", "arson", "assault", "burglary", "an explosion", "fighting", "a road accident",
           "a robbery", "a shooting", "shoplifting", "stealing", "vandalism", "a riot", "a car accident"]
TEMPLATES = ["a CCTV video frame showing {}.", "a photo of {}."]
NORMAL = ["a CCTV video frame of an ordinary scene where nothing unusual happens.",
          "a photo of people walking normally.", "a photo of normal traffic on a street."]


def prompts():
    p = [t.format(c) for c in CLASSES for t in TEMPLATES]
    return p + NORMAL, [False] * len(p) + [True] * len(NORMAL)


def _vec(x):
    """get_*_features returns a tensor in transformers 4.x and an output object (projected
    embedding in pooler_output) in 5.x."""
    return x if torch.is_tensor(x) else x.pooler_output


def decode_worker(videos, stride, batch, q):
    for path in videos:
        try:
            t0 = time.perf_counter()
            vr = VideoReader(str(path), ctx=cpu(0), num_threads=2)
            n, fps = len(vr), float(vr.get_avg_fps())
            idx = list(range(0, n, stride))
            q.put(("start", path, None))
            dec = 0.0
            for i in range(0, len(idx), batch):
                t1 = time.perf_counter()
                frames = [Image.fromarray(f) for f in vr.get_batch(idx[i:i + batch]).asnumpy()]
                dec += time.perf_counter() - t1
                q.put(("chunk", path, frames))
            q.put(("end", path, (idx, n, fps, dec)))
        except Exception as exc:  # corrupted video: record and continue
            q.put(("error", path, str(exc)))
    q.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="openai/clip-vit-base-patch16")
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--list", default="", help="optional txt whose first column names the videos to keep")
    ap.add_argument("--shard", default="0/1", help="k/n: every n-th video starting at k (one per GPU)")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    from transformers import CLIPModel, CLIPProcessor

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    videos = sorted(Path(a.video_dir).glob("*.mp4"))
    if a.list:
        keep = {Path(l.split()[0]).stem for l in open(a.list) if l.strip()}
        videos = [v for v in videos if v.stem in keep]
    k, n_sh = (int(x) for x in a.shard.split("/"))
    videos = [v for v in videos[k::n_sh] if not (out / f"{v.stem}.npz").exists()]
    if a.limit:
        videos = videos[: a.limit]
    print(f"{len(videos)} videos to process -> {out}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = CLIPModel.from_pretrained(a.model, torch_dtype=dtype).to(device).eval()
    proc = CLIPProcessor.from_pretrained(a.model)

    texts, normal = prompts()
    with torch.no_grad():
        tok = proc(text=texts, return_tensors="pt", padding=True).to(device)
        temb = torch.nn.functional.normalize(_vec(model.get_text_features(**tok)).float(), dim=-1)
    (out / "_prompts.json").write_text(json.dumps({"model": a.model, "prompts": texts, "normal": normal}, indent=1))

    q = queue.Queue(maxsize=3)
    threading.Thread(target=decode_worker, args=(videos, a.stride, a.batch, q), daemon=True).start()
    log = open(out / f"_log{k}.jsonl", "a")
    done, t_start, embs, clip_s = 0, time.perf_counter(), [], 0.0
    while True:
        item = q.get()
        if item is None:
            break
        kind, path, payload = item
        if kind == "start":
            embs, clip_s = [], 0.0
        elif kind == "chunk":
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                px = proc(images=payload, return_tensors="pt")["pixel_values"].to(device, dtype)
                e = torch.nn.functional.normalize(_vec(model.get_image_features(pixel_values=px)).float(), dim=-1)
                embs.append(e)
            if device.type == "cuda":
                torch.cuda.synchronize()
            clip_s += time.perf_counter() - t0
        elif kind == "error":
            log.write(json.dumps({"video": path.name, "error": payload}) + "\n")
            log.flush()
            print("ERROR", path.name, payload)
        else:
            idx, n, fps, decode_s = payload
            e = torch.cat(embs)
            sim = (e @ temb.T).cpu().numpy()
            np.savez(out / f"{path.stem}.npz", emb=e.cpu().numpy().astype(np.float16),
                     sim=sim.astype(np.float16), idx=np.asarray(idx, np.int32),
                     fps=fps, n_frames=n, decode_s=decode_s, clip_s=clip_s)
            log.write(json.dumps({"video": path.name, "T": len(idx), "decode_s": round(decode_s, 3),
                                  "clip_s": round(clip_s, 3)}) + "\n")
            log.flush()
            done += 1
            print(f"[{done}/{len(videos)}] {path.name} T={len(idx)} clip={clip_s:.1f}s dec={decode_s:.1f}s "
                  f"elapsed={(time.perf_counter() - t_start) / 60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
