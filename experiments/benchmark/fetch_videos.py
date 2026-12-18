"""Fetch only the test videos that have HIVAU-70k video-level instructions.

The explanation stage needs 60 UCF-Crime and 90 XD-Violence videos, not the
whole test sets. UCF-Crime videos sit inside multi-GB zips; HfFileSystem gives
random access, so zipfile reads the central directory plus the wanted members
only (a few hundred MB instead of ~30 GB).

Usage:
  python experiments/benchmark/fetch_videos.py --dataset ucf --out /kaggle/temp/videos/ucf
  python experiments/benchmark/fetch_videos.py --dataset xd  --out /kaggle/temp/videos/xd
"""

import argparse
import json
import os
import shutil
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import HfFileSystem, hf_hub_download

UCF_REPO = "jinmang2/ucf_crime"
XD_REPO = "jherng/xd-violence"
UCF_ZIPS = ["Anomaly-Videos-Part-1.zip", "Anomaly-Videos-Part-2.zip", "Anomaly-Videos-Part-3.zip",
            "Anomaly-Videos-Part-4.zip", "Testing_Normal_Videos.zip"]
DS_NAME = {"ucf": "ucf-crime", "xd": "xd-violence"}


def wanted_stems(instructions, dataset, tasks=("judgement", "description")):
    stems = set()
    for line in open(instructions):
        x = json.loads(line)
        if x["type"] == "video" and x["task"] in tasks and x["video"].split("/")[0] == DS_NAME[dataset]:
            stems.add(Path(x["video"]).stem)
    return stems


def fetch_ucf(stems, out):
    import time
    todo = {s for s in stems if not (out / f"{s}.mp4").exists()}
    for attempt in range(6):
        try:
            _fetch_ucf(todo, out)
            break
        except Exception as exc:  # noqa: BLE001  (HTTP 429 rate limit, dropped connection)
            wait = min(300, 15 * 2 ** attempt)
            print(f"ucf fetch error ({str(exc)[:80]}); retry in {wait}s", flush=True)
            time.sleep(wait)
    return todo


def _fetch_ucf(todo, out):
    fs = HfFileSystem()
    for z in UCF_ZIPS:
        if not todo:
            break
        with fs.open(f"datasets/{UCF_REPO}/{z}", "rb", block_size=2 ** 22) as f:
            zf = zipfile.ZipFile(f)
            for m in zf.namelist():
                stem = Path(m).stem
                if m.endswith(".mp4") and stem in todo:
                    tmp = out / f".{stem}.part"
                    with zf.open(m) as src, open(tmp, "wb") as dst:
                        shutil.copyfileobj(src, dst, 2 ** 22)
                    tmp.rename(out / f"{stem}.mp4")
                    todo.discard(stem)
                    print("ucf", stem, flush=True)


def fetch_xd(stems, out, workers=8):
    tmp = out.parent / "_hf_xd"

    def get(stem):
        dst = out / f"{stem}.mp4"
        if dst.exists() and dst.stat().st_size > 0:
            return None
        import time
        for attempt in range(6):
            if attempt:
                time.sleep(min(300, 15 * 2 ** attempt))
            try:
                f = hf_hub_download(XD_REPO, f"data/video/test_videos/{stem}.mp4", repo_type="dataset",
                                    local_dir=tmp, force_download=attempt > 0)
                shutil.move(f, dst)
                return None
            except Exception as exc:  # noqa: BLE001
                err = str(exc)[:120]
        return stem + " " + err

    with ThreadPoolExecutor(workers) as ex:
        failed = [r for r in ex.map(get, sorted(stems)) if r]
    return failed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ucf", "xd"], required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--instructions", default="HIVAU-70k/instruction/merge_instruction_test_final.jsonl")
    ap.add_argument("--list", default="", help="annotation/list file whose first column names the videos "
                                               "(e.g. the whole test set) instead of the HIVAU-70k subset")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.list:
        stems = {Path(l.split()[0]).stem for l in open(a.list) if l.strip()}
    else:
        stems = wanted_stems(a.instructions, a.dataset)
    print(f"{a.dataset}: {len(stems)} videos wanted")
    missing = (fetch_ucf if a.dataset == "ucf" else fetch_xd)(stems, out)
    have = len(list(out.glob("*.mp4")))
    print(f"{a.dataset}: {have} on disk; missing {len(missing)}", sorted(missing)[:10])
