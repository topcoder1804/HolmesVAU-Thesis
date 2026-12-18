"""Builds HolmesVAU_Kaggle_C1.ipynb (run: python experiments/benchmark/make_kaggle_c1_notebook.py).

C1 = external baselines. This run produces, on Kaggle's 2xT4:
  * CLIP relevance on the dense stride-16 grid for all UCF-Crime (290) and XD-Violence (800) test videos
    (extract_clip.py) -> used locally by replay.py --clip for AKS (CLIP) and the CLIP->UR-DMU cascade;
  * HolmesVAU-2B explanations for the AKS (UR-DMU) selections committed in experiments/benchmark/selections/,
    scored together with the earlier five samplers.
The InternViT feature caches stay local, so the CLIP baselines are replayed on the laptop afterwards.
"""

import json
from pathlib import Path

W = "/kaggle/working"
T = "/tmp/hv"
PY = f"{T}/env/bin/python"

cells = [
    ("md", """# Holmes-VAU benchmark, C1: external baselines (Kaggle)

**Settings (right panel):** Accelerator **GPU T4 x2**, Internet **On**, secret **HF_TOKEN** (Add-ons → Secrets).
Run with **Save Version → Save & Run All (Commit)**; everything under `/kaggle/working` is kept.

Stages (about 3 h on 2×T4):
1. Environment and HolmesVAU-2B checkpoint
2. All UCF-Crime and XD-Violence test videos (about 25 GB in `/tmp`)
3. CLIP ViT-B/16 relevance on the stride-16 grid, both datasets, one shard per GPU
4. HolmesVAU-2B explanations for **AKS (UR-DMU)** on the 150 HIVAU-70k test videos, then scoring with the earlier answers
5. Zip

**Resume:** every stage skips finished work. If a run stops, attach this notebook's previous output as input
(Add Input → Your Work → Notebooks) and run again."""),
    ("code", f"""!nvidia-smi --query-gpu=index,name,memory.total --format=csv
!rm -rf {T}/HolmesVAU && mkdir -p {T} && git clone -q -b thesis-benchmark https://github.com/topcoder1804/HolmesVAU-Thesis.git {T}/HolmesVAU
%cd {T}/HolmesVAU
!git log --oneline -1
!test -f experiments/benchmark/extract_clip.py && echo "C1 code present" || echo "ERROR: push the C1 commit first"
!df -h /tmp {W} | tail -2"""),
    ("code", f"""import glob, os, shutil
for ds in ('ucf', 'xd'):
    os.makedirs(f'{W}/clip/{{ds}}', exist_ok=True)
n = 0
for p in glob.glob('/kaggle/input/**/clip/*/*.npz', recursive=True) + glob.glob('/kaggle/input/**/clip/*/_prompts.json', recursive=True):
    ds = os.path.basename(os.path.dirname(p)); d = f'{W}/clip/{{ds}}/' + os.path.basename(p)
    if not os.path.exists(d):
        shutil.copy(p, d); n += 1
os.makedirs('{W}/prev', exist_ok=True)
for i, p in enumerate(glob.glob('/kaggle/input/**/explanations_c1_*.jsonl', recursive=True)):
    shutil.copy(p, f'{W}/prev/{{i}}_' + os.path.basename(p))
print('restored', n, 'CLIP files')
try:
    from kaggle_secrets import UserSecretsClient
    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN'); print('HF_TOKEN loaded')
except Exception as exc:
    print('WARNING: no HF_TOKEN secret; downloads may hit HTTP 429', exc)"""),
    ("md", "## 1. Environment"),
    ("code", f"""!pip install -q uv
!uv python install 3.10 -q
!uv venv -q --python 3.10 --seed {T}/env
!uv pip install -q --python {PY} 'setuptools==68.2.2' 'packaging==23.2' matplotlib pillow pandas nltk
!uv pip install -q --python {PY} -r requirements.txt
!{PY} -c "import torch, transformers;print(torch.__version__, transformers.__version__, torch.cuda.device_count())"
!{PY} -c "from huggingface_hub import snapshot_download as s; s('ppxin321/HolmesVAU-2B', local_dir='ckpts/HolmesVAU-2B'); s('openai/clip-vit-base-patch16')\""""),
    ("md", "## 2. Test videos (UCF-Crime read member-by-member from the zips; XD-Violence per file)"),
    ("code", f"""%%bash
cd {T}/HolmesVAU
mkdir -p {T}/data/ucf
{PY} -c "
from huggingface_hub import hf_hub_download; import shutil
p = hf_hub_download('jinmang2/ucf_crime', 'UCF_Crimes-Train-Test-Split/Temporal_Anomaly_Annotation_for_Testing_Videos.txt', repo_type='dataset')
shutil.copy(p, '{T}/data/ucf/test_annotations.txt')"
cp {T}/data/ucf/test_annotations.txt {W}/ucf_test_annotations.txt
{PY} experiments/benchmark/fetch_videos.py --dataset ucf --list {T}/data/ucf/test_annotations.txt --out {T}/data/ucf/videos > {W}/fetch_ucf.log 2>&1 &
{PY} experiments/benchmark/prepare_data.py --root {T}/data --dataset xd > {W}/fetch_xd.log 2>&1
wait
tail -n 1 {W}/fetch_ucf.log {W}/fetch_xd.log
echo "UCF $(ls {T}/data/ucf/videos/*.mp4 | wc -l)/290  XD $(ls {T}/data/xd/videos/*.mp4 | wc -l)/800"; du -sh {T}/data"""),
    ("md", "## 3. CLIP relevance on the dense grid (both GPUs)"),
    ("code", f"""%%bash
cd {T}/HolmesVAU
for k in 0 1; do
  ( for ds in ucf xd; do
      CUDA_VISIBLE_DEVICES=$k {PY} experiments/benchmark/extract_clip.py --video-dir {T}/data/$ds/videos \\
        --out {W}/clip/$ds --stride 16 --batch 64 --shard $k/2
    done ) > {W}/clip_$k.log 2>&1 &
done
wait
tail -n 2 {W}/clip_0.log {W}/clip_1.log
echo "CLIP files: UCF $(ls {W}/clip/ucf/*.npz | wc -l)/290  XD $(ls {W}/clip/xd/*.npz | wc -l)/800\""""),
    ("md", "## 4. Explanations for AKS (UR-DMU), then score all samplers together"),
    ("code", f"""%%bash
cd {T}/HolmesVAU
for k in 0 1; do
  CUDA_VISIBLE_DEVICES=$k PYTHONPATH=. timeout 150m {PY} experiments/benchmark/generate_explanations.py \\
    --selections experiments/benchmark/selections/ucf.json experiments/benchmark/selections/xd.json \\
    --video-dirs {T}/data/ucf/videos {T}/data/xd/videos --methods "AKS (UR-DMU)" \\
    --shard $k/2 --skip-done {W}/prev/*.jsonl --out {W}/explanations_c1_$k.jsonl > {W}/explain_c1_$k.log 2>&1 &
done
wait
tail -n 2 {W}/explain_c1_0.log {W}/explain_c1_1.log
cat research/results/benchmark/explanations/explanations_all.jsonl {W}/prev/*.jsonl {W}/explanations_c1_*.jsonl 2>/dev/null | {PY} -c "
import sys, json
seen, out = set(), []
for l in sys.stdin:
    r = json.loads(l); k = (r['id'], r['method'])
    if k not in seen: seen.add(k); out.append(l)
open('{W}/explanations_with_aks.jsonl', 'w').writelines(out)"
grep -c '"AKS (UR-DMU)"' {W}/explanations_with_aks.jsonl   # expect about 300 (150 videos x 2 tasks)
{PY} experiments/benchmark/eval_explanations.py --responses {W}/explanations_with_aks.jsonl --out {W}/results/explanations 2>&1 | tail -n 40"""),
    ("md", "## 5. Package"),
    ("code", f"""!cd {W} && zip -qr holmes_c1_results.zip clip results explanations_c1_*.jsonl explanations_with_aks.jsonl ucf_test_annotations.txt *.log
!ls -lh {W}/holmes_c1_results.zip"""),
]


def cell(kind, src):
    lines = src.splitlines(keepends=True)
    if kind == "md":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": lines}


nb = {
    "cells": [cell(k, s) for k, s in cells],
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python"},
                 "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
    "nbformat": 4,
    "nbformat_minor": 4,
}
out = Path(__file__).with_name("HolmesVAU_Kaggle_C1.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
