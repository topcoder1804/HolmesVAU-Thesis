"""Builds HolmesVAU_Kaggle.ipynb (run: python experiments/benchmark/make_kaggle_notebook.py)."""

import json
from pathlib import Path

W = "/kaggle/working"
T = "/tmp/hv"  # scratch on the VM disk; not saved with the notebook output
PY = f"{T}/env/bin/python"
METHODS = '"Uniform" "Top-k" "ATS (Holmes-VAU)" "Fast-ATS" "Fast-ATS-D"'

cells = [
    ("md", """# Holmes-VAU sampler benchmark: XD-Violence held-out check and explanations (Kaggle)

**Settings (right panel):** Accelerator **GPU T4 x2**, Internet **On** (needs a phone-verified account).
Run it with **Save Version → Save & Run All (Commit)**. That runs on Kaggle's servers, so closing the
browser or the laptop does not stop it. Everything under `/kaggle/working` is saved as the version's output.

Stages (about 5-7 h in total on 2×T4):
1. Environment and HolmesVAU-2B checkpoint
2. XD-Violence test set (800 videos, ~11 GB) → dense CLS features, split across both GPUs
3. Replay all samplers on the XD features (CPU) → detection, evidence, `selections.json`
4. HolmesVAU-2B explanations for 5 samplers on the 60 UCF + 90 XD videos that have HIVAU-70k questions
5. Score the explanations and zip everything

**Resume:** every stage skips work already done. If a run stops early, add this notebook's previous
output as an input (Add Input → Your Work → Notebooks) and run again; cell 2 copies the finished parts back."""),
    ("code", f"""!nvidia-smi --query-gpu=index,name,memory.total --format=csv
!rm -rf {T}/HolmesVAU && mkdir -p {T} && git clone -q -b thesis-benchmark https://github.com/topcoder1804/HolmesVAU-Thesis.git {T}/HolmesVAU
%cd {T}/HolmesVAU
!git log --oneline -1
!df -h /tmp {W} | tail -2"""),
    ("code", f"""# Resume: bring back features / responses from an earlier version attached as input
import glob, os, shutil
os.makedirs('{W}/features/xd', exist_ok=True)
n_f = n_j = 0
for p in glob.glob('/kaggle/input/**/*.npz', recursive=True):
    d = '{W}/features/xd/' + os.path.basename(p)
    if not os.path.exists(d):
        shutil.copy(p, d); n_f += 1
# earlier answers go to prev/; generation skips them and the final merge de-duplicates
os.makedirs('{W}/prev', exist_ok=True)
for i, p in enumerate(glob.glob('/kaggle/input/**/explanations_*.jsonl', recursive=True)):
    shutil.copy(p, f'{W}/prev/{{i}}_' + os.path.basename(p)); n_j += 1
print('restored', n_f, 'feature files and', n_j, 'response files')

# Hugging Face token (Add-ons → Secrets → HF_TOKEN). Without it HF rate-limits Kaggle's shared IPs (HTTP 429).
try:
    from kaggle_secrets import UserSecretsClient
    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN')
    print('HF_TOKEN loaded')
except Exception as exc:
    print('WARNING: no HF_TOKEN secret; downloads may hit HTTP 429', exc)"""),
    ("md", "## 1. Environment (Python 3.10, same pins as the Colab runs)"),
    ("code", f"""!pip install -q uv
!uv python install 3.10 -q
!uv venv -q --python 3.10 --seed {T}/env
!uv pip install -q --python {PY} 'setuptools==68.2.2' 'packaging==23.2' matplotlib pillow pandas nltk
!uv pip install -q --python {PY} -r requirements.txt
!{PY} -c "import torch;print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0))"
!{PY} -c "from huggingface_hub import snapshot_download as s; s('ppxin321/HolmesVAU-2B', local_dir='ckpts/HolmesVAU-2B')"
!du -sh ckpts/HolmesVAU-2B"""),
    ("md", "## 2. XD-Violence: download, then extract features on both GPUs"),
    ("code", f"""!{PY} experiments/benchmark/prepare_data.py --root {T}/data --dataset xd --skip-have {W}/features/xd
!cp {T}/data/xd/test_annotations.txt {W}/xd_test_annotations.txt
!ls {T}/data/xd/videos | wc -l; du -sh {T}/data/xd/videos"""),
    ("code", f"""%%bash
cd {T}/HolmesVAU
# UCF explanation videos (60) download on CPU while both GPUs extract XD features
nohup {PY} experiments/benchmark/fetch_videos.py --dataset ucf --out {T}/data/ucf_explain > {W}/fetch_ucf.log 2>&1 &
for k in 0 1; do
  CUDA_VISIBLE_DEVICES=$k PYTHONPATH=. timeout 6h {PY} experiments/benchmark/extract_features.py \\
    --video-dir {T}/data/xd/videos --out {W}/features/xd --stride 16 --batch 32 --shard $k/2 \\
    > {W}/extract_xd_$k.log 2>&1 &
done
wait
tail -n 2 {W}/extract_xd_0.log {W}/extract_xd_1.log {W}/fetch_ucf.log
echo "feature files: $(ls {W}/features/xd/*.npz | wc -l) / 800\""""),
    ("md", "## 3. Replay every sampler on the XD features (CPU, exact)"),
    ("code", f"""!PYTHONPATH=. {PY} experiments/benchmark/replay.py --dataset xd --features {W}/features/xd --gt {T}/data/xd/test_annotations.txt --out {W}/results/xd --no-sweep 2>&1 | tail -n 40
!cp {W}/results/xd/selections.json {W}/selections_xd.json"""),
    ("md", "## 4. Explanations: HolmesVAU-2B, 5 samplers, one shard per GPU\n"
           "T4 has no native bf16, so the script uses fp16 there. The first cell is a one-answer sanity check."),
    ("code", f"""!tail -c 300 {W}/fetch_ucf.log
!CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. {PY} experiments/benchmark/generate_explanations.py \\
  --selections experiments/benchmark/selections/ucf.json --video-dirs {T}/data/ucf_explain \\
  --methods "Fast-ATS-D" --tasks description --limit 1 --out {T}/sanity.jsonl 2>&1 | tail -n 3
!head -c 800 {T}/sanity.jsonl"""),
    ("code", f"""%%bash
cd {T}/HolmesVAU
for k in 0 1; do
  CUDA_VISIBLE_DEVICES=$k PYTHONPATH=. timeout 270m {PY} experiments/benchmark/generate_explanations.py \\
    --selections experiments/benchmark/selections/ucf.json {W}/selections_xd.json \\
    --video-dirs {T}/data/ucf_explain {T}/data/xd/videos \\
    --methods {METHODS} --shard $k/2 --skip-done {W}/prev/*.jsonl --out {W}/explanations_$k.jsonl > {W}/explain_$k.log 2>&1 &
done
wait
tail -n 2 {W}/explain_0.log {W}/explain_1.log
cat {W}/prev/*.jsonl {W}/explanations_0.jsonl {W}/explanations_1.jsonl 2>/dev/null | {PY} -c "
import sys, json
seen, out = set(), []
for l in sys.stdin:
    r = json.loads(l); k = (r['id'], r['method'])
    if k not in seen: seen.add(k); out.append(l)
open('{W}/explanations_all.jsonl', 'w').writelines(out)"
grep -c ucf-crime {W}/explanations_all.jsonl; grep -c xd-violence {W}/explanations_all.jsonl
wc -l {W}/explanations_all.jsonl   # expect roughly (60 + 90) videos x 2 tasks x 5 methods ≈ 1500"""),
    ("md", "## 5. Score and package"),
    ("code", f"""!{PY} experiments/benchmark/eval_explanations.py --responses {W}/explanations_all.jsonl --out {W}/results/explanations 2>&1 | tail -n 40
!cd {W} && zip -qr holmes_kaggle_results.zip results selections_xd.json explanations_all.jsonl xd_test_annotations.txt *.log features/xd/*.npz features/xd/_log*.jsonl
!ls -lh {W}/holmes_kaggle_results.zip"""),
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
out = Path(__file__).with_name("HolmesVAU_Kaggle.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
