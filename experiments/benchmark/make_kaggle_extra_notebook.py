"""Builds HolmesVAU_Kaggle_Extra.ipynb (run: python experiments/benchmark/make_kaggle_extra_notebook.py).

Two extra checks for the paper in one Kaggle session (2xT4), then their grading:
  1. answers of the three VLMs for the frames of AKS (CLIP), the cheap rival, on the full test sets
     (same questions, models and settings as C2; the frames come from research/results/c1/*/selections.json);
  2. measured end-to-end run time of four samplers on 50 videos (time_pipeline.py), with nothing else running;
  3. Gemma 3 12B grades the new answers; verdicts and answers of C2/C3 are read from the repository.
No input needs to be attached for a first run. Resumable: attach this notebook's own output and run again.
"""

import json
from pathlib import Path

W = "/kaggle/working"
T = "/tmp/hv"
R = f"{T}/HolmesVAU"
PY = f"{T}/env/bin/python"
PQ = f"{T}/qenv/bin/python"
SEL = "research/results/c1/ucf/selections.json research/results/c1/xd/selections.json"
VID = f"{T}/data/ucf/videos {T}/data/xd/videos"
INST = "research/results/c2/instructions_full.jsonl"
OUT = f"{W}/c3_gemma"
JUDGE = "gemma3:12b"
LEFT = f"""$(python3 -c "import time;print(int(11*60 - (time.time()-float(open('{W}/.start').read()))/60 - 25))")"""

cells = [
    ("md", """# Holmes-VAU benchmark, extra checks: CLIP answers and measured run time (Kaggle)

**Settings (right panel):** Accelerator **GPU T4 x2**, Internet **On**, secret **HF_TOKEN** (Add-ons → Secrets).
Run with **Save Version → Save & Run All (Commit)**. No input needs to be attached.

| Stage | Rough time on 2×T4 |
|---|---|
| Environments, checkpoints, test videos (~25 GB) | 40 min |
| Answers for AKS (CLIP): HolmesVAU-2B, InternVL2-2B | 2 h |
| Run time of 4 samplers on 50 videos (one GPU, nothing else running) | 1.5–2 h |
| Answers for AKS (CLIP): Qwen2.5-VL-3B | 1.5 h |
| Gemma grades the new answers | 1 h |

About 7 hours in total.

At the end, download **`holmes_extra_results.zip`**. **If the merge cell or the last cell says something is missing:**
attach this version's output as input (Add Input → Your Work → Notebooks → this notebook) and run again; finished work
is skipped."""),
    ("code", f"""import time, os, glob, shutil
os.makedirs('{OUT}', exist_ok=True); os.makedirs('{W}/prev', exist_ok=True)
open('{W}/.start', 'w').write(str(time.time()))   # stages stop before the 12-hour session limit
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
!rm -rf {R} && mkdir -p {T} && git clone -q -b thesis-benchmark https://github.com/topcoder1804/HolmesVAU-Thesis.git {R}
%cd {R}
!git log --oneline -1
assert os.path.exists('experiments/benchmark/time_pipeline.py'), 'push the commit with time_pipeline.py first'
for i, p in enumerate(sorted(glob.glob('/kaggle/input/**/explanations_extra_*.jsonl', recursive=True))):
    shutil.copy(p, f'{W}/prev/{{i}}_' + os.path.basename(p))
for p in glob.glob('/kaggle/input/**/timing.jsonl', recursive=True):
    shutil.copy(p, '{W}/timing.jsonl')
verdicts = glob.glob('research/results/c3/c3_gemma/judgments*.jsonl') + glob.glob('/kaggle/input/**/c3_gemma/judgments*.jsonl', recursive=True)
for i, p in enumerate(verdicts):
    shutil.copy(p, f'{OUT}/judgments_prev{{i}}.jsonl')
print('restored', len(glob.glob('{W}/prev/*.jsonl')), 'answer files,', len(verdicts), 'verdict files,',
      'timing.jsonl' if os.path.exists('{W}/timing.jsonl') else 'no timing yet')
try:
    from kaggle_secrets import UserSecretsClient
    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN'); print('HF_TOKEN loaded')
except Exception as exc:
    print('WARNING: no HF_TOKEN secret; downloads may hit HTTP 429', exc)"""),
    ("md", "## 1. Environments, checkpoints, test videos (same versions as C2)"),
    ("code", f"""!pip install -q uv openai
!uv python install 3.10 -q
!uv venv -q --python 3.10 --seed {T}/env
!uv pip install -q --python {PY} 'setuptools==68.2.2' 'packaging==23.2' matplotlib pillow pandas nltk
!uv pip install -q --python {PY} -r requirements.txt
!uv venv -q --python 3.10 --seed {T}/qenv
!uv pip install -q --python {PQ} torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
!uv pip install -q --python {PQ} 'transformers==4.51.3' accelerate decord pillow 'numpy<2' huggingface_hub
!{PY} -c "import torch, transformers;print('env ', torch.__version__, transformers.__version__, torch.cuda.device_count())"
!{PQ} -c "import torch, transformers;print('qenv', torch.__version__, transformers.__version__, torch.cuda.device_count())"
!{PY} -c "from huggingface_hub import snapshot_download as s; s('ppxin321/HolmesVAU-2B', local_dir='ckpts/HolmesVAU-2B'); s('OpenGVLab/InternVL2-2B', local_dir='ckpts/InternVL2-2B'); s('Qwen/Qwen2.5-VL-3B-Instruct', local_dir='ckpts/Qwen2.5-VL-3B'); s('openai/clip-vit-base-patch16')\""""),
    ("code", f"""%%bash
cd {R}; mkdir -p {T}/data/ucf
{PY} -c "
from huggingface_hub import hf_hub_download; import shutil
p = hf_hub_download('jinmang2/ucf_crime', 'UCF_Crimes-Train-Test-Split/Temporal_Anomaly_Annotation_for_Testing_Videos.txt', repo_type='dataset')
shutil.copy(p, '{T}/data/ucf/test_annotations.txt')"
{PY} experiments/benchmark/fetch_videos.py --dataset ucf --list {T}/data/ucf/test_annotations.txt --out {T}/data/ucf/videos > {W}/fetch_ucf.log 2>&1 &
{PY} experiments/benchmark/prepare_data.py --root {T}/data --dataset xd > {W}/fetch_xd.log 2>&1
wait
echo "UCF $(ls {T}/data/ucf/videos/*.mp4 | wc -l)/290  XD $(ls {T}/data/xd/videos/*.mp4 | wc -l)/800"; du -sh {T}/data"""),
    ("md", "## 2. Answers for the frames of AKS (CLIP)"),
    ("code", f"""%%bash
cat > {T}/run_model.sh <<'EOF'
# usage: run_model.sh <name> <python> <kind> <ckpt> [extra args...]
name=$1; py=$2; kind=$3; ckpt=$4; shift 4
left={LEFT}
echo "$name: $left min left in this session"
[ "$left" -lt 10 ] && exit 0
cd {R}
for k in 0 1; do
  CUDA_VISIBLE_DEVICES=$k PYTHONPATH=. $py experiments/benchmark/generate_explanations.py \\
    --instructions {INST} --selections {SEL} --video-dirs {VID} --methods "AKS (CLIP)" \\
    --model-kind $kind --model-path $ckpt --model-name $name --max-new-tokens 256 --max-new-tokens-judgement 96 \\
    --shard $k/2 --deadline-min $left --skip-done {W}/prev/*.jsonl \\
    --out {W}/explanations_extra_${{name}}_$k.jsonl "$@" > {W}/explain_extra_${{name}}_$k.log 2>&1 &
done
wait
tail -n 2 {W}/explain_extra_${{name}}_*.log
EOF
bash {T}/run_model.sh HolmesVAU-2B {PY} internvl ckpts/HolmesVAU-2B
bash {T}/run_model.sh InternVL2-2B {PY} internvl ckpts/InternVL2-2B --class-hint"""),
    ("md", "## 3. Measured run time: file in, answer out\nOne process on one GPU. Nothing else runs meanwhile, so the times are clean."),
    ("code", f"""%%bash
cd {R}
left={LEFT}
echo "$left min left"; [ "$left" -lt 10 ] && exit 0
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. {PY} experiments/benchmark/time_pipeline.py --video-dirs {VID} \\
  --out {W}/timing.jsonl --deadline-min $left > {W}/timing.log 2>&1
tail -n 3 {W}/timing.log
{PY} experiments/benchmark/time_pipeline.py --summarise {W}/timing.jsonl"""),
    ("md", "## 4. Qwen2.5-VL answers\nA 4-answer smoke test decides between fp16 and fp32, as in C2."),
    ("code", f"""%%bash
cd {R}; rm -f {T}/qsmoke.jsonl
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. {PQ} experiments/benchmark/generate_explanations.py --instructions {INST} \\
  --selections {SEL} --video-dirs {VID} --methods "AKS (CLIP)" --model-kind qwen --model-path ckpts/Qwen2.5-VL-3B \\
  --model-name smoke --class-hint --dtype fp16 --limit 4 --out {T}/qsmoke.jsonl 2>&1 | tail -n 2
{PQ} - <<'EOF'
import json
rs = [json.loads(l)['response'] for l in open('{T}/qsmoke.jsonl')]
for r in rs: print(repr(r[:160]))
ok = len(rs) == 4 and all(len(r) > 10 and len(set(r)) > 8 and '!!!!' not in r for r in rs)
open('{T}/qwen_mode', 'w').write('fp16' if ok else 'fp32')
print('Qwen mode:', 'fp16, one shard per GPU' if ok else 'fp32 over both GPUs')
EOF
if [ "$(cat {T}/qwen_mode)" = fp16 ]; then
  bash {T}/run_model.sh Qwen2.5-VL-3B {PQ} qwen ckpts/Qwen2.5-VL-3B --class-hint --dtype fp16
else
  left={LEFT}
  PYTHONPATH=. {PQ} experiments/benchmark/generate_explanations.py --instructions {INST} \\
    --selections {SEL} --video-dirs {VID} --methods "AKS (CLIP)" --model-kind qwen --model-path ckpts/Qwen2.5-VL-3B \\
    --model-name Qwen2.5-VL-3B --class-hint --dtype fp32 --spread --max-new-tokens 256 --max-new-tokens-judgement 96 \\
    --deadline-min $left --skip-done {W}/prev/*.jsonl --out {W}/explanations_extra_Qwen2.5-VL-3B_0.jsonl \\
    > {W}/explain_extra_Qwen2.5-VL-3B_0.log 2>&1
  tail -n 2 {W}/explain_extra_Qwen2.5-VL-3B_0.log
fi"""),
    ("md", "## 5. Merge with the C2 answers, then let Gemma grade the new ones"),
    ("code", f"""import json, collections
by = collections.defaultdict(dict)
for p in glob.glob('research/results/c2/merged/*.jsonl') + glob.glob('{W}/prev/*.jsonl') + glob.glob('{W}/explanations_extra_*.jsonl'):
    for l in open(p):
        r = json.loads(l); by[r['model']][(r['id'], r['method'])] = r
os.makedirs('{W}/merged', exist_ok=True)
for m, rows in sorted(by.items()):
    with open(f'{W}/merged/{{m}}.jsonl', 'w') as f:
        f.writelines(json.dumps(r) + '\\n' for r in rows.values())
    c = collections.Counter(k[1] for k in rows)
    print(m, dict(c), '' if c['AKS (CLIP)'] == c['Uniform'] else ' <- AKS (CLIP) incomplete: run again with this output attached')"""),
    ("code", f"""%%bash
apt-get -qq update > /dev/null && apt-get -qq install -y zstd > /dev/null
curl -fsSL https://ollama.com/install.sh | sh > /tmp/ollama_install.log 2>&1; tail -n 2 /tmp/ollama_install.log
for k in 0 1; do
  CUDA_VISIBLE_DEVICES=$k OLLAMA_HOST=127.0.0.1:1143$((4+k)) OLLAMA_NUM_PARALLEL=2 OLLAMA_CONTEXT_LENGTH=4096 \\
    OLLAMA_KEEP_ALIVE=-1 nohup ollama serve > {W}/ollama_$k.log 2>&1 &
done
sleep 8
OLLAMA_HOST=127.0.0.1:11434 ollama pull {JUDGE} 2>&1 | tail -n 1
for k in 0 1; do
  curl -s http://127.0.0.1:1143$((4+k))/api/generate -d '{{"model": "{JUDGE}", "prompt": "Say OK.", "stream": false}}' | head -c 200; echo
done
cd {R}
left={LEFT}
echo "$left min left"
if [ "$left" -ge 5 ]; then
  for k in 0 1; do
    timeout ${{left}}m python3 experiments/benchmark/judge_explanations.py --responses {W}/merged/*.jsonl \\
      --out {OUT} --provider ollama --base-url http://127.0.0.1:1143$((4+k))/v1 --model {JUDGE} \\
      --workers 2 --shard $k/2 --no-analysis > {W}/judge_$k.log 2>&1 &
    pids="$pids $!"
  done
  wait $pids
  tail -n 2 {W}/judge_0.log {W}/judge_1.log
fi"""),
    ("md", "## 6. Tables and package"),
    ("code", f"""%%bash
cd {R}
python3 experiments/benchmark/judge_explanations.py --responses {W}/merged/*.jsonl --out {OUT} \\
  --provider ollama --model {JUDGE} --dry-run | head -n 1   # "0 to judge now" = every answer is graded
python3 experiments/benchmark/judge_explanations.py --responses {W}/merged/*.jsonl --out {OUT} \\
  --provider ollama --model {JUDGE} --analyse-only 2>&1 | grep -v "^ *$" | head -n 80
for f in {W}/merged/*.jsonl; do
  {PY} experiments/benchmark/eval_explanations.py --responses $f --out {W}/keyword_scores/$(basename $f .jsonl) > /dev/null 2>&1
done
cd {W} && zip -qr holmes_extra_results.zip merged c3_gemma keyword_scores timing* explanations_extra_*.jsonl prev *.log
ls -lh holmes_extra_results.zip"""),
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
out = Path(__file__).with_name("HolmesVAU_Kaggle_Extra.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
