"""Builds HolmesVAU_Kaggle_C2.ipynb (run: python experiments/benchmark/make_kaggle_c2_notebook.py).

C2/C3 = generality and scale of the explanation study. On Kaggle's 2xT4 this generates answers from three
VLMs for the frames of four samplers (Uniform, ATS, Fast-ATS-D, AKS), on the full test sets:
  * judgement on all UCF-Crime (290) and XD-Violence (800) test videos, references from the class labels;
  * description on the UCF-Crime test videos annotated in UCA and the 90 XD-Violence videos of HIVAU-70k.
Models: HolmesVAU-2B (trained on HIVAU-70k), InternVL2-2B (its untrained base, zero-shot) and
Qwen2.5-VL-3B-Instruct (another family, zero-shot). Zero-shot models get the class list in the prompt.
About 6-7 GPU hours in total: run it twice if needed; the second run resumes from the first run's output.
"""

import json
from pathlib import Path

W = "/kaggle/working"
T = "/tmp/hv"
PY = f"{T}/env/bin/python"
PQ = f"{T}/qenv/bin/python"
METHODS = '"Uniform" "ATS (Holmes-VAU)" "Fast-ATS-D" "AKS (UR-DMU)"'
SEL = "experiments/benchmark/selections/ucf.json experiments/benchmark/selections/xd.json"
VID = f"{T}/data/ucf/videos {T}/data/xd/videos"

cells = [
    ("md", """# Holmes-VAU benchmark, C2: three VLMs on the full test sets (Kaggle)

**Settings (right panel):** Accelerator **GPU T4 x2**, Internet **On**, secret **HF_TOKEN** (Add-ons → Secrets).
Run with **Save Version → Save & Run All (Commit)**; everything under `/kaggle/working` is kept.

| Stage | Time on 2×T4 |
|---|---|
| Environments, checkpoints, test videos (~25 GB) | ~40 min |
| HolmesVAU-2B (trained on HIVAU-70k) | ~1.5–2 h |
| InternVL2-2B (its base model, zero-shot) | ~1.5–2 h |
| Qwen2.5-VL-3B (zero-shot) | ~2–2.5 h |

The run stops itself before Kaggle's 12-hour limit and always writes `holmes_c2_results.zip`.
**If it stops before finishing** (the last cell prints what is missing): attach this version's output as input
(Add Input → Your Work → Notebooks → this notebook) and run again; finished answers are skipped."""),
    ("code", f"""import time, os
os.makedirs('{W}', exist_ok=True)
open('{W}/.start', 'w').write(str(time.time()))   # stages stop before the 12-hour session limit
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
!rm -rf {T}/HolmesVAU && mkdir -p {T} && git clone -q -b thesis-benchmark https://github.com/topcoder1804/HolmesVAU-Thesis.git {T}/HolmesVAU
%cd {T}/HolmesVAU
!git log --oneline -1
!test -f experiments/benchmark/build_full_instructions.py && echo "C2 code present" || echo "ERROR: push the C2 commit first"
!df -h /tmp {W} | tail -2"""),
    ("code", f"""import glob, shutil
os.makedirs('{W}/prev', exist_ok=True)
for i, p in enumerate(glob.glob('/kaggle/input/**/explanations_c2_*.jsonl', recursive=True)):
    shutil.copy(p, f'{W}/prev/{{i}}_' + os.path.basename(p))
print('restored', len(glob.glob('{W}/prev/*.jsonl')), 'answer files from an earlier run')
try:
    from kaggle_secrets import UserSecretsClient
    os.environ['HF_TOKEN'] = UserSecretsClient().get_secret('HF_TOKEN'); print('HF_TOKEN loaded')
except Exception as exc:
    print('WARNING: no HF_TOKEN secret; downloads may hit HTTP 429', exc)"""),
    ("md", "## 1. Environments and checkpoints\nHolmesVAU-2B and InternVL2-2B use the repository's pinned stack (transformers 4.37); Qwen2.5-VL needs its own (transformers 4.51)."),
    ("code", f"""!pip install -q uv
!uv python install 3.10 -q
!uv venv -q --python 3.10 --seed {T}/env
!uv pip install -q --python {PY} 'setuptools==68.2.2' 'packaging==23.2' matplotlib pillow pandas nltk
!uv pip install -q --python {PY} -r requirements.txt
!uv venv -q --python 3.10 --seed {T}/qenv
!uv pip install -q --python {PQ} torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
!uv pip install -q --python {PQ} 'transformers==4.51.3' accelerate decord pillow 'numpy<2' huggingface_hub
!{PY} -c "import torch, transformers;print('env ', torch.__version__, transformers.__version__, torch.cuda.device_count())"
!{PQ} -c "import torch, transformers;print('qenv', torch.__version__, transformers.__version__, torch.cuda.device_count())"
!{PY} -c "from huggingface_hub import snapshot_download as s; s('ppxin321/HolmesVAU-2B', local_dir='ckpts/HolmesVAU-2B'); s('OpenGVLab/InternVL2-2B', local_dir='ckpts/InternVL2-2B'); s('Qwen/Qwen2.5-VL-3B-Instruct', local_dir='ckpts/Qwen2.5-VL-3B')\""""),
    ("md", "## 2. Test videos and the full-test-set instructions"),
    ("code", f"""%%bash
cd {T}/HolmesVAU
mkdir -p {T}/data/ucf {T}/uca
{PY} -c "
from huggingface_hub import hf_hub_download; import shutil
p = hf_hub_download('jinmang2/ucf_crime', 'UCF_Crimes-Train-Test-Split/Temporal_Anomaly_Annotation_for_Testing_Videos.txt', repo_type='dataset')
shutil.copy(p, '{T}/data/ucf/test_annotations.txt')"
{PY} experiments/benchmark/fetch_videos.py --dataset ucf --list {T}/data/ucf/test_annotations.txt --out {T}/data/ucf/videos > {W}/fetch_ucf.log 2>&1 &
{PY} experiments/benchmark/prepare_data.py --root {T}/data --dataset xd > {W}/fetch_xd.log 2>&1
wait
echo "UCF $(ls {T}/data/ucf/videos/*.mp4 | wc -l)/290  XD $(ls {T}/data/xd/videos/*.mp4 | wc -l)/800"; du -sh {T}/data
B=https://raw.githubusercontent.com/Xuange923/Surveillance-Video-Understanding/main/UCF%20Annotation/json
for s in Train Val Test; do curl -sL -o {T}/uca/UCFCrime_$s.json "$B/UCFCrime_$s.json"; done
{PY} experiments/benchmark/build_full_instructions.py --ucf-gt {T}/data/ucf/test_annotations.txt \\
  --xd-videos {T}/data/xd/videos --uca {T}/uca --out {W}/instructions_full.jsonl"""),
    ("md", "## 3. Answers from the three models (one shard per GPU)\n`run_model` gives each stage the time left before the session limit."),
    ("code", f"""%%bash
cat > {T}/run_model.sh <<'EOF'
# usage: run_model.sh <name> <python> <kind> <ckpt> [extra args...]
name=$1; py=$2; kind=$3; ckpt=$4; shift 4
left=$(python3 -c "import time;print(int(11*60 - (time.time()-float(open('{W}/.start').read()))/60 - 25))")
echo "$name: $left min left in this session"
[ "$left" -lt 10 ] && exit 0
cd {T}/HolmesVAU
for k in 0 1; do
  CUDA_VISIBLE_DEVICES=$k PYTHONPATH=. $py experiments/benchmark/generate_explanations.py \\
    --instructions {W}/instructions_full.jsonl --selections {SEL} --video-dirs {VID} --methods {METHODS} \\
    --model-kind $kind --model-path $ckpt --model-name $name --max-new-tokens 256 --max-new-tokens-judgement 96 \\
    --shard $k/2 --deadline-min $left --skip-done {W}/prev/*.jsonl \\
    --out {W}/explanations_c2_${{name}}_$k.jsonl "$@" > {W}/explain_c2_${{name}}_$k.log 2>&1 &
done
wait
tail -n 2 {W}/explain_c2_${{name}}_*.log
EOF
chmod +x {T}/run_model.sh"""),
    ("code", f"""!bash {T}/run_model.sh HolmesVAU-2B {PY} internvl ckpts/HolmesVAU-2B"""),
    ("code", f"""!bash {T}/run_model.sh InternVL2-2B {PY} internvl ckpts/InternVL2-2B --class-hint"""),
    ("md", "Qwen2.5-VL in fp16 can produce empty or garbled text on T4s. A 4-answer smoke test decides: fp16 on each GPU, or fp32 split over both GPUs (slower)."),
    ("code", f"""%%bash
cd {T}/HolmesVAU
rm -f {T}/qsmoke.jsonl
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. {PQ} experiments/benchmark/generate_explanations.py --instructions {W}/instructions_full.jsonl \\
  --selections {SEL} --video-dirs {VID} --methods "ATS (Holmes-VAU)" --model-kind qwen --model-path ckpts/Qwen2.5-VL-3B \\
  --model-name smoke --class-hint --dtype fp16 --limit 4 --out {T}/qsmoke.jsonl 2>&1 | tail -n 2
{PQ} - <<'EOF'
import json
rs = [json.loads(l)['response'] for l in open('{T}/qsmoke.jsonl')]
for r in rs: print(repr(r[:160]))
ok = len(rs) == 4 and all(len(r) > 10 and len(set(r)) > 8 and '!!!!' not in r for r in rs)
open('{T}/qwen_mode', 'w').write('fp16' if ok else 'fp32')
print('Qwen mode:', 'fp16, one shard per GPU' if ok else 'fp32 over both GPUs')
EOF"""),
    ("code", f"""%%bash
if [ "$(cat {T}/qwen_mode)" = fp16 ]; then
  bash {T}/run_model.sh Qwen2.5-VL-3B {PQ} qwen ckpts/Qwen2.5-VL-3B --class-hint --dtype fp16
else
  left=$(python3 -c "import time;print(int(11*60 - (time.time()-float(open('{W}/.start').read()))/60 - 25))")
  cd {T}/HolmesVAU && PYTHONPATH=. {PQ} experiments/benchmark/generate_explanations.py --instructions {W}/instructions_full.jsonl \\
    --selections {SEL} --video-dirs {VID} --methods {METHODS} --model-kind qwen --model-path ckpts/Qwen2.5-VL-3B \\
    --model-name Qwen2.5-VL-3B --class-hint --dtype fp32 --spread --max-new-tokens 256 --max-new-tokens-judgement 96 \\
    --deadline-min $left --skip-done {W}/prev/*.jsonl --out {W}/explanations_c2_Qwen2.5-VL-3B_0.jsonl \\
    > {W}/explain_c2_Qwen2.5-VL-3B_0.log 2>&1
  tail -n 2 {W}/explain_c2_Qwen2.5-VL-3B_0.log
fi"""),
    ("md", "## 4. Merge, keyword scores, package"),
    ("code", f"""%%bash
cd {T}/HolmesVAU
mkdir -p {W}/merged {W}/results
{PY} - <<'EOF'
import glob, json, collections
sel = {{}}
for p in '{SEL}'.split():
    sel.update(json.load(open(p)))
inst = [json.loads(l) for l in open('{W}/instructions_full.jsonl')]
want = sum(x['video'].split('/')[-1][:-4] in sel for x in inst) * 4
by = collections.defaultdict(dict)
for p in glob.glob('{W}/prev/*.jsonl') + glob.glob('{W}/explanations_c2_*.jsonl'):
    for l in open(p):
        r = json.loads(l)
        by[r['model']][(r['id'], r['method'])] = r
for m, rows in sorted(by.items()):
    with open(f'{W}/merged/{{m}}.jsonl', 'w') as f:
        for r in rows.values():
            f.write(json.dumps(r) + '\\n')
    print(f'{{m}}: {{len(rows)}}/{{want}} answers', '' if len(rows) >= want else ' <- incomplete: re-run with this output attached')
EOF
for f in {W}/merged/*.jsonl; do
  m=$(basename $f .jsonl); echo "== $m"
  {PY} experiments/benchmark/eval_explanations.py --responses $f --out {W}/results/$m 2>&1 | grep -E "judgement|all|ucf|xd" | head -n 20
done"""),
    ("code", f"""!cd {W} && zip -qr holmes_c2_results.zip merged results explanations_c2_*.jsonl instructions_full.jsonl *.log
!ls -lh {W}/holmes_c2_results.zip"""),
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
out = Path(__file__).with_name("HolmesVAU_Kaggle_C2.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
