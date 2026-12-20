"""Builds HolmesVAU_Kaggle_Judge.ipynb (run: python experiments/benchmark/make_kaggle_judge_notebook.py).

Open-weight LLM judge (C3) on Kaggle's 2xT4: Gemma 3 12B served by Ollama, one server per GPU, grading every
answer of the C2 run (HolmesVAU-2B, InternVL2-2B, Qwen2.5-VL-3B on the full test sets) and the C1 answers.
Gemma is a different model family from all three VLMs. Input: this notebook needs the C2 notebook's output
attached (Add Input -> Your Work -> Notebooks -> the C2 notebook). About 2-4 GPU hours; resumable.
"""

import json
from pathlib import Path

W = "/kaggle/working"
T = "/tmp/hv"
OUT = f"{W}/c3_gemma"
MODEL = "gemma3:12b"

cells = [
    ("md", f"""# Holmes-VAU benchmark, C3: open-weight LLM judge (Kaggle)

**Settings:** Accelerator **GPU T4 x2**, Internet **On**. **Add Input → Your Work → Notebooks →** the C2 notebook
(its `merged/*.jsonl` answer files are what gets judged). No secrets needed.
Run with **Save Version → Save & Run All (Commit)**.

The judge is **{MODEL}** via Ollama, one server per GPU, two requests in parallel on each. It never sees which
sampler produced an answer. Verdicts are saved every 50 answers; if a run stops, attach this notebook's output
as a second input and run again: finished verdicts are skipped."""),
    ("code", f"""import time, os, glob, shutil
open('/tmp/.start', 'w').write(str(time.time()))
!nvidia-smi --query-gpu=index,name,memory.total --format=csv
!rm -rf {T}/HolmesVAU && mkdir -p {T} && git clone -q -b thesis-benchmark https://github.com/topcoder1804/HolmesVAU-Thesis.git {T}/HolmesVAU
%cd {T}/HolmesVAU
!git log --oneline -1
!pip install -q openai
inputs = sorted(glob.glob('/kaggle/input/**/merged/*.jsonl', recursive=True))
inputs.append('{T}/HolmesVAU/research/results/c1/explanations/explanations_with_aks.jsonl')
print('\\n'.join(inputs))
assert len(inputs) > 1, 'attach the C2 notebook output as input first'
open('/tmp/inputs.txt', 'w').write(' '.join(f'"{{p}}"' for p in inputs))
os.makedirs('{OUT}', exist_ok=True)
for i, p in enumerate(glob.glob('/kaggle/input/**/c3_gemma/judgments*.jsonl', recursive=True)):
    shutil.copy(p, f'{OUT}/judgments_prev{{i}}.jsonl')
print('restored', len(glob.glob('{OUT}/judgments_prev*.jsonl')), 'verdict files from an earlier run')"""),
    ("md", "## 1. Ollama, one server per GPU"),
    ("code", f"""%%bash
apt-get -qq update > /dev/null && apt-get -qq install -y zstd > /dev/null
curl -fsSL https://ollama.com/install.sh | sh > /tmp/ollama_install.log 2>&1; tail -n 2 /tmp/ollama_install.log
for k in 0 1; do
  CUDA_VISIBLE_DEVICES=$k OLLAMA_HOST=127.0.0.1:1143$((4+k)) OLLAMA_NUM_PARALLEL=2 OLLAMA_CONTEXT_LENGTH=4096 \\
    OLLAMA_KEEP_ALIVE=-1 nohup ollama serve > {W}/ollama_$k.log 2>&1 &
done
sleep 8
OLLAMA_HOST=127.0.0.1:11434 ollama pull {MODEL} 2>&1 | tail -n 1
for k in 0 1; do
  curl -s http://127.0.0.1:1143$((4+k))/api/generate -d '{{"model": "{MODEL}", "prompt": "Say OK.", "stream": false}}' | head -c 200; echo
done
nvidia-smi --query-gpu=index,memory.used --format=csv"""),
    ("md", "## 2. Judge (two shards, one per GPU)"),
    ("code", f"""%%bash
cd {T}/HolmesVAU
left=$(python3 -c "import time;print(int(11*60 - (time.time()-float(open('/tmp/.start').read()))/60 - 20))")
echo "$left min left in this session"
for k in 0 1; do
  eval timeout ${{left}}m python3 experiments/benchmark/judge_explanations.py --responses $(cat /tmp/inputs.txt) \\
    --out {OUT} --provider ollama --base-url http://127.0.0.1:1143$((4+k))/v1 --model {MODEL} \\
    --workers 2 --shard $k/2 --no-analysis > {W}/judge_$k.log 2>&1 &
done
wait
tail -n 3 {W}/judge_0.log {W}/judge_1.log"""),
    ("md", "## 3. Results per model, agreement with the keyword scores, package"),
    ("code", f"""%%bash
cd {T}/HolmesVAU
eval python3 experiments/benchmark/judge_explanations.py --responses $(cat /tmp/inputs.txt) --out {OUT} \\
  --provider ollama --model {MODEL} --analyse-only 2>&1 | grep -v "^ *$" | head -n 80
cd {W} && zip -qr holmes_c3_gemma.zip c3_gemma judge_*.log && ls -lh holmes_c3_gemma.zip"""),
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
out = Path(__file__).with_name("HolmesVAU_Kaggle_Judge.ipynb")
out.write_text(json.dumps(nb, indent=1))
print("wrote", out)
