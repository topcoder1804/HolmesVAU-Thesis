"""Stage 3 (GPU): VLM explanations for the frames each sampler chose.

Reads video-level instructions (judgement + description prompts, with reference answers): the HIVAU-70k
test file by default, or the full-test-set file from build_full_instructions.py. Frame selections come from
replay.py (selections.json), so the model, prompt and frame budget are identical across samplers; only the
evidence differs.

Models (--model-kind):
  internvl : InternVL2 chat models -- HolmesVAU-2B (InternVL2-2B + LoRA on HIVAU-70k) or the untrained
             InternVL2-2B base. Same preprocessing as Holmes-VAU: one 448x448 tile per frame.
  qwen     : Qwen2.5-VL (zero-shot), each frame passed as an image (at most 448x448 pixels) after "FrameN:".
--class-hint appends the dataset's anomaly classes to the prompt, for zero-shot models that were never taught
the label set; HolmesVAU-2B runs without it, as in the paper.

Resumable: every response is appended to <out> immediately, and --skip-done files are honoured.
"""

import argparse
import json
import os

os.environ["MPLBACKEND"] = "Agg"  # Colab sets an inline backend the venv cannot load
import sys
import time
from pathlib import Path

import torch
from decord import VideoReader, cpu

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

UCF_CLASSES = ["Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion", "Fighting", "Road accident",
               "Robbery", "Shooting", "Shoplifting", "Stealing", "Vandalism"]
XD_CLASSES = ["Abuse", "Car accident", "Explosion", "Fighting", "Riot", "Shooting"]


def class_hint(dataset):
    names = UCF_CLASSES if dataset.startswith("ucf") else XD_CLASSES
    return (" The possible anomaly types are: " + ", ".join(names) +
            ". If there is no anomaly, say that no anomaly exists.")


class InternVL:
    def __init__(self, path, dtype):
        from transformers import AutoModel, AutoTokenizer
        from holmesvau.holmesvau_utils import get_pixel_values
        self.get_pixel_values = get_pixel_values
        self.dtype = dtype
        self.model = AutoModel.from_pretrained(path, torch_dtype=dtype, low_cpu_mem_usage=True,
                                               use_flash_attn=False, trust_remote_code=True).eval().to(DEV)
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=False)

    def answer(self, vr, frames, prompt, max_new_tokens):
        px, patches = self.get_pixel_values(vr, frames)
        px = px.to(self.dtype).to(DEV)
        q = "".join(f"Frame{i + 1}: <image>\n" for i in range(len(patches))) + prompt
        cfg = dict(max_new_tokens=max_new_tokens, do_sample=False)
        return self.model.chat(self.tok, px, q, cfg, num_patches_list=patches, history=None, return_history=False)


class QwenVL:
    def __init__(self, path, dtype, side=448, spread=False):
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
        kw = dict(torch_dtype=dtype, attn_implementation="sdpa", low_cpu_mem_usage=True)
        if spread:  # fp32 fallback: split the model over all visible GPUs
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, device_map="auto", **kw).eval()
        else:
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(path, **kw).eval().to(DEV)
        self.proc = AutoProcessor.from_pretrained(path, min_pixels=128 * 28 * 28, max_pixels=side * side)

    def answer(self, vr, frames, prompt, max_new_tokens):
        from PIL import Image
        imgs = [Image.fromarray(vr[i].asnumpy()).convert("RGB") for i in frames]
        content = []
        for i in range(len(imgs)):
            content += [{"type": "text", "text": f"Frame{i + 1}: "}, {"type": "image"}]
        content.append({"type": "text", "text": prompt})
        text = self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                             add_generation_prompt=True)
        inp = self.proc(text=[text], images=imgs, return_tensors="pt").to(self.model.device)
        out = self.model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False)
        return self.proc.batch_decode(out[:, inp["input_ids"].shape[1]:], skip_special_tokens=True)[0].strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instructions", default="HIVAU-70k/instruction/merge_instruction_test_final.jsonl")
    ap.add_argument("--selections", nargs="+", required=True, help="selections.json files from replay.py")
    ap.add_argument("--video-dirs", nargs="+", required=True)
    ap.add_argument("--methods", nargs="+", default=["Uniform", "ATS (Holmes-VAU)", "Fast-ATS"])
    ap.add_argument("--tasks", nargs="+", default=["judgement", "description"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model-path", default="./ckpts/HolmesVAU-2B")
    ap.add_argument("--model-kind", choices=["internvl", "qwen"], default="internvl")
    ap.add_argument("--model-name", default="HolmesVAU-2B", help="stored with every response")
    ap.add_argument("--class-hint", action="store_true", help="append the dataset's anomaly classes to the prompt")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-new-tokens-judgement", type=int, default=0, help="0 = --max-new-tokens")
    ap.add_argument("--skip-done", nargs="*", default=[], help="earlier response files whose (id, method) pairs are skipped")
    ap.add_argument("--limit", type=int, default=0, help="stop after this many items (smoke test)")
    ap.add_argument("--deadline-min", type=float, default=0, help="stop cleanly after this many minutes")
    ap.add_argument("--shard", default="0/1", help="k/n: take every n-th instruction starting at k (one per GPU)")
    ap.add_argument("--spread", action="store_true", help="qwen: split the model over all visible GPUs")
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto",
                    help="auto = bf16 on Ampere+, fp16 on T4/P100 (no native bf16)")
    a = ap.parse_args()

    sel = {}
    for p in a.selections:
        sel.update(json.load(open(p)))
    vpath = {}
    for d in a.video_dirs:
        for p in Path(d).glob("*.mp4"):
            vpath[p.stem] = p

    items = []
    for line in open(a.instructions):
        x = json.loads(line)
        if x["type"] != "video" or x["task"] not in a.tasks:
            continue
        stem = Path(x["video"]).stem
        if stem in sel and stem in vpath:
            items.append(x)
    k, n_sh = (int(v) for v in a.shard.split("/"))
    items = items[k::n_sh]
    if a.limit:
        items = items[: a.limit]
    print(f"{len(items)} video-level instructions with selections and videos (shard {a.shard})")

    out = Path(a.out)
    done = set()
    for p in [out] + [Path(x) for x in a.skip_done]:
        if p.exists():
            for line in open(p):
                r = json.loads(line)
                if r.get("model", "HolmesVAU-2B") == a.model_name:
                    done.add((r["id"], r["method"]))
    print(len(done), "responses already done")
    todo = [x for x in items if any((x["id"], m) not in done and m in sel[Path(x["video"]).stem] for m in a.methods)]
    if not todo:
        print("finished 0 (nothing left)")
        return

    if a.dtype == "auto":
        a.dtype = ("bf16" if torch.cuda.get_device_capability(0)[0] >= 8 else "fp16") if DEV == "cuda" else "fp32"
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[a.dtype]
    print("model", a.model_name, a.model_kind, "dtype", a.dtype, "class hint", a.class_hint)
    vlm = InternVL(a.model_path, dtype) if a.model_kind == "internvl" else QwenVL(a.model_path, dtype, spread=a.spread)

    f = open(out, "a")
    t_all = time.perf_counter()
    n = 0
    for x in todo:
        if a.deadline_min and (time.perf_counter() - t_all) / 60 > a.deadline_min:
            print(f"deadline reached after {n} responses; re-run to resume")
            break
        stem = Path(x["video"]).stem
        ds = x["video"].split("/")[0]
        prompt = x["prompt"] + (class_hint(ds) if a.class_hint else "")
        mnt = a.max_new_tokens_judgement if (x["task"] == "judgement" and a.max_new_tokens_judgement) else a.max_new_tokens
        vr = None
        for m in a.methods:
            if (x["id"], m) in done or m not in sel[stem]:
                continue
            vr = vr or VideoReader(str(vpath[stem]), ctx=cpu(0), num_threads=1)
            frames = [min(i, len(vr) - 1) for i in sel[stem][m]]
            sync()
            t0 = time.perf_counter()
            resp = vlm.answer(vr, frames, prompt, mnt)
            sync()
            rec = dict(id=x["id"], video=stem, dataset=ds, task=x["task"], method=m, model=a.model_name,
                       prompt=prompt, reference=x["anwser"], response=resp, frames=frames,
                       gen_s=round(time.perf_counter() - t0, 3))
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n += 1
            if n % 25 == 0:
                print(f"{n} done, {(time.perf_counter() - t_all) / 60:.1f} min", flush=True)
    print("finished", n)


if __name__ == "__main__":
    main()
