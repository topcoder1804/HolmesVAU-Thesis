"""Stage 5 (API): LLM-judge correctness of HolmesVAU explanations against HIVAU-70k references (C3).

Complements the keyword scores of eval_explanations.py, which reviewers may read as a weak proxy.
The judge is blind: it sees the question, the reference answer and one response, never the sampler.
Identical (task, reference, response) triples are judged once and the verdict is shared, which keeps
samplers that produce the same text on equal footing and cuts cost.

Per item the judge returns (structured output, schema-validated):
  judgement   : verdict  = match | mismatch          (anomalous vs normal agrees with the reference)
                (in practice judges also mark a wrong type as a verdict mismatch, so the analysis uses the
                 category on anomalous videos and the verdict only on normal ones: judge_correct)
                category = match | mismatch | not_applicable   (anomaly type, judged semantically)
  description : event    = yes | partial | no        (describes the same anomalous event)
                contradiction = true | false          (states something the reference contradicts)
                score    = 1..5                       (overall factual agreement)

Outputs in --out: judgments.jsonl (cache, one line per unique triple), rows.csv (per response),
summary.csv (per dataset x sampler), paired.csv (each sampler minus ATS, Uniform and both AKS, paired bootstrap 95% CI),
agreement.json (judge vs keyword scores on the judgement task).

usage:
  python judge_explanations.py --responses <explanations.jsonl> --out <dir> --dry-run   # count + cost estimate
  python judge_explanations.py --responses <explanations.jsonl> --out <dir> --mock      # offline pipeline test
  python judge_explanations.py --responses <explanations.jsonl> --out <dir>             # Message Batches (50% price)
  python judge_explanations.py --responses <explanations.jsonl> --out <dir> --sync      # one request at a time
Credentials: `ant auth login` (or ANTHROPIC_API_KEY). Re-running resumes: judged triples are skipped and an
unfinished batch (batch_id.txt) is polled instead of resubmitted.

Free open-weight judges through OpenAI-compatible endpoints (--provider; needs `pip install openai`):
  groq       : https://api.groq.com/openai/v1, key in GROQ_API_KEY (free tier is rate-limited; --rpm throttles)
  ollama     : a local Ollama server (http://localhost:11434/v1), no key, no limits
  openrouter : https://openrouter.ai/api/v1, key in OPENROUTER_API_KEY
  python judge_explanations.py --responses <file> --out <dir> --provider groq --model <model id>
Two judges, then their agreement:
  python judge_explanations.py --compare <out dir of judge A> <out dir of judge B>
Use at least one judge from a different model family than the VLMs being graded (InternVL, Qwen).
"""

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

SYSTEM = """You grade answers produced by a video anomaly understanding model against a reference answer \
written by human annotators. You do not see the video: judge only whether the answer agrees with the \
reference. Wording, length and style do not matter; meaning does. Treat close synonyms and sub-types as \
the same anomaly type (for example "animal abuse" and "abuse", "car crash" and "road accident", "gun shot" \
and "shooting"), but treat different types as different (for example "burglary" and "robbery", \
"fighting" and "shooting")."""

JUDGEMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "verdict": {"type": "string", "enum": ["match", "mismatch"]},
        "category": {"type": "string", "enum": ["match", "mismatch", "not_applicable"]},
    },
    "required": ["reason", "verdict", "category"],
    "additionalProperties": False,
}
DESCRIPTION_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string"},
        "event": {"type": "string", "enum": ["yes", "partial", "no"]},
        "contradiction": {"type": "boolean"},
        "score": {"type": "integer", "enum": [1, 2, 3, 4, 5]},
    },
    "required": ["reason", "event", "contradiction", "score"],
    "additionalProperties": False,
}

JUDGEMENT_TASK = """Question asked about the video: {prompt}

Reference answer: {reference}

Answer to grade: {response}

Decide:
- verdict: "match" if the answer agrees with the reference on whether an anomaly is present at all, else "mismatch".
- category: if the reference says an anomaly is present, "match" when the answer names the same anomaly type and \
"mismatch" when it names a different type or none; if the reference says the video is normal, "not_applicable".
- reason: one short sentence."""

DESCRIPTION_TASK = """Question asked about the video: {prompt}

Reference description: {reference}

Description to grade: {response}

The reference may narrate several events in detail; what matters is the main anomalous event (or, if the \
reference says there is no anomaly, whether the description also reports none).

Decide:
- event: "yes" if the description reports the same main anomalous event as the reference (or, for a normal \
reference, reports no anomaly), "partial" if it reports a related but incomplete or partly wrong event, "no" otherwise.
- contradiction: true if it states something the reference contradicts (a different event, actor, object or \
outcome), else false. Details that the reference does not mention are not contradictions.
- score: overall factual agreement with the reference, 1 (unrelated or wrong) to 5 (same event and key details).
- reason: one short sentence."""


def key(r):
    h = hashlib.sha1(json.dumps([r["task"], r["prompt"], r["reference"], r["response"]]).encode()).hexdigest()
    return f"{r['task'][0]}{h[:20]}"


def request_params(r, model, effort):
    task = r["task"]
    tmpl, schema = (JUDGEMENT_TASK, JUDGEMENT_SCHEMA) if task == "judgement" else (DESCRIPTION_TASK, DESCRIPTION_SCHEMA)
    return dict(
        model=model,
        max_tokens=4000,
        system=SYSTEM,
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
        messages=[{"role": "user", "content": tmpl.format(prompt=r["prompt"], reference=r["reference"],
                                                          response=r["response"])}],
    )


def parse_message(msg):
    if msg.stop_reason == "refusal":
        return {"error": "refusal"}
    if msg.stop_reason == "max_tokens":
        return {"error": "max_tokens"}
    text = next((b.text for b in msg.content if b.type == "text"), "")
    out = json.loads(text)
    out["input_tokens"] = msg.usage.input_tokens
    out["output_tokens"] = msg.usage.output_tokens
    return out


def mock_judge(r):
    """Offline stand-in that reuses the keyword rules, so the pipeline can be tested without the API."""
    import eval_explanations as E
    if r["task"] == "judgement":
        ref_n, pred_n = E.is_normal(r["reference"]), E.is_normal(r["response"])
        cat = "not_applicable" if ref_n else ("match" if E.cats_in(r["reference"]) & E.cats_in(r["response"]) else "mismatch")
        return {"reason": "mock", "verdict": "match" if ref_n == pred_n else "mismatch", "category": cat}
    same = bool(E.cats_in(r["reference"]) & E.cats_in(r["response"]))
    return {"reason": "mock", "event": "yes" if same else "no", "contradiction": not same, "score": 4 if same else 2}


def run_batch(client, todo, args, out):
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    bid_file = out / "batch_id.txt"
    if bid_file.exists():
        bid = bid_file.read_text().strip()
        print("resuming batch", bid)
    else:
        reqs = [Request(custom_id=k, params=MessageCreateParamsNonStreaming(**request_params(r, args.model, args.effort)))
                for k, r in todo.items()]
        bid = client.messages.batches.create(requests=reqs).id
        bid_file.write_text(bid)
        print(f"submitted batch {bid} with {len(reqs)} requests")
    while True:
        b = client.messages.batches.retrieve(bid)
        if b.processing_status == "ended":
            break
        print(f"  {b.processing_status}: {b.request_counts.processing} processing, "
              f"{b.request_counts.succeeded} done", flush=True)
        time.sleep(60)
    got = {}
    for res in client.messages.batches.results(bid):
        if res.result.type == "succeeded":
            got[res.custom_id] = parse_message(res.result.message)
        else:
            print(f"  {res.custom_id}: {res.result.type}")
    bid_file.unlink()  # finished; a re-run submits only what is still missing
    return got


def run_sync(client, todo, args):
    import anthropic
    got = {}
    for i, (k, r) in enumerate(todo.items()):
        try:
            # opt-in server-side fallback: a refused request is re-run on another model in the same call
            msg = client.beta.messages.create(betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                                              **request_params(r, args.model, args.effort))
            got[k] = parse_message(msg)
        except anthropic.BadRequestError as e:
            print(f"  {k}: bad request: {e.message}")
        except anthropic.APIStatusError as e:
            print(f"  {k}: API error {e.status_code}: {e.message}")
        except anthropic.APIConnectionError:
            print(f"  {k}: connection error; re-run to resume")
            break
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(todo)}", flush=True)
    return got


PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY", "openai/gpt-oss-120b"),
    "ollama": ("http://localhost:11434/v1", None, "gemma3:12b"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", None),
}
FIELDS = {"judgement": JUDGEMENT_SCHEMA, "description": DESCRIPTION_SCHEMA}


def validate(task, out):
    """Check a parsed JSON verdict against the task's schema; return it cleaned or raise ValueError."""
    sch = FIELDS[task]
    if not isinstance(out, dict):
        raise ValueError("not an object")
    clean = {}
    for k in sch["required"]:
        if k not in out:
            raise ValueError(f"missing {k}")
        v, spec = out[k], sch["properties"][k]
        if spec["type"] == "boolean":
            if isinstance(v, str) and v.lower() in ("true", "false"):
                v = v.lower() == "true"
            if not isinstance(v, bool):
                raise ValueError(f"{k} not boolean")
        elif spec["type"] == "integer":
            v = int(v)
        else:
            v = str(v).strip()
            if "enum" in spec:
                v = v.lower().replace(" ", "_") if k == "category" else v.lower()
        if "enum" in spec and v not in spec["enum"]:
            raise ValueError(f"{k}={v!r} not in {spec['enum']}")
        clean[k] = v
    return clean


def run_openai_compatible(todo, args):
    """Open-weight judges (Groq, Ollama, OpenRouter): JSON mode, schema given in the prompt and validated here.
    --workers requests run in parallel (a local Ollama server batches them); --rpm paces them overall."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from openai import OpenAI, RateLimitError, APIStatusError, APIConnectionError
    base, key_env, _ = PROVIDERS[args.provider]
    base = args.base_url or base
    key = os.environ.get(key_env, "") if key_env else "ollama"
    if key_env and not key:
        raise SystemExit(f"set {key_env} (the provider's API key) in your environment first")
    client = OpenAI(base_url=base, api_key=key, max_retries=0, timeout=300)
    gap = 60.0 / args.rpm if args.rpm else 0.0
    pace = {"next": 0.0}
    lock, stop = threading.Lock(), threading.Event()

    def wait_turn():
        with lock:
            t = max(time.time(), pace["next"])
            pace["next"] = t + gap
        time.sleep(max(0.0, t - time.time()))

    # gpt-oss reasons before answering: keep that short and leave room for it in the token cap
    extra = {"max_tokens": 1500, "reasoning_effort": "low"} if "gpt-oss" in args.model else {"max_tokens": 300}

    def one(k, r):
        p = request_params(r, args.model, args.effort)
        schema = p["output_config"]["format"]["schema"]
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": p["messages"][0]["content"] + "\n\nReply with only a JSON object with "
                 "exactly these keys: " + json.dumps(schema["properties"]) + ". Keep the reason under 20 words."}]
        for attempt in range(6):
            if stop.is_set():
                return None
            wait_turn()
            try:
                resp = client.chat.completions.create(model=args.model, messages=msgs, temperature=0,
                                                      response_format={"type": "json_object"}, **extra)
                out = validate(r["task"], json.loads(resp.choices[0].message.content or ""))
                if resp.usage:
                    out["input_tokens"], out["output_tokens"] = resp.usage.prompt_tokens, resp.usage.completion_tokens
                return out
            except RateLimitError as e:
                ra = e.response.headers.get("retry-after") if e.response is not None else None
                delay = float(ra) if ra else min(60, 5 * 2 ** attempt)
                print(f"  rate limited; waiting {delay:.0f}s", flush=True)
                time.sleep(delay)
            except (json.JSONDecodeError, ValueError) as e:
                if attempt >= 1:
                    return {"error": f"invalid output: {e}"}
            except APIStatusError as e:
                print(f"  {k}: API error {e.status_code}: {str(e)[:200]}", flush=True)
                if e.status_code in (401, 403, 404):
                    stop.set()  # wrong key or model id: stop, keep what we have
                    return None
                time.sleep(5)
            except APIConnectionError:
                print(f"  cannot reach {base}; re-run to resume", flush=True)
                stop.set()
                return None
        return None

    got = {}
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        futs = {ex.submit(one, k, r): k for k, r in todo.items()}
        for n, fu in enumerate(as_completed(futs), 1):
            res = fu.result()
            if res is not None:
                got[futs[fu]] = res
            if n % 50 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
                yield_partial(got, args)
    return got


def yield_partial(got, args):
    """Write finished verdicts to the cache as we go, so an interrupted free-tier run loses little."""
    if not getattr(args, "_cache", None):
        return
    with open(args._cache, "a") as f:
        for k, j in got.items():
            if k not in args._written:
                f.write(json.dumps({"key": k, "task": args._uniq[k]["task"], "judgment": j}) + "\n")
                args._written.add(k)


def bootstrap(diff, n=5000, seed=0):
    r = np.random.default_rng(seed)
    m = [diff[r.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def has_words(text):
    return bool(re.search(r"[a-z]{2,}", text.lower()))


def judge_correct(j, ref_normal, ok=True):
    """Fully correct: the right anomaly type on an anomalous video, or no anomaly on a normal one."""
    return int(ok and (j["verdict"] if ref_normal else j["category"]) == "match")


def analyse(df, judged, out, baseline):
    import eval_explanations as E
    rows = []
    for _, r in df.iterrows():
        j = judged.get(r["key"])
        if not j or "error" in j:
            continue
        row = dict(dataset=r["dataset"], video=r["video"], method=r["method"], task=r["task"])
        ok = has_words(r["response"])  # fp16 overflow output ("!!!!") is wrong whatever the judge says
        if r["task"] == "judgement":
            # The judges also mark "verdict" a mismatch when the anomaly type is wrong, so it does not measure
            # presence on anomalous videos. Use the type on anomalous videos and the verdict on normal ones.
            normal = E.is_normal(r["reference"])
            row["judge_correct"] = judge_correct(j, normal, ok)
            row["judge_category"] = None if normal else row["judge_correct"]
            row["judge_normal"] = row["judge_correct"] if normal else None
        else:
            row["judge_event"] = {"yes": 1.0, "partial": 0.5, "no": 0.0}[j["event"]] if ok else 0.0
            row["judge_event_yes"] = int(ok and j["event"] == "yes")
            row["judge_contradiction"] = int(j["contradiction"])
            row["judge_score"] = j["score"] if ok else 1
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(out / "rows.csv", index=False)
    # one row per (dataset, video, method)
    w = t.groupby(["dataset", "video", "method"]).first().reset_index()
    metrics = ["judge_correct", "judge_category", "judge_normal", "judge_event", "judge_event_yes", "judge_contradiction", "judge_score"]
    metrics = [m for m in metrics if m in w]
    summ = []
    for ds, g in list(w.groupby("dataset")) + [("all", w)]:
        s = g.groupby("method")[metrics].mean()
        s["n"] = g.groupby("method").video.nunique()
        s.insert(0, "dataset", ds)
        summ.append(s.reset_index())
    summ = pd.concat(summ)
    summ.to_csv(out / "summary.csv", index=False)
    print(summ.round(3).to_string(index=False))

    paired = []
    for ds, g in list(w.groupby("dataset")) + [("all", w)]:
        for met in metrics:
            p = g.pivot_table(index="video", columns="method", values=met)
            pairs = [(m, b) for b in dict.fromkeys([baseline, "Uniform", "AKS (UR-DMU)", "AKS (CLIP)"]) for m in p if m != b and b in p]
            for m, b in pairs:
                d = (p[m] - p[b]).dropna().to_numpy(float)
                if len(d) < 5:
                    continue
                mean, lo, hi = bootstrap(d)
                paired.append(dict(dataset=ds, method=m, baseline=b, metric=met, n=len(d), diff=mean, lo=lo, hi=hi,
                                   significant=bool(lo > 0 or hi < 0)))
    pd.DataFrame(paired).to_csv(out / "paired.csv", index=False)
    return t


def agreement(df, judged, out):
    """Judge vs the keyword rules of eval_explanations.py on the judgement task (validity of the proxy)."""
    import eval_explanations as E
    a, b, c, d = [], [], [], []
    for _, r in df[df.task == "judgement"].iterrows():
        j = judged.get(r["key"])
        if not j or "error" in j:
            continue
        ref_n = E.is_normal(r["reference"])
        ok = has_words(r["response"])
        jc = judge_correct(j, ref_n, ok)
        if ref_n:
            a.append(int(ok and E.is_normal(r["response"])))
            b.append(jc)
        else:
            c.append(int(bool(E.cats_in(r["reference"]) & E.cats_in(r["response"]))))
            d.append(jc)

    def kappa(x, y):
        x, y = np.array(x), np.array(y)
        po = (x == y).mean()
        pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
        return float((po - pe) / (1 - pe)) if pe < 1 else 1.0

    res = dict(normal_agreement=float(np.mean(np.array(a) == np.array(b))) if a else None,
               normal_kappa=kappa(a, b) if a else None,
               category_agreement=float(np.mean(np.array(c) == np.array(d))) if c else None,
               category_kappa=kappa(c, d) if c else None, n_normal=len(a), n_category=len(c))
    (out / "agreement.json").write_text(json.dumps(res, indent=1))
    print("judge vs keyword:", json.dumps(res))


def load_cache(d):
    j = {}
    for p in Path(d).glob("judgments*.jsonl"):
        if "mock" in p.name:
            continue
        for line in open(p):
            x = json.loads(line)
            j[x["key"]] = x["judgment"]
    return j


def compare(dir_a, dir_b):
    """Agreement between two judges on the triples both judged (Cohen's kappa per field)."""
    a, b = load_cache(dir_a), load_cache(dir_b)
    both = [k for k in a if k in b and "error" not in a[k] and "error" not in b[k]]
    res = {"n_common": len(both)}
    for field, task in (("verdict", "judgement"), ("category", "judgement"), ("event", "description"),
                        ("contradiction", "description")):
        pairs = [(a[k][field], b[k][field]) for k in both if field in a[k] and field in b[k]]
        if field == "category":
            pairs = [(x, y) for x, y in pairs if "not_applicable" not in (x, y)]
        if not pairs:
            continue
        x, y = zip(*pairs)
        labels = sorted(set(x) | set(y), key=str)
        po = np.mean([u == v for u, v in pairs])
        pe = sum((x.count(l) / len(x)) * (y.count(l) / len(y)) for l in labels)
        res[field] = dict(n=len(pairs), agreement=round(float(po), 3),
                          kappa=round(float((po - pe) / (1 - pe)), 3) if pe < 1 else 1.0)
    sa = [a[k]["score"] for k in both if "score" in a[k] and "score" in b[k]]
    sb = [b[k]["score"] for k in both if "score" in a[k] and "score" in b[k]]
    if len(sa) > 2:
        res["score"] = dict(n=len(sa), pearson=round(float(np.corrcoef(sa, sb)[0, 1]), 3),
                            mean_abs_diff=round(float(np.mean(np.abs(np.array(sa) - np.array(sb)))), 3))
    print(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--provider", default="anthropic", choices=["anthropic", "groq", "ollama", "openrouter"])
    ap.add_argument("--base-url", default=None, help="override the provider's endpoint")
    ap.add_argument("--rpm", type=float, default=0, help="open providers: at most this many requests per minute")
    ap.add_argument("--workers", type=int, default=1, help="open providers: parallel requests")
    ap.add_argument("--shard", default="0/1", help="k/n: judge every n-th open triple (one process per GPU server)")
    ap.add_argument("--no-analysis", action="store_true", help="only judge (for shards); analyse in a final run")
    ap.add_argument("--analyse-only", action="store_true", help="judge nothing new; analyse what is cached")
    ap.add_argument("--sample-judgement", type=int, default=0,
                    help="judge the judgement answers of --sample-models on only this many videos per model")
    ap.add_argument("--sample-models", nargs="*", default=["HolmesVAU-2B"])
    ap.add_argument("--compare", nargs=2, metavar=("DIR_A", "DIR_B"), help="agreement between two judges' out dirs")
    ap.add_argument("--model", default=None, help="judge model (default: claude-opus-5-5, or the provider's preset)")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--baseline", default="ATS (Holmes-VAU)")
    ap.add_argument("--methods", nargs="*", default=None, help="only these samplers")
    ap.add_argument("--limit", type=int, default=0, help="judge at most this many new triples (pilot run)")
    ap.add_argument("--sync", action="store_true", help="one request at a time instead of Message Batches")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    if args.compare:
        compare(*args.compare)
        return
    if not (args.responses and args.out):
        ap.error("--responses and --out are required")
    if args.model is None:
        args.model = "claude-opus-5-5" if args.provider == "anthropic" else PROVIDERS[args.provider][2]
        if args.model is None:
            ap.error("--model is required for this provider")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_json(p, lines=True) for p in args.responses])
    if args.methods:
        df = df[df.method.isin(args.methods)]
    # answers without a model field are the earlier HIVAU-70k run (150 videos, HolmesVAU-2B): keep them apart
    df["model"] = df["model"].fillna("HolmesVAU-2B (HIVAU-150)") if "model" in df else "HolmesVAU-2B (HIVAU-150)"
    # question ids are shared by all models, so a duplicate is the same (model, id, task, method)
    df = df.drop_duplicates(["model", "id", "task", "method"])
    df["key"] = [key(r) for r in df.to_dict("records")]
    k_sh, n_sh = (int(v) for v in args.shard.split("/"))
    tag = f"_{k_sh}" if n_sh > 1 else ""
    cache = out / ("judgments_mock.jsonl" if args.mock else f"judgments{tag}.jsonl")
    if args.mock:
        judged = {}
        if cache.exists():
            for line in open(cache):
                x = json.loads(line)
                judged[x["key"]] = x["judgment"]
    else:
        judged = load_cache(out)
    if args.sample_judgement:
        # keep every sampler's answer for a fixed random set of videos, so paired comparisons still work
        pick = df[(df.task == "judgement") & df.model.isin(args.sample_models)]
        vids = pick.groupby("model").video.unique()
        keep = set()
        for m, v in vids.items():
            v = sorted(v)
            keep |= {(m, x) for x in np.random.default_rng(0).permutation(v)[: args.sample_judgement]}
        drop = (df.task == "judgement") & df.model.isin(args.sample_models) & \
            ~pd.Series([(m, v) in keep for m, v in zip(df.model, df.video)], index=df.index)
        df = df[~drop]
        print(f"judgement answers of {args.sample_models} sampled to {args.sample_judgement} videos each")
    uniq = {r["key"]: r for r in df.to_dict("records")}
    todo = {k: r for k, r in uniq.items() if k not in judged or "error" in judged[k]}
    todo = {k: r for i, (k, r) in enumerate(sorted(todo.items(), key=lambda t: t[0][1:]))
            if i % n_sh == k_sh}  # by hash without the task letter, so --limit takes a random mix of both tasks
    if args.analyse_only:
        todo = {}
    n_left = len(todo)
    if args.limit:
        todo = dict(list(todo.items())[: args.limit])
    print(f"{len(df)} responses, {len(uniq)} unique (task, reference, response) triples, "
          f"{len(uniq) - n_left} already judged, {len(todo)} to judge now")

    if args.dry_run and args.provider != "anthropic":
        print(f"judge {args.model} via {args.provider}: free tier, no cost estimate; "
              f"at --rpm {args.rpm or 'unlimited'} about {len(todo) / (args.rpm or 1e9):.0f} min")
        return
    if args.dry_run:
        chars = sum(len(SYSTEM) + len(r["reference"]) + len(r["response"]) + 700 for r in todo.values())
        tin, tout = chars / 4, 400 * len(todo)  # rough: 4 chars/token; ~400 output tokens incl. thinking at low effort
        price = {"claude-opus-5-5": (4, 20), "claude-sonnet-5-5": (2, 10), "claude-haiku-5-5": (0.1, 0.5)}
        pin, pout = price.get(args.model, (4, 20))
        cost = (tin * pin + tout * pout) / 1e6
        print(f"~{tin / 1e3:.0f}k input and ~{tout / 1e3:.0f}k output tokens on {args.model}: "
              f"~${cost:.2f} synchronous, ~${cost / 2:.2f} with Message Batches")
        print("example request:\n" + json.dumps(request_params(next(iter(todo.values())), args.model, args.effort),
                                                  indent=1)[:2000] if todo else "nothing to judge")
        return

    if todo:
        args._cache, args._uniq, args._written = cache, uniq, set()
        if args.mock:
            got = {k: mock_judge(r) for k, r in todo.items()}
        elif args.provider != "anthropic":
            got = run_openai_compatible(todo, args)
        else:
            import anthropic
            client = anthropic.Anthropic()
            got = run_sync(client, todo, args) if args.sync else run_batch(client, todo, args, out)
        yield_partial(got, args)
        judged.update(got)
        errs = sum("error" in j for j in got.values())
        tin = sum(j.get("input_tokens", 0) for j in got.values())
        tout = sum(j.get("output_tokens", 0) for j in got.values())
        print(f"judged {len(got)} ({errs} refused or truncated); {tin} input / {tout} output tokens")

    if args.no_analysis:
        return
    (out / "judge.json").write_text(json.dumps({"provider": args.provider, "model": args.model}, indent=1))
    models = sorted(df.model.unique())
    for m in models:
        sub = out / m.replace("/", "_") if len(models) > 1 else out
        sub.mkdir(parents=True, exist_ok=True)
        print(f"== {m}")
        analyse(df[df.model == m], judged, sub, args.baseline)
        agreement(df[df.model == m], judged, sub)


if __name__ == "__main__":
    main()
