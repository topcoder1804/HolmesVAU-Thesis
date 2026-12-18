"""Stage 5 (API): LLM-judge correctness of HolmesVAU explanations against HIVAU-70k references (C3).

Complements the keyword scores of eval_explanations.py, which reviewers may read as a weak proxy.
The judge is blind: it sees the question, the reference answer and one response, never the sampler.
Identical (task, reference, response) triples are judged once and the verdict is shared, which keeps
samplers that produce the same text on equal footing and cuts cost.

Per item the judge returns (structured output, schema-validated):
  judgement   : verdict  = match | mismatch          (anomalous vs normal agrees with the reference)
                category = match | mismatch | not_applicable   (anomaly type, judged semantically)
  description : event    = yes | partial | no        (describes the same anomalous event)
                contradiction = true | false          (states something the reference contradicts)
                score    = 1..5                       (overall factual agreement)

Outputs in --out: judgments.jsonl (cache, one line per unique triple), rows.csv (per response),
summary.csv (per dataset x sampler), paired.csv (each sampler minus --baseline, paired bootstrap 95% CI),
agreement.json (judge vs keyword scores on the judgement task).

usage:
  python judge_explanations.py --responses <explanations.jsonl> --out <dir> --dry-run   # count + cost estimate
  python judge_explanations.py --responses <explanations.jsonl> --out <dir> --mock      # offline pipeline test
  python judge_explanations.py --responses <explanations.jsonl> --out <dir>             # Message Batches (50% price)
  python judge_explanations.py --responses <explanations.jsonl> --out <dir> --sync      # one request at a time
Credentials: `ant auth login` (or ANTHROPIC_API_KEY). Re-running resumes: judged triples are skipped and an
unfinished batch (batch_id.txt) is polled instead of resubmitted.
"""

import argparse
import hashlib
import json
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


def bootstrap(diff, n=5000, seed=0):
    r = np.random.default_rng(seed)
    m = [diff[r.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    return float(diff.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def analyse(df, judged, out, baseline):
    rows = []
    for _, r in df.iterrows():
        j = judged.get(r["key"])
        if not j or "error" in j:
            continue
        row = dict(dataset=r["dataset"], video=r["video"], method=r["method"], task=r["task"])
        if r["task"] == "judgement":
            row["judge_verdict"] = int(j["verdict"] == "match")
            row["judge_category"] = None if j["category"] == "not_applicable" else int(j["category"] == "match")
        else:
            row["judge_event"] = {"yes": 1.0, "partial": 0.5, "no": 0.0}[j["event"]]
            row["judge_event_yes"] = int(j["event"] == "yes")
            row["judge_contradiction"] = int(j["contradiction"])
            row["judge_score"] = j["score"]
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(out / "rows.csv", index=False)
    # one row per (dataset, video, method)
    w = t.groupby(["dataset", "video", "method"]).first().reset_index()
    metrics = ["judge_verdict", "judge_category", "judge_event", "judge_event_yes", "judge_contradiction", "judge_score"]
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
        for m in sorted(set(g.method) - {baseline}):
            for met in metrics:
                p = g.pivot_table(index="video", columns="method", values=met)
                if baseline not in p or m not in p:
                    continue
                d = (p[m] - p[baseline]).dropna().to_numpy(float)
                if len(d) < 5:
                    continue
                mean, lo, hi = bootstrap(d)
                paired.append(dict(dataset=ds, method=m, metric=met, n=len(d), diff=mean, lo=lo, hi=hi,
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
        a.append(int(ref_n == E.is_normal(r["response"])))
        b.append(int(j["verdict"] == "match"))
        if not ref_n and j["category"] != "not_applicable":
            c.append(int(bool(E.cats_in(r["reference"]) & E.cats_in(r["response"]))))
            d.append(int(j["category"] == "match"))

    def kappa(x, y):
        x, y = np.array(x), np.array(y)
        po = (x == y).mean()
        pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
        return float((po - pe) / (1 - pe)) if pe < 1 else 1.0

    res = dict(verdict_agreement=float(np.mean(np.array(a) == np.array(b))), verdict_kappa=kappa(a, b),
               category_agreement=float(np.mean(np.array(c) == np.array(d))) if c else None,
               category_kappa=kappa(c, d) if c else None, n_verdict=len(a), n_category=len(c))
    (out / "agreement.json").write_text(json.dumps(res, indent=1))
    print("judge vs keyword:", json.dumps(res))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    ap.add_argument("--baseline", default="ATS (Holmes-VAU)")
    ap.add_argument("--methods", nargs="*", default=None, help="only these samplers")
    ap.add_argument("--limit", type=int, default=0, help="judge at most this many new triples (pilot run)")
    ap.add_argument("--sync", action="store_true", help="one request at a time instead of Message Batches")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([pd.read_json(p, lines=True) for p in args.responses]).drop_duplicates(["id", "task", "method"])
    if args.methods:
        df = df[df.method.isin(args.methods)]
    df["key"] = [key(r) for r in df.to_dict("records")]
    cache = out / ("judgments_mock.jsonl" if args.mock else "judgments.jsonl")
    judged = {}
    if cache.exists():
        for line in open(cache):
            x = json.loads(line)
            judged[x["key"]] = x["judgment"]
    uniq = {r["key"]: r for r in df.to_dict("records")}
    todo = {k: r for k, r in uniq.items() if k not in judged or "error" in judged[k]}
    if args.limit:
        todo = dict(list(todo.items())[: args.limit])
    print(f"{len(df)} responses, {len(uniq)} unique (task, reference, response) triples, "
          f"{len(uniq) - len(todo)} already judged, {len(todo)} to judge")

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
        if args.mock:
            got = {k: mock_judge(r) for k, r in todo.items()}
        else:
            import anthropic
            client = anthropic.Anthropic()
            got = run_sync(client, todo, args) if args.sync else run_batch(client, todo, args, out)
        with open(cache, "a") as f:
            for k, j in got.items():
                f.write(json.dumps({"key": k, "task": uniq[k]["task"], "judgment": j}) + "\n")
        judged.update(got)
        errs = sum("error" in j for j in got.values())
        tin = sum(j.get("input_tokens", 0) for j in got.values())
        tout = sum(j.get("output_tokens", 0) for j in got.values())
        print(f"judged {len(got)} ({errs} refused or truncated); {tin} input / {tout} output tokens")

    analyse(df, judged, out, args.baseline)
    agreement(df, judged, out)


if __name__ == "__main__":
    main()
