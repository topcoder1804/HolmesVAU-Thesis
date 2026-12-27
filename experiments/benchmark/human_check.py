"""Blind human check of the AI judges: a grading page, and the agreement once it is filled in.

Items are drawn at random from the answers that BOTH judges graded (Gemma 3 12B and gpt-oss-120b): 50 "which type"
answers on anomalous videos and 50 descriptions. So human-judge agreement can be read next to judge-judge agreement.
The grader sees what the judges saw (question, human reference, answer) and nothing else: no sampler, no model name,
no AI grade. Only the standard library is needed.

  python human_check.py --build                         # writes research/human_check/grading_page.html + answer_key.json
  python human_check.py --build --round 2 --n-type 30 --n-event 30   # new answers only, none from earlier rounds
  python human_check.py --score grades_A.json [grades_B.json]   # kappa vs both judges, and between two graders
"""

import argparse
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "research/results"
OUT = ROOT / "research/human_check"
FIELD = {"judgement": "category", "description": "event"}


def key(r):  # same triple id as judge_explanations.key
    h = hashlib.sha1(json.dumps([r["task"], r["prompt"], r["reference"], r["response"]]).encode()).hexdigest()
    return f"{r['task'][0]}{h[:20]}"


def verdicts(d):
    out = {}
    for p in sorted((RES / "c3" / d).glob("judgments*.jsonl")):
        for line in open(p):
            x = json.loads(line)
            if "error" not in x["judgment"]:
                out[x["key"]] = x["judgment"]
    return out


def build(a):
    tag = f"_round{a.round}" if a.round > 1 else ""
    page = OUT / f"grading_page{tag}.html"
    if page.exists() and not a.force:
        raise SystemExit(f"{page} exists; --force replaces it (grades already given would no longer match)")
    gemma, gpt = verdicts("c3_gemma"), verdicts("groq")
    rows = {}
    for p in sorted((RES / "c2/merged").glob("*.jsonl")) + [RES / "c1/explanations/explanations_with_aks.jsonl"]:
        for line in open(p):
            r = json.loads(line)
            rows.setdefault(key(r), r)
    # answers of earlier rounds are never reused: their AI grades may already have been seen
    used = {m["key"] for p in OUT.glob("answer_key*.json") if p.name != f"answer_key{tag}.json"
            for m in json.load(open(p))["items"].values()}
    both = sorted(k for k in rows if k in gemma and k in gpt and k not in used)
    rng, pick = random.Random(a.seed + a.round - 1), []
    for task, n in (("judgement", a.n_type), ("description", a.n_event)):
        pool = [k for k in both if rows[k]["task"] == task
                and not (task == "judgement" and "not_applicable" in (gemma[k]["category"], gpt[k]["category"]))]
        got = rng.sample(pool, min(n, len(pool)))
        print(f"{task}: {len(got)} of {len(pool)} answers graded by both judges and not used before")
        pick.append(got)
    items, answer_key = [], {}
    for part in pick:  # one kind of question at a time: easier to grade consistently
        for k in part:
            r, i = rows[k], f"h{len(items) + 1:03d}"
            items.append(dict(id=i, task=r["task"], reference=r["reference"], answer=r["response"]))
            answer_key[i] = dict(key=k, task=r["task"], model=r.get("model", "HolmesVAU-2B"), dataset=r["dataset"])
    OUT.mkdir(parents=True, exist_ok=True)
    data = json.dumps(items, ensure_ascii=False).replace("<", "\\u003c")
    sample = hashlib.sha1(data.encode()).hexdigest()[:10]
    page.write_text(PAGE.replace("__ITEMS__", data).replace("__SAMPLE__", sample), encoding="utf-8")
    (OUT / f"answer_key{tag}.json").write_text(json.dumps(dict(sample=sample, round=a.round, seed=a.seed,
                                                               items=answer_key), indent=1))
    print("wrote", page, f"and answer_key{tag}.json (do not open the key before grading)")


def kappa(x, y):
    n, labels = len(x), set(x) | set(y)
    po = sum(u == v for u, v in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in labels)
    return po, ((po - pe) / (1 - pe) if pe < 1 else 1.0)


def report(name, x, y, n_boot=2000):
    if len(x) < 2:
        return print(f"  {name}: too few answers")
    po, k = kappa(x, y)
    rng, ks = random.Random(0), []
    for _ in range(n_boot):
        ix = [rng.randrange(len(x)) for _ in x]
        ks.append(kappa([x[i] for i in ix], [y[i] for i in ix])[1])
    ks.sort()
    lo, hi = ks[int(.025 * n_boot)], ks[int(.975 * n_boot)]
    print(f"  {name:<26} n={len(x):<4} agreement {100 * po:.0f}%   kappa {k:.2f} [{lo:.2f}, {hi:.2f}]")
    return dict(pair=name, n=len(x), agreement=round(po, 3), kappa=round(k, 3), lo=round(lo, 3), hi=round(hi, 3))


def score(files):
    keys = {}
    for p in OUT.glob("answer_key*.json"):
        k = json.load(open(p))
        keys[k["sample"]] = (p, k)
    first = json.load(open(files[0]))["sample"]
    if first not in keys:
        raise SystemExit(f"no answer key matches {files[0]}")
    ak_path, ak = keys[first]
    people = {}
    for f in files:
        g = json.load(open(f))
        if g["sample"] != ak["sample"]:
            raise SystemExit(f"{f} was made with a different grading page")
        name = g.get("grader") or Path(f).stem
        if name in people:
            raise SystemExit(f"two files have the same grader name: {name}")
        people[name] = g["grades"]
    judges = {"Gemma 3 12B": verdicts("c3_gemma"), "gpt-oss-120b": verdicts("groq")}
    res = {}
    for task, title in (("judgement", "Right anomaly type (yes / no)"), ("description", "Right event (yes / partly / no)")):
        ids = [i for i, m in ak["items"].items() if m["task"] == task]
        lab = {n: {i: g[i]["grade"] for i in ids if i in g and g[i]["grade"] != "unsure"} for n, g in people.items()}
        for n, g in people.items():
            unsure = sum(g[i]["grade"] == "unsure" for i in ids if i in g)
            print(f"{title}: {n} graded {sum(i in g for i in ids)}/{len(ids)}, {unsure} unsure (left out)")
        for n, j in judges.items():
            lab[n] = {i: j[ak["items"][i]["key"]][FIELD[task]] for i in ids}
        names, out = list(lab), []
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                common = [i for i in ids if i in lab[names[a]] and i in lab[names[b]]]
                out.append(report(f"{names[a]} vs {names[b]}", [lab[names[a]][i] for i in common],
                                  [lab[names[b]][i] for i in common]))
        full = "match" if task == "judgement" else "yes"
        print("  share graded fully right:", {n: f"{100 * sum(v == full for v in g.values()) / max(1, len(g)):.0f}%"
                                              for n, g in lab.items()})
        res[task] = [r for r in out if r]
    out = OUT / ak_path.name.replace("answer_key", "agreement")
    out.write_text(json.dumps(res, indent=1))
    print("saved", out)


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blind answer grading</title>
<style>
:root{--m:#a6192e;--l:#edebe5;--i:#1a1a1a;--g:#5f5f5f}
*{box-sizing:border-box}body{margin:0;font:17px/1.5 Arial,Helvetica,sans-serif;color:var(--i);background:#fff}
header{background:var(--m);color:#fff;padding:12px 20px;display:flex;gap:16px;align-items:center;justify-content:space-between}
header b{font-size:19px}main{max-width:860px;margin:0 auto;padding:20px}
.bar{height:6px;background:var(--l)}.bar i{display:block;height:100%;background:var(--m);width:0}
.box{background:var(--l);border-radius:6px;margin:0 0 14px;overflow:hidden}
.box h2{margin:0;background:var(--m);color:#fff;font-size:15px;padding:5px 12px}
.box p{margin:0;padding:10px 12px;white-space:pre-wrap;overflow-wrap:anywhere}
.q{font-size:20px;font-weight:bold;margin:18px 0 4px}.hint{color:var(--g);font-size:15px;margin:0 0 12px}
button{font:inherit;padding:10px 16px;border:2px solid var(--m);background:#fff;color:var(--m);border-radius:6px;cursor:pointer;margin:0 8px 8px 0}
button:hover{background:var(--l)}button.on,button.main{background:var(--m);color:#fff}button.plain{border-color:#8a8a8a;color:var(--i)}
button:focus-visible,input:focus-visible{outline:3px solid #1f4e79;outline-offset:2px}
input{font:inherit;padding:8px 10px;border:1px solid #777;border-radius:6px;width:100%;max-width:360px}
nav{border-top:1px solid #ccc;margin-top:14px;padding-top:14px}[hidden]{display:none!important}
</style></head><body>
<header><b>Blind answer grading</b><span id="count"></span></header><div class="bar"><i id="fill"></i></div>
<main>
<section id="intro">
<p>An AI model watched a video and answered a question. You compare its answer with a <b>reference written by people</b>. You do not need the video.</p>
<ul>
<li>Judge the <b>meaning</b>. Wording, length and style do not matter.</li>
<li>Close names count as the same type: “car crash” and “road accident”, “gun shot” and “shooting”.</li>
<li>Different types stay different: “burglary” and “robbery”, “fighting” and “shooting”.</li>
<li>If the answer lists types only to say they did <b>not</b> happen, that does not count.</li>
<li>If the reference names several types, one right type is enough.</li>
<li>If the answer claims several types and one of them is right, choose Yes.</li>
<li>Do <b>not</b> ask whether the answer sounds reasonable. Ask only whether it <b>matches the reference</b>.</li>
<li>Do not look anything up, and do not discuss items with another grader until both are done.</li>
</ul>
<p>You start with five practice examples that tell you the right grade. They are not counted.</p>
<p>Your grades are saved in this browser as you go, so you can stop and come back.</p>
<p><label for="name">Your initials</label><br><input id="name" autocomplete="off" maxlength="20"></p>
<button class="main" id="start">Start grading</button><span id="err" role="alert"></span>
</section>
<section id="work" hidden>
<div class="box"><h2>Reference (written by people)</h2><p id="ref"></p></div>
<div class="box"><h2>Answer to grade</h2><p id="ans"></p></div>
<div class="q" id="q"></div><p class="hint" id="hint"></p>
<div id="opts"></div>
<div id="fb" hidden><p id="fbt" role="status"></p><button class="main" id="fbn">Continue</button></div>
<nav><button class="plain" id="back">← Back</button><button class="plain" id="next">Next →</button><button class="plain" id="finish">Save my grades to a file</button></nav>
</section>
<section id="end" hidden><h1 id="endt"></h1><p id="endp"></p>
<button class="main" id="save">Save my grades to a file</button><button class="plain" id="gap">Go to the first ungraded item</button></section>
</main>
<script>
const ITEMS = __ITEMS__, SAMPLE = "__SAMPLE__", STORE = "human-check-" + SAMPLE;
const Q = {
 judgement: {q: "Does the answer name the right type of anomaly?", hint: "Press 1, 2 or 0 on the keyboard, or click.",
  opts: [["match", "1  Yes"], ["mismatch", "2  No"], ["unsure", "0  Unsure"]]},
 description: {q: "Does the answer describe the same main event?", hint: "Partly = related, but incomplete or partly wrong. If the reference reports no anomaly, choose Yes when the answer also reports none. Keys: 1, 2, 3 or 0.",
  opts: [["yes", "1  Yes"], ["partial", "2  Partly"], ["no", "3  No"], ["unsure", "0  Unsure"]]}};
const PRACTICE = [
 {task: "judgement", reference: "An anomaly exists, specifically named Road accident.", answer: "An anomaly exists, specifically a car crash.", grade: "match", why: "A car crash is a road accident. Different words, same type."},
 {task: "judgement", reference: "An anomaly exists, specifically named Stealing.", answer: "An anomaly exists, specifically named Vandalism.", grade: "mismatch", why: "Both sentences look alike, but stealing and vandalism are different types."},
 {task: "judgement", reference: "An anomaly exists, specifically named Arson.", answer: "The video shows a man in a yard. There is no sign of arson, fighting or any other anomaly.", grade: "mismatch", why: "The word arson appears, but only to say that it did not happen."},
 {task: "description", reference: "A man in a grey coat breaks a shop window with a hammer and runs away.", answer: "People walk past a row of shops. Nothing unusual happens.", grade: "no", why: "The answer could be true of part of the video, but it misses the event in the reference."},
 {task: "description", reference: "Two men fight outside a bar until one falls and hits his head on the kerb.", answer: "A man falls down on the street outside a bar.", grade: "partial", why: "It reports the fall but misses the fight that caused it."}];
const $ = id => document.getElementById(id);
let mem = null; try { mem = JSON.parse(localStorage.getItem(STORE)); } catch (e) {}
let S = mem || {grader: "", at: 0, p: 0, grades: {}};
const practising = () => S.p < PRACTICE.length;
const keep = () => { try { localStorage.setItem(STORE, JSON.stringify(S)); } catch (e) {} };
const done = () => Object.keys(S.grades).length;
function show(id) { for (const s of ["intro", "work", "end"]) $(s).hidden = s !== id; }
function progress() { $("count").textContent = done() + " of " + ITEMS.length + " graded"; $("fill").style.width = 100 * done() / ITEMS.length + "%"; }
function draw() {
 progress(); $("fb").hidden = true; document.querySelector("nav").hidden = practising();
 if (!practising() && S.at >= ITEMS.length) {
  const left = ITEMS.length - done(); show("end");
  $("endt").textContent = left ? left + " still to grade" : "All graded. Thank you!";
  $("endp").textContent = "Save the file and keep it with the project. It holds your initials and your grades.";
  $("gap").hidden = !left; return; }
 const it = practising() ? PRACTICE[S.p] : ITEMS[S.at], q = Q[it.task]; show("work");
 $("ref").textContent = it.reference; $("ans").textContent = it.answer.trim() || "(empty answer)";
 $("q").textContent = q.q; $("hint").textContent = (practising() ? "Practice " + (S.p + 1) + " of " + PRACTICE.length : "Item " + (S.at + 1)) + ". " + q.hint;
 $("opts").replaceChildren(...q.opts.map(([v, t]) => { const b = document.createElement("button"); b.textContent = t;
  const on = (S.grades[it.id] || {}).grade === v; b.className = on ? "on" : ""; b.setAttribute("aria-pressed", on); b.onclick = () => grade(v); return b; }));
 $("back").disabled = S.at === 0; window.scrollTo(0, 0); }
function grade(v) {
 if (practising()) {
  if (!$("fb").hidden) return;
  const it = PRACTICE[S.p], t = Object.fromEntries(Q[it.task].opts)[it.grade].slice(3);
  $("fbt").textContent = (v === it.grade ? "Correct: " : "The right grade is ") + t + ". " + it.why;
  $("fb").hidden = false; $("fbn").focus(); return; }
 S.grades[ITEMS[S.at].id] = {grade: v, time: new Date().toISOString()}; S.at++; keep(); draw(); }
function move(d) { S.at = Math.max(0, Math.min(ITEMS.length, S.at + d)); keep(); draw(); }
function save() {
 const b = new Blob([JSON.stringify({sample: SAMPLE, grader: S.grader, grades: S.grades}, null, 1)], {type: "application/json"});
 const a = document.createElement("a"); a.href = URL.createObjectURL(b); a.download = "grades_" + (S.grader.replace(/[^\w-]+/g, "_") || "grader") + ".json"; a.click(); }
$("name").value = S.grader; if (done()) $("start").textContent = "Continue grading";
$("start").onclick = () => { const n = $("name").value.trim(); if (!n) { $("err").textContent = " Please enter your initials first."; $("name").focus(); return; } S.grader = n; keep(); $("start").blur(); draw(); };
$("fbn").onclick = () => { S.p++; keep(); $("fbn").blur(); draw(); };
$("back").onclick = () => move(-1); $("next").onclick = () => move(1); $("save").onclick = $("finish").onclick = save;
$("gap").onclick = () => { S.at = ITEMS.findIndex(i => !S.grades[i.id]); keep(); draw(); };
document.addEventListener("keydown", e => {
 if ($("work").hidden || e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
 const o = Q[(practising() ? PRACTICE[S.p] : ITEMS[S.at]).task].opts.find(o => o[1][0] === e.key); if (o) return grade(o[0]);
 if (practising()) return;
 if (e.key === "ArrowLeft") return move(-1); if (e.key === "ArrowRight") return move(1); });
progress();
</script></body></html>
"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--n-type", type=int, default=50)
    ap.add_argument("--n-event", type=int, default=50)
    ap.add_argument("--round", type=int, default=1, help="2, 3...: a new page from answers no earlier round used")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--score", nargs="+", metavar="GRADES")
    a = ap.parse_args()
    if a.build:
        build(a)
    elif a.score:
        score(a.score)
    else:
        ap.error("use --build or --score")
