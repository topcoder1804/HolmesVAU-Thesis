"""Native, editable PPTX of deck 2 (Fast-ATS), matching the Beamer deck in ../beamer/deck2_fastats.tex.
Every text, table, diagram and chart is a PowerPoint object (no slide images). Speaker notes come from the
\\note{} text of each Beamer frame.

usage: python build_deck2.py [out.pptx]
"""
import csv
import json
import math
import re
import sys
from pathlib import Path

from pptx.util import Inches, Pt
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.chart import XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.dml.color import RGBColor

from pptkit import *  # noqa: F401,F403

HERE = Path(__file__).resolve().parent
RES = HERE.parents[1] / "results" / "benchmark"
TEX = HERE.parent / "beamer" / "deck2_fastats.tex"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / "paper" / "final" / "Deck2_FastATS_Benchmark.pptx"
TITLE = "Fast-ATS: Anomaly-Focused Temporal Sampler for Efficient Video Anomaly Detection"
URL = "https://github.com/topcoder1804/HolmesVAU-Thesis"
SHADE = RGBColor(0xF4, 0xE1, 0xE4)
PINK = RGBColor(0xF3, 0xD3, 0xD8)
MID = RGBColor(0x8C, 0x8C, 0x8C)
LIGHTG = RGBColor(0xC8, 0xC8, 0xC8)


def notes():
    src = TEX.read_text()
    out = []
    for fr in re.findall(r"\\begin\{frame\}(.*?)\\end\{frame\}", src, re.S):
        n = re.search(r"\\note\{(.*)\}\s*$", fr, re.S)
        t = n.group(1).strip() if n else ""
        t = t.replace("\\%", "%").replace("~", " ").replace("---", "—").replace("--", "–").replace("\\,", " ")
        t = re.sub(r"\$([^$]*)\$", r"\1", t)
        t = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", t)
        out.append(t)
    return out


NOTES = notes()
D = Deck("Fast-ATS", "Yashwanth P  (IIT (BHU))", len(NOTES))
L, R, W = 0.3, 9.7, 9.4  # content margins


def S(title, n):
    return D.slide(title, n, NOTES[n - 1])


def link(shape, text_contains=URL[8:]):
    for p in shape.text_frame.paragraphs:
        for r in p.runs:
            if text_contains in r.text:
                r.hyperlink.address = URL


def heading(s, x, y, w, txt, size=BODY):
    h = para_height(f"<b>{txt}</b>", size, w)
    textbox(s, x, y, w, h + 0.05, f"<b>{txt}</b>", size)
    return y + h + 0.08


def box(s, x, y, w, h, lines, hot=False, size=12, name=None):
    b = rect(s, x, y, w, h, BHU if hot else BHULIGHT, BHU, MSO_SHAPE.ROUNDED_RECTANGLE, name=name, lw=1.0)
    b.adjustments[0] = 0.08
    shape_text(b, lines, size, WHITE if hot else INK)
    return b


def flow_boxes(s, y, h, specs, gap=0.32, size=12):
    tot = sum(w for w, _, _ in specs) + gap * (len(specs) - 1)
    x = (SW - tot) / 2
    prev = None
    for i, (w, lines, hot) in enumerate(specs):
        box(s, x, y, w, h, lines, hot, size, name=f"Step {i + 1}")
        if prev is not None:
            line(s, prev + 0.02, y + h / 2, x - 0.02, y + h / 2, BHUDARK, 1.5, arrow=True)
        prev = x + w
        x += w + gap


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


# ====================================================================== 1 title
s = D.slide(None, 1, NOTES[0])
tb = rect(s, 0.16, 1.28, 9.67, 1.80, BHU, shape=MSO_SHAPE.ROUNDED_RECTANGLE, name="Title box")
tb.adjustments[0] = 0.06
shape_text(tb, ["<b>Fast-ATS: Anomaly-Focused Temporal Sampler</b>", "<b>for Efficient Video Anomaly Detection</b>"], 26, WHITE)
tf = tb.text_frame
p = tf.add_paragraph(); fill_para(p, "<b>Benchmarked on UCF-Crime and XD-Violence</b>", 18, WHITE, PP_ALIGN.CENTER, space_before=6)
textbox(s, 1, 3.45, 8, 0.8, ["<b>Yashwanth P</b> (22084025)", "Supervisor: Dr. Amrita Chaturvedi"], 18, align=PP_ALIGN.CENTER, gap=4)
textbox(s, 1, 4.4, 8, 0.6, ["Department of Computer Science and Engineering", "IIT (BHU) Varanasi"], 12, align=PP_ALIGN.CENTER)
lk = textbox(s, 0.5, 5.2, 9, 0.4, "Code and results: <a><tt>github.com/topcoder1804/HolmesVAU-Thesis</tt></a>", 16, align=PP_ALIGN.CENTER, name="Repository link")
link(lk, "github.com")

# ====================================================================== 2
s = S("Holmes-VAU (CVPR 2025)", 2)
y = heading(s, L, 1.0, 4.6, "Long-term video anomaly understanding")
bullets(s, L, y, 4.6, ["<b>Task:</b> detect, localise and <a>explain</a> anomalies in long, untrimmed videos.",
                       "<b>Model:</b> 2B vision-language model (InternVL2) fine-tuned for anomalies.",
                       "<b>Data:</b> HIVAU-70k, with clip-, event- and video-level text."])
y = heading(s, 5.15, 1.0, 4.55, "Why it is the right baseline")
bullets(s, 5.15, y, 4.55, ["CCTV incidents unfold over <b>minutes</b>, not seconds.",
                           "It handles long videos by <b>choosing which frames</b> the language model sees.",
                           "Reported: UCF-Crime AUC <b>88.96</b>, XD-Violence AP <b>87.68</b>."])

# ====================================================================== 3
s = S("How Holmes-VAU Works", 3)
flow_boxes(s, 1.05, 0.8, [(1.3, ["<b>Video</b>", "T frames"], False), (1.55, ["<b>InternViT</b>", "every 16th frame"], False),
                          (1.4, ["<b>UR-DMU</b>", "score per frame"], False), (1.3, ["<b>ATS</b>", "pick 12 frames"], True),
                          (1.55, ["<b>InternVL2-2B</b>", "explanation"], False)], gap=0.3)
block(s, L, 2.45, 4.55, "What ATS fixes", ["Uniform sampling of a 10-minute video spends 11 of 12 frames on normal footage and can skip a 5-second event."])
block(s, 5.15, 2.45, 4.55, "What ATS costs", ["The encoder must run on every 16th frame first: about <b>1,100 passes</b> for a 10-minute, 30 fps video."])

# ====================================================================== 4
s = S("The ATS Sampler", 4)
heading(s, L, 1.0, W, "Uniform sampling in cumulative-score space")
textbox(s, L, 1.55, W, 0.5, "<i>C</i>(<i>t</i>) = Σ<sub><i>i</i> ≤ <i>t</i></sub> (<i>s</i><sub><i>i</i></sub> + <i>τ</i>),     <i>τ</i> = 0.1",
        20, align=PP_ALIGN.CENTER, name="Equation 1")
textbox(s, L, 2.1, W, 0.5, "<i>t</i><sub><i>k</i></sub> = <i>C</i><sup>−1</sup>( 1 + (<i>k</i> − 1)(<i>C</i>(<i>T</i>) − 1) / (<i>K</i> − 1) ),     <i>k</i> = 1, …, <i>K</i>",
        20, align=PP_ALIGN.CENTER, name="Equation 2")
textbox(s, L, 2.75, W, 0.35, "<i>s</i><sub><i>i</i></sub>: UR-DMU score of candidate <i>i</i>;  <i>T</i>: number of candidates;  <i>K</i> = 12 frames.", SMALL)
bullets(s, L, 3.3, W, ["<b>Effect:</b> a high-score region makes <i>C</i>(<i>t</i>) rise steeply, so more of the <i>K</i> levels fall inside it.",
                       "<b>Versus top-<i>k</i>:</b> top-<i>k</i> takes 12 frames from one burst; ATS keeps some coverage elsewhere.",
                       "<b>Cost:</b> <i>C</i>(<i>T</i>) needs <a>every</a> candidate scored, so encoder work is linear in video length."])
textbox(s, L, 6.8, W, 0.3, "<s>Source: released implementation, </s><s><tt>holmesvau/ATS/Temporal_Sampler.py</tt></s><s>.</s>", SCRIPT)

# ====================================================================== 5
s = S("Three Limitations of ATS", 5)
y = numbered(s, L, 1.05, W, ["<b>Cost grows with length.</b> Every 16th frame is encoded before choosing: up to 211 s for one 4.5-minute video on a T4.",
                             "<b>One pass only.</b> The language model cannot ask for more frames; if the event is skipped, the explanation uses the wrong frames.",
                             "<b>Sampler quality is unmeasured.</b> The paper reports detection and text metrics, not whether the 12 frames contain the anomaly."])
block(s, 0.16, y + 0.3, 9.67, "This work", ["Fast-ATS addresses (1). The benchmark adds the missing measurement for (3). (2) is future work."])

# ====================================================================== 6
s = S("From Pilot to Benchmark", 6)
y = heading(s, L, 1.0, 4.6, "Pilot: 5 example videos")
y1 = bullets(s, L, y, 4.6, ["Fast-ATS cut mean end-to-end time by <a><b>39%</b></a> on a T4 (102.4 s → 62.4 s).",
                            "But: no anomaly timestamps, no reference text, no detection metric.",
                            "Faster, yes. <b>Still correct?</b> Unknown."])
y = heading(s, 5.15, 1.0, 4.55, "This work: official test sets")
y2 = bullets(s, 5.15, y, 4.55, ["<b>UCF-Crime</b> for tuning.", "<b>XD-Violence</b> held out, settings unchanged.",
                                "Frame-level labels and HIVAU-70k reference answers."])
block(s, 0.16, max(y1, y2) + 0.3, 9.67, "Question", ["At a fraction of the encoder cost, does Fast-ATS still find the anomaly, detect it, and support the same explanation?"])

# ====================================================================== 7
s = S("Fast-ATS: Coarse to Fine", 7)
X0, XW = 1.75, 7.6
X = lambda v: X0 + v / 100 * XW  # noqa: E731
rows = {"ATS": 1.2, "1. Coarse": 1.65, "2. Refine": 2.1, "3. Select": 2.55}
for a, b in [(22, 36), (64, 78)]:
    rect(s, X(a), 0.98, X(b) - X(a), 1.8, SHADE, name="Refined region")
for lab, yy in rows.items():
    textbox(s, 0.2, yy - 0.15, X0 - 0.3, 0.3, f"<b>{lab}</b>", 12, align=PP_ALIGN.RIGHT)
    line(s, X0, yy, X0 + XW, yy, LIGHTG, 0.75)
for v in [i * 2.5 for i in range(41)]:
    line(s, X(v), rows["ATS"] - 0.07, X(v), rows["ATS"] + 0.07, BLUE, 0.75)
for v in [i * 7.5 for i in range(14)]:
    line(s, X(v), rows["1. Coarse"] - 0.07, X(v), rows["1. Coarse"] + 0.07, INK, 0.75)
for a in (22, 64):
    for v in [a + i * 2.5 for i in range(6)]:
        line(s, X(v), rows["2. Refine"] - 0.08, X(v), rows["2. Refine"] + 0.08, BHU, 1.5)
for v in (24, 27, 30, 33, 66, 69, 73, 76):
    dot(s, X(v), rows["3. Select"], 0.055, BHU)
for v in (10, 40, 60, 90):
    dot(s, X(v), rows["3. Select"], 0.055, BLUE)
y = numbered(s, L, 3.1, W, ["<b>Coarse scan:</b> every <b>48th</b> frame, scored by UR-DMU (3× fewer calls).",
                            "<b>Refine:</b> up to 4 peaks, ≥8 s apart; every 16th frame within <b>±8 s</b>.",
                            "<b>Select:</b> 8 ATS frames from everything scored <a>+ 4 uniform</a> context frames."], gap=0.08)
textbox(s, L, y + 0.05, W, 0.3, "<s>Shaded: refined regions. Maroon dots: anomaly frames; blue dots: uniform context frames.</s>", SCRIPT)

# ====================================================================== 8
s = S("Fast-ATS-D: Spread-Out Selection", 8)
y = bullets(s, L, 1.0, W, ["<b>Problem:</b> density sampling <a>bunches</a> frames inside the strongest burst; a second, weaker event can get none.",
                           "<b>Rule:</b> rank scored frames by anomaly score; take each one only if it is at least <i>N</i>/(2<i>K</i>) frames from all chosen ones, until 8 are picked; add 4 uniform frames.",
                           "<b>Cost:</b> <b>none extra</b>. Same frames as Fast-ATS, re-scored jointly; only the final pick changes."])
b = block(s, 0.16, y + 0.25, 9.67, "Selection",
          ["<i>S</i> = {top scores with |<i>f</i><sub><i>i</i></sub> − <i>f</i><sub><i>j</i></sub>| ≥ <i>N</i>/2<i>K</i>}  ∪  {4 uniform},     <i>K</i> = 12"], body_h=0.55)
s.shapes[-1].text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER

# ====================================================================== 9
s = S("Data and Samplers", 9)
y = heading(s, L, 1.0, 4.4, "Test sets")
_, y = booktabs(s, L, y, [2.1, 1.05, 1.3], [["Set", "Videos", "Anomalous"], ["UCF-Crime", "290", "140"],
                                            ["XD-Violence<sup>†</sup>", "800", "500"], ["HIVAU-70k QA", "150", "both"]],
                size=SMALL, header=True, aligns="lrr", name="Test sets")
s.shapes[-1].table.cell(0, 0).text_frame.paragraphs[0].runs[0].font.bold = False
for j in range(3):
    for r in s.shapes[-1].table.cell(0, j).text_frame.paragraphs[0].runs: r.font.bold = False
textbox(s, L, y + 0.08, 4.5, 0.5, "<sup>†</sup>Held out, settings unchanged; 799 of 800 videos decoded.", SCRIPT)
y = heading(s, 5.1, 1.0, 4.6, "Nine samplers, 12 frames each")
bullets(s, 5.1, y, 4.6, ["Uniform, Random: no scoring", "Top-<i>k</i>, Top-<i>k</i> + spacing", "<b>ATS</b>: Holmes-VAU original",
                         "Coarse-ATS: every 48th frame only", "<o>Fast-ATS</o>, <o>Fast-ATS (joint)</o>, <o>Fast-ATS-D</o>"], SMALL, gap=3)

# ====================================================================== 10
s = S("Exact Replay", 10)
flow_boxes(s, 1.05, 1.15, [(1.95, ["<b>Cache</b>", "CLS of every 16th frame, once (GPU)"], False),
                           (1.95, ["<b>Replay</b>", "each sampler picks from the grid (CPU)"], False),
                           (1.95, ["<b>Measure</b>", "AUC/AP, evidence, encoder calls"], False),
                           (1.95, ["<b>Explain</b>", "HolmesVAU-2B on the 12 frames"], True)], gap=0.35)
bullets(s, L, 2.65, W, ["<b>Exact:</b> the encoder treats frames independently, so a cached feature equals a live one. Only the small scorer is re-run.",
                        "<b>Fair:</b> same model, prompt and 12-frame budget; cost counted as encoder calls, timed on a T4.",
                        "<b>Practical:</b> 1,090 videos × 9 samplers without days of GPU time."])

# ====================================================================== 11
s = S("Evaluation Metrics", 11)
gs, y = booktabs(s, L, 1.0, [1.75, 2.95, 4.7],
                 [["Question", "Metric", "How"],
                  ["Detection", "AUC (UCF), AP (XD)", "Frame-level scores against official labels, as in the paper"],
                  ["Evidence", "<b>Event hit</b>, precision", "Share of anomaly events with ≥1 selected frame; share of frames inside an anomaly"],
                  ["Cost", "Encoder calls per video", "Frames through InternViT before the LLM; seconds from T4 timings"],
                  ["Explanation", "Judgement, category, BLEU-4, METEOR, ROUGE-L, CIDEr", "HolmesVAU-2B answers vs HIVAU-70k references"]],
                 size=SMALL, aligns="lll", name="Metrics")
for i, h in enumerate([0.4, 0.62, 0.62, 0.62, 0.9]):
    gs.table.rows[i].height = Inches(h)
    for j in range(3): gs.table.cell(i, j).vertical_anchor = MSO_ANCHOR.TOP
textbox(s, L, 4.75, W, 0.5, "EventHit = (1 / |<i>E</i>|) Σ<sub><i>e</i> ∈ <i>E</i></sub> <b>1</b>[ ∃ <i>f</i> ∈ <i>S</i> : <i>f</i> ∈ <i>e</i> ]",
        20, align=PP_ALIGN.CENTER, name="EventHit equation")

# ====================================================================== 12
s = S("Reproducing the Baseline", 12)
_, y = booktabs(s, 1.2, 1.05, [2.9, 2.0, 2.7], [["Setting", "UCF-Crime AUC", "Note"], ["Paper (reported)", "88.96", "Holmes-VAU, CVPR 2025"],
                                                 ["Released code, as shipped", "86.96 ± 0.12", "3 runs; scorer dropout left on"],
                                                 ["<b>Eval mode (ours)</b>", "<o>86.63</o>", "Dropout off; deterministic"]],
                size=SMALL, aligns="lcl", name="Baseline")
bullets(s, L, y + 0.45, W, ["The released code never switches the scorer to evaluation mode, so scores change run to run.",
                            "The <b>eval-mode</b> result is the baseline for every sampler.",
                            "The 2.3-point gap shifts absolute numbers, <b>not comparisons</b>: all samplers share one scorer and one feature cache."])


# ====================================================================== detection charts (13, 18)
def det_slide(n, title, ds, metric, txt):
    s = S(title, n)
    rows = [r for r in read_csv(RES / ds / "detection.csv") if "released" not in r["schedule"]]
    sp = sorted([r for r in rows if r["schedule"].startswith("Sparse")], key=lambda r: float(r["vit_per_video"]))
    de = [r for r in rows if r["schedule"].startswith("Dense")][0]
    ff = [r for r in rows if r["schedule"] == "Fast-ATS"][0]
    fj = [r for r in rows if r["schedule"] == "Fast-ATS (joint)"][0]
    P = lambda r: (round(float(r["vit_per_video"]), 1), round(float(r[metric]), 2))  # noqa: E731
    lo = math.floor(min(float(r[metric]) for r in sp)) - 0.5
    hi = math.ceil(max(float(de[metric]), float(fj[metric]))) + 0.5
    scatter(s, 0.15, 0.95, 5.95, 5.9, [
        dict(name="Sparse grid only (stride 32 to 128)", pts=[P(r) for r in sp], color=MID, line=True, msize=5),
        dict(name="ATS (dense, stride 16)", pts=[P(de)], color=BLUE, marker="square", msize=9, labels={0: f"{float(de[metric]):.2f}"}),
        dict(name="Fast-ATS (separate scoring)", pts=[P(ff)], color=BHU, hollow=True, msize=8,
             labels={0: f"{float(ff[metric]):.2f}"}, label_pos=XL_LABEL_POSITION.RIGHT, label_color=INK),
        dict(name="Fast-ATS (joint scoring)", pts=[P(fj)], color=BHU, msize=9, labels={0: f"{float(fj[metric]):.2f}"}),
    ], "Encoder calls per video", f"Frame-level {metric} (%)", xr=(0, 300 if ds == "ucf" else 200), yr=(lo, hi),
        xmajor=50, ymajor=1, name=f"Detection chart {ds}", numfmt="0")
    bullets(s, 6.2, 1.9, 3.5, txt, SMALL, gap=4)


det_slide(13, "Detection: UCF-Crime", "ucf", "AUC",
          ["Thinning the grid alone <b>loses AUC</b> steadily.", "Fast-ATS (joint): <o>86.76</o> at <b>130</b> calls.",
           "Dense ATS: 86.63 at 240 calls.", "<a>−46%</a> encoder calls, no loss.", "Joint scoring beats separate scoring (85.96)."])


# ====================================================================== evidence tables (14, 19)
def evid_slide(n, title, cap, rows, txt):
    s = S(title, n)
    textbox(s, L, 0.95, W, 0.35, cap, SMALL, align=PP_ALIGN.CENTER)
    body = [["Sampler", "Event hit (%)", "Precision (%)", "Calls / video"]] + rows
    body[5][0] = "<b>ATS (Holmes-VAU)</b>"
    body[-1] = [f"<o>{v}</o>" for v in body[-1]]
    _, y = booktabs(s, 1.1, 1.35, [2.75, 1.85, 1.85, 1.75], body, size=SMALL, highlight=(len(body) - 1,), name="Evidence table")
    bullets(s, L, y + 0.3, W, txt, SMALL, gap=4)


evid_slide(14, "Evidence: UCF-Crime", "140 anomalous videos, 12 frames per sampler",
           [["Uniform", "94.3", "21.3", "0"], ["Random", "79.7", "19.1", "0"], ["Top-<i>k</i>", "66.8", "46.5", "240"],
            ["Top-<i>k</i> + spacing", "90.7", "28.6", "240"], ["ATS", "88.9", "24.5", "240"], ["Coarse-ATS", "89.6", "23.3", "80"],
            ["Fast-ATS", "89.6", "24.7", "130"], ["Fast-ATS (joint)", "88.6", "24.9", "130"], ["Fast-ATS-D", "88.9", "30.7", "130"]],
           ["Fast-ATS-D: <b>same coverage</b> as ATS, <b>+6.2 points</b> precision, <b>46%</b> fewer calls.",
            "Uniform covers more events (long anomalies), but only 21% of its frames show them."])

# ====================================================================== 15 examples (native drawing)
s = S("Example: Short Events", 15)
ex = {x["id"]: x for x in json.load(open(RES / "ucf" / "explorer.json"))}


def nice_step(span):
    for st in (5, 10, 20, 25, 50, 100):
        if span / st <= 7:
            return st
    return 200


def panel(s, x, y, w, h, vid, name):
    e = ex[vid]
    n, fps = e["n"], e["fps"]
    T = n / fps
    px0, px1 = x + 0.55, x + w - 1.35          # plot area
    py0, py1 = y + 0.3, y + h - 0.35
    Y = lambda v: py1 - (v + 0.6) / 1.65 * (py1 - py0)  # noqa: E731
    XX = lambda t: px0 + t / T * (px1 - px0)  # noqa: E731
    textbox(s, px0 - 0.05, y, w, 0.3, f"{name} ({vid.split('_')[0]}, {T:.0f} s)", 11)
    for a, b in e["events"]:
        rect(s, XX(a / fps), py0, XX(b / fps) - XX(a / fps), py1 - py0, PINK, name="Ground-truth event")
    for v in (0, 0.5, 1):
        line(s, px0, Y(v), px1, Y(v), RGBColor(0xE6, 0xE6, 0xE6), 0.5)
        textbox(s, px0 - 0.45, Y(v) - 0.11, 0.4, 0.22, f"{v:g}", 9, align=PP_ALIGN.RIGHT, inset=0)
    st = nice_step(T)
    for t in range(0, int(T) + 1, st):
        textbox(s, XX(t) - 0.25, py1 + 0.02, 0.5, 0.2, f"{t}", 9, align=PP_ALIGN.CENTER, inset=0)
    line(s, px0, py1, px1, py1, RGBColor(0x55, 0x55, 0x55), 0.75)
    line(s, px0, py0, px0, py1, RGBColor(0x55, 0x55, 0x55), 0.75)
    lab = textbox(s, px0 - 0.62, (py0 + py1) / 2 - 0.12, 0.5, 0.24, "Score", 9, align=PP_ALIGN.CENTER, inset=0)
    lab.rotation = 270
    pts = [(XX(i * 16 / fps), Y(v)) for i, v in enumerate(e["score"])]
    fb = s.shapes.build_freeform(Inches(pts[0][0]), Inches(pts[0][1]), scale=1.0)
    fb.add_line_segments([(Inches(a), Inches(b)) for a, b in pts[1:]], close=False)
    poly = fb.convert_to_shape()
    poly.fill.background(); poly.line.color.rgb = INK; poly.line.width = Pt(1.0); poly.name = "Anomaly score"
    for m, c, yv in [("Uniform", MID, -0.15), ("ATS", BLUE, -0.32), ("Fast-ATS-D", BHU, -0.49)]:
        k = 0
        for f in e["sel"][m]:
            inside = any(a <= f <= b for a, b in e["events"])
            k += inside
            dot(s, XX(f / fps), Y(yv), 0.04, c if inside else WHITE, c, 0.75)
        textbox(s, px1 + 0.05, Y(yv) - 0.1, 1.3, 0.2, f"{m}  {k}/12", 9, c, inset=0)
    return py1


panel(s, 0.15, 0.95, 6.3, 2.95, "RoadAccidents020_x264", "Road accident")
yb = panel(s, 0.15, 3.85, 6.3, 2.95, "Shoplifting005_x264", "Shoplifting")
textbox(s, 0.7, yb + 0.22, 4.8, 0.25, "Time (s)", 10, align=PP_ALIGN.CENTER)
y = bullets(s, 6.55, 2.2, 3.15, ["Shaded: ground-truth event. Filled dot: frame inside it.",
                                 "<b>Road accident:</b> ATS 0 of 12 frames on the crash; <o>Fast-ATS-D 3</o>.",
                                 "<b>Shoplifting:</b> ATS 1; <o>Fast-ATS-D 4</o>."], SMALL, gap=4)
textbox(s, 6.55, y + 0.15, 3.15, 0.5, "<s>Chosen examples; the averages are the evidence.</s>", SCRIPT)

# ====================================================================== 16 ablation
s = S("Ablation: 216 Settings", 16)
sw = read_csv(RES / "ucf" / "sweep.csv")
ev = {r["method"]: r for r in json.load(open(RES / "ucf" / "summary.json"))["evidence"]["12"]}
E = lambda m: [(round(ev[m]["vit_per_video"], 1), round(ev[m]["event_hit"], 1))]  # noqa: E731
scatter(s, 0.15, 0.95, 5.75, 5.95, [
    dict(name="One Fast-ATS setting (216)", pts=[(round(float(r["vit_per_video"]), 1), round(float(r["event_hit"]), 1)) for r in sw],
         color=LIGHTG, msize=4),
    dict(name="Uniform", pts=E("Uniform"), color=MID, marker="diamond", msize=8, labels={0: f"Uniform {ev['Uniform']['event_hit']:.1f}"},
         label_pos=XL_LABEL_POSITION.RIGHT),
    dict(name="Coarse-ATS", pts=E("Coarse-ATS (s=48)"), color=MID, marker="triangle", msize=8,
         labels={0: f"Coarse-ATS {ev['Coarse-ATS (s=48)']['event_hit']:.1f}"}),
    dict(name="ATS", pts=E("ATS (Holmes-VAU)"), color=BLUE, marker="square", msize=8,
         labels={0: f"ATS {ev['ATS (Holmes-VAU)']['event_hit']:.1f}"}, label_pos=XL_LABEL_POSITION.RIGHT),
    dict(name="Fast-ATS (default)", pts=E("Fast-ATS"), color=BHU, msize=8, labels={0: f"Fast-ATS {ev['Fast-ATS']['event_hit']:.1f}"}),
    dict(name="Fast-ATS-D", pts=E("Fast-ATS-D"), color=BHU, marker="star", msize=10,
         labels={0: f"Fast-ATS-D {ev['Fast-ATS-D']['event_hit']:.1f}"}, label_pos=XL_LABEL_POSITION.BELOW),
], "Encoder calls per video", "Event hit, 12 frames (%)", xr=(0, 300), yr=(76, 96), xmajor=50, ymajor=4,
    legend=False, name="Sweep chart", numfmt="0")
textbox(s, 6.1, 1.7, 3.6, 0.3, "<b>Context frames</b> (mean event hit)", SCRIPT)
_, y = booktabs(s, 6.1, 2.0, [1.6, 1.0], [["2 frames", "84.2"], ["<b>4 frames</b>", "<b>88.0</b>"], ["6 frames", "81.2"]],
                size=SCRIPT, header=False, name="Context frames")
textbox(s, 6.1, y + 0.2, 3.6, 0.3, "<b>Coarse stride</b>", SCRIPT)
booktabs(s, 6.1, y + 0.5, [1.5, 1.05, 0.85], [["Scan", "Event hit", "Calls"], ["every 32nd", "84.4", "157"],
                                              ["<b>every 48th</b>", "<b>85.5</b>", "<b>127</b>"], ["every 64th", "84.4", "113"],
                                              ["every 96th", "83.5", "100"]], size=SCRIPT, name="Coarse stride")
for j in range(3):
    for r in s.shapes[-1].table.cell(0, j).text_frame.paragraphs[0].runs: r.font.bold = False

# ====================================================================== 17 length
s = S("Cost vs Video Length", 17)
pv = [r for r in read_csv(RES / "ucf" / "per_video.csv") if r["k"] == "12"]
ser = []
for m, c, lab in [("ATS (Holmes-VAU)", BLUE, "ATS"), ("Fast-ATS-D", BHU, "Fast-ATS-D")]:
    pts = [(round(float(r["duration_s"]) / 60, 3), round(float(r["sel_s"]), 3)) for r in pv if r["method"] == m and float(r["sel_s"]) > 0]
    ser.append(dict(name=lab, pts=pts, color=c, msize=3))
scatter(s, 0.15, 0.95, 5.75, 5.95, ser, "Video length (min)", "Selection time per video (s, T4)", xlog=True, ylog=True,
        xr=(0.1, 100), yr=(1, 1000), legend_pos=XL_LEGEND_POSITION.TOP, name="Length chart")
bullets(s, 6.1, 2.0, 3.6, ["ATS cost grows <b>linearly</b> with length.", "Fast-ATS-D grows at about a third of the rate.",
                           "Whole UCF test set: <a><b>2.2 h → 1.2 h</b></a>.", "Videos over 5 min: <a><b>−62%</b></a>."], BODY, gap=5)

# ====================================================================== 18, 19
det_slide(18, "Detection: XD-Violence (Held Out)", "xd", "AP",
          ["Settings <b>unchanged</b> from UCF-Crime.", "Fast-ATS (joint): <o>86.85</o> at <b>105</b> calls.",
           "Dense ATS: 86.90 at 183 calls.", "<a>−43%</a> encoder calls.", "Separate scoring: 85.99."])
evid_slide(19, "Evidence: XD-Violence (Held Out)", "500 anomalous videos, 12 frames per sampler",
           [["Uniform", "85.3", "44.5", "0"], ["Random", "78.7", "43.1", "0"], ["Top-<i>k</i>", "68.3", "74.0", "183"],
            ["Top-<i>k</i> + spacing", "86.8", "56.8", "183"], ["ATS", "85.3", "51.3", "183"], ["Coarse-ATS", "84.6", "48.3", "61"],
            ["Fast-ATS", "83.2", "49.1", "105"], ["Fast-ATS (joint)", "83.7", "50.2", "105"], ["Fast-ATS-D", "83.5", "57.2", "105"]],
           ["Fast-ATS-D: <b>+5.9 points</b> precision, <b>−1.8</b> coverage, <b>43%</b> fewer calls.",
            "The precision gain carries over to unseen data."])

# ====================================================================== 20 explanations
s = S("Explanation Quality", 20)
textbox(s, L, 0.95, W, 0.35, "60 UCF-Crime + 90 XD-Violence videos; HolmesVAU-2B, greedy decoding", SMALL, align=PP_ALIGN.CENTER)
body = [["Sampler", "Judg.", "Cat.", "BLEU-4", "METEOR", "ROUGE-L", "CIDEr", "Calls"],
        ["Uniform", "88.0", "57.7", "8.62", "24.61", "26.20", "13.40", "0"],
        ["Top-<i>k</i>", "90.7", "62.9", "8.89", "24.79", "26.39", "12.95", "228"],
        ["<b>ATS</b>", "86.7", "56.7", "8.70", "25.22", "26.74", "13.51", "228"],
        ["Fast-ATS", "88.0", "56.7", "8.95", "24.83", "26.43", "13.12", "122"],
        ["<o>Fast-ATS-D</o>", "<o>89.3</o>", "<o>60.8</o>", "<o>9.20</o>", "<o>25.47</o>", "26.73", "8.73", "<o>122</o>"]]
_, y = booktabs(s, 0.55, 1.35, [1.85, 0.85, 0.85, 1.0, 1.15, 1.2, 0.95, 0.85], body, size=SCRIPT + 1, highlight=(5,), name="Explanation table")
y = bullets(s, L, y + 0.35, W, ["Fast-ATS-D vs ATS: category <b>+4.1</b> (95% CI −1.0 to +10.3), not significant.",
                                "XD-Violence alone: <b>+6.6</b> (CI +1.6 to +13.1).",
                                "<b>As accurate at about half the cost</b>; a clear quality gain is not yet shown."], SMALL, gap=4)
textbox(s, L, y + 0.15, W, 0.3, "<s>Judg.: anomalous/normal accuracy. Cat.: category accuracy. CI: paired bootstrap, 5,000 resamples.</s>", SCRIPT)

# ====================================================================== 21 summary
s = S("Summary of Results", 21)
y = heading(s, L, 1.0, 4.6, "UCF-Crime")
y1 = bullets(s, L, y, 4.6, ["<b>Cost:</b> <a>−46%</a> encoder calls (240 → 130); −62% time on videos over 5 min.",
                            "<b>Detection:</b> AUC 86.76 vs 86.63.", "<b>Evidence:</b> precision 30.7% vs 24.5%, same coverage.",
                            "<b>8 frames:</b> +7.1 points coverage."], SMALL, gap=4)
y = heading(s, 5.15, 1.0, 4.55, "XD-Violence (held out)")
y = bullets(s, 5.15, y, 4.55, ["<b>Cost:</b> <a>−43%</a> encoder calls.", "<b>Detection:</b> AP 86.85 vs 86.90.",
                               "<b>Evidence:</b> precision +5.9, coverage −1.8."], SMALL, gap=4)
y = heading(s, 5.15, y + 0.1, 4.55, "Explanations (150 videos)")
y2 = bullets(s, 5.15, y, 4.55, ["Equal accuracy at half the cost; category +4.1, not significant."], SMALL)
block(s, 0.16, max(y1, y2) + 0.3, 9.67, "Caveats",
      ["On UCF-Crime, uniform sampling covers more events (94.3%) because anomalies are long; at 16 frames ATS edges ahead on coverage."], SMALL)

# ====================================================================== 22 future work
s = S("Future Work", 22)
y = numbered(s, L, 1.05, W, ["<b>Evidence feedback loop.</b> After a draft explanation, a gate flags unsupported claims or low confidence. Only then are a few frames fetched near the gap, and the model revises or abstains. Paid for by the <a>~106 encoder calls</a> saved per video.",
                             "<b>Grounding labels.</b> Mark the time interval that supports each reference claim in a HIVAU-70k subset, so claim accuracy replaces BLEU and CIDEr.",
                             "<b>Larger study.</b> More than 150 videos, LLM or human judgement of correctness, and the 8B Holmes-VAU model."])
block(s, 0.16, y + 0.25, 9.67, "Success criterion", ["A statistically significant gain in category or claim accuracy over ATS (paired bootstrap), at no more than ATS cost."])
lk = textbox(s, L, 6.75, W, 0.35, "<s>Code, results and data/model instructions: </s><b><tt>github.com/topcoder1804/HolmesVAU-Thesis</tt></b>", SCRIPT)
link(lk, "github.com")

D.prs.core_properties.title = TITLE
D.prs.core_properties.author = "Yashwanth P"
D.save(OUT)
print("wrote", OUT, len(D.prs.slides), "slides")
