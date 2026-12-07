"""Builds presentation-script LaTeX files for deck 2 (benchmark) and deck 3 (related work)
from the Beamer sources: each frame's title and \\note{} text, plus on-screen cues,
transitions and likely questions."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BEAMER = HERE.parents[1] / "decks" / "beamer"
WPM = 140


def tex(s):
    s = s.replace("\\", "/").replace("&", "\\&").replace("%", "\\%").replace("#", "\\#").replace("_", "\\_")
    s = s.replace("$", "\\$").replace("~", "\\textasciitilde{}").replace("±", "$\\pm$").replace("→", "$\\rightarrow$")
    s = s.replace("−", "--").replace("×", "$\\times$")
    return s


def slides(fname):
    """(title, note) for every frame of a Beamer file; the title frame uses the deck title."""
    src = (BEAMER / fname).read_text()
    deck_title = re.search(r"\\title\[[^]]*\]\{(.*?)\}\n", src).group(1)
    out = []
    for fr in re.findall(r"\\begin\{frame\}(.*?)\\end\{frame\}", src, re.S):
        m = re.match(r"(?:\[[^]]*\])?\{([^}]*)\}", fr)
        title = m.group(1) if m else deck_title
        n = re.search(r"\\note\{(.*)\}\s*$", fr, re.S)
        out.append((title.replace("--", "-"), n.group(1).strip() if n else ""))
    return out


CUES2 = [
    "Title slide. Introduce yourself and the supervisor.",
    "Left column: what Holmes-VAU does. Right column: why it is the baseline.",
    "Walk along the pipeline left to right; stop on the maroon ATS box; then the two blocks.",
    "Point to the two formulas, then read the three bullets.",
    "Three numbered limitations; end on the This work block.",
    "Left: the 39% pilot result. Right: the test sets. Then the Question block.",
    "Follow the four rows of the diagram top to bottom, then the three steps.",
    "Three bullets: problem, rule, cost; then the selection formula.",
    "Left: test-set table. Right: the nine samplers, ours in maroon.",
    "Follow the four boxes left to right, then the three bullets.",
    "Read the table row by row; end on the EventHit formula.",
    "The three rows of the table: paper, released, eval mode.",
    "Blue square (dense ATS), grey line (thinner grids), then the maroon joint point.",
    "Highlighted bottom row first, then compare with the ATS row.",
    "Top panel (road accident), then bottom panel (shoplifting); count the filled dots.",
    "The grey cloud of 216 settings, then the two small tables.",
    "The two bands of dots, then the 2.2 h to 1.2 h and -62% numbers.",
    "Same chart as UCF-Crime; say held out clearly.",
    "Highlighted bottom row; precision +5.9, coverage -1.8.",
    "Judgement and category columns first, then the bullets with the intervals.",
    "Left column UCF-Crime, right column XD-Violence and explanations, then the caveat.",
    "Three numbered steps; spend most time on step 1; end on the success criterion.",
]
TRANS2 = [
    "Let me start with the system I build on.",
    "Here is how it works.",
    "The sampler is the key part, so here it is precisely.",
    "That cost leads to the limitations I target.",
    "My earlier pilot attacked the first one.",
    "So here is the method.",
    "One weakness remained, which led to a variant.",
    "Now, how I tested them.",
    "To run nine samplers on 1,090 videos, I needed a trick.",
    "And these are the four measurements.",
    "First, a check of the baseline itself.",
    "With that baseline fixed, the detection results.",
    "Detection is unchanged. But are the frames any better?",
    "Two concrete examples make this visible.",
    "Were my default settings just lucky? I checked.",
    "And the saving depends on video length.",
    "Now the held-out dataset, with settings unchanged.",
    "And the evidence on XD-Violence.",
    "Finally: does any of this change what the model says?",
    "Let me pull the results together.",
    "So what comes next?",
    "Thank you. I am happy to take questions.",
]
CUES3 = [
    "Title slide.",
    "Left block (anomaly models), right block (keyframe selection), then the bottom line.",
    "Holmes-VAU row, then SAAF; end on the Takeaway block.",
    "AKS, Q-Frame, VideoMiner rows; end on the Prior art block.",
    "Explain the four column headings, then read along the highlighted Fast-ATS-D row.",
    "Three numbered contributions, then the Still missing block.",
    "Three bullets, then the Next block.",
]
TRANS3 = [
    "I grouped what I found into two families.",
    "First, anomaly models that choose frames.",
    "Second, keyframe selection for video LLMs.",
    "Putting all five side by side.",
    "So what exactly does this thesis add?",
    "To sum up.",
    "Thank you.",
]

QA2 = [
    ("What are AUC and AP here?",
     "Both are computed on the frame-level anomaly-score curve over the whole test set. AUC is the probability that a random anomalous frame scores above a random normal frame (UCF-Crime convention). AP averages precision over the ranked frames and punishes false alarms near the top (XD-Violence convention)."),
    ("Why is your baseline 2.3 points below the paper?",
     "The released code leaves dropout on at test time, so scores vary run to run (86.84--87.08). I switched it to eval mode for a deterministic 86.63. The remaining gap is likely the paper's unreleased evaluation setup; it shifts absolute numbers but not comparisons, because all samplers share one scorer and one feature cache."),
    ("How do you keep scores identical across samplers?",
     "With dropout off, the scorer is a fixed function, and every sampler reads the same cached encoder features, so identical inputs give identical scores. Fast-ATS (joint) feeds a different sequence on purpose; that difference is the method, not noise."),
    ("Is the replay really the same as running live?",
     "Yes for the encoder: it processes frames independently, so a cached feature equals a live one. The only part re-run per sampler is the small UR-DMU scorer on exactly the frames that sampler would encode."),
    ("Why does uniform sampling cover more events on UCF-Crime?",
     "UCF-Crime anomalies are long (median 15% of a video), so evenly spread frames usually hit them, but only about a fifth of those frames show the anomaly. That is why precision is reported beside event hit."),
    ("How is explanation quality judged?",
     "Against HIVAU-70k reference answers: anomalous/normal accuracy and category accuracy via keyword matching, plus BLEU-4, METEOR, ROUGE-L and CIDEr for descriptions. Differences are tested with a paired bootstrap over 150 videos."),
    ("Why is CIDEr lower for Fast-ATS-D?",
     "Text-overlap metrics reward wording, not correctness; CIDEr is sensitive to rare reference phrases. Category and judgement accuracy, which measure whether the answer is right, are equal or higher, so I treat those as the meaningful numbers."),
    ("Isn't coarse-to-fine search already known?",
     "Yes, in keyframe selection for video LLMs (AKS, VideoMiner, FOCUS), and I cite it. What is new is using it inside an anomaly sampler with a temporal scorer, which needs joint re-scoring, plus the minimum-gap rule and an evaluation of the frames themselves."),
    ("Did you tune on the test set?",
     "Settings were chosen on UCF-Crime; XD-Violence was then run with nothing changed, as a held-out check. Detection and precision gains hold there."),
]
QA3 = [
    ("Why only CVPR, ICCV and WACV papers?",
     "To compare against peer-reviewed work at the main vision venues. Recent arXiv preprints on anomaly-aware selection exist and are cited in the report, but are not yet peer-reviewed."),
    ("Why not just use AKS or Q-Frame for anomalies?",
     "They score frames by relevance to a question. In surveillance there is no question at selection time, and they still score every frame, so they do not reduce encoding cost."),
    ("How is Fast-ATS different from SAAF?",
     "SAAF is a new zero-shot detector with a cheap-then-costly cascade. Fast-ATS keeps an existing explanation system fixed and changes only the sampler, so the saving is attributable to frame selection; it also re-scores refined frames jointly for a temporal scorer."),
    ("What comparison is still missing?",
     "Running AKS and a SAAF-style cascade inside the same replay benchmark, at the same frame budget."),
]


def build(fname, name, subtitle, cues, trans, qa, out):
    sl = slides(fname)
    assert len(sl) == len(cues) == len(trans), (fname, len(sl), len(cues), len(trans))
    words = [len(n.split()) for _, n in sl]
    total = sum(words) / WPM
    rows = "\n".join(f"{i} & {tex(t)} & {w/WPM:.1f}\\\\" for i, ((t, _), w) in enumerate(zip(sl, words), 1))
    body = []
    for i, ((title, notes), w, cue, tr) in enumerate(zip(sl, words, cues, trans), 1):
        notes = notes.replace("\\%", "%")
        body.append(
            f"\\section*{{Slide {i}: {tex(title)}}}\n"
            f"\\addcontentsline{{toc}}{{section}}{{{i}. {tex(title)}}}\n"
            f"\\noindent\\textit{{About {max(0.3, w/WPM):.1f} min}}\\quad\\textbf{{On screen:}} {tex(cue)}\n\n"
            f"\\begin{{quote}}\\large {tex(notes)}\\end{{quote}}\n"
            f"\\noindent\\textbf{{Transition:}} \\textit{{“{tex(tr)}”}}\n")
    qas = "\n".join(f"\\item[\\textbf{{Q.}}] \\textbf{{{tex(q)}}}\\\\ {tex(a)}" for q, a in qa)
    doc = f"""\\documentclass[11pt,a4paper]{{article}}
\\usepackage[T1]{{fontenc}}
\\usepackage{{newtxtext,newtxmath}}
\\usepackage[margin=1in]{{geometry}}
\\usepackage{{booktabs,longtable,enumitem}}
\\usepackage[hidelinks]{{hyperref}}
\\setlength{{\\parindent}}{{0pt}}
\\begin{{document}}
\\begin{{center}}
{{\\LARGE\\bfseries Presentation Script}}\\\\[6pt]
{{\\Large {tex(name)}}}\\\\[4pt]
{subtitle}\\\\[8pt]
Yashwanth P (22084025) \\quad Supervisor: Dr.\\ Amrita Chaturvedi\\\\
Department of CSE, IIT (BHU) Varanasi
\\end{{center}}

\\section*{{How to use this script}}
\\begin{{itemize}}
\\item Each slide has an \\textbf{{On screen}} cue (where to point), the \\textbf{{script}} to say, and a \\textbf{{transition}} line into the next slide.
\\item Timings assume about {WPM} words per minute. Total speaking time: \\textbf{{about {total:.0f} minutes}}, before questions.
\\item The script matches the speaker notes (the note text of each frame) in the Beamer source of the deck.
\\end{{itemize}}

\\begin{{longtable}}{{rp{{11.5cm}}r}}
\\toprule
\\# & Slide & Min\\\\
\\midrule
{rows}
\\bottomrule
\\end{{longtable}}
\\newpage
{chr(10).join(body)}
\\newpage
\\section*{{Likely questions and short answers}}
\\begin{{itemize}}[leftmargin=2em, itemsep=8pt]
{qas}
\\end{{itemize}}
\\end{{document}}
"""
    (HERE / out).write_text(doc)
    print(out, len(sl), f"{total:.1f} min")


build("deck2_fastats.tex", "Deck 2: Fast-ATS: Anomaly-Focused Temporal Sampler for Efficient Video Anomaly Detection",
      "Fast-ATS and Fast-ATS-D on UCF-Crime and XD-Violence", CUES2, TRANS2, QA2, "deck2_script.tex")
build("deck3_related.tex", "Deck 3: Closest Related Work",
      "Five CVPR, ICCV and WACV papers that choose frames", CUES3, TRANS3, QA3, "deck3_script.tex")
