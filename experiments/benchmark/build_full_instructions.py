"""Video-level instructions for the *full* UCF-Crime and XD-Violence test sets (C2/C3).

HIVAU-70k has video-level questions for only 150 test videos (60 UCF-Crime, 90 XD-Violence). This builds,
in the same JSONL format generate_explanations.py reads:

  judgement   : every test video (UCF-Crime 290, XD-Violence 800). The reference is written in HIVAU-70k's
                own wording from the video's class label: UCF-Crime from the file name, XD-Violence from the
                label codes in the file name (A normal, B1 fighting, B2 shooting, B4 riot, B5 abuse,
                B6 car accident, G explosion).
  description : UCF-Crime test videos annotated in UCA (Yuan et al., CVPR 2024; timestamped human captions,
                all splits merged) and the 90 XD-Violence videos with HIVAU-70k references. A UCA reference
                is "<Anomaly: Class.|No anomaly.> " followed by its captions in time order.

One fixed prompt per task keeps the comparison across samplers and models clean.
usage: python build_full_instructions.py --ucf-gt <Temporal_Anomaly...txt> --xd-gt <xd annotations>
           --xd-videos <dir or list> --uca <dir with UCFCrime_{Train,Val,Test}.json> --out instructions_full.jsonl
"""

import argparse
import json
import re
from pathlib import Path

JUDGE_PROMPT = "Detect and classify the anomaly events in the video."
DESC_PROMPT = "Could you describe the anomaly events observed in the video?"
UCF_NAMES = {"Abuse": "Abuse", "Arrest": "Arrest", "Arson": "Arson", "Assault": "Assault", "Burglary": "Burglary",
             "Explosion": "Explosion", "Fighting": "Fighting", "RoadAccidents": "RoadAccident", "Robbery": "Robbery",
             "Shooting": "Shooting", "Shoplifting": "Shoplifting", "Stealing": "Stealing", "Vandalism": "Vandalism"}
XD_CODES = {"B1": "Fighting", "B2": "Shooting", "B4": "Riot", "B5": "Abuse", "B6": "Car accident", "G": "Explosion"}
UCF_CLASSES = sorted(set(UCF_NAMES.values()))
XD_CLASSES = sorted(set(XD_CODES.values()))


def ucf_class(stem):
    if stem.startswith("Normal"):
        return []
    return [UCF_NAMES[re.match(r"[A-Za-z]+?(?=\d)", stem).group(0)]]


def xd_class(stem):
    codes = stem.split("label_")[-1].split("-")
    return [XD_CODES[c] for c in dict.fromkeys(codes) if c in XD_CODES]


def judgement_ref(cls):
    if not cls:
        return "No anomaly exists in the video."
    return "An anomaly exists, specifically named " + " and ".join(cls) + "."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ucf-gt", required=True)
    ap.add_argument("--xd-videos", required=True, help="XD-Violence test video dir (names carry the labels)")
    ap.add_argument("--uca", required=True)
    ap.add_argument("--hivau", default="HIVAU-70k/instruction/merge_instruction_test_final.jsonl")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ucf = sorted({l.split()[0].rsplit(".", 1)[0] for l in open(a.ucf_gt) if l.strip()})
    xd = sorted({p.stem for p in Path(a.xd_videos).iterdir() if p.suffix in (".mp4", ".npz")})
    uca = {}
    for split in ("Train", "Val", "Test"):
        p = Path(a.uca) / f"UCFCrime_{split}.json"
        if p.exists():
            uca.update(json.load(open(p)))
    rows = []
    for ds, stems, fn in (("ucf-crime", ucf, ucf_class), ("xd-violence", xd, xd_class)):
        for s in stems:
            rows.append(dict(id=f"full-j-{s}", type="video", task="judgement", video=f"{ds}/videos/test/{s}.mp4",
                             prompt=JUDGE_PROMPT, anwser=judgement_ref(fn(s)), classes=fn(s), source="labels"))
    n_uca = 0
    for s in ucf:
        if s not in uca:
            continue
        u = uca[s]
        order = sorted(range(len(u["sentences"])), key=lambda i: u["timestamps"][i][0])
        text = " ".join(u["sentences"][i].strip().rstrip(".") + "." for i in order)
        cls = ucf_class(s)
        head = f"Anomaly: {cls[0]}. " if cls else "No anomaly. "
        rows.append(dict(id=f"full-d-{s}", type="video", task="description", video=f"ucf-crime/videos/test/{s}.mp4",
                         prompt=DESC_PROMPT, anwser=head + text, classes=cls, source="uca"))
        n_uca += 1
    n_hv = 0
    for line in open(a.hivau):
        x = json.loads(line)
        if x["type"] == "video" and x["task"] == "description" and x["video"].startswith("xd-violence"):
            s = Path(x["video"]).stem
            rows.append(dict(id=f"full-d-{s}", type="video", task="description", video=x["video"], prompt=DESC_PROMPT,
                             anwser=x["anwser"], classes=xd_class(s), source="hivau"))
            n_hv += 1
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"judgement: UCF-Crime {len(ucf)}, XD-Violence {len(xd)}; description: UCA {n_uca} UCF-Crime, "
          f"HIVAU {n_hv} XD-Violence -> {a.out}")


if __name__ == "__main__":
    main()
