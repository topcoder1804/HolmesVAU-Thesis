"""Renumber every slide's CAM footer from deck.json order (run after regenerating slides)."""
import json, re
from pathlib import Path
P = Path(__file__).resolve().parent / "project"
o = json.load(open(P / "deck.json"))["order"]
for n, sid in enumerate(o, 1):
    f = P / "slides" / f"{sid}.html"; s = f.read_text()
    m = re.search(r'<div class="cam">.*?</div>', s, re.S)
    if m:
        c = re.sub(r'CAM-\d\d', f'CAM-{n:02d}', m.group(0))
        c = re.sub(r'<span>[^<]*</span></div>$', f'<span>{n:02d} / {len(o)}</span></div>', c)
        f.write_text(s.replace(m.group(0), c))
print(len(o), "slides renumbered")
