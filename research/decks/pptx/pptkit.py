"""Small layout kit for building native, editable PPTX slides in the Beamer 'bhutheme' look."""
import re
from copy import deepcopy
from lxml import etree
from PIL import ImageFont
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn

BHU, BHUDARK, BHULIGHT = RGBColor(0xA6, 0x19, 0x2E), RGBColor(0x76, 0x23, 0x2F), RGBColor(0xED, 0xEB, 0xE5)
BLUE, GREY, INK, WHITE = RGBColor(0x1F, 0x4E, 0x79), RGBColor(0x6E, 0x6E, 0x6E), RGBColor(0x1A, 0x1A, 0x1A), RGBColor(255, 255, 255)
GREEN, ORANGE = RGBColor(0x1E, 0x6B, 0x1E), RGBColor(0xCC, 0x66, 0x00)
FONT = "Arial"
# Beamer 10pt on a 128 mm slide == ~19.8pt on a 10 in slide; Arial is wider than Latin Modern Sans, so a bit smaller.
BODY, SMALL, FOOT, SCRIPT, TINY, TITLE = 18, 16, 14, 12, 9, 26
SW, SH = 10.0, 7.5
_F = "/System/Library/Fonts/Supplemental/"
_fonts = {}


def _font(bold, size):
    k = (bold, size)
    if k not in _fonts:
        _fonts[k] = ImageFont.truetype(_F + ("Arial Bold.ttf" if bold else "Arial.ttf"), size * 20)
    return _fonts[k]


# ---------------------------------------------------------------- rich-text markup
# <b> bold, <i> italic, <a> alert (maroon), <o> ours (maroon bold), <s> soft grey, <bl> blue, <g> green bold,
# <or> orange bold, <sub>, <sup>, <tt> monospace, <w> white
TAG = re.compile(r"(</?(?:b|i|a|o|s|bl|g|or|sub|sup|tt|w)>)")


def runs(markup):
    out, st = [], []
    for part in TAG.split(markup):
        if not part:
            continue
        m = re.fullmatch(r"<(/?)(\w+)>", part)
        if m and TAG.fullmatch(part):
            if m.group(1):
                if m.group(2) in st: st.remove(m.group(2))
            else:
                st.append(m.group(2))
            continue
        out.append((part, set(st)))
    return out


def text_width_pt(markup, size):
    w = 0
    for t, st in runs(markup):
        s = size * (0.7 if ({"sub", "sup"} & st) else 1)
        f = _font(bool({"b", "o", "g", "or"} & st), size)
        w += f.getlength(t) / 20 * (s / size)
    return w


def _tok_width(t, st, size):
    s = size * (0.7 if ({"sub", "sup"} & st) else 1)
    return _font(bool({"b", "o", "g", "or"} & st), size).getlength(t) / 20 * (s / size)


def n_lines(markup, size, width_in):
    """Greedy word wrap with Arial metrics; returns number of lines."""
    width = width_in * 72
    toks = []
    for t, st in runs(markup):
        for piece in re.split(r"(\s+)", t):
            if piece:
                toks.append((piece, st))
    lines, cur = 1, 0.0
    for piece, st in toks:
        w = _tok_width(piece, st, size)
        if piece.isspace():
            cur += w
            continue
        if cur + w > width and cur > 0:
            lines += 1
            cur = w
        else:
            cur += w
    return lines


def _set_run(r, text, st, size, color):
    r.text = text
    f = r.font
    f.name = "Courier New" if "tt" in st else FONT
    f.size = Pt(size)
    f.bold = bool({"b", "o", "g", "or"} & st) or None
    f.italic = True if "i" in st else None
    c = color
    if "a" in st or "o" in st: c = BHU
    if "s" in st: c = GREY
    if "bl" in st: c = BLUE
    if "g" in st: c = GREEN
    if "or" in st: c = ORANGE
    if "w" in st: c = WHITE
    if c is not None:
        f.color.rgb = c
    rPr = r._r.get_or_add_rPr()
    if "sub" in st: rPr.set("baseline", "-25000")
    if "sup" in st: rPr.set("baseline", "30000")


def fill_para(p, markup, size, color=INK, align=None, bullet=None, indent_in=0.3, space_before=0, line=None):
    for t, st in runs(markup):
        _set_run(p.add_run(), t, st, size, color)
    if align is not None:
        p.alignment = align
    if space_before:
        p.space_before = Pt(space_before)
    if line:
        p.line_spacing = line
    pPr = p._p.get_or_add_pPr()
    if bullet == "ball":
        pPr.set("marL", str(int(Inches(indent_in)))); pPr.set("indent", str(-int(Inches(indent_in))))
        for tagname, attrs in [("a:buClr", None), ("a:buSzPct", {"val": "90000"}), ("a:buFont", {"typeface": "Arial"}), ("a:buChar", {"char": "●"})]:
            el = etree.SubElement(pPr, qn(tagname))
            if attrs:
                for k, v in attrs.items(): el.set(k, v)
            if tagname == "a:buClr":
                etree.SubElement(el, qn("a:srgbClr")).set("val", "A6192E")
    else:
        etree.SubElement(pPr, qn("a:buNone"))
    return p


def textbox(slide, x, y, w, h, paras, size=BODY, color=INK, align=None, anchor=MSO_ANCHOR.TOP, name=None,
            bullet=None, gap=0, inset=0.04, line=None):
    """paras: list of markup strings (one paragraph each)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name: tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.auto_size = None
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(inset)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    if isinstance(paras, str): paras = [paras]
    for i, m in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        fill_para(p, m, size, color, align, bullet, space_before=(gap if i else 0), line=line)
    return tb


def para_height(markup, size, width_in, bullet_indent=0.0, line=1.0):
    return n_lines(markup, size, width_in - bullet_indent - 0.1) * size * 1.2 * line / 72


# ---------------------------------------------------------------- shapes
def rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, name=None, radius=None, lw=0.75):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    if name: s.name = name
    if fill is None: s.fill.background()
    else:
        s.fill.solid(); s.fill.fore_color.rgb = fill
    if line is None: s.line.fill.background()
    else:
        s.line.color.rgb = line; s.line.width = Pt(lw)
    s.shadow.inherit = False
    if radius is not None:
        s.adjustments[0] = radius
    s.text_frame.text = ""
    return s


def shape_text(s, paras, size, color=INK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, inset=0.05):
    tf = s.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(inset)
    tf.margin_top = tf.margin_bottom = Inches(0.03)
    if isinstance(paras, str): paras = [paras]
    for i, m in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        fill_para(p, m, size, color, align)
    return s


def line(slide, x1, y1, x2, y2, color=INK, width=1.0, arrow=False, name=None):
    c = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color
    c.line.width = Pt(width)
    if name: c.name = name
    if arrow:
        ln = c.line._get_or_add_ln()
        te = etree.SubElement(ln, qn("a:tailEnd")); te.set("type", "triangle"); te.set("w", "med"); te.set("len", "med")
    return c


def dot(slide, cx, cy, r, fill, line_color=None, lw=1.0):
    s = rect(slide, cx - r, cy - r, 2 * r, 2 * r, fill, line_color, MSO_SHAPE.OVAL, lw=lw)
    return s


# ---------------------------------------------------------------- Beamer pieces
class Deck:
    def __init__(self, short_title, author_foot, total):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = Inches(SW), Inches(SH)
        self.blank = self.prs.slide_layouts[6]
        self.short, self.author_foot, self.total = short_title, author_foot, total

    def footline(self, s, n):
        for i, (fill, col, txt, al) in enumerate([(BHUDARK, WHITE, self.author_foot, PP_ALIGN.CENTER),
                                                  (BHULIGHT, INK, self.short, PP_ALIGN.CENTER),
                                                  (BHUDARK, WHITE, f"{n} / {self.total}", PP_ALIGN.RIGHT)]):
            r = rect(s, i * SW / 3, 7.30, SW / 3, 0.20, fill, name=f"Footline {i + 1}")
            shape_text(r, txt, TINY, col, al, inset=0.15)

    def slide(self, title, n, notes=""):
        s = self.prs.slides.add_slide(self.blank)
        if title:
            bar = rect(s, 0, 0, SW, 0.75, BHU, name="Title bar")
            t = textbox(s, 0.18, 0.0, SW - 0.36, 0.75, f"<b>{title}</b>", TITLE, WHITE, anchor=MSO_ANCHOR.MIDDLE, name="Title")
        self.footline(s, n)
        if notes:
            s.notes_slide.notes_text_frame.text = notes
        return s

    def save(self, path):
        # python-pptx creates a notes master but never lists it in presentation.xml; PowerPoint tolerates that,
        # Keynote and some other readers reject the file. Register it (schema order: right after sldMasterIdLst).
        pres = self.prs.part._element
        if pres.find(qn("p:notesMasterIdLst")) is None:
            rid = next((r.rId for r in self.prs.part.rels.values() if r.reltype.endswith("/notesMaster")), None)
            if rid:
                lst = etree.Element(qn("p:notesMasterIdLst"))
                etree.SubElement(lst, qn("p:notesMasterId")).set(qn("r:id"), rid)
                pres.find(qn("p:sldMasterIdLst")).addnext(lst)
        self.prs.save(path)


def block(slide, x, y, w, title, body_paras, size=BODY, body_h=None, bullet=None):
    """Beamer rounded block: maroon title strip + light body. Returns bottom y."""
    th = 0.36
    inner_w = w - 0.2
    bh = body_h or (sum(para_height(m, size, inner_w, 0.3 if bullet else 0) for m in body_paras) + 0.16)
    body = rect(slide, x, y, w, th + bh, BHULIGHT, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.06 * 0.36 / min(1, (th + bh)), name=f"Block {title}")
    head = rect(slide, x, y, w, th, BHU, shape=MSO_SHAPE.ROUND_2_SAME_RECTANGLE, name=f"Block title {title}")
    head.adjustments[0] = 0.25
    shape_text(head, f"<b>{title}</b>", SMALL, WHITE, PP_ALIGN.LEFT, inset=0.1)
    textbox(slide, x + 0.06, y + th + 0.04, w - 0.12, bh - 0.04, body_paras, size, INK, bullet=bullet)
    return y + th + bh


def bullets(slide, x, y, w, items, size=BODY, gap=5, name=None):
    tb = textbox(slide, x, y, w, 0.3, items, size, INK, bullet="ball", gap=gap, name=name)
    h = sum(para_height(m, size, w, 0.3) for m in items) + gap * (len(items) - 1) / 72 + 0.05
    tb.height = Inches(h)
    return y + h


def numbered(slide, x, y, w, items, size=BODY, gap=0.12):
    """Beamer enumerate with ball numbers: a maroon disc with a white number, then the item text."""
    for i, m in enumerate(items, 1):
        h = para_height(m, size, w - 0.36)
        d = dot(slide, x + 0.12, y + size * 1.2 / 72 / 2 + 0.02, 0.12, BHU)
        d.name = f"Number {i}"
        shape_text(d, f"<b>{i}</b>", 11, WHITE, inset=0)
        d.text_frame.margin_top = d.text_frame.margin_bottom = 0
        textbox(slide, x + 0.32, y, w - 0.32, h + 0.04, m, size)
        y += h + gap
    return y


def booktabs(slide, x, y, colw, rows, size=SMALL, header=True, highlight=(), aligns=None, row_h=None, bold_rows=(),
             mid_after=(), name=None):
    """A native table styled like booktabs: no fills, top/bottom 1.25pt rules, mid rule after the header."""
    nr, nc = len(rows), len(colw)
    rh = row_h or size * 1.45 / 72
    gs = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(sum(colw)), Inches(rh * nr))
    if name: gs.name = name
    tbl = gs.table
    tblPr = tbl._tbl.tblPr
    for a in ("firstRow", "bandRow"):
        tblPr.set(a, "0")
    # drop the default table style
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is not None: sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"  # "No Style, No Grid"
    else:
        e = etree.SubElement(tblPr, qn("a:tableStyleId")); e.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    for j, cw in enumerate(colw):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(rh)
        for j, val in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.05)
            c.margin_top = c.margin_bottom = Inches(0.01)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.word_wrap = True
            paras = val if isinstance(val, list) else [val]
            for k, m in enumerate(paras):
                p = tf.paragraphs[0] if k == 0 else tf.add_paragraph()
                if (header and i == 0) or i in bold_rows:
                    m = f"<b>{m}</b>"
                al = (aligns[j] if aligns else ("l" if j == 0 else "c"))
                fill_para(p, m if k == 0 else m, size if k == 0 else size - 3, INK,
                          {"l": PP_ALIGN.LEFT, "c": PP_ALIGN.CENTER, "r": PP_ALIGN.RIGHT}[al])
            if i in highlight:
                c.fill.solid(); c.fill.fore_color.rgb = BHULIGHT
            else:
                c.fill.background()
            tcPr = c._tc.get_or_add_tcPr()
            for side in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
                w = 0
                if side == "a:lnT" and i == 0: w = 1.25
                if side == "a:lnB" and i == nr - 1: w = 1.25
                if side == "a:lnB" and ((header and i == 0) or i in mid_after): w = 0.6
                ln = etree.SubElement(tcPr, qn(side))
                if w:
                    ln.set("w", str(int(Pt(w))))
                    sf = etree.SubElement(ln, qn("a:solidFill")); etree.SubElement(sf, qn("a:srgbClr")).set("val", "000000")
                else:
                    ln.set("w", "0"); etree.SubElement(ln, qn("a:noFill"))
            # schema order: lnL lnR lnT lnB ... fill must come after borders
            fills = [e for e in tcPr if e.tag in (qn("a:solidFill"), qn("a:noFill"))]
            for e in fills:
                tcPr.remove(e); tcPr.append(e)
    return gs, y + rh * nr


# ---------------------------------------------------------------- native XY scatter charts
from pptx.chart.data import XyChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_MARKER_STYLE, XL_LEGEND_POSITION, XL_LABEL_POSITION


def scatter(slide, x, y, w, h, series, xlab, ylab, xr=None, yr=None, xlog=False, ylog=False, legend=True,
            legend_pos=XL_LEGEND_POSITION.BOTTOM, size=11, xmajor=None, ymajor=None, name=None, numfmt=None):
    """series: list of dict(name, pts=[(x,y)], color, marker, msize, line(bool), hollow(bool), labels={i: text})."""
    cd = XyChartData()
    for sd in series:
        s = cd.add_series(sd["name"])
        for px, py in sd["pts"]:
            s.add_data_point(px, py)
    gf = slide.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    if name: gf.name = name
    ch = gf.chart
    ch.font.name, ch.font.size = FONT, Pt(size)
    ch.font.color.rgb = INK
    ch.has_legend = legend
    if legend:
        ch.legend.position = legend_pos
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(size - 1)
    styles = {"circle": XL_MARKER_STYLE.CIRCLE, "square": XL_MARKER_STYLE.SQUARE, "diamond": XL_MARKER_STYLE.DIAMOND,
              "triangle": XL_MARKER_STYLE.TRIANGLE, "star": XL_MARKER_STYLE.STAR}
    for sd, s in zip(series, ch.plots[0].series):
        s.smooth = False
        m = s.marker
        m.style = styles[sd.get("marker", "circle")]
        m.size = sd.get("msize", 7)
        if sd.get("hollow"):
            m.format.fill.solid(); m.format.fill.fore_color.rgb = WHITE
        else:
            m.format.fill.solid(); m.format.fill.fore_color.rgb = sd["color"]
        m.format.line.color.rgb = sd["color"]
        m.format.line.width = Pt(sd.get("mlw", 1.25 if sd.get("hollow") else 0.5))
        if sd.get("line"):
            s.format.line.color.rgb = sd["color"]; s.format.line.width = Pt(1.25)
        else:
            s.format.line.fill.background()
        for i, txt in sd.get("labels", {}).items():
            dl = s.points[i].data_label
            dl.has_text_frame = True
            dl.text_frame.text = txt
            dl.position = sd.get("label_pos", XL_LABEL_POSITION.ABOVE)
            r = dl.text_frame.paragraphs[0].runs[0]
            r.font.size = Pt(size - 1); r.font.color.rgb = sd.get("label_color", sd["color"]); r.font.bold = True
    for ax, lab, rng, lg, maj in [(ch.category_axis, xlab, xr, xlog, xmajor), (ch.value_axis, ylab, yr, ylog, ymajor)]:
        ax.has_title = True
        ax.axis_title.text_frame.text = lab
        tr = ax.axis_title.text_frame.paragraphs[0].runs[0]
        tr.font.size = Pt(size); tr.font.bold = False; tr.font.color.rgb = INK
        ax.tick_labels.font.size = Pt(size - 1)
        ax.format.line.color.rgb = RGBColor(0x55, 0x55, 0x55)
        ax.has_major_gridlines = True
        ax.major_gridlines.format.line.color.rgb = RGBColor(0xE6, 0xE6, 0xE6)
        ax.major_gridlines.format.line.width = Pt(0.5)
        if rng:
            ax.minimum_scale, ax.maximum_scale = rng
        if maj:
            ax.major_unit = maj
        if lg:
            scaling = ax._element.find(qn("c:scaling"))
            lb = etree.Element(qn("c:logBase")); lb.set("val", "10")
            scaling.insert(0, lb)
    if numfmt:
        ch.value_axis.tick_labels.number_format = numfmt
        ch.value_axis.tick_labels.number_format_is_linked = False
    return gf
