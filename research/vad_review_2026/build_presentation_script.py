import re
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path('/Users/yashwanthp/Downloads/HolmesVAU/research/vad_review_2026')
SOURCE=ROOT/'deliverables/CCTV_VAD_Presentation_Script_2026.md'
OUTPUT=ROOT/'deliverables/CCTV_VAD_Presentation_Script_2026.docx'

text=SOURCE.read_text()
blocks=re.split(r'(?=^## Slide \d+)',text,flags=re.M)[1:]
assert len(blocks)==20

doc=Document(); sec=doc.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=Inches(.72);sec.bottom_margin=Inches(.7)
sec.left_margin=Inches(.82);sec.right_margin=Inches(.82)
sec.header_distance=Inches(.33);sec.footer_distance=Inches(.35)

normal=doc.styles['Normal'];normal.font.name='Aptos';normal.font.size=Pt(11.3);normal.font.color.rgb=RGBColor(23,35,45)
normal.paragraph_format.space_after=Pt(9);normal.paragraph_format.line_spacing=1.15
title=doc.styles['Title'];title.font.name='Aptos Display';title.font.size=Pt(21);title.font.bold=True;title.font.color.rgb=RGBColor(0,0,0)
title.paragraph_format.space_before=Pt(0);title.paragraph_format.space_after=Pt(9)
title_ppr=title._element.get_or_add_pPr();border=title_ppr.find(qn('w:pBdr'))
if border is not None:title_ppr.remove(border)
no_border=OxmlElement('w:pBdr');bottom=OxmlElement('w:bottom');bottom.set(qn('w:val'),'nil');no_border.append(bottom);title_ppr.append(no_border)
h1=doc.styles['Heading 1'];h1.font.name='Aptos Display';h1.font.size=Pt(14);h1.font.bold=True;h1.font.color.rgb=RGBColor(0,0,0)
h1.paragraph_format.space_before=Pt(16);h1.paragraph_format.space_after=Pt(6);h1.paragraph_format.keep_with_next=True

def add_field(p,name):
    r=p.add_run();o=OxmlElement('w:fldChar');o.set(qn('w:fldCharType'),'begin');r._r.append(o)
    r=p.add_run();o=OxmlElement('w:instrText');o.set(qn('xml:space'),'preserve');o.text=name;r._r.append(o)
    r=p.add_run();o=OxmlElement('w:fldChar');o.set(qn('w:fldCharType'),'end');r._r.append(o)

header=sec.header.paragraphs[0];header.text='CCTV video anomaly detection presentation';header.runs[0].font.size=Pt(8.5);header.runs[0].font.color.rgb=RGBColor(85,97,108)
foot=sec.footer.paragraphs[0];foot.alignment=WD_ALIGN_PARAGRAPH.RIGHT;foot.add_run('Speaker script  |  ');add_field(foot,'PAGE')
for run in foot.runs:run.font.size=Pt(8.5);run.font.color.rgb=RGBColor(85,97,108)

doc.add_paragraph('CCTV Video Anomaly Detection Presentation Script',style='Title')
p=doc.add_paragraph();p.add_run('20 slides  |  Faculty or research group  |  About 25 to 28 minutes').italic=True
p.paragraph_format.space_after=Pt(6)
p=doc.add_paragraph('Read the paragraphs as narration. The times are pacing guides. The companion literature review contains the full paper links and technical details.')
p.paragraph_format.space_after=Pt(8)

for i,block in enumerate(blocks,1):
    if i>1 and i%2==1:doc.add_page_break()
    lines=block.strip().splitlines();heading=lines[0].replace('## ','')
    m=re.match(r'Slide \d+ — (.*?) \((about .*?)\)',heading)
    assert m,heading
    slide_title,time=m.groups()
    clean_title=re.sub(r'[^\w ]+',' ',slide_title,flags=re.UNICODE)
    clean_title=' '.join(clean_title.split())
    doc.add_heading(f'Slide {i}  {clean_title}',level=1)
    p=doc.add_paragraph(time.capitalize());p.paragraph_format.space_after=Pt(6)
    for run in p.runs:run.font.size=Pt(9);run.font.italic=True;run.font.color.rgb=RGBColor(85,97,108)
    body='\n'.join(lines[1:]).strip()
    for paragraph in re.split(r'\n\s*\n',body):
        paragraph=paragraph.replace('**','').strip()
        if not paragraph:continue
        p=doc.add_paragraph(paragraph)
        p.paragraph_format.widow_control=True

OUTPUT.parent.mkdir(parents=True,exist_ok=True)
doc.save(OUTPUT)
print(OUTPUT)
