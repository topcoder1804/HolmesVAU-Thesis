import json
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path('/Users/yashwanthp/Downloads/HolmesVAU')
DIR=ROOT/'research/vad_review_2026'
OUT=DIR/'deliverables/Explainable_VAD_Thesis_Literature_Review_2026.docx'
papers=json.loads((DIR/'papers.json').read_text())
details={x['id']:x for x in json.loads((DIR/'paper_details.json').read_text())}

def shade(cell,fill):
    tcPr=cell._tc.get_or_add_tcPr(); sh=OxmlElement('w:shd'); sh.set(qn('w:fill'),fill); tcPr.append(sh)
def set_border(cell):
    tcPr=cell._tc.get_or_add_tcPr(); borders=tcPr.first_child_found_in('w:tcBorders')
    if borders is None: borders=OxmlElement('w:tcBorders'); tcPr.append(borders)
    for edge in ('top','left','bottom','right'):
        e=OxmlElement('w:'+edge); e.set(qn('w:val'),'single'); e.set(qn('w:sz'),'5'); e.set(qn('w:color'),'D9D9D9'); borders.append(e)
def hyperlink(paragraph,text,url):
    part=paragraph.part; rid=part.relate_to(url,'http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink',is_external=True)
    h=OxmlElement('w:hyperlink'); h.set(qn('r:id'),rid); r=OxmlElement('w:r'); rp=OxmlElement('w:rPr'); col=OxmlElement('w:color');col.set(qn('w:val'),'155B86');rp.append(col);r.append(rp);t=OxmlElement('w:t');t.text=text;r.append(t);h.append(r);paragraph._p.append(h)
def add_field(paragraph,instr):
    r=paragraph.add_run(); b=OxmlElement('w:fldChar');b.set(qn('w:fldCharType'),'begin');r._r.append(b)
    r=paragraph.add_run(); i=OxmlElement('w:instrText');i.set(qn('xml:space'),'preserve');i.text=instr;r._r.append(i)
    r=paragraph.add_run(); e=OxmlElement('w:fldChar');e.set(qn('w:fldCharType'),'end');r._r.append(e)

doc=Document(); sec=doc.sections[0]
sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=Inches(.72);sec.bottom_margin=Inches(.72);sec.left_margin=Inches(.78);sec.right_margin=Inches(.78)
sec.header_distance=Inches(.35);sec.footer_distance=Inches(.35)
styles=doc.styles
normal=styles['Normal'];normal.font.name='Aptos';normal.font.size=Pt(10.6);normal.font.color.rgb=RGBColor(20,34,45)
normal.paragraph_format.space_after=Pt(7);normal.paragraph_format.line_spacing=1.12
for name,size,before,after in [('Title',21,0,16),('Heading 1',15,14,7),('Heading 2',11.5,12,4)]:
    st=styles[name];st.font.name='Aptos Display' if name!='Heading 2' else 'Aptos';st.font.size=Pt(size);st.font.bold=True;st.font.color.rgb=RGBColor(0,0,0);st.paragraph_format.space_before=Pt(before);st.paragraph_format.space_after=Pt(after)
    st.paragraph_format.keep_with_next=True
title_ppr=styles['Title']._element.get_or_add_pPr()
existing_border=title_ppr.find(qn('w:pBdr'))
if existing_border is not None:title_ppr.remove(existing_border)
no_border=OxmlElement('w:pBdr'); bottom=OxmlElement('w:bottom');bottom.set(qn('w:val'),'nil');no_border.append(bottom);title_ppr.append(no_border)
subtitle=styles.add_style('Review subtitle',WD_STYLE_TYPE.PARAGRAPH);subtitle.font.name='Aptos';subtitle.font.size=Pt(12);subtitle.font.color.rgb=RGBColor(65,83,95);subtitle.paragraph_format.space_after=Pt(14)
meta=styles.add_style('Paper meta',WD_STYLE_TYPE.PARAGRAPH);meta.font.name='Aptos';meta.font.size=Pt(9.5);meta.font.color.rgb=RGBColor(67,85,97);meta.paragraph_format.space_after=Pt(8)
model=styles.add_style('Model sketch',WD_STYLE_TYPE.PARAGRAPH);model.font.name='Cambria Math';model.font.size=Pt(11);model.font.color.rgb=RGBColor(18,65,91);model.paragraph_format.left_indent=Inches(.22);model.paragraph_format.space_before=Pt(5);model.paragraph_format.space_after=Pt(5)
footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT;footer.add_run('Explainable VAD literature review  |  ');add_field(footer,'PAGE')
header=sec.header.paragraphs[0];header.text='Video anomaly detection research review';header.style='Paper meta'

def para(text='',style=None): return doc.add_paragraph(text,style=style)
def heading(text,level=1): return doc.add_heading(text,level)
def labeled(label,text):
    p=para();p.add_run(label+'  ').bold=True;p.add_run(text);return p

doc.add_paragraph('Video Anomaly Detection for CCTV',style='Title')
para('A formal literature review and thesis direction for explainable video anomaly understanding',style='Review subtitle')
para('Prepared for faculty and research group discussion  |  October 2026  |  20 peer-reviewed papers',style='Paper meta')
heading('Scope and central conclusion')
para('This review reconnects classical and modern video anomaly detection (VAD) to the problem of explaining suspicious activity in CCTV footage. It covers 20 papers from CVPR, ICCV, WACV and AAAI, including 2025–2026 work that changes the novelty landscape. The central conclusion is that anomaly detection, anomaly naming and trustworthy incident explanation are different evaluation targets. A high frame-level area under the ROC curve can coexist with missed short events or unsupported language. Explainable VAD is promising when it helps a human identify the event and verify the reason against visible, timed evidence.')
para('The paper summaries follow the same method categories used in the companion presentation. For each paper, the original venue page is linked, the model sketch is identified as a summary rather than a verbatim equation where appropriate, and reported results retain their dataset and evaluation protocol. Limitations are analytical readings unless explicitly attributed to the authors.')
heading('How to read the results')
para('Frame AUROC measures how often an anomalous frame is ranked above a normal frame across thresholds: AUROC = ∫ TPR dFPR. Average precision (AP) summarizes precision over recall and is sensitive to rare events. Event recall at a fixed false-positive rate asks whether useful incidents are caught at a practical alert level. RBDC and TBDC assess spatial region and track localization. Explanation measures such as CUVA MMEval assess a different output from a detector score. Results should be compared only when dataset split, supervision, feature backbone and metric agree.')
heading('Method taxonomy')
t=doc.add_table(rows=1,cols=3);t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
for i,w in enumerate([1.55,2.95,2.45]):t.columns[i].width=Inches(w)
for c,v in zip(t.rows[0].cells,['Family','Training or inference signal','Typical output']):c.text=v;shade(c,'173D58');c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER;set_border(c)
for row in [('Normality learning','Normal video only','Prediction or reconstruction score'),('Weak supervision','Video-level normal or abnormal label','Temporal anomaly score'),('Vision-language detection','Video and text alignment; often open vocabulary','Score, region or category'),('Explainable understanding','Language prompts or event annotations','Account of event, cause and context')]:
    cells=t.add_row().cells
    for c,v in zip(cells,row):c.text=v;set_border(c);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
    if len(t.rows)%2==0:
        for c in cells:shade(c,'F1F5F8')
for c in t.rows[0].cells:
    for p in c.paragraphs:
        for r in p.runs:r.font.color.rgb=RGBColor(255,255,255);r.font.bold=True
heading('Reading map')
para('Papers 1–3 establish normality models. Papers 4–8 show what can be learned from coarse video labels, including recent work on low-scoring segments. Papers 9–13 bring language concepts into detection. Papers 14–20 are closest to the thesis because they address interpretable attributes, captions, causation or long-video explanations. CUVA is an evaluation benchmark and should not be ranked as a detector.')

category_connections={
 'Normality learning':'For the thesis, this is a useful low-cost anomaly trigger or control baseline. It cannot by itself give a verified human-readable cause. Compare it on the same video segments as the language model before adding any sampling feedback.',
 'Weak supervision':'For the thesis, the score stream can guide the first sampling pass, but the review must test missed short or low-scoring events. A high ranking score is evidence for where to inspect; it is not an explanation of why the activity is suspicious.',
 'Vision-language detection':'For the thesis, the relevant step is to separate language alignment from explanation faithfulness. A category or region label can guide retrieval, while a claim about actors, order or cause needs direct support from sampled frames.',
 'Explainable / VAU':'For the thesis, compare the account with timestamped evidence and track what the sampler omitted. The research question is whether a second evidence request improves event and cause correctness under the same frame and latency budget.'}

for p in papers:
    d=details[p['id']]
    doc.add_page_break()
    heading(f"{p['id']}  {p['paper']}",1)
    para(f"{d['authors']}  |  {p['venue']} {p['year']}  |  {p['category']}",style='Paper meta')
    source=para('Official paper: ',style='Paper meta');hyperlink(source,'Open conference or society page',p['url'])
    heading('Main objective',2);para(d['objective'])
    heading('Method and mathematical model',2);para(d['detail'])
    para(d['model'],style='Model sketch')
    para(d['model_note'],style='Paper meta')
    heading('Reported results',2);para(d['result'])
    heading('Critical assessment',2);para(p['limitation'])
    para(category_connections[p['category']])

doc.add_page_break();heading('Synthesis for explainable VAD')
para('Normality models identify visual novelty but do not name the event. Weakly supervised networks improve temporal ranking with inexpensive labels, yet their explanation remains implicit. Vision-language methods use text to extend anomaly categories and to describe video. The strongest reason to pursue explainable VAD is a change in the human review task: a reviewer can inspect a proposed event and its evidence rather than interpret a score alone. This benefit is conditional. Generated language must be checked for event timing, visible actors and actions, and unsupported causal claims.')
para('The papers expose three gaps that should be evaluated together. First, a sampler may omit a brief event before the VLM sees it. Second, a visually plausible explanation can be wrong or causally overconfident. Third, larger models and repeated queries can make a system too slow for long CCTV footage. The Road Less Seen explores uncertain low-scoring segments; VADER adds contextual sampling; ASK-HINT improves action prompts. Therefore a thesis should not claim to invent uncertainty sampling, context sampling or prompting in isolation. A defensible contribution is a measured feedback policy that requests additional evidence after an initial explanation is judged insufficient.')
heading('Relationship to the existing HolmesVAU work')
para('The published Holmes-VAU baseline uses anomaly-focused temporal sampling (ATS) and an instruction-tuned InternVL2-based model. In the local five-video Fast-ATS experiment, mean sampling time fell from 102.41 seconds to 62.39 seconds, a reduction of about 39.1%. That result establishes a small feasibility signal for faster selection. It does not establish detection accuracy, temporal coverage or better explanations because the experiment has no temporal ground truth or blinded human ratings. The edge-buffer retrieval loop in the local MTP report is a proposal and should be treated as unimplemented.')

doc.add_page_break();heading('Recommended thesis direction')
heading('Closed loop evidence retrieval for long CCTV video',2)
para('Research question: can a video-language model recognize that its initial evidence is insufficient, request targeted additional frames, and produce a more faithful anomaly account without increasing the frame or compute budget beyond a fixed comparator? The unit of evaluation is an incident report with timestamps, observable actions and a separate statement of uncertainty. The hypothesis is that feedback retrieval will improve evidence coverage and event or cause correctness particularly for brief, occluded and low-scoring incidents.')
heading('Proposed model',2)
para('An initial sampler selects a frame set S₀ from video V. The VAU model produces an event hypothesis y₀, cited timestamps e₀ and an insufficiency signal u₀. If u₀ exceeds a threshold and budget remains, a controller chooses a short interval from the video buffer with the greatest expected evidence gain per unit cost. The model revises its answer using the expanded frame set. The controller stops when evidence is adequate or its frame, token or latency budget is exhausted. This is a proposed research design, not a reported result.')
para('S₀ = ATS(V);  (yₖ, eₖ, uₖ) = VAU(Sₖ);  Iₖ = argmaxI [ expected evidence gain(I) / cost(I) ];  Sₖ₊₁ = Sₖ ∪ frames(Iₖ).',style='Model sketch')
para('The insufficiency signal should combine score uncertainty with an explicit evidence check, such as whether a claimed action and temporal order are visible. A calibrated stop decision matters because repeatedly sampling more frames can improve coverage by simply spending more compute. The final response should cite the frames used for each substantive claim and allow “insufficient evidence” as a valid outcome.')
heading('Experiments needed to establish the claim',2)
para('Compare uniform sampling, published ATS, local Fast-ATS and feedback retrieval using the same backbone, prompts, frame budget and hardware. Use UCF-Crime and XD-Violence for detection and event localization, HIVAU-70k and CUVA for language and causal tasks, and a predeclared subset of short, occluded and low-light events. Report frame AUROC and AP only within matching protocols; add event recall at a fixed false-positive rate, sampled-event coverage, unsupported-claim rate, event/cause correctness from blinded human review, and selection plus generation latency. Ablate the uncertainty estimator, evidence check, retrieval policy and stopping rule. Report failures as examples with original video timestamps.')
heading('Two narrower alternatives',2)
para('If repeated VLM calls prove too expensive, study a one-step evidence sufficiency classifier that triggers a single targeted retrieval. If causal annotation proves too limited, study timestamp-grounded event explanations with an explicit abstention policy, and evaluate cause statements only on a smaller human-rated subset. Both alternatives preserve a measurable research claim while reducing system complexity.')

doc.add_page_break();heading('Source and interpretation notes')
para('Every paper title above links to its official conference or society page. The results are reported by the cited paper or, where stated, a later paper’s common comparison table. They should not be pooled into a single ranking. The “model sketch” lines are explanatory shorthand unless explicitly described as abbreviated paper losses; they should be replaced with the original numbered equations before a thesis chapter presents derivations. Limitations that are not explicitly attributed to authors are analytical interpretations for discussion.')
para('Local project evidence used here: research/FAST_ATS_RESULTS_AND_NEXT_STEPS.md and MTP_Report_22084025.pdf. The review treats the five-video speed measurement as preliminary and the proposed retrieval system as future work.')
para('Metric definitions: TPR = TP / (TP + FN); FPR = FP / (FP + TN); precision = TP / (TP + FP); recall = TP / (TP + FN). AUROC integrates TPR over FPR, while AP summarizes the precision-recall curve. Explanation faithfulness is separate from these detection metrics.')

OUT.parent.mkdir(parents=True,exist_ok=True)
doc.save(OUT)
print(OUT)
