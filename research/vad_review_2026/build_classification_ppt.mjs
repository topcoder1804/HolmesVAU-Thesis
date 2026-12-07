import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {Presentation, PresentationFile} from '@oai/artifact-tool';

const root='/Users/yashwanthp/Downloads/HolmesVAU';
const dir=path.join(root,'research/vad_review_2026');
const skill='/Users/yashwanthp/.codex/plugins/cache/openai-primary-runtime/presentations/26.915.20218/skills/presentations';
const py='/Users/yashwanthp/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3';
const papers=JSON.parse(await fs.readFile(path.join(dir,'papers.json'),'utf8'));
const details=JSON.parse(await fs.readFile(path.join(dir,'paper_details.json'),'utf8'));
const D=new Map(details.map(x=>[x.id,x]));
const out=path.join(dir,'deliverables','CCTV_VAD_Classification_2026_v3.pptx');
const tmp=path.join(dir,'.build');await fs.mkdir(tmp,{recursive:true});
const ppt=Presentation.create({slideSize:{width:1920,height:1080}});
const C={navy:'#11273C',blue:'#1C5F87',ink:'#183449',muted:'#5A7080',line:'#CEDBE3',light:'#EDF4F7',white:'#FFFFFF',teal:'#0B777B'};
const FONT='Arial';
let slideNumber=0;
function txt(s,v,x,y,w,h,size=32,bold=false,color=C.ink){const z=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:{fill:'none',width:0}});z.text=v;z.text.style={typeface:FONT,fontSize:size,bold,color,autoFit:'shrinkText',verticalAlignment:'middle'};return z;}
function base(title,sub=''){const s=ppt.slides.add();slideNumber++;s.background.fill=C.white;txt(s,title,86,52,1740,84,54,true,C.navy);if(sub)txt(s,sub,90,135,1740,54,27,false,C.muted);txt(s,String(slideNumber),1805,1004,55,32,20,false,C.muted);return s;}
function notes(s,value){s.speakerNotes.textFrame.setText(value);}
function table(s,values,widths,top=225,height=690,bodySize=27){const t=s.tables.add({rows:values.length,columns:values[0].length,left:85,top,width:1750,height,columnWidths:widths,values});t.styleOptions={headerRow:false,bandedRows:false};t.borders.assign({style:'solid',fill:C.line,width:1});t.rows[0].height=95;for(let r=1;r<values.length;r++)t.rows[r].height=(height-95)/(values.length-1);for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){const cell=t.getCell(r,c);cell.fill=r===0?C.navy:(r%2===0?'#F5F9FB':C.white);cell.text.style={typeface:FONT,fontSize:r===0?21:bodySize,bold:r===0,color:r===0?C.white:C.ink,autoFit:'shrinkText',verticalAlignment:'middle'};}return t;}
const headers=['Title of Research Paper','Author(s)','Conference / Journal','Main Method Used','Models & Description (Layers, Optimizers, etc.)','Results & Performance Metrics (Description & Formula)','Drawbacks'];
let s=base('Suspicious activity detection from CCTV','Classification of 20 peer-reviewed video anomaly papers | Research group review | October 2026');
txt(s,'Why pursue explainable video anomaly detection?',92,352,1580,122,62,true,C.blue);
txt(s,'Compare detection accuracy, visible evidence and the quality of the incident account',96,518,1550,90,36,false,C.ink);
txt(s,'CVPR · ICCV · WACV · AAAI | 20–30 minutes',96,846,1350,44,29,false,C.muted);
notes(s,'Source list and official links appear in the notes of each literature slide. Metrics from different datasets and protocols are not directly comparable.');

s=base('How the 20 papers are grouped','The method category describes the main contribution, not a strict boundary between techniques');
table(s,[['Category','Research question','Typical output','Papers'],['Normality learning','How does a video depart from learned normal patterns?','Reconstruction or prediction score','3'],['Weak supervision','Which segments are anomalous when training labels cover whole videos?','Frame or segment score','5'],['Vision-language detection','Can language concepts detect and name unseen anomalies?','Score, region or category','5'],['Explainable video anomaly understanding','Can the system describe what happened and ground why?','Evidence-linked account, where evaluated','7']],[350,680,505,215],242,615,29);
txt(s,'Explanation quality needs its own evaluation. A good AUROC does not prove a faithful reason.',90,917,1690,60,28,true,C.blue);
notes(s,'The final group includes CUVA, which is a benchmark rather than a detector. Do not rank it by detection AUROC.');

const tableOwners=[2];
for(const category of ['Normality learning','Weak supervision','Vision-language detection','Explainable / VAU']){
  const group=papers.filter(p=>p.category===category);
  for(let i=0;i<group.length;i+=2){
    const chunk=group.slice(i,i+2);
    const display=category==='Explainable / VAU'?'Explainable video anomaly understanding':category;
    s=base(display,`Papers ${i+1}–${i+chunk.length} of ${group.length} | Results retain each paper's evaluation protocol`);
    const rows=[headers,...chunk.map(p=>{const d=D.get(p.id);return [p.paper,d.authors,`${p.venue} ${p.year}`,p.method,d.slide_model,d.slide_result,p.limitation];})];
    table(s,rows,[280,145,155,265,345,310,250],218,chunk.length===1?465:705,25);
    if(chunk.length===1){
      const implications={3:'Combining appearance and motion can improve detection, but the output still lacks an event account.',8:'Uncertainty exploration addresses missed segments; this thesis can test evidence requests during VLM inference.',13:'Synthetic anomaly training helps transfer, while explanation faithfulness remains a separate question.',20:'Better action prompts improve recognition; temporal evidence selection can still limit the explanation.'};
      txt(s,'Research implication',91,730,1680,55,35,true,C.blue);
      txt(s,implications[chunk[0].id],91,794,1660,110,32,false,C.ink);
    }
    tableOwners.push(slideNumber);
    notes(s,chunk.map(p=>`[${p.id}] ${p.paper}\nOfficial paper: ${p.url}\nResult protocol: ${D.get(p.id).result}\nLimitations are analytical unless stated as author-reported.`).join('\n\n'));
  }
}

s=base('What explainable VAD adds','A written account is useful only if a reviewer can check it against the video');
table(s,[['Reviewer question','Conventional score-based VAD','Evidence-grounded video understanding'],['Where should I look?','High-scoring frames or segments','Named event with relevant timestamps'],['Why is it suspicious?','Implicit in features or distance','Observable action, objects and context'],['Can I audit a false alarm?','Replay the clip and infer model behavior','Check each claim against cited frames'],['What new failure appears?','Missed or noisy alarms','Confident but unsupported explanation']],[440,600,710],240,630,32);tableOwners.push(slideNumber);
notes(s,'Operational value proposition, not a claim that language models always outperform score-based VAD. EVAL: '+papers[13].url+'\nCUVA: '+papers[15].url+'\nHolmes-VAU: '+papers[16].url);

s=base('A fair comparison uses several endpoints','Detection and explanation answer different questions');
table(s,[['Endpoint','What to report','Why it matters'],['Detection','Frame AUROC and AP within each dataset protocol','Ranking quality and precision under class imbalance'],['Operating point','Event recall at a fixed false-positive rate','Whether useful events are found without too many alerts'],['Evidence coverage','Share of annotated event frames included in the sampler','A VLM cannot explain omitted visual evidence'],['Explanation','Event, cause and effect correctness; unsupported-claim rate','Checks whether the written account is useful and faithful'],['Cost','Frames, tokens and wall-clock latency on fixed hardware','Makes sampling gains auditable']],[380,745,625],230,650,31);tableOwners.push(slideNumber);
notes(s,'AUROC = integral of TPR over FPR; AP summarizes the precision-recall curve. Compare only matching data splits and supervision settings. Road Less Seen: '+papers[7].url+'\nCUVA: '+papers[15].url);

s=base('Holmes-VAU and the current project','Published baseline, completed local experiment and thesis proposal');
table(s,[['Status','What exists','Evidence limit'],['Published','ATS selects frames; InternVL2-2B produces clip, event and video accounts','One-pass sampler may omit decisive moments'],['Completed local test','Fast-ATS reduced mean selection time from 102.41 s to 62.39 s over five example clips','No temporal ground truth or human explanation ratings'],['Proposed thesis','VLM requests more frames from a video buffer when evidence is insufficient','Requires implementation and controlled comparison']],[330,760,660],245,600,30);tableOwners.push(slideNumber);
notes(s,'Published baseline: '+papers[16].url+'\nLocal Fast-ATS results: research/FAST_ATS_RESULTS_AND_NEXT_STEPS.md. Local proposal: MTP_Report_22084025.pdf. Fast-ATS change is 39.1% on five example clips only.');

s=base('A narrower thesis contribution','Recent work already explores uncertainty and context');
table(s,[['Recent work','Relevant overlap','Remaining testable contribution'],['Road Less Seen, CVPR 2026','Uncertain low-scoring segment exploration','VLM-triggered retrieval during inference'],['VADER, WACV 2026','Context-aware sampling for causal language','Closed-loop correction after an initial explanation'],['ASK-HINT, WACV 2026','Action-centered prompting of frozen VLMs','Evidence requests when a question cannot be answered'],['Proposed thesis','Feedback-controlled sampling at fixed budget','Measure evidence coverage, faithfulness and latency together']],[405,620,725],230,660,28);tableOwners.push(slideNumber);
notes(s,'Road Less Seen: '+papers[7].url+'\nVADER: '+papers[18].url+'\nASK-HINT: '+papers[19].url+'\nProposed contribution is a hypothesis, not completed research.');

s=base('Proposed evaluation','Hold model, prompts, frame budget, videos and hardware fixed');
table(s,[['Comparison','Primary measure','Dataset or annotation'],['Uniform vs ATS vs Fast-ATS vs feedback retrieval','Event coverage and recall at usable FPR','UCF-Crime and XD-Violence with temporal labels'],['Same four policies','Correct what, when and why; unsupported claims','HIVAU-70k and CUVA plus blinded human ratings'],['Same four policies','Selection and generation time; frames and tokens','Long, brief, occluded and low-light clips']],[600,605,545],240,560,30);tableOwners.push(slideNumber);
txt(s,'Success requires better grounded explanations at comparable compute and alert rates.',88,892,1720,54,30,true,C.blue);
notes(s,'The occlusion and low-light subsets require explicit curation. Grounding and human utility should be evaluated separately from text similarity. CUVA: '+papers[15].url+'\nHolmes-VAU: '+papers[16].url);

s=base('The research position','Explainability is worth pursuing when it changes review quality');
txt(s,'Detection asks when a video is unusual.',96,260,1690,86,47,true,C.blue);
txt(s,'Video anomaly understanding asks what happened and what evidence supports the claim.',96,385,1700,135,45,true,C.ink);
txt(s,'The thesis can test whether feedback retrieval improves that evidence at a fixed frame and compute budget.',96,610,1680,140,43,false,C.ink);
txt(s,'The companion thesis review provides detailed paper summaries, model sketches, results and official links.',96,866,1680,52,28,false,C.muted);
notes(s,'This is a research hypothesis. Related work: '+papers[7].url+'\n'+papers[16].url+'\n'+papers[18].url);

const candidate=path.join(tmp,'classification-candidate.pptx');await (await PresentationFile.exportPptx(ppt)).save(candidate);
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const result=await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath:out,pythonExecutable:py,integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),layoutArgs:['--expected-slide-size-emu','18288000,10287000','--validate-heading-fit',...tableOwners.flatMap(n=>['--require-native-table-slide',String(n)])],requiredNativeTableOwnerSlides:tableOwners,fontPolicy:{basis:'design',families:[FONT]},verifyArtifactToolImport:true,receiptPath:path.join(tmp,'classification-validation-v3.json')});
for(let i=0;i<slideNumber;i++){try{const b=await ppt.export({slide:ppt.slides.getItem(i),format:'png',scale:0.55});await fs.writeFile(path.join(tmp,`classification-slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await b.arrayBuffer()));}catch(e){console.log('render',i+1,e.message)}}
console.log(JSON.stringify({out,slides:slideNumber,tableOwners,result},null,2));
