import fs from 'node:fs/promises';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { Presentation, PresentationFile, Workbook, SpreadsheetFile } from '@oai/artifact-tool';

const root = '/Users/yashwanthp/Downloads/HolmesVAU';
const dir = path.join(root, 'research/vad_review_2026');
const out = path.join(dir, 'output');
const tmp = path.join(dir, '.build');
const skill = '/Users/yashwanthp/.codex/plugins/cache/openai-primary-runtime/presentations/26.915.20218/skills/presentations';
const runtimePython = '/Users/yashwanthp/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3';
await fs.mkdir(out, {recursive:true});
await fs.mkdir(tmp, {recursive:true});
const papers = JSON.parse(await fs.readFile(path.join(dir,'papers.json'),'utf8'));

// Searchable, editable master table.
const wb = Workbook.create();
const sh = wb.worksheets.add('Paper map');
sh.showGridLines = false;
sh.getRange('A1:H1').merge();
sh.getRange('A1').values = [['Surveillance video anomaly detection: curated paper map (October 2026)']];
sh.getRange('A2:H2').merge();
sh.getRange('A2').values = [['20 peer-reviewed CVPR, ICCV, WACV and AAAI papers. Limitations are analytical unless the paper explicitly reports them.']];
const headers = ['Type','Year','Venue','Paper','Method in brief','Limitation / open risk','Explanation output','Official paper link'];
sh.getRange('A4:H4').values = [headers];
sh.getRange('A5:H24').values = papers.map(p=>[p.category,p.year,p.venue,p.paper,p.method,p.limitation,p.explanation,p.url]);
sh.getRange('A1:H24').format.font = {name:'Arial',size:11,color:'#182638'};
sh.getRange('A1:H1').format = {fill:'#10263F',font:{name:'Arial',size:18,bold:true,color:'#FFFFFF'}};
sh.getRange('A2:H2').format = {fill:'#E9F0F5',font:{name:'Arial',size:10,color:'#35536C'}};
sh.getRange('A4:H4').format = {fill:'#1C4D72',font:{name:'Arial',size:11,bold:true,color:'#FFFFFF'}};
sh.getRange('A5:H24').format.wrapText = true;
sh.getRange('A5:H24').format.verticalAlignment = 'center';
sh.getRange('A4:H24').format.borders = {preset:'all',style:'thin',color:'#D6E0E8'};
const widths = [165,65,80,390,460,460,155,470];
'ABCDEFGH'.split('').forEach((c,i)=>{sh.getRange(`${c}:${c}`).format.columnWidthPx=widths[i];});
sh.getRange('1:1').format.rowHeightPx=39;
sh.getRange('2:2').format.rowHeightPx=30;
sh.getRange('4:4').format.rowHeightPx=31;
for(let i=0;i<papers.length;i++){
  const row=5+i;
  sh.getRange(`${row}:${row}`).format.rowHeightPx=78;
  sh.getRange(`A${row}:H${row}`).format.fill = i%2===0?'#FFFFFF':'#F4F8FA';
  sh.getRange(`A${row}`).format.font = {name:'Arial',size:10,bold:true,color:'#0E5C83'};
  sh.getRange(`H${row}`).format.font = {name:'Arial',size:10,color:'#1769AA'};
}
sh.freezePanes.freezeRows(4);
const table=sh.tables.add('A4:H24',true,'VADPaperMap');
table.showFilterButton = true;
wb.recalculate();
const xlsxPath=path.join(out,'VAD_Paper_Map_2026.xlsx');
await (await SpreadsheetFile.exportXlsx(wb)).save(xlsxPath);
try {const preview=await wb.render({sheetName:'Paper map',range:'A1:E8',scale:1,format:'png'});await fs.writeFile(path.join(tmp,'sheet-preview.png'),new Uint8Array(await preview.arrayBuffer()));} catch(e){console.log('Sheet preview unavailable:',e.message)}

// A presentation for a 20–30 minute faculty/research discussion.
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
const ppt=Presentation.create({slideSize:{width:1280,height:720}});
const C={navy:'#10263F',blue:'#1D5D85',ink:'#152A3A',muted:'#557083',light:'#EAF2F6',white:'#FFFFFF',line:'#D3E0E8',accent:'#0D8C8F'};
const font='Arial';
function box(slide,text,x,y,w,h,size=25,bold=false,color=C.ink,fill='none',align='left'){
  const s=slide.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill,line:{fill:'none',width:0}});
  s.text=text;s.text.style={typeface:font,fontSize:size,bold,color,alignment:align,autoFit:'shrinkText',verticalAlignment:'middle'};return s;
}
function slide(title,subtitle=''){
  const s=ppt.slides.add();s.background.fill=C.white;
  box(s,title,54,42,1170,69,36,true,C.navy);
  if(subtitle)box(s,subtitle,56,111,1160,45,18,false,C.muted);
  return s;
}
function note(s,body){s.speakerNotes.textFrame.setText(body)}
function grid(s,values,widths,top=166,height=487,fontSize=18){
  const t=s.tables.add({rows:values.length,columns:values[0].length,left:54,top,width:1172,height,columnWidths:widths,values});
  t.styleOptions={headerRow:false,bandedRows:false};
  t.borders.assign({style:'solid',fill:C.line,width:1});
  t.rows[0].height=55;
  for(let r=1;r<values.length;r++)t.rows[r].height=(height-55)/(values.length-1);
  for(let r=0;r<values.length;r++)for(let c=0;c<values[0].length;c++){
    const cell=t.getCell(r,c);cell.fill=r===0?C.navy:(r%2===0?'#F5F9FB':C.white);
    cell.text.style={typeface:font,fontSize:r===0?18:fontSize,bold:r===0,color:r===0?C.white:C.ink,autoFit:'shrinkText'};
  }
  return t;
}
function tableSlide(category,subset,part,total){
  const s=slide(category+(total>1?` (${part}/${total})`:''),'Peer-reviewed CCTV/video papers; limitations are study scope or analytical risks');
  grid(s,[['Paper / venue','Method in brief','Limitation / open risk'],...subset.map(p=>[`${p.short} (${p.year}, ${p.venue})\n${p.paper}`,p.method,p.limitation])],[390,388,394],169,485,18);
  note(s,subset.map(p=>`[${p.id}] ${p.paper}\n${p.url}`).join('\n\n'));
}

let s=slide('Video anomaly detection for CCTV','A fresh, peer-reviewed research map • October 2026');
box(s,'From anomaly scores to evidence-linked explanations',56,242,1130,100,44,true,C.blue);
box(s,'20 papers across normality learning, weak supervision, vision-language detection and video anomaly understanding',58,377,1070,110,28,false,C.ink);
box(s,'Faculty / research group discussion  •  20–30 minutes',58,614,900,35,20,false,C.muted);
note(s,'Scope: accepted main-conference CVPR, ICCV, WACV and AAAI papers only. The companion workbook contains all official paper links.');

s=slide('Two axes separate the methods','Training regime and output type answer different questions');
grid(s,[['Training signal','Typical objective','Typical output'],['Normal video only','Model normal appearance or motion','Reconstruction or prediction error'],['Video labels','Rank anomalous temporal segments','Frame / segment anomaly score'],['Text or foundation models','Match events to language and visual concepts','Category, caption or generated reason'],['Human explanation labels','Learn what happened, when and why','Grounded event account']], [288,446,438],180,420,22);
box(s,'A VLM is only explainable when its stated reason matches visible, timed evidence.',59,625,1120,45,20,true,C.blue);
note(s,'The categories in the following tables describe the dominant method. A paper can combine supervision regimes. Explanation quality is separate from detection accuracy. Sources: EVAL CVPR 2023, CUVA CVPR 2024, Holmes-VAU CVPR 2025, VERA CVPR 2025.');

for(const cat of ['Normality learning','Weak supervision','Vision-language detection','Explainable / VAU']){
  const rows=papers.filter(p=>p.category===cat);
  const chunks=cat==='Explainable / VAU'?[rows.slice(0,3),rows.slice(3)]:[];
  if(cat!=='Explainable / VAU')for(let i=0;i<rows.length;i+=3)chunks.push(rows.slice(i,i+3));
  chunks.forEach((chunk,i)=>tableSlide(cat,chunk,i+1,chunks.length));
}

s=slide('Why explanations matter in CCTV','Detection and understanding support different human decisions');
grid(s,[['Question at review time','Score-based VAD','Evidence-linked VAU'],['What should I inspect?','Ranks suspicious frames','Names event and relevant moments'],['Why was it flagged?','Usually implicit in model features','States observable action and context'],['Can I audit a false alarm?','Requires watching the clip','Lets reviewer compare claim with frames'],['What is the failure risk?','Missed or noisy alarms','Hallucinated or ungrounded reasons']], [355,378,439],180,420,21);
box(s,'Value proposition: faster human triage and clearer audit trails if explanations are faithful.',57,626,1160,52,21,true,C.blue);
note(s,'This is an operational argument, not a claim that VLMs always have higher AUROC. Grounding and human utility must be measured. Sources: EVAL CVPR 2023; CUVA CVPR 2024; VERA CVPR 2025.');

s=slide('The central risk: a fluent explanation can be wrong','Evaluate detection, evidence coverage and explanation faithfulness separately');
grid(s,[['Stage','Failure mode','Measure'],['Sampler','Misses a brief or occluded event','Anomaly coverage / recall at fixed frame budget'],['Detector','High AUROC but poor recall at usable FPR','Recall at low FPR; event localization'],['Language model','States unsupported objects, actions or causes','Human evidence audit; unsupported-claim rate'],['System','Too slow for CCTV review','Selection + generation latency']], [240,520,412],178,444,21);
note(s,'The Road Less Seen (CVPR 2026) shows why AUROC alone can hide low recall at meaningful false-positive thresholds. ASK-HINT (WACV 2026) reports limited temporal modeling. Source URLs in companion workbook.');

s=slide('Holmes-VAU and your current work','Keep completed experiments separate from proposed feedback retrieval');
grid(s,[['Status','What exists','What is still unproven'],['Published baseline','Holmes-VAU uses ATS and HIVAU-70k for multi-scale descriptions','One-way sampling can omit decisive evidence'],['Your completed Fast-ATS test','Coarse-to-fine scoring cut average time by about 39% on five example videos','No temporal ground truth or human explanation ratings'],['Thesis proposal','Uncertainty-triggered retrieval from an edge buffer','Needs implementation and controlled evaluation']], [236,495,441],180,420,20);
box(s,'The five-video result is a feasibility signal, not a benchmark accuracy claim.',57,624,1130,48,21,true,C.blue);
note(s,'Local sources: research/FAST_ATS_RESULTS_AND_NEXT_STEPS.md and MTP_Report_22084025.pdf. The Fast-ATS experiment uses only five repository clips; the thesis feedback loop is described as proposed methodology.');

s=slide('The novelty claim needs a narrower test','Recent work already studies uncertainty and context selection');
grid(s,[['Recent peer-reviewed work','What overlaps','Remaining testable question'],['Road Less Seen (CVPR 2026)','Explores uncertain low-scoring segments','Can a VLM request missed CCTV evidence during inference?'],['VADER (WACV 2026)','Samples context for causal reasoning','Does feedback improve grounded explanations over one-pass sampling?'],['ASK-HINT (WACV 2026)','Explains with action-centric questions','Can retrieved temporal context fix static-prompt blind spots?']], [305,350,517],180,420,19);
box(s,'Frame the study as feedback for grounded VAU at a fixed compute budget.',58,622,1135,47,21,true,C.blue);
note(s,'Road Less Seen: https://openaccess.thecvf.com/content/CVPR2026/html/Acharya_The_Road_Less_Seen_Segment_Exploration_for_Weakly_Supervised_Video_CVPR_2026_paper.html\nVADER: https://openaccess.thecvf.com/content/WACV2026/html/Cheng_VADER_Towards_Causal_Video_Anomaly_Understanding_with_Relation-Aware_Large_Language_WACV_2026_paper.html\nASK-HINT: https://openaccess.thecvf.com/content/WACV2026/html/Zou_Unlocking_Vision-Language_Models_for_Video_Anomaly_Detection_via_Fine-Grained_Prompting_WACV_2026_paper.html');

s=slide('A fair experiment for the next phase','One fixed model, prompt and frame budget across sampling strategies');
grid(s,[['Compare','Measure','Dataset / annotation'],['Uniform, ATS, Fast-ATS, feedback retrieval','Event coverage and recall at low FPR','UCF-Crime or XD-Violence with temporal labels'],['Same four strategies','Event and cause correctness; unsupported claims','HIVAU-70k or CUVA plus human review'],['Same hardware and clip lengths','Selection time, generation time, frames / tokens','Long and short clips; occlusion subset']], [338,470,364],180,420,20);
box(s,'Report gains only when they hold at comparable frame and compute budgets.',57,623,1140,45,21,true,C.blue);
note(s,'Use public splits and dataset protocols from the selected papers. The occlusion subset requires explicit labels. Treat human cause judgments as separate from automatic text similarity metrics.');

s=slide('Recommended reading order','Read one paper per step, then run the controlled experiment');
grid(s,[['Step','Paper','Reason'],['1','Sultani et al. (CVPR 2018)','Defines real surveillance VAD and UCF-Crime'],['2','Holmes-VAU (CVPR 2025)','Your architecture and sampling baseline'],['3','CUVA (CVPR 2024)','Makes cause and effect evaluation concrete'],['4','VERA (CVPR 2025)','Explains prompting without weight updates'],['5','Road Less Seen + VADER (2026)','Checks uncertainty and context novelty']], [120,494,558],170,480,20);
note(s,'All official links are in the companion workbook. Suggested sequence emphasizes the user’s Holmes-VAU direction and 2026 overlap.');

const finalPptx=path.join(out,'CCTV_VAD_Literature_Review_2026_v4.pptx');
const candidate=path.join(tmp,'candidate.pptx');
await (await PresentationFile.exportPptx(ppt)).save(candidate);
const slideCount=15;
const tableSlides=[];for(let i=2;i<=slideCount;i++)tableSlides.push(i);
const result=await finalizePresentation({workspaceDir:root,candidatePath:candidate,finalPath:finalPptx,
  pythonExecutable:runtimePython,
  integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
  layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
  layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-heading-fit',...tableSlides.flatMap(n=>['--require-native-table-slide',String(n)])],
  requiredNativeTableOwnerSlides:tableSlides,
  fontPolicy:{basis:'design',families:[font]},verifyArtifactToolImport:true,
  receiptPath:path.join(tmp,'validation-v4.json')});
console.log(JSON.stringify({papers:papers.length,slides:slideCount,xlsxPath,finalPptx,result},null,2));
for(let i=0;i<slideCount;i++){
  try{const b=await ppt.export({slide:ppt.slides.getItem(i),format:'png',scale:0.7});await fs.writeFile(path.join(tmp,`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await b.arrayBuffer()));}catch(e){console.log('Slide preview error',i+1,e.message)}
}
