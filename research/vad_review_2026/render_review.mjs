import fs from 'node:fs/promises';
import path from 'node:path';
import {FileBlob,PresentationFile} from '@oai/artifact-tool';
const dir='/Users/yashwanthp/Downloads/HolmesVAU/research/vad_review_2026';
const ppt=await PresentationFile.importPptx(await FileBlob.load(path.join(dir,'output/CCTV_VAD_Literature_Review_2026_v4.pptx')));
for(let i=0;i<15;i++){
  const blob=await ppt.export({slide:ppt.slides.getItem(i),format:'png',scale:0.8});
  await fs.writeFile(path.join(dir,'.build',`slide-${String(i+1).padStart(2,'0')}.png`),new Uint8Array(await blob.arrayBuffer()));
}
