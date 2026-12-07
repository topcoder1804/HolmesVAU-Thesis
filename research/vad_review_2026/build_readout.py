import json
from pathlib import Path

base=Path('/Users/yashwanthp/Downloads/HolmesVAU/research/vad_review_2026')
papers=json.loads((base/'papers.json').read_text())
out=base/'deliverables'
out.mkdir(exist_ok=True)
lines=[
    '# CCTV video anomaly detection: curated literature table',
    '',
    'Updated 3 October 2026. This is a selective map of 20 accepted main-conference papers from CVPR, ICCV, WACV and AAAI. The limitations column mixes stated study scope with my analytical assessment; it should not be read as a quotation from the authors.',
    '',
    '## How to interpret the categories',
    '',
    '- **Normality learning:** learns ordinary appearance or motion from normal footage and flags deviations.',
    '- **Weak supervision:** uses video-level labels to localize anomalous segments.',
    '- **Vision-language detection:** uses visual-text alignment or an MLLM primarily for scores, categories or regions. A language component alone does not establish a faithful explanation.',
    '- **Explainable VAD / VAU:** gives feature reasons, descriptions or causal accounts that a reviewer can compare with the video. CUVA is an evaluation benchmark and baseline, not a directly comparable detector.',
    '',
]
for cat in ['Normality learning','Weak supervision','Vision-language detection','Explainable / VAU']:
    lines.extend([f'## {cat}', '', '| Paper | Venue | Method in brief | Limitation / open risk |', '|---|---|---|---|'])
    for p in papers:
        if p['category']!=cat:continue
        lines.append(f"| [{p['paper']}]({p['url']}) | {p['venue']} {p['year']} | {p['method']} | {p['limitation']} |")
    lines.append('')
lines.extend([
    '## Why work on explainable VAD?',
    '',
    'A suspicious-event score can prioritize a clip, but a reviewer often needs to know what happened, when it happened and what visible evidence supports the claim. Models such as [EVAL](https://openaccess.thecvf.com/content/CVPR2023/html/Singh_EVAL_Explainable_Video_Anomaly_Localization_CVPR_2023_paper.html), [Holmes-VAU](https://openaccess.thecvf.com/content/CVPR2025/html/Zhang_Holmes-VAU_Towards_Long-term_Video_Anomaly_Understanding_at_Any_Granularity_CVPR_2025_paper.html), [VERA](https://openaccess.thecvf.com/content/CVPR2025/html/Ye_VERA_Explainable_Video_Anomaly_Detection_via_Verbalized_Learning_of_Vision-Language_CVPR_2025_paper.html) and [VADER](https://openaccess.thecvf.com/content/WACV2026/html/Cheng_VADER_Towards_Causal_Video_Anomaly_Understanding_with_Relation-Aware_Large_Language_WACV_2026_paper.html) attempt to supply increasingly rich reasons. [CUVA](https://openaccess.thecvf.com/content/CVPR2024/html/Du_Uncovering_What_Why_and_How_A_Comprehensive_Benchmark_for_Causation_CVPR_2024_paper.html) makes event, cause and effect evaluation explicit.',
    '',
    'The advantage is conditional: descriptions are useful only if they match the footage. A high anomaly AUC does not demonstrate that a generated reason is correct. Likewise, a fluent explanation does not guarantee the anomaly was detected or localized. Evaluate detection, temporal evidence coverage, explanation faithfulness and latency separately.',
    '',
    '## Implications for the Holmes-VAU thesis',
    '',
    'Your local Fast-ATS experiment reports about 39% lower average runtime than original ATS across five repository examples. It lacks temporal ground truth and human explanation ratings, so it shows a promising efficiency tradeoff, not a demonstrated accuracy gain. The uncertainty-triggered edge-buffer retrieval in your MTP report is a proposal that still needs implementation and testing.',
    '',
    '[The Road Less Seen](https://openaccess.thecvf.com/content/CVPR2026/html/Acharya_The_Road_Less_Seen_Segment_Exploration_for_Weakly_Supervised_Video_CVPR_2026_paper.html) already explores uncertain low-scoring video segments. [VADER](https://openaccess.thecvf.com/content/WACV2026/html/Cheng_VADER_Towards_Causal_Video_Anomaly_Understanding_with_Relation-Aware_Large_Language_WACV_2026_paper.html) already samples contextual keyframes for causal explanations. A defensible next question is whether feedback from a VLM can retrieve missed evidence during **inference**, improving grounded explanations over uniform, original ATS and Fast-ATS at the same frame and compute budget.',
    '',
    'A clean evaluation would include anomaly recall at practical false-alarm rates, event coverage, explanation correctness judged against timed evidence, unsupported-claim rate, and end-to-end latency. Keep the VLM, prompt, frame budget and hardware fixed across samplers.',
    '',
    '## Source and exclusion note',
    '',
    'I used your six supplied PDFs/XLSX and the HolmesVAU repository to recover your earlier classification and project status, then verified publication details against official conference proceedings. I excluded image-only industrial anomaly papers such as MambaAD and Wave-MambaAD from this CCTV video table; they solve a different task. I also excluded arXiv-only papers and workshop papers from the 20-paper shortlist.',
    '',
])
(out/'CCTV_VAD_Research_Table_2026.md').write_text('\n'.join(lines))
