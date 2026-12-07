# Speaker script for the CCTV video anomaly detection presentation

**Deck:** CCTV VAD Classification 2026, 20 slides  
**Audience:** Faculty or research group  
**Speaking time:** Approximately 25–28 minutes at a measured pace, including brief pauses at the paper tables. Questions can follow the final slide.  
**How to use this file:** The paragraphs under each slide are intended to be spoken. The timing labels are guides, not deadlines. Paper links and fuller technical notes are in the companion literature review.

## Slide 1 — Suspicious activity detection from CCTV (about 50 seconds)

Good morning. I am revisiting the problem of detecting suspicious activity in CCTV video, with a particular interest in systems that can explain what they detect. Over the next twenty slides, I will compare twenty peer-reviewed papers from CVPR, ICCV, WACV and AAAI. The papers range from classical prediction and reconstruction methods to recent vision-language and video anomaly understanding models.

My main question is not simply which model gives the highest anomaly score. For a real reviewer, it also matters which moment the model saw, what event it claims occurred, and whether that claim is supported by the footage. I will first map the methods, then explain why that evidence question makes explainable VAD a useful research direction. I will end with a thesis proposal grounded in my earlier Holmes-VAU work.

## Slide 2 — How the 20 papers are grouped (about 1 minute)

I have organized the papers by their main research contribution. Normality-learning methods use ordinary video to learn what a scene usually looks like. They flag a deviation, often through prediction or reconstruction error. Weakly supervised methods use video-level normal or abnormal labels and try to recover which frames caused the label. Vision-language detection methods introduce text concepts, often to detect or name anomaly categories that were not seen during training.

The last group moves closer to video anomaly understanding. These methods give an interpretable attribute, caption, event account or proposed cause. The boundaries are not absolute: a vision-language model can also output an anomaly score, and an explainable model may use a weakly supervised detector upstream. The classification helps us ask what each paper actually evaluates. In particular, a high area under the ROC curve, or AUROC, measures detection ranking. It does not tell us whether a sentence about the incident is correct.

## Slide 3 — Future Frame Prediction and MemAE (about 1 minute 20 seconds)

The first two papers represent normality learning. Future Frame Prediction trains a generator on ordinary video to predict the next frame from recent frames. The model is encouraged to preserve appearance and motion, and an unexpected event should be harder to predict. The anomaly signal comes from poor prediction quality, often measured using image similarity or PSNR. Its reported frame AUROC is 95.4 percent on UCSD Ped2, 85.1 on Avenue and 72.8 on ShanghaiTech.

MemAE takes a related but different route. It reconstructs an input through a memory bank of normal patterns. The memory bottleneck is important: an unrestricted autoencoder may reconstruct an anomalous object too well, but a decoder restricted to normal prototypes should leave a larger residual. Its reported AUROC is 94.1, 83.3 and 71.2 percent on those three datasets. These values describe discrimination on the stated benchmarks; they are not a ranking of explanatory quality. Both methods indicate that something differs from normality, but neither tells a reviewer what action happened or why it was suspicious.

## Slide 4 — HF2-VAD (about 1 minute)

HF2-VAD develops normality learning further by combining motion and appearance. One branch uses a memory-augmented model to reconstruct optical flow. A second branch uses flow information to predict the next frame. The final anomaly score fuses the two errors. The intuition is that an event may look nearly normal in a still image but have unusual motion, or the reverse.

The paper reports frame AUROC of 99.3 percent on Ped2, 91.1 on Avenue and 76.2 on ShanghaiTech. That shows why modeling both signals can be effective. At the same time, optical flow can change for reasons unrelated to a suspicious action, including camera motion or abrupt scene changes. More fundamentally, the fused output is still an anomaly score. This is the point where the review shifts from learning normal video to methods trained with coarse anomaly labels: can labels help identify the important time interval more directly?

## Slide 5 — UCF-Crime MIL and RTFM (about 1 minute 30 seconds)

Sultani and colleagues introduced a major weakly supervised setting through UCF-Crime. Instead of providing the exact anomalous frames for training, the data provide a label for the whole video. The model divides a video into temporal segments and uses multiple-instance learning, or MIL, to rank at least one segment from an anomalous video above segments from normal videos. Sparsity and temporal smoothness terms discourage noisy scores. The original paper reports 75.41 percent frame AUROC on UCF-Crime. That result is important historically because the data contain real, diverse surveillance events rather than only controlled scene anomalies.

RTFM addresses a weakness of selecting only the top-scoring segment. It looks at robust temporal feature magnitudes, with top-k selection and multiscale temporal context, to separate subtle anomalous segments from normal ones. The table reports 84.30 percent AUROC on UCF-Crime and 77.81 percent AP on XD-Violence. Those are different datasets and metrics, so I do not compare the percentages directly. The common limitation is that a video-level label can leave the true anomalous interval uncertain, and the output remains a score rather than an explanation.

## Slide 6 — UR-DMU and GS-MoE (about 1 minute 25 seconds)

UR-DMU tries to make weakly supervised representations more discriminative. It keeps separate memories for normal and abnormal patterns, then regulates uncertainty so ambiguous normal examples do not contaminate the learned abnormal representation. The reported benchmark values shown here are 86.97 percent UCF-Crime AUROC and 81.66 percent XD-Violence AP. The memory contrast can improve scoring, but it does not explain a particular actor or action to a human reviewer.

GS-MoE, published later, argues that anomaly types are too diverse for one shared scoring function. It uses a mixture of specialized experts with temporal Gaussian guidance to focus learning on plausible anomalous intervals. Its reported UCF-Crime AUROC is 91.58 percent. The supplementary material also reports a much lower inference rate than UR-DMU in its tested setup, so speed and hardware must be considered before claiming an operational advantage. More broadly, these papers show increasingly sophisticated temporal scoring. They also leave open the question of whether the model can state and justify what the event actually was.

## Slide 7 — The Road Less Seen (about 1 minute 20 seconds)

This 2026 paper is particularly relevant to the thesis because it questions how we evaluate weakly supervised VAD. The authors show that a model can have a respectable overall AUROC while missing many true anomalies at a false-positive rate that would be practical for deployment. Their method therefore explores low-scoring segments that are uncertain, as well as segments that are temporally and semantically diverse. The goal is to stop training from focusing only on easy, high-scoring anomalies.

The supplementary UCF-Crime table gives 85.63 percent AUROC and 36.42 percent AP for the I3D dual-exploration version. When an InternVL3 model is added, those values become 87.80 and 38.33 percent. That second setup uses extra model capacity, so it should be identified separately. The important lesson for my proposal is that uncertainty-based exploration already exists. My possible contribution would have to be narrower: allowing a video-language model to request additional evidence during inference when its initial view is insufficient.

## Slide 8 — VadCLIP and Open-Vocabulary VAD (about 1 minute 30 seconds)

We now move from purely visual scoring toward language concepts. VadCLIP adapts CLIP to weakly supervised VAD using two complementary branches. One branch learns a coarse visual anomaly decision; the other aligns video features with text descriptions for finer anomaly categories. Its paper reports 88.02 percent UCF-Crime AUROC and 84.51 percent XD-Violence AP. The text branch adds semantic structure, but a high text-image similarity is not itself a verified reason for an incident.

Open-Vocabulary Video Anomaly Detection asks a harder question: can a system detect and categorize events from classes absent during training? It separates class-agnostic anomaly detection from text-aligned class recognition and uses synthetic examples of possible unseen events. The table shows 86.40 percent UCF-Crime AUROC and 66.53 percent XD-Violence AP as reproduced in the Holmes-VAU comparison. Its contribution is the ability to name seen and unseen classes. A class label such as robbery or accident still leaves the reviewer needing the visible action and timestamp that support that label.

## Slide 9 — Anomize and Alert-CLIP (about 1 minute 25 seconds)

Anomize refines open-vocabulary detection by combining visual evidence at several levels with matching text and relations among category labels. This addresses two linked problems: a novel event can receive a weak anomaly score, and visually similar anomaly classes can be confused. Under its open-vocabulary protocol, the table reports 69.31 percent overall AP and 84.49 percent overall AUROC on UCF-Crime. I would compare these numbers only with results using the same open-vocabulary split and evaluation rules.

Alert-CLIP, from 2026, focuses on making CLIP more aware of abnormal regions. It aligns whole videos with labels, anomaly regions with detailed descriptions, and regions against hard negative examples. The weakly supervised UCF-Crime results here are 89.32 percent AUROC and 33.57 percent AP. Its zero-shot AUROC is 75.75 percent under a different setup. This paper gets closer to local visual evidence, but region-text alignment still needs a separate test of whether a generated incident statement is factually supported.

## Slide 10 — LAVIDA (about 1 minute 10 seconds)

LAVIDA investigates whether a video anomaly detector can be trained without real anomaly examples. It transforms segmented objects to create pseudo anomalies, uses a multimodal language model for semantic context, and compresses visual tokens so sparse anomalous details remain available at lower computational cost. The slide quotes an ablation of its proposed projector: 85.28 percent frame AUROC on ShanghaiTech, 82.06 on UCF-Crime, 90.62 percent AP on XD-Violence and 87.68 percent **pixel-level** AUROC on Ped2. The Ped2 value is a spatial metric, so it should not be interpreted as a frame-level result.

For this presentation, LAVIDA shows the value of language models and synthetic anomaly exposure when annotated surveillance anomalies are scarce. Its main evaluation, however, is detection at frame or pixel level. It does not establish that a written explanation would identify the right event or cite the right evidence. That distinction leads into the final group of papers.

## Slide 11 — EVAL and LAVAD (about 1 minute 30 seconds)

EVAL is an early and useful example of an explainable detector. It learns object appearance and motion attributes, then compares a region in a test video with normal exemplars from that scene. The explanation can identify the attribute that differs, such as unusual speed or direction. This is more interpretable than a reconstruction residual, and the paper emphasizes region- and track-based localization measures. On Street Scene, it reports a track-based detection improvement of more than eleven points over its prior comparator. Its explanations are still largely feature-level and scene-specific; they do not provide a full account of actors, sequence and cause.

LAVAD takes a language route. A visual model captions sampled frames, captions are cleaned using neighboring evidence, and an LLM summarizes the temporal context and estimates anomaly likelihood. Its reported comparison values are 80.28 percent UCF-Crime AUROC and 62.01 percent XD-Violence AP. The benefit is readable language without VAD-specific training. The weakness is that a captioning error can propagate into both the score and the explanation.

## Slide 12 — CUVA and Holmes-VAU (about 1 minute 45 seconds)

CUVA makes the evaluation target more explicit. It asks what happened, why it happened and what followed. It provides human annotations and explanation-oriented evaluation, including MMEval. CUVA is a benchmark and prompting baseline, not a detector whose AUROC should be placed in a leaderboard beside the previous models. Its role here is to remind us that causal understanding needs its own ground truth and human judgment.

Holmes-VAU is the paper I have worked with most directly. It addresses long-video anomaly understanding at clip, event and whole-video scales. The authors built HIVAU-70k with more than seventy thousand hierarchical annotations. An anomaly-focused temporal sampler, or ATS, chooses informative frames, and an InternVL2-based model is instruction tuned to answer questions and describe events. The paper reports 88.96 percent UCF-Crime AUROC and 87.68 percent XD-Violence AP, alongside language evaluations. Its central bottleneck for my proposed work is simple: if ATS leaves out the decisive moment, the language model cannot recover that missing visual evidence from the sampled input.

## Slide 13 — VERA and VADER (about 1 minute 35 seconds)

VERA explores explainable VAD without updating the deployed vision-language model's weights. A learner asks guiding questions about video segments; an optimizer model revises those questions after seeing failures. The selected questions are then used at inference, and segment outputs are aggregated into frame scores with a short explanation. The reported UCF-Crime frame AUROC is 86.55 percent. Better questions can improve the use of visible evidence, but they cannot recover a frame that was never supplied to the model.

VADER, a 2026 WACV paper, focuses more directly on causal description. It first scores anomalies, samples contextual keyframes, then encodes relations among objects before asking an LLM to reason about the event. On CUVA, the table lists MMEval values of 78.89 for description, 66.30 for causes and 63.26 for effects in the paper's setting. The authors also identify dependence on upstream modules and biases toward high-motion or object-centred events. VADER already uses context-aware sampling, so a new thesis cannot simply claim that contextual frames are novel.

## Slide 14 — ASK-HINT (about 1 minute 10 seconds)

ASK-HINT asks whether a frozen vision-language model performs better when its prompts refer to concrete actions rather than abstract labels. Instead of only asking whether a clip is abnormal, it can ask about visible interactions, such as confrontation, taking property, fire or smoke. The authors compress class-specific questions into a small set of shared action questions, which makes prompting more efficient and transferable. The slide shows 89.83 percent UCF-Crime AUROC in a six-question ablation and 90.31 percent XD-Violence AUROC with prompts from that dataset.

This is strong evidence that prompt wording and granularity matter. At the same time, ASK-HINT uses prompts prepared offline and has limited modeling of evolving events. Even a good action question can be answered incorrectly if the relevant moment was not sampled. This is the last paper in the classification, so the next slides turn from individual methods to the decision a CCTV reviewer must make.

## Slide 15 — What explainable VAD adds (about 1 minute 25 seconds)

Imagine that a model flags a thirty-minute camera recording. A score helps prioritize a time interval, which is valuable. But the reviewer still has to discover what happened. An evidence-grounded account could say that one person entered a restricted area at a particular timestamp, approached an object and left with it. The reviewer can then inspect the cited frames and either accept or reject each part of that account.

That is the practical reason I want to study explainable VAD: it may make review, auditing and error analysis more efficient. It is a conditional advantage, not an automatic claim that a language model has higher detection accuracy. Language introduces a new failure mode. A model may confidently describe an action or a cause that the video does not show. For a useful system, an explanation should name observable evidence, preserve temporal order, and be able to admit uncertainty when the frames are insufficient.

## Slide 16 — A fair comparison uses several endpoints (about 1 minute 30 seconds)

To test that value, I would not rely on a single leaderboard number. Frame AUROC measures ranking across thresholds, and AP is informative when anomalous frames are rare. Both should be reported within each paper's dataset and supervision protocol. At an operational level, I would also measure event recall at a fixed false-positive rate. A model can have a good aggregate AUROC and still miss a short event at a threshold that a control room could actually use.

For an explainable sampler, I would measure evidence coverage: how many annotated event moments are included in the frames shown to the language model? Then I would separately score the account: was the event correct, were the cited timestamps relevant, was the cause supported, and how many claims were unsupported? Finally, I would report frames, tokens and wall-clock latency on fixed hardware. Without that cost accounting, an apparent gain may simply reflect giving one method more visual evidence or more model calls.

## Slide 17 — Holmes-VAU and the current project (about 1 minute 40 seconds)

This slide separates three statuses that are easy to blur. The published Holmes-VAU system already has ATS and a multimodal model that can produce clip-, event- and video-level accounts. In my earlier local work, I experimented with a faster selection procedure called Fast-ATS. On five example clips, its mean selection time was 62.39 seconds versus 102.41 seconds for the original ATS setup, about a 39 percent reduction. That is a small feasibility result about selection time, not a benchmark accuracy result. Those five clips did not have the temporal ground truth or blinded human explanation ratings needed to show that the selected frames were better.

The feedback retrieval loop in my MTP report is the proposed next stage. After an initial set of frames produces an answer, the model would signal when evidence is missing and request additional frames from a buffered video interval. I have not presented that loop as implemented. The thesis would need to build it and test whether the extra retrieval improves correctness under a fixed budget.

## Slide 18 — A narrower thesis contribution (about 1 minute 30 seconds)

Recent papers make it important to state the novelty precisely. The Road Less Seen already explores uncertain, low-scoring segments. VADER already chooses contextual keyframes for causal description. ASK-HINT already uses concrete action questions to improve a frozen VLM. So the contribution I would investigate is not uncertainty, context or prompting alone.

The proposed difference is a closed loop during inference. An initial explanation would be checked for evidence sufficiency. If a claim depends on an action or temporal relation that is not visible in the selected frames, a controller would choose a short additional interval and ask the model to revise or abstain. The controller would stop when evidence is adequate or the frame and latency budget is exhausted. The paper claim would be limited to what the experiment actually demonstrates: better coverage and more faithful accounts than one-pass sampling at comparable cost. If it does not outperform ATS or Fast-ATS under that constraint, the hypothesis should be rejected.

## Slide 19 — Proposed evaluation (about 1 minute 40 seconds)

The core experiment would compare four sampling policies: uniform sampling, the published ATS baseline, local Fast-ATS and the proposed feedback retrieval. I would hold the backbone model, prompts, source videos, total frame budget and hardware constant. For detection, UCF-Crime and XD-Violence can supply temporal labels, and I would emphasize event coverage and recall at a practical false-positive rate. For explanation, HIVAU-70k and CUVA provide relevant tasks, but causal and evidence judgments should also include blinded human review.

The test set should explicitly include long clips, brief events, occlusion and low-light cases, because those are plausible points of failure for one-pass sampling. The ablations would remove the uncertainty signal, evidence check, retrieval policy and stopping rule one at a time. I would also measure selection time, generation time, frames and tokens. The proposed system succeeds only if it produces more correct, grounded incident accounts at similar compute and alert rates. A better explanation obtained by simply showing many more frames would not establish the intended contribution.

## Slide 20 — The research position (about 1 minute)

To conclude, conventional VAD primarily asks when a video is unusual. Video anomaly understanding asks what happened and what visible evidence supports that conclusion. The twenty papers show real progress in detection, temporal localization, open-vocabulary categories and generated descriptions. They also show that none of those outputs alone guarantees a faithful account of an incident.

That is why I want to continue with explainable VAD, especially from the Holmes-VAU starting point. The immediate research task is to test whether feedback-driven evidence retrieval can correct omissions made by one-pass sampling while respecting a fixed frame and compute budget. The work would be judged on detection, event coverage, explanation correctness and latency together. I have a separate literature review with the methods, model sketches, results and official links for every paper. Thank you. I would welcome feedback on the narrow research question and the proposed evaluation.
