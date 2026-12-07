# CCTV video anomaly detection: presentation briefing and speaker script

**For the 25-slide faculty/research-group presentation on 21 November 2026.** Allow about 25–30 minutes, then questions. The paper tables come first (slides 2–15), followed by the reason for pursuing explainable VAD, the Holmes-VAU baseline, your Fast-ATS work, and the thesis plan.

## The argument in one minute

The literature has improved anomaly **scoring**, **temporal localization**, and **category recognition**. A CCTV reviewer also needs an account of what happened, when, and which frames support it. That is the reason to study explainable video anomaly detection: a grounded report can help a human inspect an alert and audit errors. Fluency is not proof of truth, so explanation correctness must be evaluated separately from detection AUROC.

Holmes-VAU is a defensible baseline because it is a peer-reviewed CVPR 2025 long-video anomaly-understanding system with public code, a released 2B checkpoint, hierarchical clip/event/video descriptions, and a clearly separable temporal sampler. Your completed work changes that sampler to Fast-ATS. On five included example clips, mean end-to-end time fell from **102.41 s (ATS)** to **62.39 s (Fast-ATS)**, a **39.1% reduction**; mean scored candidates fell from **230.0 to 122.2**. Uniform sampling remained faster at **13.02 s** mean. These five outputs show feasibility and an efficiency tradeoff, not higher detection accuracy or explanation faithfulness.

The next thesis question must account for [UGHR, IEEE Transactions on Multimedia 2026](https://ieeexplore.ieee.org/abstract/document/11685276), which already uses uncertainty-guided context retrieval for VAD. A narrower question is whether **an initial Holmes-VAU explanation can identify missing evidence and request a small, targeted set of additional frames**, improving grounded what/when/why accounts over ATS, Fast-ATS, uniform, and a simple uncertainty-retrieval baseline at a matched frame and compute budget. This is proposed work, not an implemented result.

## Suggested pacing

- **Slides 1–2 (2 minutes):** question and taxonomy.
- **Slides 3–15 (12–14 minutes):** paper tables. Explain the main mechanism and limitation of each pair; do not read every table cell.
- **Slides 16–17 (3 minutes):** value of explainability and why Holmes-VAU is the experimental baseline.
- **Slides 18–21 (5–6 minutes):** controlled comparison, Fast-ATS, actual timings and evidence limits.
- **Slides 22–25 (4–5 minutes):** novelty boundary, next experiments, evaluation and close.

## Read-aloud script
## Slide 1 — Suspicious activity detection from CCTV (about 45 seconds)

Good evening. This presentation asks how a CCTV system can move from flagging unusual frames to providing a useful, checkable account of suspicious activity. I will begin with twenty-one papers, grouped by their central methods. Then I will show the Holmes-VAU baseline, the Fast-ATS sampling change I implemented, the results from five example videos, and a narrower thesis direction. The main distinction throughout is between a detection score and a statement that a reviewer can verify against the actual footage.

## Slide 2 — How the 21 papers are grouped (about 55 seconds)

The five groups answer different questions. Normality learning predicts or reconstructs ordinary video and treats large error as unusual. Weak supervision uses whole-video labels to learn which parts of the video are anomalous. Vision-language detection aligns visual features with words, including categories not used in training. Explainable video anomaly understanding tries to describe the event and sometimes its cause or effect. The fifth group is adaptive context retrieval: the model seeks additional context when its first visual evidence is ambiguous. These categories describe the paper's principal contribution, not exclusive ingredients. The key caution is that a good AUROC means useful ranking of anomalous frames; it does not prove that a written explanation is faithful.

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

This is strong evidence that prompt wording and granularity matter. At the same time, ASK-HINT uses prompts prepared offline and has limited modeling of evolving events. Even a good action question can be answered incorrectly if the relevant moment was not sampled. A newly identified 2026 journal paper follows because it directly affects the thesis novelty claim.

## Slide 15 — Adaptive retrieval: direct thesis overlap (about 1 minute)

This is the most important new related paper for the proposed thesis. UGHR, published in IEEE Transactions on Multimedia in 2026, is a training-free VLM framework for video anomaly detection under sparse visual cues such as low light or occlusion. An uncertainty gate decides whether the current scene needs more information. A hierarchical retriever then searches temporal, intra-scene, and semantically similar high-confidence context. The authors report improvements over training-free baselines on XD-Violence, UCF-Crime and ShanghaiTech in their own protocol.

This means I should not claim that uncertainty-triggered retrieval itself is new. The remaining research question is whether evidence requested **after a Holmes-VAU explanation** can correct a particular unsupported claim or missing event detail, with a strict visual and compute budget. UGHR's main target is detection under weak cues; my proposed test would focus on the correctness and grounding of the generated incident account.

## Slide 16 — Why explainable VAD matters (about 1 minute)

Suppose a detector flags a ten-minute camera recording. A score tells the reviewer where to look, but not what happened. A better incident report could say that a person entered a restricted area, approached an object, and left with it, with timestamps and frames for each part. That report can speed inspection and make a false alarm easier to audit.

The advantage is conditional. A language model can confidently invent a weapon, a motive, or a causal sequence. We therefore need two separate checks: did the system find the anomaly, and are the words supported by the selected video evidence? Explainability is worth pursuing when it improves a human reviewer's ability to understand and verify the alert, rather than merely producing a fluent sentence.

## Slide 17 — Why Holmes-VAU is the baseline (about 1 minute 35 seconds)

I selected Holmes-VAU for three research reasons. First, it is specifically designed for long-video anomaly understanding, which matches the CCTV problem more closely than image-only defect detection or short closed-set action recognition. Second, its HIVAU-70k data describe anomalies at clip, event, and whole-video scales. That lets us ask for more than a frame score: we can evaluate what happened and how the pieces of an event fit together. Third, its public code and released HolmesVAU-2B checkpoint let me reproduce the model and hold it fixed while changing only the frame-selection policy.

The published pipeline scores candidate frames, uses ATS to allocate a small visual budget, then sends selected frames to an InternVL2-based model to generate an explanation. In simplified form, ATS builds a cumulative weight from anomaly scores, C(t) = sum of (s_i + tau), and selects roughly equal intervals along that weighted timeline. High-score regions get more frames without abandoning the rest of the video. Its weakness is upstream: if decisive evidence is absent from the chosen set, the language model cannot see it. My thesis can measure that bottleneck directly.

## Slide 18 — Controlled sampler comparison (about 1 minute)

In the local experiment I kept HolmesVAU-2B, the prompt, the video inputs and the final twelve-frame budget fixed. Uniform sampling gives broad, cheap coverage. Original ATS scores a candidate every sixteen frames and selects twelve using anomaly density. Fast-ATS is my modified policy, which tries to spend less time scoring candidates while retaining both anomaly focus and global context. Holding these settings fixed is essential: otherwise a difference in generated wording could come from the model, prompt, or number of images rather than the sampler.

## Slide 19 — Our change: Fast-ATS (about 1 minute 15 seconds)

The original ATS scans the whole video at a stride of sixteen frames. Fast-ATS starts with a coarse full-video scan every forty-eight frames. It chooses up to four high-scoring regions that are separated in time, then scores additional candidates within eight seconds of each center at the denser sixteen-frame stride. It finally selects eight anomaly-focused frames and reserves four of the twelve final frames for uniform context.

The design aims to avoid two problems at once: the cost of scoring too many long-video candidates and the loss of context that can occur if selection collapses onto one intense moment. This is a sampler change only. It does not retrain the 2B model or prove that the new frames are better; that needs annotation-based evaluation.

## Slide 20 — Five-video runtime comparison (about 1 minute 15 seconds)

These are the end-to-end times from one Colab T4 run on five example clips, all with twelve final frames. Fast-ATS brought the mean from 102.41 seconds for ATS to 62.39 seconds, about 39.1 percent lower. The largest savings were on the longer fire and superwind videos, where the dense candidate scan was expensive. On the thirteen-second earthquake clip, Fast-ATS was slightly slower, because there were too few candidates to save much work.

Uniform sampling averaged 13.02 seconds and is much faster than either anomaly-aware method. This comparison therefore does not say that Fast-ATS is the fastest possible approach. The thesis question is whether its additional scoring buys enough event evidence and explanation quality to justify the cost. At present we only have the timing, the selected frames, and qualitative generated responses.

## Slide 21 — What the experiment supports (about 1 minute 15 seconds)

Fast-ATS scored 122.2 candidate frames on average, compared with 230.0 for ATS, a reduction of about 46.9 percent. The two policies gave broadly similar event descriptions for the robbery, fire, and tornado examples. But wording and details varied; the car-accident clip also showed differences. In the file named earthquake, ATS and Fast-ATS described a car accident, while uniform described people running. The filename is not enough to decide which wording is correct. We need timed ground truth and a human check of the visible evidence.

This is why I call the result a promising efficiency tradeoff rather than an accuracy improvement. The five-video run is exploratory, a short-video duplicate-index case was subsequently fixed in code, and the saved output should be rerun before reporting a final result.

## Slide 22 — What is new and what is already known (about 1 minute 15 seconds)

The literature already covers several parts of the idea. The Road Less Seen explores uncertain low-scoring segments. VADER selects pre-event and post-event context for causal accounts. UGHR gates retrieval by uncertainty. Therefore I would not present uncertainty, contextual frames, or retrieval by themselves as novel.

My proposed experiment is narrower: after an initial Holmes-VAU account, can a controller identify a specific missing piece of visual evidence, request a limited set of additional frames, and revise or abstain from an unsupported claim? The comparison must use the same total visual budget and include a simple uncertainty-retrieval baseline, not just ATS and Fast-ATS. If feedback adds cost without improving grounded explanations, the hypothesis fails. This feedback controller remains a proposal, not completed work.

## Slide 23 — Next thesis steps (about 1 minute 20 seconds)

The next work is staged. First, rerun the corrected five-video sampler code and log candidate count, frame indices, selection time, generation time, and total time. Second, create a held-out set with event start and end times and short descriptions of the visible evidence. Third, benchmark uniform, original ATS, Fast-ATS, and a diversity-aware top-k sampler at the same twelve-frame budget. That gives a defensible answer to whether Fast-ATS improves evidence coverage as well as time.

Only then would I implement a feedback controller. It should request adjacent or alternative frames when the first explanation is not adequately supported, with a cap on extra frames and iterations. Finally, I would stress-test long videos, brief anomalies, occlusion, low light and multiple events. This order prevents a complex new module from masking a weak base sampler.

## Slide 24 — How the thesis will be judged (about 1 minute 15 seconds)

The evaluation needs five endpoints. Detection uses event recall at a fixed false-positive rate, plus frame AP and AUROC within a consistent dataset protocol. Evidence selection measures how much of the annotated event the chosen frames actually cover. Explanation quality needs a human check of what happened, when, and why, including the rate of unsupported claims and whether a model appropriately abstains. Efficiency logs candidate frames, vision calls, and selection and end-to-end latency. Robustness breaks these results down by length, event duration, occlusion and lighting.

BLEU or CIDEr can supplement this analysis, but text overlap alone cannot prove a generated report is true. A fair comparison holds the model, prompt, frame budget, hardware and dataset split fixed. The positive thesis result would be more grounded explanation at a justified additional cost, not just a higher language similarity score.

## Slide 25 — Research position (about 45 seconds)

To conclude, twenty-one papers show strong progress from anomaly scores to open-vocabulary labels and natural-language accounts. Holmes-VAU is the right experimental starting point for this project because it addresses long videos, supports multi-granular explanation, and has a released model with a clear sampling stage. My completed Fast-ATS work reduced the ATS runtime in a small exploratory test. The next defensible step is to measure what visual evidence each sampler preserves and whether its generated account is correct.

After that, I can test a limited feedback loop for missing evidence. The thesis will stand or fall on a controlled comparison of event coverage, explanation faithfulness and computational cost. Thank you. I would welcome feedback on the annotation plan and on the narrow explanation-grounding question.

## Paper-by-paper research briefing

Each result below is the paper's own reported result or a value explicitly reproduced in the reviewed comparison tables. Dataset, supervision, and metric protocols differ; the numbers are not a single leaderboard.

### 1. Future Frame Prediction — CVPR 2018

**Objective.** Detect unusual events without collecting anomaly examples by learning to predict the next normal frame.

**Method.** A U-Net-like generator predicts the next RGB frame from preceding frames. Appearance and optical-flow constraints encourage sharp and dynamically plausible predictions; an adversarial discriminator sharpens the output. At test time, low prediction quality indicates a departure from learned normal video dynamics. The method is scene dependent and produces a score rather than an incident account.

**Reported result.** Reported frame AUROC: UCSD Ped2 95.4%, Avenue 85.1%, ShanghaiTech 72.8% (also reproduced in HF2-VAD's comparison table).

**Limitation for this thesis.** Unexpected but harmless motion can raise error; the score does not describe the event.

**Official paper.** https://openaccess.thecvf.com/content_cvpr_2018/html/Liu_Future_Frame_Prediction_CVPR_2018_paper.html

### 2. MemAE — ICCV 2019

**Objective.** Prevent an autoencoder from simply reconstructing anomalies by restricting reconstruction to learned normal prototypes.

**Method.** An encoder maps an input into a latent query. Attention retrieves a sparse combination from a memory bank learned on normal data, and a decoder reconstructs the image or video feature from this memory-supported code. High reconstruction error is the anomaly signal. The key design is the memory bottleneck, which reduces the identity-mapping shortcut of ordinary autoencoders.

**Reported result.** Reported frame AUROC: UCSD Ped2 94.1%, Avenue 83.3%, ShanghaiTech 71.2% (HF2-VAD comparison table).

**Limitation for this thesis.** A reconstruction residual does not identify intent or cause; performance depends on the normal training scene.

**Official paper.** https://openaccess.thecvf.com/content_ICCV_2019/html/Gong_Memorizing_Normality_to_Detect_Anomaly_Memory-Augmented_Deep_Autoencoder_for_Unsupervised_ICCV_2019_paper.html

### 3. HF2-VAD — ICCV 2021

**Objective.** Improve normality-based VAD by modeling both motion and appearance instead of relying on either alone.

**Method.** The first branch reconstructs optical flow using a multilevel memory-augmented autoencoder with skip connections, encouraging normal-motion prototypes. The second branch uses reconstructed flow to condition a variational predictor of the next frame. Flow reconstruction and frame prediction errors are fused to score abnormal frames. The two branches help when a visual change is weak in one modality but clear in the other.

**Reported result.** The paper reports frame AUROC of 99.3% on UCSD Ped2, 91.1% on Avenue, and 76.2% on ShanghaiTech.

**Limitation for this thesis.** Motion or camera changes can affect flow; output remains a score rather than a semantic account.

**Official paper.** https://openaccess.thecvf.com/content/ICCV2021/html/Liu_A_Hybrid_Video_Anomaly_Detection_Framework_via_Memory-Augmented_Flow_Reconstruction_ICCV_2021_paper.html

### 4. UCF-Crime MIL — CVPR 2018

**Objective.** Learn to locate real surveillance anomalies using only video-level normal/abnormal labels.

**Method.** Each video is a bag of temporal segments. A feature encoder and score network give each segment an anomaly score. Multiple-instance learning ranks the highest-scoring segment in an anomalous video above the highest-scoring segment in a normal video; sparsity and temporal smoothness regularize scores. The paper also introduced UCF-Crime, a large real-world surveillance benchmark with 13 anomaly categories.

**Reported result.** UCF-Crime frame AUROC 75.41%; the paper also reports a 1.9% false-alarm rate on normal test videos at its stated threshold. UCF-Crime contains 1,900 videos and about 128 hours.

**Limitation for this thesis.** Video labels do not reveal precise anomalous moments; frame scores do not explain the activity.

**Official paper.** https://openaccess.thecvf.com/content_cvpr_2018/html/Sultani_Real-World_Anomaly_Detection_CVPR_2018_paper.html

### 5. RTFM — ICCV 2021

**Objective.** Use reliable feature magnitude to identify anomalous segments under coarse video-level labels.

**Method.** An I3D backbone extracts segment features. A temporal network aggregates local and long-range context, then robust temporal feature magnitude learning selects top-k feature magnitudes from positive and negative bags. The objective pushes magnitudes of likely anomalous segments above normal ones, while the scoring branch learns frame-level predictions. This mitigates noisy pseudo-positive segments in standard MIL.

**Reported result.** Reported frame AUROC 84.30% on UCF-Crime and AP 77.81% on XD-Violence (Holmes-VAU comparison table).

**Limitation for this thesis.** Top-k weak supervision can miss ambiguous low-scoring segments; no event narrative.

**Official paper.** https://openaccess.thecvf.com/content/ICCV2021/html/Tian_Weakly-Supervised_Video_Anomaly_Detection_With_Robust_Temporal_Feature_Magnitude_Learning_ICCV_2021_paper.html

### 6. UR-DMU — AAAI 2023

**Objective.** Reduce confusion between normal and abnormal segments in weakly supervised VAD.

**Method.** Dual memory units store normal and abnormal prototypes. An uncertainty regulation component discourages ambiguous normal features from contaminating the abnormal representation. Temporal features read from both memory banks, and the classifier combines the contrast with video-level supervision. The method directly improves discriminative scoring but does not produce natural-language event evidence.

**Reported result.** Holmes-VAU's common benchmark table lists UR-DMU at 86.97% UCF-Crime frame AUROC and 81.66% XD-Violence frame AP.

**Limitation for this thesis.** Improves discrimination, but the memory match and anomaly score are not a grounded explanation.

**Official paper.** https://ojs.aaai.org/index.php/AAAI/article/view/25489

### 7. GS-MoE — ICCV 2025

**Objective.** Recover more precise anomaly evidence from weak video labels by specializing temporal experts.

**Method.** Gaussian temporal splatters create smooth temporal guidance from coarse labels and model predictions. A mixture of experts specializes on anomaly patterns, while a gating mechanism combines expert scores for each segment. The method improves ranking in difficult temporal regions but assumes training anomaly classes and adds inference cost.

**Reported result.** Reported UCF-Crime frame AUROC 91.58%. The supplementary reports roughly 9.57 frames/s for the evaluated GS-MoE configuration versus 110.09 frames/s for UR-DMU; hardware and feature settings govern runtime comparisons.

**Limitation for this thesis.** Needs labeled anomaly types; expert scores do not state the event evidence or cause.

**Official paper.** https://openaccess.thecvf.com/content/ICCV2025/html/Amicantonio_Mixture_of_Experts_Guided_by_Gaussian_Splatters_Matters_A_new_ICCV_2025_paper.html

### 8. The Road Less Seen — CVPR 2026

**Objective.** Find anomalous segments that a weakly supervised model gives deceptively low scores.

**Method.** The method explores segments using prediction uncertainty and temporal diversity, then clusters temporal evidence so training need not focus only on the current top-scoring instances. Its paper emphasizes recall at operating points with usable false-positive rates, exposing shortcomings of AUROC-only comparison. A supplementary variant fuses an InternVL3 model at test time; that added model must be counted when comparing compute.

**Reported result.** Supplementary UCF-Crime table: dual exploration with I3D yields 85.63% AUROC and 36.42% AP; adding InternVL3 yields 87.80% AUROC and 38.33% AP. The main contribution includes recall at practical FPR.

**Limitation for this thesis.** Targets detection and missed segments, but does not generate evidence-linked natural-language explanations.

**Official paper.** https://openaccess.thecvf.com/content/CVPR2026/html/Acharya_The_Road_Less_Seen_Segment_Exploration_for_Weakly_Supervised_Video_CVPR_2026_paper.html

### 9. VadCLIP — AAAI 2024

**Objective.** Adapt CLIP to weakly supervised anomaly detection and text-aligned anomaly categories.

**Method.** VadCLIP uses a dual branch: a visual classification branch learns temporal anomaly evidence, while an image-text alignment branch compares video features with anomaly-aware text prompts. Alignment gives category semantics that ordinary score networks lack. Its outputs still depend on the prompt vocabulary and do not independently verify a causal incident narrative.

**Reported result.** The AAAI paper reports UCF-Crime frame AUROC 88.02% and XD-Violence frame AP 84.51%.

**Limitation for this thesis.** Text similarities help categorization, but they are not a causal or evidence-grounded narrative.

**Official paper.** https://ojs.aaai.org/index.php/AAAI/article/view/28423

### 10. OVVAD — CVPR 2024

**Objective.** Detect and name anomalies whose category was absent from training.

**Method.** The method separates class-agnostic anomaly localization from open-vocabulary category classification. Text embeddings represent seen and unseen classes; synthetic unseen anomaly examples improve category transfer. Keeping localization separate reduces the risk that an unseen label receives a low score simply because its text embedding is unfamiliar.

**Reported result.** In Holmes-VAU's UCF-Crime comparison, OVVAD has 86.40% frame AUROC; its XD-Violence AP is listed as 66.53%. Open-vocabulary class metrics use a distinct protocol and should be compared within that protocol.

**Limitation for this thesis.** Open-vocabulary labels remain constrained by text concepts and do not explain why a scene is suspicious.

**Official paper.** https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Open-Vocabulary_Video_Anomaly_Detection_CVPR_2024_paper.html

### 11. Anomize — CVPR 2025

**Objective.** Improve detection and naming of unseen anomaly categories when video and text similarities are ambiguous.

**Method.** Anomize combines visual representations at multiple levels with corresponding language information to reduce detection ambiguity. It also models relations among labels so unseen text embeddings are better positioned relative to known anomaly categories. The result is stronger open-vocabulary detection and categorization under the paper's split protocol.

**Reported result.** The paper reports stronger open-vocabulary results on UCF-Crime and XD-Violence. Under the protocol reproduced in Alert-CLIP's comparison, UCF-Crime overall AP is 69.31% and overall AUROC is 84.49%. Do not compare these with standard weak-supervision AUROC without aligning splits.

**Limitation for this thesis.** Novel categories can still be visually ambiguous; category labels do not establish a grounded event explanation.

**Official paper.** https://openaccess.thecvf.com/content/CVPR2025/html/Li_Anomize_Better_Open_Vocabulary_Video_Anomaly_Detection_CVPR_2025_paper.html

### 12. Alert-CLIP — CVPR 2026

**Objective.** Make CLIP sensitive to spatially localized and visually subtle video anomalies.

**Method.** Alert-CLIP tunes abnormality-aware latent representations with global video-text alignment, regional feature alignment and hard-negative discrimination. The regional branch draws attention to anomaly locations rather than treating the whole frame as a single semantic unit. Its temporal encoder uses a 2-layer transformer in the supplementary implementation. It remains a detection/alignment method unless its predicted region and description are checked for factual support.

**Reported result.** Weakly supervised protocol: UCF-Crime frame AUROC 89.32% and AP 33.57%. Zero-shot protocol: UCF-Crime AUROC 75.75% and XD-Violence AP 55.18%; these are different settings.

**Limitation for this thesis.** Low-visibility and degraded video remain failure cases; alignment is not a verified incident narrative.

**Official paper.** https://openaccess.thecvf.com/content/CVPR2026/html/Zhu_Alert-CLIP_Abnormality-aware_Latent-Enhanced_Representation_Tuning_of_CLIP_for_Video_Anomaly_CVPR_2026_paper.html

### 13. LAVIDA — CVPR 2026

**Objective.** Train a detector without real VAD anomaly data while preserving semantic understanding of unusual events.

**Method.** LAVIDA generates pseudo anomalies by transforming segmented objects, then trains on those synthetic exposures. A multimodal language model supplies semantic context, a multiscale semantic projector bridges video and language representations, and reverse-attention token compression retains sparse anomalous evidence while limiting computation. The method evaluates frame and pixel detection, not whether generated reasons match source frames.

**Reported result.** The CVPR paper reports zero-shot frame and pixel detection across four benchmarks. Its projector ablation lists 85.28% ShanghaiTech frame AUROC, 82.06% UCF-Crime frame AUROC, 90.62% XD-Violence AP, and 87.68% Ped2 pixel AUROC; use the paper's specific table protocol when citing.

**Limitation for this thesis.** Synthetic anomalies may miss real CCTV event structure; the paper evaluates detection, not explanation faithfulness.

**Official paper.** https://openaccess.thecvf.com/content/CVPR2026/html/Dai_No_Need_For_Real_Anomaly_MLLM_Empowered_Zero-Shot_Video_Anomaly_CVPR_2026_paper.html

### 14. EVAL — CVPR 2023

**Objective.** Localize an anomaly and explain which interpretable appearance or motion property departs from scene normality.

**Method.** EVAL learns object-level attributes for appearance and motion from short video volumes. For each spatial region, it keeps exemplars of normal attributes. A test volume is compared with nearby normal exemplars; the largest abnormal attribute differences become the explanation. The model gives feature-level reasons such as unusual speed or direction, with spatial grounding, instead of a free-form causal story.

**Reported result.** EVAL reports region- and track-based detection AUC (RBDC/TBDC), which assess spatial-temporal localization; on Street Scene, the paper reports a TBDC improvement of more than 11 percentage points over its prior comparator. Its frame AUROC is not the primary metric.

**Limitation for this thesis.** Designed around one scene's normality; feature-level reasons have limited event and causal detail.

**Official paper.** https://openaccess.thecvf.com/content/CVPR2023/html/Singh_EVAL_Explainable_Video_Anomaly_Localization_CVPR_2023_paper.html

### 15. LAVAD — CVPR 2024

**Objective.** Use language descriptions to detect unusual events without training a VAD-specific model.

**Method.** A visual captioner describes sampled frames. Similarity-based caption cleaning replaces noisy captions with consistent descriptions from neighboring frames. An LLM summarizes temporal context and estimates anomaly likelihood from the cleaned captions. This gives a readable trace of what the system considered, but any object or action omitted or hallucinated by the captioner can propagate into both score and explanation.

**Reported result.** Reported UCF-Crime frame AUROC 80.28% and XD-Violence frame AP 62.01% in Holmes-VAU's common comparison table.

**Limitation for this thesis.** Caption errors propagate to scores; frame descriptions may omit subtle temporal evidence.

**Official paper.** https://openaccess.thecvf.com/content/CVPR2024/html/Zanella_Harnessing_Large_Language_Models_for_Training-free_Video_Anomaly_Detection_CVPR_2024_paper.html

### 16. CUVA benchmark — CVPR 2024

**Objective.** Benchmark whether a system can describe what happened, why it happened and what followed in an anomalous video.

**Method.** CUVA provides human annotations for anomaly events, causes and effects, plus evaluation methods for generated causal explanations. It probes video-language models with prompt baselines and an MMEval measure meant to better reflect human judgments than simple lexical overlap. It supplies a research target for explanation evaluation; it is not itself an anomaly detector.

**Reported result.** The paper evaluates video-language baselines on its causation tasks and shows a gap between fluent descriptions and causal understanding. Report MMEval or human-rated what/why/how scores, not detection AUROC, when comparing on CUVA.

**Limitation for this thesis.** Primarily a benchmark, so it should not be compared with detectors as if it were a trained model.

**Official paper.** https://openaccess.thecvf.com/content/CVPR2024/html/Du_Uncovering_What_Why_and_How_A_Comprehensive_Benchmark_for_Causation_CVPR_2024_paper.html

### 17. Holmes-VAU — CVPR 2025

**Objective.** Provide anomaly scores and explanations at clip, event and whole-video scales for long videos.

**Method.** Holmes-VAU builds HIVAU-70k with hierarchical annotations, then trains an anomaly-focused temporal sampler (ATS) to keep informative frames under a budget. A multimodal LLM initialized from InternVL2-2B receives sampled frames and is instruction tuned with LoRA to produce multi-granularity accounts. Detection and language understanding are both evaluated. The published sampler is one pass, so omitted visual evidence cannot be recovered during the language response.

**Reported result.** The paper reports 88.96% UCF-Crime frame AUROC and 87.68% XD-Violence frame AP. HIVAU-70k contains more than 70,000 hierarchical anomaly annotations; language metrics are reported separately.

**Limitation for this thesis.** The VLM cannot explain evidence omitted by the initial sampler; text may be fluent without being grounded.

**Official paper.** https://openaccess.thecvf.com/content/CVPR2025/html/Zhang_Holmes-VAU_Towards_Long-term_Video_Anomaly_Understanding_at_Any_Granularity_CVPR_2025_paper.html

### 18. VERA — CVPR 2025

**Objective.** Find effective explainable-VAD prompts without updating the deployed VLM's weights.

**Method.** VERA uses a verbalized-learning loop: a learner VLM answers guiding questions over sampled video segments; an optimizer VLM reads failures and revises those questions. Selected questions are fixed for inference with a frozen VLM. Segment anomaly judgments become frame scores through temporal aggregation and smoothing, while the model can give a sentence explaining its score. This saves task-specific fine tuning but relies on prompt transfer and adequate frame evidence.

**Reported result.** The paper reports 86.55% UCF-Crime frame AUROC. Its supplementary also evaluates XD-Violence AP; prompt-transfer results depend on which dataset generated the questions.

**Limitation for this thesis.** The optimized prompts cannot recover visual evidence absent from the sampled frames.

**Official paper.** https://openaccess.thecvf.com/content/CVPR2025/html/Ye_VERA_Explainable_Video_Anomaly_Detection_via_Verbalized_Learning_of_Vision-Language_CVPR_2025_paper.html

### 19. VADER — WACV 2026

**Objective.** Ground causal accounts of anomalies in relevant video context and relations between entities.

**Method.** VADER first obtains anomaly scores, then a context-aware event sampler chooses keyframes around the event. A relation extractor and contrastive relation encoder represent interactions among entities; an LLM uses these features to generate causal descriptions. The added context addresses single-frame ambiguity, although the paper's supplementary notes reliance on upstream detections and bias toward high-motion or object-centric events.

**Reported result.** On CUVA, VADER reports MMEval scores for description, causes and effects; its table lists 78.89, 66.30 and 63.26, respectively, in its stated setting. These are explanation metrics, not frame-detection AUROC.

**Limitation for this thesis.** The authors note dependence on upstream modules and bias toward high-motion or object-centric events.

**Official paper.** https://openaccess.thecvf.com/content/WACV2026/html/Cheng_VADER_Towards_Causal_Video_Anomaly_Understanding_with_Relation-Aware_Large_Language_WACV_2026_paper.html

### 20. ASK-HINT — WACV 2026

**Objective.** Get a frozen VLM to recognize CCTV anomalies by asking about concrete actions rather than abstract anomaly labels.

**Method.** ASK-HINT groups anomaly categories by shared action semantics. A VLM generates class-specific fine-grained questions, and semantic compression produces a compact representative set. At inference, the frozen VLM answers these action-centric questions and returns an anomaly decision and interpretable trace. Prompts can transfer between UCF-Crime and XD-Violence, but static prompt sets may miss evolving temporal relations or evidence not sampled.

**Reported result.** The paper reports 89.83% UCF-Crime AUROC with six guiding questions in an ablation; its cross-dataset table gives 89.93% UCF-Crime AUROC with UCF prompts and 90.31% XD-Violence AUROC with XD prompts. The transferred-prompt values are 81.86% and 87.11%, respectively.

**Limitation for this thesis.** Authors report static offline prompts and limited temporal modeling of evolving events.

**Official paper.** https://openaccess.thecvf.com/content/WACV2026/html/Zou_Unlocking_Vision-Language_Models_for_Video_Anomaly_Detection_via_Fine-Grained_Prompting_WACV_2026_paper.html

### 21. UGHR — IEEE Transactions on Multimedia 2026

**Objective.** Improve training-free VLM anomaly detection when visual cues are weak because of low light, occlusion or other ambiguity.

**Method.** An uncertainty-aware gate decides when additional context is needed. A hierarchical retriever finds high-confidence temporal, intra-scene and semantically similar examples to strengthen the decision. The framework is plug-and-play and does not require task-specific model training.

**Reported result.** The IEEE abstract reports gains over training-free methods on XD-Violence, UCF-Crime and ShanghaiTech, including challenging scenarios. This briefing does not quote exact metric values because they were not verified from the full tables.

**Limitation for this thesis.** UGHR overlaps directly with the broad idea of uncertainty-triggered retrieval. Its primary evaluation is detection, leaving the proposed Holmes-specific test of explanation-grounded feedback under a matched visual budget to be established experimentally.

**Official paper.** https://ieeexplore.ieee.org/abstract/document/11685276 (DOI 10.1109/TMM.2026.3733016)

## Technical and experimental notes for questions

**What ATS does.** Holmes-VAU scores a dense candidate sequence and constructs a cumulative anomaly-weight curve, schematically C(j) = sum over i≤j of (s_i + τ). Sampling approximately evenly along C allocates more frames to high-score intervals while retaining nonzero temporal coverage. The downstream VLM receives only the selected images. A missed candidate is therefore a potential explanation blind spot.

**What Fast-ATS changes.** The local implementation scans every 48 frames, picks up to four separated high-score centers, refines each within ±8 seconds at a 16-frame stride, and allocates eight anomaly-focused plus four uniform context frames. This reduced mean scored candidates from 230.0 to 122.2 and mean total time from 102.41 to 62.39 seconds across the five saved examples. Uniform sampling still took 13.02 seconds on average. The saved run used a T4 with standard attention. A short-video duplicate-index fallback was corrected after these outputs, so rerun before final reporting.

**What was measured.** Selected indices, text responses, candidate count, selection time, generation time and total time. There were no temporal event annotations, no blinded human faithfulness ratings, and only five included examples. Do not claim an accuracy gain, reliable causal understanding, or deployment readiness from these results.

**What the next thesis experiment would test.** A bounded controller examines the initial explanation and selected evidence, asks for additional frames only when a relevant claim is unsupported or the temporal sequence is incomplete, then revises or abstains. This should be compared with an equally budgeted simple uncertainty gate, because UGHR already covers that broad mechanism. A prospective objective could reward event coverage and supported claims while penalizing latency and extra frames; the exact objective and gate need validation rather than an assumed entropy threshold.

**Evaluation priority.** Annotate event intervals and visible evidence; assess selected-frame event coverage before language generation; then rate event, timestamp and causal statements against the actual footage. Report event recall at a practical false-positive rate, frame AP/AUROC, unsupported-claim rate, abstention calibration, candidate count and end-to-end time. Keep the backbone, prompt, dataset split, hardware and final frame budget fixed. Compare within datasets and supervision settings.

**Why long-term explainable VAD.** CCTV incidents can unfold over several moments: a person's approach, an interaction, an exit and an aftermath may be separated by minutes. A single high-score frame can miss the relation among these actions. A multi-granular model can summarize the local action, connected event and whole-video context. Its explanation has operational value only when the important moments are selected and the account remains faithful to them.

**Paper-selection note.** The core tables use accepted CVPR, ICCV, WACV, AAAI and IEEE TMM work relevant to video, with official links. Some material in the older MTP papers folder covers industrial image anomaly detection or narrower object/edge tasks; those are not counted as CCTV video-anomaly-understanding papers in this deck. The current implementation evidence comes from the HolmesVAU project folder and its Colab runs.
