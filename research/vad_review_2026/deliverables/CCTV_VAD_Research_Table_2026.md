# CCTV video anomaly detection: curated literature table

Updated 3 October 2026. This is a selective map of 20 accepted main-conference papers from CVPR, ICCV, WACV and AAAI. The limitations column mixes stated study scope with my analytical assessment; it should not be read as a quotation from the authors.

## How to interpret the categories

- **Normality learning:** learns ordinary appearance or motion from normal footage and flags deviations.
- **Weak supervision:** uses video-level labels to localize anomalous segments.
- **Vision-language detection:** uses visual-text alignment or an MLLM primarily for scores, categories or regions. A language component alone does not establish a faithful explanation.
- **Explainable VAD / VAU:** gives feature reasons, descriptions or causal accounts that a reviewer can compare with the video. CUVA is an evaluation benchmark and baseline, not a directly comparable detector.

## Normality learning

| Paper | Venue | Method in brief | Limitation / open risk |
|---|---|---|---|
| [Future Frame Prediction for Anomaly Detection – A New Baseline](https://openaccess.thecvf.com/content_cvpr_2018/html/Liu_Future_Frame_Prediction_CVPR_2018_paper.html) | CVPR 2018 | Predict the next frame from normal video; use appearance and optical-flow prediction error as anomaly evidence. | Unexpected but harmless motion can raise error; the score does not describe the event. |
| [Memorizing Normality to Detect Anomaly: Memory-Augmented Deep Autoencoder for Unsupervised Anomaly Detection](https://openaccess.thecvf.com/content_ICCV_2019/html/Gong_Memorizing_Normality_to_Detect_Anomaly_Memory-Augmented_Deep_Autoencoder_for_Unsupervised_ICCV_2019_paper.html) | ICCV 2019 | Reconstruct input using a memory of normal prototypes; high residual signals a possible anomaly. | A reconstruction residual does not identify intent or cause; performance depends on the normal training scene. |
| [A Hybrid Video Anomaly Detection Framework via Memory-Augmented Flow Reconstruction and Flow-Guided Frame Prediction](https://openaccess.thecvf.com/content/ICCV2021/html/Liu_A_Hybrid_Video_Anomaly_Detection_Framework_via_Memory-Augmented_Flow_Reconstruction_ICCV_2021_paper.html) | ICCV 2021 | Combine normal optical-flow memory with conditional future-frame prediction; fuse both errors. | Motion or camera changes can affect flow; output remains a score rather than a semantic account. |

## Weak supervision

| Paper | Venue | Method in brief | Limitation / open risk |
|---|---|---|---|
| [Real-World Anomaly Detection in Surveillance Videos](https://openaccess.thecvf.com/content_cvpr_2018/html/Sultani_Real-World_Anomaly_Detection_CVPR_2018_paper.html) | CVPR 2018 | Learn a ranking score from video-level normal or anomalous labels using multiple-instance learning; introduced UCF-Crime. | Video labels do not reveal precise anomalous moments; frame scores do not explain the activity. |
| [Weakly-Supervised Video Anomaly Detection with Robust Temporal Feature Magnitude Learning](https://openaccess.thecvf.com/content/ICCV2021/html/Tian_Weakly-Supervised_Video_Anomaly_Detection_With_Robust_Temporal_Feature_Magnitude_Learning_ICCV_2021_paper.html) | ICCV 2021 | Use top-k feature magnitude ranking with multiscale temporal modeling to separate subtle anomalies. | Top-k weak supervision can miss ambiguous low-scoring segments; no event narrative. |
| [Dual Memory Units with Uncertainty Regulation for Weakly Supervised Video Anomaly Detection](https://ojs.aaai.org/index.php/AAAI/article/view/25489) | AAAI 2023 | Learn separate normal and abnormal memory banks plus uncertainty-aware normal features. | Improves discrimination, but the memory match and anomaly score are not a grounded explanation. |
| [Mixture of Experts Guided by Gaussian Splatters Matters: A new Approach to Weakly-Supervised Video Anomaly Detection](https://openaccess.thecvf.com/content/ICCV2025/html/Amicantonio_Mixture_of_Experts_Guided_by_Gaussian_Splatters_Matters_A_new_ICCV_2025_paper.html) | ICCV 2025 | Train anomaly-specific experts and use temporal Gaussian guidance to improve weak temporal labels. | Needs labeled anomaly types; expert scores do not state the event evidence or cause. |
| [The Road Less Seen: Segment Exploration for Weakly Supervised Video Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2026/html/Acharya_The_Road_Less_Seen_Segment_Exploration_for_Weakly_Supervised_Video_CVPR_2026_paper.html) | CVPR 2026 | Explore temporally diverse and uncertain low-scoring segments; assess recall at useful false-alarm rates. | Targets detection and missed segments, but does not generate evidence-linked natural-language explanations. |

## Vision-language detection

| Paper | Venue | Method in brief | Limitation / open risk |
|---|---|---|---|
| [VadCLIP: Adapting Vision-Language Models for Weakly Supervised Video Anomaly Detection](https://ojs.aaai.org/index.php/AAAI/article/view/28423) | AAAI 2024 | Combine CLIP visual classification with image-text alignment for coarse and fine anomaly categories. | Text similarities help categorization, but they are not a causal or evidence-grounded narrative. |
| [Open-Vocabulary Video Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2024/html/Wu_Open-Vocabulary_Video_Anomaly_Detection_CVPR_2024_paper.html) | CVPR 2024 | Separate class-agnostic detection from text-aligned categorization; synthesize possible unseen anomalies. | Open-vocabulary labels remain constrained by text concepts and do not explain why a scene is suspicious. |
| [Anomize: Better Open Vocabulary Video Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2025/html/Li_Anomize_Better_Open_Vocabulary_Video_Anomaly_Detection_CVPR_2025_paper.html) | CVPR 2025 | Fuse multiple visual levels with matching text and label relations to improve novel-anomaly scoring and categorization. | Novel categories can still be visually ambiguous; category labels do not establish a grounded event explanation. |
| [Alert-CLIP: Abnormality-aware Latent-Enhanced Representation Tuning of CLIP for Video Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2026/html/Zhu_Alert-CLIP_Abnormality-aware_Latent-Enhanced_Representation_Tuning_of_CLIP_for_Video_Anomaly_CVPR_2026_paper.html) | CVPR 2026 | Align video labels, anomaly regions and descriptive text to make CLIP more anomaly-aware. | Low-visibility and degraded video remain failure cases; alignment is not a verified incident narrative. |
| [No Need For Real Anomaly: MLLM Empowered Zero-Shot Video Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2026/html/Dai_No_Need_For_Real_Anomaly_MLLM_Empowered_Zero-Shot_Video_Anomaly_CVPR_2026_paper.html) | CVPR 2026 | Train with synthetic object anomalies; use an MLLM and token compression for zero-shot frame and pixel detection. | Synthetic anomalies may miss real CCTV event structure; the paper evaluates detection, not explanation faithfulness. |

## Explainable / VAU

| Paper | Venue | Method in brief | Limitation / open risk |
|---|---|---|---|
| [EVAL: Explainable Video Anomaly Localization](https://openaccess.thecvf.com/content/CVPR2023/html/Singh_EVAL_Explainable_Video_Anomaly_Localization_CVPR_2023_paper.html) | CVPR 2023 | Learn object appearance and motion features, then explain departures from a scene-specific normal model. | Designed around one scene's normality; feature-level reasons have limited event and causal detail. |
| [Harnessing Large Language Models for Training-free Video Anomaly Detection](https://openaccess.thecvf.com/content/CVPR2024/html/Zanella_Harnessing_Large_Language_Models_for_Training-free_Video_Anomaly_Detection_CVPR_2024_paper.html) | CVPR 2024 | Caption video frames with a VLM; aggregate captions and estimate anomaly scores using an LLM. | Caption errors propagate to scores; frame descriptions may omit subtle temporal evidence. |
| [Uncovering What Why and How: A Comprehensive Benchmark for Causation Understanding of Video Anomaly](https://openaccess.thecvf.com/content/CVPR2024/html/Du_Uncovering_What_Why_and_How_A_Comprehensive_Benchmark_for_Causation_CVPR_2024_paper.html) | CVPR 2024 | Benchmark and prompt baseline with human labels for event, cause and effect; includes an explanation metric. | Primarily a benchmark, so it should not be compared with detectors as if it were a trained model. |
| [Holmes-VAU: Towards Long-term Video Anomaly Understanding at Any Granularity](https://openaccess.thecvf.com/content/CVPR2025/html/Zhang_Holmes-VAU_Towards_Long-term_Video_Anomaly_Understanding_at_Any_Granularity_CVPR_2025_paper.html) | CVPR 2025 | Use anomaly-focused temporal sampling and HIVAU-70k instruction tuning for clip, event and video explanations. | The VLM cannot explain evidence omitted by the initial sampler; text may be fluent without being grounded. |
| [VERA: Explainable Video Anomaly Detection via Verbalized Learning of Vision-Language Models](https://openaccess.thecvf.com/content/CVPR2025/html/Ye_VERA_Explainable_Video_Anomaly_Detection_via_Verbalized_Learning_of_Vision-Language_CVPR_2025_paper.html) | CVPR 2025 | Optimize guiding questions through VLM dialogue while freezing model weights; produce segment and frame scores with reasons. | The optimized prompts cannot recover visual evidence absent from the sampled frames. |
| [VADER: Towards Causal Video Anomaly Understanding with Relation-Aware Large Language Models](https://openaccess.thecvf.com/content/WACV2026/html/Cheng_VADER_Towards_Causal_Video_Anomaly_Understanding_with_Relation-Aware_Large_Language_WACV_2026_paper.html) | WACV 2026 | Combine anomaly scoring, context-aware keyframes and object relations to describe event causes. | The authors note dependence on upstream modules and bias toward high-motion or object-centric events. |
| [Unlocking Vision-Language Models for Video Anomaly Detection via Fine-Grained Prompting](https://openaccess.thecvf.com/content/WACV2026/html/Zou_Unlocking_Vision-Language_Models_for_Video_Anomaly_Detection_via_Fine-Grained_Prompting_WACV_2026_paper.html) | WACV 2026 | Use structured action-centric questions with a frozen VLM to elicit interpretable anomaly traces. | Authors report static offline prompts and limited temporal modeling of evolving events. |

## Why work on explainable VAD?

A suspicious-event score can prioritize a clip, but a reviewer often needs to know what happened, when it happened and what visible evidence supports the claim. Models such as [EVAL](https://openaccess.thecvf.com/content/CVPR2023/html/Singh_EVAL_Explainable_Video_Anomaly_Localization_CVPR_2023_paper.html), [Holmes-VAU](https://openaccess.thecvf.com/content/CVPR2025/html/Zhang_Holmes-VAU_Towards_Long-term_Video_Anomaly_Understanding_at_Any_Granularity_CVPR_2025_paper.html), [VERA](https://openaccess.thecvf.com/content/CVPR2025/html/Ye_VERA_Explainable_Video_Anomaly_Detection_via_Verbalized_Learning_of_Vision-Language_CVPR_2025_paper.html) and [VADER](https://openaccess.thecvf.com/content/WACV2026/html/Cheng_VADER_Towards_Causal_Video_Anomaly_Understanding_with_Relation-Aware_Large_Language_WACV_2026_paper.html) attempt to supply increasingly rich reasons. [CUVA](https://openaccess.thecvf.com/content/CVPR2024/html/Du_Uncovering_What_Why_and_How_A_Comprehensive_Benchmark_for_Causation_CVPR_2024_paper.html) makes event, cause and effect evaluation explicit.

The advantage is conditional: descriptions are useful only if they match the footage. A high anomaly AUC does not demonstrate that a generated reason is correct. Likewise, a fluent explanation does not guarantee the anomaly was detected or localized. Evaluate detection, temporal evidence coverage, explanation faithfulness and latency separately.

## Implications for the Holmes-VAU thesis

Your local Fast-ATS experiment reports about 39% lower average runtime than original ATS across five repository examples. It lacks temporal ground truth and human explanation ratings, so it shows a promising efficiency tradeoff, not a demonstrated accuracy gain. The uncertainty-triggered edge-buffer retrieval in your MTP report is a proposal that still needs implementation and testing.

[The Road Less Seen](https://openaccess.thecvf.com/content/CVPR2026/html/Acharya_The_Road_Less_Seen_Segment_Exploration_for_Weakly_Supervised_Video_CVPR_2026_paper.html) already explores uncertain low-scoring video segments. [VADER](https://openaccess.thecvf.com/content/WACV2026/html/Cheng_VADER_Towards_Causal_Video_Anomaly_Understanding_with_Relation-Aware_Large_Language_WACV_2026_paper.html) already samples contextual keyframes for causal explanations. A defensible next question is whether feedback from a VLM can retrieve missed evidence during **inference**, improving grounded explanations over uniform, original ATS and Fast-ATS at the same frame and compute budget.

A clean evaluation would include anomaly recall at practical false-alarm rates, event coverage, explanation correctness judged against timed evidence, unsupported-claim rate, and end-to-end latency. Keep the VLM, prompt, frame budget and hardware fixed across samplers.

## Source and exclusion note

I used your six supplied PDFs/XLSX and the HolmesVAU repository to recover your earlier classification and project status, then verified publication details against official conference proceedings. I excluded image-only industrial anomaly papers such as MambaAD and Wave-MambaAD from this CCTV video table; they solve a different task. I also excluded arXiv-only papers and workshop papers from the 20-paper shortlist.
