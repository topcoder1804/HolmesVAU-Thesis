# Holmes-VAU Results Analysis and Thesis Next Steps

## 1. Scope of this report

This report analyzes the uploaded Holmes-VAU experiment archive. The primary comparison is the **12-frame experiment** on the repository's `examples/robbery.mp4` video.

The frame-budget runs are intentionally not used for the main conclusion, as requested. They can remain as supplementary exploratory data, but they do not establish a thesis result.

## 2. Experimental setup

| Item | Value |
|---|---|
| Video | `examples/robbery.mp4` |
| Video length | 2,730 frames |
| Frame rate | Approximately 27 FPS |
| Duration | Approximately 101.1 seconds |
| Selected-frame budget | 12 |
| Dense sampling frequency | Every 16th frame for anomaly-based methods |
| Device | `cuda:0`, Tesla T4 |
| Prompt | `Could you specify the anomaly events present in the video?` |
| Compared strategies | ATS, uniform, random, fixed-rate, top-k |

The experiment recorded selected frame indices, generated responses, elapsed time, and peak CUDA memory.

## 3. Main 12-frame results

| Strategy | Runtime | Peak CUDA memory | Temporal behavior |
|---|---:|---:|---|
| ATS | 129.63 s | 7,132 MB | Distributed across almost the entire video, with denser selection in anomaly-relevant regions |
| Uniform | 13.44 s | 7,132 MB | Evenly distributed across the complete video |
| Random | 13.58 s | 7,132 MB | Random coverage, with a fixed seed |
| Fixed-rate | 13.02 s | 7,132 MB | Regular stride beginning at the first frame |
| Top-k | 78.14 s | 7,132 MB | Highly concentrated in the early portion of the video |

The reported memory value should be treated as an approximate process-level peak rather than a precise sampler-only measurement. The model itself occupies most of the GPU memory.

## 4. Generated responses

### ATS

> The anomaly event involves a man in a dark hooded jacket and white gloves breaking into a house, entering a room, and then leaving the house, suggesting a potential burglary or theft.

### Uniform sampling

> The anomaly event involves a man in a blue hoodie and blue jeans entering the house through a door, and then leaving the house through a door, suggesting a suspicious or unauthorized entry.

### Random sampling

> The anomaly event involves a man in a grey hoodie and blue jeans entering a room, taking out a gun, and then leaving the room, suggesting a potential threat or violent act.

### Fixed-rate sampling

> The anomaly event involves the man in the blue hooded jacket and white gloves stealing items from the house, which is a suspicious and illegal activity.

### Top-k anomaly score

> The anomaly event involves the man in gray clothes breaking into the house, which is a suspicious and illegal act, deviating from the normal and expected behavior of a person in a residential area.

## 5. Interpretation

### 5.1 All strategies detected the general abnormal context

Every strategy generated an answer involving suspicious entry, burglary, theft, or a related event. This suggests that the video contains visually recognizable evidence and that the model can identify the broad event even with only 12 frames.

### 5.2 ATS preserved long-video coverage

ATS selected frames from approximately 0.6 seconds through approximately 100.2 seconds. This is its most important qualitative difference from top-k selection: ATS did not collapse all evidence into one short temporal region.

The selected indices were:

```text
[16, 144, 288, 416, 544, 832, 1008, 1168,
 1568, 1888, 2128, 2704]
```

This distribution is consistent with the intended ATS design: anomaly scores affect sampling density, but the density-aware procedure still maintains broad temporal coverage.

### 5.3 Top-k selection was temporally narrow

Top-k selected almost all frames from approximately 3 to 17 seconds:

```text
[80, 112, 128, 144, 176, 192, 368, 384,
 400, 416, 432, 464]
```

This produced a plausible burglary description, but it provides weak coverage of the rest of a 101-second video. A top-k-only strategy can therefore miss context, event completion, or a second anomaly.

### 5.4 Random sampling showed a possible hallucination

The random strategy introduced a gun-related claim that was not present in the other generated descriptions. This is a useful warning for the thesis: a language model can create a confident, plausible explanation from incomplete or poorly chosen visual evidence.

This result motivates uncertainty estimation, evidence checking, and temporal resampling.

### 5.5 Fixed-rate sampling performed surprisingly well

Fixed-rate sampling generated a theft-related explanation and covered the video regularly. This shows that ATS should not be assumed to be superior merely because it is anomaly-aware. A thesis comparison must establish whether the extra anomaly-scoring stage improves:

- Event recall.
- Temporal localization.
- Explanation correctness.
- Robustness to short anomalies.
- Efficiency at a fixed quality level.

## 6. Important runtime caveat

The first version of the experiment runner called the ATS anomaly scorer twice for the ATS strategy: once to obtain scores and once again inside the density-aware sampler. Therefore, the recorded ATS runtime of 129.63 seconds is inflated and must not be used as the final efficiency result.

The experiment code has since been corrected so that already-computed scores are reused. The 12-frame comparison should be rerun with the corrected version before reporting runtime conclusions.

The top-k strategy performs one anomaly-scoring pass, so its 78.14-second runtime is not directly comparable with the original inflated ATS runtime.

## 7. What these results do and do not prove

### They show

- Holmes-VAU runs successfully on a Colab T4 using standard attention.
- ATS can select frames across a long video.
- Different temporal samplers produce different visual evidence and explanations.
- The multimodal model can describe a broad burglary-like event.
- Sampling affects explanation specificity and possible hallucinations.

### They do not show

- That ATS is more accurate than uniform sampling.
- That ATS is faster than the other samplers.
- That the generated text is factually correct.
- That the selected frames align with the ground-truth anomaly interval.
- That the result generalizes beyond one video.

There is no ground-truth annotation in this single-video experiment, so the result is qualitative and exploratory rather than a formal performance evaluation.

## 8. Recommended next steps

The frame-budget sweep should not be the immediate focus. The more important next step is to establish a reliable multi-video comparison.

### Step 1: Rerun the corrected 12-frame comparison

Use the latest experiment code and rerun all five strategies. This produces valid end-to-end runtime values after removing duplicate ATS scoring.

### Step 2: Evaluate several videos

Start with the five repository examples:

```text
robbery.mp4
american_fire.mp4
car_accident.mp4
earthquake.mp4
superwind.mp4
```

For each video, save:

- Selected indices.
- Selected timestamps.
- Anomaly scores.
- Generated response.
- Runtime.
- Peak memory.

Aggregate the outputs into one table. A single video is useful for debugging but insufficient for a thesis conclusion.

### Step 3: Add human or dataset labels

For a formal comparison, each video needs a reference answer or temporal anomaly interval. Use HIVAU-70k annotations or manually annotate a small validation subset.

At minimum, record:

- Whether an anomaly exists.
- Anomaly category.
- Start and end time.
- Short evidence description.

### Step 4: Measure sampling quality separately from language quality

Separate the evaluation into two stages:

1. **Sampler quality:** Does the selected set contain the ground-truth anomaly?
2. **Explanation quality:** Given the selected set, does HolmesVAU describe it correctly?

This prevents a strong or weak language model from hiding the actual effect of the sampler.

### Step 5: Implement a stronger sampler baseline

Compare ATS with:

- Uniform sampling.
- Fixed-rate sampling.
- Random sampling over several seeds.
- Top-k anomaly scores.
- Softmax-weighted score sampling.
- Diversity-aware top-k sampling.
- Coarse-to-fine temporal sampling.

The most useful new baseline is likely a diversity-aware top-k method, because pure top-k clustered in the first 18 seconds and lost global context.

### Step 6: Develop the thesis contribution

A promising contribution is an **uncertainty-aware coarse-to-fine sampler**:

1. Sample a small number of frames across the full video.
2. Estimate anomaly scores and explanation uncertainty.
3. Identify uncertain or high-score temporal regions.
4. Request additional frames only from those regions.
5. Stop when confidence and temporal consistency are sufficient.

This is more substantial than simply replacing ATS with another fixed sampler.

## 9. Suggested evaluation metrics

### Sampler metrics

- Anomaly-frame recall.
- Temporal IoU with the annotated anomaly interval.
- Coverage of the full anomaly event.
- Number of frames processed.
- Runtime.

### Explanation metrics

- Anomaly-category accuracy.
- Human-rated factual correctness.
- Evidence-groundedness.
- Hallucination rate.
- Temporal description accuracy.

### Efficiency metrics

- GPU memory.
- Vision-encoder calls.
- Total inference time.
- Frames per second processed.
- Accuracy at a fixed frame budget.

## 10. Thesis conclusion from the current evidence

The current experiment is a successful engineering baseline and a useful qualitative ablation. ATS appears to provide better temporal coverage than top-k selection, while fixed-rate sampling remains a strong and much cheaper baseline in this test.

The result does not yet justify claiming that ATS is superior. The next defensible claim requires multiple videos, ground-truth temporal labels, corrected runtime measurements, and separate sampler/explanation evaluation.

