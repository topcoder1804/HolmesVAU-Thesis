# Holmes-VAU: Theoretical Working and Technical Explanation

## 1. Overview

**Holmes-VAU** means *Towards Long-term Video Anomaly Understanding at Any Granularity*. It is designed to move beyond the traditional question:

```text
Is this video normal or abnormal?
```

and answer a more useful question:

```text
What anomalous event occurs, where does it occur, and how can it be explained?
```

The system combines a temporal anomaly sampler with a vision-language model. The sampler decides which visual evidence is worth sending to the language model, and the language model converts that evidence into a natural-language explanation.

Official paper:

https://arxiv.org/abs/2412.06171

Official implementation:

https://github.com/pipixin321/HolmesVAU

Pretrained checkpoint:

https://huggingface.co/ppxin321/HolmesVAU-2B

## 2. Why long-video anomaly understanding is difficult

Long surveillance videos contain a large amount of normal footage and relatively little abnormal footage. A model that processes every frame faces several problems:

1. Computational cost grows with video duration.
2. Consecutive frames are highly redundant.
3. A short anomaly can disappear when the video is sparsely sampled.
4. A model may need surrounding context to interpret the anomaly.
5. A language model can generate a plausible explanation that is not supported by the frames.

The central design problem is therefore:

> Select a small number of frames that preserve anomaly evidence and enough temporal context for explanation.

Holmes-VAU addresses this with ATS, the Anomaly-focused Temporal Sampler.

## 3. High-level pipeline

The complete inference pipeline is:

```text
Video
  ↓
Video decoding
  ↓
Dense candidate-frame sampling
  ↓
Visual feature extraction
  ↓
Anomaly scoring
  ↓
Density-aware temporal selection
  ↓
Selected image frames + text prompt
  ↓
HolmesVAU-2B vision-language model
  ↓
Natural-language anomaly explanation
```

The implementation uses Decord for video decoding and Transformers for loading the custom InternVL-based model.

## 4. HIVAU-70k data concept

The paper introduces **HIVAU-70k**, a hierarchical video anomaly understanding benchmark with more than 70,000 annotations.

Its annotations operate at multiple temporal granularities:

- **Clip level:** a short local visual moment.
- **Event level:** a connected anomaly sequence.
- **Video level:** the interpretation of the complete video.

This hierarchy matters because a clip can show a person opening a door, while the complete event may be a burglary. The surrounding temporal context changes the interpretation.

The annotation process combines manual video segmentation with recursive free-text annotation using language models. This creates instruction-style data suitable for vision-language model training.

## 5. HolmesVAU-2B model

The released HolmesVAU-2B checkpoint is based on the InternVL2 family. It contains:

1. A vision encoder that converts image frames into visual embeddings.
2. A multimodal projection or connector.
3. A language model that reasons over visual tokens and text.

The model is loaded with custom remote code from the Hugging Face checkpoint. The code uses:

```python
AutoModel.from_pretrained(
    model_path,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
)
```

Each selected video frame is treated as an image. The implementation constructs a textual visual prompt:

```text
Frame1: <image>
Frame2: <image>
Frame3: <image>
...
Could you specify the anomaly events present in the video?
```

The image tokens are connected to the actual frame tensors through the multimodal model API.

## 6. Frame preprocessing

For every selected frame:

1. Decord retrieves the frame.
2. The frame is converted to RGB.
3. It is resized to a 448-pixel image representation.
4. It is normalized using ImageNet mean and standard deviation.
5. The resulting tensor is passed to the vision encoder.

The repository supports dynamic image preprocessing. In the current inference configuration, `max_num=1` is used, so each frame generally produces one image patch representation.

## 7. ATS in detail

ATS has two conceptual components:

1. An anomaly scorer.
2. A density-aware temporal selector.

### 7.1 Dense candidate sampling

For a long video, the implementation first selects a dense candidate sequence:

```python
dense_frame_indices = list(range(len(video)))[::16]
```

For a 2,730-frame video, this produces approximately 171 candidate frames.

This is cheaper than processing every frame and still provides a temporal scan of the video.

### 7.2 Visual feature extraction

Candidate frames are passed through the vision encoder. The implementation extracts the first token from the vision encoder output:

```python
cls_token = vit_embeds[:, 0, :]
```

The resulting feature sequence represents the candidate frames in a compact visual space.

### 7.3 Anomaly scorer

The repository's ATS scorer is implemented as `URDMU` in:

```text
holmesvau/ATS/anomaly_scorer.py
```

The scorer receives the candidate visual features and produces an anomaly score for each candidate:

```text
s_1, s_2, ..., s_T
```

Higher scores indicate that the corresponding candidate is more anomalous according to the learned scorer.

The scorer is pretrained and loaded from:

```text
holmesvau/ATS/anomaly_scorer.pth
```

### 7.4 Density-aware selection

ATS does not simply select the highest-scoring frames. Pure top-k selection can cluster every selected frame around one local peak and lose global context.

Instead, ATS adds a small smoothing constant:

```text
w_i = s_i + tau
```

where the implementation uses `tau = 0.1`.

It then computes the cumulative score:

```text
C_0 = 0
C_i = sum(w_j) for j = 1 ... i
```

The total cumulative score is divided into approximately equal sampling positions. Mapping those positions back to the candidate timeline causes high-score regions to receive more selected frames.

This gives a useful compromise:

- High anomaly-density regions receive more attention.
- Low-score regions are not completely discarded.
- The final frame count remains fixed.

## 8. ATS versus top-k mathematically

Suppose there are 10 candidate frames and the anomaly scores are:

```text
[0.1, 0.1, 0.2, 0.9, 1.0, 0.8, 0.1, 0.1, 0.1, 0.2]
```

Top-k selection may choose only frames 4, 5, and 6. That gives strong local evidence but almost no context.

Density-aware selection uses the cumulative score curve. It selects more points in the high-score region while still allocating some samples before and after it.

Therefore, ATS is not only an anomaly detector. It is also a temporal coverage policy.

## 9. Final multimodal reasoning

After ATS selects the final frames, the frames are converted to visual tensors and passed to HolmesVAU-2B along with the prompt.

The language model can use:

- Appearance of people and objects.
- Actions visible in individual frames.
- Ordering of actions across frames.
- Temporal context around the suspected anomaly.
- The natural-language question.

The output is generated text, not a formally calibrated probability. Therefore, the explanation can be useful while still containing unsupported details.

## 10. Meaning of the successful run

The successful robbery-video run followed this sequence:

1. The model loaded on `cuda:0`.
2. The video decoder read 2,730 frames.
3. ATS created dense candidates.
4. The anomaly scorer ranked candidate visual features.
5. ATS selected 12 frames across the video.
6. The selected frames were passed to HolmesVAU-2B.
7. The model generated a burglary or theft explanation.

The output was evidence that the entire inference chain worked, not proof of benchmark-level accuracy.

## 11. Engineering adaptations required for Colab

### 11.1 Python compatibility

The original project targets older dependency versions, including PyTorch 2.1.2. Current Colab runtimes use a newer Python version, so a Python 3.10 environment was created with `uv`.

### 11.2 T4 GPU and FlashAttention

The Colab T4 is older than the Ampere generation required by the installed FlashAttention implementation. Standard attention was therefore enabled:

```python
use_flash_attn=False
```

This is slower but compatible with the T4.

### 11.3 Checkpoint device remapping

The ATS checkpoint had tensors serialized on `cuda:2`, while Colab exposed only `cuda:0`. The load operation was changed to:

```python
torch.load(ckpt_path, map_location=device)
```

### 11.4 Matplotlib backend

Colab's interactive Matplotlib backend conflicted with the isolated environment. Inference is run with:

```text
MPLBACKEND=Agg
```

### 11.5 Missing dependency

The repository imports Matplotlib but does not list it in `requirements.txt`, so `matplotlib` and `pillow` were installed separately.

## 12. Strengths of Holmes-VAU

- It addresses long-video redundancy.
- It connects anomaly detection with natural-language explanation.
- ATS attempts to preserve both anomaly focus and temporal context.
- HIVAU-70k provides hierarchical supervision.
- The method is reproducible with released code and checkpoint.
- It is more interpretable than a single anomaly score.

## 13. Limitations

### 13.1 Anomaly scorer dependence

ATS depends on the quality and domain compatibility of its pretrained scorer. If the scorer is biased toward particular datasets or anomaly types, it may miss unfamiliar events.

### 13.2 Sampling errors propagate

If the relevant evidence is not selected, the language model cannot reliably recover it. A strong language model does not compensate for missing frames.

### 13.3 Hallucinated explanations

The generated response is not automatically grounded. The random-sampling result demonstrated how incomplete evidence can lead to an unsupported gun-related claim.

### 13.4 Fixed frame budget

The current inference uses a fixed number of selected frames. Easy videos may receive too many frames, while ambiguous videos may need more evidence.

### 13.5 Limited temporal precision

The baseline produces a video-level explanation but does not automatically return accurate start and end times for each anomaly.

### 13.6 Computational cost

ATS requires a vision-encoder pass over dense candidate frames before the final multimodal generation. It can therefore be slower than simple uniform sampling.

## 14. Thesis extension: uncertainty-aware sampling

A natural extension is to add feedback between the sampler and the multimodal model.

### Proposed pipeline

```text
Coarse uniform scan
  ↓
Initial anomaly score
  ↓
Initial HolmesVAU explanation
  ↓
Uncertainty and temporal-consistency estimation
  ↓
Additional sampling in uncertain regions
  ↓
Final explanation and time interval
```

### Possible uncertainty signals

- Variance across multiple prompts.
- Disagreement between neighboring temporal windows.
- Difference between ATS scores and model evidence.
- Low confidence in anomaly category.
- Inconsistent descriptions after small frame perturbations.
- Weak temporal continuity between selected evidence frames.

### Adaptive rule

If the initial result is confident and temporally consistent, stop early. If the result is uncertain or contradictory, request additional frames from the relevant interval.

This makes the system computationally adaptive instead of always processing the same number of frames.

## 15. Better sampler research directions

Candidate alternatives and extensions include:

1. **Diversity-aware top-k:** select high-score frames while preventing near-duplicate frames.
2. **Softmax-weighted sampling:** convert scores into a probability distribution and sample proportionally.
3. **Coarse-to-fine sampling:** scan the full video coarsely, then refine only high-score intervals.
4. **Motion-aware sampling:** prioritize changes in motion or scene activity.
5. **Object-track-aware sampling:** maintain evidence about the same person or object over time.
6. **Learned temporal selector:** train a lightweight selector using event-level labels.
7. **Uncertainty-aware active sampling:** let model uncertainty request more evidence.
8. **Dual-task sampling:** optimize both anomaly detection and explanation/localization quality.

The best comparison should include a simple fixed-rate baseline. A new sampler is useful only if it improves quality or efficiency over this inexpensive alternative.

## 16. Recommended scientific protocol

To make a thesis claim:

1. Fix the HolmesVAU model and prompt.
2. Compare samplers on the same videos.
3. Use the same frame budget.
4. Repeat random sampling with multiple seeds.
5. Evaluate selected-frame anomaly recall.
6. Evaluate temporal localization.
7. Evaluate explanation correctness separately.
8. Report runtime and memory.
9. Test multiple anomaly categories and video lengths.
10. Include failure cases and hallucination analysis.

## 17. Overall understanding

Holmes-VAU is best understood as a two-stage system:

```text
ATS decides what visual evidence to show.
HolmesVAU-2B decides how to explain that evidence.
```

The separation is important for research. A thesis can improve the sampler without changing the language model, making the contribution measurable. Later, the same sampler can be tested with newer vision-language models.

The current implementation is a sound baseline for this research program. The next scientifically meaningful task is not more isolated frame-budget testing; it is a multi-video, ground-truth-based comparison of ATS and alternative temporal selection strategies.

