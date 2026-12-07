# Fast-ATS: Anomaly-Focused Temporal Sampler for Efficient Video Anomaly Detection

**Fifth Year IDD thesis project, Department of Computer Science and Engineering, IIT (BHU) Varanasi**
Yashwanth P (22084025) · Supervisor: Dr. Amrita Chaturvedi

Repository: <https://github.com/topcoder1804/HolmesVAU-Thesis>

This repository builds on [Holmes-VAU](https://arxiv.org/abs/2412.06171) (CVPR 2025). Holmes-VAU explains anomalies in long videos with a multimodal LLM (InternVL2-2B). Its **Anomaly-focused Temporal Sampler (ATS)** chooses which 12 frames the LLM sees, but first it encodes and scores every 16th frame of the video. This thesis replaces that dense pass with a cheaper one and evaluates the samplers on their own:

- **Fast-ATS**: coarse-to-fine sampling. Score every 48th frame, refine around the 4 strongest peaks at stride 16, and re-score the refined frames *jointly* with their context. It uses 43–46% fewer encoder calls, with detection unchanged: UCF-Crime AUROC 86.76 vs 86.63 for dense ATS, and XD-Violence AP 86.85 vs 86.90.
- **Fast-ATS-D**: the same scanned frames, but picked greedily with a minimum gap of N/(2K) frames, so the selected frames spread over several anomaly peaks. It costs nothing extra. At K=12, the share of selected frames inside the anomaly rises from 24.5% to 30.7% on UCF-Crime and from 51.3% to 57.2% on XD-Violence.
- **Exact replay benchmark**: encoder features are cached once on a dense grid. Nine samplers are then replayed on 1,090 test videos with a deterministic (eval-mode) scorer, so every difference comes from frame selection alone.

## Project timeline

| Period | Work | Where |
|---|---|---|
| Aug–Sep 2026 | Reproduced Holmes-VAU; compared ATS with uniform, random, fixed-rate and top-k sampling; first Fast-ATS prototype and pilot on the example videos | `experiments/phase1_phase2.py`, `experiments/fast_ats_comparison.py`, `research/results/fast_ats/` |
| Oct 2026 | Survey and classification of 2026 video anomaly detection literature for CCTV | `research/vad_review_2026/` |
| Nov 2026 | Focused literature review: frame selection for video anomaly understanding and video LLMs | `research/paper/litreview/`, `research/decks/lit_review/`, `ppts+literature/` |
| Nov 2026 | Full UCF-Crime / XD-Violence benchmark: feature caching, exact replay, Fast-ATS-D, explanation runs on Colab and Kaggle | `experiments/benchmark/`, `research/results/` |
| Dec 2026 | Ablation (216 settings), length analysis, bootstrap tests, IEEE paper, thesis report and slides | `research/paper/`, `research/decks/beamer/` |

The commit history shows the same progression.

## Repository layout

```
holmesvau/ATS/Temporal_Sampler.py     original ATS sampler (Holmes-VAU)
holmesvau/ATS/anomaly_scorer.pth      UR-DMU anomaly scorer weights (shipped with Holmes-VAU)
experiments/phase1_phase2.py          baseline vs. simple samplers on one video
experiments/fast_ats_comparison.py    pilot: uniform vs ATS vs Fast-ATS on examples/
experiments/benchmark/
  fetch_videos.py                     download only the test videos that are needed (Hugging Face mirrors)
  prepare_data.py                     ground-truth frame labels for UCF-Crime / XD-Violence
  extract_features.py                 cache InternViT CLS features every 16th frame (GPU)
  samplers.py                         Uniform, Random, Top-k, ATS, Fast-ATS (joint / separate), Fast-ATS-D
  replay.py                           exact replay: detection AUROC/AP, event hit, precision, encoder calls, sweep
  generate_explanations.py            run HolmesVAU-2B on each sampler's 12 frames (GPU)
  eval_explanations.py                judgement / category accuracy, BLEU-4, METEOR, ROUGE-L, CIDEr, bootstrap CIs
  HolmesVAU_Benchmark.ipynb           Colab notebook (whole pipeline)
  HolmesVAU_Kaggle.ipynb              Kaggle notebook (2×T4, resumable)
research/results/benchmark/           per-video results, summaries, sweep and explanation scores
research/explorer/                    static HTML explorer of per-video selections
research/paper/ieee/, ieee_ol/        IEEE conference paper (local build / Overleaf version)
research/paper/report/                thesis report (LaTeX)
research/paper/final/                 compiled PDFs: paper, report, slides, presentation scripts
research/decks/beamer/                Beamer slides (deck 2: Fast-ATS, deck 3: related work)
```

## Getting the model (VLM)

The explainer is **HolmesVAU-2B**: InternVL2-2B with a LoRA adapter, published by the Holmes-VAU authors on Hugging Face.

```bash
pip install -r requirements.txt
huggingface-cli download ppxin321/HolmesVAU-2B --local-dir ckpts/HolmesVAU-2B
```

- Model page: <https://huggingface.co/ppxin321/HolmesVAU-2B>. The base model is [OpenGVLab/InternVL2-2B](https://huggingface.co/OpenGVLab/InternVL2-2B).
- The anomaly scorer (`holmesvau/ATS/anomaly_scorer.pth`) is already in this repository.
- Inference needs under 9 GB of GPU memory. A free Colab or Kaggle T4 is enough; use `--dtype fp16` on a T4.
- On Kaggle, add a Hugging Face token as a secret named `HF_TOKEN` (Add-ons → Secrets). Without it, downloads from shared IPs are rate-limited (HTTP 429).

## Getting the data

| Dataset | Official source | Used here |
|---|---|---|
| UCF-Crime | <https://www.crcv.ucf.edu/projects/real-world/> | 290 test videos (140 anomalous) |
| XD-Violence | <https://roc-ng.github.io/XD-Violence/> | 800 test videos (500 violent) |
| HIVAU-70k annotations | `HIVAU-70k/` in this repo ([upstream](https://github.com/pipixin321/HolmesVAU)) | ground-truth intervals and reference explanations |

You do not need to download the full datasets. `prepare_data.py` downloads only the test videos and the official test annotations from public Hugging Face mirrors of the official releases ([`jinmang2/ucf_crime`](https://huggingface.co/datasets/jinmang2/ucf_crime), [`jherng/xd-violence`](https://huggingface.co/datasets/jherng/xd-violence)). Training videos are never extracted.

```bash
python experiments/benchmark/prepare_data.py --root data --dataset ucf   # -> data/ucf/videos, data/ucf/test_annotations.txt
python experiments/benchmark/prepare_data.py --root data --dataset xd    # -> data/xd/videos,  data/xd/test_annotations.txt
```

For the explanation runs, `fetch_videos.py` fetches just the 60 UCF-Crime and 90 XD-Violence videos that are needed.

Please follow each dataset's licence and terms of use. The videos are not redistributed here.

## Reproducing the results

```bash
# 1. test videos and annotations (see "Getting the data")
python experiments/benchmark/prepare_data.py --root data --dataset ucf
# 2. cache InternViT features every 16th frame (GPU; the only expensive step)
PYTHONPATH=. python experiments/benchmark/extract_features.py --video-dir data/ucf/videos --out data/features/ucf --stride 16 --dtype fp16
# 3. replay all samplers exactly from the cache (CPU, minutes): detection, evidence, cost, sweep
PYTHONPATH=. python experiments/benchmark/replay.py --dataset ucf --features data/features/ucf \
       --gt data/ucf/test_annotations.txt --out research/results/benchmark/ucf
# 4. explanations from each sampler's 12 frames (GPU), then scoring
PYTHONPATH=. python experiments/benchmark/generate_explanations.py --selections research/results/benchmark/ucf/selections.json \
       --video-dirs data/ucf/videos --methods "ATS (Holmes-VAU)" "Fast-ATS-D" --out runs/explanations.jsonl
python experiments/benchmark/eval_explanations.py --responses runs/explanations.jsonl --out runs/explanation_scores
```

Use `--dataset xd` and the `data/xd/...` paths for XD-Violence. `HolmesVAU_Benchmark.ipynb` (Colab) and `HolmesVAU_Kaggle.ipynb` (Kaggle, two T4 GPUs, resumable) run the same pipeline end to end.

The cached feature files (about 430 MB) are not committed because of their size. They can be regenerated with step 2.

---

# Original Holmes-VAU README

<div align="center">
<h2 align="center"> <a href="https://arxiv.org/abs/2412.06171">
Holmes-VAU: Towards Long-term Video Anomaly Understanding at Any Granularity
</a></h2>

<h5 align="center"> If you like our project, please give us a star ⭐ on GitHub for latest update.  </h2>

</div>

## 📰 News
* **[2025.03.22]** 🔥🔥🔥 Our inference/training code is available, and we release our model at [[HolmesVAU-2B]](https://huggingface.co/ppxin321/HolmesVAU-2B), have a try !
* **[2025.02.27]** 🔥🔥🔥 Holmes-VAU is accpeted by CVPR2025 !
* **[2025.01.05]** 👀 Our dataset **HIVAU-70k** is available now, welcome to **star** ⭐ this repository for the latest updates.

##  :sparkles:Highlights
> **Abstract:** How can we enable models to comprehend video anomalies occurring over varying temporal scales and contexts? Traditional Video Anomaly Understanding (VAU) methods focus on frame-level anomaly prediction, often missing the interpretability of complex and diverse real-world anomalies. Recent multimodal approaches leverage visual and textual data but lack hierarchical annotations that capture both short-term and long-term anomalies.
<section class="hero teaser">
  <div class="container is-max-desktop">
    <div class="hero-body">
      <img src="assets/teaser.png" alt="MY ALT TEXT"/>
    </div>
  </div>
</section>

> To address this challenge, we introduce HIVAU-70k, a large-scale benchmark for hierarchical video anomaly understanding across any granularity. We develop a semi-automated annotation engine that efficiently scales high-quality annotations by combining manual video segmentation with recursive free-text annotation using large language models (LLMs). This results in over 70,000 multi-granular annotations organized at clip-level, event-level, and video-level segments.
<section class="hero teaser">
  <div class="container is-max-desktop">
    <div class="hero-body">
      <img src="assets/data_stastic.png" alt="MY ALT TEXT"/>
    </div>
  </div>
</section>

> For efficient anomaly detection in long videos, we propose the Anomaly-focused Temporal Sampler (ATS). ATS integrates an anomaly scorer with a density-aware sampler to adaptively select frames based on anomaly scores, ensuring that the multimodal LLM concentrates on anomaly-rich regions, which significantly enhances both efficiency and accuracy. Extensive experiments demonstrate that our hierarchical instruction data markedly improves anomaly comprehension. The integrated ATS and visual-language model outperform traditional methods in processing long videos.
<div align="center">
<section class="hero teaser">
  <div class="container is-max-desktop">
    <div class="hero-body">
      <img src="assets/framework.png" alt="MY ALT TEXT" style="width: 60%;"/>
    </div>
  </div>
</section>
</div>


## :date: TODO
- [x] Release the paper.
- [x] Release the HIVAU-70k annotations.
- [x] Release the HolmesVAU model.
- [x] Release the inference code.
- [x] Release the training code.

## :speaking_head: Inference
1. Prepare the Enviroment
```bash
conda create -n holmesvau python=3.9
conda activate holmesvau
pip install -r requirements.txt
pip install flash-attn==2.3.6 --no-build-isolation # optional, for training chat models
```

2. Download [HolmesVAU-2B](https://huggingface.co/ppxin321/HolmesVAU-2B)

3. Inference
```bash
# less than 9GB memory on 1 GPU is reuqired
python inference.py
```
We also provide an inference example with visualization in `inference.ipynb`.


## :wrench: Benchmarks
1. Download videos

Download the source videos for UCF-Crime and XD-Violence from the homepage below:
- [UCF-Crime](https://www.crcv.ucf.edu/projects/real-world/)
- [XD-Violence](https://roc-ng.github.io/XD-Violence/)

2. Check the folder

Put all their training videos and test videos in the `[ucf-crime/xd-violence]/videos/[train/test]` folder respectively. Please ensure the data structure is as below.
~~~~
├── HIVAU-70k
    ├── instruction
        ├── merge_instruction_test_final.jsonl
        └── merge_instruction_train_final.jsonl
    ├── raw_annotations
        ├── ucf_database_train.json
        ├── ucf_database_test.json
        ├── xd_database_train.json
        └── xd_database_test.json
    └── videos
        ├── ucf-crime
            ├── clips
            ├── events
            └── videos
                ├── train
                    ├── Abuse001_x264.mp4
                    ├── ...
                └── test
                    ├── Abuse028_x264.mp4
                    ├── ...
        └── xd-violence
            ├── clips
            ├── events
            └── videos
                ├── train
                    ├── A.Beautiful.Mind.2001__#00-01-45_00-02-50_label_A.mp4
                    ├── ...
                └── test
                    ├── A.Beautiful.Mind.2001__#00-25-20_00-29-20_label_A.mp4
                    ├── ...


~~~~

3. Split videos

This process consumes several hours:
```bash
cd HIVAU-70k
python split_video.py
python check_video.py
```

## :dart: Training
1. Download the pre-trained model `InternVL2`

```bash
huggingface-cli download --resume-download --local-dir-use-symlinks False OpenGVLab/InternVL2-2B --local-dir InternVL2-2B
```

2. Fine-tuning

Fine-tune the pre-trained models using the script for training the LoRA adapter, the parameters `GPUS` and `PER_DEVICE_BATCH_SIZE` depends on your available GPU resources. 
```bash
# Using 2 4090-ti GPUs, fine-tune the LoRA, cost about 23G per GPU
cd internvl_chat
CUDA_VISIBLE_DEVICES=0,1 GPUS=2 PER_DEVICE_BATCH_SIZE=2 sh shell/internvl2_2b_finetune_lora.sh
```
```bash
# Using 2 A100 GPUs, fine-tune the LoRA, cost about 30G per GPU
cd internvl_chat
CUDA_VISIBLE_DEVICES=0,1 GPUS=2 PER_DEVICE_BATCH_SIZE=4 sh shell/internvl2_2b_finetune_lora.sh
```

Use the provided script to merge the LoRA weights into the base model. The script takes two arguments: the input path of the fine-tuned model and the output path for the merged model.

```bash
python tools/merge_lora.py <input_path> <output_path>
```
After merging the LoRA weights, you can wrap the fine-tuned model into an AutoModel for easier inference or deployment.
```bash
cp pretrained/InternVL2-2B/*.py <output_path>
```

**Acknowledgement**: We used InternVL as our base model, more details about the training can be found [here](https://internvl.readthedocs.io/en/latest).

## Citation

If you find this repo useful for your research, please consider citing our papers:

```bibtex
@article{zhang2024holmesvau,
  title={Holmes-vau: Towards long-term video anomaly understanding at any granularity},
  author={Zhang, Huaxin and Xu, Xiaohao and Wang, Xiang and Zuo, Jialong and Huang, Xiaonan and Gao, Changxin and Zhang, Shanjun and Yu, Li and Sang, Nong},
  journal={arXiv preprint arXiv:2412.06171},
  year={2024}
}

@article{zhang2024holmesvad,
  title={Holmes-VAD: Towards Unbiased and Explainable Video Anomaly Detection via Multi-modal LLM},
  author={Zhang, Huaxin and Xu, Xiaohao and Wang, Xiang and Zuo, Jialong and Han, Chuchu and Huang, Xiaonan and Gao, Changxin and Wang, Yuehuan and Sang, Nong},
  journal={arXiv preprint arXiv:2406.12235},
  year={2024}
}
```
---

