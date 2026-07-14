# Speech Denoising — TFG

**Bachelor's Thesis (TFG) · Universitat Pompeu Fabra**

Fine-tuning Facebook's [Demucs/Denoiser](https://github.com/facebookresearch/denoiser) (DNS48) on a custom synthetic noisy-speech dataset to improve robustness across a range of SNR levels. Training was run on a Modal A10G GPU; evaluation uses both SNR-based metrics and [DNSMOS](https://github.com/microsoft/DNS-Challenge/tree/master/DNSMOS).

<p align="center">
  <img src="denoiser/img/demucs.png" width="60%" alt="Demucs encoder-decoder architecture"/>
</p>

---

## Results

Fine-tuning on the custom dataset improves DNSMOS scores and SNR across most noise conditions, with the largest gains at low and medium SNR levels.

<p align="center">
  <img src="results/figures/dns_dnsmos_comparison.png" width="48%" alt="DNSMOS comparison"/>
  <img src="results/figures/scatter_pretrained_vs_finetuned.png" width="48%" alt="SNR scatter pretrained vs finetuned"/>
</p>
<p align="center">
  <img src="results/figures/bar_snri_by_level.png" width="48%" alt="SNRi by SNR level"/>
  <img src="results/figures/boxplot_delta_by_level.png" width="48%" alt="Delta SNR boxplot by level"/>
</p>

Full metrics are in [`results/snr_metrics.csv`](results/snr_metrics.csv) and [`results/dnsmos_scores.csv`](results/dnsmos_scores.csv).  
Audio samples (pretrained vs fine-tuned) are in [`results/dns_enhanced/`](results/dns_enhanced/).

---

## Repository layout

```
.
├── checkpoints/
│   └── best.th                  # Fine-tuned model weights
├── denoiser/                    # Facebook Denoiser source (DNS48 base)
│   ├── conf/                    # Hydra configs (including finetune.yaml)
│   ├── denoiser/                # Core model & training code
│   └── train.py
├── scripts/
│   ├── mix_snr_dataset.py       # Build synthetic noisy-speech mixtures
│   ├── prepare_finetune_manifests.py
│   ├── modal_train.py           # Launch fine-tuning on Modal GPU
│   ├── compute_snr_metrics.py   # SNR / SNRi evaluation
│   ├── compute_dnsmos.py        # DNSMOS evaluation
│   ├── enhance_finetuned_synthetic.py
│   ├── dns_eval.py
│   ├── compare_results.py
│   └── visualize_*.py           # Plot generation
├── results/                     # CSVs, plots, enhanced audio samples
├── denoise_test/                # Quick smoke-test audio files
├── TFG_Evgeni_Final.pdf         # Full written report
└── TFG_Presentation.pdf         # Defence presentation slides
```

---

## Setup

```bash
git clone https://github.com/Stavrevvvvv/speech-denoising-tfg
cd speech-denoising-tfg/denoiser
pip install -r requirements.txt        # CPU
# pip install -r requirements_cuda.txt  # GPU
```

---

## Enhance audio with the fine-tuned model

```bash
python -m denoiser.enhance \
  --model_path ../checkpoints/best.th \
  --noisy_dir  path/to/noisy/wavs \
  --out_dir    path/to/output
```

Or use the pretrained DNS48 baseline (no checkpoint needed):

```bash
python -m denoiser.enhance --dns48 \
  --noisy_dir path/to/noisy/wavs \
  --out_dir   path/to/output
```

---

## Reproduce the fine-tuning

### 1 · Build the dataset

```bash
python scripts/mix_snr_dataset.py       # creates data/mixtures_v2/
python scripts/prepare_finetune_manifests.py
```

### 2 · Train on Modal (A10G, ~45 min for 50 epochs)

```bash
modal run scripts/modal_train.py
```

Resume an interrupted run:

```bash
modal run scripts/modal_train.py -- --resume
```

### 3 · Evaluate

```bash
# SNR metrics
python scripts/compute_snr_metrics.py

# DNSMOS (requires DNS-Challenge repo alongside this one)
python scripts/compute_dnsmos.py

# Side-by-side comparison plots
python scripts/compare_results.py --finetune_ckpt checkpoints/best.th
```

---

## Base model

This project builds on top of:

> Defossez, A., Synnaeve, G., & Adi, Y. (2020).  
> **Real Time Speech Enhancement in the Waveform Domain.**  
> *Interspeech 2020.* [[arXiv]](https://arxiv.org/abs/2006.12847)

The `denoiser/` directory is a fork of [facebookresearch/denoiser](https://github.com/facebookresearch/denoiser), released under **CC-BY-NC 4.0**.
