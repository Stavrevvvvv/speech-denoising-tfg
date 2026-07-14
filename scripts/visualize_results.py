"""
Visualize finetune_comparison.csv results.
Run from TFG/ root:
    python scripts/visualize_results.py
    python scripts/visualize_results.py --force   # overwrite existing plots
"""

import argparse
import math
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true", help="Overwrite existing plot files")
cli = ap.parse_args()

CSV = Path("results/finetune_comparison.csv")
OUT_DIR = Path("results/figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def _save(fig, path: Path):
    if path.exists() and not cli.force:
        print(f"SKIP (already exists): {path}  — use --force to overwrite")
        plt.close(fig)
        return
    fig.savefig(path, dpi=150)
    print(f"Saved {path.name}")
    plt.close(fig)

df = pd.read_csv(CSV)
levels = sorted(df["snr_level_db"].dropna().unique())

# ── per-SNR means ─────────────────────────────────────────────────────────────
pre_means  = [df[df["snr_level_db"] == l]["snri_pretrained_db"].mean() for l in levels]
fine_means = [df[df["snr_level_db"] == l]["snri_finetuned_db"].mean()  for l in levels]
deltas     = [f - p for f, p in zip(fine_means, pre_means)]

# ── Figure 1: grouped bar chart ───────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(len(levels))
w = 0.35
bars_pre  = ax.bar(x - w/2, pre_means,  w, label="Pretrained (dns48)", color="#4C72B0")
bars_fine = ax.bar(x + w/2, fine_means, w, label="Fine-tuned",          color="#DD8452")

for bar, delta in zip(bars_fine, deltas):
    sign = "+" if delta >= 0 else ""
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.15,
            f"{sign}{delta:.2f}", ha="center", va="bottom", fontsize=8, color="#333333")

ax.set_xlabel("Input SNR level (dB)")
ax.set_ylabel("Mean SNR Improvement (dB)")
ax.set_title("Speech Denoising: SNR Improvement by Input SNR Level")
ax.set_xticks(x)
ax.set_xticklabels([f"{int(l)} dB" for l in levels])
ax.axhline(0, color="black", linewidth=0.7, linestyle="--")
ax.legend()
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
_save(fig, OUT_DIR / "bar_snri_by_level.png")

# ── Figure 2: scatter — per-file pretrained vs fine-tuned ─────────────────────
fig2, ax2 = plt.subplots(figsize=(6, 6))
colors = {-5.0: "#E64B35", 0.0: "#4DBBD5", 5.0: "#00A087", 10.0: "#3C5488"}
for level in levels:
    sub = df[df["snr_level_db"] == level]
    ax2.scatter(sub["snri_pretrained_db"], sub["snri_finetuned_db"],
                label=f"{int(level)} dB", color=colors.get(level, "gray"),
                alpha=0.75, edgecolors="white", linewidths=0.4, s=55)

lim_min = math.floor(df[["snri_pretrained_db", "snri_finetuned_db"]].min().min()) - 1
lim_max = math.ceil( df[["snri_pretrained_db", "snri_finetuned_db"]].max().max()) + 1
ax2.plot([lim_min, lim_max], [lim_min, lim_max], "k--", linewidth=0.8, label="y = x")
ax2.set_xlim(lim_min, lim_max)
ax2.set_ylim(lim_min, lim_max)
ax2.set_xlabel("SNRi pretrained (dB)")
ax2.set_ylabel("SNRi fine-tuned (dB)")
ax2.set_title("Per-file SNR Improvement: Pretrained vs Fine-tuned")
ax2.legend(title="Input SNR level")
ax2.grid(alpha=0.3)
fig2.tight_layout()
_save(fig2, OUT_DIR / "scatter_pretrained_vs_finetuned.png")

# ── Figure 3: box plot of delta (fine - pre) per SNR level ───────────────────
fig3, ax3 = plt.subplots(figsize=(7, 4))
box_data = [
    (df[df["snr_level_db"] == l]["snri_finetuned_db"] -
     df[df["snr_level_db"] == l]["snri_pretrained_db"]).values
    for l in levels
]
bp = ax3.boxplot(box_data, patch_artist=True, medianprops={"color": "black", "linewidth": 1.5})
for patch in bp["boxes"]:
    patch.set_facecolor("#DD8452")
    patch.set_alpha(0.7)
ax3.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax3.set_xticklabels([f"{int(l)} dB" for l in levels])
ax3.set_xlabel("Input SNR level (dB)")
ax3.set_ylabel("ΔSNRi = Fine-tuned − Pretrained (dB)")
ax3.set_title("Fine-tuning Gain Distribution per SNR Level")
ax3.grid(axis="y", alpha=0.3)
fig3.tight_layout()
_save(fig3, OUT_DIR / "boxplot_delta_by_level.png")

# ── Console summary ───────────────────────────────────────────────────────────
print()
print(f"{'SNR':>6}  {'N':>3}  {'Pretrained':>10}  {'Fine-tuned':>10}  {'Delta':>8}")
print("─" * 48)
for level, pre, fine, delta in zip(levels, pre_means, fine_means, deltas):
    sign = "+" if delta >= 0 else ""
    print(f"{int(level):>6}  {len(df[df['snr_level_db']==level]):>3}  {pre:>10.3f}  {fine:>10.3f}  {sign}{delta:>7.3f}")
print("─" * 48)
overall_pre  = df["snri_pretrained_db"].mean()
overall_fine = df["snri_finetuned_db"].mean()
delta_overall = overall_fine - overall_pre
sign = "+" if delta_overall >= 0 else ""
print(f"{'All':>6}  {len(df):>3}  {overall_pre:>10.3f}  {overall_fine:>10.3f}  {sign}{delta_overall:>7.3f}")
