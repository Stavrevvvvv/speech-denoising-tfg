from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


def main(
    per_file_csv="results/snr_metrics_by_file.csv",
    summary_csv="results/snr_summary_by_snr.csv",
    out_dir="results/plots",
):
    df = pd.read_csv(per_file_csv)
    summary = pd.read_csv(summary_csv)
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    snr_levels = sorted(df["snr_db_target"].unique())
    colors = {snr: c for snr, c in zip(snr_levels, ["#e74c3c", "#f39c12", "#2ecc71", "#3498db"])}

    # --- 1. SNR in vs SNR out scatter, coloured by target SNR ---
    fig, ax = plt.subplots(figsize=(7, 6))
    for snr in snr_levels:
        sub = df[df["snr_db_target"] == snr]
        ax.scatter(sub["snr_in_db"], sub["snr_out_db"],
                   color=colors[snr], label=f"{snr:+.0f} dB", alpha=0.75, s=40, zorder=3)
    lims = [df["snr_in_db"].min() - 1, df["snr_out_db"].max() + 1]
    ax.plot(lims, lims, "k--", linewidth=0.8, label="no change")
    ax.set_xlabel("SNR in (dB)")
    ax.set_ylabel("SNR out (dB)")
    ax.set_title("SNR before vs after enhancement")
    ax.legend(title="Target SNR")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/snr_scatter.png", dpi=150)
    plt.close(fig)

    # --- 2. Delta SNR distribution per target SNR (boxplot) ---
    fig, ax = plt.subplots(figsize=(7, 5))
    data_per_snr = [df[df["snr_db_target"] == snr]["delta_snr_db"].values for snr in snr_levels]
    bp = ax.boxplot(data_per_snr, patch_artist=True, medianprops=dict(color="black", linewidth=1.5))
    for patch, snr in zip(bp["boxes"], snr_levels):
        patch.set_facecolor(colors[snr])
        patch.set_alpha(0.7)
    ax.set_xticklabels([f"{s:+.0f} dB" for s in snr_levels])
    ax.set_xlabel("Target SNR")
    ax.set_ylabel("ΔSNR (dB)")
    ax.set_title("SNR improvement distribution by target SNR")
    ax.axhline(0, color="red", linewidth=0.8, linestyle="--")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/delta_snr_boxplot.png", dpi=150)
    plt.close(fig)

    # --- 3. Mean SNR in / out / delta grouped bar chart ---
    x = np.arange(len(snr_levels))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width, summary["snr_in_mean"], width, yerr=summary["snr_in_std"],
           label="SNR in", color="#95a5a6", capsize=4)
    ax.bar(x,          summary["snr_out_mean"], width, yerr=summary["snr_out_std"],
           label="SNR out", color="#3498db", capsize=4)
    ax.bar(x + width,  summary["delta_mean"],   width, yerr=summary["delta_std"],
           label="ΔSNR", color="#2ecc71", capsize=4)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s:+.0f} dB" for s in summary["snr_db_target"]])
    ax.set_xlabel("Target SNR")
    ax.set_ylabel("dB")
    ax.set_title("Mean SNR metrics by target SNR (±1 std)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/mean_snr_grouped_bar.png", dpi=150)
    plt.close(fig)

    # --- 4. Per-sample delta SNR sorted within each SNR level ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=False)
    axes = axes.flatten()
    for ax, snr in zip(axes, snr_levels):
        sub = df[df["snr_db_target"] == snr]["delta_snr_db"].sort_values().values
        ax.bar(range(len(sub)), sub, color=colors[snr], alpha=0.8)
        ax.axhline(np.mean(sub), color="black", linewidth=1.2, linestyle="--",
                   label=f"mean={np.mean(sub):.1f} dB")
        ax.set_title(f"Target SNR {snr:+.0f} dB")
        ax.set_xlabel("Sample (sorted)")
        ax.set_ylabel("ΔSNR (dB)")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
    fig.suptitle("Per-sample SNR improvement", fontsize=13)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/per_sample_delta.png", dpi=150)
    plt.close(fig)

    print(f"Saved 4 plots to {out_dir}/")
    for name in ["snr_scatter.png", "delta_snr_boxplot.png", "mean_snr_grouped_bar.png", "per_sample_delta.png"]:
        print(f"  {out_dir}/{name}")


if __name__ == "__main__":
    main()
