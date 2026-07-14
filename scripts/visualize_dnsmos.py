from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

CSV = Path("results/dnsmos_scores.csv")
OUT_DIR = Path("results/plots")
METRICS = ["SIG", "BAK", "OVRL", "P808_MOS"]
METRIC_LABELS = {
    "SIG": "Signal Quality (SIG)",
    "BAK": "Background Noise (BAK)",
    "OVRL": "Overall Quality (OVRL)",
    "P808_MOS": "P.808 MOS",
}
COLORS = {"noisy": "#e74c3c", "enhanced": "#2ecc71"}


def main():
    df = pd.read_csv(CSV)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    tracks = sorted(df["track"].unique())

    # --- 1. Grouped bar: mean scores noisy vs enhanced per track per metric ---
    fig, axes = plt.subplots(1, len(tracks), figsize=(7 * len(tracks), 5), sharey=False)
    if len(tracks) == 1:
        axes = [axes]
    for ax, track in zip(axes, tracks):
        sub = df[df["track"] == track]
        x = np.arange(len(METRICS))
        width = 0.35
        for i, cond in enumerate(["noisy", "enhanced"]):
            means = sub[sub["condition"] == cond][METRICS].mean()
            stds = sub[sub["condition"] == cond][METRICS].std()
            ax.bar(x + (i - 0.5) * width, means, width, yerr=stds,
                   label=cond.capitalize(), color=COLORS[cond], capsize=4, alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([METRIC_LABELS[m] for m in METRICS], rotation=15, ha="right")
        ax.set_ylabel("Score")
        ax.set_title(f"DNSMOS — {track}")
        ax.legend()
        ax.set_ylim(1, 5)
        ax.axhline(0, color="black", linewidth=0.5)
        ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "dnsmos_bar.png", dpi=150)
    plt.close(fig)

    # --- 2. Scatter: noisy vs enhanced OVRL per file, per track ---
    fig, axes = plt.subplots(1, len(tracks), figsize=(6 * len(tracks), 5))
    if len(tracks) == 1:
        axes = [axes]
    for ax, track in zip(axes, tracks):
        sub = df[df["track"] == track]
        noisy = sub[sub["condition"] == "noisy"].set_index("base_name")[["OVRL"]]
        enhanced = sub[sub["condition"] == "enhanced"].set_index("base_name")[["OVRL"]]
        merged = noisy.join(enhanced, lsuffix="_noisy", rsuffix="_enhanced").dropna()
        ax.scatter(merged["OVRL_noisy"], merged["OVRL_enhanced"], alpha=0.5, s=20, color="#3498db")
        lim = [min(merged["OVRL_noisy"].min(), merged["OVRL_enhanced"].min()) - 0.1,
               max(merged["OVRL_noisy"].max(), merged["OVRL_enhanced"].max()) + 0.1]
        ax.plot(lim, lim, "k--", linewidth=0.8, label="no change")
        ax.set_xlabel("OVRL noisy")
        ax.set_ylabel("OVRL enhanced")
        ax.set_title(f"Per-file OVRL — {track}")
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "dnsmos_scatter.png", dpi=150)
    plt.close(fig)

    # --- 3. Delta OVRL distribution (boxplot per track) ---
    fig, ax = plt.subplots(figsize=(6, 5))
    delta_data = []
    track_labels = []
    for track in tracks:
        sub = df[df["track"] == track]
        noisy = sub[sub["condition"] == "noisy"].set_index("base_name")["OVRL"]
        enhanced = sub[sub["condition"] == "enhanced"].set_index("base_name")["OVRL"]
        delta = (enhanced - noisy).dropna()
        delta_data.append(delta.values)
        track_labels.append(track.replace("Track1_", "").replace("Track2_", ""))
    bp = ax.boxplot(delta_data, patch_artist=True,
                    medianprops=dict(color="black", linewidth=1.5))
    track_colors = ["#3498db", "#f39c12"]
    for patch, color in zip(bp["boxes"], track_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_xticklabels(track_labels)
    ax.set_ylabel("ΔOVRL (enhanced − noisy)")
    ax.set_title("OVRL improvement distribution by track")
    ax.axhline(0, color="red", linewidth=0.8, linestyle="--")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "dnsmos_delta_boxplot.png", dpi=150)
    plt.close(fig)

    print(f"Saved 3 plots to {OUT_DIR}/")
    for name in ["dnsmos_bar.png", "dnsmos_scatter.png", "dnsmos_delta_boxplot.png"]:
        print(f"  {OUT_DIR}/{name}")


if __name__ == "__main__":
    main()
