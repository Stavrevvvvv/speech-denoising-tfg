"""
Compare pretrained vs fine-tuned Demucs on the held-out test set.

Produces:
  - Per-SNR summary table printed to stdout
  - results/finetune_comparison.csv  (one row per test file)
  - results/figures/snr_improvement_comparison.png

Usage (from TFG/ root, after downloading checkpoints/best.th):
    python scripts/compare_results.py
    python scripts/compare_results.py --finetune_ckpt checkpoints/best.th
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch


# ── SNR metric — same formula as compute_snr_metrics.py ──────────────────────
def snr_db(clean: np.ndarray, estimate: np.ndarray, eps: float = 1e-12) -> float:
    clean = clean.astype(np.float64)
    estimate = estimate.astype(np.float64)
    n = min(len(clean), len(estimate))
    clean, estimate = clean[:n], estimate[:n]
    p_sig = float(np.sum(clean * clean) + eps)
    p_err = float(np.sum((clean - estimate) ** 2) + eps)
    return 10.0 * math.log10(p_sig / p_err)


# ── inference ─────────────────────────────────────────────────────────────────
def enhance(model: torch.nn.Module, noisy: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x = torch.tensor(noisy, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
        y = model(x)
    return y.squeeze().cpu().numpy()


def load_pretrained(name: str = "dns48") -> torch.nn.Module:
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "denoiser"))
    from denoiser import pretrained as pt
    return getattr(pt, name)()


def load_finetuned(ckpt_path: Path) -> torch.nn.Module:
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent / "denoiser"))
    from denoiser.utils import deserialize_model
    pkg = torch.load(str(ckpt_path), map_location="cpu")
    # best.th is saved as a model-only package (see Solver._serialize)
    if "state" in pkg:
        return deserialize_model(pkg)
    # checkpoint.th contains the full package
    if "best_state" in pkg:
        pkg["model"]["state"] = pkg["best_state"]
        return deserialize_model(pkg["model"])
    return deserialize_model(pkg)


def snr_from_path(path: str) -> float | None:
    """Extract target SNR level from the mixture directory name (snr_X.Y)."""
    for part in Path(path).parts:
        if part.startswith("snr_"):
            try:
                return float(part[4:])
            except ValueError:
                pass
    return None


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--egs_dir", default="data/egs/finetune/tt",
                        help="Test split directory with noisy.json and clean.json")
    parser.add_argument("--pretrained", default="dns48",
                        choices=["dns48", "dns64", "master64"],
                        help="Pretrained model name")
    parser.add_argument("--finetune_ckpt", default="checkpoints/best.th",
                        help="Path to fine-tuned best.th checkpoint")
    parser.add_argument("--device", default="cpu",
                        help="Inference device (cpu or cuda)")
    parser.add_argument("--out_csv", default="results/finetune_comparison.csv")
    parser.add_argument("--out_fig", default="results/figures/snr_improvement_comparison.png")
    args = parser.parse_args()

    egs_dir = Path(args.egs_dir)
    ckpt_path = Path(args.finetune_ckpt)

    # Load manifests
    with open(egs_dir / "noisy.json") as f:
        noisy_entries = json.load(f)
    with open(egs_dir / "clean.json") as f:
        clean_entries = json.load(f)
    assert len(noisy_entries) == len(clean_entries), "noisy/clean JSON length mismatch"
    print(f"Test set: {len(noisy_entries)} files")

    # Load models
    print(f"Loading pretrained model: {args.pretrained} …")
    pretrained_model = load_pretrained(args.pretrained).to(args.device)

    if not ckpt_path.exists():
        print(f"WARNING: fine-tuned checkpoint not found at {ckpt_path}")
        print("Running pretrained-only comparison.")
        finetuned_model = None
    else:
        print(f"Loading fine-tuned model: {ckpt_path} …")
        finetuned_model = load_finetuned(ckpt_path).to(args.device)

    rows = []
    for i, ((noisy_path, _), (clean_path, _)) in enumerate(zip(noisy_entries, clean_entries)):
        noisy, sr = sf.read(noisy_path, dtype="float32")
        clean, _ = sf.read(clean_path, dtype="float32")
        if noisy.ndim > 1:
            noisy = noisy.mean(axis=1)
        if clean.ndim > 1:
            clean = clean.mean(axis=1)

        snr_in = snr_db(clean, noisy)
        enhanced_pre = enhance(pretrained_model, noisy, args.device)
        snr_pre = snr_db(clean, enhanced_pre)

        snr_fine = None
        if finetuned_model is not None:
            enhanced_fine = enhance(finetuned_model, noisy, args.device)
            snr_fine = snr_db(clean, enhanced_fine)

        snr_level = snr_from_path(noisy_path)
        rows.append({
            "file": Path(noisy_path).name,
            "snr_level_db": snr_level,
            "snr_in_db": round(snr_in, 3),
            "snri_pretrained_db": round(snr_pre - snr_in, 3),
            "snri_finetuned_db": round(snr_fine - snr_in, 3) if snr_fine is not None else None,
        })

        if (i + 1) % 20 == 0:
            print(f"  processed {i+1}/{len(noisy_entries)}")

    df = pd.DataFrame(rows)

    # Save CSV
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    # Per-SNR-level summary table
    print("\n─── SNR Improvement by input SNR level ────────────────────────────")
    print(f"{'SNR level':>10}  {'N':>4}  {'SNRi pretrained':>16}  {'SNRi fine-tuned':>16}  {'Δ':>8}")
    print("─" * 62)

    for level in sorted(df["snr_level_db"].dropna().unique()):
        sub = df[df["snr_level_db"] == level]
        pre = sub["snri_pretrained_db"].mean()
        row = f"{level:>10.1f}  {len(sub):>4d}  {pre:>16.3f}"
        if finetuned_model is not None:
            fine = sub["snri_finetuned_db"].mean()
            delta = fine - pre
            row += f"  {fine:>16.3f}  {delta:>+8.3f}"
        print(row)

    print("─" * 62)
    pre_mean = df["snri_pretrained_db"].mean()
    print(f"{'Overall':>10}  {len(df):>4d}  {pre_mean:>16.3f}", end="")
    if finetuned_model is not None:
        fine_mean = df["snri_finetuned_db"].mean()
        print(f"  {fine_mean:>16.3f}  {fine_mean - pre_mean:>+8.3f}")
    else:
        print()

    print(f"\nDetailed results saved to: {out_csv}")

    # Bar chart
    try:
        import matplotlib.pyplot as plt

        levels = sorted(df["snr_level_db"].dropna().unique())
        pre_vals = [df[df["snr_level_db"] == l]["snri_pretrained_db"].mean() for l in levels]

        fig, ax = plt.subplots(figsize=(7, 4))
        x = range(len(levels))
        width = 0.35
        ax.bar([xi - width / 2 for xi in x], pre_vals, width, label="Pretrained (dns48)", color="#4C72B0")

        if finetuned_model is not None:
            fine_vals = [df[df["snr_level_db"] == l]["snri_finetuned_db"].mean() for l in levels]
            ax.bar([xi + width / 2 for xi in x], fine_vals, width, label="Fine-tuned", color="#DD8452")

        ax.set_xlabel("Input SNR level (dB)")
        ax.set_ylabel("SNR Improvement (dB)")
        ax.set_title("Speech Denoising: SNR Improvement by Input SNR Level")
        ax.set_xticks(list(x))
        ax.set_xticklabels([f"{l:.0f}" for l in levels])
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()

        out_fig = Path(args.out_fig)
        out_fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_fig, dpi=150)
        print(f"Figure saved to: {out_fig}")
    except ImportError:
        print("matplotlib not installed — skipping figure generation.")


if __name__ == "__main__":
    main()
