import re
import math
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf


ID_RE = re.compile(r"^(\d{6})_(clean|mix|noise)_(noisy|enhanced)\.wav$")


def to_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return x
    return np.mean(x, axis=1)


def snr_db(clean: np.ndarray, estimate: np.ndarray, eps: float = 1e-12) -> float:
    clean = clean.astype(np.float64)
    estimate = estimate.astype(np.float64)

    n = min(len(clean), len(estimate))
    clean = clean[:n]
    estimate = estimate[:n]

    err = clean - estimate
    p_sig = float(np.sum(clean * clean) + eps)
    p_err = float(np.sum(err * err) + eps)
    return 10.0 * math.log10(p_sig / p_err)


def compute_file_metrics(denoised_dir: Path) -> pd.DataFrame:
    subdirs = sorted([d for d in denoised_dir.iterdir() if d.is_dir()])
    if not subdirs:
        subdirs = [denoised_dir]

    rows = []
    for subdir in subdirs:
        files = [p.name for p in subdir.iterdir() if p.is_file() and p.suffix.lower() == ".wav"]
        ids = sorted({ID_RE.match(fn).group(1) for fn in files if ID_RE.match(fn)})

        for uid in ids:
            clean_path = subdir / f"{uid}_clean_noisy.wav"
            mix_noisy_path = subdir / f"{uid}_mix_noisy.wav"
            mix_enh_path = subdir / f"{uid}_mix_enhanced.wav"

            if not (clean_path.exists() and mix_noisy_path.exists() and mix_enh_path.exists()):
                continue

            clean, sr_c = sf.read(clean_path, dtype="float32")
            mix_noisy, _ = sf.read(mix_noisy_path, dtype="float32")
            mix_enh, _ = sf.read(mix_enh_path, dtype="float32")

            clean = to_mono(clean)
            mix_noisy = to_mono(mix_noisy)
            mix_enh = to_mono(mix_enh)

            snr_in = snr_db(clean, mix_noisy)
            snr_out = snr_db(clean, mix_enh)
            delta = snr_out - snr_in

            rows.append({
                "id": uid,
                "sr": int(sr_c),
                "snr_in_db": float(snr_in),
                "snr_out_db": float(snr_out),
                "delta_snr_db": float(delta),
                "clean_path": str(clean_path),
                "mix_noisy_path": str(mix_noisy_path),
                "mix_enhanced_path": str(mix_enh_path),
            })

    if not rows:
        raise RuntimeError(f"No usable triplets found in {denoised_dir}")

    df = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)
    return df


def load_metadata(metadata_csv: Path) -> pd.DataFrame:
    meta = pd.read_csv(metadata_csv)

    # Expect columns from your generator: id, snr_db_target, mixture_path, clean_source_file, noise_source_file...
    if "id" not in meta.columns or "snr_db_target" not in meta.columns:
        raise ValueError(
            f"metadata.csv must contain at least columns: id, snr_db_target. Found: {list(meta.columns)}"
        )

    # IDs in metadata were written as zero-padded strings like "000001"
    meta["id"] = meta["id"].astype(str).str.zfill(6)

    # IMPORTANT:
    # Your generator increments uid for every (clean_file, snr) pair, so each id should map to exactly one snr.
    # We'll keep unique mapping.
    meta_small = meta[["id", "snr_db_target", "snr_db_achieved", "mixture_path"]].copy()
    meta_small = meta_small.drop_duplicates(subset=["id"])
    return meta_small


def main(
    denoised_dir="data/denoised",
    metadata_csv="data/mixtures/metadata.csv",
    out_file_csv="results/snr_metrics_by_file.csv",
    out_summary_csv="results/snr_summary_by_snr.csv",
):
    den_dir = Path(denoised_dir)
    meta_path = Path(metadata_csv)

    if not den_dir.exists():
        raise FileNotFoundError(f"Missing denoised_dir: {den_dir}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing metadata_csv: {meta_path}")

    df_metrics = compute_file_metrics(den_dir)
    df_meta = load_metadata(meta_path)

    df = df_metrics.merge(df_meta, on="id", how="left")

    # Warn if join failed for some IDs
    missing = df["snr_db_target"].isna().sum()
    if missing > 0:
        print(f"WARNING: {missing} rows missing snr_db_target after join. Check metadata mapping.")

    # Nice ordering and rounding for CSV readability
    df["snr_in_db"] = df["snr_in_db"].round(3)
    df["snr_out_db"] = df["snr_out_db"].round(3)
    df["delta_snr_db"] = df["delta_snr_db"].round(3)
    if "snr_db_achieved" in df.columns:
        df["snr_db_achieved"] = df["snr_db_achieved"].round(3)

    out_file = Path(out_file_csv)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_file, index=False)

    # Summary grouped by target SNR
    summary = (
        df.dropna(subset=["snr_db_target"])
        .groupby("snr_db_target")
        .agg(
            count=("id", "count"),
            snr_in_mean=("snr_in_db", "mean"),
            snr_in_std=("snr_in_db", "std"),
            snr_out_mean=("snr_out_db", "mean"),
            snr_out_std=("snr_out_db", "std"),
            delta_mean=("delta_snr_db", "mean"),
            delta_std=("delta_snr_db", "std"),
        )
        .reset_index()
        .sort_values("snr_db_target")
    )

    # Round for presentation
    for col in ["snr_in_mean", "snr_in_std", "snr_out_mean", "snr_out_std", "delta_mean", "delta_std"]:
        summary[col] = summary[col].round(3)

    out_sum = Path(out_summary_csv)
    out_sum.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_sum, index=False)

    print("\nPer-file metrics (head):")
    print(df.head(10).to_string(index=False))

    print("\nSummary by target SNR:")
    print(summary.to_string(index=False))

    print(f"\nSaved per-file CSV: {out_file}")
    print(f"Saved summary CSV:  {out_sum}")


if __name__ == "__main__":
    main()