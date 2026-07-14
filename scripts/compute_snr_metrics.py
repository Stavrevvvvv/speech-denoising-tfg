import re
import math
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf


ID_RE = re.compile(r"^(\d{6})_(clean|mix|noise)_(noisy|enhanced)\.wav$")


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


def main(denoised_dir="data/denoised", out_csv="results/snr_metrics.csv"):
    den_dir = Path(denoised_dir)
    if not den_dir.exists():
        raise FileNotFoundError(f"Missing denoised_dir: {den_dir}")

    subdirs = sorted([d for d in den_dir.iterdir() if d.is_dir()])
    if not subdirs:
        subdirs = [den_dir]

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

            if clean.ndim > 1:
                clean = np.mean(clean, axis=1)
            if mix_noisy.ndim > 1:
                mix_noisy = np.mean(mix_noisy, axis=1)
            if mix_enh.ndim > 1:
                mix_enh = np.mean(mix_enh, axis=1)

            snr_in = snr_db(clean, mix_noisy)
            snr_out = snr_db(clean, mix_enh)
            delta = snr_out - snr_in

            rows.append({
                "id": uid,
                "sr": sr_c,
                "snr_in_db": round(snr_in, 3),
                "snr_out_db": round(snr_out, 3),
                "delta_snr_db": round(delta, 3),
            })

    if not rows:
        raise RuntimeError(f"No matching wavs found in {den_dir}")

    df = pd.DataFrame(rows).sort_values("id").reset_index(drop=True)

    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    print(df.head(10).to_string(index=False))
    print("\nSummary:")
    print(df[["snr_in_db", "snr_out_db", "delta_snr_db"]].describe().to_string())
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
