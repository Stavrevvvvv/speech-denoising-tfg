import concurrent.futures
import glob
import sys
import os
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent / "DNS-Challenge" / "DNSMOS"))
from dnsmos_local import ComputeScore

SAMPLING_RATE = 16000
TFG_ROOT = Path(__file__).parent.parent
DNSMOS_DIR = TFG_ROOT / "DNS-Challenge" / "DNSMOS"
P808_MODEL = str(DNSMOS_DIR / "DNSMOS" / "model_v8.onnx")
PRIMARY_MODEL = str(DNSMOS_DIR / "DNSMOS" / "sig_bak_ovr.onnx")

TRACKS = {
    "Track1_Headset": TFG_ROOT / "DNS-Challenge" / "V5_dev_testset_enhanced" / "Track1_Headset",
    "Track2_Speakerphone": TFG_ROOT / "DNS-Challenge" / "V5_dev_testset_enhanced" / "Track2_Speakerphone",
}

OUT_CSV = TFG_ROOT / "results" / "dnsmos_scores.csv"


def score_dir(track_name, enhanced_dir, compute_score):
    clips = glob.glob(str(enhanced_dir / "*.wav"))
    if not clips:
        print(f"WARNING: no wav files found in {enhanced_dir}")
        return []

    rows = []
    with concurrent.futures.ThreadPoolExecutor() as executor:
        futures = {executor.submit(compute_score, c, SAMPLING_RATE, False): c for c in clips}
        for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures),
                           desc=track_name):
            clip = futures[future]
            try:
                data = future.result()
            except Exception as exc:
                print(f"{clip!r} failed: {exc}")
                continue
            name = Path(clip).stem
            if name.endswith("_enhanced"):
                condition = "enhanced"
                base = name[: -len("_enhanced")]
            elif name.endswith("_noisy"):
                condition = "noisy"
                base = name[: -len("_noisy")]
            else:
                condition = "unknown"
                base = name
            data["track"] = track_name
            data["condition"] = condition
            data["base_name"] = base
            rows.append(data)
    return rows


def main():
    compute_score = ComputeScore(PRIMARY_MODEL, P808_MODEL)
    all_rows = []
    for track_name, enhanced_dir in TRACKS.items():
        if not enhanced_dir.exists():
            print(f"SKIP {track_name}: {enhanced_dir} does not exist yet")
            continue
        all_rows.extend(score_dir(track_name, enhanced_dir, compute_score))

    if not all_rows:
        print("No results — make sure denoising has finished first.")
        return

    df = pd.DataFrame(all_rows)
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print(f"\nSaved {len(df)} rows to {OUT_CSV}")
    print(df.groupby(["track", "condition"])[["SIG", "BAK", "OVRL", "P808_MOS"]].mean().round(3))


if __name__ == "__main__":
    main()
