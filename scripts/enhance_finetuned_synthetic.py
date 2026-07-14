"""
Run the fine-tuned model on the synthetic-mixture test set and save results in the
same layout as data/denoised_pretrained_baseline/:

    data/denoised_finetuned_baseline/
        snr_<X>/
            {id}_mix_noisy.wav       # copy of the noisy input
            {id}_mix_enhanced.wav    # fine-tuned output  ← new
            {id}_clean_noisy.wav     # copy of clean reference
            {id}_noise_noisy.wav     # copy of noise-only track

Run from TFG/ root:
    python scripts/enhance_finetuned_synthetic.py             # all 80 test files
    python scripts/enhance_finetuned_synthetic.py --max_files 1  # single POC sample
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).parent.parent
OUT_DIR = ROOT / "data" / "denoised_finetuned_baseline"
CKPT = ROOT / "checkpoints" / "best.th"
EGS_DIR = ROOT / "data" / "egs" / "finetune" / "tt"

sys.path.insert(0, str(ROOT / "denoiser"))


def load_finetuned(path: Path):
    from denoiser.utils import deserialize_model
    pkg = torch.load(str(path), map_location="cpu", weights_only=False)
    if "state" in pkg:
        return deserialize_model(pkg)
    if "best_state" in pkg:
        pkg["model"]["state"] = pkg["best_state"]
        return deserialize_model(pkg["model"])
    return deserialize_model(pkg)


def enhance(model, audio: np.ndarray, device: str) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x = torch.tensor(audio, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
        y = model(x)
    return y.squeeze().cpu().numpy()


def snr_dir(noisy_path: Path) -> str:
    for part in noisy_path.parts:
        if part.startswith("snr_"):
            return part
    return "snr_unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_files", type=int, default=None,
                        help="Limit to N files (default: all)")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    if OUT_DIR.exists():
        print(f"Output directory already exists: {OUT_DIR}")
        print("Adding files without overwriting existing ones.")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(EGS_DIR / "noisy.json") as f:
        noisy_entries = json.load(f)
    with open(EGS_DIR / "clean.json") as f:
        clean_entries = json.load(f)

    if args.max_files:
        noisy_entries = noisy_entries[: args.max_files]
        clean_entries = clean_entries[: args.max_files]

    print(f"Loading fine-tuned model from {CKPT} ...")
    model = load_finetuned(CKPT).to(args.device)
    print(f"Processing {len(noisy_entries)} files -> {OUT_DIR}\n")

    for i, ((noisy_path, _), (clean_path, _)) in enumerate(zip(noisy_entries, clean_entries)):
        noisy_path = Path(noisy_path)
        clean_path = Path(clean_path)
        uid = noisy_path.stem.replace("_mix", "")
        sdir = snr_dir(noisy_path)
        out_sub = OUT_DIR / sdir
        out_sub.mkdir(parents=True, exist_ok=True)

        enh_path = out_sub / f"{uid}_mix_enhanced.wav"
        if enh_path.exists():
            print(f"[{i+1}/{len(noisy_entries)}] skip {uid} (already done)")
            continue

        audio, sr = sf.read(str(noisy_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        enh = enhance(model, audio, args.device)
        sf.write(str(enh_path), enh, sr)

        for src, tag in [
            (noisy_path, "mix_noisy"),
            (clean_path, "clean_noisy"),
        ]:
            dst = out_sub / f"{uid}_{tag}.wav"
            if not dst.exists():
                shutil.copy2(str(src), str(dst))

        noise_src = noisy_path.parent / f"{uid}_noise.wav"
        if noise_src.exists():
            dst = out_sub / f"{uid}_noise_noisy.wav"
            if not dst.exists():
                shutil.copy2(str(noise_src), str(dst))

        print(f"[{i+1}/{len(noisy_entries)}] {uid} ({sdir}) -> saved")

    print(f"\nDone. Files written to {OUT_DIR}")


if __name__ == "__main__":
    main()
