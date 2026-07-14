import os
import csv
import math
import random
from pathlib import Path

import numpy as np
import soundfile as sf


AUDIO_EXTS = {".wav", ".flac", ".ogg", ".aiff", ".aif"}


def list_audio_files(root: Path):
    files = []
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            files.append(p)
    return sorted(files)


def rms(x: np.ndarray, eps: float = 1e-12) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + eps))


def ensure_mono(x: np.ndarray) -> np.ndarray:
    # soundfile returns (n,) for mono or (n, c) for multi-channel
    if x.ndim == 1:
        return x
    return np.mean(x, axis=1)


def peak_normalize(x: np.ndarray, peak: float = 0.99, eps: float = 1e-12) -> np.ndarray:
    m = float(np.max(np.abs(x)) + eps)
    if m <= 0:
        return x
    return x * (peak / m)


def resample_linear(x: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    # Simple linear resample (good enough for dataset creation).
    # If you want higher quality, replace with librosa.resample or scipy.signal.resample_poly.
    if sr_in == sr_out:
        return x
    ratio = sr_out / sr_in
    n_out = int(round(len(x) * ratio))
    if n_out <= 1:
        return np.zeros((1,), dtype=np.float32)
    xp = np.linspace(0.0, 1.0, num=len(x), endpoint=True)
    fp = x.astype(np.float64)
    xq = np.linspace(0.0, 1.0, num=n_out, endpoint=True)
    y = np.interp(xq, xp, fp).astype(np.float32)
    return y


def pick_noise_segment(noise: np.ndarray, seg_len: int, rng: random.Random) -> np.ndarray:
    if len(noise) == 0:
        return np.zeros((seg_len,), dtype=np.float32)

    if len(noise) >= seg_len:
        start = rng.randint(0, len(noise) - seg_len)
        return noise[start:start + seg_len]
    else:
        # Loop noise if shorter than speech
        reps = int(math.ceil(seg_len / len(noise)))
        tiled = np.tile(noise, reps)[:seg_len]
        return tiled


def mix_at_snr(clean: np.ndarray, noise_seg: np.ndarray, snr_db: float, eps: float = 1e-12):
    # We want: 10*log10(P_clean / P_noise_scaled) = snr_db
    # => P_noise_scaled = P_clean / 10^(snr_db/10)
    clean_rms = rms(clean, eps=eps)
    noise_rms = rms(noise_seg, eps=eps)

    if noise_rms < 1e-10:
        # Noise is basically silent, return clean
        scaled_noise = np.zeros_like(noise_seg, dtype=np.float32)
        mixture = clean.astype(np.float32)
        achieved = float("inf")
        return mixture, scaled_noise, achieved

    target_noise_rms = clean_rms / (10 ** (snr_db / 20.0))
    scale = target_noise_rms / (noise_rms + eps)

    scaled_noise = (noise_seg * scale).astype(np.float32)
    mixture = (clean + scaled_noise).astype(np.float32)

    achieved = 20.0 * math.log10((clean_rms + eps) / (rms(scaled_noise, eps=eps) + eps))
    return mixture, scaled_noise, achieved


def main(
    clean_root: str,
    noise_root: str,
    out_root: str,
    snrs=(-5, 0, 5, 10),
    sr_target=16000,
    max_files=None,
    seed=42,
    save_components=True,
    extra_noise_roots=None,
):
    rng = random.Random(seed)
    np.random.seed(seed)

    clean_root = Path(clean_root)
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    clean_files = list_audio_files(clean_root)
    noise_files = list_audio_files(Path(noise_root))
    for extra in (extra_noise_roots or []):
        noise_files.extend(list_audio_files(Path(extra)))
    noise_files = sorted(set(noise_files))

    if not clean_files:
        raise RuntimeError(f"No audio files found under clean_root: {clean_root}")
    if not noise_files:
        raise RuntimeError(f"No audio files found under noise_root: {noise_root}")

    if max_files is not None:
        clean_files = clean_files[:max_files]

    # Prepare output dirs
    snr_dirs = {}
    for snr in snrs:
        d = out_root / f"snr_{snr}"
        d.mkdir(parents=True, exist_ok=True)
        snr_dirs[snr] = d

    meta_path = out_root / "metadata.csv"
    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "snr_db_target",
                "snr_db_achieved",
                "sr",
                "clean_path",
                "noise_path",
                "mixture_path",
                "clean_saved",
                "noise_saved",
                "noise_source_file",
                "clean_source_file",
            ],
        )
        writer.writeheader()

        uid = 0
        for clean_fp in clean_files:
            clean, sr_c = sf.read(clean_fp, dtype="float32")
            clean = ensure_mono(clean)

            # resample clean
            clean = resample_linear(clean, sr_c, sr_target)

            # Avoid ultra-quiet speech files
            if rms(clean) < 1e-4:
                continue

            # Optional: normalize clean peak to be consistent
            clean = peak_normalize(clean, peak=0.99)

            # choose noise file
            noise_fp = noise_files[rng.randint(0, len(noise_files) - 1)]
            noise, sr_n = sf.read(noise_fp, dtype="float32")
            noise = ensure_mono(noise)
            noise = resample_linear(noise, sr_n, sr_target)

            # pick aligned segment
            noise_seg = pick_noise_segment(noise, len(clean), rng)
            # optional normalize noise peak a bit before scaling for snr stability
            noise_seg = peak_normalize(noise_seg, peak=0.99)

            for snr_db in snrs:
                mixture, scaled_noise, achieved = mix_at_snr(clean, noise_seg, snr_db)

                # avoid clipping: scale mixture if needed
                peak = float(np.max(np.abs(mixture)) + 1e-12)
                if peak > 0.999:
                    mixture = (mixture / peak * 0.999).astype(np.float32)
                    # scaled_noise is no longer perfectly matched, but still very close.
                    # If you want strictness, you can re-achieve SNR after this step.

                base = f"{uid:06d}"
                out_dir = snr_dirs[snr_db]

                mix_path = out_dir / f"{base}_mix.wav"
                sf.write(mix_path, mixture, sr_target)

                clean_saved_path = ""
                noise_saved_path = ""

                if save_components:
                    clean_saved_path = str(out_dir / f"{base}_clean.wav")
                    noise_saved_path = str(out_dir / f"{base}_noise.wav")
                    sf.write(clean_saved_path, clean, sr_target)
                    sf.write(noise_saved_path, scaled_noise, sr_target)

                writer.writerow(
                    {
                        "id": base,
                        "snr_db_target": snr_db,
                        "snr_db_achieved": round(achieved, 3) if math.isfinite(achieved) else achieved,
                        "sr": sr_target,
                        "clean_path": str(clean_saved_path) if save_components else "",
                        "noise_path": str(noise_saved_path) if save_components else "",
                        "mixture_path": str(mix_path),
                        "clean_saved": bool(save_components),
                        "noise_saved": bool(save_components),
                        "noise_source_file": str(noise_fp),
                        "clean_source_file": str(clean_fp),
                    }
                )

                uid += 1

    print(f"Done. Wrote mixtures to: {out_root}")
    print(f"Metadata: {meta_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Create clean+noise mixtures at target SNRs.")
    parser.add_argument("--clean_root", type=str, required=True, help="Folder with clean speech audio.")
    parser.add_argument("--noise_root", type=str, required=True, help="Primary folder with noise audio.")
    parser.add_argument("--extra_noise_roots", type=str, nargs="*", default=[],
                        help="Additional noise folders (space-separated, merged with --noise_root).")
    parser.add_argument("--out_root", type=str, required=True, help="Output folder.")
    parser.add_argument("--sr", type=int, default=16000, help="Target sampling rate.")
    parser.add_argument("--snrs", type=str, default="-5,0,5,10", help="Comma-separated SNR list in dB.")
    parser.add_argument("--max_files", type=int, default=None, help="Limit number of clean files.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--no_components", action="store_true", help="Do not save clean/noise components.")
    args = parser.parse_args()

    snrs = tuple(float(s.strip()) for s in args.snrs.split(",") if s.strip() != "")
    extra = args.extra_noise_roots or []
    main(
        clean_root=args.clean_root,
        noise_root=args.noise_root,
        extra_noise_roots=extra,
        out_root=args.out_root,
        snrs=snrs,
        sr_target=args.sr,
        max_files=args.max_files,
        seed=args.seed,
        save_components=not args.no_components,
    )