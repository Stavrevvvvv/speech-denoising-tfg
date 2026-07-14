"""
Build noisy.json / clean.json manifests for Demucs fine-tuning.

NoisyCleanSet reads:
  <json_dir>/noisy.json  →  [[path, n_samples], ...]
  <json_dir>/clean.json  →  [[path, n_samples], ...]
matched by sort order.

Splitting is done at the *utterance* level (before SNR multiplication)
so every SNR version of the same utterance lands in the same split.

Usage (from TFG/ root):
    python scripts/prepare_finetune_manifests.py
    python scripts/prepare_finetune_manifests.py --max_utts 200
"""

import argparse
import json
import random
from pathlib import Path

import soundfile as sf


def collect_pairs(mixtures_dir: Path, n_snrs: int):
    """
    Returns [(mix_path, clean_path, utterance_idx), ...].

    mix_snr_dataset.py assigns uid = utterance_idx * n_snrs + snr_idx,
    so utterance_idx = uid // n_snrs.
    """
    pairs = []
    for snr_dir in sorted(mixtures_dir.iterdir()):
        if not snr_dir.is_dir() or not snr_dir.name.startswith("snr_"):
            continue
        for mix_file in sorted(snr_dir.glob("*_mix.wav")):
            uid = int(mix_file.stem.split("_")[0])
            utt_idx = uid // n_snrs
            clean_file = snr_dir / f"{uid:06d}_clean.wav"
            if clean_file.exists():
                pairs.append((mix_file, clean_file, utt_idx))
    return pairs


def split_by_utterance(pairs, train_frac, valid_frac, seed, max_utts):
    utterance_ids = sorted(set(u for _, _, u in pairs))
    if max_utts is not None:
        utterance_ids = utterance_ids[:max_utts]
    rng = random.Random(seed)
    rng.shuffle(utterance_ids)

    n = len(utterance_ids)
    n_train = int(n * train_frac)
    n_valid = int(n * valid_frac)

    train_set = set(utterance_ids[:n_train])
    valid_set = set(utterance_ids[n_train : n_train + n_valid])
    test_set = set(utterance_ids[n_train + n_valid :])

    splits: dict[str, list] = {"tr": [], "cv": [], "tt": []}
    for mix, clean, utt_idx in pairs:
        if utt_idx not in utterance_ids:
            continue  # excluded by max_utts
        if utt_idx in train_set:
            splits["tr"].append((mix, clean))
        elif utt_idx in valid_set:
            splits["cv"].append((mix, clean))
        else:
            splits["tt"].append((mix, clean))
    return splits


def write_manifests(pairs, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    noisy_list, clean_list = [], []
    for mix_path, clean_path in sorted(pairs):
        n = sf.info(str(mix_path)).frames
        noisy_list.append([str(mix_path.resolve()), n])
        clean_list.append([str(clean_path.resolve()), n])
    with open(out_dir / "noisy.json", "w") as f:
        json.dump(noisy_list, f, indent=2)
    with open(out_dir / "clean.json", "w") as f:
        json.dump(clean_list, f, indent=2)
    return len(noisy_list)


def leakage_check(splits: dict, n_snrs: int):
    utt_sets = {}
    for name, pairs in splits.items():
        utt_sets[name] = {int(mix.stem.split("_")[0]) // n_snrs for mix, _ in pairs}
    overlap = (
        len(utt_sets["tr"] & utt_sets["tt"])
        + len(utt_sets["tr"] & utt_sets["cv"])
        + len(utt_sets["cv"] & utt_sets["tt"])
    )
    return overlap == 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mixtures_dir", default="data/mixtures")
    parser.add_argument("--egs_dir", default="data/egs/finetune")
    parser.add_argument("--n_snrs", type=int, default=4,
                        help="Must match the number of SNR levels used in mix_snr_dataset.py")
    parser.add_argument("--train_frac", type=float, default=0.8)
    parser.add_argument("--valid_frac", type=float, default=0.1)
    parser.add_argument("--max_utts", type=int, default=None,
                        help="Cap utterance count (useful for quick experiments)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    mixtures_dir = Path(args.mixtures_dir)
    egs_dir = Path(args.egs_dir)

    pairs = collect_pairs(mixtures_dir, args.n_snrs)
    if not pairs:
        raise RuntimeError(
            f"No pairs found in {mixtures_dir}. "
            "Run mix_snr_dataset.py first and ensure *_mix.wav/*_clean.wav files exist."
        )

    n_utts = len(set(u for _, _, u in pairs))
    print(f"Found {len(pairs)} pairs across {n_utts} utterances")

    splits = split_by_utterance(pairs, args.train_frac, args.valid_frac, args.seed, args.max_utts)

    for name, split_pairs in splits.items():
        n = write_manifests(split_pairs, egs_dir / name)
        print(f"  {name}: {n:4d} pairs  →  {egs_dir / name}/")

    ok = leakage_check(splits, args.n_snrs)
    print("Leakage check: OK" if ok else "WARNING: utterance overlap detected between splits!")


if __name__ == "__main__":
    main()
