"""
Evaluate pretrained vs fine-tuned denoiser on DNS-Challenge V5 natural noisy recordings.
Uses DNSMOS local (no clean reference needed).

Run from TFG/ root:
    python scripts/dns_eval.py
    python scripts/dns_eval.py --max_files 50   # quick test
    python scripts/dns_eval.py --force           # overwrite existing output files
"""

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
import librosa
import soundfile as sf
import torch
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ── paths ──────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).parent.parent
NOISY_DIR  = ROOT / "DNS-Challenge/V5_dev_testset/Track1_Headset/noisy"
DNSMOS_DIR = ROOT / "DNS-Challenge/DNSMOS"
CKPT       = ROOT / "checkpoints/best.th"
OUT_DIR    = ROOT / "results/dns_enhanced"
RES_DIR    = ROOT / "results"

sys.path.insert(0, str(ROOT / "denoiser"))


# ── DNSMOS scorer ──────────────────────────────────────────────────────────────
class DNSMOSScorer:
    SR = 16000
    INPUT_LEN = 9.01

    def __init__(self):
        primary = str(DNSMOS_DIR / "DNSMOS/sig_bak_ovr.onnx")
        p808    = str(DNSMOS_DIR / "DNSMOS/model_v8.onnx")
        self.sess     = ort.InferenceSession(primary)
        self.p808sess = ort.InferenceSession(p808)

    def _melspec(self, audio):
        mel = librosa.feature.melspectrogram(
            y=audio, sr=self.SR, n_fft=321, hop_length=160, n_mels=120)
        return ((librosa.power_to_db(mel, ref=np.max) + 40) / 40).T

    def _polyfit(self, sig, bak, ovr):
        p_ovr = np.poly1d([-0.06766283,  1.11546468,  0.04602535])
        p_sig = np.poly1d([-0.08397278,  1.22083953,  0.0052439])
        p_bak = np.poly1d([-0.13166888,  1.60915514, -0.39604546])
        return float(p_sig(sig)), float(p_bak(bak)), float(p_ovr(ovr))

    def score(self, audio: np.ndarray) -> dict:
        fs = self.SR
        len_samples = int(self.INPUT_LEN * fs)
        while len(audio) < len_samples:
            audio = np.concatenate([audio, audio])

        n_hops = int(np.floor(len(audio) / fs) - self.INPUT_LEN) + 1
        sigs, baks, ovrs, p808s = [], [], [], []

        for i in range(n_hops):
            seg = audio[i * fs: int((i + self.INPUT_LEN) * fs)]
            if len(seg) < len_samples:
                continue
            feat     = seg.astype("float32")[np.newaxis, :]
            mel_feat = self._melspec(seg[:-160]).astype("float32")[np.newaxis]
            p808_mos = self.p808sess.run(None, {"input_1": mel_feat})[0][0][0]
            raw_sig, raw_bak, raw_ovr = self.sess.run(None, {"input_1": feat})[0][0]
            sig, bak, ovr = self._polyfit(raw_sig, raw_bak, raw_ovr)
            sigs.append(sig); baks.append(bak); ovrs.append(ovr); p808s.append(p808_mos)

        if not sigs:
            return {"SIG": 0.0, "BAK": 0.0, "OVRL": 0.0, "P808_MOS": 0.0}
        return {
            "SIG":     float(np.mean(sigs)),
            "BAK":     float(np.mean(baks)),
            "OVRL":    float(np.mean(ovrs)),
            "P808_MOS": float(np.mean(p808s)),
        }


# ── model helpers ──────────────────────────────────────────────────────────────
def load_pretrained(name="dns48"):
    from denoiser import pretrained as pt
    return getattr(pt, name)()


def load_finetuned(path: Path):
    from denoiser.utils import deserialize_model
    pkg = torch.load(str(path), map_location="cpu")
    if "state" in pkg:
        return deserialize_model(pkg)
    if "best_state" in pkg:
        pkg["model"]["state"] = pkg["best_state"]
        return deserialize_model(pkg["model"])
    return deserialize_model(pkg)


def enhance(model, audio: np.ndarray, device="cpu") -> np.ndarray:
    model.eval()
    with torch.no_grad():
        x = torch.tensor(audio, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
        y = model(x)
    return y.squeeze().cpu().numpy()


# ── main ───────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_files", type=int, default=None,
                        help="Limit number of files (default: all 641)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out_csv", default="results/dns_dnsmos_comparison.csv")
    parser.add_argument("--force", action="store_true",
                        help="Overwrite existing output CSV and figures")
    args = parser.parse_args()

    out_csv = Path(args.out_csv)
    out_fig = RES_DIR / "figures" / "dns_dnsmos_comparison.png"
    if not args.force:
        blocked = [p for p in [out_csv, out_fig] if p.exists()]
        if blocked:
            print("ERROR: the following output files already exist:")
            for p in blocked:
                print(f"  {p}")
            print("Use --force to overwrite them.")
            sys.exit(1)

    wav_files = sorted(NOISY_DIR.glob("*.wav"))
    if args.max_files:
        wav_files = wav_files[: args.max_files]
    print(f"Processing {len(wav_files)} files …")

    # Output dirs for enhanced audio
    pre_dir  = OUT_DIR / "pretrained"
    fine_dir = OUT_DIR / "finetuned"
    pre_dir.mkdir(parents=True, exist_ok=True)
    fine_dir.mkdir(parents=True, exist_ok=True)

    print("Loading models …")
    pre_model  = load_pretrained("dns48").to(args.device)
    fine_model = load_finetuned(CKPT).to(args.device) if CKPT.exists() else None
    if fine_model is None:
        print(f"WARNING: {CKPT} not found — running pretrained only.")

    print("Loading DNSMOS scorer …")
    scorer = DNSMOSScorer()

    rows = []
    for wav_path in tqdm(wav_files, desc="Enhancing + scoring"):
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        if sr != 16000:
            audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

        # Score noisy input
        noisy_scores = scorer.score(audio)

        # Pretrained
        enh_pre = enhance(pre_model, audio, args.device)
        pre_scores = scorer.score(enh_pre)
        sf.write(str(pre_dir / wav_path.name), enh_pre, 16000)

        # Fine-tuned
        fine_scores = {}
        if fine_model is not None:
            enh_fine = enhance(fine_model, audio, args.device)
            fine_scores = scorer.score(enh_fine)
            sf.write(str(fine_dir / wav_path.name), enh_fine, 16000)

        row = {"file": wav_path.name}
        for k, v in noisy_scores.items():
            row[f"noisy_{k}"] = round(v, 4)
        for k, v in pre_scores.items():
            row[f"pretrained_{k}"] = round(v, 4)
        if fine_scores:
            for k, v in fine_scores.items():
                row[f"finetuned_{k}"] = round(v, 4)
        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"\nResults saved to {out_csv}")

    # ── Summary table ──────────────────────────────────────────────────────────
    metrics = ["SIG", "BAK", "OVRL", "P808_MOS"]
    print(f"\n{'Metric':>10}  {'Noisy':>8}  {'Pretrained':>10}  {'Fine-tuned':>10}  {'Δ (fine-pre)':>13}")
    print("─" * 58)
    for m in metrics:
        noisy_m = df[f"noisy_{m}"].mean()
        pre_m   = df[f"pretrained_{m}"].mean()
        fine_m  = df[f"finetuned_{m}"].mean() if f"finetuned_{m}" in df else None
        line = f"{m:>10}  {noisy_m:>8.3f}  {pre_m:>10.3f}"
        if fine_m is not None:
            delta = fine_m - pre_m
            sign = "+" if delta >= 0 else ""
            line += f"  {fine_m:>10.3f}  {sign}{delta:>12.3f}"
        print(line)

    # ── Figures ────────────────────────────────────────────────────────────────
    fig_dir = RES_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    has_fine = f"finetuned_OVRL" in df.columns
    display_metrics = ["SIG", "BAK", "OVRL", "P808_MOS"]
    labels = ["Speech\nQuality (SIG)", "Background\nNoise (BAK)", "Overall\n(OVRL)", "P.808 MOS"]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(display_metrics))
    w = 0.25 if has_fine else 0.35

    noisy_vals = [df[f"noisy_{m}"].mean() for m in display_metrics]
    pre_vals   = [df[f"pretrained_{m}"].mean() for m in display_metrics]

    ax.bar(x - w if has_fine else x - w/2, noisy_vals, w, label="Noisy input", color="#999999")
    ax.bar(x      if has_fine else x + w/2, pre_vals,   w, label="Pretrained (dns48)", color="#4C72B0")

    if has_fine:
        fine_vals = [df[f"finetuned_{m}"].mean() for m in display_metrics]
        ax.bar(x + w, fine_vals, w, label="Fine-tuned", color="#DD8452")

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("DNSMOS Score")
    ax.set_title("DNSMOS: Noisy vs Pretrained vs Fine-tuned\n(DNS-Challenge V5 Track1 Headset)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(1, 5)
    fig.tight_layout()
    fig.savefig(out_fig, dpi=150)
    print(f"\nFigure saved to {out_fig}")


if __name__ == "__main__":
    main()
