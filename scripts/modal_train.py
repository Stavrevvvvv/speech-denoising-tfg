"""
Fine-tune the Demucs denoiser on a Modal GPU.

Workflow
--------
1. Prepare data locally (from TFG/ root):

    python scripts/mix_snr_dataset.py ...
    python scripts/prepare_finetune_manifests.py

2. Run training on Modal A10G (~45 min for 50 epochs):

    source .venv/bin/activate
    modal run scripts/modal_train.py

3. Download the best checkpoint:

    modal volume get denoiser-ckpts-v2 best.th checkpoints/best_v2.th
    modal volume get denoiser-ckpts-v2 history.json checkpoints/history_v2.json

4. Evaluate:

    python scripts/compare_results.py --finetune_ckpt checkpoints/best.th

Resume
------
If training is interrupted, re-run step 2 with --resume to avoid
overwriting fine-tuned weights with the pretrained ones:

    modal run scripts/modal_train.py -- --resume
"""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import modal

# ── local paths ───────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
DENOISER_SRC = PROJECT_ROOT / "denoiser"
MIXTURES_DIR = PROJECT_ROOT / "data" / "mixtures_v2"
EGS_DIR      = PROJECT_ROOT / "data" / "egs" / "finetune_v2"

# ── remote paths inside Modal container ───────────────────────────────────────
REMOTE_DENOISER  = "/root/denoiser"
REMOTE_MIXTURES  = "/root/data/mixtures"
REMOTE_EGS       = "/root/data/egs/finetune"
REMOTE_CKPTS     = "/ckpts"
REMOTE_TMP_EGS   = "/tmp/egs"

# ── Modal app ─────────────────────────────────────────────────────────────────
app = modal.App("denoiser-finetune")
ckpt_vol = modal.Volume.from_name("denoiser-ckpts-v2", create_if_missing=True)

# Image: install deps, then bake in local source + data.
# add_local_dir is cached by content hash — only re-uploads when files change.
image = (
    modal.Image.debian_slim(python_version="3.10")
    .run_commands(
        "pip install --quiet torch==2.2.2+cu121 torchaudio==2.2.2+cu121 --extra-index-url https://download.pytorch.org/whl/cu121",
        "pip install --quiet julius==0.2.7 soundfile scipy 'numpy<2'",
    )
    .add_local_dir(str(DENOISER_SRC), remote_path=REMOTE_DENOISER)
    .add_local_dir(str(MIXTURES_DIR), remote_path=REMOTE_MIXTURES)
    .add_local_dir(str(EGS_DIR),      remote_path=REMOTE_EGS)
)


# ── helpers ───────────────────────────────────────────────────────────────────
def _remap_manifests(src_egs: str, dst_egs: str, local_mixtures: str, remote_mixtures: str):
    """Copy JSON manifests to dst_egs, replacing local absolute paths with remote ones."""
    for split in ("tr", "cv", "tt"):
        os.makedirs(f"{dst_egs}/{split}", exist_ok=True)
        for name in ("noisy.json", "clean.json"):
            src = f"{src_egs}/{split}/{name}"
            dst = f"{dst_egs}/{split}/{name}"
            with open(src) as f:
                entries = json.load(f)
            remapped = [
                [e[0].replace(local_mixtures, remote_mixtures, 1), e[1]]
                for e in entries
            ]
            with open(dst, "w") as f:
                json.dump(remapped, f)


def _build_args(egs_root: str, ckpt_dir: str, resume: bool) -> SimpleNamespace:
    return SimpleNamespace(
        dset=SimpleNamespace(
            train=f"{egs_root}/tr",
            valid=f"{egs_root}/cv",
            test=f"{egs_root}/tt",
            matching="sort",
            noisy_json=None,
            noisy_dir=None,
        ),
        sample_rate=16000,
        segment=4,
        stride=1,
        pad=True,
        batch_size=16,
        epochs=30,
        lr=3e-5,
        beta2=0.999,
        loss="l1",
        optim="adam",
        # Must match dns48 architecture exactly
        demucs=SimpleNamespace(
            chin=1, chout=1, hidden=48, max_hidden=10000,
            causal=True, glu=True, depth=5, kernel_size=8,
            stride=4, normalize=True, resample=4, growth=2, rescale=0.1,
        ),
        remix=False, bandmask=0.0, shift=0, shift_same=False, revecho=0,
        checkpoint=True,
        continue_from="",
        continue_best=False,
        # Only load pretrained weights on the first run.
        # On resume the Solver loads checkpoint.th — setting this would overwrite progress.
        continue_pretrained="" if resume else "dns48",
        restart=False,
        checkpoint_file=f"{ckpt_dir}/checkpoint.th",
        best_file=f"{ckpt_dir}/best.th",
        history_file=f"{ckpt_dir}/history.json",
        samples_dir=f"{ckpt_dir}/samples",
        save_again=False,
        pesq=False, eval_every=10, dry=0.0, streaming=False,
        seed=42, device="cuda", num_workers=2, num_prints=5,
        verbose=0, show=False, dummy=None,
        ddp=False, ddp_backend="nccl", rendezvous_file="./rendezvous",
        rank=None, world_size=None,
        stft_loss=False, stft_sc_factor=0.5, stft_mag_factor=0.5,
    )


# ── training function ─────────────────────────────────────────────────────────
@app.function(
    image=image,
    gpu="A10G",
    volumes={REMOTE_CKPTS: ckpt_vol},
    timeout=4 * 3600,
)
def train_model(local_mixtures: str, resume: bool = False):
    import logging
    import torch

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logger = logging.getLogger("modal_train")

    sys.path.insert(0, REMOTE_DENOISER)
    from denoiser import distrib
    from denoiser.data import NoisyCleanSet
    from denoiser.demucs import Demucs
    from denoiser.solver import Solver

    # Remap manifest paths: local absolute paths → remote paths
    _remap_manifests(REMOTE_EGS, REMOTE_TMP_EGS, local_mixtures, REMOTE_MIXTURES)
    logger.info("Manifests remapped to %s", REMOTE_TMP_EGS)

    ckpt_dir = REMOTE_CKPTS
    os.makedirs(f"{ckpt_dir}/samples", exist_ok=True)

    args = _build_args(egs_root=REMOTE_TMP_EGS, ckpt_dir=ckpt_dir, resume=resume)
    distrib.init(args)
    torch.manual_seed(args.seed)

    model = Demucs(**vars(args.demucs), sample_rate=args.sample_rate)
    logger.info("Demucs dns48: %.2f M parameters", sum(p.numel() for p in model.parameters()) / 1e6)
    model.cuda()

    length = model.valid_length(int(args.segment * args.sample_rate))
    stride = int(args.stride * args.sample_rate)
    kw = {"matching": args.dset.matching, "sample_rate": args.sample_rate}

    tr_dataset = NoisyCleanSet(args.dset.train, length=length, stride=stride, pad=args.pad, **kw)
    cv_dataset = NoisyCleanSet(args.dset.valid, **kw)
    tt_dataset = NoisyCleanSet(args.dset.test, **kw)
    logger.info("Dataset — train: %d  valid: %d  test: %d",
                len(tr_dataset), len(cv_dataset), len(tt_dataset))

    tr_loader = distrib.loader(tr_dataset, batch_size=args.batch_size, shuffle=True,
                               num_workers=args.num_workers)
    cv_loader = distrib.loader(cv_dataset, batch_size=1, num_workers=args.num_workers)
    tt_loader = distrib.loader(tt_dataset, batch_size=1, num_workers=args.num_workers)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, betas=(0.9, args.beta2))
    solver = Solver({"tr_loader": tr_loader, "cv_loader": cv_loader, "tt_loader": tt_loader},
                    model, optimizer, args)
    solver.train()

    ckpt_vol.commit()
    logger.info("Done. Checkpoints saved to Modal volume 'denoiser-ckpts'.")


# ── local entrypoint ──────────────────────────────────────────────────────────
@app.local_entrypoint()
def main(resume: bool = False):
    if not EGS_DIR.exists():
        print("ERROR: data/egs/finetune/ not found. Run prepare_finetune_manifests.py first.")
        return
    for split in ("tr", "cv", "tt"):
        for name in ("noisy.json", "clean.json"):
            if not (EGS_DIR / split / name).exists():
                print(f"ERROR: {EGS_DIR / split / name} not found.")
                return

    local_mixtures = str(MIXTURES_DIR)
    print(f"Launching fine-tuning on Modal A10G (resume={resume}) …")
    print("After training run:")
    print("  modal volume get denoiser-ckpts-v2 best.th checkpoints/best_v2.th")
    print("  modal volume get denoiser-ckpts-v2 history.json checkpoints/history_v2.json")

    train_model.remote(local_mixtures=local_mixtures, resume=resume)
