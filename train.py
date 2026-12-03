#!/usr/bin/env python3
"""Train the HS8 full-adapter model, with optional azimuth-channel reordering.

The supplied seed 42/43/44 weights were trained with --channel-reorder off.
This entry point shares its model, data reader and evaluation code with test.py.
"""
from __future__ import annotations

import argparse
import csv
import datetime
from functools import partial
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from test import (
    HS8Dataset, METRIC_NAMES, SAM2FPN8, build_loss_fn, collect_split_pairs,
    read_mask, read_tif, seed_worker, set_seed, validate,
)

THRESHOLD = 0.5
RELAX_RADIUS = 4
LOSS_SETTINGS = dict(tversky_alpha=0.3, tversky_beta=0.7,
                     bce_weight=0.3, tversky_weight=0.7, dice_weight=0)
METRIC_KEYS = ("loss", "bce", "tversky") + tuple(METRIC_NAMES)


def augment_image_mask(img, mask, *, channel_reorder=False):
    """Original spatial augmentation; optionally permute the azimuth channels.

    Each spatial draw is identical for the two configurations. Reordering only
    follows horizontal/vertical flips and quarter turns. Affine padding is zero.
    """
    if random.random() < 0.25:
        img, mask = np.flip(img, axis=2), np.flip(mask, axis=1)
        if channel_reorder:
            img = img[[0, 7, 6, 5, 4, 3, 2, 1]]
    if random.random() < 0.25:
        img, mask = np.flip(img, axis=1), np.flip(mask, axis=0)
        if channel_reorder:
            img = img[[4, 3, 2, 1, 0, 7, 6, 5]]

    do_affine, scale, tx, ty = False, 1.0, 0.0, 0.0
    if random.random() < 0.5:
        scale, do_affine = random.uniform(0.8, 1.2), True
    if random.random() < 0.5:
        k = random.randint(0, 3)
        if k:
            img = np.rot90(img, k=k, axes=(1, 2))
            mask = np.rot90(mask, k=k, axes=(0, 1))
            if channel_reorder:
                permutations = {
                    1: [2, 3, 4, 5, 6, 7, 0, 1],
                    2: [4, 5, 6, 7, 0, 1, 2, 3],
                    3: [6, 7, 0, 1, 2, 3, 4, 5],
                }
                img = img[permutations[k]]
    if random.random() < 0.5:
        _, h, w = img.shape
        tx = random.uniform(-32, 32) * 2.0 / max(w, 1)
        ty = random.uniform(-32, 32) * 2.0 / max(h, 1)
        do_affine = True
    if do_affine:
        image_t = torch.from_numpy(np.ascontiguousarray(img)).float().unsqueeze(0)
        label_t = torch.from_numpy(np.ascontiguousarray(mask)).float()[None, None]
        inv_scale = 1.0 / max(scale, 1e-6)
        # Preserve the original arithmetic, including the signed zero rotation.
        angle = -math.radians(0.0)
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        theta = torch.tensor([
            [inv_scale * cos_a, -inv_scale * sin_a, tx],
            [inv_scale * sin_a, inv_scale * cos_a, ty],
        ], dtype=torch.float32).unsqueeze(0)
        grid = F.affine_grid(theta, size=image_t.size(), align_corners=False)
        img = F.grid_sample(image_t, grid, mode="bilinear", padding_mode="zeros",
                            align_corners=False).squeeze(0).numpy().astype(np.float32)
        mask = F.grid_sample(label_t, grid, mode="nearest", padding_mode="zeros",
                             align_corners=False)[0, 0].numpy().astype(np.float32)
    return np.ascontiguousarray(img), np.ascontiguousarray(mask)


def train_one_epoch(model, loader, optimizer, loss_fn, bce_fn, tversky_fn,
                    device, epoch, epochs):
    model.train()
    loss_sum = bce_sum = tversky_sum = 0.0
    tp = fp = fn = 0.0
    progress = tqdm(loader, desc=f"Train [{epoch}/{epochs}]", leave=False)
    for batch in progress:
        x = batch["image"].to(device, dtype=torch.float32)
        y = batch["mask"].to(device, dtype=torch.float32)
        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda"):
            logits = model(x)
            loss = loss_fn(logits, y)
            batch_bce = bce_fn(logits, y).item()
            batch_tversky = tversky_fn(logits, y).item()
        pred = (torch.sigmoid(logits.detach().float()) > THRESHOLD).float()
        tp += (pred * y).sum().item()
        fp += (pred * (1 - y)).sum().item()
        fn += ((1 - pred) * y).sum().item()
        loss.backward()
        optimizer.step()
        loss_sum += loss.item()
        bce_sum += batch_bce
        tversky_sum += batch_tversky
        progress.set_postfix(loss=f"{loss.item():.4f}")
    count = len(loader)
    return {"loss": loss_sum / count, "bce": bce_sum / count,
            "tversky": tversky_sum / count, "iou": tp / (tp + fp + fn + 1e-6)}


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def evaluate(model, loader, loss_fn, bce, tversky, device, epoch, epochs, *, full):
    values = validate(model, loader, loss_fn, bce, tversky, device, epoch, epochs,
                      threshold=THRESHOLD, relax_radius=RELAX_RADIUS,
                      compute_centerline=full)
    if len(values) != len(METRIC_KEYS):
        raise RuntimeError("Unexpected evaluation result format")
    return dict(zip(METRIC_KEYS, map(float, values)))


def run_seed(args, seed, train_pairs, val_pairs, pretrained_sha):
    out = args.output_dir / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    set_seed(seed)
    device = torch.device(args.device)
    reorder = args.channel_reorder == "on"
    generator = torch.Generator().manual_seed(seed)
    train_dataset = HS8Dataset(
        train_pairs, augment=True, mask_dilate=0, channel_reorder=reorder,
        augment_fn=partial(augment_image_mask, channel_reorder=reorder),
    )
    val_dataset = HS8Dataset(val_pairs, augment=False, mask_dilate=0,
                            cache_centerline_gt=True)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=device.type == "cuda", worker_init_fn=seed_worker,
        generator=generator)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, persistent_workers=args.num_workers > 0,
        pin_memory=device.type == "cuda", worker_init_fn=seed_worker, generator=generator)
    model = SAM2FPN8(
        sam2_ckpt=args.pretrained, in_channels=8, freeze_trunk=True, use_adapter=True,
        inner_channels=256, num_classes=1, use_azimuth_branch=True, azimuth_dim=32,
        azimuth_blocks=1, azimuth_temperature=1.0, azimuth_use_opposite=False,
        azimuth_alpha_init=0.0,
    ).to(device=device, dtype=torch.float32)
    loss_fn, bce, tversky, _ = build_loss_fn(**LOSS_SETTINGS)
    metadata = {
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "seed": seed, "channel_reorder": reorder,
        "experiment_configuration": "8-4" if reorder else "8-2",
        "data_root": str(args.data_root), "pretrained": str(args.pretrained),
        "pretrained_sha256": pretrained_sha, "output_dir": str(out),
        "epochs": args.epochs, "batch_size": args.batch_size,
        "num_workers": args.num_workers, "learning_rate": args.lr,
        "optimizer": "AdamW", "weight_decay": 1e-4,
        "scheduler": "CosineAnnealingLR", "scheduler_T_max": args.epochs,
        "scheduler_eta_min": 1e-6, "warmup_epochs": 0,
        "training_precision": "BF16 autocast on CUDA; FP32 on CPU",
        "evaluation_precision": "FP32; autocast and TF32 disabled",
        "checkpoint_selection": "highest validation-set global pixel IoU",
        "threshold": THRESHOLD, "mask_dilate": 0, "loss": LOSS_SETTINGS,
        "freeze_trunk": True, "full_adapter": True, "adapter_bottleneck": 32,
        "azimuth_use_opposite": False,
        "train_sample_count": len(train_pairs), "val_sample_count": len(val_pairs),
        "train_stems": [p[2] for p in train_pairs],
        "val_stems": [p[2] for p in val_pairs],
        "torch_version": torch.__version__, "python_version": sys.version,
        "device": str(device), "smoke_test": args.smoke_test,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "source_sha256": {name: file_sha256(Path(__file__).with_name(name))
                          for name in ("train.py", "test.py")},
        "initialization_note": (
            "The standalone Hiera constructor omits unused SAM2 components. "
            "This changes random-number consumption relative to the original full-SAM2 "
            "constructor, so identical seeds do not guarantee identical historical "
            "training trajectories. The supplied historical weights are unchanged."
        ),
    }
    for split in ("train", "val"):
        metadata[f"{split}_stems_sha256"] = hashlib.sha256(
            "\n".join(metadata[f"{split}_stems"]).encode()).hexdigest()
    save_json(out / "run_config.json", metadata)
    print(f"Seed {seed}: channel_reorder={reorder}, train={len(train_pairs)}, "
          f"val={len(val_pairs)}, output={out}", flush=True)
    # Retained from the source training protocol (also updates the new BN buffers).
    with torch.no_grad():
        dummy = torch.randn(1, 8, 256, 256).to(device)
        dummy_output = model(dummy)
        if dummy_output.shape != (1, 1, 256, 256):
            raise RuntimeError(f"Unexpected model output shape: {dummy_output.shape}")
    del dummy, dummy_output
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                                   lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6)
    best_iou, best_epoch = -1.0, 0
    fields = ["epoch", "lr", "train_loss", "train_bce", "train_tversky", "train_iou"]
    fields += [f"val_{name}" for name in METRIC_KEYS] + ["full_metrics_computed"]
    with (out / "metrics_log.csv").open("w", newline="", encoding="utf-8") as log:
        writer = csv.DictWriter(log, fieldnames=fields)
        writer.writeheader()
        for epoch in range(1, args.epochs + 1):
            train_stats = train_one_epoch(model, train_loader, optimizer, loss_fn, bce,
                                          tversky, device, epoch, args.epochs)
            full_metrics = epoch % 5 == 0 or epoch == args.epochs
            val_stats = evaluate(model, val_loader, loss_fn, bce, tversky, device,
                                 epoch, args.epochs, full=full_metrics)
            if val_stats["iou"] > best_iou and not full_metrics:
                full_stats = evaluate(model, val_loader, loss_fn, bce, tversky, device,
                                      epoch, args.epochs, full=True)
                for key in METRIC_NAMES[4:]:
                    val_stats[key] = full_stats[key]
                full_metrics = True
            row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
                   **{f"train_{k}": v for k, v in train_stats.items()},
                   **{f"val_{k}": v for k, v in val_stats.items()},
                   "full_metrics_computed": full_metrics}
            writer.writerow(row)
            log.flush()
            scheduler.step()
            if val_stats["iou"] > best_iou:
                best_iou, best_epoch = val_stats["iou"], epoch
                torch.save(model.state_dict(), out / "best.pth")
                save_json(out / "best_metadata.json", {
                    "seed": seed, "epoch": best_epoch, "channel_reorder": reorder,
                    "experiment_configuration": metadata["experiment_configuration"],
                    "selection_split": "val", "selection_metric": "iou",
                    "validation": val_stats, "smoke_test": args.smoke_test,
                })
            print(f"Epoch {epoch}/{args.epochs}: train IoU={train_stats['iou']:.6f}, "
                  f"val IoU={val_stats['iou']:.6f}, best={best_iou:.6f} "
                  f"(epoch {best_epoch})", flush=True)
    model.load_state_dict(torch.load(out / "best.pth", map_location=device,
                                     weights_only=True), strict=True)
    final_val = evaluate(model, val_loader, loss_fn, bce, tversky, device,
                         best_epoch, args.epochs, full=True)
    final_val.update(sample_count=len(val_pairs), best_epoch=best_epoch)
    result = {"seed": seed, "channel_reorder": reorder, "val": final_val,
              "elapsed_seconds": time.monotonic() - start, "smoke_test": args.smoke_test}
    save_json(out / "final_validation.json", result)
    print(f"Saved {out / 'best.pth'}", flush=True)
    del model, optimizer, scheduler, train_loader, val_loader, train_dataset, val_dataset
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="ShuRoad-DEM-release, its dataset folder, its extraction parent, or legacy data1012 root")
    parser.add_argument("--pretrained", type=Path,
                        default=Path(__file__).resolve().parent / "weights" / "sam2_hiera_large.pt",
                        help="Official SAM2 Hiera-Large checkpoint (bundled by default)")
    parser.add_argument("--output-dir", type=Path, default=Path("runs"),
                        help="New seed subdirectories will be created here")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, help="Train one seed (default: 42)")
    seeds.add_argument("--seeds", type=int, nargs="+", help="Train seeds sequentially")
    parser.add_argument("--channel-reorder", choices=("off", "on"), default="on",
                        help="Azimuth-channel permutation following training flips/rotations")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--smoke-test", action="store_true",
                        help="One epoch on one batch per split; labels output as a smoke test")
    args = parser.parse_args()
    args.seeds = args.seeds or [42 if args.seed is None else args.seed]
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct")
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0 or args.lr <= 0:
        parser.error("epochs/batch-size/lr must be positive; num-workers must be nonnegative")
    if any(seed < 0 or seed >= 2**32 for seed in args.seeds):
        parser.error("Seeds must lie in [0, 2**32)")
    args.data_root = args.data_root.expanduser().resolve()
    args.pretrained = args.pretrained.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    if not args.pretrained.is_file():
        parser.error(f"Pretrained checkpoint does not exist: {args.pretrained}")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("This training protocol supports cpu or cuda devices")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu for an explicit CPU run")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if device.type == "cuda" and not torch.cuda.is_bf16_supported():
        parser.error("Training uses BF16; select a BF16-capable CUDA device")
    for seed in args.seeds:
        if (args.output_dir / f"seed{seed}").exists():
            parser.error(f"Output already exists; choose a new directory: {args.output_dir / f'seed{seed}'}")
    if args.smoke_test:
        args.epochs = 1
    return args


def main():
    args = parse_args()
    train_pairs = collect_split_pairs(args.data_root, "train")
    val_pairs = collect_split_pairs(args.data_root, "val")
    if args.smoke_test:
        train_pairs, val_pairs = train_pairs[:args.batch_size], val_pairs[:args.batch_size]
    for pairs in (train_pairs, val_pairs):
        image, mask = read_tif(pairs[0][0]), read_mask(pairs[0][1])
        if image.ndim != 3 or image.shape[0] != 8 or image.shape[1:] != mask.shape:
            raise ValueError(f"Expected paired [8,H,W] image and [H,W] mask: {pairs[0][2]}")
    pretrained_sha = file_sha256(args.pretrained)
    results = [run_seed(args, seed, train_pairs, val_pairs, pretrained_sha) for seed in args.seeds]
    print("Finished:", json.dumps([{ "seed": r["seed"], "val_iou": r["val"]["iou"],
                                    "channel_reorder": r["channel_reorder"] }
                                  for r in results]), flush=True)


if __name__ == "__main__":
    main()