"""
Independent multi-task training script for the SG-NeRF-CTR architecture.

SG-NeRF-CTR = Spatially-Gated Neural Radiance Field Invariance with
              Continuous-Topology Routing.

Trains concurrently across GTSRB, BTSD, and CTSD datasets using:
  - Implicit Neural Distortion Field (INDF) pre-processing
  - Coordinate-Guided Continuous Topological Router (CTR)
  - Spatially-Gated Multi-Frequency HyperNetwork (SMFH)
  - PyTorch Automatic Mixed Precision (AMP) via GradScaler
  - AugMix-style environmental noise regularisation
  - Cosine Annealing LR schedule
  - Periodic 5-minute heartbeat telemetry

The model forward signature is:
    model(rgb, hsv, sobel, task_name=...) -> (logits, routing_map, blend_weight)
Only `logits` is used for loss computation during training.
"""

import os
import json
import sys
import time
import argparse
from typing import Dict

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Add project root to path for local imports
PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config
from src.datasets import load_real_dataset_splits_tvt, UnifiedTrafficSignDataset, set_ctsd_split_mode
from src.models import build_model, MODEL_VARIANTS
from src.reporting import training_report
from src.utils import (set_seed, HeartbeatTracker, save_checkpoint, evaluate_framework,
                       is_oom, safe_num_workers, find_safe_batch_size, resource_summary,
                       LowMemoryAbort, check_low_memory, check_free_disk)


DEBUG_BATCHES = 0   # set via --debug-batches (smoke tests only)


def parse_args():
    parser = argparse.ArgumentParser(description="SG-NeRF-CTR Multi-Task Traffic Sign Training Engine")
    parser.add_argument("--data-root", type=str, default=config.DATA_ROOT, help="Root folder containing dataset subdirectories")
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS, help="Total training epochs")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Batch size per training worker")
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE, help="Initial AdamW learning rate")
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY, help="AdamW weight decay regularizer")
    parser.add_argument("--checkpoint-path", type=str, default=config.CHECKPOINT_PATH, help="Destination weights checkpoint path")
    parser.add_argument("--datasets", nargs="+", default=config.DATASETS_TO_RUN,
                        help="One or more datasets to train on (e.g., --datasets GTSRB or --datasets GTSRB BTSD). Options: GTSRB, BTSD, CTSD")
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS, help="DataLoader CPU worker thread count")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED, help="Random seed (init, shuffling, TENT order)")
    parser.add_argument("--model", choices=list(MODEL_VARIANTS), default="full",
                        help="full = SG-NeRF-CTR; baseline = plain ResNet-18 (same backbone/heads); no_indf/no_ctr/no_smfh = ablations")
    parser.add_argument("--augmix", action="store_true", help="Add AugMix augmentation (robust-training baseline; use with --model baseline)")
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE[0], help="Square input resolution (default 64)")
    parser.add_argument("--pretrained", action="store_true", help="Start from ImageNet weights (default: train from scratch, which is how most published results are obtained)")
    parser.add_argument("--full-train", action="store_true", help="Train on train+validation (the full official training set), no validation, keep the LAST epoch. Use for final runs after tuning/pilot.")
    parser.add_argument("--ctsd-split", choices=["official", "official_dedup", "clean"], default="official",
                        help="CTSD split: official (published TSRD split), official_dedup, or clean (own leakage-safe split)")
    parser.add_argument("--no-auto-batch", action="store_true", help="Disable the GPU memory probe that lowers the batch size if needed")
    parser.add_argument("--debug-batches", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--label-smoothing", type=float, default=config.LABEL_SMOOTHING, help="Cross-entropy label smoothing")
    parser.add_argument("--val-fraction", type=float, default=0.15, help="Fraction of train (grouped by track) held out for validation")
    parser.add_argument("--hparams", type=str, default=None, help="JSON file from tune.py; overrides lr/weight-decay/label-smoothing/batch-size")
    parser.add_argument("--results-json", type=str, default=None, help="Optional path to dump best validation metrics (used by tune.py)")
    args = parser.parse_args()
    if args.hparams:
        with open(args.hparams) as fh:
            hp = json.load(fh)
        for k in ("lr", "weight_decay", "label_smoothing", "batch_size"):
            if k in hp:
                setattr(args, k, hp[k])
        print(f"[INFO] Loaded tuned hyperparameters from {args.hparams}: {hp}")
    return args


def train_epoch(
    model: nn.Module,
    dataloaders: Dict[str, DataLoader],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    epoch: int,
    total_epochs: int,
    heartbeat: HeartbeatTracker
) -> float:
    """
    Executes one multi-task training epoch across all active dataset loaders.

    The SG-NeRF-CTR forward returns (logits, routing_map, blend_weight).
    routing_map and blend_weight are auxiliary outputs used for analysis;
    only logits contribute to the cross-entropy training loss here.
    """
    model.train()
    oom_skips = [0]
    nan_skips = [0]
    total_loss = 0.0
    total_samples = 0
    use_cuda = (device.type == "cuda")

    iters = {t: iter(l) for t, l in dataloaders.items()}
    lens = {t: len(l) for t, l in dataloaders.items()}
    schedule = []                       # interleave tasks so no dataset dominates the shared weights
    for i in range(max(lens.values())):
        for t in dataloaders:
            if i < lens[t]:
                schedule.append((t, i))

    if DEBUG_BATCHES:
        schedule = schedule[:DEBUG_BATCHES]
    for task_name, batch_idx in schedule:
        total_batches = lens[task_name]
        if batch_idx % 20 == 0:
            check_low_memory(config.LOW_RAM_GB)       # raises LowMemoryAbort -> clean stop with checkpoint
        rgb, hsv, sobel, labels = next(iters[task_name])
        if True:
            rgb   = rgb.to(device, non_blocking=True)
            hsv   = hsv.to(device, non_blocking=True)
            sobel = sobel.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            try:
                with torch.amp.autocast(device_type="cuda", enabled=use_cuda):
                    logits, _routing_map, _blend = model(rgb, hsv, sobel, task_name=task_name)
                    loss = criterion(logits, labels)

                if not torch.isfinite(loss):
                    nan_skips[0] += 1
                    print(f"[WARNING] Non-finite loss at epoch {epoch}, task {task_name}, batch {batch_idx + 1}: batch skipped ({nan_skips[0]} so far).")
                    optimizer.zero_grad(set_to_none=True)
                    if nan_skips[0] > 20:
                        raise RuntimeError("Loss keeps becoming NaN/inf: training has diverged. Lower --lr and retry.")
                    continue
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            except RuntimeError as exc:
                if not is_oom(exc):
                    raise
                # Rare mid-run spike: drop this batch, free memory, continue (logged, never silent)
                oom_skips[0] += 1
                print(f"[WARNING] Out of GPU memory at epoch {epoch}, task {task_name}, batch {batch_idx + 1}: batch skipped "
                      f"({oom_skips[0]} so far). Re-run with a smaller --batch-size if this repeats.")
                optimizer.zero_grad(set_to_none=True)
                del exc
                torch.cuda.empty_cache()
                if oom_skips[0] > 10:
                    raise RuntimeError("Repeated GPU out-of-memory errors; lower --batch-size.")
                continue

            batch_count = labels.size(0)
            total_loss += loss.item() * batch_count
            total_samples += batch_count

            heartbeat.check_heartbeat(
                context_msg=f"| Epoch {epoch}/{total_epochs} | Task: {task_name:<5} | Batch {batch_idx + 1}/{total_batches}"
            )
            if (batch_idx + 1) % config.LOG_INTERVAL_BATCHES == 0:
                print(
                    f"   -> Epoch {epoch:02d}/{total_epochs:02d} | Task: {task_name:<5} | "
                    f"Batch {batch_idx + 1:04d}/{total_batches:04d} | Batch Loss: {loss.item():.4f} | {resource_summary()}"
                )

    return total_loss / max(1, total_samples)


def main():
    global DEBUG_BATCHES
    args = parse_args()
    DEBUG_BATCHES = args.debug_batches

    print("\n" + "=" * 80)
    print("STARTING SG-NeRF-CTR MULTI-TASK TRAFFIC SIGN TRAINING ENGINE")
    print("=" * 80)

    # Initialize deterministic seeds
    set_seed(args.seed)
    config.IMAGE_SIZE = (args.image_size, args.image_size)
    print(f"[INFO] Model variant: {args.model} | AugMix: {args.augmix} | input {args.image_size}x{args.image_size} | "
          f"pretrained backbone: {args.pretrained} | full-train: {args.full_train}")
    config.print_device_info()

    device = config.DEVICE
    pin_mem = config.PIN_MEMORY
    num_workers = safe_num_workers(args.num_workers)
    set_ctsd_split_mode(args.ctsd_split)
    check_free_disk(args.checkpoint_path, config.MIN_FREE_DISK_GB)
    print(f"[INFO] {resource_summary()}")

    dataloaders_train: Dict[str, DataLoader] = {}
    dataloaders_val: Dict[str, DataLoader] = {}
    num_classes_dict: Dict[str, int] = {}

    # Normalize and validate selected datasets
    selected_datasets = [d.upper() for d in args.datasets]
    for d in selected_datasets:
        if d not in config.DATASET_SPECS:
            raise ValueError(f"Unknown dataset '{d}'. Supported options: {list(config.DATASET_SPECS.keys())}")

    print(f"\n[INFO] Initializing dataset splits from root: '{args.data_root}' for datasets: {selected_datasets}...")

    datasets_pending = {}
    for dataset_name in selected_datasets:
        tr_p, tr_l, va_p, va_l, te_p, te_l, n_cls = load_real_dataset_splits_tvt(
            dataset_name=dataset_name,
            data_root=args.data_root,
            val_fraction=args.val_fraction
        )
        num_classes_dict[dataset_name] = n_cls
        if args.full_train:
            tr_p, tr_l = tr_p + va_p, tr_l + va_l      # use the whole official train split, like published work

        train_ds = UnifiedTrafficSignDataset(
            tr_p, tr_l,
            image_size=config.IMAGE_SIZE,
            is_train=True,
            augmix=args.augmix
        )
        val_ds = UnifiedTrafficSignDataset(
            va_p, va_l,
            image_size=config.IMAGE_SIZE,
            is_train=False
        )

        datasets_pending[dataset_name] = (train_ds, val_ds)

        print(
            f"  • {dataset_name:<5}: Train Samples={len(tr_p):<5} | "
            f"Val Samples={len(va_p):<5} | (test held out: {len(te_p)}) | Classes={n_cls}"
        )

    # Instantiate SG-NeRF-CTR model
    model = build_model(args.model, num_classes_dict, pretrained=args.pretrained).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Parameters: {n_params / 1e6:.2f} M")

    # Fit the batch size to this GPU (no-op on CPU or with --no-auto-batch)
    batch_size = args.batch_size
    if not args.no_auto_batch:
        batch_size = find_safe_batch_size(model, device, selected_datasets, args.batch_size, config.IMAGE_SIZE)
    for name, (train_ds, val_ds) in datasets_pending.items():
        dataloaders_train[name] = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers,
                                             pin_memory=pin_mem, persistent_workers=False)
        dataloaders_val[name] = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                                           pin_memory=pin_mem, persistent_workers=False)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    heartbeat = HeartbeatTracker(interval_sec=config.HEARTBEAT_INTERVAL_SEC)
    start_time = time.time()
    best_val, best_epoch = -1.0, 0
    history = []
    meta = {"variant": args.model, "image_size": args.image_size, "pretrained": args.pretrained, "full_train": args.full_train,
            "augmix": args.augmix, "ctsd_split": args.ctsd_split, "params": n_params,
            "n_train": {k: len(v[0]) for k, v in datasets_pending.items()}}

    print(f"\n[INFO] Training SG-NeRF-CTR across {args.epochs} epochs with AMP & Cosine Annealing...")

    try:
        for epoch in range(1, args.epochs + 1):
            epoch_start = time.time()

            train_loss = train_epoch(
                model=model,
                dataloaders=dataloaders_train,
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler,
                device=device,
                epoch=epoch,
                total_epochs=args.epochs,
                heartbeat=heartbeat
            )

            scheduler.step()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            epoch_sec = time.time() - epoch_start
            current_lr = scheduler.get_last_lr()[0]

            print(
                f"[EPOCH COMPLETE] Epoch {epoch:02d}/{args.epochs:02d} | "
                f"Multi-Task Loss: {train_loss:.4f} | LR: {current_lr:.6f} | "
                f"Duration: {epoch_sec:.1f}s"
            )

            if args.full_train:
                history.append({"epoch": epoch, "train_loss": train_loss, "val": {}})
                # saved every epoch (overwritten), so an interrupted long run keeps its latest weights
                save_checkpoint(path=args.checkpoint_path, model=model, optimizer=optimizer, epoch=epoch,
                                metrics={"train_loss": train_loss}, meta=meta)
                continue

            # Validation (held-out slice of TRAIN; the test split is never touched here)
            val_accs = {}
            val_epoch = {}
            for t, vl in dataloaders_val.items():
                v_acc, v_f1m, _, _, _, _ = evaluate_framework(model, vl, device, task_name=t)
                val_accs[t] = v_acc
                val_epoch[t] = (v_acc, v_f1m)
                print(f"   [VAL] {t:<5} acc={v_acc * 100:.2f}% macroF1={v_f1m:.4f}")
            mean_val = sum(val_accs.values()) / len(val_accs)
            history.append({"epoch": epoch, "train_loss": train_loss, "val": val_epoch})
            if mean_val > best_val:
                best_val, best_epoch = mean_val, epoch
                save_checkpoint(path=args.checkpoint_path, model=model, optimizer=optimizer, epoch=epoch,
                                metrics={"train_loss": train_loss, "val_acc": mean_val}, meta=meta)
                print(f"   [BEST] new best mean val acc {mean_val * 100:.2f}% at epoch {epoch}")
    except LowMemoryAbort as exc:
        stop_path = os.path.splitext(args.checkpoint_path)[0] + "_stopped_low_memory.pth"
        save_checkpoint(path=stop_path, model=model, optimizer=optimizer, epoch=epoch,
                        metrics={"train_loss": None}, meta=meta)
        print(f"\n[SAFETY STOP] {exc} Training stopped cleanly to protect your computer.\n"
              f"  Latest weights saved to '{stop_path}'. Close other programs or lower --batch-size, then re-run.")
        sys.exit(2)

    total_duration_min = (time.time() - start_time) / 60.0
    print("\n" + "=" * 80)
    print(f"[SUCCESS] SG-NeRF-CTR Multi-Task Training Finished in {total_duration_min:.1f} minutes.")
    if best_val >= 0:
        print(f"[INFO] Best validation accuracy {best_val * 100:.2f}% at epoch {best_epoch}")
    report = training_report(history, num_classes_dict, args.label_smoothing, args.model + ("+augmix" if args.augmix else ""))
    print("\n" + report)
    report_path = os.path.splitext(args.checkpoint_path)[0] + "_training_report.txt"
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"[INFO] Training report saved to '{report_path}'")
    if args.results_json:
        with open(args.results_json, "w") as fh:
            json.dump({"best_val_acc": best_val, "best_epoch": best_epoch}, fh)
    print(f"[INFO] Best-val weights saved to: '{args.checkpoint_path}'")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
