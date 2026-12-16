"""
Robustness benchmark for SG-NeRF-CTR and its baselines / ablations.

Protocol (identical for every model, so results are comparable):
  * Clean accuracy / macro-F1 on the FULL official test split.
  * 15 standard ImageNet-C corruptions x 5 severities (imagecorruptions package, applied at 224x224 then
    resized back to the model input size) on a fixed random subset of the test split (--corrupt-subset).
  * Every corruption row is reported WITHOUT test-time adaptation. With --tent, severity 4-5 rows are
    additionally reported WITH TENT (optional, not used for fair comparison). TENT adapts on held-out VALIDATION images with the same corruption
    (labels unused), then the untouched test images are scored.
  * CTSD: also reports clean accuracy with test images that duplicate a train image removed.

Writes the results CSV and a plain-language report next to it (<csv>_report.txt).
"""

import gc
import os
import sys
import time
import argparse
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import config
from src import datasets as ds_mod
from src.datasets import load_real_dataset_splits_tvt, UnifiedTrafficSignDataset, set_ctsd_split_mode
from src.corruptions import EnvironmentalCorruptions
from src.models import build_model, MODEL_VARIANTS
from src.adaptation import apply_tent_adaptation, snapshot_model_state, restore_model_state
from src.reporting import evaluation_report, CLEAN, CLEAN_DEDUP
from src.utils import (set_seed, evaluate_framework, load_checkpoint, safe_num_workers, find_safe_batch_size,
                       HeartbeatTracker, resource_summary, LowMemoryAbort, check_low_memory, check_free_disk)

TENT_ADAPT_IMAGES = 500   # validation images used for TENT adaptation per trial


def parse_args():
    parser = argparse.ArgumentParser(description="SG-NeRF-CTR Traffic Sign Robustness Benchmark Suite")
    parser.add_argument("--data-root", type=str, default=config.DATA_ROOT, help="Dataset root directory")
    parser.add_argument("--checkpoint-path", type=str, default=config.CHECKPOINT_PATH, help="Path to trained checkpoint")
    parser.add_argument("--output-csv", type=str, default=config.RESULTS_CSV_PATH, help="CSV destination for benchmark results")
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE, help="Batch size for evaluation")
    parser.add_argument("--datasets", nargs="+", default=config.DATASETS_TO_RUN, help="Datasets to evaluate: GTSRB, BTSD, CTSD")
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS, help="DataLoader CPU worker thread count")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED, help="Random seed (TENT order)")
    parser.add_argument("--model", choices=list(MODEL_VARIANTS), default="full", help="Must match the trained checkpoint")
    parser.add_argument("--image-size", type=int, default=config.IMAGE_SIZE[0], help="Must match training")
    parser.add_argument("--ctsd-split", choices=["official", "official_dedup", "clean"], default="official",
                        help="CTSD split (must match the one used for training)")
    parser.add_argument("--tent", action="store_true",
                        help="ALSO report TENT test-time adaptation at severity 4-5 (off by default: it is told the corruption type, so it is not comparable with published numbers)")
    parser.add_argument("--corrupt-subset", type=int, default=config.CORRUPT_SUBSET,
                        help="Max test images per dataset for the corruption benchmark (fixed seed; 0 = all)")
    parser.add_argument("--corruption-res", type=int, default=config.CORRUPTION_RES,
                        help="Resolution the standard corruptions are applied at (default = model input size, full strength; 224 = upsample-then-downscale, dilutes noise/blur/JPEG)")
    parser.add_argument("--corruption-suite", choices=["tiny", "standard", "legacy"], default=None,
                        help="tiny = Tiny-ImageNet-C, the published 64x64 version (default when --image-size is 64); "
                             "standard = ImageNet-C for 224x224 images (default otherwise); legacy = original hand-written suite")
    parser.add_argument("--noise-types", nargs="+", default=None, help="Subset of corruption names to run (default: all 15)")
    parser.add_argument("--no-auto-batch", action="store_true", help="Disable the GPU memory probe")
    parser.add_argument("--use-early-exit", action="store_true", default=False, help=argparse.SUPPRESS)
    return parser.parse_args()


def make_loader(paths, labels, args, num_workers, pin_mem, noise=None, severity=1, shuffle=False):
    ds = UnifiedTrafficSignDataset(
        file_paths=paths, labels=labels, noise_type=noise, severity=severity,
        image_size=config.IMAGE_SIZE, is_train=False
    )
    return ds, DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                          num_workers=num_workers, pin_memory=pin_mem)


def main():
    args = parse_args()
    print("\n" + "=" * 80)
    print(f"ROBUSTNESS BENCHMARK  |  model: {args.model}  |  checkpoint: {args.checkpoint_path}")
    print("=" * 80)

    set_seed(args.seed)
    config.print_device_info()
    check_free_disk(args.output_csv, 0.2)
    print(f"[INFO] {resource_summary()}")
    if args.corruption_suite is None:
        args.corruption_suite = "tiny" if args.image_size == 64 else "standard"
    if args.corruption_suite == "tiny" and args.image_size != 64:
        raise SystemExit("[ERROR] --corruption-suite tiny is only defined for 64x64 inputs; use --corruption-suite standard.")
    if args.corruption_suite in ("tiny", "standard"):      # fail NOW with a clear message, not after hours of training
        try:
            from src.corruptions import _load_imagecorruptions
            _load_imagecorruptions()
        except Exception as exc:                    # noqa: BLE001
            raise SystemExit('[ERROR] The standard corruption package is not usable: ' + repr(exc) +
                             '\n        Fix with:  pip install imagecorruptions "setuptools<81"')
    heartbeat = HeartbeatTracker(config.HEARTBEAT_INTERVAL_SEC)
    config.IMAGE_SIZE = (args.image_size, args.image_size)
    EnvironmentalCorruptions.suite = args.corruption_suite
    if args.corruption_res is None:
        args.corruption_res = args.image_size
    EnvironmentalCorruptions.base_res = args.corruption_res if args.corruption_res != args.image_size else None
    if args.corruption_suite == "tiny":
        EnvironmentalCorruptions.base_res = None
        print("[INFO] Corruption suite: Tiny-ImageNet-C (published 64x64 benchmark), applied at the model input size.")
    elif EnvironmentalCorruptions.base_res is None:
        print(f"[INFO] Corruption suite: {args.corruption_suite}, applied at the {args.image_size}x{args.image_size} model input size "
              "(harsher than ImageNet-C at 224).")
    else:
        print(f"[WARNING] Corruptions applied at {args.corruption_res}x{args.corruption_res} then resized to "
              f"{args.image_size}x{args.image_size}: noise/blur/JPEG are diluted (~3x weaker). Use --corruption-res {args.image_size}.")

    device = config.DEVICE
    pin_mem = config.PIN_MEMORY
    num_workers = safe_num_workers(args.num_workers)
    set_ctsd_split_mode(args.ctsd_split)

    noise_types = args.noise_types or (config.NOISE_TYPES if args.corruption_suite in ("tiny", "standard")
                                       else ["Gaussian", "Impulse", "Shot", "Snow", "Fog", "Frost", "Motion Blur",
                                             "Zoom Blur", "Defocus Blur", "Brightness", "Contrast", "Pixelate",
                                             "Elastic Transform", "JPEG Compression"])

    selected_datasets = [d.upper() for d in args.datasets]
    for d in selected_datasets:
        if d not in config.DATASET_SPECS:
            raise ValueError(f"Unknown dataset '{d}'. Supported options: {list(config.DATASET_SPECS.keys())}")

    test_splits, val_splits, num_classes_dict = {}, {}, {}
    ctsd_dups: set = set()
    print(f"\n[INFO] Loading evaluation splits from: '{args.data_root}' for datasets: {selected_datasets}...")
    for name in selected_datasets:
        _, _, va_p, va_l, te_p, te_l, n_cls = load_real_dataset_splits_tvt(name, args.data_root)
        test_splits[name], val_splits[name], num_classes_dict[name] = (te_p, te_l), (va_p, va_l), n_cls
        if name == "CTSD":
            ctsd_dups = set(ds_mod.CTSD_TEST_DUPLICATES)
        print(f"  - {name:<5}: Test Samples = {len(te_p)} | Classes = {n_cls}")

    model = build_model(args.model, num_classes_dict, pretrained=False).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    if not os.path.isfile(args.checkpoint_path):
        raise FileNotFoundError(f"Checkpoint '{args.checkpoint_path}' not found. Train first (benchmarking an "
                                "untrained model would produce meaningless numbers).")
    ckpt = load_checkpoint(args.checkpoint_path, model, device=device)
    meta = ckpt.get("meta", {})
    if meta.get("variant") not in (None, args.model):
        raise ValueError(f"Checkpoint was trained as '{meta['variant']}' but --model is '{args.model}'.")
    if meta.get("image_size") not in (None, args.image_size):
        raise ValueError(f"Checkpoint was trained at {meta['image_size']}px but --image-size is {args.image_size}.")

    if not args.no_auto_batch:
        args.batch_size = find_safe_batch_size(model, device, selected_datasets, args.batch_size, config.IMAGE_SIZE)

    clean_state = snapshot_model_state(model)
    results: List[Dict[str, Any]] = []
    rng = np.random.RandomState(0)          # fixed: every model/seed is scored on the same corruption subset

    def row(dataset, noise, sev, acc, f1m, f1w, lat, tent, n):
        return {"Dataset": dataset, "Noise_Type": noise, "Severity": sev, "Testing_Accuracy": round(acc, 4),
                "F1_Macro": round(f1m, 4), "F1_Weighted": round(f1w, 4), "Latency_ms": round(lat, 2),
                "Adapted_TENT": tent, "Eval_Samples": n, "Params_M": round(n_params / 1e6, 2),
                "Model": args.model, "Corruption_Res": args.corruption_res,
                "Corruption_Suite": args.corruption_suite}

    t_start = time.time()
    try:
        for task in selected_datasets:
            te_p, te_l = test_splits[task]
            print("\n" + "-" * 75 + f"\nEVALUATING {task}\n" + "-" * 75)

            # ---- 1. Clean (full test split) ----
            restore_model_state(model, clean_state, device)
            _, loader = make_loader(te_p, te_l, args, num_workers, pin_mem)
            acc, f1m, f1w, lat, _, _ = evaluate_framework(model, loader, device, task_name=task,
                                                          heartbeat=heartbeat, context=f"[{task}] clean test set")
            print(f"[{task}] Clean -> Acc {acc * 100:.2f}% | Macro-F1 {f1m:.4f} | {lat:.2f} ms/img")
            results.append(row(task, CLEAN, 0, acc, f1m, f1w, lat, False, len(te_p)))

            if task == "CTSD" and ctsd_dups and args.ctsd_split == "official":
                keep = [i for i, p in enumerate(te_p) if p not in ctsd_dups]
                _, loader = make_loader([te_p[i] for i in keep], [te_l[i] for i in keep], args, num_workers, pin_mem)
                acc_d, f1m_d, f1w_d, lat_d, _, _ = evaluate_framework(model, loader, device, task_name=task,
                                                                      heartbeat=heartbeat, context=f"[{task}] clean (dedup)")
                print(f"[{task}] Clean, {len(ctsd_dups)} train-duplicate test images removed -> Acc {acc_d * 100:.2f}%")
                results.append(row(task, CLEAN_DEDUP, 0, acc_d, f1m_d, f1w_d, lat_d, False, len(keep)))

            # ---- 2. Corruption benchmark on a fixed subset ----
            n_sub = len(te_p) if args.corrupt_subset in (0, None) else min(args.corrupt_subset, len(te_p))
            sub_idx = np.sort(rng.choice(len(te_p), n_sub, replace=False)) if n_sub < len(te_p) else np.arange(len(te_p))
            sub_p, sub_l = [te_p[i] for i in sub_idx], [te_l[i] for i in sub_idx]
            va_p, va_l = val_splits[task]
            n_ad = min(TENT_ADAPT_IMAGES, len(va_p))
            ad_idx = np.sort(np.random.RandomState(1).choice(len(va_p), n_ad, replace=False))
            ad_p, ad_l = [va_p[i] for i in ad_idx], [va_l[i] for i in ad_idx]
            print(f"[{task}] Corruption benchmark on {n_sub} test images x {len(noise_types)} corruptions x 5 severities")

            total = len(noise_types) * len(config.SEVERITY_LEVELS)
            done = 0
            ds_start = time.time()
            for noise in noise_types:
                for sev in config.SEVERITY_LEVELS:
                    restore_model_state(model, clean_state, device)
                    corr_ds, corr_loader = make_loader(sub_p, sub_l, args, num_workers, pin_mem, noise, sev)
                    ctx = f"[{task}] {noise} sev {sev} ({done + 1}/{total})"
                    acc, f1m, f1w, lat, _, _ = evaluate_framework(model, corr_loader, device, task_name=task,
                                                                  heartbeat=heartbeat, context=ctx)
                    results.append(row(task, noise, sev, acc, f1m, f1w, lat, False, n_sub))
                    msg = f"  {noise:<18} sev {sev}: {acc * 100:5.1f}%"

                    if sev >= config.TENT_SEVERITY_THRESHOLD and args.tent:
                        ad_ds, ad_loader = make_loader(ad_p, ad_l, args, num_workers, pin_mem, noise, sev, shuffle=True)
                        apply_tent_adaptation(model, ad_loader, device, task_name=task,
                                              steps=config.TENT_STEPS, lr=config.TENT_LR)
                        acc_t, f1m_t, f1w_t, lat_t, _, _ = evaluate_framework(model, corr_loader, device, task_name=task,
                                                                              heartbeat=heartbeat, context=ctx + " +TENT")
                        results.append(row(task, noise, sev, acc_t, f1m_t, f1w_t, lat_t, True, n_sub))
                        msg += f"  | with TENT {acc_t * 100:5.1f}%"
                        del ad_ds, ad_loader
                    restore_model_state(model, clean_state, device)

                    del corr_loader, corr_ds
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    done += 1
                    el = time.time() - t_start
                    ds_el = time.time() - ds_start
                    eta = ds_el / done * (total - done)
                    print(f"[PROGRESS] {msg.strip()}   [{done}/{total} done, {el / 60:.1f} min elapsed, ~{eta / 60:.0f} min left for {task}]", flush=True)
                    check_low_memory(config.LOW_RAM_GB)
    except LowMemoryAbort as exc:
        part = os.path.splitext(args.output_csv)[0] + "_PARTIAL.csv"
        pd.DataFrame(results).to_csv(part, index=False)
        print(f"\n[SAFETY STOP] {exc} Evaluation stopped cleanly to protect your computer.\n"
              f"  Results so far saved to '{part}'. Close other programs and re-run.")
        sys.exit(2)

    df = pd.DataFrame(results)
    df.to_csv(args.output_csv, index=False)
    report = evaluation_report(df, args.model)
    print("\n" + report)
    rpath = os.path.splitext(args.output_csv)[0] + "_report.txt"
    with open(rpath, "w", encoding="utf-8") as fh:
        fh.write(report + "\n")
    print(f"\n[SUCCESS] Results saved to '{args.output_csv}' and '{rpath}'.")


if __name__ == "__main__":
    main()
