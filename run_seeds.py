"""
Train + evaluate one model over several seeds (the test split is scored once per seed, after training).

    python run_seeds.py --datasets CTSD --model full --tag full --hparams tuned_ctsd_full.json --seeds 0 1 2 --epochs 10
    python run_seeds.py --datasets CTSD --model baseline --tag baseline --hparams tuned_ctsd_baseline.json ...
    python run_seeds.py --datasets CTSD --model baseline --augmix --tag baseline_augmix ...

Outputs per seed: checkpoint_<dataset>_<tag>_seed<k>.pth, results_<dataset>_<tag>_seed<k>.csv (+ reports),
plus results_summary_<dataset>_<tag>.csv (mean/std). Use compare.py afterwards to compare tags.
"""
import argparse, os, subprocess, sys
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["CTSD"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--hparams", default=None)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--model", default="full", choices=["full", "baseline", "baseline_r34", "no_indf", "no_ctr", "no_smfh"])
    ap.add_argument("--augmix", action="store_true")
    ap.add_argument("--tag", default=None, help="Name for this model in output files (default: model name)")
    ap.add_argument("--image-size", type=int, default=64)
    ap.add_argument("--pretrained", action="store_true", help="Start from ImageNet weights (default: from scratch)")
    ap.add_argument("--ctsd-split", default="official", choices=["official", "official_dedup", "clean"])
    ap.add_argument("--tent", action="store_true", help="Also report TENT rows (optional; not used for fair comparison)")
    ap.add_argument("--no-full-train", action="store_true", help="Train on 85%% of train and keep the best-validation epoch (default: final runs use the full official train set, last epoch)")
    ap.add_argument("--corrupt-subset", type=int, default=2000)
    ap.add_argument("--corruption-suite", choices=["tiny", "standard", "legacy"], default=None,
                    help="default: tiny (Tiny-ImageNet-C, 64x64)")
    ap.add_argument("--corruption-res", type=int, default=None, help="default: same as --image-size (full strength)")
    ap.add_argument("--noise-types", nargs="+", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    # ---- pre-flight: fail in seconds, not after hours of training ----
    if a.hparams and not os.path.isfile(a.hparams):
        sys.exit(f"[ERROR] --hparams file '{a.hparams}' not found. Run tune.py first, or drop --hparams to use defaults.")
    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from src.corruptions import _load_imagecorruptions
        _load_imagecorruptions()
    except Exception as exc:
        sys.exit('[ERROR] Standard corruption package unusable: ' + repr(exc) + '\n        Fix with:  pip install imagecorruptions "setuptools<81"')
    import shutil
    free_gb = shutil.disk_usage('.').free / 1e9
    need_gb = 0.3 * len(a.seeds) + 0.5
    if free_gb < need_gb:
        sys.exit(f"[ERROR] Only {free_gb:.1f} GB free disk; need about {need_gb:.1f} GB for {len(a.seeds)} checkpoints.")
    print(f"[PRE-FLIGHT OK] hparams file, corruption package and {free_gb:.0f} GB free disk checked.")
    here = os.path.dirname(os.path.abspath(__file__))
    ds_tag = "_".join(d.lower() for d in a.datasets)
    tag = a.tag or (a.model + ("_augmix" if a.augmix else ""))
    frames = []
    for seed in a.seeds:
        ckpt = f"checkpoint_{ds_tag}_{tag}_seed{seed}.pth"
        csv = f"results_{ds_tag}_{tag}_seed{seed}.csv"
        common = ["--datasets", *a.datasets, "--batch-size", str(a.batch_size), "--num-workers", str(a.num_workers),
                  "--seed", str(seed), "--ctsd-split", a.ctsd_split, "--model", a.model,
                  "--image-size", str(a.image_size), "--checkpoint-path", ckpt]
        tr = [sys.executable, os.path.join(here, "train.py"), *common, "--epochs", str(a.epochs)]
        if a.hparams:
            tr += ["--hparams", a.hparams]
        if a.augmix:
            tr.append("--augmix")
        if a.pretrained:
            tr.append("--pretrained")
        if not a.no_full_train:
            tr.append("--full-train")
        subprocess.run(tr, check=True)
        ev = [sys.executable, os.path.join(here, "evaluate.py"), *common, "--output-csv", csv,
              "--corrupt-subset", str(a.corrupt_subset)]
        if a.corruption_suite is not None:
            ev += ["--corruption-suite", a.corruption_suite]
        if a.corruption_res is not None:
            ev += ["--corruption-res", str(a.corruption_res)]
        if a.tent:
            ev.append("--tent")
        if a.noise_types:
            ev += ["--noise-types", *a.noise_types]
        subprocess.run(ev, check=True)
        df = pd.read_csv(csv); df["Seed"] = seed; frames.append(df)
    alldf = pd.concat(frames)
    keys = ["Dataset", "Noise_Type", "Severity", "Adapted_TENT"]
    metrics = ["Testing_Accuracy", "F1_Macro", "F1_Weighted"]
    summ = alldf.groupby(keys)[metrics].agg(["mean", "std"]).round(4)
    summ.columns = ["_".join(c) for c in summ.columns]
    summ["n_seeds"] = len(a.seeds)
    out = a.out or f"results_summary_{ds_tag}_{tag}.csv"
    summ.reset_index().to_csv(out, index=False)
    print(f"\nSummary written to {out}. Compare models with: python compare.py --datasets {' '.join(a.datasets)} --tags {tag} ...")


if __name__ == "__main__":
    main()
