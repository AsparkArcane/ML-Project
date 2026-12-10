"""
Hyperparameter search for SG-NeRF-CTR or a baseline. Selection uses ONLY the validation split
(held out from train, grouped by sign/track); the test split is never read here.
Give every model you compare the SAME grid and budget (same --epochs and --seeds).

    python tune.py --datasets CTSD --epochs 6 --model full     --out tuned_ctsd_full.json
    python tune.py --datasets CTSD --epochs 6 --model baseline --out tuned_ctsd_baseline.json
"""
import argparse, itertools, json, os, subprocess, sys, tempfile

GRID = {
    "lr": [3e-4, 1e-3],
    "weight_decay": [1e-4, 1e-2],
    "label_smoothing": [0.0, 0.1],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["CTSD"])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1], help="Seeds averaged per config")
    ap.add_argument("--model", default="full", choices=["full", "baseline", "baseline_r34", "no_indf", "no_ctr", "no_smfh"])
    ap.add_argument("--augmix", action="store_true")
    ap.add_argument("--image-size", type=int, default=64)
    ap.add_argument("--pretrained", action="store_true", help="Start from ImageNet weights (default: from scratch)")
    ap.add_argument("--ctsd-split", default="official", choices=["official", "official_dedup", "clean"])
    ap.add_argument("--out", default="tuned_hparams.json")
    a = ap.parse_args()

    best, log = None, []
    here = os.path.dirname(os.path.abspath(__file__))
    for lr, wd, ls in itertools.product(GRID["lr"], GRID["weight_decay"], GRID["label_smoothing"]):
        vals = []
        for seed in a.seeds:
            with tempfile.TemporaryDirectory() as tmp:
                res = os.path.join(tmp, "r.json")
                cmd = [sys.executable, os.path.join(here, "train.py"), "--datasets", *a.datasets,
                       "--epochs", str(a.epochs), "--batch-size", str(a.batch_size),
                       "--num-workers", str(a.num_workers), "--lr", str(lr), "--weight-decay", str(wd),
                       "--label-smoothing", str(ls), "--seed", str(seed), "--ctsd-split", a.ctsd_split,
                       "--model", a.model, "--image-size", str(a.image_size),
                       "--checkpoint-path", os.path.join(tmp, "c.pth"), "--results-json", res]
                if a.augmix:
                    cmd.append("--augmix")
                if a.pretrained:
                    cmd.append("--pretrained")
                print(f"\n[TUNE] model={a.model} lr={lr} wd={wd} ls={ls} seed={seed}", flush=True)
                subprocess.run(cmd, check=True)
                vals.append(json.load(open(res))["best_val_acc"])
        rec = {"lr": lr, "weight_decay": wd, "label_smoothing": ls, "batch_size": a.batch_size,
               "best_val_acc": sum(vals) / len(vals), "val_acc_per_seed": vals}
        log.append(rec)
        print(f"[TUNE] -> mean val acc {rec['best_val_acc'] * 100:.2f}%", flush=True)
        if best is None or rec["best_val_acc"] > best["best_val_acc"]:
            best = rec
    json.dump(best, open(a.out, "w"), indent=2)
    json.dump(log, open(a.out.replace(".json", "_log.json"), "w"), indent=2)
    print(f"\n[TUNE] best for '{a.model}': lr={best['lr']} wd={best['weight_decay']} ls={best['label_smoothing']} "
          f"(val acc {best['best_val_acc'] * 100:.2f}%)\nSaved to {a.out}")


if __name__ == "__main__":
    main()
