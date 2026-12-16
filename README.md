# SG-NeRF-CTR: Spatially-Gated Neural Radiance Field Invariance with Continuous-Topology Routing

A modular, production-ready deep learning system designed for noise-resilient traffic sign classification across multiple benchmarks (**GTSRB**, **BTSD**, and **CTSD**) implementing the novel **SG-NeRF-CTR** architecture.

---

## 🌟 Key Architecture & Innovations

1. **Implicit Neural Distortion Field (INDF)**:
   - Evaluates random Fourier frequency encodings of 2D pixel coordinates $(x, y) \in [-1, 1]^2$.
   - A coordinate-based MLP estimates continuous atmospheric scattering, motion vectors, and high-frequency sensor noise.
   - Decouples and subtracts localized degradation prior to deep feature extraction with a learnable residual gate.

2. **Coordinate-Guided Continuous Topological Router (CTR)**:
   - Replaces rigid sequential depth and binary early exits with a soft, differentiable spatial routing gate ($\alpha \in [0, 1]$).
   - Dynamically routes localized feature patches: degraded patches undergo deep shape reconstruction via bottleneck micro-blocks with squeeze-and-excitation recalibration, while clean patches pass via lightweight identity bridges.

3. **Spatially-Gated Multi-Frequency HyperNetwork (SMFH)**:
   - A spatial frequency profiler analyzes low-frequency chromatic gradients versus high-frequency Sobel boundary textures.
   - Generates passband convolution filter weights on-the-fly, adapting frequency selectivity in real-time according to measured corruption profiles.

4. **Multi-Task ResNet-18 Feature Backbone**:
   - Smooth gradient propagation via Mish non-linearities.
   - Dedicated projection heads for **GTSRB** (43 classes), **BTSD** (62 classes), and **CTSD** (58 classes).

5. **Test-Time Adaptation (TENT)**:
   - Online entropy minimization over BatchNorm and LayerNorm parameters on corrupted test distributions without test-leakage.

6. **Corruption Benchmark (Tiny-ImageNet-C, the published 64x64 version of ImageNet-C)**:
   - 15 corruptions x 5 severities, with the official Tiny-ImageNet-C parameters (Hendrycks & Dietterich), applied directly at the 64x64 model input size. The standard ImageNet-C severities are tuned for 224x224 images and are much harsher at 64x64, so they are not used by default. Needs `pip install imagecorruptions "setuptools<81"` (a few helper routines).
   - Results are comparable with other work only if it uses the same corruption suite and image size; state "Tiny-ImageNet-C protocol, 64x64" in a paper. Motion blur and snow use a pure-Python motion blur instead of ImageMagick, with the same parameters.
   - `--corruption-suite standard` gives the 224x224 ImageNet-C severities applied at the model input size; with `--image-size` other than 64 this is the default.
   - The original hand-written suite is still available with `--corruption-suite legacy`.

---

## 📁 Directory Structure

```text
├── config.py                 # Global configurations, hyperparameters, and device setup
├── train.py                  # Multi-task / individual training pipeline with AMP & telemetry
├── evaluate.py               # Robustness benchmarking across 14 corruptions and baseline
├── tune.py                   # Validation-only hyperparameter grid search (multi-seed)
├── run_seeds.py              # Train + evaluate one model over several seeds (mean/std)
├── compare.py                # Side-by-side comparison table of models (+ optional published numbers)
├── published_reference_template.json  # Template for published numbers you verify yourself
├── data/                     # Localized dataset directory
│   ├── GTSRB/                # Train/, Test/, Train.csv, Test.csv (43 classes)
│   ├── BTSD/                 # BelgiumTSC_Training & BelgiumTSC_Testing (62 classes)
│   └── CTSD/                 # images/ & annotations.csv (58 classes)
└── src/
    ├── __init__.py           # Package interface
    ├── models.py             # INDF, CTR, SMFH, and SGNeRFCTR unified architecture
    ├── datasets.py           # Real dataset parsers & UnifiedTrafficSignDataset (RGB, HSV, Sobel)
    ├── corruptions.py        # 14 environmental corruptions & convolution filter kernels
    ├── adaptation.py         # TENT test-time adaptation and weight snapshot/restore
    └── utils.py              # Reproducibility seed, metrics calculation & heartbeat tracker
```

---

## 🧪 Data Splits & Evaluation Protocol

| Dataset | Train / Test source | Validation |
|---|---|---|
| GTSRB | Official `Train.csv` / `Test.csv` (sign ROI crop applied) | 15% of train, held out **by track** |
| BTSD  | Official `BelgiumTSC_Training` / `BelgiumTSC_Testing` | 15% of train, held out **by track** |
| CTSD  | **Official published TSRD/CTSD split** (4,170 train / 1,994 test), recovered from the row order of `annotations.csv` | 15% of train, held out by near-duplicate cluster |

- **Test is never used** for training, hyperparameter tuning, or checkpoint selection. Validation (carved out of train, grouped so no track/cluster is shared) does all of that.
- **Naming:** in this project `BTSD` is the cropped **BelgiumTSC** classification set (62 classes) and `CTSD` is the cropped Chinese **TSRD** set (58 classes). Compare with published *classification* accuracy only; detection results (mAP on full scenes) are a different task and are not comparable.
- **CTSD split (`--ctsd-split`, default `official`)**:
  - `official` - the published split (rows 0-4169 train, 4170+ test). Use this to compare with published results. 166 train images are missing from the dump (filename collisions), so train has 4,004 images; test has all 1,994. **Known caveat:** 222 of the 1,994 test images are byte-identical to a train image (a flaw of the dataset itself), which inflates accuracy slightly.
  - `official_dedup` - official split minus those 222 test images (1,772 test images). Report this alongside `official`.
  - `clean` - own leakage-safe split (dedup + near-duplicate clustering); not comparable to papers.
  - Pass the same `--ctsd-split` to `train.py`, `evaluate.py`, `tune.py` and `run_seeds.py`.
- **Fairness rules built into the pipeline:**
  - All models go through the same code: same splits, preprocessing, optimizer, epochs, seeds, and the same tuning grid (tune every model separately with the same budget).
  - Models: `full` (SG-NeRF-CTR), `baseline` (plain ResNet-18, same Mish backbone and heads), `baseline_r34` (plain ResNet-34: parameter count about equal to SG-NeRF-CTR, so any gain cannot be blamed on model size), `baseline --augmix` (robust-training baseline), and ablations `no_indf`, `no_ctr`, `no_smfh`.
  - Training is **from scratch by default** (no ImageNet weights), as in most published results; `--pretrained` is opt-in and must then be used for every model.
  - **Final runs (`run_seeds.py`) train on the full official training set** (train + validation) for a fixed number of epochs and keep the last epoch, exactly like published work. Validation (15% of train, held out by track) is used only in the pilot and tuning runs, to choose hyperparameters and the epoch count.
  - The test split is read once per seed, after training. Corruptions are seeded, and the same test subset is used for every model.
- **Input size:** 64x64 by default (`--image-size N`; use the same value for every model, and state it when comparing with papers that use 32/48).
- **Training augmentation** is small random affine only; none of the 14 benchmark corruptions are used in training.
- **TENT (test-time adaptation) is OFF by default and excluded from the comparison.** It is told the corruption type, which published numbers are not. Add `--tent` to `evaluate.py`/`run_seeds.py` to see it as a clearly-labelled optional extra.
- Corruptions are seeded per image, so benchmark runs are reproducible.
- Always evaluate with the same `--datasets` you trained with (the checkpoint contains one head per trained dataset).

**Memory safety:** on GPU, `train.py` and `evaluate.py` probe memory first and lower the batch size automatically if it would not fit (`--no-auto-batch` disables this); a rare out-of-memory batch during training/TENT is skipped with a warning, and evaluation splits the batch instead of crashing. Windows data-loader workers are capped at 2 to protect system RAM.

---

## 🚀 Quickstart (each dataset is run separately)

Run from the project folder. Every dataset has its own tuning, training, evaluation and comparison steps, with its own output files.

Notes:
- First time only: `pip install imagecorruptions "setuptools<81"` (standard corruptions).
- `--num-workers` defaults to 0 on CPU (multi-worker loading crashes on Windows).
- Corruption benchmark cost: 15 corruptions x 5 severities (Glass Blur is slow). `--corrupt-subset N` (default 2000 test images, fixed seed, identical for every model) bounds it; `--corruption-suite tiny` is the default at 64x64 (`standard` = ImageNet-C severities for 224x224; `--corruption-res 224` upsamples first, which dilutes noise/blur/JPEG and is slow); `--noise-types "Fog" "Snow"` runs only some corruptions; `--tent` adds the optional TENT rows.
- Tuning is the slowest step. If you must cut it, cut it identically for every model (same `--epochs`, same `--seeds`).
- Every `train.py` run prints and saves a plain-language training report (`<checkpoint>_training_report.txt`); every `evaluate.py` run saves `<csv>_report.txt`.
- Use identical settings (epochs, image size, seeds, pretrained or not, tuning budget) for every model you compare. Pass any extra flag (for example `--pretrained` or `--image-size 48`) to every command of every model.
- Always evaluate with the same `--datasets`, `--model`, `--image-size` and `--ctsd-split` that you trained with.
- For CTSD the evaluation also reports clean accuracy with the 222 test images that duplicate a training image removed.
- To put published numbers in the table, copy `published_reference_template.json` to `published_reference.json`, fill only numbers you verified (same split and metric), and add `--published published_reference.json` to `compare.py`.
- Optional: `--seed N`, `--lr`, `--weight-decay`, `--label-smoothing`, `--batch-size`, `--val-fraction` on `train.py`.

### GTSRB

```powershell
# 0. Pilot (recommended): quick 10-epoch check that the model learns (report should say STILL IMPROVING or CONVERGED, not NOT LEARNING or UNSTABLE)
python train.py --datasets GTSRB --epochs 10 --checkpoint-path pilot_gtsrb.pth

# 1. Tune EVERY model with the same grid and budget (validation only; the test split is never read)
python tune.py --datasets GTSRB --epochs 6 --model full         --out tuned_gtsrb_full.json
python tune.py --datasets GTSRB --epochs 6 --model baseline     --out tuned_gtsrb_baseline.json
python tune.py --datasets GTSRB --epochs 6 --model baseline_r34 --out tuned_gtsrb_baseline_r34.json
python tune.py --datasets GTSRB --epochs 6 --model baseline --augmix --out tuned_gtsrb_baseline_augmix.json

# 2. Final runs: full official train set, 3 seeds, test evaluated once per seed. Use 30 epochs (compare.py flags fewer than 30 as too short) and the same number for every model
python run_seeds.py --datasets GTSRB --model full         --tag full             --hparams tuned_gtsrb_full.json             --seeds 0 1 2 --epochs 30
python run_seeds.py --datasets GTSRB --model baseline     --tag baseline         --hparams tuned_gtsrb_baseline.json         --seeds 0 1 2 --epochs 30
python run_seeds.py --datasets GTSRB --model baseline_r34 --tag baseline_r34     --hparams tuned_gtsrb_baseline_r34.json     --seeds 0 1 2 --epochs 30
python run_seeds.py --datasets GTSRB --model baseline --augmix --tag baseline_augmix --hparams tuned_gtsrb_baseline_augmix.json --seeds 0 1 2 --epochs 30

# 3. Comparison table + plain-language verdict (compared with the plain ResNet-18 baseline)
python compare.py --datasets GTSRB --tags full baseline baseline_r34 baseline_augmix --reference baseline

# 4. (Optional) ablations: which module helps?
python run_seeds.py --datasets GTSRB --model no_indf --tag no_indf --hparams tuned_gtsrb_full.json --seeds 0 1 2 --epochs 30
python run_seeds.py --datasets GTSRB --model no_ctr  --tag no_ctr  --hparams tuned_gtsrb_full.json --seeds 0 1 2 --epochs 30
python run_seeds.py --datasets GTSRB --model no_smfh --tag no_smfh --hparams tuned_gtsrb_full.json --seeds 0 1 2 --epochs 30
python compare.py --datasets GTSRB --tags full no_indf no_ctr no_smfh --reference full
```

### BTSD

```powershell
# 0. Pilot (recommended): quick 10-epoch check that the model learns (report should say STILL IMPROVING or CONVERGED, not NOT LEARNING or UNSTABLE)
python train.py --datasets BTSD --epochs 10 --checkpoint-path pilot_btsd.pth

# 1. Tune EVERY model with the same grid and budget (validation only; the test split is never read)
python tune.py --datasets BTSD --epochs 6 --model full         --out tuned_btsd_full.json
python tune.py --datasets BTSD --epochs 6 --model baseline     --out tuned_btsd_baseline.json
python tune.py --datasets BTSD --epochs 6 --model baseline_r34 --out tuned_btsd_baseline_r34.json
python tune.py --datasets BTSD --epochs 6 --model baseline --augmix --out tuned_btsd_baseline_augmix.json

# 2. Final runs: full official train set, 3 seeds, test evaluated once per seed. Use 30 epochs (compare.py flags fewer than 30 as too short) and the same number for every model
python run_seeds.py --datasets BTSD --model full         --tag full             --hparams tuned_btsd_full.json             --seeds 0 1 2 --epochs 30
python run_seeds.py --datasets BTSD --model baseline     --tag baseline         --hparams tuned_btsd_baseline.json         --seeds 0 1 2 --epochs 30
python run_seeds.py --datasets BTSD --model baseline_r34 --tag baseline_r34     --hparams tuned_btsd_baseline_r34.json     --seeds 0 1 2 --epochs 30
python run_seeds.py --datasets BTSD --model baseline --augmix --tag baseline_augmix --hparams tuned_btsd_baseline_augmix.json --seeds 0 1 2 --epochs 30

# 3. Comparison table + plain-language verdict (compared with the plain ResNet-18 baseline)
python compare.py --datasets BTSD --tags full baseline baseline_r34 baseline_augmix --reference baseline

# 4. (Optional) ablations: which module helps?
python run_seeds.py --datasets BTSD --model no_indf --tag no_indf --hparams tuned_btsd_full.json --seeds 0 1 2 --epochs 30
python run_seeds.py --datasets BTSD --model no_ctr  --tag no_ctr  --hparams tuned_btsd_full.json --seeds 0 1 2 --epochs 30
python run_seeds.py --datasets BTSD --model no_smfh --tag no_smfh --hparams tuned_btsd_full.json --seeds 0 1 2 --epochs 30
python compare.py --datasets BTSD --tags full no_indf no_ctr no_smfh --reference full
```

### CTSD

```powershell
# 0. Pilot (recommended): quick 10-epoch check that the model learns (report should say STILL IMPROVING or CONVERGED, not NOT LEARNING or UNSTABLE)
python train.py --datasets CTSD --epochs 10 --checkpoint-path pilot_ctsd.pth

# 1. Tune EVERY model with the same grid and budget (validation only; the test split is never read)
python tune.py --datasets CTSD --epochs 6 --model full         --out tuned_ctsd_full.json
python tune.py --datasets CTSD --epochs 6 --model baseline     --out tuned_ctsd_baseline.json
python tune.py --datasets CTSD --epochs 6 --model baseline_r34 --out tuned_ctsd_baseline_r34.json
python tune.py --datasets CTSD --epochs 6 --model baseline --augmix --out tuned_ctsd_baseline_augmix.json

# 2. Final runs: full official train set, 3 seeds, test evaluated once per seed. Use 30 epochs (compare.py flags fewer than 30 as too short) and the same number for every model
python run_seeds.py --datasets CTSD --model full         --tag full             --hparams tuned_ctsd_full.json             --seeds 0 1 2 --epochs 30
python run_seeds.py --datasets CTSD --model baseline     --tag baseline         --hparams tuned_ctsd_baseline.json         --seeds 0 1 2 --epochs 30
python run_seeds.py --datasets CTSD --model baseline_r34 --tag baseline_r34     --hparams tuned_ctsd_baseline_r34.json     --seeds 0 1 2 --epochs 30
python run_seeds.py --datasets CTSD --model baseline --augmix --tag baseline_augmix --hparams tuned_ctsd_baseline_augmix.json --seeds 0 1 2 --epochs 30

# 3. Comparison table + plain-language verdict (compared with the plain ResNet-18 baseline)
python compare.py --datasets CTSD --tags full baseline baseline_r34 baseline_augmix --reference baseline

# 4. (Optional) ablations: which module helps?
python run_seeds.py --datasets CTSD --model no_indf --tag no_indf --hparams tuned_ctsd_full.json --seeds 0 1 2 --epochs 30
python run_seeds.py --datasets CTSD --model no_ctr  --tag no_ctr  --hparams tuned_ctsd_full.json --seeds 0 1 2 --epochs 30
python run_seeds.py --datasets CTSD --model no_smfh --tag no_smfh --hparams tuned_ctsd_full.json --seeds 0 1 2 --epochs 30
python compare.py --datasets CTSD --tags full no_indf no_ctr no_smfh --reference full
```

---

## 📊 Evaluation Outputs

- **Training report (plain language):** per-epoch validation accuracy, best epoch, and a verdict per dataset: NOT LEARNING / STILL IMPROVING (train longer) / CONVERGED / UNSTABLE, with notes on overfitting and weak rare classes.
- **Evaluation report (plain language):** clean accuracy and macro-F1, average accuracy under 15 corruptions (no adaptation), share of clean accuracy kept, severity-5 accuracy, easiest/hardest corruption, TENT effect, speed.
- **Results CSV:** one row per dataset/corruption/severity (plus optional TENT rows with `--tent`), number of images, parameters and model name.
- **Comparison table (`compare.py`):** models side by side with mean ± std over seeds, optional published numbers, and a verdict on whether any gain exceeds seed-to-seed noise.
- **Final summary (end of `compare.py`, also saved to `final_summary.txt`):** plain-language metrics per model, a description of the data and settings used, and a tick-box checklist (`[x]` pass, `[ ]` fail, `[?]` you must check) - enough seeds, enough epochs, identical settings, beats each baseline beyond seed noise, clean accuracy vs published numbers you entered - ending with a verdict per dataset: PASS / SLIGHTLY BETTER OR INCONCLUSIVE / NOT BETTER. Use `--main <tag>` to choose which model is being judged (default `full`).
