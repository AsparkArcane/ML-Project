"""
Configuration module for the SG-NeRF-CTR Noise-Robust Traffic Sign Classification Framework.
Optimized for NVIDIA CUDA acceleration with multi-task training across GTSRB, BTSD, and CTSD datasets.
"""

import os
import torch

# ==============================================================================
# 1. REPRODUCIBILITY & DEVICE CONFIGURATION
# ==============================================================================
RANDOM_SEED = 42

# Optimal compute device selection
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# cuDNN optimizations for RTX Tensor Cores
if DEVICE.type == "cuda":
    # benchmark=False: autotuning tries many algorithms with huge temporary workspaces (the
    # per-sample grouped conv in SMFH can spike VRAM) and re-tunes for every new batch shape.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Optimize CPU worker threading when dispatching to GPU
    torch.set_num_threads(min(8, os.cpu_count() or 4))
else:
    # CPU_THREADS env var lets you leave some cores free (e.g. $env:CPU_THREADS=6 in PowerShell)
    torch.set_num_threads(int(os.environ.get("CPU_THREADS", os.cpu_count() or 4)))

def print_device_info():
    """Logs compute device, GPU model, and memory statistics."""
    print(f"[INFO] Active Compute Device : {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"[INFO] GPU Model             : {torch.cuda.get_device_name(0)}")
        total_vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[INFO] VRAM Available        : {total_vram:.2f} GB")
        print(f"[INFO] cuDNN Benchmark Mode  : {torch.backends.cudnn.benchmark}")
    else:
        print(f"[INFO] CPU Thread Count      : {torch.get_num_threads()}")

# ==============================================================================
# 2. PATHS & DATASET SPECIFICATIONS
# ==============================================================================
DATA_ROOT = os.path.abspath(os.environ.get("DATA_ROOT", "./data"))

GTSRB_DIR = os.path.join(DATA_ROOT, "GTSRB")
BTSD_DIR = os.path.join(DATA_ROOT, "BTSD")
CTSD_DIR = os.path.join(DATA_ROOT, "CTSD")

# Dataset specifications: Class counts
DATASET_SPECS = {
    "GTSRB": 43,
    "BTSD": 62,
    "CTSD": 58
}

DATASETS_TO_RUN = ["GTSRB", "BTSD", "CTSD"]

# Model checkpoint & evaluation output artifacts
CHECKPOINT_PATH = os.path.abspath(os.environ.get("CHECKPOINT_PATH", "checkpoint_multitask.pth"))
RESULTS_CSV_PATH = os.path.abspath(os.environ.get("RESULTS_CSV_PATH", "novel_framework_corruption_results.csv"))

# ==============================================================================
# 3. IMAGE PREPROCESSING & FEATURE EXTRACTION
# ==============================================================================
IMAGE_SIZE = (64, 64)
CHANNELS_RGB = 3
CHANNELS_HSV = 3
CHANNELS_SOBEL = 1

# ==============================================================================
# 4. SG-NeRF-CTR NOVEL ARCHITECTURE HYPERPARAMETERS
# ==============================================================================
# Implicit Neural Distortion Field (INDF)
INDF_NUM_FREQS = 16        # Fourier positional encoding frequency bands
INDF_HIDDEN_DIM = 64       # Width of INDF coordinate MLP

# Continuous Topological Router (CTR)
CTR_CHANNELS = 64          # Channel width at router insertion point (after layer1)

# Spatially-Gated Multi-Frequency HyperNetwork (SMFH)
SMFH_FREQ_DESC_DIM = 128   # Frequency descriptor vector length
SMFH_HYPER_OUT_CH = 64     # Passband dynamic convolution channel depth

# ==============================================================================
# 5. TRAINING HYPERPARAMETERS
# ==============================================================================
BATCH_SIZE = 32
NUM_WORKERS = 2 if DEVICE.type == "cuda" else 0   # each Windows worker re-imports torch (~GBs of RAM)
PIN_MEMORY = (DEVICE.type == "cuda")
PERSISTENT_WORKERS = False   # persistent workers keep every loader's processes alive at once

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1
NUM_EPOCHS = 10
EARLY_EXIT_CONFIDENCE = 0.95

# ==============================================================================
# 6. TEST-TIME ADAPTATION (TENT) HYPERPARAMETERS
# ==============================================================================
TENT_LR = 1e-3
TENT_STEPS = 1
TENT_SEVERITY_THRESHOLD = 4  # Apply TENT adaptation on severe corruptions (severity >= 4)

# ==============================================================================
# 7. LOGGING & HEARTBEAT SETTINGS
# ==============================================================================
HEARTBEAT_INTERVAL_SEC = 300  # 5-minute periodic status logs
LOG_INTERVAL_BATCHES = 50     # batch progress line every N batches
LOW_RAM_GB = 1.0              # stop safely (checkpoint saved) if free system RAM drops below this
MIN_FREE_DISK_GB = 1.0        # refuse to start if less free disk than this (each checkpoint is ~250 MB)

# ==============================================================================
# 8. NOISE CORRUPTION BENCHMARK SUITE (14 CORRUPTIONS)
# ==============================================================================
# Standard ImageNet-C corruption names (Hendrycks & Dietterich, 2019), 15 types x 5 severities
NOISE_TYPES = [
    "Gaussian Noise", "Shot Noise", "Impulse Noise",
    "Defocus Blur", "Glass Blur", "Motion Blur", "Zoom Blur",
    "Snow", "Frost", "Fog", "Brightness",
    "Contrast", "Elastic Transform", "Pixelate", "JPEG Compression",
]
CORRUPTION_RES = None         # None = apply corruptions at the model input size (full strength). 224 = upsample->corrupt->downscale, which dilutes noise/blur/JPEG ~3x
CORRUPT_SUBSET = 2000         # max test images used for the corruption benchmark (fixed seed); clean uses all

SEVERITY_LEVELS = [1, 2, 3, 4, 5]
