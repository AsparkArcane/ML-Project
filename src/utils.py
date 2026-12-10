"""
Utilities module for the Unified Traffic Sign Classification System.
Provides seed management, heartbeat logging, metrics computation, and checkpoint handling.
"""

import os
import shutil
import time
import random
from typing import Tuple, List, Dict, Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix


def set_seed(seed: int = 42):
    """
    Sets global deterministic seeds across Python, NumPy, and PyTorch for full reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ram_status():
    """(this process GB, system free GB, system total GB), or None where it cannot be read."""
    try:
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes

            class MEMSTAT(ctypes.Structure):
                _fields_ = [("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

            ms = MEMSTAT(); ms.dwLength = ctypes.sizeof(ms)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
            k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            pmc = PMC(); pmc.cb = ctypes.sizeof(pmc)
            psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
            return pmc.WorkingSetSize / 1e9, ms.ullAvailPhys / 1e9, ms.ullTotalPhys / 1e9
        info = {}
        with open("/proc/meminfo") as fh:
            for line in fh:
                k, v = line.split(":")
                info[k] = float(v.split()[0]) * 1024
        rss = 0.0
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS"):
                    rss = float(line.split()[1]) * 1024
        return rss / 1e9, info["MemAvailable"] / 1e9, info["MemTotal"] / 1e9
    except Exception:
        return None


def resource_summary() -> str:
    """One-line RAM (and GPU memory) status for heartbeats."""
    parts = []
    r = ram_status()
    if r:
        parts.append(f"RAM: this run {r[0]:.1f} GB | free {r[1]:.1f} of {r[2]:.1f} GB")
    if torch.cuda.is_available():
        parts.append(f"GPU: {torch.cuda.memory_allocated() / 1e9:.1f} GB in use of "
                     f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    return " | ".join(parts)


class LowMemoryAbort(RuntimeError):
    """Raised when free system RAM falls below the safety threshold, so the run can stop cleanly."""


def check_low_memory(min_free_gb: float) -> None:
    r = ram_status()
    if r and r[1] < min_free_gb:
        raise LowMemoryAbort(f"Only {r[1]:.2f} GB of system RAM is free (limit {min_free_gb} GB).")


def check_free_disk(path: str, min_free_gb: float) -> None:
    folder = os.path.dirname(os.path.abspath(path)) or "."
    free = shutil.disk_usage(folder).free / 1e9
    if free < min_free_gb:
        raise RuntimeError(f"Only {free:.2f} GB of disk space free in '{folder}' (need >= {min_free_gb} GB for checkpoints).")
    print(f"[INFO] Free disk space: {free:.1f} GB")


class HeartbeatTracker:
    """
    Manages long-running task heartbeats and periodic ETA / progress updates.
    Default heartbeat interval is 300 seconds (5 minutes).
    """

    def __init__(self, interval_sec: int = 300):
        self.interval_sec = interval_sec
        self.start_time = time.time()
        self.last_heartbeat = self.start_time

    def check_heartbeat(self, context_msg: str = "") -> bool:
        """
        Emits a heartbeat message if 5 minutes have elapsed since the last check.
        Returns True if a heartbeat was emitted.
        """
        current_time = time.time()
        if current_time - self.last_heartbeat >= self.interval_sec:
            elapsed_min = (current_time - self.start_time) / 60.0
            print(f"[HEARTBEAT] Still executing... ({elapsed_min:.1f}m elapsed) {context_msg} | {resource_summary()}", flush=True)
            self.last_heartbeat = current_time
            return True
        return False

    def elapsed_minutes(self) -> float:
        return (time.time() - self.start_time) / 60.0


def is_oom(exc: BaseException) -> bool:
    """True for CUDA / CPU out-of-memory errors."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def safe_num_workers(requested: int) -> int:
    """Windows spawns a full Python+torch process per worker (~1 GB RAM each): cap at 2."""
    if os.name == "nt" and requested > 2:
        print(f"[WARNING] Capping --num-workers {requested} -> 2 on Windows to avoid exhausting system RAM.")
        return 2
    return max(0, requested)


def find_safe_batch_size(
    model: nn.Module,
    device: torch.device,
    task_names: List[str],
    start_batch_size: int,
    image_size: Tuple[int, int] = (64, 64),
    max_vram_fraction: float = 0.80,
) -> int:
    """
    Probes real forward+backward passes (the heaviest step: training / TENT) on the GPU, halving the batch
    size until it fits within `max_vram_fraction` of VRAM. CPU: returns the requested size unchanged.
    The probe runs on throw-away copies of the state, so the model weights are not altered.
    """
    if device.type != "cuda":
        return start_batch_size
    total = torch.cuda.get_device_properties(device).total_memory
    bs = max(2, int(start_batch_size))
    was_training = model.training
    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.eval()          # eval: BatchNorm running stats are not touched by the probe
    while True:
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            for t in task_names:
                rgb = torch.rand(bs, 3, *image_size, device=device)
                hsv = torch.rand(bs, 3, *image_size, device=device)
                sob = torch.rand(bs, 1, *image_size, device=device)
                with torch.amp.autocast(device_type="cuda"):
                    out = model(rgb, hsv, sob, task_name=t)[0]
                out.float().sum().backward()
                model.zero_grad(set_to_none=True)
                del rgb, hsv, sob, out
            peak = torch.cuda.max_memory_allocated(device)
            if peak > max_vram_fraction * total and bs > 2:
                raise torch.cuda.OutOfMemoryError("probe exceeded VRAM budget")
            break
        except Exception as exc:                     # noqa: BLE001
            if not is_oom(exc) or bs <= 2:
                raise
            model.zero_grad(set_to_none=True)
            bs = max(2, bs // 2)
    model.load_state_dict(state)
    model.train(was_training)
    torch.cuda.empty_cache()
    if bs != start_batch_size:
        print(f"[WARNING] Batch size reduced {start_batch_size} -> {bs} to fit GPU memory "
              f"(<= {int(max_vram_fraction * 100)}% of {total / 1e9:.1f} GB VRAM).")
    else:
        print(f"[INFO] GPU memory probe OK at batch size {bs}.")
    return bs


def _forward_logits_safe(model, rgb, hsv, sobel, task_name, use_cuda, use_early_exit):
    """Forward pass that splits the batch in two (exactly equivalent in eval mode) if the GPU runs out of memory."""
    try:
        with torch.amp.autocast(device_type="cuda", enabled=use_cuda):
            return model(rgb, hsv, sobel, task_name=task_name, eval_early_exit=use_early_exit)[0]
    except Exception as exc:                          # noqa: BLE001
        if not is_oom(exc) or rgb.size(0) < 2:
            raise
        torch.cuda.empty_cache()
        h = rgb.size(0) // 2
        a = _forward_logits_safe(model, rgb[:h], hsv[:h], sobel[:h], task_name, use_cuda, use_early_exit)
        b = _forward_logits_safe(model, rgb[h:], hsv[h:], sobel[h:], task_name, use_cuda, use_early_exit)
        return torch.cat([a, b], dim=0)


def evaluate_framework(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    task_name: str = "GTSRB",
    use_early_exit: bool = False,
    heartbeat: Optional["HeartbeatTracker"] = None,
    context: str = ""
) -> Tuple[float, float, float, float, np.ndarray, np.ndarray]:
    """
    Computes performance metrics: accuracy, macro-F1, weighted-F1, and per-sample latency.
    Employs Automatic Mixed Precision (AMP) and CUDA synchronization for accurate timing.

    Returns:
        acc: Classification accuracy in [0.0, 1.0]
        f1_macro: Macro-averaged F1 score
        f1_weighted: Weighted-averaged F1 score
        avg_latency_ms: Average inference latency in milliseconds per image
        all_preds: 1D numpy array of predicted class indices
        all_labels: 1D numpy array of ground truth labels
    """
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []
    latencies: List[float] = []

    use_cuda = (device.type == "cuda")

    with torch.no_grad():
        for b_idx, (rgb, hsv, sobel, labels) in enumerate(dataloader):
            if heartbeat is not None:
                heartbeat.check_heartbeat(f"{context} | evaluating batch {b_idx + 1}/{len(dataloader)}")
            rgb = rgb.to(device, non_blocking=True)
            hsv = hsv.to(device, non_blocking=True)
            sobel = sobel.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if use_cuda:
                torch.cuda.synchronize()
            start_t = time.perf_counter()

            logits = _forward_logits_safe(model, rgb, hsv, sobel, task_name, use_cuda, use_early_exit)

            if use_cuda:
                torch.cuda.synchronize()
            end_t = time.perf_counter()

            batch_size = max(1, rgb.size(0))
            batch_latency_ms = (end_t - start_t) * 1000.0 / batch_size
            latencies.append(batch_latency_ms)

            _, preds = torch.max(logits, dim=1)
            all_preds.extend(preds.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    if len(all_labels) == 0:
        return 0.0, 0.0, 0.0, 0.0, np.array([]), np.array([])

    acc = float(accuracy_score(all_labels, all_preds))
    f1_m = float(f1_score(all_labels, all_preds, average="macro", zero_division=0))
    f1_w = float(f1_score(all_labels, all_preds, average="weighted", zero_division=0))
    avg_latency = float(np.mean(latencies)) if latencies else 0.0

    return acc, f1_m, f1_w, avg_latency, np.array(all_preds), np.array(all_labels)


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    metrics: Optional[Dict[str, Any]] = None,
    meta: Optional[Dict[str, Any]] = None
):
    """Saves model weights, optimizer state, and training metadata to disk."""
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "num_classes_dict": getattr(model, "num_classes_dict", None),
        "optimizer_state_dict": optimizer.state_dict() if optimizer else None,
        "metrics": metrics or {},
        "meta": meta or {}
    }
    tmp_path = path + ".tmp"                # write-then-rename: a crash or full disk never leaves a half-written checkpoint
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)
    print(f"[CHECKPOINT] Model saved successfully to '{path}'.")


def load_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    device: Optional[torch.device] = None
) -> Dict[str, Any]:
    """Loads weights and training state from checkpoint file."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Checkpoint file not found: '{path}'")

    map_location = device if device else torch.device("cpu")
    checkpoint = torch.load(path, map_location=map_location)
    model.load_state_dict(checkpoint["model_state_dict"])

    if optimizer and checkpoint.get("optimizer_state_dict"):
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    print(f"[CHECKPOINT] Loaded checkpoint from '{path}' (Epoch {checkpoint.get('epoch', 0)}).")
    return checkpoint

