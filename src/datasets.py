"""
Dataset management module for the Unified Traffic Sign Classification System.
Provides loaders for GTSRB (43 classes), BTSD (62 classes), and CTSD (58 classes)
without synthetic modulo hacks or stand-in splits, and provides the UnifiedTrafficSignDataset
class for multi-modal feature extraction (RGB, HSV, Sobel edge).
"""

import os
import random
from typing import List, Tuple, Dict, Any, Optional

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split

from .corruptions import EnvironmentalCorruptions

# DataLoader workers x OpenCV's own thread pool explodes thread/RAM use; keep cv2 single-threaded.
cv2.setNumThreads(0)


# Maps absolute image path -> (x1, y1, x2, y2) sign bounding box. Filled by the loaders and
# copied into each UnifiedTrafficSignDataset (so it survives DataLoader worker spawning).
_ROI_REGISTRY: Dict[str, Tuple[int, int, int, int]] = {}


# Maps image path -> near-duplicate cluster id (CTSD only); used for leakage-safe grouping.
_GROUP_REGISTRY: Dict[str, int] = {}
CTSD_SIM_THRESHOLD = 0.92   # cosine similarity of 24x24 grey sign crops above which two same-class images are one cluster


def _ctsd_similarity_clusters(paths: List[str], labels: List[int], threshold: float = CTSD_SIM_THRESHOLD) -> List[int]:
    """
    Union-find clustering of visually near-identical images within each class. CTSD has no track IDs
    and contains consecutive video frames, so whole clusters must stay on one side of every split.
    """
    feats = []
    for p in paths:
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        b = _ROI_REGISTRY.get(p)
        if b is not None:
            crop = im[max(0, b[1]):b[3] + 1, max(0, b[0]):b[2] + 1]
            if crop.size > 0:
                im = crop
        f = cv2.resize(im, (24, 24), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        f -= f.mean()
        feats.append(f / (np.linalg.norm(f) + 1e-6))
    feats = np.stack(feats)
    labels_arr = np.asarray(labels)
    parent = list(range(len(paths)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for lab in np.unique(labels_arr):
        idx = np.where(labels_arr == lab)[0]
        sim = feats[idx] @ feats[idx].T
        ii, jj = np.where(np.triu(sim >= threshold, k=1))
        for a, b in zip(ii, jj):
            ra, rb = find(int(idx[a])), find(int(idx[b]))
            if ra != rb:
                parent[ra] = rb
    return [find(i) for i in range(len(paths))]


# CTSD test images that are byte-identical to a train image (filled when the official split is loaded)
CTSD_TEST_DUPLICATES: set = set()


def _augmix_u8(img: np.ndarray, severity: int = 3, width: int = 3, depth: int = -1, alpha: float = 1.0) -> np.ndarray:
    """
    AugMix (Hendrycks et al., 2020) augmentation on a uint8 HxWx3 image, using operations that are
    disjoint from the ImageNet-C test corruptions. (Augmentation only: no Jensen-Shannon consistency loss.)
    """
    from PIL import ImageOps
    h, w = img.shape[:2]
    lvl = severity / 10.0

    def op_apply(pil: Image.Image, name: str) -> Image.Image:
        sign = random.choice([-1, 1])
        if name == "autocontrast":
            return ImageOps.autocontrast(pil)
        if name == "equalize":
            return ImageOps.equalize(pil)
        if name == "posterize":
            return ImageOps.posterize(pil, 4 - int(severity * 4 / 10))
        if name == "solarize":
            return ImageOps.solarize(pil, 256 - int(lvl * 256))
        if name == "rotate":
            return pil.rotate(sign * lvl * 30, resample=Image.BILINEAR)
        if name == "shear_x":
            return pil.transform((w, h), Image.AFFINE, (1, sign * lvl * 0.3, 0, 0, 1, 0), resample=Image.BILINEAR)
        if name == "shear_y":
            return pil.transform((w, h), Image.AFFINE, (1, 0, 0, sign * lvl * 0.3, 1, 0), resample=Image.BILINEAR)
        if name == "translate_x":
            return pil.transform((w, h), Image.AFFINE, (1, 0, sign * lvl * w / 3, 0, 1, 0), resample=Image.BILINEAR)
        return pil.transform((w, h), Image.AFFINE, (1, 0, 0, 0, 1, sign * lvl * h / 3), resample=Image.BILINEAR)

    names = ["autocontrast", "equalize", "posterize", "solarize", "rotate",
             "shear_x", "shear_y", "translate_x", "translate_y"]
    ws = np.random.dirichlet([alpha] * width).astype(np.float32)
    m = np.float32(np.random.beta(alpha, alpha))
    mix = np.zeros_like(img, dtype=np.float32)
    for i in range(width):
        pil = Image.fromarray(img)
        for _ in range(depth if depth > 0 else random.randint(1, 3)):
            pil = op_apply(pil, random.choice(names))
        mix += ws[i] * np.asarray(pil, dtype=np.float32)
    return np.clip((1 - m) * img.astype(np.float32) + m * mix, 0, 255).astype(np.uint8)


def _resolve_dataset_directory(dataset_name: str, data_root: str) -> str:
    """
    Locates the dataset directory under data_root or falls back to local workspace.
    """
    candidates = [
        os.path.join(data_root, dataset_name),
        os.path.join(data_root, dataset_name.upper()),
        os.path.join(data_root, dataset_name.lower()),
        os.path.join(".", dataset_name),
        os.path.join(".", dataset_name.upper()),
        os.path.join(".", dataset_name.lower()),
        os.path.join(os.path.dirname(os.path.abspath(data_root)), dataset_name),
    ]

    for candidate in candidates:
        if os.path.isdir(candidate):
            return os.path.abspath(candidate)

    searched = "\n  - ".join(candidates)
    raise FileNotFoundError(
        f"Could not locate dataset '{dataset_name}'. Searched paths:\n  - {searched}"
    )


def _load_gtsrb_splits(gtsrb_dir: str) -> Tuple[List[str], List[int], List[str], List[int], int]:
    """
    Parses GTSRB dataset splits using Train.csv and Test.csv or directory scanning.
    Expected class count: 43.
    """
    train_csv = os.path.join(gtsrb_dir, "Train.csv")
    test_csv = os.path.join(gtsrb_dir, "Test.csv")

    tr_paths: List[str] = []
    tr_labels: List[int] = []
    te_paths: List[str] = []
    te_labels: List[int] = []

    if os.path.isfile(train_csv) and os.path.isfile(test_csv):
        train_df = pd.read_csv(train_csv)
        test_df = pd.read_csv(test_csv)

        # Find Path and ClassId columns case-insensitively
        def get_col(df, target_names):
            for col in df.columns:
                if col.strip().lower() in target_names:
                    return col
            raise KeyError(f"None of {target_names} found in columns: {df.columns.tolist()}")

        tr_path_col = get_col(train_df, ["path", "filepath", "filename"])
        tr_class_col = get_col(train_df, ["classid", "class_id", "category", "label"])
        te_path_col = get_col(test_df, ["path", "filepath", "filename"])
        te_class_col = get_col(test_df, ["classid", "class_id", "category", "label"])

        roi_cols = ["Roi.X1", "Roi.Y1", "Roi.X2", "Roi.Y2"]
        has_roi = all(c in train_df.columns for c in roi_cols)

        # Parse training samples
        for _, row in train_df.iterrows():
            rel_p = str(row[tr_path_col]).replace("\\", "/")
            full_p = os.path.abspath(os.path.join(gtsrb_dir, rel_p))
            if os.path.isfile(full_p):
                tr_paths.append(full_p)
                tr_labels.append(int(row[tr_class_col]))
                if has_roi:
                    _ROI_REGISTRY[full_p] = tuple(int(row[c]) for c in roi_cols)

        # Parse testing samples
        for _, row in test_df.iterrows():
            rel_p = str(row[te_path_col]).replace("\\", "/")
            full_p = os.path.abspath(os.path.join(gtsrb_dir, rel_p))
            if os.path.isfile(full_p):
                te_paths.append(full_p)
                te_labels.append(int(row[te_class_col]))
                if all(c in test_df.columns for c in roi_cols):
                    _ROI_REGISTRY[full_p] = tuple(int(row[c]) for c in roi_cols)

    # Fallback to directory scanning if CSVs were incomplete or absent
    if len(tr_paths) == 0:
        train_dir = os.path.join(gtsrb_dir, "Train")
        if os.path.isdir(train_dir):
            for entry in sorted(os.listdir(train_dir)):
                class_dir = os.path.join(train_dir, entry)
                if os.path.isdir(class_dir):
                    try:
                        cid = int(entry)
                    except ValueError:
                        continue
                    for fname in sorted(os.listdir(class_dir)):
                        if fname.lower().endswith(('.ppm', '.png', '.jpg', '.jpeg')):
                            tr_paths.append(os.path.abspath(os.path.join(class_dir, fname)))
                            tr_labels.append(cid)

    if len(te_paths) == 0:
        test_dir = os.path.join(gtsrb_dir, "Test")
        if os.path.isdir(test_dir):
            for fname in sorted(os.listdir(test_dir)):
                if fname.lower().endswith(('.ppm', '.png', '.jpg', '.jpeg')):
                    te_paths.append(os.path.abspath(os.path.join(test_dir, fname)))
                    te_labels.append(0)
        if te_paths:
            raise RuntimeError("GTSRB Test.csv with ClassId labels is required; refusing to assign "
                               "placeholder label 0 to every test image.")

    num_classes = 43
    return tr_paths, tr_labels, te_paths, te_labels, num_classes


def _scan_btsd_folder(folder_path: str) -> Tuple[List[str], List[int]]:
    """
    Scans a BTSD split folder (BelgiumTSC_Training or BelgiumTSC_Testing).
    Handles both direct class subdirectories (00000..00061) or nested Training/Testing folders.
    """
    if not os.path.isdir(folder_path):
        return [], []

    # Check if there is an inner Training or Testing subdirectory
    inner_train = os.path.join(folder_path, "Training")
    inner_test = os.path.join(folder_path, "Testing")
    if os.path.isdir(inner_train):
        root_to_scan = inner_train
    elif os.path.isdir(inner_test):
        root_to_scan = inner_test
    else:
        root_to_scan = folder_path

    paths: List[str] = []
    labels: List[int] = []
    valid_exts = ('.ppm', '.png', '.jpg', '.jpeg', '.bmp')

    for entry in sorted(os.listdir(root_to_scan)):
        class_dir = os.path.join(root_to_scan, entry)
        if os.path.isdir(class_dir):
            try:
                class_id = int(entry)
            except ValueError:
                continue

            for fname in sorted(os.listdir(class_dir)):
                if fname.lower().endswith(valid_exts):
                    paths.append(os.path.abspath(os.path.join(class_dir, fname)))
                    labels.append(class_id)

    return paths, labels


def _load_btsd_splits(btsd_dir: str) -> Tuple[List[str], List[int], List[str], List[int], int]:
    """
    Parses BTSD dataset splits by scanning BelgiumTSC_Training and BelgiumTSC_Testing folders.
    Class IDs correspond to folder numbers 00000..00061 (62 classes).
    """
    train_dir = os.path.join(btsd_dir, "BelgiumTSC_Training")
    test_dir = os.path.join(btsd_dir, "BelgiumTSC_Testing")

    if not os.path.isdir(train_dir):
        # Look for alternative folder naming
        for d in os.listdir(btsd_dir):
            if "training" in d.lower():
                train_dir = os.path.join(btsd_dir, d)
                break

    if not os.path.isdir(test_dir):
        for d in os.listdir(btsd_dir):
            if "testing" in d.lower() or "test" in d.lower():
                test_dir = os.path.join(btsd_dir, d)
                break

    tr_paths, tr_labels = _scan_btsd_folder(train_dir)
    te_paths, te_labels = _scan_btsd_folder(test_dir)

    if len(tr_paths) == 0:
        raise FileNotFoundError(f"No BTSD training images found in: {train_dir}")
    if len(te_paths) == 0:
        raise FileNotFoundError(f"No BTSD testing images found in: {test_dir}")

    num_classes = 62
    return tr_paths, tr_labels, te_paths, te_labels, num_classes


def _split_train_test(
    paths: List[str],
    labels: List[int],
    test_size: float = 0.20,
    seed: int = 42
) -> Tuple[List[str], List[str], List[int], List[int]]:
    """
    Splits dataset into train and test splits deterministically.
    Prefers stratified splitting; falls back to random splitting if class counts are too low.
    """
    try:
        from sklearn.model_selection import train_test_split
        try:
            return train_test_split(paths, labels, test_size=test_size, random_state=seed, stratify=labels)
        except ValueError:
            return train_test_split(paths, labels, test_size=test_size, random_state=seed)
    except ImportError:
        rng = random.Random(seed)
        combined = list(zip(paths, labels))
        rng.shuffle(combined)
        split_idx = int(len(combined) * (1.0 - test_size))
        train_pairs = combined[:split_idx]
        test_pairs = combined[split_idx:]
        return (
            [p for p, _ in train_pairs],
            [p for p, _ in test_pairs],
            [l for _, l in train_pairs],
            [l for _, l in test_pairs]
        )


# CTSD split mode:
#   "official"       - the published TSRD/CTSD split encoded in annotations.csv (rows 0..4169 = train,
#                      rows 4170.. = test). Use this to compare against published numbers.
#   "official_dedup" - official split, but test images whose exact bytes also appear in train are removed.
#   "clean"          - own leakage-safe split (dedup + near-duplicate clustering); NOT comparable to papers.
CTSD_SPLIT_MODE = "official"
CTSD_OFFICIAL_TRAIN_ROWS = 4170      # published TSRD split: 4170 train / 1994 test (6164 images)
CTSD_OFFICIAL_TOTAL_ROWS = 6164


def set_ctsd_split_mode(mode: str) -> None:
    global CTSD_SPLIT_MODE
    mode = mode.strip().lower()
    if mode not in ("official", "official_dedup", "clean"):
        raise ValueError("CTSD split mode must be official, official_dedup or clean")
    CTSD_SPLIT_MODE = mode


def _md5(path: str) -> str:
    import hashlib
    with open(path, "rb") as fh:
        return hashlib.md5(fh.read()).hexdigest()


def _ctsd_cluster_groups(paths: List[str], labels: List[int]) -> None:
    """Fills _GROUP_REGISTRY: near-duplicate clusters, merged with variants sharing a source sequence number."""
    import re
    cluster = _ctsd_similarity_clusters(paths, labels)
    uf: Dict[int, int] = {int(c): int(c) for c in cluster}

    def find(x: int) -> int:
        while uf[x] != x:
            uf[x] = uf[uf[x]]
            x = uf[x]
        return x

    def seq_of(pth: str) -> str:
        parts = re.sub(r"_j$", "", os.path.splitext(os.path.basename(pth))[0]).split("_")
        return parts[1] if len(parts) == 2 else parts[2] if len(parts) > 2 else parts[0]

    first_of_key: Dict[Tuple[int, str], int] = {}
    for pth, lab, c in zip(paths, labels, cluster):
        key = (lab, seq_of(pth))
        if key in first_of_key:
            uf[find(int(c))] = find(first_of_key[key])
        else:
            first_of_key[key] = int(c)
    for pth, c in zip(paths, cluster):
        _GROUP_REGISTRY[pth] = find(int(c))


def _load_ctsd_splits(ctsd_dir: str) -> Tuple[List[str], List[int], List[str], List[int], int]:
    """
    Parses CTSD (= TSRD, 58 classes) from annotations.csv + images/.
    See CTSD_SPLIT_MODE for the split used. Expected class count: 58 (classes 0..57).
    """
    annotations_csv = os.path.join(ctsd_dir, "annotations.csv")
    if not os.path.isfile(annotations_csv):
        raise FileNotFoundError(f"CTSD annotations.csv not found at: {annotations_csv}")

    images_dir = os.path.join(ctsd_dir, "images")
    if not os.path.isdir(images_dir):
        images_dir = ctsd_dir

    df = pd.read_csv(annotations_csv)

    def get_col(candidates):
        for col in df.columns:
            if col.strip().lower() in candidates:
                return col
        raise KeyError(f"None of {candidates} found in CTSD annotations columns: {df.columns.tolist()}")

    file_col = get_col(["file_name", "filename", "path", "image", "image_name"])
    class_col = get_col(["category", "classid", "class_id", "label", "class"])
    has_size = {"width", "height"} <= set(df.columns)
    has_box = {"x1", "y1", "x2", "y2"} <= set(df.columns)

    # Each row is matched to its image file. 166 filenames occur in both the train and the test part of
    # the CSV but only one file exists on disk; the row whose width/height matches the file owns it,
    # the other row's image is not in the dump and is dropped.
    rows: List[Tuple[int, str, int]] = []          # (csv row index, path, label)
    claimed = set()
    for ridx, row in enumerate(df.itertuples(index=False)):
        fname = os.path.basename(str(getattr(row, file_col)).strip().replace("\\", "/"))
        cand = [os.path.join(images_dir, fname), os.path.join(ctsd_dir, fname)]
        path = next((os.path.abspath(c) for c in cand if os.path.isfile(c)), None)
        if path is None or path in claimed:
            continue
        if has_size:
            with Image.open(path) as im:
                if im.size != (int(row.width), int(row.height)):
                    continue
        claimed.add(path)
        rows.append((ridx, path, int(getattr(row, class_col))))
        if has_box:
            _ROI_REGISTRY[path] = (int(row.x1), int(row.y1), int(row.x2), int(row.y2))

    if not rows:
        raise FileNotFoundError(f"Could not match any CTSD images from annotations in: {ctsd_dir}")

    mode = CTSD_SPLIT_MODE
    if mode != "clean" and len(df) != CTSD_OFFICIAL_TOTAL_ROWS:
        print(f"[WARNING] annotations.csv has {len(df)} rows (expected {CTSD_OFFICIAL_TOTAL_ROWS}); "
              f"cannot recover the official split, using the 'clean' split instead.")
        mode = "clean"

    if mode in ("official", "official_dedup"):
        tr = [(p, l) for r, p, l in rows if r < CTSD_OFFICIAL_TRAIN_ROWS]
        te = [(p, l) for r, p, l in rows if r >= CTSD_OFFICIAL_TRAIN_ROWS]
        train_hashes = {_md5(p) for p, _ in tr}
        te_dup = [p for p, _ in te if _md5(p) in train_hashes]
        CTSD_TEST_DUPLICATES.clear()
        CTSD_TEST_DUPLICATES.update(te_dup)
        print(f"[INFO] CTSD official split: train={len(tr)} test={len(te)} "
              f"(published 4170/1994; 166 train images are missing from the dump). "
              f"{len(te_dup)} of {len(te)} test images are byte-identical to a train image.")
        if mode == "official_dedup":
            dup = set(te_dup)
            te = [(p, l) for p, l in te if p not in dup]
            print(f"[INFO] CTSD official_dedup: removed {len(dup)} test images also present in train -> test={len(te)}")
        tr_paths, tr_labels = [p for p, _ in tr], [l for _, l in tr]
        te_paths, te_labels = [p for p, _ in te], [l for _, l in te]
        # Clusters over TRAIN only, used to carve a leakage-safe validation set out of train
        _ctsd_cluster_groups(tr_paths, tr_labels)
        return tr_paths, tr_labels, te_paths, te_labels, 58

    # ---- "clean" mode: dedup by content, cluster near-duplicates, per-class cluster-wise 80/20 ----
    seen_hash = set()
    u_paths: List[str] = []
    u_labels: List[int] = []
    for _, pth, lab in rows:
        digest = _md5(pth)
        if digest in seen_hash:
            continue
        seen_hash.add(digest)
        u_paths.append(pth)
        u_labels.append(lab)
    _ctsd_cluster_groups(u_paths, u_labels)

    by_class: Dict[int, Dict[int, List[str]]] = {}
    for pth, lab in zip(u_paths, u_labels):
        by_class.setdefault(lab, {}).setdefault(_GROUP_REGISTRY[pth], []).append(pth)

    tr_paths, tr_labels, te_paths, te_labels = [], [], [], []
    rng = random.Random(42)
    for lab, clusters in by_class.items():
        glist = list(clusters.values())
        rng.shuffle(glist)
        total = sum(len(g) for g in glist)
        target = int(round(0.20 * total)) if len(glist) >= 2 else 0
        n_te = 0
        for g in glist:
            if n_te < target and n_te + len(g) <= 1.5 * target + 1 and (total - n_te - len(g)) > 0:
                te_paths.extend(g); te_labels.extend([lab] * len(g)); n_te += len(g)
            else:
                tr_paths.extend(g); tr_labels.extend([lab] * len(g))
    print(f"[INFO] CTSD clean split: {len(rows)} files -> {len(seen_hash)} unique images "
          f"(train={len(tr_paths)}, test={len(te_paths)})")
    return tr_paths, tr_labels, te_paths, te_labels, 58


def _group_key(dataset_name: str, path: str, label: int) -> Tuple[int, str]:
    """Identifies the physical sign / track a sample belongs to, so frames of one sign never straddle splits."""
    import re
    stem = os.path.splitext(os.path.basename(path))[0]
    if dataset_name == "GTSRB":          # 00020_00005_00012 -> class_track_frame
        parts = stem.split("_")
        return label, parts[1] if len(parts) >= 3 else stem
    if dataset_name == "BTSD":           # 01153_00002 -> track_frame
        return label, stem.split("_")[0]
    if path in _GROUP_REGISTRY:                   # CTSD: near-duplicate cluster id
        return label, f"{_GROUP_REGISTRY[path]:08d}"
    parts = re.sub(r"_j$", "", stem).split("_")
    return label, parts[1] if len(parts) == 2 else parts[2] if len(parts) > 2 else parts[0]


def load_real_dataset_splits_tvt(
    dataset_name: str = "GTSRB",
    data_root: str = "./data",
    val_fraction: float = 0.15,
):
    """
    Train / validation / test splits. The test split is exactly the one from
    load_real_dataset_splits(); validation is carved out of TRAIN only, grouped by
    sign/track (per class, the last `val_fraction` of groups) so no track appears in both.
    Use validation for model selection and hyperparameter tuning; touch test only for final reporting.

    Returns: tr_paths, tr_labels, va_paths, va_labels, te_paths, te_labels, num_classes
    """
    name = dataset_name.strip().upper()
    tr_p, tr_l, te_p, te_l, n_cls = load_real_dataset_splits(name, data_root)

    groups: Dict[Tuple[int, str], List[str]] = {}
    for pth, lab in zip(tr_p, tr_l):
        groups.setdefault(_group_key(name, pth, lab), []).append(pth)
    by_class: Dict[int, List[Tuple[str, List[str]]]] = {}
    for (lab, key), items in groups.items():
        by_class.setdefault(lab, []).append((key, items))

    new_tr_p, new_tr_l, va_p, va_l = [], [], [], []
    for lab, glist in by_class.items():
        glist.sort(key=lambda g: g[0])
        n_val = max(1, int(round(val_fraction * len(glist)))) if len(glist) >= 3 else 0
        cut = len(glist) - n_val
        for i, (_, items) in enumerate(glist):
            for pth in items:
                (va_p if i >= cut else new_tr_p).append(pth)
                (va_l if i >= cut else new_tr_l).append(lab)

    assert not (set(new_tr_p) & set(va_p)) and not (set(new_tr_p) & set(te_p)) and not (set(va_p) & set(te_p)), \
        "split overlap detected"
    print(f"[INFO] {name}: train={len(new_tr_p)} | val={len(va_p)} | test={len(te_p)} (no overlap, grouped by track)")
    return new_tr_p, new_tr_l, va_p, va_l, te_p, te_l, n_cls


def load_real_dataset_splits(
    dataset_name: str = "GTSRB",
    data_root: str = "./data"
) -> Tuple[List[str], List[int], List[str], List[int], int]:
    """
    Loads real dataset train/test splits for GTSRB, BTSD, or CTSD.
    Parses actual filesystem structures, directories, and annotations without mock stand-ins.

    Returns:
        tr_paths: List of file paths for training
        tr_labels: List of integer class labels for training
        te_paths: List of file paths for testing
        te_labels: List of integer class labels for testing
        num_classes: Total number of classes
    """
    name_upper = dataset_name.strip().upper()
    resolved_dir = _resolve_dataset_directory(name_upper, data_root)

    print(f"[INFO] Scanning {name_upper} dataset directory: {resolved_dir}")

    if name_upper == "GTSRB":
        return _load_gtsrb_splits(resolved_dir)
    elif name_upper == "BTSD":
        return _load_btsd_splits(resolved_dir)
    elif name_upper == "CTSD":
        return _load_ctsd_splits(resolved_dir)
    else:
        raise ValueError(f"Unsupported dataset: '{dataset_name}'. Supported: 'GTSRB', 'BTSD', 'CTSD'.")


class UnifiedTrafficSignDataset(Dataset):
    """
    Multi-modal PyTorch Dataset extracting:
      1. RGB tensor (normalized to [0, 1])
      2. HSV tensor (normalized to [0, 1])
      3. Sobel edge magnitude tensor (normalized to [0, 1])
      4. Integer class label
    Robustly handles .ppm, .png, .jpg image formats, environmental corruptions, and AugMix-style augmentations.
    """

    def __init__(
        self,
        file_paths: List[str],
        labels: List[int],
        noise_type: Optional[str] = None,
        severity: int = 1,
        image_size: Tuple[int, int] = (64, 64),
        is_train: bool = False,
        augmix: bool = False
    ):
        if len(file_paths) != len(labels):
            raise ValueError(f"Mismatch between paths ({len(file_paths)}) and labels ({len(labels)})")

        self.file_paths = file_paths
        self.labels = labels
        self.noise_type = noise_type
        self.severity = max(1, min(5, int(severity)))
        self.image_size = image_size
        self.is_train = is_train
        self.augmix = augmix
        # captured so DataLoader workers (spawned on Windows) use the same corruption settings
        self._suite = EnvironmentalCorruptions.suite
        self._base_res = EnvironmentalCorruptions.base_res
        self.roi = {p: _ROI_REGISTRY[p] for p in file_paths if p in _ROI_REGISTRY}

    def __len__(self) -> int:
        return len(self.file_paths)

    @staticmethod
    def _extract_color_shape(img_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extracts HSV color representation and Sobel edge spatial features.
        Input img_rgb is expected to be float32 in [0.0, 1.0].
        """
        uint8_rgb = np.clip(img_rgb * 255.0, 0, 255).astype(np.uint8)

        # 1. HSV color space branch
        img_hsv = cv2.cvtColor(uint8_rgb, cv2.COLOR_RGB2HSV).astype(np.float32) / 255.0

        # 2. Sobel edge feature branch
        gray = cv2.cvtColor(uint8_rgb, cv2.COLOR_RGB2GRAY)
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        sobel_mag = np.sqrt(sobel_x ** 2 + sobel_y ** 2)

        # Normalize edge map to [0.0, 1.0]
        denom = (sobel_mag.max() - sobel_mag.min()) + 1e-8
        sobel_norm = (sobel_mag - sobel_mag.min()) / denom
        sobel_edge = sobel_norm[..., np.newaxis].astype(np.float32)

        return img_hsv, sobel_edge

    def _read_image(self, path: str) -> np.ndarray:
        """
        Robustly reads .ppm, .png, .jpg files using OpenCV with PIL fallback.
        Returns RGB image as uint8 numpy array.
        """
        img_rgb = None
        try:
            # OpenCV read attempt
            bgr = cv2.imread(path, cv2.IMREAD_COLOR)
            if bgr is not None:
                img_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        except Exception:
            pass

        if img_rgb is None:
            try:
                # PIL fallback for rare .ppm formats or encoding issues
                with Image.open(path) as pil_img:
                    img_rgb = np.array(pil_img.convert("RGB"))
            except Exception:
                # Fallback blank placeholder to prevent unhandled pipeline crash
                img_rgb = np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.uint8)

        # Crop to the annotated sign bounding box (when available)
        box = self.roi.get(path)
        if box is not None:
            h, w = img_rgb.shape[:2]
            x1, y1, x2, y2 = max(0, box[0]), max(0, box[1]), min(w, box[2] + 1), min(h, box[3] + 1)
            if x2 - x1 >= 4 and y2 - y1 >= 4:
                img_rgb = img_rgb[y1:y2, x1:x2]

        # Resize to designated dimension
        if img_rgb.shape[:2] != self.image_size:
            img_rgb = cv2.resize(img_rgb, self.image_size, interpolation=cv2.INTER_LINEAR)

        return img_rgb

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        path = self.file_paths[idx]
        img_raw = self._read_image(path)

        # Scale to [0.0, 1.0]
        img_np = img_raw.astype(np.float32) / 255.0

        # Apply specific test-time or benchmark corruption if specified
        if self.noise_type is not None:
            EnvironmentalCorruptions.suite = self._suite
            EnvironmentalCorruptions.base_res = self._base_res
            # Deterministic per (image, corruption, severity) so benchmark runs are reproducible
            seed = (idx * 1000003 + self.severity * 9176 + sum(map(ord, self.noise_type))) % (2 ** 32)
            np_state, py_state = np.random.get_state(), random.getstate()
            np.random.seed(seed)
            random.seed(seed)
            try:
                img_np = EnvironmentalCorruptions.apply_noise(img_np, self.noise_type, self.severity)
            finally:
                np.random.set_state(np_state)
                random.setstate(py_state)

        # Training augmentation: small random affine only. Deliberately NOT any of the 14
        # benchmark corruptions, so robustness results measure unseen corruptions.
        if self.is_train and random.random() < 0.7:
            h, w = img_np.shape[:2]
            m = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-10, 10), random.uniform(0.9, 1.1))
            m[:, 2] += (random.uniform(-0.06, 0.06) * w, random.uniform(-0.06, 0.06) * h)
            img_np = cv2.warpAffine(img_np, m, (w, h), borderMode=cv2.BORDER_REPLICATE)
        if self.is_train and self.augmix:
            img_np = _augmix_u8(np.clip(img_np * 255.0, 0, 255).astype(np.uint8)).astype(np.float32) / 255.0

        # Multi-modal feature extraction: HSV and Sobel edge
        img_hsv, img_sobel = self._extract_color_shape(img_np)

        # Convert HWC numpy arrays to CHW PyTorch float tensors
        tensor_rgb = torch.from_numpy(img_np.transpose((2, 0, 1))).float()
        tensor_hsv = torch.from_numpy(img_hsv.transpose((2, 0, 1))).float()
        tensor_sobel = torch.from_numpy(img_sobel.transpose((2, 0, 1))).float()
        label = torch.tensor(self.labels[idx], dtype=torch.long)

        return tensor_rgb, tensor_hsv, tensor_sobel, label
