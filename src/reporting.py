"""
Plain-language reports for training and evaluation output, and the metric extraction used by compare.py.
Thresholds are rules of thumb, not statistical tests: they are meant to tell you quickly whether a run
looks healthy, still improving, or broken.
"""

import math
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


def smoothing_loss_floor(num_classes: int, smoothing: float) -> float:
    """Lowest cross-entropy reachable with label smoothing (a perfect model still scores this)."""
    if smoothing <= 0 or num_classes < 2:
        return 0.0
    p_true = 1.0 - smoothing + smoothing / num_classes
    p_other = smoothing / num_classes
    return float(-(p_true * math.log(p_true)) - (num_classes - 1) * p_other * math.log(p_other))


def training_report(
    history: List[Dict],
    num_classes: Dict[str, int],
    label_smoothing: float,
    model_name: str,
) -> str:
    """history: [{'epoch', 'train_loss', 'val': {task: (acc, macro_f1)}}, ...] -> readable verdict text."""
    lines: List[str] = []
    n_ep = len(history)
    lines.append("=" * 78)
    lines.append(f"TRAINING REPORT  |  model: {model_name}  |  epochs run: {n_ep}")
    lines.append("=" * 78)
    if n_ep == 0:
        return "\n".join(lines + ["No epochs were completed."])

    losses = [h["train_loss"] for h in history]
    lines.append(f"Training loss: {losses[0]:.3f} (epoch 1) -> {losses[-1]:.3f} (epoch {n_ep}).")

    if not history[0]["val"]:
        lines.append("")
        lines.append("Final-run mode: the model was trained on the full official training set (train + validation), "
                     "so there is no validation score to judge. The last epoch is the saved model; judge it on the "
                     "test evaluation. Use the earlier pilot/tuning runs to decide whether the epoch count was enough.")
        return "\n".join(lines)

    for task in history[0]["val"]:
        k = num_classes[task]
        chance = 1.0 / k
        floor = smoothing_loss_floor(k, label_smoothing)
        acc = [h["val"][task][0] for h in history]
        f1 = [h["val"][task][1] for h in history]
        best_i = int(np.argmax(acc))
        lines.append("")
        lines.append(f"[{task}]  {k} classes (random guessing = {chance * 100:.1f}%)")
        lines.append("  Validation accuracy per epoch: " + "  ".join(f"{a * 100:.1f}%" for a in acc))
        lines.append(f"  Best: {acc[best_i] * 100:.2f}% accuracy, macro-F1 {f1[best_i]:.3f} at epoch {best_i + 1}.")

        notes: List[str] = []
        verdict = "OK"
        if acc[best_i] < max(3 * chance, 0.15):
            verdict = "NOT LEARNING"
            notes.append("Accuracy is barely above random guessing. Do not train longer: check the data "
                         "(labels, paths), the learning rate and the code first.")
        else:
            gain = acc[-1] - acc[-4] if n_ep >= 4 else None
            tail = acc[-3:] if n_ep >= 3 else acc
            if gain is not None and gain > 0.01 and best_i >= n_ep - 2:
                verdict = "STILL IMPROVING"
                notes.append(f"Accuracy rose {gain * 100:+.1f} points over the last 3 epochs and the best epoch is "
                             "the latest one: it has not converged. Training for more epochs is likely to help.")
            elif float(np.std(tail)) > 0.03:
                verdict = "UNSTABLE"
                notes.append("Validation accuracy jumps around between epochs (spread > 3 points). Try a lower "
                             "learning rate; a small validation set also causes this.")
            else:
                verdict = "CONVERGED"
                notes.append("Accuracy has levelled off. More epochs alone are unlikely to change it much.")
            if losses[-1] <= floor + 0.15 and acc[best_i] < 0.90:
                notes.append(f"Training loss ({losses[-1]:.2f}) is at its floor ({floor:.2f}, set by label smoothing) "
                             "but validation accuracy is lower: the model fits the training data much better than "
                             "unseen data (overfitting or a train/validation mismatch).")
            if acc[best_i] - f1[best_i] > 0.10:
                notes.append("Macro-F1 is more than 10 points below accuracy: rare classes are being "
                             "classified poorly.")
        lines.append(f"  Verdict: {verdict}")
        for n in notes:
            lines.append("   - " + n)

    lines.append("")
    lines.append(f"Note: with label smoothing {label_smoothing}, training loss cannot go below about "
                 f"{', '.join(f'{smoothing_loss_floor(k, label_smoothing):.2f}' for k in num_classes.values())} "
                 "(a perfect model still scores this), so do not expect it to reach 0.")
    lines.append("Training loss is measured on augmented images, so it can look worse than validation.")
    lines.append("These verdicts are rules of thumb: the reliable check is comparing against the baseline model "
                 "trained with identical settings.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Evaluation metrics / report
# ---------------------------------------------------------------------------
SUITE_NAMES = {"tiny": "Tiny-ImageNet-C (published 64x64 benchmark)",
               "standard": "ImageNet-C severities for 224x224", "legacy": "original hand-written suite",
               "unknown": "unknown (old result file)"}
CLEAN = "Baseline (Clean)"
CLEAN_DEDUP = "Baseline (Clean, dedup)"


def extract_metrics(df: pd.DataFrame) -> Dict[str, float]:
    """One dataset's evaluation CSV -> headline numbers (accuracy values are fractions 0-1)."""
    out: Dict[str, float] = {}
    clean = df[df["Noise_Type"] == CLEAN]
    out["clean_acc"] = float(clean["Testing_Accuracy"].iloc[0]) if len(clean) else float("nan")
    out["clean_f1_macro"] = float(clean["F1_Macro"].iloc[0]) if len(clean) else float("nan")
    out["latency_ms"] = float(clean["Latency_ms"].iloc[0]) if len(clean) else float("nan")
    if "Eval_Samples" in df.columns:
        out["n_test"] = float(clean["Eval_Samples"].iloc[0]) if len(clean) else float("nan")
        cs = df[df["Severity"] > 0]["Eval_Samples"]
        out["n_corrupt"] = float(cs.iloc[0]) if len(cs) else float("nan")
    dd = df[df["Noise_Type"] == CLEAN_DEDUP]
    out["clean_acc_dedup"] = float(dd["Testing_Accuracy"].iloc[0]) if len(dd) else float("nan")
    out["corr_suite"] = str(df["Corruption_Suite"].iloc[0]) if "Corruption_Suite" in df.columns else "unknown"
    out["corr_res"] = float(df["Corruption_Res"].iloc[0]) if "Corruption_Res" in df.columns else float("nan")
    if "Params_M" in df.columns and len(clean):
        out["params_m"] = float(clean["Params_M"].iloc[0])

    corr = df[df["Severity"] > 0]
    plain = corr[~corr["Adapted_TENT"].astype(bool)]
    out["corr_acc"] = float(plain["Testing_Accuracy"].mean()) if len(plain) else float("nan")
    for sv in range(1, 6):
        sub_sv = plain[plain["Severity"] == sv]["Testing_Accuracy"]
        out[f"sev{sv}_acc"] = float(sub_sv.mean()) if len(sub_sv) else float("nan")
    out["sev5_acc"] = float(plain[plain["Severity"] == 5]["Testing_Accuracy"].mean()) if len(plain) else float("nan")
    per_noise = plain.groupby("Noise_Type")["Testing_Accuracy"].mean()
    out["worst_noise"] = str(per_noise.idxmin()) if len(per_noise) else ""
    out["worst_noise_acc"] = float(per_noise.min()) if len(per_noise) else float("nan")
    out["best_noise"] = str(per_noise.idxmax()) if len(per_noise) else ""
    out["best_noise_acc"] = float(per_noise.max()) if len(per_noise) else float("nan")
    out["retention"] = out["corr_acc"] / out["clean_acc"] if out["clean_acc"] > 0 else float("nan")

    adapted = corr[corr["Adapted_TENT"].astype(bool)]
    if len(adapted):
        mixed = pd.concat([corr[(~corr["Adapted_TENT"].astype(bool)) & (corr["Severity"] < 4)], adapted])
        out["corr_acc_tent"] = float(mixed["Testing_Accuracy"].mean())
        sev45_plain = plain[plain["Severity"] >= 4]["Testing_Accuracy"].mean()
        out["tent_gain_sev45"] = float(adapted["Testing_Accuracy"].mean() - sev45_plain)
    else:
        out["corr_acc_tent"] = float("nan")
        out["tent_gain_sev45"] = float("nan")
    return out


def evaluation_report(df: pd.DataFrame, model_name: str) -> str:
    """Readable summary of one evaluation CSV (may contain several datasets)."""
    lines = ["=" * 78, f"EVALUATION REPORT  |  model: {model_name}", "=" * 78]
    for ds, sub in df.groupby("Dataset"):
        m = extract_metrics(sub)
        n = int(m["n_corrupt"]) if "n_corrupt" in m and not math.isnan(m["n_corrupt"]) else None
        lines.append("")
        lines.append(f"[{ds}]")
        lines.append(f"  Clean test accuracy      : {m['clean_acc'] * 100:.2f}%   (macro-F1 {m['clean_f1_macro']:.3f})")
        if not math.isnan(m["clean_acc_dedup"]):
            lines.append(f"  Clean accuracy, duplicates removed from the test set: {m['clean_acc_dedup'] * 100:.2f}%")
        lines.append(f"  Average over corruptions : {m['corr_acc'] * 100:.2f}%   (no test-time adaptation, "
                     f"all types, severities 1-5{f', {n} images each' if n else ''})")
        lines.append(f"  Kept {m['retention'] * 100:.0f}% of its clean accuracy under corruption.")
        lines.append("  Accuracy by severity     : " + "  ".join(f"sev {sv}: {m[f'sev{sv}_acc'] * 100:.1f}%" for sv in range(1, 6)))
        drop = (m["sev1_acc"] - m["sev5_acc"]) * 100
        lines.append("  Sanity: accuracy " + (f"falls by {drop:.1f} points from severity 1 to 5 (as expected; Tiny-ImageNet-C is a mild benchmark, so small drops are normal)." if drop >= 1 else
                     f"barely changes with severity ({drop:+.1f} points) - corruptions are probably too weak; check the corruption resolution."))
        if not math.isnan(m.get("corr_res", float("nan"))):
            lines.append(f"  Corruption suite         : {SUITE_NAMES.get(m.get('corr_suite'), m.get('corr_suite'))}, "
                         f"applied at {int(m['corr_res'])}x{int(m['corr_res'])} px")
        else:
            lines.append("  Corruptions applied at   : UNKNOWN (old result file, probably the diluted 224 setting - re-run evaluate.py)")
        lines.append(f"  Easiest corruption: {m['best_noise']} ({m['best_noise_acc'] * 100:.1f}%)  |  "
                     f"hardest: {m['worst_noise']} ({m['worst_noise_acc'] * 100:.1f}%)")
        if not math.isnan(m["corr_acc_tent"]):
            lines.append(f"  With TENT at severity 4-5: average {m['corr_acc_tent'] * 100:.2f}% "
                         f"(TENT changed severity 4-5 accuracy by {m['tent_gain_sev45'] * 100:+.1f} points). "
                         "TENT here is told the corruption type; treat as optimistic.")
        lines.append(f"  Speed: {m['latency_ms']:.2f} ms per image on this machine.")
    lines.append("")
    lines.append("Corruption numbers are comparable to other work only if it uses the same suite and image size "
                 "(Tiny-ImageNet-C at 64x64 is a published benchmark).")
    return "\n".join(lines)
