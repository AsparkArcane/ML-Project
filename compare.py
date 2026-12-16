"""
Side-by-side comparison of models (from run_seeds.py outputs) plus optional published numbers.

    python compare.py --datasets CTSD --tags full baseline baseline_augmix --reference baseline
    python compare.py --datasets GTSRB BTSD CTSD --tags full baseline --published published_reference.json

Reads results_<dataset>_<tag>_seed<k>.csv. Accuracy values are mean +/- std over seeds, in percent.
Writes comparison_<dataset>.csv and comparison_<dataset>.md.

Published numbers are NEVER filled in automatically. To include them, copy published_reference_template.json,
enter numbers you have verified from the papers (same split, same metric), and pass it with --published.
"""
import argparse, glob, json, math, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.reporting import extract_metrics

ROWS = [  # (label, key, scale, decimals, higher_is_better)
    ("Clean test accuracy (%)", "clean_acc", 100, 2, True),
    ("Clean accuracy, train-duplicates removed (%) [CTSD]", "clean_acc_dedup", 100, 2, True),
    ("Clean macro-F1", "clean_f1_macro", 1, 3, True),
    ("Avg accuracy under 15 corruptions, no adaptation (%)", "corr_acc", 100, 2, True),
    ("[optional] Avg accuracy with TENT at sev 4-5 (%) - NOT fair vs papers", "corr_acc_tent", 100, 2, True),
    ("Accuracy at severity 5, no adaptation (%)", "sev5_acc", 100, 2, True),
    ("Share of clean accuracy kept under corruption (%)", "retention", 100, 1, True),
    ("Parameters (millions)", "params_m", 1, 2, False),
    ("Speed (ms per image)", "latency_ms", 1, 2, False),
]


def load_tag(ds, tag):
    files = sorted(glob.glob(f"results_{ds.lower()}_{tag}_seed*.csv"))
    per_seed = []
    for f in files:
        df = pd.read_csv(f)
        df = df[df["Dataset"] == ds]
        if len(df):
            per_seed.append(extract_metrics(df))
    return per_seed


def mean_std(per_seed, key, scale):
    v = np.array([m.get(key, float("nan")) for m in per_seed], dtype=float) * scale
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return None, None, v
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0), v


def welch_p(a, b):
    if len(a) < 2 or len(b) < 2:
        return None
    try:
        from scipy import stats
        return float(stats.ttest_ind(a, b, equal_var=False).pvalue)
    except Exception:
        return None


DATASET_INFO = {
    "GTSRB": "German traffic signs (GTSRB), cropped, 43 classes, official train/test split",
    "BTSD": "Belgian traffic signs (BelgiumTSC), cropped, 62 classes, official train/test split",
    "CTSD": "Chinese traffic signs (TSRD), cropped, 58 classes, official train/test split",
}
MIN_EPOCHS = 30          # published classification work typically trains 30-50 epochs


def load_meta(ds, tag):
    files = sorted(glob.glob(f"checkpoint_{ds.lower()}_{tag}_seed*.pth"))
    if not files:
        return {}
    try:
        import torch
        ck = torch.load(files[0], map_location="cpu", weights_only=False)
    except Exception:
        return {}
    m = dict(ck.get("meta", {}))
    m["epochs"] = ck.get("epoch")
    return m


def beats(data_a, data_b, key):
    """(difference in points, p-value, a is significantly better) for metric `key`."""
    ma, _, va = mean_std(data_a, key, 100)
    mb, _, vb = mean_std(data_b, key, 100)
    if ma is None or mb is None:
        return None, None, False
    p = welch_p(va, vb)
    return ma - mb, p, (ma > mb and p is not None and p < 0.05)


def build_final_summary(results, published, main, ref, tags_by_ds):
    """results[ds] = {'data': {tag: per_seed_metrics}, 'meta': {tag: meta}} -> text with metrics, data description, checklist."""
    L = ["", "=" * 100, "FINAL SUMMARY (plain language)", "=" * 100]
    overall = {}
    for ds, r in results.items():
        data, meta = r["data"], r["meta"]
        tags = tags_by_ds[ds]
        L += ["", f"### {ds} - {DATASET_INFO.get(ds, ds)}", ""]
        # --- simple metrics ---
        L.append("Results (mean over seeds; accuracy = share of test images classified correctly):")
        for t in tags:
            m, sd, v = mean_std(data[t], "clean_acc", 100)
            mc, sdc, _ = mean_std(data[t], "corr_acc", 100)
            kept, _, _ = mean_std(data[t], "retention", 100)
            tag = f"{t}{' (MAIN)' if t == main else ''}"
            L.append(f"  - {tag:<24} clean {m:.2f}%  |  under corruption {mc:.2f}%  |  keeps {kept:.0f}% of clean accuracy")
        d = data.get(main) or next(iter(data.values()))
        dd, _, _ = mean_std(d, "clean_acc_dedup", 100)
        if dd is not None:
            L.append(f"  - CTSD clean accuracy with train-duplicate test images removed ({main}): {dd:.2f}%")
        # --- data description ---
        mm = meta.get(main) or next(iter(meta.values()), {})
        n_tr = (mm.get("n_train") or {}).get(ds)
        n_te = mean_std(d, "n_test", 1)[0]
        n_cr = mean_std(d, "n_corrupt", 1)[0]
        all_res = {t: sorted({m.get("corr_res") for m in data[t]}, key=str) for t in tags}
        flat = {r for rs in all_res.values() for r in rs}
        one_res = next(iter(flat)) if len(flat) == 1 else None
        res_txt = (f"{int(one_res)}x{int(one_res)} px" if isinstance(one_res, float) and not np.isnan(one_res)
                   else "MIXED/UNKNOWN resolutions (see checklist)")
        suites = {m.get("corr_suite", "unknown") for t in tags for m in data[t]}
        one_suite = next(iter(suites)) if len(suites) == 1 else None
        suite_txt = {"tiny": "Tiny-ImageNet-C (published 64x64 benchmark)", "standard": "ImageNet-C severities for 224x224 (harsher at 64x64)",
                     "legacy": "original hand-written suite"}.get(one_suite, "MIXED/UNKNOWN suites (see checklist)")
        L += ["", "Data and settings used:"]
        L.append(f"  - Train images: {int(n_tr) if n_tr else 'n/a'}  |  test images: {int(n_te) if n_te else 'n/a'}  (test split never used for training or tuning)")
        L.append(f"  - Input size: {mm.get('image_size', 'n/a')}x{mm.get('image_size', 'n/a')} px  |  "
                 f"backbone: {'ImageNet-pretrained' if mm.get('pretrained') else 'trained from scratch'}  |  "
                 f"epochs: {mm.get('epochs', 'n/a')}  |  {'full official train set, last epoch' if mm.get('full_train') else '85% of train, best-validation epoch'}")
        L.append(f"  - Images cropped to the annotated sign box; no horizontal flips; seeds per model: {len(data.get(main, []))}")
        L.append(f"  - Corruptions: 15 types x 5 severities, suite: {suite_txt}, scored on {int(n_cr) if n_cr else 'n/a'} test images, "
                 f"applied at {res_txt}; no test-time adaptation")
        # --- checklist ---
        C = []
        def add(state, text):
            C.append(("[x]" if state is True else "[ ]" if state is False else "[?]", text))
        n_seeds = min(len(data[t]) for t in tags)
        add(n_seeds >= 3, f"At least 3 seeds per model (fewest: {n_seeds})")
        ep = mm.get("epochs")
        add(None if ep is None else ep >= MIN_EPOCHS,
            f"Trained long enough: {ep} epochs (literature ~{MIN_EPOCHS}-50)" if ep is not None else "Epoch count unknown")
        same = True
        for t in tags:
            if t != main and (meta.get(t) or {}) and mm:
                for k in ("image_size", "pretrained", "full_train", "epochs"):
                    if t not in ("baseline_augmix",) or k != "augmix":
                        if meta[t].get(k) != mm.get(k):
                            same = False
        add(same if mm else None, "Every model trained with identical settings (size, epochs, scratch/pretrained, data)")
        img = mm.get("image_size")
        res_ok = (isinstance(one_res, float) and not np.isnan(one_res) and (img is None or int(one_res) == int(img)))
        res_ok = res_ok and one_suite in ("tiny", "standard")
        add(res_ok, f"Every model and seed scored with the same corruption suite ({suite_txt}) at the model input size"
            + ("" if res_ok else f" - found: {', '.join(f'{t}={[None if (r is None or (isinstance(r, float) and np.isnan(r))) else int(r) for r in rs]}' for t, rs in all_res.items())}; suites found: {sorted(suites)}; re-run evaluate.py on the old files"))
        res = {}
        for t in tags:
            if t == main:
                continue
            dc, pc, okc = beats(data[main], data[t], "clean_acc")
            dr, pr, okr = beats(data[main], data[t], "corr_acc")
            res[t] = (okc, okr)
            label = {"baseline": "plain ResNet-18", "baseline_r34": "same-size ResNet-34 (rules out 'just more parameters')",
                     "baseline_augmix": "AugMix robust-training baseline"}.get(t, t)
            if dc is not None:
                add(okc, f"Clean accuracy beats {label}: {dc:+.2f} points" + ("" if okc else " (not clearly beyond seed noise)" if dc > 0 else " (worse)"))
            if dr is not None:
                add(okr, f"Corruption accuracy beats {label}: {dr:+.2f} points" + ("" if okr else " (not clearly beyond seed noise)" if dr > 0 else " (worse)"))
        pubs = published.get(ds, {})
        pub_vals = [float(v["clean_acc"]) for v in pubs.values() if isinstance(v, dict) and v.get("clean_acc") not in (None, "")]
        mm_clean = mean_std(d, "clean_acc", 100)[0]
        if pub_vals and mm_clean is not None:
            best = max(pub_vals)
            add(mm_clean >= best, f"Clean accuracy {mm_clean:.2f}% vs best published number you entered ({best:.2f}%): {mm_clean - best:+.2f} points")
        else:
            add(None, "Compare clean accuracy with a published paper (same split/metric): no number entered in published_reference.json")
        if ds == "CTSD":
            add(dd is not None, "Both CTSD clean numbers (official and duplicate-removed) reported")
        # ---- sanity checks: is it worth running the long GPU job? ----
        S = []
        chance = {"GTSRB": 43, "BTSD": 62, "CTSD": 58}.get(ds, 50)
        clean_m = mean_std(d, "clean_acc", 100)[0]
        if clean_m is not None:
            S.append(("[x]" if clean_m >= 80 else "[ ]", f"Clean accuracy {clean_m:.1f}% (random guessing = {100.0 / chance:.1f}%); rule of thumb: above ~80% after 20+ epochs"))
        if dd is not None and clean_m is not None:
            gap = clean_m - dd
            S.append(("[x]" if abs(gap) <= 3 else "[ ]", f"Official vs duplicate-removed clean accuracy differ by {gap:+.1f} points (large gap = model leans on duplicates)"))
        s1, s5 = mean_std(d, "sev1_acc", 100)[0], mean_std(d, "sev5_acc", 100)[0]
        if s1 is not None and s5 is not None:
            S.append(("[x]" if s1 - s5 >= 1 else "[ ]", f"Accuracy falls as corruption gets stronger: severity 1 = {s1:.1f}%, severity 5 = {s5:.1f}%"
                      + ("" if s1 - s5 >= 1 else " (almost flat: corruptions probably too weak)")))
        if res:
            nb = sum(1 for (ok_c, ok_r) in res.values() if ok_c or ok_r)
        better_any = any((beats(data[main], data[t], "clean_acc")[0] or 0) >= 0 or (beats(data[main], data[t], "corr_acc")[0] or 0) >= 0 for t in tags if t != main)
        if len(tags) > 1:
            S.append(("[x]" if better_any else "[ ]", "Main model is at or above at least one baseline on clean or corruption accuracy"))
        S.append(("[?]", "No crash or [SAFETY STOP] / memory warnings in the console (not recorded here - check yourself)"))
        L += ["", "Sanity checks before a long GPU run ([x] ok, [ ] look into it, [?] you must check):"]
        L += [f"  {b} {t}" for b, t in S]
        L += ["", "Checklist ([x] pass, [ ] fail, [?] you must check yourself):"]
        L += [f"  {box} {txt}" for box, txt in C]
        core = [b for b, t in C if t.startswith(("Clean accuracy beats", "Corruption accuracy beats"))]
        ok_all = n_seeds >= 3 and bool(res) and all(a and b for a, b in res.values()) and ep is not None and ep >= MIN_EPOCHS and res_ok
        some_better = any(
            (beats(data[main], data[t], "clean_acc")[0] or 0) > 0 or (beats(data[main], data[t], "corr_acc")[0] or 0) > 0
            for t in tags if t != main)
        overall[ds] = ok_all
        if ok_all:
            verdict = "PASS: clearly better than every baseline, with enough seeds and epochs."
        elif some_better:
            verdict = "SLIGHTLY BETTER / INCONCLUSIVE: ahead of some baselines, but not clearly beyond noise or settings are incomplete."
        else:
            verdict = "NOT BETTER: no gain over the baselines."
        L += ["", f"  Verdict for {ds}: {verdict}"]
    if len(results) > 1:
        n_ok = sum(overall.values())
        L += ["", f"Across datasets: clear pass on {n_ok} of {len(results)}. A paper claim should hold on all of them."]
    L += ["", "Reminder: published numbers are only as valid as the split and metric they used - check that yourself."]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["CTSD"])
    ap.add_argument("--tags", nargs="+", required=True, help="Model tags used with run_seeds.py (e.g. full baseline)")
    ap.add_argument("--reference", default=None, help="Tag the others are compared against (default: 'baseline' if present)")
    ap.add_argument("--main", default=None, help="Tag of the model being evaluated (default: 'full' if present, else the first tag)")
    ap.add_argument("--published", default=None, help="JSON with published numbers you verified (see template)")
    a = ap.parse_args()
    ref = a.reference or ("baseline" if "baseline" in a.tags else None)
    published = json.load(open(a.published)) if a.published else {}
    main_tag = a.main or ("full" if "full" in a.tags else a.tags[0])
    results, tags_by_ds = {}, {}

    for ds in [d.upper() for d in a.datasets]:
        data = {t: load_tag(ds, t) for t in a.tags}
        for t, v in data.items():
            if not v:
                print(f"[WARNING] No results found for {ds} / '{t}' (looked for results_{ds.lower()}_{t}_seed*.csv)")
        tags = [t for t in a.tags if data[t]]
        if not tags:
            continue
        table = {"Metric": [r[0] for r in ROWS]}
        for t in tags:
            col = []
            for label, key, scale, dec, _ in ROWS:
                m, sd, v = mean_std(data[t], key, scale)
                col.append("-" if m is None else (f"{m:.{dec}f} ± {sd:.{dec}f}" if len(v) > 1 else f"{m:.{dec}f}"))
            table[f"{t} (n={len(data[t])} seeds)"] = col
        for name, vals in published.get(ds, {}).items():
            col = []
            for label, key, scale, dec, _ in ROWS:
                x = vals.get(key)
                col.append("-" if x in (None, "") else f"{float(x):.{dec}f}")
            table[f"[published] {name}"] = col
        results[ds] = {"data": {t: data[t] for t in tags}, "meta": {t: load_meta(ds, t) for t in tags}}
        tags_by_ds[ds] = tags
        out = pd.DataFrame(table)
        value_cols = [c for c in out.columns if c != "Metric"]
        out = out[~(out[value_cols] == "-").all(axis=1)].reset_index(drop=True)   # hide rows nobody has data for (e.g. TENT)
        print("\n" + "=" * 100 + f"\nCOMPARISON on {ds}  (mean ± std over seeds)\n" + "=" * 100)
        print(out.to_string(index=False))
        out.to_csv(f"comparison_{ds.lower()}.csv", index=False)

        try:
            md_table = out.to_markdown(index=False)
        except ImportError:
            md_table = "```\n" + out.to_string(index=False) + "\n```"
        lines = [f"## {ds}", "", md_table, ""]
        summary_start = len(lines)
        if ref and ref in tags:
            lines.append(f"### Plain-language summary (compared with '{ref}')")
            for t in tags:
                if t == ref:
                    continue
                for label, key in [("clean accuracy", "clean_acc"), ("accuracy under corruption (no adaptation)", "corr_acc"),
                                   ("accuracy at severity 5", "sev5_acc")]:
                    m1, s1, v1 = mean_std(data[t], key, 100)
                    m0, s0, v0 = mean_std(data[ref], key, 100)
                    if m1 is None or m0 is None:
                        continue
                    d = m1 - m0
                    p = welch_p(v1, v0)
                    n_ok = min(len(v1), len(v0)) >= 3
                    if d > 0 and p is not None and p < 0.05:
                        verdict = "better, and the gap is larger than seed-to-seed noise (p<0.05)"
                    elif d > 0:
                        verdict = ("better on average, but within seed-to-seed noise" if p is not None
                                   else "better on average; too few seeds to tell if it is real")
                    elif d < 0 and p is not None and p < 0.05:
                        verdict = "WORSE, and the gap is larger than seed noise (p<0.05)"
                    else:
                        verdict = "no better than the reference"
                    extra = "" if n_ok else " (fewer than 3 seeds: weak evidence)"
                    lines.append(f"- {t} vs {ref}, {label}: {d:+.2f} points -> {verdict}{extra}.")
            lines.append("")
            lines.append("Higher capacity can explain gains: check the parameter row before crediting the new modules; "
                         "ablation runs (--model no_indf / no_ctr / no_smfh) show which module helps.")
        text = "\n".join(lines)
        if len(lines) > summary_start:
            print("\n" + "\n".join(lines[summary_start:]))
        with open(f"comparison_{ds.lower()}.md", "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(f"[saved] comparison_{ds.lower()}.csv / .md")

    if results and main_tag in next(iter(results.values()))["data"]:
        summary = build_final_summary(results, published, main_tag, ref, tags_by_ds)
        print(summary)
        with open("final_summary.txt", "w", encoding="utf-8") as fh:
            fh.write(summary + "\n")
        print("\n[saved] final_summary.txt")
    elif results:
        print(f"[WARNING] main model tag '{main_tag}' not found; use --main to choose which tag the final summary evaluates.")


if __name__ == "__main__":
    main()
