#!/usr/bin/env python3
"""Regenerate the *generated* tables inside docs/results.md from disk.

Everything between a ``<!-- BEGIN gen:<name> -->`` / ``<!-- END gen:<name> -->``
pair in ``docs/results.md`` is rewritten from the phase3 JSONs on every run, so
the document can never drift from ``saved/logs/*.json``.  Hand-written prose
outside the markers is left untouched.

    bash scripts/_pvrun.sh -u scripts/mk_results_tables.py

Markers currently recognised:

  status          §0   live record/coverage banner (the counts that used to go
                       stale in the hand-written header)
  bootstrap_cis   §2   fold-level bootstrap 95% CIs
  calibration     §3   raw / per-threshold-T / global-T ECE, deltas, prevalence
  threshold       §7   decision-boundary bias tuning, honest split
  failure_modes   §10  worst recorded model + arm-A reference confusion stats
  backbone        §5   3ch across the five backbones (block A)
  channel_delta   §5.1 3ch/4ch/7ch QWK-A and macro-F1 on *every* backbone
  arms            §6   the three balancing arms
  seeds           §9   seed sensitivity (block C)

Re-run after every batch of matrix records (and after
``scripts/phase3_analysis.py --stage all``) and refresh the status banner.
"""
from __future__ import annotations

import json
import os
import re
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "docs/results.md"
BOOT = REPO / "saved/logs/bootstrap_new.json"
CAL = REPO / "saved/logs/calibration_new.json"
THR = REPO / "saved/logs/threshold_tuning_new.json"

PRIMARY_ARCH = "convnext_tiny"
FOLDS = ["eyepacs", "aptos", "messidor2", "ddr"]
FOLD_LABEL = {"eyepacs": "EyePACS", "aptos": "APTOS",
              "messidor2": "Messidor-2", "ddr": "DDR"}
VARIANT_LABEL = {"baseline_3ch": "3ch", "four_ch_union": "4ch union",
                 "seven_ch_lesions": "7ch per-lesion"}
THR_LABEL = ["T≥1 (Mild+)", "T≥2 (Mod+)", "T≥3 (Severe+)", "T≥4 (Prolif)"]
ALL_ARCHS = ["convnext_tiny", "convnext_small", "deit3_small_patch16_384",
             "swinv2_base_window12to24_192to384", "maxvit_tiny_tf_384"]
FAMILY = {
    "convnext_tiny": "CNN",
    "convnext_small": "CNN",
    "deit3_small_patch16_384": "ViT",
    "maxvit_tiny_tf_384": "hybrid",
    "swinv2_base_window12to24_192to384": "hierarchical ViT",
}


def _load(p: Path) -> dict:
    return json.loads(p.read_text()) if p.is_file() else {}


def _matrix() -> list[dict]:
    p = REPO / "saved/logs/matrix_results.jsonl"
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def _key_parts(key: str) -> tuple[str, str, str]:
    variant, arch, fold = key.split("__")[:3]
    return variant, arch, fold


def _f(x, n=4) -> str:
    return "—" if x is None else f"{float(x):.{n}f}"


def _rows_by_variant(d: dict) -> list[tuple[str, str]]:
    """(variant, fold) pairs present in a phase3 JSON, in display order.

    The phase3 files key rows as ``<variant>__<arch>__<fold>__s<seed>``; some
    of them (calibration) carry no metadata fields at all, so the key is the
    only reliable source.
    """
    out = set()
    for k in d:
        variant, arch, fold = _key_parts(k)
        if arch != PRIMARY_ARCH or variant not in VARIANT_LABEL:
            continue
        if fold in FOLDS:
            out.add((variant, fold))
    return sorted(out, key=lambda vf: (list(VARIANT_LABEL).index(vf[0]),
                                       FOLDS.index(vf[1])))



def gen_status() -> str:
    """§0 — live coverage banner, recomputed from disk on every run.

    The banner used to be hand-written prose carrying a record count and a
    timestamp, so it went stale within minutes of every matrix arrival.  The
    volatile facts now live here; hand-written prose outside the marker no
    longer quotes any number that can drift.
    """
    import sys as _sys
    from datetime import datetime

    rows = _matrix()
    fails = 0
    p = REPO / "saved/logs/_runbook/matrix_failures.jsonl"
    if p.is_file():
        fails = sum(1 for l in p.read_text().splitlines() if l.strip())
    try:
        _sys.path.insert(0, str(Path(__file__).resolve().parent))
        from matrix_jobs import build_jobs
        total = len(build_jobs())
    except Exception:
        total = 92

    groups: dict[tuple, set] = {}
    for r in rows:
        groups.setdefault((r.get("block", "A"), r["variant"], r["arch"]),
                          set()).add(r["fold"])

    def nf(b, v, a):
        return len(groups.get((b, v, a), set()))

    arch_bits = [f"{_arch_label(a).split('/')[0]} "
                 f"{nf('A', 'baseline_3ch', a)}/4" for a in ALL_ARCHS]
    arm_bits = ["A %d/4" % nf("A", "baseline_3ch", PRIMARY_ARCH),
                "B %d/4" % nf("B", "baseline_3ch", PRIMARY_ARCH),
                "C %d/4" % nf("B", "arm_c_capped_sampler", PRIMARY_ARCH)]
    seeds = {42: 0, 43: 0, 44: 0}
    for r in rows:
        if r.get("seed") in seeds:
            seeds[r["seed"]] += 1
    seed_bits = ", ".join(f"s{s} {n} rows" for s, n in seeds.items())
    json_bits = ", ".join(
        f"{name} {n} rows" for name, n in (
            ("bootstrap", len(_load(BOOT))),
            ("calibration", len(_load(CAL))),
            ("threshold", len(_load(THR)))))
    stamp = datetime.now().strftime("%a %d %b %H:%M")

    return "\n".join([
        f"**Matrix: {len(rows)}/{total} records, {fails} failures** "
        f"(read {stamp}).",
        f"**Analysis inputs (Block A × ConvNeXt-Tiny):** {json_bits}.",
        f"**§5 backbones (3ch, Block A):** {'; '.join(arch_bits)}.",
        f"**§6 arms (ConvNeXt-Tiny 3ch):** {'; '.join(arm_bits)} · "
        f"**§9 seeds:** {seed_bits}.",
        "",
        "_Generated by `scripts/mk_results_tables.py` — do not edit this "
        "block; the hand-written prose below it is updated separately._",
        "",
    ])


def gen_bootstrap_cis() -> str:
    boot = _load(BOOT)
    # block must be part of the key: arm A and arm B both record
    # variant="baseline_3ch" for the same (arch, fold), and arm B is *later*
    # in matrix_results.jsonl, so a 2-tuple key would silently print arm B's
    # point estimate next to arm A's confidence interval.
    mat = {(r.get("block", "A"), r["variant"], r["arch"], r["fold"]): r
           for r in _matrix()}
    if not boot:
        return ("_not yet recorded — run "
                "`scripts/phase3_analysis.py --stage all`._\n")
    lines = ["| fold (held-out) | n | QWK | 95% bootstrap CI | accuracy | macro-F1 |",
             "|---|---:|---:|---:|---:|---:|"]
    entries = []
    for key, ci in boot.items():
        variant, arch, fold = _key_parts(key)
        if variant != "baseline_3ch" or arch != PRIMARY_ARCH:
            continue
        entries.append((fold, ci, mat.get(("A", variant, arch, fold))))
    for fold, ci, r in sorted(entries, key=lambda e: FOLDS.index(e[0])):
        m = (r or {}).get("metrics", {})
        n = (r or {}).get("n_samples", 0)
        lines.append(
            f"| {FOLD_LABEL[fold]} | {n:,} | {_f(m.get('qwk'))} | "
            f"[{_f(ci['qwk']['lo'], 3)}, {_f(ci['qwk']['hi'], 3)}] | "
            f"{_f(m.get('accuracy'))} | {_f(m.get('macro_f1'))} |")
    lines.append("")
    lines.append("_Percentile bootstrap, 1,000 resamples, seed 0; "
                 "`saved/logs/bootstrap_new.json`, read 2026-09-27._")
    return "\n".join(lines) + "\n"



def _cal_table(cal: dict, key: str) -> str:
    lines = ["| variant | fold | " + " | ".join(THR_LABEL) + " | mean |",
             "|---|---|" + "---:|" * 5]
    for variant, fold in _rows_by_variant(cal):
        k = f"{variant}__{PRIMARY_ARCH}__{fold}__s42"
        if k not in cal:
            continue
        cells = [_f(t[key])
                 for t in sorted(cal[k]["per_threshold"],
                                 key=lambda t: t["threshold"])]
        vals = [t[key] for t in cal[k]["per_threshold"]]
        lines.append(f"| {VARIANT_LABEL[variant]} | {FOLD_LABEL[fold]} | "
                     + " | ".join(cells)
                     + f" | {_f(statistics.fmean(vals))} |")
    return "\n".join(lines) + "\n"


def gen_calibration() -> str:
    cal = _load(CAL)
    if not cal:
        return ("_not yet recorded — run "
                "`scripts/phase3_analysis.py --stage all`._\n")
    out: list[str] = []

    # ── summary: unweighted mean over the four folds ──
    def fold_means(key: str) -> dict[str, list[float]]:
        acc: dict[str, list[float]] = {}
        for variant, fold in _rows_by_variant(cal):
            k = f"{variant}__{PRIMARY_ARCH}__{fold}__s42"
            if k not in cal:
                continue
            if key == "global":
                acc.setdefault(variant, []).append(cal[k]["global"]["ece_global"])
            else:
                acc.setdefault(variant, []).append(
                    statistics.fmean(t[key] for t in cal[k]["per_threshold"]))
        return acc

    raw, per_t, glob = fold_means("ece_raw"), fold_means("ece_per_threshold_t"), \
        fold_means("global")
    out += ["### 3.0 Summary (unweighted mean over the four folds)", "",
            "| variant | mean ECE raw | after per-threshold T | Δ | after global T |",
            "|---|---:|---:|---:|---:|"]
    for variant in VARIANT_LABEL:
        if variant not in raw:
            continue
        r = statistics.fmean(raw[variant])
        p = statistics.fmean(per_t[variant])
        g = statistics.fmean(glob[variant])
        out.append(f"| {VARIANT_LABEL[variant]} | {_f(r)} | {_f(p)} | "
                   f"{_f(p - r)} | {_f(g)} |")
    out.append("")

    out += ["### 3.1 Per-Threshold ECE by Fold (No Calibration Adjustment)",
            "", "Expected calibration error per CORN threshold, 15 bins, "
            "test set.", "",
            _cal_table(cal, "ece_raw"), ""]

    out += ["### 3.2 Per-Threshold ECE by Fold (Per-Threshold Temperature Scaling)",
            "", "Each threshold gets its own temperature, fit on the **model's "
            "own validation split** (never on the test set).", "",
            _cal_table(cal, "ece_per_threshold_t"), ""]

    out += ["### 3.3 Per-Threshold ECE by Fold (Single Global Temperature Scaling)",
            "",
            "| variant | fold | global T | global ECE |",
            "|---|---|---:|---:|"]
    for variant, fold in _rows_by_variant(cal):
        k = f"{variant}__{PRIMARY_ARCH}__{fold}__s42"
        if k not in cal:
            continue
        g = cal[k]["global"]
        out.append(f"| {VARIANT_LABEL[variant]} | {FOLD_LABEL[fold]} | "
                   f"{_f(g['temperature'], 2)} | {_f(g['ece_global'])} |")
    out.append("")

    out += ["### 3.4 Per-Threshold Calibration: Per-Fold Delta Comparison",
            "",
            "`per-threshold T` − `raw`; negative is an improvement.", "",
            _cal_table(cal, "delta"), ""]

    out += ["### 3.5 Reliability Diagrams (Per Threshold, Per Fold)", "",
            "> Binned reliability data for every (variant, fold, threshold) "
            "triple is in `saved/logs/calibration_new.json` under "
            "`per_threshold[*].{prev,ece_raw,temperature,ece_per_threshold_t}`. "
            "Rendered diagrams are **not produced in this run** — §3.1–§3.4 "
            "carry the same information numerically, which is what the "
            "calibration claims rest on.", ""]

    # prevalence is a property of the test fold, not of the model
    first = f"baseline_3ch__{PRIMARY_ARCH}__eyepacs__s42"
    if first in cal:
        out += ["### 3.6 Per-Threshold Class-Distribution Context", "",
                "Share of the test fold above each threshold (identical for "
                "every variant — it is a property of the fold).", "",
                "| fold | " + " | ".join(THR_LABEL) + " |",
                "|---|" + "---:|" * 4]
        for fold in FOLDS:
            k = f"baseline_3ch__{PRIMARY_ARCH}__{fold}__s42"
            if k not in cal:
                continue
            cells = [_f(t["prev"], 3)
                     for t in sorted(cal[k]["per_threshold"],
                                     key=lambda t: t["threshold"])]
            out.append(f"| {FOLD_LABEL[fold]} | " + " | ".join(cells) + " |")
        out.append("")

    return "\n".join(out) + "\n"


def gen_threshold() -> str:
    thr = _load(THR)
    if not thr:
        return ("_not yet recorded — run "
                "`scripts/phase3_analysis.py --stage all`._\n")
    lines = [
        "*Single additive bias on all four CORN logits, grid ±2.0 in 0.01 steps, "
        "50/50 stratified split of the test fold: the bias is chosen on the fit "
        "half and QWK is reported on the untouched evaluation half "
        "(`docs/methodology.md` §5.4). Source: "
        "`saved/logs/threshold_tuning_new.json` — **Block A, "
        "ConvNeXt-Tiny only**; arms B/C are §6 and are not pooled "
        "here (they would collide on `variant` with arm A).*", "",
        "| variant | fold | bias | eval-half QWK before | after | "
        "**Δ eval** | fit-half QWK (where the bias was chosen) | "
        "in-sample Δ (optimistic) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for variant, fold in _rows_by_variant(thr):
        k = f"{variant}__{PRIMARY_ARCH}__{fold}__s42"
        if k not in thr:
            continue
        v = thr[k]
        lines.append(
            f"| {VARIANT_LABEL[variant]} | {FOLD_LABEL[fold]} | "
            f"{v['best_bias']:+.2f} | "
            f"{_f(v['qwk_baseline_ev'])} | {_f(v['qwk_tuned_ev'])} | "
            f"**{_f(v['delta_qwk_ev'])}** | "
            f"{_f(v['qwk_tuned_fit'])} | {_f(v['delta_qwk_in_sample'])} |")

    lines += ["", "Mean over folds, by variant (eval-half Δ is the reported one):",
              "", "| variant | folds | mean Δ eval | mean Δ in-sample | mean |bias| |",
              "|---|---:|---:|---:|---:|"]
    for variant in VARIANT_LABEL:
        vals = [v for k, v in thr.items()
                if _key_parts(k)[0] == variant
                and _key_parts(k)[1] == PRIMARY_ARCH]

        if not vals:
            lines.append(f"| {VARIANT_LABEL[variant]} | 0 | — | — | — |")
            continue
        lines.append(
            f"| {VARIANT_LABEL[variant]} | {len(vals)} | "
            f"{_f(statistics.fmean(x['delta_qwk_ev'] for x in vals))} | "
            f"{_f(statistics.fmean(x['delta_qwk_in_sample'] for x in vals))} | "
            f"{_f(statistics.fmean(abs(x['best_bias']) for x in vals), 2)} |")
    lines.append("")
    lines.append("_Read the **eval** column only. The in-sample column is the "
                 "optimistic bound you get if you tune and report on the same "
                 "data — the gap between the two is the honest cost of "
                 "selection._")
    return "\n".join(lines) + "\n"


def _cm_stats(cm: list[list[int]]) -> dict:
    n = sum(sum(r) for r in cm)
    if n == 0:
        return {}
    dominant, dom_n = None, -1
    for t in range(5):
        for p in range(5):
            if t == p:
                continue
            if cm[t][p] > dom_n:
                dominant, dom_n = (t, p), cm[t][p]
    signed = sum((p - t) * cm[t][p] for t in range(5) for p in range(5)) / n
    far = sum(cm[t][p] for t in range(5) for p in range(5)
              if abs(t - p) >= 2) / n
    mild0 = (cm[1][0] / sum(cm[1]) * 100.0) if sum(cm[1]) else float("nan")
    return {"n": n, "dominant": dominant, "dom_pct": dom_n / n * 100.0,
            "signed": signed, "far": far * 100.0, "mild0": mild0}


def gen_failure_modes() -> str:
    rows = _matrix()
    if not rows:
        return "_no records yet._\n"
    grade = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
    out: list[str] = []

    out += ["Worst **recorded** model per held-out source (QWK ascending, "
            "over whatever `matrix_results.jsonl` holds at generation time) "
            "and its dominant error mode, computed from the record's own "
            "5×5 confusion matrix:", "",
            "| held-out source | worst recorded model | QWK | dominant "
            "off-diagonal error | true Mild called No-DR | mean signed grade "
            "error (pred − true) | ≥2-grade errors |",
            "|---|---|---:|---|---:|---:|---:|"]
    for fold in FOLDS:
        rs = [r for r in rows if r["fold"] == fold]
        if not rs:
            out.append(f"| {FOLD_LABEL[fold]} | _not yet recorded_ | — | — | — | — | — |")
            continue
        rs.sort(key=lambda r: r["metrics"]["qwk"])
        w, s = rs[0], _cm_stats(rs[0]["confusion_matrix"])
        t, p = s["dominant"]
        out.append(
            f"| {FOLD_LABEL[fold]} | `{w['id']}` ({VARIANT_LABEL.get(w['variant'], w['variant'])}, "
            f"{w['arch'].split('_')[0]}, {len(rs)} recorded rows) | "
            f"{w['metrics']['qwk']:.4f} | {grade[t]} → {grade[p]}, "
            f"{s['dom_pct']:.1f}% of the fold's samples | {s['mild0']:.1f}% | "
            f"{s['signed']:+.3f} | {s['far']:.1f}% |")
    out.append("")

    ref = [r for r in rows if r["variant"] == "baseline_3ch"
           and r["arch"] == PRIMARY_ARCH
           and r.get("block", "A") == "A"]   # arm B shares variant+arch
    if ref:
        out += ["Reference: the 3ch ConvNeXt-Tiny arm-A baseline (all four "
                "folds), same statistics:", "",
                "| held-out source | QWK | accuracy | dominant off-diagonal "
                "error | true Mild called No-DR | mean signed grade error | "
                "≥2-grade errors |",
                "|---|---:|---:|---|---:|---:|---:|"]
        for r in sorted(ref, key=lambda x: FOLDS.index(x["fold"])):
            s = _cm_stats(r["confusion_matrix"])
            t, p = s["dominant"]
            out.append(
                f"| {FOLD_LABEL[r['fold']]} | {r['metrics']['qwk']:.4f} | "
                f"{r['metrics']['accuracy']:.4f} | {grade[t]} → {grade[p]}, "
                f"{s['dom_pct']:.1f}% of samples | {s['mild0']:.1f}% | "
                f"{s['signed']:+.3f} | {s['far']:.1f}% |")
        out.append("")
    return "\n".join(out) + "\n"


def gen_backbone() -> str:
    """§5 — 3-channel baseline across backbones (block A)."""
    rows = [r for r in _matrix() if r["block"] == "A"
            and r["variant"] == "baseline_3ch"]
    if not rows:
        return "_no records yet._\n"
    by_arch: dict[str, dict[str, dict]] = {a: {} for a in ALL_ARCHS}
    for r in rows:
        by_arch.setdefault(r["arch"], {})[r["fold"]] = r
    order = sorted(by_arch,
                   key=lambda a: (len(by_arch[a]) < 4, -_qwk_a(by_arch[a])))
    base = _qwk_a(by_arch[PRIMARY_ARCH]) if PRIMARY_ARCH in by_arch else None

    lines = ["| backbone | family | EyePACS | APTOS | Messidor-2 | DDR | "
             "**QWK-A** | acc | macro-F1 | macro-AUC | Δ QWK-A vs ConvNeXt-Tiny |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arch in order:
        f = by_arch[arch]
        complete = len(f) == 4
        qa = _qwk_a(f) if complete else None
        d = ("—" if (base is None or qa is None or arch == PRIMARY_ARCH)
             else f"{qa - base:+.4f}")
        cells = " | ".join(
            f"{f[fl]['metrics']['qwk']:.4f}" if fl in f else "—" for fl in FOLDS)
        lines.append(
            f"| {_arch_label(arch)} ({len(f)}/4) | {FAMILY.get(arch, '—')} | "
            f"{cells} | "
            + (f"**{qa:.4f}**" if qa is not None else "—")
            + (f" | {_mean(f, 'accuracy'):.4f} | {_mean(f, 'macro_f1'):.4f} "
               f"| {_mean(f, 'macro_auc_roc'):.4f}" if complete else " | — | — | —")
            + f" | {d} |")
    lines += ["", "_QWK-A and the summary columns are printed only for a "
              "complete 4-fold row; a partial backbone shows its recorded "
              "folds and `—` elsewhere, so nothing is averaged over a biased "
              "subset. Δ is against ConvNeXt-Tiny's arm-A 3ch row._"]
    return "\n".join(lines) + "\n"


def _arms_table(arch: str) -> tuple[list[str], bool]:
    """One arm-comparison table for one backbone. Returns (lines, complete)."""
    rows = [r for r in _matrix() if r["arch"] == arch
            and r["variant"] in ("baseline_3ch", "arm_c_capped_sampler")
            and r["seed"] == 42]
    groups = {
        "A": [r for r in rows if r["block"] == "A"],
        "B": [r for r in rows if r["block"] == "B"
              and r["variant"] == "baseline_3ch"],
        "C": [r for r in rows if r["block"] == "B"
              and r["variant"] == "arm_c_capped_sampler"],
    }
    names = {"A": "A — delete-to-3×", "B": "B — full + √ sampler",
             "C": "C — full + capped ≤3×"}
    cls = ("No_DR", "Mild", "Moderate", "Severe", "Proliferative_DR")
    cols = ("accuracy", "macro_f1") + tuple(f"f1_{c}" for c in cls)

    def cell(rs: list[dict]) -> dict | None:
        if len(rs) < 4:
            return None
        out = {"qwk": _qwk_a({r["fold"]: r for r in rs})}
        for k in cols:
            out[k] = _mean(rs, k)
        return out

    vals = {k: cell(v) for k, v in groups.items()}
    lines = ["| arm | folds | QWK-A | acc | macro-F1 | No DR | Mild | Mod | "
             "Sev | Prolif |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k in ("A", "B", "C"):
        rs, v = groups[k], vals[k]
        if v is None:
            lines.append(f"| {names[k]} | {len(rs)}/4 | " + " | ".join(["—"] * 7)
                         + " |")
            continue
        lines.append(f"| {names[k]} | 4 | {v['qwk']:.4f} | {v['accuracy']:.4f} "
                     f"| {v['macro_f1']:.4f} | "
                     + " | ".join(f"{v[f'f1_{c}']:.4f}" for c in cls) + " |")

    for label, hi, lo in (("Δ C − A", "C", "A"), ("Δ C − B", "C", "B")):
        a, b = vals[hi], vals[lo]
        if a is None or b is None:
            lines.append(f"| {label} | — | " + " | ".join(["—"] * 7) + " |")
            continue
        diffs = [a["qwk"] - b["qwk"]] + [a[c] - b[c] for c in cols]
        lines.append(f"| {label} | — | "
                     + " | ".join(f"{d:+.4f}" for d in diffs) + " |")
    return lines, all(vals[k] is not None for k in ("A", "B", "C"))


def gen_arms() -> str:
    """§6 — the three balancing arms, on every backbone recorded so far."""
    out: list[str] = []
    for arch in ALL_ARCHS:
        lines, complete = _arms_table(arch)
        if not any("| 4 |" in ln for ln in lines):
            continue                      # nothing recorded for this arch yet
        if arch != PRIMARY_ARCH:
            out += ["", f"### Same comparison on {_arch_label(arch)}", ""]
        out += lines
        if not complete:
            out += ["", "_This backbone has no complete arm set yet — partial "
                        "arms show `n/4` and `—` rather than a mean over a "
                        "biased subset._"]
    if not out:
        return "_no arm records yet._\n"
    out += ["", "_Every cell is the unweighted mean over the four folds "
            "and is printed only when all four exist — a half-finished arm "
            "shows `—`, never a mean over a biased subset. Δ rows compare "
            "those means._"]
    return "\n".join(out) + "\n"


def gen_channel_delta() -> str:
    """§5.1 — the segmentation-channel delta on *every* backbone, not just cn_t."""
    rows = [r for r in _matrix()
            if r.get("block", "A") == "A" and r["seed"] == 42]
    variants = ["baseline_3ch", "four_ch_union", "seven_ch_lesions"]
    vlab = {"baseline_3ch": "3ch", "four_ch_union": "4ch", "seven_ch_lesions": "7ch"}
    out: list[str] = []

    def metric_table(metric: str, title: str) -> None:
        out.extend([f"**{title}**", "",
                    "| backbone | 3ch | 4ch | Δ 4−3 | 7ch | Δ 7−3 |",
                    "|---|---:|---:|---:|---:|---:|"])
        for arch in ALL_ARCHS:
            cells, vals = [], {}
            for v in variants:
                f = {r["fold"]: r for r in rows
                     if r["arch"] == arch and r["variant"] == v}
                if len(f) == 4:
                    if metric == "qwk":
                        vals[v] = _qwk_a(f)
                    else:
                        vals[v] = _mean(f, metric)
                    cells.append(f"**{vals[v]:.4f}**")
                else:
                    cells.append("—" if not f else f"_{len(f)}/4_")
            d4 = (f"{vals['four_ch_union'] - vals['baseline_3ch']:+.4f}"
                  if {"baseline_3ch", "four_ch_union"} <= set(vals) else "—")
            d7 = (f"{vals['seven_ch_lesions'] - vals['baseline_3ch']:+.4f}"
                  if {"baseline_3ch", "seven_ch_lesions"} <= set(vals) else "—")
            # header order is 3ch | 4ch | Δ4 | 7ch | Δ7
            out.append(f"| {_arch_label(arch)} | {cells[0]} | {cells[1]} "
                       f"| {d4} | {cells[2]} | {d7} |")
        out.append("")

    metric_table("qwk", "QWK-A (mean over the four folds)")
    metric_table("macro_f1", "macro-F1 (mean over the four folds)")
    out += ["_A cell is `—` unless all four folds of that "
            "`backbone × variant` cell exist, so no Δ is ever computed from a "
            "biased subset. Block A, seed 42, `saved/logs/matrix_results.jsonl`._",
            ""]
    return "\n".join(out) + "\n"


def gen_seeds() -> str:
    """§9 — seed sensitivity (block C adds seeds 43/44)."""
    rows = [r for r in _matrix() if r["arch"] == PRIMARY_ARCH
            and r["variant"] in ("baseline_3ch", "seven_ch_lesions")]
    if not rows:
        return "_no records yet — Block C runs last (bands p95/p96)._\n"
    groups: dict[tuple, dict[str, dict]] = {}
    for r in rows:
        groups.setdefault((r["block"], r["variant"], r["seed"]), {})[r["fold"]] = r
    lines = ["| block | variant | seed | folds | QWK-A | per-fold QWK |",
             "|---|---|---:|---:|---:|---|"]
    for (block, variant, seed), f in sorted(
            groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2])):
        cells = " ".join(f"{fl[:4]}={f[fl]['metrics']['qwk']:.4f}"
                         for fl in FOLDS if fl in f)
        qa = f"{_qwk_a(f):.4f}" if len(f) == 4 else "—"
        lines.append(f"| {block} | {VARIANT_LABEL.get(variant, variant)} | "
                     f"{seed} | {len(f)}/4 | {qa} | {cells} |")
    lines += ["", "_Block A/B supply seed 42; Block C supplies seeds 43 and 44. "
              "The seed spread that §9 reports is the difference between the "
              "seed-42 and seed-43/44 rows of the **same block and variant** — "
              "rows are never pooled across blocks, because Block A (balanced) "
              "and Block B (full data) are different data regimes._"]
    return "\n".join(lines) + "\n"


def _arch_label(arch: str) -> str:
    return {
        "convnext_tiny": "ConvNeXt-Tiny",
        "convnext_small": "ConvNeXt-Small",
        "deit3_small_patch16_384": "DeiT3-Small/384",
        "maxvit_tiny_tf_384": "MaxViT-Tiny/384",
        "swinv2_base_window12to24_192to384": "SwinV2-Base/384",
    }.get(arch, arch)


def _qwk_a(fold_map: dict) -> float:
    vals = [fold_map[fl]["metrics"]["qwk"] for fl in FOLDS if fl in fold_map]
    return sum(vals) / len(vals) if vals else float("nan")


def _mean(rs: list[dict] | dict, key: str) -> float:
    vals = [r["metrics"].get(key, 0.0) or 0.0
            for r in (rs.values() if isinstance(rs, dict) else rs)]
    return float(sum(vals) / len(vals)) if vals else float("nan")


GENERATORS = {
    "status": gen_status,
    "bootstrap_cis": gen_bootstrap_cis,
    "calibration": gen_calibration,
    "threshold": gen_threshold,
    "failure_modes": gen_failure_modes,
    "backbone": gen_backbone,
    "channel_delta": gen_channel_delta,
    "arms": gen_arms,
    "seeds": gen_seeds,
}


def main() -> int:
    text = RESULTS.read_text()
    n = 0
    for name, fn in GENERATORS.items():
        pat = re.compile(
            rf"(<!-- BEGIN gen:{name} -->\n).*?(<!-- END gen:{name} -->)",
            re.S)
        if not pat.search(text):
            print(f"marker gen:{name} not found — skipped")
            continue
        body = fn()
        text = pat.sub(lambda m: m.group(1) + body + m.group(2), text, count=1)
        n += 1
    # atomic replace: scripts/refresh_loop.sh may be rewriting this file at
    # the same moment, and a half-written docs/results.md would be fatal
    tmp = RESULTS.with_suffix(".md.tmp")
    tmp.write_text(text)
    os.replace(tmp, RESULTS)
    print(f"refreshed {n} generated block(s) in docs/results.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
