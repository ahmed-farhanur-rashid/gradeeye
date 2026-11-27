#!/usr/bin/env python
"""09_report.py - CSV + LaTeX tables and publication figures from COMPLETED run folders (valid DONE.json only; no GPU).

Rules enforced by this script:
  1. Uses ONLY runs with a valid DONE.json (size + sha256 verified for every listed file).
     Any partial/incomplete run folder on disk is reported as INCOMPLETE and excluded.
  2. Always shows ``n_seeds`` / ``n_folds`` present next to every aggregated row.
  3. REFUSES to average partial rows: if a (stage, arch, split) has fewer than the expected 4 LODO folds
     (eyepacs, aptos, messidor2, ddr) — or fewer than ``--expected-seeds`` when specified — its LODO summary
     row is marked ``INCOMPLETE (k/4 folds)`` and its numeric mean is set to NaN (``--`` in LaTeX), never a
     mean over a partial subset.
  4. Never touches the GPU.

Outputs under results/paper/ (tables; --out) and docs/figures/ (figures; --fig-dir):
  completeness_table.{csv,tex}   run counts per (stage, arch, fold) + incomplete folders found
  lodo_results.{csv,tex}         per-fold and 4-fold LODO summary (QWK, accuracy, macro-F1, referable-DR AUROC,
                                 id_test vs ood_test gap, 95% bootstrap CIs, n_seeds, n_folds)
  calibration_table.{csv,tex}    conditional & cumulative ECE, adaptive ECE, Brier, NLL, Brier skill score,
                                 and threshold prevalence next to every number
  <fig-dir>/
    reliability_<stage>_<arch>_<fold>_seed<seed>.png   2x4 conditional & cumulative reliability diagrams
    qwk_by_fold_<stage>.png                            per-fold QWK with 95% bootstrap CIs
    confusion_<stage>_<arch>_<fold>_seed<seed>.png     5x5 ICDR confusion matrices (id_test & ood_test)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.common.config import add_common_args, load_config  # noqa: E402
from src.common.fileio import read_json  # noqa: E402
from src.eval import calibration as CAL  # noqa: E402
from src.eval.metrics import CLASS_NAMES, compute_all_metrics, compute_confusion_matrix  # noqa: E402
from src.eval.runs import SPLITS, discover_runs, load_logits, parse_stage  # noqa: E402
from src.training.runfolder import inspect_run  # noqa: E402

EXPECTED_FOLDS = ("eyepacs", "aptos", "messidor2", "ddr")


def _softmax_free_probs(logits: np.ndarray) -> np.ndarray:
    cum = np.cumprod(1.0 / (1.0 + np.exp(-logits.astype(np.float64))), axis=1)
    p = np.empty((len(logits), 5), dtype=np.float64)
    p[:, 0] = 1.0 - cum[:, 0]
    p[:, 1:4] = cum[:, :3] - cum[:, 1:4]
    p[:, 4] = cum[:, 3]
    return np.clip(p, 0.0, 1.0)


def _decode_logits(logits: np.ndarray) -> np.ndarray:
    return (np.cumprod(1.0 / (1.0 + np.exp(-logits.astype(np.float64))), axis=1) > 0.5).sum(1)


def find_incomplete_folders(runs_root: str | Path) -> list[dict]:
    """Scan runs/<stage>/<arch>/<fold>/seed_* for folders that exist but lack a valid DONE.json."""
    root = Path(runs_root)
    bad = []
    if not root.is_dir():
        return bad
    for sd in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for ad in sorted(p for p in sd.iterdir() if p.is_dir()):
            for fd in sorted(p for p in ad.iterdir() if p.is_dir()):
                for rd in sorted(p for p in fd.iterdir() if p.is_dir() and p.name.startswith("seed_")):
                    st = inspect_run(rd)
                    if st.state != "complete" and st.has_content:
                        bad.append({
                            "stage": sd.name, "arch": ad.name, "fold": fd.name,
                            "seed": rd.name, "state": st.state, "reason": st.reason, "path": str(rd)
                        })
    return bad


def _tex_escape(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def df_to_latex_table(df: pd.DataFrame, caption: str, label: str, float_fmt: str = "{:.4f}") -> str:
    """Self-contained booktabs LaTeX table without requiring optional Jinja2 dependencies."""
    if df.empty:
        return f"% Empty table: {caption} ({label})\n"
    cols = list(df.columns)
    align = "l" * min(4, len(cols)) + "r" * max(0, len(cols) - 4)
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{_tex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{align}}}",
        r"\toprule",
        " & ".join(_tex_escape(c) for c in cols) + r" \\",
        r"\midrule",
    ]
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if v is None or (isinstance(v, (float, np.floating)) and np.isnan(v)):
                cells.append("--")
            elif isinstance(v, (float, np.floating)):
                cells.append(float_fmt.format(float(v)))
            else:
                cells.append(_tex_escape(str(v)))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def build_completeness_table(runs, incomplete: list[dict], expected_folds=EXPECTED_FOLDS,
                             expected_seeds: int = 1) -> pd.DataFrame:
    groups: dict[tuple[str, str], dict[str, list[int]]] = {}
    for r in runs:
        groups.setdefault((r.stage, r.arch), {f: [] for f in expected_folds})
        groups[(r.stage, r.arch)].setdefault(r.fold, []).append(r.seed)
    for b in incomplete:
        groups.setdefault((b["stage"], b["arch"]), {f: [] for f in expected_folds})

    rows = []
    for (stage, arch), by_fold in sorted(groups.items()):
        variant, pool = parse_stage(stage)
        row: dict = {"stage": stage, "variant": variant, "pool": pool, "arch": arch}
        n_total = 0
        n_folds_complete = 0
        for f in expected_folds:
            seeds_f = sorted(by_fold.get(f, []))
            n_total += len(seeds_f)
            if len(seeds_f) >= expected_seeds:
                n_folds_complete += 1
            row[f"{f}_seeds"] = f"{len(seeds_f)}/{expected_seeds}" + (
                f" ({','.join(map(str, seeds_f))})" if seeds_f else ""
            )
        n_inc = sum(1 for b in incomplete if b["stage"] == stage and b["arch"] == arch)
        row["n_runs_present"] = n_total
        row["n_expected"] = len(expected_folds) * expected_seeds
        row["n_incomplete_excluded"] = n_inc
        row["status"] = "COMPLETE" if (n_folds_complete == len(expected_folds) and n_inc == 0) \
            else f"INCOMPLETE ({n_folds_complete}/{len(expected_folds)} folds)"
        rows.append(row)
    return pd.DataFrame(rows)


def build_lodo_tables(runs, *, expected_folds=EXPECTED_FOLDS, expected_seeds: int = 1,
                      n_boot: int = 200, boot_seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (per_run_df, summary_df) where summary_df refuses to average partial fold/seed rows."""
    per_run = []
    for r in runs:
        variant, pool = parse_stage(r.stage)
        split_cache = {}
        for split in SPLITS:
            z = load_logits(r.path, split)
            y = z["labels"]
            pred = _decode_logits(z["logits"])
            proba = _softmax_free_probs(z["logits"])
            m = compute_all_metrics(y, pred, proba)
            groups = z.get("patient_id")
            ci = {}
            if n_boot > 0 and split != "val" and len(y) > 0:
                W = CAL.bootstrap_weights(len(y), n_boot, boot_seed, groups=groups)
                oh = np.zeros((len(y), 25), np.float32)
                oh[np.arange(len(y)), y * 5 + pred] = 1.0
                cms = (W @ oh).reshape(-1, 5, 5)
                qwk_b = CAL.qwk_from_conf(cms)
                valid_q = qwk_b[~np.isnan(qwk_b)]
                if len(valid_q):
                    ci["qwk_lo"] = float(np.percentile(valid_q, 2.5))
                    ci["qwk_hi"] = float(np.percentile(valid_q, 97.5))
            split_cache[split] = (m, ci, int(len(y)))
        for split in ("id_test", "ood_test"):
            m, ci, n = split_cache[split]
            gap_qwk = float(split_cache["id_test"][0]["qwk"] - split_cache["ood_test"][0]["qwk"])
            per_run.append({
                "stage": r.stage, "variant": variant, "pool": pool, "arch": r.arch, "fold": r.fold,
                "seed": r.seed, "split": split, "n": n,
                "qwk": float(m["qwk"]),
                "qwk_lo": ci.get("qwk_lo", float("nan")),
                "qwk_hi": ci.get("qwk_hi", float("nan")),
                "accuracy": float(m["accuracy"]),
                "macro_f1": float(m["macro_f1"]),
                "auroc_referable_dr": float(m.get("auroc_referable_dr", float("nan"))),
                "id_minus_ood_qwk": gap_qwk,
            })
    df_runs = pd.DataFrame(per_run)
    if df_runs.empty:
        return df_runs, pd.DataFrame()

    # Aggregate over seeds per (stage, arch, fold, split), then across folds per (stage, arch, split).
    # Refuse to average if n_seeds < expected_seeds or n_folds < len(expected_folds)!
    fold_rows = []
    for (stage, arch, fold, split), g in df_runs.groupby(["stage", "arch", "fold", "split"], sort=True):
        variant, pool = parse_stage(stage)
        n_s = len(g)
        complete_seeds = n_s >= expected_seeds
        fold_rows.append({
            "stage": stage, "variant": variant, "pool": pool, "arch": arch, "fold": fold, "split": split,
            "n_runs": f"{n_s}/{expected_seeds}",
            "status": "COMPLETE" if complete_seeds else f"INCOMPLETE ({n_s}/{expected_seeds} seeds)",
            "qwk": float(g["qwk"].mean()) if complete_seeds else float("nan"),
            "qwk_std": float(g["qwk"].std(ddof=1)) if (complete_seeds and n_s > 1) else float("nan"),
            "qwk_lo": float(g["qwk_lo"].mean()) if complete_seeds else float("nan"),
            "qwk_hi": float(g["qwk_hi"].mean()) if complete_seeds else float("nan"),
            "accuracy": float(g["accuracy"].mean()) if complete_seeds else float("nan"),
            "macro_f1": float(g["macro_f1"].mean()) if complete_seeds else float("nan"),
            "auroc_referable_dr": float(g["auroc_referable_dr"].mean()) if complete_seeds else float("nan"),
            "id_minus_ood_qwk": float(g["id_minus_ood_qwk"].mean()) if complete_seeds else float("nan"),
        })
    df_folds = pd.DataFrame(fold_rows)

    mean_rows = []
    for (stage, arch, split), g in df_folds.groupby(["stage", "arch", "split"], sort=True):
        variant, pool = parse_stage(stage)
        present_complete = g[g["status"] == "COMPLETE"]
        folds_present = set(present_complete["fold"])
        all_folds_ok = all(f in folds_present for f in expected_folds) and len(present_complete) == len(expected_folds)
        mean_rows.append({
            "stage": stage, "variant": variant, "pool": pool, "arch": arch, "fold": "LODO_MEAN", "split": split,
            "n_runs": f"{len(present_complete)}/{len(expected_folds)} folds",
            "status": "COMPLETE" if all_folds_ok else f"INCOMPLETE ({len(present_complete)}/{len(expected_folds)} folds)",
            "qwk": float(present_complete["qwk"].mean()) if all_folds_ok else float("nan"),
            "qwk_std": float(present_complete["qwk"].std(ddof=1)) if all_folds_ok else float("nan"),
            "qwk_lo": float("nan"),
            "qwk_hi": float("nan"),
            "accuracy": float(present_complete["accuracy"].mean()) if all_folds_ok else float("nan"),
            "macro_f1": float(present_complete["macro_f1"].mean()) if all_folds_ok else float("nan"),
            "auroc_referable_dr": float(present_complete["auroc_referable_dr"].mean()) if all_folds_ok else float("nan"),
            "id_minus_ood_qwk": float(present_complete["id_minus_ood_qwk"].mean()) if all_folds_ok else float("nan"),
        })
    summary_df = pd.concat([df_folds, pd.DataFrame(mean_rows)], ignore_index=True)
    return df_runs, summary_df


def build_calibration_table_and_cache(runs, cal_dir: Path, bins: int = 15, min_per_class: int = 20) -> tuple[pd.DataFrame, dict]:
    """Load or compute per-run calibration dicts (no GPU) and return (threshold_df, per_run_cal_dict)."""
    rows = []
    cache = {}
    for r in runs:
        p = cal_dir / r.stage / r.arch / r.fold / f"seed_{r.seed}.json"
        if p.exists():
            res = read_json(p)
        else:
            val = load_logits(r.path, "val")
            meta_p = r.path / "meta.json"
            meta = read_json(meta_p) if meta_p.exists() else None
            cal = CAL.fit_calibrators(val["logits"], val["labels"], min_per_class=min_per_class, meta=meta)
            methods = CAL.methods_for_cal(cal)
            res = {"stage": r.stage, "arch": r.arch, "fold": r.fold, "seed": r.seed, "calibrators": cal,
                   "methods": list(methods), "splits": {}}
            for sp in ("val", "id_test", "ood_test"):
                z = load_logits(r.path, sp)
                res["splits"][sp] = {m: CAL.evaluate_method(z["logits"], z["labels"], m, cal, bins) for m in methods}
        cache[(r.stage, r.arch, r.fold, r.seed)] = res
        variant, pool = parse_stage(r.stage)
        for sp in ("id_test", "ood_test"):
            for method, ev in res["splits"].get(sp, {}).items():
                dec = ev["decoded"]
                for view in ("cond", "cum"):
                    for k in range(CAL.K):
                        pt = ev["per_threshold"][f"{view}_{k}"]
                        rows.append({
                            "stage": r.stage, "variant": variant, "pool": pool, "arch": r.arch,
                            "fold": r.fold, "seed": r.seed, "split": sp, "method": method,
                            "view": view, "threshold": f"y>{k}",
                            "n": pt["n"],
                            "prevalence": pt.get("prevalence", pt.get("base_rate")),
                            "ece": pt["ece"],
                            "adaptive_ece": pt.get("adaptive_ece", float("nan")),
                            "brier": pt["brier"],
                            "brier_skill_score": pt.get("brier_skill_score", float("nan")),
                            "nll": pt["nll"],
                            "decoded_qwk": dec["qwk"],
                            "classwise_ece_mean": dec.get("classwise_ece_mean", float("nan")),
                        })
    return pd.DataFrame(rows), cache


def plot_figures(runs, cal_cache: dict, summary_df: pd.DataFrame, fig_dir: Path) -> list[str]:
    """Generate reliability diagrams, per-fold QWK plots, and 5x5 confusion matrices using matplotlib Agg."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:  # noqa: BLE001
        print(f"[report] matplotlib unavailable ({e}); skipping figure generation")
        return []

    fig_dir.mkdir(parents=True, exist_ok=True)
    written: list[str] = []

    # 1. Reliability diagrams (2 rows: cond vs cum; 4 cols: thresholds y>0..y>3) + Confusion matrices per run
    for r in runs:
        res = cal_cache.get((r.stage, r.arch, r.fold, r.seed))
        if res and "ood_test" in res["splits"]:
            sp_data = res["splits"]["ood_test"]
            fig, axes = plt.subplots(2, 4, figsize=(14, 6.5), sharex=True, sharey=True)
            for r_idx, view in enumerate(("cond", "cum")):
                view_label = "Conditional P(y>k|y>=k)" if view == "cond" else "Cumulative P(y>k)"
                for k in range(4):
                    ax = axes[r_idx, k]
                    ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1, label="Ideal")
                    for m_name, color in (("raw", "#d95f02"), ("temperature", "#1b9e77"), ("bias", "#7570b3")):
                        if m_name not in sp_data:
                            continue
                        bins = sp_data[m_name]["reliability"].get(f"{view}_{k}", [])
                        xs = [b[3] for b in bins if b[2] > 0 and b[3] is not None]
                        ys = [b[4] for b in bins if b[2] > 0 and b[4] is not None]
                        pt = sp_data[m_name]["per_threshold"][f"{view}_{k}"]
                        if xs:
                            ax.plot(xs, ys, marker="o", markersize=3.5, linewidth=1.3, color=color,
                                    label=f"{m_name} (ECE={pt['ece']:.3f})")
                    pt_raw = sp_data["raw"]["per_threshold"][f"{view}_{k}"]
                    prev = pt_raw.get("prevalence", pt_raw.get("base_rate", float("nan")))
                    ax.set_title(f"{view_label}\ny>{k} (prev={prev:.3f}, n={pt_raw['n']})", fontsize=8.5)
                    ax.set_xlim(0, 1)
                    ax.set_ylim(0, 1)
                    ax.legend(fontsize=6.5, loc="upper left")
                    if r_idx == 1:
                        ax.set_xlabel("Mean predicted probability")
                    if k == 0:
                        ax.set_ylabel("Empirical fraction positive")
            fig.suptitle(f"Reliability Diagrams (ood_test) — {r.stage} / {r.arch} / {r.fold} / seed_{r.seed}", fontsize=10)
            fig.tight_layout()
            rel_p = fig_dir / f"reliability_{r.stage}_{r.arch}_{r.fold}_seed{r.seed}.png"
            fig.savefig(rel_p, dpi=150)
            plt.close(fig)
            written.append(str(rel_p))

        # Confusion matrix for id_test & ood_test
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
        for ax, sp in zip(axes, ("id_test", "ood_test")):
            z = load_logits(r.path, sp)
            cm = compute_confusion_matrix(z["labels"], _decode_logits(z["logits"]))
            row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
            cm_norm = cm / row_sums
            im = ax.imshow(cm_norm, vmin=0.0, vmax=1.0, cmap="Blues")
            ax.set_xticks(range(5), [c[:6] for c in CLASS_NAMES], rotation=30, fontsize=8)
            ax.set_yticks(range(5), [c[:6] for c in CLASS_NAMES], fontsize=8)
            ax.set_xlabel("Predicted ICDR grade")
            ax.set_ylabel("True ICDR grade")
            ax.set_title(f"{sp} (n={len(z['labels'])})", fontsize=9.5)
            for i in range(5):
                for j in range(5):
                    ax.text(j, i, f"{cm[i, j]}\n({cm_norm[i, j] * 100:.0f}%)",
                            ha="center", va="center", fontsize=6.5,
                            color="white" if cm_norm[i, j] > 0.55 else "black")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.suptitle(f"Confusion Matrices — {r.stage} / {r.arch} / {r.fold} / seed_{r.seed}", fontsize=10)
        fig.tight_layout()
        cm_p = fig_dir / f"confusion_{r.stage}_{r.arch}_{r.fold}_seed{r.seed}.png"
        fig.savefig(cm_p, dpi=150)
        plt.close(fig)
        written.append(str(cm_p))

    # 2. Per-fold QWK bar chart with 95% CIs per stage
    if not summary_df.empty:
        sub_all = summary_df[(summary_df["fold"] != "LODO_MEAN") & (summary_df["split"] == "ood_test")]
        for stage, g_stage in sub_all.groupby("stage"):
            fig, ax = plt.subplots(figsize=(8.5, 4.5))
            archs = sorted(g_stage["arch"].unique())
            folds = [f for f in EXPECTED_FOLDS if f in set(g_stage["fold"])]
            x = np.arange(len(folds))
            width = 0.8 / max(len(archs), 1)
            for idx, arch in enumerate(archs):
                ga = g_stage[g_stage["arch"] == arch].set_index("fold")
                ys, yerr_lo, yerr_hi = [], [], []
                for f in folds:
                    if f in ga.index and pd.notna(ga.loc[f, "qwk"]):
                        q = float(ga.loc[f, "qwk"])
                        lo = float(ga.loc[f, "qwk_lo"]) if pd.notna(ga.loc[f, "qwk_lo"]) else q
                        hi = float(ga.loc[f, "qwk_hi"]) if pd.notna(ga.loc[f, "qwk_hi"]) else q
                        ys.append(q)
                        yerr_lo.append(max(0.0, q - lo))
                        yerr_hi.append(max(0.0, hi - q))
                    else:
                        ys.append(0.0)
                        yerr_lo.append(0.0)
                        yerr_hi.append(0.0)
                offset = (idx - (len(archs) - 1) / 2.0) * width
                ax.bar(x + offset, ys, width=width, yerr=[yerr_lo, yerr_hi], capsize=3, label=arch)
            ax.set_xticks(x, folds)
            ax.set_ylim(0.0, 1.0)
            ax.set_ylabel("OOD Test QWK (with 95% CI)")
            ax.set_title(f"Per-Fold LODO OOD QWK — stage={stage}")
            ax.legend(fontsize=8)
            fig.tight_layout()
            qwk_p = fig_dir / f"qwk_by_fold_{stage}.png"
            fig.savefig(qwk_p, dpi=150)
            plt.close(fig)
            written.append(str(qwk_p))

    return written


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(ap)
    ap.add_argument("--runs-root", default="runs")
    ap.add_argument("--cal-dir", default="results/calibration")
    ap.add_argument("--out", default="results/paper")
    ap.add_argument("--fig-dir", default="docs/figures")
    ap.add_argument("--stages", nargs="+", default=None)
    ap.add_argument("--archs", nargs="+", default=None)
    ap.add_argument("--folds", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--expected-seeds", type=int, default=None,
                    help="expected seeds per (stage, arch, fold); defaults to len(seeds) in configs/train.yaml")
    ap.add_argument("--bootstrap", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)

    cfg = load_config(args.config or "configs/train.yaml", overrides=args.overrides)
    expected_seeds = args.expected_seeds or len(cfg.get("seeds", [42]))
    expected_folds = tuple(args.folds or cfg.get("folds", list(EXPECTED_FOLDS)))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    runs = discover_runs(args.runs_root, args.stages, args.archs, args.folds, args.seeds, verify=not args.no_verify)
    incomplete = find_incomplete_folders(args.runs_root)
    print(f"[report] {len(runs)} complete runs (valid DONE.json); {len(incomplete)} incomplete folders excluded")
    for b in incomplete:
        print(f"  !! EXCLUDED incomplete folder: {b['path']} ({b['state']}: {b['reason']})")
    if not runs:
        return 1

    comp_df = build_completeness_table(runs, incomplete, expected_folds=expected_folds, expected_seeds=expected_seeds)
    comp_df.to_csv(out / "completeness_table.csv", index=False)
    (out / "completeness_table.tex").write_text(
        df_to_latex_table(comp_df, "Run Completeness Matrix (valid DONE.json only)", "tab:completeness")
    )

    per_run_df, lodo_df = build_lodo_tables(
        runs, expected_folds=expected_folds, expected_seeds=expected_seeds,
        n_boot=args.bootstrap, boot_seed=args.seed
    )
    per_run_df.to_csv(out / "per_run_results.csv", index=False)
    lodo_df.to_csv(out / "lodo_results.csv", index=False)
    (out / "lodo_results.tex").write_text(
        df_to_latex_table(
            lodo_df,
            "Leave-One-Dataset-Out (LODO) Results (partial rows refused)",
            "tab:lodo_results",
        )
    )

    cal_df, cal_cache = build_calibration_table_and_cache(runs, Path(args.cal_dir))
    cal_df.to_csv(out / "calibration_table.csv", index=False)
    (out / "calibration_table.tex").write_text(
        df_to_latex_table(
            cal_df,
            "Per-Threshold Conditional and Cumulative Calibration (with Prevalence)",
            "tab:calibration",
        )
    )

    figs = []
    fig_dir = Path(args.fig_dir)
    if not args.no_figures:
        figs = plot_figures(runs, cal_cache, lodo_df, fig_dir)
    print(f"[report] wrote tables to {out}/ and {len(figs)} figures to {fig_dir}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

