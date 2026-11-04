"""Probability calibration of CORN logits (numpy only; used by scripts/08_calibration.py).

DEFINITIONS (stated explicitly)
-------------------------------
CORN reformulates 5-class ordinal grading (y in {0, 1, 2, 3, 4}) into K = 4 rank-threshold logits
z_0, z_1, z_2, z_3. Two probability definitions exist and must never be conflated:

  1. CONDITIONAL probability (what CORN trains on the eligible subset {i : y_i >= k}):
         p_k = sigma(z_k) = P(y > k | y >= k)
     Evaluated on the eligible subset {i : y_i >= k} against binary target 1[y_i > k].

  2. CUMULATIVE (unconditional marginal exceedance) probability (what CORN decoding consumes):
         P(y > k) = prod_{j <= k} sigma(z_j) = prod_{j <= k} p_j
     Evaluated on ALL N images against binary target 1[y_i > k]. By construction,
     P(y > 0) >= P(y > 1) >= P(y > 2) >= P(y > 3).
     The 5 class probabilities are:
         P(y = 0) = 1 - P(y > 0),
         P(y = c) = P(y > c - 1) - P(y > c)   for c in {1, 2, 3},
         P(y = 4) = P(y > 3).

CALIBRATION METHODS (fitted on VAL ONLY, never on id_test / ood_test)
---------------------------------------------------------------------
  * raw                : z_k unchanged
  * global_temperature : z_k -> z_k / T_global  (single scalar T_global > 0 across all 4 thresholds,
                         minimising total conditional binary NLL on val)
  * temperature        : z_k -> z_k / T_k       (one T_k > 0 per threshold k, minimising conditional
                         binary NLL on {y >= k} of val)
  * bias               : z_k -> z_k + b_k       (one additive logit shift b_k per threshold k, fitted
                         on {y >= k} of val; compensates prior / sampling / weighting shifts)
  * analytic_prior     : z_k -> z_k - log(w_pos_k / w_neg_k)  (exact analytic correction for runs
                         trained with per-threshold class weights [w_neg_k, w_pos_k], read from
                         meta.json; requires zero validation fitting)

METRICS REPORTED (always paired with threshold/class prevalence)
----------------------------------------------------------------
Rare thresholds (e.g. y > 3, ~2% prevalence) make equal-width ECE look artificially small because
almost all predictions sit near 0. Every threshold report therefore includes ``prevalence`` (base rate)
right next to:
  * ``ece``               : equal-width Expected Calibration Error (M bins on [0, 1])
  * ``adaptive_ece``      : equal-mass (quantile) ECE (M bins with ~N/M samples each)
  * ``brier``             : mean squared error E[(p - t)^2]
  * ``brier_ref``         : prevalence reference Brier score prev * (1 - prev)
  * ``brier_skill_score`` : 1 - brier / brier_ref  (BSS vs prevalence; > 0 beats predicting prevalence)
  * ``nll``               : binary negative log-likelihood
Plus 5-class metrics on the decoded distribution P(y = c):
  * ``classwise_ece_per_class`` (5 values), ``classwise_ece_mean``, and ``class_prevalences`` (5 values).

Bootstrap CIs resample either patient clusters (default when patient_id / group_key is available) or
individual images, keeping the val-fitted calibrators fixed.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar

K = 4
NUM_CLASSES = 5
BASE_METHODS = ("raw", "global_temperature", "temperature", "bias")
ALL_METHODS = ("raw", "global_temperature", "temperature", "bias", "analytic_prior")
METHODS = BASE_METHODS


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=np.float64)))


def _nll(z, t) -> float:
    s = (2.0 * t - 1.0) * z
    return float(np.mean(np.logaddexp(0.0, -s)))


def fit_temperature(z, t, bounds=(0.05, 20.0)) -> float:
    r = minimize_scalar(lambda lt: _nll(z / np.exp(lt), t), bounds=(np.log(bounds[0]), np.log(bounds[1])),
                        method="bounded", options={"xatol": 1e-4})
    return float(np.exp(r.x))


def fit_global_temperature(val_logits: np.ndarray, val_labels: np.ndarray, bounds=(0.05, 20.0)) -> float:
    """Single temperature T_global > 0 shared across all K=4 conditional thresholds on val."""
    zs, ts = [], []
    for k in range(K):
        el = val_labels >= k
        if np.any(el):
            zs.append(val_logits[el, k].astype(np.float64))
            ts.append((val_labels[el] > k).astype(np.float64))
    if not zs:
        return 1.0
    z_all = np.concatenate(zs)
    t_all = np.concatenate(ts)
    return fit_temperature(z_all, t_all, bounds=bounds)


def fit_bias(z, t, bounds=(-10.0, 10.0)) -> float:
    r = minimize_scalar(lambda b: _nll(z + b, t), bounds=bounds, method="bounded", options={"xatol": 1e-4})
    return float(r.x)


def extract_analytic_log_ratio(meta: dict | None) -> list[float] | None:
    """Return [log(w_pos_k / w_neg_k) for k in 0..3] from meta.json if the run used class_weights."""
    if not isinstance(meta, dict):
        return None
    ratios = meta.get("w_pos_over_w_neg") or meta.get("class_weight_pos_over_neg")
    if isinstance(ratios, list) and len(ratios) == K:
        return [float(math.log(max(float(r), 1e-12))) for r in ratios]
    tbl = meta.get("class_weight_table")
    if isinstance(tbl, list) and len(tbl) == K:
        return [float(math.log(max(float(w[1]) / max(float(w[0]), 1e-12), 1e-12))) for w in tbl]
    return None


def fit_calibrators(val_logits: np.ndarray, val_labels: np.ndarray, min_per_class: int = 20,
                    meta: dict | None = None) -> dict:
    """Fit global temperature, per-threshold T_k, and per-threshold b_k on VAL ONLY, plus optional analytic log(w_pos/w_neg)."""
    T, b, ok, n_pos, n_neg = np.ones(K), np.zeros(K), [], [], []
    for k in range(K):
        el = val_labels >= k
        z, t = val_logits[el, k].astype(np.float64), (val_labels[el] > k).astype(np.float64)
        npos, nneg = int(t.sum()), int((1 - t).sum())
        n_pos.append(npos)
        n_neg.append(nneg)
        good = npos >= min_per_class and nneg >= min_per_class
        ok.append(bool(good))
        if good:
            T[k] = fit_temperature(z, t)
            b[k] = fit_bias(z, t)
    t_glob = fit_global_temperature(val_logits, val_labels) if any(ok) else 1.0
    analytic_log_ratio = extract_analytic_log_ratio(meta)
    return {
        "T_global": float(t_glob),
        "T": T.tolist(),
        "b": b.tolist(),
        "analytic_log_w_pos_over_w_neg": analytic_log_ratio,
        "ok": ok,
        "val_n_pos": n_pos,
        "val_n_neg": n_neg,
        "min_per_class": min_per_class,
    }


def methods_for_cal(cal: dict) -> tuple[str, ...]:
    if cal.get("analytic_log_w_pos_over_w_neg") is not None:
        return ALL_METHODS
    return BASE_METHODS


def adjust(logits: np.ndarray, method: str, cal: dict) -> np.ndarray:
    z = logits.astype(np.float64)
    if method == "raw":
        return z
    if method == "global_temperature":
        return z / float(cal.get("T_global", 1.0))
    if method == "temperature":
        return z / np.asarray(cal["T"], dtype=np.float64)[None, :]
    if method == "bias":
        return z + np.asarray(cal["b"], dtype=np.float64)[None, :]
    if method == "analytic_prior":
        lr = cal.get("analytic_log_w_pos_over_w_neg")
        if lr is None:
            raise ValueError("analytic_prior requested, but cal has no analytic_log_w_pos_over_w_neg")
        return z - np.asarray(lr, dtype=np.float64)[None, :]
    raise ValueError(f"Unknown calibration method: {method!r}")


def cum_probs(z: np.ndarray) -> np.ndarray:
    return np.cumprod(sigmoid(z), axis=1)


def class_probs(z: np.ndarray) -> np.ndarray:
    """5-class probability distribution P(y = c) from cumulative CORN probabilities P(y > k)."""
    cp = cum_probs(z)
    out = np.empty((len(z), NUM_CLASSES), dtype=np.float64)
    out[:, 0] = 1.0 - cp[:, 0]
    out[:, 1:4] = cp[:, :3] - cp[:, 1:4]
    out[:, 4] = cp[:, 3]
    return np.clip(out, 0.0, 1.0)


def decode(z: np.ndarray) -> np.ndarray:
    return (cum_probs(z) > 0.5).sum(1)


def ece_bins(conf: np.ndarray, target: np.ndarray, n_bins: int = 15):
    """Equal-width ECE on [0, 1]; returns (ece, bins) where each bin is (lo, hi, count, mean_conf, frac_pos)."""
    if len(conf) == 0:
        return float("nan"), []
    idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    ece, rows = 0.0, []
    for j in range(n_bins):
        m = idx == j
        c = int(m.sum())
        if c == 0:
            rows.append((j / n_bins, (j + 1) / n_bins, 0, None, None))
            continue
        mc, fp = float(conf[m].mean()), float(target[m].mean())
        ece += c / len(conf) * abs(mc - fp)
        rows.append((j / n_bins, (j + 1) / n_bins, c, mc, fp))
    return float(ece), rows


def adaptive_ece_bins(conf: np.ndarray, target: np.ndarray, n_bins: int = 15):
    """Equal-mass (quantile) ECE: splits sorted predictions into ``n_bins`` contiguous chunks of ~equal size."""
    n = len(conf)
    if n == 0:
        return float("nan"), []
    order = np.argsort(conf, kind="stable")
    chunks = np.array_split(order, min(n_bins, n))
    ece, rows = 0.0, []
    for ch in chunks:
        if len(ch) == 0:
            continue
        c = int(len(ch))
        mc = float(conf[ch].mean())
        fp = float(target[ch].mean())
        lo, hi = float(conf[ch[0]]), float(conf[ch[-1]])
        ece += (c / n) * abs(mc - fp)
        rows.append((lo, hi, c, mc, fp))
    return float(ece), rows


def brier_and_skill(conf: np.ndarray, target: np.ndarray) -> tuple[float, float, float]:
    """Return (brier, brier_ref, brier_skill_score) where brier_ref = prev * (1 - prev)."""
    if len(conf) == 0:
        return float("nan"), float("nan"), float("nan")
    brier = float(np.mean((conf - target) ** 2))
    prev = float(target.mean())
    brier_ref = prev * (1.0 - prev)
    bss = float(1.0 - brier / brier_ref) if brier_ref > 1e-12 else float("nan")
    return brier, brier_ref, bss


def classwise_ece(probs_5: np.ndarray, y: np.ndarray, n_bins: int = 15) -> dict:
    """Class-wise ECE across the 5 ICDR grades, paired with each grade's prevalence."""
    if len(y) == 0:
        return {"per_class": [float("nan")] * NUM_CLASSES, "mean": float("nan"),
                "class_prevalences": [float("nan")] * NUM_CLASSES}
    per_cls, prevs = [], []
    for c in range(NUM_CLASSES):
        tgt = (y == c).astype(np.float64)
        prevs.append(float(tgt.mean()))
        e, _ = ece_bins(probs_5[:, c], tgt, n_bins=n_bins)
        per_cls.append(float(e))
    return {"per_class": per_cls, "mean": float(np.mean(per_cls)), "class_prevalences": prevs}


def view_arrays(z: np.ndarray, y: np.ndarray, k: int, view: str):
    """(confidence, target, eligible_mask) of threshold k for the 'cond' or 'cum' view."""
    if view == "cond":
        el = y >= k
        return sigmoid(z[el, k]), (y[el] > k).astype(np.float64), el
    el = np.ones(len(y), bool)
    return cum_probs(z)[:, k], (y > k).astype(np.float64), el


def confusion(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return np.bincount(y * NUM_CLASSES + pred, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)


def qwk_from_conf(cm: np.ndarray) -> np.ndarray:
    """Quadratic weighted kappa for (..., 5, 5) confusion matrices."""
    cm = np.asarray(cm, dtype=np.float64)
    n = cm.sum((-1, -2), keepdims=True)
    i = np.arange(NUM_CLASSES)
    w = ((i[:, None] - i[None, :]) / (NUM_CLASSES - 1)) ** 2
    exp = cm.sum(-1, keepdims=True) * cm.sum(-2, keepdims=True) / np.maximum(n, 1)
    num, den = (w * cm).sum((-1, -2)), (w * exp).sum((-1, -2))
    return 1.0 - num / np.maximum(den, 1e-12)


def macro_f1_from_conf(cm: np.ndarray) -> np.ndarray:
    cm = np.asarray(cm, dtype=np.float64)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    prec = tp / np.maximum(cm.sum(-2), 1e-12)
    rec = tp / np.maximum(cm.sum(-1), 1e-12)
    f1 = np.where(prec + rec > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    return f1.mean(-1)


def evaluate_method(logits: np.ndarray, y: np.ndarray, method: str, cal: dict, n_bins: int = 15) -> dict:
    z = adjust(logits, method, cal)
    p5 = class_probs(z)
    cw = classwise_ece(p5, y, n_bins=n_bins)
    out = {"decoded": {}, "classwise_ece": cw, "per_threshold": {}, "reliability": {}, "adaptive_reliability": {}}
    cm = confusion(y, decode(z))
    out["decoded"] = {
        "qwk": float(qwk_from_conf(cm)),
        "macro_f1": float(macro_f1_from_conf(cm)),
        "accuracy": float(np.trace(cm) / max(cm.sum(), 1)),
        "confusion": cm.tolist(),
        "classwise_ece_mean": cw["mean"],
        "classwise_ece_per_class": cw["per_class"],
        "class_prevalences": cw["class_prevalences"],
    }
    for view in ("cond", "cum"):
        for k in range(K):
            conf, tgt, _ = view_arrays(z, y, k, view)
            e, bins = ece_bins(conf, tgt, n_bins)
            ae, abins = adaptive_ece_bins(conf, tgt, n_bins)
            brier, brier_ref, bss = brier_and_skill(conf, tgt)
            eps = 1e-12
            nll = float(-np.mean(tgt * np.log(np.clip(conf, eps, 1)) + (1 - tgt) * np.log(np.clip(1 - conf, eps, 1)))) \
                if len(conf) else float("nan")
            prev = float(tgt.mean()) if len(conf) else float("nan")
            out["per_threshold"][f"{view}_{k}"] = {
                "n": int(len(conf)),
                "prevalence": prev,
                "base_rate": prev,
                "mean_conf": float(conf.mean()) if len(conf) else float("nan"),
                "ece": e,
                "adaptive_ece": ae,
                "brier": brier,
                "brier_ref": brier_ref,
                "brier_skill_score": bss,
                "nll": nll,
            }
            out["reliability"][f"{view}_{k}"] = bins
            out["adaptive_reliability"][f"{view}_{k}"] = abins
    return out


def bootstrap_weights(n: int, n_boot: int, seed: int, groups: np.ndarray | None = None) -> np.ndarray:
    """(n_boot, n) float32 resample weights.

    If ``groups`` (e.g. patient IDs) is given, resamples clusters (patients) with replacement and assigns
    every image in a cluster the number of times its cluster was drawn (cluster bootstrap).
    Otherwise resamples individual images with replacement.
    """
    rng = np.random.default_rng(seed)
    if groups is None:
        W = np.empty((n_boot, n), np.float32)
        for b in range(n_boot):
            W[b] = np.bincount(rng.integers(0, n, size=n), minlength=n)
        return W
    g_arr = np.asarray(groups, dtype=str)
    _, inv = np.unique(g_arr, return_inverse=True)
    n_groups = int(inv.max()) + 1 if len(inv) else 0
    W = np.empty((n_boot, n), np.float32)
    for b in range(n_boot):
        g_counts = np.bincount(rng.integers(0, n_groups, size=n_groups), minlength=n_groups)
        W[b] = g_counts[inv]
    return W


def bootstrap_method(logits: np.ndarray, y: np.ndarray, method: str, cal: dict, n_boot: int, seed: int,
                     n_bins: int = 15, W: np.ndarray | None = None, groups: np.ndarray | None = None) -> dict:
    """95 % percentile CIs for QWK, macro-F1, accuracy, and per-threshold ECE/Brier/NLL/BSS (cond + cum)."""
    n = len(y)
    if W is None:
        W = bootstrap_weights(n, n_boot, seed, groups=groups)
    z = adjust(logits, method, cal)
    pred = decode(z)
    oh = np.zeros((n, NUM_CLASSES ** 2), np.float32)
    oh[np.arange(n), y * NUM_CLASSES + pred] = 1.0
    cms = (W @ oh).reshape(-1, NUM_CLASSES, NUM_CLASSES)
    tot_all = np.maximum(cms.sum((-1, -2)), 1.0)
    stats = {
        "qwk": qwk_from_conf(cms),
        "macro_f1": macro_f1_from_conf(cms),
        "accuracy": np.diagonal(cms, axis1=-2, axis2=-1).sum(-1) / tot_all,
    }
    eps = 1e-12
    for view in ("cond", "cum"):
        for k in range(K):
            conf, tgt, el = view_arrays(z, y, k, view)
            if len(conf) == 0:
                continue
            Ws = W[:, el]
            tot = np.maximum(Ws.sum(1), 1.0)
            idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
            M = np.zeros((len(conf), n_bins), np.float32)
            M[np.arange(len(conf)), idx] = 1.0
            s_conf = Ws @ (M * conf[:, None].astype(np.float32))
            s_tgt = Ws @ (M * tgt[:, None].astype(np.float32))
            stats[f"ece_{view}_{k}"] = np.abs(s_conf - s_tgt).sum(1) / tot

            sq = ((conf - tgt) ** 2).astype(np.float32)
            brier_b = (Ws @ sq) / tot
            prev_b = (Ws @ tgt.astype(np.float32)) / tot
            ref_b = prev_b * (1.0 - prev_b)
            stats[f"brier_{view}_{k}"] = brier_b
            stats[f"bss_{view}_{k}"] = np.where(ref_b > 1e-12, 1.0 - brier_b / np.maximum(ref_b, 1e-12), np.nan)
            loss_i = (-(tgt * np.log(np.clip(conf, eps, 1)) + (1 - tgt) * np.log(np.clip(1 - conf, eps, 1)))).astype(np.float32)
            stats[f"nll_{view}_{k}"] = (Ws @ loss_i) / tot
    out = {}
    for name, v in stats.items():
        valid = v[~np.isnan(v)]
        if len(valid):
            out[name] = [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))]
    return out
