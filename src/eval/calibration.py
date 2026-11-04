"""Probability calibration of CORN logits (numpy only; used by scripts/08_calibration.py).

WHAT IS CALIBRATED (stated explicitly)
--------------------------------------
CORN trains logit z_k so that  p_k = sigmoid(z_k) = P(y > k | y >= k)  -- the CONDITIONAL probability, fitted
on the eligible subset {y >= k}. Calibration is therefore FITTED on the CONDITIONAL probabilities: for every
threshold k a transformation of z_k is chosen by binary NLL on the validation images with y >= k:

    temperature :  z_k -> z_k / T_k            (T_k > 0, one per threshold)
    bias        :  z_k -> z_k + b_k            (one per threshold; a pure logit shift == prior correction:
                                                it undoes the effective-prior shift introduced by the class-weighted
                                                loss or by the class-balanced sampler. Fitted on VAL, which has
                                                natural proportions, not derived from training counts.)
Both are fitted on val ONLY and then applied unchanged to id_test / ood_test.

Two ECE views are reported for every method:
    cond : ECE of p_k on {y >= k} against 1[y > k]            <- the object that was fitted
    cum  : ECE of P(y > k) = prod_{j<=k} p_j on ALL images against 1[y > k]   <- derived, what graders consume
Because decoding uses cumulative probabilities (cumprod > 0.5), the bias correction also changes the decoded grade;
decoded QWK / accuracy / macro-F1 are therefore reported for raw and corrected logits.

Bootstrap CIs resample the TEST images (multinomial weights) with the calibrators held fixed (fitted on val only).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

K = 4
NUM_CLASSES = 5
METHODS = ("raw", "temperature", "bias")


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * z))


def _nll(z, t):
    s = (2.0 * t - 1.0) * z
    return float(np.mean(np.logaddexp(0.0, -s)))


def fit_temperature(z, t, bounds=(0.05, 20.0)) -> float:
    r = minimize_scalar(lambda lt: _nll(z / np.exp(lt), t), bounds=(np.log(bounds[0]), np.log(bounds[1])),
                        method="bounded", options={"xatol": 1e-4})
    return float(np.exp(r.x))


def fit_bias(z, t, bounds=(-10.0, 10.0)) -> float:
    r = minimize_scalar(lambda b: _nll(z + b, t), bounds=bounds, method="bounded", options={"xatol": 1e-4})
    return float(r.x)


def fit_calibrators(val_logits: np.ndarray, val_labels: np.ndarray, min_per_class: int = 20) -> dict:
    """Per-threshold T_k and b_k from VAL only. A threshold with fewer than ``min_per_class`` positives or negatives
    among its eligible val images keeps the identity transform (flagged in ``ok``)."""
    T, b, ok, n_pos, n_neg = np.ones(K), np.zeros(K), [], [], []
    for k in range(K):
        el = val_labels >= k
        z, t = val_logits[el, k].astype(np.float64), (val_labels[el] > k).astype(np.float64)
        npos, nneg = int(t.sum()), int((1 - t).sum())
        n_pos.append(npos); n_neg.append(nneg)
        good = npos >= min_per_class and nneg >= min_per_class
        ok.append(bool(good))
        if good:
            T[k] = fit_temperature(z, t)
            b[k] = fit_bias(z, t)
    return {"T": T.tolist(), "b": b.tolist(), "ok": ok, "val_n_pos": n_pos, "val_n_neg": n_neg, "min_per_class": min_per_class}


def adjust(logits: np.ndarray, method: str, cal: dict) -> np.ndarray:
    z = logits.astype(np.float64)
    if method == "raw":
        return z
    if method == "temperature":
        return z / np.asarray(cal["T"])[None, :]
    if method == "bias":
        return z + np.asarray(cal["b"])[None, :]
    raise ValueError(method)


def cum_probs(z: np.ndarray) -> np.ndarray:
    return np.cumprod(sigmoid(z), axis=1)


def decode(z: np.ndarray) -> np.ndarray:
    return (cum_probs(z) > 0.5).sum(1)


def ece_bins(conf: np.ndarray, target: np.ndarray, n_bins: int = 15):
    """(ece, bins) with equal-width bins on [0, 1]; bins rows: (lo, hi, count, mean_conf, frac_pos)."""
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
    out = {"decoded": {}, "per_threshold": {}, "reliability": {}}
    cm = confusion(y, decode(z))
    out["decoded"] = {"qwk": float(qwk_from_conf(cm)), "macro_f1": float(macro_f1_from_conf(cm)),
                      "accuracy": float(np.trace(cm) / max(cm.sum(), 1)), "confusion": cm.tolist()}
    for view in ("cond", "cum"):
        for k in range(K):
            conf, tgt, _ = view_arrays(z, y, k, view)
            e, bins = ece_bins(conf, tgt, n_bins)
            eps = 1e-12
            nll = float(-np.mean(tgt * np.log(np.clip(conf, eps, 1)) + (1 - tgt) * np.log(np.clip(1 - conf, eps, 1)))) \
                if len(conf) else float("nan")
            out["per_threshold"][f"{view}_{k}"] = {"ece": e, "nll": nll, "brier": float(np.mean((conf - tgt) ** 2)) if len(conf) else float("nan"),
                                                    "n": int(len(conf)), "base_rate": float(tgt.mean()) if len(conf) else float("nan"),
                                                    "mean_conf": float(conf.mean()) if len(conf) else float("nan")}
            out["reliability"][f"{view}_{k}"] = bins
    return out


def bootstrap_weights(n: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) float32 resample COUNTS (each row sums to n): a bootstrap draw expressed as weights."""
    rng = np.random.default_rng(seed)
    W = np.empty((n_boot, n), np.float32)
    for b in range(n_boot):
        W[b] = np.bincount(rng.integers(0, n, size=n), minlength=n)
    return W


def bootstrap_method(logits: np.ndarray, y: np.ndarray, method: str, cal: dict, n_boot: int, seed: int,
                     n_bins: int = 15, W: np.ndarray | None = None) -> dict:
    """95 % percentile CIs for QWK, macro-F1 and every per-threshold ECE (cond + cum), calibrators fixed."""
    n = len(y)
    if W is None:
        W = bootstrap_weights(n, n_boot, seed)
    z = adjust(logits, method, cal)
    pred = decode(z)
    oh = np.zeros((n, NUM_CLASSES ** 2), np.float32)
    oh[np.arange(n), y * NUM_CLASSES + pred] = 1.0
    cms = (W @ oh).reshape(-1, NUM_CLASSES, NUM_CLASSES)
    stats = {"qwk": qwk_from_conf(cms), "macro_f1": macro_f1_from_conf(cms)}
    for view in ("cond", "cum"):
        for k in range(K):
            conf, tgt, el = view_arrays(z, y, k, view)
            if len(conf) == 0:
                continue
            Ws = W[:, el]
            idx = np.minimum((conf * n_bins).astype(int), n_bins - 1)
            M = np.zeros((len(conf), n_bins), np.float32)
            M[np.arange(len(conf)), idx] = 1.0
            s_conf = Ws @ (M * conf[:, None].astype(np.float32))
            s_tgt = Ws @ (M * tgt[:, None].astype(np.float32))
            tot = np.maximum(Ws.sum(1), 1.0)
            stats[f"ece_{view}_{k}"] = np.abs(s_conf - s_tgt).sum(1) / tot
    return {name: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for name, v in stats.items()}
