"""Vectorised metrics with integer row weights for cluster-bootstrap resampling.

A bootstrap replicate that draws group g c times gives each row of g weight c;
when both classes are present, every metric below equals the scikit-learn value
computed on the expanded sample. Macro-F1 always averages over both classes,
with F1 = 0 for a class that has no true or predicted row. Class 1 is
Trojan-infected; class 0 is Trojan-free (the minority).
Undefined values (for example ROC-AUC with one class present) are NaN.
"""
from __future__ import annotations

import numpy as np


def _confusion(y, yhat, w):
    tp = np.sum(w * ((y == 1) & (yhat == 1)))
    tn = np.sum(w * ((y == 0) & (yhat == 0)))
    fp = np.sum(w * ((y == 0) & (yhat == 1)))
    fn = np.sum(w * ((y == 1) & (yhat == 0)))
    return tp, tn, fp, fn


def _f1(tp, fp, fn):
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else 2 * tp / denom


def threshold_metrics(y, yhat, w=None):
    y = np.asarray(y)
    yhat = np.asarray(yhat)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    tp, tn, fp, fn = _confusion(y, yhat, w)
    n = tp + tn + fp + fn
    pos, neg = tp + fn, tn + fp
    f1_pos = _f1(tp, fp, fn)
    f1_neg = _f1(tn, fn, fp)
    rec_pos = tp / pos if pos > 0 else np.nan
    rec_neg = tn / neg if neg > 0 else np.nan
    prec_neg = tn / (tn + fn) if (tn + fn) > 0 else np.nan
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else (0.0 if pos > 0 and neg > 0 else np.nan)
    return {
        "accuracy": (tp + tn) / n if n > 0 else np.nan,
        "balanced_accuracy": (rec_pos + rec_neg) / 2 if pos > 0 and neg > 0 else np.nan,
        "macro_f1": (f1_pos + f1_neg) / 2,
        "mcc": mcc,
        "recall_free": rec_neg,
        "precision_free": prec_neg,
    }


def roc_auc(y, score, w=None):
    """Weighted Mann-Whitney AUC with ties counted as one half."""
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    wp, wn = w * (y == 1), w * (y == 0)
    if wp.sum() == 0 or wn.sum() == 0:
        return np.nan
    order = np.argsort(score, kind="mergesort")
    s, wp, wn = score[order], wp[order], wn[order]
    uniq, start = np.unique(s, return_index=True)
    pos_by = np.add.reduceat(wp, start)
    neg_by = np.add.reduceat(wn, start)
    neg_below = np.cumsum(neg_by) - neg_by
    auc = np.sum(pos_by * (neg_below + 0.5 * neg_by))
    return float(auc / (wp.sum() * wn.sum()))


def average_precision(y, score, w=None):
    """Weighted average precision with the scikit-learn step definition."""
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    if np.sum(w * (y == 1)) == 0:
        return np.nan
    order = np.argsort(-score, kind="mergesort")
    s, yy, ww = score[order], y[order], w[order]
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, len(s) - 1]
    tps = np.cumsum(ww * yy)[idx]
    fps = np.cumsum(ww * (1 - yy))[idx]
    precision = tps / np.maximum(tps + fps, 1e-300)
    recall = tps / tps[-1]
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def all_metrics_batch(y, prob, yhat, W):
    """all_metrics for every row of the weight matrix W (replicates x rows);
    returns a dict of arrays with one value per replicate."""
    y = np.asarray(y).astype(int)
    prob = np.asarray(prob, dtype=float)
    yhat = np.asarray(yhat).astype(int)
    W = np.asarray(W, dtype=float)
    tp = W @ ((y == 1) & (yhat == 1))
    tn = W @ ((y == 0) & (yhat == 0))
    fp = W @ ((y == 0) & (yhat == 1))
    fn = W @ ((y == 1) & (yhat == 0))
    n, pos, neg = tp + tn + fp + fn, tp + fn, tn + fp
    with np.errstate(divide="ignore", invalid="ignore"):
        f1_pos = np.where(2 * tp + fp + fn > 0, 2 * tp / (2 * tp + fp + fn), 0.0)
        f1_neg = np.where(2 * tn + fn + fp > 0, 2 * tn / (2 * tn + fn + fp), 0.0)
        rec_pos = np.where(pos > 0, tp / pos, np.nan)
        rec_neg = np.where(neg > 0, tn / neg, np.nan)
        prec_neg = np.where(tn + fn > 0, tn / (tn + fn), np.nan)
        denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        mcc = np.where(denom > 0, (tp * tn - fp * fn) / np.where(denom > 0, denom, 1.0),
                       np.where((pos > 0) & (neg > 0), 0.0, np.nan))
        out = {"accuracy": np.where(n > 0, (tp + tn) / n, np.nan),
               "balanced_accuracy": np.where((pos > 0) & (neg > 0), (rec_pos + rec_neg) / 2, np.nan),
               "macro_f1": (f1_pos + f1_neg) / 2, "mcc": mcc,
               "recall_free": rec_neg, "precision_free": prec_neg}
    # ROC-AUC (class 1 positive), ties counted as one half.
    order = np.argsort(prob, kind="mergesort")
    s = prob[order]
    _, start = np.unique(s, return_index=True)
    Wo = W[:, order]
    wp, wn = Wo * (y[order] == 1), Wo * (y[order] == 0)
    pos_by = np.add.reduceat(wp, start, axis=1)
    neg_by = np.add.reduceat(wn, start, axis=1)
    neg_below = np.cumsum(neg_by, axis=1) - neg_by
    P, N = wp.sum(axis=1), wn.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["roc_auc"] = np.where((P > 0) & (N > 0),
                                  np.sum(pos_by * (neg_below + 0.5 * neg_by), axis=1) / (P * N),
                                  np.nan)
    # Average precision of the Trojan-free class (positive = y == 0, score 1 - prob).
    yf = 1 - y
    sf = 1 - prob
    order = np.argsort(-sf, kind="mergesort")
    s = sf[order]
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, len(s) - 1]
    Wo = W[:, order]
    tps = np.cumsum(Wo * yf[order], axis=1)[:, idx]
    fps = np.cumsum(Wo * (1 - yf[order]), axis=1)[:, idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = tps / np.maximum(tps + fps, 1e-300)
        total = tps[:, -1:]
        recall = np.where(total > 0, tps / np.where(total > 0, total, 1.0), np.nan)
        recall_prev = np.concatenate([np.zeros((W.shape[0], 1)), recall[:, :-1]], axis=1)
        ap = np.sum((recall - recall_prev) * precision, axis=1)
        out["pr_auc_free"] = np.where(total[:, 0] > 0, ap, np.nan)
    return out


def all_metrics(y, prob, yhat, w=None):
    out = threshold_metrics(y, yhat, w)
    out["roc_auc"] = roc_auc(y, prob, w)
    out["pr_auc_free"] = average_precision(1 - np.asarray(y), 1 - np.asarray(prob), w)
    return out
