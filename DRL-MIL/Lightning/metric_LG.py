"""Slide metrics in percentage points and five-run Student-t intervals."""

import numpy as np
from scipy.stats import t
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score


def metrics(y, probabilities):
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or not np.isfinite(p).all() or not np.allclose(p.sum(1), 1):
        raise ValueError("Invalid probabilities")
    classes = np.arange(p.shape[1])
    if not np.array_equal(np.unique(y), classes):
        raise ValueError("Macro-OvR AUC requires every class in the evaluation split")
    pred = p.argmax(1)
    scores = dict(
        accuracy=100 * accuracy_score(y, pred),
        auc=100 * roc_auc_score(y, p, labels=classes, multi_class="ovr", average="macro"),
        f1=100 * f1_score(y, pred, labels=classes, average="macro", zero_division=0),
        mcc=100 * matthews_corrcoef(y, pred),
    )
    return {name: float(value) for name, value in scores.items()}


def summarize(rows):
    if len(rows) != 5 or {r["seed"] for r in rows} != set(range(5)):
        raise ValueError("Expected exactly five distinct runs (0 through 4)")
    summary = {}
    for name in ("accuracy", "auc", "f1", "mcc"):
        values = np.array([r[name] for r in rows], dtype=float)
        mean, sd = values.mean(), values.std(ddof=1)
        delta = t.ppf(0.975, 4) * sd / np.sqrt(5)
        summary[name] = dict(mean=mean, sd=sd, ci95=[mean - delta, mean + delta])
    return summary
