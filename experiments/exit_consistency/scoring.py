"""Paired, row-weighted evaluation of song and credited-byline forecasts."""
from functools import lru_cache

import numpy as np
from sklearn.metrics import average_precision_score


def project(song, credit, parent):
    """Least-squares projection onto q[parent] <= p for every song, equal row weights.

    At a fixed parent value z the nearest child is max(p, z). For each parent
    pool its value with the smallest child until the next child is at least
    the running mean. Each star is independent. The input vectors are unchanged.
    """
    p, q = np.asarray(song, float), np.asarray(credit, float)
    j = np.asarray(parent)
    if (p.ndim != 1 or q.ndim != 1 or p.shape != j.shape or j.dtype.kind not in "iu"
            or not len(q) or not np.all((j >= 0) & (j < len(q)))
            or not np.all((p >= 0) & (p <= 1)) or not np.all((q >= 0) & (q <= 1))):
        raise ValueError("Invalid probabilities or byline mapping")
    counts = np.bincount(j.astype(int), minlength=len(q))
    if np.any(counts == 0):
        raise ValueError("Each evaluated byline needs at least one current title")
    order = np.argsort(j, kind="stable")
    end = counts.cumsum()
    z = q.copy()
    one = (counts[j] == 1) & (q[j] > p)
    z[j[one]] = (p[one] + q[j[one]]) / 2
    for i in np.flatnonzero(counts > 1):
        values = np.sort(p[order[end[i] - counts[i]:end[i]]])
        for k, x in enumerate(values, 2):
            if x >= z[i]:
                break
            z[i] += (x - z[i]) / k
    return np.maximum(p, z[j]), z


def shape_panel(data, targets, ix):
    """Flatten only observed slots. A byline is local to a chart and issue."""
    k, g = data["K"][ix], data["G"][ix]
    sm = np.arange(20) < k[:, None]
    am = np.arange(20) < g[:, None]
    j = (data["gid"][ix] + (g.cumsum() - g)[:, None])[sm]
    y = targets["y"][ix][sm]
    a = targets["ya"][ix][am].astype(float)
    # Byline totals are integer multiples of 1/K, possibly larger than 1.
    ak = np.repeat(k, g)
    np.testing.assert_allclose(a * ak, np.rint(a * ak), atol=2e-5)
    a = np.rint(a * ak) / ak
    if np.any((a[j] == 0) & (y != 0)):
        raise ValueError("Observed byline exit with a surviving title")
    return dict(sm=sm, am=am, j=j, y=y, a=a, depth=np.repeat(k, k),
                sw=np.repeat(targets["week"][ix], k), aw=np.repeat(targets["week"][ix], g))


def rank_loss(pmf, panel):
    """RPS divided by chart depth. Rank state 0 is exit and K is first."""
    y, k = panel["y"], panel["depth"]
    slots = np.arange(1, 21)
    if np.any(pmf[:, 1:][slots > k[:, None]] > 1e-6):
        raise ValueError("Probability assigned to a nonexistent rank")
    tail = np.cumsum(pmf[:, :0:-1].astype(float), axis=1)[:, ::-1]
    return ((tail - (slots <= y[:, None])) ** 2).sum(axis=1) / k


def calibration(prob, truth):
    """Signed calibration error and 10-bin equal-width absolute calibration error."""
    b = np.minimum((prob * 10).astype(int), 9)
    return (prob - truth).mean(), np.abs(np.bincount(b, weights=prob - truth)).sum() / len(prob)


def score(panel, p, q, song_score=None, artist_score=None, rps=None):
    """Return metrics and additive totals for paired resampling of all charts together."""
    y, a, j, sw, aw = (panel[k] for k in ("y", "a", "j", "sw", "aw"))
    weeks, si = np.unique(sw, return_inverse=True)
    ai = np.searchsorted(weeks, aw)
    if not np.array_equal(weeks, np.unique(aw)):
        raise ValueError("The levels cover different periods")
    totals = {"week": weeks, "songs": np.bincount(si), "credits": np.bincount(ai)}
    metrics = {"songs": len(y), "credits": len(a), "weeks": len(weeks)}
    if p is not None:
        if len(p) != len(y) or len(q) != len(a):
            raise ValueError("Forecast length mismatch")
        for tag, index, prob, truth in [("song", si, p, y == 0), ("credit", ai, q, a == 0)]:
            if not np.all((0 <= prob) & (prob <= 1)):
                raise ValueError("Invalid exit probability")
            loss = (prob - truth) ** 2
            totals[tag + "_sse"] = np.bincount(index, weights=loss)
            metrics[tag + "_brier"] = loss.mean()
            metrics[tag + "_ap"] = average_precision_score(truth, prob) if truth.any() else np.nan
            metrics[tag + "_bias"], metrics[tag + "_ece"] = calibration(prob, truth)
        metrics["brier"] = (totals["song_sse"].sum() + totals["credit_sse"].sum()) / (len(y) + len(a))
        bad = (q[j] - p) > 1e-7
        metrics["violating_credits"] = len(np.unique(j[bad]))
        metrics["violating_edges"] = int(bad.sum())
    for tag, index, values, actual in [("song", si, song_score, y / panel["depth"]),
                                        ("credit", ai, artist_score, a)]:
        if values is not None:
            error = np.abs(values - actual)
            metrics[tag + "_mae"] = error.mean()
            totals[tag + "_ae"] = np.bincount(index, weights=error)
    if rps is not None:
        metrics["rps"] = rps.mean()
        totals["rps_sum"] = np.bincount(si, weights=rps)
    return metrics, totals


@lru_cache(maxsize=20)
def draws(n, length=3, repetitions=10000, seed=42):
    """Return the multiplicity of each sampled week, including the final truncated block."""
    if not 0 < length <= n:
        raise ValueError("Invalid block length")
    starts = np.random.default_rng(seed).integers(n, size=(repetitions, (n + length - 1) // length))
    idx = ((starts[:, :, None] + np.arange(length)) % n).reshape(repetitions, -1)[:, :n]
    offsets = n * np.arange(repetitions)[:, None]
    return np.bincount((idx + offsets).ravel(), minlength=n * repetitions).reshape(repetitions, n).astype(float)


def parts(totals, metric):
    if metric == "brier":
        return totals["song_sse"] + totals["credit_sse"], totals["songs"] + totals["credits"]
    level, field = {"song_brier": ("songs", "song_sse"), "credit_brier": ("credits", "credit_sse"),
                    "song_mae": ("songs", "song_ae"), "credit_mae": ("credits", "credit_ae"),
                    "rps": ("songs", "rps_sum")}[metric]
    return totals[field], totals[level]


def paired(left, right, metric, length=3):
    """Percentile interval. Positive changes in loss favor the comparator."""
    x, n = parts(left, metric)
    y, m = parts(right, metric)
    if not np.array_equal(left["week"], right["week"]) or not np.array_equal(n, m):
        raise ValueError("Contrasts must use the same rows and target weeks")
    weights = draws(len(n), length)
    samples = (weights @ (x - y)) / (weights @ n)
    lo, hi = np.quantile(samples, [0.025, 0.975])
    return dict(value=x.sum() / n.sum(), control=y.sum() / n.sum(),
                delta=(x - y).sum() / n.sum(), lo=lo, hi=hi)
