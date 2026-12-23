"""Evaluate the fixed school design. No training, model selection or data download."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from prepare import WORK, FIXED, threadpool_limits
import numpy as np
import pandas as pd

from archive_reader import ARCHIVE, SEEDS, groups
from scoring import paired, parts, project, rank_loss, score, shape_panel

FROZEN = SEEDS[:3]
GATE = ("LIST", "Nonlinear", "PoolNonlinear")
KEY = ["study", "width", "batch", "epoch", "period", "model"]
AUX = ("LOCAL", "ORD", "MOVE", "LIST")


def cpu_predictions(raw, panel, folds, selection):
    sm, am, j = panel["sm"], panel["am"], panel["j"]

    def take(tag, key, mask):
        return np.concatenate([raw[f"{f}_{tag}_{key}"] for f in folds])[selection][mask]

    def risk(method):
        return take("song", "ex_" + method, sm), take("credit", "ex_" + method, am)

    def point(method):
        return take("song", "sc_" + method, sm), take("credit", "sc_" + method, am)

    for name in ("Persistence", "History", "Residual", "Full"):
        y, a = point(name)
        p, q = risk(name) if name in ("History", "Full") else (None, None)
        yield name, score(panel, p, q, y, a)
        if name != "Persistence":
            yield "Sum" + name, score(panel, None, None, None, np.bincount(j, weights=y))
    yield "Portfolio", score(panel, None, None, None, take("credit", "sc_Portfolio", am))
    for name in ("Current", "Nonlinear"):
        yield name, score(panel, *risk(name))
    for name in ("Current", "History", "Full", "Nonlinear"):
        p, q = risk(name)
        yield "Pool" + name, score(panel, *project(p, q, j))
        z = q.copy()
        np.minimum.at(z, j, p)
        yield "Clip" + name, score(panel, p, z)


def periods(mode, folds, targets):
    if mode == "country":
        for f in folds:
            yield "market" + str(f), [f], targets["testpart"][folds[f]] == 2
        ids = np.concatenate(list(folds.values()))
        yield "test", list(folds), targets["testpart"][ids] == 2
        return
    for code, name in enumerate(FIXED[1:], 1):
        sel = targets["testpart"][folds[0]] == code
        if sel.any():
            yield name, [0], sel
    for f in range(1, 6):
        yield f"block{f}", [f], slice(None)
    yield "rolling65", list(range(1, 6)), slice(None)


def evaluate(work, path):
    with np.load(work / "charts.npz") as z:
        d = dict(z)
    with np.load(work / "delayed.npz") as z:
        delay = dict(z)
    with np.load(work / "controls.npz") as z:
        cpu = dict(z)
    metrics, weekly, cache = [], defaultdict(list), {}
    scored_cpu = set()
    for num, (key, fits) in enumerate(groups(path, work, d, delay), 1):
        mode, width, batch, arm, seed = key
        if num % 20 == 0:
            print(f"Scored and validated {num * 6} of 846 fits", flush=True)
        targets = delay if mode == "delay" else d
        idx = {f: fit["idx"] for f, fit in fits.items()}
        for period, folds, selection in periods(mode, idx, targets):
            ix = np.concatenate([idx[f] for f in folds])[selection]
            tag = (mode, period)
            if tag not in cache:
                cache[tag] = (ix, shape_panel(d, targets, ix))
            old_ix, panel = cache[tag]
            np.testing.assert_array_equal(ix, old_ix)
            sm, am = panel["sm"], panel["am"]
            primary = mode == "main" and period in ("test", "rolling65", "validation", "followup")

            def keep(model, result, epoch=48, reference=False):
                values, totals = result
                metrics.append(dict(study="cpu" if reference else mode, width=0 if reference else width,
                                    batch=0 if reference else batch, epoch=0 if reference else epoch,
                                    period=period, model=model, seed=0 if reference else seed, **values))
                if primary and epoch == 48 and (reference or seed in FROZEN):
                    weekly[period, model].append(totals)

            if mode == "main" and period not in scored_cpu:
                for name, result in cpu_predictions(cpu, panel, folds, selection):
                    keep(name, result, reference=True)
                scored_cpu.add(period)

            mass = None
            if "pmf" in fits[0]:
                pmf = np.concatenate([fits[f]["pmf"] for f in folds])[selection][sm]
                mass = rank_loss(pmf, panel)
            for epoch in ((12, 24, 48) if primary else (48,)):
                pred = np.concatenate([fits[f][f"pred{epoch}"] for f in folds])[selection].astype(float)
                y, p = pred[:, :, 0][sm], pred[:, :, 1][sm]
                a, q = pred[:, :, 2][am], pred[:, :, 3][am]
                keep(arm, score(panel, p, q, y, a, mass if epoch == 48 else None), epoch)
                if mode == "main" and epoch == 48 and arm in AUX:
                    # Additional diagnostic after the primary comparison. No new neural fit.
                    keep("Pool" + arm, score(panel, *project(p, q, panel["j"])))
    by_seed = pd.DataFrame(metrics)
    rows = []
    for (period, model), vals in weekly.items():
        assert len(vals) in (1, 3)
        for v in vals[1:]:
            for k in ("week", "songs", "credits"):
                np.testing.assert_array_equal(v[k], vals[0][k])
        avg = {k: np.mean([v[k] for v in vals], axis=0) for k in vals[0]}
        rows.append(pd.DataFrame(dict(period=period, model=model, **avg)))
    return by_seed, pd.concat(rows, ignore_index=True)


def compare(weekly):
    """A paired sample uses a single set of week multiplicities for both methods."""
    results = []
    for period in ["rolling65", "test"]:
        methods = {name: {k: g[k].to_numpy() for k in g if k not in ("model", "period")}
                   for name, g in weekly[weekly.period == period].groupby("model")}
        comparisons = [("JOINT", m) for m in GATE] + [
            ("Nonlinear", "Full"), ("Nonlinear", "History"), ("Full", "History"),
            ("MOVE", "Nonlinear"), ("MOVE", "PoolNonlinear"), ("LIST", "MOVE"),
            ("CAP", "JOINT"), ("ORDERLESS", "JOINT"), ("VISION", "COVER"),
            ("VISION", "SHUFFLE"), ("ClipNonlinear", "PoolNonlinear"),
            ("History", "Persistence"), ("Full", "Persistence"), ("SumHistory", "History"),
            ("Portfolio", "History"), ("Residual", "History")]
        comparisons += [("Pool" + m, m) for m in ("Nonlinear", "History", "Full", "Current", *AUX)]
        comparisons += [("PoolMOVE", "PoolNonlinear")]
        for left, right in comparisons:
            for metric in ("brier", "song_brier", "credit_brier", "song_mae", "credit_mae", "rps"):
                x, y = methods[left], methods[right]
                if not all(np.isfinite(parts(val, metric)[0]).all() for val in (x, y)):
                    continue
                for block in (3, 2, 4, 6):
                    results.append(dict(period=period, model=left, reference=right,
                                        metric=metric, block=block,
                                        **paired(x, y, metric, block)))
    return pd.DataFrame(results)


def decision(summary, contrasts):
    pivot = summary[(summary.study.isin(["cpu", "main"])) & (summary.epoch.isin([0, 48]))].set_index(
        ["period", "model"])
    out = {}
    for ref in GATE:
        row = contrasts[(contrasts.model == "JOINT") & (contrasts.reference == ref)
                        & (contrasts.block == 3) & (contrasts.period == "rolling65")
                        & (contrasts.metric == "brier")].iloc[0]

        def diff(period, metric="brier"):
            return float(pivot.loc[(period, "JOINT"), metric] - pivot.loc[(period, ref), metric])

        wins = sum(diff(f"block{f}") < 0 for f in range(1, 6))
        worst = max(diff("rolling65", level + "_brier") for level in ("song", "credit"))
        passed = bool(row.delta <= -.001 and row.hi < 0 and wins >= 4 and worst <= .001 and diff("test") < 0)
        out[ref] = dict(delta=float(row.delta), lo=float(row.lo), hi=float(row.hi),
                        blocks_won=wins, worst_level_delta=worst, test_delta=diff("test"), passed=passed)
    return dict(promote=all(c["passed"] for c in out.values()), contrasts=out)


def run(work, archive, output):
    with archive.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    full, weekly = evaluate(work, archive)
    chosen = full[full.seed.isin([0, *FROZEN])]
    summary = chosen.drop(columns="seed").groupby(KEY, as_index=False).mean()
    five = full[full.seed != 0].drop(columns="seed").groupby(KEY, as_index=False).mean()
    five = five[five.study != "size"]
    contrasts = compare(weekly)
    gate = decision(summary, contrasts)
    gate.update(sha256=digest, reference_archive=digest == ARCHIVE, fits=846,
                primary_seeds=list(FROZEN), epoch=48, bootstrap_draws=10000, block_weeks=3)
    if not gate["reference_archive"] and output.resolve() == Path(__file__).resolve().parent / "results":
        raise ValueError("Write a rerun to another directory to preserve the archived result")
    output.mkdir(parents=True, exist_ok=True)
    for name, table in [("by_seed", full), ("summary", summary), ("five_seeds", five),
                        ("weekly", weekly), ("paired", contrasts)]:
        table.to_csv(output / (name + ".csv"), index=False, float_format="%.15g", lineterminator="\n")
    (output / "decision.json").write_text(json.dumps(gate, indent=2) + "\n", "utf-8")
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--work", type=Path, default=WORK)
    parser.add_argument("--out", type=Path, default=WORK / "analysis")
    args = parser.parse_args()
    with threadpool_limits(1):
        run(args.work, args.archive, args.out)
