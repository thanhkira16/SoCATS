"""Reproduce the decision, scores and paired intervals from the included aggregate tables."""
import hashlib
import json
from pathlib import Path

from analyze import KEY, FROZEN, compare, decision, threadpool_limits
from archive_reader import ARCHIVE
from scoring import project
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PATH = ROOT / "results"


def check_projection():
    p, q, g = np.array([.8, .1, .2, .3]), np.array([.6, .8]), np.array([0, 1, 0, 1])
    u, v = project(p, q, g)
    np.testing.assert_allclose(u, [.8, .4, .4, .4])
    np.testing.assert_allclose(v, [.4, .4])
    rng = np.random.default_rng(432)
    for _ in range(100):
        g = rng.permutation(np.repeat(np.arange(6), np.arange(1, 7)))
        x, a = rng.random(len(g)), rng.random(6)
        u, v = project(x, a, g)
        assert np.all(v[g] <= u)
        w, z = project(u, v, g)
        np.testing.assert_array_equal(w, u)
        np.testing.assert_array_equal(z, v)
        # The derivative of each one-dimensional convex objective must vanish.
        np.testing.assert_allclose(v - a + np.bincount(g, weights=u - x), 0, atol=1e-12)
        truth = rng.integers(2, size=6)
        y = np.maximum(truth[g], rng.integers(2, size=len(g)))
        old, new, obs = np.r_[x, a], np.r_[u, v], np.r_[y, truth]
        assert ((old - obs)**2).sum() + 1e-12 >= ((new - obs)**2 + (new - old)**2).sum()


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O")
    check_projection()
    manifest = json.loads((ROOT / "frozen/reference_manifest.json").read_text("utf-8"))
    for file, digest in manifest.items():
        if file.endswith(".npz"):
            continue
        assert hashlib.sha256((ROOT / "frozen" / file).read_bytes()).hexdigest() == digest
    full, weekly, summary, five, expected = [pd.read_csv(PATH / (name + ".csv")) for name in
                                             ("by_seed", "weekly", "summary", "five_seeds", "paired")]
    assert not full.duplicated(KEY + ["seed"]).any()
    assert not weekly.duplicated(["period", "model", "week"]).any()
    for data, target in [(full[full.seed.isin([0, *FROZEN])], summary),
                         (full[(full.seed != 0) & (full.study != "size")], five)]:
        calc = data.drop(columns="seed").groupby(KEY, as_index=False).mean()
        pd.testing.assert_frame_equal(calc, target, check_dtype=False, check_exact=False,
                                      atol=1e-9, rtol=1e-11)
    for name, n, m, w in [("rolling65", 10400, 9007, 65), ("test", 2240, 1917, 14)]:
        ref = summary[(summary.period == name) & (summary.study.isin(["main", "cpu"])) &
                      (summary.epoch.isin([0, 48]))].set_index("model")
        for model, group in weekly[weekly.period == name].groupby("model"):
            assert (group.songs.sum(), group.credits.sum(), len(group)) == (n, m, w)
            if group.song_sse.notna().all():
                reported = ref.loc[model, "brier"]
                np.testing.assert_allclose((group.song_sse + group.credit_sse).sum() / (n + m),
                                           reported, atol=1e-12)
        assert ref.loc["Nonlinear", "violating_credits"] == (3860 if w == 65 else 793)
        assert ref.loc[["JOINT", "PoolNonlinear", "PoolMOVE"], "violating_credits"].eq(0).all()
    actual = compare(weekly)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False, check_exact=False,
                                  atol=1e-12, rtol=1e-10)
    gate = decision(summary, actual)
    original = json.loads((PATH / "decision.json").read_text("utf-8"))
    assert original["sha256"] == ARCHIVE and original["fits"] == 846
    assert gate["promote"] == original["promote"] == False
    for ref, metrics in gate["contrasts"].items():
        for field, value in metrics.items():
            np.testing.assert_allclose(value, original["contrasts"][ref][field], atol=1e-12)
    print(f"PASS: projection, frozen files, seed means, weekly scores, {len(actual)} paired intervals, JOINT gate.")


if __name__ == "__main__":
    with threadpool_limits(1):
        verify()
