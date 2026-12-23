"""Verify the CPU extension from aggregates without private data or PyTorch."""

import numpy as np
import pandas as pd
from portfolio_control import OUT, contrasts


def verify():
    data = pd.read_csv(OUT / "cpu_ablation.csv")
    scores = data.pivot(index="seed", columns="mode", values="brier")
    assert list(scores.index) == [831, 1831, 2831, 3831, 4831]
    assert set(scores.columns) == {"full", "noPool", "noAux", "noBounds", "noRescue"}
    assert scores.apply(lambda col: col.between(0, 1)).all().all()
    summary = (
        pd.DataFrame(
            dict(
                mean=scores.mean(),
                sd=scores.std(ddof=1),
                delta=scores.sub(scores.full, axis=0).mean(),
                wins=scores.lt(scores.full, axis=0).sum(),
            )
        )
        .rename_axis("mode")
        .reset_index()
    )
    pd.testing.assert_frame_equal(
        summary, pd.read_csv(OUT / "cpu_summary.csv"), rtol=1e-9, atol=1e-12
    )
    weekly = pd.read_csv(OUT / "weekly.csv")
    weekly = weekly[weekly.period.isin(["rolling65", "test"])]
    product = pd.read_csv(OUT / "product_weekly.csv")
    assert len(product) == 79 and not product.duplicated(["period", "week"]).any()
    assert product.replacement_rate.between(0, 1).all()
    original = weekly[weekly.model == "Nonlinear"]
    columns = ["period", "week", "songs", "credits", "song_sse"]
    pd.testing.assert_frame_equal(
        product[columns].sort_values(["period", "week"]).reset_index(drop=True),
        original[columns].sort_values(["period", "week"]).reset_index(drop=True),
        check_dtype=False,
        rtol=1e-9,
    )
    computed = contrasts(pd.concat([weekly, product]))
    assert len(computed) == 40
    pd.testing.assert_frame_equal(
        computed, pd.read_csv(OUT / "block_sensitivity.csv"), atol=1e-12, rtol=1e-9
    )
    from scoring import draws

    frame = weekly.loc[weekly.period.eq("rolling65")].copy()
    losses = frame.assign(loss=frame.song_sse + frame.credit_sse).pivot(
        index="week", columns="model", values="loss"
    )
    ref = frame.loc[frame.model.eq("PoolNonlinear")].sort_values("week")
    rows = (ref.songs + ref.credits).to_numpy()
    weights = draws(65, 3)
    models = [
        "History",
        "Full",
        "Nonlinear",
        "ClipNonlinear",
        "MOVE",
        "LIST",
        "JOINT",
        "PoolMOVE",
    ]
    for name in models:
        diff = (losses[name] - losses.PoolNonlinear).to_numpy()
        sample = (weights @ diff) / (weights @ rows)
        limits = np.quantile(sample, [0.025 / len(models), 1 - 0.025 / len(models)])
        print(
            name,
            "Table 9 x1000",
            np.round(1000 * np.r_[diff.sum() / rows.sum(), limits], 2),
        )
    print("PASS: 25 fit summaries, 79 weekly product rows and 40 contrasts")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    verify()
