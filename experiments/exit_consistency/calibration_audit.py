import sys, os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import *
from scoring import project, draws
import matplotlib.pyplot as plt

s, a = [pd.read_csv(SOURCE / f) for f in ["level1_songs.csv", "level2_credits.csv"]]


def predict(df):
    x = np.column_stack([df[LAGS], pd.get_dummies(df.chart, dtype=float)])
    out = np.zeros(len(df))
    for start in PERIODS:
        tr = df.target_week.lt(str(start.date()))
        te = (~tr) & df.target_week.le(str((start + pd.Timedelta(weeks=12)).date()))
        out[te] = (
            HistGradientBoostingClassifier(**PARAM)
            .fit(x[tr], df.y_exit[tr])
            .predict_proba(x[te])[:, 1]
        )
    df["p"] = out
    return df[df.target_week.between("2025-08-01", "2026-10-23")].reset_index(drop=True)


s, a = map(predict, [s, a])
j = a.set_index(KEY).index.get_indexer(pd.MultiIndex.from_frame(s[KEY]))
p, q = s.p.values, a.p.values
u, v = project(p, q, j)
gap = q.copy()
np.minimum.at(gap, j, p)
gap = q - gap
assert sum(gap > 1e-7) == 3860
fig, axes = plt.subplots(
    1,
    3,
    figsize=(10, 4.15),
    gridspec_kw={"width_ratios": [1.22, 1, 1]},
    layout="constrained",
)
for ax, df, z, label in zip(axes[1:], [s, a], [u, v], ["Songs", "Bylines"]):
    ax.plot([0, 1], [0, 1], color="gray", ls="--", lw=1)
    wi = np.unique(df.target_week, return_inverse=True)[1]
    for pred, color, m, l in [
        (df.p.values, "#14517b", "o", "Trees"),
        (z, "#ce611f", "x", "Projected"),
    ]:
        ix = np.minimum((pred * 10).astype(int), 9)
        n = np.bincount(ix, minlength=10)
        ind = wi * 10 + ix
        cnt = np.bincount(ind, minlength=650).reshape(65, 10)
        y = np.bincount(ind, weights=df.y_exit, minlength=650).reshape(65, 10)
        w = draws(65, 3)
        den = w @ cnt
        keep = n > 0
        lo, hi = np.nanquantile(
            ((w @ y) / np.where(den, den, np.nan))[:, keep], [0.025, 0.975], axis=0
        )
        x = np.bincount(ix, weights=pred, minlength=10)[keep] / n[keep]
        ax.vlines(x, lo, hi, color=color, lw=1.5)
        ax.plot(
            x,
            y.sum(0)[keep] / n[keep],
            marker=m,
            color=color,
            ms=5,
            label=l,
            lw=1,
            markerfacecolor="none",
        )
        if l == "Projected":
            for i, num in enumerate(n):
                ax.text(
                    (i + 0.5) / 10,
                    -0.055,
                    str(num),
                    rotation=90,
                    ha="center",
                    va="top",
                    fontsize=9,
                    transform=ax.transAxes,
                )
    ax.set(xlim=(0, 1), ylim=(0, 1), title=label, xticks=[])
    ax.set_aspect("equal")
    ax.text(
        0.5,
        -0.27,
        "Projected bin counts",
        ha="center",
        transform=ax.transAxes,
        fontsize=10,
    )
axes[1].set_ylabel("Observed exit rate")
axes[2].legend(fontsize=8, loc="upper left", frameon=False)
g = pd.Series(gap > 1e-7).groupby(a.chart).mean().sort_values() * 100
axes[0].barh(g.index, g, color="#22637b")
axes[0].set(xlabel="Bylines in violation (%)", title="Before projection")
for ax in axes:
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(labelsize=10)
WORK.mkdir(exist_ok=True, parents=True)
fig.savefig(WORK / "bins.png", dpi=300)
z = pd.read_csv(HERE / "results/paired.csv")
print(
    z.query(
        'period=="rolling65" and metric=="brier" and reference=="PoolNonlinear" and model in ["JOINT","ClipNonlinear"]'
    ).to_string(index=False)
)
