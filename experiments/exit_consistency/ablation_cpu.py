from pathlib import Path
import sys

base = Path(__file__).resolve().parent
sys.path[:0] = [str(base), str(base / "frozen")]
from prepare import arrange, SOURCE, np, pd
import train, torch

torch.set_num_threads(1)
s, a = [pd.read_csv(SOURCE / f) for f in ["level1_songs.csv", "level2_credits.csv"]]
d, sm, am, weeks, charts = arrange(s, a)
d["splits"] = [[599, 599, 889]]
d["img0"] = np.zeros((889, 20, 41), np.float32)
data, tr, te, r = train.prepare(
    (d, None), dict(mode="main", fold=0, arm="JOINT", seed=831), "cpu"
)
te = te[
    (np.array(weeks)[d["week"][te]] >= "2026-08-07")
    & (np.array(weeks)[d["week"][te]] <= "2026-11-06")
]


def fit(mode, seed):
    torch.manual_seed(seed)
    net = train.Net("JOINT", r, 64)
    if mode == "noBounds":
        raw = []

        def capture(module, inputs, output):
            raw[:] = [output[:, :, 0].sigmoid()]

        def unbound(module, inputs, output):
            values = list(output)
            values[5] = raw[0]
            values[3] = raw[0] * (1 - r)
            return tuple(values)

        net.areg.register_forward_hook(capture)
        net.register_forward_hook(unbound)
    if mode == "noPool":
        net.parent.register_forward_hook(lambda m, x, y: torch.zeros_like(y))
    if mode == "noRescue":
        net.rescue = 0.0
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015, weight_decay=0.01)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 48, eta_min=0.00010)
    idx = torch.as_tensor(tr, dtype=torch.long)
    for ep in range(48):
        net.train()
        for b in idx[torch.randperm(len(tr))].split(16):
            opt.zero_grad(set_to_none=True)
            x, a, k, g, ids, c, img, y, ya = (xx.index_select(0, b) for xx in data)
            pred = net(x, a, k, g, ids, c, img)
            loss = train.objective(pred, y, ya, k, mode != "noAux")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        sch.step()
    net.eval()
    with torch.no_grad():
        result = net(*(v[te] for v in data[:7]))
        out = torch.stack(result[:4], dim=2).numpy()
    err = []
    for col, key, truth in [(1, "K", "y"), (3, "G", "ya")]:
        mask = np.arange(20) < d[key][te, None]
        err.extend(
            (out[:, :, col][mask].astype(float) - (d[truth][te][mask] == 0)) ** 2
        )
    assert len(err) == 4157
    return float(np.mean(err))


MODES = ("full", "noAux", "noPool", "noRescue", "noBounds")


def run_job(job):
    mode, seed = job
    value = fit(mode, seed)
    print(mode, seed, value, flush=True)
    return mode, seed, value


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ProcessPoolExecutor
    from itertools import product

    parser = argparse.ArgumentParser(
        description="Matched CPU ablation on 14 test weeks"
    )
    parser.add_argument("mode", nargs="?", choices=MODES)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.mode:
        run_job((args.mode, 831))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run_job, product(MODES, train.SEEDS)))
        results = pd.DataFrame(rows, columns=["mode", "seed", "brier"])
        assert len(results) == 25 and np.isfinite(results.brier).all()
        results.to_csv(base / "results" / "cpu_ablation.csv", index=False)
        scores = results.pivot(index="seed", columns="mode", values="brier")
        summary = pd.DataFrame(
            dict(
                mean=scores.mean(),
                sd=scores.std(ddof=1),
                delta=scores.sub(scores.full, axis=0).mean(),
                wins=scores.lt(scores.full, axis=0).sum(),
            )
        )
        summary.to_csv(base / "results" / "cpu_summary.csv")
        print(summary)
