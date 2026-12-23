"""Validate a complete SoCATS run without executing anything from the ZIP."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
SEEDS = (831, 1831, 2831, 3831, 4831)
MARKETS = ((0, 1), (2, 3, 4), (5,), (6, 7), (8,), (9,))
SCHEDULE = "05dde7f079bd3565948ebe2b5a56ef462af428429b1ed9d519b4253590697a74"
ARCHIVE = "b2a24f5b99c21a0186d62f1c36d33d1d8b2fa0446feb4de76d8e91406087ac7a"
PATTERN = "{mode}_f{fold}_s{seed}_{arm}_w{width}_b{batch}.npz"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def partitions(d, delay, mode, fold):
    n, lo, hi = d["splits"][0 if mode == "country" else fold]
    train, test = np.arange(n), np.arange(lo, hi)
    targets = d
    if mode == "delay":
        train, test = delay[f"tr{fold}"], delay[f"te{fold}"]
        targets = delay
    elif mode == "country":
        held = np.isin(d["chart"], MARKETS[fold])
        train, test = train[~held[train]], test[held[test]]
        assert set(d["chart"][train]).isdisjoint(d["chart"][test])
    assert len(np.intersect1d(train, test)) == 0
    assert targets["week"][train].max() + (2 if mode == "delay" else 1) <= targets["week"][test].min()
    sm = np.arange(20) < d["K"][train, None]
    am = np.arange(20) < d["G"][train, None]
    member = (d["gid"][train, :, None] == np.arange(20)) & sm[:, :, None]
    absent = (~(member & (targets["y"][train, :, None] > 0)).any(axis=1)) & am
    rescue = (np.sum(absent & (targets["ya"][train] > 0)) + .5) / (absent.sum() + 1.)
    return train, test, rescue


def verify_header(z, work):
    if not __debug__:
        raise RuntimeError("Run without -O to keep all checks enabled")
    status = json.loads(z.read("status.json"))
    env = status["environment"]
    if (status["status"], status["committed"], status["expected"]) != ("COMPLETE", 846, 846):
        raise ValueError("A full 846-fit archive is required. Partial grids cannot be promoted.")
    assert (env["device"], env["epochs"], env["tiny"]) == ("cuda", 48, False)
    assert json.loads(z.read("environment.json")) == env
    assert sha(z.read("MANIFEST.json")) == env["manifest"]
    manifest = json.loads(z.read("MANIFEST.json"))
    ref = json.loads((HERE / "frozen/reference_manifest.json").read_text("utf-8"))
    for name in ("charts.npz", "delayed.npz", "model.py", "train.py", "PROTOCOL.txt", "check_inputs.py"):
        if manifest[name] != sha((work / name).read_bytes()):
            raise ValueError("Incompatible run input or code: " + name)
        if name.endswith((".txt", ".py")) and ref[name] != manifest[name]:
            raise ValueError("The frozen code or plan changed: " + name)
    assert sha(z.read("PROTOCOL.txt")) == ref["PROTOCOL.txt"]
    plan = json.loads(z.read("schedule.json"))
    assert sha(json.dumps(plan, sort_keys=True).encode()) == SCHEDULE
    files = {PATTERN.format(**j) for j in plan}
    times = json.loads(z.read("times.json"))
    assert len(files) == 846 and files == set(status["files"]) == set(times)
    contents = {f"fits/{n}" for n in files} | {
        "status.json", "environment.json", "schedule.json", "times.json", "PROTOCOL.txt", "MANIFEST.json"}
    assert set(z.namelist()) == contents and len(z.namelist()) == len(contents)
    assert all(0 < entry.file_size < 15_000_000 for entry in z.infolist())
    for n, h in status["files"].items():
        assert times[n]["sha256"] == h and times[n]["seconds"] >= 0
    return status, plan


def load_fit(z, job, status, d, split):
    name = PATTERN.format(**job)
    raw = z.read("fits/" + name)
    if sha(raw) != status["files"][name]:
        raise ValueError("Fit digest mismatch: " + name)
    train, idx, rescue = split
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        a = dict(data)
    assert str(a["job"]) + ".npz" == name
    assert np.array_equal(a["idx"], idx) and a["n_train"] == len(train)
    assert abs(a["rescue"] - rescue) < 1e-12
    assert a["loss"].shape == (48,) and np.isfinite(a["loss"]).all()
    sm = np.arange(20) < d["K"][idx, None]
    am = np.arange(20) < d["G"][idx, None]
    gid = d["gid"][idx]
    for epoch in (12, 24, 48):
        pred = a[f"pred{epoch}"]
        assert pred.shape == (len(idx), 20, 5) and np.isfinite(pred).all()
        assert pred.min() >= 0 and pred[:, :, [0, 1, 3, 4]].max() <= 1
        assert not np.any(pred[:, :, :2][~sm]) and not np.any(pred[:, :, 2:][~am])
        if job["arm"] not in ("LOCAL", "ORD", "MOVE", "LIST"):
            q = np.take_along_axis(pred[:, :, 3], gid, axis=1)
            assert (q - pred[:, :, 1])[sm].max() < 1e-6
            np.testing.assert_allclose(pred[:, :, 4] * (1 - rescue), pred[:, :, 3], atol=2e-6)
    if job["arm"] != "LOCAL":
        pmf = a["pmf"]
        assert pmf.shape == (len(idx), 20, 21) and np.isfinite(pmf).all()
        assert pmf.min() >= -1e-6
        np.testing.assert_allclose(pmf.sum(axis=2), sm, atol=1e-5)
        np.testing.assert_allclose(pmf[:, :, 0], pred[:, :, 1], atol=1e-5)
        if job["arm"] == "CAP":
            assert pmf[:, :, 1:].sum(axis=1).max() < 1.0001
    return a


def groups(path, work, d, delay):
    """Yield one family, arm and seed at a time to bound memory use."""
    with zipfile.ZipFile(path) as z:
        status, plan = verify_header(z, work)
        grouped, splits = {}, {}
        for j in plan:
            key = (j["mode"], j["width"], j["batch"], j["arm"], j["seed"])
            grouped.setdefault(key, {})[j["fold"]] = j
        for key, jobs in grouped.items():
            fits = {}
            assert sorted(jobs) == list(range(6))
            for f in range(6):
                group = (key[0], f)
                if group not in splits:
                    splits[group] = partitions(d, delay, *group)
                fits[f] = load_fit(z, jobs[f], status, d, splits[group])
            yield key, fits
