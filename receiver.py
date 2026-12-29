"""Timing and filter uncertainty with matched and composite calibration."""

import csv
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import threadpoolctl

import ablation
import mlp
from primary import DATASETS, C, K, R, T, metrics, score_block, scores
from probe import Net, optimize
from rf import (
    chan,
    energy,
    geometry,
    matrix,
    observe,
    prep,
    proj,
    rng,
    setup,
    signal,
    simple,
    taps,
)


def padded(y, l):
    assert l in (5, 8)
    return taps(np.pad(y, ((l - 5, 0),) + ((0, 0),) * (y.ndim - 1)), l)


def residual(D, Y, start, span):
    return np.min([energy(Y - proj(D[start + k : start + k + 44], Y)) for k in span], axis=0)


def bank(z, Y, start, l, b):
    o = padded(z[:, 0], l)
    v = padded(z[:, 1:].mean(1), l)
    span = range(-2, 3) if b else [0]
    return np.log(
        residual(v, Y, start, span).clip(1e-22) / residual(o, Y, start, span).clip(1e-22)
    )


def shifted(x, p, j):
    t = np.arange(44)[:, None] + j + p[None, :]
    return x[t, np.arange(len(p))[None, :]]


def check():
    g = rng(45)
    z = g.normal(size=(196, 11)) + 1j * g.normal(size=(196, 11))
    h = chan(g, 12, 8)
    x = padded(z[:, 0], 8)
    assert x.shape == (192, 8) and np.allclose(
        x @ h[:, 0], np.convolve(z[:, 0], h[:, 0])[4:196]
    )
    pp = g.choice([-2, -1, 1, 2], size=12)
    y = shifted(x @ h, pp, 146)
    assert np.allclose(y, np.column_stack([x[146 + k : 190 + k] @ v for k, v in zip(pp, h.T)]))
    assert np.min(bank(z, y, 146, 8, True)) > 35
    assert np.max(bank(z, y, 146, 5, False)) < 30
    zz = z.copy()
    zz[:, 0] = zz[:, 1:].mean(1)
    assert np.max(abs(bank(zz, y, 146, 8, True))) < 1.0e-10
    for l in (5, 8):
        for b in (False, True):

            def error(u):
                return np.min(
                    [
                        np.linalg.lstsq(padded(u, l)[146 + k : 190 + k], y, rcond=None)[1]
                        for k in (range(-2, 3) if b else [0])
                    ],
                    axis=0,
                )

            a = y.copy()
            y += 0.03 * (g.normal(size=y.shape) + 1j * g.normal(size=y.shape))
            assert np.allclose(
                bank(z, y, 146, l, b), np.log(error(z[:, 1:].mean(1)) / error(z[:, 0]))
            )
            y = a
    print("temporal index and union residual controls OK")


def run_one(folder, task):
    name = DATASETS[task]
    path = folder / name
    path.mkdir()
    with threadpoolctl.threadpool_limits(1):
        np.seterr(over="raise", divide="raise", invalid="raise")
        nets = mlp.Net.load(ablation.parent / name / "bank.npz")
        negative = nets.select(slice(K + R, None))
        alt = Net(
            prep(signal(name, "test")),
            range(2100000 + 100 * task, 2100000 + 100 * task + C),
            adapt="relu",
            width=32,
        ).freeze(signal(name, "test"))
        repeat = None
        if name in ("A200", "B200"):
            other = "B200" if name == "A200" else "A200"
            repeat = mlp.Net.load(ablation.parent / other / "bank.npz").select(
                slice(K + R, K + R + C)
            )
        with (path / "scores.csv").open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow("owner design slot condition detector delta auc tpr fpr cutoff".split())
            for i in range(R):
                net = nets.select([K + i] + list(range(K)))
                t0 = time.time()
                with np.load(ablation.parent / name / f"trial{i:02}.npz") as a:
                    H, W, sv, wide = a["H"], a["W"], a["snr"], a["wide"]
                    z, hist = optimize(net, a["base"], 48, 5, "balance", float(a["peak"]))
                    Z = net.forward(z)
                    F = negative.forward(z)
                    saved = dict(balance=z, history=hist, Z=Z, F=F)
                    if i < 8:
                        for tag, nm in [("alt", alt), ("repeat", repeat)]:
                            if nm is None:
                                continue
                            cal = nm.forward(a["soft"])
                            ref = a["soft_Z"]
                            for k in range(4):
                                j = k * 48
                                info = setup(ref[:, 0], ref[:, 1:], j, 48, 5)
                                Y = observe(
                                    matrix(cal, j, 48, 5), H[:, :C], W[j : j + 48, :C], sv[:C]
                                )
                                saved[f"cal_{tag}_{k}"] = simple(info, Y)["ratio"]
                    for slot in range(4):
                        j = 48 * slot
                        O = matrix(Z[:, 0], j, 48, 5)
                        X = matrix(F, j, 48, 5)
                        d, h = geometry(Z[:, 0], Z[:, 1:].mean(1), j, 48, 5)
                        info = setup(Z[:, 0], Z[:, 1:], j, 48, 5)
                        for cond, hh in [("random", H), ("weak", np.tile(h[:, None], C + T))]:
                            Y = score_block(X, O, hh, W[j : j + 48], sv)
                            sc = scores(z[16 + j : 16 + j + 48], info, Y)
                            for alg, v in sc.items():
                                saved[f"balance_{slot}_{cond}_{alg}"] = v
                                w.writerow([i, "balance", slot, cond, alg, d, *metrics(v)])
                    g = rng(1940000 + 1000 * task + i)
                    for slot in range(4):
                        start = slot * 48 + 2
                        drift = g.choice([-2, -1, 1, 2], size=C + T)
                        saved["shift" + str(slot)] = drift
                        for design in ["soft", "allsoft", "tap", "balance"]:
                            u, fm = (
                                (Z, F)
                                if design == "balance"
                                else (a[design + "_Z"], a[design + "_F"])
                            )
                            for l, hh in [(5, H), (8, wide)]:
                                X = padded(fm, l)
                                O = padded(u[:, 0], l)
                                for jitter in [False, True]:
                                    c = ("jitter" if jitter else "center") + str(l)
                                    p = drift if jitter else np.zeros_like(drift)
                                    seg = shifted(X, p, start)
                                    pos = shifted(
                                        np.broadcast_to(O[:, None, :], X.shape), p, start
                                    )
                                    # pos is a distinct delayed matrix per draw
                                    noise = shifted(W, p, start)
                                    Y = np.column_stack(
                                        (
                                            observe(seg, hh, noise, sv),
                                            observe(
                                                pos[:, C:], hh[:, C:], noise[:, C:], sv[C:]
                                            ),
                                        )
                                    )
                                    for fit in (5, 8):
                                        for align in [False, True]:
                                            label = ("bank" if align else "fix") + str(fit)
                                            v = bank(u, Y, start, fit, align)
                                            saved[f"{design}_{slot}_{c}_{label}"] = v
                                            w.writerow(
                                                [i, design, slot, c, label, "", *metrics(v)]
                                            )
                np.savez(path / f"robust{i:02}.npz", **saved)
                f.flush()
                with (path / "log.txt").open("a") as o:
                    print("completed", i, time.time() - t0, file=o)
        dig = {}
        for f in path.iterdir():
            with f.open("rb") as a:
                dig[f.name] = hashlib.file_digest(a, "sha256").hexdigest()
        (folder / (name + ".json")).write_text(json.dumps(dig, indent=2))
    return name


def run(folder):
    with ProcessPoolExecutor(max_workers=2) as pool:
        for j in as_completed([pool.submit(run_one, folder, k) for k in range(6)]):
            print("finished", j.result(), flush=True)
