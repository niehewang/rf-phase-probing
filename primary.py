"""Six probe designs and eleven scores for four partial slots and a full burst."""

import csv
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import psutil
import threadpoolctl

import comparisons
import mlp
import rf
from probe import controls, optimize
from rf import (
    auc,
    chan,
    db,
    draw,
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
)

DATASETS = ("D200", "D160", "A200", "B200", "FD10", "FD20")
MODES = ("base", "alltap", "allsoft", "raw", "tap", "soft")
K = 10
R = 20
C = 79
T = 80
N = 48
L = 5
M = 4
ALGS = (
    "LS",
    "ratio",
    "gain",
    "msd",
    "match",
    "nearest",
    "SAC",
    "ModelDiff",
    "REEF-CKA",
    "Zest",
    "DoLoS",
)


def rank_p(cal, scores):
    """Finite-sample upper rank. Calibration ties count against attribution."""
    return (1 + (cal[:, None] >= scores[None, :]).sum(axis=0)) / (1 + len(cal))


def metrics(s):
    assert len(s) == C + 2 * T and np.isfinite(s).all()
    c, e, p = s[:C], s[C : C + T], s[C + T :]
    return [
        auc(p, e),
        np.mean(rank_p(c, p) <= 0.05),
        np.mean(rank_p(c, e) <= 0.05),
        np.sort(c)[-4],
    ]


def scores(x, info, Y):
    O, J, B, p, D, U = info
    fit = proj(O, Y)
    a = simple(info, Y)
    near = np.minimum.reduce([energy(Y - proj(F, Y)) for F in J.transpose(2, 0, 1)])
    a["nearest"] = np.log(near.clip(1.0e-22) / energy(Y - fit).clip(1.0e-22))
    a.update(comparisons.external(x, Y, fit))
    return {k: a[k] for k in ALGS}


def choose(pred, N, L, M):
    # equal whole-burst initialization for all methods
    b = pred[:, 1:].mean(1)
    o = pred[:, 0]
    t = np.arange(0, len(o) - N * M - L + 2, N)
    if len(t) > 192:
        t = t[np.linspace(0, len(t) - 1, 192).astype(int)]

    def direct(j):
        B = matrix(b, j, M * N, L)
        z = o[j + L - 1 : j + L - 1 + M * N]
        return energy(z - proj(B, z)) / energy(z)

    v = np.array([direct(j) for j in t])
    return int(t[v.argmax()]), t, v


def train(s, path, task):
    p = prep(s)

    def build(seeds):
        return mlp.Net(p, seeds).freeze(s)

    seed = 110000 + task * 1000
    bank = build(range(seed, seed + K + R + C + T))
    bank.save(path / "bank.npz")
    own = bank.select(slice(K, K + R))
    tune = own.finetune(p, epochs=2, lr=0.001)
    tune.save(path / "tune.npz")
    products = {"owner": own, "q8": own.quantize(8), "q12": own.quantize(12), "tune": tune}
    y = p[3]
    with (path / "utility.csv").open("x", newline="") as f:
        tab = csv.writer(f)
        tab.writerow(["class", "seed", "nmse_db", "power_db"])
        for kind, a in [("pool", bank), *products.items()]:
            for k in range(0, len(a.seeds), 8):
                ix = slice(k, k + 8)
                out = a.select(ix).forward(s[2])
                for seed, u in zip(a.seeds[ix], out.T):
                    tab.writerow(
                        [kind, seed, db(energy(u - y) / energy(y)), db(energy(u) / energy(y))]
                    )
    return bank, products


def score_block(y, o, h, w, snr):
    neg = observe(y, h[:, : C + T], w[:, : C + T], snr[: C + T])
    pos = observe(o, h[:, C:], w[:, C:], snr[C:])
    return np.column_stack((neg, pos))


def condition_list(mode, slot, i):
    if slot == M:
        return ["whole"]
    base = ["random", "weak"]
    if mode == "soft":
        base += ["q8", "q12", "tune", "notch", "colored", "overlong"]
        base += ["snr" + str(v) for v in [16, 22, 28, 34, 40, 46]]
    return base


def experiment(path, task, idx, bank, products, s, tab):
    """Evaluate all designs for one reference on the same paired draws."""
    t0 = time.perf_counter()
    net = bank.select([K + idx] + list(range(K)))
    neg = bank.select(slice(K + R, None))
    g = rng(750000 + 1000 * task + idx)
    n = C + T
    j, starts, quality = choose(net.forward(s[2][:9600]), N, L, M)
    x = s[2][j : j + M * N + L + 11]
    peak = max(abs(s[0]).max(), abs(x).max())
    H, W = draw(g, n, M * N, L)
    snr = g.uniform(22, 40, n)
    wide = chan(g, n, L + 3)
    wide[L:] *= 4
    wide /= np.sqrt(energy(wide))
    notch = H.copy()
    notch[1] = -0.93 * H[0]
    notch[2:] *= 0.15
    notch /= np.sqrt(energy(notch))
    raw = dict(
        H=H,
        W=W,
        snr=snr,
        notch=notch,
        wide=wide,
        seed_index=j,
        candidates=starts,
        quality=quality,
        peak=peak,
    )
    names = []
    vals = []
    for mode in MODES:
        t1 = time.perf_counter()
        z, hist = (x, None) if mode == "base" else optimize(net, x, N, L, mode, peak)
        runtime = time.perf_counter() - t1
        Z = net.forward(z)
        F = neg.forward(z)
        variants = {
            k: a.select([idx]).forward(z)[:, 0] for k, a in products.items() if k != "owner"
        }
        raw[mode] = z
        raw[mode + "_Z"] = Z
        raw[mode + "_F"] = F
        if hist is not None:
            raw[mode + "_history"] = hist
        for a in range(M + 1):
            off = 0 if a == M else N * a
            ns = N * M if a == M else N
            info = setup(Z[:, 0], Z[:, 1:], off, ns, L)
            O = info[0]
            slic = slice(off, off + ns)
            xobs = z[16 + off : 16 + off + ns]
            d, h = geometry(Z[:, 0], Z[:, 1:].mean(1), off, ns, L)
            raw[f"{mode}_{a}_hmin"] = h
            for cond in condition_list(mode, a, idx):
                hh = H
                w = W[slic]
                sv = snr
                positive = O
                negative = matrix(F, off, ns, L)
                if cond == "weak":
                    hh = np.tile(h[:, None], n)
                if cond in variants:
                    positive = matrix(variants[cond], off, ns, L)
                    raw[mode + "_" + cond] = variants[cond]
                if cond == "notch":
                    hh = notch
                if cond == "colored":
                    w = (w + 0.8 * np.roll(w, 1, axis=0)) / np.sqrt(1.64)
                if cond == "overlong":
                    # delayed taps beyond the logged model support use zero initial state
                    hh = wide
                    negative = matrix(np.pad(F, ((3, 0), (0, 0))), off, ns, L + 3)
                    positive = matrix(np.pad(Z[:, 0], (3, 0)), off, ns, L + 3)
                if cond.startswith("snr"):
                    sv = np.full(n, float(cond[3:]))
                Y = score_block(negative, positive, hh, w, sv)
                before = time.perf_counter()
                allsc = scores(xobs, info, Y)
                elapsed = time.perf_counter() - before
                names.append(f"{mode}/{a}/{cond}")
                vals.append(np.stack(list(allsc.values())))
                if mode == "soft" and cond == "random":
                    raw[f"obs_{a}"] = Y
                    raw[f"QO_{a}"] = Y - proj(info[0], Y)
                    raw[f"QB_{a}"] = Y - proj(info[2], Y)
                for k, sc in allsc.items():
                    tab.writerow(
                        [
                            DATASETS[task],
                            idx,
                            mode,
                            a,
                            cond,
                            k,
                            *metrics(sc),
                            d,
                            energy(info[4][:, 0]) / energy(O[:, 0]),
                            np.linalg.cond(O),
                            np.linalg.cond(info[2]),
                            runtime,
                            elapsed,
                        ]
                    )
    assert len(names) == 102 and len(set(names)) == len(names)
    np.savez(path / f"trial{idx:02}.npz", **raw, keys=names, algs=ALGS, scores=np.stack(vals))
    return time.perf_counter() - t0


def run_one(folder, task):
    with threadpoolctl.threadpool_limits(1):
        np.seterr(invalid="raise", divide="raise", over="raise")
        name = DATASETS[task]
        path = folder / name
        path.mkdir()
        start = time.time()
        with (path / "log.txt").open("x", buffering=1) as log:
            print("starting", file=log)
            s = signal(name, "test")
            bank, products = train(s, path, task)
            print("trained", time.time() - start, file=log)
            with (path / "scores.csv").open("x", newline="") as f:
                tab = csv.writer(f)
                tab.writerow(
                    "record owner design slot condition method auc tpr fpr cutoff delta direct kappa_o kappa_b synth_seconds score_seconds".split()
                )
                for i in range(R):
                    if psutil.virtual_memory().available < 300 * 1024**2:
                        raise RuntimeError("low available memory")
                    sec = experiment(path, task, i, bank, products, s, tab)
                    f.flush()
                    print("reference", i, sec, "elapsed", time.time() - start, file=log)
        result = {}
        for file in path.iterdir():
            with file.open("rb") as a:
                result[file.name] = hashlib.file_digest(a, "sha256").hexdigest()
        (folder / (name + ".json")).write_text(json.dumps(result, indent=2))
        return name, time.time() - start


def run(folder):
    print("running six captures", flush=True)
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(run_one, folder, k) for k in range(len(DATASETS))]
        for j in as_completed(jobs):
            print("finished", j.result(), flush=True)


def check():
    rf.check_geometry()
    controls()
    comparisons.check()
    assert sum(len(condition_list(k, a, 0)) for k in MODES for a in range(M + 1)) == 102
    b = np.arange(79)
    assert np.array_equal(rank_p(b, np.array([100, 78, 76, 75, 0])) * 80, [1, 2, 4, 5, 80])
    assert metrics(np.r_[b, np.full(80, -1), np.full(80, 100)]) == [1.0, 1.0, 0.0, 75.0]
    assert metrics(np.ones(239)) == [0.5, 0.0, 0.0, 1.0]
    g = rng(9)
    q = g.normal(size=(208, 14)) + 1j * g.normal(size=(208, 14))
    x = q[:48, 0]
    info = setup(q[:, 0], q[:, 1:], 0, 48, 5)
    assert np.isclose(
        energy(info[4][:, 0]) / energy(info[0][:, 0]), choose(q[:52], 48, 5, 1)[2][0]
    )
    h, w = draw(g, C + T, N, L)
    F = g.normal(size=(N + L - 1, C + T)) + 1j * g.normal(size=(N + L - 1, C + T))
    Y = score_block(matrix(F, 0, N, L), info[0], h, w, np.full(C + T, 54.0))
    sc = scores(x, info, Y)
    assert len(sc) == 11 and metrics(sc["ratio"])[0] > 0.99
    assert np.allclose(
        sc["ratio"],
        [
            np.log(
                np.linalg.lstsq(info[2], y, rcond=None)[1][0]
                / np.linalg.lstsq(info[0], y, rcond=None)[1][0]
            )
            for y in Y.T
        ],
    )
    print("rank, count, tie and scalar LS checks OK")
