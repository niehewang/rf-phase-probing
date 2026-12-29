"""Probe lengths, objective variants, paired transformations and shifted nulls."""

import csv
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import threadpoolctl

import comparisons
import mlp
from datasets import ROOT
from primary import DATASETS, C, K, L, R, T, choose, metrics, score_block, scores
from probe import Net, controls, criterion, optimize
from rf import draw, geometry, matrix, observe, prep, proj, rms, rng, setup, signal, taps

parent = ROOT / "primary"


def integrity():
    for name in DATASETS:
        for filename, h in json.loads((parent / (name + ".json")).read_text()).items():
            with (parent / name / filename).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == h


def check():
    controls()
    comparisons.check()
    g = rng(12)
    w = g.normal(size=(48, 10)) + 1j * g.normal(size=(48, 10))
    O = w[:, :5]
    B = w[:, 5:]
    A = O - proj(B, O)
    d = criterion(O, B, "product")[0]
    assert np.isclose(
        d, (np.linalg.slogdet(A.conj().T @ A)[1] - np.linalg.slogdet(O.conj().T @ O)[1]) / 5
    )
    integrity()
    print("independent determinant identity and input manifests OK")


def condition(trial, net, negative, z, N, offsets, label, q, kind, H, W, sv, store, shift=None):
    Z = net.forward(z)
    F = negative.forward(z)
    P = Z[:, 0]
    store[label + "_" + kind + "_z"] = z
    if shift is not None:
        alien = shift.forward(z)
    for off in offsets:
        info = setup(P, Z[:, 1:], off, N, L)
        X = matrix(F, off, N, L)
        x = z[16 + off : 16 + off + N]
        d, h = geometry(P, Z[:, 1:].mean(1), off, N, L)
        for c, A in [("random", H), ("weak", np.tile(h[:, None], H.shape[1]))]:
            if shift is not None and c == "weak":
                continue
            Y = score_block(X, info[0], A, W[off : off + N], sv)
            if shift is not None and c == "random":
                Y[:, C : C + T] = observe(
                    matrix(alien, off, N, L), A[:, C:], W[off : off + N, C:], sv[C:]
                )
            sc = scores(x, info, Y)
            store[f"{label}_{kind}_{off}_{c}"] = np.stack(list(sc.values()))
            for m, a in sc.items():
                trial.writerow([q, label, kind, off, c, m, d, *metrics(a)])


def fixed(trial, a, i, store, other_banks):
    H, W, sv = a["H"], a["W"], a["snr"]
    F0 = taps(a["base_Z"][:, 0], L)
    floor = rms(F0 @ H) * 10.0 ** (-sv / 20)
    for kind in ["base", "alltap", "allsoft", "raw", "tap", "soft"]:
        z, Z, F = a[kind], a[kind + "_Z"], a[kind + "_F"]
        Oo = taps(Z[:, 0], L)
        X = taps(F, L)
        yn = np.einsum("ntp,pt->nt", X, H) + W * floor
        Y0 = np.column_stack((yn, (Oo @ H + W * floor)[:, C:]))
        for off, ns in [(0, 48), (48, 48), (96, 48), (144, 48), (0, 192)]:
            info = setup(Z[:, 0], Z[:, 1:], off, ns, L)
            x = z[16 + off : 16 + off + ns]
            d, _ = geometry(Z[:, 0], Z[:, 1:].mean(1), off, ns, L)

            def record(label, Y):
                sc = scores(x, info, Y)
                store[f"{label}_{kind}_{off}_random"] = np.stack(list(sc.values()))
                for m, u in sc.items():
                    trial.writerow([i, label, kind, off, "random", m, d, *metrics(u)])

            record("fixed" if ns == 48 else "allfixed", Y0[off : off + ns])
            if ns > 48:
                continue
            if kind in ("soft", "tap"):
                for base in ["tap", "soft"]:
                    hh = np.tile(a[f"{base}_{off//48}_hmin"][:, None], C + T)
                    record(
                        "cross" + base,
                        score_block(X[off : off + ns], info[0], hh, W[off : off + ns], sv),
                    )
            if kind == "soft":
                for tag, outputs in other_banks.items():
                    record(
                        "matched" + tag,
                        score_block(
                            taps(outputs, L)[off : off + ns],
                            taps(a[kind + "_" + tag], L)[off : off + ns],
                            H,
                            W[off : off + ns],
                            sv,
                        ),
                    )


def run_one(folder, task):
    name = DATASETS[task]
    path = folder / name
    path.mkdir()
    with threadpoolctl.threadpool_limits(1):
        np.seterr(over="raise", divide="raise", invalid="raise")
        bank = mlp.Net.load(parent / name / "bank.npz")
        s = signal(name, "test")
        negative = bank.select(slice(K + R, None))
        variants = {
            "q8": negative.quantize(8),
            "q12": negative.quantize(12),
            "tune": negative.finetune(prep(s), epochs=2, lr=0.001),
        }
        variants["tune"].save(path / "negative_tune.npz")
        # A distinct, independent architecture for a calibration stress control
        alt = Net(
            prep(s), range(900000 + task * 100, 900000 + task * 100 + T), adapt="relu", width=32
        ).freeze(s)
        paired = None
        if name in ("A200", "B200"):
            altname = "B200" if name == "A200" else "A200"
            other = mlp.Net.load(parent / altname / "bank.npz")
            paired = other.select(slice(K + R + C, None))
        with (path / "scores.csv").open("x", newline="") as f:
            trial = csv.writer(f)
            trial.writerow(
                "owner condition mode offset channel method delta auc tpr fpr cutoff".split()
            )
            for i in range(8):
                start = time.perf_counter()
                net = bank.select([K + i] + list(range(K)))
                saved = {}
                with np.load(parent / name / f"trial{i:02}.npz") as a:
                    H, W, sv = a["H"], a["W"], a["snr"]
                    x = a["base"]
                    peak = float(a["peak"])
                    fixed(
                        trial,
                        a,
                        i,
                        saved,
                        {k: model.forward(a["soft"]) for k, model in variants.items()},
                    )
                    for mode in ["mean", "product", "hard"]:
                        z, hist = optimize(net, x, 48, L, mode, peak)
                        saved[mode + "_history"] = hist
                        condition(
                            trial,
                            net,
                            negative,
                            z,
                            48,
                            [0, 48, 96, 144],
                            "metric",
                            i,
                            mode,
                            H,
                            W,
                            sv,
                            saved,
                        )
                    for mode in ("alltap", "allsoft", "tap", "soft"):
                        condition(
                            trial,
                            net,
                            negative,
                            a[mode],
                            48,
                            [24, 72, 120],
                            "middle",
                            i,
                            mode,
                            H,
                            W,
                            sv,
                            saved,
                        )
                    for label, model in [("alt", alt), ("repeat", paired)]:
                        if model is not None:
                            condition(
                                trial,
                                net,
                                negative,
                                a["soft"],
                                48,
                                [0, 48, 96, 144],
                                label,
                                i,
                                "soft",
                                H,
                                W,
                                sv,
                                saved,
                                model,
                            )
                pred = net.forward(s[2][:9600])
                for N in (32, 96):
                    g = rng(128000 + task * 1500 + i * 100 + N)
                    H, W = draw(g, C + T, N * 4, L)
                    sv = g.uniform(22, 40, C + T)
                    j, _, _ = choose(pred, N, L, 4)
                    x = s[2][j : j + 4 * N + 16]
                    for mode in ["allsoft", "soft"]:
                        z, hist = optimize(
                            net, x, N, L, mode, max(abs(x).max(), abs(s[0]).max())
                        )
                        condition(
                            trial,
                            net,
                            negative,
                            z,
                            N,
                            list(range(0, 4 * N, N)),
                            f"len{N}",
                            i,
                            mode,
                            H,
                            W,
                            sv,
                            saved,
                        )
                np.savez(path / f"add{i:02}.npz", **saved)
                f.flush()
                with (path / "log.txt").open("a") as a:
                    print("completed", i, time.perf_counter() - start, file=a)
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
