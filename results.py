"""Check stored scores and derive tables, plot data and uncertainty estimates."""

import hashlib
import json
from math import comb

import numpy as np
import pandas as pd
from scipy.stats import beta, betabinom, rankdata
from threadpoolctl import threadpool_limits

import radii
from datasets import ROOT
from primary import DATASETS

D = ROOT
d = ROOT / "primary"
E = ROOT / "results"
names = list(DATASETS)


def sha(f):
    with f.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def vector_metrics(a):
    c, n, p = np.split(a, [79, 159], axis=-1)
    nr = (c[..., None, :] >= n[..., None]).sum(-1)
    pr = (c[..., None, :] >= p[..., None]).sum(-1)
    sortedn = np.sort(n, axis=-1)

    def u(x, y):
        return (np.searchsorted(x, y, "left") + np.searchsorted(x, y, "right")) / 160.0

    au = np.array(
        [u(i, j).mean() for i, j in zip(sortedn.reshape(-1, 80), p.reshape(-1, 80))]
    ).reshape(a.shape[:-1])
    diag = ((p > n) + 0.5 * (p == n)).mean(-1)
    return [
        au,
        (pr <= 3).mean(-1),
        (nr <= 3).mean(-1),
        np.sort(c, axis=-1)[..., -4],
        (80 * au - diag) / 79,
    ]


def selftest():
    a = np.stack([np.tile(np.arange(239), (3, 1)), np.ones((3, 239))])
    u, p, n, c, off = vector_metrics(a)
    assert np.array_equal(u, np.array([[1] * 3, [0.5] * 3])) and np.allclose(off, u)
    assert np.all(n[0] == 1) and np.all(n[1] == 0) and np.array_equal(c[:, 0], [75.0, 1.0])
    assert np.allclose(vector_metrics(-a)[0][0], 0.0)


def verify(name):
    path = d / name
    manifest = json.loads((d / (name + ".json")).read_text())
    manifest.update(json.loads((d / (name + ".runtime.json")).read_text()))
    for file, h in manifest.items():
        assert sha(path / file) == h
    data = pd.read_csv(path / "scores.csv")
    assert len(data) == 20 * 11 * 102
    assert len(data.drop_duplicates(["design", "condition", "slot", "owner", "method"])) == len(
        data
    )
    out = []
    geo = []
    for i in range(20):
        q = data[data.owner == i].copy()
        with np.load(path / f"trial{i:02}.npz") as a:
            sc = a["scores"]
            assert sc.shape == (102, 11, 239) and np.isfinite(sc).all()
            calc = vector_metrics(sc)
            for key, u in zip(("auc", "tpr", "fpr", "cutoff", "off_auc"), calc):
                if key != "off_auc":
                    assert np.allclose(q[key], u.ravel(), rtol=1.0e-10, atol=1e-11)
                else:
                    q[key] = u.ravel()
            assert np.array_equal(q.method.values, np.tile(a["algs"], 102))
            assert np.array_equal(
                (q.design + "/" + q.slot.astype(str) + "/" + q.condition).values[::11],
                a["keys"],
            )
            out.append(q)
            f0 = np.fft.fft(a["base"])
            for mode in q.design.unique():
                z = a[mode]
                X = np.fft.fft(z)
                m = abs(f0) > 1e-8
                err = max(abs(abs(X) - abs(f0)))
                shift = np.max(abs(np.angle(X[m] / f0[m])))
                assert err < 1e-8 and shift <= 0.850001 and abs(z).max() < a["peak"] + 1e-7
                for j in range(4):
                    y = a[mode + "_Z"]
                    r = np.lib.stride_tricks.sliding_window_view(
                        y[48 * j : 48 * j + 52], 5, axis=0
                    )
                    O = r[:, 0, ::-1]
                    B = r[:, 1:, ::-1].mean(1)
                    h = a[f"{mode}_{j}_hmin"]
                    v = O @ h
                    resid = v - B @ np.linalg.lstsq(B, v, rcond=None)[0]
                    delta = np.linalg.norm(resid) ** 2 / np.linalg.norm(v) ** 2
                    l = np.linalg.svd(
                        np.linalg.qr(B)[0].conj().T @ np.linalg.qr(O)[0], compute_uv=False
                    )
                    lam = 1 - l**2
                    u = q[(q.design == mode) & (q.slot == j)]
                    assert np.allclose(u.delta, delta, atol=1e-10)
                    assert abs(delta - lam.min()) < 1e-10
                    geo.append(
                        [
                            name,
                            i,
                            mode,
                            j,
                            err,
                            shift,
                            abs(z).max(),
                            float(a["peak"]),
                            delta,
                            5 / np.sum(1 / lam),
                            *lam,
                        ]
                    )
            for j in range(4):
                k = list(a["keys"]).index(f"soft/{j}/random")
                score = np.log(
                    (abs(a[f"QB_{j}"]) ** 2).sum(0) / (abs(a[f"QO_{j}"]) ** 2).sum(0)
                )
                assert np.allclose(score, sc[k, 1])
    pd.DataFrame(
        geo,
        columns="record owner design slot spec_error phase maxamp limit delta harmonic l1 l2 l3 l4 l5".split(),
    ).to_csv(E / (name + "_geo.csv"), index=False)
    pd.concat(out).to_csv(E / (name + "_valid.csv"), index=False)
    print(name, len(data), "integrity and recomputation checks passed", flush=True)


def report():
    data = pd.concat([pd.read_csv(E / (k + "_valid.csv")) for k in names])
    assert len(data) == 134640
    u = pd.concat([pd.read_csv(d / k / "utility.csv").assign(record=k) for k in names])
    u.to_csv(E / "utility.csv", index=False)
    geo = pd.concat([pd.read_csv(E / (k + "_geo.csv")) for k in names])
    geo.to_csv(E / "geometry.csv", index=False)
    print(
        "constraint and eigenvalue extrema",
        geo.spec_error.max(),
        geo.phase.max(),
        (geo.limit - geo.maxamp).min(),
        geo.delta.min(),
        data.kappa_o.max(),
    )
    print("NMSE by parent", u.groupby(["record", "class"]).nmse_db.median().unstack().round(2))
    rec = (
        data.groupby(["record", "condition", "design", "method", "owner"])
        .agg(
            auc=("auc", "mean"),
            weakest=("auc", "min"),
            off=("off_auc", "min"),
            tpr=("tpr", "mean"),
            fpr=("fpr", "mean"),
            delta=("delta", "min"),
            synth=("synth_seconds", "first"),
            score=("score_seconds", "mean"),
        )
        .reset_index()
    )
    rec.to_csv(E / "replicates.csv", index=False)
    for sort, file in [
        (["record", "design", "condition", "method"], "group"),
        (["design", "condition", "method"], "all"),
    ]:
        rec.groupby(sort)[
            ["auc", "weakest", "off", "tpr", "fpr", "delta", "synth", "score"]
        ].mean().to_csv(E / (file + ".csv"))
    q = rec[rec.method == "ratio"]
    g = q[q.condition.isin(["random", "weak", "whole"])]
    print("averages")
    print(
        g.groupby(["condition", "design"])[["weakest", "off", "auc", "tpr", "fpr"]]
        .mean()
        .round(4)
    )
    print("synthesis", g[g.condition == "random"].groupby("design").synth.median().round(3))
    print(g.groupby(["record", "condition", "design"]).weakest.mean().unstack().round(4))
    print("all methods")
    print(
        rec[(rec.design == "soft") & (rec.condition == "random")]
        .groupby("method")[["auc", "weakest", "tpr", "fpr"]]
        .mean()
        .round(4)
    )
    print("stress")
    print(
        q[q.design == "soft"]
        .groupby("condition")[["auc", "weakest", "tpr", "fpr"]]
        .mean()
        .round(4)
    )
    b = g[g.condition == "random"].pivot(
        index=["record", "owner"], columns="design", values="delta"
    )
    diff = 10 * np.log10(b.rdiv(b.soft, axis=0))
    print("gain in dB", diff.median().round(3))
    diff.to_csv(E / "gains.csv")
    return g


def bootstrap(g):
    modes = ["allsoft", "tap", "soft", "alltap"]
    gs = np.random.default_rng(133777)
    changes = []
    for c in ["random", "weak"]:
        bank = []
        effects = []
        fixed = []
        for name in names:
            # The same column carries a negative seed and the paired draw of channel and noise.
            B = 999
            cm = gs.multinomial(80, np.ones(80) / 80, size=B) / 80
            ow = gs.multinomial(20, np.ones(20) / 20, size=B) / 20
            fixedw = gs.multinomial(20, np.ones(20) / 20, size=5000) / 20
            scores = []
            for i in range(20):
                with np.load(d / name / f"trial{i:02}.npz") as a:
                    sel = [
                        list(a["keys"]).index(f"{m}/{k}/{c}") for m in modes for k in range(4)
                    ]
                    score = a["scores"][sel, 1, 79:]
                    scores.append(score)
            allscores = np.array(scores)
            e, p = np.split(allscores, 2, axis=2)
            comp = (p[:, :, :, None] > e[:, :, None, :]).astype(float) + 0.5 * (
                p[:, :, :, None] == e[:, :, None, :]
            )
            calc = comp.mean(axis=(2, 3)).reshape(20, 4, 4).min(-1)
            true = (
                g[(g.record == name) & (g.condition == c)]
                .pivot(index="owner", columns="design", values="weakest")[modes]
                .values
            )
            assert np.allclose(calc, true)
            # Quadratic weights preserve the diagonal of the paired empirical distribution.
            mat = comp.reshape(-1, 6400)
            prob = (cm[:, :, None] * cm[:, None, :]).reshape(B, 6400)
            boot = (prob @ mat.T).reshape(B, 20, 4, 4).min(-1)
            bank.append((boot * ow[:, :, None]).sum(axis=1))
            fixed.append(fixedw @ calc)
            effects.append(calc)
        for r, tag in [(bank, "crossed"), (fixed, "owner")]:
            b = np.mean(r, axis=0)
            m = np.concatenate(effects).mean(0)
            for j in [0, 1, 3]:
                low, high = np.quantile(b[:, 2] - b[:, j], [0.025, 0.975])
                changes.append([c, tag, modes[j], m[2] - m[j], low, high])
    tab = pd.DataFrame(
        changes, columns=["condition", "resample", "baseline", "estimate", "lo", "hi"]
    )
    print(tab.round(5).to_string(index=False))
    tab.to_csv(E / "intervals.csv", index=False)


def validate(d, k):
    for name, h in json.loads((d / (k + ".json")).read_text()).items():
        with (d / k / name).open("rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == h
    return pd.read_csv(d / k / "scores.csv")


def check_table(s, z):
    assert s.shape == (len(z), 239) and np.isfinite(s).all()
    b = np.sort(s[:, :79], axis=1)[:, -4, None]
    q = rankdata(s[:, 79:], axis=1)[:, 80:]
    r = np.column_stack(
        [(q.sum(1) - 3240) / 6400, (s[:, 159:] > b).mean(1), (s[:, 79:159] > b).mean(1), b]
    )
    np.testing.assert_allclose(
        r, z[["auc", "tpr", "fpr", "cutoff"]].values, rtol=2e-12, atol=2e-13
    )


def verify_ablation():
    frames = []
    transfer = []
    for name in names:
        q = validate(D / "ablation", name)
        for i in range(20):
            with np.load(D / "primary" / name / f"trial{i:02}.npz") as a:
                keys = list(a["keys"])
                algs = list(a["algs"])
                s = a["scores"][:, 1, :]
                for j, key in enumerate(keys):
                    m, k, c = key.split("/")
                    if m == "soft" and c != "whole":
                        t = np.sort(s[keys.index("soft/" + k + "/random"), :79])[-4]
                        transfer.append(
                            [
                                name,
                                i,
                                int(k),
                                c,
                                t,
                                (s[j, 159:] > t).mean(),
                                (s[j, 79:159] > t).mean(),
                            ]
                        )
                if i >= 8:
                    continue
                z = q[q.owner == i]
                with np.load(D / "ablation" / name / f"add{i:02}.npz") as b:
                    assert len(z) == len(
                        z.drop_duplicates(["condition", "mode", "offset", "channel", "method"])
                    )
                    u = {key: b[key] for key in b.files}
                    score = np.array(
                        [
                            u[f"{t.condition}_{t.mode}_{t.offset}_{t.channel}"][
                                algs.index(t.method)
                            ]
                            for t in z.itertuples()
                        ]
                    )
                    check_table(score, z)
                    for m in ["hard", "mean", "product"]:
                        x = u[f"metric_{m}_z"]
                        X = np.fft.fft(x)
                        Q = np.fft.fft(a["base"])
                        assert (
                            np.allclose(abs(X), abs(Q))
                            and max(abs(np.angle(X / Q))) < 0.850001
                            and max(abs(x)) < float(a["peak"]) + 1.0e-8
                        )
                    for tag, orig in [("crosstap", "tap"), ("crosssoft", "soft")]:
                        for j in range(4):
                            assert np.allclose(
                                u[f"{tag}_{orig}_{48*j}_random"],
                                a["scores"][keys.index(f"{orig}/{j}/weak")],
                                atol=5.0e-11,
                            )
        frames.append(q.assign(record=name))
    u = pd.concat(frames, ignore_index=True)
    print("verified", len(u))
    t = pd.DataFrame(transfer, columns="record owner slot condition cutoff tpr fpr".split())
    t.to_csv(E / "transfer.csv", index=False)
    print("nominal threshold transfer")
    print(t.groupby("condition")[["tpr", "fpr"]].mean().round(5))
    u.to_csv(E / "extras.csv", index=False)
    rec = (
        u.groupby(["record", "owner", "condition", "mode", "channel", "method"])
        .agg(
            weakest=("auc", "min"),
            auc=("auc", "mean"),
            tpr=("tpr", "mean"),
            fpr=("fpr", "mean"),
            delta=("delta", "min"),
        )
        .reset_index()
    )
    g = pd.read_csv(E / "replicates.csv")
    g = (
        g[(g.owner < 8) & (g.condition.isin(["random", "weak"]))]
        .rename(columns={"design": "mode", "condition": "channel"})
        .assign(condition="metric")
    )
    rec = pd.concat([rec, g], ignore_index=True)
    rec.to_csv(E / "extra_replicates.csv", index=False)
    p = rec[rec.method == "ratio"]
    print(
        p.groupby(["condition", "channel", "mode"])[["weakest", "auc", "tpr", "fpr"]]
        .mean()
        .round(5)
        .to_string()
    )
    print("relative geometric gain vs global")
    a = p[(p.condition == "metric") & (p.channel == "random")].pivot(
        index=["record", "owner"], columns="mode", values="delta"
    )
    print((10 * np.log10(a.div(a.allsoft, axis=0))).median().round(4))
    print("out of family")
    print(
        p[(p.condition == "alt") | (p.condition == "repeat")]
        .groupby(["condition", "record"])
        .fpr.mean()
    )


def verify_receiver():
    frames = []
    rates = []
    for k in names:
        z = validate(D / "receiver", k)
        validate(D / "ablation", k)
        assert len(z) == 344 * 20
        for i in range(20):
            g = z[z.owner == i]
            with (
                np.load(D / "receiver" / k / f"robust{i:02}.npz") as f,
                np.load(D / "primary" / k / f"trial{i:02}.npz") as a,
            ):
                s = np.array(
                    [
                        f[f"{m.design}_{m.slot}_{m.condition}_{m.detector}"]
                        for m in g.itertuples()
                    ]
                )
                check_table(s, g)
                X = np.fft.fft(f["balance"])
                Q = np.fft.fft(a["base"])
                assert (
                    np.allclose(abs(X), abs(Q))
                    and max(abs(np.angle(X / Q))) < 0.850001
                    and max(abs(f["balance"])) < float(a["peak"]) + 1.0e-8
                )
                for j in range(4):
                    assert set(f["shift" + str(j)]) == {-2, -1, 1, 2}
                ind = g.condition.isin(["center5", "center8", "jitter5", "jitter8"])
                tt = g.loc[ind].copy()
                nom = (
                    tt[tt.condition == "center5"]
                    .set_index(["design", "slot", "detector"])
                    .cutoff
                )
                t = np.array(
                    [nom.loc[(v.design, v.slot, v.detector)] for v in tt.itertuples()]
                )[:, None]
                tt["fixed_fp"] = (s[ind, 79:159] > t).mean(1)
                tt["fixed_tp"] = (s[ind, 159:] > t).mean(1)
                frames.extend([tt.assign(record=k), g.loc[~ind].assign(record=k)])
                if i < 8:
                    with np.load(D / "ablation" / k / f"add{i:02}.npz") as b:
                        for j in range(4):
                            norm = a["scores"][list(a["keys"]).index(f"soft/{j}/random"), 1]
                            groups = {"nominal": norm[:79]}
                            tests = {"nominal": norm[79:159]}
                            for tag in ["alt", "repeat"] if k in ("A200", "B200") else ["alt"]:
                                w = b[f"{tag}_soft_{j*48}_random"][1]
                                assert np.allclose(w[:79], norm[:79]) and np.allclose(
                                    w[159:], norm[159:]
                                )
                                tests[tag] = w[79:159]
                                groups[tag] = f[f"cal_{tag}_{j}"]
                            for group, u in tests.items():
                                x = np.r_[u, norm[159:]]
                                p = np.stack(
                                    [
                                        (1 + (v[:, None] >= x[None, :]).sum(0)) / 80
                                        for v in groups.values()
                                    ]
                                )
                                for mode, sel in [
                                    ("nominal", p[0]),
                                    ("guard", p.max(0)),
                                    ("matched", p[list(groups).index(group)]),
                                ]:
                                    if mode == "guard":
                                        assert np.array_equal(
                                            sel <= 0.05,
                                            x > max(np.sort(v)[-4] for v in groups.values()),
                                        )
                                    rates.append(
                                        [
                                            k,
                                            i,
                                            j,
                                            group,
                                            mode,
                                            np.mean(sel[:80] <= 0.05),
                                            np.mean(sel[80:] <= 0.05),
                                        ]
                                    )
    a = pd.concat(frames, ignore_index=True)
    assert len(a) == 41280
    a.to_csv(E / "robust.csv", index=False)
    u = pd.DataFrame(rates, columns="record owner slot group method fpr tpr".split())
    u.to_csv(E / "guard.csv", index=False)
    print("verified", len(a), "rows")
    print(u.groupby(["group", "method"])[["fpr", "tpr"]].mean().round(5))
    rec = (
        a.groupby(["record", "owner", "condition", "design", "detector"])
        .agg(
            weakest=("auc", "min"),
            auc=("auc", "mean"),
            tpr=("tpr", "mean"),
            fpr=("fpr", "mean"),
            fixed_fp=("fixed_fp", "mean"),
            fixed_tp=("fixed_tp", "mean"),
            delta=("delta", "min"),
        )
        .reset_index()
    )
    rec.to_csv(E / "robust_replicates.csv", index=False)
    print(
        rec[(rec.design == "soft") | (rec.detector == "ratio")]
        .groupby(["condition", "detector"])[
            ["weakest", "auc", "tpr", "fpr", "fixed_fp", "fixed_tp"]
        ]
        .mean()
        .round(5)
        .to_string()
    )
    print(
        rec.pivot_table(index=["condition", "detector"], columns="design", values="weakest")
        .round(4)
        .tail(12)
    )


def chart():
    out = E / "figures"
    out.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(E / "replicates.csv")
    p = p[(p.method == "ratio") & (p.condition.isin(["random", "weak"]))]
    z = p.pivot(index=["condition", "record", "owner"], columns="design", values="weakest")
    dif = z.sub(z.allsoft, axis=0).groupby(level=[0, 1]).mean()
    dif.to_csv(out / "gain.csv")
    g = pd.read_csv(E / "gains.csv")
    g[["record", "owner", "allsoft", "base", "tap", "raw"]].to_csv(
        out / "deltas.csv", index=False
    )
    a = pd.read_csv(E / "all.csv")
    a[(a.design == "soft") & a.condition.str.startswith("snr")].to_csv(
        out / "snr.csv", index=False
    )
    counts = {}
    pixels = []
    hist = []
    for name in names:
        for i in range(20):
            with np.load(D / "primary" / name / f"trial{i:02}.npz") as b:
                keys = list(b["keys"])
                for d in ["allsoft", "tap", "soft", "raw"]:
                    h = b[d + "_history"][:, 0]
                    hist.append(
                        [name, i, d, *list((np.maximum.accumulate(h) - h[0]) * 10 / np.log(10))]
                    )
                for j in range(4):
                    for c in ("random", "weak"):
                        sc = b["scores"][keys.index(f"soft/{j}/{c}")]
                        n = 1 + (sc[:, None, :79] >= sc[:, 79:, None]).sum(-1)
                        for k, alg in enumerate(b["algs"]):
                            fp = np.bincount(n[k, :80], minlength=81).cumsum()
                            tp = np.bincount(n[k, 80:], minlength=81).cumsum()
                            tag = c, str(alg)
                            counts[tag] = counts.get(tag, 0) + np.array([fp, tp])
                        if c != "random":
                            continue
                        q = b["soft_Z"]
                        H = b["H"][:, 79:]

                        def mat(y):
                            return np.lib.stride_tricks.sliding_window_view(y, 5)[
                                j * 48 : j * 48 + 48, ::-1
                            ]

                        Y = mat(q[:, 0]) @ H
                        B = mat(q[:, 1:].mean(1))
                        d = 10 * np.log10(
                            (abs(Y - B @ np.linalg.lstsq(B, Y, rcond=None)[0]) ** 2).sum(0)
                            / (abs(Y) ** 2).sum(0)
                        )
                        pixels.extend(
                            zip(
                                [name] * 80,
                                [i] * 80,
                                [j] * 80,
                                d,
                                b["snr"][79:],
                                (n[1, 80:] <= 4).astype(int),
                                (n[1, :80] <= 4).astype(int),
                            )
                        )
    roc = []
    for (c, m), v in counts.items():
        assert np.array_equal(v[:, -1], [38400, 38400])
        roc.extend(zip([c] * 81, [m] * 81, range(81), *(v / 38400)))
    tab = pd.DataFrame(roc, columns="condition method rank fpr tpr".split())
    tab.to_csv(out / "roc.csv", index=False)
    for t in tab[tab["rank"] == 4].itertuples():
        row = a[
            (a.design == "soft") & (a.method == t.method) & (a.condition == t.condition)
        ].iloc[0]
        np.testing.assert_allclose([t.tpr, t.fpr], [row.tpr, row.fpr])
    pop = pd.DataFrame(pixels, columns="record owner slot db snr hit false".split())
    print("visibility", pop.db.quantile([0, 0.005, 0.05, 0.5, 0.95, 0.995, 1]))
    pop.to_csv(out / "trials.csv", index=False)
    hist = pd.DataFrame(hist, columns=["record", "owner", "design", *range(41)])
    hist.to_csv(out / "history.csv", index=False)
    print("median objective gain", hist.groupby("design")[[1, 5, 10, 20, 40]].median())
    print("design gain by record", dif.round(4).to_string())
    print("wins", g[["base", "allsoft", "tap", "raw"]].gt(0).sum())
    print(
        "ROC",
        tab[(tab["rank"].isin([1, 4, 8, 16])) & (tab.condition == "random")]
        .pivot(index="rank", columns="method", values="tpr")
        .round(3)
        .to_string(),
    )


def moments():
    x = pd.read_csv(E / "figures/trials.csv")
    names = ["D200", "D160", "A200", "B200", "FD10", "FD20"]
    data = pd.concat([pd.read_csv(E / (k + "_valid.csv")) for k in names])
    key = ["record", "owner", "slot"]
    a = data[(data.design == "soft") & (data.method == "ratio") & (data.condition == "random")]
    g = pd.read_csv(E / "geometry.csv")
    g = g[g.design == "soft"].copy()
    g["ss"] = g[["l1", "l2", "l3", "l4", "l5"]].sum(axis=1)
    v = x.merge(a[key + ["cutoff", "tpr"]], on=key, validate="m:1").merge(
        g[key + ["ss", "delta"]], on=key, validate="m:1"
    )
    assert len(v) == 38400 and np.allclose(
        v.groupby(key).hit.mean(), v.groupby(key).tpr.first()
    )
    N, L = 48, 5
    rho = np.exp(v.cutoff)
    energy = 10 ** (v.db / 10)
    scale = 10 ** (-v.snr / 10) / N
    assert (energy >= v.delta - 1.0e-12).all()
    v["mean"] = energy + scale * (N - L) * (1 - rho)
    v["var"] = 2 * scale * energy + scale**2 * ((N - L) * (1 - rho) ** 2 + 2 * rho * v.ss)
    v["z"] = v["mean"] / np.sqrt(v["var"])
    v["pos"] = v["z"] > 0
    v["lower"] = v.z.clip(lower=0) ** 2 / (1 + v.z**2)
    v["upper"] = 1 - v.z.clip(upper=0) ** 2 / (1 + v.z**2)
    assert np.isfinite(v.z).all()
    # Verify trace identities by explicit projector products on saved matrices.
    runs = d
    err = 0.0
    with threadpool_limits(1):
        for k in names:
            with np.load(runs / k / "trial00.npz") as t:
                Z = t["soft_Z"]
                h = t["H"][:, 79:]
                for j in range(4):

                    def mat(y):
                        return np.lib.stride_tricks.sliding_window_view(y, 5)[
                            j * 48 : j * 48 + 48, ::-1
                        ]

                    O = mat(Z[:, 0])
                    B = mat(Z[:, 1:].mean(1))
                    sub = v[(v.record == k) & (v.owner == 0) & (v.slot == j)]
                    A = (
                        np.eye(N)
                        - B @ np.linalg.pinv(B)
                        - np.exp(sub.cutoff.values[0]) * (np.eye(N) - O @ np.linalg.pinv(O))
                    )
                    S = O @ h
                    S /= np.sqrt((abs(S) ** 2).sum(0))
                    w = A @ S
                    p = 10.0 ** (-sub.snr.values / 10) / N
                    m = (S.conj() * w).sum(0).real + p * np.trace(A).real
                    z = 2 * p * (abs(w) ** 2).sum(0) + p * p * np.trace(A @ A).real
                    err = max(err, np.max(abs(m - sub["mean"])), np.max(abs(z - sub["var"])))
        assert err < 1.0e-10
    print("direct trace absolute error", err)
    print(v.groupby("record")[["lower", "hit", "upper", "pos"]].mean().loc[names].to_string())
    print(v[["lower", "hit", "upper", "pos"]].mean())
    print(v.groupby("pos").hit.agg(["count", "sum", "mean"]))
    print(
        v.groupby(pd.cut(v.z, [-np.inf, -1, 0, 1, 2, np.inf]))[["hit", "false"]].agg(
            ["count", "sum", "mean"]
        )
    )
    print("positive cutoff", sum(a.cutoff > 0), "minmax", a.cutoff.min(), a.cutoff.max())
    v.to_csv(E / "moments.csv", index=False)


def rank_variation():
    y = pd.read_csv(E / "figures/trials.csv")
    a = y.groupby(["record", "owner", "slot"])["false"]
    assert a.size().eq(80).all()
    v = a.sum()
    print("n, total, zeros, >=8", len(v), v.sum(), sum(v == 0), sum(v >= 8))
    print("quantiles", beta.ppf([0.025, 0.975], 4, 76))
    p = betabinom.sf(7, 80, 4, 76)
    print("upper tail", p, "zero", betabinom.pmf(0, 80, 4, 76))
    assert (
        abs(p - sum(comb(3 + k, 3) * comb(155 - k, 75) for k in range(8, 81)) / comb(159, 79))
        < 1.0e-11
    )
    v.to_csv(E / "slot_counts.csv")


def analyze(complete=True):
    """Rebuild all statistics, or only those requiring the primary scores."""
    selftest()
    E.mkdir(parents=True, exist_ok=True)
    for name in names:
        verify(name)
    bootstrap(report())
    chart()
    radii.run()
    moments()
    rank_variation()
    if complete:
        verify_ablation()
        verify_receiver()
