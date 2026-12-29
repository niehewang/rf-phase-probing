"""Threshold-aware decision radii for ordinary-channel residual ratios."""

import csv
from collections import defaultdict
from hashlib import sha256
from math import asin, atan2, exp, isclose, log10, sin, sqrt
from statistics import correlation, fmean, median

from datasets import ROOT

E = ROOT / "results"
RECORDS = ("D200", "D160", "A200", "B200", "FD10", "FD20")
DESIGNS = {
    "base": "Seed",
    "alltap": "Global-1",
    "allsoft": "Global",
    "raw": "Raw",
    "tap": "Local-1",
    "soft": "Local",
}
SLOTS = range(4)
T = 80


def count(x):
    y = T * float(x)
    assert 0 <= y <= T and abs(round(y) - y) < 1e-10
    return round(y)


def measures(row):
    eta, d = float(row["cutoff"]), float(row["delta"])
    assert 0 < d <= 1
    rho = exp(eta / 2)
    s, c = sqrt(d), sqrt(1 - d)
    denom = sqrt(1 + rho * rho + 2 * rho * c)
    u, v = s / denom, rho * s / denom
    # Independent angular construction and the main formula must agree.
    b_u = atan2(s, rho + c)
    b_v = atan2(s, 1 / rho + c)
    assert isclose(b_u + b_v, asin(s), rel_tol=5e-14)
    assert isclose(u, sin(b_u), rel_tol=5e-14)
    assert isclose(v, sin(b_v), rel_tol=5e-14)
    return dict(
        cutoff=eta, rho=rho, delta=d, u=u, v=v, hits=count(row["tpr"]), fp=count(row["fpr"])
    )


def load():
    groups = defaultdict(dict)
    for record in RECORDS:
        path = E / (record + "_valid.csv")
        print(path.name, sha256(path.read_bytes()).hexdigest())
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if (row["condition"], row["method"]) != ("random", "ratio"):
                    continue
                assert row["record"] == record
                key = (record, int(row["owner"]), row["design"])
                slot = int(row["slot"])
                assert slot in SLOTS and slot not in groups[key]
                groups[key][slot] = measures(row)
    assert set(groups) == {(r, i, m) for r in RECORDS for i in range(20) for m in DESIGNS}
    assert all(set(g) == set(SLOTS) for g in groups.values())
    return groups


def reduce(groups):
    # u and v denote R_U/r and R_V/r. Find each minimum separately.
    rows = {}
    for key, slots in groups.items():
        r, i, m = key
        out = dict(record=r, owner=i, design=m, label=DESIGNS[m])
        for name in ("u", "v", "delta"):
            j = min(SLOTS, key=lambda j: slots[j][name])
            out[name + "_min"], out[name + "_argmin"] = slots[j][name], j
        out["tpr"] = sum(s["hits"] for s in slots.values()) / (4 * T)
        out["fpr"] = sum(s["fp"] for s in slots.values()) / (4 * T)
        out["tpr_min"] = min(s["hits"] for s in slots.values()) / T
        out["fpr_max"] = max(s["fp"] for s in slots.values()) / T
        out["tpr_at_u_min"] = slots[out["u_argmin"]]["hits"] / T
        out["fpr_at_v_min"] = slots[out["v_argmin"]]["fp"] / T
        rows[key] = out
    for (r, i, m), out in rows.items():
        local = rows[r, i, "soft"]
        for name, scale in (("u", 20), ("v", 20), ("delta", 10)):
            out["local_over_" + name + "_db"] = scale * log10(
                local[name + "_min"] / out[name + "_min"]
            )
        for k in ("tpr", "fpr", "tpr_min", "fpr_max"):
            # Count differences before division keep ties exact for rank statistics.
            tot = 4 * T if k in ("tpr", "fpr") else T
            out["local_minus_" + k + "_pp"] = (
                100 * (round(local[k] * tot) - round(out[k] * tot)) / tot
            )
        for j in SLOTS:
            for k, x in groups[r, i, m][j].items():
                out[f"slot{j}_{k}"] = x
    return [rows[r, i, m] for r in RECORDS for i in range(20) for m in DESIGNS]


def ranks(x):
    ids = sorted(range(len(x)), key=x.__getitem__)
    y = [None] * len(x)
    i = 0
    while i < len(x):
        j = i + 1
        while j < len(x) and x[ids[i]] == x[ids[j]]:
            j += 1
        for k in ids[i:j]:
            y[k] = (i + 1 + j) / 2
        i = j
    return y


def rs(a, b):
    return correlation(ranks(a), ranks(b))


def gamma48(x):
    # Lower regularized Gamma(48,x) via the Poisson upper tail.
    term = exp(-x)
    for k in range(1, 49):
        term *= x / k
    total = term
    k = 48
    while term > 1e-17 * total:
        k += 1
        term *= x / k
        total += term
    return total


def summary(rows):
    col = lambda a, k: [r[k] for r in a]
    med = lambda a, k: median(col(a, k))
    sub = lambda r, m: [
        x for x in rows if x["design"] == m and (x["record"] == r or r == "ALL")
    ]

    def emit(*args):
        print("|" + "|".join(map(str, args)) + "|")

    # Tables use normalized radii multiplied by 1000 and rates in percent.
    print("By design")
    for m, label in DESIGNS.items():
        a = sub("ALL", m)
        assert len(a) == 120
        emit(
            label,
            *(f"{1000*med(a,k+'_min'):.6f}" for k in ("u", "v")),
            *(f"{100*fmean(col(a,k)):.5f}" for k in ("tpr", "fpr", "tpr_min")),
        )
    print("By capture")
    for name in (*RECORDS, "ALL"):
        a = sub(name, "soft")
        emit(
            name,
            *(f"{1000*med(a,k+'_min'):.6f}" for k in ("u", "v")),
            *(f"{100*fmean(col(a,k)):.5f}" for k in ("tpr", "fpr", "tpr_min")),
            *(
                f"{rs(col(a,k),col(a,t)):.5f}"
                for k, t in (("u_min", "tpr"), ("u_min", "tpr_min"), ("v_min", "fpr"))
            ),
        )
    print("Paired comparisons")
    for name in (*RECORDS, "ALL"):
        for m, label in DESIGNS.items():
            if m == "soft":
                continue
            a = sub(name, m)
            emit(
                name,
                label,
                *(f"{1000*med(a,k+'_min'):.6f}" for k in ("u", "v")),
                *(f"{med(a,'local_over_'+k+'_db'):.5f}" for k in ("u", "v", "delta")),
                *(sum(x > 0 for x in col(a, "local_over_" + k + "_db")) for k in ("u", "v")),
                *(f"{med(a,'local_minus_'+k+'_pp'):.5f}" for k in ("tpr", "tpr_min")),
            )
    print("Rank correlations")
    for m, label in DESIGNS.items():
        if m == "soft":
            continue
        a = sub("ALL", m)
        u = col(a, "local_over_u_db")
        v = col(a, "local_over_v_db")
        dt = col(a, "local_minus_tpr_pp")
        dm = col(a, "local_minus_tpr_min_pp")
        df = col(a, "local_minus_fpr_pp")
        emit(
            label,
            *(f"{rs(x,y):.5f}" for x, y in ((u, dt), (u, dm), (v, df))),
            *(sum(x > 0 and y < 0 for x, y in zip(u, z)) for z in (dt, dm)),
        )
    print("DETAIL")
    a = sub("ALL", "soft")
    for k in ("cutoff", "rho", "u", "v"):
        v = [r[f"slot{j}_{k}"] for r in a for j in SLOTS]
        print(k, "min,median,max", min(v), median(v), max(v))
        if k == "u":
            x = 48 * 1e4 * max(v) ** 2
            print("largest x and conditional Gaussian norm coverage at 40 dB", x, gamma48(x))
            print("maximum of per-reference minima", max(col(a, "u_min")))
    for k in ("u", "v"):
        print(
            k,
            "minimum slot differs from minimum delta",
            sum(r[k + "_argmin"] != r["delta_argmin"] for r in a),
        )
    print(
        "u minimizer also attains minimum TPR",
        sum(r["tpr_at_u_min"] == r["tpr_min"] for r in a),
    )
    print(
        "pooled counts",
        sum(round(4 * T * r["tpr"]) for r in a),
        sum(round(4 * T * r["fpr"]) for r in a),
    )


def run():
    rows = reduce(load())
    dst = E / "radii.csv"
    with dst.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(dst.name, sha256(dst.read_bytes()).hexdigest())
    summary(rows)
