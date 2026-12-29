"""Complex baseband features, FIR readout, least squares and principal angles."""

import numpy as np
import scipy.linalg as la
from numpy.lib.stride_tricks import sliding_window_view as windows
from scipy.stats import rankdata

from datasets import DATA

rng = np.random.default_rng


def energy(x):
    return (abs(x) ** 2).sum(axis=0)


def rms(x):
    return np.sqrt((abs(x) ** 2).mean(axis=0)).clip(1e-14)


def dot(x, y):
    return (x.conj() * y).sum(axis=0)


def db(x):
    return 10 * np.log10(np.maximum(x, 1.0e-26))


def auc(pos, neg):
    n = len(pos)
    return float((rankdata(np.r_[pos, neg])[:n].sum() - n * (n + 1) / 2) / (n * len(neg)))


def taps(x, p):
    return windows(x, p, axis=0)[..., ::-1].copy()


def signal(name, split="val", limit=12000):
    with np.load(DATA / (name + ".npz")) as d:
        x, y = d["xtrain"][:limit], d["ytrain"][:limit]
        u, v = d["x" + split], d["y" + split]
    return x / rms(x), (y - y.mean()) / rms(y), u / rms(x), (v - y.mean()) / rms(y)


def design(x, m=13):
    h = taps(x, m)
    a = np.column_stack(
        [
            np.ones(len(h)),
            h.real,
            h.imag,
            abs(h),
            (h * abs(h) ** 2).real,
            (h * abs(h) ** 2).imag,
        ]
    )
    return a


def prep(s):
    x, y, u, v = s
    a = design(x)
    b = design(u)
    std = a.std(0)
    std[0] = 1
    return a / std, y[12:], b / std, v[12:]


def reg(A, y, l2):
    return np.linalg.solve(A.T @ A + (len(A) * l2) * np.eye(A.shape[1]), A.T @ y)


def model(pre, seed, width=48, variant="rvfl", ret=False):
    a, y, b, v = pre
    g = rng(seed)
    w = g.normal(size=(a.shape[1], width)) / np.sqrt(a.shape[1])
    activation = np.tanh if variant == "rvfl" else lambda z: z.clip(min=0)
    X = np.column_stack((a, activation(a @ w)))
    T = np.column_stack((b, activation(b @ w)))
    beta = reg(X, np.column_stack((y.real, y.imag)), 1.0e-5)
    q = T @ beta
    out = q[:, 0] + 1j * q[:, 1]
    if ret:
        return out, (w, beta)
    return out


def chan(g, n, L):
    h = (g.normal(size=(L, n)) + 1j * g.normal(size=(L, n))) * np.exp(-0.6 * np.arange(L))[
        :, None
    ]
    h[0] = np.exp(2j * np.pi * g.random(n)) * np.sqrt(2.0)
    return h / np.sqrt(energy(h))


def draw(g, n, N, L):
    return chan(g, n, L), (g.normal(size=(N, n)) + 1j * g.normal(size=(N, n))) / np.sqrt(2.0)


def matrix(y, start, N, L):
    return taps(y[start : start + N + L - 1], L)


def proj(a, y):
    return a @ (np.linalg.pinv(a) @ y)


def setup(owner, shadows, start, N, L):
    """Build the reference, individual and mean background convolution matrices."""
    O = matrix(owner, start, N, L)
    J = matrix(shadows, start, N, L).transpose(0, 2, 1)
    B = J.mean(2)
    pinv = np.linalg.pinv(B)
    D = O - B @ (pinv @ O)
    U = (J - B[:, :, None]).reshape(N, -1)
    U = U - B @ (pinv @ U)
    return O, J, B, pinv, D, U


def simple(info, Y):
    O, J, B, pinv, D, U = info
    r = Y - B @ (pinv @ Y)
    o = Y - proj(O, Y)
    h = np.linalg.pinv(pinv @ O) @ (pinv @ Y)
    s = D @ h
    num = dot(s, r).real
    d = energy(s).clip(1e-22)
    q = energy(r).clip(1e-22)
    t = energy(o).clip(1e-22)
    return {
        "LS": -t / energy(Y),
        "ratio": np.log(q / t),
        "gain": (q - t) / energy(Y),
        "msd": energy(proj(D, r)) / q,
        "match": num / np.sqrt(q * d),
        "amplitude": num / d,
        "tfit": -energy(r - s) / q,
    }


def observe(x, h, w, dbv):
    if x.ndim == 2:
        z = x @ h
    else:
        z = np.einsum("ntp,pt->nt", x, h)
    return z + w * rms(z) * 10.0 ** (-dbv / 20)


def geometry(owner, background, start, N, L):
    """Find the least visible unit filter and its squared sine principal angle."""
    O = matrix(owner, start, N, L)
    B = matrix(background, start, N, L)
    Q, R = np.linalg.qr(O)
    M = Q - proj(B, Q)
    w, V = np.linalg.eigh(M.conj().T @ M)
    h = la.solve_triangular(R, V[:, 0])
    h /= np.linalg.norm(h)
    return w[0], h


def test():
    g = rng(112)
    a = np.arange(11)
    assert (matrix(a, 1, 3, 2) == [[2, 1], [3, 2], [4, 3]]).all()
    b = g.normal(size=(40, 5)) + 1j * g.normal(size=(40, 5))
    A = setup(b[:, 0], b[:, 1:], 2, 27, 4)
    o, J, c, p, d, u = A
    assert np.allclose(c.conj().T @ d, 0, atol=1e-9)
    assert np.allclose(c.conj().T @ u, 0, atol=1e-9)
    h, w = draw(g, 3, 27, 4)
    assert np.allclose(energy(h), 1)
    assert np.allclose(
        observe(o, h, w, 999),
        np.column_stack([np.convolve(b[2:, 0], f, "valid")[:27] for f in h.T]),
    )
    assert np.allclose(
        observe(matrix(b[:, :3], 2, 27, 4), h, w, 999),
        np.column_stack([np.convolve(b[2:, k], f, "valid")[:27] for k, f in enumerate(h.T)]),
    )
    assert np.max(abs(simple(A, o @ h)["LS"])) < 1e-22 and np.allclose(
        simple(A, o @ h)["match"], 1
    )
    assert auc([2, 2], [1, 0]) == 1 and auc([1], [1]) == 0.5 and auc([0], [1]) == 0
    assert np.max(abs(setup(b[:, 1], np.tile(b[:, 1:2], 3), 2, 27, 4)[4])) < 1e-12
    assert np.allclose(rms(np.array([1j, -1])), 1)


def check_geometry():
    g = rng(230)
    x = g.normal(size=100) + 1j * g.normal(size=100)
    y = g.normal(size=100) + 1j * g.normal(size=100)
    d, h = geometry(x, y, 6, 40, 5)
    O = matrix(x, 6, 40, 5)
    B = matrix(y, 6, 40, 5)
    assert np.isclose(energy(O @ h - proj(B, O @ h)) / energy(O @ h), d)
    assert np.isclose(d, np.sin(la.subspace_angles(O, B)[-1]) ** 2)
    assert abs(geometry(x, x, 6, 40, 5)[0]) < 1e-16
    H = chan(g, 256, 5)
    assert np.min(energy(O @ H - proj(B, O @ H)) / energy(O @ H)) >= d - 1e-8
    assert np.isclose(geometry(3 * x, 5j * y, 6, 40, 5)[0], d)

    print("geometry controls OK")
