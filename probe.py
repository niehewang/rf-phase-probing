"""Phase-only design with complex derivatives df = 2 Re <g, dx>."""

import numpy as np
import scipy.linalg as la

from rf import design, energy, model, prep, rng, taps


class Net:
    """Random-feature alternative used in the architecture-shift controls."""

    def __init__(self, prep, seeds, adapt="rvfl", width=48):
        a, y, b, v = prep
        self.std = None
        self.W = []
        self.beta = []
        self.kind = adapt
        self.width = width
        for seed in seeds:
            _, (w, beta) = model(prep, seed, width, adapt, True)
            self.W.append(w)
            self.beta.append(beta[:, 0] + 1j * beta[:, 1])
        self.W = np.stack(self.W)
        self.beta = np.column_stack(self.beta)

    def freeze(self, signals):
        self.std = design(signals[0]).std(axis=0)
        self.std[0] = 1
        return self

    def forward(self, x, cache=False):
        a = design(x) / self.std
        n = a.shape[1]
        z = (a @ self.W.transpose(1, 0, 2).reshape(n, -1)).reshape(
            len(a), len(self.W), self.width
        )
        r = np.tanh(z) if self.kind == "rvfl" else z.clip(min=0)
        y = a @ self.beta[:n] + np.einsum("tmw,wm->tm", r, self.beta[n:])
        return (y, r) if cache else y

    def pull(self, x, r, g):
        n = len(self.std)
        gm = (g @ self.beta[:n].conj().T).real
        dh = (g[:, :, None] * self.beta[n:].T.conj()[None, :, :]).real
        dh *= 1 - r * r if self.kind == "rvfl" else (r > 0)
        gm += dh.reshape(len(r), -1) @ self.W.transpose(0, 2, 1).reshape(-1, n)
        z = taps(x, 13)
        t = abs(z)
        p, q, u, v, w = np.split((gm / self.std)[:, 1:], 5, axis=1)
        k = v + 1j * w
        dz = p + 1j * q + u * z / t.clip(1e-12) + t * t * k + 2 * z * (k.conj() * z).real
        return undo(dz)


def undo(M):
    N, L = M.shape
    y = np.zeros(N + L - 1, complex)
    for k in range(L):
        y[L - 1 - k : L - 1 - k + N] += M[:, k]
    return y


def parent_criterion(O, B, mode):
    if mode == "raw":
        v = O[:, 0] - B[:, 0]
        a = energy(O[:, 0])
        b = energy(v)
        X = np.zeros_like(O)
        Y = X.copy()
        X[:, 0] = v / b - O[:, 0] / a
        Y[:, 0] = -v / b
        return np.log(b / a), X, Y
    p = np.linalg.pinv(B)
    L = O.shape[1]
    if mode == "tap":
        H = np.eye(L, 1) / np.linalg.norm(O[:, 0])
    else:
        Q, R = np.linalg.qr(O)
        U = Q - B @ (p @ Q)
        lam, V = np.linalg.eigh(U.conj().T @ U)
        H = la.solve_triangular(R, V)
    Z = O @ H
    G = p @ Z
    E = Z - B @ G
    val = energy(E).clip(1e-18)
    a = {"soft": 1.0, "hard": 4.0, "tap": 1.0, "mean": -1.0}[mode]
    weight = val ** (-a)
    obj = -np.log(weight.mean()) / a
    df = weight / weight.sum() / val
    return obj, ((E - Z * val) * df) @ H.conj().T, -(E * df) @ G.conj().T


def criterion(O, B, mode):
    if mode != "product":
        return parent_criterion(O, B, mode)
    p = np.linalg.pinv(B)
    Q, R = np.linalg.qr(O)
    U = Q - B @ (p @ Q)
    _, V = np.linalg.eigh(U.conj().T @ U)
    H = la.solve_triangular(R, V)
    Z = O @ H
    G = p @ Z
    E = Z - B @ G
    val = energy(E).clip(1e-18)
    df = 1 / (len(val) * val)
    return np.log(val).mean(), ((E - Z * val) * df) @ H.conj().T, -(E * df) @ G.conj().T


def objective(net, x, N, L, mode, offsets=None, tau=3.0):
    """Evaluate the soft minimum over local windows or the full burst."""
    Y, r = net.forward(x, True)
    K = Y.shape[1] - 1
    O = taps(Y[:, 0], L)
    B = taps(Y[:, 1:].mean(1), L)
    if offsets is None:
        offsets = list(range(0, len(O) - N + 1, N))
    if mode.startswith("all"):
        mode = mode[3:]
        offsets = [0]
        N = len(O)
    v = []
    for off in offsets:
        a = O[off : off + N]
        b = B[off : off + N]
        if mode == "balance":
            v.append(
                tuple(
                    0.5 * (m + n)
                    for m, n in zip(criterion(a, b, "tap"), criterion(a, b, "soft"))
                )
            )
        else:
            v.append(criterion(a, b, mode))
    f = np.array([z[0] for z in v])
    w = np.exp(-tau * (f - f.min()))
    obj = f.min() - np.log(w.mean()) / tau
    A = np.zeros_like(O)
    C = np.zeros_like(B)
    for off, alpha, (_, u, vv) in zip(offsets, w / w.sum(), v):
        A[off : off + N] += alpha * u
        C[off : off + N] += alpha * vv
    G = np.column_stack((undo(A), np.tile((undo(C) / K)[:, None], (1, K))))
    dx = net.pull(x, r, G)
    q = np.fft.fft(x, norm="ortho")
    grad = 2 * (q.conj() * np.fft.fft(dx, norm="ortho")).imag
    return obj, grad


def peakgrad(q, theta, indices):
    z = np.fft.ifft(q * np.exp(1j * theta), norm="ortho")
    return -(
        np.exp(2j * np.pi * np.outer(indices, np.arange(len(z))) / len(z))
        * (q * np.exp(1j * theta))
        * (z[indices].conj() / abs(z[indices]))[:, None]
    ).imag / np.sqrt(len(z))


def optimize(net, x, N, L, mode, peak, steps=40, rad=0.85, offsets=None):
    """Return the best feasible waveform and [objective, peak] over all iterates."""
    q = np.fft.fft(x, norm="ortho")

    def trial(t):
        return np.fft.ifft(q * np.exp(1j * t), norm="ortho")

    theta = np.zeros(len(x))
    m = 0
    v = 0
    best = -np.inf
    chosen = None
    history = []
    for i in range(steps + 1):
        z = trial(theta)
        obj, g = objective(net, z, N, L, mode, offsets)
        history.append([obj, abs(z).max()])
        if obj > best:
            best = obj
            chosen = z.copy()
        m = 0.8 * m + 0.2 * g
        v = 0.97 * v + 0.03 * g * g
        direction = m / (1 - 0.8 ** (i + 1)) / np.sqrt(v / (1 - 0.97 ** (i + 1)) + 1e-18)
        step = (0.13 / (1 + 2 * i / steps)) * direction
        # project an outward step off the first-order peak constraints
        indices = np.flatnonzero(abs(z) > 0.93 * peak)
        if len(indices):
            H = peakgrad(q, theta, indices)
            for it in range(3):
                step = (theta + step).clip(-rad, rad) - theta
                for j, h in zip(indices, H):
                    b = 0.99 * peak - abs(z[j])
                    step -= max(0.0, h @ step - b) * h / np.maximum(h @ h, 1.0e-15)
        goal = (theta + step).clip(-rad, rad)
        for sc in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125, 0.00390625):
            cand = theta + sc * (goal - theta)
            if abs(trial(cand)).max() <= peak + 1.0e-11:
                theta = cand
                break
    assert abs(chosen).max() <= peak + 1e-8 and np.allclose(
        abs(np.fft.fft(chosen)), abs(np.fft.fft(x))
    )
    return chosen, np.array(history)


def controls():
    g = rng(123)
    x = g.normal(size=160) + 1j * g.normal(size=160)
    s = (x, x**2, x, x**2)
    net = Net(prep(s), [100, 101, 102, 103]).freeze(s)
    for k in ("alltap", "balance", "soft", "raw", "tap", "hard", "mean", "product"):
        f, a = objective(net, x, 48, 5, k)
        h = g.normal(size=len(x))
        eps = 1e-6

        def diff(e):
            return objective(net, np.fft.ifft(np.fft.fft(x) * np.exp(1j * h * e)), 48, 5, k)[0]

        assert np.isclose(
            (diff(eps) - diff(-eps)) / (2 * eps), h @ a, atol=2.0e-7, rtol=2.0e-5
        ), k
        y, w = optimize(net, x, 48, 5, k, abs(x).max(), steps=4)
        assert abs(np.angle(np.fft.fft(y) / np.fft.fft(x))).max() < 0.850001
        assert objective(net, y, 48, 5, k)[0] >= f - 1.0e-8
    q = np.fft.fft(x, norm="ortho")
    th = g.uniform(-0.6, 0.6, len(x))
    ix = np.array([0, 3, 24, len(x) - 2])
    h = g.normal(size=len(x))

    def curve(e):
        return abs(np.fft.ifft(q * np.exp(1j * (th + e * h)), norm="ortho"))[ix]

    assert np.allclose(
        (curve(eps) - curve(-eps)) / (2 * eps), peakgrad(q, th, ix) @ h, rtol=2e-6, atol=1e-7
    )
    print("partial observation and joint gradient controls OK")
