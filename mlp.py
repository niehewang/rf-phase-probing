"""Time-delay residual networks with trainable skip, two tanh layers and complex output.

Only the first two elements returned by rf.prep enter fitting. Each model
has independent weights and a deterministic shuffle stream.
"""

import numpy as np

from rf import design, taps

TAPS = 13
DIM = 1 + 5 * TAPS
RIDGE = 1.0e-5
FIELDS = ("skip", "w1", "w2", "b2", "out")


def _training(prep):
    a, y = prep[:2]
    a = np.ascontiguousarray(a, dtype=np.float64)
    y = np.asarray(y)
    if a.shape != (len(y), DIM) or y.ndim != 1 or not len(y):
        raise ValueError("expected N by 66 design and N scalar targets")
    if not (np.isfinite(a).all() and np.isfinite(y).all() and (a[:, 0] == 1).all()):
        raise ValueError("nonfinite data or missing intercept")
    return a, np.column_stack((y.real, y.imag)).astype(np.float64, copy=False)


def _objective(a, target, weights, gradient=True):
    """Mean squared complex residual in scaled coordinates and all derivatives."""
    delta, w1, w2, b2, out = weights
    h1 = np.tanh(a @ w1)
    h2 = np.tanh(h1 @ w2 + b2)
    error = a @ delta + h2 @ out - target
    loss = np.sum(error * error) / len(a)
    if not gradient:
        return loss
    dout = (2.0 / len(a)) * error
    d2 = (dout @ out.T) * (1.0 - h2 * h2)
    d1 = (d2 @ w2.T) * (1.0 - h1 * h1)
    return loss, (a.T @ dout, a.T @ d1, h1.T @ d2, d2.sum(0), h2.T @ dout)


def _fit(a, y, gen, params, scale, epochs, batch, lr):
    # The skip is parameterized as base + scale * delta. All its entries
    # receive Adam updates. The network output is not a frozen ridge fit.
    if epochs < 1 or batch < 1 or not (0 < lr < 1):
        raise ValueError("invalid epochs, batch or learning rate")
    base, *hidden = params
    target = (y - a @ base) / scale
    weights = [np.zeros_like(base), *hidden]
    first = [np.zeros_like(w) for w in weights]
    second = [np.zeros_like(w) for w in weights]
    losses = [_objective(a, target, weights, False) * scale**2]
    step = 0
    for _ in range(epochs):
        order = gen.permutation(len(a))
        for lo in range(0, len(a), batch):
            rows = order[lo : lo + batch]
            _, grads = _objective(a[rows], target[rows], weights)
            step += 1
            correction = (1.0 - 0.999**step) ** 0.5
            alpha = lr * correction / (1.0 - 0.9**step)
            for j, (w, m, v, g) in enumerate(zip(weights, first, second, grads)):
                m *= 0.9
                m += 0.1 * g
                v *= 0.999
                v += 0.001 * g * g
                rate = alpha * (0.25 if j == 0 else 1.0)
                w -= rate * m / (np.sqrt(v) + 1e-8 * correction)
        losses.append(_objective(a, target, weights, False) * scale**2)
    if not np.isfinite(losses).all():
        raise FloatingPointError("invalid training loss")
    base += scale * weights[0]
    return losses


class Net:
    """A bank of independently fitted models, one output column per seed."""

    def __init__(self, prep, seeds, width=24, epochs=10, batch=256, lr=0.003):
        a, y = _training(prep)
        self.seeds = np.asarray(list(seeds), dtype=np.int64)
        if self.seeds.ndim != 1 or not len(self.seeds) or width < 2:
            raise ValueError("need seeds and a positive pair of hidden widths")
        self.std = None
        width2 = max(2, (2 * width) // 3)
        base = np.linalg.solve(a.T @ a + len(a) * RIDGE * np.eye(DIM), a.T @ y)
        self.scale = max(float(np.sqrt(np.sum((y - a @ base) ** 2) / len(a))), 1e-8)
        n = len(self.seeds)
        self.skip = np.repeat(base[None, :, :], n, axis=0)
        self.w1 = np.empty((n, DIM, width))
        self.w2 = np.empty((n, width, width2))
        self.b2 = np.zeros((n, width2))
        self.out = np.empty((n, width2, 2))
        self.history = np.empty((n, epochs + 1))
        for k, seed in enumerate(self.seeds):
            g = np.random.default_rng(seed)
            self.w1[k] = g.normal(size=self.w1[k].shape) / np.sqrt(DIM)
            self.w2[k] = g.normal(size=self.w2[k].shape) / np.sqrt(width)
            self.out[k] = g.normal(size=self.out[k].shape) * (0.2 / np.sqrt(width2))
            self.history[k] = _fit(a, y, g, self._params(k), self.scale, epochs, batch, lr)

    @property
    def width(self):
        return self.w1.shape[2]

    def _params(self, k):
        return [getattr(self, name)[k] for name in FIELDS]

    def freeze(self, signals):
        std = design(signals[0], TAPS).std(axis=0)
        std[0] = 1
        if not (np.isfinite(std).all() and (std > 0).all()):
            raise ValueError("invalid training standard deviations")
        self.std = std
        return self

    def forward(self, x, cache=False):
        if self.std is None:
            raise ValueError("call freeze with training signals first")
        a = np.ascontiguousarray(design(x, TAPS) / self.std)
        y = np.empty((len(a), len(self.seeds)), dtype=np.complex128)
        states = []
        for k in range(len(self.seeds)):
            skip, w1, w2, b2, out = self._params(k)
            h1 = np.tanh(a @ w1)
            h2 = np.tanh(h1 @ w2 + b2)
            z = a @ skip + self.scale * (h2 @ out)
            y.real[:, k], y.imag[:, k] = z.T
            if cache:
                states.append((h1, h2))
        return (y, states) if cache else y

    def pull(self, x, r, g):
        """Complex adjoint under df = 2 Re sum(conj(g) * dy)."""
        n = len(x) - TAPS + 1
        if g.shape != (n, len(self.seeds)) or len(r) != len(self.seeds):
            raise ValueError("gradient or cache shape mismatch")
        da = np.zeros((n, DIM))
        for k, (h1, h2) in enumerate(r):
            skip, w1, w2, _, out = self._params(k)
            dy = np.column_stack((g[:, k].real, g[:, k].imag))
            d2 = (dy @ out.T) * (1 - h2**2)
            d1 = (d2 @ w2.T) * (1 - h1**2)
            da += dy @ skip.T + self.scale * (d1 @ w1.T)
        i, q, m, ci, cq = np.split((da / self.std)[:, 1:], 5, axis=1)
        z = taps(x, TAPS)
        amp = np.abs(z)
        c = ci + 1j * cq
        direction = np.divide(z, amp, out=np.zeros_like(z), where=amp > 0)
        dz = i + 1j * q + m * direction + c * amp**2 + 2 * z * (c.conj() * z).real
        dx = np.zeros(len(x), dtype=np.complex128)
        for lag in range(TAPS):
            start = TAPS - 1 - lag
            dx[start : start + n] += dz[:, lag]
        return dx

    def select(self, indices):
        """Independent copy of the requested columns, in the given order."""
        ix = np.arange(len(self.seeds))[indices]
        ix = np.atleast_1d(ix)
        if ix.ndim != 1 or not len(ix):
            raise ValueError("empty or nested column selection")
        other = type(self).__new__(type(self))
        other.scale = self.scale
        other.std = None if self.std is None else self.std.copy()
        for field in (*FIELDS, "seeds", "history"):
            setattr(other, field, getattr(self, field)[ix].copy())
        return other

    def quantize(self, bits=8):
        """Symmetric per-model, per-tensor nearest rounding, then dequantize."""
        if not isinstance(bits, (int, np.integer)) or not 2 <= bits <= 24:
            raise ValueError("bits must be an integer from 2 to 24")
        other = self.select(slice(None))
        levels = 2 ** (int(bits) - 1) - 1
        for k in range(len(other.seeds)):
            for w in other._params(k):
                step = np.max(np.abs(w)) / levels
                if step > 0:
                    w[:] = np.clip(np.rint(w / step), -levels, levels) * step
        return other

    def finetune(self, prep, epochs=2, lr=0.001, batch=256, seed=90210):
        """Continue all weights from this bank with reset Adam state.

        prep[0] must use the original training standard deviations.
        Each returned history starts at the loss on the supplied training set.
        """
        a, y = _training(prep)
        other = self.select(slice(None))
        other.history = np.empty((len(other.seeds), epochs + 1))
        for k, model_seed in enumerate(other.seeds):
            gen = np.random.default_rng([int(model_seed), int(seed)])
            other.history[k] = _fit(a, y, gen, other._params(k), self.scale, epochs, batch, lr)
        return other

    def save(self, path):
        if self.std is None:
            raise ValueError("freeze before saving")
        arrays = {s: getattr(self, s) for s in (*FIELDS, "seeds", "history", "std", "scale")}
        np.savez(path, version=np.array(1), **arrays)

    @classmethod
    def load(cls, path):
        obj = cls.__new__(cls)
        with np.load(path, allow_pickle=False) as archive:
            if archive["version"].item() != 1:
                raise ValueError("unknown model format")
            obj.scale = float(archive["scale"].item())
            for name in (*FIELDS, "seeds", "history", "std"):
                arr = archive[name]
                if not np.isfinite(arr).all():
                    raise ValueError("nonfinite model entry")
                setattr(obj, name, arr)
        n, d, w = obj.w1.shape
        w2 = obj.w2.shape[-1]
        if not (
            n > 0
            and d == DIM
            and obj.std.shape == (DIM,)
            and (obj.std > 0).all()
            and obj.std[0] == 1
            and obj.seeds.shape == (n,)
            and obj.history.ndim == 2
            and obj.history.shape[0] == n
            and obj.skip.shape == (n, DIM, 2)
            and obj.w2.shape == (n, w, w2)
            and obj.b2.shape == (n, w2)
            and obj.out.shape == (n, w2, 2)
            and np.isfinite(obj.scale)
            and obj.scale > 0
        ):
            raise ValueError("inconsistent model dimensions or scale")
        return obj
