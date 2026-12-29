"""Output-only adaptations for one aligned complex probe.

The caller supplies identically budgeted FIR registration. No label, additional
query, filter coefficient, fitted model, calibration cohort or history is read.
"""

import numpy as np

_LENGTHS = (32, 48, 64, 96, 128, 192, 256)
_NAMES = ("SAC", "ModelDiff", "REEF-CKA", "Zest", "DoLoS")


def _unit(a):
    """Normalize real feature rows. A row without evidence has zero cosine."""
    length = np.sqrt(np.einsum("...i,...i->...", a, a))[..., None]
    return np.divide(a, length, out=np.zeros_like(a), where=length > 0)


def _cos(a, b):
    value = np.einsum("ti,ti->t", _unit(a), _unit(b))
    return np.clip(value, -1.0, 1.0)


def _cka(a, b):
    """Linear CKA via 8-by-8 cross-covariances, without large sample Grams."""

    def squared_frobenius(x, y):
        cov = x.swapaxes(1, 2) @ y
        return np.einsum("tij,tij->t", cov, cov)

    top = squared_frobenius(a, b)
    bot = np.sqrt(squared_frobenius(a, a) * squared_frobenius(b, b))
    return np.clip(np.divide(top, bot, out=np.zeros_like(top), where=bot > 0), 0.0, 1.0)


def _slope_operator(x):
    """Map N-1 aligned output samples to 8 sets of four local ridge slopes."""
    # Only in-probe history is available. Each anchor has its own intercept.
    u = np.column_stack((x[1:].real, x[1:].imag, x[:-1].real, x[:-1].imag))
    ix = ((2 * np.arange(8) + 1) * len(u)) // 16
    delta = u[None, :, :] - u[ix, None, :]
    d2 = np.einsum("aki,aki->ak", delta, delta)
    k = len(u) // 4
    variance = np.maximum(np.partition(d2, k, axis=1)[:, k : k + 1], 1.0e-12)
    w = np.exp(-0.5 * d2 / variance)
    w /= w.sum(axis=1, keepdims=True)
    center = u[None, :, :] - (w @ u)[:, None, :]
    wt = (w[:, :, None] * center).transpose(0, 2, 1)
    normal = wt @ center + 1.0e-4 * np.eye(4)
    return np.linalg.solve(normal, wt).reshape(32, len(u))


def external(x, Y, F):
    """Return five higher-is-closer score vectors of shape (T,).

    x has shape (N,). Y (observations) and F (registered reference responses)
    have shape (N,T). Each column is scored separately, including when T=1.
    """
    x, Y, F = (np.asarray(z, dtype=np.complex128) for z in (x, Y, F))
    if x.ndim != 1 or x.size not in _LENGTHS:
        raise ValueError(f"x must have shape (N,), N in {_LENGTHS}")
    if Y.ndim != 2 or Y.shape != F.shape or Y.shape[0] != x.size or not Y.shape[1]:
        raise ValueError("Y and F must both have shape (N,T), T > 0")
    if not all(np.isfinite(z).all() for z in (x, Y, F)):
        raise ValueError("x, Y and F must be finite")

    # This column-local positive rescaling leaves all five scores unchanged.
    peak_x = max(np.abs(x.real).max(), np.abs(x.imag).max())
    if peak_x == 0:
        raise ValueError("zero-energy probe")
    x = x.real / peak_x + 1j * (x.imag / peak_x)
    x /= np.sqrt(np.mean(np.abs(x) ** 2))
    z = np.ascontiguousarray(np.concatenate((Y.T, F.T), axis=0))
    peak = np.maximum(np.abs(z.real).max(axis=1), np.abs(z.imag).max(axis=1))
    if np.any(peak == 0):
        raise ValueError("zero-energy response column")
    z.real /= peak[:, None]
    z.imag /= peak[:, None]
    t, n = Y.shape[1], x.size
    # A four-sample complex block is one eight-dimensional real feature row.
    r = z.view(np.float64).reshape(2 * t, n // 4, 8)
    unit = _unit(r)
    gram = unit @ unit.swapaxes(1, 2)
    # Adjacent block pairs supply the decision distance vector (DDV).
    ddv = 1.0 - np.clip(gram.diagonal(offset=1, axis1=1, axis2=2), -1.0, 1.0)
    ddv[ddv < 8 * np.finfo(float).eps] = 0.0
    modeldiff = _cos(ddv[:t], ddv[t:])
    gram[:t] -= gram[t:]
    np.abs(gram[:t], out=gram[:t])
    sac = 1.0 - gram[:t].mean(axis=(1, 2))

    # Output linear CKA. Center raw rows, not the SAC-normalized features.
    centered = r - r[:, :1]
    centered -= centered.mean(axis=1, keepdims=True)
    reef = _cka(centered[:t], centered[t:])

    # Zest-inspired local surrogates. Subtracting a constant before fitting
    # leaves slopes unchanged and avoids spurious evidence on constant outputs.
    slope = _slope_operator(x)
    offset = z[:, 1:] - z[:, 1:2]
    coef = np.concatenate(
        (
            np.einsum("kn,tn->tk", slope, offset.real.copy()),
            np.einsum("kn,tn->tk", slope, offset.imag.copy()),
        ),
        axis=1,
    )
    zest = _cos(coef[:t], coef[t:])

    # DoLoS feature transfer. No cyclic prefix or known Wi-Fi preamble assumed.
    mag = np.abs(np.fft.fft(z.reshape(2 * t, n // 16, 16), axis=-1))
    floor = mag.max(axis=(1, 2), keepdims=True) * 1.0e-8
    diff = np.diff(20.0 * np.log10(np.maximum(mag, floor)), axis=1)
    rms = np.sqrt(np.mean((diff[:t] - diff[t:]) ** 2, axis=(1, 2)))
    dolos = 1.0 / (1.0 + rms)
    result = dict(zip(_NAMES, (sac, modeldiff, reef, zest, dolos)))
    if not all(np.isfinite(v).all() for v in result.values()):
        raise FloatingPointError("nonfinite score")
    return result


def _scalar_reference(x, y, f):
    """Slow direct formulations for synthetic tests, independent of batch helpers."""

    def cos(a, b):
        return np.vdot(a, b).real / (np.linalg.norm(a) * np.linalg.norm(b))

    def blocks(v):
        windows = v.reshape(-1, 4)
        return np.column_stack((windows.real, windows.imag))

    a, b = blocks(y), blocks(f)
    templates = [np.array([[cos(i, j) for j in m] for i in m]) for m in (a, b)]
    sac = 1.0 - np.mean(np.abs(templates[0] - templates[1]))
    ddv = cos(*(1.0 - np.diag(g, 1) for g in templates))
    h = np.eye(len(a)) - np.ones((len(a), len(a))) / len(a)
    cka = cos(h @ a @ a.T @ h, h @ b @ b.T @ h)

    # Direct regression with a fifth, unpenalized constant column.
    x = x / np.sqrt(np.mean(np.abs(x) ** 2))
    u = np.array([[p.real, p.imag, q.real, q.imag, 1.0] for p, q in zip(x[1:], x[:-1])])
    slopes = []
    for j in range(8):
        anchor = u[int((j + 0.5) * len(u) / 8)]
        d2 = np.linalg.norm(u - anchor, axis=1) ** 2
        d = max(sorted(d2)[len(u) // 4], 1.0e-12)
        w = np.exp(-d2 / (2.0 * d))
        weighted = u.T @ np.diag(w / w.sum())
        normal = weighted @ u + np.diag([0.0001] * 4 + [0.0])
        slopes.append(np.linalg.solve(normal, weighted @ np.column_stack((y[1:], f[1:])))[:4])
    sy, sf = np.vstack(slopes).T
    zest = cos(sy, sf)

    def spectral(v):
        mag = np.abs(np.vstack([np.fft.fft(v[i : i + 16]) for i in range(0, len(v), 16)]))
        logmag = 20.0 * np.log10(np.maximum(mag, mag.max() * 1.0e-8))
        return logmag[1:] - logmag[:-1]

    gap = spectral(y) - spectral(f)
    dolos = 1.0 / (1.0 + np.linalg.norm(gap) / np.sqrt(gap.size))
    return dict(zip(_NAMES, (sac, ddv, cka, zest, dolos)))


def check():
    """Deterministic synthetic controls only. Raises on any discrepancy."""
    rng = np.random.default_rng(94127)

    def iq(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    for n in _LENGTHS:
        x = iq(n)
        f = iq(n, 4)
        y = f.copy()
        y[:, 1] *= -1
        y[:, 2] = iq(n)
        y[16 * (n // 32) :, 3] *= -1
        old = tuple(a.copy() for a in (x, y, f))
        batch = external(x, y, f)
        if set(batch) != set(_NAMES):
            raise AssertionError("method set mismatch")
        for key, scores in batch.items():
            if scores.shape != (4,) or not np.isfinite(scores).all():
                raise AssertionError(key)
            np.testing.assert_allclose(scores[0], 1.0, atol=1.0e-12, rtol=0)
            np.testing.assert_allclose(
                scores[1], -1.0 if key == "Zest" else 1.0, atol=1.0e-12, rtol=0
            )
            if scores[2] >= scores[0] - 1.0e-9:
                raise AssertionError(f"{key} did not reject independent random features")
            # Sign changes at a 16-sample boundary leave FFT magnitudes intact.
            if key == "DoLoS":
                np.testing.assert_allclose(scores[3], 1.0, atol=1.0e-12, rtol=0)
            elif scores[3] >= scores[0] - 1.0e-9:
                raise AssertionError(f"{key} missed within-record sign change")
        for j in range(4):
            one = external(x, y[:, j : j + 1], f[:, j : j + 1])
            for key in _NAMES:
                np.testing.assert_allclose(
                    one[key], batch[key][j : j + 1], atol=1.0e-12, rtol=0
                )
        oracle = _scalar_reference(x, y[:, 2], f[:, 2])
        for key in _NAMES:
            np.testing.assert_allclose(batch[key][2], oracle[key], atol=1.0e-12, rtol=0)
        for a, saved in zip((x, y, f), old):
            np.testing.assert_array_equal(a, saved)
    flat = external(x, np.ones((n, 1)), np.ones((n, 1)))
    for key in ("ModelDiff", "REEF-CKA", "Zest"):
        np.testing.assert_array_equal(flat[key], [0.0])
    for index in range(3):
        for invalid in (np.nan, np.inf, -np.inf, complex(1.0, np.inf)):
            args = [x.copy(), y.copy(), f.copy()]
            args[index].flat[0] = invalid
            with np.testing.assert_raises(ValueError):
                external(*args)
    for args in (
        (x, y, f[:, 1:]),
        (x, y[:, 0], f[:, 0]),
        (x, y[:, :0], f[:, :0]),
        (x[:-1], y, f),
        (x * 0, y, f),
        (x, y * 0, f),
        (x, y, f * 0),
    ):
        with np.testing.assert_raises(ValueError):
            external(*args)
    return True
