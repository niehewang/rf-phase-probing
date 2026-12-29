"""Deterministic checks using only generated inputs and in-memory archives."""

import hashlib
import io
import zipfile
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np

import datasets
import mlp
import primary
import probe
import radii
import receiver
import results
import rf


def check_model():
    """Check a synthetic model bank and its derivatives without fitting any MLP."""
    rng = np.random.default_rng(2904)

    def draw(*shape):
        return rng.normal(size=shape) / 10

    stream = io.BytesIO()
    np.savez(
        stream,
        version=1,
        seeds=np.arange(3),
        history=np.zeros((3, 1)),
        scale=0.4,
        std=np.ones(66),
        skip=draw(3, 66, 2),
        w1=draw(3, 66, 24),
        w2=draw(3, 24, 16),
        b2=draw(3, 16),
        out=draw(3, 16, 2),
    )
    stream.seek(0)
    net = mlp.Net.load(stream)
    x = draw(208) + 1j * draw(208)
    y, r = net.forward(x, True)
    assert y.shape == (196, 3)
    g = draw(*y.shape) + 1j * draw(*y.shape)
    h = draw(208) + 1j * draw(208)
    step = 1e-6
    observed = np.vdot(g, net.forward(x + step * h) - net.forward(x - step * h)).real / step
    expected = 2 * np.vdot(net.pull(x, r, g), h).real
    np.testing.assert_allclose(observed, expected, atol=1e-8, rtol=1e-6)
    phi = draw(208)

    def score(eps):
        z = np.fft.ifft(np.fft.fft(x) * np.exp(1j * eps * phi))
        return probe.objective(net, z, 48, 5, "soft")[0]

    start, grad = probe.objective(net, x, 48, 5, "soft")
    np.testing.assert_allclose(
        (score(step) - score(-step)) / (2 * step), grad @ phi, atol=1e-7, rtol=1e-5
    )
    z, history = probe.optimize(net, x, 48, 5, "soft", abs(x).max(), steps=4)
    assert history.shape == (5, 2) and history[:, 0].max() >= start - 1e-9
    assert np.max(abs(np.angle(np.fft.fft(z) / np.fft.fft(x)))) <= 0.850001
    # Check every weight block on a synthetic training batch.
    features = rf.design(x)[:73]
    target = draw(73, 2)
    params = [v.copy() for v in net._params(0)]
    _, gradients = mlp._objective(features, target, params)
    for weight, gradient in zip(params, gradients):
        direction = draw(*weight.shape)
        saved = weight.copy()

        def loss(epsilon):
            weight[:] = saved + epsilon * direction
            return mlp._objective(features, target, params, False)

        numerical = (loss(step) - loss(-step)) / (2 * step)
        weight[:] = saved
        np.testing.assert_allclose(
            numerical, np.sum(gradient * direction), atol=1e-8, rtol=1e-6
        )
    buf = io.BytesIO()
    bank = net.select([0, 2]).quantize(8)
    bank.save(buf)
    buf.seek(0)
    np.testing.assert_array_equal(mlp.Net.load(buf).forward(z), bank.forward(z))
    print("Model adjoint, weight and phase gradients and serialization OK")


def check_archive():
    """Matching inner bytes pass, and a changed member is rejected."""

    class Archive:
        def __init__(self, b):
            self.b = b

        def open(self, mode):
            return io.BytesIO(self.b)

    payload = b"generated from a constant"
    commit = "0" * 40
    cfg = dict(
        commit=commit,
        repo="sample/signals",
        archive="a" * 64,
        members={"data.mat": hashlib.sha256(payload).hexdigest()},
    )
    for altered in (False, True):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as z:
            z.comment = commit.encode("ascii")
            z.writestr(zipfile.ZipInfo("signals/data.mat"), payload + b"!" * altered)
        with (
            patch.dict(datasets.LOCK["archives"], {"fixture": cfg}),
            redirect_stdout(io.StringIO()),
        ):
            try:
                datasets.checked_archive(
                    Archive(stream.getvalue()), "fixture", cfg["repo"], commit, cfg["archive"]
                )
            except AssertionError:
                assert altered
            else:
                assert not altered
    print("Archive integrity and tamper rejection OK")


def run():
    rf.test()
    primary.check()
    receiver.check()
    results.selftest()
    check_model()
    check_archive()
    e = radii.measures({"cutoff": 0.0, "delta": 0.5, "tpr": 0.5, "fpr": 0.05})
    assert np.isclose(e["u"], np.sin(np.pi / 8)) and e["u"] == e["v"] and e["fp"] == 4
    print("All synthetic checks passed.")
