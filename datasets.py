"""Checksums and pinned inputs. Never load or execute any upstream code."""

import hashlib
import io
import json
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import scipy.io

SOURCE = Path(__file__).resolve().parent
ROOT = Path(os.environ.get("RF_PROBE_WORK", SOURCE / "work")).expanduser().resolve()
DATA = ROOT / "data"
LOCK = json.loads((SOURCE / "inputs.json").read_bytes())


def checked_archive(path, name, repo, commit, digest):
    cfg = LOCK["archives"][name]
    assert [repo, commit, digest] == [cfg[x] for x in ("repo", "commit", "archive")]
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    with path.open("rb") as stream, zipfile.ZipFile(stream) as z:
        assert z.comment.decode("ascii") == commit, name
        keys = z.namelist()
        prefix = keys[0].split("/")[0] + "/"
        assert all(k.startswith(prefix) for k in keys)
        assert len(set(keys)) == len(keys)
        if name != "OpenDPD":
            assert [k[len(prefix) :] for k in keys if k.endswith(".mat")] == list(
                cfg["members"]
            )
        for member, wanted in cfg["members"].items():
            with z.open(prefix + member) as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == wanted, member
    if actual != digest:
        print(name, "ZIP packaging differs, commit and every consumed member match")
    print(name, actual)
    return actual


def fetch():
    DATA.mkdir(parents=True, exist_ok=True)
    for key, cfg in LOCK["archives"].items():
        target = DATA / (key + ".zip")
        args = (key, cfg["repo"], cfg["commit"], cfg["archive"])
        if target.exists():
            checked_archive(target, *args)
            continue
        assert (
            cfg["url"] == "https://codeload.github.com/" + cfg["repo"] + "/zip/" + cfg["commit"]
        )
        print("Downloading", key, flush=True)
        with tempfile.TemporaryDirectory(dir=DATA) as tmp:
            part = Path(tmp) / target.name
            with urllib.request.urlopen(cfg["url"], timeout=180) as src, part.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            checked_archive(part, *args)
            part.rename(target)


def check_splits():
    for name, splits in LOCK["splits"].items():
        with np.load(DATA / (name + ".npz"), allow_pickle=False) as a:
            assert len(a.files) == 6
            for part, sig in splits.items():
                for prefix, tag in (("x", "input"), ("y", "target")):
                    v = a[prefix + part]
                    assert v.shape == (sig["n"],)
                    assert hashlib.sha256(v.tobytes()).hexdigest() == sig[tag], (
                        name,
                        part,
                        tag,
                    )
    print("All 36 split arrays match the reference hashes.")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def prepare():
    """Verify every consumed member before parsing any measurement."""
    D = DATA
    outputs = [D / (name + ".npz") for name in LOCK["splits"]] + [D / "manifest.json"]
    if any(f.exists() for f in outputs):
        raise SystemExit("Prepared files exist. Choose a fresh working directory.")
    datasets = {}
    src = {
        name: (cfg["repo"], cfg["commit"], cfg["archive"])
        for name, cfg in LOCK["archives"].items()
    }
    digests = {
        key: checked_archive(D / (key + ".zip"), key, *args) for key, args in src.items()
    }

    def save(name, split, info):
        f = D / (name + ".npz")
        vals = {}
        for k, (x, y) in split.items():
            assert (
                x.shape == y.shape
                and x.ndim == 1
                and np.iscomplexobj(x)
                and np.iscomplexobj(y)
                and np.isfinite(x + y).all()
            )
            vals["x" + k] = x
            vals["y" + k] = y
            info[k] = dict(n=len(x), input=sha(x.tobytes()), target=sha(y.tobytes()))
        segs = [
            {v.tobytes() for v in np.lib.stride_tricks.sliding_window_view(vals["x" + k], 32)}
            for k in split
        ]
        info["duplicate_32_across_splits"] = [
            len(segs[i] & segs[j]) for i, j in [(0, 1), (0, 2), (1, 2)]
        ]
        np.savez(f, **vals)
        info["sha256"] = sha(f.read_bytes())
        datasets[name] = info
        print(
            name,
            [info[k]["n"] for k in split],
            info["duplicate_32_across_splits"],
            [info[k]["input"][:7] for k in split],
            [info[k]["target"][:7] for k in split],
        )

    for sn, (repo, commit, archive) in src.items():
        fn = D / (sn + ".zip")
        archive = digests[sn]
        with zipfile.ZipFile(fn) as z:
            assert z.comment.decode() == commit
            prefix = z.namelist()[0].split("/")[0] + "/"
            origin = {
                "repository": "https://github.com/" + repo,
                "commit": commit,
                "archive": archive,
            }
            if sn == "OpenDPD":
                for name, folder in [
                    ("D200", "DPA_200MHz"),
                    ("D160", "DPA_160MHz"),
                    ("A200", "APA_200MHz"),
                    ("B200", "APA_200MHz_b"),
                ]:
                    base = prefix + "datasets/" + folder + "/"
                    info = dict(
                        origin,
                        folder=folder,
                        spec=json.loads(z.read(base + "spec.json")),
                        csv={},
                    )

                    def iq(k, f):
                        fname = k + "_" + f + ".csv"
                        b = z.read(base + fname)
                        info["csv"][fname] = sha(b)
                        assert b.splitlines()[0].strip() == b"I,Q"
                        a = np.loadtxt(io.BytesIO(b), skiprows=1, delimiter=",")
                        return a[:, 0] + 1j * a[:, 1]

                    save(
                        name,
                        {
                            k: (iq(k, "input"), iq(k, "output"))
                            for k in ["train", "val", "test"]
                        },
                        info,
                    )
            else:
                mats = [i for i in z.namelist() if i.endswith(".mat")]
                assert len(mats) == 1
                b = z.read(mats[0])
                a = scipy.io.loadmat(io.BytesIO(b), squeeze_me=True)
                ofs = 7 if sn == "fdnn" else 5
                x = a["txSamples"][:-ofs]
                y = a["analogResidual"][ofs:]
                info = dict(
                    origin,
                    file=mats[0],
                    mat_sha=sha(b),
                    offset=ofs,
                    alignment="dataOffset - ceil(13/2)",
                    fs=float(a.get("samplingFreqs", 20000000)),
                )
                save(
                    "FD10" if sn == "fdnn" else "FD20",
                    {
                        k: (x[s:e], y[s:e])
                        for k, s, e in [
                            ("train", 0, 12288),
                            ("val", 12288, 16384),
                            ("test", 16384, len(x)),
                        ]
                    },
                    info,
                )
    (D / "manifest.json").write_text(json.dumps(datasets, indent=2))

    check_splits()
