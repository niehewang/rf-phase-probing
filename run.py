"""Evaluate RF probe designs and verify the resulting readouts."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True

for variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"


def primary_manifests(folder, names, split=False):
    """Isolate the two files containing wall-clock measurements."""
    for name in names:
        stable = folder / (name + ".json")
        measured = folder / (name + ".runtime.json")
        content = json.loads(stable.read_bytes())
        if split:
            timings = {k: content.pop(k) for k in ("scores.csv", "log.txt")}
        else:
            timings = json.loads(measured.read_bytes())
        assert set(timings) == {"scores.csv", "log.txt"}
        assert set(content) == {"bank.npz", "tune.npz", "utility.csv"} | {
            f"trial{i:02}.npz" for i in range(20)
        }
        for item, digest in (timings if not split else content | timings).items():
            with (folder / name / item).open("rb") as f:
                assert hashlib.file_digest(f, "sha256").hexdigest() == digest
        if split:
            measured.write_text(json.dumps(timings, sort_keys=True, indent=2), encoding="ascii")
            stable.write_text(json.dumps(content, sort_keys=True, indent=2), encoding="ascii")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "For offline synthetic tests, use check. For the complete evaluation, "
            "use fetch, prepare, validate, primary, ablation, receiver and analyze in order. "
            "Use summarize after primary to omit the extensions."
        ),
    )
    stages = ("primary", "ablation", "receiver")
    parser.add_argument(
        "command",
        choices=("check", "fetch", "prepare", "validate", *stages, "summarize", "analyze"),
    )
    parser.add_argument(
        "--work",
        type=Path,
        help="workspace shared across commands (default: work beside this script)",
    )
    args = parser.parse_args()
    cmd = args.command
    if not __debug__:
        parser.error("Run without -O or -OO to enable all numerical checks.")
    if sys.byteorder != "little" or sys.maxsize <= 2**32:
        parser.error("A little-endian 64-bit Python build is required.")
    if args.work is not None:
        os.environ["RF_PROBE_WORK"] = str(args.work.expanduser().resolve())
    import datasets

    if cmd == "fetch":
        datasets.fetch()
        return
    if cmd == "prepare":
        if not all((datasets.DATA / (k + ".zip")).is_file() for k in datasets.LOCK["archives"]):
            parser.error("Place the three pinned archives under data/ or run fetch first.")
        datasets.prepare()
        return
    if cmd in ("validate", *stages) and not all(
        (datasets.DATA / (k + ".npz")).is_file() for k in datasets.LOCK["splits"]
    ):
        parser.error("Complete prepare in this workspace first.")
    if cmd == "validate":
        datasets.check_splits()
        return
    import numpy as np
    from threadpoolctl import threadpool_limits

    import ablation
    import primary
    import receiver
    import results

    root = datasets.ROOT
    baseline = root / "primary"
    assert baseline == ablation.parent and results.d == baseline
    assert tuple(datasets.LOCK["splits"]) == primary.DATASETS
    with threadpool_limits(1):
        if cmd == "check":
            import smoke

            smoke.run()
            return
        if cmd != "primary":
            if not all((baseline / (k + ".runtime.json")).is_file() for k in primary.DATASETS):
                parser.error("Complete primary in this workspace first.")
            primary_manifests(baseline, primary.DATASETS)
        if cmd in ("summarize", "analyze"):
            if cmd == "analyze" and any(
                not (root / stage / (k + ".json")).is_file()
                for stage in stages[1:]
                for k in primary.DATASETS
            ):
                parser.error(
                    "Complete both extensions first, or use summarize for primary results only."
                )
            results.analyze(complete=cmd == "analyze")
            return
        folder = root / cmd
        if folder.exists():
            parser.error(f"{cmd} already exists. Choose a new workspace for a new run.")
        datasets.check_splits()
        if cmd == "primary":
            import smoke

            smoke.run()
        else:
            ablation.check()
            if cmd == "receiver":
                receiver.check()
        folder.mkdir()
        np.seterr(invalid="raise", divide="raise", over="raise")
        driver = dict(zip(stages, (primary, ablation, receiver)))[cmd]
        driver.run(folder)
        if cmd == "primary":
            primary_manifests(folder, primary.DATASETS, split=True)


if __name__ == "__main__":
    main()
