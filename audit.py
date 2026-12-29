"""Check a clean source tree, its data contract and optionally all local refs."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent
EXPECTED = set(
    """
.gitignore .github/workflows/check.yml README.md SECURITY.md requirements.txt inputs.json
datasets.py rf.py mlp.py comparisons.py probe.py primary.py ablation.py receiver.py
results.py radii.py run.py smoke.py audit.py
""".split()
)
INPUT_CONTRACT = "17442d3b41d13aca45d56707aab47fe34f3b68996e7bc71796bab6b8bc0e79d0"
MAX_BYTES = 256 * 1024

# Begin scan expressions
PATTERNS = {
    "credential material": r"""(?:\b(?:gh[pousr]_|github_pat_|hf_|sk-|xox[baprs]-)[A-Za-z0-9_-]{12,}|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|-----BEGIN [^-\r\n]*PRIVATE KEY|(?:ssh-rsa|ssh-ed25519)\s+\S{20,}|https?://\S+:\S+@|(?:\b(?:password|passwd|api[ _-]?key|secret|authorization|token|access[ _-]?key|refresh[ _-]?token|session[ _-]?id|cookie|client[ _-]?secret)\b['"]?\s*[:=]\s*)\S+|\bbearer\s+[\w./+-]{8,}|[?&](?:sig|signature|key|x-amz-credential|access_token)=)""",
    "machine identifier": r"""(?:\b[a-z]:[\\/]|\\\\[\w.-]+\\|(?:^|[\s("'=])/(?:home|root|users|data|mnt|media|srv|volumes|private|opt)/|(?:\d{1,3}\.){3}\d{1,3}\b|(?:[0-9a-f]{1,4}:){3,}[0-9a-f:]+|\b(?:hostname|proxyjump|tailscale|ssh)\s+\S+|[\w.-]+\.(?:lan|local|inter[n]al|ts\.net)\b|[\w.-]+@[\w.-]+\.[a-z]{2,}|(?:drive|docs)\.google\.com/|orcid\.org/\d)""",
    "project metadata": r"""(?:\b(?:research[ _-]os|project[ _-](?:state|card)|(?:latest[ _-])?hand[ _-]?off|current[ _-]decision|next[ _-]action|idea[ _-]decision|paper[ _-]writing|experiment[ _-]execution|chat[g]pt|code[x]|research[ _-]runs|return[ _-]to[ _-]chat|agent[ _-]log|ai[ _-]assistant)\b|(?:^|/)(?:private|hand[ _-]?offs|inter[n]al|review|server[ _-]logs|debug|returns)/)""",
    "publication metadata": r"""(?:(?:^|[^a-z0-9])t(?:com|pami|dsc|ifs|sc|wc|mlcn|nse|mm)(?:$|[^a-z0-9])|\b(?:submitted\s+to|target(?:ing| venue)|under\s+review|manuscript\s+for|transactions\s+on|rebuttal|submis[s]ion|review[e]r|resubmis[s]ion|cover[ _-]letter|journal[ _-]version)\b)""",
}
BLOCKED = r"""(?:^|/)(?:\.env(?:\..*)?|id_(?:rsa|ed25519)|__pycache__|\.venv|\.ssh|cache|logs?|raw|weights?|checkpoints?|credentials?)(?:/|$)|\.(?:pem|key|pfx|p12|der|npz|npy|bin|zip|tar|gz|mat|pt|pth|onnx|h5|pkl|ckpt|parquet|safetensors|csv|tsv|log|pyc|pdf|png|jpg|ipynb)$"""
# End scan expressions


def check_text(s, label):
    for reason, pattern in PATTERNS.items():
        if re.search(pattern, s, re.MULTILINE | re.IGNORECASE):
            raise SystemExit(f"{reason} in {label}")


def check_file(name, content, label):
    check_text(name, label)
    if re.search(BLOCKED, name, re.I) or name not in EXPECTED:
        raise SystemExit(f"Unexpected artifact at {label}")
    if len(content) > MAX_BYTES or b"\0" in content:
        raise SystemExit(f"Oversized or binary file at {label}")
    try:
        s = content.decode("utf-8")
    except UnicodeDecodeError:
        raise SystemExit(f"Expected UTF-8 at {label}") from None
    if name == "audit.py":
        start = "\n# Begin scan expressions\n"
        end = "\n# End scan expressions\n"
        if s.count(start) != 1 or s.count(end) != 1:
            raise SystemExit("Cannot isolate scan expressions.")
        s = s.split(start, 1)[0] + s.split(end, 1)[1]
    check_text(s, label)


def tree():
    found = set()

    def visit(directory):
        for p in sorted(directory.iterdir()):
            name = p.relative_to(ROOT).as_posix()
            if name == ".git":
                continue
            if p.is_symlink() or p.is_junction():
                raise SystemExit("Links are not allowed in the source tree.")
            if p.is_dir():
                if name not in (".github", ".github/workflows"):
                    raise SystemExit("Unexpected directory. Check a clean checkout.")
                visit(p)
                continue
            if not p.is_file() or p.stat().st_size > MAX_BYTES:
                raise SystemExit("Unexpected file type or size.")
            b = p.read_bytes()
            check_file(name, b.replace(b"\r\n", b"\n"), f"tree item {len(found)+1}")
            if p.suffix == ".py":
                compile(b, name, "exec")
            found.add(name)

    visit(ROOT)
    if found != EXPECTED:
        raise SystemExit("Missing files: " + ", ".join(sorted(EXPECTED - found)))

    def read(name):
        return (ROOT / name).read_text(encoding="utf-8")

    manifest = json.loads(read("inputs.json"))
    actual = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if actual != INPUT_CONTRACT:
        raise SystemExit("Dataset lock changed.")
    if any(
        text not in read("README.md")
        for text in (
            "## Citation",
            "## License",
            "No software license",
            "SECURITY.md",
            "inputs.json",
            "run.py check",
            "run.py analyze",
            "OpenDPD",
            "CSI-full-duplex",
            "fdnn",
        )
    ):
        raise SystemExit("Review documentation and third-party terms.")
    if "private" not in read("SECURITY.md").lower() or "work/" not in read(".gitignore"):
        raise SystemExit("Review security and output exclusions.")
    for cmd in ("audit.py --history", "run.py check"):
        if cmd not in read(".github/workflows/check.yml"):
            raise SystemExit("Required check missing from workflow.")
    print(f"Source audit passed for {len(found)} files. Syntax and input contract OK.")


def history():
    """Scan reachable local commits, tagged objects, paths and unique source blobs."""
    if not (ROOT / ".git").is_dir():
        raise SystemExit("History requires a standalone clone at the source root.")

    def git(*args):
        return subprocess.check_output(["git", "-C", str(ROOT), *args])

    if git("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise SystemExit("Use a complete checkout with all refs.")

    def metadata(data, label):
        s = data.decode("utf-8")
        # Publicly masked addresses are valid commit metadata.
        s = re.sub(r"<[\w.+-]+@(?:users\.)?noreply\.github\.com>", "", s)
        s = re.sub(r"<noreply@github\.com>", "", s)
        check_text(s, label)

    metadata(git("for-each-ref", "--format=%(refname) %(contents)"), "ref metadata")
    for item in git("for-each-ref", "--format=%(objecttype) %(objectname)").splitlines():
        kind, oid = item.decode().split()
        if kind == "tag":
            metadata(git("cat-file", "tag", oid), "tag metadata")
        if (
            kind not in ("commit", "tag")
            or git("cat-file", "-t", oid + "^{}").strip() != b"commit"
        ):
            raise SystemExit("A ref does not identify a commit.")
    commits = git("rev-list", "--all", "HEAD").decode().splitlines()
    seen = set()
    for commit in commits:
        label = "commit " + commit[:12]
        metadata(git("cat-file", "commit", commit), label)
        for row in git("ls-tree", "-r", "-z", "--full-tree", commit).split(b"\0"):
            if not row:
                continue
            header, path = row.split(b"\t", 1)
            mode, kind, oid = header.decode().split()
            name = path.decode("utf-8")
            if mode not in ("100644", "100755") or kind != "blob":
                raise SystemExit(f"Unexpected tree entry in {label}")
            if (name, oid) in seen:
                continue
            if int(git("cat-file", "-s", oid)) > MAX_BYTES:
                raise SystemExit(f"Oversized blob in {label}")
            check_file(name, git("cat-file", "blob", oid).replace(b"\r\n", b"\n"), label)
            seen.add((name, oid))
    print(f"Scanned {len(commits)} reachable commits and {len(seen)} file versions.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history", action="store_true", help="also inspect all reachable local refs"
    )
    args = parser.parse_args()
    tree()
    if args.history:
        history()
