"""Capture inputs for the existing CPU job. This helper never selects or skips jobs."""
import argparse
from hashlib import sha256
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

VARIABLES = (
    "CUDA_VISIBLE_DEVICES", "PYTHONUTF8", "PYTHONDONTWRITEBYTECODE",
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
)
DISTRIBUTIONS = ("numpy", "torch", "Pillow", "psutil", "tqdm")
COMMANDS = {
    "package_entry": ["-B", "-m", "mbpe", "plan"],
    "cpu_regression": [
        "-B", "-c", "import psutil, runpy; p = psutil.Process(); "
        "p.nice(psutil.IDLE_PRIORITY_CLASS); p.cpu_affinity(p.cpu_affinity()[:1]); "
        "runpy.run_path('tests/run.py', run_name='__main__')",
    ],
}


def git(root, *args):
    return subprocess.check_output(
        ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), *args]
    ).decode("utf-8").strip()


def digest(data):
    return sha256(data).hexdigest()


def inventory():
    result = {}
    for name in DISTRIBUTIONS:
        dist = metadata.distribution(name)
        record = dist.read_text("RECORD")
        result[name] = {"version": dist.version, "record_sha256": digest(record.encode()) if record else None}
    return result


def capture(root, base, declared_tree, environment, *, head=None):
    import psutil

    root = root.resolve()
    git(root, "cat-file", "-e", base + "^{commit}")
    if git(root, "diff", "--name-only") or git(root, "ls-files", "--others", "--exclude-standard"):
        raise ValueError("unfrozen working tree")
    if environment == "local-replay":
        # The local replay stages the checked GitHub tree in an unborn isolated index.
        tree = git(root, "write-tree")
        checkout = None
        if tree != declared_tree:
            raise ValueError("index tree differs from the pinned GitHub tree")
    else:
        checkout, *parents = git(root, "rev-list", "--parents", "-n", "1", "HEAD").split()
        if parents != [base, head]:
            raise ValueError("PR checkout parents do not match event BASE_SHA and HEAD_SHA in order")
        tree = git(root, "rev-parse", "HEAD^{tree}")
        if git(root, "diff", "--cached", "--name-only"):
            raise ValueError("CI checkout differs from its index")
    inherited_paths = os.environ.get("PYTHONPATH", "")
    if inherited_paths not in ("", str(root / "src")):
        raise ValueError("unknown PYTHONPATH")
    covers = {"scope": "full-cpu-entry-and-regression", "commands": COMMANDS}
    inputs = {
        "tree": tree, "base": base, "profile": environment, "coverage": covers,
        "runtime": {
            "os": platform.platform(), "machine": platform.machine(), "python": sys.version,
            "executable_sha256": digest(Path(sys.executable).read_bytes()),
            "runner_image": os.environ.get("ImageOS"), "runner_image_version": os.environ.get("ImageVersion"),
            "first_cpu_for_regression": psutil.Process().cpu_affinity()[:1],
        },
        "dependencies": inventory(),
        "environment": {name: os.environ.get(name) for name in VARIABLES},
        "import_path": "frozen-src" if inherited_paths else "installed-environment",
    }
    fingerprint = digest(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode())
    receipt = {"schema": 1, "input": inputs, "input_sha256": fingerprint, "checkout": checkout}
    if environment == "ci-observation":
        receipt["pr_parents"] = parents
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head")
    parser.add_argument("--tree")
    parser.add_argument("--profile", choices=("local-replay", "ci-observation"), required=True)
    args = parser.parse_args()
    if args.profile == "ci-observation" and not args.head:
        parser.error("--head is required for ci-observation")
    print(json.dumps(
        capture(args.repo, args.base, args.tree, args.profile, head=args.head), ensure_ascii=False, indent=2
    ))

