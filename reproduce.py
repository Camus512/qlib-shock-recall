"""Run both research stages with separate, reproducible output directories."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "shock_recall_tests"


def prepare_diagnostics(stage, *, require_exact=False):
    """Preserve recorded hashes. Only regenerated tree files may differ."""
    v3 = stage / "shock_recall_v3"
    recorded = json.loads((STUDY / "hashes.json").read_text())
    actual = {name: hashlib.sha256((v3 / name).read_bytes()).hexdigest() for name in recorded}
    changed = [name for name, digest in recorded.items() if actual[name] != digest]
    report = {"different": changed, "published": recorded, "retrained": actual}
    (stage / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    if changed:
        if require_exact or any(not name.startswith("models/") for name in changed):
            raise ValueError(f"Input hashes differ. See {stage / 'comparison.json'}")
        print(f"Using {len(changed)} byte-different retrained models. See comparison.json.", flush=True)
    else:
        print("All ten models, operator and feature order match the published hashes.", flush=True)
    dest = stage / "shock_recall_tests"
    dest.mkdir()
    for src in [*STUDY.glob("*.py"), STUDY / "plan.json"]:
        shutil.copyfile(src, dest / src.name)
    (dest / "hashes.json").write_text(json.dumps(actual, indent=2) + "\n")
    return dest / "run.py"


def run(script, *args):
    subprocess.run([sys.executable, "-Bu", str(script), *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Verified 2026-12-16 qlib_bin.tar.gz")
    parser.add_argument("destination", type=Path, help="New directory for both stages")
    parser.add_argument("--jobs", type=int, default=2, help="Concurrent backtests")
    parser.add_argument("--require-exact", action="store_true", help="Stop on any model hash difference")
    args = parser.parse_args()
    if not __debug__ or args.jobs < 1:
        parser.error("Use Python without optimization and at least one job")
    archive = args.archive.resolve(strict=True)
    root = args.destination.resolve()
    root.mkdir(parents=True, exist_ok=False)
    stage = root / "selection"
    run(ROOT / "shock_recall_v3/run.py", archive, stage)
    diagnostic = prepare_diagnostics(stage, require_exact=args.require_exact)
    run(diagnostic, archive, root / "diagnostics", "--jobs", args.jobs)


if __name__ == "__main__":
    main()
