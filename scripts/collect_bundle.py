"""Merge a downloaded results bundle (Kaggle Output zip) into local results/.

Usage: python scripts/collect_bundle.py [path/to/results_bundle.zip]
Defaults to the newest results_bundle*.zip in the user's Downloads folder.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"


def main() -> None:
    if len(sys.argv) > 1:
        zip_path = Path(sys.argv[1])
    else:
        downloads = Path.home() / "Downloads"
        cands = sorted(list(downloads.glob("results_bundle*.zip")) + list(downloads.glob("*.tmp")), key=lambda p: p.stat().st_mtime, reverse=True)
        cands = [p for p in cands if zipfile.is_zipfile(p)]
        if not cands:
            raise SystemExit("No results bundle found in Downloads; pass a path explicitly.")
        zip_path = cands[0]
    print("merging", zip_path)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "runs").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp)
        files = list(tmp.rglob("*"))
        # Top-level aggregate CSVs.
        for name in ("runs.csv", "metrics_long.csv", "latency_long.csv"):
            hits = sorted(files, key=lambda p: len(p.parts))
            hits = [p for p in hits if p.is_file() and p.name == name]
            if hits:
                # pick the shallowest / most recently extracted candidate
                src = hits[-1] if len(hits) == 1 else max(hits, key=lambda p: p.stat().st_mtime)
                shutil.copy2(src, RESULTS / name)
                print("  aggregate:", name, "->", RESULTS / name)
        # Per-run directories are identified by preds.npz.
        n_runs = 0
        for preds in files:
            if preds.is_file() and preds.name == "preds.npz":
                run_dir = preds.parent
                dst = RESULTS / "runs" / run_dir.name
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(run_dir, dst)
                n_runs += 1
        print(f"  merged {n_runs} per-run directories into {RESULTS / 'runs'}")


if __name__ == "__main__":
    main()
