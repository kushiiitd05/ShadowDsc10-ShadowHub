"""Build the replication fold (origin 2014-10-03) with the project's own feature pipeline, into a NEW folder.

Usage: python build_replication_fold.py <proj_root> <fold_dir>

Runs `python -m src.eda_pipeline build-one` (the command that builds every development fold) for origin 2014-10-03 with
ALLOW_INCOMPLETE_BLOCK=1, because about 180 hubs have no rows from 1 Jul to 31 Dec 2014, so the 4 Oct - 14 Nov block is not a full
1115 x 42 grid (the same switch built fold 5). Features use history up to the origin only. Nothing under <proj_root>/data is
written: the fold file and a one-line manifest go to <fold_dir>. Refuses to overwrite an existing fold file.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replication import REP_FOLD, REP_FOLD_FILENAME, REP_ORIGIN  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("proj_root", type=Path)
    ap.add_argument("fold_dir", type=Path)
    args = ap.parse_args()
    root, fold_dir = args.proj_root.resolve(), args.fold_dir.resolve()
    output = fold_dir / REP_FOLD_FILENAME
    if output.exists():
        raise SystemExit(f"refusing to overwrite {output}")
    if fold_dir == (root / "data/processed/folds").resolve():
        raise SystemExit("write the replication fold to a new folder, not the project's folds folder")
    fold_dir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "ALLOW_INCOMPLETE_BLOCK": "1"}
    subprocess.run([sys.executable, "-m", "src.eda_pipeline", "build-one", "--root", str(root), "--origin", REP_ORIGIN,
                    "--source", "train", "--output", str(output)], cwd=root, check=True, env=env)
    frame = pd.read_csv(output, parse_dates=["Date", "ForecastOrigin", "HistoryLastDate"])
    info = {"fold": REP_FOLD, "origin": REP_ORIGIN, "validation_start": str(frame["Date"].min().date()),
            "validation_end": str(frame["Date"].max().date()), "rows": int(len(frame)), "hubs": int(frame["HubID"].nunique()),
            "columns": int(frame.shape[1]), "last_history_date": str(frame["HistoryLastDate"].max().date()),
            "path": output.name, "sha256": sha256(output)}
    pd.DataFrame([info]).to_csv(fold_dir / "fold_manifest_replication.csv", index=False)
    (fold_dir / "fold6_build_info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
