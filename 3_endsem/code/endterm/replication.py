"""Constants and pure helpers for the Track A replication on an untouched window (no model is fitted here).

The main run (fold 4, labels 9 May - 19 Jun 2015) is a development fold. The replication re-runs the whole Track A experiment
with the test origin 2014-10-03 (labels 4 Oct - 14 Nov 2014) and a fresh seed. Everything the main run does is reused; only
the fold number, the seed and the folder that holds the fold file change.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "model"))   # exp_runner.split_holdout

HORIZON_DAYS = 42
MAIN_FOLD, MAIN_SEED0 = 4, 20261125
REP_FOLD, REP_ORIGIN, REP_SEED0 = 6, "2014-10-03", 20261209
# Development folds of the forecaster (origins); fold 5 is the season-matched fold built later from the same pipeline.
DEV_FOLD_ORIGINS = {1: "2015-01-02", 2: "2015-02-13", 3: "2015-03-27", 4: "2015-05-08", 5: "2014-06-19"}
REP_FOLD_FILENAME = f"fold_{REP_FOLD}_{REP_ORIGIN}.csv.gz"


@dataclass(frozen=True)
class Window:
    name: str
    start: pd.Timestamp  # first label date (inclusive)
    end: pd.Timestamp    # last label date (inclusive)

    def overlaps(self, other: "Window") -> bool:
        return self.start <= other.end and other.start <= self.end


def label_window(name: str, origin: str | pd.Timestamp) -> Window:
    origin = pd.Timestamp(origin)
    return Window(name, origin + pd.Timedelta(days=1), origin + pd.Timedelta(days=HORIZON_DAYS))


def rep_seed(seed0: int, rep: int) -> int:
    """Per-repetition seed of the row stage, exactly as endterm_exp.run_rows derives it."""
    return seed0 + 1000 * (rep + 1)


def col_seed(seed0: int, rep: int) -> int:
    """Per-repetition seed of the column stage, exactly as endterm_exp.run_cols derives it."""
    return seed0 + 5000 * (rep + 1)


def load_manifest(root: Path) -> pd.DataFrame:
    return pd.read_csv(root / "data/processed/training_origin_manifest.csv", parse_dates=["origin", "target_start", "target_end"])


def training_split(manifest: pd.DataFrame, test_origin: str | pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(training origins, tuning holdout origin) for a test origin: the rule of exp_runner.load_origins + split_holdout.

    Eligible origins have their whole label window on or before the test origin; the last eligible origin is the training-only
    holdout, and origins whose label windows reach the holdout labels are purged. Uses exp_runner.split_holdout itself.
    """
    from exp_runner import split_holdout

    eligible = manifest[manifest["target_end"].le(pd.Timestamp(test_origin))].sort_values("origin")
    frame = pd.DataFrame({"_origin": eligible["origin"].to_numpy(), "_target_start": eligible["target_start"].to_numpy(), "_row": eligible.index.to_numpy()})
    train, hold = split_holdout(frame)
    return manifest.loc[train["_row"].to_numpy()], manifest.loc[hold["_row"].to_numpy()]


def holdout_window(name: str, holdout_row: pd.DataFrame) -> Window:
    row = holdout_row.iloc[0]
    return Window(name, pd.Timestamp(row["target_start"]), pd.Timestamp(row["target_end"]))


def development_windows(manifest: pd.DataFrame) -> list[Window]:
    """Every window on which a DSC10 forecaster decision or the Track A rounds/lambda were scored or early-stopped.

    Label windows of development folds 1-5, the tuning holdout that each fold's own run used (exp_runner.prepare_fold), and the
    holdout of the Track A main run (fold 4's holdout, which is the same rule).
    """
    windows: list[Window] = []
    for fold, origin in DEV_FOLD_ORIGINS.items():
        windows.append(label_window(f"fold {fold} labels", origin))
        _, hold = training_split(manifest, origin)
        windows.append(holdout_window(f"fold {fold} tuning holdout", hold))
    _, main_hold = training_split(manifest, DEV_FOLD_ORIGINS[MAIN_FOLD])
    windows.append(holdout_window("Track A main run tuning holdout", main_hold))
    return windows


# Validation windows of the earlier design study behind R1 (Track B; code/model/b50/recipe/round3.py, round4.py, round6.py). They did not
# choose anything in Track A (cs02, rounds, ridge lambda, sensitivities, columns). Listed so that the overlap with the replication
# window is on record, not asserted away: each window covers the 48 days after its origin (round3.HORIZON = 48).
R1_STUDY_HORIZON_DAYS = 48
R1_STUDY_WINDOW_ORIGINS = ("2014-06-13", "2014-07-31", "2014-09-17", "2015-01-20", "2015-03-09", "2015-04-26")


def r1_study_windows() -> list[Window]:
    return [Window(f"R1 design study window (origin {o})", pd.Timestamp(o) + pd.Timedelta(days=1), pd.Timestamp(o) + pd.Timedelta(days=R1_STUDY_HORIZON_DAYS))
            for o in R1_STUDY_WINDOW_ORIGINS]


def disjointness_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """Every window against the replication test window: dates, overlap in days (0 = disjoint) and the gap in days to it."""
    rep = label_window("replication test labels", REP_ORIGIN)
    rows = []
    for kind, windows in (("Track A / forecaster development window", development_windows(manifest)),
                          ("replication training-side holdout", [holdout_window("replication tuning holdout", training_split(manifest, REP_ORIGIN)[1])]),
                          ("R1 design study window (Track B only)", r1_study_windows())):
        for w in windows:
            overlap = max(0, (min(w.end, rep.end) - max(w.start, rep.start)).days + 1)
            gap = 0 if overlap else (rep.start - w.end).days if w.end < rep.start else (w.start - rep.end).days
            rows.append({"kind": kind, "window": w.name, "start": w.start.date(), "end": w.end.date(), "overlap_days_with_replication": overlap, "gap_days_to_replication": gap})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    import sys

    print(disjointness_table(load_manifest(Path(sys.argv[1]))).to_string(index=False))
