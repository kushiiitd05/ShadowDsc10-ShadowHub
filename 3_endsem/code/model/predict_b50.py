"""Rebuild the exploratory B50 forecast from the saved models: no training, no server, no PyTorch.

STATUS (6-9 Dec 2026): B50 is exploratory research, not the submitted model. The final model is the audited blend; its
forecast is final/submission_final.csv (code/model/predict_frozen.py rebuilds it). R1's design was partly chosen using public
sales from the forecast window and development folds, so B50's scores are not independently validated.
Comment-only change; no behaviour change.

B50 is the equal log-space blend of two forecasts; closed hub-days are exactly 0:
    B50 = expm1( 0.5 * log1p(audited blend) + 0.5 * log1p(R1) )
    log1p(R1) = 0.7 * mean of six LightGBM log forecasts + 0.3 * mean of six network log forecasts

Inputs (all in the repository):
    final/submission_final.csv            the audited blend (code/model/predict_frozen.py rebuilds it)
    final_b50/models/r1_lgb_*.txt.gz      six LightGBM boosters (1000 trees, 135 features)
    final_b50/models/r1_net_*.npz         six embedding networks, saved as NumPy arrays
    final_b50/inputs/*.npz                their inputs for the 40,282 open hub-days
    ../1_midterm/data/raw/orders_test.csv Id order and open days (no sales)

How R1 was designed, and what that means for its scores: docs/B50_PROVENANCE.md

usage (from the 3_endsem folder):  python code/model/predict_b50.py [out.csv]
"""
from __future__ import annotations

import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MEMBERS = (1, 2, 3, 4, 5, 6)
NET_WEIGHT = 0.3
R1_WEIGHT = 0.5
TOLERANCE = 1e-5


def network_forward(weights: dict[str, np.ndarray], cats: np.ndarray, nums: np.ndarray) -> np.ndarray:
    """Log1p forecast of one network in evaluation mode (embeddings, two residual blocks, sigmoid output)."""
    def linear(name: str, x: np.ndarray) -> np.ndarray:
        return x @ weights[f"{name}.weight"].T + weights[f"{name}.bias"]

    x = np.concatenate([*(weights[f"embeddings.{i}.weight"][cats[:, i]] for i in range(cats.shape[1])), nums], axis=1)
    for block in ("body.1", "body.2"):
        x = np.maximum(x + linear(f"{block}.contract", np.maximum(linear(f"{block}.expand", x), 0.0)), 0.0)
    scaled = 1.0 / (1.0 + np.exp(-linear("body.3", x)[:, 0].astype(float)))
    low, high = float(weights["low"]), float(weights["high"])
    return np.maximum(scaled * (high - low) + low, 0.0)


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as saved:
        return {name: saved[name] for name in saved.files}


def member_logs(kind: str, inputs: dict[str, np.ndarray], folder: Path) -> dict[int, np.ndarray]:
    """Log1p forecasts of the six members, in the order of the saved inputs."""
    if kind == "net":
        return {m: network_forward(load_arrays(folder / f"r1_net_{m}.npz"), inputs["cats"], inputs["nums"])
                for m in MEMBERS}
    import lightgbm as lgb

    logs = {}
    for m in MEMBERS:
        with gzip.open(folder / f"r1_lgb_{m}.txt.gz", "rt") as handle:
            booster = lgb.Booster(model_str=handle.read())
        logs[m] = np.maximum(booster.predict(inputs["x"]), 0.0)
    return logs


def blend(audited: np.ndarray, r1_log: np.ndarray, is_open: np.ndarray) -> np.ndarray:
    """Equal log-space blend; `r1_log` covers the open rows, in file order."""
    out = np.zeros(len(audited))
    out[is_open] = np.expm1((1.0 - R1_WEIGHT) * np.log1p(audited[is_open]) + R1_WEIGHT * r1_log)
    return out


def b50_forecast(root: Path = ROOT) -> tuple[pd.DataFrame, float]:
    """Return (Id, OrderVolume), and the largest log difference between a rebuilt and a saved member forecast."""
    test = pd.read_csv(root.parent / "1_midterm" / "data" / "raw" / "orders_test.csv")
    audited = pd.read_csv(root / "final" / "submission_final.csv")
    if not audited["Id"].equals(test["Id"]):
        raise ValueError("the audited forecast is not in test-file order")
    is_open = test["IsOpen"].eq(1).to_numpy()
    open_keys = pd.MultiIndex.from_arrays([test.loc[is_open, "HubID"], test.loc[is_open, "Date"].str.slice(0, 10)])
    folder, means, worst = root / "final_b50", {}, 0.0
    for kind in ("lgb", "net"):
        inputs = load_arrays(folder / "inputs" / f"{kind}_inputs.npz")
        order = pd.MultiIndex.from_arrays([inputs["store"], inputs["date"]]).get_indexer(open_keys)
        if len(inputs["store"]) != len(open_keys) or (order < 0).any():
            raise ValueError(f"{kind}: the saved inputs do not cover exactly the open rows")
        logs = member_logs(kind, inputs, folder / "models")
        for m, values in logs.items():
            saved = np.log1p(np.load(folder / "member_forecasts" / f"r1_{kind}_{m}.npy"))
            worst = max(worst, float(np.abs(values - saved).max()))
        means[kind] = np.mean(list(logs.values()), axis=0)[order]
    r1_log = (1.0 - NET_WEIGHT) * means["lgb"] + NET_WEIGHT * means["net"]
    volume = blend(audited["OrderVolume"].to_numpy(float), r1_log, is_open)
    return pd.DataFrame({"Id": test["Id"], "OrderVolume": volume}), worst


def main(argv: list[str]) -> int:
    table, worst = b50_forecast()
    saved = pd.read_csv(ROOT / "final_b50" / "submission_b50.csv")
    diff = float(np.abs(np.log1p(table["OrderVolume"]) - np.log1p(saved["OrderVolume"])).max())
    same_ids = table["Id"].equals(saved["Id"])
    print(f"12 R1 models: largest log difference from their saved forecasts {worst:.1e}")
    print(f"rows {len(table)}, same Id order as final_b50/submission_b50.csv: {same_ids}, "
          f"largest log difference {diff:.1e}")
    if argv:
        table.to_csv(argv[0], index=False)
        print("wrote", argv[0])
    return 0 if same_ids and max(diff, worst) < TOLERANCE else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
