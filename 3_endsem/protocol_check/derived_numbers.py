"""Numbers quoted in the report and slides for the like-for-like B50 comparison (writes derived_numbers.json)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def main() -> None:
    import sys
    sys.path.insert(0, str(HERE))
    from combine import build  # rebuilds the per-row frame from the dry-run outputs

    t = pd.read_csv(HERE / "prodprotocol_fold_scores.csv")
    allr = t[t.rows == "all_rows"].set_index("fold")
    ordi = t[t.rows == "ordinary_days"].set_index("fold")
    out = {
        "five_fold_mean_all_rows": {m: round(float(allr[m].mean()), 5) for m in ("audited_prod", "r1", "b50_prod")},
        "fold2_ordinary_r1_minus_audited_prod": round(float(ordi.loc[2, "r1"] - ordi.loc[2, "audited_prod"]), 5),
        "fold4_all_rows": {m: round(float(allr.loc[4, m]), 4) for m in ("audited_prod", "r1", "b50_prod")},
    }
    try:
        df = build()
        f2 = df[df.fold.eq(2)]
        z, a, r = (np.log1p(f2[c].to_numpy(float)) for c in ("actual", "audited_prod", "r1"))
        mean_member = float(np.mean(((a - z) ** 2 + (r - z) ** 2) / 2))
        disagreement = float(np.mean((a - r) ** 2) / 4)
        out["fold2_blend_identity"] = {"mean_member_mse": round(mean_member, 10), "disagreement_term": round(disagreement, 10),
                                       "b50_mse": round(mean_member - disagreement, 10),
                                       "b50_rmsle": round(float(np.sqrt(mean_member - disagreement)), 4)}
    except FileNotFoundError as exc:  # dry-run predictions live outside the repo (see PLAN.md)
        out["fold2_blend_identity"] = f"needs the dry-run outputs: {exc}"
    (HERE / "derived_numbers.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
