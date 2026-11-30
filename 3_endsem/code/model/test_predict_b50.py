"""predict_b50 must rebuild the saved B50 forecast, and its blend must follow the stated formula (run with pytest)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_b50 import ROOT, TOLERANCE, b50_forecast, blend  # noqa: E402


def test_blend_is_an_equal_log_mean_and_closed_rows_are_zero() -> None:
    audited, is_open = np.array([5000.0, 0.0, 800.0]), np.array([True, False, True])
    out = blend(audited, np.log1p(np.array([5400.0, 800.0])), is_open)
    assert np.isclose(out[0], np.sqrt(5001.0 * 5401.0) - 1.0)
    assert out[1] == 0.0 and np.isclose(out[2], 800.0)


def test_saved_models_rebuild_the_b50_file() -> None:
    folder = ROOT / "final_b50"
    if not (folder / "submission_b50.csv").exists():
        pytest.skip("B50 files not present")
    table, worst = b50_forecast()
    saved = pd.read_csv(folder / "submission_b50.csv")
    assert table["Id"].equals(saved["Id"]) and worst < TOLERANCE
    assert np.abs(np.log1p(table["OrderVolume"]) - np.log1p(saved["OrderVolume"])).max() < TOLERANCE
    assert json.loads((folder / "b50_manifest.json").read_text())["PASS"] is True
