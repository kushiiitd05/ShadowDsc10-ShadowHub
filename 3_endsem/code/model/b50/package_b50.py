"""Retrain R1 for the test window, save its 12 models, and check that the saved files rebuild its forecasts.

(Exploratory code since 6-9 Dec 2026: R1 and B50 are not the submitted model; the final model is the audited blend in final/.
Comment-only change.)

The recipe is unchanged: extend.py's `final` mode, best.py and recipe/. This script only records each fitted model.
Network weights are saved as NumPy arrays, so rebuilding the forecast does not need PyTorch.

Check set before this retrain: the new B50 must differ from the B50 built on 30 Nov by an RMS log difference of at most
0.0050 on open rows. That is about a quarter of the 0.019 gap between two seeds of the frozen recipe. If it fails, stop.
No test-window sales are read, and nothing is uploaded.
Steps: trees (LightGBM environment), nets (PyTorch environment), check (either one; NumPy and LightGBM only).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd

import best
import extend

HERE = Path(__file__).resolve().parent
OUT = HERE / "final_b50"
FOLD = "test"
LIMIT = 0.0050
REBUILD_TOLERANCE = 1e-4
OPEN_ROWS = 40282
SAVE_AFTER = "    model.eval()\n"
SAVE_CALL = "    model.eval()\n    SAVE_NETWORK(model, low, high, net)\n"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_path(kind: str, member: int) -> Path:
    return OUT / "models" / (f"r1_lgb_{member}.txt.gz" if kind == "lgb" else f"r1_net_{member}.npz")


def forecast_path(kind: str, member: int) -> Path:
    return OUT / "member_forecasts" / f"r1_{kind}_{member}.npy"


def prepare_folders() -> None:
    for name in ("models", "member_forecasts", "inputs"):
        (OUT / name).mkdir(parents=True, exist_ok=True)


def run_trees(threads: int) -> None:
    """Fit with the recipe's own function; record each estimator as it is fitted."""
    import lightgbm as lgb

    best.use_arm(extend.ARM)
    origin = pd.Timestamp(best.FOLDS[FOLD])
    raw = best.r3.load_raw()
    features = best.feature_names(best.r3.make_context(raw))
    blocks = best.tables_folder(extend.ARM, "blocks")
    origins = best.r3.training_origins(best.FOLDS[FOLD], best.OFFSETS)
    train = best.add_extras(best.r4.training_rows(blocks, best.FOLDS[FOLD], best.DENSE), extend.ARM, origins)
    if train["Date"].max() > origin:
        raise ValueError("a training target is later than the forecast origin")
    hold = best.add_extras(best.r3.load_blocks(blocks, [origin]), extend.ARM, [origin])
    best.check_hold(hold, raw, origin)
    hold = hold.sort_values(best.r3.KEYS).reset_index(drop=True)
    np.savez_compressed(OUT / "inputs" / "lgb_inputs.npz", x=hold[features].to_numpy("float32"),
                        store=hold["Store"].to_numpy("int32"), date=hold["Date"].dt.strftime("%Y-%m-%d").to_numpy("U10"),
                        features=np.array(features))
    target = np.log1p(train["Sales"].to_numpy(float))
    print(f"{len(train)} training rows, {len(hold)} forecast rows, {len(features)} features", flush=True)
    original = lgb.LGBMRegressor.fit
    fitted: list[lgb.LGBMRegressor] = []

    def recording_fit(self: lgb.LGBMRegressor, *args: object, **kwargs: object) -> lgb.LGBMRegressor:
        result = original(self, *args, **kwargs)
        fitted.append(self)
        return result

    lgb.LGBMRegressor.fit = recording_fit
    try:
        for member in best.MEMBERS:
            pred = best.r6.fit_lgb(train, hold, features, target, None, member, threads, best.r6.LGB_TREES,
                                   best.r6.COLSAMPLE)
            text = fitted.pop().booster_.model_to_string().encode()
            model_path("lgb", member).write_bytes(gzip.compress(text, compresslevel=9, mtime=0))
            np.save(forecast_path("lgb", member), np.clip(np.expm1(pred), 0.0, None))
            print(f"LightGBM {member} saved", flush=True)
    finally:
        lgb.LGBMRegressor.fit = original


def run_nets(device: str) -> None:
    """Use best.py's changed training function, plus one line that saves the trained network."""
    best.use_arm(extend.ARM)
    base = best.network_function
    original_source = inspect.getsource(best.r7.train_and_predict)
    if original_source.count(SAVE_AFTER) != 1:
        raise ValueError("expected exactly one place to save the network")
    base()  # check best.py's three changes before applying them below
    source = original_source.replace(SAVE_AFTER, SAVE_CALL)
    for old, new in best.NETWORK_CHANGES:
        if source.count(old) != 1:
            raise ValueError(f"expected exactly one: {old}")
        source = source.replace(old, new)

    def save_network(model: object, low: float, high: float, member: int) -> None:
        state = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
        np.savez_compressed(model_path("net", member), low=low, high=high, **state)

    namespace = {**vars(best.r7), "SAVE_NETWORK": save_network}
    exec(compile(source, "round7_for_dsc10_saving", "exec"), namespace)  # our own reviewed source
    raw, refs = best.r7.load_raw(), best.load_references()
    origin = pd.Timestamp(best.FOLDS[FOLD])
    table = best.network_table(raw, refs, origin)
    hold = table.keys[table.is_hold].reset_index(drop=True)
    best.check_hold(hold, raw, origin)
    if table.keys["Date"][table.is_train].max() > origin:
        raise ValueError("a training target is later than the forecast origin")
    np.savez_compressed(OUT / "inputs" / "net_inputs.npz", cats=table.cats[table.is_hold].astype("int16"),
                        nums=table.nums[table.is_hold], store=hold["Store"].to_numpy("int32"),
                        date=hold["Date"].dt.strftime("%Y-%m-%d").to_numpy("U10"))
    for member in best.MEMBERS:
        pred = namespace["train_and_predict"](table.cats, table.nums, table.sales, table.is_train, table.is_hold,
                                              member, best.r7.EPOCHS, device)
        np.save(forecast_path("net", member), np.clip(pred, 0.0, None))
        print(f"network {member} saved", flush=True)


def network_forward(weights: dict[str, np.ndarray], cats: np.ndarray, nums: np.ndarray) -> np.ndarray:
    """Round 7's network in evaluation mode (no dropout), written in NumPy."""
    def linear(name: str, x: np.ndarray) -> np.ndarray:
        return x @ weights[f"{name}.weight"].T + weights[f"{name}.bias"]

    x = np.concatenate([*(weights[f"embeddings.{i}.weight"][cats[:, i]] for i in range(cats.shape[1])), nums], axis=1)
    for block in ("body.1", "body.2"):
        x = np.maximum(x + linear(f"{block}.contract", np.maximum(linear(f"{block}.expand", x), 0.0)), 0.0)
    scaled = 1.0 / (1.0 + np.exp(-linear("body.3", x)[:, 0].astype(float)))
    low, high = float(weights["low"]), float(weights["high"])
    return np.clip(np.expm1(scaled * (high - low) + low), 0.0, None)


def rebuild(kind: str, member: int, inputs: dict[str, np.ndarray]) -> np.ndarray:
    if kind == "lgb":
        import lightgbm as lgb

        booster = lgb.Booster(model_str=gzip.decompress(model_path(kind, member).read_bytes()).decode())
        return np.clip(np.expm1(booster.predict(inputs["x"])), 0.0, None)
    with np.load(model_path(kind, member)) as saved:
        weights = {name: saved[name] for name in saved.files}
    return network_forward(weights, inputs["cats"], inputs["nums"])


def check(previous: Path, test_csv: Path, frozen_csv: Path) -> None:
    test, frozen, old = pd.read_csv(test_csv), pd.read_csv(frozen_csv), pd.read_csv(previous)
    if not (frozen["Id"].equals(test["Id"]) and old["Id"].equals(test["Id"])):
        raise ValueError("a forecast is not in test-file order")
    is_open = test["IsOpen"].eq(1).to_numpy()
    open_keys = pd.MultiIndex.from_arrays([test.loc[is_open, "HubID"], test.loc[is_open, "Date"].str.slice(0, 10)])
    logs, worst = {}, 0.0
    for kind, name in (("lgb", "lgb_inputs"), ("net", "net_inputs")):
        with np.load(OUT / "inputs" / f"{name}.npz") as saved:
            inputs = {key: saved[key] for key in saved.files}
        keys = pd.MultiIndex.from_arrays([inputs["store"], inputs["date"]])
        order = keys.get_indexer(open_keys)
        if len(keys) != OPEN_ROWS or len(open_keys) != OPEN_ROWS or (order < 0).any():
            raise ValueError(f"{name}: the saved rows are not exactly the open test rows")
        members = []
        for member in best.MEMBERS:
            rebuilt = np.log1p(rebuild(kind, member, inputs))
            worst = max(worst, float(np.abs(rebuilt - np.log1p(np.load(forecast_path(kind, member)))).max()))
            members.append(rebuilt[order])
        logs[kind] = np.mean(members, axis=0)
    r1 = 0.7 * logs["lgb"] + 0.3 * logs["net"]
    b50 = np.zeros(len(test))
    b50[is_open] = np.expm1(0.5 * r1 + 0.5 * np.log1p(frozen["OrderVolume"].to_numpy(float)[is_open]))
    gap = float(np.sqrt(np.mean(np.square(np.log1p(b50[is_open])
                                          - np.log1p(old["OrderVolume"].to_numpy(float)[is_open])))))
    valid = bool(np.isfinite(b50).all() and (b50[is_open] > 0).all() and (b50[~is_open] == 0).all())
    passed = valid and gap <= LIMIT and worst <= REBUILD_TOLERANCE
    result = {"rms_log_difference_from_30_nov_b50": gap, "limit": LIMIT,
              "largest_log_difference_rebuilding_a_model": worst, "rebuild_tolerance": REBUILD_TOLERANCE,
              "valid_forecast": valid, "PASS": passed}
    if passed:
        path = OUT / "submission_b50.csv"
        pd.DataFrame({"Id": test["Id"], "OrderVolume": b50}).to_csv(path, index=False)
        result = {**result, "files": {str(p.relative_to(OUT)): sha256(p) for p in sorted(OUT.rglob("*"))
                                      if p.is_file() and p.name != "b50_manifest.json"}}
    (OUT / "b50_manifest.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "files"}, indent=1), flush=True)
    if not passed:
        raise SystemExit("B50 RETRAIN CHECK FAILED")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("trees", "nets", "check"))
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--device", default="cuda:0")
    for name in ("previous", "test", "frozen"):
        parser.add_argument(f"--{name}", type=Path)
    args = parser.parse_args()
    extend.configure("final")
    prepare_folders()
    if args.step == "trees":
        run_trees(args.threads)
    elif args.step == "nets":
        run_nets(args.device)
    elif None in (args.previous, args.test, args.frozen):
        parser.error("check needs --previous, --test and --frozen")
    else:
        check(args.previous, args.test, args.frozen)
    print(f"package {args.step} COMPLETE", flush=True)


if __name__ == "__main__":
    main()
