"""Write the provided DSC10 files in the column format the Rossmann recipe reads, once per arm.

R1 gets one dummy state and constant weather. R2 gets the real state and weather files (hindsight).
Only `orders_train.csv` and `hub_metadata.csv` are read for sales and store details. No Rossmann sales file is read.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd

LAST_DATE = pd.Timestamp("2015-06-19")
TRAIN_ROWS = 970379
HUBS = 1115
EXTERNAL_FILES = ("store_states.csv", "state_names.csv", "weather.csv", "summer_holidays.csv")
DUMMY_STATE, DUMMY_STATE_NAME = "XX", "AllHubs"

ORDER_COLUMNS = {"HubID": "Store", "Weekday": "DayOfWeek", "Date": "Date", "OrderVolume": "Sales",
                 "AppSessions": "Customers", "IsOpen": "Open", "PromoActive": "Promo",
                 "RegionalHoliday": "StateHoliday", "SchoolClosureFlag": "SchoolHoliday"}
STORE_COLUMNS = {"HubID": "Store", "HubFormat": "StoreType", "AssortmentTier": "Assortment",
                 "CompetitorDistance": "CompetitionDistance", "CompetitorOpenSinceMonth": "CompetitionOpenSinceMonth",
                 "CompetitorOpenSinceYear": "CompetitionOpenSinceYear", "LoyaltyProgram": "Promo2",
                 "LoyaltyProgramSinceWeek": "Promo2SinceWeek", "LoyaltyProgramSinceYear": "Promo2SinceYear",
                 "LoyaltyProgramInterval": "PromoInterval"}
HOLIDAYS = {0: "0", 1: "a", 2: "b", 3: "c"}
STORE_TYPES = {1: "a", 2: "b", 3: "c", 4: "d"}
ASSORTMENTS = {1: "a", 2: "b", 3: "c"}


def recode(values: pd.Series, codes: dict[int, str]) -> pd.Series:
    result = values.map(codes)
    if result.isna().any():
        raise ValueError(f"{values.name}: unknown code in {sorted(values.unique())}")
    return result


def convert_orders(path: Path) -> pd.DataFrame:
    orders = pd.read_csv(path, parse_dates=["Date"])
    if list(orders.columns) != list(ORDER_COLUMNS):
        raise ValueError(f"unexpected order columns: {list(orders.columns)}")
    if len(orders) != TRAIN_ROWS or orders["Date"].max() != LAST_DATE or orders.duplicated(["HubID", "Date"]).any():
        raise ValueError("orders_train.csv is not the expected file (rows, last date or duplicates)")
    renamed = orders.rename(columns=ORDER_COLUMNS)
    return renamed.assign(StateHoliday=recode(renamed["StateHoliday"], HOLIDAYS))


def convert_stores(path: Path) -> pd.DataFrame:
    hubs = pd.read_csv(path)
    if list(hubs.columns) != list(STORE_COLUMNS) or len(hubs) != HUBS or hubs["HubID"].duplicated().any():
        raise ValueError("hub_metadata.csv is not the expected file")
    renamed = hubs.rename(columns=STORE_COLUMNS)
    return renamed.assign(StoreType=recode(renamed["StoreType"], STORE_TYPES),
                          Assortment=recode(renamed["Assortment"], ASSORTMENTS))


def dummy_external(stores: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """One state for every store, the same weather every day and one placeholder summer holiday."""
    dates = pd.date_range("2013-01-01", "2015-12-31")
    years = [2013, 2014, 2015]
    return {
        "store_states.csv": pd.DataFrame({"Store": stores["Store"], "State": DUMMY_STATE}),
        "state_names.csv": pd.DataFrame({"StateName": [DUMMY_STATE_NAME], "State": [DUMMY_STATE]}),
        "weather.csv": pd.DataFrame({
            "file": DUMMY_STATE_NAME, "Date": dates, "Max_TemperatureC": 10, "Mean_TemperatureC": 10,
            "Min_TemperatureC": 10, "Mean_Humidity": 50, "Max_Wind_SpeedKm_h": 10, "Precipitationmm": 0,
            "CloudCover": 4, "Events": "Clear"}),
        "summer_holidays.csv": pd.DataFrame({
            "State": DUMMY_STATE, "Year": years, "Start": [f"{y}-07-01" for y in years],
            "End": [f"{y}-08-15" for y in years]}),
    }


def write_arm(folder: Path, orders: pd.DataFrame, stores: pd.DataFrame, real_external: Path | None) -> None:
    (folder / "data").mkdir(parents=True)
    (folder / "external").mkdir()
    orders.to_csv(folder / "data" / "train.csv", index=False)
    stores.to_csv(folder / "data" / "store.csv", index=False)
    if real_external is None:
        for name, table in dummy_external(stores).items():
            table.to_csv(folder / "external" / name, index=False)
    else:
        for name in EXTERNAL_FILES:
            shutil.copyfile(real_external / name, folder / "external" / name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, required=True, help="folder with orders_train.csv and hub_metadata.csv")
    parser.add_argument("--external", type=Path, required=True, help="folder with the real state and weather files (R2)")
    parser.add_argument("--out", type=Path, required=True, help="new folder for the arms; must not exist")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"{args.out} already exists")
    orders, stores = convert_orders(args.raw / "orders_train.csv"), convert_stores(args.raw / "hub_metadata.csv")
    if set(orders["Store"]) != set(stores["Store"]):
        raise ValueError("orders and store details cover different stores")
    write_arm(args.out / "R1", orders, stores, None)
    write_arm(args.out / "R2", orders, stores, args.external)
    print(f"converted {len(orders)} rows up to {orders['Date'].max().date()}; arms R1 and R2 are ready", flush=True)


if __name__ == "__main__":
    main()
