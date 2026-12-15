"""Resolves the OpenML dataset IDs of the Inria tabular benchmark (Grinsztajn et al., 2022) by
dataset name and adds them to `data/links.csv`. Needs internet access.

    uv run python -m src.scripts.resolve_openml_ids --list
    uv run python -m src.scripts.resolve_openml_ids --write

The benchmark lives in four OpenML suites (334 / 337: classification with categorical /
numerical features; 335 / 336: regression with categorical / numerical features). A dataset
contained in both a categorical and a numerical suite is taken from the categorical one,
matching the choices of the first 12 datasets (e.g. electricity 44156, covertype 44159).
"""

import argparse
import json
import re
import urllib.request
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
API = "https://www.openml.org/api/v1/json"
# Searched in this order: categorical suites first.
SUITES = {334: "classification", 335: "regression", 337: "classification", 336: "regression"}

# Run name used in this project -> (OpenML dataset name, task).
WANTED = {
    "electricity": ("electricity", "classification"),
    "credit": ("credit", "classification"),
    "default-of-credit-card-clients": ("default-of-credit-card-clients", "classification"),
    "covertype": ("covertype", "classification"),
    "pol": ("pol", "classification"),
    "MiniBooNE": ("MiniBooNE", "classification"),
    "eye_movements": ("eye_movements", "classification"),
    "MagicTelescope": ("MagicTelescope", "classification"),
    "bank-marketing": ("bank-marketing", "classification"),
    "jannis": ("jannis", "classification"),
    "Higgs": ("Higgs", "classification"),
    "compass": ("compass", "classification"),
    "california": ("california", "regression"),
    "house_16H": ("house_16H", "regression"),
    "diamonds": ("diamonds", "regression"),
    "elevators": ("elevators", "regression"),
    "Ailerons": ("Ailerons", "regression"),
    "Bike_Sharing_Demand": ("Bike_Sharing_Demand", "regression"),
    "abalone": ("abalone", "regression"),
    "cpu_act": ("cpu_act", "regression"),
    "Brazilian_houses": ("Brazilian_houses", "regression"),
    "house_sales": ("house_sales", "regression"),
    "MiamiHousing2016": ("MiamiHousing2016", "regression"),
    "superconduct": ("superconduct", "regression"),
}


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=60) as response:
        return json.load(response)


def normalize(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def suite_datasets() -> pd.DataFrame:
    rows = []
    for suite, task in SUITES.items():
        ids = get_json(f"{API}/study/{suite}")["study"]["data"]["data_id"]
        listing = get_json(f"{API}/data/list/data_id/{','.join(map(str, ids))}")
        for d in listing["data"]["dataset"]:
            quality = {q["name"]: q["value"] for q in d.get("quality", [])}
            rows.append(
                {
                    "suite": suite,
                    "task": task,
                    "id": int(d["did"]),
                    "name": d["name"],
                    "n": int(float(quality.get("NumberOfInstances", 0))),
                    "n_features": int(float(quality.get("NumberOfFeatures", 0))) - 1,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--list", action="store_true", help="print every suite dataset")
    parser.add_argument("--write", action="store_true", help="add missing ids to links.csv")
    parser.add_argument("--links", default=str(PROJECT_ROOT / "data" / "links.csv"))
    args = parser.parse_args()

    table = suite_datasets()
    if args.list:
        print(table.sort_values(["suite", "name"]).to_string(index=False))

    links_path = Path(args.links)
    links = pd.read_csv(links_path, skipinitialspace=True)
    known = dict(zip(links["dataset_name"], links["link"], strict=True))
    resolved = []
    for run_name, (openml_name, task) in WANTED.items():
        match = table[
            (table["name"].map(normalize) == normalize(openml_name)) & (table["task"] == task)
        ]
        if match.empty:
            status = f"KEEP existing {known[run_name]}" if run_name in known else "NOT FOUND"
            print(f"{run_name:32s} not in the {task} suites  [{status}]")
            continue
        row = match.iloc[0]  # categorical suite first (SUITES order)
        link = f"https://www.openml.org/d/{row['id']}"
        status = "new"
        if run_name in known:
            status = "same" if known[run_name] == link else f"KEEP existing {known[run_name]}"
        resolved.append((run_name, link))
        print(
            f"{run_name:32s} {row['name']:32s} id {row['id']:6d} suite {row['suite']} "
            f"{row['task']:14s} n={row['n']:6d} features={row['n_features']:3d}  [{status}]"
        )
    if args.write:
        new = [(n, link) for n, link in resolved if n not in known]
        if new:
            with links_path.open("a", encoding="utf-8") as f:
                for name, link in new:
                    f.write(f"{name},{link}\n")
        print(f"added {len(new)} datasets to {links_path}")


if __name__ == "__main__":
    main()
