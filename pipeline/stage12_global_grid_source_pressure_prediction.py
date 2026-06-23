#!/usr/bin/env python3
import json
import os
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin


BASE = Path(os.environ.get("BASE", str(Path.home() / "PFAS_Global_Risk_Atlas_data")))
GRID = Path(os.environ.get(
    "PFAS_SOURCE_GRID_INPUT",
    str(BASE / "features" / "source_pressure" / "global_grid_1deg_source_pressure.csv.gz"),
))
OUT = Path(os.environ.get("PFAS_SOURCE_GRID_OUT", str(BASE / "features" / "global_grid")))
MAPS = Path(os.environ.get("PFAS_SOURCE_GRID_MAPS", str(BASE / "features" / "maps")))
REPORTS = BASE / "reports"
MODELS = Path(os.environ.get("PFAS_SOURCE_GRID_MODELS", str(BASE / "models" / "source_pressure")))
MODEL_FILENAME_TEMPLATE = os.environ.get("PFAS_SOURCE_GRID_MODEL_FILENAME_TEMPLATE", "{target}_source_pressure_hgb.joblib")
SCENARIO_FILENAME = os.environ.get(
    "PFAS_SOURCE_GRID_SCENARIO_PREDICTIONS",
    "global_grid_1deg_source_pressure_scenario_screening_probabilities.csv.gz",
)
MAX_SCREENING_PROBABILITY_FILENAME = os.environ.get(
    "PFAS_SOURCE_GRID_MAX_SCREENING_PROBABILITY",
    "global_grid_1deg_source_pressure_max_screening_probability.csv.gz",
)
TOP_CANDIDATES_FILENAME = os.environ.get(
    "PFAS_SOURCE_GRID_TOP_CANDIDATES",
    "top_global_grid_1deg_source_pressure_4ngL_candidates.csv",
)
MAP_FILENAME_TEMPLATE = os.environ.get(
    "PFAS_SOURCE_GRID_MAP_TEMPLATE",
    "global_grid_1deg_source_pressure_max_screening_probability_{target}.tif",
)
REPORT_FILENAME = os.environ.get(
    "PFAS_SOURCE_GRID_REPORT",
    "global_grid_source_pressure_screening_summary.json",
)
DONE_FILENAME = os.environ.get(
    "PFAS_SOURCE_GRID_DONE",
    "stage12_global_grid_source_pressure_screening.done",
)

RES_DEG = float(os.environ.get("PFAS_GLOBAL_GRID_RES_DEG", "1.0"))
YEAR = os.environ.get("PFAS_GLOBAL_GRID_YEAR", "2025")
NODATA = -9999.0
TARGETS = ["detection", "exceedance_4ngL", "exceedance_10ngL", "exceedance_70ngL"]

SCENARIOS = [
    ("surface_river_pfoa", "gemstat_gfqa_pfas", "River station", "PFOA"),
    ("surface_river_pfos", "gemstat_gfqa_pfas", "River station", "PFOS"),
    ("surface_river_pfhxs", "gemstat_gfqa_pfas", "River station", "PFHxS"),
    ("surface_river_pfna", "gemstat_gfqa_pfas", "River station", "PFNA"),
    ("groundwater_pfoa", "gemstat_gfqa_pfas", "Groundwater station", "PFOA"),
    ("groundwater_pfos", "gemstat_gfqa_pfas", "Groundwater station", "PFOS"),
    ("drinking_gw_pfoa", "ucmr5", "drinking water / GW", "PFOA"),
    ("drinking_gw_pfos", "ucmr5", "drinking water / GW", "PFOS"),
    ("drinking_gw_pfhxs", "ucmr5", "drinking water / GW", "PFHxS"),
    ("drinking_gw_pfna", "ucmr5", "drinking water / GW", "PFNA"),
    ("drinking_sw_pfoa", "ucmr5", "drinking water / SW", "PFOA"),
    ("drinking_sw_pfos", "ucmr5", "drinking water / SW", "PFOS"),
]


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def add_engineered(df, scenario):
    scenario_id, source, matrix, analyte = scenario
    out = df.copy()
    out["scenario_id"] = scenario_id
    out["source"] = source
    out["station_id"] = out["grid_id"]
    out["country"] = "unknown"
    out["state_region"] = "unknown"
    out["sample_year"] = YEAR
    out["matrix"] = matrix
    out["analyte_name"] = analyte
    out["n_records"] = 1
    out["n_with_value_ng_l"] = 1
    out["target_detected"] = 0
    out["target_exceed_4ngL"] = 0
    out["target_exceed_10ngL"] = 0
    out["target_exceed_70ngL"] = 0

    out["lat_num"] = numeric(out["lat"])
    out["lon_num"] = numeric(out["lon"])
    out["year_num"] = float(YEAR)
    out["year_missing"] = 0.0
    out["log_n_records"] = np.log1p(numeric(out["n_records"]))
    out["decade_cat"] = "%ds" % (int(YEAR) // 10 * 10)
    for out_col, src_col in [
        ("source_cat", "source"),
        ("matrix_cat", "matrix"),
        ("analyte_cat", "analyte_name"),
        ("country_cat", "country"),
        ("state_region_cat", "state_region"),
    ]:
        out[out_col] = out[src_col].fillna("unknown").astype(str).str.lower().str.slice(0, 120)
    out["matrix_analyte_cat"] = out["matrix_cat"] + "|" + out["analyte_cat"]
    out["country_analyte_cat"] = out["country_cat"] + "|" + out["analyte_cat"]
    for out_col, src_col in [
        ("copernicus_lc_class_cat", "copernicus_lc_class_2019"),
        ("esa_worldcover_2021_class_cat", "esa_worldcover_2021_class"),
        ("ghsl_smod_2020_cat", "ghsl_smod_2020"),
    ]:
        vals = numeric(out.get(src_col)).round().astype("Int64").astype(str)
        out[out_col] = vals.replace("<NA>", "unknown")
    return out


def model_matrix(df, bundle):
    numeric_cols = bundle["numeric"]
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = np.nan
    num = df[numeric_cols].copy()
    num = num.fillna(bundle["medians"])
    cat_cols = bundle["categorical"]
    cat = pd.DataFrame(index=df.index)
    for col in cat_cols:
        keep = set(bundle["maps"][col])
        vals = df[col].fillna("unknown").astype(str)
        cat[col] = vals.where(vals.isin(keep), "__other__")
    xcat = bundle["encoder"].transform(cat[cat_cols])
    xcat = np.where(xcat < 0, 0, xcat)
    return np.hstack([num.to_numpy(dtype=np.float64), xcat])


def write_geotiff(path, values, nlat, nlon, grid_df):
    arr = np.full((nlat, nlon), NODATA, dtype=np.float32)
    valid = np.isfinite(values)
    rows = grid_df.loc[valid, "row"].to_numpy(dtype=int)
    cols = grid_df.loc[valid, "col"].to_numpy(dtype=int)
    arr[rows, cols] = values[valid].astype(np.float32)
    transform = from_origin(-180.0, 90.0, RES_DEG, RES_DEG)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=nlat,
        width=nlon,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=transform,
        nodata=NODATA,
        compress="deflate",
    ) as dst:
        dst.write(arr, 1)


def main():
    if not GRID.exists():
        raise SystemExit("missing source-pressure grid: %s" % GRID)
    OUT.mkdir(parents=True, exist_ok=True)
    MAPS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    grid = pd.read_csv(GRID, compression="gzip", dtype=str)
    grid["row"] = numeric(grid["row"]).astype(int)
    grid["col"] = numeric(grid["col"]).astype(int)
    nlat = int(grid["row"].max()) + 1
    nlon = int(grid["col"].max()) + 1
    if "land_like" not in grid.columns:
        grid["land_like"] = True
    land_like = grid["land_like"].astype(str).str.lower().isin(["true", "1", "yes"])

    bundles = {target: joblib.load(MODELS / MODEL_FILENAME_TEMPLATE.format(target=target)) for target in TARGETS}
    scenario_parts = []
    max_table = grid[["grid_id", "row", "col", "lat", "lon", "land_like"]].copy()
    for target in TARGETS:
        max_table["max_p_" + target] = np.nan
        max_table["max_scenario_" + target] = ""

    for scenario in SCENARIOS:
        print("stage12 predict", scenario[0], datetime.now().isoformat(timespec="seconds"), flush=True)
        sdf = add_engineered(grid, scenario)
        pred = sdf[["grid_id", "row", "col", "lat", "lon", "land_like", "scenario_id", "source", "matrix", "analyte_name"]].copy()
        for target, bundle in bundles.items():
            x = model_matrix(sdf, bundle)
            p = bundle["model"].predict_proba(x)[:, 1]
            col = "p_" + target
            pred[col] = p
            max_col = "max_p_" + target
            scen_col = "max_scenario_" + target
            current = max_table[max_col].to_numpy(dtype=float)
            improve = ~np.isfinite(current) | (p > current)
            max_table.loc[improve, max_col] = p[improve]
            max_table.loc[improve, scen_col] = scenario[0]
        scenario_parts.append(pred)

    scenario_df = pd.concat(scenario_parts, ignore_index=True)
    scen_path = OUT / SCENARIO_FILENAME
    scenario_df.to_csv(scen_path, index=False, compression="gzip")
    max_path = OUT / MAX_SCREENING_PROBABILITY_FILENAME
    max_table.to_csv(max_path, index=False, compression="gzip")
    top_path = OUT / TOP_CANDIDATES_FILENAME
    max_table.sort_values("max_p_exceedance_4ngL", ascending=False).head(2000).to_csv(top_path, index=False)

    map_paths = {}
    for target in TARGETS:
        path = MAPS / MAP_FILENAME_TEMPLATE.format(target=target)
        values = max_table["max_p_" + target].to_numpy(dtype=float)
        values[~land_like.to_numpy(dtype=bool)] = np.nan
        write_geotiff(path, values, nlat, nlon, max_table)
        map_paths[target] = str(path)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_grid": str(GRID),
        "resolution_degrees": RES_DEG,
        "grid_cells": int(len(grid)),
        "land_like_cells": int(land_like.sum()),
        "scenarios": [
            {"scenario_id": s[0], "source": s[1], "matrix": s[2], "analyte_name": s[3]}
            for s in SCENARIOS
        ],
        "scenario_prediction_rows": int(len(scenario_df)),
        "screening_probability_quantiles_land_like": {
            target: {
                str(q): float(np.nanquantile(max_table.loc[land_like, "max_p_" + target], q))
                for q in [0.5, 0.75, 0.9, 0.95, 0.99]
            }
            for target in TARGETS
        },
        "outputs": {
            "scenario_screening_probabilities": str(scen_path),
            "max_screening_probability_table": str(max_path),
            "top_4ngL_candidates": str(top_path),
            "maps": map_paths,
        },
    }
    (REPORTS / REPORT_FILENAME).write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (REPORTS / DONE_FILENAME).write_text(
        datetime.now().isoformat(timespec="seconds") + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
