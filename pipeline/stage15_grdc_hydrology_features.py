#!/usr/bin/env python3
"""Attach nearest-GRDC daily-flow summary features to model tables."""

from __future__ import annotations

import json
import math
import os
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


BASE = Path(os.environ.get("BASE", str(Path.home() / "PFAS_Global_Risk_Atlas_data")))
HYDRO = BASE / "features" / "hydrology" / "grdc_wiski_daily_flow_summary.csv.gz"
SOURCE_FEATURES = BASE / "features" / "source_pressure" / "source_pressure_feature_columns.json"
SITE = BASE / "features" / "source_pressure" / "site_year_analyte_source_pressure.csv.gz"
GRID = BASE / "features" / "source_pressure" / "global_grid_1deg_source_pressure.csv.gz"
OUT = BASE / "features" / "hydrology"
REPORTS = BASE / "reports"

EARTH_RADIUS_KM = 6371.0088

HYDRO_NUMERIC = OrderedDict(
    [
        ("daily_obs_count", "hydro_grdc_daily_obs_count"),
        ("daily_years_observed", "hydro_grdc_daily_years_observed"),
        ("daily_record_span_years", "hydro_grdc_daily_record_span_years"),
        ("query_completeness_ratio", "hydro_grdc_query_completeness_ratio"),
        ("q_mean_m3s", "hydro_grdc_q_mean_m3s"),
        ("q_sd_m3s", "hydro_grdc_q_sd_m3s"),
        ("q_cv", "hydro_grdc_q_cv"),
        ("q_log1p_mean", "hydro_grdc_q_log1p_mean"),
        ("q_min_m3s", "hydro_grdc_q_min_m3s"),
        ("q_p05_m3s", "hydro_grdc_q_p05_m3s"),
        ("q_p10_m3s", "hydro_grdc_q_p10_m3s"),
        ("q_p25_m3s", "hydro_grdc_q_p25_m3s"),
        ("q_median_m3s", "hydro_grdc_q_median_m3s"),
        ("q_p75_m3s", "hydro_grdc_q_p75_m3s"),
        ("q_p90_m3s", "hydro_grdc_q_p90_m3s"),
        ("q_p95_m3s", "hydro_grdc_q_p95_m3s"),
        ("q_max_m3s", "hydro_grdc_q_max_m3s"),
        ("q_monthly_seasonality_amplitude_m3s", "hydro_grdc_q_monthly_seasonality_amplitude_m3s"),
        ("q_monthly_seasonality_ratio", "hydro_grdc_q_monthly_seasonality_ratio"),
        ("catchment_area_km2", "hydro_grdc_catchment_area_km2"),
        ("station_elevation_m", "hydro_grdc_station_elevation_m"),
    ]
)
for month in range(1, 13):
    HYDRO_NUMERIC[f"q_month_mean_{month:02d}_m3s"] = f"hydro_grdc_q_month_mean_{month:02d}_m3s"

HYDRO_META = [
    "hydro_grdc_station_no",
    "hydro_grdc_station_name",
    "hydro_grdc_river_name",
    "hydro_grdc_country",
    "hydro_grdc_station_lat",
    "hydro_grdc_station_lon",
    "hydro_grdc_daily_first_date",
    "hydro_grdc_daily_last_date",
]
HYDRO_FEATURE_COLUMNS = ["hydro_grdc_nearest_km"] + list(HYDRO_NUMERIC.values())


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def valid_coords(df, lat_col="lat", lon_col="lon"):
    lat = numeric(df.get(lat_col))
    lon = numeric(df.get(lon_col))
    return lat.between(-90, 90) & lon.between(-180, 180) & ~(lat.eq(0) & lon.eq(0))


def coord_key(lat, lon):
    return "%.6f|%.6f" % (float(lat), float(lon))


def load_hydrology():
    if not HYDRO.exists():
        raise SystemExit("missing GRDC WISKI summary: %s" % HYDRO)
    hydro = pd.read_csv(HYDRO, compression="gzip", dtype=str)
    hydro = hydro.drop_duplicates(subset=["station_no"], keep="last").copy()
    hydro = hydro.loc[hydro["status"].fillna("").eq("ok")].copy()
    hydro["lat_num"] = numeric(hydro.get("latitude"))
    hydro["lon_num"] = numeric(hydro.get("longitude"))
    hydro = hydro.loc[valid_coords(hydro, "latitude", "longitude")].reset_index(drop=True)
    obs = numeric(hydro.get("daily_obs_count")).fillna(0)
    hydro = hydro.loc[obs.gt(0)].reset_index(drop=True)
    if hydro.empty:
        raise SystemExit("GRDC WISKI summary has no usable station rows")
    return hydro


def nearest_features(targets, hydro):
    out = targets[["coord_key", "lat_num", "lon_num"]].copy()
    for col in HYDRO_META:
        out[col] = ""
    for col in HYDRO_FEATURE_COLUMNS:
        out[col] = np.nan
    if targets.empty:
        return out

    station_rad = np.deg2rad(hydro[["lat_num", "lon_num"]].to_numpy(dtype=float))
    target_rad = np.deg2rad(targets[["lat_num", "lon_num"]].to_numpy(dtype=float))
    tree = BallTree(station_rad, metric="haversine")
    dist, ind = tree.query(target_rad, k=1)
    nearest = hydro.iloc[ind[:, 0]].reset_index(drop=True)
    out["hydro_grdc_nearest_km"] = dist[:, 0] * EARTH_RADIUS_KM
    out["hydro_grdc_station_no"] = nearest["station_no"].fillna("").astype(str).to_numpy()
    out["hydro_grdc_station_name"] = nearest.get("station_name", "").fillna("").astype(str).to_numpy()
    out["hydro_grdc_river_name"] = nearest.get("river_name", "").fillna("").astype(str).to_numpy()
    out["hydro_grdc_country"] = nearest.get("country", "").fillna("").astype(str).to_numpy()
    out["hydro_grdc_station_lat"] = numeric(nearest.get("latitude")).to_numpy()
    out["hydro_grdc_station_lon"] = numeric(nearest.get("longitude")).to_numpy()
    out["hydro_grdc_daily_first_date"] = nearest.get("daily_first_date", "").fillna("").astype(str).to_numpy()
    out["hydro_grdc_daily_last_date"] = nearest.get("daily_last_date", "").fillna("").astype(str).to_numpy()
    for src, dst in HYDRO_NUMERIC.items():
        out[dst] = numeric(nearest.get(src)).to_numpy()
    return out


def unique_targets(df):
    valid = df.loc[valid_coords(df)].copy()
    valid["lat_num"] = numeric(valid["lat"])
    valid["lon_num"] = numeric(valid["lon"])
    valid["coord_key"] = [coord_key(lat, lon) for lat, lon in zip(valid["lat_num"], valid["lon_num"])]
    return valid[["coord_key", "lat_num", "lon_num"]].drop_duplicates("coord_key").reset_index(drop=True)


def attach(df, hydro_features):
    out = df.copy()
    valid = valid_coords(out)
    out["coord_key"] = ""
    out.loc[valid, "coord_key"] = [
        coord_key(lat, lon)
        for lat, lon in zip(numeric(out.loc[valid, "lat"]), numeric(out.loc[valid, "lon"]))
    ]
    out = out.merge(hydro_features.drop(columns=["lat_num", "lon_num"]), on="coord_key", how="left")
    return out.drop(columns=["coord_key"])


def load_source_feature_cols():
    if not SOURCE_FEATURES.exists():
        return []
    return json.loads(SOURCE_FEATURES.read_text(encoding="utf-8"))


def summarize(df, cols):
    out = OrderedDict()
    for col in cols:
        vals = numeric(df.get(col))
        finite = vals[np.isfinite(vals)]
        out[col] = {
            "non_null": int(finite.notna().sum()),
            "min": float(finite.min()) if len(finite) else None,
            "median": float(finite.median()) if len(finite) else None,
            "max": float(finite.max()) if len(finite) else None,
        }
    return out


def main():
    for path in [SITE, GRID, HYDRO]:
        if not path.exists():
            raise SystemExit("missing input: %s" % path)
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    hydro = load_hydrology()
    site = pd.read_csv(SITE, compression="gzip", dtype=str)
    grid = pd.read_csv(GRID, compression="gzip", dtype=str)

    site_targets = unique_targets(site)
    grid_targets = unique_targets(grid)
    site_hydro = nearest_features(site_targets, hydro)
    grid_hydro = nearest_features(grid_targets, hydro)

    site_out = attach(site, site_hydro)
    grid_out = attach(grid, grid_hydro)

    site_path = OUT / "site_year_analyte_source_pressure_hydrology.csv.gz"
    grid_path = OUT / "global_grid_1deg_source_pressure_hydrology.csv.gz"
    site_coord_path = OUT / "unique_coordinate_grdc_hydrology_features.csv.gz"
    grid_coord_path = OUT / "global_grid_1deg_grdc_hydrology_features.csv.gz"
    feature_cols_path = OUT / "source_pressure_hydrology_feature_columns.json"
    site_out.to_csv(site_path, index=False, compression="gzip")
    grid_out.to_csv(grid_path, index=False, compression="gzip")
    site_hydro.to_csv(site_coord_path, index=False, compression="gzip")
    grid_hydro.to_csv(grid_coord_path, index=False, compression="gzip")

    combined_features = load_source_feature_cols() + HYDRO_FEATURE_COLUMNS
    feature_cols_path.write_text(json.dumps(combined_features, indent=2) + "\n", encoding="utf-8")

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "hydrology_input": str(HYDRO),
        "usable_grdc_station_count": int(len(hydro)),
        "site_rows": int(len(site_out)),
        "site_unique_coordinates": int(len(site_targets)),
        "grid_rows": int(len(grid_out)),
        "grid_unique_coordinates": int(len(grid_targets)),
        "hydrology_feature_columns": HYDRO_FEATURE_COLUMNS,
        "combined_numeric_feature_count": int(len(combined_features)),
        "site_hydrology_summary": summarize(site_out, HYDRO_FEATURE_COLUMNS),
        "grid_hydrology_summary": summarize(grid_out, HYDRO_FEATURE_COLUMNS),
        "outputs": {
            "site_year_analyte_source_pressure_hydrology": str(site_path),
            "global_grid_1deg_source_pressure_hydrology": str(grid_path),
            "unique_coordinate_grdc_hydrology_features": str(site_coord_path),
            "global_grid_1deg_grdc_hydrology_features": str(grid_coord_path),
            "source_pressure_hydrology_feature_columns": str(feature_cols_path),
        },
    }
    (REPORTS / "grdc_hydrology_feature_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (REPORTS / "stage15_grdc_hydrology_features.done").write_text(
        datetime.now().isoformat(timespec="seconds") + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
