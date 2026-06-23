#!/usr/bin/env python3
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
SPATIAL = BASE / "features" / "spatial" / "site_year_analyte_spatial_covariates.csv.gz"
GRID = BASE / "features" / "global_grid" / "global_grid_1deg_spatial_covariates.csv.gz"
SOURCES = BASE / "features" / "source_inventory" / "unique_source_points.csv.gz"
OUT = BASE / "features" / "source_pressure"
REPORTS = BASE / "reports"

EARTH_RADIUS_KM = 6371.0088
RADIUS_KM = [5, 25, 50, 100, 250]
FEATURE_GROUPS = [
    "all_sources",
    "airport",
    "wastewater",
    "npdes",
    "tri_pfas",
    "pfas_known_site",
    "pfas_industry",
    "pfas_waste",
    "regulated_facility",
    "monitoring_program",
    "other",
]


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def coord_key(lat, lon):
    return "%.6f|%.6f" % (float(lat), float(lon))


def valid_coord_frame(df, lat_col="lat", lon_col="lon"):
    out = df.copy()
    out["lat_num"] = numeric(out.get(lat_col))
    out["lon_num"] = numeric(out.get(lon_col))
    mask = (
        out["lat_num"].between(-90, 90)
        & out["lon_num"].between(-180, 180)
        & ~(out["lat_num"].eq(0) & out["lon_num"].eq(0))
    )
    return out.loc[mask].copy()


def classify_source(source_type, source_dataset):
    text = ("%s %s" % (source_type or "", source_dataset or "")).lower()
    if "airport" in text:
        return "airport"
    if "fire_station" in text:
        return "pfas_known_site"
    if any(x in text for x in ["wastewater", "wwtp", "sewer", "cso", "outfall", "hydrowaste", "uwwtd"]):
        return "wastewater"
    if "npdes" in text or "discharge_monitoring" in text:
        return "npdes"
    if "tri_pfas" in text or "tri_" in text:
        return "tri_pfas"
    if any(x in text for x in ["federal_pfas", "superfund", "spill", "nrc"]):
        return "pfas_known_site"
    if any(x in text for x in ["pfas_industry", "fluorinated_ghg", "tsca", "manufacturing"]):
        return "pfas_industry"
    if any(x in text for x in ["osm_chemical_industry", "osm_industrial"]):
        return "pfas_industry"
    if any(x in text for x in ["waste", "rcra", "emanifest"]):
        return "pfas_waste"
    if any(x in text for x in ["osm_military"]):
        return "pfas_known_site"
    if any(x in text for x in ["regulated", "frs", "echo_exporter"]):
        return "regulated_facility"
    if any(x in text for x in ["monitoring", "sampling", "ucmr", "pws", "wqp"]):
        return "monitoring_program"
    return "other"


def source_points():
    if not SOURCES.exists():
        raise SystemExit("missing source inventory: %s" % SOURCES)
    src = pd.read_csv(SOURCES, compression="gzip", dtype=str)
    src = valid_coord_frame(src)
    src["source_group"] = [
        classify_source(st, ds)
        for st, ds in zip(src.get("source_type", ""), src.get("source_dataset", ""))
    ]
    src["lat_round"] = src["lat_num"].round(5)
    src["lon_round"] = src["lon_num"].round(5)
    keep = ["source_group", "source_dataset", "source_type", "facility_id", "source_name", "lat_round", "lon_round"]
    src = src.drop_duplicates(subset=[c for c in keep if c in src.columns]).reset_index(drop=True)
    return src


def target_coordinates(df, id_cols):
    tgt = valid_coord_frame(df)
    tgt["coord_key"] = [coord_key(lat, lon) for lat, lon in zip(tgt["lat_num"], tgt["lon_num"])]
    cols = ["coord_key", "lat_num", "lon_num"] + [c for c in id_cols if c in tgt.columns]
    return tgt[cols].drop_duplicates(subset=["coord_key"]).reset_index(drop=True)


def empty_feature_frame(targets):
    out = targets[["coord_key", "lat_num", "lon_num"]].copy()
    for group in FEATURE_GROUPS:
        out["src_%s_nearest_km" % group] = np.nan
        for radius in RADIUS_KM:
            out["src_%s_count_%dkm" % (group, radius)] = 0
            out["src_%s_log1p_count_%dkm" % (group, radius)] = 0.0
    return out


def add_group_features(out, targets_rad, group, src_sub):
    prefix = "src_%s" % group
    if src_sub.empty:
        return
    src_rad = np.deg2rad(src_sub[["lat_num", "lon_num"]].to_numpy(dtype=float))
    tree = BallTree(src_rad, metric="haversine")
    dist, _ = tree.query(targets_rad, k=1)
    out[prefix + "_nearest_km"] = dist[:, 0] * EARTH_RADIUS_KM
    for radius in RADIUS_KM:
        counts = tree.query_radius(targets_rad, r=radius / EARTH_RADIUS_KM, count_only=True)
        out["%s_count_%dkm" % (prefix, radius)] = counts.astype(np.int64)
        out["%s_log1p_count_%dkm" % (prefix, radius)] = np.log1p(counts.astype(float))


def compute_features(targets, src):
    out = empty_feature_frame(targets)
    targets_rad = np.deg2rad(targets[["lat_num", "lon_num"]].to_numpy(dtype=float))
    for group in FEATURE_GROUPS:
        print("stage10 source pressure", group, datetime.now().isoformat(timespec="seconds"), flush=True)
        if group == "all_sources":
            sub = src.loc[src["source_group"] != "monitoring_program"]
        else:
            sub = src.loc[src["source_group"] == group]
        add_group_features(out, targets_rad, group, sub)
    return out


def feature_columns():
    cols = []
    for group in FEATURE_GROUPS:
        cols.append("src_%s_nearest_km" % group)
        for radius in RADIUS_KM:
            cols.append("src_%s_count_%dkm" % (group, radius))
            cols.append("src_%s_log1p_count_%dkm" % (group, radius))
    return cols


def summarize_features(df, cols):
    summary = OrderedDict()
    for col in cols:
        s = numeric(df[col])
        finite = s[np.isfinite(s)]
        summary[col] = {
            "non_null": int(finite.notna().sum()),
            "min": float(finite.min()) if len(finite) else None,
            "median": float(finite.median()) if len(finite) else None,
            "max": float(finite.max()) if len(finite) else None,
        }
    return summary


def main():
    if not SPATIAL.exists():
        raise SystemExit("missing spatial table: %s" % SPATIAL)
    if not GRID.exists():
        raise SystemExit("missing global grid table: %s" % GRID)
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    src = source_points()
    spatial = pd.read_csv(SPATIAL, compression="gzip", dtype=str)
    grid = pd.read_csv(GRID, compression="gzip", dtype=str)
    site_targets = target_coordinates(spatial, ["label_uid"])
    grid_targets = target_coordinates(grid, ["grid_id", "row", "col"])

    site_features = compute_features(site_targets, src)
    grid_features = compute_features(grid_targets, src)
    cols = feature_columns()

    spatial["coord_key"] = [
        coord_key(lat, lon)
        if pd.notna(lat) and pd.notna(lon) and math.isfinite(float(lat)) and math.isfinite(float(lon))
        else ""
        for lat, lon in zip(numeric(spatial.get("lat")), numeric(spatial.get("lon")))
    ]
    spatial_out = spatial.merge(site_features[["coord_key"] + cols], on="coord_key", how="left").drop(columns=["coord_key"])
    grid["coord_key"] = [
        coord_key(lat, lon)
        if pd.notna(lat) and pd.notna(lon) and math.isfinite(float(lat)) and math.isfinite(float(lon))
        else ""
        for lat, lon in zip(numeric(grid.get("lat")), numeric(grid.get("lon")))
    ]
    grid_out = grid.merge(grid_features[["coord_key"] + cols], on="coord_key", how="left").drop(columns=["coord_key"])

    site_coord_path = OUT / "unique_coordinate_source_pressure.csv.gz"
    site_features.to_csv(site_coord_path, index=False, compression="gzip")
    spatial_path = OUT / "site_year_analyte_source_pressure.csv.gz"
    spatial_out.to_csv(spatial_path, index=False, compression="gzip")
    grid_path = OUT / "global_grid_1deg_source_pressure.csv.gz"
    grid_out.to_csv(grid_path, index=False, compression="gzip")
    cols_path = OUT / "source_pressure_feature_columns.json"
    cols_path.write_text(json.dumps(cols, indent=2) + "\n", encoding="utf-8")

    group_counts = src["source_group"].value_counts().sort_index()
    dataset_counts = src["source_dataset"].fillna("unknown").value_counts().head(100)
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_points_input": str(SOURCES),
        "valid_unique_source_points": int(len(src)),
        "source_group_counts": {k: int(v) for k, v in group_counts.items()},
        "top_dataset_counts": {k: int(v) for k, v in dataset_counts.items()},
        "site_unique_coordinates": int(len(site_targets)),
        "site_rows": int(len(spatial_out)),
        "grid_unique_coordinates": int(len(grid_targets)),
        "grid_rows": int(len(grid_out)),
        "radius_km": RADIUS_KM,
        "feature_groups": FEATURE_GROUPS,
        "feature_columns": cols,
        "site_feature_summary": summarize_features(site_features, cols),
        "outputs": {
            "unique_coordinate_source_pressure": str(site_coord_path),
            "site_year_analyte_source_pressure": str(spatial_path),
            "global_grid_1deg_source_pressure": str(grid_path),
            "source_pressure_feature_columns": str(cols_path),
        },
    }
    (REPORTS / "source_pressure_feature_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (REPORTS / "stage10_source_pressure_features.done").write_text(
        datetime.now().isoformat(timespec="seconds") + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
