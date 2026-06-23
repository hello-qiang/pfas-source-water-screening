#!/usr/bin/env python3
import json
import math
import os
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


BASE = Path(os.environ.get("BASE", str(Path.home() / "PFAS_Global_Risk_Atlas_data")))
LABELS = BASE / "features" / "training" / "site_year_analyte_labels.csv.gz"
OUT_DIR = BASE / "features" / "spatial"
REPORTS = BASE / "reports"


def vsizip(zip_path, member):
    return "/vsizip/%s/%s" % (str((BASE / zip_path).resolve()), member)


RASTERS = OrderedDict(
    [
        (
            "copernicus_lc_class_2019",
            BASE / "raw/covariates/landcover/copernicus_lc100/PROBAV_LC100_global_v3.0.1_2019-nrt_Discrete-Classification-map_EPSG-4326.tif",
        ),
        (
            "copernicus_builtup_fraction_2019",
            BASE / "raw/covariates/landcover/copernicus_lc100/PROBAV_LC100_global_v3.0.1_2019-nrt_BuiltUp-CoverFraction-layer_EPSG-4326.tif",
        ),
        (
            "copernicus_permanent_water_fraction_2019",
            BASE / "raw/covariates/landcover/copernicus_lc100/PROBAV_LC100_global_v3.0.1_2019-nrt_PermanentWater-CoverFraction-layer_EPSG-4326.tif",
        ),
        ("worldclim_bio1_mean_temp", vsizip("raw/covariates/worldclim/wc2.1_10m_bio.zip", "wc2.1_10m_bio_1.tif")),
        ("worldclim_bio12_annual_precip", vsizip("raw/covariates/worldclim/wc2.1_10m_bio.zip", "wc2.1_10m_bio_12.tif")),
        ("worldclim_bio15_precip_seasonality", vsizip("raw/covariates/worldclim/wc2.1_10m_bio.zip", "wc2.1_10m_bio_15.tif")),
        ("worldclim_elevation_m", vsizip("raw/covariates/worldclim/wc2.1_10m_elev.zip", "wc2.1_10m_elev.tif")),
        (
            "ghsl_pop_2020",
            vsizip(
                "raw/covariates/ghsl/GHS_POP_E2020_GLOBE_R2023A_4326_30ss_V1_0.zip",
                "GHS_POP_E2020_GLOBE_R2023A_4326_30ss_V1_0.tif",
            ),
        ),
        (
            "ghsl_built_surface_2020",
            vsizip(
                "raw/covariates/ghsl/GHS_BUILT_S_E2020_GLOBE_R2023A_4326_30ss_V1_0.zip",
                "GHS_BUILT_S_E2020_GLOBE_R2023A_4326_30ss_V1_0.tif",
            ),
        ),
        (
            "ghsl_smod_2020",
            vsizip(
                "raw/covariates/ghsl/smod_30ss/GHS_SMOD_E2020_GLOBE_R2023A_4326_30ss_V2_0.zip",
                "GHS_SMOD_E2020_GLOBE_R2023A_4326_30ss_V2_0.tif",
            ),
        ),
    ]
)


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def coord_key(lat, lon):
    return "%.6f|%.6f" % (float(lat), float(lon))


def clean_value(value):
    try:
        if hasattr(value, "mask") and bool(value.mask):
            return np.nan
        x = float(value)
        if not math.isfinite(x) or x < -1e30:
            return np.nan
        return x
    except Exception:
        return np.nan


def sample_raster(path, coords, name):
    values = np.full(len(coords), np.nan, dtype=float)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"):
        with rasterio.open(path) as ds:
            for i, val in enumerate(ds.sample(coords, masked=True)):
                values[i] = clean_value(val[0])
    return values


def tile_code(lat, lon):
    lat0 = int(math.floor(float(lat) / 3.0) * 3)
    lon0 = int(math.floor(float(lon) / 3.0) * 3)
    ns = "N" if lat0 >= 0 else "S"
    ew = "E" if lon0 >= 0 else "W"
    return "%s%02d%s%03d" % (ns, abs(lat0), ew, abs(lon0))


def worldcover_path(code):
    return BASE / "raw/covariates/landcover/esa_worldcover/2021_v200_map" / (
        "ESA_WorldCover_10m_2021_v200_%s_Map.tif" % code
    )


def sample_worldcover(unique):
    out = np.full(len(unique), np.nan, dtype=float)
    unique = unique.copy()
    unique["worldcover_tile"] = [tile_code(lat, lon) for lat, lon in zip(unique["lat_num"], unique["lon_num"])]
    missing_tiles = set()
    used_tiles = 0
    for code, idx in unique.groupby("worldcover_tile").groups.items():
        path = worldcover_path(code)
        if not path.exists():
            missing_tiles.add(code)
            continue
        sub = unique.loc[idx]
        coords = list(zip(sub["lon_num"].to_numpy(), sub["lat_num"].to_numpy()))
        vals = sample_raster(str(path), coords, "esa_worldcover_2021_class")
        out[np.asarray(list(idx), dtype=int)] = vals
        used_tiles += 1
    return out, {"used_tiles": used_tiles, "missing_tiles": sorted(missing_tiles)}


def main():
    if not LABELS.exists():
        raise SystemExit("missing labels: %s" % LABELS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(LABELS, compression="gzip", dtype=str)
    df["lat_num"] = numeric(df.get("lat"))
    df["lon_num"] = numeric(df.get("lon"))
    coord_df = df[df["lat_num"].notna() & df["lon_num"].notna()].copy()
    coord_df["coord_key"] = [coord_key(lat, lon) for lat, lon in zip(coord_df["lat_num"], coord_df["lon_num"])]
    unique = coord_df[["coord_key", "lat_num", "lon_num"]].drop_duplicates().reset_index(drop=True)
    coords = list(zip(unique["lon_num"].to_numpy(), unique["lat_num"].to_numpy()))

    errors = {}
    for name, path in RASTERS.items():
        try:
            print("stage6 sample", name, datetime.now().isoformat(timespec="seconds"), flush=True)
            unique[name] = sample_raster(str(path), coords, name)
        except Exception as exc:
            errors[name] = str(exc)
            unique[name] = np.nan

    print("stage6 sample esa_worldcover_2021_class", datetime.now().isoformat(timespec="seconds"), flush=True)
    try:
        unique["esa_worldcover_2021_class"], worldcover_summary = sample_worldcover(unique)
    except Exception as exc:
        errors["esa_worldcover_2021_class"] = str(exc)
        worldcover_summary = {"used_tiles": 0, "missing_tiles": []}
        unique["esa_worldcover_2021_class"] = np.nan

    covariate_cols = [c for c in unique.columns if c not in ("coord_key", "lat_num", "lon_num")]
    merged = coord_df.merge(unique[["coord_key"] + covariate_cols], on="coord_key", how="left")
    keep_cols = [
        "label_uid",
        "split",
        "source",
        "station_id",
        "country",
        "state_region",
        "lat",
        "lon",
        "sample_year",
        "matrix",
        "analyte_name",
        "n_records",
        "n_with_value_ng_l",
        "target_detected",
        "target_exceed_4ngL",
        "target_exceed_10ngL",
        "target_exceed_70ngL",
    ] + covariate_cols
    out_path = OUT_DIR / "site_year_analyte_spatial_covariates.csv.gz"
    merged[keep_cols].to_csv(out_path, index=False, compression="gzip")
    unique_path = OUT_DIR / "unique_coordinate_spatial_covariates.csv.gz"
    unique.to_csv(unique_path, index=False, compression="gzip")

    non_null = {col: int(merged[col].notna().sum()) for col in covariate_cols}
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "coordinate_label_rows": int(len(coord_df)),
        "unique_coordinate_count": int(len(unique)),
        "covariate_columns": covariate_cols,
        "non_null_counts": non_null,
        "worldcover": worldcover_summary,
        "errors": errors,
        "outputs": {
            "site_year_analyte_spatial_covariates": str(out_path),
            "unique_coordinate_spatial_covariates": str(unique_path),
        },
    }
    (REPORTS / "spatial_covariate_extraction_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (REPORTS / "stage6_spatial_covariates.done").write_text(datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
