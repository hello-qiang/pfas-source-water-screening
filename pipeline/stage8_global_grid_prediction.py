#!/usr/bin/env python3
import json
import math
import os
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin


BASE = Path(os.environ.get("BASE", str(Path.home() / "PFAS_Global_Risk_Atlas_data")))
OUT = BASE / "features" / "global_grid"
MAPS = BASE / "features" / "maps"
REPORTS = BASE / "reports"
MODELS = BASE / "models" / "spatial"

RES_DEG = float(os.environ.get("PFAS_GLOBAL_GRID_RES_DEG", "1.0"))
YEAR = os.environ.get("PFAS_GLOBAL_GRID_YEAR", "2025")
NODATA = -9999.0
TARGETS = ["detection", "exceedance_4ngL", "exceedance_10ngL", "exceedance_70ngL"]

SPATIAL_NUMERIC = [
    "copernicus_builtup_fraction_2019",
    "copernicus_permanent_water_fraction_2019",
    "worldclim_bio1_mean_temp",
    "worldclim_bio12_annual_precip",
    "worldclim_bio15_precip_seasonality",
    "worldclim_elevation_m",
    "ghsl_pop_2020",
    "ghsl_built_surface_2020",
]
MODEL_NUMERIC = [
    "lat_num",
    "lon_num",
    "year_num",
    "year_missing",
    "log_n_records",
] + SPATIAL_NUMERIC
MODEL_CATEGORICAL = [
    "source_cat",
    "matrix_cat",
    "analyte_cat",
    "country_cat",
    "state_region_cat",
    "decade_cat",
    "matrix_analyte_cat",
    "country_analyte_cat",
    "copernicus_lc_class_cat",
    "esa_worldcover_2021_class_cat",
    "ghsl_smod_2020_cat",
]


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


def sample_raster(path, coords):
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


def make_grid():
    nlon = int(round(360.0 / RES_DEG))
    nlat = int(round(180.0 / RES_DEG))
    lon = -180.0 + RES_DEG / 2.0 + np.arange(nlon) * RES_DEG
    lat = 90.0 - RES_DEG / 2.0 - np.arange(nlat) * RES_DEG
    rows = []
    for r, y in enumerate(lat):
        for c, x in enumerate(lon):
            rows.append({"grid_id": "g%04d_%04d" % (r, c), "row": r, "col": c, "lat": y, "lon": x})
    return pd.DataFrame(rows), nlat, nlon


def sample_worldcover(df):
    out = np.full(len(df), np.nan, dtype=float)
    used = 0
    missing = set()
    df = df.copy()
    df["tile"] = [tile_code(lat, lon) for lat, lon in zip(df["lat"], df["lon"])]
    for code, idx in df.groupby("tile").groups.items():
        path = worldcover_path(code)
        if not path.exists():
            missing.add(code)
            continue
        sub = df.loc[idx]
        coords = list(zip(sub["lon"].to_numpy(), sub["lat"].to_numpy()))
        try:
            out[np.asarray(list(idx), dtype=int)] = sample_raster(str(path), coords)
            used += 1
        except Exception:
            missing.add(code)
    return out, {"used_tiles": used, "missing_tile_count": len(missing), "missing_tiles_sample": sorted(missing)[:50]}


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

    out["lat_num"] = pd.to_numeric(out["lat"], errors="coerce")
    out["lon_num"] = pd.to_numeric(out["lon"], errors="coerce")
    out["year_num"] = float(YEAR)
    out["year_missing"] = 0.0
    out["log_n_records"] = np.log1p(pd.to_numeric(out["n_records"], errors="coerce"))
    out["decade_cat"] = "%ds" % (int(YEAR) // 10 * 10)
    for col, src in [
        ("source_cat", "source"),
        ("matrix_cat", "matrix"),
        ("analyte_cat", "analyte_name"),
        ("country_cat", "country"),
        ("state_region_cat", "state_region"),
    ]:
        out[col] = out[src].fillna("unknown").astype(str).str.lower().str.slice(0, 120)
    out["matrix_analyte_cat"] = out["matrix_cat"] + "|" + out["analyte_cat"]
    out["country_analyte_cat"] = out["country_cat"] + "|" + out["analyte_cat"]
    for out_col, src_col in [
        ("copernicus_lc_class_cat", "copernicus_lc_class_2019"),
        ("esa_worldcover_2021_class_cat", "esa_worldcover_2021_class"),
        ("ghsl_smod_2020_cat", "ghsl_smod_2020"),
    ]:
        vals = pd.to_numeric(out.get(src_col), errors="coerce").round().astype("Int64").astype(str)
        out[out_col] = vals.replace("<NA>", "unknown")
    return out


def model_matrix(df, bundle):
    numeric = df[MODEL_NUMERIC].copy()
    numeric = numeric.fillna(bundle["medians"])
    cat = pd.DataFrame(index=df.index)
    for col in MODEL_CATEGORICAL:
        keep = set(bundle["maps"][col])
        vals = df[col].fillna("unknown").astype(str)
        cat[col] = vals.where(vals.isin(keep), "__other__")
    xcat = bundle["encoder"].transform(cat[MODEL_CATEGORICAL])
    xcat = np.where(xcat < 0, 0, xcat)
    return np.hstack([numeric.to_numpy(dtype=np.float64), xcat])


def write_geotiff(path, values, nlat, nlon):
    arr = np.full((nlat, nlon), NODATA, dtype=np.float32)
    valid = np.isfinite(values)
    rows = GRID_DF.loc[valid, "row"].to_numpy(dtype=int)
    cols = GRID_DF.loc[valid, "col"].to_numpy(dtype=int)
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
    OUT.mkdir(parents=True, exist_ok=True)
    MAPS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    global GRID_DF
    GRID_DF, nlat, nlon = make_grid()
    coords = list(zip(GRID_DF["lon"].to_numpy(), GRID_DF["lat"].to_numpy()))

    errors = {}
    for name, path in RASTERS.items():
        print("stage8 sample", name, datetime.now().isoformat(timespec="seconds"), flush=True)
        try:
            GRID_DF[name] = sample_raster(str(path), coords)
        except Exception as exc:
            errors[name] = str(exc)
            GRID_DF[name] = np.nan

    print("stage8 sample esa_worldcover_2021_class", datetime.now().isoformat(timespec="seconds"), flush=True)
    GRID_DF["esa_worldcover_2021_class"], wc_summary = sample_worldcover(GRID_DF)
    GRID_DF["land_like"] = (
        GRID_DF["worldclim_elevation_m"].notna()
        & GRID_DF["copernicus_lc_class_2019"].notna()
        & (GRID_DF["copernicus_lc_class_2019"] != 0)
    )
    cov_path = OUT / "global_grid_1deg_spatial_covariates.csv.gz"
    GRID_DF.to_csv(cov_path, index=False, compression="gzip")

    bundles = {target: joblib.load(MODELS / ("%s_spatial_hgb.joblib" % target)) for target in TARGETS}
    scenario_parts = []
    max_table = GRID_DF[["grid_id", "row", "col", "lat", "lon", "land_like"]].copy()
    for target in TARGETS:
        max_table["max_p_" + target] = np.nan
        max_table["max_scenario_" + target] = ""

    for scenario in SCENARIOS:
        print("stage8 predict", scenario[0], datetime.now().isoformat(timespec="seconds"), flush=True)
        sdf = add_engineered(GRID_DF, scenario)
        pred = sdf[["grid_id", "row", "col", "lat", "lon", "land_like", "scenario_id", "source", "matrix", "analyte_name"]].copy()
        for target, bundle in bundles.items():
            x = model_matrix(sdf, bundle)
            p = bundle["model"].predict_proba(x)[:, 1]
            col = "p_" + target
            pred[col] = p
            max_col = "max_p_" + target
            scen_col = "max_scenario_" + target
            current = max_table[max_col].to_numpy()
            improve = ~np.isfinite(current) | (p > current)
            max_table.loc[improve, max_col] = p[improve]
            max_table.loc[improve, scen_col] = scenario[0]
        scenario_parts.append(pred)

    scenario_df = pd.concat(scenario_parts, ignore_index=True)
    scen_path = OUT / "global_grid_1deg_baseline_scenario_screening_probabilities.csv.gz"
    scenario_df.to_csv(scen_path, index=False, compression="gzip")
    max_path = OUT / "global_grid_1deg_baseline_max_screening_probability.csv.gz"
    max_table.to_csv(max_path, index=False, compression="gzip")
    top_path = OUT / "top_global_grid_1deg_baseline_4ngL_candidates.csv"
    max_table.sort_values("max_p_exceedance_4ngL", ascending=False).head(2000).to_csv(top_path, index=False)

    map_paths = {}
    for target in ["detection", "exceedance_4ngL", "exceedance_10ngL", "exceedance_70ngL"]:
        path = MAPS / ("global_grid_1deg_baseline_max_screening_probability_%s.tif" % target)
        values = max_table["max_p_" + target].to_numpy(dtype=float)
        values[~max_table["land_like"].to_numpy(dtype=bool)] = np.nan
        write_geotiff(path, values, nlat, nlon)
        map_paths[target] = str(path)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "resolution_degrees": RES_DEG,
        "grid_cells": int(len(GRID_DF)),
        "land_like_cells": int(GRID_DF["land_like"].sum()),
        "scenarios": [
            {"scenario_id": s[0], "source": s[1], "matrix": s[2], "analyte_name": s[3]}
            for s in SCENARIOS
        ],
        "scenario_prediction_rows": int(len(scenario_df)),
        "non_null_covariate_counts": {
            col: int(GRID_DF[col].notna().sum())
            for col in list(RASTERS.keys()) + ["esa_worldcover_2021_class"]
        },
        "worldcover": wc_summary,
        "errors": errors,
        "screening_probability_quantiles_land_like": {
            target: {
                str(q): float(np.nanquantile(max_table.loc[max_table["land_like"], "max_p_" + target], q))
                for q in [0.5, 0.75, 0.9, 0.95, 0.99]
            }
            for target in TARGETS
        },
        "outputs": {
            "grid_covariates": str(cov_path),
            "scenario_screening_probabilities": str(scen_path),
            "max_screening_probability_table": str(max_path),
            "top_4ngL_candidates": str(top_path),
            "maps": map_paths,
        },
    }
    (REPORTS / "global_grid_screening_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (REPORTS / "stage8_global_grid_screening.done").write_text(datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
