from __future__ import annotations

import json
import os
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import pandas as pd

from generate_validation_checks import (
    BASE_NUMERIC_PREFIX,
    HYDRO_FEATURES,
    PROJECT,
    TARGETS,
    add_model_features,
    load_source_feature_cols,
    target_eligible,
)
from run_retrained_validations import (
    MAX_ITER,
    MIN_CLASS_N,
    MIN_TEST_N,
    MODEL_VARIANT,
    RANDOM_STATE,
    add_validation_groups,
    fit_predict,
    row_common,
)


OUT = PROJECT / "results" / "retrained_validation"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"
HYDROBASINS_RAW = PROJECT / "data" / "hydrobasins_cache" / "raw"
HYBAS_LEVEL = int(os.environ.get("PFAS_HYBAS_LEVEL", "6"))
HYBAS_LEVEL_TEXT = f"{HYBAS_LEVEL:02d}"
MAX_BASINS_PER_TARGET = int(os.environ.get("PFAS_RETRAIN_MAX_HYBASINS_PER_TARGET", "8"))
POINT_ROUND_DECIMALS = int(os.environ.get("PFAS_HYBAS_POINT_ROUND_DECIMALS", "7"))
NEAREST_FALLBACK_MAX_KM = float(os.environ.get("PFAS_HYBAS_NEAREST_FALLBACK_MAX_KM", "20"))
NEAREST_CRS = os.environ.get("PFAS_HYBAS_NEAREST_CRS", "EPSG:6933")


def log(message: str) -> None:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)


def coord_key(lat: pd.Series, lon: pd.Series) -> pd.Series:
    lat_num = pd.to_numeric(lat, errors="coerce").round(POINT_ROUND_DECIMALS)
    lon_num = pd.to_numeric(lon, errors="coerce").round(POINT_ROUND_DECIMALS)
    return lat_num.astype(str) + "|" + lon_num.astype(str)


def hydrobasins_archives() -> list[Path]:
    if not HYDROBASINS_RAW.exists():
        return []
    return sorted(HYDROBASINS_RAW.glob("hybas_*_lev01-12_v1c.zip"))


def layer_name(zip_path: Path) -> str | None:
    stem_prefix = zip_path.name.replace("_lev01-12_v1c.zip", f"_lev{HYBAS_LEVEL_TEXT}_v1c")
    desired = f"{stem_prefix}.shp"
    try:
        with zipfile.ZipFile(zip_path) as zf:
            names = set(zf.namelist())
    except zipfile.BadZipFile:
        log(f"skipping invalid zip: {zip_path}")
        return None
    if desired in names:
        return desired
    candidates = sorted(n for n in names if n.endswith(".shp") and f"_lev{HYBAS_LEVEL_TEXT}_" in n)
    return candidates[0] if candidates else None


def read_basin_layer(zip_path: Path) -> gpd.GeoDataFrame:
    shp = layer_name(zip_path)
    if shp is None:
        raise FileNotFoundError(f"No HydroBASINS level {HYBAS_LEVEL_TEXT} shapefile in {zip_path}")
    uri = f"zip://{zip_path}!{shp}"
    basins = gpd.read_file(uri)
    keep = [c for c in ["HYBAS_ID", "NEXT_DOWN", "NEXT_SINK", "MAIN_BAS", "SUB_AREA", "UP_AREA", "ENDO", "COAST", "ORDER", "SORT"] if c in basins.columns]
    basins = basins[keep + ["geometry"]].copy()
    if basins.crs is None:
        basins = basins.set_crs("EPSG:4326")
    elif basins.crs.to_epsg() != 4326:
        basins = basins.to_crs("EPSG:4326")
    basins["hybas_region"] = zip_path.name.split("_")[1]
    basins["HYBAS_ID"] = basins["HYBAS_ID"].astype(str)
    return basins


def build_point_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    coords = df[["lat", "lon"]].copy()
    coords["lat_num"] = pd.to_numeric(coords["lat"], errors="coerce")
    coords["lon_num"] = pd.to_numeric(coords["lon"], errors="coerce")
    coords = coords.dropna(subset=["lat_num", "lon_num"]).drop_duplicates(["lat_num", "lon_num"]).reset_index(drop=True)
    coords["coord_key"] = coord_key(coords["lat_num"], coords["lon_num"])
    coords["point_idx"] = coords.index
    points = gpd.GeoDataFrame(
        coords[["point_idx", "coord_key", "lat_num", "lon_num"]],
        geometry=gpd.points_from_xy(coords["lon_num"], coords["lat_num"]),
        crs="EPSG:4326",
    )

    archives = hydrobasins_archives()
    assignments = []
    layer_summaries = []
    for archive in archives:
        log(f"spatial join HydroBASINS level {HYBAS_LEVEL_TEXT}: {archive.name}")
        basins = read_basin_layer(archive)
        minx, miny, maxx, maxy = basins.total_bounds
        candidate_points = points[
            points.geometry.x.between(minx, maxx) & points.geometry.y.between(miny, maxy)
        ].copy()
        if candidate_points.empty:
            layer_summaries.append(
                {
                    "archive": archive.name,
                    "hybas_region": archive.name.split("_")[1],
                    "basin_count": int(len(basins)),
                    "candidate_points": 0,
                    "matched_points": 0,
                }
            )
            continue
        joined = gpd.sjoin(
            candidate_points,
            basins,
            how="left",
            predicate="within",
        )
        matched = joined[joined["HYBAS_ID"].notna()].copy()
        exact_n = int(matched["point_idx"].nunique()) if not matched.empty else 0
        if not matched.empty:
            matched = matched.sort_values(["point_idx", "HYBAS_ID"]).drop_duplicates("point_idx")
            matched["assignment_method"] = "within"
            matched["nearest_distance_m"] = 0.0

        nearest = gpd.GeoDataFrame()
        remaining = candidate_points[~candidate_points["point_idx"].isin(set(matched["point_idx"]) if not matched.empty else set())].copy()
        if not remaining.empty and NEAREST_FALLBACK_MAX_KM > 0:
            nearest = gpd.sjoin_nearest(
                remaining.to_crs(NEAREST_CRS),
                basins.to_crs(NEAREST_CRS),
                how="left",
                max_distance=NEAREST_FALLBACK_MAX_KM * 1000,
                distance_col="nearest_distance_m",
            )
            nearest = nearest[nearest["HYBAS_ID"].notna()].copy()
            if not nearest.empty:
                nearest = nearest.sort_values(["point_idx", "nearest_distance_m", "HYBAS_ID"]).drop_duplicates("point_idx")
                nearest["assignment_method"] = f"nearest_within_{NEAREST_FALLBACK_MAX_KM:g}km"

        if matched.empty and nearest.empty:
            layer_summaries.append(
                {
                    "archive": archive.name,
                    "hybas_region": archive.name.split("_")[1],
                    "basin_count": int(len(basins)),
                    "candidate_points": int(len(candidate_points)),
                    "matched_points": 0,
                    "within_matched_points": 0,
                    "nearest_matched_points": 0,
                }
            )
            continue

        combined = pd.concat(
            [
                pd.DataFrame(matched.drop(columns=["geometry", "index_right"], errors="ignore")) if not matched.empty else pd.DataFrame(),
                pd.DataFrame(nearest.drop(columns=["geometry", "index_right"], errors="ignore")) if not nearest.empty else pd.DataFrame(),
            ],
            ignore_index=True,
        )
        combined = combined.sort_values(["point_idx", "nearest_distance_m", "HYBAS_ID"]).drop_duplicates("point_idx")
        assignments.append(combined)
        layer_summaries.append(
            {
                "archive": archive.name,
                "hybas_region": archive.name.split("_")[1],
                "basin_count": int(len(basins)),
                "candidate_points": int(len(candidate_points)),
                "matched_points": int(combined["point_idx"].nunique()),
                "within_matched_points": exact_n,
                "nearest_matched_points": int(nearest["point_idx"].nunique()) if not nearest.empty else 0,
            }
        )

    if assignments:
        labels = pd.concat(assignments, ignore_index=True)
        labels = labels.sort_values(["point_idx", "hybas_region"]).drop_duplicates("point_idx")
    else:
        labels = pd.DataFrame(columns=["point_idx", "coord_key", "lat_num", "lon_num", "HYBAS_ID", "hybas_region"])

    labels = labels.rename(
        columns={
            "HYBAS_ID": "hybas_id",
            "NEXT_DOWN": "hybas_next_down",
            "NEXT_SINK": "hybas_next_sink",
            "MAIN_BAS": "hybas_main_bas",
            "SUB_AREA": "hybas_sub_area",
            "UP_AREA": "hybas_up_area",
            "ENDO": "hybas_endo",
            "COAST": "hybas_coast",
            "ORDER": "hybas_order",
            "SORT": "hybas_sort",
        }
    )
    labels["hybas_level"] = HYBAS_LEVEL
    labels.to_csv(TABLES / f"hydrobasins_lev{HYBAS_LEVEL_TEXT}_point_labels.csv", index=False)
    layer_summary = pd.DataFrame(layer_summaries)
    layer_summary.to_csv(TABLES / f"hydrobasins_lev{HYBAS_LEVEL_TEXT}_assignment_summary.csv", index=False)

    summary = {
        "archives_seen": len(archives),
        "unique_coordinate_points": int(len(points)),
        "matched_coordinate_points": int(labels["point_idx"].nunique()) if "point_idx" in labels.columns else 0,
        "layer_summaries": layer_summaries,
    }
    return labels, summary


def add_hydrobasins_labels(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    labels, summary = build_point_labels(df)
    out = df.copy()
    out["coord_key"] = coord_key(out["lat"], out["lon"])
    label_cols = [
        "coord_key",
        "hybas_id",
        "hybas_region",
        "hybas_level",
        "hybas_main_bas",
        "hybas_sub_area",
        "hybas_up_area",
        "hybas_order",
        "assignment_method",
        "nearest_distance_m",
    ]
    available = [c for c in label_cols if c in labels.columns]
    out = out.merge(labels[available].drop_duplicates("coord_key"), on="coord_key", how="left")
    summary["labelled_rows"] = int(out["hybas_id"].notna().sum())
    summary["total_rows"] = int(len(out))
    summary["labelled_row_share"] = float(summary["labelled_rows"] / len(out)) if len(out) else None
    summary["unique_hybas_id"] = int(out["hybas_id"].nunique(dropna=True))
    summary["nearest_fallback_max_km"] = NEAREST_FALLBACK_MAX_KM
    return out, summary


def eligible_basins(df: pd.DataFrame, target: str) -> pd.DataFrame:
    eligible = target_eligible(df, target)
    y_col = TARGETS[target]["y"]
    tmp = df.loc[eligible.to_numpy() & df["hybas_id"].notna().to_numpy(), ["hybas_id", "hybas_region", "hybas_main_bas", "hybas_sub_area", "hybas_up_area", y_col]].copy()
    tmp[y_col] = pd.to_numeric(tmp[y_col], errors="coerce").fillna(0).astype(int)
    grouped = (
        tmp.groupby(["hybas_id", "hybas_region", "hybas_main_bas", "hybas_sub_area", "hybas_up_area"], dropna=False)[y_col]
        .agg(["size", "sum"])
        .reset_index()
    )
    grouped["negative_n"] = grouped["size"] - grouped["sum"]
    grouped = grouped[
        (grouped["size"] >= MIN_TEST_N)
        & (grouped["sum"] >= MIN_CLASS_N)
        & (grouped["negative_n"] >= MIN_CLASS_N)
    ].copy()
    grouped = grouped.sort_values(["size", "sum"], ascending=False).head(MAX_BASINS_PER_TARGET)
    return grouped


def run_hydrobasins_holdout(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    rows = []
    labelled_mask = df["hybas_id"].notna().to_numpy()
    for target in TARGETS:
        basins = eligible_basins(df, target)
        for _, basin in basins.iterrows():
            basin_id = str(basin["hybas_id"])
            log(f"leave-HydroBASINS basin holdout: {target} / {basin_id}")
            test_mask = df["hybas_id"].astype(str).eq(basin_id).to_numpy()
            train_mask = labelled_mask & ~test_mask
            payload, *_ = fit_predict(df, target, train_mask, test_mask, numeric_cols)
            if payload is None:
                continue
            row = row_common(target, f"leave_hydrobasins_lev{HYBAS_LEVEL_TEXT}_holdout", basin_id)
            row.update(payload)
            row.update(
                {
                    "hybas_level": HYBAS_LEVEL,
                    "hybas_id": basin_id,
                    "hybas_region": str(basin.get("hybas_region", "")),
                    "hybas_main_bas": str(basin.get("hybas_main_bas", "")),
                    "hybas_sub_area": basin.get("hybas_sub_area", pd.NA),
                    "hybas_up_area": basin.get("hybas_up_area", pd.NA),
                    "basin_label_source": "HydroBASINS standard polygon spatial intersection",
                    "coverage_limitation": "Only coordinate-bearing records intersecting synced HydroBASINS polygons are included in the basin-labelled validation population.",
                }
            )
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / f"leave_hydrobasins_lev{HYBAS_LEVEL_TEXT}_retrained_metrics.csv", index=False)
    return out


def write_status(metrics: pd.DataFrame, label_summary: dict) -> None:
    if metrics.empty:
        status = "not generated"
        evidence = f"leave_hydrobasins_lev{HYBAS_LEVEL_TEXT}_retrained_metrics.csv with 0 endpoint-basin metrics; labelled rows {label_summary.get('labelled_rows', 0)}/{label_summary.get('total_rows', 0)}"
        action = "Inspect HydroBASINS polygon coverage, coordinate quality or eligibility thresholds before retrying."
    else:
        status = "generated"
        evidence = (
            f"leave_hydrobasins_lev{HYBAS_LEVEL_TEXT}_retrained_metrics.csv with {len(metrics)} endpoint-basin metrics; "
            f"HydroBASINS-labelled rows {label_summary.get('labelled_rows', 0)}/{label_summary.get('total_rows', 0)}; "
            f"unique level-{HYBAS_LEVEL_TEXT} basins {label_summary.get('unique_hybas_id', 0)}"
        )
        action = "Use as polygonal basin-transfer evidence and retain basin-level weakest-case reporting in Methods and Supplementary evidence."
    pd.DataFrame(
        [
            {
                "validation_check": f"HydroBASINS level-{HYBAS_LEVEL_TEXT} polygonal basin holdout",
                "status": status,
                "evidence": evidence,
                "interpretation_limit": action,
            }
        ]
    ).to_csv(TABLES / f"hydrobasins_lev{HYBAS_LEVEL_TEXT}_polygon_validation_check_status.csv", index=False)


def main() -> None:
    ensure_dirs()
    source_cols = load_source_feature_cols()
    numeric_cols = BASE_NUMERIC_PREFIX + source_cols
    log("loading hydrology-enhanced feature table")
    df = pd.read_csv(HYDRO_FEATURES, dtype=str, low_memory=False)
    df = add_model_features(df, numeric_cols)
    df = add_validation_groups(df)
    df, label_summary = add_hydrobasins_labels(df)
    metrics = run_hydrobasins_holdout(df, numeric_cols)
    write_status(metrics, label_summary)
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input": str(HYDRO_FEATURES),
        "hydrobasins_raw": str(HYDROBASINS_RAW),
        "hybas_level": HYBAS_LEVEL,
        "model_variant": MODEL_VARIANT,
        "max_iter": MAX_ITER,
        "random_state": RANDOM_STATE,
        "max_basins_per_target": MAX_BASINS_PER_TARGET,
        "min_test_n": MIN_TEST_N,
        "min_class_n": MIN_CLASS_N,
        "label_summary": label_summary,
        "outputs": {
            "point_labels": str(TABLES / f"hydrobasins_lev{HYBAS_LEVEL_TEXT}_point_labels.csv"),
            "assignment_summary": str(TABLES / f"hydrobasins_lev{HYBAS_LEVEL_TEXT}_assignment_summary.csv"),
            "metrics": str(TABLES / f"leave_hydrobasins_lev{HYBAS_LEVEL_TEXT}_retrained_metrics.csv"),
            "status": str(TABLES / f"hydrobasins_lev{HYBAS_LEVEL_TEXT}_polygon_validation_check_status.csv"),
        },
        "counts": {"hydrobasins_basin_rows": int(len(metrics))},
        "note": "No figures are generated. This workflow assigns monitoring coordinates to HydroBASINS polygons and performs retrained leave-basin transfer tests.",
    }
    (REPORTS / f"hydrobasins_lev{HYBAS_LEVEL_TEXT}_polygon_retrained_validation_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    log(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
