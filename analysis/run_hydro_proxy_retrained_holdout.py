from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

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
MAX_HYDRO_STATIONS_PER_TARGET = int(os.environ.get("PFAS_RETRAIN_MAX_HYDRO_STATIONS_PER_TARGET", "5"))


def log(message: str) -> None:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)


def eligible_hydro_stations(df: pd.DataFrame, target: str) -> pd.DataFrame:
    eligible = target_eligible(df, target)
    y_col = TARGETS[target]["y"]
    cols = [
        "hydro_grdc_station_no",
        "hydro_grdc_station_name",
        "hydro_grdc_river_name",
        "hydro_grdc_country",
        y_col,
    ]
    tmp = df.loc[eligible.to_numpy(), cols].copy()
    tmp[y_col] = pd.to_numeric(tmp[y_col], errors="coerce").fillna(0).astype(int)
    grouped = (
        tmp.groupby(
            [
                "hydro_grdc_station_no",
                "hydro_grdc_station_name",
                "hydro_grdc_river_name",
                "hydro_grdc_country",
            ],
            dropna=False,
        )[y_col]
        .agg(["size", "sum"])
        .reset_index()
    )
    grouped["negative_n"] = grouped["size"] - grouped["sum"]
    grouped = grouped[
        (grouped["hydro_grdc_station_no"].notna())
        & (grouped["size"] >= MIN_TEST_N)
        & (grouped["sum"] >= MIN_CLASS_N)
        & (grouped["negative_n"] >= MIN_CLASS_N)
    ].copy()
    grouped = grouped.sort_values(["size", "sum"], ascending=False).head(MAX_HYDRO_STATIONS_PER_TARGET)
    return grouped


def run_hydro_station_holdout(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        stations = eligible_hydro_stations(df, target)
        for _, station in stations.iterrows():
            station_no = str(station["hydro_grdc_station_no"])
            log(f"leave-GRDC-station holdout: {target} / {station_no}")
            test_mask = df["hydro_grdc_station_no"].astype(str).eq(station_no).to_numpy()
            train_mask = ~test_mask
            payload, *_ = fit_predict(df, target, train_mask, test_mask, numeric_cols)
            if payload is None:
                continue
            row = row_common(target, "leave_grdc_station_holdout", station_no)
            row.update(payload)
            row.update(
                {
                    "hydro_grdc_station_no": station_no,
                    "hydro_grdc_station_name": str(station["hydro_grdc_station_name"]),
                    "hydro_grdc_river_name": str(station["hydro_grdc_river_name"]),
                    "hydro_grdc_country": str(station["hydro_grdc_country"]),
                    "proxy_level": "nearest_grdc_station",
                    "proxy_limitation": "Nearest-station hydrologic proxy, not a routed HydroBASINS or GRDC basin boundary holdout.",
                }
            )
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "leave_grdc_station_retrained_metrics.csv", index=False)
    return out


def write_status(metrics: pd.DataFrame) -> None:
    if metrics.empty:
        status = "not generated"
        evidence = "leave_grdc_station_retrained_metrics.csv with 0 endpoint-station metrics"
        action = "Inspect hydrology fields or lower eligibility thresholds before retrying."
    else:
        status = "generated"
        evidence = f"leave_grdc_station_retrained_metrics.csv with {len(metrics)} endpoint-station metrics"
        action = "Hydrologic-proxy transfer diagnostic; interpret alongside HydroSAT-linked and HydroBASINS polygonal holdouts where available."
    pd.DataFrame(
        [
            {
                "validation_check": "Hydro-proxy holdout",
                "status": status,
                "evidence": evidence,
                "interpretation_limit": action,
            }
        ]
    ).to_csv(TABLES / "hydro_proxy_validation_check_status.csv", index=False)


def main() -> None:
    ensure_dirs()
    source_cols = load_source_feature_cols()
    numeric_cols = BASE_NUMERIC_PREFIX + source_cols
    log("loading hydrology-enhanced feature table")
    df = pd.read_csv(HYDRO_FEATURES, dtype=str, low_memory=False)
    df = add_model_features(df, numeric_cols)
    df = add_validation_groups(df)
    metrics = run_hydro_station_holdout(df, numeric_cols)
    write_status(metrics)
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input": str(HYDRO_FEATURES),
        "model_variant": MODEL_VARIANT,
        "max_iter": MAX_ITER,
        "random_state": RANDOM_STATE,
        "max_hydro_stations_per_target": MAX_HYDRO_STATIONS_PER_TARGET,
        "outputs": {
            "metrics": str(TABLES / "leave_grdc_station_retrained_metrics.csv"),
            "status": str(TABLES / "hydro_proxy_validation_check_status.csv"),
        },
        "counts": {"hydro_proxy_rows": int(len(metrics))},
        "note": "This is a nearest-GRDC-station hydro-proxy holdout. It improves transfer evidence but does not replace routed basin or hydro-region validation.",
    }
    (REPORTS / "hydro_proxy_retrained_validation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
