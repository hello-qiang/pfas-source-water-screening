from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from generate_validation_checks import (
    BASE_NUMERIC_PREFIX,
    FEATURES,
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
HYDROSAT_INDEX = FEATURES / "hydrology" / "grdc_hydrosat_textfile_index.csv.gz"
HYDRO_PREFIX_LEN = int(os.environ.get("PFAS_RETRAIN_HYDROSAT_PREFIX_LEN", "6"))
MAX_REGIONS_PER_TARGET = int(os.environ.get("PFAS_RETRAIN_MAX_HYDROSAT_REGIONS_PER_TARGET", "5"))


def log(message: str) -> None:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)


def add_hydrosat_region(df: pd.DataFrame) -> pd.DataFrame:
    index = pd.read_csv(HYDROSAT_INDEX, dtype=str, low_memory=False)
    mapping = (
        index.dropna(subset=["linked_grdc_no", "hyd_no"])
        .drop_duplicates("linked_grdc_no")
        .set_index("linked_grdc_no")["hyd_no"]
    )
    out = df.copy()
    out["hydrosat_hyd_no"] = out["hydro_grdc_station_no"].astype(str).map(mapping)
    out["hydrosat_region"] = out["hydrosat_hyd_no"].str[:HYDRO_PREFIX_LEN]
    return out


def eligible_regions(df: pd.DataFrame, target: str) -> pd.DataFrame:
    eligible = target_eligible(df, target)
    y_col = TARGETS[target]["y"]
    tmp = df.loc[eligible.to_numpy(), ["hydrosat_region", y_col]].copy()
    tmp[y_col] = pd.to_numeric(tmp[y_col], errors="coerce").fillna(0).astype(int)
    grouped = tmp.groupby("hydrosat_region", dropna=False)[y_col].agg(["size", "sum"]).reset_index()
    grouped["negative_n"] = grouped["size"] - grouped["sum"]
    grouped = grouped[
        (grouped["hydrosat_region"].notna())
        & (grouped["size"] >= MIN_TEST_N)
        & (grouped["sum"] >= MIN_CLASS_N)
        & (grouped["negative_n"] >= MIN_CLASS_N)
    ].copy()
    grouped = grouped.sort_values(["size", "sum"], ascending=False).head(MAX_REGIONS_PER_TARGET)
    return grouped


def run_hydrosat_region_holdout(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    rows = []
    for target in TARGETS:
        regions = eligible_regions(df, target)
        for _, region in regions.iterrows():
            region_id = str(region["hydrosat_region"])
            log(f"leave-HydroSAT-region holdout: {target} / {region_id}")
            test_mask = df["hydrosat_region"].astype(str).eq(region_id).to_numpy()
            train_mask = ~test_mask
            payload, *_ = fit_predict(df, target, train_mask, test_mask, numeric_cols)
            if payload is None:
                continue
            row = row_common(target, "leave_hydrosat_region_holdout", region_id)
            row.update(payload)
            row.update(
                {
                    "hydrosat_region": region_id,
                    "hydrosat_prefix_len": HYDRO_PREFIX_LEN,
                    "region_label_level": "hyd_no_prefix",
                    "coverage_limitation": "Only records linked to a HydroSAT/GRDC hyd_no are eligible for region labels; this is closer to hydro-region validation than nearest-station holdout but still not a full polygonal basin-intersection workflow.",
                }
            )
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "leave_hydrosat_region_retrained_metrics.csv", index=False)
    return out


def write_status(metrics: pd.DataFrame, coverage_n: int, total_n: int) -> None:
    if metrics.empty:
        status = "not generated"
        evidence = "leave_hydrosat_region_retrained_metrics.csv with 0 endpoint-region metrics"
        action = "Inspect HydroSAT linkage coverage or lower eligibility thresholds before retrying."
    else:
        status = "generated"
        evidence = f"leave_hydrosat_region_retrained_metrics.csv with {len(metrics)} endpoint-region metrics; HydroSAT-linked row coverage {coverage_n}/{total_n}"
        action = "Hydro-region proxy evidence with coverage limits documented; interpret alongside polygonal basin validation where available."
    pd.DataFrame(
        [
            {
                "validation_check": "HydroSAT-linked region holdout",
                "status": status,
                "evidence": evidence,
                "interpretation_limit": action,
            }
        ]
    ).to_csv(TABLES / "hydrosat_region_validation_check_status.csv", index=False)


def main() -> None:
    ensure_dirs()
    source_cols = load_source_feature_cols()
    numeric_cols = BASE_NUMERIC_PREFIX + source_cols
    log("loading hydrology-enhanced feature table")
    df = pd.read_csv(HYDRO_FEATURES, dtype=str, low_memory=False)
    df = add_model_features(df, numeric_cols)
    df = add_validation_groups(df)
    df = add_hydrosat_region(df)
    coverage_n = int(df["hydrosat_region"].notna().sum())
    metrics = run_hydrosat_region_holdout(df, numeric_cols)
    write_status(metrics, coverage_n, len(df))
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input": str(HYDRO_FEATURES),
        "hydrosat_index": str(HYDROSAT_INDEX),
        "model_variant": MODEL_VARIANT,
        "max_iter": MAX_ITER,
        "random_state": RANDOM_STATE,
        "hydrosat_prefix_len": HYDRO_PREFIX_LEN,
        "max_regions_per_target": MAX_REGIONS_PER_TARGET,
        "hydrosat_linked_rows": coverage_n,
        "total_rows": int(len(df)),
        "coverage_share": float(coverage_n / len(df)) if len(df) else None,
        "outputs": {
            "metrics": str(TABLES / "leave_hydrosat_region_retrained_metrics.csv"),
            "status": str(TABLES / "hydrosat_region_validation_check_status.csv"),
        },
        "counts": {"hydrosat_region_rows": int(len(metrics))},
        "note": "HydroSAT-linked hyd_no prefix holdout. This improves hydro-region transfer evidence but should be described with coverage limits.",
    }
    (REPORTS / "hydrosat_region_retrained_validation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
