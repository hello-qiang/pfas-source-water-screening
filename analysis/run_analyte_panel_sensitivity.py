from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from generate_validation_checks import (
    BASE_NUMERIC_PREFIX,
    HYDRO_FEATURES,
    PROJECT,
    TARGETS,
    add_model_features,
    load_source_feature_cols,
)
from run_retrained_validations import (
    MAX_ITER,
    RANDOM_STATE,
    SPATIAL_FOLDS,
    add_validation_groups,
    fit_predict,
    row_common,
)


OUT = PROJECT / "results" / "retrained_validation"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"
RUN_SPATIAL = os.environ.get("PFAS_PANEL_RUN_SPATIAL", "1") == "1"
RUN_TEMPORAL = os.environ.get("PFAS_PANEL_RUN_TEMPORAL", "1") == "1"
RUN_STATION = os.environ.get("PFAS_PANEL_RUN_STATION", "1") == "1"


PANELS = {
    "regulatory_core_4": ["PFOA", "PFOS", "PFHXS", "PFNA"],
    "legacy_two": ["PFOA", "PFOS"],
    "common_eight": ["PFOA", "PFOS", "PFHXS", "PFNA", "PFBS", "PFHXA", "PFHPA", "PFBA"],
    "carboxylate_common": ["PFOA", "PFNA", "PFHXA", "PFHPA", "PFBA"],
}


def log(message: str) -> None:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)


def canonical_analyte(value: object) -> str:
    text = str(value or "").upper()
    if "PFOSA" in text or "SULFONAMIDE" in text:
        return "OTHER"
    if "PFOA" in text or "PERFLUOROOCTANOIC ACID" in text:
        return "PFOA"
    if (
        "PFOS" in text
        or "PERFLUOROOCTANE SULFONIC ACID" in text
        or "PERFLUOROOCTANE SULFONATE" in text
        or "PERFLUOROOCTANESULFONIC ACID" in text
        or "PERFLUOROOCTANESULFONATE" in text
    ):
        return "PFOS"
    if "PFHXS" in text or "PERFLUOROHEXANESULFONIC" in text or "PERFLUOROHEXANE SULFONIC" in text:
        return "PFHXS"
    if "PFNA" in text or "PERFLUORONONANOIC ACID" in text:
        return "PFNA"
    if "PFBS" in text or "PERFLUOROBUTANESULFONIC" in text:
        return "PFBS"
    if "PFHXA" in text or "PERFLUOROHEXANOIC ACID" in text:
        return "PFHXA"
    if "PFHPA" in text or "PERFLUOROHEPTANOIC ACID" in text:
        return "PFHPA"
    if "PFBA" in text or "PERFLUOROBUTANOIC ACID" in text:
        return "PFBA"
    if "PFDA" in text or "PERFLUORODECANOIC ACID" in text:
        return "PFDA"
    return "OTHER"


def panel_frame(df: pd.DataFrame, panel_key: str) -> pd.DataFrame:
    keep = set(PANELS[panel_key])
    return df[df["canonical_analyte"].isin(keep)].copy()


def add_panel_common(row: dict, panel_key: str, df_panel: pd.DataFrame) -> dict:
    row.update(
        {
            "panel": panel_key,
            "panel_analytes": ";".join(PANELS[panel_key]),
            "panel_rows": int(len(df_panel)),
            "panel_unique_canonical_analytes": int(df_panel["canonical_analyte"].nunique()),
        }
    )
    return row


def run_station(df_panel: pd.DataFrame, panel_key: str, target: str, numeric_cols: list[str]) -> list[dict]:
    if not RUN_STATION:
        return []
    split = df_panel["split"].fillna("train").astype(str)
    payload, *_ = fit_predict(
        df_panel,
        target,
        split.eq("train").to_numpy(),
        split.eq("test").to_numpy(),
        numeric_cols,
    )
    if payload is None:
        return []
    row = row_common(target, "analyte_panel_station_split", "station_hash_test")
    row.update(payload)
    return [add_panel_common(row, panel_key, df_panel)]


def run_temporal(df_panel: pd.DataFrame, panel_key: str, target: str, numeric_cols: list[str]) -> list[dict]:
    if not RUN_TEMPORAL:
        return []
    payload, *_ = fit_predict(
        df_panel,
        target,
        (df_panel["year_num"] <= 2020).to_numpy(),
        (df_panel["year_num"] >= 2021).to_numpy(),
        numeric_cols,
    )
    if payload is None:
        return []
    row = row_common(target, "analyte_panel_temporal_holdout", "train<=2020_test>=2021")
    row.update(payload)
    return [add_panel_common(row, panel_key, df_panel)]


def run_spatial(df_panel: pd.DataFrame, panel_key: str, target: str, numeric_cols: list[str]) -> list[dict]:
    rows = []
    if not RUN_SPATIAL:
        return rows
    for fold in range(SPATIAL_FOLDS):
        payload, *_ = fit_predict(
            df_panel,
            target,
            ~df_panel["spatial_fold"].eq(fold).to_numpy(),
            df_panel["spatial_fold"].eq(fold).to_numpy(),
            numeric_cols,
        )
        if payload is None:
            continue
        row = row_common(target, "analyte_panel_spatial_block_cv_10deg", f"fold_{fold}")
        row["spatial_fold"] = fold
        row.update(payload)
        rows.append(add_panel_common(row, panel_key, df_panel))
    return rows


def run_panel_sensitivity(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    rows = []
    for panel_key in PANELS:
        df_panel = panel_frame(df, panel_key)
        log(f"panel {panel_key}: rows={len(df_panel):,}")
        for target in TARGETS:
            log(f"panel {panel_key}: {target}")
            rows.extend(run_station(df_panel, panel_key, target, numeric_cols))
            rows.extend(run_temporal(df_panel, panel_key, target, numeric_cols))
            rows.extend(run_spatial(df_panel, panel_key, target, numeric_cols))
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "analyte_panel_retrained_metrics.csv", index=False)
    return out


def summarize(metrics: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    if metrics.empty:
        out = pd.DataFrame()
        out.to_csv(TABLES / "analyte_panel_sensitivity_summary.csv", index=False)
        return out
    rows = []
    for panel_key in PANELS:
        df_panel = panel_frame(df, panel_key)
        for target in TARGETS:
            sub = metrics[(metrics["panel"].eq(panel_key)) & (metrics["target"].eq(target))]
            if sub.empty:
                continue
            row = {
                "panel": panel_key,
                "panel_analytes": ";".join(PANELS[panel_key]),
                "target": target,
                "endpoint": TARGETS[target]["label"],
                "panel_rows": int(len(df_panel)),
                "station_auc": np.nan,
                "temporal_auc": np.nan,
                "spatial_auc_mean": np.nan,
                "spatial_auc_min": np.nan,
                "spatial_folds_evaluated": 0,
            }
            station = sub[sub["validation_type"].eq("analyte_panel_station_split")]
            if not station.empty:
                row["station_auc"] = float(station.iloc[0]["auc"])
                row["station_average_precision"] = float(station.iloc[0]["average_precision"])
                row["station_test_n"] = int(station.iloc[0]["n"])
            temporal = sub[sub["validation_type"].eq("analyte_panel_temporal_holdout")]
            if not temporal.empty:
                row["temporal_auc"] = float(temporal.iloc[0]["auc"])
                row["temporal_average_precision"] = float(temporal.iloc[0]["average_precision"])
                row["temporal_test_n"] = int(temporal.iloc[0]["n"])
            spatial = sub[sub["validation_type"].eq("analyte_panel_spatial_block_cv_10deg")]
            if not spatial.empty:
                row["spatial_auc_mean"] = float(spatial["auc"].mean())
                row["spatial_auc_min"] = float(spatial["auc"].min())
                row["spatial_folds_evaluated"] = int(len(spatial))
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "analyte_panel_sensitivity_summary.csv", index=False)
    return out


def write_status(metrics: pd.DataFrame, summary: pd.DataFrame) -> None:
    status = "generated" if not metrics.empty else "not generated"
    evidence = (
        f"analyte_panel_retrained_metrics.csv with {len(metrics)} validation rows; "
        f"analyte_panel_sensitivity_summary.csv with {len(summary)} panel-target rows"
    )
    action = "Use to test whether endpoint conclusions depend on the retained PFAS panel; report weak panel-target combinations explicitly."
    pd.DataFrame(
        [
            {
                "validation_check": "Analyte-panel sensitivity",
                "status": status,
                "evidence": evidence,
                "interpretation_limit": action,
            }
        ]
    ).to_csv(TABLES / "analyte_panel_validation_check_status.csv", index=False)


def main() -> None:
    ensure_dirs()
    source_cols = load_source_feature_cols()
    numeric_cols = BASE_NUMERIC_PREFIX + source_cols
    log("loading hydrology-enhanced feature table")
    df = pd.read_csv(HYDRO_FEATURES, dtype=str, low_memory=False)
    df = add_model_features(df, numeric_cols)
    df = add_validation_groups(df)
    df["canonical_analyte"] = df["analyte_name"].map(canonical_analyte)
    metrics = run_panel_sensitivity(df, numeric_cols)
    summary = summarize(metrics, df)
    write_status(metrics, summary)
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input": str(HYDRO_FEATURES),
        "panels": PANELS,
        "max_iter": MAX_ITER,
        "random_state": RANDOM_STATE,
        "run_station": RUN_STATION,
        "run_temporal": RUN_TEMPORAL,
        "run_spatial": RUN_SPATIAL,
        "outputs": {
            "metrics": str(TABLES / "analyte_panel_retrained_metrics.csv"),
            "summary": str(TABLES / "analyte_panel_sensitivity_summary.csv"),
            "status": str(TABLES / "analyte_panel_validation_check_status.csv"),
        },
        "counts": {
            "metric_rows": int(len(metrics)),
            "summary_rows": int(len(summary)),
        },
    }
    (REPORTS / "analyte_panel_sensitivity_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
