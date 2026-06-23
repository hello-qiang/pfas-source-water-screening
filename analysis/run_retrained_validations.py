from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from generate_validation_checks import (
    BASE_CATEGORICAL,
    BASE_NUMERIC_PREFIX,
    HYDRO_FEATURES,
    PROJECT,
    SOURCE_GROUP_PREFIXES,
    TABLES as STRESS_TABLES,
    TARGETS,
    add_model_features,
    ensure_dirs as ensure_stress_dirs,
    load_source_feature_cols,
    make_matrix,
    metrics,
    neutralize_source_group,
    target_eligible,
    target_y,
    top_overlap,
)


RANDOM_STATE = int(os.environ.get("PFAS_RETRAIN_RANDOM_STATE", "20260611"))
MAX_ITER = int(os.environ.get("PFAS_RETRAIN_MAX_ITER", "160"))
SPATIAL_FOLDS = int(os.environ.get("PFAS_RETRAIN_SPATIAL_FOLDS", "5"))
MAX_COUNTRIES_PER_TARGET = int(os.environ.get("PFAS_RETRAIN_MAX_COUNTRIES_PER_TARGET", "5"))
MIN_TEST_N = int(os.environ.get("PFAS_RETRAIN_MIN_TEST_N", "220"))
MIN_CLASS_N = int(os.environ.get("PFAS_RETRAIN_MIN_CLASS_N", "8"))
RUN_TEMPORAL = os.environ.get("PFAS_RETRAIN_RUN_TEMPORAL", "1") == "1"
RUN_SPATIAL = os.environ.get("PFAS_RETRAIN_RUN_SPATIAL", "1") == "1"
RUN_COUNTRY = os.environ.get("PFAS_RETRAIN_RUN_COUNTRY", "1") == "1"
RUN_ABLATION = os.environ.get("PFAS_RETRAIN_RUN_ABLATION", "1") == "1"
MODEL_VARIANT = os.environ.get("PFAS_RETRAIN_MODEL_VARIANT", "full")
TRANSFER_GUARDED_CATS = [
    c.strip()
    for c in os.environ.get(
        "PFAS_RETRAIN_TRANSFER_GUARDED_CATS",
        "country_cat,state_region_cat,country_analyte_cat",
    ).split(",")
    if c.strip()
]

OUT = PROJECT / "results" / (
    "retrained_validation"
    if MODEL_VARIANT == "full"
    else f"retrained_validation_{MODEL_VARIANT}"
)
TABLES = OUT / "tables"
REPORTS = OUT / "reports"


def ensure_dirs() -> None:
    ensure_stress_dirs()
    for path in [OUT, TABLES, REPORTS]:
        path.mkdir(parents=True, exist_ok=True)


def clean_country_label(value: object) -> str:
    text = "unknown" if value is None else str(value)
    text = text.replace("\u00a0", " ").strip()
    text = re.sub(r"\s*\([^)]*\)\s*$", "", text).strip()
    return text


def log(message: str) -> None:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def make_model(n_numeric: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=MAX_ITER,
        max_leaf_nodes=39,
        min_samples_leaf=20,
        l2_regularization=0.01,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        random_state=RANDOM_STATE,
        categorical_features=[False] * n_numeric + [True] * len(BASE_CATEGORICAL),
    )


def valid_eval(y: np.ndarray, min_n: int = MIN_TEST_N) -> bool:
    y = np.asarray(y).astype(int)
    return len(y) >= min_n and y.sum() >= MIN_CLASS_N and (len(y) - y.sum()) >= MIN_CLASS_N


def fit_predict(
    df: pd.DataFrame,
    target: str,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    numeric_cols: list[str],
) -> tuple[dict | None, np.ndarray | None, np.ndarray | None, object | None, dict | None, dict | None, object | None]:
    eligible, y_all = target_y(df, target)
    train_mask = eligible & train_mask
    test_mask = eligible & test_mask
    y_train = y_all[train_mask]
    y_test = y_all[test_mask]
    if not valid_eval(y_train, min_n=MIN_TEST_N) or not valid_eval(y_test, min_n=MIN_TEST_N):
        return None, None, None, None, None, None, None
    train = df.loc[train_mask].reset_index(drop=True)
    test = df.loc[test_mask].reset_index(drop=True)
    x_train, maps, medians, encoder = make_matrix(train, numeric_cols, fit=True)
    x_test, _, _, _ = make_matrix(test, numeric_cols, maps=maps, medians=medians, encoder=encoder)
    model = make_model(len(numeric_cols))
    model.fit(x_train, y_train)
    p_test = model.predict_proba(x_test)[:, 1]
    payload = {
        "n_train": int(len(y_train)),
        "train_positive_n": int(y_train.sum()),
        "train_positive_rate": float(y_train.mean()),
        "n_iter": int(getattr(model, "n_iter_", -1)),
    }
    payload.update(metrics(y_test, p_test))
    return payload, y_test, p_test, model, maps, medians, encoder


def add_validation_groups(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    lat = pd.to_numeric(out["lat"], errors="coerce")
    lon = pd.to_numeric(out["lon"], errors="coerce")
    out["lat_block_10deg_num"] = np.floor((lat + 90) / 10).astype("Int64")
    out["lon_block_10deg_num"] = np.floor((lon + 180) / 10).astype("Int64")
    out["spatial_block_10deg"] = out["lat_block_10deg_num"].astype(str) + "_" + out["lon_block_10deg_num"].astype(str)
    out["spatial_fold"] = (
        (out["lat_block_10deg_num"].fillna(-999).astype(int) * 37 + out["lon_block_10deg_num"].fillna(-999).astype(int) * 17)
        % SPATIAL_FOLDS
    )
    out["country_clean"] = out["country"].map(clean_country_label)
    out["year_num"] = pd.to_numeric(out["sample_year"], errors="coerce")
    return out


def apply_model_variant(df: pd.DataFrame) -> pd.DataFrame:
    if MODEL_VARIANT != "transfer_guarded":
        return df
    out = df.copy()
    for col in TRANSFER_GUARDED_CATS:
        if col in out.columns:
            out[col] = "unknown"
    return out


def row_common(target: str, validation_type: str, holdout: str) -> dict:
    return {
        "target": target,
        "endpoint": TARGETS[target]["label"],
        "validation_type": validation_type,
        "holdout": holdout,
        "model": "hydrology_enhanced_hgb_retrained",
        "model_variant": MODEL_VARIANT,
        "max_iter": MAX_ITER,
        "random_state": RANDOM_STATE,
    }


def run_temporal(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    rows = []
    if not RUN_TEMPORAL:
        return pd.DataFrame(rows)
    for target in TARGETS:
        log(f"temporal holdout: {target}")
        train_mask = (df["year_num"] <= 2020).to_numpy()
        test_mask = (df["year_num"] >= 2021).to_numpy()
        payload, *_ = fit_predict(df, target, train_mask, test_mask, numeric_cols)
        if payload is None:
            continue
        row = row_common(target, "prospective_temporal_holdout", "train<=2020_test>=2021")
        row.update(payload)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "temporal_retrained_holdout_metrics.csv", index=False)
    return out


def run_spatial(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    rows = []
    if not RUN_SPATIAL:
        return pd.DataFrame(rows)
    for target in TARGETS:
        for fold in range(SPATIAL_FOLDS):
            log(f"spatial block fold {fold + 1}/{SPATIAL_FOLDS}: {target}")
            test_mask = df["spatial_fold"].eq(fold).to_numpy()
            train_mask = ~test_mask
            payload, *_ = fit_predict(df, target, train_mask, test_mask, numeric_cols)
            if payload is None:
                continue
            row = row_common(target, "spatial_block_cv_10deg", f"fold_{fold}")
            row["spatial_fold"] = fold
            row.update(payload)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "spatial_block_retrained_cv_metrics.csv", index=False)
    return out


def eligible_countries(df: pd.DataFrame, target: str) -> list[str]:
    eligible = target_eligible(df, target)
    y_col = TARGETS[target]["y"]
    tmp_df = df.loc[eligible, ["country_clean", y_col]].copy()
    tmp_df[y_col] = pd.to_numeric(tmp_df[y_col], errors="coerce").fillna(0).astype(int)
    tmp = tmp_df.groupby("country_clean")[y_col].agg(["size", "sum"]).reset_index()
    tmp["negative_n"] = tmp["size"] - tmp["sum"]
    tmp = tmp[(tmp["size"] >= MIN_TEST_N) & (tmp["sum"] >= MIN_CLASS_N) & (tmp["negative_n"] >= MIN_CLASS_N)]
    tmp = tmp.sort_values("size", ascending=False).head(MAX_COUNTRIES_PER_TARGET)
    return tmp["country_clean"].astype(str).tolist()


def run_leave_country(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    rows = []
    if not RUN_COUNTRY:
        return pd.DataFrame(rows)
    for target in TARGETS:
        countries = eligible_countries(df, target)
        for country in countries:
            log(f"leave-country holdout: {target} / {country}")
            test_mask = df["country_clean"].astype(str).eq(country).to_numpy()
            train_mask = ~test_mask
            payload, *_ = fit_predict(df, target, train_mask, test_mask, numeric_cols)
            if payload is None:
                continue
            row = row_common(target, "leave_country_holdout", country)
            row.update(payload)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "leave_country_retrained_metrics.csv", index=False)
    return out


def run_source_ablation(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    rows = []
    if not RUN_ABLATION:
        return pd.DataFrame(rows)
    split = df["split"].fillna("train").astype(str).to_numpy()
    for target in TARGETS:
        log(f"source-class ablation, station split: {target}")
        train_mask = split == "train"
        test_mask = split == "test"
        payload, y_test, base_p, model, maps, medians, encoder = fit_predict(df, target, train_mask, test_mask, numeric_cols)
        if payload is None:
            continue
        base_metrics = {k: payload.get(k) for k in ["auc", "average_precision", "brier", "logloss"]}
        base_row = row_common(target, "station_split_source_class_ablation", "none")
        base_row.update(payload)
        base_row.update(
            {
                "ablation": "none",
                "mean_abs_probability_delta": 0.0,
                "mean_probability_delta": 0.0,
                "spearman_with_baseline": 1.0,
                "top500_overlap": 1.0,
                "delta_auc_vs_baseline": np.nan,
                "delta_average_precision_vs_baseline": np.nan,
                "delta_brier_vs_baseline": np.nan,
            }
        )
        rows.append(base_row)
        test = df.loc[target_eligible(df, target).to_numpy() & test_mask].reset_index(drop=True)
        for group, prefix in SOURCE_GROUP_PREFIXES.items():
            if not any(c.startswith(prefix) for c in numeric_cols):
                continue
            ablated = neutralize_source_group(test, prefix, numeric_cols)
            x_abl, _, _, _ = make_matrix(ablated, numeric_cols, maps=maps, medians=medians, encoder=encoder)
            p_abl = model.predict_proba(x_abl)[:, 1]
            row = row_common(target, "station_split_source_class_ablation", group)
            row["ablation"] = group
            row["mean_abs_probability_delta"] = float(np.mean(np.abs(base_p - p_abl)))
            row["mean_probability_delta"] = float(np.mean(p_abl - base_p))
            row["spearman_with_baseline"] = float(pd.Series(base_p).corr(pd.Series(p_abl), method="spearman"))
            row["top500_overlap"] = top_overlap(base_p, p_abl, min(500, max(1, len(base_p) // 100)))
            row.update({"n_train": payload["n_train"], "train_positive_n": payload["train_positive_n"], "train_positive_rate": payload["train_positive_rate"], "n_iter": payload["n_iter"]})
            row.update(metrics(y_test, p_abl))
            row["delta_auc_vs_baseline"] = (
                row["auc"] - base_metrics["auc"] if row["auc"] is not None and base_metrics["auc"] is not None else np.nan
            )
            row["delta_average_precision_vs_baseline"] = (
                row["average_precision"] - base_metrics["average_precision"]
                if row["average_precision"] is not None and base_metrics["average_precision"] is not None
                else np.nan
            )
            row["delta_brier_vs_baseline"] = (
                row["brier"] - base_metrics["brier"] if row["brier"] is not None and base_metrics["brier"] is not None else np.nan
            )
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "source_class_ablation_all_endpoints.csv", index=False)
    return out


def write_validation_check_status(temporal: pd.DataFrame, spatial: pd.DataFrame, country: pd.DataFrame, ablation: pd.DataFrame) -> pd.DataFrame:
    def gate_state(ran: bool, n_rows: int, generated: str = "generated", empty: str = "not generated") -> str:
        if not ran:
            return "skipped"
        return generated if n_rows else empty

    rows = [
        {
            "validation_check": "Temporal holdout",
            "status": gate_state(RUN_TEMPORAL, len(temporal)),
            "evidence": f"temporal_retrained_holdout_metrics.csv with {len(temporal)} endpoint metrics",
            "interpretation_limit": "Prospective temporal retraining evidence; report endpoint-specific strengths and limitations.",
        },
        {
            "validation_check": "Spatial-block validation",
            "status": gate_state(RUN_SPATIAL, len(spatial)),
            "evidence": f"spatial_block_retrained_cv_metrics.csv with {len(spatial)} endpoint-fold metrics",
            "interpretation_limit": "Spatial-block retraining evidence; report fold-level heterogeneity and weak-fold limits.",
        },
        {
            "validation_check": "Leave-region or leave-basin holdout",
            "status": gate_state(RUN_COUNTRY, len(country), generated="diagnostic"),
            "evidence": f"leave_country_retrained_metrics.csv with {len(country)} endpoint-country metrics",
            "interpretation_limit": "Country transfer is a governance-scale stress test; basin and hydro-region holdouts provide the water-system transfer anchor where available.",
        },
        {
            "validation_check": "Source-class ablation",
            "status": gate_state(RUN_ABLATION, len(ablation)),
            "evidence": f"source_class_ablation_all_endpoints.csv with {len(ablation)} endpoint/source rows",
            "interpretation_limit": "All-endpoint source-class ablation evidence; tabular release is independent of figure display choices.",
        },
    ]
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "retrained_validation_check_status.csv", index=False)
    return out


def update_central_gap(validation_check_status: pd.DataFrame) -> None:
    if MODEL_VARIANT != "full":
        return
    path = PROJECT / "results" / "public_validation_outputs" / "tables" / "public_validation_gap_audit.csv"
    if not path.exists():
        return
    gap = pd.read_csv(path)
    status = validation_check_status.set_index("validation_check")
    for validation_check in status.index:
        mask = gap["validation_check"].eq(validation_check)
        if not mask.any():
            continue
        gap.loc[mask, "status"] = status.loc[validation_check, "status"]
        gap.loc[mask, "evidence"] = "retrained_validation: " + str(status.loc[validation_check, "evidence"])
        gap.loc[mask, "next_action"] = str(status.loc[validation_check, "interpretation_limit"])
    path.write_text(gap.to_csv(index=False), encoding="utf-8")


def main() -> None:
    ensure_dirs()
    log("loading hydrology-enhanced feature table")
    source_cols = load_source_feature_cols()
    numeric_cols = BASE_NUMERIC_PREFIX + source_cols
    df = pd.read_csv(HYDRO_FEATURES, dtype=str, low_memory=False)
    log(f"loaded rows={len(df):,}, numeric_features={len(numeric_cols)}")
    df = add_model_features(df, numeric_cols)
    df = apply_model_variant(df)
    df = add_validation_groups(df)

    temporal = run_temporal(df, numeric_cols)
    spatial = run_spatial(df, numeric_cols)
    country = run_leave_country(df, numeric_cols)
    ablation = run_source_ablation(df, numeric_cols)
    validation_check_status = write_validation_check_status(temporal, spatial, country, ablation)
    update_central_gap(validation_check_status)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input": str(HYDRO_FEATURES),
        "max_iter": MAX_ITER,
        "random_state": RANDOM_STATE,
        "model_variant": MODEL_VARIANT,
        "transfer_guarded_categories": TRANSFER_GUARDED_CATS if MODEL_VARIANT == "transfer_guarded" else [],
        "spatial_folds": SPATIAL_FOLDS,
        "max_countries_per_target": MAX_COUNTRIES_PER_TARGET,
        "outputs": {
            "temporal": str(TABLES / "temporal_retrained_holdout_metrics.csv"),
            "spatial": str(TABLES / "spatial_block_retrained_cv_metrics.csv"),
            "country": str(TABLES / "leave_country_retrained_metrics.csv"),
            "source_ablation": str(TABLES / "source_class_ablation_all_endpoints.csv"),
            "validation_check_status": str(TABLES / "retrained_validation_check_status.csv"),
        },
        "counts": {
            "temporal_rows": int(len(temporal)),
            "spatial_rows": int(len(spatial)),
            "country_rows": int(len(country)),
            "source_ablation_rows": int(len(ablation)),
        },
        "note": "This script performs true retrained diagnostics without figure generation. It is intended to move validation checks beyond station-held-out stress diagnostics.",
    }
    (REPORTS / "retrained_validation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT / "README.md").write_text(
        "# public retrained validation\n\n"
        "Non-figure outputs for true retrained validation checks: prospective temporal holdout, "
        "10-degree spatial-block cross-validation, leave-country transfer tests and all-endpoint source-class ablations.\n",
        encoding="utf-8",
    )
    log(json.dumps(manifest["counts"], indent=2))
    log(str(OUT))


if __name__ == "__main__":
    main()
