#!/usr/bin/env python3
import json
import os
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import OrdinalEncoder


BASE = Path(os.environ.get("BASE", str(Path.home() / "PFAS_Global_Risk_Atlas_data")))
INPUT = Path(os.environ.get(
    "PFAS_SOURCE_MODEL_INPUT",
    str(BASE / "features" / "source_pressure" / "site_year_analyte_source_pressure.csv.gz"),
))
FEATURE_COLS_JSON = Path(os.environ.get(
    "PFAS_SOURCE_MODEL_FEATURE_COLS_JSON",
    str(BASE / "features" / "source_pressure" / "source_pressure_feature_columns.json"),
))
OUT = Path(os.environ.get("PFAS_SOURCE_MODEL_OUT", str(BASE / "models" / "source_pressure")))
PRED = Path(os.environ.get("PFAS_SOURCE_MODEL_PRED", str(BASE / "features" / "predictions")))
REPORTS = BASE / "reports"
MODEL_FILENAME_TEMPLATE = os.environ.get("PFAS_SOURCE_MODEL_FILENAME_TEMPLATE", "{target}_source_pressure_hgb.joblib")
REPORT_FILENAME = os.environ.get("PFAS_SOURCE_MODEL_REPORT", "source_pressure_model_training_summary.json")
DONE_FILENAME = os.environ.get("PFAS_SOURCE_MODEL_DONE", "stage11_source_pressure_model.done")
PREDICTION_FILENAME = os.environ.get(
    "PFAS_SOURCE_MODEL_PREDICTION_TABLE",
    "site_year_analyte_source_pressure_model_predictions.csv.gz",
)
TOP_CANDIDATES_FILENAME = os.environ.get(
    "PFAS_SOURCE_MODEL_TOP_CANDIDATES",
    "top_site_year_analyte_source_pressure_candidates.csv",
)
PROB_PREFIX = os.environ.get("PFAS_SOURCE_MODEL_PROB_PREFIX", "p_source_pressure_")

RANDOM_STATE = 20260609
MAX_ITER = int(os.environ.get("PFAS_SOURCE_PRESSURE_MAX_ITER", "400"))
MAX_CATEGORIES = int(os.environ.get("PFAS_SOURCE_PRESSURE_MAX_CATEGORIES", "140"))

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
BASE_NUMERIC_PREFIX = [
    "lat_num",
    "lon_num",
    "year_num",
    "year_missing",
    "log_n_records",
] + SPATIAL_NUMERIC
BASE_CATEGORICAL = [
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
TARGETS = {
    "detection": "target_detected",
    "exceedance_4ngL": "target_exceed_4ngL",
    "exceedance_10ngL": "target_exceed_10ngL",
    "exceedance_70ngL": "target_exceed_70ngL",
}


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def log1p_numeric(series):
    vals = numeric(series)
    vals = vals.where(vals >= 0)
    return np.log1p(vals)


def load_source_feature_cols():
    if not FEATURE_COLS_JSON.exists():
        return []
    return json.loads(FEATURE_COLS_JSON.read_text(encoding="utf-8"))


def add_features(df, source_numeric):
    df = df.copy()
    df["lat_num"] = numeric(df.get("lat"))
    df["lon_num"] = numeric(df.get("lon"))
    df["year_num"] = numeric(df.get("sample_year"))
    df["year_missing"] = df["year_num"].isna().astype(float)
    df["log_n_records"] = log1p_numeric(df.get("n_records"))
    ydec = df["year_num"].fillna(-1).astype(int)
    df["decade_cat"] = np.where(ydec >= 0, (ydec // 10 * 10).astype(str) + "s", "unknown")
    for col in SPATIAL_NUMERIC + source_numeric:
        df[col] = numeric(df.get(col))
    for out_col, src_col in [
        ("source_cat", "source"),
        ("matrix_cat", "matrix"),
        ("analyte_cat", "analyte_name"),
        ("country_cat", "country"),
        ("state_region_cat", "state_region"),
    ]:
        df[out_col] = df.get(src_col, "").fillna("unknown").astype(str).str.lower().str.slice(0, 120)
        df[out_col] = df[out_col].where(df[out_col] != "", "unknown")
    df["matrix_analyte_cat"] = df["matrix_cat"] + "|" + df["analyte_cat"]
    df["country_analyte_cat"] = df["country_cat"] + "|" + df["analyte_cat"]
    for out_col, src_col in [
        ("copernicus_lc_class_cat", "copernicus_lc_class_2019"),
        ("esa_worldcover_2021_class_cat", "esa_worldcover_2021_class"),
        ("ghsl_smod_2020_cat", "ghsl_smod_2020"),
    ]:
        vals = numeric(df.get(src_col)).round().astype("Int64").astype(str)
        df[out_col] = vals.replace("<NA>", "unknown")
    return df


def target_mask_y(df, target):
    if target == "detection":
        eligible = (
            numeric(df.get("n_with_value_ng_l")).fillna(0)
            + numeric(df.get("target_detected")).fillna(0)
        ) > 0
    else:
        eligible = numeric(df.get("n_with_value_ng_l")).fillna(0) > 0
    return eligible.to_numpy(), numeric(df[TARGETS[target]]).fillna(0).astype(int).to_numpy()


def category_maps(train):
    maps = {}
    for col in BASE_CATEGORICAL:
        vc = train[col].fillna("unknown").astype(str).value_counts()
        keep = set(vc.head(max(1, MAX_CATEGORIES - 2)).index.tolist())
        keep.add("unknown")
        maps[col] = sorted(keep)
    return maps


def matrix(df, numeric_cols, maps=None, medians=None, encoder=None, fit=False):
    num = df[numeric_cols].copy()
    if fit:
        medians = num.median(numeric_only=True).fillna(0.0).to_dict()
    num = num.fillna(medians)
    if fit:
        maps = category_maps(df)
    cat = pd.DataFrame(index=df.index)
    for col in BASE_CATEGORICAL:
        keep = set(maps[col])
        vals = df[col].fillna("unknown").astype(str)
        cat[col] = vals.where(vals.isin(keep), "__other__")
    if fit:
        encoder = OrdinalEncoder(dtype=np.float64, handle_unknown="use_encoded_value", unknown_value=-1)
        xcat = encoder.fit_transform(cat[BASE_CATEGORICAL])
    else:
        xcat = encoder.transform(cat[BASE_CATEGORICAL])
    xcat = np.where(xcat < 0, 0, xcat)
    return np.hstack([num.to_numpy(dtype=np.float64), xcat]), maps, medians, encoder


def metrics(y, p):
    p = np.clip(np.asarray(p), 1e-8, 1.0 - 1e-8)
    pred = (p >= 0.5).astype(int)
    out = {
        "n": int(len(y)),
        "positive_rate": float(np.mean(y)) if len(y) else None,
        "logloss": float(log_loss(y, p, labels=[0, 1])) if len(y) else None,
        "brier": float(brier_score_loss(y, p)) if len(y) else None,
        "accuracy_at_0_5": float(accuracy_score(y, pred)) if len(y) else None,
        "precision_at_0_5": float(precision_score(y, pred, zero_division=0)) if len(y) else None,
        "recall_at_0_5": float(recall_score(y, pred, zero_division=0)) if len(y) else None,
        "f1_at_0_5": float(f1_score(y, pred, zero_division=0)) if len(y) else None,
    }
    if len(np.unique(y)) > 1:
        out["auc"] = float(roc_auc_score(y, p))
        out["average_precision"] = float(average_precision_score(y, p))
    else:
        out["auc"] = None
        out["average_precision"] = None
    return out


def calibration(y, p):
    rows = []
    p = np.asarray(p)
    for i in range(10):
        lo = i / 10.0
        hi = (i + 1) / 10.0
        mask = (p >= lo) & (p <= hi if i == 9 else p < hi)
        rows.append(
            {
                "bin": i,
                "n": int(mask.sum()),
                "mean_predicted": float(p[mask].mean()) if mask.sum() else None,
                "observed_rate": float(y[mask].mean()) if mask.sum() else None,
            }
        )
    return rows


def train_target(df, target, numeric_cols):
    eligible, y = target_mask_y(df, target)
    split = df["split"].fillna("train").astype(str).to_numpy()
    tr = eligible & (split == "train")
    te = eligible & (split == "test")
    train = df.loc[tr].reset_index(drop=True)
    test = df.loc[te].reset_index(drop=True)
    ytr = y[tr]
    yte = y[te]
    xtr, maps, medians, enc = matrix(train, numeric_cols, fit=True)
    xte, _, _, _ = matrix(test, numeric_cols, maps=maps, medians=medians, encoder=enc, fit=False)
    model = HistGradientBoostingClassifier(
        learning_rate=0.04,
        max_iter=MAX_ITER,
        max_leaf_nodes=39,
        min_samples_leaf=20,
        l2_regularization=0.01,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=24,
        random_state=RANDOM_STATE,
        categorical_features=[False] * len(numeric_cols) + [True] * len(BASE_CATEGORICAL),
    )
    model.fit(xtr, ytr)
    pte = model.predict_proba(xte)[:, 1]
    train_rate = float(np.mean(ytr))
    payload = {
        "target": target,
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        "train_positive_rate": train_rate,
        "test_metrics": metrics(yte, pte),
        "constant_baseline_test": metrics(yte, np.full(len(yte), train_rate)),
        "calibration_bins": calibration(yte, pte),
        "n_iter": int(getattr(model, "n_iter_", -1)),
    }
    bundle = {
        "model": model,
        "maps": maps,
        "medians": medians,
        "encoder": enc,
        "numeric": numeric_cols,
        "categorical": BASE_CATEGORICAL,
    }
    joblib.dump(bundle, OUT / MODEL_FILENAME_TEMPLATE.format(target=target), compress=3)
    return payload, bundle


def write_predictions(df, bundles, numeric_cols, source_numeric):
    keep = [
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
    ] + SPATIAL_NUMERIC + source_numeric + ["copernicus_lc_class_2019", "esa_worldcover_2021_class", "ghsl_smod_2020"]
    out = df[[c for c in keep if c in df.columns]].copy()
    for target, bundle in bundles.items():
        x, _, _, _ = matrix(df, numeric_cols, maps=bundle["maps"], medians=bundle["medians"], encoder=bundle["encoder"], fit=False)
        out[PROB_PREFIX + target] = bundle["model"].predict_proba(x)[:, 1]
    path = PRED / PREDICTION_FILENAME
    out.to_csv(path, index=False, compression="gzip")
    top_path = PRED / TOP_CANDIDATES_FILENAME
    out.sort_values(PROB_PREFIX + "exceedance_4ngL", ascending=False).head(1000).to_csv(top_path, index=False)
    return {"prediction_table": str(path), "top_candidates": str(top_path)}


def main():
    if not INPUT.exists():
        raise SystemExit("missing source pressure training table: %s" % INPUT)
    OUT.mkdir(parents=True, exist_ok=True)
    PRED.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    source_numeric = [c for c in load_source_feature_cols() if c]
    numeric_cols = BASE_NUMERIC_PREFIX + source_numeric
    df = pd.read_csv(INPUT, compression="gzip", dtype=str)
    df = add_features(df, source_numeric)
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input": str(INPUT),
        "coordinate_rows": int(len(df)),
        "numeric_feature_count": int(len(numeric_cols)),
        "source_pressure_feature_count": int(len(source_numeric)),
        "source_pressure_features": source_numeric,
        "targets": {},
        "models": {},
    }
    bundles = {}
    for target in TARGETS:
        payload, bundle = train_target(df, target, numeric_cols)
        summary["targets"][target] = payload
        summary["models"][target] = str(OUT / MODEL_FILENAME_TEMPLATE.format(target=target))
        bundles[target] = bundle
        print(json.dumps({target: payload["test_metrics"]}, ensure_ascii=False), flush=True)
    summary["outputs"] = write_predictions(df, bundles, numeric_cols, source_numeric)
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
