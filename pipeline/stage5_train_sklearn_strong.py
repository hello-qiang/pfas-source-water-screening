#!/usr/bin/env python3
import json
import math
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
LABELS = BASE / "features" / "training" / "site_year_analyte_labels.csv.gz"
OUT = BASE / "models" / "sklearn_strong"
PRED = BASE / "features" / "predictions"
REPORTS = BASE / "reports"

RANDOM_STATE = int(os.environ.get("PFAS_SKLEARN_RANDOM_STATE", "20260609"))
MAX_CATEGORIES = int(os.environ.get("PFAS_SKLEARN_MAX_CATEGORIES", "200"))
MAX_ITER = int(os.environ.get("PFAS_SKLEARN_MAX_ITER", "300"))
PERMUTATION_SAMPLE = int(os.environ.get("PFAS_SKLEARN_PERMUTATION_SAMPLE", "30000"))

NUMERIC_COLS = [
    "lat_num",
    "lon_num",
    "has_coord_num",
    "year_num",
    "year_missing",
    "log_n_records",
    "log_min_loq_ng_l",
    "log_mean_loq_ng_l",
]
CAT_COLS = [
    "source_cat",
    "matrix_cat",
    "analyte_cat",
    "country_cat",
    "state_region_cat",
    "decade_cat",
    "tile5_cat",
    "source_analyte_cat",
    "country_analyte_cat",
    "matrix_analyte_cat",
]
TARGETS = {
    "detection": "target_detected",
    "exceedance_4ngL": "target_exceed_4ngL",
    "exceedance_10ngL": "target_exceed_10ngL",
    "exceedance_70ngL": "target_exceed_70ngL",
}


def safe_text(value):
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def log1p_numeric(series):
    vals = numeric(series)
    vals = vals.where(vals >= 0)
    return np.log1p(vals)


def coord_tile(lat, lon, size):
    if pd.isna(lat) or pd.isna(lon):
        return "unknown"
    return "lat%s_lon%s" % (int(math.floor(float(lat) / size) * size), int(math.floor(float(lon) / size) * size))


def add_engineered_features(df):
    df = df.copy()
    df["lat_num"] = numeric(df.get("lat"))
    df["lon_num"] = numeric(df.get("lon"))
    df["has_coord_num"] = numeric(df.get("has_coord")).fillna(0.0)
    df["year_num"] = numeric(df.get("sample_year"))
    df["year_missing"] = df["year_num"].isna().astype(float)
    df["log_n_records"] = log1p_numeric(df.get("n_records"))
    df["log_min_loq_ng_l"] = log1p_numeric(df.get("min_loq_ng_l"))
    df["log_mean_loq_ng_l"] = log1p_numeric(df.get("mean_loq_ng_l"))

    year_for_decade = df["year_num"].fillna(-1).astype(int)
    df["decade_cat"] = np.where(year_for_decade >= 0, (year_for_decade // 10 * 10).astype(str) + "s", "unknown")

    base_text = {
        "source_cat": "source",
        "matrix_cat": "matrix",
        "analyte_cat": "analyte_name",
        "country_cat": "country",
        "state_region_cat": "state_region",
    }
    for out_col, src_col in base_text.items():
        df[out_col] = df.get(src_col, "").fillna("unknown").astype(str).str.lower().str.slice(0, 120)
        df[out_col] = df[out_col].where(df[out_col] != "", "unknown")

    df["tile5_cat"] = [
        coord_tile(lat, lon, 5.0)
        for lat, lon in zip(df["lat_num"].to_numpy(), df["lon_num"].to_numpy())
    ]
    df["source_analyte_cat"] = df["source_cat"] + "|" + df["analyte_cat"]
    df["country_analyte_cat"] = df["country_cat"] + "|" + df["analyte_cat"]
    df["matrix_analyte_cat"] = df["matrix_cat"] + "|" + df["analyte_cat"]
    return df


def target_mask_and_y(df, target):
    if target == "detection":
        eligible = (
            numeric(df.get("n_detections")).fillna(0)
            + numeric(df.get("n_censored")).fillna(0)
            + numeric(df.get("n_with_value_ng_l")).fillna(0)
        ) > 0
    else:
        eligible = numeric(df.get("n_with_value_ng_l")).fillna(0) > 0
    y = numeric(df[TARGETS[target]]).fillna(0).astype(int)
    return eligible.to_numpy(), y.to_numpy()


def build_category_maps(train_df):
    maps = {}
    for col in CAT_COLS:
        vc = train_df[col].fillna("unknown").astype(str).value_counts()
        keep = set(vc.head(max(1, MAX_CATEGORIES - 2)).index.tolist())
        keep.add("unknown")
        maps[col] = sorted(keep)
    return maps


def apply_category_maps(df, maps):
    out = pd.DataFrame(index=df.index)
    for col in CAT_COLS:
        keep = set(maps[col])
        values = df[col].fillna("unknown").astype(str)
        out[col] = values.where(values.isin(keep), "__other__")
    return out


def build_matrix(df, maps=None, medians=None, encoder=None, fit=False):
    numeric_df = df[NUMERIC_COLS].copy()
    if fit:
        medians = numeric_df.median(numeric_only=True).fillna(0.0).to_dict()
    numeric_df = numeric_df.fillna(medians)
    x_num = numeric_df.to_numpy(dtype=np.float64)

    if fit:
        maps = build_category_maps(df)
    cat_df = apply_category_maps(df, maps)
    if fit:
        encoder = OrdinalEncoder(dtype=np.float64, handle_unknown="use_encoded_value", unknown_value=-1)
        x_cat = encoder.fit_transform(cat_df[CAT_COLS])
    else:
        x_cat = encoder.transform(cat_df[CAT_COLS])
    x_cat = np.where(x_cat < 0, 0, x_cat)
    x = np.hstack([x_num, x_cat]).astype(np.float64, copy=False)
    return x, maps, medians, encoder


def metric_dict(y_true, proba):
    proba = np.clip(np.asarray(proba), 1e-8, 1.0 - 1e-8)
    pred = (proba >= 0.5).astype(int)
    out = {
        "n": int(len(y_true)),
        "positive_rate": float(np.mean(y_true)) if len(y_true) else None,
        "logloss": float(log_loss(y_true, proba, labels=[0, 1])) if len(y_true) else None,
        "brier": float(brier_score_loss(y_true, proba)) if len(y_true) else None,
        "accuracy_at_0_5": float(accuracy_score(y_true, pred)) if len(y_true) else None,
        "precision_at_0_5": float(precision_score(y_true, pred, zero_division=0)) if len(y_true) else None,
        "recall_at_0_5": float(recall_score(y_true, pred, zero_division=0)) if len(y_true) else None,
        "f1_at_0_5": float(f1_score(y_true, pred, zero_division=0)) if len(y_true) else None,
    }
    if len(np.unique(y_true)) > 1:
        out["auc"] = float(roc_auc_score(y_true, proba))
        out["average_precision"] = float(average_precision_score(y_true, proba))
    else:
        out["auc"] = None
        out["average_precision"] = None
    return out


def constant_metrics(y_true, p):
    return metric_dict(y_true, np.full(len(y_true), p, dtype=float))


def calibration_bins(y_true, proba, bins=10):
    out = []
    proba = np.asarray(proba)
    for i in range(bins):
        lo = i / float(bins)
        hi = (i + 1) / float(bins)
        if i == bins - 1:
            mask = (proba >= lo) & (proba <= hi)
        else:
            mask = (proba >= lo) & (proba < hi)
        if mask.sum() == 0:
            out.append({"bin": i, "n": 0, "mean_predicted": None, "observed_rate": None})
        else:
            out.append(
                {
                    "bin": i,
                    "n": int(mask.sum()),
                    "mean_predicted": float(proba[mask].mean()),
                    "observed_rate": float(y_true[mask].mean()),
                }
            )
    return out


def by_source_metrics(df, y_true, proba):
    out = {}
    for source, idx in df.groupby("source_cat").groups.items():
        idx = np.asarray(list(idx), dtype=int)
        if len(idx) < 20:
            continue
        out[source] = metric_dict(y_true[idx], proba[idx])
    return out


def permutation_importance(model, x_test, y_test, base_auc, rng):
    if base_auc is None or len(y_test) == 0:
        return []
    n = min(PERMUTATION_SAMPLE, len(y_test))
    sample_idx = rng.choice(len(y_test), size=n, replace=False) if n < len(y_test) else np.arange(len(y_test))
    xs = x_test[sample_idx].copy()
    ys = y_test[sample_idx]
    base = roc_auc_score(ys, model.predict_proba(xs)[:, 1]) if len(np.unique(ys)) > 1 else None
    if base is None:
        return []
    rows = []
    names = NUMERIC_COLS + CAT_COLS
    for j, name in enumerate(names):
        xp = xs.copy()
        rng.shuffle(xp[:, j])
        auc = roc_auc_score(ys, model.predict_proba(xp)[:, 1]) if len(np.unique(ys)) > 1 else None
        rows.append({"feature": name, "auc_after_permutation": float(auc), "auc_drop": float(base - auc)})
    rows.sort(key=lambda r: r["auc_drop"], reverse=True)
    return rows


def train_one(df, target):
    eligible, y_all = target_mask_and_y(df, target)
    split = df["split"].fillna("train").astype(str).to_numpy()
    train_mask = eligible & (split == "train")
    test_mask = eligible & (split == "test")
    train_df = df.loc[train_mask].reset_index(drop=True)
    test_df = df.loc[test_mask].reset_index(drop=True)
    y_train = y_all[train_mask]
    y_test = y_all[test_mask]
    x_train, maps, medians, encoder = build_matrix(train_df, fit=True)
    x_test, _, _, _ = build_matrix(test_df, maps=maps, medians=medians, encoder=encoder, fit=False)

    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=MAX_ITER,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=0.01,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=RANDOM_STATE,
        categorical_features=[False] * len(NUMERIC_COLS) + [True] * len(CAT_COLS),
    )
    model.fit(x_train, y_train)
    p_test = model.predict_proba(x_test)[:, 1]
    train_rate = float(np.mean(y_train))
    overall = metric_dict(y_test, p_test)
    rng = np.random.default_rng(RANDOM_STATE)
    perm = permutation_importance(model, x_test, y_test, overall.get("auc"), rng)

    payload = {
        "target": target,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "train_positive_rate": train_rate,
        "test_metrics": overall,
        "constant_baseline_test": constant_metrics(y_test, train_rate),
        "by_source": by_source_metrics(test_df.reset_index(drop=True), y_test, p_test),
        "calibration_bins": calibration_bins(y_test, p_test),
        "permutation_importance": perm,
        "model_params": model.get_params(),
        "n_iter": int(getattr(model, "n_iter_", -1)),
    }
    bundle = {
        "target": target,
        "feature_numeric": NUMERIC_COLS,
        "feature_categorical": CAT_COLS,
        "category_maps": maps,
        "numeric_medians": medians,
        "encoder": encoder,
        "model": model,
    }
    joblib.dump(bundle, OUT / ("%s_hist_gradient_boosting.joblib" % target), compress=3)
    (OUT / ("%s_hist_gradient_boosting_metrics.json" % target)).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload, bundle


def write_predictions(df, bundles):
    PRED.mkdir(parents=True, exist_ok=True)
    out = df[
        [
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
        ]
    ].copy()
    for target, bundle in bundles.items():
        x, _, _, _ = build_matrix(
            df,
            maps=bundle["category_maps"],
            medians=bundle["numeric_medians"],
            encoder=bundle["encoder"],
            fit=False,
        )
        out["p_sklearn_" + target] = bundle["model"].predict_proba(x)[:, 1]
    pred_path = PRED / "site_year_analyte_sklearn_strong_predictions.csv.gz"
    out.to_csv(pred_path, index=False, compression="gzip")
    top = out.sort_values("p_sklearn_exceedance_4ngL", ascending=False).head(1000)
    top_path = PRED / "top_site_year_analyte_sklearn_strong_candidates.csv"
    top.to_csv(top_path, index=False)
    return {"prediction_table": str(pred_path), "top_candidates": str(top_path)}


def main():
    if not LABELS.exists():
        raise SystemExit("missing Stage3 labels: %s" % LABELS)
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(LABELS, compression="gzip", dtype=str)
    df = add_engineered_features(df)
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input": str(LABELS),
        "sklearn_models": {},
        "targets": {},
        "params": {
            "max_categories": MAX_CATEGORIES,
            "max_iter": MAX_ITER,
            "permutation_sample": PERMUTATION_SAMPLE,
            "random_state": RANDOM_STATE,
        },
    }
    bundles = {}
    for target in TARGETS:
        metrics, bundle = train_one(df, target)
        summary["targets"][target] = metrics
        summary["sklearn_models"][target] = str(OUT / ("%s_hist_gradient_boosting.joblib" % target))
        bundles[target] = bundle
        print(json.dumps({target: metrics["test_metrics"]}, ensure_ascii=False), flush=True)
    summary["outputs"] = write_predictions(df, bundles)
    (REPORTS / "sklearn_strong_training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (REPORTS / "stage5_sklearn_strong.done").write_text(datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
