from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import OrdinalEncoder


PROJECT = Path(__file__).resolve().parents[1]
SYNC = PROJECT / "results" / "hpc_results_sync"
FEATURES = SYNC / "features"
PREDICTIONS = FEATURES / "predictions" / "site_year_analyte_source_pressure_hydrology_model_predictions.csv.gz"
LABELS = FEATURES / "training" / "site_year_analyte_labels.csv.gz"
HYDRO_FEATURES = FEATURES / "hydrology" / "site_year_analyte_source_pressure_hydrology.csv.gz"
FEATURE_COLS = FEATURES / "hydrology" / "source_pressure_hydrology_feature_columns.json"

OUT = PROJECT / "results" / "validation_checks"
FIGURES = OUT / "figures"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"

RANDOM_STATE = 20260611
MAX_ITER = int(os.environ.get("PFAS_VALIDATION_MAX_ITER", "160"))
MAX_CATEGORIES = int(os.environ.get("PFAS_VALIDATION_MAX_CATEGORIES", "120"))
MIN_GROUP_N = int(os.environ.get("PFAS_VALIDATION_MIN_GROUP_N", "120"))
MIN_GROUP_CLASS_N = int(os.environ.get("PFAS_VALIDATION_MIN_GROUP_CLASS_N", "8"))
MAKE_FIGURES = os.environ.get("PFAS_VALIDATION_MAKE_FIGURES", "0") == "1"

TARGETS = {
    "detection": {
        "label": "Detection",
        "y": "target_detected",
        "p": "p_source_pressure_hydrology_detection",
        "threshold": None,
    },
    "exceedance_4ngL": {
        "label": "4 ng/L",
        "y": "target_exceed_4ngL",
        "p": "p_source_pressure_hydrology_exceedance_4ngL",
        "threshold": 4,
    },
    "exceedance_10ngL": {
        "label": "10 ng/L",
        "y": "target_exceed_10ngL",
        "p": "p_source_pressure_hydrology_exceedance_10ngL",
        "threshold": 10,
    },
    "exceedance_70ngL": {
        "label": "70 ng/L",
        "y": "target_exceed_70ngL",
        "p": "p_source_pressure_hydrology_exceedance_70ngL",
        "threshold": 70,
    },
}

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
SOURCE_GROUP_PREFIXES = {
    "all_sources": "src_all_sources_",
    "airport": "src_airport_",
    "wastewater": "src_wastewater_",
    "npdes": "src_npdes_",
    "pfas_industry": "src_pfas_industry_",
    "pfas_waste": "src_pfas_waste_",
    "known_pfas_site": "src_pfas_known_site_",
    "regulated_facility": "src_regulated_facility_",
}


def ensure_dirs() -> None:
    for path in [OUT, FIGURES, TABLES, REPORTS]:
        path.mkdir(parents=True, exist_ok=True)


def numeric(series: pd.Series | None) -> pd.Series:
    if series is None:
        return pd.Series(dtype=float)
    return pd.to_numeric(series, errors="coerce")


def log1p_numeric(series: pd.Series | None) -> pd.Series:
    vals = numeric(series)
    vals = vals.where(vals >= 0)
    return np.log1p(vals)


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p).astype(float), 1e-8, 1 - 1e-8)
    out = {
        "n": int(len(y)),
        "positive_n": int(y.sum()),
        "negative_n": int(len(y) - y.sum()),
        "positive_rate": float(y.mean()) if len(y) else None,
        "brier": float(brier_score_loss(y, p)) if len(y) else None,
        "logloss": float(log_loss(y, p, labels=[0, 1])) if len(y) else None,
    }
    if len(y) and len(np.unique(y)) > 1:
        out["auc"] = float(roc_auc_score(y, p))
        out["average_precision"] = float(average_precision_score(y, p))
    else:
        out["auc"] = None
        out["average_precision"] = None
    return out


def target_eligible(df: pd.DataFrame, target: str) -> pd.Series:
    if target == "detection":
        return (numeric(df.get("n_with_value_ng_l")).fillna(0) + numeric(df.get(TARGETS[target]["y"])).fillna(0)) > 0
    return numeric(df.get("n_with_value_ng_l")).fillna(0) > 0


def target_frame(df: pd.DataFrame, target: str, test_only: bool = True) -> pd.DataFrame:
    spec = TARGETS[target]
    mask = target_eligible(df, target)
    if test_only:
        mask &= df["split"].astype(str).eq("test")
    cols = [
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
        "n_with_value_ng_l",
        spec["y"],
        spec["p"],
    ]
    out = df.loc[mask, [c for c in cols if c in df.columns]].copy()
    out["target_key"] = target
    out["endpoint"] = spec["label"]
    out["y"] = numeric(out[spec["y"]]).fillna(0).astype(int)
    out["p"] = numeric(out[spec["p"]])
    return out[out["p"].notna()].copy()


def add_group_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    lat = numeric(out["lat"])
    lon = numeric(out["lon"])
    out["lat_block_10deg"] = np.floor((lat + 90) / 10).astype("Int64").astype(str)
    out["lon_block_10deg"] = np.floor((lon + 180) / 10).astype("Int64").astype(str)
    out["spatial_block_10deg"] = out["lat_block_10deg"] + "_" + out["lon_block_10deg"]
    out["period"] = pd.cut(
        numeric(out["sample_year"]),
        bins=[-np.inf, 2012, 2016, 2020, np.inf],
        labels=["<=2012", "2013-2016", "2017-2020", "2021-2025"],
    ).astype(str)
    out["country_clean"] = out["country"].fillna("unknown").astype(str)
    return out


def grouped_metrics(df: pd.DataFrame, group_col: str, target: str, min_n: int = MIN_GROUP_N) -> pd.DataFrame:
    rows = []
    for group, sub in df.groupby(group_col, dropna=False):
        y = sub["y"].to_numpy()
        if len(sub) < min_n:
            continue
        if y.sum() < MIN_GROUP_CLASS_N or (len(y) - y.sum()) < MIN_GROUP_CLASS_N:
            continue
        row = {
            "target": target,
            "endpoint": TARGETS[target]["label"],
            "group_type": group_col,
            "group": str(group),
        }
        row.update(metrics(y, sub["p"].to_numpy()))
        rows.append(row)
    return pd.DataFrame(rows)


def write_overall_and_stress_metrics(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    overall_rows = []
    spatial_frames = []
    temporal_frames = []
    country_frames = []
    for target in TARGETS:
        tf = add_group_columns(target_frame(pred, target, test_only=True))
        row = {"target": target, "endpoint": TARGETS[target]["label"], "diagnostic": "station_holdout_test"}
        row.update(metrics(tf["y"].to_numpy(), tf["p"].to_numpy()))
        overall_rows.append(row)
        spatial_frames.append(grouped_metrics(tf, "spatial_block_10deg", target))
        temporal_frames.append(grouped_metrics(tf, "period", target, min_n=250))
        country_frames.append(grouped_metrics(tf, "country_clean", target, min_n=220))

    overall = pd.DataFrame(overall_rows)
    spatial = pd.concat(spatial_frames, ignore_index=True) if spatial_frames else pd.DataFrame()
    temporal = pd.concat(temporal_frames, ignore_index=True) if temporal_frames else pd.DataFrame()
    country = pd.concat(country_frames, ignore_index=True) if country_frames else pd.DataFrame()
    overall.to_csv(TABLES / "station_holdout_overall_metrics.csv", index=False)
    spatial.to_csv(TABLES / "spatial_block_test_metrics_10deg.csv", index=False)
    temporal.to_csv(TABLES / "temporal_period_test_metrics.csv", index=False)
    country.to_csv(TABLES / "country_test_metrics.csv", index=False)
    return overall, spatial, temporal, country


def high_loq_ambiguous_mask(df: pd.DataFrame, target: str, threshold: float) -> pd.Series:
    return (
        (numeric(df.get(TARGETS[target]["y"])).fillna(0).astype(int) == 0)
        & (numeric(df.get("n_loq")).fillna(0) > 0)
        & (numeric(df.get("max_loq_ng_l")).fillna(-np.inf) > float(threshold))
    )


def write_loq_sensitivity(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    loq_cols = [
        "label_uid",
        "split",
        "n_with_value_ng_l",
        "target_exceed_4ngL",
        "target_exceed_10ngL",
        "target_exceed_70ngL",
        "n_loq",
        "n_censored",
        "min_loq_ng_l",
        "mean_loq_ng_l",
        "max_loq_ng_l",
    ]
    labels = pd.read_csv(LABELS, usecols=loq_cols)
    merged = pred.merge(
        labels[["label_uid", "n_loq", "n_censored", "min_loq_ng_l", "mean_loq_ng_l", "max_loq_ng_l"]],
        on="label_uid",
        how="left",
    )
    rows = []
    scope_rows = []
    for target in ["exceedance_4ngL", "exceedance_10ngL", "exceedance_70ngL"]:
        spec = TARGETS[target]
        threshold = spec["threshold"]
        for scope, sdf in [
            ("all_training_labels", labels),
            ("hydrology_model_subset", merged),
            ("hydrology_station_holdout_test", merged[merged["split"].astype(str).eq("test")]),
        ]:
            eligible = numeric(sdf.get("n_with_value_ng_l")).fillna(0) > 0
            neg = eligible & (numeric(sdf.get(spec["y"])).fillna(0).astype(int) == 0)
            ambiguous_scope = eligible & high_loq_ambiguous_mask(sdf, target, threshold)
            scope_rows.append(
                {
                    "target": target,
                    "endpoint": spec["label"],
                    "threshold_ng_l": threshold,
                    "scope": scope,
                    "eligible_n": int(eligible.sum()),
                    "threshold_negative_n": int(neg.sum()),
                    "high_loq_ambiguous_n": int(ambiguous_scope.sum()),
                    "high_loq_share_of_eligible": float(ambiguous_scope.sum() / eligible.sum()) if eligible.sum() else 0.0,
                    "high_loq_share_of_threshold_negative": float(ambiguous_scope.sum() / neg.sum()) if neg.sum() else 0.0,
                }
            )
        tf = target_frame(merged, target, test_only=True)
        ambiguous = high_loq_ambiguous_mask(tf, target, threshold)
        base = metrics(tf["y"].to_numpy(), tf["p"].to_numpy())
        screened = metrics(tf.loc[~ambiguous, "y"].to_numpy(), tf.loc[~ambiguous, "p"].to_numpy())
        alt_y = tf["y"].copy()
        alt_y.loc[ambiguous] = 1
        ambiguous_positive = metrics(alt_y.to_numpy(), tf["p"].to_numpy())
        for scenario, payload in [
            ("primary_labels", base),
            ("exclude_high_loq_non_detects", screened),
            ("treat_high_loq_non_detects_as_positive", ambiguous_positive),
        ]:
            row = {
                "target": target,
                "endpoint": spec["label"],
                "threshold_ng_l": threshold,
                "scenario": scenario,
                "ambiguous_high_loq_non_detect_n": int(ambiguous.sum()),
                "ambiguous_share_of_primary_eval": float(ambiguous.mean()) if len(ambiguous) else None,
            }
            row.update(payload)
            rows.append(row)
    out = pd.DataFrame(rows)
    primary = out[out["scenario"] == "primary_labels"].set_index("target")
    for idx, row in out.iterrows():
        if row["scenario"] == "primary_labels":
            continue
        base = primary.loc[row["target"]]
        out.loc[idx, "delta_auc_vs_primary"] = (
            row["auc"] - base["auc"] if pd.notna(row["auc"]) and pd.notna(base["auc"]) else np.nan
        )
        out.loc[idx, "delta_brier_vs_primary"] = (
            row["brier"] - base["brier"] if pd.notna(row["brier"]) and pd.notna(base["brier"]) else np.nan
            )
    out.to_csv(TABLES / "loq_censoring_sensitivity_metrics.csv", index=False)
    scope = pd.DataFrame(scope_rows)
    scope.to_csv(TABLES / "loq_censoring_scope_audit.csv", index=False)
    return out, scope


def load_source_feature_cols() -> list[str]:
    return [c for c in json.loads(FEATURE_COLS.read_text()) if c]


def add_model_features(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    out["lat_num"] = numeric(out.get("lat"))
    out["lon_num"] = numeric(out.get("lon"))
    out["year_num"] = numeric(out.get("sample_year"))
    out["year_missing"] = out["year_num"].isna().astype(float)
    out["log_n_records"] = log1p_numeric(out.get("n_records"))
    ydec = out["year_num"].fillna(-1).astype(int)
    out["decade_cat"] = np.where(ydec >= 0, (ydec // 10 * 10).astype(str) + "s", "unknown")
    for col in numeric_cols:
        out[col] = numeric(out.get(col))
    out = out.copy()
    for out_col, src_col in [
        ("source_cat", "source"),
        ("matrix_cat", "matrix"),
        ("analyte_cat", "analyte_name"),
        ("country_cat", "country"),
        ("state_region_cat", "state_region"),
    ]:
        out[out_col] = out.get(src_col, "").fillna("unknown").astype(str).str.lower().str.slice(0, 120)
        out[out_col] = out[out_col].where(out[out_col] != "", "unknown")
    out["matrix_analyte_cat"] = out["matrix_cat"] + "|" + out["analyte_cat"]
    out["country_analyte_cat"] = out["country_cat"] + "|" + out["analyte_cat"]
    for out_col, src_col in [
        ("copernicus_lc_class_cat", "copernicus_lc_class_2019"),
        ("esa_worldcover_2021_class_cat", "esa_worldcover_2021_class"),
        ("ghsl_smod_2020_cat", "ghsl_smod_2020"),
    ]:
        vals = numeric(out.get(src_col)).round().astype("Int64").astype(str)
        out[out_col] = vals.replace("<NA>", "unknown")
    return out


def category_maps(train: pd.DataFrame) -> dict:
    maps = {}
    for col in BASE_CATEGORICAL:
        vc = train[col].fillna("unknown").astype(str).value_counts()
        keep = set(vc.head(max(1, MAX_CATEGORIES - 2)).index.tolist())
        keep.add("unknown")
        maps[col] = sorted(keep)
    return maps


def make_matrix(
    df: pd.DataFrame,
    numeric_cols: list[str],
    maps: dict | None = None,
    medians: dict | None = None,
    encoder: OrdinalEncoder | None = None,
    fit: bool = False,
) -> tuple[np.ndarray, dict, dict, OrdinalEncoder]:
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


def target_y(df: pd.DataFrame, target: str) -> tuple[np.ndarray, np.ndarray]:
    eligible = target_eligible(df, target).to_numpy()
    y = numeric(df[TARGETS[target]["y"]]).fillna(0).astype(int).to_numpy()
    return eligible, y


def neutralize_source_group(df: pd.DataFrame, prefix: str, numeric_cols: list[str]) -> pd.DataFrame:
    out = df.copy()
    for col in [c for c in numeric_cols if c.startswith(prefix)]:
        if "nearest_km" in col:
            out[col] = 10000.0
        else:
            out[col] = 0.0
    return out


def top_overlap(a: np.ndarray, b: np.ndarray, n: int) -> float:
    n = max(1, min(n, len(a), len(b)))
    ai = set(np.argsort(a)[-n:])
    bi = set(np.argsort(b)[-n:])
    return len(ai & bi) / float(n)


def run_source_class_ablation() -> pd.DataFrame:
    source_cols = load_source_feature_cols()
    numeric_cols = BASE_NUMERIC_PREFIX + source_cols
    df = pd.read_csv(HYDRO_FEATURES, dtype=str)
    df = add_model_features(df, numeric_cols)

    ablation_targets = os.environ.get("PFAS_VALIDATION_ABLATION_TARGETS", "exceedance_4ngL").split(",")
    rows = []
    for target in [t for t in ablation_targets if t in TARGETS]:
        eligible, y = target_y(df, target)
        split = df["split"].fillna("train").astype(str).to_numpy()
        tr = eligible & (split == "train")
        te = eligible & (split == "test")
        train = df.loc[tr].reset_index(drop=True)
        test = df.loc[te].reset_index(drop=True)
        ytr = y[tr]
        yte = y[te]
        xtr, maps, medians, enc = make_matrix(train, numeric_cols, fit=True)
        xte, _, _, _ = make_matrix(test, numeric_cols, maps=maps, medians=medians, encoder=enc)
        model = HistGradientBoostingClassifier(
            learning_rate=0.04,
            max_iter=MAX_ITER,
            max_leaf_nodes=39,
            min_samples_leaf=20,
            l2_regularization=0.01,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=RANDOM_STATE,
            categorical_features=[False] * len(numeric_cols) + [True] * len(BASE_CATEGORICAL),
        )
        model.fit(xtr, ytr)
        base_p = model.predict_proba(xte)[:, 1]
        base_metrics = metrics(yte, base_p)
        base_row = {
            "target": target,
            "endpoint": TARGETS[target]["label"],
            "ablation": "none",
            "diagnostic_model": "local_hgb_retrained_for_ablation",
            "n_train": int(len(ytr)),
            "n_test": int(len(yte)),
            "n_iter": int(getattr(model, "n_iter_", -1)),
            "mean_abs_probability_delta": 0.0,
            "mean_probability_delta": 0.0,
            "spearman_with_baseline": 1.0,
            "top500_overlap": 1.0,
        }
        base_row.update(base_metrics)
        rows.append(base_row)
        for group, prefix in SOURCE_GROUP_PREFIXES.items():
            if not any(c.startswith(prefix) for c in numeric_cols):
                continue
            ablated = neutralize_source_group(test, prefix, numeric_cols)
            xabl, _, _, _ = make_matrix(ablated, numeric_cols, maps=maps, medians=medians, encoder=enc)
            pabl = model.predict_proba(xabl)[:, 1]
            row = {
                "target": target,
                "endpoint": TARGETS[target]["label"],
                "ablation": group,
                "diagnostic_model": "local_hgb_retrained_for_ablation",
                "n_train": int(len(ytr)),
                "n_test": int(len(yte)),
                "n_iter": int(getattr(model, "n_iter_", -1)),
                "mean_abs_probability_delta": float(np.mean(np.abs(base_p - pabl))),
                "mean_probability_delta": float(np.mean(pabl - base_p)),
                "spearman_with_baseline": float(pd.Series(base_p).corr(pd.Series(pabl), method="spearman")),
                "top500_overlap": top_overlap(base_p, pabl, min(500, max(1, len(base_p) // 100))),
            }
            row.update(metrics(yte, pabl))
            row["delta_auc_vs_baseline"] = (
                row["auc"] - base_metrics["auc"] if row["auc"] is not None and base_metrics["auc"] is not None else np.nan
            )
            row["delta_average_precision_vs_baseline"] = (
                row["average_precision"] - base_metrics["average_precision"]
                if row["average_precision"] is not None and base_metrics["average_precision"] is not None
                else np.nan
            )
            row["delta_brier_vs_baseline"] = (
                row["brier"] - base_metrics["brier"]
                if row["brier"] is not None and base_metrics["brier"] is not None
                else np.nan
            )
            rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "source_class_ablation_diagnostic.csv", index=False)
    return out


def savefig(fig: plt.Figure, stem: str) -> list[str]:
    paths = []
    for ext in ["png", "pdf"]:
        path = FIGURES / f"{stem}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        paths.append(str(path))
    plt.close(fig)
    return paths


def make_figures(
    spatial: pd.DataFrame,
    temporal: pd.DataFrame,
    loq: pd.DataFrame,
    loq_scope: pd.DataFrame,
    ablation: pd.DataFrame,
) -> dict:
    figures = {}
    if len(spatial) and len(temporal):
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        sns.boxplot(data=spatial, x="endpoint", y="auc", ax=axes[0], color="#4C78A8")
        axes[0].set_title("10-degree spatial-block diagnostic")
        axes[0].set_xlabel("")
        axes[0].set_ylabel("AUC across evaluable blocks")
        axes[0].grid(axis="y", alpha=0.25)
        temporal_piv = temporal.pivot_table(index="endpoint", columns="group", values="auc", aggfunc="first")
        sns.heatmap(temporal_piv, annot=True, fmt=".3f", cmap="viridis", ax=axes[1], vmin=0.7, vmax=1.0)
        axes[1].set_title("Temporal-period diagnostic")
        axes[1].set_xlabel("Sample period")
        axes[1].set_ylabel("")
        fig.suptitle("Transfer-stress diagnostics on station-held-out predictions", fontsize=14, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        figures["transfer_stress_diagnostics"] = savefig(fig, "validation_gate_transfer_stress_diagnostics")

    if len(loq) and len(loq_scope):
        sub = loq[loq["scenario"] != "primary_labels"].copy()
        scope_labels = {
            "all_training_labels": "All labels",
            "hydrology_model_subset": "Model subset",
            "hydrology_station_holdout_test": "Held-out test",
        }
        scenario_labels = {
            "exclude_high_loq_non_detects": "Exclude ambiguous non-detects",
            "treat_high_loq_non_detects_as_positive": "Treat ambiguous as positive",
        }
        loq_scope = loq_scope.copy()
        sub = sub.copy()
        loq_scope["scope_label"] = loq_scope["scope"].map(scope_labels).fillna(loq_scope["scope"])
        sub["scenario_label"] = sub["scenario"].map(scenario_labels).fillna(sub["scenario"])
        fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
        scope_order = ["All labels", "Model subset", "Held-out test"]
        sns.barplot(
            data=loq_scope,
            x="endpoint",
            y="high_loq_share_of_threshold_negative",
            hue="scope_label",
            hue_order=scope_order,
            ax=axes[0],
            palette=["#4C78A8", "#F58518", "#54A24B"],
        )
        axes[0].set_title("High-LOQ ambiguous share")
        axes[0].set_xlabel("")
        axes[0].set_ylabel("Share of threshold-negative labels")
        axes[0].legend(title="", fontsize=7)
        sns.barplot(data=sub, x="endpoint", y="delta_auc_vs_primary", hue="scenario_label", ax=axes[1], palette=["#F58518", "#E45756"])
        axes[1].axhline(0, color="black", linewidth=1)
        axes[1].set_title("Held-out AUC change")
        axes[1].set_xlabel("")
        axes[1].set_ylabel("Delta AUC")
        axes[1].legend(title="", fontsize=7)
        if sub["delta_auc_vs_primary"].fillna(0).abs().max() == 0:
            axes[1].text(
                0.5,
                0.5,
                "No high-LOQ ambiguous cases\nin the held-out model-evaluation set",
                ha="center",
                va="center",
                transform=axes[1].transAxes,
                fontsize=10,
                color="#444444",
            )
        fig.suptitle("Censoring and LOQ robustness diagnostic", fontsize=14, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        figures["loq_censoring_sensitivity"] = savefig(fig, "validation_gate_loq_censoring_sensitivity")

    if len(ablation):
        ablation_labels = {
            "all_sources": "All sources",
            "airport": "Airports",
            "wastewater": "Wastewater",
            "npdes": "NPDES",
            "pfas_industry": "PFAS industry",
            "pfas_waste": "PFAS waste",
            "known_pfas_site": "Known PFAS sites",
            "regulated_facility": "Regulated facilities",
        }
        sub = ablation[ablation["ablation"] != "none"].copy()
        sub["ablation_label"] = sub["ablation"].map(ablation_labels).fillna(sub["ablation"])
        sub = sub.sort_values("mean_abs_probability_delta")
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        sns.barplot(data=sub, y="ablation_label", x="mean_abs_probability_delta", ax=axes[0], color="#72B7B2")
        axes[0].set_title("Mean absolute probability shift")
        axes[0].set_xlabel("Mean |baseline - ablated|")
        axes[0].set_ylabel("")
        sns.barplot(data=sub, y="ablation_label", x="delta_average_precision_vs_baseline", ax=axes[1], color="#E45756")
        axes[1].axvline(0, color="black", linewidth=1)
        axes[1].set_title("Average precision change")
        axes[1].set_xlabel("Delta AP")
        axes[1].set_ylabel("")
        fig.suptitle("Primary 4 ng/L source-class ablation diagnostic", fontsize=14, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        figures["source_class_ablation"] = savefig(fig, "validation_gate_source_class_ablation")
    return figures


def write_gap_update(overall: pd.DataFrame, spatial: pd.DataFrame, temporal: pd.DataFrame, country: pd.DataFrame, loq: pd.DataFrame, loq_scope: pd.DataFrame, ablation: pd.DataFrame) -> pd.DataFrame:
    rows = [
        {
            "validation_check": "Station-level holdout",
            "status": "complete",
            "evidence": "station_holdout_overall_metrics.csv; primary model reports",
            "interpretation_limit": "Use as baseline discrimination/calibration evidence.",
        },
        {
            "validation_check": "Spatial-block validation",
            "status": "diagnostic",
            "evidence": f"spatial_block_test_metrics_10deg.csv with {len(spatial)} endpoint-block metrics",
            "interpretation_limit": "Stress diagnostic based on the retained split; use retrained spatial-block results where available for primary transfer interpretation.",
        },
        {
            "validation_check": "Temporal holdout",
            "status": "diagnostic",
            "evidence": f"temporal_period_test_metrics.csv with {len(temporal)} endpoint-period metrics",
            "interpretation_limit": "Stress diagnostic based on temporal partitions; use prospective retraining results where available for primary temporal interpretation.",
        },
        {
            "validation_check": "Leave-region or leave-basin holdout",
            "status": "diagnostic",
            "evidence": f"country_test_metrics.csv with {len(country)} endpoint-country metrics",
            "interpretation_limit": "Country-level stress diagnostic; use retrained country, region or basin holdouts where available for transfer interpretation.",
        },
        {
            "validation_check": "LOQ/censoring sensitivity",
            "status": "generated",
            "evidence": "loq_censoring_sensitivity_metrics.csv; loq_censoring_scope_audit.csv",
            "interpretation_limit": "Sensitivity diagnostic for label ambiguity caused by reporting limits; interpret alongside the retained binary endpoint design.",
        },
        {
            "validation_check": "Source-class ablation",
            "status": "diagnostic",
            "evidence": "source_class_ablation_diagnostic.csv; local diagnostic HGB for 4 ng/L",
            "interpretation_limit": "Source-class diagnostic scope is endpoint-specific where noted; interpret as sensitivity evidence rather than a complete mechanistic decomposition.",
        },
    ]
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "validation_check_status.csv", index=False)
    return out


def main() -> None:
    ensure_dirs()
    sns.set_theme(style="whitegrid", font="DejaVu Sans")
    pred = pd.read_csv(PREDICTIONS, low_memory=False)
    overall, spatial, temporal, country = write_overall_and_stress_metrics(pred)
    loq, loq_scope = write_loq_sensitivity(pred)
    ablation = run_source_class_ablation()
    figures = make_figures(spatial, temporal, loq, loq_scope, ablation) if MAKE_FIGURES else {}
    gap_update = write_gap_update(overall, spatial, temporal, country, loq, loq_scope, ablation)
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "inputs": {
            "predictions": str(PREDICTIONS),
            "labels": str(LABELS),
            "hydrology_features": str(HYDRO_FEATURES),
            "feature_columns": str(FEATURE_COLS),
        },
        "outputs": {
            "tables": {
                "station_holdout_overall": str(TABLES / "station_holdout_overall_metrics.csv"),
                "spatial_block": str(TABLES / "spatial_block_test_metrics_10deg.csv"),
                "temporal_period": str(TABLES / "temporal_period_test_metrics.csv"),
                "country": str(TABLES / "country_test_metrics.csv"),
                "loq_censoring": str(TABLES / "loq_censoring_sensitivity_metrics.csv"),
                "loq_scope_audit": str(TABLES / "loq_censoring_scope_audit.csv"),
                "source_class_ablation": str(TABLES / "source_class_ablation_diagnostic.csv"),
                "validation_check_status": str(TABLES / "validation_check_status.csv"),
            },
            "figures": figures,
        },
        "counts": {
            "prediction_rows": int(len(pred)),
            "overall_metric_rows": int(len(overall)),
            "spatial_block_metric_rows": int(len(spatial)),
            "temporal_metric_rows": int(len(temporal)),
            "country_metric_rows": int(len(country)),
            "loq_sensitivity_rows": int(len(loq)),
            "loq_scope_rows": int(len(loq_scope)),
            "source_ablation_rows": int(len(ablation)),
            "complete_gates": int((gap_update["status"] == "complete").sum()),
            "new_or_diagnostic_gates": int(gap_update["status"].isin(["generated", "diagnostic"]).sum()),
        },
        "interpretation_note": "Spatial, temporal and country diagnostics use station-held-out predictions from the primary split; they are stress diagnostics, not replacements for retrained transfer-validation checks. Optional figure generation is controlled by PFAS_VALIDATION_MAKE_FIGURES.",
    }
    (REPORTS / "validation_checks_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (OUT / "README.md").write_text(
        "# public validation checks\n\n"
        "This directory contains additional validation diagnostics generated from synchronized project outputs. "
        "Spatial, temporal and country tables are stress tests on station-held-out predictions. "
        "LOQ/censoring sensitivity directly re-evaluates held-out labels under ambiguity rules. "
        "Source-class ablation uses a locally retrained diagnostic HGB model for the primary 4 ng/L endpoint.\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest["counts"], indent=2))
    print(OUT)


if __name__ == "__main__":
    main()
