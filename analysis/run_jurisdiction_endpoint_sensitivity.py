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
    add_model_features,
    load_source_feature_cols,
    make_matrix,
    metrics,
)


RANDOM_STATE = int(os.environ.get("PFAS_JURISDICTION_RANDOM_STATE", "20260611"))
MAX_ITER = int(os.environ.get("PFAS_JURISDICTION_MAX_ITER", "160"))
SPATIAL_FOLDS = int(os.environ.get("PFAS_JURISDICTION_SPATIAL_FOLDS", "5"))
MAX_COUNTRIES_PER_JURISDICTION = int(os.environ.get("PFAS_JURISDICTION_MAX_COUNTRIES_PER_JURISDICTION", "5"))
MIN_TEST_N = int(os.environ.get("PFAS_JURISDICTION_MIN_TEST_N", "220"))
MIN_CLASS_N = int(os.environ.get("PFAS_JURISDICTION_MIN_CLASS_N", "8"))
RUN_TEMPORAL = os.environ.get("PFAS_JURISDICTION_RUN_TEMPORAL", "1") == "1"
RUN_SPATIAL = os.environ.get("PFAS_JURISDICTION_RUN_SPATIAL", "1") == "1"
RUN_COUNTRY = os.environ.get("PFAS_JURISDICTION_RUN_COUNTRY", "1") == "1"

OUT = PROJECT / "results" / "retrained_validation"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"

LABELS = PROJECT / "results" / "hpc_results_sync" / "features" / "training" / "site_year_analyte_labels.csv.gz"


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)


def log(message: str) -> None:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def clean_country_label(value: object) -> str:
    text = "unknown" if value is None else str(value)
    text = text.replace("\u00a0", " ").strip()
    text = re.sub(r"\s*\([^)]*\)\s*$", "", text).strip()
    return text


def canonical_analyte(value: object) -> str:
    text = str(value or "").upper()
    compact = re.sub(r"[^A-Z0-9:]", "", text)
    if "HFPO" in text or "GENX" in text or "F53B" in compact:
        return "HFPO-DA"
    if "PFOA" in text or "PERFLUOROOCTANOIC" in text:
        return "PFOA"
    if "PFOS" in text or "PERFLUOROOCTANESULFONIC" in compact or "PERFLUOROOCTANESULFONATE" in compact:
        return "PFOS"
    if "PFHXS" in compact or "PERFLUOROHEXANESULFONIC" in compact or "PERFLUOROHEXANESULFONATE" in compact:
        return "PFHXS"
    if "PFNA" in compact or "PERFLUORONONANOIC" in text:
        return "PFNA"
    if "PFBS" in compact or "PERFLUOROBUTANESULFONIC" in text:
        return "PFBS"
    if "PFHXA" in compact or "PERFLUOROHEXANOIC" in text:
        return "PFHXA"
    if "PFHPA" in compact or "PERFLUOROHEPTANOIC" in text:
        return "PFHPA"
    if "PFPEA" in compact or "PFPEA" in text or "PERFLUOROPENTANOIC" in text:
        return "PFPEA"
    if "PFPES" in compact or "PFPES" in text or "PERFLUOROPENTANESULFONIC" in text:
        return "PFPES"
    if "PFDA" in compact or "PERFLUORODECANOIC" in text:
        return "PFDA"
    if "PFHPS" in compact or "PERFLUOROHEPTANESULFONIC" in text:
        return "PFHPS"
    if "PFMBA" in compact:
        return "PFMBA"
    if "PFMPA" in compact:
        return "PFMPA"
    if "PFPEDA" in compact or "PERFLUOROPENTADECANOIC" in text:
        return "PFPEDA"
    if "PFUNA" in compact or "PERFLUOROUNDECANOIC" in text:
        return "PFUNA"
    if "PFDOA" in compact or "PERFLUORODODECANOIC" in text:
        return "PFDOA"
    if "4:2FTS" in compact:
        return "4:2 FTS"
    if "6:2FTS" in compact or "6:2FLUOROTEL" in compact:
        return "6:2 FTS"
    if "8:2FTS" in compact or "8:2FLUOROTEL" in compact:
        return "8:2 FTS"
    return "OTHER"


JURISDICTIONS: dict[str, dict] = {
    "us_epa_2024_individual_mcl_proxy": {
        "label": "US EPA 2024 individual MCL frame",
        "thresholds": {"PFOA": 4.0, "PFOS": 4.0, "PFHXS": 10.0, "PFNA": 10.0, "HFPO-DA": 10.0},
        "analytes": ["PFOA", "PFOS", "PFHXS", "PFNA", "HFPO-DA"],
        "rule_note": "Individual-MCL proxy; PFBS is handled by EPA through a hazard-index mixture rather than an individual MCL.",
        "source_url": "https://www.epa.gov/sdwa/and-polyfluoroalkyl-substances-pfas",
    },
    "australia_nhmrc_2024_guideline": {
        "label": "Australia NHMRC 2024 guideline frame",
        "thresholds": {"PFOA": 200.0, "PFOS": 8.0, "PFHXS": 30.0, "PFBS": 1000.0},
        "analytes": ["PFOA", "PFOS", "PFHXS", "PFBS"],
        "rule_note": "Health-based individual guideline values.",
        "source_url": "https://www.nhmrc.gov.au/health-advice/environmental-health/water/PFAS-review",
    },
    "canada_2024_25pfas_proxy": {
        "label": "Canada 2024 25-PFAS objective proxy",
        "thresholds": {
            "PFOA": 30.0,
            "PFOS": 30.0,
            "PFHXS": 30.0,
            "PFBS": 30.0,
            "PFHXA": 30.0,
            "PFHPA": 30.0,
            "PFPEA": 30.0,
            "PFPES": 30.0,
            "PFDA": 30.0,
            "PFHPS": 30.0,
            "PFMBA": 30.0,
            "PFMPA": 30.0,
            "PFPEDA": 30.0,
            "PFUNA": 30.0,
            "PFDOA": 30.0,
            "HFPO-DA": 30.0,
            "4:2 FTS": 30.0,
            "6:2 FTS": 30.0,
            "8:2 FTS": 30.0,
            "PFNA": 30.0,
        },
        "analytes": [
            "PFOA",
            "PFOS",
            "PFHXS",
            "PFBS",
            "PFHXA",
            "PFHPA",
            "PFPEA",
            "PFPES",
            "PFDA",
            "PFHPS",
            "PFMBA",
            "PFMPA",
            "PFPEDA",
            "PFUNA",
            "PFDOA",
            "HFPO-DA",
            "4:2 FTS",
            "6:2 FTS",
            "8:2 FTS",
            "PFNA",
        ],
        "rule_note": "Single-analyte screening proxy for the 25-PFAS sum objective; compliance still requires sum aggregation across the official list.",
        "source_url": "https://www.canada.ca/en/health-canada/services/publications/healthy-living/objective-drinking-water-quality-per-polyfluoroalkyl-substances.html",
    },
}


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


def build_jurisdiction_frame(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for jurisdiction, spec in JURISDICTIONS.items():
        sub = df[df["canonical_analyte"].isin(spec["analytes"])].copy()
        if sub.empty:
            continue
        sub["jurisdiction"] = jurisdiction
        sub["jurisdiction_label"] = spec["label"]
        sub["jurisdiction_threshold_ng_l"] = sub["canonical_analyte"].map(spec["thresholds"])
        sub["jurisdiction_rule_note"] = spec["rule_note"]
        sub["jurisdiction_source_url"] = spec["source_url"]
        sub = sub[sub["jurisdiction_threshold_ng_l"].notna() & sub["max_value_ng_l"].notna()].copy()
        sub["jurisdiction_y"] = (
            pd.to_numeric(sub["max_value_ng_l"], errors="coerce") >= pd.to_numeric(sub["jurisdiction_threshold_ng_l"], errors="coerce")
        ).astype(int)
        rows.append(sub)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def fit_predict_binary(
    df: pd.DataFrame,
    y_col: str,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    numeric_cols: list[str],
) -> tuple[dict | None, np.ndarray | None, np.ndarray | None, object | None, dict | None, dict | None, object | None]:
    eligible = pd.to_numeric(df[y_col], errors="coerce").notna().to_numpy()
    y_all = pd.to_numeric(df[y_col], errors="coerce").fillna(0).astype(int).to_numpy()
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


def row_common(jurisdiction: str, validation_type: str, holdout: str) -> dict:
    spec = JURISDICTIONS[jurisdiction]
    return {
        "jurisdiction": jurisdiction,
        "jurisdiction_label": spec["label"],
        "validation_type": validation_type,
        "holdout": holdout,
        "model": "hydrology_enhanced_hgb_regulatory_proxy",
        "max_iter": MAX_ITER,
        "random_state": RANDOM_STATE,
    }


def run_station(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    rows = []
    for jurisdiction in JURISDICTIONS:
        log(f"jurisdiction station split: {jurisdiction}")
        sub = df[df["jurisdiction"].eq(jurisdiction)].copy()
        split = sub["split"].fillna("train").astype(str).to_numpy()
        payload, *_ = fit_predict_binary(sub, "jurisdiction_y", split == "train", split == "test", numeric_cols)
        if payload is None:
            continue
        row = row_common(jurisdiction, "jurisdiction_station_split", "station_hash_test")
        row.update(payload)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "jurisdiction_endpoint_station_metrics.csv", index=False)
    return out


def run_temporal(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    rows = []
    if not RUN_TEMPORAL:
        return pd.DataFrame(rows)
    for jurisdiction in JURISDICTIONS:
        log(f"jurisdiction temporal holdout: {jurisdiction}")
        sub = df[df["jurisdiction"].eq(jurisdiction)].copy()
        payload, *_ = fit_predict_binary(sub, "jurisdiction_y", (sub["year_num"] <= 2020).to_numpy(), (sub["year_num"] >= 2021).to_numpy(), numeric_cols)
        if payload is None:
            continue
        row = row_common(jurisdiction, "jurisdiction_temporal_holdout", "train<=2020_test>=2021")
        row.update(payload)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "jurisdiction_endpoint_temporal_metrics.csv", index=False)
    return out


def run_spatial(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    rows = []
    if not RUN_SPATIAL:
        return pd.DataFrame(rows)
    for jurisdiction in JURISDICTIONS:
        sub = df[df["jurisdiction"].eq(jurisdiction)].copy()
        for fold in range(SPATIAL_FOLDS):
            log(f"jurisdiction spatial fold {fold + 1}/{SPATIAL_FOLDS}: {jurisdiction}")
            test_mask = sub["spatial_fold"].eq(fold).to_numpy()
            train_mask = ~test_mask
            payload, *_ = fit_predict_binary(sub, "jurisdiction_y", train_mask, test_mask, numeric_cols)
            if payload is None:
                continue
            row = row_common(jurisdiction, "jurisdiction_spatial_block_cv_10deg", f"fold_{fold}")
            row["spatial_fold"] = fold
            row.update(payload)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "jurisdiction_endpoint_spatial_metrics.csv", index=False)
    return out


def eligible_countries(df: pd.DataFrame) -> list[str]:
    tmp = df.loc[:, ["country_clean", "jurisdiction_y"]].copy()
    tmp["jurisdiction_y"] = pd.to_numeric(tmp["jurisdiction_y"], errors="coerce").fillna(0).astype(int)
    grp = tmp.groupby("country_clean")["jurisdiction_y"].agg(["size", "sum"]).reset_index()
    grp["negative_n"] = grp["size"] - grp["sum"]
    grp = grp[(grp["size"] >= MIN_TEST_N) & (grp["sum"] >= MIN_CLASS_N) & (grp["negative_n"] >= MIN_CLASS_N)]
    grp = grp.sort_values("size", ascending=False).head(MAX_COUNTRIES_PER_JURISDICTION)
    return grp["country_clean"].astype(str).tolist()


def run_country(df: pd.DataFrame, numeric_cols: list[str]) -> pd.DataFrame:
    rows = []
    if not RUN_COUNTRY:
        return pd.DataFrame(rows)
    for jurisdiction in JURISDICTIONS:
        sub = df[df["jurisdiction"].eq(jurisdiction)].copy()
        countries = eligible_countries(sub)
        for country in countries:
            log(f"jurisdiction country holdout: {jurisdiction} / {country}")
            test_mask = sub["country_clean"].astype(str).eq(country).to_numpy()
            train_mask = ~test_mask
            payload, *_ = fit_predict_binary(sub, "jurisdiction_y", train_mask, test_mask, numeric_cols)
            if payload is None:
                continue
            row = row_common(jurisdiction, "jurisdiction_leave_country_holdout", country)
            row.update(payload)
            rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "jurisdiction_endpoint_country_metrics.csv", index=False)
    return out


def summarize(station: pd.DataFrame, temporal: pd.DataFrame, spatial: pd.DataFrame, country: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for jurisdiction, spec in JURISDICTIONS.items():
        sub = df[df["jurisdiction"].eq(jurisdiction)].copy()
        st = station[station["jurisdiction"].eq(jurisdiction)].copy() if not station.empty else pd.DataFrame()
        te = temporal[temporal["jurisdiction"].eq(jurisdiction)].copy() if not temporal.empty else pd.DataFrame()
        sp = spatial[spatial["jurisdiction"].eq(jurisdiction)].copy() if not spatial.empty else pd.DataFrame()
        co = country[country["jurisdiction"].eq(jurisdiction)].copy() if not country.empty else pd.DataFrame()
        country_min = co.loc[co["auc"].idxmin()] if not co.empty else None
        spatial_min = sp.loc[sp["auc"].idxmin()] if not sp.empty else None
        row = {
            "jurisdiction": jurisdiction,
            "jurisdiction_label": spec["label"],
            "source_url": spec["source_url"],
            "rule_note": spec["rule_note"],
            "analytes_in_scope": ";".join(spec["analytes"]),
            "threshold_rule": ";".join([f"{a}:{spec['thresholds'][a]:g}" for a in spec["analytes"] if a in spec["thresholds"]]),
            "eligible_rows": int(len(sub)),
            "positive_n": int(sub["jurisdiction_y"].sum()) if not sub.empty else 0,
            "positive_rate": float(sub["jurisdiction_y"].mean()) if not sub.empty else np.nan,
            "station_auc": float(st.iloc[0]["auc"]) if not st.empty else np.nan,
            "temporal_auc": float(te.iloc[0]["auc"]) if not te.empty else np.nan,
            "temporal_average_precision": float(te.iloc[0]["average_precision"]) if not te.empty else np.nan,
            "spatial_auc_mean": float(sp["auc"].mean()) if not sp.empty else np.nan,
            "spatial_auc_min": float(sp["auc"].min()) if not sp.empty else np.nan,
            "spatial_weakest_fold": spatial_min["holdout"] if spatial_min is not None else "NA",
            "country_auc_mean": float(co["auc"].mean()) if not co.empty else np.nan,
            "country_auc_min": float(co["auc"].min()) if not co.empty else np.nan,
            "country_weakest": country_min["holdout"] if country_min is not None else "NA",
            "country_holdouts_evaluated": int(len(co)),
            "evidence_status": "Supports jurisdiction-specific threshold framing, but sum-based objectives remain proxy calculations where only one-analyte screening is available.",
            "reporting_note": "Use to show that endpoint sensitivity survives official regulatory framing; keep sum-rule caveats explicit.",
        }
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "jurisdiction_endpoint_sensitivity_summary.csv", index=False)
    return out


def write_status(station: pd.DataFrame, temporal: pd.DataFrame, spatial: pd.DataFrame, country: pd.DataFrame, summary: pd.DataFrame) -> None:
    status = "generated" if not summary.empty else "not generated"
    evidence = (
        f"jurisdiction_endpoint_station_metrics.csv with {len(station)} jurisdiction rows; "
        f"jurisdiction_endpoint_temporal_metrics.csv with {len(temporal)} jurisdiction rows; "
        f"jurisdiction_endpoint_spatial_metrics.csv with {len(spatial)} jurisdiction-fold rows; "
        f"jurisdiction_endpoint_country_metrics.csv with {len(country)} jurisdiction-country rows; "
        f"jurisdiction_endpoint_sensitivity_summary.csv with {len(summary)} jurisdiction rows"
    )
    action = "Use to support jurisdiction-specific endpoint framing across EPA, NHMRC and Health Canada regimes; keep sum-based results labeled as proxies where applicable."
    pd.DataFrame(
        [
            {
                "validation_check": "Jurisdiction-specific endpoint sensitivity",
                "status": status,
                "evidence": evidence,
                "interpretation_limit": action,
            }
        ]
    ).to_csv(TABLES / "jurisdiction_endpoint_validation_check_status.csv", index=False)


def main() -> None:
    ensure_dirs()
    source_cols = load_source_feature_cols()
    numeric_cols = BASE_NUMERIC_PREFIX + source_cols
    log("loading hydrology-enhanced feature table")
    hydro = pd.read_csv(HYDRO_FEATURES, dtype=str, low_memory=False)
    labels = pd.read_csv(LABELS, usecols=["label_uid", "max_value_ng_l"], low_memory=False)
    df = hydro.merge(labels, on="label_uid", how="left", validate="many_to_one")
    df = add_model_features(df, numeric_cols)
    df = add_validation_groups(df)
    df["canonical_analyte"] = df["analyte_name"].map(canonical_analyte)
    df = build_jurisdiction_frame(df)
    if df.empty:
        raise RuntimeError("No jurisdiction-specific rows matched the configured analyte lists.")
    df["jurisdiction_threshold_ng_l"] = pd.to_numeric(df["jurisdiction_threshold_ng_l"], errors="coerce")
    log(f"jurisdiction rows={len(df):,}, jurisdictions={df['jurisdiction'].nunique()}")
    station = run_station(df, numeric_cols)
    temporal = run_temporal(df, numeric_cols)
    spatial = run_spatial(df, numeric_cols)
    country = run_country(df, numeric_cols)
    summary = summarize(station, temporal, spatial, country, df)
    write_status(station, temporal, spatial, country, summary)
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input_hydrology": str(HYDRO_FEATURES),
        "input_labels": str(LABELS),
        "jurisdictions": JURISDICTIONS,
        "max_iter": MAX_ITER,
        "random_state": RANDOM_STATE,
        "spatial_folds": SPATIAL_FOLDS,
        "outputs": {
            "station": str(TABLES / "jurisdiction_endpoint_station_metrics.csv"),
            "temporal": str(TABLES / "jurisdiction_endpoint_temporal_metrics.csv"),
            "spatial": str(TABLES / "jurisdiction_endpoint_spatial_metrics.csv"),
            "country": str(TABLES / "jurisdiction_endpoint_country_metrics.csv"),
            "summary": str(TABLES / "jurisdiction_endpoint_sensitivity_summary.csv"),
            "status": str(TABLES / "jurisdiction_endpoint_validation_check_status.csv"),
        },
        "counts": {
            "jurisdiction_rows": int(len(df)),
            "station_rows": int(len(station)),
            "temporal_rows": int(len(temporal)),
            "spatial_rows": int(len(spatial)),
            "country_rows": int(len(country)),
            "summary_rows": int(len(summary)),
        },
        "note": "Jurisdiction-specific endpoint sensitivity uses official threshold frames as analyte-level screening proxies. Canada remains a single-analyte proxy for the 25-PFAS sum objective rather than a full compliance calculation.",
    }
    (REPORTS / "jurisdiction_endpoint_sensitivity_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(json.dumps(manifest["counts"], indent=2))
    log(str(OUT))


if __name__ == "__main__":
    main()
