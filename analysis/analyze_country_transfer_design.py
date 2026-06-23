from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from generate_validation_checks import BASE_NUMERIC_PREFIX, SPATIAL_NUMERIC, metrics
from run_retrained_validations import (
    HYDRO_FEATURES,
    MAX_COUNTRIES_PER_TARGET,
    MAX_ITER,
    MIN_CLASS_N,
    MIN_TEST_N,
    PROJECT,
    RANDOM_STATE,
    TARGETS,
    add_model_features,
    add_validation_groups,
    eligible_countries,
    fit_predict,
    load_source_feature_cols,
    target_y,
)


OUT = PROJECT / "results" / "retrained_validation"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"
PUBLIC_TABLES = PROJECT / "results" / "public_validation_outputs" / "tables"
PUBLIC_REPORTS = PROJECT / "results" / "public_validation_outputs" / "reports"

N_CALIBRATION_BINS = 10
TOP_SHIFT_FEATURES_PER_HOLDOUT = 10


def ensure_dirs() -> None:
    for path in [TABLES, REPORTS, PUBLIC_TABLES, PUBLIC_REPORTS]:
        path.mkdir(parents=True, exist_ok=True)


def log(message: str) -> None:
    print(f"[{datetime.now().isoformat(timespec='seconds')}] {message}", flush=True)


def clip_probability(p: np.ndarray | pd.Series, eps: float = 1e-6) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), eps, 1 - eps)


def logit(p: np.ndarray | pd.Series) -> np.ndarray:
    p = clip_probability(p)
    return np.log(p / (1 - p))


def sigmoid(x: np.ndarray | pd.Series) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return 1 / (1 + np.exp(-x))


def constant_probability_metrics(y: np.ndarray, probability: float, prefix: str) -> dict:
    p = np.full(len(y), float(np.clip(probability, 1e-6, 1 - 1e-6)))
    payload = metrics(y, p)
    return {f"{prefix}_{key}": value for key, value in payload.items() if key in {"brier", "logloss", "auc", "average_precision"}}


def prevalence_adjusted_probabilities(p_raw: np.ndarray, train_rate: float, test_rate: float) -> np.ndarray:
    offset = logit([test_rate])[0] - logit([train_rate])[0]
    return sigmoid(logit(p_raw) + offset)


def calibration_bins(target: str, endpoint: str, holdout: str, y: np.ndarray, p: np.ndarray) -> tuple[list[dict], dict]:
    order = np.argsort(p)
    n = len(p)
    bin_ids = np.zeros(n, dtype=int)
    bin_ids[order] = np.floor(np.arange(n) * N_CALIBRATION_BINS / max(n, 1)).astype(int)
    bin_ids = np.clip(bin_ids, 0, N_CALIBRATION_BINS - 1)

    rows = []
    weighted_error = 0.0
    for bin_id in range(N_CALIBRATION_BINS):
        mask = bin_ids == bin_id
        if not mask.any():
            continue
        obs = float(np.mean(y[mask]))
        mean_pred = float(np.mean(p[mask]))
        err = abs(obs - mean_pred)
        weighted_error += err * float(mask.sum()) / float(n)
        rows.append(
            {
                "target": target,
                "endpoint": endpoint,
                "holdout": holdout,
                "probability_bin": int(bin_id + 1),
                "n": int(mask.sum()),
                "positive_n": int(y[mask].sum()),
                "observed_rate": obs,
                "mean_predicted_probability": mean_pred,
                "min_predicted_probability": float(np.min(p[mask])),
                "max_predicted_probability": float(np.max(p[mask])),
                "absolute_calibration_error": err,
            }
        )

    slope = np.nan
    intercept = np.nan
    if len(np.unique(y)) == 2 and n >= 30:
        try:
            clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
            clf.fit(logit(p).reshape(-1, 1), y.astype(int))
            intercept = float(clf.intercept_[0])
            slope = float(clf.coef_[0][0])
        except Exception:
            pass

    return rows, {
        "expected_calibration_error": float(weighted_error),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }


def feature_group(feature: str) -> str:
    if feature in {"lat_num", "lon_num", "year_num", "year_missing", "log_n_records"}:
        return "sampling_geography_time"
    if feature in SPATIAL_NUMERIC:
        return "raster_context"
    if feature.startswith("src_"):
        return "source_pressure"
    if feature.startswith("hydro_"):
        return "hydrology"
    return "other_numeric"


def covariate_shift_tables(
    df: pd.DataFrame,
    numeric_cols: list[str],
    target: str,
    endpoint: str,
    holdout: str,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
) -> tuple[list[dict], list[dict], dict]:
    train = df.loc[train_mask, numeric_cols].apply(pd.to_numeric, errors="coerce")
    test = df.loc[test_mask, numeric_cols].apply(pd.to_numeric, errors="coerce")

    train_mean = train.mean(axis=0, skipna=True)
    test_mean = test.mean(axis=0, skipna=True)
    train_sd = train.std(axis=0, skipna=True)
    test_sd = test.std(axis=0, skipna=True)
    pooled_sd = np.sqrt((train_sd.pow(2) + test_sd.pow(2)) / 2.0)
    smd = (test_mean - train_mean).abs() / pooled_sd.replace(0, np.nan)
    smd = smd.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    detail = pd.DataFrame(
        {
            "feature": numeric_cols,
            "feature_group": [feature_group(c) for c in numeric_cols],
            "train_mean": train_mean.reindex(numeric_cols).to_numpy(),
            "test_mean": test_mean.reindex(numeric_cols).to_numpy(),
            "train_sd": train_sd.reindex(numeric_cols).to_numpy(),
            "test_sd": test_sd.reindex(numeric_cols).to_numpy(),
            "absolute_standardized_mean_difference": smd.reindex(numeric_cols).to_numpy(),
        }
    )
    detail = detail.sort_values("absolute_standardized_mean_difference", ascending=False)

    top_rows = []
    for _, row in detail.head(TOP_SHIFT_FEATURES_PER_HOLDOUT).iterrows():
        payload = {
            "target": target,
            "endpoint": endpoint,
            "holdout": holdout,
            "feature": row["feature"],
            "feature_group": row["feature_group"],
            "train_mean": row["train_mean"],
            "test_mean": row["test_mean"],
            "train_sd": row["train_sd"],
            "test_sd": row["test_sd"],
            "absolute_standardized_mean_difference": row["absolute_standardized_mean_difference"],
        }
        top_rows.append(payload)

    summary_rows = []
    for group, sub in detail.groupby("feature_group", dropna=False):
        top = sub.iloc[0]
        summary_rows.append(
            {
                "target": target,
                "endpoint": endpoint,
                "holdout": holdout,
                "feature_group": group,
                "n_features": int(len(sub)),
                "mean_abs_smd": float(sub["absolute_standardized_mean_difference"].mean()),
                "median_abs_smd": float(sub["absolute_standardized_mean_difference"].median()),
                "max_abs_smd": float(sub["absolute_standardized_mean_difference"].max()),
                "top_shift_feature": top["feature"],
                "top_shift_feature_abs_smd": float(top["absolute_standardized_mean_difference"]),
                "n_features_abs_smd_ge_0_5": int((sub["absolute_standardized_mean_difference"] >= 0.5).sum()),
                "n_features_abs_smd_ge_1_0": int((sub["absolute_standardized_mean_difference"] >= 1.0).sum()),
            }
        )

    overall = {
        "mean_abs_smd": float(detail["absolute_standardized_mean_difference"].mean()),
        "median_abs_smd": float(detail["absolute_standardized_mean_difference"].median()),
        "max_abs_smd": float(detail["absolute_standardized_mean_difference"].max()),
        "top_shift_feature": str(detail.iloc[0]["feature"]),
        "top_shift_feature_group": str(detail.iloc[0]["feature_group"]),
        "top_shift_feature_abs_smd": float(detail.iloc[0]["absolute_standardized_mean_difference"]),
        "n_features_abs_smd_ge_0_5": int((detail["absolute_standardized_mean_difference"] >= 0.5).sum()),
        "n_features_abs_smd_ge_1_0": int((detail["absolute_standardized_mean_difference"] >= 1.0).sum()),
    }
    return summary_rows, top_rows, overall


def classify_action(row: dict) -> tuple[str, str, str]:
    flags = []
    if row["auc"] < 0.5:
        flags.append("below-random discrimination")
    elif row["auc"] < 0.6:
        flags.append("weak discrimination")
    if row["average_precision_lift_vs_random"] < 1.0:
        flags.append("average precision below random-prevalence baseline")
    if row["brier_skill_vs_train_prevalence_baseline"] <= 0:
        flags.append("worse than train-prevalence Brier baseline")
    if abs(row["base_rate_gap_test_minus_train"]) >= 0.20:
        flags.append("large base-rate shift")
    if row["max_abs_smd"] >= 1.0:
        flags.append("large covariate shift")
    if row["positive_rate"] < 0.10:
        flags.append("rare endpoint in holdout")

    if row["auc"] < 0.5:
        action = "country_transfer_not_supported"
        language = "Do not use this endpoint-country result as evidence of country-to-country transfer; present it as a limitation and rely on basin-scale validation for water-system transfer interpretations."
    elif row["auc"] < 0.6 or row["brier_skill_vs_train_prevalence_baseline"] <= 0:
        action = "screening_only_with_country_calibration_caveat"
        language = "Use only as screening-level evidence and explicitly state that country-specific calibration or additional monitoring is needed before country-transfer interpretation."
    elif row["max_abs_smd"] >= 1.0 or abs(row["base_rate_gap_test_minus_train"]) >= 0.20:
        action = "usable_screening_with_domain_shift_caveat"
        language = "Use as screening-level country holdout evidence while reporting the base-rate or covariate shift that limits direct transportability."
    else:
        action = "usable_screening_evidence"
        language = "Use as supporting screening-level transfer evidence, still subordinate to temporal, spatial-block and basin holdout results."

    diagnosis = "; ".join(flags) if flags else "no major diagnostic flag"
    return action, diagnosis, language


def update_gap_audit(validation_check_status: pd.DataFrame) -> None:
    path = PUBLIC_TABLES / "public_validation_gap_audit.csv"
    if not path.exists() or validation_check_status.empty:
        return
    gap = pd.read_csv(path)
    status = validation_check_status.iloc[0]
    row = {
        "validation_check": "Country-transfer design diagnostics",
        "status": status["status"],
        "evidence": status["evidence"],
        "next_action": status["interpretation_limit"],
    }
    mask = gap["validation_check"].eq(row["validation_check"])
    if mask.any():
        for key, value in row.items():
            gap.loc[mask, key] = value
    else:
        gap = pd.concat([gap, pd.DataFrame([row])], ignore_index=True)

    transfer_mask = gap["validation_check"].eq("Leave-region or leave-basin holdout")
    if transfer_mask.any():
        gap.loc[transfer_mask, "next_action"] = (
            "Report leave-country weakness with the country-transfer diagnostic package; "
            "use HydroBASINS polygonal holdouts, not country tests alone, for water-system transfer interpretations."
        )
    gap.to_csv(path, index=False)


def main() -> None:
    ensure_dirs()
    log("loading hydrology-enhanced feature table")
    source_cols = load_source_feature_cols()
    numeric_cols = BASE_NUMERIC_PREFIX + source_cols
    df = pd.read_csv(HYDRO_FEATURES, dtype=str, low_memory=False)
    df = add_model_features(df, numeric_cols)
    df = add_validation_groups(df)
    log(f"loaded rows={len(df):,}, numeric_features={len(numeric_cols)}")

    prediction_frames = []
    diagnostic_rows = []
    calibration_rows = []
    shift_summary_rows = []
    top_shift_rows = []

    meta_cols = [
        "label_uid",
        "split",
        "source",
        "station_id",
        "country",
        "country_clean",
        "state_region",
        "lat",
        "lon",
        "sample_year",
        "matrix",
        "analyte_name",
        "n_records",
        "n_with_value_ng_l",
    ]
    meta_cols = [c for c in meta_cols if c in df.columns]

    for target, spec in TARGETS.items():
        countries = eligible_countries(df, target)
        for country in countries:
            log(f"country-transfer diagnostic: {target} / {country}")
            eligible, y_all = target_y(df, target)
            raw_test_mask = df["country_clean"].astype(str).eq(country).to_numpy()
            raw_train_mask = ~raw_test_mask
            train_mask = eligible & raw_train_mask
            test_mask = eligible & raw_test_mask

            payload, y_test, p_test, *_ = fit_predict(df, target, raw_train_mask, raw_test_mask, numeric_cols)
            if payload is None or y_test is None or p_test is None:
                continue

            y_test = np.asarray(y_test).astype(int)
            p_test = clip_probability(p_test)
            test_rate = float(np.mean(y_test))
            train_rate = float(payload["train_positive_rate"])
            baseline = constant_probability_metrics(y_test, train_rate, "train_prevalence_baseline")
            oracle_baseline = constant_probability_metrics(y_test, test_rate, "oracle_test_prevalence_baseline")
            p_oracle_adjusted = prevalence_adjusted_probabilities(p_test, train_rate, test_rate)
            oracle_adjusted = {
                f"oracle_prevalence_adjusted_{key}": value
                for key, value in metrics(y_test, p_oracle_adjusted).items()
                if key in {"brier", "logloss", "auc", "average_precision"}
            }
            bins, calibration_payload = calibration_bins(target, spec["label"], country, y_test, p_test)
            calibration_rows.extend(bins)
            group_rows, feature_rows, shift_payload = covariate_shift_tables(
                df,
                numeric_cols,
                target,
                spec["label"],
                country,
                train_mask,
                test_mask,
            )
            shift_summary_rows.extend(group_rows)
            top_shift_rows.extend(feature_rows)

            row = {
                "target": target,
                "endpoint": spec["label"],
                "holdout": country,
                "model": "hydrology_enhanced_hgb_retrained",
                "model_variant": "full",
                "max_iter": MAX_ITER,
                "random_state": RANDOM_STATE,
                "n_train": int(payload["n_train"]),
                "train_positive_n": int(payload["train_positive_n"]),
                "train_positive_rate": train_rate,
                "n": int(payload["n"]),
                "positive_n": int(payload["positive_n"]),
                "negative_n": int(payload["negative_n"]),
                "positive_rate": test_rate,
                "base_rate_gap_test_minus_train": test_rate - train_rate,
                "prevalence_ratio_test_over_train": test_rate / train_rate if train_rate > 0 else np.nan,
                "brier": payload["brier"],
                "logloss": payload["logloss"],
                "auc": payload["auc"],
                "average_precision": payload["average_precision"],
                "average_precision_lift_vs_random": payload["average_precision"] / test_rate if test_rate > 0 else np.nan,
                "brier_skill_vs_train_prevalence_baseline": 1 - payload["brier"] / baseline["train_prevalence_baseline_brier"]
                if baseline["train_prevalence_baseline_brier"] > 0
                else np.nan,
            }
            row.update(baseline)
            row.update(oracle_baseline)
            row.update(oracle_adjusted)
            row["oracle_prevalence_adjusted_delta_brier_vs_raw"] = (
                row["oracle_prevalence_adjusted_brier"] - row["brier"]
            )
            row.update(calibration_payload)
            row.update(shift_payload)
            action, diagnosis, language = classify_action(row)
            row["validation_interpretation"] = action
            row["primary_diagnostic_flags"] = diagnosis
            row["recommended_reporting_note"] = language
            diagnostic_rows.append(row)

            pred = df.loc[test_mask, meta_cols].copy().reset_index(drop=True)
            pred["target"] = target
            pred["endpoint"] = spec["label"]
            pred["holdout"] = country
            pred["y"] = y_test
            pred["p_raw"] = p_test
            pred["p_oracle_prevalence_adjusted"] = p_oracle_adjusted
            pred["train_positive_rate"] = train_rate
            pred["test_positive_rate"] = test_rate
            prediction_frames.append(pred)

    diagnostics = pd.DataFrame(diagnostic_rows)
    diagnostics.to_csv(TABLES / "country_transfer_prediction_diagnostics.csv", index=False)
    pd.DataFrame(calibration_rows).to_csv(TABLES / "country_transfer_calibration_bins.csv", index=False)
    pd.DataFrame(shift_summary_rows).to_csv(TABLES / "country_transfer_covariate_shift_summary.csv", index=False)
    pd.DataFrame(top_shift_rows).to_csv(TABLES / "country_transfer_top_shift_features.csv", index=False)
    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    predictions.to_csv(TABLES / "country_transfer_holdout_predictions.csv.gz", index=False, compression="gzip")

    design_diagnostics = diagnostics[
        [
            "target",
            "endpoint",
            "holdout",
            "n",
            "positive_rate",
            "train_positive_rate",
            "auc",
            "average_precision",
            "average_precision_lift_vs_random",
            "brier",
            "brier_skill_vs_train_prevalence_baseline",
            "expected_calibration_error",
            "base_rate_gap_test_minus_train",
            "max_abs_smd",
            "top_shift_feature",
            "validation_interpretation",
            "primary_diagnostic_flags",
            "recommended_reporting_note",
        ]
    ].copy()
    design_diagnostics.to_csv(TABLES / "country_transfer_design_diagnostics.csv", index=False)

    endpoint_summary_rows = []
    for endpoint, sub in diagnostics.groupby("endpoint", sort=False):
        weakest = sub.loc[sub["auc"].astype(float).idxmin()]
        action_counts = sub["validation_interpretation"].value_counts().to_dict()
        if (sub["validation_interpretation"] == "country_transfer_not_supported").any():
            reporting_boundary = "Do not interpret as robust country-to-country transfer for this endpoint; retain basin-scale validation as the transfer anchor."
        elif (sub["validation_interpretation"] == "screening_only_with_country_calibration_caveat").any():
            reporting_boundary = "Use only screening-level country-transfer language with explicit calibration and monitoring-program caveats."
        else:
            reporting_boundary = "Use as supporting screening-level evidence, with country-transfer caveats retained."
        endpoint_summary_rows.append(
            {
                "endpoint": endpoint,
                "n_holdouts": int(len(sub)),
                "mean_auc": float(sub["auc"].mean()),
                "min_auc": float(sub["auc"].min()),
                "weakest_holdout": weakest["holdout"],
                "mean_average_precision_lift_vs_random": float(sub["average_precision_lift_vs_random"].mean()),
                "mean_brier_skill_vs_train_prevalence_baseline": float(sub["brier_skill_vs_train_prevalence_baseline"].mean()),
                "mean_expected_calibration_error": float(sub["expected_calibration_error"].mean()),
                "mean_max_abs_smd": float(sub["max_abs_smd"].mean()),
                "n_country_transfer_not_supported": int(action_counts.get("country_transfer_not_supported", 0)),
                "n_screening_only_with_country_calibration_caveat": int(
                    action_counts.get("screening_only_with_country_calibration_caveat", 0)
                ),
                "reporting_boundary": reporting_boundary,
            }
        )
    endpoint_summary = pd.DataFrame(endpoint_summary_rows)
    endpoint_summary.to_csv(TABLES / "country_transfer_endpoint_design_summary.csv", index=False)

    validation_check_status = pd.DataFrame(
        [
            {
                "validation_check": "Country-transfer design diagnostics",
                "status": "complete" if len(diagnostics) else "not generated",
                "evidence": (
                    f"country_transfer_prediction_diagnostics.csv with {len(diagnostics)} endpoint-country holdouts; "
                    f"country_transfer_calibration_bins.csv with {len(calibration_rows)} bins; "
                    f"country_transfer_design_diagnostics.csv with {len(design_diagnostics)} interpretation-boundary rows"
                ),
                "interpretation_limit": (
                    "Use these tables to keep country-transfer language conservative; rely on temporal, spatial-block and "
                    "HydroBASINS basin holdouts for the main screening-transfer interpretation."
                ),
            }
        ]
    )
    validation_check_status.to_csv(TABLES / "country_transfer_design_validation_check_status.csv", index=False)

    for name in [
        "country_transfer_prediction_diagnostics.csv",
        "country_transfer_calibration_bins.csv",
        "country_transfer_covariate_shift_summary.csv",
        "country_transfer_top_shift_features.csv",
        "country_transfer_design_diagnostics.csv",
        "country_transfer_endpoint_design_summary.csv",
        "country_transfer_design_validation_check_status.csv",
    ]:
        source = TABLES / name
        if source.exists():
            pd.read_csv(source).to_csv(PUBLIC_TABLES / name, index=False)

    update_gap_audit(validation_check_status)

    action_counts = diagnostics["validation_interpretation"].value_counts().to_dict() if len(diagnostics) else {}
    weakest = diagnostics.loc[diagnostics["auc"].astype(float).idxmin()].to_dict() if len(diagnostics) else {}
    memo = [
        "# Country-Transfer Design Diagnostic Memo",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Purpose",
        "",
        "This non-figure diagnostic package explains why leave-country validation is weaker than temporal, spatial-block and basin validation. It separates discrimination, calibration, base-rate shift and covariate-domain shift so the manuscript can use conservative, auditable interpretation language.",
        "",
        "## Main interpretation",
        "",
        "Leave-country validation should not be used as the anchor for global transfer interpretations. It is a governance and monitoring-program stress test. The main transfer evidence for source-water screening should instead come from temporal, spatial-block and HydroBASINS polygonal basin holdouts, with country-transfer diagnostics reported as a limitation and sensitivity analysis.",
        "",
        "## Counts",
        "",
        f"- Endpoint-country diagnostics: {len(diagnostics)}",
        f"- Calibration-bin rows: {len(calibration_rows)}",
        f"- Top covariate-shift rows: {len(top_shift_rows)}",
        f"- Holdout prediction rows: {len(predictions)}",
        f"- Recommended-action counts: {json.dumps(action_counts, sort_keys=True)}",
    ]
    if weakest:
        memo.extend(
            [
                "",
                "## Weakest holdout",
                "",
                f"- Endpoint: {weakest['endpoint']}",
                f"- Country: {weakest['holdout']}",
                f"- AUC: {weakest['auc']:.3f}",
                f"- Positive rate: {weakest['positive_rate']:.3f}",
                f"- Training positive rate: {weakest['train_positive_rate']:.3f}",
                f"- Max absolute standardized covariate shift: {weakest['max_abs_smd']:.3f}",
                f"- Recommendation: {weakest['validation_interpretation']}",
            ]
        )
    memo.extend(
        [
            "",
            "## Manuscript use",
            "",
            "Use the package to state that country-to-country transfer is not uniformly reliable, especially for strict or rare endpoints. This strengthens the study because it prevents overinterpreting and motivates monitoring-priority outputs rather than pretending that an atlas is a compliance engine.",
        ]
    )
    memo_text = "\n".join(memo) + "\n"
    (REPORTS / "country_transfer_design_memo.md").write_text(memo_text, encoding="utf-8")
    (PUBLIC_REPORTS / "country_transfer_design_memo.md").write_text(memo_text, encoding="utf-8")

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "input": str(HYDRO_FEATURES),
        "max_iter": MAX_ITER,
        "random_state": RANDOM_STATE,
        "max_countries_per_target": MAX_COUNTRIES_PER_TARGET,
        "min_test_n": MIN_TEST_N,
        "min_class_n": MIN_CLASS_N,
        "outputs": {
            "diagnostics": str(TABLES / "country_transfer_prediction_diagnostics.csv"),
            "calibration_bins": str(TABLES / "country_transfer_calibration_bins.csv"),
            "covariate_shift_summary": str(TABLES / "country_transfer_covariate_shift_summary.csv"),
            "top_shift_features": str(TABLES / "country_transfer_top_shift_features.csv"),
            "design_diagnostics": str(TABLES / "country_transfer_design_diagnostics.csv"),
            "endpoint_summary": str(TABLES / "country_transfer_endpoint_design_summary.csv"),
            "holdout_predictions": str(TABLES / "country_transfer_holdout_predictions.csv.gz"),
            "validation_check_status": str(TABLES / "country_transfer_design_validation_check_status.csv"),
            "memo": str(REPORTS / "country_transfer_design_memo.md"),
        },
        "counts": {
            "diagnostic_rows": int(len(diagnostics)),
            "calibration_rows": int(len(calibration_rows)),
            "shift_summary_rows": int(len(shift_summary_rows)),
            "top_shift_rows": int(len(top_shift_rows)),
            "prediction_rows": int(len(predictions)),
            "endpoint_summary_rows": int(len(endpoint_summary)),
        },
        "note": "No figures are generated. The package supports conservative country-transfer interpretation boundaries for a public screening release.",
    }
    (REPORTS / "country_transfer_design_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (PUBLIC_REPORTS / "country_transfer_design_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
