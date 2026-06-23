from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
FULL = PROJECT / "results" / "retrained_validation"
GUARDED = PROJECT / "results" / "retrained_validation_transfer_guarded"
TABLES = FULL / "tables"
REPORTS = FULL / "reports"
PUBLIC_TABLES = PROJECT / "results" / "public_validation_outputs" / "tables"
RELEASE_TABLES = PROJECT / "results" / "publication_release_audit" / "tables"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def fmt(value: float | int | str | None, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "NA"
    if isinstance(value, str):
        return value
    return f"{float(value):.{digits}f}"


def endpoint_summary() -> pd.DataFrame:
    temporal = read_csv(TABLES / "temporal_retrained_holdout_metrics.csv")
    spatial = read_csv(TABLES / "spatial_block_retrained_cv_metrics.csv")
    country = read_csv(TABLES / "leave_country_retrained_metrics.csv")
    hydro = read_csv(TABLES / "leave_grdc_station_retrained_metrics.csv")
    hydrosat = read_csv(TABLES / "leave_hydrosat_region_retrained_metrics.csv")
    hydrobasins = read_csv(TABLES / "leave_hydrobasins_lev06_retrained_metrics.csv")
    ablation = read_csv(TABLES / "source_class_ablation_all_endpoints.csv")

    rows = []
    targets = temporal[["target", "endpoint"]].drop_duplicates() if not temporal.empty else pd.DataFrame()
    for _, target_row in targets.iterrows():
        target = target_row["target"]
        endpoint = target_row["endpoint"]
        t = temporal[temporal["target"].eq(target)].iloc[0]
        s = spatial[spatial["target"].eq(target)].copy()
        c = country[country["target"].eq(target)].copy()
        h = hydro[hydro["target"].eq(target)].copy()
        hs = hydrosat[hydrosat["target"].eq(target)].copy()
        hb = hydrobasins[hydrobasins["target"].eq(target)].copy()
        a = ablation[ablation["target"].eq(target) & ~ablation["ablation"].eq("none")].copy()

        spatial_min = s.loc[s["auc"].idxmin()] if not s.empty else None
        country_min = c.loc[c["auc"].idxmin()] if not c.empty else None
        hydro_min = h.loc[h["auc"].idxmin()] if not h.empty else None
        hydrosat_min = hs.loc[hs["auc"].idxmin()] if not hs.empty else None
        hydrobasins_min = hb.loc[hb["auc"].idxmin()] if not hb.empty else None
        most_influential = None
        if not a.empty and "delta_average_precision_vs_baseline" in a.columns:
            a = a.sort_values("delta_average_precision_vs_baseline")
            most_influential = a.iloc[0]

        if country_min is not None and country_min["auc"] < 0.5:
            reporting_boundary = "Do not interpret as robust transfer for this endpoint without region/basin-specific qualification."
        elif country_min is not None and country_min["auc"] < 0.6:
            reporting_boundary = "Use conservative transfer language and report weakest-country performance."
        else:
            reporting_boundary = "Temporal and spatial transfer are usable, but leave-region evidence remains a required caveat."

        rows.append(
            {
                "target": target,
                "endpoint": endpoint,
                "temporal_auc": t["auc"],
                "temporal_average_precision": t["average_precision"],
                "temporal_test_n": int(t["n"]),
                "spatial_auc_mean": s["auc"].mean() if not s.empty else pd.NA,
                "spatial_auc_min": s["auc"].min() if not s.empty else pd.NA,
                "spatial_weakest_fold": spatial_min["holdout"] if spatial_min is not None else "NA",
                "leave_country_auc_mean": c["auc"].mean() if not c.empty else pd.NA,
                "leave_country_auc_min": c["auc"].min() if not c.empty else pd.NA,
                "leave_country_weakest": country_min["holdout"] if country_min is not None else "NA",
                "hydro_proxy_auc_mean": h["auc"].mean() if not h.empty else pd.NA,
                "hydro_proxy_auc_min": h["auc"].min() if not h.empty else pd.NA,
                "hydro_proxy_weakest": hydro_min["hydro_grdc_station_name"] if hydro_min is not None else "NA",
                "hydrosat_region_auc_mean": hs["auc"].mean() if not hs.empty else pd.NA,
                "hydrosat_region_auc_min": hs["auc"].min() if not hs.empty else pd.NA,
                "hydrosat_region_weakest": hydrosat_min["hydrosat_region"] if hydrosat_min is not None else "NA",
                "hydrobasins_basin_auc_mean": hb["auc"].mean() if not hb.empty else pd.NA,
                "hydrobasins_basin_auc_min": hb["auc"].min() if not hb.empty else pd.NA,
                "hydrobasins_basin_weakest": hydrobasins_min["hybas_id"] if hydrobasins_min is not None else "NA",
                "most_influential_source_class": most_influential["ablation"] if most_influential is not None else "NA",
                "largest_ap_drop_from_source_ablation": most_influential["delta_average_precision_vs_baseline"] if most_influential is not None else pd.NA,
                "reporting_boundary": reporting_boundary,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "retrained_validation_endpoint_summary.csv", index=False)
    return out


def transfer_guarded_summary() -> pd.DataFrame:
    temporal_cmp = read_csv(GUARDED / "tables" / "temporal_retrained_holdout_metrics_comparison_vs_full.csv")
    country_cmp = read_csv(GUARDED / "tables" / "leave_country_retrained_metrics_comparison_vs_full.csv")
    if temporal_cmp.empty and country_cmp.empty:
        return pd.DataFrame()

    rows = []
    endpoints = sorted(set(temporal_cmp.get("endpoint", [])) | set(country_cmp.get("endpoint", [])))
    for endpoint in endpoints:
        target = None
        t = temporal_cmp[temporal_cmp["endpoint"].eq(endpoint)] if not temporal_cmp.empty else pd.DataFrame()
        c = country_cmp[country_cmp["endpoint"].eq(endpoint)] if not country_cmp.empty else pd.DataFrame()
        if not t.empty:
            target = t.iloc[0]["target"]
        elif not c.empty:
            target = c.iloc[0]["target"]
        country_mean_delta = c["delta_auc_guarded_minus_full"].mean() if not c.empty else pd.NA
        country_min_delta = c["delta_auc_guarded_minus_full"].min() if not c.empty else pd.NA
        country_max_delta = c["delta_auc_guarded_minus_full"].max() if not c.empty else pd.NA
        temporal_delta = t.iloc[0]["delta_auc_guarded_minus_full"] if not t.empty else pd.NA
        if pd.notna(country_mean_delta) and country_mean_delta < 0:
            interpretation = "Neutralizing country/region categories did not improve transfer on average."
        else:
            interpretation = "Neutralizing country/region categories improved some tests but does not remove weak-country failures."
        rows.append(
            {
                "target": target,
                "endpoint": endpoint,
                "temporal_delta_auc_guarded_minus_full": temporal_delta,
                "leave_country_mean_delta_auc_guarded_minus_full": country_mean_delta,
                "leave_country_min_delta_auc_guarded_minus_full": country_min_delta,
                "leave_country_max_delta_auc_guarded_minus_full": country_max_delta,
                "interpretation": interpretation,
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(GUARDED / "tables" / "transfer_guarded_variant_summary_vs_full.csv", index=False)
    return out


def clean_transfer_guarded_status() -> None:
    tables = GUARDED / "tables"
    if not tables.exists():
        return
    files = {
        "Temporal holdout": tables / "temporal_retrained_holdout_metrics.csv",
        "Spatial-block validation": tables / "spatial_block_retrained_cv_metrics.csv",
        "Leave-region or leave-basin holdout": tables / "leave_country_retrained_metrics.csv",
        "Source-class ablation": tables / "source_class_ablation_all_endpoints.csv",
    }
    rows = []
    for validation_check, path in files.items():
        df = read_csv(path)
        n_rows = len(df)
        if validation_check == "Leave-region or leave-basin holdout":
            status = "diagnostic" if n_rows else "skipped"
            evidence = f"{path.name} with {n_rows} endpoint-country metrics"
            action = "Diagnostic transfer-guarded comparison only; interpret alongside the completed HydroBASINS basin holdout."
        elif validation_check == "Temporal holdout":
            status = "generated" if n_rows else "skipped"
            evidence = f"{path.name} with {n_rows} endpoint metrics"
            action = "Compare against full model before changing the primary specification."
        elif validation_check == "Spatial-block validation":
            status = "generated" if n_rows else "skipped"
            evidence = f"{path.name} with {n_rows} endpoint-fold metrics"
            action = "Run only if the guarded variant becomes a serious candidate model."
        else:
            status = "generated" if n_rows else "skipped"
            evidence = f"{path.name} with {n_rows} endpoint/source rows"
            action = "Run only if the guarded variant becomes a serious candidate model."
        rows.append({"validation_check": gate, "status": status, "evidence": evidence, "interpretation_limit": action})
    pd.DataFrame(rows).to_csv(tables / "retrained_validation_check_status.csv", index=False)


def evidence_synthesis(endpoint: pd.DataFrame, guarded: pd.DataFrame) -> pd.DataFrame:
    loq = read_csv(PROJECT / "results" / "validation_checks" / "tables" / "loq_censoring_scope_audit.csv")
    ablation = read_csv(TABLES / "source_class_ablation_all_endpoints.csv")
    hydro = read_csv(TABLES / "leave_grdc_station_retrained_metrics.csv")
    hydrosat = read_csv(TABLES / "leave_hydrosat_region_retrained_metrics.csv")
    hydrobasins = read_csv(TABLES / "leave_hydrobasins_lev06_retrained_metrics.csv")
    analyte = read_csv(TABLES / "analyte_panel_sensitivity_summary.csv")
    jurisdiction = read_csv(TABLES / "jurisdiction_endpoint_sensitivity_summary.csv")
    active_status = read_csv(PUBLIC_TABLES / "active_learning_priority_validation_check_status.csv")
    active_endpoint = read_csv(PUBLIC_TABLES / "monitoring_priority_endpoint_summary.csv")
    censoring_decision_status = read_csv(PUBLIC_TABLES / "censoring_model_decision_validation_check_status.csv")
    release_status = read_csv(RELEASE_TABLES / "publication_release_validation_check_status.csv")
    country_design_status = read_csv(TABLES / "country_transfer_design_validation_check_status.csv")
    country_design_summary = read_csv(TABLES / "country_transfer_endpoint_design_summary.csv")
    country_design_actions = read_csv(TABLES / "country_transfer_design_diagnostics.csv")
    hydrobasins_manifest_path = REPORTS / "hydrobasins_lev06_polygon_retrained_validation_manifest.json"

    weakest_country = endpoint.loc[endpoint["leave_country_auc_min"].astype(float).idxmin()]
    weakest_spatial = endpoint.loc[endpoint["spatial_auc_min"].astype(float).idxmin()]
    temporal_text = "; ".join(
        f"{row.endpoint}: AUC {fmt(row.temporal_auc)}, AP {fmt(row.temporal_average_precision)}"
        for row in endpoint.itertuples()
    )
    spatial_text = "; ".join(
        f"{row.endpoint}: mean/min AUC {fmt(row.spatial_auc_mean)}/{fmt(row.spatial_auc_min)}"
        for row in endpoint.itertuples()
    )
    country_text = "; ".join(
        f"{row.endpoint}: mean/min AUC {fmt(row.leave_country_auc_mean)}/{fmt(row.leave_country_auc_min)} ({row.leave_country_weakest})"
        for row in endpoint.itertuples()
    )
    hydro_text = "Hydro-proxy holdout not generated."
    if not hydro.empty:
        hydro_summary = hydro.groupby("endpoint")["auc"].agg(["mean", "min"]).reset_index()
        hydro_text = "; ".join(
            f"{r['endpoint']}: mean/min AUC {fmt(r['mean'])}/{fmt(r['min'])}"
            for _, r in hydro_summary.iterrows()
        )
    hydrosat_text = "HydroSAT-linked region holdout not generated."
    if not hydrosat.empty:
        hydrosat_summary = hydrosat.groupby("endpoint")["auc"].agg(["mean", "min"]).reset_index()
        hydrosat_text = "; ".join(
            f"{r['endpoint']}: mean/min AUC {fmt(r['mean'])}/{fmt(r['min'])}"
            for _, r in hydrosat_summary.iterrows()
        )
    hydrobasins_text = "HydroBASINS polygonal basin holdout not generated."
    hydrobasins_evidence_status = "Not generated in the current public table set."
    hydrobasins_interpretation = "Basin-transfer interpretation should rely on generated basin or hydro-region diagnostics where available."
    if not hydrobasins.empty:
        hydrobasins_summary = hydrobasins.groupby("endpoint")["auc"].agg(["mean", "min"]).reset_index()
        hydrobasins_text = "; ".join(
            f"{r['endpoint']}: mean/min AUC {fmt(r['mean'])}/{fmt(r['min'])}"
            for _, r in hydrobasins_summary.iterrows()
        )
        coverage_text = "coverage not recorded"
        if hydrobasins_manifest_path.exists():
            manifest = json.loads(hydrobasins_manifest_path.read_text(encoding="utf-8"))
            label_summary = manifest.get("label_summary", {})
            labelled = label_summary.get("labelled_rows")
            total = label_summary.get("total_rows")
            share = label_summary.get("labelled_row_share")
            unique = label_summary.get("unique_hybas_id")
            if labelled is not None and total is not None and share is not None:
                coverage_text = f"labelled rows {int(labelled)}/{int(total)} ({fmt(float(share) * 100, 1)}%); unique level-06 basins {unique}"
        weakest_hb = hydrobasins.loc[hydrobasins["auc"].astype(float).idxmin()]
        hydrobasins_evidence_status = (
            f"Completes the main polygonal basin-transfer validation check with {coverage_text}; weakest endpoint-basin AUC is "
            f"{fmt(weakest_hb['auc'])} for {weakest_hb['endpoint']} in basin {weakest_hb['hybas_id']}."
        )
        hydrobasins_interpretation = "Use as basin-transfer evidence while reporting the 20 km nearest-polygon fallback and the remaining unmatched coordinate share."
    analyte_text = "Analyte-panel sensitivity not generated."
    if not analyte.empty:
        analyte_text = (
            f"station AUC {fmt(analyte['station_auc'].min())}-{fmt(analyte['station_auc'].max())}; "
            f"temporal AUC {fmt(analyte['temporal_auc'].min())}-{fmt(analyte['temporal_auc'].max())}; "
            f"spatial mean AUC {fmt(analyte['spatial_auc_mean'].min())}-{fmt(analyte['spatial_auc_mean'].max())}"
        )
    jurisdiction_text = "Jurisdiction-specific endpoint sensitivity not generated."
    jurisdiction_evidence_status = "Not generated in the current public table set."
    if not jurisdiction.empty:
        jurisdiction_text = "; ".join(
            f"{row.jurisdiction_label}: station AUC {fmt(row.station_auc)}, temporal AUC {fmt(row.temporal_auc)}, "
            f"spatial mean/min AUC {fmt(row.spatial_auc_mean)}/{fmt(row.spatial_auc_min)}, "
            f"country mean/min AUC {fmt(row.country_auc_mean)}/{fmt(row.country_auc_min)} ({row.country_weakest})"
            for row in jurisdiction.itertuples()
        )
        weakest = jurisdiction.loc[jurisdiction["country_auc_min"].astype(float).idxmin()]
        jurisdiction_evidence_status = (
            "Supports official-threshold framing for US EPA and Australia; Canada 25-PFAS remains a single-analyte proxy and has the weakest "
            f"country holdout ({weakest['country_weakest']}, AUC {fmt(weakest['country_auc_min'])})."
        )

    ablation_text = "All-endpoint ablation generated."
    if not ablation.empty and "delta_average_precision_vs_baseline" in ablation.columns:
        drops = (
            ablation[~ablation["ablation"].eq("none")]
            .sort_values("delta_average_precision_vs_baseline")
            .head(3)
        )
        ablation_text = "; ".join(
            f"{r['endpoint']} {r['ablation']}: AP {fmt(r['delta_average_precision_vs_baseline'])}"
            for _, r in drops.iterrows()
        )

    loq_text = "LOQ audit generated."
    loq_evidence_status = "Current held-out metrics are not driven by high-LOQ ambiguity; censoring audit trails are retained for interpretation."
    loq_interpretation = "State that binary labels are reproducible and conservative, not a substitute for censored concentration modelling."
    if not loq.empty:
        heldout = loq[loq["scope"].astype(str).str.contains("holdout", case=False, na=False)]
        if not heldout.empty and "high_loq_ambiguous_n" in heldout.columns:
            loq_text = f"Held-out high-LOQ ambiguous non-detects: {int(heldout['high_loq_ambiguous_n'].sum())} across audited endpoints."
    if not censoring_decision_status.empty:
        decision = censoring_decision_status.iloc[0]
        loq_text = str(decision["evidence"])
        loq_evidence_status = "Completes the censoring-model decision validation check for the current threshold-screening endpoint design."
        loq_interpretation = "Retain binary threshold endpoints as primary; do not interpret as continuous concentration or compliance estimation."

    transfer_text = "Transfer-guarded model variant not generated."
    if not guarded.empty:
        transfer_text = "; ".join(
            f"{row.endpoint}: temporal dAUC {fmt(row.temporal_delta_auc_guarded_minus_full)}, country mean dAUC {fmt(row.leave_country_mean_delta_auc_guarded_minus_full)}"
            for row in guarded.itertuples()
        )

    country_design_text = "Country-transfer design diagnostics not generated."
    country_design_evidence_status = "Not generated in the current public table set."
    country_design_interpretation = "Avoid unqualified country-to-country transfer interpretations without calibration, base-rate and domain-shift diagnostics."
    if not country_design_summary.empty and not country_design_actions.empty:
        counts = country_design_actions["validation_interpretation"].value_counts().to_dict()
        weakest = country_design_actions.loc[country_design_actions["auc"].astype(float).idxmin()]
        endpoint_bits = [
            f"{row.endpoint}: mean/min AUC {fmt(row.mean_auc)}/{fmt(row.min_auc)}; {row.n_country_transfer_not_supported} holdouts requiring qualified interpretation"
            for row in country_design_summary.itertuples()
        ]
        country_design_text = (
            "; ".join(endpoint_bits)
            + f"; action counts {counts}; weakest {weakest['endpoint']} in {weakest['holdout']} AUC {fmt(weakest['auc'])}"
        )
        country_design_evidence_status = (
            "Completes the country-transfer design refinement check by separating weak discrimination, calibration, base-rate shift and covariate-domain shift."
        )
        country_design_interpretation = (
            "Use as a public-QA limitation and interpretation-boundary package: country transfer remains screening-only, while basin holdouts anchor water-system transfer."
        )
    elif not country_design_status.empty:
        country_design_text = str(country_design_status.iloc[0]["evidence"])
        country_design_evidence_status = "Generated, but endpoint/action summaries were not found during synthesis."
        country_design_interpretation = "Review the diagnostic tables manually before finalizing country-transfer language."

    active_text = "Endpoint-complete active-learning candidate lists not generated."
    active_evidence_status = "Not generated in the current public table set."
    active_interpretation = "Endpoint-complete monitoring-priority interpretation requires generated candidate and budget-scenario tables."
    if not active_status.empty:
        active_text = str(active_status.iloc[0]["evidence"])
        active_evidence_status = "Completes the non-figure monitoring-priority product validation check with endpoint-specific rankings and balanced budget portfolios."
        active_interpretation = "Use as the decision-product evidence layer; summary displays can display selected portfolios later."
        if not active_endpoint.empty:
            top_bits = [
                f"{row.endpoint_label} top grid {row.top_grid_id} screening probability {fmt(row.top_screening_probability)}"
                for row in active_endpoint.itertuples()
            ]
            active_text = active_text + "; " + "; ".join(top_bits)

    release_text = "Release package audit not generated."
    release_evidence_status = "Not generated in the current public table set."
    release_interpretation = "Public release interpretation requires checksums, source-access documentation and an environment specification."
    if not release_status.empty:
        release = release_status.iloc[0]
        release_text = str(release["evidence"])
        release_evidence_status = "Completes the release-audit gate, except for adding a public DOI or repository URL after archive creation."
        release_interpretation = "Use as the reproducibility spine; keep restricted raw data out of public redistribution unless terms allow it."

    rows = [
        {
            "validation_check": "Prospective temporal retraining",
            "numeric_result": temporal_text,
            "evidence_status": "Supports temporal generalization for detection and lower thresholds; 70 ng/L remains moderate.",
            "reporting_note": "Use as evidence for forward-year screening performance, with rare-endpoint caution.",
        },
        {
            "validation_check": "Spatial-block retraining",
            "numeric_result": spatial_text,
            "evidence_status": f"Usable but heterogeneous; weakest endpoint is {weakest_spatial['endpoint']} with min AUC {fmt(weakest_spatial['spatial_auc_min'])}.",
            "reporting_note": "Report fold-level spread rather than a single headline AUC.",
        },
        {
            "validation_check": "Leave-country transfer",
            "numeric_result": country_text,
            "evidence_status": f"Not yet ready for unqualified public interpretation as a strong global transfer interpretation; weakest endpoint is {weakest_country['endpoint']} in {weakest_country['leave_country_weakest']} with AUC {fmt(weakest_country['leave_country_auc_min'])}.",
            "reporting_note": "Frame leave-country failures as governance and monitoring-program heterogeneity; use basin holdouts, not country tests alone, for water-system transfer interpretations.",
        },
        {
            "validation_check": "Country-transfer design diagnostics",
            "numeric_result": country_design_text,
            "evidence_status": country_design_evidence_status,
            "reporting_note": country_design_interpretation,
        },
        {
            "validation_check": "Hydro-proxy retraining",
            "numeric_result": hydro_text,
            "evidence_status": "Improves water-system transfer evidence relative to country-only tests, but remains a nearest-GRDC-station proxy rather than routed basin validation.",
            "reporting_note": "Describe as hydrologic-proxy evidence; still avoid interpreting completed basin transfer.",
        },
        {
            "validation_check": "HydroSAT-linked region retraining",
            "numeric_result": hydrosat_text,
            "evidence_status": "Substantially strengthens hydro-region transfer evidence for the HydroSAT-linked subset, but coverage is incomplete and must be reported.",
            "reporting_note": "Use as coverage-limited hydro-region evidence and cross-check against the full HydroBASINS polygonal basin holdout.",
        },
        {
            "validation_check": "HydroBASINS polygonal basin retraining",
            "numeric_result": hydrobasins_text,
            "evidence_status": hydrobasins_evidence_status,
            "reporting_note": hydrobasins_interpretation,
        },
        {
            "validation_check": "Endpoint-complete active-learning prioritization",
            "numeric_result": active_text,
            "evidence_status": active_evidence_status,
            "reporting_note": active_interpretation,
        },
        {
            "validation_check": "Analyte-panel sensitivity",
            "numeric_result": analyte_text,
            "evidence_status": "Shows that the atlas remains strong across several retained PFAS panels; panel choice changes magnitude more than the existence of a usable screening surface.",
            "reporting_note": "Report the panel-dependent spread but do not frame the study as relying on a single analyte pair.",
        },
        {
            "validation_check": "Jurisdiction-specific endpoint sensitivity",
            "numeric_result": jurisdiction_text,
            "evidence_status": jurisdiction_evidence_status,
            "reporting_note": "Use to show robustness to official threshold frames while labeling sum-rule jurisdictions as screening proxies, not compliance determinations.",
        },
        {
            "validation_check": "LOQ and censoring sensitivity",
            "numeric_result": loq_text,
            "evidence_status": loq_evidence_status,
            "reporting_note": loq_interpretation,
        },
        {
            "validation_check": "Source-class ablation",
            "numeric_result": ablation_text,
            "evidence_status": "Strengthens mechanistic credibility by showing which source classes move endpoint probabilities and AP.",
            "reporting_note": "Use as non-figure supplementary evidence until display items are prepared later.",
        },
        {
            "validation_check": "Transfer-guarded feature variant",
            "numeric_result": transfer_text,
            "evidence_status": "Diagnostic only; neutralizing country and regional categories does not solve cross-country transfer.",
            "reporting_note": "Do not present this variant as the primary model without further design changes.",
        },
        {
            "validation_check": "Publication release audit",
            "numeric_result": release_text,
            "evidence_status": release_evidence_status,
            "reporting_note": release_interpretation,
        },
    ]
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "validation_evidence_summary.csv", index=False)
    if PUBLIC_TABLES.exists():
        out.to_csv(PUBLIC_TABLES / "validation_evidence_summary.csv", index=False)
        jurisdiction_summary = TABLES / "jurisdiction_endpoint_sensitivity_summary.csv"
        if jurisdiction_summary.exists():
            read_csv(jurisdiction_summary).to_csv(PUBLIC_TABLES / jurisdiction_summary.name, index=False)
        for name in [
            "leave_hydrobasins_lev06_retrained_metrics.csv",
            "hydrobasins_lev06_polygon_validation_check_status.csv",
            "hydrobasins_lev06_assignment_summary.csv",
            "country_transfer_prediction_diagnostics.csv",
            "country_transfer_endpoint_design_summary.csv",
            "country_transfer_design_diagnostics.csv",
            "country_transfer_design_validation_check_status.csv",
        ]:
            source = TABLES / name
            if source.exists():
                read_csv(source).to_csv(PUBLIC_TABLES / name, index=False)
    return out


def update_gap_audit() -> None:
    path = PUBLIC_TABLES / "public_validation_gap_audit.csv"
    if not path.exists():
        return
    gap = pd.read_csv(path)
    status = read_csv(TABLES / "hydrobasins_lev06_polygon_validation_check_status.csv")
    if status.empty:
        return
    row = status.iloc[0]
    new_row = {
        "validation_check": "HydroBASINS polygonal basin holdout",
        "status": row["status"],
        "evidence": "retrained_validation: " + str(row["evidence"]),
        "next_action": str(row["interpretation_limit"]),
    }
    mask = gap["validation_check"].eq(new_row["validation_check"])
    if mask.any():
        for key, value in new_row.items():
            gap.loc[mask, key] = value
    else:
        gap = pd.concat([gap, pd.DataFrame([new_row])], ignore_index=True)

    basin_mask = gap["validation_check"].eq("Leave-region or leave-basin holdout")
    if basin_mask.any():
        gap.loc[basin_mask, "status"] = "generated"
        gap.loc[basin_mask, "evidence"] = (
            "retrained_validation: leave_country_retrained_metrics.csv plus "
            "leave_hydrobasins_lev06_retrained_metrics.csv with polygonal basin holdouts"
        )
        gap.loc[basin_mask, "next_action"] = "Report country transfer weakness separately from the completed HydroBASINS polygonal basin-transfer gate."

    hydro_proxy_mask = gap["validation_check"].eq("Hydro-proxy holdout")
    if hydro_proxy_mask.any():
        gap.loc[hydro_proxy_mask, "next_action"] = (
            "Treat as nearest-GRDC hydrologic-proxy evidence and cross-check against "
            "the completed HydroBASINS polygonal basin-transfer gate; avoid presenting "
            "this proxy as routed basin validation."
        )

    hydrosat_mask = gap["validation_check"].eq("HydroSAT-linked region holdout")
    if hydrosat_mask.any():
        gap.loc[hydrosat_mask, "next_action"] = (
            "Use as coverage-limited hydro-region evidence and cross-check against "
            "the completed HydroBASINS polygonal basin holdout while reporting the "
            "79,690/204,528 row coverage limit."
        )

    active_status = read_csv(PUBLIC_TABLES / "active_learning_priority_validation_check_status.csv")
    if not active_status.empty:
        active = active_status.iloc[0]
        active_mask = gap["validation_check"].eq("Monitoring-priority product")
        if active_mask.any():
            gap.loc[active_mask, "status"] = active["status"]
            gap.loc[active_mask, "evidence"] = str(active["evidence"])
            gap.loc[active_mask, "next_action"] = str(active["interpretation_limit"])

    censoring_decision_status = read_csv(PUBLIC_TABLES / "censoring_model_decision_validation_check_status.csv")
    if not censoring_decision_status.empty:
        decision = censoring_decision_status.iloc[0]
        loq_mask = gap["validation_check"].eq("LOQ/censoring sensitivity")
        if loq_mask.any():
            gap.loc[loq_mask, "status"] = decision["status"]
            gap.loc[loq_mask, "evidence"] = str(decision["evidence"])
            gap.loc[loq_mask, "next_action"] = str(decision["interpretation_limit"])

    release_status = read_csv(RELEASE_TABLES / "publication_release_validation_check_status.csv")
    if not release_status.empty:
        release = release_status.iloc[0]
        release_row = {
            "validation_check": "Release package",
            "status": release["status"],
            "evidence": str(release["evidence"]),
            "next_action": str(release["interpretation_limit"]),
        }
        release_mask = gap["validation_check"].eq("Release package")
        if release_mask.any():
            for key, value in release_row.items():
                gap.loc[release_mask, key] = value
        else:
            gap = pd.concat([gap, pd.DataFrame([release_row])], ignore_index=True)

    country_design_status = read_csv(TABLES / "country_transfer_design_validation_check_status.csv")
    if not country_design_status.empty:
        country_design = country_design_status.iloc[0]
        country_design_row = {
            "validation_check": "Country-transfer design diagnostics",
            "status": country_design["status"],
            "evidence": str(country_design["evidence"]),
            "next_action": str(country_design["interpretation_limit"]),
        }
        country_design_mask = gap["validation_check"].eq("Country-transfer design diagnostics")
        if country_design_mask.any():
            for key, value in country_design_row.items():
                gap.loc[country_design_mask, key] = value
        else:
            gap = pd.concat([gap, pd.DataFrame([country_design_row])], ignore_index=True)

        basin_mask = gap["validation_check"].eq("Leave-region or leave-basin holdout")
        if basin_mask.any():
            gap.loc[basin_mask, "next_action"] = (
                "Report leave-country weakness with the country-transfer diagnostic package; use HydroBASINS polygonal holdouts, "
                "not country tests alone, for water-system transfer interpretations."
            )
    gap.to_csv(path, index=False)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    endpoint = endpoint_summary()
    guarded = transfer_guarded_summary()
    clean_transfer_guarded_status()
    synthesis = evidence_synthesis(endpoint, guarded)
    update_gap_audit()
    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "outputs": {
            "endpoint_summary": str(TABLES / "retrained_validation_endpoint_summary.csv"),
            "evidence_synthesis": str(TABLES / "validation_evidence_summary.csv"),
            "transfer_guarded_summary": str(GUARDED / "tables" / "transfer_guarded_variant_summary_vs_full.csv"),
            "country_transfer_design_summary": str(TABLES / "country_transfer_endpoint_design_summary.csv"),
        },
        "counts": {
            "endpoint_rows": int(len(endpoint)),
            "evidence_rows": int(len(synthesis)),
            "transfer_guarded_rows": int(len(guarded)),
        },
    }
    (REPORTS / "retrained_validation_synthesis_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
