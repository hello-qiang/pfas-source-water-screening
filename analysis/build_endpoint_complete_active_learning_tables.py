from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree


PROJECT = Path(__file__).resolve().parents[1]
FEATURES = PROJECT / "results" / "hpc_results_sync" / "features"
OUT = PROJECT / "results" / "public_validation_outputs"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"

EARTH_RADIUS_KM = 6371.0088
BUDGETS = [50, 100, 250, 500, 1000]

ENDPOINTS = [
    {
        "endpoint": "detection",
        "endpoint_label": "Detection",
        "screening_probability_col": "max_p_detection",
        "scenario_col": "max_scenario_detection",
    },
    {
        "endpoint": "exceedance_4ngL",
        "endpoint_label": "4 ng/L",
        "screening_probability_col": "max_p_exceedance_4ngL",
        "scenario_col": "max_scenario_exceedance_4ngL",
    },
    {
        "endpoint": "exceedance_10ngL",
        "endpoint_label": "10 ng/L",
        "screening_probability_col": "max_p_exceedance_10ngL",
        "scenario_col": "max_scenario_exceedance_10ngL",
    },
    {
        "endpoint": "exceedance_70ngL",
        "endpoint_label": "70 ng/L",
        "screening_probability_col": "max_p_exceedance_70ngL",
        "scenario_col": "max_scenario_exceedance_70ngL",
    },
]


def pct01(series: pd.Series) -> pd.Series:
    if series.max() == series.min():
        return pd.Series(np.ones(len(series)), index=series.index)
    return (series - series.min()) / (series.max() - series.min())


def ensure_dirs() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)


def monitoring_distances(grid: pd.DataFrame) -> pd.Series:
    labels = pd.read_csv(
        FEATURES / "training" / "site_year_analyte_labels.csv.gz",
        usecols=["lat", "lon", "has_coord"],
    )
    coords = labels[
        (labels["has_coord"] == 1)
        & labels["lat"].between(-90, 90)
        & labels["lon"].between(-180, 180)
    ][["lat", "lon"]].dropna().drop_duplicates()
    if coords.empty:
        raise RuntimeError("No monitoring coordinates are available for active-learning distance scoring.")
    tree = BallTree(np.deg2rad(coords[["lat", "lon"]].to_numpy()), metric="haversine")
    distances, _ = tree.query(np.deg2rad(grid[["lat", "lon"]].to_numpy()), k=1)
    return pd.Series(distances[:, 0] * EARTH_RADIUS_KM, index=grid.index)


def classify_priority(df: pd.DataFrame) -> pd.Series:
    high_probability = df["screening_probability"] >= df["screening_probability"].quantile(0.90)
    high_uncertainty = df["uncertainty"] >= df["uncertainty"].quantile(0.75)
    far = df["nearest_monitoring_km"] >= df["nearest_monitoring_km"].quantile(0.75)
    classes = pd.Series("lower_priority", index=df.index)
    classes.loc[high_probability & ~high_uncertainty] = "high_probability_high_confidence"
    classes.loc[high_probability & high_uncertainty] = "high_probability_high_uncertainty"
    classes.loc[(~high_probability) & high_uncertainty & far] = "low_probability_high_uncertainty"
    return classes


def build_endpoint_candidates(land: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for spec in ENDPOINTS:
        df = land.copy()
        df["endpoint"] = spec["endpoint"]
        df["endpoint_label"] = spec["endpoint_label"]
        df["screening_probability"] = df[spec["screening_probability_col"]]
        df["uncertainty"] = df["screening_probability"] * (1 - df["screening_probability"])
        df["max_scenario"] = df[spec["scenario_col"]]
        df["screening_probability_quantile"] = df["screening_probability"].rank(pct=True, method="average")
        df["uncertainty_quantile"] = df["uncertainty"].rank(pct=True, method="average")
        df["monitoring_distance_quantile"] = df["nearest_monitoring_km"].rank(pct=True, method="average")
        df["screening_probability_scaled"] = pct01(df["screening_probability"])
        df["uncertainty_scaled"] = pct01(df["uncertainty"])
        df["distance_scaled"] = np.minimum(df["nearest_monitoring_km"] / 1000.0, 1.0)
        df["active_learning_score"] = (
            0.55 * df["screening_probability_scaled"] + 0.25 * df["uncertainty_scaled"] + 0.20 * df["distance_scaled"]
        )
        df["priority_class"] = classify_priority(df)
        df = df.sort_values("active_learning_score", ascending=False).reset_index(drop=True)
        df.insert(0, "rank_endpoint", np.arange(1, len(df) + 1))
        rows.append(df)
    candidates = pd.concat(rows, ignore_index=True)
    keep = [
        "endpoint",
        "endpoint_label",
        "rank_endpoint",
        "grid_id",
        "row",
        "col",
        "lat",
        "lon",
        "screening_probability",
        "uncertainty",
        "nearest_monitoring_km",
        "screening_probability_quantile",
        "uncertainty_quantile",
        "monitoring_distance_quantile",
        "active_learning_score",
        "priority_class",
        "max_scenario",
        "max_p_detection",
        "max_p_exceedance_4ngL",
        "max_p_exceedance_10ngL",
        "max_p_exceedance_70ngL",
        "max_scenario_detection",
        "max_scenario_exceedance_4ngL",
        "max_scenario_exceedance_10ngL",
        "max_scenario_exceedance_70ngL",
    ]
    return candidates[keep]


def build_budget_tables(candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    endpoint_tables = []
    for budget in BUDGETS:
        for endpoint, group in candidates.groupby("endpoint", sort=False):
            sub = group.nsmallest(budget, "rank_endpoint").copy()
            sub.insert(0, "budget_n", budget)
            sub.insert(1, "selection_mode", "endpoint_specific")
            endpoint_tables.append(sub)
    endpoint_budget = pd.concat(endpoint_tables, ignore_index=True)

    balanced_rows = []
    endpoint_order = [spec["endpoint"] for spec in ENDPOINTS]
    ranked = {
        endpoint: group.sort_values("rank_endpoint").reset_index(drop=True)
        for endpoint, group in candidates.groupby("endpoint", sort=False)
    }
    for budget in BUDGETS:
        pointers = {endpoint: 0 for endpoint in endpoint_order}
        selected_grids: set[str] = set()
        selected = []
        while len(selected) < budget and any(pointers[e] < len(ranked[e]) for e in endpoint_order):
            for endpoint in endpoint_order:
                group = ranked[endpoint]
                while pointers[endpoint] < len(group) and group.loc[pointers[endpoint], "grid_id"] in selected_grids:
                    pointers[endpoint] += 1
                if pointers[endpoint] >= len(group):
                    continue
                row = group.loc[pointers[endpoint]].copy()
                pointers[endpoint] += 1
                selected_grids.add(str(row["grid_id"]))
                row["budget_n"] = budget
                row["selection_mode"] = "balanced_endpoint_round_robin"
                row["portfolio_rank"] = len(selected) + 1
                row["endpoint_trigger"] = endpoint
                selected.append(row)
                if len(selected) >= budget:
                    break
        balanced_rows.extend(selected)
    balanced = pd.DataFrame(balanced_rows)
    first_cols = ["budget_n", "selection_mode", "portfolio_rank", "endpoint_trigger"]
    balanced = balanced[first_cols + [c for c in candidates.columns if c not in first_cols]]
    return endpoint_budget, balanced


def summarize_candidates(candidates: pd.DataFrame, endpoint_budget: pd.DataFrame, balanced: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary_rows = []
    for endpoint, group in candidates.groupby("endpoint", sort=False):
        top = group.sort_values("rank_endpoint").iloc[0]
        classes = group["priority_class"].value_counts()
        top500 = group.nsmallest(500, "rank_endpoint")
        summary_rows.append(
            {
                "endpoint": endpoint,
                "endpoint_label": top["endpoint_label"],
                "land_like_cells": len(group),
                "screening_probability_p50": group["screening_probability"].quantile(0.50),
                "screening_probability_p90": group["screening_probability"].quantile(0.90),
                "uncertainty_p75": group["uncertainty"].quantile(0.75),
                "nearest_monitoring_km_p75": group["nearest_monitoring_km"].quantile(0.75),
                "top_grid_id": top["grid_id"],
                "top_lat": top["lat"],
                "top_lon": top["lon"],
                "top_scenario": top["max_scenario"],
                "top_screening_probability": top["screening_probability"],
                "top_uncertainty": top["uncertainty"],
                "top_nearest_monitoring_km": top["nearest_monitoring_km"],
                "top_active_learning_score": top["active_learning_score"],
                "top500_high_probability_high_uncertainty": int((top500["priority_class"] == "high_probability_high_uncertainty").sum()),
                "top500_high_probability_high_confidence": int((top500["priority_class"] == "high_probability_high_confidence").sum()),
                "all_high_probability_high_uncertainty": int(classes.get("high_probability_high_uncertainty", 0)),
                "all_high_probability_high_confidence": int(classes.get("high_probability_high_confidence", 0)),
                "all_low_probability_high_uncertainty": int(classes.get("low_probability_high_uncertainty", 0)),
                "all_lower_priority": int(classes.get("lower_priority", 0)),
            }
        )
    endpoint_summary = pd.DataFrame(summary_rows)

    budget_frames = []
    for label, table in [("endpoint_specific", endpoint_budget), ("balanced_endpoint_round_robin", balanced)]:
        group_cols = ["selection_mode", "budget_n"]
        if label == "endpoint_specific":
            group_cols.append("endpoint")
        grouped = table.groupby(group_cols, dropna=False)
        budget_frames.append(
            grouped.agg(
                selected_rows=("grid_id", "count"),
                unique_grid_cells=("grid_id", "nunique"),
                mean_screening_probability=("screening_probability", "mean"),
                median_screening_probability=("screening_probability", "median"),
                mean_uncertainty=("uncertainty", "mean"),
                median_nearest_monitoring_km=("nearest_monitoring_km", "median"),
                high_probability_high_uncertainty=("priority_class", lambda s: int((s == "high_probability_high_uncertainty").sum())),
                high_probability_high_confidence=("priority_class", lambda s: int((s == "high_probability_high_confidence").sum())),
                low_probability_high_uncertainty=("priority_class", lambda s: int((s == "low_probability_high_uncertainty").sum())),
            ).reset_index()
        )
    budget_summary = pd.concat(budget_frames, ignore_index=True)
    return endpoint_summary, budget_summary


def write_validation_check_status(candidates: pd.DataFrame, balanced: pd.DataFrame) -> pd.DataFrame:
    labelled = candidates["endpoint"].nunique()
    land_like = int(candidates.groupby("endpoint")["grid_id"].nunique().min())
    evidence = (
        "monitoring_priority_candidates_hydrology_all_endpoints.csv with "
        f"{len(candidates):,} endpoint-grid rows across {labelled} endpoints and {land_like:,} land-like cells; "
        "monitoring_priority_endpoint_budget_scenarios.csv and "
        "monitoring_priority_balanced_portfolio_scenarios.csv cover budgets "
        + ", ".join(str(b) for b in BUDGETS)
        + f" with {balanced['grid_id'].nunique():,} unique balanced candidate cells across all budgets"
    )
    status = pd.DataFrame(
        [
            {
                "validation_check": "Monitoring-priority product",
                "status": "complete",
                "evidence": evidence,
                "interpretation_limit": (
                    "Endpoint-complete monitoring-priority evidence layer; "
                    "display choices are separate from the released tabular candidate rankings."
                ),
            }
        ]
    )
    status.to_csv(TABLES / "active_learning_priority_validation_check_status.csv", index=False)
    return status


def main() -> None:
    ensure_dirs()
    grid = pd.read_csv(FEATURES / "global_grid" / "global_grid_1deg_source_pressure_hydrology_max_screening_probability.csv.gz")
    land = grid[grid["land_like"]].copy()
    land["nearest_monitoring_km"] = monitoring_distances(land)
    candidates = build_endpoint_candidates(land)
    endpoint_budget, balanced = build_budget_tables(candidates)
    endpoint_summary, budget_summary = summarize_candidates(candidates, endpoint_budget, balanced)
    status = write_validation_check_status(candidates, balanced)

    candidates.to_csv(TABLES / "monitoring_priority_candidates_hydrology_all_endpoints.csv", index=False)
    endpoint_budget.to_csv(TABLES / "monitoring_priority_endpoint_budget_scenarios.csv", index=False)
    balanced.to_csv(TABLES / "monitoring_priority_balanced_portfolio_scenarios.csv", index=False)
    endpoint_summary.to_csv(TABLES / "monitoring_priority_endpoint_summary.csv", index=False)
    budget_summary.to_csv(TABLES / "monitoring_priority_budget_summary.csv", index=False)

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "note": "No figures are generated. This workflow extends active-learning prioritization to all retained endpoints and budget scenarios.",
        "inputs": {
            "global_grid": str(FEATURES / "global_grid" / "global_grid_1deg_source_pressure_hydrology_max_screening_probability.csv.gz"),
            "labels": str(FEATURES / "training" / "site_year_analyte_labels.csv.gz"),
        },
        "outputs": {
            "all_endpoint_candidates": str(TABLES / "monitoring_priority_candidates_hydrology_all_endpoints.csv"),
            "endpoint_budget_scenarios": str(TABLES / "monitoring_priority_endpoint_budget_scenarios.csv"),
            "balanced_portfolio_scenarios": str(TABLES / "monitoring_priority_balanced_portfolio_scenarios.csv"),
            "endpoint_summary": str(TABLES / "monitoring_priority_endpoint_summary.csv"),
            "budget_summary": str(TABLES / "monitoring_priority_budget_summary.csv"),
            "validation_check_status": str(TABLES / "active_learning_priority_validation_check_status.csv"),
        },
        "counts": {
            "endpoints": len(ENDPOINTS),
            "land_like_cells": int(land["grid_id"].nunique()),
            "candidate_rows": int(len(candidates)),
            "endpoint_budget_rows": int(len(endpoint_budget)),
            "balanced_budget_rows": int(len(balanced)),
            "balanced_unique_cells": int(balanced["grid_id"].nunique()),
        },
        "validation_check_status": status.to_dict(orient="records"),
    }
    path = REPORTS / "active_learning_priority_manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest["counts"], indent=2))


if __name__ == "__main__":
    main()
