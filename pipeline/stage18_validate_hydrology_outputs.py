#!/usr/bin/env python3
"""Validate GRDC hydrology-enhanced outputs after Stage15-17."""

from __future__ import annotations

import csv
import gzip
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio


BASE = Path(os.environ.get("BASE", str(Path.home() / "PFAS_Global_Risk_Atlas_data")))
REPORTS = BASE / "reports"
HYDRO = BASE / "features" / "hydrology"
GLOBAL = BASE / "features" / "global_grid"
MAPS = BASE / "features" / "maps"
MODELS = BASE / "models" / "source_pressure_hydrology"

TARGETS = ["detection", "exceedance_4ngL", "exceedance_10ngL", "exceedance_70ngL"]


def count_csv_rows(path: Path) -> int:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        return max(0, sum(1 for _ in f) - 1)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_file(path: Path, min_bytes: int = 1) -> dict:
    exists = path.exists()
    size = path.stat().st_size if exists else 0
    return {"path": str(path), "exists": exists, "bytes": size, "ok": exists and size >= min_bytes}


def tif_stats(path: Path) -> dict:
    info = check_file(path)
    if not info["ok"]:
        return info
    with rasterio.open(path) as ds:
        arr = ds.read(1)
        nodata = ds.nodata
        mask = np.isfinite(arr)
        if nodata is not None:
            mask &= arr != nodata
        vals = arr[mask]
        info.update(
            {
                "width": int(ds.width),
                "height": int(ds.height),
                "valid_pixels": int(vals.size),
                "min": float(vals.min()) if vals.size else None,
                "max": float(vals.max()) if vals.size else None,
            }
        )
    info["ok"] = info["ok"] and info["valid_pixels"] > 0
    return info


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []

    expected_files = {
        "grdc_wiski_summary": HYDRO / "grdc_wiski_daily_flow_summary.csv.gz",
        "hydrology_site_table": HYDRO / "site_year_analyte_source_pressure_hydrology.csv.gz",
        "hydrology_grid_table": HYDRO / "global_grid_1deg_source_pressure_hydrology.csv.gz",
        "hydrology_feature_cols": HYDRO / "source_pressure_hydrology_feature_columns.json",
        "scenario_screening_probabilities": GLOBAL / "global_grid_1deg_source_pressure_hydrology_scenario_screening_probabilities.csv.gz",
        "max_screening_probability": GLOBAL / "global_grid_1deg_source_pressure_hydrology_max_screening_probability.csv.gz",
        "feature_report": REPORTS / "grdc_hydrology_feature_summary.json",
        "model_report": REPORTS / "source_pressure_hydrology_model_training_summary.json",
        "grid_report": REPORTS / "global_grid_source_pressure_hydrology_screening_summary.json",
    }
    file_checks = {name: check_file(path) for name, path in expected_files.items()}
    for name, info in file_checks.items():
        if not info["ok"]:
            errors.append(f"missing_or_empty:{name}:{info['path']}")

    model_files = {
        target: check_file(MODELS / f"{target}_source_pressure_hydrology_hgb.joblib", min_bytes=1024)
        for target in TARGETS
    }
    for target, info in model_files.items():
        if not info["ok"]:
            errors.append(f"missing_model:{target}:{info['path']}")

    row_counts = {}
    for name in ["grdc_wiski_summary", "hydrology_site_table", "hydrology_grid_table", "scenario_screening_probabilities", "max_screening_probability"]:
        path = expected_files[name]
        if path.exists():
            row_counts[name] = count_csv_rows(path)

    if row_counts.get("grdc_wiski_summary", 0) < 1000:
        errors.append("grdc_wiski_summary_rows_lt_1000")
    if row_counts.get("hydrology_site_table", 0) < 100000:
        errors.append("hydrology_site_table_rows_lt_100000")
    if row_counts.get("hydrology_grid_table", 0) != 64800:
        errors.append("hydrology_grid_table_rows_not_64800")
    if row_counts.get("scenario_screening_probabilities", 0) != 777600:
        errors.append("scenario_prediction_rows_not_777600")
    if row_counts.get("max_screening_probability", 0) != 64800:
        errors.append("max_screening_probability_rows_not_64800")

    report_payloads = {}
    for name in ["feature_report", "model_report", "grid_report"]:
        path = expected_files[name]
        if path.exists():
            report_payloads[name] = load_json(path)

    if "model_report" in report_payloads:
        targets = report_payloads["model_report"].get("targets", {})
        for target in TARGETS:
            metrics = targets.get(target, {}).get("test_metrics", {})
            auc = metrics.get("auc")
            n = metrics.get("n")
            if auc is None or auc < 0.5:
                errors.append(f"bad_auc:{target}:{auc}")
            if n is None or n <= 0:
                errors.append(f"bad_test_n:{target}:{n}")

    tif_checks = {
        target: tif_stats(MAPS / f"global_grid_1deg_source_pressure_hydrology_max_screening_probability_{target}.tif")
        for target in TARGETS
    }
    for target, info in tif_checks.items():
        if not info.get("ok"):
            errors.append(f"bad_tif:{target}:{info.get('path')}")

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "ok" if not errors else "failed",
        "errors": errors,
        "file_checks": file_checks,
        "model_files": model_files,
        "row_counts": row_counts,
        "tif_checks": tif_checks,
        "reports_present": sorted(report_payloads),
    }
    (REPORTS / "hydrology_enhanced_outputs_validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if errors:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 1
    (REPORTS / "stage18_validate_hydrology_outputs.done").write_text(
        datetime.now().isoformat(timespec="seconds") + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
