#!/usr/bin/env python3
"""Validate that the full PFAS atlas pipeline has complete, usable outputs."""

from __future__ import annotations

import csv
import gzip
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import rasterio


BASE = Path(os.environ.get("BASE", str(Path.home() / "PFAS_Global_Risk_Atlas_data")))
REPORTS = BASE / "reports"
FEATURES = BASE / "features"
MODELS = BASE / "models"
MAPS = FEATURES / "maps"

TARGETS = ["detection", "exceedance_4ngL", "exceedance_10ngL", "exceedance_70ngL"]


DONE_MARKERS = [
    "stage0_inventory.done",
    "stage1_clean_occurrence.done",
    "stage2_train_baseline.done",
    "stage3_feature_index.done",
    "stage4_train_enhanced.done",
    "stage5_sklearn_strong.done",
    "stage6_spatial_covariates.done",
    "stage7_spatial_model.done",
    "stage8_global_grid_screening.done",
    "stage9_source_inventory.done",
    "stage9b_osm_source_inventory.done",
    "stage9c_osm_way_area_source_inventory.done",
    "stage10_source_pressure_features.done",
    "stage11_source_pressure_model.done",
    "stage12_global_grid_source_pressure_screening.done",
    "stage13_oecd_pfas_harmonization.done",
    "stage14_grdc_open_products.done",
    "stage15_grdc_hydrology_features.done",
    "stage16_source_pressure_hydrology_model.done",
    "stage17_global_grid_source_pressure_hydrology_screening.done",
    "stage18_validate_hydrology_outputs.done",
]


REQUIRED_REPORTS = [
    "occurrence_cleaning_summary.json",
    "baseline_training_summary.json",
    "enhanced_training_summary.json",
    "sklearn_strong_training_summary.json",
    "feature_index_summary.json",
    "spatial_covariate_extraction_summary.json",
    "spatial_model_training_summary.json",
    "global_grid_screening_summary.json",
    "source_inventory_cleaning_summary.json",
    "osm_source_inventory_summary.json",
    "osm_way_area_source_inventory_summary.json",
    "source_pressure_feature_summary.json",
    "source_pressure_model_training_summary.json",
    "global_grid_source_pressure_screening_summary.json",
    "oecd_pfas_harmonization_summary.json",
    "stage14_grdc_open_products_summary.json",
    "stage15_grdc_wiski_daily_summary.json",
    "grdc_hydrology_feature_summary.json",
    "source_pressure_hydrology_model_training_summary.json",
    "global_grid_source_pressure_hydrology_screening_summary.json",
    "hydrology_enhanced_outputs_validation_summary.json",
]


ROW_RULES = {
    "training_labels": {
        "path": FEATURES / "training" / "site_year_analyte_labels.csv.gz",
        "min": 1_000_000,
    },
    "site_spatial_covariates": {
        "path": FEATURES / "spatial" / "site_year_analyte_spatial_covariates.csv.gz",
        "min": 200_000,
    },
    "source_pressure_site_table": {
        "path": FEATURES / "source_pressure" / "site_year_analyte_source_pressure.csv.gz",
        "min": 200_000,
    },
    "global_grid_source_pressure": {
        "path": FEATURES / "source_pressure" / "global_grid_1deg_source_pressure.csv.gz",
        "exact": 64_800,
    },
    "global_grid_source_pressure_scenarios": {
        "path": FEATURES / "global_grid" / "global_grid_1deg_source_pressure_scenario_screening_probabilities.csv.gz",
        "exact": 777_600,
    },
    "global_grid_source_pressure_max_screening_probability": {
        "path": FEATURES / "global_grid" / "global_grid_1deg_source_pressure_max_screening_probability.csv.gz",
        "exact": 64_800,
    },
    "grdc_wiski_daily_summary": {
        "path": FEATURES / "hydrology" / "grdc_wiski_daily_flow_summary.csv.gz",
        "min": 4_000,
    },
    "hydrology_site_table": {
        "path": FEATURES / "hydrology" / "site_year_analyte_source_pressure_hydrology.csv.gz",
        "min": 200_000,
    },
    "hydrology_grid_table": {
        "path": FEATURES / "hydrology" / "global_grid_1deg_source_pressure_hydrology.csv.gz",
        "exact": 64_800,
    },
    "hydrology_global_scenarios": {
        "path": FEATURES / "global_grid" / "global_grid_1deg_source_pressure_hydrology_scenario_screening_probabilities.csv.gz",
        "exact": 777_600,
    },
    "hydrology_global_max_screening_probability": {
        "path": FEATURES / "global_grid" / "global_grid_1deg_source_pressure_hydrology_max_screening_probability.csv.gz",
        "exact": 64_800,
    },
}


MAP_FILES = [
    "global_grid_1deg_baseline_max_screening_probability_detection.tif",
    "global_grid_1deg_baseline_max_screening_probability_exceedance_4ngL.tif",
    "global_grid_1deg_baseline_max_screening_probability_exceedance_10ngL.tif",
    "global_grid_1deg_baseline_max_screening_probability_exceedance_70ngL.tif",
    "global_grid_1deg_source_pressure_max_screening_probability_detection.tif",
    "global_grid_1deg_source_pressure_max_screening_probability_exceedance_4ngL.tif",
    "global_grid_1deg_source_pressure_max_screening_probability_exceedance_10ngL.tif",
    "global_grid_1deg_source_pressure_max_screening_probability_exceedance_70ngL.tif",
    "global_grid_1deg_source_pressure_hydrology_max_screening_probability_detection.tif",
    "global_grid_1deg_source_pressure_hydrology_max_screening_probability_exceedance_4ngL.tif",
    "global_grid_1deg_source_pressure_hydrology_max_screening_probability_exceedance_10ngL.tif",
    "global_grid_1deg_source_pressure_hydrology_max_screening_probability_exceedance_70ngL.tif",
]


MODEL_FILES = [
    MODELS / "baseline" / "logistic_detection_model.json",
    MODELS / "baseline" / "logistic_exceedance_4ngL_model.json",
    MODELS / "enhanced" / "detection_logistic_model.json",
    MODELS / "enhanced" / "exceedance_4ngL_logistic_model.json",
    MODELS / "enhanced" / "exceedance_70ngL_logistic_model.json",
]

for target in TARGETS:
    MODEL_FILES.extend(
        [
            MODELS / "sklearn_strong" / f"{target}_hist_gradient_boosting.joblib",
            MODELS / "spatial" / f"{target}_spatial_hgb.joblib",
            MODELS / "source_pressure" / f"{target}_source_pressure_hgb.joblib",
            MODELS / "source_pressure_hydrology" / f"{target}_source_pressure_hydrology_hgb.joblib",
        ]
    )


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def file_info(path: Path, min_bytes: int = 1) -> dict[str, Any]:
    exists = path.exists()
    size = path.stat().st_size if exists else 0
    return {"path": str(path), "exists": exists, "bytes": size, "ok": exists and size >= min_bytes}


def count_csv_rows(path: Path) -> int | None:
    if not path.exists():
        return None
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        return max(0, sum(1 for _ in handle) - 1)


def first_csv_rows(path: Path, n: int = 3) -> list[dict[str, str]]:
    if not path.exists():
        return []
    opener = gzip.open if path.suffix == ".gz" else open
    out: list[dict[str, str]] = []
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            out.append(dict(row))
            if len(out) >= n:
                break
    return out


def tif_info(path: Path) -> dict[str, Any]:
    info = file_info(path)
    if not info["ok"]:
        return info
    try:
        with rasterio.open(path) as dataset:
            arr = dataset.read(1)
            mask = np.isfinite(arr)
            if dataset.nodata is not None:
                mask &= arr != dataset.nodata
            vals = arr[mask]
            info.update(
                {
                    "width": int(dataset.width),
                    "height": int(dataset.height),
                    "crs": str(dataset.crs),
                    "valid_pixels": int(vals.size),
                    "min": float(vals.min()) if vals.size else None,
                    "max": float(vals.max()) if vals.size else None,
                }
            )
        info["ok"] = info["ok"] and info["valid_pixels"] > 0
    except Exception as exc:  # noqa: BLE001
        info.update({"ok": False, "error": repr(exc)})
    return info


def collect_model_metrics(report_name: str) -> dict[str, Any]:
    path = REPORTS / report_name
    if not path.exists():
        return {"path": str(path), "exists": False, "ok": False}
    payload = load_json(path)
    target_metrics = {}
    errors = []
    for target, target_payload in payload.get("targets", {}).items():
        metrics = target_payload.get("test_metrics", {})
        auc = metrics.get("auc")
        n = metrics.get("n")
        target_metrics[target] = {"auc": auc, "n": n}
        if auc is None or auc < 0.5:
            errors.append(f"{target}:auc={auc}")
        if n is None or n <= 0:
            errors.append(f"{target}:n={n}")
    return {
        "path": str(path),
        "exists": True,
        "ok": not errors and bool(target_metrics),
        "errors": errors,
        "targets": target_metrics,
    }


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []

    done_checks = {name: file_info(REPORTS / name) for name in DONE_MARKERS}
    for name, info in done_checks.items():
        if not info["ok"]:
            errors.append(f"missing_done:{name}")

    report_checks = {name: file_info(REPORTS / name) for name in REQUIRED_REPORTS}
    for name, info in report_checks.items():
        if not info["ok"]:
            errors.append(f"missing_report:{name}")

    row_counts = {}
    row_samples = {}
    for name, rule in ROW_RULES.items():
        path = rule["path"]
        rows = count_csv_rows(path)
        row_counts[name] = {"path": str(path), "rows": rows}
        if rows is None:
            errors.append(f"missing_table:{name}")
            continue
        if "exact" in rule and rows != rule["exact"]:
            errors.append(f"row_count:{name}:expected={rule['exact']}:actual={rows}")
        if "min" in rule and rows < rule["min"]:
            errors.append(f"row_count:{name}:min={rule['min']}:actual={rows}")
        row_samples[name] = first_csv_rows(path, n=2)

    base_rows = row_counts.get("source_pressure_site_table", {}).get("rows")
    hydro_rows = row_counts.get("hydrology_site_table", {}).get("rows")
    if base_rows is not None and hydro_rows is not None and base_rows != hydro_rows:
        errors.append(f"hydrology_site_rows_mismatch:base={base_rows}:hydro={hydro_rows}")

    model_checks = {str(path.relative_to(BASE)): file_info(path, min_bytes=256) for path in MODEL_FILES}
    for name, info in model_checks.items():
        if not info["ok"]:
            errors.append(f"missing_model:{name}")

    map_checks = {name: tif_info(MAPS / name) for name in MAP_FILES}
    for name, info in map_checks.items():
        if not info.get("ok"):
            errors.append(f"bad_map:{name}")
        elif info.get("width") != 360 or info.get("height") != 180:
            errors.append(f"bad_map_shape:{name}:{info.get('width')}x{info.get('height')}")

    metric_checks = {
        "source_pressure": collect_model_metrics("source_pressure_model_training_summary.json"),
        "source_pressure_hydrology": collect_model_metrics(
            "source_pressure_hydrology_model_training_summary.json"
        ),
    }
    for name, info in metric_checks.items():
        if not info["ok"]:
            errors.append(f"bad_model_metrics:{name}:{info.get('errors')}")

    hydrology_validation = {}
    hydro_validation_path = REPORTS / "hydrology_enhanced_outputs_validation_summary.json"
    if hydro_validation_path.exists():
        hydrology_validation = load_json(hydro_validation_path)
        if hydrology_validation.get("status") != "ok":
            errors.append("hydrology_stage18_status_not_ok")

    grdc_status = {}
    grdc_report_path = REPORTS / "stage15_grdc_wiski_daily_summary.json"
    if grdc_report_path.exists():
        grdc_status = load_json(grdc_report_path).get("status_counts", {})
        ok_count = int(grdc_status.get("ok", 0))
        if ok_count < 4_000:
            errors.append(f"grdc_ok_station_count_lt_4000:{ok_count}")

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "status": "ok" if not errors else "failed",
        "errors": errors,
        "done_checks": done_checks,
        "report_checks": report_checks,
        "row_counts": row_counts,
        "model_checks": model_checks,
        "map_checks": map_checks,
        "metric_checks": metric_checks,
        "grdc_status_counts": grdc_status,
        "hydrology_stage18_status": hydrology_validation.get("status"),
        "row_samples": row_samples,
    }
    out_path = REPORTS / "full_pipeline_validation_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if errors:
        return 1
    (REPORTS / "stage19_full_pipeline_validation.done").write_text(
        datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
