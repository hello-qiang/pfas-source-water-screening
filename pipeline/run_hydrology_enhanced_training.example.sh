#!/usr/bin/env bash
set -Eeuo pipefail

BASE="${BASE:-$(pwd)}"
export PFAS_SOURCE_MODEL_INPUT="${BASE}/features/hydrology/site_year_analyte_source_pressure_hydrology.csv.gz"
export PFAS_SOURCE_MODEL_FEATURE_COLS_JSON="${BASE}/features/hydrology/source_pressure_hydrology_feature_columns.json"
export PFAS_SOURCE_MODEL_OUT="${BASE}/models/source_pressure_hydrology"
export PFAS_SOURCE_MODEL_REPORT="source_pressure_hydrology_model_training_summary.json"
export PFAS_SOURCE_MODEL_DONE="stage16_source_pressure_hydrology_model.done"
export PFAS_SOURCE_MODEL_FILENAME_TEMPLATE="{target}_source_pressure_hydrology_hgb.joblib"
export PFAS_SOURCE_MODEL_PREDICTION_TABLE="site_year_analyte_source_pressure_hydrology_model_predictions.csv.gz"
export PFAS_SOURCE_MODEL_TOP_CANDIDATES="top_site_year_analyte_source_pressure_hydrology_candidates.csv"
export PFAS_SOURCE_MODEL_PROB_PREFIX="p_source_pressure_hydrology_"
python3 pipeline/stage11_train_source_pressure_model.py
