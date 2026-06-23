# Public code runbook

This code package contains the core processing, modelling, screening and validation scripts used by the study. It is organized for reruns against the public data release and a user-defined local working directory.

## Expected working layout

Most scripts use the `BASE` environment variable. A rerun workspace should follow this layout:

```text
$BASE/
  data/
  features/
    training/
    source_pressure/
    hydrology/
    global_grid/
    maps/
    predictions/
  models/
    source_pressure/
    source_pressure_hydrology/
  reports/
  results/
```

The paired public data package is archived in Zenodo at https://doi.org/10.5281/zenodo.20806202. The public archive folders can be used as reference products:

- `cleaned_source_data/` contains cleaned occurrence records, labels, source inventories, chemistry tables and hydrology source products.
- `core_project_data/` contains model-ready feature matrices, validation diagnostics, trained model artifacts, candidate tables and screening-probability surfaces.
- `core_code/` contains the scripts in this folder.

For full reruns, copy or symlink the required input files from `cleaned_source_data/` and `core_project_data/` into the working layout, or set the script-specific environment variables shown in `config.example.env`.

## Public data to working-layout mapping

The Zenodo data package can be staged into a rerun workspace with symlinks or copies. The code repository itself is the script root. The hydrology-enhanced branch expects:

```text
$BASE/features/hydrology/site_year_analyte_source_pressure_hydrology.csv.gz
$BASE/features/hydrology/source_pressure_hydrology_feature_columns.json
$BASE/features/hydrology/global_grid_1deg_source_pressure_hydrology.csv.gz
$BASE/models/source_pressure_hydrology/*.joblib
```

These correspond to:

```text
PFAS_Global_Risk_Atlas_core_analysis_data_v1/feature_matrices/site_year_analyte_source_pressure_hydrology.csv.gz
PFAS_Global_Risk_Atlas_core_analysis_data_v1/feature_dictionaries/source_pressure_hydrology_feature_columns.json
PFAS_Global_Risk_Atlas_core_analysis_data_v1/global_grid_features/global_grid_1deg_source_pressure_hydrology.csv.gz
PFAS_Global_Risk_Atlas_core_analysis_data_v1/model_artifacts/source_pressure_hydrology/*.joblib
```

For source-water-scope reuse, use `PFAS_Global_Risk_Atlas_core_analysis_data_v1/feature_matrices/site_year_analyte_source_pressure_hydrology_source_water.csv.gz` together with the matrix and analyte audit tables.

## Minimal syntax check

```bash
python3 - <<'PY'
from pathlib import Path
for path in Path(".").rglob("*.py"):
    compile(path.read_text(encoding="utf-8"), str(path), "exec")
print("syntax ok")
PY
```

## Hydrology-enhanced model rerun examples

```bash
BASE=/path/to/workspace bash pipeline/run_hydrology_enhanced_training.example.sh
BASE=/path/to/workspace bash pipeline/run_hydrology_enhanced_grid_prediction.example.sh
```

Model outputs are screening probabilities for prioritization and scientific interpretation. They are not regulatory compliance determinations.
