# PFAS Source-Water Screening

[![Data DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20806202.svg)](https://doi.org/10.5281/zenodo.20806202)

This repository contains the core reproducibility code for a global PFAS source-water screening analysis under selective monitoring. The workflow harmonizes PFAS occurrence records, builds source-pressure and hydrologic feature matrices, trains screening models, generates global one-degree screening-probability surfaces and evaluates transferability through validation and sensitivity analyses.

The paired public data package is archived in Zenodo: https://doi.org/10.5281/zenodo.20806202.

## Repository Contents

| Path | Purpose |
| --- | --- |
| `pipeline/` | Main processing, feature-construction, model-training and global screening scripts. |
| `analysis/` | Validation, transferability, endpoint-sensitivity and active-learning support analyses. |
| `config.example.env` | Example environment variables for portable reruns. |
| `environment.yml` | Conda environment specification. |
| `requirements.txt` | Python package requirements for pip-based installation. |
| `RUNBOOK.md` | Step-by-step notes for staging public data and rerunning key workflow branches. |
| `file_manifest.csv` | File inventory with SHA-256 checksums for the code release. |

## Installation

Python 3.10 or newer is recommended. A conda environment can be created with:

```bash
conda env create -f environment.yml
conda activate pfas-source-water-screening
```

Alternatively, install the required Python packages with pip:

```bash
python3 -m pip install -r requirements.txt
```

## Public Data

The Zenodo record contains the cleaned source-data products and core analysis data needed to stage reruns:

- `PFAS_Global_Risk_Atlas_cleaned_source_data_v1`: harmonized occurrence, chemistry, source-inventory, hydrology and provenance tables.
- `PFAS_Global_Risk_Atlas_core_analysis_data_v1`: model-ready feature matrices, screening-probability outputs, model artifacts, candidate tables and validation diagnostics.

For hydrology-enhanced reruns, the core data package provides the main feature matrix, feature-column dictionary, global grid feature table and trained model artifacts referenced in `RUNBOOK.md`.

## Expected Working Layout

Most scripts use the `BASE` environment variable. A rerun workspace should be organized as:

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

The example configuration file can be copied and adapted:

```bash
cp config.example.env .env
```

The hydrology-enhanced workflow can then be launched with:

```bash
BASE=/path/to/workspace bash pipeline/run_hydrology_enhanced_training.example.sh
BASE=/path/to/workspace bash pipeline/run_hydrology_enhanced_grid_prediction.example.sh
```

## Quick Validation

Run a syntax check after cloning or modifying the repository:

```bash
python3 - <<'PY'
from pathlib import Path
for path in Path(".").rglob("*.py"):
    compile(path.read_text(encoding="utf-8"), str(path), "exec")
print("syntax ok")
PY
```

## Output Interpretation

Public tables use screening terminology. Columns and categorical values that refer to model outputs are expressed as `screening_probability`, `screening_probability_quantile`, `high_probability_high_uncertainty` and related terms. These values describe modelled screening evidence for prioritization and hypothesis generation. They are not direct measurements or regulatory compliance determinations.

## Citation

If using this code, cite the GitHub repository and the paired Zenodo data record:

```text
PFAS Global Source-Water Screening Study Contributors. Core code for global PFAS source-water screening under selective monitoring. GitHub. https://github.com/hello-qiang/pfas-source-water-screening
```

```text
PFAS Global Source-Water Screening Study Contributors. Selective monitoring constrains global screening of PFAS source-water vulnerability: public data deposit. Zenodo. https://doi.org/10.5281/zenodo.20806202
```

The final article citation should be used once available.

## License

This code is released under the MIT License. See `LICENSE` for details.
