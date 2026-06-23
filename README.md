# Core reproducibility code

This folder contains the core research code for reproducing the processing, modelling, screening, validation and sensitivity-analysis workflow.

The hydrology-enhanced training and grid-screening steps reuse the parameterized source-pressure model and grid-prediction scripts. Example wrappers show the environment variables used for that branch in a portable working layout.

## Reuse notes

The code expects a working directory with `features/`, `models/`, `reports/` and `data/` subfolders. The deposited data folders provide cleaned inputs and reference outputs; reruns can either copy or symlink selected files into the working layout, or set the environment variables shown in the example wrappers.

Install dependencies with:

```bash
python3 -m pip install -r requirements.txt
```

The public code uses screening terminology consistent with the released data tables. Outputs named `screening_probability` are modelled screening scores for prioritization, not regulatory compliance decisions.

See `RUNBOOK.md` and `config.example.env` for the expected public-release layout and rerun examples.

## Data availability

The paired public data package is archived in Zenodo at https://doi.org/10.5281/zenodo.20806202.
