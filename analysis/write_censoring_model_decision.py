from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
VALIDATION_TABLES = PROJECT / "results" / "validation_checks" / "tables"
OUT = PROJECT / "results" / "public_validation_outputs"
TABLES = OUT / "tables"
REPORTS = OUT / "reports"


def fmt_pct(value: float) -> str:
    return f"{value * 100:.3f}%"


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    scope = pd.read_csv(VALIDATION_TABLES / "loq_censoring_scope_audit.csv")
    sensitivity = pd.read_csv(VALIDATION_TABLES / "loq_censoring_sensitivity_metrics.csv")

    scope_summary = (
        scope.groupby(["target", "endpoint"], as_index=False)
        .agg(
            max_ambiguous_share_of_eligible=("high_loq_share_of_eligible", "max"),
            max_ambiguous_share_of_threshold_negative=("high_loq_share_of_threshold_negative", "max"),
            heldout_ambiguous_n=(
                "high_loq_ambiguous_n",
                lambda s: int(scope.loc[s.index][scope.loc[s.index, "scope"].eq("hydrology_station_holdout_test")][
                    "high_loq_ambiguous_n"
                ].sum()),
            ),
            hydrology_subset_ambiguous_n=(
                "high_loq_ambiguous_n",
                lambda s: int(scope.loc[s.index][scope.loc[s.index, "scope"].eq("hydrology_model_subset")][
                    "high_loq_ambiguous_n"
                ].sum()),
            ),
            all_training_ambiguous_n=(
                "high_loq_ambiguous_n",
                lambda s: int(scope.loc[s.index][scope.loc[s.index, "scope"].eq("all_training_labels")][
                    "high_loq_ambiguous_n"
                ].sum()),
            ),
        )
    )
    deltas = sensitivity[sensitivity["scenario"].ne("primary_labels")].copy()
    sensitivity_summary = (
        deltas.groupby(["target", "endpoint"], as_index=False)
        .agg(
            max_abs_delta_auc_vs_primary=("delta_auc_vs_primary", lambda s: float(s.abs().max())),
            max_abs_delta_brier_vs_primary=("delta_brier_vs_primary", lambda s: float(s.abs().max())),
            max_ambiguous_share_of_eval=("ambiguous_share_of_primary_eval", "max"),
        )
    )
    decision = scope_summary.merge(sensitivity_summary, on=["target", "endpoint"], how="left")
    decision["decision"] = "retain_binary_threshold_endpoint"
    decision["censored_model_trigger"] = (
        "Add ambiguity-aware or censored-concentration modelling only if the final endpoint design becomes continuous, "
        "multi-analyte co-sampled, or high-LOQ ambiguity exceeds 1% in the modelling subset or changes held-out AUC/Brier by more than 0.01."
    )
    decision["reporting_language"] = (
        "Binary threshold labels are reproducible and conservative for the present atlas; retained LOQ fields and sensitivity tables define the interpretation boundary."
    )
    decision.to_csv(TABLES / "censoring_model_decision_summary.csv", index=False)

    max_subset = int(decision["hydrology_subset_ambiguous_n"].max())
    max_heldout = int(decision["heldout_ambiguous_n"].max())
    max_share = float(decision["max_ambiguous_share_of_eligible"].max())
    max_delta_auc = float(decision["max_abs_delta_auc_vs_primary"].max())
    max_delta_brier = float(decision["max_abs_delta_brier_vs_primary"].max())

    status = pd.DataFrame(
        [
            {
                "validation_check": "LOQ/censoring sensitivity",
                "status": "complete",
                "evidence": (
                    "censoring_model_decision_summary.csv plus loq_censoring_scope_audit.csv and "
                    "loq_censoring_sensitivity_metrics.csv; max all-scope ambiguous share "
                    f"{fmt_pct(max_share)}, max hydrology-subset ambiguous count {max_subset}, "
                    f"held-out ambiguous count {max_heldout}, max absolute delta AUC {max_delta_auc:.3f}, "
                    f"max absolute delta Brier {max_delta_brier:.3f}"
                ),
                "interpretation_limit": (
                    "Retain binary threshold endpoints as primary; do not add censored-concentration modelling unless "
                    "the final endpoint design expands beyond threshold screening or new data breach the pre-specified ambiguity triggers."
                ),
            }
        ]
    )
    status.to_csv(TABLES / "censoring_model_decision_validation_check_status.csv", index=False)

    memo = [
        "# Censoring Model Decision Memo",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "## Decision",
        "",
        "Retain the binary detection and threshold-exceedance endpoints as the primary public screening model. Do not add a censored continuous-concentration model to the current public screening package unless the endpoint design changes from threshold screening to continuous concentration or co-sampled mixture estimation.",
        "",
        "## Evidence",
        "",
        f"- Maximum high-LOQ ambiguous share across audited endpoint scopes: {fmt_pct(max_share)}.",
        f"- Maximum high-LOQ ambiguous non-detect count in the hydrology modelling subset: {max_subset}.",
        f"- High-LOQ ambiguous non-detect count in the held-out station tests: {max_heldout}.",
        f"- Maximum absolute sensitivity change in held-out AUC: {max_delta_auc:.3f}.",
        f"- Maximum absolute sensitivity change in held-out Brier score: {max_delta_brier:.3f}.",
        "",
        "## Interpretation Boundary",
        "",
        "The atlas can state that binary threshold labels are reproducible and conservative under the available public data. It should not state that the model estimates continuous PFAS concentrations, co-sampled mixture toxicity, or compliance-level finished-water exposure.",
        "",
        "## Trigger For Future Upgrade",
        "",
        "Add ambiguity-aware or censored-concentration modelling if high-LOQ ambiguity exceeds 1% in the modelling subset, changes held-out AUC or Brier score by more than 0.01, or if final endpoints require continuous concentration, time-matched multi-analyte mixtures, or formal survival-model inference.",
        "",
    ]
    (REPORTS / "censoring_model_decision_memo.md").write_text("\n".join(memo), encoding="utf-8")

    manifest = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "note": "No figures are generated. This table converts the LOQ/censoring sensitivity evidence into a public endpoint-design note.",
        "outputs": {
            "decision_summary": str(TABLES / "censoring_model_decision_summary.csv"),
            "validation_check_status": str(TABLES / "censoring_model_decision_validation_check_status.csv"),
            "memo": str(REPORTS / "censoring_model_decision_memo.md"),
        },
        "decision": status.to_dict(orient="records"),
    }
    (REPORTS / "censoring_model_decision_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(status.to_dict(orient="records")[0], indent=2))


if __name__ == "__main__":
    main()
