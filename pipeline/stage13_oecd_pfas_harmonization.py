#!/usr/bin/env python3
"""Build a harmonized OECD PFAS universe/crosswalk from manual-inbox files."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path

import pandas as pd


BASE = Path(os.environ.get("BASE", str(Path.home() / "PFAS_Global_Risk_Atlas_data")))
RAW = BASE / "raw"
INBOX = RAW / "manual_inbox" / "oecd_pfas_portal_page"
FEATURES = BASE / "features" / "chemistry"
REPORTS = BASE / "reports"

CSV_PATH = INBOX / "zenodo_oecdpfas_list_22012019.csv"
XLSX_PATH = INBOX / "zenodo_oecdpfas_global_database_of_pfas.xlsx"


CAS_RE = re.compile(r"^\d{2,7}-\d{2}-\d$")


def clean_text(value):
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text in {"-", "nan", "NaN", "None"}:
        return ""
    return re.sub(r"\s+", " ", text)


def clean_cas(value):
    text = clean_text(value)
    return text if CAS_RE.match(text) else ""


def int_like(value):
    try:
        if pd.isna(value):
            return None
        return int(float(value))
    except Exception:
        return None


def read_oecd_csv() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH, encoding="latin1", dtype=str)
    out = pd.DataFrame()
    out["casrn"] = df.get("CASRN", "").map(clean_cas)
    out["dtxsid"] = df.get("DTXSID", "").map(clean_text)
    out["preferred_name"] = df.get("PREFERRED_NAME", "").map(clean_text)
    out["inchikey"] = df.get("INCHIKEY", "").map(clean_text)
    out["iupac_name"] = df.get("IUPAC_NAME", "").map(clean_text)
    out["smiles"] = df.get("SMILES", "").map(clean_text)
    out["inchi_string"] = df.get("INCHI_STRING", "").map(clean_text)
    out["molecular_formula_csv"] = df.get("MOLECULAR_FORMULA", "").map(clean_text)
    out["average_mass"] = df.get("AVERAGE_MASS", "").map(clean_text)
    out["monoisotopic_mass"] = df.get("MONOISOTOPIC_MASS", "").map(clean_text)
    out["data_sources"] = df.get("DATA_SOURCES", "").map(clean_text)
    out["pubmed_articles"] = df.get("NUMBER_OF_PUBMED_ARTICLES", "").map(clean_text)
    out["pubchem_data_sources"] = df.get("PUBCHEM_DATA_SOURCES", "").map(clean_text)
    out["cpdat_count"] = df.get("CPDAT_COUNT", "").map(clean_text)
    out["in_oecdpfas_csv"] = True
    return out


def read_oecd_overview() -> pd.DataFrame:
    df = pd.read_excel(XLSX_PATH, sheet_name="3_overview_with_CAS", dtype=str)
    df = df[df["ID"].map(int_like).notna()].copy()
    out = pd.DataFrame()
    out["oecd_id"] = df.get("ID", "").map(lambda v: str(int_like(v) or ""))
    out["casrn"] = df.get("CAS Number", "").map(clean_cas)
    out["chemical_name"] = df.get("Chemical Name", "").map(clean_text)
    out["synonyms"] = df.get("Synonyms", "").map(clean_text)
    out["molecular_formula_xlsx"] = df.get("Molecular Formula", "").map(clean_text)
    out["smiles_xlsx"] = df.get("SMILES", "").map(clean_text)
    out["previously_used_cas"] = df.get("Previously used CAS Number", "").map(clean_text)
    out["structure_category"] = df.get("Structure Category", "").map(clean_text)
    out["structure_category_name"] = df.get("Structure Category Name", "").map(clean_text)
    out["functional_group_count_flag"] = df.get("Number of Functional Groups", "").map(clean_text)
    out["perfluoroalkyl_chain_length"] = df.get("Perfluoroalkyl Chain Length", "").map(clean_text)
    out["linear_isomer_flag"] = df.get("Linear vs. Branched Isomer", "").map(clean_text)
    out["potential_pfaa_precursor_flag"] = df.get(
        "(Potential) precursor to PFAAs in the environment/biota", ""
    ).map(clean_text)
    out["polymer_flag"] = df.get("Polymer", "").map(clean_text)
    out["mixture_flag"] = df.get("Mixture", "").map(clean_text)
    out["related_chemicals"] = df.get("Related Chemicals", "").map(clean_text)
    out["structure_uncertainty_flag"] = df.get("Uncertainty in Structure Categorisation", "").map(clean_text)
    out["note"] = df.get("Note", "").map(clean_text)
    out["regulatory_status"] = df.get("Regulatory Status", "").map(clean_text)
    out["last_update"] = df.get("Last_Update", "").map(clean_text)
    source_cols = [
        "KEMI",
        "Scifinder",
        "OECD 2007 List",
        "Australian AICS",
        "Australian IMAP Tier 2",
        "Canadian DSL",
        "Canada PCTSR 2012",
        "China IECSC",
        "Japan ENCS",
        "EU REACH Pre-registered",
        "EU REACH Registered",
        "SPIN",
        "US EPA TSCA Inventory",
        "US EPA IUR 1986-2002",
        "US EPA IUR 2006",
        "US EPA CDR 2012",
        "US EPA CDR 2016",
        "US FDA FCS",
        "US EPA TSCA 12b",
    ]
    for col in source_cols:
        if col in df.columns:
            out["src_" + re.sub(r"[^a-z0-9]+", "_", col.lower()).strip("_")] = df[col].map(clean_text)
    out["in_oecd_global_database_xlsx"] = True
    return out


def read_structure_categories() -> pd.DataFrame:
    raw = pd.read_excel(XLSX_PATH, sheet_name="2_structure_categories", header=None, dtype=str)
    header_idx = None
    for idx, row in raw.iterrows():
        if clean_text(row.iloc[0]).lower() == "code":
            header_idx = idx
            break
    if header_idx is None:
        return pd.DataFrame()
    header = [clean_text(v) or f"col_{i}" for i, v in enumerate(raw.iloc[header_idx].tolist())]
    df = raw.iloc[header_idx + 1 :].copy()
    df.columns = header
    code_col = "Code"
    df = df[df[code_col].map(clean_text).ne("")]
    out = pd.DataFrame()
    out["structure_category"] = df[code_col].map(clean_text)
    out["structure_category_name"] = df.get("Structure Category Name", "").map(clean_text)
    out["note"] = df.get("Note [A better layout may be designed for the final version.]", "").map(clean_text)
    return out


def main() -> int:
    FEATURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    missing = [str(p) for p in [CSV_PATH, XLSX_PATH] if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing OECD manual-inbox files: " + ", ".join(missing))

    csv_df = read_oecd_csv()
    xlsx_df = read_oecd_overview()
    cat_df = read_structure_categories()

    # Merge primarily by CASRN. Rows without CASRN are retained from both sources with synthetic keys.
    csv_keyed = csv_df.copy()
    csv_keyed["_merge_key"] = csv_keyed["casrn"].where(csv_keyed["casrn"].ne(""), "csv:" + csv_keyed.index.astype(str))
    xlsx_keyed = xlsx_df.copy()
    xlsx_keyed["_merge_key"] = xlsx_keyed["casrn"].where(xlsx_keyed["casrn"].ne(""), "xlsx:" + xlsx_keyed.index.astype(str))
    merged = csv_keyed.merge(
        xlsx_keyed,
        on="_merge_key",
        how="outer",
        suffixes=("_csvsrc", "_xlsxsrc"),
    )
    merged["casrn"] = merged.get("casrn_csvsrc", "").fillna("").where(
        merged.get("casrn_csvsrc", "").fillna("").ne(""), merged.get("casrn_xlsxsrc", "").fillna("")
    )
    merged["name_primary"] = merged.get("preferred_name", "").fillna("").where(
        merged.get("preferred_name", "").fillna("").ne(""), merged.get("chemical_name", "").fillna("")
    )
    merged["smiles"] = merged.get("smiles", "").fillna("").where(
        merged.get("smiles", "").fillna("").ne(""), merged.get("smiles_xlsx", "").fillna("")
    )
    merged["molecular_formula"] = merged.get("molecular_formula_csv", "").fillna("").where(
        merged.get("molecular_formula_csv", "").fillna("").ne(""), merged.get("molecular_formula_xlsx", "").fillna("")
    )

    keep_front = [
        "casrn",
        "dtxsid",
        "name_primary",
        "preferred_name",
        "chemical_name",
        "synonyms",
        "inchikey",
        "iupac_name",
        "smiles",
        "inchi_string",
        "molecular_formula",
        "average_mass",
        "monoisotopic_mass",
        "structure_category",
        "structure_category_name",
        "perfluoroalkyl_chain_length",
        "potential_pfaa_precursor_flag",
        "polymer_flag",
        "mixture_flag",
        "regulatory_status",
        "data_sources",
        "in_oecdpfas_csv",
        "in_oecd_global_database_xlsx",
    ]
    rest = [c for c in merged.columns if c not in keep_front and not c.startswith("casrn_") and c != "_merge_key"]
    out = merged[[c for c in keep_front if c in merged.columns] + rest].copy()
    out["in_oecdpfas_csv"] = out["in_oecdpfas_csv"].fillna(False).astype(bool)
    out["in_oecd_global_database_xlsx"] = out["in_oecd_global_database_xlsx"].fillna(False).astype(bool)
    out = out.sort_values(["casrn", "name_primary"], na_position="last")

    crosswalk_cols = [
        "casrn",
        "dtxsid",
        "name_primary",
        "preferred_name",
        "chemical_name",
        "inchikey",
        "smiles",
        "molecular_formula",
        "structure_category",
        "structure_category_name",
        "potential_pfaa_precursor_flag",
        "polymer_flag",
        "mixture_flag",
    ]
    crosswalk = out[[c for c in crosswalk_cols if c in out.columns]].drop_duplicates()

    universe_path = FEATURES / "oecd_pfas_universe.csv.gz"
    crosswalk_path = FEATURES / "oecd_pfas_cas_dtxsid_crosswalk.csv.gz"
    categories_path = FEATURES / "oecd_pfas_structure_categories.csv"
    out.to_csv(universe_path, index=False, compression="gzip")
    crosswalk.to_csv(crosswalk_path, index=False, compression="gzip")
    cat_df.to_csv(categories_path, index=False)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "inputs": {
            "oecdpfas_csv": str(CSV_PATH),
            "global_database_xlsx": str(XLSX_PATH),
        },
        "rows": {
            "oecdpfas_csv": int(len(csv_df)),
            "global_database_overview": int(len(xlsx_df)),
            "harmonized_universe": int(len(out)),
            "crosswalk": int(len(crosswalk)),
            "structure_categories": int(len(cat_df)),
        },
        "coverage": {
            "with_casrn": int(out["casrn"].fillna("").ne("").sum()),
            "with_dtxsid": int(out.get("dtxsid", pd.Series(dtype=str)).fillna("").ne("").sum()),
            "in_both_sources_by_cas": int(
                (out["in_oecdpfas_csv"] & out["in_oecd_global_database_xlsx"] & out["casrn"].fillna("").ne("")).sum()
            ),
            "csv_only_rows": int((out["in_oecdpfas_csv"] & ~out["in_oecd_global_database_xlsx"]).sum()),
            "xlsx_only_rows": int((~out["in_oecdpfas_csv"] & out["in_oecd_global_database_xlsx"]).sum()),
        },
        "top_structure_categories": out["structure_category_name"].fillna("").replace("", pd.NA).dropna().value_counts().head(20).to_dict(),
        "outputs": {
            "oecd_pfas_universe": str(universe_path),
            "oecd_pfas_cas_dtxsid_crosswalk": str(crosswalk_path),
            "oecd_pfas_structure_categories": str(categories_path),
        },
    }
    (REPORTS / "oecd_pfas_harmonization_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (REPORTS / "stage13_oecd_pfas_harmonization.done").write_text(
        datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
