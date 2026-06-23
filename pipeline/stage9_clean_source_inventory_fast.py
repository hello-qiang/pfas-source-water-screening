#!/usr/bin/env python3
import gzip
import hashlib
import json
import math
import os
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd


BASE = Path(os.environ.get("BASE", str(Path.home() / "PFAS_Global_Risk_Atlas_data")))
RAW = BASE / "raw"
OUT = BASE / "processed" / "source_inventory"
FEATURES = BASE / "features" / "source_inventory"
REPORTS = BASE / "reports"

CHUNKSIZE = int(os.environ.get("PFAS_SOURCE_CHUNKSIZE", "500000"))
MAX_CHUNKS_PER_SOURCE = int(os.environ.get("PFAS_STAGE9_MAX_CHUNKS_PER_SOURCE", "0"))
SUFFIX = os.environ.get("PFAS_STAGE9_SUFFIX", "")

FIELDNAMES = [
    "source_uid",
    "source_dataset",
    "source_type",
    "facility_id",
    "source_name",
    "country",
    "state_region",
    "city",
    "lat",
    "lon",
    "year",
    "sector",
    "chemical",
    "amount",
    "unit",
    "raw_path",
    "notes",
]


def safe(value):
    if value is None:
        return ""
    try:
        if isinstance(value, float) and math.isnan(value):
            return ""
    except Exception:
        pass
    return str(value).replace("\r", " ").replace("\n", " ").strip()


def norm_col(name):
    return "".join(ch.lower() for ch in safe(name) if ch.isalnum())


def colmap(df):
    return {norm_col(c): c for c in df.columns}


def first_col(df, candidates):
    mp = colmap(df)
    for cand in candidates:
        key = norm_col(cand)
        if key in mp:
            return mp[key]
    return None


def clean_series(df, candidates):
    col = first_col(df, candidates)
    if col is None:
        return pd.Series([""] * len(df), index=df.index, dtype="object")
    return (
        df[col]
        .fillna("")
        .astype(str)
        .str.replace("\r", " ", regex=False)
        .str.replace("\n", " ", regex=False)
        .str.strip()
    )


def numeric_coord(series):
    return pd.to_numeric(
        series.fillna("").astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )


def uid_series(out):
    parts = (
        out["source_dataset"].astype(str)
        + "|"
        + out["source_type"].astype(str)
        + "|"
        + out["facility_id"].astype(str)
        + "|"
        + out["source_name"].astype(str)
        + "|"
        + out["lat"].astype(str)
        + "|"
        + out["lon"].astype(str)
        + "|"
        + out["chemical"].astype(str)
    )
    return [hashlib.sha1(x.encode("utf-8", "replace")).hexdigest() for x in parts]


def process_df(df, handle, spec, stats, raw_path):
    if df is None or df.empty:
        return 0
    stats["processed_rows"][spec["dataset"]] += len(df)
    lat_col = first_col(df, spec["lat"])
    lon_col = first_col(df, spec["lon"])
    if lat_col is None or lon_col is None:
        stats["missing_coordinate_columns"][spec["dataset"]] += len(df)
        return 0

    keep = pd.Series(True, index=df.index)
    filter_col = first_col(df, spec.get("filter_col", []))
    if filter_col is not None and spec.get("filter_positive"):
        vals = df[filter_col].fillna("").astype(str).str.strip().str.lower()
        keep &= ~vals.isin(["", "0", "n", "no", "false", "none", "nan"])

    lat = numeric_coord(df[lat_col])
    lon = numeric_coord(df[lon_col])
    valid = (
        keep
        & lat.between(-90, 90)
        & lon.between(-180, 180)
        & ~(lat.eq(0) & lon.eq(0))
    )
    stats["invalid_coordinates"][spec["dataset"]] += int((keep & ~valid).sum())
    if not valid.any():
        return 0

    idx = df.index[valid]
    out = pd.DataFrame(index=idx)
    out["source_dataset"] = spec["dataset"]
    out["source_type"] = spec["source_type"]
    out["facility_id"] = clean_series(df, spec.get("facility_id", [])).loc[idx].to_numpy()
    out["source_name"] = clean_series(df, spec.get("source_name", [])).loc[idx].to_numpy()
    out["country"] = clean_series(df, spec.get("country", [])).loc[idx].to_numpy()
    out["state_region"] = clean_series(df, spec.get("state_region", [])).loc[idx].to_numpy()
    out["city"] = clean_series(df, spec.get("city", [])).loc[idx].to_numpy()
    out["lat"] = ["%.8f" % x for x in lat.loc[idx].to_numpy(dtype=float)]
    out["lon"] = ["%.8f" % x for x in lon.loc[idx].to_numpy(dtype=float)]
    out["year"] = clean_series(df, spec.get("year", [])).loc[idx].to_numpy()
    out["sector"] = clean_series(df, spec.get("sector", [])).loc[idx].to_numpy()
    out["chemical"] = clean_series(df, spec.get("chemical", [])).loc[idx].to_numpy()
    out["amount"] = clean_series(df, spec.get("amount", [])).loc[idx].to_numpy()
    out["unit"] = clean_series(df, spec.get("unit", [])).loc[idx].to_numpy()
    out["raw_path"] = raw_path
    out["notes"] = spec.get("notes", "")
    out["source_uid"] = uid_series(out)
    out = out[FIELDNAMES]
    out.to_csv(handle, index=False, header=False)
    emitted = int(len(out))
    stats["emitted"][spec["dataset"]] += emitted
    return emitted


def read_csv_chunks(path, spec, handle, stats, raw_path=None):
    raw_path = raw_path or str(path.relative_to(BASE))
    for attempt, kwargs in enumerate(({}, {"encoding": "latin1"})):
        try:
            for i, chunk in enumerate(pd.read_csv(path, dtype=str, chunksize=CHUNKSIZE, low_memory=False, **kwargs), start=1):
                emitted = process_df(chunk, handle, spec, stats, raw_path)
                print("stage9fast", spec["dataset"], "chunk", i, "rows", len(chunk), "emitted", emitted, datetime.now().isoformat(timespec="seconds"), flush=True)
                if MAX_CHUNKS_PER_SOURCE and i >= MAX_CHUNKS_PER_SOURCE:
                    break
            return
        except UnicodeDecodeError:
            if attempt == 0:
                continue
            raise


def read_zip_member_chunks(zip_path, member, spec, handle, stats):
    raw_path = str(zip_path.relative_to(BASE)) + "::" + member
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member) as f:
            for attempt, kwargs in enumerate(({}, {"encoding": "latin1"})):
                try:
                    if attempt:
                        f.close()
                        f = zf.open(member)
                    for i, chunk in enumerate(pd.read_csv(f, dtype=str, chunksize=CHUNKSIZE, low_memory=False, **kwargs), start=1):
                        emitted = process_df(chunk, handle, spec, stats, raw_path)
                        print("stage9fast", spec["dataset"], "chunk", i, "rows", len(chunk), "emitted", emitted, datetime.now().isoformat(timespec="seconds"), flush=True)
                        if MAX_CHUNKS_PER_SOURCE and i >= MAX_CHUNKS_PER_SOURCE:
                            return
                    return
                except UnicodeDecodeError:
                    if attempt == 0:
                        continue
                    raise


def read_excel(path, spec, handle, stats):
    raw_path = str(path.relative_to(BASE))
    df = pd.read_excel(path, sheet_name=spec.get("sheet", 0), dtype=str)
    emitted = process_df(df, handle, spec, stats, raw_path)
    print("stage9fast", spec["dataset"], "excel_rows", len(df), "emitted", emitted, datetime.now().isoformat(timespec="seconds"), flush=True)


COMMON = {
    "facility_id": ["FRS ID", "REGISTRY_ID", "Registry ID", "TRIFID", "2. TRIFD", "Identifier", "ID_NUMBER", "NPDES_ID", "EXTERNAL_PERMIT_NMBR", "PWS ID", "PWSID", "WASTE_ID", "id", "ident"],
    "source_name": ["Facility", "Facility Name", "FAC_NAME", "FACILITY_NAME", "Site Name", "WWTP_NAME", "uwwName", "dcpName", "name", "Offsite Facility Name", "GENERATOR_NAME", "DES_FACILITY_NAME", "4. FACILITY NAME"],
    "country": ["Country", "COUNTRY", "CNTRY_ISO", "CountryCode", "iso_country"],
    "state_region": ["State", "State Territory or Tribe", "State Code", "STATE_CODE", "FAC_STATE", "8. ST", "GENERATOR_LOCATION_STATE", "DES_FAC_LOCATION_STATE", "iso_region"],
    "city": ["City", "FAC_CITY", "CITY", "6. CITY", "GENERATOR_LOCATION_CITY", "DES_FAC_LOCATION_CITY", "municipality"],
    "year": ["Year", "Reporting Year", "1. YEAR", "REPORTING_YEAR"],
    "sector": ["Industry", "TRI Industry Sector", "23. INDUSTRY SECTOR", "Primary NAICS Code", "30. PRIMARY NAICS", "SIC", "Facility Type", "type"],
    "chemical": ["Chemical Name", "CHEMICAL", "37. CHEMICAL", "PFAS Chemical Name", "Contaminant", "POLLUTANT_NAME", "CAS Number", "40. CAS#"],
    "amount": ["Releases (lb)", "Waste Managed (lb)", "Reported (lb)", "Amount (metric tons)", "Pollutant Load (kg/yr)", "ANNUAL_EMISSION", "65. ON-SITE RELEASE TOTAL", "POP_SERVED", "DESIGN_CAP"],
    "unit": ["Unit", "UNIT_OF_MEASURE", "50. UNIT OF MEASURE"],
}


def spec(dataset, source_type, lat, lon, **kwargs):
    out = {"dataset": dataset, "source_type": source_type, "lat": lat, "lon": lon}
    for k, v in COMMON.items():
        out[k] = list(kwargs.pop(k, v))
    out.update(kwargs)
    return out


def out_name(base_name):
    if not SUFFIX:
        return base_name
    if base_name.endswith(".csv.gz"):
        return base_name[:-7] + SUFFIX + ".csv.gz"
    if base_name.endswith(".json"):
        return base_name[:-5] + SUFFIX + ".json"
    if base_name.endswith(".done"):
        return base_name[:-5] + SUFFIX + ".done"
    return base_name + SUFFIX


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FEATURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    stats = {
        "processed_rows": Counter(),
        "emitted": Counter(),
        "invalid_coordinates": Counter(),
        "missing_coordinate_columns": Counter(),
        "errors": {},
    }
    out_path = OUT / out_name("standardized_source_points.csv.gz")
    tmp_path = OUT / out_path.name.replace(".csv.gz", ".tmp.csv.gz")
    if tmp_path.exists():
        tmp_path.unlink()
    with gzip.open(tmp_path, "wt", newline="", encoding="utf-8") as f:
        f.write(",".join(FIELDNAMES) + "\n")
        csv_specs = [
            (RAW / "source_inventory/ourairports/airports.csv", spec("ourairports", "airport", ["latitude_deg"], ["longitude_deg"])),
            (RAW / "source_inventory/eu_uwwtd/wise_uwwtd_t_uwwtps.csv", spec("eu_uwwtd_uwwtp", "wastewater_treatment_plant", ["uwwLatitude"], ["uwwLongitude"])),
            (RAW / "source_inventory/eu_uwwtd/wise_uwwtd_discharge_points.csv", spec("eu_uwwtd_discharge", "wastewater_discharge_point", ["dcpLatitude"], ["dcpLongitude"])),
        ]
        for path, sp in csv_specs:
            if path.exists():
                try:
                    read_csv_chunks(path, sp, f, stats)
                except Exception as exc:
                    stats["errors"][sp["dataset"]] = str(exc)

        zip_specs = [
            (RAW / "source_inventory/hydrowaste/HydroWASTE_v10.zip", "HydroWASTE_v10.csv", spec("hydrowaste_wwtp", "wastewater_treatment_plant", ["LAT_WWTP"], ["LON_WWTP"])),
            (RAW / "source_inventory/hydrowaste/HydroWASTE_v10.zip", "HydroWASTE_v10.csv", spec("hydrowaste_outfall", "wastewater_discharge_point", ["LAT_OUT"], ["LON_OUT"])),
            (RAW / "source_inventory/echo/echo_exporter.zip", "ECHO_EXPORTER.csv", spec("echo_exporter", "regulated_facility", ["FAC_LAT"], ["FAC_LONG"])),
            (RAW / "source_inventory/echo/frs_downloads.zip", "FRS_FACILITIES.csv", spec("frs_facilities", "regulated_facility", ["LATITUDE_MEASURE"], ["LONGITUDE_MEASURE"])),
            (RAW / "source_inventory/echo/npdes_downloads.zip", "ICIS_FACILITIES.csv", spec("npdes_facilities", "npdes_facility", ["GEOCODE_LATITUDE"], ["GEOCODE_LONGITUDE"])),
            (RAW / "source_inventory/echo/npdes_outfalls_layer.zip", "npdes_outfalls_layer.csv", spec("npdes_outfalls", "npdes_outfall", ["LATITUDE83"], ["LONGITUDE83"])),
            (RAW / "source_inventory/echo/ALL_CSO_downloads.zip", "ALL_CSO_DOWNLOADS.csv", spec("cso_facilities", "combined_sewer_overflow_facility", ["FACILITY_LAT"], ["FACILITY_LON"])),
            (RAW / "source_inventory/echo/ALL_CSO_downloads.zip", "ALL_CSO_DOWNLOADS.csv", spec("cso_outfalls", "combined_sewer_overflow_outfall", ["PF_LAT"], ["PF_LON"])),
            (RAW / "source_inventory/echo/npdes_attains_downloads.zip", "NPDES_CATCHMENTS.csv", spec("npdes_catchments", "npdes_catchment", ["LATITUDE83"], ["LONGITUDE83"])),
        ]
        for path, member, sp in zip_specs:
            if path.exists():
                try:
                    read_zip_member_chunks(path, member, sp, f, stats)
                except Exception as exc:
                    stats["errors"][sp["dataset"]] = str(exc)

        for path in sorted((RAW / "source_inventory/tri").glob("tri_basic_*_US.csv")):
            sp = spec(
                "tri_basic_" + path.stem.split("_")[2],
                "tri_pfas_facility",
                ["12. LATITUDE"],
                ["13. LONGITUDE"],
                filter_col=["48. PFAS"],
                filter_positive=True,
            )
            try:
                read_csv_chunks(path, sp, f, stats)
            except Exception as exc:
                stats["errors"][sp["dataset"]] = str(exc)

        xlsx_specs = [
            ("echo_industry_sector_facilities.xlsx", spec("epa_pfas_echo_industry_facilities", "pfas_industry_facility", ["Latitude"], ["Longitude"])),
            ("federal_sites_known_or_suspected.xlsx", spec("epa_pfas_federal_sites", "federal_pfas_site", ["Latitude"], ["Longitude"])),
            ("ghgrp_fluorinated_ghg.xlsx", spec("epa_pfas_ghgrp_fluorinated_ghg", "fluorinated_ghg_facility", ["Latitude"], ["Longitude"])),
            ("national_response_center_spills.xlsx", spec("epa_pfas_nrc_spills", "pfas_spill_incident", ["Latitude"], ["Longitude"])),
            ("npdes_discharge_monitoring.xlsx", spec("epa_pfas_npdes_discharge_monitoring", "npdes_pfas_discharge", ["Latitude"], ["Longitude"])),
            ("superfund_pfas_detections.xlsx", spec("epa_pfas_superfund_sites", "superfund_pfas_site", ["Latitude"], ["Longitude"])),
            ("tri_facility_details.xlsx", spec("epa_pfas_tri_facility_details", "tri_pfas_facility", ["Latitude"], ["Longitude"])),
            ("tri_release_quantities.xlsx", spec("epa_pfas_tri_release_quantities", "tri_pfas_release", ["Latitude"], ["Longitude"])),
            ("tsca_cdr_manufacture_import.xlsx", spec("epa_pfas_tsca_cdr", "tsca_pfas_manufacturing", ["Latitude"], ["Longitude"])),
            ("ucmr_public_water_system_monitoring.xlsx", spec("epa_pfas_ucmr_pws_monitoring", "pws_pfas_monitoring", ["Latitude"], ["Longitude"])),
            ("water_quality_portal_environmental_sampling.xlsx", spec("epa_pfas_wqp_sampling", "pfas_monitoring_location", ["Latitude"], ["Longitude"])),
            ("rcra_emanifest_transfers.xlsx", spec("epa_pfas_rcra_emanifest_generators", "pfas_waste_generator", ["GEN_LATITUDE"], ["GEN_LONGITUDE"], source_name=["GENERATOR_NAME"], facility_id=["GENERATOR_ID"], state_region=["GENERATOR_LOCATION_STATE"], city=["GENERATOR_LOCATION_CITY"], amount=["QUANTITY_KG"], unit=[])),
            ("rcra_emanifest_transfers.xlsx", spec("epa_pfas_rcra_emanifest_destinations", "pfas_waste_destination", ["DES_LATITUDE"], ["DES_LONGITUDE"], source_name=["DES_FACILITY_NAME"], facility_id=["DES_FACILITY_ID"], state_region=["DES_FAC_LOCATION_STATE"], city=["DES_FAC_LOCATION_CITY"], amount=["QUANTITY_KG"], unit=[])),
            ("tri_waste_management.xlsx", spec("epa_pfas_tri_waste_source", "tri_pfas_waste_source", ["Latitude"], ["Longitude"], amount=["Reported (lb)", "Releases (lb)"])),
            ("tri_waste_management.xlsx", spec("epa_pfas_tri_waste_offsite", "tri_pfas_waste_destination", ["OffsiteFRSLatitude"], ["OffsiteFRSLongitude"], source_name=["Offsite Facility Name"], facility_id=["OffsiteFRSID"], state_region=["Offsite State or Country"], city=["OffsiteFRSCity"], amount=["Reported (lb)", "Releases (lb)"])),
        ]
        base_xlsx = RAW / "pfas_occurrence/epa_pfas_analytic_tools"
        for fname, sp in xlsx_specs:
            path = base_xlsx / fname
            if path.exists():
                try:
                    read_excel(path, sp, f, stats)
                except Exception as exc:
                    stats["errors"][sp["dataset"]] = str(exc)

    tmp_path.replace(out_path)
    df = pd.read_csv(out_path, compression="gzip", dtype=str)
    df["lat_round"] = pd.to_numeric(df["lat"], errors="coerce").round(5)
    df["lon_round"] = pd.to_numeric(df["lon"], errors="coerce").round(5)
    unique = df.drop_duplicates(
        subset=["source_type", "facility_id", "source_name", "lat_round", "lon_round", "chemical"]
    ).drop(columns=["lat_round", "lon_round"])
    unique_path = FEATURES / out_name("unique_source_points.csv.gz")
    unique.to_csv(unique_path, index=False, compression="gzip")
    sample_path = FEATURES / out_name("source_points_sample.csv")
    unique.head(20000).to_csv(sample_path, index=False)

    summary_rows = []
    for (dataset, source_type), g in unique.groupby(["source_dataset", "source_type"], dropna=False):
        summary_rows.append(
            {
                "source_dataset": dataset,
                "source_type": source_type,
                "raw_points": int((df["source_dataset"] == dataset).sum()),
                "unique_points": int(len(g)),
                "unique_facility_ids": int(g["facility_id"].nunique(dropna=True)),
                "unique_chemicals": int(g["chemical"].replace("", pd.NA).nunique(dropna=True)),
            }
        )
    summary_table = FEATURES / out_name("source_point_summary_by_dataset.csv")
    pd.DataFrame(summary_rows).sort_values(["source_dataset", "source_type"]).to_csv(summary_table, index=False)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "mode": "fast_vectorized",
        "suffix": SUFFIX,
        "chunksize": CHUNKSIZE,
        "max_chunks_per_source": MAX_CHUNKS_PER_SOURCE,
        "standardized_source_points": str(out_path),
        "unique_source_points": str(unique_path),
        "source_points_sample": str(sample_path),
        "source_point_summary_by_dataset": str(summary_table),
        "raw_emitted_rows": int(len(df)),
        "unique_source_points_count": int(len(unique)),
        "source_type_counts": {k: int(v) for k, v in unique["source_type"].value_counts().sort_index().items()},
        "dataset_counts": {k: int(v) for k, v in unique["source_dataset"].value_counts().sort_index().items()},
        "processed_rows": {k: int(v) for k, v in sorted(stats["processed_rows"].items())},
        "emitted": {k: int(v) for k, v in sorted(stats["emitted"].items())},
        "invalid_coordinates": {k: int(v) for k, v in sorted(stats["invalid_coordinates"].items())},
        "missing_coordinate_columns": {k: int(v) for k, v in sorted(stats["missing_coordinate_columns"].items())},
        "errors": stats["errors"],
        "not_parsed_note": "OSM PBF source inventory is handled by stage9b_parse_osm_pbf_nodes.py.",
    }
    report_path = REPORTS / out_name("source_inventory_cleaning_summary.json")
    report_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    done_path = REPORTS / out_name("stage9_source_inventory.done")
    done_path.write_text(datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
