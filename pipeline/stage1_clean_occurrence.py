#!/usr/bin/env python3
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


BASE = Path(os.environ.get("BASE", str(Path.home() / "PFAS_Global_Risk_Atlas_data")))
RAW = BASE / "raw"
OUT = BASE / "processed" / "occurrence"
REPORTS = BASE / "reports"

FIELDNAMES = [
    "record_uid",
    "source",
    "source_record_id",
    "sample_id",
    "station_id",
    "station_name",
    "country",
    "state_region",
    "lat",
    "lon",
    "sample_date",
    "sample_year",
    "matrix",
    "analyte_name",
    "casrn",
    "value_original",
    "value_num",
    "unit_original",
    "value_ng_l",
    "censoring_flag",
    "loq_value",
    "loq_unit",
    "loq_ng_l",
    "detection_condition",
    "method",
    "organization",
    "quality_flag",
    "notes",
]

PFAS_CAS = {
    "335-67-1", "1763-23-1", "355-46-4", "375-73-5", "307-24-4", "375-85-9",
    "375-95-1", "335-76-2", "2058-94-8", "307-55-1", "72629-94-8", "376-06-7",
    "2706-90-3", "375-22-4", "754-91-6", "13252-13-6", "27619-97-2", "39108-34-4",
}
PFAS_KEYWORDS = [
    "pfas", "perfluoro", "polyfluoro", "fluorotelomer", "fluorinated alkyl",
    "pfoa", "pfos", "pfhxs", "pfna", "pfda", "pfbs", "pfba", "pfhpa", "pfhxa",
    "pfunda", "pfdoda", "pftrda", "pfteda", "pfpea", "pfosa", "hfpo", "genx",
    "fts", "ftsa", "adonna", "pfmpa", "pfmba", "n-etfosaa", "n-mefosaa",
]
PFAS_EXCLUDE_KEYWORDS = [
    "fosamine ammonium",
    "benzoic acid, 4-fluoro",
]


def safe_text(value):
    if value is None:
        return ""
    return str(value).replace("\r", " ").replace("\n", " ").strip()


def parse_float(value):
    text = safe_text(value)
    if not text:
        return None
    text = text.replace(",", "")
    m = re.search(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", text)
    if not m:
        return None
    try:
        x = float(m.group(0))
        if math.isfinite(x):
            return x
    except Exception:
        return None
    return None


def unit_to_ng_l(value, unit):
    x = parse_float(value)
    if x is None:
        return None
    u = safe_text(unit).lower()
    u = u.replace("µ", "u").replace("μ", "u").replace("�", "u").replace("?", "u")
    u = u.replace(" ", "")
    if u in ("ng/l", "ngl-1", "ng/litre", "ng/liter"):
        return x
    if u in ("ug/l", "ug/litre", "ug/liter", "µg/l", "μg/l") or "ug/l" in u:
        return x * 1000.0
    if u in ("mg/l",) or "mg/l" in u:
        return x * 1000000.0
    return None


def parse_year(date_text):
    text = safe_text(date_text)
    m = re.match(r"(\d{4})[-/]", text)
    if m:
        year = int(m.group(1))
        if 1900 <= year <= 2100:
            return str(year)
    m = re.search(r"(19|20)\d{2}", text)
    if m:
        return m.group(0)
    return ""


def is_censored(*values):
    text = " ".join(safe_text(v).lower() for v in values)
    return any(s in text for s in ["less than", "below", "not detected", "non-detect", "<", "loq", "lod"])


def is_pfas(name="", casrn="", code=""):
    cas = safe_text(casrn)
    if cas in PFAS_CAS:
        return True
    text = (safe_text(name) + " " + safe_text(code)).lower()
    if any(k in text for k in PFAS_EXCLUDE_KEYWORDS):
        return False
    return any(k in text for k in PFAS_KEYWORDS)


def make_uid(source, source_record_id, analyte, date, value):
    text = "|".join([safe_text(source), safe_text(source_record_id), safe_text(analyte), safe_text(date), safe_text(value)])
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()


def blank_row(source):
    row = {k: "" for k in FIELDNAMES}
    row["source"] = source
    return row


class Writer:
    def __init__(self, path):
        self.path = path
        self.counts = Counter()
        self.missing_coords = Counter()
        self.missing_ngl = Counter()
        self.out = gzip.open(str(path), "wt", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.out, fieldnames=FIELDNAMES)
        self.writer.writeheader()

    def write(self, row):
        for key in FIELDNAMES:
            row.setdefault(key, "")
        self.writer.writerow({k: safe_text(row.get(k, "")) for k in FIELDNAMES})
        source = row.get("source", "")
        self.counts[source] += 1
        if not row.get("lat") or not row.get("lon"):
            self.missing_coords[source] += 1
        if not row.get("value_ng_l"):
            self.missing_ngl[source] += 1

    def close(self):
        self.out.close()


def text_reader_from_zip(zip_path, member):
    zf = zipfile.ZipFile(str(zip_path))
    raw = zf.open(member)
    return zf, io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline="")


def clean_wqp(writer):
    for zip_path in sorted((RAW / "pfas_occurrence" / "wqp").glob("*.zip")):
        zf = zipfile.ZipFile(str(zip_path))
        members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if not members:
            continue
        with zf.open(members[0]) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline=""))
            for i, r in enumerate(reader, 1):
                analyte = r.get("CharacteristicName", "")
                value = r.get("ResultMeasureValue", "")
                unit = r.get("ResultMeasure/MeasureUnitCode", "")
                loq = r.get("DetectionQuantitationLimitMeasure/MeasureValue", "")
                loq_unit = r.get("DetectionQuantitationLimitMeasure/MeasureUnitCode", "")
                sid = r.get("ActivityIdentifier", "") or ("%s:%d" % (zip_path.name, i))
                row = blank_row("wqp")
                row.update(
                    {
                        "source_record_id": sid,
                        "sample_id": r.get("ActivityIdentifier", ""),
                        "station_id": r.get("MonitoringLocationIdentifier", ""),
                        "sample_date": r.get("ActivityStartDate", ""),
                        "sample_year": parse_year(r.get("ActivityStartDate", "")),
                        "matrix": " / ".join(x for x in [r.get("ActivityMediaName", ""), r.get("ActivityMediaSubdivisionName", "")] if x),
                        "analyte_name": analyte,
                        "value_original": value,
                        "value_num": parse_float(value),
                        "unit_original": unit,
                        "value_ng_l": unit_to_ng_l(value, unit),
                        "censoring_flag": "1" if is_censored(r.get("ResultDetectionConditionText", ""), value) else "0",
                        "loq_value": parse_float(loq),
                        "loq_unit": loq_unit,
                        "loq_ng_l": unit_to_ng_l(loq, loq_unit),
                        "detection_condition": r.get("ResultDetectionConditionText", ""),
                        "method": r.get("ResultAnalyticalMethod/MethodName", "") or r.get("ResultAnalyticalMethod/MethodIdentifier", ""),
                        "organization": r.get("OrganizationFormalName", ""),
                        "quality_flag": r.get("MeasureQualifierCode", "") or r.get("ResultStatusIdentifier", ""),
                        "notes": zip_path.name,
                    }
                )
                row["record_uid"] = make_uid("wqp", sid, analyte, row["sample_date"], value)
                writer.write(row)


def clean_ucmr(writer):
    specs = [
        (RAW / "pfas_occurrence" / "ucmr" / "ucmr3_occurrence_data.zip", "UCMR3_All.txt", "ucmr3"),
        (RAW / "pfas_occurrence" / "ucmr" / "ucmr5_occurrence_data.zip", "UCMR5_All.txt", "ucmr5"),
    ]
    for zip_path, member, source in specs:
        if not zip_path.exists():
            continue
        zf, fh = text_reader_from_zip(zip_path, member)
        with zf, fh:
            reader = csv.DictReader(fh, delimiter="\t")
            for i, r in enumerate(reader, 1):
                analyte = r.get("Contaminant", "")
                if not is_pfas(analyte):
                    continue
                value = r.get("AnalyticalResultValue", "")
                unit = r.get("Units", "")
                loq = r.get("MRL", "")
                sid = r.get("SampleID", "") or ("%s:%d" % (source, i))
                row = blank_row(source)
                row.update(
                    {
                        "source_record_id": sid,
                        "sample_id": r.get("SampleID", ""),
                        "station_id": "|".join([r.get("PWSID", ""), r.get("FacilityID", ""), r.get("SamplePointID", "")]),
                        "station_name": r.get("SamplePointName", "") or r.get("FacilityName", ""),
                        "country": "United States",
                        "state_region": r.get("State", ""),
                        "sample_date": r.get("CollectionDate", ""),
                        "sample_year": parse_year(r.get("CollectionDate", "")),
                        "matrix": "drinking water / " + safe_text(r.get("FacilityWaterType", "")),
                        "analyte_name": analyte,
                        "value_original": value,
                        "value_num": parse_float(value),
                        "unit_original": unit,
                        "value_ng_l": unit_to_ng_l(value, unit),
                        "censoring_flag": "1" if safe_text(r.get("AnalyticalResultsSign", "")) == "<" else "0",
                        "loq_value": parse_float(loq),
                        "loq_unit": unit,
                        "loq_ng_l": unit_to_ng_l(loq, unit),
                        "detection_condition": r.get("AnalyticalResultsSign", ""),
                        "method": r.get("MethodID", ""),
                        "organization": r.get("PWSName", ""),
                        "quality_flag": r.get("SampleEventCode", ""),
                    }
                )
                row["record_uid"] = make_uid(source, sid, analyte, row["sample_date"], value)
                writer.write(row)


def clean_eea(writer):
    base = RAW / "pfas_occurrence" / "eea_waterbase"
    spatial = {}
    spatial_path = base / "waterbase_pfas_spatial_reference.jsonl"
    if spatial_path.exists():
        with spatial_path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                spatial[r.get("monitoringSiteIdentifier", "")] = r
    agg_path = base / "waterbase_pfas_aggregated.jsonl"
    if not agg_path.exists():
        return
    with agg_path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            site = r.get("monitoringSiteIdentifier", "")
            s = spatial.get(site, {})
            value = r.get("resultMeanValue", "")
            unit = r.get("resultUom", "")
            loq = r.get("procedureLOQValue", "")
            sid = str(r.get("UID", "")) or (site + ":" + str(r.get("phenomenonTimeReferenceYear", "")))
            row = blank_row("eea_waterbase")
            row.update(
                {
                    "source_record_id": sid,
                    "sample_id": sid,
                    "station_id": site,
                    "station_name": s.get("monitoringSiteName", ""),
                    "country": r.get("countryCode", ""),
                    "lat": s.get("lat", ""),
                    "lon": s.get("lon", ""),
                    "sample_date": str(r.get("parameterSamplingPeriod", "")),
                    "sample_year": str(r.get("phenomenonTimeReferenceYear", "")),
                    "matrix": r.get("procedureAnalysedMatrix", "") or r.get("parameterWaterBodyCategory", ""),
                    "analyte_name": r.get("observedPropertyDeterminandLabel", ""),
                    "casrn": safe_text(r.get("observedPropertyDeterminandCode", "")).replace("CAS_", ""),
                    "value_original": value,
                    "value_num": parse_float(value),
                    "unit_original": unit,
                    "value_ng_l": unit_to_ng_l(value, unit),
                    "censoring_flag": "1" if r.get("resultQualityMeanBelowLOQ") else "0",
                    "loq_value": parse_float(loq),
                    "loq_unit": unit,
                    "loq_ng_l": unit_to_ng_l(loq, unit),
                    "method": r.get("procedureAnalyticalMethod", ""),
                    "quality_flag": r.get("metadata_observationStatus", ""),
                    "notes": r.get("metadata_statements", ""),
                }
            )
            row["record_uid"] = make_uid("eea_waterbase", sid, row["analyte_name"], row["sample_date"], value)
            writer.write(row)


def load_gemstat_station_metadata(zip_path):
    stations = {}
    with zipfile.ZipFile(str(zip_path)) as zf:
        with zf.open("GEMStat_station_metadata.csv") as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline=""))
            for r in reader:
                stations[r.get("GEMS Station Number", "")] = r
    return stations


def clean_gemstat(writer):
    zip_path = RAW / "pfas_occurrence" / "gemstat" / "GFQA_v3.zip"
    if not zip_path.exists():
        return
    stations = load_gemstat_station_metadata(zip_path)
    with zipfile.ZipFile(str(zip_path)) as zf:
        with zf.open("PFAS.csv") as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace", newline=""))
            for i, r in enumerate(reader, 1):
                stid = r.get("GEMS Station Number", "")
                s = stations.get(stid, {})
                value = r.get("Value", "")
                unit = r.get("Unit", "")
                sid = "%s:%d" % (stid or "GEMSTAT", i)
                row = blank_row("gemstat_gfqa_pfas")
                row.update(
                    {
                        "source_record_id": sid,
                        "sample_id": sid,
                        "station_id": stid,
                        "station_name": s.get("Station Identifier", ""),
                        "country": s.get("Country Name", ""),
                        "lat": s.get("Latitude", ""),
                        "lon": s.get("Longitude", ""),
                        "sample_date": r.get("Sample Date", ""),
                        "sample_year": parse_year(r.get("Sample Date", "")),
                        "matrix": s.get("Water Type", ""),
                        "analyte_name": r.get("Parameter Code", ""),
                        "value_original": value,
                        "value_num": parse_float(value),
                        "unit_original": unit,
                        "value_ng_l": unit_to_ng_l(value, unit),
                        "censoring_flag": "1" if is_censored(r.get("Value Flags", ""), r.get("Remark", "")) else "0",
                        "detection_condition": r.get("Value Flags", ""),
                        "method": r.get("Analysis Method Code", ""),
                        "organization": s.get("Responsible Collection Agency", ""),
                        "quality_flag": r.get("Data Quality", ""),
                        "notes": r.get("License Information", ""),
                    }
                )
                row["record_uid"] = make_uid("gemstat_gfqa_pfas", sid, row["analyte_name"], row["sample_date"], value)
                writer.write(row)


def clean_norman(writer):
    json_paths = []
    full_chunk_dir = RAW / "pfas_occurrence" / "norman_empodat_full_api" / "id_chunks_json"
    if full_chunk_dir.exists():
        json_paths.extend(p for p in sorted(full_chunk_dir.glob("empodat_id_*.json")) if not p.name.endswith(".ok.json"))
    expanded_dir = RAW / "pfas_occurrence" / "norman_empodat_pfas_expanded" / "records_json"
    if expanded_dir.exists():
        json_paths.extend(sorted(expanded_dir.glob("NS*_page_*.json")))
    if not json_paths:
        return
    seen_ids = set()
    for path in json_paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        data = payload.get("Data") if isinstance(payload, dict) else None
        if not isinstance(data, list):
            continue
        for r in data:
            source_record_id = safe_text(r.get("id", ""))
            if source_record_id and source_record_id in seen_ids:
                continue
            sub = r.get("Substance", {}) if isinstance(r.get("Substance"), dict) else {}
            name = sub.get("Name", "")
            cas = sub.get("CAS RN", "")
            if not is_pfas(name, cas):
                continue
            if source_record_id:
                seen_ids.add(source_record_id)
            conc_condition = r.get("Individual concentration", "")
            conc_obj = r.get("Concentration", {}) if isinstance(r.get("Concentration"), dict) else {}
            conc_value = conc_obj.get("Value", "")
            conc_unit = conc_obj.get("Unit", "")
            value_original = conc_value or conc_condition
            row = blank_row("norman_empodat_full_api")
            row.update(
                {
                    "source_record_id": source_record_id,
                    "sample_id": source_record_id,
                    "station_id": r.get("National name", ""),
                    "station_name": r.get("Station name", ""),
                    "country": r.get("Name of country", ""),
                    "lat": r.get("Latitude", ""),
                    "lon": r.get("Longitude", ""),
                    "sample_date": r.get("Sampling date", ""),
                    "sample_year": parse_year(r.get("Sampling date", "")),
                    "matrix": r.get("Sample matrix", ""),
                    "analyte_name": name,
                    "casrn": cas,
                    "value_original": value_original,
                    "value_num": parse_float(conc_value),
                    "unit_original": conc_unit,
                    "value_ng_l": unit_to_ng_l(conc_value, conc_unit),
                    "censoring_flag": "1" if is_censored(conc_condition, conc_value) else "0",
                    "detection_condition": conc_condition if is_censored(conc_condition, conc_value) else "",
                    "method": "",
                    "organization": ((r.get("Data source") or {}).get("Organisation") or {}).get("Name", "") if isinstance(r.get("Data source"), dict) else "",
                    "quality_flag": (r.get("Data source") or {}).get("Type of monitoring", "") if isinstance(r.get("Data source"), dict) else "",
                    "notes": conc_condition,
                }
            )
            row["record_uid"] = make_uid("norman_empodat_full_api", row["source_record_id"], name, row["sample_date"], value_original)
            writer.write(row)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    out_path = OUT / "standardized_occurrence.csv.gz"
    writer = Writer(out_path)
    stages = [
        ("wqp", clean_wqp),
        ("ucmr", clean_ucmr),
        ("eea_waterbase", clean_eea),
        ("gemstat_gfqa_pfas", clean_gemstat),
        ("norman_empodat_full_api", clean_norman),
    ]
    errors = []
    for name, fn in stages:
        started = datetime.now().isoformat(timespec="seconds")
        print("START", name, started, flush=True)
        try:
            fn(writer)
            print("DONE", name, writer.counts.get(name, 0), flush=True)
        except Exception as exc:
            errors.append({"stage": name, "error": repr(exc)})
            print("ERROR", name, repr(exc), flush=True)
    writer.close()

    sample_path = OUT / "standardized_occurrence_sample.csv"
    with gzip.open(str(out_path), "rt", encoding="utf-8", errors="replace") as src, sample_path.open("w", encoding="utf-8") as dst:
        for i, line in enumerate(src):
            if i >= 201:
                break
            dst.write(line)

    source_counts_path = OUT / "standardized_occurrence_source_counts.csv"
    with source_counts_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "records", "missing_coords", "missing_value_ng_l"])
        for source in sorted(writer.counts):
            w.writerow([source, writer.counts[source], writer.missing_coords[source], writer.missing_ngl[source]])

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "output": str(out_path),
        "source_counts": dict(sorted(writer.counts.items())),
        "missing_coords": dict(sorted(writer.missing_coords.items())),
        "missing_value_ng_l": dict(sorted(writer.missing_ngl.items())),
        "errors": errors,
    }
    (REPORTS / "occurrence_cleaning_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (REPORTS / "stage1_clean_occurrence.done").write_text(datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
