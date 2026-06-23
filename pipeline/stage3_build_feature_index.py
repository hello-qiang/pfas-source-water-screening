#!/usr/bin/env python3
import csv
import gzip
import hashlib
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
STD_OCC = BASE / "processed" / "occurrence" / "standardized_occurrence.csv.gz"
FEATURES = BASE / "features"
REPORTS = BASE / "reports"


def safe_text(value):
    if value is None:
        return ""
    return str(value).replace("\r", " ").replace("\n", " ").strip()


def ffloat(value):
    text = safe_text(value)
    if not text:
        return None
    try:
        x = float(text)
        if math.isfinite(x):
            return x
    except Exception:
        return None
    return None


def rel(path):
    return str(path.relative_to(BASE))


def sha1_text(text):
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: safe_text(row.get(k, "")) for k in fieldnames})


def write_gzip_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(str(path), "wt", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: safe_text(row.get(k, "")) for k in fieldnames})


def infer_year(name):
    patterns = [
        r"[_-]E((?:19|20)\d{2})[_-]",
        r"[_-]((?:19|20)\d{2})[_-]",
        r"((?:19|20)\d{2})",
    ]
    for pat in patterns:
        m = re.search(pat, name)
        if m:
            return m.group(1)
    return ""


def infer_variable(path):
    name = path.name
    upper = name.upper()
    parts = [p.lower() for p in path.parts]
    if "GHS_POP" in upper:
        return "population"
    if "GHS_BUILT_S" in upper:
        return "built_surface"
    if "GHS_BUILT_V" in upper:
        return "built_volume"
    if "GHS_SMOD" in upper:
        return "settlement_model"
    if "VNL" in upper or "VIIRS" in upper:
        metrics = [
            "average_masked", "median_masked", "lit_mask", "average",
            "median", "maximum", "minimum", "cf_cvg", "cvg",
        ]
        lower = name.lower()
        for metric in metrics:
            if metric in lower:
                return "nightlight_" + metric
        return "nightlight"
    if "WORLD_COVER" in upper or "WORLDCOVER" in upper:
        return "landcover_worldcover"
    if "PROBAV_LC100" in upper:
        if "BUILTUP" in upper:
            return "landcover_builtup_fraction"
        if "PERMANENTWATER" in upper:
            return "landcover_permanent_water_fraction"
        return "landcover_discrete_class"
    if name.startswith("wc2.1_"):
        stem = name.replace(".zip", "")
        return stem.split("_")[-1]
    if "soilgrids" in parts:
        return path.parent.name
    if name.startswith("hybas_"):
        return "hydrobasins"
    if "RiverATLAS" in name:
        return "riveratlas"
    if "BasinATLAS" in name:
        return "basinatlas"
    if "HydroRIVERS" in name:
        return "hydrorivers"
    if "HydroLAKES" in name:
        return "hydrolakes"
    if "GLHYMPS" in upper:
        return "glhymps"
    if "GLIM" in upper or "HARTMANN" in upper:
        return "glim_lithology"
    return path.stem[:80]


def classify_domain(path):
    rel_parts = path.relative_to(RAW).parts
    if not rel_parts:
        return ("unknown", "unknown")
    top = rel_parts[0]
    if top == "covariates":
        collection = "/".join(rel_parts[1:3]) if len(rel_parts) >= 3 else "/".join(rel_parts[1:2])
        return ("covariate", collection)
    if top == "source_inventory":
        collection = rel_parts[1] if len(rel_parts) > 1 else "source_inventory"
        return ("source_inventory", collection)
    if top in ("hydrology", "groundwater"):
        collection = "/".join(rel_parts[:2]) if len(rel_parts) > 1 else top
        return ("hydro_groundwater", collection)
    if top == "pfas_occurrence":
        collection = rel_parts[1] if len(rel_parts) > 1 else "pfas_occurrence"
        return ("occurrence_raw", collection)
    if top == "chemistry":
        collection = rel_parts[1] if len(rel_parts) > 1 else "chemistry"
        return ("chemistry", collection)
    return (top, top)


def inspect_zip(path):
    info = {
        "zip_member_count": "",
        "zip_total_uncompressed_bytes": "",
        "zip_raster_member_count": "",
        "zip_vector_member_count": "",
        "zip_tabular_member_count": "",
    }
    if path.suffix.lower() != ".zip":
        return info
    try:
        with zipfile.ZipFile(str(path)) as zf:
            members = zf.infolist()
            info["zip_member_count"] = len(members)
            info["zip_total_uncompressed_bytes"] = sum(m.file_size for m in members)
            suffixes = Counter(Path(m.filename).suffix.lower() for m in members if not m.is_dir())
            info["zip_raster_member_count"] = suffixes[".tif"] + suffixes[".tiff"] + suffixes[".vrt"]
            info["zip_vector_member_count"] = suffixes[".shp"] + suffixes[".gdb"] + suffixes[".gpkg"] + suffixes[".pbf"]
            info["zip_tabular_member_count"] = suffixes[".csv"] + suffixes[".txt"] + suffixes[".xlsx"]
    except Exception as exc:
        info["zip_member_count"] = "ERROR: %s" % safe_text(exc)[:120]
    return info


def build_asset_inventory():
    rows = []
    suffix_counts = Counter()
    domain_counts = Counter()
    domain_bytes = Counter()
    for path in sorted(RAW.rglob("*")):
        if not path.is_file():
            continue
        st = path.stat()
        domain, collection = classify_domain(path)
        suffix = path.suffix.lower() or "<none>"
        suffix_counts[suffix] += 1
        domain_counts[domain] += 1
        domain_bytes[domain] += st.st_size
        row = {
            "asset_id": sha1_text(rel(path)),
            "domain": domain,
            "collection": collection,
            "path": rel(path),
            "filename": path.name,
            "extension": suffix,
            "bytes": st.st_size,
            "year": infer_year(path.name),
            "variable": infer_variable(path),
            "mtime": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
        }
        row.update(inspect_zip(path))
        rows.append(row)

    fieldnames = [
        "asset_id", "domain", "collection", "path", "filename", "extension", "bytes",
        "year", "variable", "mtime", "zip_member_count", "zip_total_uncompressed_bytes",
        "zip_raster_member_count", "zip_vector_member_count", "zip_tabular_member_count",
    ]
    write_csv(FEATURES / "inventory" / "raw_asset_index.csv", rows, fieldnames)

    summary_rows = []
    grouped = defaultdict(lambda: {"files": 0, "bytes": 0, "variables": Counter(), "years": Counter()})
    for row in rows:
        key = (row["domain"], row["collection"])
        grouped[key]["files"] += 1
        grouped[key]["bytes"] += int(row["bytes"] or 0)
        grouped[key]["variables"][row["variable"]] += 1
        if row["year"]:
            grouped[key]["years"][row["year"]] += 1
    for (domain, collection), g in sorted(grouped.items()):
        summary_rows.append(
            {
                "domain": domain,
                "collection": collection,
                "files": g["files"],
                "bytes": g["bytes"],
                "variables": "; ".join("%s:%s" % (k, v) for k, v in sorted(g["variables"].items())),
                "years": "; ".join("%s:%s" % (k, v) for k, v in sorted(g["years"].items())),
            }
        )
    write_csv(
        FEATURES / "inventory" / "raw_asset_collection_summary.csv",
        summary_rows,
        ["domain", "collection", "files", "bytes", "variables", "years"],
    )
    return {
        "asset_count": len(rows),
        "domain_counts": dict(sorted(domain_counts.items())),
        "domain_bytes": dict(sorted(domain_bytes.items())),
        "extension_counts": dict(sorted(suffix_counts.items())),
    }


def split_label(source, station_id, fallback):
    key = "%s|%s" % (source, station_id or fallback)
    h = int(hashlib.sha1(key.encode("utf-8", "replace")).hexdigest()[:8], 16)
    if h % 10 < 2:
        return "test"
    return "train"


def init_group(row):
    source = safe_text(row.get("source"))
    station = safe_text(row.get("station_id")) or safe_text(row.get("source_record_id")) or safe_text(row.get("record_uid"))
    sample_year = safe_text(row.get("sample_year")) or "unknown"
    analyte = safe_text(row.get("analyte_name")) or "unknown_analyte"
    matrix = safe_text(row.get("matrix")) or "unknown_matrix"
    key = (source, station, sample_year, analyte, matrix)
    label_uid = sha1_text("|".join(key))
    return key, {
        "label_uid": label_uid,
        "split": split_label(source, station, label_uid),
        "source": source,
        "station_id": station,
        "station_name": safe_text(row.get("station_name")),
        "country": safe_text(row.get("country")) or "unknown",
        "state_region": safe_text(row.get("state_region")) or "unknown",
        "lat": "",
        "lon": "",
        "sample_year": sample_year,
        "matrix": matrix,
        "analyte_name": analyte,
        "casrn": safe_text(row.get("casrn")),
        "n_records": 0,
        "n_with_value_ng_l": 0,
        "n_detections": 0,
        "n_censored": 0,
        "n_loq": 0,
        "n_exceed_4ngL": 0,
        "n_exceed_10ngL": 0,
        "n_exceed_70ngL": 0,
        "sum_value_ng_l": 0.0,
        "min_value_ng_l": "",
        "mean_value_ng_l": "",
        "max_value_ng_l": "",
        "sum_loq_ng_l": 0.0,
        "min_loq_ng_l": "",
        "mean_loq_ng_l": "",
        "max_loq_ng_l": "",
    }


def update_minmax(group, prefix, value):
    min_key = "min_%s" % prefix
    max_key = "max_%s" % prefix
    old_min = ffloat(group.get(min_key))
    old_max = ffloat(group.get(max_key))
    if old_min is None or value < old_min:
        group[min_key] = value
    if old_max is None or value > old_max:
        group[max_key] = value


def finalize_group(group):
    nval = int(group["n_with_value_ng_l"])
    if nval:
        group["mean_value_ng_l"] = group["sum_value_ng_l"] / float(nval)
    nloq = int(group["n_loq"])
    if nloq:
        group["mean_loq_ng_l"] = group["sum_loq_ng_l"] / float(nloq)
    group["has_coord"] = "1" if group.get("lat") and group.get("lon") else "0"
    group["target_detected"] = "1" if int(group["n_detections"]) > 0 else "0"
    group["target_exceed_4ngL"] = "1" if int(group["n_exceed_4ngL"]) > 0 else "0"
    group["target_exceed_10ngL"] = "1" if int(group["n_exceed_10ngL"]) > 0 else "0"
    group["target_exceed_70ngL"] = "1" if int(group["n_exceed_70ngL"]) > 0 else "0"
    return group


def build_occurrence_training_tables():
    if not STD_OCC.exists():
        raise SystemExit("missing standardized occurrence: %s" % STD_OCC)

    groups = {}
    source_counts = Counter()
    source_value_counts = Counter()
    source_coord_counts = Counter()
    source_detect_counts = Counter()
    source_censored_counts = Counter()
    source_analyte_matrix = Counter()
    country_year = Counter()
    seen_uids = set()
    duplicate_uids = 0
    raw_rows = 0

    with gzip.open(str(STD_OCC), "rt", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_rows += 1
            uid = safe_text(row.get("record_uid"))
            if uid:
                if uid in seen_uids:
                    duplicate_uids += 1
                    continue
                seen_uids.add(uid)

            key, blank = init_group(row)
            group = groups.get(key)
            if group is None:
                group = blank
                groups[key] = group

            source = safe_text(row.get("source")) or "unknown"
            value = ffloat(row.get("value_ng_l"))
            loq = ffloat(row.get("loq_ng_l"))
            censored = safe_text(row.get("censoring_flag")) == "1"
            lat = ffloat(row.get("lat"))
            lon = ffloat(row.get("lon"))

            group["n_records"] += 1
            source_counts[source] += 1
            if lat is not None and lon is not None and not group.get("lat"):
                group["lat"] = lat
                group["lon"] = lon
            if lat is not None and lon is not None:
                source_coord_counts[source] += 1
            if censored:
                group["n_censored"] += 1
                source_censored_counts[source] += 1
            if loq is not None:
                group["n_loq"] += 1
                group["sum_loq_ng_l"] += loq
                update_minmax(group, "loq_ng_l", loq)
            if value is not None:
                group["n_with_value_ng_l"] += 1
                group["sum_value_ng_l"] += value
                source_value_counts[source] += 1
                update_minmax(group, "value_ng_l", value)
                if (not censored) and value > 0:
                    group["n_detections"] += 1
                    source_detect_counts[source] += 1
                if value >= 4.0:
                    group["n_exceed_4ngL"] += 1
                if value >= 10.0:
                    group["n_exceed_10ngL"] += 1
                if value >= 70.0:
                    group["n_exceed_70ngL"] += 1

            source_analyte_matrix[(source, safe_text(row.get("analyte_name")) or "unknown", safe_text(row.get("matrix")) or "unknown")] += 1
            country_year[(safe_text(row.get("country")) or "unknown", safe_text(row.get("sample_year")) or "unknown")] += 1

            if raw_rows % 200000 == 0:
                print("stage3 occurrence rows processed", raw_rows, "groups", len(groups), datetime.now().isoformat(timespec="seconds"), flush=True)

    fieldnames = [
        "label_uid", "split", "source", "station_id", "station_name", "country", "state_region",
        "lat", "lon", "has_coord", "sample_year", "matrix", "analyte_name", "casrn",
        "n_records", "n_with_value_ng_l", "n_detections", "n_censored", "n_loq",
        "n_exceed_4ngL", "n_exceed_10ngL", "n_exceed_70ngL",
        "min_value_ng_l", "mean_value_ng_l", "max_value_ng_l",
        "min_loq_ng_l", "mean_loq_ng_l", "max_loq_ng_l",
        "target_detected", "target_exceed_4ngL", "target_exceed_10ngL", "target_exceed_70ngL",
    ]
    rows = [finalize_group(g) for g in groups.values()]
    rows.sort(key=lambda r: (r["source"], r["country"], r["sample_year"], r["analyte_name"], r["station_id"]))
    write_gzip_csv(FEATURES / "training" / "site_year_analyte_labels.csv.gz", rows, fieldnames)
    write_csv(FEATURES / "training" / "site_year_analyte_sample.csv", rows[:10000], fieldnames)

    source_rows = []
    grouped_source_counts = Counter(row["source"] for row in rows)
    grouped_source_coord = Counter(row["source"] for row in rows if row["has_coord"] == "1")
    grouped_source_value = Counter(row["source"] for row in rows if int(row["n_with_value_ng_l"]) > 0)
    grouped_source_detection = Counter(row["source"] for row in rows if row["target_detected"] == "1")
    for source in sorted(source_counts):
        source_rows.append(
            {
                "source": source,
                "records": source_counts[source],
                "deduplicated_groups": grouped_source_counts[source],
                "records_with_coord": source_coord_counts[source],
                "groups_with_coord": grouped_source_coord[source],
                "records_with_value_ng_l": source_value_counts[source],
                "groups_with_value_ng_l": grouped_source_value[source],
                "detected_records": source_detect_counts[source],
                "detected_groups": grouped_source_detection[source],
                "censored_records": source_censored_counts[source],
            }
        )
    write_csv(
        FEATURES / "training" / "occurrence_readiness_by_source.csv",
        source_rows,
        [
            "source", "records", "deduplicated_groups", "records_with_coord", "groups_with_coord",
            "records_with_value_ng_l", "groups_with_value_ng_l", "detected_records",
            "detected_groups", "censored_records",
        ],
    )

    sam_rows = [
        {"source": k[0], "analyte_name": k[1], "matrix": k[2], "records": v}
        for k, v in sorted(source_analyte_matrix.items())
    ]
    write_csv(FEATURES / "training" / "occurrence_source_analyte_matrix_summary.csv", sam_rows, ["source", "analyte_name", "matrix", "records"])
    cy_rows = [{"country": k[0], "sample_year": k[1], "records": v} for k, v in sorted(country_year.items())]
    write_csv(FEATURES / "training" / "occurrence_country_year_summary.csv", cy_rows, ["country", "sample_year", "records"])

    split_counts = Counter(row["split"] for row in rows)
    target_counts = {
        "detected_groups": sum(1 for row in rows if row["target_detected"] == "1"),
        "exceed_4ngL_groups": sum(1 for row in rows if row["target_exceed_4ngL"] == "1"),
        "exceed_10ngL_groups": sum(1 for row in rows if row["target_exceed_10ngL"] == "1"),
        "exceed_70ngL_groups": sum(1 for row in rows if row["target_exceed_70ngL"] == "1"),
    }
    return {
        "standardized_occurrence_rows": raw_rows,
        "deduplicated_duplicate_record_uids": duplicate_uids,
        "site_year_analyte_groups": len(rows),
        "split_counts": dict(sorted(split_counts.items())),
        "source_records": dict(sorted(source_counts.items())),
        "source_groups": dict(sorted(grouped_source_counts.items())),
        "target_counts": target_counts,
    }


def main():
    FEATURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    asset_summary = build_asset_inventory()
    occurrence_summary = build_occurrence_training_tables()
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "base": str(BASE),
        "asset_inventory": asset_summary,
        "occurrence_training": occurrence_summary,
        "outputs": {
            "raw_asset_index": str(FEATURES / "inventory" / "raw_asset_index.csv"),
            "raw_asset_collection_summary": str(FEATURES / "inventory" / "raw_asset_collection_summary.csv"),
            "site_year_analyte_labels": str(FEATURES / "training" / "site_year_analyte_labels.csv.gz"),
            "occurrence_readiness_by_source": str(FEATURES / "training" / "occurrence_readiness_by_source.csv"),
        },
    }
    (REPORTS / "feature_index_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (REPORTS / "stage3_feature_index.done").write_text(datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
