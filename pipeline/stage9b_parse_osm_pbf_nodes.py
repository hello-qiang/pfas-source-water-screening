#!/usr/bin/env python3
import csv
import gzip
import hashlib
import json
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import osmium
import pandas as pd


BASE = Path(os.environ.get("BASE", str(Path.home() / "PFAS_Global_Risk_Atlas_data")))
OSM_DIR = BASE / "raw" / "source_inventory" / "osm_geofabrik"
PROCESSED = BASE / "processed" / "source_inventory"
FEATURES = BASE / "features" / "source_inventory"
REPORTS = BASE / "reports"
EXISTING_UNIQUE = FEATURES / "unique_source_points.csv.gz"

OSM_EXACT_TAG_FILTERS = (
    ("aeroway", "aerodrome"),
    ("aeroway", "airstrip"),
    ("aeroway", "heliport"),
    ("amenity", "fire_station"),
    ("emergency", "fire_station"),
    ("emergency", "fire_service"),
    ("man_made", "wastewater_plant"),
    ("man_made", "sewage_works"),
    ("man_made", "water_works"),
    ("man_made", "outfall"),
    ("amenity", "wastewater_plant"),
    ("amenity", "waste_transfer_station"),
    ("amenity", "waste_disposal"),
    ("amenity", "recycling"),
    ("landuse", "landfill"),
    ("landuse", "industrial"),
    ("landuse", "military"),
    ("industrial", "chemical"),
    ("industrial", "petrochemical"),
    ("industrial", "refinery"),
    ("industrial", "oil"),
    ("industrial", "plastic"),
    ("industrial", "plastics"),
    ("shop", "chemicals"),
    ("shop", "paint"),
    ("craft", "chemist"),
    ("craft", "plumber"),
)

OSM_ANY_VALUE_KEYS = (
    "industrial",
    "military",
    "wastewater",
    "substance",
)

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


def tag(tags, key):
    try:
        value = tags.get(key)
    except Exception:
        value = None
    return safe(value)


def valid_lat_lon(lat, lon):
    return -90 <= lat <= 90 and -180 <= lon <= 180 and not (lat == 0 and lon == 0)


def uid(row):
    parts = [row.get(k, "") for k in ["source_dataset", "source_type", "facility_id", "source_name", "lat", "lon"]]
    return hashlib.sha1("|".join(parts).encode("utf-8", "replace")).hexdigest()


def classify_node(tags):
    amenity = tag(tags, "amenity").lower()
    man_made = tag(tags, "man_made").lower()
    landuse = tag(tags, "landuse").lower()
    industrial = tag(tags, "industrial").lower()
    military = tag(tags, "military").lower()
    aeroway = tag(tags, "aeroway").lower()
    emergency = tag(tags, "emergency").lower()
    shop = tag(tags, "shop").lower()
    craft = tag(tags, "craft").lower()
    office = tag(tags, "office").lower()
    operator_type = tag(tags, "operator:type").lower()
    wastewater = tag(tags, "wastewater").lower()
    substance = tag(tags, "substance").lower()

    if aeroway in {"aerodrome", "airstrip", "heliport"}:
        return "osm_airport"
    if amenity == "fire_station" or emergency in {"fire_station", "fire_service"}:
        return "osm_fire_station"
    if any(v in {"wastewater_plant", "sewage_works", "water_works"} for v in [man_made, amenity]) or wastewater:
        return "osm_wastewater"
    if man_made == "outfall" and any(term in substance for term in ["sewage", "wastewater", "effluent"]):
        return "osm_wastewater"
    if any(term in substance for term in ["sewage", "wastewater", "effluent"]):
        return "osm_wastewater"
    if amenity in {"waste_transfer_station", "waste_disposal", "recycling"} or landuse in {"landfill"}:
        return "osm_waste_management"
    if military or landuse == "military":
        return "osm_military"
    if landuse == "industrial" or industrial:
        if industrial in {"chemical", "petrochemical", "refinery", "oil", "plastic", "plastics"}:
            return "osm_chemical_industry"
        return "osm_industrial"
    if shop in {"chemicals", "paint"} or craft in {"chemist", "plumber"}:
        return "osm_chemical_commerce"
    if office in {"government"} and operator_type in {"government", "public"}:
        return ""
    return ""


def sector_from_tags(tags):
    keys = [
        "industrial",
        "landuse",
        "amenity",
        "man_made",
        "military",
        "aeroway",
        "emergency",
        "shop",
        "craft",
    ]
    parts = []
    for key in keys:
        value = tag(tags, key)
        if value:
            parts.append("%s=%s" % (key, value))
    return ";".join(parts)


def filtered_node_iter(pbf_path, stats, dataset):
    seen_node_ids = set()
    passes = [
        ("exact_tags", osmium.filter.TagFilter(*OSM_EXACT_TAG_FILTERS)),
        ("any_value_keys", osmium.filter.KeyFilter(*OSM_ANY_VALUE_KEYS)),
    ]
    for pass_name, filter_obj in passes:
        fp = osmium.FileProcessor(str(pbf_path), osmium.osm.osm_entity_bits.NODE).with_filter(filter_obj)
        for node in fp:
            node_id = int(node.id)
            if node_id in seen_node_ids:
                stats["duplicate_filtered_nodes"][dataset] += 1
                continue
            seen_node_ids.add(node_id)
            stats["filtered_nodes_seen"][dataset] += 1
            stats["filtered_nodes_seen_by_pass"]["%s:%s" % (dataset, pass_name)] += 1
            yield node


def write_osm_node(writer, pbf_path, stats, node):
    raw_rel = str(pbf_path.relative_to(BASE))
    dataset = "osm_geofabrik_" + pbf_path.name.replace("-latest.osm.pbf", "").replace("-", "_")
    source_type = classify_node(node.tags)
    if not source_type:
        stats["filtered_but_unclassified"][dataset] += 1
        return
    try:
        lat = float(node.location.lat)
        lon = float(node.location.lon)
    except Exception:
        stats["invalid_coordinates"][dataset] += 1
        return
    if not valid_lat_lon(lat, lon):
        stats["invalid_coordinates"][dataset] += 1
        return
    row = {
        "source_dataset": dataset,
        "source_type": source_type,
        "facility_id": "osm_node_%s" % safe(node.id),
        "source_name": tag(node.tags, "name"),
        "country": "",
        "state_region": "",
        "city": "",
        "lat": "%.8f" % lat,
        "lon": "%.8f" % lon,
        "year": "",
        "sector": sector_from_tags(node.tags),
        "chemical": "",
        "amount": "",
        "unit": "",
        "raw_path": raw_rel,
        "notes": "OpenStreetMap Geofabrik PBF node source proxy extracted with C++ tag filtering; ways/relations require a separate geometry parser.",
    }
    row["source_uid"] = uid(row)
    writer.writerow({k: row.get(k, "") for k in FIELDNAMES})
    stats["emitted"][dataset] += 1
    stats["source_type_counts"][source_type] += 1


def parse_osm_nodes(out_path):
    pbf_files = sorted(OSM_DIR.glob("*.pbf"))
    if not pbf_files:
        raise SystemExit("missing OSM PBF files in %s" % OSM_DIR)
    stats = {
        "filtered_nodes_seen": Counter(),
        "filtered_nodes_seen_by_pass": Counter(),
        "duplicate_filtered_nodes": Counter(),
        "filtered_but_unclassified": Counter(),
        "emitted": Counter(),
        "invalid_coordinates": Counter(),
        "source_type_counts": Counter(),
        "errors": {},
    }
    with gzip.open(out_path, "wt", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for path in pbf_files:
            print("stage9b parse", path.name, datetime.now().isoformat(timespec="seconds"), flush=True)
            dataset = "osm_geofabrik_" + path.name.replace("-latest.osm.pbf", "").replace("-", "_")
            try:
                for node in filtered_node_iter(path, stats, dataset):
                    write_osm_node(writer, path, stats, node)
            except Exception as exc:
                stats["errors"][path.name] = str(exc)
    return stats


def merge_unique(osm_path):
    if not EXISTING_UNIQUE.exists():
        raise SystemExit("missing Stage9 unique source table: %s" % EXISTING_UNIQUE)
    existing = pd.read_csv(EXISTING_UNIQUE, compression="gzip", dtype=str)
    osm_df = pd.read_csv(osm_path, compression="gzip", dtype=str)
    for col in FIELDNAMES:
        if col not in existing.columns:
            existing[col] = ""
        if col not in osm_df.columns:
            osm_df[col] = ""
    backup = FEATURES / "unique_source_points_without_osm.csv.gz"
    if not backup.exists():
        existing.to_csv(backup, index=False, compression="gzip")
    merged = pd.concat([existing[FIELDNAMES], osm_df[FIELDNAMES]], ignore_index=True)
    merged["lat_round"] = pd.to_numeric(merged["lat"], errors="coerce").round(5)
    merged["lon_round"] = pd.to_numeric(merged["lon"], errors="coerce").round(5)
    merged = merged.drop_duplicates(
        subset=["source_type", "facility_id", "source_name", "lat_round", "lon_round", "chemical"]
    ).drop(columns=["lat_round", "lon_round"])
    merged.to_csv(EXISTING_UNIQUE, index=False, compression="gzip")
    sample_path = FEATURES / "source_points_sample.csv"
    merged.head(20000).to_csv(sample_path, index=False)
    summary_rows = []
    for (dataset, source_type), g in merged.groupby(["source_dataset", "source_type"], dropna=False):
        summary_rows.append(
            {
                "source_dataset": dataset,
                "source_type": source_type,
                "raw_points": int((merged["source_dataset"] == dataset).sum()),
                "unique_points": int(len(g)),
                "unique_facility_ids": int(g["facility_id"].nunique(dropna=True)),
                "unique_chemicals": int(g["chemical"].replace("", pd.NA).nunique(dropna=True)),
            }
        )
    summary_table = FEATURES / "source_point_summary_by_dataset.csv"
    pd.DataFrame(summary_rows).sort_values(["source_dataset", "source_type"]).to_csv(summary_table, index=False)
    return {
        "backup_without_osm": str(backup),
        "merged_unique_source_points": str(EXISTING_UNIQUE),
        "source_points_sample": str(sample_path),
        "source_point_summary_by_dataset": str(summary_table),
        "existing_rows_before_osm": int(len(existing)),
        "osm_rows": int(len(osm_df)),
        "merged_unique_rows": int(len(merged)),
        "osm_unique_source_type_counts": {
            k: int(v) for k, v in osm_df["source_type"].value_counts().sort_index().items()
        } if len(osm_df) else {},
    }


def main():
    PROCESSED.mkdir(parents=True, exist_ok=True)
    FEATURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    osm_path = PROCESSED / "osm_node_source_points.csv.gz"
    stats = parse_osm_nodes(osm_path)
    merge_summary = merge_unique(osm_path)
    features_osm = FEATURES / "osm_node_source_points.csv.gz"
    pd.read_csv(osm_path, compression="gzip", dtype=str).to_csv(features_osm, index=False, compression="gzip")
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "osm_node_source_points": str(osm_path),
        "osm_node_source_points_feature_copy": str(features_osm),
        "filtered_nodes_seen_by_dataset": {k: int(v) for k, v in sorted(stats["filtered_nodes_seen"].items())},
        "filtered_nodes_seen_by_pass": {k: int(v) for k, v in sorted(stats["filtered_nodes_seen_by_pass"].items())},
        "duplicate_filtered_nodes": {k: int(v) for k, v in sorted(stats["duplicate_filtered_nodes"].items())},
        "filtered_but_unclassified": {k: int(v) for k, v in sorted(stats["filtered_but_unclassified"].items())},
        "emitted_by_dataset": {k: int(v) for k, v in sorted(stats["emitted"].items())},
        "invalid_coordinates": {k: int(v) for k, v in sorted(stats["invalid_coordinates"].items())},
        "source_type_counts": {k: int(v) for k, v in sorted(stats["source_type_counts"].items())},
        "errors": stats["errors"],
        "merge": merge_summary,
        "limitations": "Node-only OpenStreetMap extraction. Many industrial areas, landfills, military areas, and wastewater plants are mapped as ways/relations; full polygon extraction needs osmium-tool or pyosmium with location indexing and more memory.",
    }
    (REPORTS / "osm_source_inventory_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (REPORTS / "stage9b_osm_source_inventory.done").write_text(
        datetime.now().isoformat(timespec="seconds") + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
