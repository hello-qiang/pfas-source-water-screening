#!/usr/bin/env python3
"""Extract OSM closed-way and multipolygon source proxies from Geofabrik PBFs."""

from __future__ import annotations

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
PBF_GLOB = os.environ.get("OSM_PBF_GLOB", "*.pbf")
SKIP_MERGE = os.environ.get("OSM_SKIP_MERGE", "").lower() in {"1", "true", "yes"}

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


def safe(value) -> str:
    if value is None:
        return ""
    try:
        if isinstance(value, float) and math.isnan(value):
            return ""
    except Exception:
        pass
    return str(value).replace("\r", " ").replace("\n", " ").strip()


def tag(tags, key: str) -> str:
    try:
        value = tags.get(key)
    except Exception:
        value = None
    return safe(value)


def valid_lat_lon(lat: float, lon: float) -> bool:
    return -90 <= lat <= 90 and -180 <= lon <= 180 and not (lat == 0 and lon == 0)


def uid(row: dict[str, str]) -> str:
    parts = [row.get(k, "") for k in ["source_dataset", "source_type", "facility_id", "source_name", "lat", "lon"]]
    return hashlib.sha1("|".join(parts).encode("utf-8", "replace")).hexdigest()


def classify_tags(tags) -> str:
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


def sector_from_tags(tags) -> str:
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
        "wastewater",
        "substance",
    ]
    parts = []
    for key in keys:
        value = tag(tags, key)
        if value:
            parts.append(f"{key}={value}")
    return ";".join(parts)


def ring_points(ring) -> list[tuple[float, float]]:
    points = []
    for node in ring:
        try:
            lon = float(node.lon)
            lat = float(node.lat)
        except Exception:
            continue
        if valid_lat_lon(lat, lon):
            points.append((lon, lat))
    return points


def polygon_centroid(points: list[tuple[float, float]]) -> tuple[float, float, float] | None:
    if len(points) < 3:
        return None
    pts = points
    if pts[0] != pts[-1]:
        pts = pts + [pts[0]]
    area2 = 0.0
    cx = 0.0
    cy = 0.0
    for (x1, y1), (x2, y2) in zip(pts[:-1], pts[1:]):
        cross = x1 * y2 - x2 * y1
        area2 += cross
        cx += (x1 + x2) * cross
        cy += (y1 + y2) * cross
    if abs(area2) < 1e-12:
        return None
    return cx / (3.0 * area2), cy / (3.0 * area2), abs(area2)


def area_centroid(area) -> tuple[float, float] | None:
    weighted = []
    fallback_points = []
    try:
        rings = list(area.outer_rings())
    except Exception:
        return None
    for ring in rings:
        points = ring_points(ring)
        fallback_points.extend(points)
        centroid = polygon_centroid(points)
        if centroid is not None:
            weighted.append(centroid)
    if weighted:
        total_weight = sum(weight for _, _, weight in weighted)
        if total_weight:
            lon = sum(lon * weight for lon, _, weight in weighted) / total_weight
            lat = sum(lat * weight for _, lat, weight in weighted) / total_weight
            if valid_lat_lon(lat, lon):
                return lat, lon
    if fallback_points:
        lon = sum(point[0] for point in fallback_points) / len(fallback_points)
        lat = sum(point[1] for point in fallback_points) / len(fallback_points)
        if valid_lat_lon(lat, lon):
            return lat, lon
    return None


class OSMSourceAreaHandler(osmium.SimpleHandler):
    def __init__(self, writer: csv.DictWriter, pbf_path: Path, stats: dict[str, Counter | dict]) -> None:
        super().__init__()
        self.writer = writer
        self.pbf_path = pbf_path
        self.raw_rel = str(pbf_path.relative_to(BASE))
        self.dataset = "osm_geofabrik_area_" + pbf_path.name.replace("-latest.osm.pbf", "").replace("-", "_")
        self.stats = stats

    def area(self, area) -> None:
        self.stats["areas_seen"][self.dataset] += 1
        source_type = classify_tags(area.tags)
        if not source_type:
            self.stats["areas_unclassified"][self.dataset] += 1
            return
        centroid = area_centroid(area)
        if centroid is None:
            self.stats["invalid_geometry"][self.dataset] += 1
            return
        lat, lon = centroid
        element_kind = "way" if area.from_way() else "relation"
        row = {
            "source_dataset": self.dataset,
            "source_type": source_type,
            "facility_id": f"osm_{element_kind}_{safe(area.orig_id())}",
            "source_name": tag(area.tags, "name"),
            "country": "",
            "state_region": "",
            "city": "",
            "lat": f"{lat:.8f}",
            "lon": f"{lon:.8f}",
            "year": "",
            "sector": sector_from_tags(area.tags),
            "chemical": "",
            "amount": "",
            "unit": "",
            "raw_path": self.raw_rel,
            "notes": "OpenStreetMap Geofabrik PBF closed-way/multipolygon source proxy extracted with pyosmium area builder.",
        }
        row["source_uid"] = uid(row)
        self.writer.writerow({k: row.get(k, "") for k in FIELDNAMES})
        self.stats["emitted"][self.dataset] += 1
        self.stats["source_type_counts"][source_type] += 1
        self.stats["element_kind_counts"][element_kind] += 1


def parse_osm_areas(out_path: Path) -> dict[str, Counter | dict]:
    pbf_files = sorted(OSM_DIR.glob(PBF_GLOB))
    if not pbf_files:
        raise SystemExit(f"missing OSM PBF files in {OSM_DIR} matching {PBF_GLOB}")
    stats: dict[str, Counter | dict] = {
        "areas_seen": Counter(),
        "areas_unclassified": Counter(),
        "emitted": Counter(),
        "invalid_geometry": Counter(),
        "source_type_counts": Counter(),
        "element_kind_counts": Counter(),
        "errors": {},
    }
    with gzip.open(out_path, "wt", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        for path in pbf_files:
            print("stage9c parse", path.name, datetime.now().isoformat(timespec="seconds"), flush=True)
            handler = OSMSourceAreaHandler(writer, path, stats)
            try:
                handler.apply_file(str(path), locations=True, idx=os.environ.get("OSM_LOCATION_INDEX", "flex_mem"))
            except Exception as exc:
                stats["errors"][path.name] = str(exc)  # type: ignore[index]
    return stats


def merge_unique(area_path: Path) -> dict[str, object]:
    if not EXISTING_UNIQUE.exists():
        raise SystemExit(f"missing source table: {EXISTING_UNIQUE}")
    existing = pd.read_csv(EXISTING_UNIQUE, compression="gzip", dtype=str)
    area_df = pd.read_csv(area_path, compression="gzip", dtype=str)
    for col in FIELDNAMES:
        if col not in existing.columns:
            existing[col] = ""
        if col not in area_df.columns:
            area_df[col] = ""
    backup = FEATURES / "unique_source_points_without_osm_way_area.csv.gz"
    if not backup.exists():
        existing.to_csv(backup, index=False, compression="gzip")
    merged = pd.concat([existing[FIELDNAMES], area_df[FIELDNAMES]], ignore_index=True)
    merged["lat_round"] = pd.to_numeric(merged["lat"], errors="coerce").round(5)
    merged["lon_round"] = pd.to_numeric(merged["lon"], errors="coerce").round(5)
    merged = merged.drop_duplicates(
        subset=["source_type", "facility_id", "source_name", "lat_round", "lon_round", "chemical"]
    ).drop(columns=["lat_round", "lon_round"])
    merged.to_csv(EXISTING_UNIQUE, index=False, compression="gzip")
    merged.head(20000).to_csv(FEATURES / "source_points_sample.csv", index=False)

    summary_rows = []
    for (dataset, source_type), group in merged.groupby(["source_dataset", "source_type"], dropna=False):
        summary_rows.append(
            {
                "source_dataset": dataset,
                "source_type": source_type,
                "raw_points": int((merged["source_dataset"] == dataset).sum()),
                "unique_points": int(len(group)),
                "unique_facility_ids": int(group["facility_id"].nunique(dropna=True)),
                "unique_chemicals": int(group["chemical"].replace("", pd.NA).nunique(dropna=True)),
            }
        )
    pd.DataFrame(summary_rows).sort_values(["source_dataset", "source_type"]).to_csv(
        FEATURES / "source_point_summary_by_dataset.csv",
        index=False,
    )
    return {
        "backup_before_osm_way_area": str(backup),
        "merged_unique_source_points": str(EXISTING_UNIQUE),
        "area_rows": int(len(area_df)),
        "existing_rows_before_osm_way_area": int(len(existing)),
        "merged_unique_rows": int(len(merged)),
        "area_source_type_counts": {
            k: int(v) for k, v in area_df["source_type"].value_counts().sort_index().items()
        }
        if len(area_df)
        else {},
    }


def counter_dict(counter: Counter) -> dict[str, int]:
    return {k: int(v) for k, v in sorted(counter.items())}


def main() -> int:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    FEATURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    area_path = PROCESSED / "osm_way_area_source_points.csv.gz"
    stats = parse_osm_areas(area_path)
    features_area = FEATURES / "osm_way_area_source_points.csv.gz"
    pd.read_csv(area_path, compression="gzip", dtype=str).to_csv(features_area, index=False, compression="gzip")
    merge_summary = {"skipped": True} if SKIP_MERGE else merge_unique(area_path)
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "pbf_glob": PBF_GLOB,
        "skip_merge": SKIP_MERGE,
        "osm_way_area_source_points": str(area_path),
        "osm_way_area_source_points_feature_copy": str(features_area),
        "areas_seen_by_dataset": counter_dict(stats["areas_seen"]),  # type: ignore[arg-type]
        "areas_unclassified_by_dataset": counter_dict(stats["areas_unclassified"]),  # type: ignore[arg-type]
        "emitted_by_dataset": counter_dict(stats["emitted"]),  # type: ignore[arg-type]
        "invalid_geometry": counter_dict(stats["invalid_geometry"]),  # type: ignore[arg-type]
        "source_type_counts": counter_dict(stats["source_type_counts"]),  # type: ignore[arg-type]
        "element_kind_counts": counter_dict(stats["element_kind_counts"]),  # type: ignore[arg-type]
        "errors": stats["errors"],
        "merge": merge_summary,
        "notes": "Adds closed ways and multipolygon relations to the OSM source inventory; complements Stage9b node-only extraction.",
    }
    (REPORTS / "osm_way_area_source_inventory_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (REPORTS / "stage9c_osm_way_area_source_inventory.done").write_text(
        datetime.now().isoformat(timespec="seconds") + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
