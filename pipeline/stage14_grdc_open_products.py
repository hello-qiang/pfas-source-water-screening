#!/usr/bin/env python3
"""Normalize GRDC open products into reusable hydrology features."""

from __future__ import annotations

import csv
import gzip
import json
import os
import re
import struct
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd


BASE = Path(os.environ.get("BASE", str(Path.home() / "PFAS_Global_Risk_Atlas_data")))
INBOX = BASE / "raw" / "manual_inbox" / "grdc_discharge_application"
META_MANIFEST = BASE / "metadata" / "download_grdc_open_products_manifest.csv"
FEATURES = BASE / "features" / "hydrology"
REPORTS = BASE / "reports"


def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.lower() in {"nan", "none", "nat"}:
        return ""
    return re.sub(r"\s+", " ", text)


def as_float(value):
    text = clean_text(value)
    if not text:
        return ""
    try:
        return float(text)
    except ValueError:
        return ""


def read_manifest_latest() -> list[dict[str, str]]:
    if not META_MANIFEST.exists():
        return []
    latest: dict[str, dict[str, str]] = {}
    with META_MANIFEST.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            dataset_id = row.get("dataset_id", "")
            if dataset_id:
                latest[dataset_id] = row
    return [latest[k] for k in sorted(latest)]


def normalize_station_catalogue(path: Path) -> pd.DataFrame:
    sheet = "Catalogue" if path.name == "RivEx.xlsx" else 0
    df = pd.read_excel(path, sheet_name=sheet, dtype=str)
    df.columns = [clean_text(c) for c in df.columns]
    out = pd.DataFrame(index=df.index)
    out["source_catalogue"] = path.stem
    out["source_file"] = path.name
    out["source_row"] = range(1, len(df) + 1)

    if path.name == "RivEx.xlsx":
        out["station_no"] = df.get("grdc_no", "").map(clean_text)
        out["station_id"] = df.get("nat_id", "").map(clean_text)
        out["station_name"] = df.get("station", "").map(clean_text)
        out["river_name"] = df.get("river", "").map(clean_text)
        out["country"] = df.get("country", "").map(clean_text)
        out["latitude"] = df.get("lat", "").map(as_float)
        out["longitude"] = df.get("long", "").map(as_float)
        out["catchment_area_km2"] = df.get("area", "").map(as_float)
        out["station_elevation_m"] = df.get("altitude", "").map(as_float)
        out["station_status"] = ""
        out["nat_station_id"] = df.get("nat_id", "").map(clean_text)
        out["daily_start"] = df.get("d_start", "").map(clean_text)
        out["daily_end"] = df.get("d_end", "").map(clean_text)
        out["daily_years"] = df.get("d_yrs", "").map(as_float)
    else:
        out["station_no"] = df.get("station_no", "").map(clean_text)
        out["station_id"] = df.get("station_id", "").map(clean_text)
        out["station_name"] = df.get("station_name", "").map(clean_text)
        out["river_name"] = df.get("river_name", "").map(clean_text)
        out["country"] = df.get("GRDCCOUNTRY", "").map(clean_text)
        out["latitude"] = df.get("station_latitude", "").map(as_float)
        out["longitude"] = df.get("station_longitude", "").map(as_float)
        out["catchment_area_km2"] = df.get("CATCHMENT_SIZE", "").map(as_float)
        out["station_elevation_m"] = df.get("station_elevation", "").map(as_float)
        out["station_status"] = df.get("station_status", "").map(clean_text)
        out["nat_station_id"] = df.get("NAT_STA_ID", "").map(clean_text)
        out["daily_start"] = ""
        out["daily_end"] = ""
        out["daily_years"] = ""

    return out


def build_station_catalogues() -> pd.DataFrame:
    paths = sorted((INBOX / "station_catalogues").glob("*.xlsx"))
    if not paths:
        return pd.DataFrame()
    frames = [normalize_station_catalogue(path) for path in paths]
    out = pd.concat(frames, ignore_index=True)
    out = out[out["station_no"].astype(str).str.len().gt(0) | out["station_name"].astype(str).str.len().gt(0)]
    return out.drop_duplicates()


def parse_query_value(url: str, key: str) -> str:
    try:
        values = parse_qs(urlparse(url).query).get(key, [])
        return values[0] if values else ""
    except Exception:
        return ""


def build_hydrosat_indexes() -> pd.DataFrame:
    frames = []
    for path in sorted((INBOX / "project_datasets").glob("HydroSat_*_Textfiles.txt")):
        product = path.name.replace("HydroSat_", "").replace("_Textfiles.txt", "")
        df = pd.read_csv(path, sep=r"\s+", dtype=str, engine="python")
        df.columns = [clean_text(c).lower() for c in df.columns]
        out = pd.DataFrame(index=df.index)
        out["source_product"] = product
        out["latitude"] = df.get("latitude", "").map(as_float)
        out["longitude"] = df.get("longitude", "").map(as_float)
        out["gauge_id"] = df.get("gaugeid", "").map(clean_text)
        out["link"] = df.get("link", "").map(clean_text)
        out["current_id"] = out["link"].map(lambda url: parse_query_value(url, "current"))
        out["hyd_no"] = out["link"].map(lambda url: parse_query_value(url, "hyd_no"))
        out["linked_grdc_no"] = out["gauge_id"].map(
            lambda value: (re.search(r"GRDC-(\d+)", value) or [""])[1]
            if re.search(r"GRDC-(\d+)", value)
            else ""
        )
        frames.append(out)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates()


def decode_dbf_value(raw: bytes, field_type: str):
    text = raw.decode("latin1", errors="replace").strip()
    if not text:
        return ""
    if field_type in {"N", "F", "B"}:
        try:
            value = float(text)
            return int(value) if value.is_integer() else value
        except ValueError:
            return text
    if field_type == "D" and len(text) == 8:
        return f"{text[:4]}-{text[4:6]}-{text[6:]}"
    if field_type == "L":
        return text.upper() in {"Y", "T", "1"}
    return text


def read_dbf_records_from_zip(zip_path: Path) -> tuple[list[dict[str, object]], dict[str, object]]:
    with zipfile.ZipFile(zip_path) as zf:
        dbf_names = [name for name in zf.namelist() if name.lower().endswith(".dbf")]
        if not dbf_names:
            return [], {"zip_path": str(zip_path), "dbf_member": "", "record_count_header": 0}
        dbf_name = dbf_names[0]
        with zf.open(dbf_name) as f:
            header = f.read(32)
            if len(header) != 32:
                raise ValueError(f"Invalid DBF header in {zip_path}")
            record_count = struct.unpack("<I", header[4:8])[0]
            header_length = struct.unpack("<H", header[8:10])[0]
            record_length = struct.unpack("<H", header[10:12])[0]
            field_count = (header_length - 33) // 32
            fields = []
            for _ in range(field_count):
                desc = f.read(32)
                name = desc[:11].split(b"\x00", 1)[0].decode("latin1", errors="replace").strip()
                field_type = chr(desc[11])
                length = desc[16]
                fields.append((name, field_type, length))
            f.read(1)

            records = []
            for _ in range(record_count):
                rec = f.read(record_length)
                if len(rec) != record_length:
                    break
                if rec[:1] == b"*":
                    continue
                pos = 1
                row = {}
                for name, field_type, length in fields:
                    row[name] = decode_dbf_value(rec[pos : pos + length], field_type)
                    pos += length
                records.append(row)

    meta = {
        "zip_path": str(zip_path),
        "dbf_member": dbf_name,
        "record_count_header": record_count,
        "record_count_read": len(records),
        "field_count": field_count,
        "fields": [name for name, _, _ in fields],
    }
    return records, meta


def build_boundary_zip_inventory() -> pd.DataFrame:
    rows = []
    for path in sorted((INBOX / "watershed_boundaries").glob("*.zip")):
        with zipfile.ZipFile(path) as zf:
            for info in zf.infolist():
                rows.append(
                    {
                        "zip_file": path.name,
                        "member_name": info.filename,
                        "compressed_size": info.compress_size,
                        "uncompressed_size": info.file_size,
                        "modified_at": datetime(*info.date_time).isoformat(timespec="seconds"),
                    }
                )
    return pd.DataFrame(rows)


def write_csv_gz(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, compression="gzip")


def main() -> int:
    FEATURES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    manifest_latest = read_manifest_latest()
    pd.DataFrame(manifest_latest).to_csv(FEATURES / "grdc_open_products_manifest_latest.csv", index=False)

    station_df = build_station_catalogues()
    write_csv_gz(station_df, FEATURES / "grdc_station_catalogues.csv.gz")

    hydrosat_df = build_hydrosat_indexes()
    write_csv_gz(hydrosat_df, FEATURES / "grdc_hydrosat_textfile_index.csv.gz")

    boundary_inventory = build_boundary_zip_inventory()
    boundary_inventory.to_csv(FEATURES / "grdc_watershed_boundary_zip_inventory.csv", index=False)

    watershed_records = []
    watershed_meta = {}
    shp_zip = INBOX / "watershed_boundaries" / "GRDC_Watersheds_shp.zip"
    if shp_zip.exists():
        watershed_records, watershed_meta = read_dbf_records_from_zip(shp_zip)
        with gzip.open(FEATURES / "grdc_watershed_boundary_attributes.csv.gz", "wt", newline="", encoding="utf-8") as f:
            if watershed_records:
                writer = csv.DictWriter(f, fieldnames=list(watershed_records[0]))
                writer.writeheader()
                writer.writerows(watershed_records)

    manifest_status = Counter(row.get("status", "") for row in manifest_latest)
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input_dir": str(INBOX),
        "manifest_latest_dataset_count": len(manifest_latest),
        "manifest_latest_status_counts": dict(sorted(manifest_status.items())),
        "station_catalogue_rows": int(len(station_df)),
        "station_catalogue_unique_station_no": int(station_df["station_no"].astype(str).replace("", pd.NA).nunique())
        if not station_df.empty
        else 0,
        "station_catalogue_sources": dict(sorted(Counter(station_df.get("source_catalogue", [])).items()))
        if not station_df.empty
        else {},
        "hydrosat_index_rows": int(len(hydrosat_df)),
        "hydrosat_products": dict(sorted(Counter(hydrosat_df.get("source_product", [])).items()))
        if not hydrosat_df.empty
        else {},
        "boundary_zip_members": int(len(boundary_inventory)),
        "watershed_dbf": watershed_meta,
        "outputs": {
            "manifest_latest": str(FEATURES / "grdc_open_products_manifest_latest.csv"),
            "station_catalogues": str(FEATURES / "grdc_station_catalogues.csv.gz"),
            "hydrosat_index": str(FEATURES / "grdc_hydrosat_textfile_index.csv.gz"),
            "boundary_zip_inventory": str(FEATURES / "grdc_watershed_boundary_zip_inventory.csv"),
            "watershed_attributes": str(FEATURES / "grdc_watershed_boundary_attributes.csv.gz"),
        },
    }
    (REPORTS / "stage14_grdc_open_products_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (REPORTS / "stage14_grdc_open_products.done").write_text(
        datetime.now().isoformat(timespec="seconds") + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
