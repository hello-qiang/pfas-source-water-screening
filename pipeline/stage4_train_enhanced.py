#!/usr/bin/env python3
import csv
import gzip
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path


BASE = Path(os.environ.get("BASE", str(Path.home() / "PFAS_Global_Risk_Atlas_data")))
LABELS = BASE / "features" / "training" / "site_year_analyte_labels.csv.gz"
MODELS = BASE / "models" / "enhanced"
PRED = BASE / "features" / "predictions"
REPORTS = BASE / "reports"

DIM = int(os.environ.get("PFAS_ENHANCED_DIM", "8192"))
EPOCHS = int(os.environ.get("PFAS_ENHANCED_EPOCHS", "6"))
LR = float(os.environ.get("PFAS_ENHANCED_LR", "0.035"))
L2 = float(os.environ.get("PFAS_ENHANCED_L2", "0.000002"))

HASH_FEATURE_NAMES = defaultdict(Counter)
ROW_CACHE = None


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


def iint(value):
    text = safe_text(value)
    if not text:
        return 0
    try:
        return int(float(text))
    except Exception:
        return 0


def sigmoid(z):
    if z < -35:
        return 0.0
    if z > 35:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def hash_index(name):
    h = hashlib.md5(name.encode("utf-8", "replace")).hexdigest()
    return 32 + (int(h[:8], 16) % (DIM - 32))


def add_cat(feats, name, collect):
    if not name:
        return
    idx = hash_index(name)
    feats.append((idx, 1.0))
    if collect:
        HASH_FEATURE_NAMES[idx][name] += 1


def decade(year):
    y = ffloat(year)
    if y is None:
        return "unknown"
    return "%ds" % (int(y) // 10 * 10)


def coord_tile(lat, lon, size):
    if lat is None or lon is None:
        return "unknown"
    return "lat%s_lon%s" % (int(math.floor(lat / size) * size), int(math.floor(lon / size) * size))


def feature_vector(row, collect=False):
    feats = [(0, 1.0)]
    lat = ffloat(row.get("lat"))
    lon = ffloat(row.get("lon"))
    year = ffloat(row.get("sample_year"))
    n_records = max(0, iint(row.get("n_records")))
    loq_min = ffloat(row.get("min_loq_ng_l"))
    loq_mean = ffloat(row.get("mean_loq_ng_l"))

    if lat is not None:
        feats.append((1, max(-1.0, min(1.0, lat / 90.0))))
    if lon is not None:
        feats.append((2, max(-1.0, min(1.0, lon / 180.0))))
    if year is not None:
        feats.append((3, max(-3.0, min(3.0, (year - 2015.0) / 20.0))))
    if lat is not None and lon is not None:
        feats.append((4, 1.0))
    if n_records:
        feats.append((5, min(3.0, math.log1p(n_records) / 6.0)))
    if loq_min is not None and loq_min > 0:
        feats.append((6, min(3.0, math.log10(loq_min + 1.0) / 4.0)))
    if loq_mean is not None and loq_mean > 0:
        feats.append((7, min(3.0, math.log10(loq_mean + 1.0) / 4.0)))

    source = safe_text(row.get("source")).lower()[:80]
    matrix = safe_text(row.get("matrix")).lower()[:100]
    analyte = safe_text(row.get("analyte_name")).lower()[:120]
    country = safe_text(row.get("country")).lower()[:80]
    region = safe_text(row.get("state_region")).lower()[:80]
    year_text = safe_text(row.get("sample_year")) or "unknown"
    has_coord = "yes" if lat is not None and lon is not None else "no"

    for name in [
        "source=" + source,
        "matrix=" + matrix,
        "analyte=" + analyte,
        "country=" + country,
        "region=" + region,
        "year=" + year_text,
        "decade=" + decade(year_text),
        "has_coord=" + has_coord,
        "tile5=" + coord_tile(lat, lon, 5.0),
        "tile10=" + coord_tile(lat, lon, 10.0),
        "source|analyte=%s|%s" % (source, analyte),
        "source|matrix=%s|%s" % (source, matrix),
        "country|analyte=%s|%s" % (country, analyte),
        "matrix|analyte=%s|%s" % (matrix, analyte),
    ]:
        add_cat(feats, name, collect)
    return feats


def dot(w, feats):
    return sum(w[i] * x for i, x in feats)


def target_value(row, target):
    if target == "detection":
        eligible = iint(row.get("n_detections")) + iint(row.get("n_censored")) + iint(row.get("n_with_value_ng_l")) > 0
        if not eligible:
            return None
        return 1 if row.get("target_detected") == "1" else 0
    if iint(row.get("n_with_value_ng_l")) <= 0:
        return None
    key = {
        "exceedance_4ngL": "target_exceed_4ngL",
        "exceedance_10ngL": "target_exceed_10ngL",
        "exceedance_70ngL": "target_exceed_70ngL",
    }[target]
    return 1 if row.get(key) == "1" else 0


def iter_rows():
    global ROW_CACHE
    if ROW_CACHE is None:
        ROW_CACHE = []
        with gzip.open(str(LABELS), "rt", encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                ROW_CACHE.append(row)
        print("stage4 loaded label rows", len(ROW_CACHE), datetime.now().isoformat(timespec="seconds"), flush=True)
    return iter(ROW_CACHE)


def target_counts(target):
    counts = {"train": {"n": 0, "pos": 0}, "test": {"n": 0, "pos": 0}}
    for row in iter_rows():
        y = target_value(row, target)
        if y is None:
            continue
        split = row.get("split") if row.get("split") in counts else "train"
        counts[split]["n"] += 1
        counts[split]["pos"] += int(y)
    return counts


def update(w, feats, y, lr):
    p = sigmoid(dot(w, feats))
    err = p - y
    for i, x in feats:
        w[i] -= lr * (err * x + L2 * w[i])


def auc(points):
    if not points:
        return None
    points = sorted(points)
    pos = 0
    neg = 0
    rank_sum = 0.0
    for rank, (_, y) in enumerate(points, 1):
        if y == 1:
            pos += 1
            rank_sum += rank
        else:
            neg += 1
    if pos == 0 or neg == 0:
        return None
    return (rank_sum - pos * (pos + 1) / 2.0) / float(pos * neg)


def empty_metric_acc():
    return {"n": 0, "pos": 0, "loss": 0.0, "brier": 0.0, "correct": 0, "tp": 0, "fp": 0, "fn": 0, "points": []}


def add_metric(acc, y, p):
    p = min(max(p, 1e-8), 1.0 - 1e-8)
    pred = 1 if p >= 0.5 else 0
    acc["n"] += 1
    acc["pos"] += int(y)
    acc["loss"] += -(y * math.log(p) + (1 - y) * math.log(1 - p))
    acc["brier"] += (p - y) ** 2
    acc["correct"] += int(pred == y)
    acc["tp"] += int(pred == 1 and y == 1)
    acc["fp"] += int(pred == 1 and y == 0)
    acc["fn"] += int(pred == 0 and y == 1)
    acc["points"].append((p, int(y)))


def finish_metric(acc):
    n = acc["n"]
    if n == 0:
        return {"n": 0}
    precision = acc["tp"] / float(acc["tp"] + acc["fp"]) if (acc["tp"] + acc["fp"]) else None
    recall = acc["tp"] / float(acc["tp"] + acc["fn"]) if (acc["tp"] + acc["fn"]) else None
    if precision is not None and recall is not None and precision + recall > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = None
    return {
        "n": n,
        "positive_rate": acc["pos"] / float(n),
        "logloss": acc["loss"] / float(n),
        "brier": acc["brier"] / float(n),
        "accuracy_at_0_5": acc["correct"] / float(n),
        "precision_at_0_5": precision,
        "recall_at_0_5": recall,
        "f1_at_0_5": f1,
        "auc": auc(acc["points"]),
    }


def eval_constant(target, train_positive_rate):
    acc = empty_metric_acc()
    for row in iter_rows():
        if row.get("split") != "test":
            continue
        y = target_value(row, target)
        if y is None:
            continue
        add_metric(acc, y, train_positive_rate)
    return finish_metric(acc)


def evaluate(w, target):
    acc = empty_metric_acc()
    by_source = defaultdict(empty_metric_acc)
    bins = [{"n": 0, "pos": 0, "p_sum": 0.0} for _ in range(10)]
    for row in iter_rows():
        if row.get("split") != "test":
            continue
        y = target_value(row, target)
        if y is None:
            continue
        p = sigmoid(dot(w, feature_vector(row)))
        add_metric(acc, y, p)
        add_metric(by_source[row.get("source") or "unknown"], y, p)
        b = min(9, max(0, int(p * 10.0)))
        bins[b]["n"] += 1
        bins[b]["pos"] += int(y)
        bins[b]["p_sum"] += p
    reliability = []
    for i, b in enumerate(bins):
        reliability.append(
            {
                "bin": i,
                "n": b["n"],
                "mean_predicted": b["p_sum"] / float(b["n"]) if b["n"] else None,
                "observed_rate": b["pos"] / float(b["n"]) if b["n"] else None,
            }
        )
    return {
        "overall": finish_metric(acc),
        "by_source": {source: finish_metric(v) for source, v in sorted(by_source.items())},
        "reliability_bins": reliability,
    }


def train_target(target):
    counts = target_counts(target)
    train_n = counts["train"]["n"]
    train_pos = counts["train"]["pos"]
    if train_n == 0:
        raise SystemExit("no training rows for target %s" % target)
    train_rate = train_pos / float(train_n)
    w = [0.0] * DIM
    epoch_stats = []
    for epoch in range(EPOCHS):
        n = 0
        pos = 0
        for row in iter_rows():
            if row.get("split") != "train":
                continue
            y = target_value(row, target)
            if y is None:
                continue
            update(w, feature_vector(row, collect=(target == "detection" and epoch == 0)), y, LR / math.sqrt(epoch + 1.0))
            n += 1
            pos += int(y)
        epoch_stats.append({"epoch": epoch + 1, "n_train": n, "positive_rate": pos / float(n) if n else None})
        print("stage4", target, "epoch", epoch + 1, "n", n, "pos_rate", epoch_stats[-1]["positive_rate"], datetime.now().isoformat(timespec="seconds"), flush=True)
    metrics = evaluate(w, target)
    constant = eval_constant(target, train_rate)
    return {
        "target": target,
        "counts": counts,
        "train_stats": epoch_stats,
        "train_positive_rate": train_rate,
        "metrics": metrics,
        "constant_baseline_test": constant,
        "weights": w,
    }


def write_model(model):
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input": str(LABELS),
        "dim": DIM,
        "epochs": EPOCHS,
        "lr": LR,
        "l2": L2,
        "target": model["target"],
        "counts": model["counts"],
        "train_stats": model["train_stats"],
        "metrics": model["metrics"],
        "constant_baseline_test": model["constant_baseline_test"],
        "weights": model["weights"],
    }
    path = MODELS / ("%s_logistic_model.json" % model["target"])
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_feature_dictionary():
    rows = []
    for idx, names in sorted(HASH_FEATURE_NAMES.items()):
        for name, count in names.most_common(5):
            rows.append({"feature_index": idx, "feature_name": name, "training_count": count})
    with (MODELS / "feature_hash_dictionary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["feature_index", "feature_name", "training_count"])
        writer.writeheader()
        writer.writerows(rows)


def write_predictions(models):
    PRED.mkdir(parents=True, exist_ok=True)
    pred_path = PRED / "site_year_analyte_enhanced_predictions.csv.gz"
    top_candidates = []
    fieldnames = [
        "label_uid", "split", "source", "station_id", "country", "state_region", "lat", "lon",
        "sample_year", "matrix", "analyte_name", "n_records", "n_with_value_ng_l",
        "target_detected", "target_exceed_4ngL", "target_exceed_10ngL", "target_exceed_70ngL",
        "p_detection", "p_exceedance_4ngL", "p_exceedance_10ngL", "p_exceedance_70ngL",
    ]
    with gzip.open(str(pred_path), "wt", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in iter_rows():
            feats = feature_vector(row)
            probs = {}
            for target, model in models.items():
                probs[target] = sigmoid(dot(model["weights"], feats))
            out = {
                "label_uid": row.get("label_uid"),
                "split": row.get("split"),
                "source": row.get("source"),
                "station_id": row.get("station_id"),
                "country": row.get("country"),
                "state_region": row.get("state_region"),
                "lat": row.get("lat"),
                "lon": row.get("lon"),
                "sample_year": row.get("sample_year"),
                "matrix": row.get("matrix"),
                "analyte_name": row.get("analyte_name"),
                "n_records": row.get("n_records"),
                "n_with_value_ng_l": row.get("n_with_value_ng_l"),
                "target_detected": row.get("target_detected"),
                "target_exceed_4ngL": row.get("target_exceed_4ngL"),
                "target_exceed_10ngL": row.get("target_exceed_10ngL"),
                "target_exceed_70ngL": row.get("target_exceed_70ngL"),
                "p_detection": probs.get("detection"),
                "p_exceedance_4ngL": probs.get("exceedance_4ngL"),
                "p_exceedance_10ngL": probs.get("exceedance_10ngL"),
                "p_exceedance_70ngL": probs.get("exceedance_70ngL"),
            }
            writer.writerow({k: safe_text(out.get(k, "")) for k in fieldnames})
            score = probs.get("exceedance_4ngL", 0.0)
            if len(top_candidates) < 1000:
                top_candidates.append((score, out))
                top_candidates.sort(key=lambda x: x[0])
            elif score > top_candidates[0][0]:
                top_candidates[0] = (score, out)
                top_candidates.sort(key=lambda x: x[0])

    top_path = PRED / "top_site_year_analyte_screening_candidates.csv"
    with top_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for _, row in sorted(top_candidates, key=lambda x: x[0], reverse=True):
            writer.writerow({k: safe_text(row.get(k, "")) for k in fieldnames})
    return {"prediction_table": str(pred_path), "top_candidates": str(top_path)}


def main():
    if not LABELS.exists():
        raise SystemExit("missing Stage3 labels: %s" % LABELS)
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    targets = ["detection", "exceedance_4ngL", "exceedance_10ngL", "exceedance_70ngL"]
    trained = {}
    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input": str(LABELS),
        "dim": DIM,
        "epochs": EPOCHS,
        "targets": {},
    }
    for target in targets:
        model = train_target(target)
        trained[target] = model
        write_model(model)
        summary["targets"][target] = {
            "counts": model["counts"],
            "train_stats": model["train_stats"],
            "train_positive_rate": model["train_positive_rate"],
            "metrics": model["metrics"],
            "constant_baseline_test": model["constant_baseline_test"],
        }
    write_feature_dictionary()
    summary["outputs"] = write_predictions(trained)
    (REPORTS / "enhanced_training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (REPORTS / "stage4_train_enhanced.done").write_text(datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
