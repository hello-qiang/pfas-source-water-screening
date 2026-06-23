#!/usr/bin/env python3
import csv
import gzip
import hashlib
import json
import math
import os
import random
from datetime import datetime
from pathlib import Path


BASE = Path(os.environ.get("BASE", str(Path.home() / "PFAS_Global_Risk_Atlas_data")))
IN_PATH = BASE / "processed" / "occurrence" / "standardized_occurrence.csv.gz"
MODELS = BASE / "models" / "baseline"
REPORTS = BASE / "reports"

DIM = int(os.environ.get("PFAS_BASELINE_DIM", "512"))
EPOCHS = int(os.environ.get("PFAS_BASELINE_EPOCHS", "3"))
LR = float(os.environ.get("PFAS_BASELINE_LR", "0.05"))
L2 = float(os.environ.get("PFAS_BASELINE_L2", "0.00001"))


def ffloat(x):
    try:
        if x is None or x == "":
            return None
        y = float(x)
        if math.isfinite(y):
            return y
    except Exception:
        return None
    return None


def sigmoid(z):
    if z < -35:
        return 0.0
    if z > 35:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def hidx(text):
    h = hashlib.md5(text.encode("utf-8", "replace")).hexdigest()
    return 8 + (int(h[:8], 16) % (DIM - 8))


def features(row):
    feats = [(0, 1.0)]
    lat = ffloat(row.get("lat"))
    lon = ffloat(row.get("lon"))
    year = ffloat(row.get("sample_year"))
    loq = ffloat(row.get("loq_ng_l"))
    if lat is not None:
        feats.append((1, max(-1.0, min(1.0, lat / 90.0))))
    if lon is not None:
        feats.append((2, max(-1.0, min(1.0, lon / 180.0))))
    if year is not None:
        feats.append((3, max(-2.0, min(2.0, (year - 2010.0) / 20.0))))
    if loq is not None and loq > 0:
        feats.append((4, math.log10(loq + 1.0) / 4.0))
    if row.get("lat") and row.get("lon"):
        feats.append((5, 1.0))
    if row.get("value_ng_l"):
        feats.append((6, 1.0))
    if row.get("censoring_flag") == "1":
        feats.append((7, 1.0))
    for key in ("source", "analyte_name", "casrn", "matrix", "country", "state_region"):
        val = row.get(key, "")
        if val:
            feats.append((hidx(key + "=" + val.lower()[:80]), 1.0))
    return feats


def split_key(row):
    key = row.get("station_id") or row.get("source_record_id") or row.get("record_uid")
    h = int(hashlib.sha1(key.encode("utf-8", "replace")).hexdigest()[:8], 16)
    return "test" if h % 5 == 0 else "train"


def dot(w, feats):
    return sum(w[i] * x for i, x in feats)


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
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def eval_model(w, target):
    n = 0
    pos = 0
    loss = 0.0
    brier = 0.0
    correct = 0
    points = []
    with gzip.open(str(IN_PATH), "rt", encoding="utf-8", errors="replace", newline="") as f:
        for row in csv.DictReader(f):
            if split_key(row) != "test":
                continue
            y = target(row)
            if y is None:
                continue
            feats = features(row)
            p = sigmoid(dot(w, feats))
            p = min(max(p, 1e-8), 1.0 - 1e-8)
            n += 1
            pos += int(y)
            loss += -(y * math.log(p) + (1 - y) * math.log(1 - p))
            brier += (p - y) ** 2
            correct += int((p >= 0.5) == bool(y))
            points.append((p, int(y)))
    if n == 0:
        return {"n_test": 0}
    return {
        "n_test": n,
        "positive_rate": pos / float(n),
        "logloss": loss / float(n),
        "brier": brier / float(n),
        "accuracy_at_0_5": correct / float(n),
        "auc": auc(points),
    }


def target_detect(row):
    value = ffloat(row.get("value_ng_l"))
    if row.get("censoring_flag") == "1":
        return 0
    if value is None:
        return None
    return 1 if value > 0 else 0


def target_exceed_4(row):
    value = ffloat(row.get("value_ng_l"))
    if value is None:
        return None
    return 1 if value >= 4.0 else 0


def train(target):
    w = [0.0] * DIM
    stats = []
    for epoch in range(EPOCHS):
        n = 0
        pos = 0
        with gzip.open(str(IN_PATH), "rt", encoding="utf-8", errors="replace", newline="") as f:
            for row in csv.DictReader(f):
                if split_key(row) != "train":
                    continue
                y = target(row)
                if y is None:
                    continue
                update(w, features(row), y, LR / math.sqrt(epoch + 1.0))
                n += 1
                pos += int(y)
        stats.append({"epoch": epoch + 1, "n_train": n, "positive_rate": pos / float(n) if n else None})
    return w, stats


def write_model(path, weights, train_stats, metrics):
    payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "input": str(IN_PATH),
        "dim": DIM,
        "epochs": EPOCHS,
        "lr": LR,
        "l2": L2,
        "train_stats": train_stats,
        "metrics": metrics,
        "weights": weights,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    random.seed(20260609)
    if not IN_PATH.exists():
        raise SystemExit("missing standardized occurrence: %s" % IN_PATH)

    det_w, det_stats = train(target_detect)
    det_metrics = eval_model(det_w, target_detect)
    write_model(MODELS / "logistic_detection_model.json", det_w, det_stats, det_metrics)

    exc_w, exc_stats = train(target_exceed_4)
    exc_metrics = eval_model(exc_w, target_exceed_4)
    write_model(MODELS / "logistic_exceedance_4ngL_model.json", exc_w, exc_stats, exc_metrics)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "detection": {"train": det_stats, "test": det_metrics},
        "exceedance_4ngL": {"train": exc_stats, "test": exc_metrics},
    }
    (REPORTS / "baseline_training_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (REPORTS / "stage2_train_baseline.done").write_text(datetime.now().isoformat(timespec="seconds") + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
