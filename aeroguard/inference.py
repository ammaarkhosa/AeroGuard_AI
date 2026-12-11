"""Validate observations and load only known, locally generated pipelines."""
import csv
from importlib.metadata import version
from io import StringIO
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

from .data import COLUMNS, FEATURES, TRAIN_HASH, digest, health, validate_numbers
from .models import REG, CLS, filename

MAX_ROWS = 10000
MAX_BYTES = 5_000_000


def observations(frame):
    if not frame.columns.is_unique:
        raise ValueError("Duplicate column names.")
    columns = set(frame.columns)
    valid = [set(FEATURES), set(FEATURES) | {"engine_id"}, set(COLUMNS)]
    if columns not in valid:
        missing = sorted(set(FEATURES) - columns)
        extra = sorted(columns - set(FEATURES) - {"engine_id"})
        raise ValueError(f"Expected the 21 features, optionally engine_id, or all 26 raw columns. Missing {missing}. Additional {extra}.")
    if len(frame) > MAX_ROWS:
        raise ValueError(f"The row limit is {MAX_ROWS}.")
    frame = validate_numbers(frame)
    if "engine_id" in frame and frame.duplicated(["engine_id", "cycle"]).any():
        row = np.flatnonzero(frame.duplicated(["engine_id", "cycle"]))[0] + 1
        raise ValueError(f"Data row {row} repeats an engine and cycle.")
    return frame


def parse_csv(payload):
    if len(payload) > MAX_BYTES:
        raise ValueError("CSV exceeds 5 MB.")
    reader = csv.reader(StringIO(payload.decode("utf-8-sig"), newline=""), strict=True)
    try:
        header = next(reader, [])
        if len(set(header)) != len(header):
            raise ValueError("Duplicate CSV header.")
        rows = []
        for row in reader:
            if len(row) != len(header):
                raise ValueError(f"CSV line {reader.line_num} has the wrong field count.")
            if len(rows) == MAX_ROWS:
                raise ValueError(f"The row limit is {MAX_ROWS}.")
            rows.append(row)
    except csv.Error as exc:
        raise ValueError(f"CSV line {reader.line_num}: {exc}") from exc
    return observations(pd.DataFrame(rows, columns=header))


def manifest(directory):
    path = Path(directory) / "manifest.json"
    if not path.exists():
        raise ValueError("Fitted artifacts are missing. Run python -m scripts.download_data then python -m scripts.train.")
    info = json.loads(path.read_text(encoding="utf-8"))
    if (info.get("format"), info.get("mode"), info.get("features"), info.get("dataset_sha256")) != (1, "full", FEATURES, TRAIN_HASH):
        raise ValueError("Incompatible artifact format. Rebuild with python -m scripts.train in a clean output directory.")
    if info["python"].split(".")[:2] != list(map(str, sys.version_info[:2])):
        raise ValueError(f"Use Python {info['python']} for these artifacts.")
    for package, required in info["versions"].items():
        if version(package) != required:
            raise ValueError(f"Artifact requires {package} {required}. Install the pinned requirements.")
    return info


def load_model(directory, task, name):
    if task not in {"regression", "classification", "binary"} or name not in (REG if task == "regression" else CLS):
        raise ValueError("Unknown model selection.")
    info = manifest(directory)
    file = filename(task, name)
    path = Path(directory) / file
    if not path.is_file() or digest(path) != info["files"].get(file):
        raise ValueError(f"Missing or damaged fitted model {file}. Restore the trusted release or retrain.")
    return joblib.load(path)


def predict(frame, regressor, classifier, reg_name, cls_name):
    frame = observations(frame)
    X = frame[FEATURES]
    raw = regressor.predict(X)
    result = frame[[c for c in ("engine_id", "cycle") if c in frame]].copy()
    result["predicted_rul_raw"] = raw
    result["predicted_rul_cycles"] = np.maximum(raw, 0)
    result["predicted_health"] = classifier.predict(X)
    result["rul_derived_health"] = health(raw)
    result["disagreement"] = result.predicted_health != result.rul_derived_health
    result["outside_training_settings"] = regressor.named_steps["condition"].outside_training_settings(X)
    result["simulated_review"] = result.predicted_health.map(
        {"Critical": "Urgent simulated review", "Warning": "Simulated inspection priority", "Healthy": "Routine review"})
    result["regressor"] = reg_name
    result["classifier"] = cls_name
    result["dataset_sha256"] = TRAIN_HASH
    return result
