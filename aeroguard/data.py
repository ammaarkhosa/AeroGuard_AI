"""PHM08 schema, complete-trajectory targets and group-safe experiment design."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "train.txt"
TRAIN_HASH = "14792b7ec05e3b1e23e2943f4709bb326242b3c9d11dda0b8b686c7a3b7ed27f"
SETTINGS = ["setting1", "setting2", "setting3"]
ALL_SENSORS = [f"s{i}" for i in range(1, 22)]
SENSORS = [s for s in ALL_SENSORS if s not in {"s1", "s5", "s18", "s19"}]
COLUMNS = ["engine_id", "cycle", *SETTINGS, *ALL_SENSORS]
FEATURES = ["cycle", *SETTINGS, *SENSORS]
CLASSES = ["Healthy", "Warning", "Critical"]


def digest(path):
    with Path(path).open("rb") as stream:
        value = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def validate_numbers(frame):
    if frame.empty:
        raise ValueError("At least one observation is required.")
    numeric = frame.apply(pd.to_numeric, errors="coerce")
    invalid = ~np.isfinite(numeric.to_numpy(dtype=float))
    if invalid.any():
        row, col = np.argwhere(invalid)[0]
        raise ValueError(f"Data row {row + 1}, {frame.columns[col]} requires a finite number.")
    for col in ("engine_id", "cycle"):
        if col in numeric:
            values = numeric[col]
            bad = (values < 1) | (values % 1 != 0) | (values > 2**53 - 1)
            if bad.any():
                raise ValueError(f"Data row {np.flatnonzero(bad)[0] + 1}, {col} requires a positive integer.")
            numeric[col] = values.astype("int64")
    return numeric


def read_trajectories(path):
    frame = pd.read_csv(path, sep=r"\s+", header=None)
    if frame.shape[1] != len(COLUMNS):
        raise ValueError("Expected 26 whitespace-separated numeric columns.")
    frame.columns = COLUMNS
    frame = validate_numbers(frame).sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    expected = frame.groupby("engine_id").cumcount() + 1
    if not frame.cycle.equals(expected):
        raise ValueError("Each trajectory must start at cycle 1 and have unique consecutive cycles.")
    return frame


def health(rul):
    return np.select([np.asarray(rul) <= 30, np.asarray(rul) <= 100], ["Critical", "Warning"], default="Healthy")


def load_benchmark(path=RAW):
    if digest(path) != TRAIN_HASH:
        raise ValueError("Unrecognized PHM08 training file. Run python -m scripts.download_data.")
    frame = read_trajectories(path)
    last = frame.groupby("engine_id").cycle.transform("max")
    frame["RUL"] = last - frame.cycle
    frame["health"] = health(frame.RUL)
    frame["critical"] = (frame.health == "Critical").astype("int64")
    life = frame.groupby("engine_id").cycle.max()
    if (len(frame), len(life), life.min(), life.max()) != (45918, 218, 128, 357):
        raise ValueError("Unexpected PHM08 population.")
    return frame


def partition(frame):
    train, test = train_test_split(sorted(frame.engine_id.unique()), test_size=0.2, random_state=42)
    return frame[frame.engine_id.isin(train)], frame[frame.engine_id.isin(test)]


def tuning_sample(train):
    sample = train.sample(n=8000, random_state=42)
    folds = list(GroupKFold(5).split(sample, groups=sample.engine_id))
    for a, b in folds:
        left, right = sample.iloc[a], sample.iloc[b]
        if set(left.engine_id) & set(right.engine_id) or any(set(side.health) != set(CLASSES) for side in (left, right)):
            raise ValueError("Invalid tuning fold.")
    return sample, folds
