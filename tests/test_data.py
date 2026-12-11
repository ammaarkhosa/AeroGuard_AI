import numpy as np
import pytest
from aeroguard.data import (FEATURES, health, load_benchmark, partition, read_trajectories,
                           tuning_sample)


def test_boundaries_and_whitelist():
    assert list(health([0, 30, 31, 100, 101])) == ["Critical", "Critical", "Warning", "Warning", "Healthy"]
    assert len(set(FEATURES)) == 21
    assert not ({"engine_id","RUL","health","critical","lifetime","s1","s5","s18","s19"} & set(FEATURES))


@pytest.mark.parametrize("issue", ["duplicate", "gap", "fraction", "negative", "missing", "width"])
def test_invalid_raw(tmp_path, fixture_data, issue):
    data = fixture_data.copy()
    if issue == "duplicate":
        data.iloc[1] = data.iloc[0]
    elif issue == "gap":
        data = data.drop(index=1)
    elif issue == "fraction":
        data["engine_id"] = 1.5
    elif issue == "negative":
        data.loc[0,"cycle"] = -1
    elif issue == "missing":
        data.loc[0,"s4"] = np.inf
    else:
        data = data.drop(columns="s21")
    path = tmp_path / "invalid.txt"
    data.to_csv(path, sep=" ", header=False, index=False)
    with pytest.raises(ValueError):
        read_trajectories(path)


@pytest.mark.full
def test_official_population_and_split():
    frame = load_benchmark()
    assert frame.health.value_counts().to_dict() == {"Healthy":23900, "Warning":15260, "Critical":6758}
    assert (frame.groupby("engine_id").tail(1).RUL == 0).all()
    assert (frame.RUL == frame.groupby("engine_id").cycle.transform("max") - frame.cycle).all()
    train, test = partition(frame)
    assert (len(train), len(test), train.engine_id.nunique(), test.engine_id.nunique()) == (36420,9498,174,44)
    assert set(train.engine_id).isdisjoint(test.engine_id)
    assert partition(frame)[0].index.equals(train.index)
    sample, folds = tuning_sample(train)
    assert len(sample) == 8000 and len(folds) == 5
    assert sample.index.equals(tuning_sample(train)[0].index)
    for a,b in folds:
        assert set(sample.iloc[a].engine_id).isdisjoint(sample.iloc[b].engine_id)
