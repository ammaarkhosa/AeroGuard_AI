import numpy as np
import pytest
from aeroguard.data import FEATURES
from aeroguard.inference import manifest, parse_csv


def test_csv_schemas(fixture_data):
    for columns in [FEATURES, ["engine_id", *FEATURES], fixture_data.columns.tolist()]:
        frame = fixture_data[columns[::-1]]
        result = parse_csv(frame.to_csv(index=False).encode())
        np.testing.assert_allclose(result[FEATURES], frame[FEATURES])


@pytest.mark.parametrize("issue", ["duplicate_header", "missing", "target", "nan", "infinite", "text", "short", "repeat", "size", "empty", "partial_raw", "wide_row"])
def test_invalid_upload(fixture_data, issue):
    frame = fixture_data.iloc[:4][FEATURES].copy()
    if issue == "duplicate_header":
        frame.columns = [*FEATURES[:-1], FEATURES[0]]
    elif issue == "missing":
        frame = frame.drop(columns="cycle")
    elif issue == "target":
        frame["RUL"] = 20
    elif issue in {"nan", "infinite", "text"}:
        frame["s2"] = frame.s2.astype(object)
        frame.loc[2,"s2"] = {"nan":np.nan,"infinite":np.inf,"text":"abc"}[issue]
    elif issue == "repeat":
        frame["engine_id"] = 1
        frame.loc[1,"cycle"] = 1
    elif issue == "partial_raw":
        frame["s1"] = 50
    payload = frame.to_csv(index=False).encode()
    if issue == "size":
        payload = b"x" * 5_000_001
    elif issue == "empty":
        payload = b""
    elif issue == "short":
        payload += b"1,2\n"
    elif issue == "wide_row":
        payload += b"1," * 25
    with pytest.raises(ValueError, match="row 3" if issue in {"nan","infinite","text"} else None):
        parse_csv(payload)


def test_missing_artifacts(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        manifest(tmp_path)
