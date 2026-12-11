import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

from aeroguard.data import COLUMNS, ROOT, RAW


@pytest.fixture(scope="session", autouse=True)
def bounded_threads():
    with threadpool_limits(limits=1):
        yield


@pytest.fixture
def fixture_data():
    """Synthetic schema fixture. Never used to measure benchmark performance."""
    rng = np.random.RandomState(11)
    data = pd.DataFrame(rng.normal(size=(120, len(COLUMNS))), columns=COLUMNS)
    data["engine_id"] = np.repeat(np.arange(1, 11), 12)
    data["cycle"] = np.tile(np.arange(1, 13), 10)
    return data


def pytest_collection_modifyitems(config, items):
    if RAW.is_file() and (ROOT / "artifacts/manifest.json").is_file():
        return
    import os
    if os.environ.get("AEROGUARD_FULL_TEST") == "1":
        raise pytest.UsageError("Release verification requires the real benchmark and fitted artifacts.")
    for item in items:
        if "full" in item.keywords:
            item.add_marker(pytest.mark.skip(reason="Requires local PHM08 data and full artifacts."))
