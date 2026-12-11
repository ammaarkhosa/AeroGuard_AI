import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import LinearRegression

from aeroguard.data import FEATURES, SETTINGS, SENSORS
from aeroguard.models import pipeline


def test_fitted_statistics_and_inference_isolation(fixture_data):
    X = fixture_data[FEATURES].copy()
    X["s2"] = 5.0
    model = pipeline(LinearRegression()).fit(X.iloc[:90], np.arange(90))
    condition = model.named_steps["condition"]
    np.testing.assert_allclose(condition.setting_scaler_.mean_, X.iloc[:90][SETTINGS].mean())
    for g in range(6):
        members = X.iloc[:90].iloc[condition.centers_.labels_ == g]
        np.testing.assert_allclose(condition.means_[g], members[SENSORS].mean(), atol=1e-12)
    assert (condition.scales_[:, 0] == 1).all()
    np.testing.assert_allclose(model.named_steps["scale"].mean_, condition.transform(X.iloc[:90]).mean(axis=0), atol=1e-12)
    before = model.predict(X.iloc[[1]])
    later = X.iloc[90:].copy()
    later[SETTINGS] += 1e6
    assert condition.outside_training_settings(later).all()
    model.predict(later)
    np.testing.assert_array_equal(before, model.predict(X.iloc[[1]]))
    assert condition.counts_.sum() == 90
    assert not hasattr(clone(model)[0], "means_")
    with pytest.raises(ValueError):
        model.predict(X.assign(RUL=0))
