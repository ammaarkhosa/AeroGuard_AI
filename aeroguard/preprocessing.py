"""Estimate operating regimes and standardize sensors inside each fitted pipeline."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.utils.validation import check_is_fitted

from .data import FEATURES, SETTINGS, SENSORS, validate_numbers


class ConditionNormalizer(TransformerMixin, BaseEstimator):
    def _check(self, X):
        if list(X.columns) != FEATURES:
            raise ValueError("Expected exactly the ordered 21 PHM08 features.")
        return validate_numbers(X)

    def fit(self, X, y=None):
        X = self._check(X)
        self.setting_scaler_ = StandardScaler().fit(X[SETTINGS])
        settings = self.setting_scaler_.transform(X[SETTINGS])
        self.centers_ = KMeans(n_clusters=6, n_init=10, random_state=42).fit(settings)
        groups = self.centers_.labels_
        self.counts_ = np.bincount(groups, minlength=6)
        if not self.counts_.all():
            raise ValueError("Six distinct operating regimes are required for fitting.")
        sensors = X[SENSORS].to_numpy()
        self.means_ = np.stack([sensors[groups == g].mean(axis=0) for g in range(6)])
        scales = np.stack([sensors[groups == g].std(axis=0) for g in range(6)])
        self.scales_ = np.where(scales < 1e-8, 1.0, scales)
        distances = self.centers_.transform(settings).min(axis=1)
        self.radius_ = np.array([distances[groups == g].max() for g in range(6)])
        return self

    def _distances(self, X):
        check_is_fitted(self, "means_")
        return self.centers_.transform(self.setting_scaler_.transform(X[SETTINGS]))

    def outside_training_settings(self, X):
        distances = self._distances(self._check(X))
        groups = distances.argmin(axis=1)
        return distances.min(axis=1) > self.radius_[groups] + 1e-8

    def transform(self, X):
        X = self._check(X)
        groups = self._distances(X).argmin(axis=1)
        sensors = (X[SENSORS].to_numpy() - self.means_[groups]) / self.scales_[groups]
        return np.column_stack((X[["cycle", *SETTINGS]], sensors))
