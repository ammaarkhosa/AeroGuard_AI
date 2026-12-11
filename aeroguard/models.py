"""The experiment grids are fixed before inspecting holdout predictions."""
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .preprocessing import ConditionNormalizer

TREE = {"max_depth": [5, 8, 12], "min_samples_leaf": [10, 50]}
KNN = {"n_neighbors": [15, 31, 61], "weights": ["uniform", "distance"]}
BALANCED = {"random_state": 42, "class_weight": "balanced"}
REG = {
    "Linear Regression": (LinearRegression(), {}),
    "Decision Tree": (DecisionTreeRegressor(random_state=42), TREE),
    "Random Forest": (RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=2),
                      {"max_features": ["sqrt", 0.5, 1.0], "min_samples_leaf": [5, 20]}),
    "SVR": (SVR(kernel="rbf", gamma="scale", cache_size=256), {"C": [10, 100, 300], "epsilon": [1, 5]}),
    "KNN": (KNeighborsRegressor(n_jobs=1), KNN),
}
CLS = {
    "Logistic Regression": (LogisticRegression(solver="lbfgs", max_iter=3000, **BALANCED),
                            {"C": [0.01, 0.03, 0.1, 1, 10, 100]}),
    "Decision Tree": (DecisionTreeClassifier(**BALANCED), TREE),
    "Random Forest": (RandomForestClassifier(n_estimators=200, n_jobs=2, **BALANCED),
                      {"max_features": ["sqrt", 0.5], "min_samples_leaf": [5, 20, 50]}),
    "SVC": (SVC(kernel="rbf", probability=False, cache_size=256, **BALANCED),
            {"C": [0.3, 1, 10], "gamma": ["scale", 0.01]}),
    "KNN": (KNeighborsClassifier(n_jobs=1), KNN),
}


def pipeline(estimator):
    from sklearn.base import clone
    return Pipeline([("condition", ConditionNormalizer()), ("scale", StandardScaler()),
                     ("model", clone(estimator))])


def filename(task, name):
    return f"{task}-{name.lower().replace(' ', '-')}.joblib"
