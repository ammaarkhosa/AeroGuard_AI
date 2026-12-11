import json
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_squared_error, roc_auc_score
from sklearn.model_selection import ParameterGrid

from aeroguard.data import CLASSES, FEATURES, ROOT, digest, load_benchmark, partition, tuning_sample
from aeroguard.evaluation import positive_scores
from aeroguard.inference import load_model, manifest, parse_csv, predict
from aeroguard.models import REG, CLS, filename

ART = ROOT / "artifacts"


def test_model_grids():
    for name, (estimator, grid) in [*REG.items(), *CLS.items()]:
        assert len(list(ParameterGrid(grid))) == (1 if name == "Linear Regression" else 6)
        if name == "Random Forest":
            assert estimator.n_estimators == 200
    for name, (model, _) in CLS.items():
        if name != "KNN":
            assert model.class_weight == "balanced"


@pytest.mark.full
def test_complete_experiment_and_fold_record():
    info = manifest(ART)
    for name, checksum in info["files"].items():
        assert digest(ART / name) == checksum
    assert len(list(ART.glob("*.joblib"))) == 15
    scores = pd.read_csv(ART / "grid-scores.csv")
    assert len(scores) == 55 and scores.filter(regex=r"split\d_test_score").shape[1] == 5
    train, _ = partition(load_benchmark())
    sample, folds = tuning_sample(train)
    record = json.loads((ART / "split.json").read_text())
    assert record["sample_indices"] == sample.index.tolist()
    assert record["validation_indices"] == [sample.iloc[b].index.tolist() for _, b in folds]


@pytest.mark.full
@pytest.mark.parametrize("task,names", [("regression",REG),("classification",CLS),("binary",CLS)])
def test_reload_and_metrics(task, names):
    pred = pd.read_csv(ART / "holdout.csv.gz")
    metrics = pd.read_csv(ART / "metrics.csv")
    details = json.loads((ART / "details.json").read_text())
    _, holdout = partition(load_benchmark())
    pd.testing.assert_frame_equal(pred[["engine_id","cycle","RUL","health","critical"]], holdout[["engine_id","cycle","RUL","health","critical"]].reset_index(drop=True))
    X = holdout[FEATURES].iloc[::799]
    for name in names:
        model = load_model(ART, task, name)
        series = pred[f"{task}/{name}"]
        row = metrics[(metrics.task == task) & (metrics.model == name)].iloc[0]
        expected = series.iloc[::799]
        if task == "regression":
            np.testing.assert_allclose(model.predict(X), expected, atol=1e-8)
            assert row.rmse ** 2 == pytest.approx(mean_squared_error(pred.RUL, series))
            assert row.mse == pytest.approx(row.rmse ** 2)
        else:
            np.testing.assert_array_equal(model.predict(X), expected)
            if task == "classification":
                matrix = confusion_matrix(pred.health, series, labels=CLASSES)
                summary = details[f"{task}/{name}"]
                np.testing.assert_array_equal(matrix, summary["counts"])
                np.testing.assert_allclose(np.array(summary["normalized"]).sum(axis=1), 1)
                for i,c in enumerate(CLASSES):
                    assert summary["per_class"][c]["support"] == matrix[i].sum()
                assert row.accuracy == pytest.approx(accuracy_score(pred.health, series))
                assert row.macro_f1 == pytest.approx(f1_score(pred.health, series, average="macro"))
            else:
                scores = pred[f"score/{name}"]
                np.testing.assert_allclose(positive_scores(model,X), scores.iloc[::799], atol=1e-8)
                assert row.auc == pytest.approx(roc_auc_score(pred.critical, scores))
                if name == "SVC":
                    np.testing.assert_array_equal(series, scores > 0)


@pytest.mark.full
def test_offline_csv_single_and_batch():
    _, holdout = partition(load_benchmark())
    models = (load_model(ART,"regression","Linear Regression"), load_model(ART,"classification","Logistic Regression"))
    frame = holdout[["engine_id", *FEATURES]].iloc[::79]
    result = predict(parse_csv(frame.to_csv(index=False).encode()), *models, "Linear Regression", "Logistic Regression")
    np.testing.assert_allclose(result.predicted_rul_raw, models[0].predict(frame[FEATURES]), atol=1e-8)
    np.testing.assert_allclose(result.predicted_rul_cycles, result.predicted_rul_raw.clip(lower=0))
    assert "actual_RUL" not in result
    single = predict(frame.iloc[[0]], *models, "Linear Regression", "Logistic Regression")
    assert single.predicted_rul_cycles.iat[0] == pytest.approx(result.predicted_rul_cycles.iat[0])


@pytest.mark.full
def test_incompatible_and_corrupt_bundle(tmp_path):
    info = manifest(ART)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(info))
    (tmp_path / filename("regression","Random Forest")).write_bytes(b"invalid")
    with pytest.raises(ValueError, match="damaged"):
        load_model(tmp_path, "regression", "Random Forest")
    info["versions"]["scikit-learn"] = "0.0"
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="requires"):
        manifest(tmp_path)
