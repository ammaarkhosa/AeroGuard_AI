"""Run the full, fixed PHM08 experiment and publish a complete new artifact directory."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
from uuid import uuid4
from time import perf_counter
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, mean_squared_error
from sklearn.model_selection import GridSearchCV, cross_val_predict
from threadpoolctl import threadpool_limits

from aeroguard.data import (FEATURES, ROOT, SETTINGS, TRAIN_HASH, digest, health,
                           load_benchmark, partition, tuning_sample)
from aeroguard.evaluation import binary, binary_rates, classification, positive_scores, regression
from aeroguard.models import CLS, REG, filename, pipeline


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=lambda v: v.item()), encoding="utf-8")


def search_model(task, estimator, grid, sample, folds, target):
    score = "neg_root_mean_squared_error" if task == "regression" else "f1_macro"
    params = {"model__" + k: v for k, v in grid.items()}
    search = GridSearchCV(pipeline(estimator), params, scoring=score, cv=folds, refit=False,
                          n_jobs=1, error_score="raise", return_train_score=False)
    start = perf_counter()
    search.fit(sample[FEATURES], sample[target])
    seconds = perf_counter() - start
    rows = pd.DataFrame(search.cv_results_)
    best = rows.iloc[search.best_index_]
    summary = dict(cv_mean=abs(best.mean_test_score), cv_std=best.std_test_score, search_s=seconds)
    return pipeline(estimator).set_params(**search.best_params_), search.best_params_, rows, summary


def execute(out):
    if out.exists():
        raise FileExistsError(f"{out.name} exists. Use --output with a new directory.")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Inherit the project folder's access permissions when publishing the fitted run.
    stage = out.with_name(f"{out.name}-incomplete-{uuid4().hex}")
    stage.mkdir()
    frame = load_benchmark()
    train, test = partition(frame)
    sample, folds = tuning_sample(train)
    print("Grouped split:", len(train), "training rows;", len(test), "held out", flush=True)
    split = {key: dict(engines=sorted(part.engine_id.unique().tolist()), rows=len(part),
                       classes=part.health.value_counts().to_dict()) for key, part in [("train", train), ("test", test)]}
    split["sample_indices"] = sample.index.tolist()
    split["validation_indices"] = [sample.iloc[b].index.tolist() for _, b in folds]
    save_json(stage / "split.json", split)
    train[FEATURES].describe(percentiles=[.05, .5, .95]).to_csv(stage / "training-ranges.csv")
    train.iloc[[0]][FEATURES].to_csv(stage / "example.csv", index=False)
    life = frame.groupby("engine_id").cycle.max()
    eda = dict(rows=len(frame), engines=len(life), lifetime=life.describe().to_dict(),
               rul=frame.RUL.describe().to_dict(), health=frame.health.value_counts().to_dict())
    save_json(stage / "eda.json", eda)
    metrics, details, cv_rows, class_errors, thresholds = [], {}, [], [], []
    predictions = test[["engine_id", "cycle", "RUL", "health", "critical"]].copy()
    for task, specs, target in [("regression", REG, "RUL"), ("classification", CLS, "health")]:
        for name, (estimator, grid) in specs.items():
            print("Tuning", task, name, flush=True)
            model, params, cv, summary = search_model(task, estimator, grid, sample, folds, target)
            cv_rows.append(cv.assign(task=task, model=name))
            for variant in ([task, "binary"] if task == "classification" else [task]):
                current = "critical" if variant == "binary" else target
                if variant == "binary":
                    model = pipeline(estimator).set_params(**params)
                    if name == "Random Forest":
                        scores = cross_val_predict(model, sample[FEATURES], sample.critical, cv=folds,
                                                   method="predict_proba", n_jobs=1)[:, 1]
                        for cutoff in [0.1, 0.3, 0.5]:
                            thresholds.append(dict(threshold=cutoff, **binary_rates(sample.critical, scores >= cutoff)))
                print("Fitting", variant, name, flush=True)
                start = perf_counter()
                model.fit(train[FEATURES], train[current])
                fit_s = perf_counter() - start
                start = perf_counter()
                pred = model.predict(test[FEATURES])
                predict_s = perf_counter() - start
                key = f"{variant}/{name}"
                predictions[key] = pred
                row = dict(task=variant, model=name, fit_s=fit_s, predict_s=predict_s,
                           parameters=json.dumps(params), **(summary if variant != "binary" else {}))
                if variant == "binary":
                    scores = positive_scores(model, test[FEATURES])
                    predictions[f"score/{name}"] = scores
                    scores_summary, details[key] = binary(test.critical, pred, scores)
                    row.update(scores_summary)
                elif variant == "regression":
                    row.update(regression(test.RUL, pred))
                    row["train_rmse"] = np.sqrt(mean_squared_error(train.RUL, model.predict(train[FEATURES])))
                    for label in test.health.unique():
                        mask = test.health == label
                        error = pred[mask] - test.RUL[mask]
                        class_errors.append(dict(model=name, health=label, mae=abs(error).mean(),
                                                 bias=error.mean(), overestimate_fraction=(error > 0).mean()))
                else:
                    scores_summary, details[key] = classification(test.health, pred)
                    row.update(scores_summary)
                    row["train_f1"] = f1_score(train.health, model.predict(train[FEATURES]), average="macro")
                if name == "Random Forest" and variant == "regression":
                    pd.Series(model[-1].feature_importances_, index=FEATURES, name="importance").to_csv(stage / "importance.csv")
                    normal = model.named_steps["condition"]
                    centers = pd.DataFrame(normal.setting_scaler_.inverse_transform(normal.centers_.cluster_centers_), columns=SETTINGS)
                    centers["count"] = normal.counts_
                    centers["max_scaled_distance"] = normal.radius_
                    centers.to_csv(stage / "conditions.csv", index=False)
                model_path = stage / filename(variant, name)
                joblib.dump(model, model_path, compress=3)
                reloaded = joblib.load(model_path).predict(test[FEATURES].iloc[:8])
                if variant == "regression":
                    np.testing.assert_allclose(reloaded, pred[:8], rtol=1e-10, atol=1e-10)
                else:
                    np.testing.assert_array_equal(reloaded, pred[:8])
                metrics.append(row)
    for name in ["Random Forest", "Logistic Regression"]:
        details[f"RF agreement/{name}"] = np.mean(health(predictions["regression/Random Forest"]) == predictions[f"classification/{name}"])
    details["baseline_rul"] = regression(test.RUL, np.full(len(test), train.RUL.mean()))
    details["baseline_class"], _ = classification(test.health, np.repeat(train.health.mode().iat[0], len(test)))
    pd.DataFrame(metrics).to_csv(stage / "metrics.csv", index=False)
    save_json(stage / "metrics.json", metrics)
    save_json(stage / "details.json", details)
    pd.DataFrame(class_errors).to_csv(stage / "class-errors.csv", index=False)
    pd.DataFrame(thresholds).to_csv(stage / "validation-thresholds.csv", index=False)
    pd.concat(cv_rows, ignore_index=True).to_csv(stage / "grid-scores.csv", index=False)
    predictions.to_csv(stage / "holdout.csv.gz", index=False)
    packages = ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl", "streamlit", "matplotlib"]
    metadata = dict(format=1, mode="full", date=datetime.now(timezone.utc).isoformat(), dataset_sha256=TRAIN_HASH,
                    features=FEATURES, python=platform.python_version(), platform=platform.platform(),
                    processor=platform.processor(), logical_cpus=os.cpu_count(), versions={p: version(p) for p in packages},
                    files={p.name: digest(p) for p in stage.iterdir()})
    save_json(stage / "manifest.json", metadata)
    stage.rename(out)
    print("Complete:", out.name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    with threadpool_limits(limits=1):
        execute(parser.parse_args().output.resolve())
