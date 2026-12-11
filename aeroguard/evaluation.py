"""Score predictions on the held-out benchmark and preserve units and class order."""
import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             mean_absolute_error, mean_squared_error, precision_score, recall_score,
                             r2_score, roc_auc_score, roc_curve)

from .data import CLASSES


def regression(actual, predicted):
    mse = mean_squared_error(actual, predicted)
    return dict(mae=mean_absolute_error(actual, predicted), mse=mse, rmse=np.sqrt(mse),
                r2=r2_score(actual, predicted), bias=np.mean(predicted - actual))


def classification(actual, predicted):
    report = classification_report(actual, predicted, labels=CLASSES, output_dict=True, zero_division=0)
    matrix = confusion_matrix(actual, predicted, labels=CLASSES)
    macro = report["macro avg"]
    summary = dict(accuracy=accuracy_score(actual, predicted), macro_precision=macro["precision"],
                   macro_recall=macro["recall"], macro_f1=macro["f1-score"],
                   critical_precision=report["Critical"]["precision"], critical_recall=report["Critical"]["recall"],
                   missed_critical=int(matrix[2, :2].sum()))
    details = dict(per_class={c: report[c] for c in CLASSES}, labels=CLASSES, counts=matrix.tolist(),
                   normalized=(matrix / matrix.sum(axis=1, keepdims=True)).tolist())
    return summary, details


def binary_rates(actual, predicted):
    return dict(precision=precision_score(actual, predicted, zero_division=0),
                recall=recall_score(actual, predicted, zero_division=0), f1=f1_score(actual, predicted, zero_division=0))


def positive_scores(model, X):
    if list(model.classes_) != [0, 1]:
        raise ValueError("Critical must be the positive class 1.")
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def binary(actual, predicted, scores):
    fpr, tpr, _ = roc_curve(actual, scores)
    return {**binary_rates(actual, predicted), "auc": roc_auc_score(actual, scores)}, dict(fpr=fpr.tolist(), tpr=tpr.tolist())
