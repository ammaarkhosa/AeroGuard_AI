"""Historical benchmark values from the reference experiment."""
import pandas as pd
from .models import REG, CLS


def benchmark(task):
    if task == "regression":
        return pd.DataFrame({"model": list(REG), "prior_rmse": [38.40,37.26,35.26,35.10,36.71],
                             "prior_r2": [.696,.714,.744,.746,.722]})
    if task == "binary":
        return pd.DataFrame({"model": list(CLS), "prior_precision": [.689,.668,.731,.698,.872],
                             "prior_recall": [.959,.936,.930,.952,.795], "prior_auc": [.987,.971,.986,.987,.983]})
    return pd.DataFrame({"model": list(CLS), "prior_accuracy": [.799,.769,.806,.801,.816],
                         "prior_macro_f1": [.798,.768,.804,.800,.805], "prior_critical_recall": [.923,.880,.891,.907,.795]})
