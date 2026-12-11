"""Benchmark figures shared by the dashboard and experiment reports."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import CLASSES
from .models import REG, CLS

COLORS = {"Healthy": "#197450", "Warning": "#AD6C0D", "Critical": "#B53F47"}
BLUE = "#173951"
TEAL = "#087F88"


def canvas(title, xlabel, ylabel):
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.13)
    return fig, ax


def distribution(frame, kind):
    if kind == "Health classes":
        fig, ax = canvas("Health labels across complete trajectories", "Actual health", "Observations")
        ax.bar(CLASSES, frame.health.value_counts().reindex(CLASSES), color=list(COLORS.values()))
    else:
        life = kind == "Engine lifetime"
        values = frame.groupby("engine_id").cycle.max() if life else frame.RUL
        fig, ax = canvas(kind, "Operating cycles", "Engines" if life else "Observations")
        ax.hist(values, bins=28, color=TEAL, edgecolor="white")
    return fig


def sensor_plot(frame, sensor):
    fig, ax = canvas(f"Engine {frame.engine_id.iat[0]} · {sensor}", "Observed cycle", "Sensor reading (dataset units)")
    ax.plot(frame.cycle, frame[sensor], lw=1, color=TEAL)
    return fig


def regression_plot(pred, name, residual=False):
    values = pred["regression/" + name]
    if residual:
        fig, ax = canvas(name + " · holdout residuals", "Predicted minus actual RUL (cycles)", "Observations")
        ax.hist(values - pred.RUL, bins=40, color=TEAL)
        ax.axvline(0, color=BLUE, linestyle="--")
    else:
        fig, ax = canvas(name + " · held-out engines", "Actual RUL (cycles)", "Predicted RUL (cycles)")
        ax.hexbin(pred.RUL, values, gridsize=42, mincnt=1, cmap="Blues", bins="log")
        ax.plot([0, pred.RUL.max()], [0, pred.RUL.max()], "--", color=TEAL, label="Perfect prediction")
        ax.legend()
    return fig


def comparison(metrics, task, measure):
    rows = metrics[metrics.task == task]
    fig, ax = canvas("Held-out model comparison", measure.replace("_", " "), "Model")
    ax.barh(rows.model, rows[measure], color=TEAL)
    ax.invert_yaxis()
    return fig


def confusion(details, name, normalized=True):
    key = "normalized" if normalized else "counts"
    values = np.array(details["classification/" + name][key])
    fig, ax = canvas(name + " · held-out health classes", "Predicted class", "Actual class")
    ax.grid(False)
    ax.imshow(values, cmap="Blues", vmin=0, vmax=1 if normalized else values.max())
    ax.set_xticks(range(3), CLASSES)
    ax.set_yticks(range(3), CLASSES)
    for (i,j), value in np.ndenumerate(values):
        ax.text(j,i, format(value, ".1%" if normalized else "d"), ha="center", va="center",
                color="white" if value > values.max()/2 else BLUE)
    return fig


def roc(metrics, details):
    fig, ax = canvas("Critical versus other observations", "False positive rate", "True positive rate")
    for name in CLS:
        curve = details["binary/" + name]
        auc = metrics[(metrics.task == "binary") & (metrics.model == name)].auc.iat[0]
        ax.plot(curve["fpr"], curve["tpr"], label=f"{name} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], "--", color="gray")
    ax.legend(fontsize=8)
    return fig


def importance(frame):
    frame = frame.nlargest(10, "importance").sort_values("importance")
    fig, ax = canvas("Random Forest · ten largest global importances", "Share of impurity reduction", "Feature")
    ax.barh(frame.index, frame.importance, color=TEAL)
    return fig


def health_history(part, name="Logistic Regression"):
    fig, ax = canvas(f"Engine {part.engine_id.iat[0]} · retrospective health", "Operating cycle", "Health")
    levels = {c: i for i, c in enumerate(CLASSES)}
    for column, label, color, style in [("health","Actual",BLUE,"-"), ("classification/" + name,"Predicted",TEAL,"--")]:
        ax.step(part.cycle, part[column].map(levels), where="post", label=label, color=color, linestyle=style)
    ax.set_yticks(range(3), CLASSES)
    ax.legend()
    return fig


def all_figures(frame, predictions, metrics, details, importances):
    for kind in ["Engine lifetime", "Remaining useful life", "Health classes"]:
        yield kind, distribution(frame, kind)
    sample = predictions[predictions.engine_id == predictions.engine_id.iat[0]]
    yield "Sensor degradation", sensor_plot(frame[frame.engine_id == sample.engine_id.iat[0]], "s11")
    yield "Engine health", health_history(sample)
    for name in REG:
        yield name + " estimates", regression_plot(predictions, name)
        yield name + " residuals", regression_plot(predictions, name, True)
    for name in CLS:
        yield name + " confusion", confusion(details, name)
    for task, fields in [("regression", ["mae", "mse", "rmse", "r2"]), ("classification", ["accuracy", "macro_f1", "critical_recall"])]:
        for field in fields:
            yield field, comparison(metrics, task, field)
    yield "Binary ROC", roc(metrics, details)
    yield "Feature importance", importance(importances)
