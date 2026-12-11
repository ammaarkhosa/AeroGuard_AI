"""AeroGuard AI benchmark explorer. Launch with streamlit run app.py."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from aeroguard import figures as fig
from aeroguard.data import CLASSES, FEATURES, RAW, ROOT, SENSORS, load_benchmark
from aeroguard.history import benchmark
from aeroguard.inference import load_model, manifest, parse_csv, predict
from aeroguard.models import CLS, REG

ART = ROOT / "artifacts"
DISCLAIMER = "Simulated benchmark; educational prototype only. Not approved for aircraft operation or maintenance decisions."
PAGES = ["Fleet Overview", "Engine Diagnostics", "Predict / Batch", "Model Comparison", "Dataset & Methodology", "About / Project Guide"]
st.set_page_config(page_title="AeroGuard AI", layout="wide", initial_sidebar_state="auto")
st.markdown("""
<style>
section[data-testid="stSidebar"] {background: #18364b; border-right: 1px solid #25485b}
section[data-testid="stSidebar"] :is(h1,p,label,small,button) {color: #edf5f7}
section[data-testid="stSidebar"] hr {border-color: #426174}
section[data-testid="stSidebar"] [role="radiogroup"] {gap: .45rem}
div[data-testid="stMainBlockContainer"] {padding-top: 3.4rem; padding-bottom: 2.5rem}
div[data-testid="stMetric"] {background: white; border: 1px solid #cedbe2;
  border-top: 3px solid #087d88; border-radius: 6px; padding: .75rem 1rem}
div[data-testid="stMetricValue"] {font-variant-numeric: tabular-nums}
.st-key-fleet_health [data-testid="stColumn"]:nth-child(2) [data-testid="stMetric"] {border-top-color: #b53f47}
.st-key-fleet_health [data-testid="stColumn"]:nth-child(3) [data-testid="stMetric"] {border-top-color: #ad6c0d}
.st-key-fleet_health [data-testid="stColumn"]:nth-child(4) [data-testid="stMetric"] {border-top-color: #197450}
h1, h2, h3 {letter-spacing: -.025em}
@media (max-width: 700px) {div[data-testid="stMetric"] {padding: .55rem .8rem}}
</style>
""", unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def dataset(stamp):
    return load_benchmark()


@st.cache_resource(show_spinner=False)
def fitted(task, name, stamp):
    return load_model(ART, task, name)


@st.cache_data(show_spinner=False)
def csv_file(path, stamp):
    return pd.read_csv(path)


def table(name):
    path = ART / name
    return csv_file(path, path.stat().st_mtime_ns)


def metadata(name):
    return json.loads((ART / name).read_text(encoding="utf-8"))


def models(reg="Random Forest", cls="Logistic Regression"):
    stamp = (ART / "manifest.json").stat().st_mtime_ns
    return fitted("regression", reg, stamp), fitted("classification", cls, stamp)


def estimate(rows, reg="Random Forest", cls="Logistic Regression"):
    return predict(rows, *models(reg, cls), reg, cls)


def historical():
    if not RAW.is_file():
        st.info("Historical trajectories require the NASA data. Run python -m scripts.download_data. Manual and batch predictions use the fitted artifacts.")
        st.stop()
    return dataset(RAW.stat().st_mtime_ns)


def plot(figure):
    st.pyplot(figure, use_container_width=True)
    plt.close(figure)


def download(frame, label, name):
    st.download_button(label, frame.to_csv(index=False).encode(), name, "text/csv", on_click="ignore")


def fleet():
    st.title("Fleet overview")
    st.caption("Retrospective snapshots · one observation per simulated engine")
    frame = historical()
    a, b = st.columns(2)
    partition = a.selectbox("Engine partition", ["Held-out engines", "Training engines"])
    split = metadata("split.json")["test" if partition == "Held-out engines" else "train"]
    part = frame[frame.engine_id.isin(split["engines"])]
    mode = b.selectbox("Snapshot", ["Trajectory progress", "Through cycle", "Final recorded cycle"])
    if mode == "Trajectory progress":
        progress = st.slider("Observed fraction of each completed life (%)", 1, 100, 60)
        limit = np.maximum(1, np.floor(part.groupby("engine_id").cycle.transform("max") * progress / 100))
        eligible = part[part.cycle <= limit]
        st.caption("Completed lifetime is used only to choose a retrospective display point.")
    elif mode == "Through cycle":
        cycle = st.slider("Latest observation through cycle", 1, int(part.cycle.max()), 100)
        eligible = part[part.cycle <= cycle]
    else:
        eligible = part
        st.info("Historical run-to-failure endpoints. Actual remaining life is zero for every engine here.")
    snap = eligible.groupby("engine_id", sort=True).tail(1)
    result = estimate(snap[["engine_id", *FEATURES]])
    result["actual_RUL"] = snap.RUL
    result["actual_health"] = snap.health
    cols = st.container(key="fleet_health").columns(4)
    cols[0].metric("Engines", len(snap))
    for col, name in zip(cols[1:], reversed(CLASSES)):
        col.metric(f"Predicted {name}", int((result.predicted_health == name).sum()))
    st.caption(f"{len(part):,} observations in partition · {len(eligible):,} available through snapshot · RF RUL and logistic health estimates")
    choices = st.multiselect("Predicted health filter", CLASSES, default=CLASSES)
    priority = result[result.predicted_health.isin(choices)].copy()
    priority["priority"] = priority.predicted_health.map({"Critical": 1, "Warning": 2, "Healthy": 3})
    priority = priority.sort_values(["priority", "predicted_rul_cycles"]).drop(columns="priority")
    fields = ["engine_id", "cycle", "predicted_health", "predicted_rul_cycles", "actual_health", "actual_RUL", "disagreement"]
    st.subheader("Review priority")
    if priority.empty:
        st.info("No engines match the selected health filter.")
    styled = priority[fields].style.map(lambda label: f"color: {fig.COLORS[label]}; font-weight: bold",
                                        subset=["predicted_health", "actual_health"])
    st.dataframe(styled, hide_index=True, use_container_width=True)
    download(priority, "Download snapshot CSV", "fleet-snapshot.csv")


def diagnostics():
    st.title("Engine diagnostics")
    st.caption("Inspect the measurements available at a selected cycle.")
    data = historical()
    ids = metadata("split.json")["test"]["engines"]
    a, b = st.columns(2)
    engine = a.selectbox("Held-out engine", ids)
    engine_data = data[data.engine_id == engine]
    last = int(engine_data.cycle.max())
    cycle = b.slider("Observed cycle", 1, last, min(100, last))
    part = engine_data[engine_data.cycle <= cycle]
    result = estimate(part[FEATURES])
    row = result.iloc[-1]
    a, b, c = st.columns(3)
    a.metric("Estimated RUL", f"{row.predicted_rul_cycles:.1f} cycles")
    b.metric("Predicted health", row.predicted_health)
    c.metric("RUL-derived health", row.rul_derived_health)
    st.caption("The estimates disagree." if row.disagreement else "Both estimates give the same health class.")
    sensor = st.selectbox("Sensor channel", SENSORS, index=SENSORS.index("s11"))
    plot(fig.sensor_plot(part, sensor))
    series = result.set_index("cycle")[["predicted_rul_cycles"]].rename(columns={"predicted_rul_cycles":"Estimated RUL"})
    if st.checkbox("Show retrospective actual RUL", value=False):
        series["Actual RUL"] = part.set_index("cycle").RUL
    st.line_chart(series, x_label="Observed cycle", y_label="RUL (cycles)")
    st.caption("Display RUL has a zero floor. Global forest importance describes model splits across training observations and cannot identify the cause of wear on an individual engine.")


def prediction():
    st.title("Predict / batch")
    st.caption("Estimate remaining cycles and health for observations in PHM08 dataset units.")
    a, b = st.columns(2)
    reg = a.selectbox("RUL model", list(REG), index=2)
    cls = b.selectbox("Health model", list(CLS))
    source = st.radio("Observation source", ["Demo", "Manual", "CSV upload"], horizontal=True)
    example = table("example.csv")
    if source == "Demo":
        if RAW.exists():
            data = historical()
            engine = st.selectbox("Demo engine", metadata("split.json")["test"]["engines"])
            part = data[data.engine_id == engine]
            cycle = st.slider("Demo cycle", 1, int(part.cycle.max()), 80)
            inputs = part.loc[part.cycle == cycle, ["engine_id", *FEATURES]]
        else:
            inputs = example
        st.dataframe(inputs, hide_index=True)
    elif source == "Manual":
        ranges = pd.read_csv(ART / "training-ranges.csv", index_col=0)
        with st.expander("Observation inputs", expanded=True):
            cols = st.columns(3)
            values = {}
            for i, name in enumerate(FEATURES):
                unit = "cycles" if name == "cycle" else "dataset units"
                hint = f"Training 5th–95th percentile: {ranges.at['5%',name]:.5g} to {ranges.at['95%',name]:.5g} {unit}."
                values[name] = cols[i % 3].number_input(name, value=float(example.iloc[0][name]), format="%.5f", help=hint)
        inputs = pd.DataFrame([values])
    else:
        st.write("Supply the 21 named feature columns, optionally engine_id, or the complete original 26 named columns. Columns may be reordered. Maximum 10,000 rows and 5 MB.")
        download(example, "Download CSV template", "phm08-template.csv")
        upload = st.file_uploader("Observation CSV", type=["csv"])
        if upload is None:
            return
        inputs = parse_csv(upload.getvalue())
    if st.button("Calculate predictions", type="primary"):
        outputs = estimate(inputs, reg, cls)
        if outputs.outside_training_settings.any():
            st.warning("Some settings fall outside the maximum distance observed in their training condition. Accuracy for those observations is unknown.")
        st.caption("Predicted RUL is shown with a zero floor. The download also includes the raw estimate. Disagreement compares the independent classifier with the RUL-derived class.")
        if len(outputs) == 1:
            row = outputs.iloc[0]
            a, b, c = st.columns(3)
            a.metric("Estimated RUL", f"{row.predicted_rul_cycles:.1f} cycles")
            b.metric("Independent health", row.predicted_health)
            c.metric("RUL-derived health", row.rul_derived_health)
            st.write(row.simulated_review)
        if outputs.disagreement.any():
            st.info(f"{outputs.disagreement.sum()} observation(s) have different independent and RUL-derived health estimates.")
        st.dataframe(outputs, hide_index=True, use_container_width=True)
        download(outputs, "Download predictions CSV", "aeroguard-predictions.csv")


def comparison():
    st.title("Model comparison")
    metrics = table("metrics.csv")
    pred = table("holdout.csv.gz")
    details = metadata("details.json")
    st.caption(f"Final evaluation · {pred.engine_id.nunique()} unseen engines · {len(pred):,} observations")
    tabs = st.tabs(["Regression", "Three-class health", "Binary Critical"])
    for tab, task in zip(tabs, ["regression", "classification", "binary"]):
        with tab:
            rows = metrics[metrics.task == task].dropna(axis=1, how="all").drop(columns="task")
            st.dataframe(rows, hide_index=True, use_container_width=True)
            st.caption("Fit seconds cover the full training partition. Predict seconds cover one holdout batch. CV mean and spread use the five grouped tuning folds.")
            if task == "regression":
                field = st.selectbox("Regression comparison metric", ["rmse", "mae", "mse", "r2"])
                plot(fig.comparison(metrics, task, field))
                name = st.selectbox("Regressor diagnostics", list(REG), index=2)
                view = st.radio("Regression diagnostic", ["Actual vs predicted", "Residuals", "Feature importance"], horizontal=True)
                if view == "Feature importance":
                    plot(fig.importance(pd.read_csv(ART / "importance.csv", index_col=0)))
                else:
                    plot(fig.regression_plot(pred, name, view == "Residuals"))
                st.dataframe(table("class-errors.csv").query("model == @name"), hide_index=True)
                st.caption(f"Training-mean baseline holdout RMSE: {details['baseline_rul']['rmse']:.2f} cycles. Bias is predicted minus actual. Positive Critical bias means near-failure overestimation.")
            elif task == "classification":
                field = st.selectbox("Classification comparison metric", ["macro_f1", "accuracy", "critical_recall", "predict_s"])
                plot(fig.comparison(metrics, task, field))
                name = st.selectbox("Classifier diagnostics", list(CLS))
                plot(fig.confusion(details, name, st.checkbox("Row-normalize confusion counts", True)))
                st.dataframe(pd.DataFrame(details["classification/" + name]["per_class"]).T)
                engine = st.selectbox("Health trajectory", pred.engine_id.unique())
                plot(fig.health_history(pred[pred.engine_id == engine], name))
                st.caption(f"Majority accuracy {details['baseline_class']['accuracy']:.3f}. RF-derived health agrees with RF classification on {details['RF agreement/Random Forest']:.1%}, and with logistic classification on {details['RF agreement/Logistic Regression']:.1%}.")
                best = rows.loc[rows.critical_recall.idxmax()]
                fast = rows.loc[rows.predict_s.idxmin()]
                st.write(f"{best.model} detected {best.critical_recall:.1%} of Critical rows. {fast.model} had the shortest measured prediction time ({fast.predict_s:.3f} s).")
            else:
                plot(fig.roc(metrics, details))
                st.subheader("Validation threshold trade-off")
                st.dataframe(table("validation-thresholds.csv"), hide_index=True)
                st.caption("Random Forest out-of-fold scores on 8,000 training observations. Default binary decisions are retained. SVC uses a signed margin with boundary zero.")
            prior = benchmark(task)
            fields = [key.removeprefix("prior_") for key in prior.columns if key.startswith("prior_")]
            st.subheader("Historical report and this experiment")
            st.dataframe(prior.merge(rows[["model", *fields]], on="model"), hide_index=True)
            st.caption("Prior columns show the historical benchmark. Fold-local condition clustering, sampled row order and library versions can affect measured results.")


def methodology():
    st.title("Dataset & methodology")
    st.markdown((ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8").split("\n",1)[1])
    if (ART / "eda.json").exists():
        eda = metadata("eda.json")
        st.caption(f"Verified benchmark · {eda['engines']} engines · {eda['rows']:,} observations")
        st.dataframe(table("conditions.csv"), hide_index=True)
    data = historical()
    kind = st.selectbox("Distribution", ["Engine lifetime", "Remaining useful life", "Health classes"])
    plot(fig.distribution(data, kind))
    plot(fig.sensor_plot(data[data.engine_id == data.engine_id.iat[0]], st.selectbox("Historical sensor", SENSORS)))


def guide():
    st.title("About / project guide")
    st.write("Aircraft Engine Remaining Useful Life Prediction and Health Classification Using Machine Learning")
    st.write("Explore one simulated fleet snapshot, inspect an engine at an earlier cycle, then compare independent health and RUL estimates for a single observation or CSV.")
    st.code("python -m scripts.download_data\npython -m scripts.train\npython -m pytest -q\npython -m streamlit run app.py")
    st.markdown("[NASA PHM 2008 Challenge](https://data.nasa.gov/dataset/phm-2008-challenge)")
    if (ART / "manifest.json").exists():
        info = manifest(ART)
        st.write(f"Artifact format {info['format']} · Python {info['python']} · full experiment {info['date']}")
        st.code(info["dataset_sha256"])
        st.json(info["versions"], expanded=False)
    st.caption("See the README and experiment design for setup, model definitions and limitations.")


st.sidebar.title("AeroGuard AI")
st.sidebar.caption("Engine health laboratory")
page = st.sidebar.radio("Workspace", PAGES)
st.sidebar.divider()
st.sidebar.caption("NASA PHM 2008 Challenge")
st.caption(DISCLAIMER)
try:
    if page in PAGES[:4]:
        manifest(ART)
    [fleet, diagnostics, prediction, comparison, methodology, guide][PAGES.index(page)]()
except (ValueError, OSError, KeyError, UnicodeError) as exc:
    st.error(str(exc))
