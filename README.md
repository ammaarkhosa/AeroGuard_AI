# AeroGuard AI

AeroGuard AI estimates remaining useful life (RUL) and classifies engine health from simulated turbofan observations. Its Streamlit dashboard connects each displayed estimate to a fitted scikit-learn pipeline. It supports retrospective fleet snapshots, sensor diagnostics and offline inference on manually entered or uploaded observations.

Simulated benchmark; educational prototype only. Not approved for aircraft operation or maintenance decisions.

## Measured performance

The full experiment uses 174 training engines and 44 held-out engines from NASA's PHM08 run-to-failure training member. The 9,498 held-out observations produce the following results. Each row pairs corresponding model families. Critical recall is from the three-class task. AUC is from a separately fitted binary Critical detector.

| RUL / health models | RUL MAE, cycles | RUL RMSE, cycles | Health accuracy | Macro F1 | Critical recall | Binary AUC |
|---|---:|---:|---:|---:|---:|---:|
| Linear / logistic | 31.20 | 38.40 | .798 | .797 | .921 | .987 |
| Decision tree | 29.38 | 37.26 | .741 | .751 | .867 | .974 |
| Random forest | 27.45 | 35.27 | .812 | .809 | .880 | .986 |
| SVR / SVC | 27.04 | 35.10 | .802 | .800 | .904 | .983 |
| Nearest neighbors | 27.98 | 36.71 | .816 | .805 | .795 | .983 |

SVR gave the lowest RMSE. Logistic regression detected the largest fraction of Critical observations. Nearest neighbors achieved the highest overall accuracy while missing more Critical observations. The dashboard defaults to Random Forest for RUL and logistic regression for health. Downloaded predictions include both the raw RUL and the zero-floored display value.

## Install and run

Use 64-bit Python 3.12. The reference environment uses Python 3.12.10 and Windows 10 x64. Internet access is needed to install dependencies and retrieve the NASA file on first setup. Run commands from the project directory. Train once before launching. Fetch the data for historical pages. Manual and batch inference work offline with the fitted artifacts.

**Windows**

```bat
.\setup.bat
.\.venv\Scripts\python -m scripts.download_data
.\.venv\Scripts\python -m scripts.train
.\run.bat
```

**macOS or Linux**

```sh
sh setup.sh
.venv/bin/python -m scripts.download_data
.venv/bin/python -m scripts.train
sh run.sh
```

Open the local URL printed by Streamlit. The server binds to loopback. Training includes the full 200-tree forests and serial support-vector searches, so allow time for the CPU-intensive steps. To repeat an experiment without replacing a fitted run, use `python -m scripts.train --output artifacts-repeat` from the environment.

![Fleet overview on the held-out benchmark](docs/assets/fleet-overview.png)

## Dashboard walkthrough

1. **Fleet Overview** opens at 60% of each held-out engine's completed trajectory. Filter the sortable priority table or move to a fixed cycle. The endpoint snapshot has actual RUL zero by construction.
2. **Engine Diagnostics** shows sensor and predicted RUL histories up to the selected observed cycle. The optional actual overlay uses known complete-trajectory labels.
3. **Predict / Batch** accepts a demo observation, 21 manual feature values, or a CSV. Choose any fitted RUL and health models. The downloadable template gives the exact headers. A batch may include engine_id for reference or all 26 original columns. Maximum 10,000 rows and 5 MB. Validation errors identify invalid rows without returning partial predictions.
4. **Model Comparison** shows train, grouped CV and holdout scores, prediction times, residuals, confusion matrices, global forest importances, binary ROC and validation threshold trade-offs.
5. **Dataset & Methodology** explains the pipeline and plots verified distributions and sensor histories.
6. **About / Project Guide** displays reproducibility commands, artifact provenance and library versions.

## Data and architecture

The NASA PHM 2008 Challenge archive contains 218 complete training trajectories and unlabeled truncated challenge trajectories. Training labels use uncapped RUL = final cycle − current cycle. Health is Critical at 0–30 cycles, Warning at 31–100 and Healthy above 100. All evaluations use whole engines held out from the complete training trajectories. [NASA dataset](https://data.nasa.gov/dataset/phm-2008-challenge) · [Provenance](docs/DATA_PROVENANCE.md)

`aeroguard/data.py` owns schema validation, labels and engine splits. The reproducible training pipeline selects 21 features, learns six operating regimes from training settings, standardizes sensors within each regime, scales the result and fits a model. Each search uses five engine-grouped folds on the same 8,000 training observations. Fifteen complete pipelines, prediction records, fold scores and a checksum manifest are generated locally. The dashboard calls `aeroguard/inference.py` to validate observations and load trusted models. [Experiment design](docs/ARCHITECTURE.md)

## Verification

With the environment activated, run:

```sh
python -m pip check
python -m compileall -q app.py aeroguard scripts tests
python -m pytest -q
python -m scripts.verify_runtime --health
```

Source-only CI runs fixture tests. Full integration tests additionally require the verified training file and model artifacts. Set `AEROGUARD_FULL_TEST=1` to make missing inputs an error for release verification. Model artifacts use joblib and must come from a trusted local training run or trusted distribution.

## Limitations and future work

Each prediction uses one observation. Earlier sensor history is available for diagnostics but does not enter the models. Threshold classes can change at adjacent RUL values, and nearby cycles from a single engine are correlated. Simulated degradation and one held-out population limit generalization. A next study could compare repeated engine-wise splits and past-only trend features. No project code license has been granted. Third-party packages retain their own licenses. [scikit-learn](https://scikit-learn.org/) · [Streamlit](https://streamlit.io/)

Full aggregate scores, selected parameters and timings are in [the measured results](docs/results.csv).
