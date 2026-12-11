# Experiment design

**Data source.** Each row represents one operating cycle in the PHM08 simulated turbofan benchmark. Three settings affect the sensor readings. Only complete training trajectories can supply retrospective ground truth. [NASA dataset](https://data.nasa.gov/dataset/phm-2008-challenge)

**Targets.** Within a complete engine trajectory, subtract the observed cycle from the final cycle to find uncapped remaining useful life. RUL at the final cycle is zero. Critical includes 0–30 cycles, Warning includes 31–100, and Healthy starts at 101. Binary Critical is 1.

**Partition.** Complete trajectories → sorted unique engine IDs → shuffled 80/20 split with seed 42. The training partition supplies a fixed random sample of 8,000 rows. GroupKFold assigns whole sampled engines to five folds. Fit each candidate on four folds and score it on the fifth. Refit selected models on all training rows, then evaluate the same 44 unseen engines.

**Features.** Use cycle, three settings and 17 sensors. The fixed benchmark schema excludes s1, s5, s18 and s19. Engine ID, total life and labels stay outside the feature matrix. Each observation stands alone. Uploaded trajectories never receive retrospective labels.

**Operating conditions.** The benchmark has six operating regimes. This implementation estimates their centers from training settings. In each fit, standardize the settings, cluster them with KMeans (six centers, ten initializations, seed 42), then standardize each sensor using its regime's population mean and standard deviation. Replace scales below 1e-8 with 1. Apply a final StandardScaler to all 21 columns. A new observation uses the nearest fitted center. Distances beyond that regime's largest training distance flag extrapolation. This is a geometric check, without calibrated error bounds.

| Model family | RUL estimate | Independent health estimate |
|---|---|---|
| Linear / logistic | Least squares estimates a weighted sum of the features. | Multinomial logistic regression learns one linear score per class. |
| Decision tree | Recursive splits estimate a mean in each terminal leaf. | Splits form leaves with class votes. |
| Random forest | Average 200 randomized regression trees. | Combine the class distributions from 200 randomized trees. |
| RBF support vector | SVR penalizes errors beyond an epsilon tube around the prediction. | SVC finds separating margins in a kernel feature space. |
| Nearest neighbors | Average RUL in a neighborhood of similar standardized observations. | Neighbors vote for a health class, with the selected distance weighting. |

**Evaluation.** Grids maximize negative RMSE or macro F1 on identical folds. Supported classifiers weight classes inversely by their frequencies. Binary models reuse the three-class selections and have separate fitted weights. The binary ROC uses probabilities where available and signed margins for SVC. Random Forest threshold illustrations use out-of-fold training predictions. Default model decisions remain fixed for final evaluation.

**Limits.** Adjacent cycles are correlated. A large row count overstates the number of independent engines. One held-out population and simulated wear constrain generalization. Classification thresholds introduce abrupt changes near boundaries. Global feature importance can reflect correlated inputs. Model estimates cannot establish operational readiness.
