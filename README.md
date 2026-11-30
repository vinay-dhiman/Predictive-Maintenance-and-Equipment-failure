# Predictive Maintenance Notebook (`predictive_maintenance_&_equipment_failure.ipynb`)

A single, self-contained Jupyter notebook for **ML-01: Predictive Maintenance and Equipment Failure Prediction**
(UCI AI4I 2020 dataset). It covers preprocessing, a baseline, three classification models, class-imbalance handling,
evaluation (recall, F1, ROC-AUC) and a working prediction interface.

## Quick start
1. Put these two files in the same folder:
   - `predictive_maintenance.ipynb`
   - `ai4i2020.csv`
2. Install the requirements:
   ```bash
   pip install pandas numpy scikit-learn matplotlib joblib jupyter
   pip install ipywidgets      # optional, only for the interactive sliders in section 13
   ```
   Tested with scikit-learn 1.9, pandas 3.0, numpy 2.5. scikit-learn 1.2 or newer is required
   (`HistGradientBoostingClassifier` needs `class_weight`).
3. Open it with `jupyter notebook predictive_maintenance.ipynb` (or JupyterLab / VS Code) and choose **Run All**.
   Runtime is about 1-2 minutes on a CPU. The notebook is saved with outputs already included, so you can read the results
   without running anything.

## Notebook map
| Section | Content |
|---|---|
| 1 | Imports and config (fixed seed 42, so results are reproducible) |
| 2-3 | Load, inspect, EDA (class imbalance, failure rate by type, feature distributions) |
| 4 | Preprocessing, **leakage guard** (failure-mode flags and IDs dropped), physics-based feature engineering |
| 5 | Stratified 80/20 train/test split |
| 6-7 | Three models and **class-imbalance ablation** (no weighting vs. balanced weights, 5-fold CV on train) |
| 8 | Feature-engineering ablation (raw vs. engineered features) |
| 9 | Final evaluation: baseline + 3 models at default and tuned thresholds; ROC/PR curves; confusion matrices |
| 10-11 | Permutation importance and error analysis (which failures are missed, and why) |
| 12 | Saves `model.joblib` (compatible with `app.py`) |
| 13 | **Prediction interface**: `predict()` function, example scenarios, optional ipywidgets sliders |
| 14 | Summary, limitations, next steps |

## Method in brief
- **Models:** Logistic Regression, Random Forest, Gradient Boosting (`HistGradientBoostingClassifier`), compared against a majority-class baseline.
- **Imbalance (about 1:28):** stratified splits and CV, `balanced` class weights, and an F1-optimal decision threshold taken from
  out-of-fold training predictions. Accuracy is not used as a headline metric.
- **Selection:** best model by cross-validated F1; the test set is scored once at the end.
- **Engineered features:** temperature gap, mechanical power (torque × rad/s), wear × torque.

## Results (held-out test set: 2,000 rows, 68 failures)
| Model | Threshold | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Majority baseline | 0.50 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.92 (tuned) | 0.368 | 0.532 | 0.435 | 0.938 |
| Random Forest | 0.45 (tuned) | 0.824 | 0.949 | 0.882 | 0.977 |
| **Gradient Boosting (selected)** | **0.81 (tuned)** | **0.838** | **0.983** | **0.905** | **0.985** |

## Using the prediction interface (section 13)
```python
predict({"Type": "L", "Air temperature [K]": 302, "Process temperature [K]": 309.8,
         "Rotational speed [rpm]": 1320, "Torque [Nm]": 45, "Tool wear [min]": 60})
# -> {'failure_probability': 0.9967, 'risk': 'HIGH', 'alert': True,
#     'warnings': ['Poor heat dissipation (small temp gap + low speed)']}
```
Valid ranges: Type is L, M or H; air temp 290-310 K; process temp 300-320 K; speed 1000-3000 rpm; torque 1-90 Nm; tool wear 0-300 min.
Out-of-range input raises a `ValueError`.

## Limitations
- The dataset is **synthetic** with known failure rules, so real-plant performance will be lower.
- The test set has only 68 failures, so every metric carries roughly ±4-5 points of uncertainty.
- About 84 % recall is the practical ceiling: most missed failures are tool-wear failures that occur at random in the 200-240 min band.
- Pick the final alert threshold from real costs (missed failure vs. unnecessary inspection).
