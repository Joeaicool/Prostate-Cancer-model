# Prostate cancer research demonstration

Run `streamlit run APP.py` after installing `requirements.txt`. Use synthetic values only.
Run `python -m unittest -v` for prediction and Streamlit regression tests.

## What the calculator shows

The general multilayer perceptron (MLP) outputs the score of class 1, a prostate cancer record
in the study data. The threshold of 0.50 reproduces the study classification rule.
No individual risk, disease grade, future time horizon or treatment decision is established.
For tPSA from 4 through 10 ng/mL the interface displays an additional uncertainty warning.
The study context is described in [Liang et al.](https://doi.org/10.1186/s12911-026-03623-w).

The source extraction for the legacy field `CK_MB` selected creatine kinase (total CK).
The model retains the original numerical scale. The assay mapping and observation timing
require review. Do not use CK-MB values or apply this demonstration to patients.

## Model provenance

The active model is the author's saved March 23 MLP corresponding to the
Figure 6 SHAP analysis. All 385 weights and biases are exported unchanged.
This file was saved after bootstrap refitting. Table 2 and the ROC analysis
used predictions cached before that refit. Table 2 performance therefore
does not describe the deployed artifact.

The app applies the training-only StandardScaler from the stratified 70/30
split with seed 197 before the ReLU layer and logistic output. Predictions
were checked against the archived scikit-learn classifier on 1,071 rows.
The score changes for +0.1 and +1 ng/mL are direct differences in model
output, holding the other inputs fixed. The decision rule remains 0.50.

## Feature importance

The overall mean absolute SHAP values were verified locally against the
archived Figure 6 analysis using its weighted background. Only the four
summary values are included. For individual synthetic examples the
waterfall uses the training medians as one reference, with all 16 feature
subsets enumerated. This different background changes the explanation,
without changing the MLP score. No study spreadsheet is required.
