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

## Implementation

The revised analysis used a stratified 70/30 split (seed 197), a training-only
StandardScaler, a 64-unit ReLU hidden layer and a logistic output. The estimator was
reconstructed from the fixed settings before bootstrap resampling. Training AUROC and
test Brier score were checked against the archived analysis. The deployed forward pass
was compared with scikit-learn on all 1,071 input rows. Model reconstruction and
software checks do not constitute independent clinical validation.

`mlp.json` contains weights, biases and aggregate input parameters. Each prediction
uses the same feature order and training means and scales. For four features,
`predictor.py` evaluates all 16 subsets relative to one reference vector of training
medians. The contributions sum to the difference from that reference on the
positive-class probability scale. No study spreadsheet is required.
