# Prostate cancer research demonstration

Run `streamlit run APP.py` after installing `requirements.txt`. Use synthetic values only.
Run `python -m unittest -v` for prediction and Streamlit regression tests.

## What the calculator shows

The Chinese and English views show the general MLP's high-risk flag and a
single percentage for the positive class, a prostate cancer record in the study data.
The score is classified before rounding, with scores of at least 0.50 flagged.
This is a research classification. It cannot diagnose or exclude disease,
determine cancer grade or establish future risk.

The gray zone includes **both 4 and 10 ng/mL**. The app warns of uncertainty
there and separately flags tPSA above 10 ng/mL. Neither message changes the
model, score or classification. The [study](https://doi.org/10.1186/s12911-026-03623-w)
evaluated gray-zone classifiers separately by cross-validation. Its Table 3
does not supply a deployed subgroup model or an automatic high-risk rule above 10.
The streamlined interface omits the explanation plots from the original publication.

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
The tPSA and RBC fields use three decimals and CK and LDH use two, preserving
the precision of the archived inputs. No study spreadsheet is required to run the app.
