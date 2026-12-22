# Hengzhou prostate research calculator

This bilingual application is a **research demonstration for synthetic inputs only**.
Use `streamlit run APP.py` after installing `requirements.txt`. Run
`python -m unittest -v` for synthetic regression tests.

## Interpreting the result

High and low are relative study groups. The percentage estimates the probability of
the positive **record label** used in the archive. The source query can include
screening, benign tumors, past history and postoperative records. Histology and
follow-up times are unverified. The output cannot establish personal cancer risk,
diagnosis, grade, prognosis or treatment. It must not be used to rule out disease.

Enter four simulated values from the same initial visit. The CK-MB label follows
the paper's terminology for the training column `CK_MB`. The archived hospital
query uses creatine kinase terms without an explicit MB designation. The label
change does not alter the original measurements, scale or weights. Confirm the
laboratory test code and unit before interpreting this field. All fields must be
present and within the development ranges.

## Research update

This update follows the four inputs and MLP architecture in
[Liang et al.](https://doi.org/10.1186/s12911-026-03623-w). It uses a new fit,
calibration and classification threshold. The published performance and figures
describe earlier analyses.

The original split was retained. The update excluded ambiguous identity links
and required tPSA at the initial recorded BPH visit. Later laboratory measurements
were excluded. Missing values in the other three fields during development were
imputed with fitting-fold medians. Standardization was performed inside each fold.
The network uses a 64-unit ReLU hidden layer, alpha 0.0001, seed 197 and Adam.

Calibration was evaluated with stratified five-fold outer and five-fold inner
cross-validation in the eligible development subset. The inner out-of-fold
predictions fit a logistic recalibration of the log odds. Cross-fitted Brier
error improved slightly. The final mapping uses all outer out-of-fold scores.

The threshold maximizes Youden's J on the mapped development out-of-fold
scores. The implementation compares unrounded scores with the locked value in
`index_mlp.json` using an inclusive comparison. The cutoff is approximately
8.99%. It is exploratory and has no established clinical action. tPSA values
from 4 through 10 ng/mL receive a caution due to sparse positive labels.
The tPSA bands affect the text only.

The historical test data had already been examined in the original research.
There is no independent external validation. No study spreadsheet, patient
records, fitted Python objects or per-record predictions are required to run
the calculator.
