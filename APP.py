"""Bilingual research demonstration for synthetic examples only."""
import numpy as np
import streamlit as st

from figure6_mlp import BOUNDS, CUTOFF, FEATURES, predict

st.set_page_config(page_title="前列腺癌研究模型 | Prostate cancer research", layout="centered")
st.markdown("""<style>
  .block-container {padding-top: 3.6rem; max-width: 51rem; padding-bottom: 2rem;}
  .eyebrow {font-size: .8rem; font-weight: 700; letter-spacing: .09em; color: #198582;}
  h1 {font-size: clamp(1.45rem, 4vw, 2rem) !important; padding-top: 0 !important;}
  .result {display: flex; align-items: center; justify-content: space-between;
           gap: .65rem 1.5rem; flex-wrap: wrap; border: 1px solid #91a9bc;
           border-left: 5px solid #466784; border-radius: .8rem; padding: 1.1rem 1.4rem;
           background: rgba(89, 138, 178, .07);}
  .result.flagged {border-color: #d06850; background: rgba(217, 89, 49, .09);}
  .result strong {font-weight: 700; font-size: clamp(1.25rem, 4vw, 1.7rem);}
  .result .estimate {display: flex; flex-direction: column; font-size: .93rem;}
  .result b {font-weight: 700; font-size: 2rem; line-height: 1.2; font-variant-numeric: tabular-nums;}
</style>""", unsafe_allow_html=True)

header, language = st.columns([3, 1], vertical_alignment="center")
zh = language.selectbox("Language", ["中文", "English"], label_visibility="collapsed") == "中文"


def tr(cn, en):
    return cn if zh else en


def load_example(psa):
    for name, v in zip(FEATURES, [psa, 108.0, 203.0, 4.39]):
        st.session_state[name] = v


def percent(p):
    """Avoid rounding across the classification boundary or implying certainty."""
    text = f"{p:.2%}"
    if text == "0.00%":
        return "&lt;0.01%"
    if text == "100.00%":
        return "&gt;99.99%"
    if p < CUTOFF and text == f"{CUTOFF:.2%}":
        return "&lt;" + text
    return text


if not any(k in st.session_state for k in FEATURES):
    load_example(2.0)

header.markdown('<div class="eyebrow">HENGZHOU &nbsp; / &nbsp; '
                + tr("仅限科研", "RESEARCH ONLY") + '</div>', unsafe_allow_html=True)
st.title(tr("前列腺增生人群的前列腺癌风险评估", "Prostate cancer risk in men with BPH"))
st.caption(tr(
    "仅用模拟数据。结果不能用于诊断、排除前列腺癌或判定肿瘤分级。",
    "Use synthetic values only. This model cannot diagnose, rule out or grade prostate cancer."))

st.write(tr("**模拟示例**", "**Examples**"))
with st.container(horizontal=True):
    for psa in (2.0, 6.0, 12.0, 80.0):
        st.button(f"tPSA = {psa:g}", on_click=load_example, args=(psa,), width="stretch")

st.caption(tr("修改数值后按回车更新结果。请填总 CK，勿填 CK-MB。",
              "Press Enter after editing. Enter total CK. Do not enter CK-MB."))
labels = ["tPSA (ng/mL)", tr("总 CK", "Total CK"), "LDH", "RBC"]
precision = {"tPSA": 3, "CK_MB": 2, "LDH": 2, "RBC": 3}
values = {}
for i, (key, label) in enumerate(zip(FEATURES, labels)):
    if i % 2 == 0:
        pair = st.columns(2)
    lo, hi = BOUNDS[key]
    values[key] = pair[i % 2].number_input(
        f"{label}  ({lo:g}–{hi:g})", key=key, value=None,
        step=(0.1, 1.0, 1.0, 0.01)[i], format=f"%.{precision[key]}f")

if any(x is None for x in values.values()):
    st.warning(tr("请填齐四项数值。", "Enter all four values."))
    st.stop()

# Keep the decision and the tPSA band consistent with the displayed input precision.
values = {k: round(v, precision[k]) for k, v in values.items()}
try:
    score = predict(values)
except ValueError:
    st.error(tr("数值超出研究范围，请检查各项括号内的范围。",
                "Check the study ranges shown next to the inputs."))
    st.stop()

# The tPSA band is a separate notice. Only the saved model determines the result.
psa = values["tPSA"]
if 4.0 <= psa <= 10.0:
    st.warning(tr("**tPSA 处于灰区（4–10 ng/mL）**。该范围内阳性样本很少，模型结果不确定。",
                  "**tPSA is in the gray zone (4–10 ng/mL).** Few positive cases make this result uncertain."))
elif psa > 10.0:
    st.warning(tr("**tPSA 升高，已超过灰区上限（10 ng/mL）。**",
                  "**tPSA is above the gray zone (>10 ng/mL).**"))

# Match the saved binary MLP's predict() in class order [0, 1]. A tie
# belongs to class 0. The analysis cutoff only affects display rounding.
flagged = np.argmax((1.0 - score, score)) == 1
verdict = (tr("模型提示高风险", "Model flags high risk") if flagged else
           tr("模型未提示高风险", "Model did not flag high risk"))
label = tr("前列腺癌预测概率", "Predicted probability of prostate cancer")
st.markdown(f"""
<div class="result{' flagged' if flagged else ''}" role="status" aria-live="polite">
  <strong>{verdict}</strong>
  <span class="estimate">{label}<b>{percent(score)}</b></span>
</div>
""", unsafe_allow_html=True)

st.caption(tr("检验项目及随访时间仍需核实。", "Assay mapping and follow-up timing require review.")
           + "  ·  [Liang et al. (2026)](https://doi.org/10.1186/s12911-026-03623-w)"
           + tr("  ·  图 6 存档模型", "  ·  Archived Figure 6 model"))
st.caption("Sheng Liang  ·  Hengzhou City People's Hospital, Guangxi, China")
