"""Research calculator for simulated index-visit values only."""
import streamlit as st

from index_risk import BOUNDS, CUTOFF, FEATURES, high_risk, predict

st.set_page_config(page_title="前列腺癌研究 | Risk stratification", layout="centered")
st.markdown("""<style>
  .block-container {padding-top: 3.6rem; max-width: 51rem; padding-bottom: 2rem;}
  .eyebrow {font-size: .82rem; font-weight: 700; letter-spacing: .09em; color: #198582;}
  h1 {font-size: clamp(1.45rem, 4vw, 2rem) !important; padding-top: 0 !important;}
  .assessment {border-radius: .85rem; border: 1px solid #8daebc; border-left: 5px solid #397885;
               padding: 1rem 1.35rem; background: rgba(55, 141, 158, .065);}
  .assessment.above {border-color: #cc6844; background: rgba(211, 94, 40, .075);}
  .result-row {display: flex; align-items: center; justify-content: space-between;
               gap: .65rem 1.5rem; flex-wrap: wrap;}
  .result-row span {display: flex; flex-direction: column; font-size: .93rem;}
  .result-row strong, .result-row b {font-size: clamp(1.6rem, 4vw, 2rem); line-height: 1.3;
                                    font-weight: 700; font-variant-numeric: tabular-nums;}
  .reading {border-top: 1px solid #909ca36b; margin-top: .85rem; padding-top: .8rem;
            line-height: 1.65; font-size: 1rem;}
  .reading b {margin-right: .7rem;}
</style>""", unsafe_allow_html=True)

header, language = st.columns([3, 1], vertical_alignment="center")
zh = language.selectbox("Language", ["中文", "English"], label_visibility="collapsed") == "中文"


def tr(cn, en):
    return cn if zh else en


def load_example(psa):
    for name, v in zip(FEATURES, [psa, 108.0, 203.0, 4.39]):
        st.session_state[name] = v


def percent(p):
    """Preserve enough precision for values close to the classification boundary."""
    if p < .00005:
        return "&lt;0.01%"
    if p > .99995:
        return "&gt;99.99%"
    return f"{p:.4%}" if abs(p - CUTOFF) < .00005 else f"{p:.2%}"


def interpretation(psa, high):
    if 4 <= psa <= 10:
        return tr("tPSA 处于灰区（4–10 ng/mL）。这一范围的阳性样本很少，分层结果不确定。",
                  "tPSA is in the gray zone (4–10 ng/mL). Very few positive cases make the risk group uncertain.")
    if psa > 20:
        band = tr("tPSA 超过 20 ng/mL，明显高于灰区上限。",
                  "tPSA is above 20 ng/mL, well above the gray zone. ")
    elif psa > 10:
        band = tr("tPSA 已超过灰区上限（10 ng/mL）。", "tPSA is above the gray zone (>10 ng/mL). ")
    else:
        band = tr("tPSA 低于 4 ng/mL。", "tPSA is below 4 ng/mL. ")
    if high:
        return band + tr("四项指标综合分层偏高，仍需结合其他资料才能判断是否患癌。",
                         "The combined result falls in the higher risk group. It cannot establish a cancer diagnosis.")
    if psa > 10:
        return band + tr("低风险分组仍不能排除前列腺癌，请重视这项升高。",
                         "A low risk classification cannot rule out cancer or dismiss the elevated tPSA.")
    return band + tr("四项指标综合分层偏低，仍不能排除前列腺癌。",
                     "The combined result falls in the lower risk group. Cancer cannot be ruled out.")


if not any(k in st.session_state for k in FEATURES):
    load_example(2.0)

header.markdown('<div class="eyebrow">HENGZHOU &nbsp; / &nbsp; '
                + tr("仅限科研模拟", "RESEARCH ONLY") + '</div>', unsafe_allow_html=True)
st.title(tr("前列腺癌研究 · 风险分层", "Prostate cancer research · Risk groups"))
st.caption(tr("适用于初诊前列腺增生的研究人群。只输入模拟值，按回车更新结果。请填总 CK，勿填 CK-MB。",
              "For research in men initially diagnosed with benign prostatic hyperplasia. "
              "Use synthetic values only. Enter total CK. Do not enter CK-MB. Press Enter to update."))
with st.container(horizontal=True):
    for example in (2.0, 6.0, 12.0, 20.0, 80.0):
        st.button(f"tPSA = {example:g}", on_click=load_example, args=(example,), width="stretch",
                  help=tr("载入四项模拟值", "Load four synthetic inputs"))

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

values = {k: round(v, precision[k]) for k, v in values.items()}
try:
    score = predict(values)
except ValueError:
    st.error(tr("数值超出研究范围，请检查各项括号内的范围。",
                "Check the study ranges shown next to the inputs."))
    st.stop()

high = high_risk(score)
verdict = tr("高风险", "High risk") if high else tr("低风险", "Low risk")
note = interpretation(values["tPSA"], high)
st.markdown(f"""
<div class="assessment{' above' if high else ''}" role="status" aria-live="polite">
  <div class="result-row">
    <span>{tr("研究分层", "Study group")}<strong>{verdict}</strong></span>
    <span>{tr("研究标签阳性概率", "Estimated probability of a positive study label")}<b>{percent(score)}</b></span>
  </div>
  <div class="reading"><b>{tr("结果分析", "Interpretation")}</b>{note}</div>
</div>
""", unsafe_allow_html=True)
st.info(tr(
    "原研究的阳性标签可能包含筛查、良性肿瘤或既往史记录。此百分比不能当作个人患癌概率，分层不能用于诊断或治疗决策。",
    "The study label may include screening, benign tumors or prior disease. "
    "This percentage cannot establish personal cancer risk. Do not use it for diagnosis or treatment."))
st.caption(tr("四指标 MLP 更新研究版 · 未经外部验证 · 原研究",
              "Updated four-variable research MLP · No external validation · Original study")
           + "  [Liang et al. (2026)](https://doi.org/10.1186/s12911-026-03623-w)")
st.caption("Sheng Liang  ·  Hengzhou City People's Hospital, Guangxi, China")
