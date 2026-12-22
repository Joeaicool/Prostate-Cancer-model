"""Streamlit demonstration. Use synthetic inputs only."""
import plotly.graph_objects as go
import streamlit as st

from figure6_mlp import (BOUNDS, CUTOFF, FEATURES, GLOBAL_SHAP, REFERENCE,
                       VERSION, explain, predict, psa_response)

st.set_page_config(page_title="Prostate cancer | Research model", layout="centered")
st.markdown("""<style>
  .block-container {padding-top: 3.5rem; max-width: 54rem;}
  .eyebrow {font-size: .8rem; font-weight: 700; letter-spacing: .12em; color: #198582;}
  h1 {font-size: 2.05rem !important;}
</style>""", unsafe_allow_html=True)

header, language = st.columns([3, 1])
with language:
    zh = st.selectbox("Language", ["English", "中文"], label_visibility="collapsed") == "中文"


def tr(en, cn):
    return cn if zh else en


def load_example(psa):
    for name, v in zip(FEATURES, [psa, 108.0, 203.0, 4.39]):
        st.session_state[name] = v


if not any(k in st.session_state for k in FEATURES):
    load_example(2.0)

with header:
    st.markdown('<div class="eyebrow">HENGZHOU &nbsp; / &nbsp; MLP &nbsp; · &nbsp; '
                + tr("RESEARCH ONLY", "仅限科研") + '</div>', unsafe_allow_html=True)
st.title(tr("Prostate cancer model in BPH", "前列腺增生人群的前列腺癌研究模型"))
st.caption(tr(
    "Original saved MLP · Figure 6 weights. Table 2 used an earlier fit.",
    "原始存档 MLP · 采用论文图 6 对应的权重。表 2 使用的是自助抽样前的权重。"))
st.write(tr(
    "Explore how four study variables affect the model score for a prostate cancer record "
    "in men initially labelled with benign prostatic hyperplasia (BPH).",
    "演示四个变量如何影响模型评分。研究对象为初始记录为良性前列腺增生的男性，阳性标签表示有前列腺癌记录。"))
st.info(tr(
    "Use synthetic values only. The source CK label and observation timing are under review. "
    "This score cannot establish a diagnosis, cancer grade or future risk.",
    "仅使用模拟值。原始肌酸激酶项目标注及观察时间仍需核实。评分不能用于诊断、肿瘤分级或预测未来风险。"))

st.subheader(tr("Try an example", "选择模拟示例"))
for box, psa in zip(st.columns(3), [2.0, 6.0, 80.0]):
    box.button(f"tPSA = {psa:g}", on_click=load_example, args=(psa,), width="stretch")
st.caption(tr(
    "Edit any field and press Enter to recalculate. Ranges reflect the study data. "
    "The source query selected total CK despite the CK_MB field name. Do not enter CK-MB.",
    "修改任一数值后按回车即可重算。括号内为研究数据范围。原字段名为 CK_MB，但源查询提取的是总 CK，请勿填入 CK-MB。"))

labels = ["tPSA (ng/mL)", tr("Total CK · study scale", "总 CK · 研究原值"),
          tr("LDH · study scale", "LDH · 研究原值"), tr("RBC · study scale", "RBC · 研究原值")]
values = {}
for i, (key, label) in enumerate(zip(FEATURES, labels)):
    if i % 2 == 0:
        pair = st.columns(2)
    lo, hi = BOUNDS[key]
    values[key] = pair[i % 2].number_input(
        f"{label}  ({lo:g}–{hi:g})", key=key, value=None,
        step=(0.1, 1.0, 1.0, 0.01)[i], format="%.2f")

if any(x is None for x in values.values()):
    st.warning(tr("Enter all four values to see a score.", "请填齐四项数值后查看评分。"))
    st.stop()
if 4.0 <= values["tPSA"] <= 10.0:
    st.warning(tr(
        "PSA gray zone (4–10 ng/mL). Positive cases were scarce in this subgroup. "
        "The score is exploratory and unreliable for individual decisions.",
        "PSA 灰区（4–10 ng/mL）。研究中该组阳性例数很少，结果仅供探索，不能用于个体决策。"))
try:
    score = predict(values)
except ValueError:
    st.error(tr("Check the study ranges above. No score was calculated.",
                "请核对各项研究范围，超出范围时不计算评分。"))
    st.stop()

with st.container(border=True):
    left, right = st.columns(2)
    left.metric(tr("MLP score · class 1", "MLP 评分 · 阳性类别"), f"{score:.2%}")
    side = (tr("At or above", "达到或高于") if score >= CUTOFF else tr("Below", "低于"))
    right.metric(tr("Study cutoff", "研究分界值"), f"{side} {CUTOFF:.0%}")
    st.caption(tr("The study used a 50% cutoff for classification only. It has no clinical action attached.",
                  "研究按未四舍五入的评分是否达到 50% 分类。该分界值没有临床处置含义。"))

    psa = values["tPSA"]
    changes = []
    for step in (0.1, 1.0):
        target = round(psa + step, 10)
        if target <= BOUNDS["tPSA"][1]:
            new_score = predict({**values, "tPSA": target})
            delta = 100 * (new_score - score)
            changes.append(f"+{step:g} ng/mL → {new_score:.3%} ({delta:+.3f} "
                           + tr("pp", "个百分点") + ")")
    if changes:
        st.write(tr("**Changing only tPSA**", "**只改变 tPSA**"))
        st.caption("　 · 　".join(changes))
        st.caption(tr("One click on the tPSA plus button adds 0.1 ng/mL. pp = percentage points.",
                      "tPSA 输入框的加号每次增加 0.1 ng/mL，括号中为评分的绝对变化。"))

names = ["tPSA", tr("Total CK", "总 CK"), "LDH", "RBC"]
with st.expander(tr("tPSA response curve and study feature importance", "tPSA 评分曲线与论文特征重要性")):
    st.caption(tr("The other three inputs stay fixed. The dot marks the current example.",
                  "其余三项保持不变，圆点为当前模拟输入。"))
    grid, scores = psa_response(values)
    curve = go.Figure(go.Scatter(
        x=grid, y=100 * scores, mode="lines", line={"color": "#087F75", "width": 3},
        hovertemplate="tPSA %{x:.2f}<br>%{y:.3f}%<extra></extra>"))
    curve.add_hline(y=CUTOFF * 100, line_dash="dot", line_color="#98A5AD")
    curve.add_scatter(x=[psa], y=[100 * score], mode="markers",
                      marker={"color": "#D36B32", "size": 11},
                      hovertemplate="tPSA %{x:.2f}<br>%{y:.3f}%<extra></extra>")
    curve.update_layout(height=260, margin=dict(l=5, r=10, t=10, b=10), showlegend=False,
                        xaxis_title="tPSA (ng/mL)", yaxis_ticksuffix="%", yaxis_range=[0, 101])
    st.plotly_chart(curve, width="stretch", config={"displayModeBar": False})
    st.write(tr("**Figure 6 · Global feature importance**", "**图 6 · 总体特征重要性**"))
    order = GLOBAL_SHAP.argsort()[::-1]
    st.table({tr("Feature", "指标"): [names[i] for i in order],
              tr("Mean |SHAP|", "平均绝对 SHAP 值"): [f"{GLOBAL_SHAP[i]:.6f}" for i in order]})
    st.caption(tr(
        "These averages describe the magnitude of contributions across the study test set. "
        "The score change for a 1 ng/mL increase depends on the starting values.",
        "以上为研究测试集各特征贡献绝对值的平均数。tPSA 每增加 1 ng/mL，评分变化取决于起点和其他输入。"))

st.subheader(tr("How the inputs change the score", "各项输入如何改变评分"))
base = predict(dict(zip(FEATURES, REFERENCE)))
phi = explain(values)
start, end = tr("Reference", "参考"), tr("Score", "评分")
st.caption(tr(
    "This example uses the training medians as a single SHAP reference. Figure 6 used a different background. Changes are in percentage "
    "points. The chart explains the model output only.",
    "本例用训练集各项中位数作单一参考，与图 6 的背景分布不同。变化量以百分点表示，仅解释模型输出。"))
fig = go.Figure(go.Waterfall(
    x=[start, *names, end], y=[base * 100, *(phi * 100), 0],
    measure=["absolute", *(["relative"] * 4), "total"],
    increasing={"marker": {"color": "#C35B30"}}, decreasing={"marker": {"color": "#16837F"}},
    totals={"marker": {"color": "#32598C"}}, connector={"line": {"color": "#9AA9B8"}},
    hovertemplate="%{x}  %{y:.4f}<extra></extra>"))
fig.update_layout(height=275, margin=dict(l=0, r=5, t=10, b=0), yaxis_ticksuffix="%",
                  showlegend=False, waterfallgap=0.35)
st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
st.table({
    tr("Feature", "指标"): names,
    tr("Reference", "参考值"): [f"{v:g}" for v in REFERENCE],
    tr("Input", "输入值"): [f"{v:g}" for v in values.values()],
    tr("Change (pp)", "变化（百分点）"): [f"{v * 100:+.4f}" for v in phi],
})
st.caption(tr("Reference score", "参考评分") + f" {base:.2%}  ·  {VERSION}  ·  "
           "[Liang et al. (2026)](https://doi.org/10.1186/s12911-026-03623-w)")
st.caption("Sheng Liang  ·  Hengzhou City People's Hospital, Guangxi, China")
