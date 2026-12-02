"""Salary Predictor: dark purple Streamlit UI.
Run `python train.py` first, then `streamlit run app.py`.
"""
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ---------- Palette (all text colors have strong contrast on the dark purple) ----------
BG = "#0F0A24"
SURFACE = "#1A1240"
SURFACE_2 = "#271B5C"
BORDER = "#5B45B8"
TEXT = "#F4F1FF"
MUTED = "#CFC6F7"
CYAN = "#22D3EE"
PINK = "#F472B6"
AMBER = "#FBBF24"

st.set_page_config(page_title="Salary Predictor", page_icon="💼", layout="wide")

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;700&family=Inter:wght@400;500;600&display=swap');

/* ---- Background: deep indigo with purple, pink and cyan glows ---- */
.stApp, [data-testid="stAppViewContainer"] {
    background:
        radial-gradient(circle at 10% 6%, rgba(139, 92, 246, .60), transparent 42%),
        radial-gradient(circle at 92% 14%, rgba(236, 72, 153, .32), transparent 40%),
        radial-gradient(circle at 72% 96%, rgba(34, 211, 238, .20), transparent 45%),
        __BG__ !important;
    background-attachment: fixed !important;
    font-family: 'Inter', sans-serif;
}
header[data-testid="stHeader"] { background: transparent !important; }
.block-container { padding-top: 2.2rem; max-width: 1150px; }

/* ---- Force readable text everywhere, even if the theme file is missing ---- */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
label, .stSelectbox label, .stSlider label { color: __TEXT__ !important; }
h1, h2, h3, h4 { color: __TEXT__ !important; font-family: 'Space Grotesk', sans-serif !important; }
[data-testid="stSliderThumbValue"], [data-testid="stTickBarMin"], [data-testid="stTickBarMax"] {
    color: __TEXT__ !important;
}
div[data-baseweb="select"] * { color: __TEXT__ !important; }
div[data-baseweb="select"] > div, .stNumberInput input, .stNumberInput > div > div {
    background: __SURFACE__ !important; border-color: __BORDER__ !important; color: __TEXT__ !important;
}
ul[role="listbox"], div[data-baseweb="popover"] > div { background: __SURFACE_2__ !important; }
ul[role="listbox"] li { color: __TEXT__ !important; }
.stNumberInput button { background: __SURFACE_2__ !important; color: __TEXT__ !important; }
div[data-baseweb="slider"] div[role="slider"] {
    background: __CYAN__ !important; box-shadow: 0 0 0 5px rgba(34,211,238,.30);
}

/* ---- Hero ---- */
.hero h1 { font-size: 2.5rem; margin: 0; }
.hero p { color: __MUTED__ !important; font-size: 1.05rem; margin-top: .35rem; }

/* ---- Cards ---- */
.panel {
    background: rgba(26, 18, 64, .85); border: 1px solid __BORDER__;
    border-radius: 16px; padding: 1.2rem 1.5rem; margin-bottom: .6rem;
}
.panel h3 { margin: 0 0 .25rem 0; font-size: 1.15rem; }
.panel .hint { color: __MUTED__; font-size: .92rem; }

.result {
    background: linear-gradient(140deg, rgba(91, 69, 184, .55) 0%, rgba(26, 18, 64, .92) 70%);
    border: 1px solid __BORDER__; border-left: 5px solid __AMBER__;
    border-radius: 16px; padding: 1.5rem 1.7rem;
}
.result .label { color: __MUTED__; font-size: .95rem; }
.result .amount {
    font-family: 'Space Grotesk', sans-serif; font-weight: 700;
    font-size: 3.1rem; color: __AMBER__; line-height: 1.15; margin: .2rem 0;
}
.result .sub { color: __TEXT__; font-size: .98rem; }
.chip { display: inline-block; padding: .25rem .7rem; border-radius: 999px;
        font-size: .82rem; font-weight: 600; margin-top: .75rem; }
.chip.ok { background: rgba(34,211,238,.16); color: __CYAN__; border: 1px solid rgba(34,211,238,.55); }
.chip.warn { background: rgba(251,191,36,.16); color: __AMBER__; border: 1px solid rgba(251,191,36,.55); }

.metric {
    background: rgba(26, 18, 64, .85); border: 1px solid __BORDER__;
    border-radius: 14px; padding: 1.1rem 1.2rem; height: 100%;
}
.metric .name { color: __MUTED__; font-size: .9rem; }
.metric .value { font-family: 'Space Grotesk', sans-serif; font-size: 1.85rem; font-weight: 700; margin-top: .15rem; }
.metric .note { color: __MUTED__; font-size: .82rem; margin-top: .25rem; }

.step {
    background: rgba(26, 18, 64, .85); border: 1px solid __BORDER__;
    border-top: 4px solid var(--c); border-radius: 14px; padding: 1.1rem 1.25rem; height: 100%;
}
.step .num { color: var(--c); font-family: 'Space Grotesk', sans-serif; font-weight: 700; font-size: 1.05rem; }
.step .title { color: __TEXT__; font-weight: 600; font-size: 1.05rem; margin: .15rem 0 .35rem 0; }
.step .body { color: __MUTED__; font-size: .93rem; line-height: 1.5; }

.about h3 { margin: .2rem 0 .5rem 0; }
.about ul { margin: 0; padding-left: 1.2rem; }
.about li { color: __TEXT__; margin-bottom: .45rem; line-height: 1.5; }
.about li b { color: __CYAN__; }

/* ---- Tabs ---- */
.stTabs [data-baseweb="tab-list"] { gap: .4rem; border-bottom: 1px solid __BORDER__; }
button[data-baseweb="tab"] p { color: __MUTED__ !important; font-weight: 600; font-size: 1rem; }
button[data-baseweb="tab"][aria-selected="true"] p { color: __CYAN__ !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: __CYAN__ !important; height: 3px; }

.footer { color: __MUTED__; font-size: .85rem; margin-top: 2.2rem; text-align: center; }
</style>
"""
for key, val in {
    "__BG__": BG, "__TEXT__": TEXT, "__MUTED__": MUTED, "__SURFACE__": SURFACE,
    "__SURFACE_2__": SURFACE_2, "__BORDER__": BORDER, "__CYAN__": CYAN, "__AMBER__": AMBER,
}.items():
    CSS = CSS.replace(key, val)
st.markdown(CSS, unsafe_allow_html=True)


# ---------- Load model and data ----------
@st.cache_resource
def load_artifacts():
    return joblib.load("salary_model.joblib")


@st.cache_data
def load_data():
    if os.path.exists("Salary_Data.csv"):
        return pd.read_csv("Salary_Data.csv")
    return None


try:
    art = load_artifacts()
except FileNotFoundError:
    st.error("Model file not found. Run `python train.py` in this folder first, then reload.")
    st.stop()

model = art["model"]
data = load_data()
slope = float(model.coef_[0])
intercept = float(model.intercept_)
lo, hi = art["min_exp"], art["max_exp"]

# ---------- Header ----------
st.markdown(
    """
    <div class="hero">
        <h1>💼 Salary Predictor</h1>
        <p>Estimate an employee's salary from years of experience using Simple Linear Regression.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.write("")

tab_predict, tab_model, tab_about = st.tabs(["Prediction", "Model insights", "How it works"])

# ---------- Prediction tab ----------
with tab_predict:
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        st.markdown(
            '<div class="panel"><h3>Your input</h3>'
            '<div class="hint">Drag the slider or type an exact value.</div></div>',
            unsafe_allow_html=True,
        )
        currency = st.selectbox("Currency symbol", ["₹", "$", "€", "£"], index=0)
        experience = st.slider("Years of experience", 0.0, 40.0, 5.0, 0.5)
        exact = st.number_input(
            "Or enter an exact value", min_value=0.0, max_value=40.0,
            value=float(experience), step=0.1, format="%.1f",
        )
        if abs(exact - experience) > 1e-9:
            experience = exact

    salary = max(float(model.predict(np.array([[experience]]))[0]), 0.0)
    in_range = lo <= experience <= hi

    with right:
        chip = (
            '<span class="chip ok">Within training range</span>'
            if in_range
            else f'<span class="chip warn">Outside training range ({lo:g} to {hi:g} years): rough estimate</span>'
        )
        st.markdown(
            f"""
            <div class="result">
                <div class="label">Estimated annual salary</div>
                <div class="amount">{currency}{salary:,.0f}</div>
                <div class="sub">for {experience:g} year{'s' if experience != 1 else ''} of experience</div>
                {chip}
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        m1, m2 = st.columns(2)
        m1.markdown(
            f'<div class="metric"><div class="name">Typical error (MAE)</div>'
            f'<div class="value" style="color:{CYAN}">±{currency}{art["mae"]:,.0f}</div>'
            f'<div class="note">Average miss on test data</div></div>',
            unsafe_allow_html=True,
        )
        m2.markdown(
            f'<div class="metric"><div class="name">Each extra year adds</div>'
            f'<div class="value" style="color:{PINK}">{currency}{slope:,.0f}</div>'
            f'<div class="note">Slope of the fitted line</div></div>',
            unsafe_allow_html=True,
        )

    st.write("")
    s1, s2, s3 = st.columns(3, gap="medium")
    s1.markdown(
        f'<div class="step" style="--c:{CYAN}"><div class="num">Step 1</div>'
        '<div class="title">Learn from data</div>'
        '<div class="body">The model studies past records of experience and salary.</div></div>',
        unsafe_allow_html=True,
    )
    s2.markdown(
        f'<div class="step" style="--c:{PINK}"><div class="num">Step 2</div>'
        '<div class="title">Fit a straight line</div>'
        '<div class="body">It finds the line that best links years of experience to salary.</div></div>',
        unsafe_allow_html=True,
    )
    s3.markdown(
        f'<div class="step" style="--c:{AMBER}"><div class="num">Step 3</div>'
        '<div class="title">Predict</div>'
        '<div class="body">Your experience is read off that line to give the estimate above.</div></div>',
        unsafe_allow_html=True,
    )

# ---------- Model insights tab ----------
with tab_model:
    c1, c2, c3 = st.columns(3)
    for col, name, val, note, color in [
        (c1, "MAE", f"{art['mae']:,.0f}", "Mean absolute error", CYAN),
        (c2, "RMSE", f"{art['rmse']:,.0f}", "Penalises large errors more", PINK),
        (c3, "R² score", f"{art['r2']:.3f}", "Share of variance explained", AMBER),
    ]:
        col.markdown(
            f'<div class="metric"><div class="name">{name}</div>'
            f'<div class="value" style="color:{color}">{val}</div>'
            f'<div class="note">{note}</div></div>',
            unsafe_allow_html=True,
        )
    st.write("")

    xs = np.linspace(0, max(hi, experience) * 1.05, 100)
    ys = model.predict(xs.reshape(-1, 1))

    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.patch.set_alpha(0)
    ax.set_facecolor(SURFACE)
    if data is not None:
        ax.scatter(data["YearsExperience"], data["Salary"], s=55, color=CYAN,
                   edgecolor=BG, linewidth=1, label="Dataset", zorder=3)
    ax.plot(xs, ys, color=PINK, linewidth=2.8, label="Regression line", zorder=2)
    ax.scatter([experience], [salary], s=190, marker="D", color=AMBER,
               edgecolor=BG, linewidth=2, label="Your prediction", zorder=4)
    ax.set_xlabel("Years of experience", color=TEXT)
    ax.set_ylabel("Salary", color=TEXT)
    ax.tick_params(colors=MUTED)
    ax.grid(color=BORDER, linewidth=0.7, alpha=0.6)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    legend = ax.legend(loc="upper left", facecolor=SURFACE_2, edgecolor=BORDER)
    for text in legend.get_texts():
        text.set_color(TEXT)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True, transparent=True)
    plt.close(fig)
    if data is None:
        st.info("Place `Salary_Data.csv` next to `app.py` to see the dataset points on this chart.")

    st.markdown(
        f'<div class="panel"><div class="hint">Fitted equation</div>'
        f'<h3 style="color:{AMBER} !important">salary = {intercept:,.0f} + {slope:,.0f} × years of experience</h3></div>',
        unsafe_allow_html=True,
    )

# ---------- How it works tab ----------
with tab_about:
    a1, a2 = st.columns(2, gap="large")
    a1.markdown(
        """
        <div class="panel about"><h3>How the prediction works</h3>
        <ul>
          <li>A <b>Simple Linear Regression</b> model was trained on records of experience and salary.</li>
          <li>The data was split <b>80% for training</b> and <b>20% for testing</b>.</li>
          <li>Accuracy is measured on the unseen test set with <b>MAE</b>, <b>RMSE</b> and <b>R²</b>.</li>
          <li>The app plugs your experience into the fitted line: salary = intercept + slope × experience.</li>
        </ul></div>
        """,
        unsafe_allow_html=True,
    )
    a2.markdown(
        """
        <div class="panel about"><h3>Good to know</h3>
        <ul>
          <li>Predictions are most reliable <b>inside the experience range</b> the model was trained on.</li>
          <li>Experience is the <b>only input</b>. Role, location and skills are not considered.</li>
          <li>The result is an <b>estimate</b>, not an offer or a guarantee. Check the typical error (MAE) for a sense of the margin.</li>
          <li>Built with <b>Python, Pandas, NumPy, Matplotlib, Scikit-learn</b> and <b>Streamlit</b>.</li>
        </ul></div>
        """,
        unsafe_allow_html=True,
    )

st.markdown('<div class="footer">Salary Predictor · Simple Linear Regression</div>', unsafe_allow_html=True)