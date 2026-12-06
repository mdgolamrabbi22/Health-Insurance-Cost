import joblib
import numpy as np
import streamlit as st
from sklearn.preprocessing import PolynomialFeatures

# ---------- Page setup ----------
st.set_page_config(page_title="Insurance Cost Estimator",
                   page_icon="🩺", layout="wide")

# ---------- Style (CSS) ----------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&display=swap');

    /* ===== Page background with slow moving glow ===== */
    .stApp {
        background: linear-gradient(135deg, #0A1633 0%, #13275A 55%, #0E3B62 100%);
        background-attachment: fixed;
    }
    .stApp::before, .stApp::after {
        content: ""; position: fixed; pointer-events: none; z-index: 0;
        width: 60vmax; height: 60vmax; border-radius: 50%;
    }
    .stApp::before {
        left: -22vmax; top: -26vmax;
        background: radial-gradient(circle, rgba(52, 211, 170, .30), transparent 62%);
        animation: drift-a 16s ease-in-out infinite alternate;
    }
    .stApp::after {
        right: -24vmax; bottom: -28vmax;
        background: radial-gradient(circle, rgba(99, 120, 255, .34), transparent 62%);
        animation: drift-b 20s ease-in-out infinite alternate;
    }
    @keyframes drift-a { to { transform: translate(14vmax, 10vmax); } }
    @keyframes drift-b { to { transform: translate(-12vmax, -9vmax); } }

    /* ===== Base text ===== */
    html, body, .stApp, .stApp p, .stApp label, .stApp span, .stApp input, .stApp h1, .stApp h2, .stApp h3 {
        font-family: 'Sora', sans-serif;
    }
    #MainMenu, footer, header { visibility: hidden; }
    [data-testid="stMain"], .block-container { position: relative; z-index: 1; }
    .block-container { max-width: 1080px; padding-top: 2.6rem; padding-bottom: 3rem; }

    /* ===== Hero ===== */
    .stApp .hero-title {
        font-size: 3.1rem; font-weight: 800; line-height: 1.1; letter-spacing: -0.02em;
        color: #FFFFFF; margin: 0 0 .7rem 0; animation: rise .7s ease-out both;
    }
    .stApp .hero-sub {
        font-size: 1.25rem; color: #BCC9EC; margin: 0 0 2.2rem 0;
        animation: rise .7s .12s ease-out both;
    }
    @keyframes rise {
        from { opacity: 0; transform: translateY(16px); }
        to   { opacity: 1; transform: none; }
    }

    /* ===== Input card (white) ===== */
    .stApp .st-key-inputs, .stApp [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF !important; border: none !important; border-radius: 24px !important;
        padding: 1.6rem 1.8rem !important; box-shadow: 0 20px 50px rgba(2, 10, 40, .35) !important;
        transition: transform .3s ease, box-shadow .3s ease;
        filter: hue-rotate(172deg);              /* turns the default red widgets teal */
    }
    .stApp .st-key-inputs:hover, .stApp [data-testid="stVerticalBlockBorderWrapper"]:hover {
        transform: translateY(-4px); box-shadow: 0 28px 60px rgba(2, 10, 40, .45) !important;
    }
    .stApp [data-testid="stWidgetLabel"] p { font-size: 1.15rem; font-weight: 700; color: #1A1A1A; }
    .stApp [data-testid="stRadio"] label p { font-size: 1.1rem; font-weight: 600; color: #1A1A1A; }
    .stApp [data-testid="stSliderThumbValue"] { font-size: 1.1rem; font-weight: 700; }
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div { font-size: 1.1rem; min-height: 3.1rem; }
    [data-testid="stNumberInput"] input { font-size: 1.1rem; }
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stNumberInput"] div[data-baseweb="input"] { transition: box-shadow .2s ease, border-color .2s ease; }

    /* ===== Result card ===== */
    .result {
        background: linear-gradient(135deg, #0B8E7C 0%, #1F5FB4 100%);
        border-radius: 24px; padding: 2.1rem 2.2rem; color: #FFFFFF;
        box-shadow: 0 20px 50px rgba(2, 10, 40, .35);
        transition: transform .3s ease, box-shadow .3s ease;
    }
    .result:hover { transform: translateY(-4px); box-shadow: 0 28px 60px rgba(2, 10, 40, .45); }
    .r-label  { font-size: 1.2rem; font-weight: 600; opacity: .9; }
    .r-amount {
        font-size: 4.6rem; font-weight: 800; line-height: 1.1; letter-spacing: -0.03em;
        margin: .35rem 0 .3rem 0; animation: pop .55s cubic-bezier(.2, .9, .3, 1.2) both;
    }
    @keyframes pop {
        from { opacity: 0; transform: scale(.88) translateY(10px); }
        to   { opacity: 1; transform: none; }
    }
    .r-month  { font-size: 1.2rem; opacity: .92; margin-bottom: 1.3rem; }
    .tag {
        display: inline-block; margin: 0 .6rem .4rem 0; padding: .45rem 1rem;
        border-radius: 999px; font-size: 1rem; font-weight: 600;
        background: rgba(255, 255, 255, .18); color: #FFFFFF;
        transition: background .25s ease;
    }
    .tag:hover { background: rgba(255, 255, 255, .3); }

    /* ===== Compare card ===== */
    .compare {
        background: #FFFFFF; border-radius: 24px; padding: 1.8rem 2rem; margin-top: 1.4rem;
        box-shadow: 0 20px 50px rgba(2, 10, 40, .35); color: #14213D;
        transition: transform .3s ease, box-shadow .3s ease;
    }
    .compare:hover { transform: translateY(-4px); box-shadow: 0 28px 60px rgba(2, 10, 40, .45); }
    .compare .c-title { font-size: 1.4rem; font-weight: 800; margin: 0 0 1.3rem 0; color: #14213D; }
    .row { display: flex; align-items: center; gap: 1rem; margin-bottom: 1rem; }
    .row .name { width: 7.2rem; font-size: 1.05rem; font-weight: 600; }
    .row .track { flex: 1; background: #E8EEF6; border-radius: 999px; height: 1.5rem; overflow: hidden; }
    .row .bar { height: 100%; border-radius: 999px; animation: grow .9s cubic-bezier(.2, .8, .2, 1) both; }
    .row .bar.good { background: linear-gradient(90deg, #14B8A0, #34D3AA); }
    .row .bar.warn { background: linear-gradient(90deg, #F59E0B, #F97316); animation-delay: .15s; }
    .row .val { width: 5.6rem; text-align: right; font-size: 1.1rem; font-weight: 800; }
    @keyframes grow { from { width: 0; } }
    .compare .diff { font-size: 1.1rem; margin: .4rem 0 0 0; color: #3A4A66; }

    .stApp .note-small { color: #9FB0D8; font-size: .95rem; margin-top: 1.6rem; animation: rise .7s .3s ease-out both; }

    @media (prefers-reduced-motion: reduce) {
        .stApp::before, .stApp::after, .hero-title, .hero-sub, .r-amount, .row .bar, .stApp .note-small { animation: none; }
        * { transition: none !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Load the saved model ----------


@st.cache_resource
def load_model():
    return joblib.load("Model.pkl")


try:
    model = load_model()
except FileNotFoundError:
    st.error("Model.pkl not found. Put it in the same folder as app.py.")
    st.stop()

# Same values StandardScaler learned from x_train in the notebook
# (test_size=0.2, random_state=42). Order: age, sex, bmi, children, smoker, region
MEAN = np.array([39.357009345794395, 0.5121495327102804, 30.560397196261682,
                 1.1074766355140186, 0.205607476635514, 1.5084112149532711])
SCALE = np.array([14.067381985138546, 0.49985236705943664, 6.040561000606501,
                  1.21541508117497, 0.4041448282325169, 1.1146535856260416])
poly = PolynomialFeatures(degree=2)

# LabelEncoder sorts the names A-Z, so these numbers match your notebook
SEX = {"Female": 0, "Male": 1}
SMOKER = {"No": 0, "Yes": 1}
REGION = {"Northeast": 0, "Northwest": 1, "Southeast": 2, "Southwest": 3}


def predict(age, sex, bmi, children, smoker, region):
    # same order as the notebook: age, sex, bmi, children, smoker, region
    row = np.array(
        [[age, SEX[sex], bmi, children, SMOKER[smoker], REGION[region]]], dtype=float)
    row = (row - MEAN) / SCALE      # same scaling as training
    row = poly.fit_transform(row)   # same polynomial features as training
    return max(float(np.ravel(model.predict(row))[0]), 0.0)


def bmi_group(bmi):
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Healthy weight"
    if bmi < 30:
        return "Overweight"
    return "Obese range"


# ---------- Header ----------
st.markdown('<div class="hero-title">What will your health insurance cost?</div>',
            unsafe_allow_html=True)
st.markdown('<div class="hero-sub">Change any detail and the estimate updates instantly.</div>',
            unsafe_allow_html=True)

left, right = st.columns([1, 1.05], gap="large")

# ---------- Inputs ----------
with left:
    with st.container(border=True, key="inputs"):
        age = st.slider("Age", 18, 64, 30)
        bmi = st.slider("BMI", 15.0, 50.0, 26.0, step=0.1)
        children = st.number_input(
            "Children", min_value=0, max_value=5, value=0)
        sex = st.radio("Sex", list(SEX), horizontal=True)
        smoker = st.radio("Smoker", list(SMOKER), horizontal=True)
        region = st.selectbox("Region", list(REGION))

# ---------- Results ----------
price = predict(age, sex, bmi, children, smoker, region)
as_non_smoker = predict(age, sex, bmi, children, "No", region)
as_smoker = predict(age, sex, bmi, children, "Yes", region)

top = max(as_non_smoker, as_smoker, 1)
w_good = as_non_smoker / top * 100
w_warn = as_smoker / top * 100
gap = as_smoker - as_non_smoker
gap_text = (
    f"A smoker pays <b>${gap:,.0f} more</b> every year."
    if gap >= 0
    else f"A smoker pays <b>${-gap:,.0f} less</b> every year."
)
smoker_tag = "Smoker" if smoker == "Yes" else "Non-smoker"

with right:
    st.markdown(
        f'<div class="result">'
        f'<div class="r-label">Estimated yearly charge</div>'
        f'<div class="r-amount">${price:,.0f}</div>'
        f'<div class="r-month">About ${price / 12:,.0f} every month</div>'
        f'<span class="tag">{bmi_group(bmi)}, BMI {bmi:.1f}</span>'
        f'<span class="tag">{smoker_tag}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="compare">'
        f'<div class="c-title">How much does smoking add?</div>'
        f'<div class="row"><span class="name">Non-smoker</span>'
        f'<div class="track"><div class="bar good" style="width:{w_good:.0f}%"></div></div>'
        f'<span class="val">${as_non_smoker:,.0f}</span></div>'
        f'<div class="row"><span class="name">Smoker</span>'
        f'<div class="track"><div class="bar warn" style="width:{w_warn:.0f}%"></div></div>'
        f'<span class="val">${as_smoker:,.0f}</span></div>'
        f'<div class="diff">{gap_text}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="note-small">Estimated from a small public dataset of 1,338 people. This is not a real insurance quote.</div>',
    unsafe_allow_html=True,
)
