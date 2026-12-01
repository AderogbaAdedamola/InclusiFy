import json
from pathlib import Path
import pandas as pd
import streamlit as st
from InclusiFy.old_scalfold.config import COUNTRIES, MODEL_DIR, OUTPUT_DIR, PROCESSED_DIR
from src.data_prep import DataSetupError, load_country_indicators, load_findex, missing_input_files


def apply_style():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&display=swap');
    :root { --ink:#173a32; --deep:#0d5946; --leaf:#bdd5bc; --cream:#f4f0e5; --paper:#fffdf7; --amber:#d28e45; --muted:#66756a; --line:#d8ddcf; }
    html, body, [class*="css"] { font-family:'DM Sans',sans-serif; color:var(--ink); }
    .stApp { background:var(--cream); }
    [data-testid="stSidebar"] { background:var(--ink); }
    [data-testid="stSidebar"] * { color:var(--cream); }
    h1,h2,h3 { color:var(--ink); font-family:'Fraunces',Georgia,serif !important; letter-spacing:-.025em; }
    h1 { font-size:clamp(2.4rem,5vw,4.4rem) !important; line-height:1.04 !important; }
    .hero { background:var(--deep); color:var(--cream); border-radius:3px 34px 3px 3px; padding:2.5rem 2.4rem; position:relative; overflow:hidden; min-height:250px; }
    .hero:after { content:'↗'; position:absolute; right:1.8rem; bottom:-3.3rem; font:10rem 'Fraunces',serif; color:var(--leaf); opacity:.28; }
    .hero h1 { color:var(--cream) !important; max-width:700px; margin:.2rem 0 1rem; }
    .hero p { color:var(--leaf); max-width:650px; font-size:1.05rem; }
    .eyebrow { text-transform:uppercase; letter-spacing:.16em; font-weight:700; font-size:.72rem; color:var(--amber); }
    .section-label { border-top:1px solid var(--line); padding-top:1rem; margin-top:1.4rem; color:var(--muted); text-transform:uppercase; letter-spacing:.12em; font-size:.72rem; font-weight:700; }
    .note { border-left:4px solid var(--amber); padding:.75rem 1rem; background:var(--paper); color:var(--ink); margin:.6rem 0 1rem; }
    div[data-testid="stMetric"] { background:var(--paper); border:1px solid var(--line); padding:1rem 1.1rem; border-radius:3px 20px 3px 3px; }
    div[data-testid="stMetricLabel"] { color:var(--muted); }
    div[data-testid="stMetricValue"] { color:var(--deep); font-family:'Fraunces',Georgia,serif; }
    .stButton>button, .stDownloadButton>button { border-radius:2px 14px 2px 2px; border:1px solid var(--deep); background:var(--deep); color:var(--paper); font-weight:600; }
    .stButton>button:hover, .stDownloadButton>button:hover { background:var(--ink); border-color:var(--ink); color:var(--paper); }
    :focus-visible { outline:3px solid var(--amber) !important; outline-offset:2px; }
    a { color:var(--deep) !important; }
    </style>
    """, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def cached_findex():
    return load_findex()

@st.cache_data(show_spinner=False)
def cached_indicators():
    return load_country_indicators()

@st.cache_data(show_spinner=False)
def cached_processed():
    path = PROCESSED_DIR / "model_table.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return cached_findex()

@st.cache_data(show_spinner=False)
def cached_csv(path_text):
    return pd.read_csv(path_text)

@st.cache_data(show_spinner=False)
def cached_metrics():
    return json.loads((OUTPUT_DIR / "metrics.json").read_text(encoding="utf-8"))

@st.cache_resource(show_spinner=False)
def cached_model():
    import joblib
    return joblib.load(MODEL_DIR / "access_model.joblib")


def sidebar_country_filter():
    st.sidebar.markdown("### InclusiFy")
    st.sidebar.caption("Access, opportunity & responsible growth")
    selected = st.sidebar.selectbox("Country lens", ["All four countries"] + COUNTRIES, key="country_lens")
    st.sidebar.markdown("---")
    st.sidebar.caption("Nigeria · Kenya · Ghana · South Africa")
    st.sidebar.caption("A similarity score is not proof of adoption.")
    return selected


def setup_issues():
    missing = missing_input_files()
    issues = []
    if missing:
        return ["Missing: " + "; ".join(missing)]
    for loader in (cached_findex, cached_indicators):
        try:
            loader()
        except DataSetupError as error:
            issues.append(str(error))
    artifacts = [MODEL_DIR / "access_model.joblib", OUTPUT_DIR / "metrics.json",
                 OUTPUT_DIR / "opportunity_segments.csv", OUTPUT_DIR / "country_priority.csv"]
    absent = [str(path.relative_to(path.parents[1])) for path in artifacts if not path.exists()]
    if absent:
        issues.append("Run `python make_all.py` to generate: " + ", ".join(absent))
    return issues


def show_setup_state():
    st.markdown("""
    <div class="hero"><div class="eyebrow">A data-honest prototype</div>
    <h1>Before the insight, the evidence.</h1>
    <p>Setup needed - no sample metrics are bundled. Add anonymised survey microdata and sourced country indicators. InclusiFy will not invent numbers, charts, or model scores.</p></div>
    """, unsafe_allow_html=True)
    st.markdown("#### Add these files under `InclusiFy/data/raw/`")
    st.markdown("- **Findex:** [data/raw/findex.csv](data/raw/findex.csv) or [data/raw/findex.dta](data/raw/findex.dta)  \
- **Country indicators:** [data/raw/country_indicators.csv](data/raw/country_indicators.csv)")
    with st.expander("Required schema and accepted Findex aliases", expanded=True):
        st.markdown("""
        **Findex fields** (codebook variants are normalized): `account`, `age`, `female`, `education`, `income_quintile`, `employment`, `urban_rural` (or `rural` / `urban`), `mobile_phone`, `internet`, `country`, `survey_weight`.

        Common aliases include `educ`, `inc_q`, `emp_in`, `mobile`, `economy`, and `wgt`. The account target must distinguish 1/0, 1/2, or yes/no. Do not use `account_fin`, `account_mob`, debit-card ownership, or wage-into-account fields as predictors.

        **`country_indicators.csv` exact columns:** `country`, `bank_branches_per_100k`, `atms_per_100k`, `emissions_intensity`, `renewable_energy_share`. Provide sourced values for Nigeria, Kenya, Ghana, and South Africa.
        """)
    st.markdown("#### Run locally")
    st.code("python -m pip install -r requirements.txt\npython make_all.py\nstreamlit run app.py", language="powershell")
    st.markdown("See [README.md](README.md) for variable mapping, assumptions, and limitations. Place source files in `data/raw/`; this prototype does not download data or infer missing values for indicators.")
    for issue in setup_issues():
        st.warning(issue)


def require_ready():
    issues = setup_issues()
    if issues:
        show_setup_state()
        st.stop()



def page_header(eyebrow, title, deck):
    st.markdown(f'<div class="eyebrow">{eyebrow}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(deck)
