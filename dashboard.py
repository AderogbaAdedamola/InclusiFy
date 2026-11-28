import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Green Inclusion Finder", layout="wide")
HERE = Path(__file__).resolve().parent
PROJECT = HERE / "InclusiFy" if (HERE / "InclusiFy").exists() else HERE
OUT, MODELS = PROJECT / "outputs", PROJECT / "models"

ISO = {"Nigeria": "NGA", "Kenya": "KEN", "Ghana": "GHA", "South Africa": "ZAF",
       "Ethiopia": "ETH", "Tanzania": "TZA", "Uganda": "UGA", "Senegal": "SEN"}


@st.cache_data
def load():
    people = pd.read_csv(OUT / "scored_people.csv")
    seg = pd.read_csv(OUT / "segments.csv")
    prof = pd.read_csv(OUT / "segment_profiles.csv")
    drivers = pd.read_csv(OUT / "drivers.csv")
    fair = pd.read_csv(OUT / "fairness.csv")
    metrics = json.load(open(OUT / "metrics.json"))
    ind_path = next(HERE.rglob("country_indicators.csv"))
    ind = pd.read_csv(ind_path)
    return people, seg, prof, drivers, fair, metrics, ind


@st.cache_resource
def load_model():
    return joblib.load(MODELS / "access_model.joblib"), json.load(open(MODELS / "feature_info.json"))


people, seg, prof, drivers, fair, metrics, ind = load()
model, info = load_model()


def wr(d):
    return (d["account"] * d["wgt"]).sum() / d["wgt"].sum()


def mm(s):
    return (s - s.min()) / (s.max() - s.min()) if s.max() > s.min() else s * 0


st.title("Green Inclusion Finder")
st.caption("Who is ready for formal finance, where to expand first, and where green financial products matter most. "
           "Data: Global Findex 2024 (8 African economies) + World Bank WDI / IMF Financial Access Survey indicators.")

tabs = st.tabs(["Overview", "Drivers", "Opportunity Finder", "Country Priority",
                "Score a Person", "Fairness & Limits"])

# ---------------- Overview ----------------
with tabs[0]:
    c1, c2, c3 = st.columns(3)
    c1.metric("Adults surveyed", f"{len(people):,}")
    c2.metric("Weighted account ownership", f"{wr(people):.1%}")
    c3.metric("Model AUC (test)", metrics["gradient_boosting"]["roc_auc"])
    rates = people.groupby("economy").apply(wr, include_groups=False).rename("account_rate").reset_index()
    st.plotly_chart(px.bar(rates.sort_values("account_rate"), x="account_rate", y="economy", orientation="h",
                           title="Formal account ownership by country",
                           color_discrete_sequence=["#0d5946"]).update_layout(xaxis_tickformat=".0%"),
                    use_container_width=True)
    g1, g2, g3 = st.columns(3)
    for col, field, title, labels in [
        (g1, "is_female", "Gender", {1: "Women", 0: "Men"}),
        (g2, "is_rural", "Residence", {1: "Rural", 0: "Urban"}),
        (g3, "inc_q", "Income quintile (1 = poorest)", None)]:
        t = people.groupby(field).apply(wr, include_groups=False).rename("rate").reset_index()
        t[field] = t[field].map(labels) if labels else t[field].astype(int).astype(str)
        col.plotly_chart(px.bar(t, x=field, y="rate", title=title, color_discrete_sequence=["#0d5946"])
                         .update_layout(yaxis_tickformat=".0%", xaxis_title=""), use_container_width=True)

# ---------------- Drivers ----------------
with tabs[1]:
    names = {"internet_use": "Internet use", "age": "Age", "educ": "Education", "economy": "Country",
             "in_workforce": "In workforce", "is_rural": "Rural", "inc_q": "Income quintile", "is_female": "Female"}
    d = drivers.copy()
    d["feature"] = d["feature"].map(names)
    st.plotly_chart(px.bar(d.sort_values("importance"), x="importance", y="feature", orientation="h",
                           title="What drives access to formal finance (drop in AUC when scrambled)",
                           color_discrete_sequence=["#0d5946"]), use_container_width=True)
    st.write("**Reading:** being online is the strongest signal, ahead of age and education. Income and gender look "
             "small because income overlaps with internet use and education, so they share the signal. "
             "These are associations, not causes.")
    st.write("**Does it work in new countries?** Leave-one-country-out AUC:")
    st.dataframe(pd.Series(metrics["leave_one_country_out_auc"], name="AUC").to_frame(), use_container_width=True)

# ---------------- Opportunity ----------------
with tabs[2]:
    st.write(f"**Ready but unbanked** = adults with no account whose profile closely resembles account holders "
             f"(score ≥ {metrics['ready_threshold']}). This is a similarity score, not proof they will adopt.")
    show = seg.rename(columns={"country": "Country", "account_rate": "Account rate",
                               "unbanked_share": "Unbanked share",
                               "ready_share_of_unbanked": "Ready share of unbanked",
                               "ready_share_of_all_adults": "Ready share of all adults"})
    st.dataframe(show.drop(columns=["ready_sample_n"]), use_container_width=True, hide_index=True)
    country = st.selectbox("Profile of the ready-but-unbanked in:", seg["country"].tolist())
    p = prof[prof["country"] == country]
    for dim, title in [("is_female", "Gender"), ("is_rural", "Residence"), ("inc_q", "Income")]:
        q = p[p["dimension"] == dim]
        if len(q):
            st.plotly_chart(px.bar(q, x="group", y="share_of_ready", title=title,
                                   color_discrete_sequence=["#d28e45"]).update_layout(yaxis_tickformat=".0%"),
                            use_container_width=True)

# ---------------- Priority ----------------
with tabs[3]:
    st.write("A transparent weighted index (not an ML model). Change the weights and the ranking updates.")
    w1, w2, w3, w4 = st.columns(4)
    w_need = w1.slider("Unbanked share", 0.0, 1.0, 0.30, 0.05)
    w_ready = w2.slider("Ready-but-unbanked share", 0.0, 1.0, 0.30, 0.05)
    w_infra = w3.slider("Infrastructure gap", 0.0, 1.0, 0.15, 0.05)
    w_green = w4.slider("Green need", 0.0, 1.0, 0.25, 0.05)
    m = seg.merge(ind, on="country")
    m["need"] = mm(m["unbanked_share"])
    m["ready"] = mm(m["ready_share_of_all_adults"])
    m["infra_gap"] = (mm(-m["bank_branches_per_100k_adults"]) + mm(-m["atms_per_100k_adults"])) / 2
    m["green_need"] = (mm(m["emissions_intensity"]) + mm(-m["renewable_electricity_pct"])
                       + mm(-m["electricity_access_pct"])) / 3
    tot = w_need + w_ready + w_infra + w_green
    if tot == 0:
        st.warning("Set at least one weight above zero.")
    else:
        m["priority_score"] = (w_need * m["need"] + w_ready * m["ready"] + w_infra * m["infra_gap"]
                               + w_green * m["green_need"]) / tot
        m = m.sort_values("priority_score", ascending=False).reset_index(drop=True)
        m.insert(0, "rank", m.index + 1)
        st.dataframe(m[["rank", "country", "priority_score", "need", "ready", "infra_gap", "green_need"]]
                     .round(3), use_container_width=True, hide_index=True)
        m["iso3"] = m["country"].map(ISO)
        st.plotly_chart(px.choropleth(m, locations="iso3", color="priority_score", hover_name="country",
                                      scope="africa", color_continuous_scale=["#bdd5bc", "#0d5946"]),
                        use_container_width=True)
    st.caption("Green need = average of emissions intensity, low renewable share of electricity and low electricity "
               "access. These are country-level proxies, not measured business behaviour. With only 8 countries, "
               "min-max scaling exaggerates small differences, so treat ranks as indicative.")

# ---------------- Score a person ----------------
with tabs[4]:
    st.write("Enter a profile (no real personal data) to see how closely it resembles account holders.")
    a, b, c = st.columns(3)
    age = a.number_input("Age", 18, 100, 30)
    sex = a.selectbox("Gender", ["Female", "Male"])
    educ = b.selectbox("Education", [1, 2, 3], index=1,
                       format_func=lambda x: {1: "Primary or less", 2: "Secondary", 3: "Tertiary"}[x])
    inc = b.selectbox("Income quintile (1 = poorest)", [1, 2, 3, 4, 5], index=2)
    work = b.selectbox("In the workforce", ["Yes", "No"])
    res = c.selectbox("Residence", ["Rural", "Urban"])
    net = c.selectbox("Uses internet", ["Yes", "No"])
    ctry = c.selectbox("Country", info["countries"])

    def build(internet):
        return pd.DataFrame([{"is_female": int(sex == "Female"), "age": age, "educ": educ, "inc_q": inc,
                              "is_rural": int(res == "Rural"), "in_workforce": int(work == "Yes"),
                              "internet_use": internet, "economy": ctry}])[info["numeric"] + info["categorical"]]

    if st.button("Score this profile"):
        cur = float(model.predict_proba(build(int(net == "Yes")))[0, 1])
        st.metric("Similarity to account holders", f"{cur:.0%}")
        other = float(model.predict_proba(build(int(net != "Yes")))[0, 1])
        st.write(f"If internet use were **{'No' if net == 'Yes' else 'Yes'}**, the score would be {other:.0%}.")
        if net == "No":
            tip = "Low-bandwidth / USSD wallet or agent-assisted onboarding."
        elif res == "Rural":
            tip = "Agent-assisted account with a low-fee basic wallet; consider pay-as-you-go solar savings."
        else:
            tip = "Low-fee digital account with savings goals; consider an efficiency or solar loan later."
        st.info("Product idea (hypothesis, not validated): " + tip)
        st.caption("A similarity score, not a probability of qualifying, adopting or repaying.")

# ---------------- Fairness & limits ----------------
with tabs[5]:
    st.subheader("Fairness check (cut-off 0.5, out-of-fold scores)")
    st.dataframe(fair, use_container_width=True, hide_index=True)
    st.write("The model recognises fewer of the real account holders among women and rural residents "
             "(lower TPR). Used naively by a lender, it would under-serve them. A per-group cut-off or "
             "human review for these groups is the proposed mitigation. This is a descriptive check, "
             "not a fairness certification.")
    st.subheader("Limits")
    st.markdown(
        "- Cross-sectional survey: associations, not causes.\n"
        "- No repayment or default data: the score is *similarity to account holders*, not creditworthiness.\n"
        "- No phone-ownership column in this Findex file; internet use stands in for connectivity.\n"
        "- The sustainability layer is country-level proxies (emissions, renewable electricity, electricity access), "
        "not measured business behaviour. Some indicators come from different years (2020 to 2024).\n"
        "- SDG links: 8.10, 9.3, 1.4, 5.a (inclusion) and 7, 12, 13 (via proxies).")