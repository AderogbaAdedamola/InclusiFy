import streamlit as st
from src.ui import apply_style, cached_csv, page_header, require_ready, sidebar_country_filter

st.set_page_config(page_title="InclusiFy | Opportunity Finder", page_icon="◌", layout="wide")
apply_style(); selected = sidebar_country_filter(); require_ready()
page_header("03 / Opportunity", "Find the reachable gap.", "A model-based similarity segment among respondents without an account. It is not a forecast of adoption, qualification, or individual eligibility.")
summary = cached_csv("outputs/opportunity_segments.csv")
profiles = cached_csv("outputs/opportunity_profiles.csv")
countries = summary["country"].tolist()
default = countries.index(selected) if selected in countries else 0
country = st.selectbox("Market", countries, index=default)
row = summary.loc[summary.country.eq(country)].iloc[0]
a, b, c = st.columns(3)
a.metric("Weighted unbanked adults", f"{row.unbanked_adults_weighted:,.0f}")
b.metric("Ready-but-unbanked share", f"{row.ready_but_unbanked_share:.1%}")
c.metric("Weighted segment estimate", f"{row.ready_but_unbanked_weighted:,.0f}")
st.caption(f"Threshold: {row.threshold:.2f} · underlying sample n={int(row.sample_unbanked_n):,}. Weighted sums depend on the supplied survey weight definition.")
part = profiles[profiles.country.eq(country)]
st.markdown("#### Segment profile")
if part.empty:
    st.info("No profile categories were available for this market in the supplied data.")
else:
    st.dataframe(part[["dimension", "group", "weighted_ready_count", "weighted_share_of_ready", "sample_n"]], use_container_width=True, hide_index=True)
    st.download_button("Download country segment aggregates (CSV)", part.to_csv(index=False).encode("utf-8"), file_name=f"{country.lower().replace(' ', '_')}_opportunity_aggregates.csv", mime="text/csv")
st.markdown('<div class="note">This is a similarity score from survey associations, not proof of adoption, creditworthiness, or verified product demand. No personal identifiers are included in downloads.</div>', unsafe_allow_html=True)
