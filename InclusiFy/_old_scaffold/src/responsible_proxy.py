import pandas as pd
from InclusiFy.old_scalfold.config import OUTPUT_DIR
from src.data_prep import load_findex

PROXY_FIELDS = {
    "digital_payments": ["digital_payments", "digital_payment", "made_digital_payment", "pay_digital", "any_dig_payment", "any_digital_payment"],
    "formal_saving": ["formal_saving", "saved_formally", "saved_at_financial_institution", "saved_financial_institution", "save_fins", "save_financial_institution"],
    "digital_utility_payment": ["digital_utility_payment", "paid_utility_bills_digitally", "utility_bills_digital", "utility_payment_digital", "paid_utility_bill_dig", "pay_util_bill_digital"],
}


def build_responsible_proxy(data=None):
    data = load_findex() if data is None else data.copy()
    available = [field for field in PROXY_FIELDS if field in data.columns]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if len(available) != len(PROXY_FIELDS):
        missing = sorted(set(PROXY_FIELDS) - set(available))
        status = ("No complete responsible-finance readiness proxy was calculated. Missing optional anonymised Findex fields: "
                  + ", ".join(missing) + ". Provide suitable codebook-mapped fields for digital payments, formal saving, and digital utility-bill payment.")
        (OUTPUT_DIR / "responsible_proxy_status.txt").write_text(status + "\n", encoding="utf-8")
        print(status)
        return None
    components = data[available].apply(pd.to_numeric, errors="coerce")
    proxy = data[["country", "survey_weight"]].copy()
    proxy["responsible_finance_readiness_proxy"] = components.mean(axis=1, skipna=False)
    rows = []
    for country, group in proxy.dropna(subset=["responsible_finance_readiness_proxy"]).groupby("country"):
        total_weight = group["survey_weight"].sum()
        rows.append({"country": country,
                     "weighted_proxy_mean": (group["responsible_finance_readiness_proxy"] * group["survey_weight"]).sum() / total_weight,
                     "sample_n": len(group)})
    summary = pd.DataFrame(rows, columns=["country", "weighted_proxy_mean", "sample_n"])
    summary.to_csv(OUTPUT_DIR / "responsible_finance_proxy.csv", index=False)
    if summary.empty:
        status = "The three optional fields exist, but no respondents have complete values; no proxy summary is available."
    else:
        status = "Proxy calculated from the three available survey fields; not verified environmental performance and not a causal measure."
    (OUTPUT_DIR / "responsible_proxy_status.txt").write_text(status + "\n", encoding="utf-8")
    return summary
