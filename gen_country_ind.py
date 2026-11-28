import os, requests, pandas as pd

COUNTRIES = {
    "NGA": "Nigeria", "KEN": "Kenya", "GHA": "Ghana", "ZAF": "South Africa",
    "ETH": "Ethiopia", "TZA": "Tanzania", "UGA": "Uganda", "SEN": "Senegal",
}

INDICATORS = {
    "bank_branches_per_100k_adults": "FB.CBK.BRCH.P5",
    "atms_per_100k_adults":          "FB.ATM.TOTL.P5",
    "emissions_intensity":           "EN.GHG.CO2.RT.GDP.PP.KD",
    "renewable_electricity_pct":     "EG.ELC.RNEW.ZS",
    "electricity_access_pct":        "EG.ELC.ACCS.ZS",
}

rows = {iso: {"country": name, "iso3": iso} for iso, name in COUNTRIES.items()}
codes = ";".join(COUNTRIES)

for col, code in INDICATORS.items():
    url = f"https://api.worldbank.org/v2/country/{codes}/indicator/{code}"
    r = requests.get(url, params={"format": "json", "mrnev": 1, "per_page": 100}, timeout=30)
    data = r.json()
    if len(data) < 2 or not data[1]:
        print(f"!! No data returned for {col} ({code})")
        continue
    for item in data[1]:
        iso = item["countryiso3code"]
        if iso in rows and item["value"] is not None:
            rows[iso][col] = item["value"]
            rows[iso][f"{col}_year"] = item["date"]

os.makedirs("Inclusify/data/raw", exist_ok=True)
df = pd.DataFrame(rows.values())
df.to_csv("Inclusify/data/raw/country_indicators.csv", index=False)
print(df.T.to_string())