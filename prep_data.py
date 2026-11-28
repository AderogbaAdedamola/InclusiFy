import os
import pandas as pd

COUNTRIES = ["Nigeria", "Kenya", "Ghana", "South Africa",
             "Ethiopia", "Tanzania", "Uganda", "Senegal"]

df = pd.read_csv("Inclusify/data/raw/findex.csv", low_memory=False)
df = df[df["economy"].isin(COUNTRIES)].copy()
print("Rows after filtering countries:", len(df))

# Keep only safe columns (no account-derived leakage columns)
keep = ["economy", "wgt", "account", "female", "age", "educ", "inc_q",
        "emp_in", "urbanicity", "internet_use",
        "saved", "borrowed", "pay_utilities"]          # last three: descriptive proxies only
df = df[[c for c in keep if c in df.columns]].copy()

# Drop rows with no target
df = df.dropna(subset=["account"])

# Fill the few missing values (educ ~0.5%, inc_q ~2%) with the most common value per country
for c in ["educ", "inc_q", "urbanicity"]:
    df[c] = df.groupby("economy")[c].transform(lambda s: s.fillna(s.mode().iloc[0] if not s.mode().empty else 0))

# Clear, readable 0/1 columns
df["is_female"]    = (df["female"] == 1).astype(int)   # CHECK below that this is right
df["is_rural"]     = (df["urbanicity"] == 1).astype(int)
df["in_workforce"] = (df["emp_in"] == 1).astype(int)

# Sanity checks: we expect women, rural people and poorer people to have LOWER account rates
def rate(g): return round((g["account"] * g["wgt"]).sum() / g["wgt"].sum(), 3)
print("\nRaw 'female' values:", df["female"].value_counts().to_dict())
print("Account rate where is_female=1:", rate(df[df.is_female == 1]), "| is_female=0:", rate(df[df.is_female == 0]))
print("Account rate where is_rural=1: ", rate(df[df.is_rural == 1]),  "| is_rural=0: ", rate(df[df.is_rural == 0]))
print("\nAccount rate by income quintile:\n", df.groupby("inc_q").apply(rate).to_string())
print("\nAccount rate by country:\n", df.groupby("economy").apply(rate).to_string())

os.makedirs("Inclusify/data/processed", exist_ok=True)
out = df[["economy", "wgt", "account", "is_female", "age", "educ", "inc_q",
          "is_rural", "in_workforce", "internet_use", "saved", "borrowed", "pay_utilities"]]
out.to_csv("Inclusify/data/processed/model_table.csv", index=False)
print("\nSaved Inclusify/data/processed/model_table.csv", out.shape)