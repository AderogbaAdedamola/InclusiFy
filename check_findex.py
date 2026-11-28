import pandas as pd

df = pd.read_csv("Inclusify/data/raw/findex.csv", low_memory=False)  # use the same path as test_script.py

print("YEARS:", df["year"].unique())

africa = df[df["regionwb"].astype(str).str.contains("Africa", case=False)]
print("\nAFRICAN ECONOMIES:")
print(africa["economy"].value_counts().to_string())

cols = ["account", "female", "age", "educ", "inc_q", "emp_in", "urbanicity", "internet_use", "wgt"]
print("\nMISSING SHARE (African economies):")
print(africa[cols].isna().mean().round(3).to_string())

for c in ["account", "educ", "inc_q", "emp_in", "urbanicity", "internet_use"]:
    print(f"\n{c}:", africa[c].value_counts(dropna=False).to_dict())