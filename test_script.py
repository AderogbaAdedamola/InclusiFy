import pandas as pd
df = pd.read_csv("Inclusify/data/raw/findex.csv", low_memory=False)
print(df.shape)
print(list(df.columns))
print(df["economy"].value_counts().head(20))   # change "economy" if the column name differs