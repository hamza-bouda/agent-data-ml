import pandas as pd 
from sklearn.datasets import fetch_openml

# telecharger les donnee 
brut = fetch_openml(data_id=45568 , as_frame = True, parser = "liac-arff")
df = brut.frame.copy()
df = df.drop(columns = ["customerID"], errors =  "ignore")


for col in ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")


# Colonnes "category" -> "object", pour que notre outil les encode
for col in df.select_dtypes(include="category").columns:
    df[col] = df[col].astype(object)

# La cible en 0/1
df["Churn"] = df["Churn"].astype(str).map({"Yes": 1, "No": 0, "1": 1, "0": 0})
assert df["Churn"].notna().all(), "Valeurs inattendues dans Churn"
df["Churn"] = df["Churn"].astype(int)   


df.to_csv("data/brut.csv", index=False)
print("OK :", df.shape)
print(df.isna().sum()[df.isna().sum() > 0])
print("Taux de churn :", round(df["Churn"].mean(), 3))