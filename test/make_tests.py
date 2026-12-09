from sklearn.datasets import fetch_openml, load_diabetes

load_diabetes(as_frame=True).frame.to_csv("data/diabete.csv", index=False)   # 100 % numérique, régression

titanic = fetch_openml("titanic", version=1, as_frame=True, parser="liac-arff").frame
titanic.to_csv("data/titanic.csv", index=False)                              # contient des colonnes qui fuient