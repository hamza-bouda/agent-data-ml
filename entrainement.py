import mlflow
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, roc_curve
from sklearn.model_selection import (KFold, StratifiedKFold, cross_val_predict, cross_val_score,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _preprocesseur(X: pd.DataFrame) -> ColumnTransformer:
    """Prépare les colonnes numériques et texte, chacune à sa façon."""
    num = X.select_dtypes(include="number").columns.tolist()
    cat = [c for c in X.columns if c not in num]
    return ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),  # manquants -> médiane + indicateur
            ("scaler", StandardScaler()),                                      # mise à l'échelle
        ]), num),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),              # manquants -> valeur la plus fréquente
            ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=10,
                                     sparse_output=False)),                    # texte -> colonnes 0/1
        ]), cat),
    ])


def _modeles(tache: str) -> dict:
    """Un modèle de référence (baseline) et 3 modèles candidats."""
    if tache == "classification":
        return {
            "baseline_majoritaire": DummyClassifier(strategy="most_frequent"),
            "logistique": LogisticRegression(max_iter=1000, class_weight="balanced"),
            "random_forest": RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                    random_state=42, n_jobs=-1),
            "boosting": HistGradientBoostingClassifier(random_state=42),
        }
    return {
        "baseline_moyenne": DummyRegressor(strategy="mean"),
        "ridge": Ridge(),
        "random_forest": RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1),
        "boosting": HistGradientBoostingRegressor(random_state=42),
    }


def entrainer_et_comparer(path: str, cible: str, tache: str,
                          colonnes_a_exclure: list[str] | None = None, cv: int = 5) -> dict:
    """Compare plusieurs modèles par validation croisée et logge tout dans MLflow."""
    df = pd.read_csv(path).dropna(subset=[cible])            # on ne peut pas apprendre sans cible
    exclure = [c for c in (colonnes_a_exclure or []) if c in df.columns and c != cible]
    y = df[cible]
    X = df.drop(columns=[cible] + exclure)
    cat_cols = X.select_dtypes(exclude="number").columns
    X[cat_cols] = X[cat_cols].astype(object)                  # types texte uniformes pour scikit-learn

    if tache == "classification":
        binaire = y.nunique() == 2
        scoring = {"f1_macro": "f1_macro", "balanced_accuracy": "balanced_accuracy"}
        if binaire:
            scoring["roc_auc"] = "roc_auc"
        principale = "roc_auc" if binaire else "f1_macro"
        decoupage = StratifiedKFold(cv, shuffle=True, random_state=42)   # garde les proportions de classes
    else:
        scoring = {"r2": "r2", "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error"}
        principale = "r2"
        decoupage = KFold(cv, shuffle=True, random_state=42)

    mlflow.set_experiment("agent-data-ml")
    resultats = {}
    with mlflow.start_run(run_name=f"{cible}_{tache}"):
        mlflow.log_params({"cible": cible, "tache": tache, "cv": cv, "nb_lignes": len(df),
                           "variables_exclues": ",".join(exclure)})
        for nom, modele in _modeles(tache).items():
            pipe = Pipeline([("prep", _preprocesseur(X)), ("modele", modele)])
            brut = cross_validate(pipe, X, y, cv=decoupage, scoring=scoring)
            metriques = {}
            for m in scoring:
                valeurs = brut[f"test_{m}"]
                if m in ("rmse", "mae"):
                    valeurs = -valeurs                        # scikit-learn renvoie ces erreurs en négatif
                metriques[m] = {"moyenne": round(float(valeurs.mean()), 4),
                                "ecart_type": round(float(valeurs.std()), 4)}
            resultats[nom] = metriques
            with mlflow.start_run(run_name=nom, nested=True):  # un sous-run par modèle
                mlflow.log_param("modele", nom)
                mlflow.log_metrics({f"{m}_moyenne": d["moyenne"] for m, d in metriques.items()})

    candidats = {n: r for n, r in resultats.items() if not n.startswith("baseline")}
    meilleur = max(candidats, key=lambda n: candidats[n][principale]["moyenne"])
    return {
        "cible": cible, "tache": tache, "metrique_principale": principale,
        "nb_lignes": len(df), "nb_variables": int(X.shape[1]), "variables_exclues": exclure,
        "resultats": resultats, "meilleur_modele": meilleur,
    }

def diagnostiquer(path: str, cible: str, tache: str, colonnes_a_exclure: list[str],
                  nom_modele: str, cv: int = 5, max_lignes: int = 20000) -> dict:
    """Diagnostics du modèle choisi, calculés par le code : plis, importance des variables,
    matrice de confusion / ROC (classification) ou prédit vs réel (régression)."""
    df = pd.read_csv(path).dropna(subset=[cible])
    if len(df) > max_lignes:
        df = df.sample(max_lignes, random_state=42)            # limite le temps de calcul
    exclure = [c for c in colonnes_a_exclure if c in df.columns and c != cible]
    y = df[cible]
    X = df.drop(columns=[cible] + exclure)
    cat_cols = X.select_dtypes(exclude="number").columns
    X[cat_cols] = X[cat_cols].astype(object)
    pipe = Pipeline([("prep", _preprocesseur(X)), ("modele", _modeles(tache)[nom_modele])])

    classif = tache == "classification"
    binaire = classif and y.nunique() == 2
    scoring = ("roc_auc" if binaire else "f1_macro") if classif else "r2"
    decoupage = (StratifiedKFold if classif else KFold)(cv, shuffle=True, random_state=42)
    sortie = {"modele": nom_modele, "metrique": scoring,
              "scores_par_pli": [round(float(v), 4) for v in cross_val_score(pipe, X, y, cv=decoupage, scoring=scoring)]}

    # Importance des variables : permutation sur un jeu de test, par colonne d'origine
    strat = y if classif and y.value_counts().min() >= 2 else None
    X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=strat)
    pipe.fit(X_app, y_app)
    imp = permutation_importance(pipe, X_test, y_test, scoring=scoring, n_repeats=5, random_state=42)
    ordre = np.argsort(-imp.importances_mean)[:10]
    sortie["importance_variables"] = [{"colonne": X.columns[i], "importance": round(float(imp.importances_mean[i]), 4),
                                       "ecart_type": round(float(imp.importances_std[i]), 4)} for i in ordre]

    if classif:
        pred = cross_val_predict(pipe, X, y, cv=decoupage)
        classes = sorted(y.unique(), key=str)
        sortie["matrice_confusion"] = {"classes": [str(c) for c in classes],
                                       "valeurs": confusion_matrix(y, pred, labels=classes).tolist()}
        if binaire:
            proba = cross_val_predict(pipe, X, y, cv=decoupage, method="predict_proba")[:, 1]
            fpr, tpr, _ = roc_curve(y, proba, pos_label=sorted(y.unique())[1])
            pas = max(1, len(fpr) // 60)                       # courbe allégée (~60 points)
            sortie["roc"] = {"fpr": [round(float(v), 4) for v in fpr[::pas]],
                             "tpr": [round(float(v), 4) for v in tpr[::pas]]}
    else:
        pred = cross_val_predict(pipe, X, y, cv=decoupage)
        idx = np.random.RandomState(42).permutation(len(y))[:300]
        sortie["predit_vs_reel"] = [{"reel": round(float(y.iloc[i]), 4), "predit": round(float(pred[i]), 4)} for i in idx]
        sortie["residus"] = {"moyenne": round(float(np.mean(y - pred)), 4),
                             "ecart_type": round(float(np.std(y - pred)), 4)}
    return sortie
