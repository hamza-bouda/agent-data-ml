import json
import pandas as pd
import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

import functools

def sans_plantage(fonction):
    """Si l'outil plante, renvoie l'erreur en texte au lieu de faire planter l'agent."""
    @functools.wraps(fonction)                 # garde le nom, la docstring et les types de l'outil
    def enveloppe(*args, **kwargs):
        try:
            return fonction(*args, **kwargs)   # on exécute l'outil normalement
        except Exception as e:                 # n'importe quelle erreur (fichier absent, colonne inconnue...)
            return json.dumps({"erreur": f"{type(e).__name__}: {e}"}, ensure_ascii=False)
    return enveloppe


def _lire_csv(path: str):
    """Retourne (dataframe, None) ou (None, message d'erreur en JSON)."""
    try:
        return pd.read_csv(path), None
    except FileNotFoundError:
        return None, json.dumps({"erreur": f"Fichier introuvable : {path}"}, ensure_ascii=False)

@sans_plantage
def profiler_csv(path: str) -> str:
    """Décrit un CSV : lignes, types, valeurs manquantes, doublons."""
    df, erreur = _lire_csv(path)
    if erreur:
        return erreur                         # lecture seule : on ne modifie jamais la source
    rapport = {
        "lignes": len(df),
        "types": {c: str(t) for c, t in df.dtypes.items()},
        "valeurs_manquantes": {c: int(n) for c, n in df.isna().sum().items() if n > 0},
        "doublons": int(df.duplicated().sum()),
    }
    return json.dumps(rapport, ensure_ascii=False)  # JSON texte : facile à lire pour un LLM

@sans_plantage
def nettoyer_donnees(path: str, sortie: str, cible: str) -> str:
    """Supprime les doublons, impute les manquants, encode les colonnes texte."""
    df, erreur = _lire_csv(path)
    if erreur:
        return erreur
    avant = len(df)
    df = df.drop_duplicates()                      # 1) doublons

    for col in df.columns:                         # 2) valeurs manquantes
        if df[col].isna().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())   # numérique -> médiane
            else:
                df[col] = df[col].fillna(df[col].mode()[0])  # texte -> valeur la plus fréquente

    # 3) colonnes texte -> colonnes 0/1 (on ne touche pas à la cible)
    cat = [c for c in df.select_dtypes(include=["object", "category"]).columns if c != cible]
    df = pd.get_dummies(df, columns=cat, drop_first=True, dtype=int)

    df.to_csv(sortie, index=False)                 # on écrit dans un NOUVEAU fichier
    return json.dumps({
        "fichier_propre": sortie,
        "doublons_supprimes": avant - len(df),
        "nb_colonnes_finales": df.shape[1],
    }, ensure_ascii=False)

@sans_plantage
def entrainer_modele(path: str, cible: str) -> str:
    """Entraîne un RandomForest et logge les résultats dans MLflow."""
    df, erreur = _lire_csv(path)
    if erreur:
        return erreur
    X = df.drop(columns=[cible])                   # variables explicatives
    y = df[cible]                                  # variable à prédire (0/1)
    X_tr, X_te, y_tr, y_te = train_test_split(     # 80 % entraînement / 20 % test
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    mlflow.set_experiment("agent-data-ml")         # regroupe les runs sous un même nom
    with mlflow.start_run():                       # un run = une trace d'entraînement
        modele = RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=42
        )                                          # "balanced" compense les 27 % de churn
        modele.fit(X_tr, y_tr)                     # apprentissage
        pred = modele.predict(X_te)                # prédictions sur le test
        metriques = {
            "accuracy": round(accuracy_score(y_te, pred), 4),
            "f1": round(f1_score(y_te, pred), 4),
        }
        mlflow.log_param("n_estimators", 100)      # on enregistre les réglages...
        mlflow.log_metrics(metriques)              # ...et les résultats
        return json.dumps({
        **metriques,                                           # accuracy et f1
        "modele": "RandomForest, 100 arbres, class_weight=balanced",
        "part_test": 0.2,
        "nb_variables": X.shape[1],
    }, ensure_ascii=False)