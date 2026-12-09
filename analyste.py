import json
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from llm import llm
from sklearn.model_selection import cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
# ---------- A) Le profil, calculé par le code ----------

def _role_colonne(serie: pd.Series) -> str:
    """Devine le rôle probable d'une colonne, avec des règles simples."""
    n = len(serie)
    nb_uniques = serie.nunique(dropna=True)
    if nb_uniques <= 1:
        return "constante"
    if pd.api.types.is_numeric_dtype(serie):
        if pd.api.types.is_integer_dtype(serie) and nb_uniques > 0.95 * n:
            return "identifiant_probable"
        if nb_uniques <= 10:
            return "numerique_discrete"        # peut être une cible de classification
        return "numerique_continue"
    if nb_uniques > 0.95 * n:
        return "identifiant_probable"
    if nb_uniques <= 50:
        return "categorielle"
    return "texte_libre_ou_haute_cardinalite"


def calculer_profil(path: str, max_colonnes: int = 60) -> dict:
    """Résume le CSV colonne par colonne (chiffres calculés par le code, pas par le LLM)."""
    df = pd.read_csv(path)
    colonnes = {}
    for col in df.columns[:max_colonnes]:      # limite pour ne pas saturer le LLM
        s = df[col]
        info = {
            "type_pandas": str(s.dtype),
            "role_probable": _role_colonne(s),
            "valeurs_uniques": int(s.nunique()),
            "manquants_pct": round(float(s.isna().mean() * 100), 1),
            "exemples": [str(v) for v in s.dropna().unique()[:5]],
        }
        if pd.api.types.is_numeric_dtype(s):
            info.update({"min": float(s.min()), "max": float(s.max()),
                         "moyenne": round(float(s.mean()), 3)})
            if s.nunique() > 10:               # outliers (méthode de l'écart interquartile)
                q1, q3 = s.quantile(0.25), s.quantile(0.75)
                iqr = q3 - q1
                hors = (s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)
                info["outliers_pct"] = round(float(hors.mean() * 100), 1)
        elif info["role_probable"] == "categorielle":
            info["repartition_top"] = {
                str(k): round(float(v), 3)
                for k, v in s.value_counts(normalize=True).head(5).items()
            }
        colonnes[col] = info

    # Corrélations fortes entre colonnes numériques (|r| >= 0.8)
    num = df.iloc[:, :max_colonnes].select_dtypes(include="number")
    paires = []
    cols_num = list(num.columns)
    for i, a in enumerate(cols_num):
        for b in cols_num[i + 1:]:
            r = num[a].corr(num[b])            # corrélation entre deux colonnes
            if pd.notna(r) and abs(r) >= 0.8:
                paires.append({"colonnes": [a, b], "correlation": round(float(r), 2)})
    paires.sort(key=lambda p: -abs(p["correlation"]))

    return {
        "lignes": len(df),
        "nb_colonnes": int(df.shape[1]),
        "doublons": int(df.duplicated().sum()),
        "correlations_fortes": paires[:15],    # limité à 15 paires
        "colonnes": colonnes,
    }

# ---------- B) Le format de réponse attendu du LLM ----------
class ColonneExclue(BaseModel):
    colonne: str
    raison: str


class CibleCandidate(BaseModel):
    colonne: str
    tache: Literal["classification", "regression"]
    justification: str
    modeles_suggeres: list[str]
    colonnes_a_exclure: list[ColonneExclue] = Field(
        description=(
            "UNIQUEMENT les colonnes dont la valeur n'est connue qu'APRÈS l'événement à prédire "
            "(résultat, statut final, numéro attribué après coup). Une forte corrélation avec la "
            "cible, un identifiant ou une colonne à haute cardinalité n'est PAS une raison. "
            "Liste vide s'il n'y en a pas."
        )
    )


class PropositionAnalyse(BaseModel):
    contexte: str = Field(description="Ce que représentent probablement les données, en 1 ou 2 phrases")
    cibles_candidates: list[CibleCandidate]
    cible_recommandee: str = Field(
        description="Nom de la cible la plus pertinente, parmi cibles_candidates")
    points_attention: list[str] = Field(
        description="3 à 5 points maximum, du plus important au moins important")
    questions_utilisateur: list[str] = Field(
        description="3 questions maximum, seulement celles qui changent la suite du travail")

# ---------- C) L'analyse par le LLM ----------

PROMPT = """Tu es un data scientist senior. Voici le profil calculé d'un fichier CSV (JSON).
Les chiffres viennent du code : ne les recalcule pas, appuie-toi dessus.

Propose :
- le contexte probable des données ;
- 1 à 3 cibles candidates (tâche, justification, modèles adaptés) et celle que tu recommandes.
  Ne propose plusieurs cibles que si elles ont un vrai intérêt métier : une seule suffit quand la
  cible évidente est claire, et une simple variable explicative n'est pas une cible ;
- pour chaque cible, uniquement les colonnes connues APRÈS l'événement à prédire (laisse la liste
  vide s'il n'y en a pas) ;
- 3 à 5 points d'attention et 3 questions maximum.

Les identifiants et colonnes constantes sont déjà gérés par le code : ne les propose pas comme
cibles. N'utilise que des noms de colonnes présents dans le profil. Appuie-toi uniquement sur le
profil (y compris correlations_fortes et outliers_pct) : n'affirme aucune corrélation ou anomalie
qui n'y figure pas.

PROFIL :
{profil}
"""
def detecter_fuites_suspectes(path: str, cible: str, tache: str, seuil: float = 0.9) -> list[dict]:
    """Colonnes qui prédisent la cible presque parfaitement à elles seules (suspect de fuite)."""
    df = pd.read_csv(path).dropna(subset=[cible])
    y = df[cible]
    if tache == "classification":
        modele = DecisionTreeClassifier(max_depth=3, random_state=0)
        metrique = "roc_auc" if y.nunique() == 2 else "balanced_accuracy"
    else:
        modele = DecisionTreeRegressor(max_depth=3, random_state=0)
        metrique = "r2"

    suspects = []
    for col in df.columns:
        if col == cible or df[col].isna().all():
            continue
        x = df[[col]].copy()
        if pd.api.types.is_numeric_dtype(x[col]):
            x[col + "__manquant"] = x[col].isna().astype(int)   # le "manquant" peut être informatif
            x[col] = x[col].fillna(x[col].median())
        else:
            x[col] = x[col].astype("category").cat.codes        # texte -> codes (manquant = -1)
        try:
            score = cross_val_score(modele, x, y, cv=3, scoring=metrique).mean()
        except ValueError:
            continue                                            # colonne inutilisable : on passe
        if score >= seuil:
            suspects.append({"colonne": col, "score": round(float(score), 3), "metrique": metrique})
    return sorted(suspects, key=lambda s: -s["score"])

def colonnes_inutiles(profil: dict) -> list[str]:
    """Colonnes à retirer quelle que soit la cible (calculé par le code)."""
    return [c for c, i in profil["colonnes"].items()
            if i["role_probable"] in ("constante", "identifiant_probable")]




def analyser_dataset(path: str) -> tuple[PropositionAnalyse, dict]:
    profil = calculer_profil(path)
    modele = llm.with_structured_output(PropositionAnalyse, method="function_calling")
    prop = modele.invoke(PROMPT.format(profil=json.dumps(profil, ensure_ascii=False)))

    # Garde-fou : le LLM ne doit pas inventer de colonnes
    cites = [c.colonne for c in prop.cibles_candidates]
    cites += [e.colonne for c in prop.cibles_candidates for e in c.colonnes_a_exclure]
    inconnues = [c for c in cites if c not in profil["colonnes"]]
    if inconnues:                                   # <- la ligne qui manquait
        raise ValueError(f"Colonnes inventées par le LLM : {inconnues}")
    if prop.cible_recommandee not in [c.colonne for c in prop.cibles_candidates]:
        raise ValueError(f"La cible recommandée n'est pas dans les candidates : {prop.cible_recommandee}")
    # Détection de fuites par le code, pour chaque cible candidate
    fuites = {c.colonne: detecter_fuites_suspectes(path, c.colonne, c.tache)
              for c in prop.cibles_candidates}
    return prop, fuites