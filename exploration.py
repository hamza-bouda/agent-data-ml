import numpy as np
import pandas as pd

from analyste import calculer_profil


def apercu_donnees(path: str, nb_lignes: int = 5, nb_classes: int = 10) -> dict:
    """Aperçu d'un CSV avant analyse : tout est calculé par le code (aucun LLM)."""
    df = pd.read_csv(path)
    profil = calculer_profil(path)
    colonnes = []
    for nom, info in profil["colonnes"].items():
        s = df[nom]
        ligne = {"nom": nom, **info}
        if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:   # petit histogramme pour les numériques
            comptes, bornes = np.histogram(s.dropna(), bins=nb_classes)
            ligne["histogramme"] = {"comptes": comptes.tolist(), "min": float(bornes[0]), "max": float(bornes[-1])}
        colonnes.append(ligne)
    return {
        "lignes": profil["lignes"], "nb_colonnes": profil["nb_colonnes"], "doublons": profil["doublons"],
        "manquants_total_pct": round(float(df.isna().mean().mean() * 100), 1),
        "correlations_fortes": profil["correlations_fortes"],
        "colonnes": colonnes,
        "echantillon": {"colonnes": list(df.columns),
                        "lignes": df.head(nb_lignes).astype(object).where(df.head(nb_lignes).notna(), "").astype(str).values.tolist()},
    }
