import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # racine du projet

import tempfile
import pandas as pd
from nettoyage import resumer_modifications

with tempfile.TemporaryDirectory() as dossier:
    avant_csv = os.path.join(dossier, "avant.csv")
    apres_csv = os.path.join(dossier, "apres.csv")

    # --- Cas 1 : même nombre de lignes ---
    avant = pd.DataFrame({
        "a": [1, 2, 3, 4, 5],
        "b": ["x", "y", "z", "x", "y"],
        "c": [1.0, None, 3.0, 4.0, 5.0],       # un NaN, conservé tel quel
        "inutile": [0, 0, 0, 0, 0],            # sera supprimée
    })
    apres = avant.drop(columns=["inutile"]).copy()
    apres["nouvelle"] = [9, 9, 9, 9, 9]        # colonne ajoutée
    apres.loc[[0, 1, 2], "b"] = "W"            # 3 valeurs modifiées dans b
    avant.to_csv(avant_csv, index=False)
    apres.to_csv(apres_csv, index=False)

    r = resumer_modifications(avant_csv, apres_csv)
    assert r["lignes_avant"] == 5 and r["lignes_apres"] == 5
    assert r["colonnes_supprimees"] == ["inutile"]
    assert r["colonnes_ajoutees"] == ["nouvelle"]
    assert r["valeurs_modifiees_par_colonne"] == {"b": 3}   # a et c (NaN conservé) absentes
    print("Cas 1 OK :", r)

    # --- Cas 2 : lignes supprimées -> pas de comparaison cellule par cellule ---
    apres2 = avant.iloc[:3]
    apres2.to_csv(apres_csv, index=False)
    r = resumer_modifications(avant_csv, apres_csv)
    assert r["lignes_avant"] == 5 and r["lignes_apres"] == 3
    assert r["valeurs_modifiees_par_colonne"] == {}
    print("Cas 2 OK :", r)

print("Tous les tests passent.")
