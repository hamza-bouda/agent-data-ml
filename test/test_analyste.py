import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # racine du projet

from analyste import analyser_dataset, calculer_profil


chemin = sys.argv[1] if len(sys.argv) > 1 else "data/brut.csv"   # fichier en argument, sinon Titanic

prop, fuites = analyser_dataset(chemin)           # la fonction renvoie maintenant 2 valeurs
print(prop.model_dump_json(indent=2))             # la proposition du LLM
print("FUITES SUSPECTES (calculées par le code) :", fuites)
print(calculer_profil(chemin).get("correlations_fortes"))