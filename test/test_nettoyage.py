
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # racine du projet

from nettoyage import executer_nettoyage, valider_sortie, verifier_code

script = "data/nettoyage_test.py"
code = open(script, encoding="utf-8").read()

print("Vérification du code :", verifier_code(code))
print("Exécution :", executer_nettoyage(script, "data/brut.csv", "data/telco_propre.csv"))
print("Validation :", valider_sortie("data/brut.csv", "data/telco_propre.csv", "Churn"))