
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # racine du projet

from analyste import analyser_dataset
from nettoyage import nettoyer_avec_agent

chemin, sortie = sys.argv[1], sys.argv[2]
prop, fuites = analyser_dataset(chemin)
cible = prop.cible_recommandee


def approuver(code: str) -> bool:
    print("\n----- SCRIPT PROPOSÉ -----\n" + code + "\n--------------------------")
    return input("Exécuter ce script ? (o/n) ").strip().lower() == "o"


res = nettoyer_avec_agent(chemin, cible, prop.points_attention, sortie, approuver)
print({k: v for k, v in res.items() if k != "code"})