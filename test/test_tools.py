import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # racine du projet

from tools import profiler_csv, nettoyer_donnees, entrainer_modele

print(profiler_csv("data/brut.csv"))
print(nettoyer_donnees("data/brut.csv", "data/propre.csv", cible="Churn"))
print(entrainer_modele("data/propre.csv", cible="Churn"))