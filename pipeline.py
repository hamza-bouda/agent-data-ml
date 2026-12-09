import sys

from analyste import analyser_dataset, calculer_profil, colonnes_inutiles
from entrainement import entrainer_et_comparer
from nettoyage import nettoyer_avec_agent
from rapport import rediger_rapport

chemin = sys.argv[1]
propre = chemin.replace(".csv", "_propre.csv")

# 1) Analyse
prop, fuites = analyser_dataset(chemin)
cible = next(c for c in prop.cibles_candidates if c.colonne == prop.cible_recommandee)
print(f"Cible retenue : {cible.colonne} ({cible.tache})")

# 2) Nettoyage (avec ta validation)
def approuver(code: str) -> bool:
    print("\n----- SCRIPT PROPOSÉ -----\n" + code + "\n--------------------------")
    return input("Exécuter ce script ? (o/n) ").strip().lower() == "o"

net = nettoyer_avec_agent(chemin, cible.colonne, prop.points_attention, propre, approuver)
if not net["ok"]:
    sys.exit(f"Nettoyage non abouti : {net.get('raison')}")

# 3) Entraînement : fuites (LLM + code) et identifiants/constantes (code)
exclues = [e.colonne for e in cible.colonnes_a_exclure]
exclues += [f["colonne"] for f in fuites.get(cible.colonne, [])]
exclues += colonnes_inutiles(calculer_profil(propre))
res = entrainer_et_comparer(propre, cible.colonne, cible.tache, exclues)

# 4) Rapport
rapport = rediger_rapport(prop.contexte, prop.points_attention, net["code"],
                          net["modifications"], res)
fichier = chemin.replace(".csv", "_rapport.md")
with open(fichier, "w", encoding="utf-8") as f:
    f.write(rapport)
print("\n" + rapport + f"\n\n(Rapport enregistré dans {fichier})")