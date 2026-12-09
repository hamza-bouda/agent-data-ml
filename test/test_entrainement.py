
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # racine du projet

import json
from analyste import calculer_profil, colonnes_inutiles
from entrainement import entrainer_et_comparer

chemin, cible, tache = sys.argv[1], sys.argv[2], sys.argv[3]
exclues = sys.argv[4].split(",") if len(sys.argv) > 4 else []   # colonnes à exclure (fuites)
exclues += colonnes_inutiles(calculer_profil(chemin))            # + identifiants/constantes (code)

res = entrainer_et_comparer(chemin, cible, tache, exclues)
print(json.dumps(res, indent=2, ensure_ascii=False))