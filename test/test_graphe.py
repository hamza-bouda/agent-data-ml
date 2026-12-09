"""Test du graphe complet SANS réseau : un faux LLM remplace DeepSeek."""
import os, sys
RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)                                   # racine du projet
os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"

import tempfile
import uuid
import numpy as np
import pandas as pd
from langgraph.types import Command

import analyste, nettoyage, rapport
from analyste import PropositionAnalyse, CibleCandidate
from entrainement import diagnostiquer
from graphe import construire_graphe

SCRIPT_OK = '''import pandas as pd
def nettoyer(df):
    df["texte_num"] = pd.to_numeric(df["texte_num"].str.replace("v", ""), errors="coerce")
    return df
'''
SCRIPT_V2 = SCRIPT_OK.replace("return df", "df = df.drop_duplicates()\n    return df")
RAPPORT_FAUX = "## Résumé\nTest.\n## Préparation des données\nOn a converti `texte_num`. Score 42,4242.\n"
RAPPORT_BON = "## Résumé\nTest.\n## Préparation des données\nOn a converti `texte_num`.\n"


class FauxLLM:
    """Répond selon le type de prompt et garde la trace des appels."""
    def __init__(self):
        self.prompts = []
        self.scripts = []

    def with_structured_output(self, *a, **k):
        prop = PropositionAnalyse(
            contexte="Données synthétiques de test.",
            cibles_candidates=[CibleCandidate(colonne="y", tache="classification",
                                              justification="Cible binaire.", modeles_suggeres=["logistique"], colonnes_a_exclure=[])],
            cible_recommandee="y", points_attention=["Point 1"], questions_utilisateur=["Question ?"])
        return type("S", (), {"invoke": lambda self, p: prop})()

    def invoke(self, prompt):
        self.prompts.append(prompt)
        if "script Python de nettoyage" in prompt:
            self.scripts.append(prompt)
            code = SCRIPT_V2 if "REMARQUE-TEST" in prompt else SCRIPT_OK
            return type("R", (), {"content": code})()
        nb_rapports = sum("rédige un rapport" in p for p in self.prompts)
        texte = RAPPORT_BON if "NON CONFIRMÉES" in prompt or nb_rapports > 1 else RAPPORT_FAUX
        return type("R", (), {"content": texte})()


def jeu_de_donnees(chemin):
    rng = np.random.RandomState(0)
    x1 = rng.randn(300)
    y = (x1 + 0.5 * rng.randn(300) > 0).astype(int)
    pd.DataFrame({"x1": x1, "x2": rng.randn(300), "cat": rng.choice(list("abc"), 300),
                  "texte_num": "v" + pd.Series(rng.randint(0, 50, 300)).astype(str), "fuite": y, "y": y}).to_csv(chemin, index=False)


def lancer(graphe, entree, reponses):
    """Fait tourner le graphe en répondant aux interruptions ; renvoie (résultat final, interruptions vues)."""
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 25}
    vues, res = [], graphe.invoke(entree, config)
    while "__interrupt__" in res:
        payload = res["__interrupt__"][0].value
        vues.append(payload)
        res = graphe.invoke(Command(resume=reponses.pop(0)), config)
    return res, vues


CIBLE = {"cible": "y", "exclues": [], "notes": "Précision utilisateur."}
OUI = {"approuve": True}

with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as dossier:
    os.chdir(dossier)
    os.makedirs("data")
    jeu_de_donnees("jeu.csv")
    faux = FauxLLM()
    analyste.llm = nettoyage.llm = rapport.llm = faux      # remplace le vrai LLM dans chaque module
    graphe = construire_graphe()

    # 1) Parcours complet : 2 interruptions, script sauvegardé, rapport vérifié et régénéré
    res, vues = lancer(graphe, {"chemin": "jeu.csv"}, [CIBLE, OUI])
    assert [v["type"] for v in vues] == ["cible", "script"]
    assert os.path.exists("data/scripts/jeu_nettoyage.py")
    assert os.path.exists("jeu_rapport.md") and res["fichier_rapport"] == "jeu_rapport.md"
    assert "fuite" in res["resultats"]["variables_exclues"]             # fuite détectée par le code
    assert "texte_num" in res["modifications"]["types_modifies"]       # conversion de type constatée
    assert res["modifications"]["valeurs_modifiees_par_colonne"].get("texte_num") == 300
    assert res["exemples"]["texte_num"][0]["avant"].startswith("v")
    assert res["modifications"]["comparaison_cellules"] is True
    assert res["avertissements"] == [] and "42,4242" not in res["rapport"]   # nombre inventé -> régénéré
    assert "Précision utilisateur" in faux.scripts[0]                   # les notes arrivent au nettoyage
    assert res["diagnostics"]["importance_variables"] and res["diagnostics"]["matrice_confusion"]
    print("1 OK : parcours complet")

    # 2) Rejouer : le script sauvegardé est exécuté sans nouvelle génération ni question « script »
    avant = len(faux.scripts)
    res, vues = lancer(graphe, {"chemin": "jeu.csv", "rejouer": True}, [CIBLE])
    assert [v["type"] for v in vues] == ["cible"] and len(faux.scripts) == avant
    assert res["resultats"]
    print("2 OK : rejeu sans LLM de génération")

    # 3) Script modifié et interdit -> nouvelle question avec erreur ; puis script modifié valide exécuté
    interdit = "import os\ndef nettoyer(df):\n    return df\n"
    res, vues = lancer(graphe, {"chemin": "jeu.csv"},
                       [CIBLE, {"approuve": True, "code": interdit}, {"approuve": True, "code": SCRIPT_V2}])
    assert len(vues) == 3 and "interdit" in vues[2]["erreur"].lower()
    assert "drop_duplicates" in open("data/scripts/jeu_nettoyage.py").read()
    print("3 OK : script modifié inspecté")

    # 4) Refus avec remarque -> nouveau script généré en tenant compte de la remarque
    faux.scripts.clear()
    res, vues = lancer(graphe, {"chemin": "jeu.csv"},
                       [CIBLE, {"approuve": False, "remarque": "REMARQUE-TEST"}, OUI])
    assert len(faux.scripts) == 2 and "REMARQUE-TEST" in faux.scripts[1] and res["resultats"]
    print("4 OK : refus avec remarque -> régénération")

    # 5) Refus sans remarque -> arrêt propre, pas d'entraînement
    res, vues = lancer(graphe, {"chemin": "jeu.csv"}, [CIBLE, {"approuve": False}])
    assert res["rapport"].startswith("Nettoyage non abouti") and not res.get("resultats")
    print("5 OK : refus simple")

    # 6) verifier_rapport : colonne non touchée et nombre inventé sont signalés
    modifs = {"comparaison_cellules": True, "colonnes_supprimees": [], "colonnes_ajoutees": [],
              "valeurs_modifiees_par_colonne": {}, "types_modifies": {}}
    pb = rapport.verifier_rapport("## Préparation des données\nOn a nettoyé `x1`. Score 0,9999.\n",
                                  "0.5 0.86", modifs, ["x1"])
    assert len(pb) == 2, pb
    assert rapport.verifier_rapport("## Résultats\nScore 0,86 sur 5 plis.\n", "0.8639", modifs, ["x1"]) == []
    print("6 OK : verifier_rapport")

    # 7) Diagnostics en régression
    reg = pd.DataFrame({"a": np.arange(200) * 1.0, "b": np.random.RandomState(1).randn(200)})
    reg["cible"] = 2 * reg["a"] + reg["b"]
    reg.to_csv("reg.csv", index=False)
    d = diagnostiquer("reg.csv", "cible", "regression", [], "ridge")
    assert d["predit_vs_reel"] and d["importance_variables"][0]["colonne"] == "a" and len(d["scores_par_pli"]) == 5
    print("7 OK : diagnostics en régression")

    os.chdir(RACINE)
print("Tous les tests du graphe passent.")
