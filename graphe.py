from pathlib import Path
from typing import TypedDict

import pandas as pd

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, START, END
from langgraph.types import interrupt

from analyste import analyser_dataset, calculer_profil, colonnes_inutiles
from entrainement import diagnostiquer as calculer_diagnostics, entrainer_et_comparer
from nettoyage import (exemples_modifications, generer_code, nettoyer_avec_agent,
                       rejouer_nettoyage, verifier_code)
from rapport import rediger_rapport_verifie


class Etat(TypedDict, total=False):
    chemin: str
    rejouer: bool            # True = rejouer le script sauvegardé, sans appel LLM
    proposition: dict        # PropositionAnalyse (sous forme de dict)
    fuites: dict
    cible: dict              # {"colonne", "tache", "exclues", "notes" (choisies par l'utilisateur)}
    chemin_propre: str
    code_nettoyage: str
    modifications: dict
    exemples: dict           # exemples avant -> après (affichage)
    resultats: dict
    diagnostics: dict        # importance des variables, matrice de confusion, etc.
    rapport: str
    avertissements: list     # affirmations du rapport non confirmées par le code
    fichier_rapport: str


def chemin_script(chemin: str) -> Path:
    """Où est sauvegardé le script de nettoyage approuvé pour ce CSV."""
    return Path("data/scripts") / f"{Path(chemin).stem}_nettoyage.py"


def analyser(etat: Etat) -> dict:
    prop, fuites = analyser_dataset(etat["chemin"])
    return {"proposition": prop.model_dump(), "fuites": fuites}


def valider_cible(etat: Etat) -> dict:
    """INTERRUPTION 1 : l'utilisateur choisit la cible et des colonnes à exclure."""
    prop = etat["proposition"]
    choix = interrupt({"type": "cible", "proposition": prop, "fuites": etat["fuites"]})
    cand = next(c for c in prop["cibles_candidates"] if c["colonne"] == choix["cible"])
    return {"cible": {"colonne": cand["colonne"], "tache": cand["tache"],
                      "exclues": choix["exclues"], "notes": choix.get("notes", "").strip()}}


# Mémo des scripts générés : si le nœud est ré-exécuté après une interruption,
# on ne redemande pas un script (différent) au LLM.
_scripts_generes: dict[str, list[str]] = {}


def nettoyer(etat: Etat, config: RunnableConfig) -> dict:
    chemin, cible = etat["chemin"], etat["cible"]["colonne"]
    propre = chemin.replace(".csv", "_propre.csv")
    script = chemin_script(chemin)

    if etat.get("rejouer"):
        net = rejouer_nettoyage(str(script), chemin, cible, propre)
    else:
        memo = _scripts_generes.setdefault(config["configurable"]["thread_id"], [])
        appels = iter(range(10**6))
        refus = {"remarque": ""}

        def generer(*args):
            i = next(appels)
            if i >= len(memo):
                memo.append(generer_code(*args))
            return memo[i]

        def approuver(code: str):              # INTERRUPTION 2 : True / False / script modifié (str)
            erreur = ""
            while True:
                rep = interrupt({"type": "script", "code": code, "erreur": erreur})
                if isinstance(rep, str):
                    rep = {"approuve": rep == "o"}
                if not rep.get("approuve"):
                    refus["remarque"] = (rep.get("remarque") or "").strip()
                    return False
                edite = rep.get("code")
                if edite and edite.strip() != code.strip():
                    problemes = verifier_code(edite)       # un script modifié passe la même inspection
                    if problemes:
                        code, erreur = edite, f"Script modifié refusé : {problemes}"
                        continue
                    return edite
                return True

        points = list(etat["proposition"]["points_attention"])
        if etat["cible"].get("notes"):
            points.append(f"Précision de l'utilisateur : {etat['cible']['notes']}")
        for _ in range(3):                     # un refus avec remarque relance la génération
            net = nettoyer_avec_agent(chemin, cible, points, propre, approuver, generer=generer)
            if net["ok"] or not refus["remarque"]:
                break
            points.append(f"Remarque de l'utilisateur sur le script précédent : {refus['remarque']}")
            refus["remarque"] = ""
        if net["ok"]:                          # sauvegarde du script approuvé, pour --rejouer
            script.parent.mkdir(parents=True, exist_ok=True)
            script.write_text(net["code"], encoding="utf-8")

    if not net["ok"]:
        return {"chemin_propre": "", "rapport": f"Nettoyage non abouti : {net.get('raison')}"}
    return {"chemin_propre": propre, "code_nettoyage": net["code"],
            "modifications": net["modifications"], "exemples": exemples_modifications(chemin, propre)}


def apres_nettoyage(etat: Etat) -> str:
    return "entrainer" if etat["chemin_propre"] else END


def entrainer(etat: Etat) -> dict:
    cible, propre = etat["cible"], etat["chemin_propre"]
    cand = next(c for c in etat["proposition"]["cibles_candidates"]
                if c["colonne"] == cible["colonne"])
    exclues = list(cible["exclues"])                                   # choix de l'utilisateur
    exclues += [e["colonne"] for e in cand["colonnes_a_exclure"]]      # exclusions du LLM
    exclues += [f["colonne"] for f in etat["fuites"].get(cible["colonne"], [])]   # fuites (code)
    exclues += colonnes_inutiles(calculer_profil(propre))              # identifiants/constantes
    exclues = [c for c in dict.fromkeys(exclues) if c != cible["colonne"]]   # sans doublons
    return {"resultats": entrainer_et_comparer(propre, cible["colonne"], cible["tache"], exclues)}


def diagnostiquer(etat: Etat) -> dict:
    res = etat["resultats"]
    try:
        return {"diagnostics": calculer_diagnostics(etat["chemin_propre"], res["cible"], res["tache"],
                                                    res["variables_exclues"], res["meilleur_modele"])}
    except Exception as e:                     # les diagnostics sont un plus : ils ne bloquent pas l'analyse
        return {"diagnostics": {"erreur": f"{type(e).__name__} : {e}"}}


def rediger(etat: Etat) -> dict:
    prop = etat["proposition"]
    contexte = prop["contexte"]
    if etat["cible"].get("notes"):
        contexte += f" Précisions de l'utilisateur : {etat['cible']['notes']}"
    colonnes = list(pd.read_csv(etat["chemin"], nrows=0).columns) + \
        list(pd.read_csv(etat["chemin_propre"], nrows=0).columns)
    rapport, avertissements = rediger_rapport_verifie(
        contexte, prop["points_attention"], etat["code_nettoyage"], etat["modifications"],
        etat["resultats"], colonnes)
    fichier = etat["chemin"].replace(".csv", "_rapport.md")
    with open(fichier, "w", encoding="utf-8") as f:
        f.write(rapport)
        if avertissements:
            f.write("\n\n## Points à vérifier (non confirmés par le code)\n"
                    + "\n".join(f"- {a}" for a in avertissements) + "\n")
    return {"rapport": rapport, "avertissements": avertissements, "fichier_rapport": fichier}


def construire_graphe():
    g = StateGraph(Etat)
    for nom, fonction in [("analyser", analyser), ("valider_cible", valider_cible),
                          ("nettoyer", nettoyer), ("entrainer", entrainer), ("diagnostiquer", diagnostiquer),
                          ("rediger", rediger)]:
        g.add_node(nom, fonction)
    g.add_edge(START, "analyser")
    g.add_edge("analyser", "valider_cible")
    g.add_edge("valider_cible", "nettoyer")
    g.add_conditional_edges("nettoyer", apres_nettoyage, ["entrainer", END])
    g.add_edge("entrainer", "diagnostiquer")
    g.add_edge("diagnostiquer", "rediger")
    g.add_edge("rediger", END)
    return g.compile(checkpointer=MemorySaver())
