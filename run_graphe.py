import sys
import uuid

import pandas as pd
from langgraph.types import Command

from graphe import construire_graphe, chemin_script

args = [a for a in sys.argv[1:] if not a.startswith("--")]
if not args:
    sys.exit("Usage : python run_graphe.py <fichier.csv> [--rejouer]")
chemin = args[0]
colonnes = list(pd.read_csv(chemin, nrows=0).columns)

# --rejouer : on propose le script sauvegardé, s'il existe
rejouer = False
if "--rejouer" in sys.argv:
    script = chemin_script(chemin)
    if script.exists():
        rejouer = input(f"Rejouer le script sauvegardé ({script}) sans appel LLM ? (o/n) ").strip().lower() == "o"
    else:
        print(f"Aucun script sauvegardé ({script}) : génération normale.")


def demander_cible(payload: dict) -> dict:
    """Interruption 1 : affiche l'analyse, renvoie {"cible", "exclues"}."""
    prop = payload["proposition"]
    candidates = [c["colonne"] for c in prop["cibles_candidates"]]
    print(f"\nContexte : {prop['contexte']}")
    print("\nCibles candidates :")
    for c in prop["cibles_candidates"]:
        print(f"  - {c['colonne']} ({c['tache']}) : {c['justification']}")
        for e in c["colonnes_a_exclure"]:
            print(f"      exclusion suggérée par le LLM : {e['colonne']} ({e['raison']})")
        for f in payload["fuites"].get(c["colonne"], []):
            print(f"      fuite suspecte (code) : {f['colonne']} ({f['metrique']} = {f['score']})")
    if prop["questions_utilisateur"]:
        print("\nQuestions de l'analyste :")
        for q in prop["questions_utilisateur"]:
            print(f"  ? {q}")
    reco = prop["cible_recommandee"]
    while True:
        choix = input(f"\nCible [{reco}] (Entrée = recommandée) : ").strip() or reco
        if choix in candidates:
            break
        print(f"  Choisis parmi : {candidates}")
    while True:
        saisie = input("Colonnes supplémentaires à exclure (séparées par des virgules, Entrée = aucune) : ")
        exclues = [c.strip() for c in saisie.split(",") if c.strip()]
        inconnues = [c for c in exclues if c not in colonnes]
        if not inconnues:
            break
        print(f"  Colonnes inconnues : {inconnues}")
    notes = input("Précisions pour l'analyse (réponses aux questions, savoir métier ; Entrée = aucune) : ").strip()
    return {"cible": choix, "exclues": exclues, "notes": notes}


def demander_script(payload: dict) -> dict:
    """Interruption 2 : affiche le script, renvoie {"approuve", "remarque"}."""
    if payload.get("erreur"):
        print("\n" + payload["erreur"])
    print("\n----- SCRIPT PROPOSÉ -----\n" + payload["code"] + "\n--------------------------")
    if input("Exécuter ce script ? (o/n) ").strip().lower() == "o":
        return {"approuve": True}
    return {"approuve": False,
            "remarque": input("Remarque pour regénérer un script (Entrée = abandonner) : ").strip()}


graphe = construire_graphe()
config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 25}   # un seul thread par exécution

resultat = graphe.invoke({"chemin": chemin, "rejouer": rejouer}, config)
while "__interrupt__" in resultat:
    payload = resultat["__interrupt__"][0].value
    reponse = demander_cible(payload) if payload["type"] == "cible" else demander_script(payload)
    resultat = graphe.invoke(Command(resume=reponse), config)

print("\n" + resultat["rapport"])
if resultat.get("avertissements"):
    print("\nÀ vérifier (non confirmé par le code) :", *resultat["avertissements"], sep="\n  - ")
if resultat.get("fichier_rapport"):
    print(f"\n(Rapport enregistré dans {resultat['fichier_rapport']})")
