import io
import json
import re
import threading
import uuid
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from langgraph.types import Command
from pydantic import BaseModel

from export_word import construire_docx
from exploration import apercu_donnees
from graphe import construire_graphe, chemin_script
from rapport import analyser_resultats

DOSSIER_UPLOADS = Path("data/uploads")
DOSSIER_ANALYSES = Path("data/analyses")          # une analyse = un fichier JSON (historique)
TAILLE_MAX = 50 * 1024 * 1024                     # 50 Mo

app = FastAPI(title="Assistant Data/ML")
graphe = construire_graphe()                      # un seul graphe, un thread_id par analyse
analyses: dict[str, dict] = {}                    # état de chaque analyse
verrou = threading.Lock()


class Reponse(BaseModel):
    cible: str | None = None                      # réponse à l'interruption « cible »
    exclues: list[str] = []
    notes: str = ""                               # précisions de l'utilisateur
    approuve: bool | None = None                  # réponse à l'interruption « script »
    code: str | None = None                       # script modifié à la main
    remarque: str = ""                            # remarque après un refus


# ---------- Historique sur disque ----------

def _sauver(a: dict) -> None:
    DOSSIER_ANALYSES.mkdir(parents=True, exist_ok=True)
    with verrou:
        (DOSSIER_ANALYSES / f"{a['id']}.json").write_text(json.dumps(a, ensure_ascii=False), encoding="utf-8")


def _charger_historique() -> None:
    for f in DOSSIER_ANALYSES.glob("*.json"):
        try:
            a = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if a["statut"] in ("en_cours", "attente_cible", "attente_script"):
            # Le point de reprise (MemorySaver) est en mémoire : impossible de reprendre après un redémarrage
            a["statut"], a["attente"] = "interrompue", None
            a["erreur"] = "Analyse interrompue par un redémarrage du serveur : relancez-la."
        analyses[a["id"]] = a


def _resume(a: dict) -> dict:
    r = a.get("resultat")
    return {"id": a["id"], "fichier": a["fichier"], "date": a.get("date", ""), "statut": a["statut"],
            "cible": r["resultats"]["cible"] if r else None,
            "meilleur_modele": r["synthese"]["meilleur_modele"] if r else None,
            "metrique": r["synthese"]["metrique"] if r else None,
            "score": r["synthese"]["score_meilleur"] if r else None}


def message_erreur(e: Exception) -> str:
    """Traduit les erreurs fréquentes en message compréhensible."""
    t = f"{type(e).__name__} {e}".lower()
    if "authentication" in t or "401" in t or "api key" in t or "api_key" in t:
        return "La clé API du LLM est absente ou invalide : vérifiez le fichier .env."
    if "connection" in t or "timeout" in t or "timed out" in t or "resolve" in t:
        return "Le service LLM est injoignable (réseau ou délai dépassé). Réessayez dans un instant."
    if "rate" in t and "limit" in t or "429" in t:
        return "Trop de requêtes vers le service LLM : patientez quelques secondes puis réessayez."
    if "insufficient" in t or "402" in t or "quota" in t:
        return "Le crédit du service LLM semble épuisé."
    return f"{type(e).__name__} : {e}"


# ---------- Exécution du graphe ----------

def _avancer(analyse: dict, entree) -> None:
    """Fait avancer le graphe jusqu'à la prochaine interruption ou la fin (tourne dans un thread)."""
    config = {"configurable": {"thread_id": analyse["id"]}, "recursion_limit": 25}
    try:
        for chunk in graphe.stream(entree, config, stream_mode="updates"):
            for noeud in chunk:
                if noeud != "__interrupt__":
                    analyse["etapes_finies"].append(noeud)
        if analyse["statut"] == "annulee":                     # l'utilisateur a annulé pendant le calcul
            return
        etat = graphe.get_state(config)
        if etat.next:                                          # arrêt = attente de l'utilisateur
            payload = etat.tasks[0].interrupts[0].value
            analyse["attente"] = payload
            analyse["statut"] = "attente_" + payload["type"]
            return
        v = etat.values
        analyse["attente"] = None
        if v.get("resultats"):
            res = v["resultats"]
            analyse["resultat"] = {
                "rapport": v["rapport"],
                "avertissements": v.get("avertissements", []),
                "modifications": v["modifications"],
                "exemples": v.get("exemples", {}),
                "resultats": res,
                "synthese": analyser_resultats(res),           # chiffres calculés par le code
                "diagnostics": v.get("diagnostics", {}),
                "parametres": {"cible": v["cible"]},
            }
            analyse["statut"] = "termine"
        else:
            analyse["erreur"] = v.get("rapport", "Analyse interrompue")
            analyse["statut"] = "erreur"
    except Exception as e:
        if analyse["statut"] != "annulee":
            analyse["erreur"] = message_erreur(e)
            analyse["statut"] = "erreur"
    finally:
        _sauver(analyse)


def _lancer(analyse: dict, entree) -> None:
    analyse["statut"] = "en_cours"
    _sauver(analyse)
    threading.Thread(target=_avancer, args=(analyse, entree), daemon=True).start()


def _lire(aid: str) -> dict:
    if aid not in analyses:
        raise HTTPException(404, "Analyse inconnue")
    return analyses[aid]


# ---------- API ----------

@app.post("/api/apercu")
async def apercu(fichier: UploadFile = File(...)):
    """Enregistre le CSV et renvoie un aperçu calculé par le code (avant de lancer l'analyse)."""
    if not (fichier.filename or "").lower().endswith(".csv"):
        raise HTTPException(400, "Le fichier doit être un .csv")
    contenu = await fichier.read()
    if len(contenu) > TAILLE_MAX:
        raise HTTPException(400, "Fichier trop volumineux (50 Mo maximum)")
    nom = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(fichier.filename).name)
    DOSSIER_UPLOADS.mkdir(parents=True, exist_ok=True)
    chemin = DOSSIER_UPLOADS / nom
    chemin.write_bytes(contenu)
    try:
        info = apercu_donnees(str(chemin))
    except Exception:
        raise HTTPException(400, "CSV illisible ou vide")
    return {"nom": nom, "script_disponible": chemin_script(str(chemin)).exists(), "apercu": info}


@app.post("/api/analyses")
def creer_analyse(nom: str = Form(...), rejouer: bool = Form(False)):
    chemin = DOSSIER_UPLOADS / Path(nom).name              # Path.name : pas de chemin injecté
    if not chemin.exists():
        raise HTTPException(400, "Importez d'abord le fichier")
    colonnes = list(pd.read_csv(chemin, nrows=0).columns)
    script_dispo = chemin_script(str(chemin)).exists()
    a = {"id": str(uuid.uuid4()), "fichier": chemin.name, "chemin": str(chemin), "colonnes": colonnes,
         "date": datetime.now().isoformat(timespec="seconds"),
         "statut": "en_cours", "etapes_finies": [], "attente": None, "resultat": None,
         "erreur": None, "rejouer": bool(rejouer and script_dispo)}
    analyses[a["id"]] = a
    _lancer(a, {"chemin": str(chemin), "rejouer": a["rejouer"]})
    return {"id": a["id"]}


@app.get("/api/analyses")
def historique():
    liste = sorted(analyses.values(), key=lambda a: a.get("date", ""), reverse=True)
    return [_resume(a) for a in liste]


@app.get("/api/analyses/{aid}")
def lire_analyse(aid: str):
    return _lire(aid)


@app.post("/api/analyses/{aid}/reponse")
def repondre(aid: str, rep: Reponse):
    a = _lire(aid)
    if a["statut"] == "attente_cible":
        candidates = [c["colonne"] for c in a["attente"]["proposition"]["cibles_candidates"]]
        if rep.cible not in candidates or [c for c in rep.exclues if c not in a["colonnes"]]:
            raise HTTPException(400, "Cible ou colonnes invalides")
        reponse = {"cible": rep.cible, "exclues": rep.exclues, "notes": rep.notes}
    elif a["statut"] == "attente_script":
        reponse = {"approuve": bool(rep.approuve), "code": rep.code, "remarque": rep.remarque}
    else:
        raise HTTPException(409, "Aucune réponse attendue")
    a["attente"] = None
    _lancer(a, Command(resume=reponse))
    return {"ok": True}


@app.post("/api/analyses/{aid}/annuler")
def annuler(aid: str):
    """Marque l'analyse comme annulée. Un calcul déjà lancé finit en arrière-plan, son résultat est ignoré."""
    a = _lire(aid)
    if a["statut"] in ("en_cours", "attente_cible", "attente_script"):
        a["statut"], a["attente"], a["erreur"] = "annulee", None, "Analyse annulée."
        _sauver(a)
    return {"ok": True}


@app.get("/api/analyses/{aid}/rapport.md")
def telecharger_rapport(aid: str):
    a = _lire(aid)
    fichier = Path(a["chemin"].replace(".csv", "_rapport.md"))
    if not a["resultat"] or not fichier.exists():
        raise HTTPException(404, "Rapport indisponible")
    return FileResponse(fichier, media_type="text/markdown", filename=fichier.name)


@app.get("/api/analyses/{aid}/rapport.docx")
def telecharger_word(aid: str):
    a = _lire(aid)
    if not a["resultat"]:
        raise HTTPException(404, "Analyse non terminée")
    return Response(construire_docx(a),
                    media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                    headers={"Content-Disposition": f'attachment; filename="rapport_{Path(a["chemin"]).stem}.docx"'})


@app.get("/api/analyses/{aid}/dossier.zip")
def telecharger_dossier(aid: str):
    """Dossier reproductible : rapport, résultats chiffrés, script de nettoyage, CSV nettoyé."""
    a = _lire(aid)
    if not a["resultat"]:
        raise HTTPException(404, "Analyse non terminée")
    r, chemin = a["resultat"], Path(a["chemin"])
    tampon = io.BytesIO()
    with zipfile.ZipFile(tampon, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("rapport.md", r["rapport"])
        z.writestr("resultats.json", json.dumps({k: r[k] for k in
                   ("resultats", "synthese", "diagnostics", "modifications", "parametres")},
                   ensure_ascii=False, indent=2))
        script = chemin_script(str(chemin))
        if script.exists():
            z.write(script, "nettoyage.py")
        propre = Path(a["chemin"].replace(".csv", "_propre.csv"))
        if propre.exists():
            z.write(propre, propre.name)
        z.writestr("LISEZ-MOI.txt",
                   "Dossier d'analyse.\n- rapport.md : rapport rédigé\n- resultats.json : chiffres calculés par le code\n"
                   "- nettoyage.py : script de nettoyage approuvé (fonction nettoyer(df))\n"
                   "- *_propre.csv : fichier après nettoyage\n"
                   "Les essais d'entraînement sont aussi enregistrés dans MLflow (commande : mlflow ui).\n")
    return Response(tampon.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="dossier_{chemin.stem}.zip"'})


_charger_historique()
app.mount("/", StaticFiles(directory="web", html=True), name="web")   # l'interface

if __name__ == "__main__":
    print("Interface : http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)          # local uniquement
