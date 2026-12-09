import ast
import subprocess
import sys
import json
from pathlib import Path

from analyste import calculer_profil
from llm import llm
import pandas as pd

# Imports et fonctions qu'un script de nettoyage n'a aucune raison d'utiliser
MODULES_INTERDITS = {"os", "sys", "subprocess", "socket", "shutil", "requests",
                     "urllib", "http", "pathlib", "ctypes", "importlib"}
APPELS_INTERDITS = {"eval", "exec", "open", "compile", "__import__"}
METHODES_FICHIERS = {"read_csv", "read_excel", "read_parquet", "read_json", "read_pickle",
                     "read_sql", "read_feather", "to_csv", "to_excel", "to_parquet", "to_json",
                     "to_pickle", "to_sql", "to_feather"}


def verifier_code(code: str) -> list[str]:
    """Inspecte le script SANS l'exécuter. Renvoie la liste des problèmes (vide = OK)."""
    try:
        arbre = ast.parse(code)                       # transforme le texte en arbre de syntaxe
    except SyntaxError as e:
        return [f"Erreur de syntaxe : {e}"]
    problemes = []
    if not any(isinstance(n, ast.FunctionDef) and n.name == "nettoyer" for n in ast.walk(arbre)):
        problemes.append("La fonction nettoyer(df) est absente")
    for n in ast.walk(arbre):                         # on parcourt tous les éléments du script
        if isinstance(n, ast.Import):
            problemes += [f"Import interdit : {a.name}" for a in n.names
                          if a.name.split(".")[0] in MODULES_INTERDITS]
        elif isinstance(n, ast.ImportFrom):
            if (n.module or "").split(".")[0] in MODULES_INTERDITS:
                problemes.append(f"Import interdit : {n.module}")
        elif isinstance(n, ast.Call):
            if isinstance(n.func, ast.Name) and n.func.id in APPELS_INTERDITS:
                problemes.append(f"Appel interdit : {n.func.id}()")
            if isinstance(n.func, ast.Attribute) and n.func.attr in METHODES_FICHIERS:
                problemes.append(f"Lecture/écriture de fichier interdite : {n.func.attr}()")
    return problemes


# Petit programme lancé dans un processus séparé : charge le script, l'applique, écrit le résultat
_LANCEUR = """
import importlib.util, sys
import pandas as pd
spec = importlib.util.spec_from_file_location("nettoyage_genere", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
df = pd.read_csv(sys.argv[2])
module.nettoyer(df.copy()).to_csv(sys.argv[3], index=False)
"""


def executer_nettoyage(script: str, entree: str, sortie: str, timeout: int = 60) -> dict:
    """Exécute le script dans un processus séparé, avec une limite de temps."""
    try:
        r = subprocess.run([sys.executable, "-I", "-c", _LANCEUR, script, entree, sortie],
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "erreur": f"Temps dépassé ({timeout} s)"}
    if r.returncode != 0:
        return {"ok": False, "erreur": r.stderr[-1500:]}     # fin de l'erreur, pour que le LLM la lise
    return {"ok": True, "erreur": None}


def valider_sortie(entree: str, sortie: str, cible: str) -> list[str]:
    """Contrôles de bon sens sur le fichier nettoyé. Renvoie les problèmes (vide = OK)."""
    avant, apres = pd.read_csv(entree), pd.read_csv(sortie)
    problemes = []
    if cible not in apres.columns:
        return [f"La cible '{cible}' a disparu"]
    if apres[cible].isna().any():
        problemes.append("Des valeurs de la cible sont manquantes")
    if set(avant[cible].dropna().unique()) != set(apres[cible].dropna().unique()):
        problemes.append("Les valeurs de la cible ont été modifiées")
    if len(apres) < 0.9 * len(avant):
        problemes.append(f"Trop de lignes supprimées ({len(avant)} -> {len(apres)})")
    if apres.shape[1] > 3 * avant.shape[1]:
        problemes.append("Le nombre de colonnes a explosé")
    return problemes


def resumer_modifications(entree: str, sortie: str) -> dict:
    """Compare le CSV avant/après nettoyage : faits calculés par le code, pas par le LLM."""
    avant, apres = pd.read_csv(entree), pd.read_csv(sortie)
    communes = [c for c in avant.columns if c in apres.columns]
    modifiees = {}
    comparable = len(avant) == len(apres)
    if comparable:                                    # comparaison cellule par cellule seulement si même nombre de lignes
        for c in communes:
            a, b = avant[c], apres[c]
            differentes = (a != b) & ~(a.isna() & b.isna())   # NaN == NaN compte comme égal
            if differentes.sum() > 0:
                modifiees[c] = int(differentes.sum())
    return {
        "lignes_avant": len(avant),
        "lignes_apres": len(apres),
        "colonnes_supprimees": [c for c in avant.columns if c not in apres.columns],
        "colonnes_ajoutees": [c for c in apres.columns if c not in avant.columns],
        "valeurs_modifiees_par_colonne": modifiees,
        "comparaison_cellules": comparable,           # False = valeurs_modifiees_par_colonne n'est pas fiable
        "types_modifies": {c: f"{avant[c].dtype} -> {apres[c].dtype}"
                           for c in communes if avant[c].dtype != apres[c].dtype},
    }


def exemples_modifications(entree: str, sortie: str, n: int = 5) -> dict:
    """Quelques exemples avant -> après par colonne (pour l'affichage, pas pour le LLM)."""
    avant, apres = pd.read_csv(entree), pd.read_csv(sortie)
    if len(avant) != len(apres):
        return {}
    exemples = {}
    for c in [c for c in avant.columns if c in apres.columns]:
        a, b = avant[c], apres[c]
        diff = (a != b) & ~(a.isna() & b.isna())
        if diff.any():
            exemples[c] = [{"ligne": int(i), "avant": str(a[i]), "apres": str(b[i])}
                           for i in diff[diff].index[:n]]
    return exemples


PROMPT_NETTOYAGE = """Tu es un data engineer. Écris un script Python de nettoyage pour ce CSV.

Règles strictes :
- Le script définit UNE fonction nettoyer(df) qui reçoit un DataFrame pandas et renvoie un DataFrame.
- Imports autorisés : pandas et numpy uniquement. Aucune lecture ou écriture de fichier, pas de print.
- Ne modifie jamais la colonne cible '{cible}' et ne la supprime pas.
- Ne supprime aucune ligne, sauf les doublons exacts.
- Ne gère PAS les valeurs manquantes, la mise à l'échelle ni l'encodage one-hot : le pipeline
  d'entraînement s'en charge.
- Fais uniquement : correction de types (texte -> nombre, entier), valeurs incohérentes,
  regroupement de modalités redondantes, extraction de variables utiles (par exemple un titre
  depuis un nom).
- Chaque transformation doit se justifier par le profil ci-dessous ; n'invente rien.
- Réponds avec le code seul, sans explication ni balises markdown.

Points d'attention de l'analyse : {points}

PROFIL : {profil}
"""


def _extraire_code(texte: str) -> str:
    """Retire les balises ``` si le LLM en a mis malgré la consigne."""
    texte = texte.strip()
    if texte.startswith("```"):
        texte = texte.split("\n", 1)[1]          # enlève la première ligne (```python)
        texte = texte.rsplit("```", 1)[0]        # enlève la balise de fin
    return texte.strip()


def generer_code(path: str, cible: str, points_attention: list[str], retour: str = "") -> str:
    """Demande le script au LLM et le fait passer par l'inspection (3 tentatives)."""
    profil = calculer_profil(path)
    prompt = PROMPT_NETTOYAGE.format(
        cible=cible,
        points=json.dumps(points_attention, ensure_ascii=False),
        profil=json.dumps(profil, ensure_ascii=False),
    ) + retour
    for _ in range(3):
        code = _extraire_code(llm.invoke(prompt).content)
        problemes = verifier_code(code)
        if not problemes:
            return code
        prompt += f"\n\nTon code précédent a été refusé : {problemes}. Corrige-le."
    raise ValueError(f"Code refusé par l'inspection : {problemes}")


def nettoyer_avec_agent(path: str, cible: str, points_attention: list[str], sortie: str,
                        approuver, essais: int = 3, script: str = "data/nettoyage_genere.py",
                        generer=generer_code) -> dict:
    """Génère, fait approuver, exécute et valide le nettoyage, avec boucle de réparation."""
    retour = ""
    for essai in range(1, essais + 1):
        code = generer(path, cible, points_attention, retour)
        decision = approuver(code)                                # validation humaine
        if not decision:
            return {"ok": False, "raison": "Refusé par l'utilisateur", "code": code}
        if isinstance(decision, str):                             # script modifié à la main : même inspection
            code = decision
            problemes = verifier_code(code)
            if problemes:
                return {"ok": False, "raison": f"Script modifié refusé : {problemes}", "code": code}
        Path(script).write_text(code, encoding="utf-8")
        res = executer_nettoyage(script, path, sortie)
        problemes = [res["erreur"]] if not res["ok"] else valider_sortie(path, sortie, cible)
        if not problemes:
            return {"ok": True, "code": code, "essais": essai,
                    "modifications": resumer_modifications(path, sortie)}
        retour = (f"\n\nTON ESSAI PRÉCÉDENT A ÉCHOUÉ.\nCode :\n{code}\n"
                  f"Problèmes :\n{problemes}\nCorrige-le.")
    return {"ok": False, "raison": "Échec après plusieurs essais", "code": code,
            "problemes": problemes}

def rejouer_nettoyage(script: str, path: str, cible: str, sortie: str) -> dict:
    """Rejoue un script déjà approuvé, sans LLM : inspection, exécution, validation."""
    code = Path(script).read_text(encoding="utf-8")
    problemes = verifier_code(code)
    if not problemes:
        res = executer_nettoyage(script, path, sortie)
        problemes = [res["erreur"]] if not res["ok"] else valider_sortie(path, sortie, cible)
    if problemes:
        return {"ok": False, "raison": "Échec du rejeu", "code": code, "problemes": problemes}
    return {"ok": True, "code": code, "essais": 0,
            "modifications": resumer_modifications(path, sortie)}
