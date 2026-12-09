import json
import re

from llm import llm


def analyser_resultats(res: dict) -> dict:
    """Calcule les comparaisons chiffrées : le LLM ne calcule rien."""
    m = res["metrique_principale"]
    scores = {n: r[m] for n, r in res["resultats"].items()}
    baseline = next(n for n in scores if n.startswith("baseline"))
    meilleur = res["meilleur_modele"]
    ref = scores[meilleur]
    equivalents = [n for n, s in scores.items()          # modèles dont la moyenne est à moins
                   if not n.startswith("baseline")       # d'un écart-type du meilleur
                   and s["moyenne"] >= ref["moyenne"] - ref["ecart_type"]]
    return {
        "metrique": m,
        "meilleur_modele": meilleur,
        "score_meilleur": ref["moyenne"],
        "score_baseline": scores[baseline]["moyenne"],
        "gain_vs_baseline": round(ref["moyenne"] - scores[baseline]["moyenne"], 4),
        "modeles_equivalents_au_meilleur": equivalents,
    }


PREPARATION_AUTOMATIQUE = """Préparation automatique appliquée à l'entraînement (dans le pipeline, apprise sur chaque pli de validation croisée) :
- colonnes numériques : valeurs manquantes remplacées par la médiane (avec une colonne indicatrice « était manquant »), puis mise à l'échelle ;
- colonnes texte : valeurs manquantes remplacées par la valeur la plus fréquente (sans indicateur), puis encodage one-hot (catégories de moins de 10 occurrences regroupées) ;
- classification : classes pondérées pour la régression logistique et la forêt aléatoire ;
- validation croisée à 5 plis (stratifiée en classification) ;
- métriques disponibles : ROC AUC, F1 macro, accuracy équilibrée (classification) ; R², RMSE, MAE (régression).
Aucune transformation logarithmique, aucun écrêtage de valeurs extrêmes, aucune sélection de variables."""

PROMPT_RAPPORT = """Tu es un data scientist qui rédige un rapport court pour un consultant, en français.
Utilise UNIQUEMENT les informations ci-dessous : n'invente aucun chiffre et n'en calcule aucun.

Règle essentielle : décris comme RÉALISÉ uniquement ce qui figure dans le SCRIPT DE NETTOYAGE et
dans la PRÉPARATION AUTOMATIQUE. Les points d'attention sont des constats de l'analyse initiale
ou des recommandations, jamais des actions réalisées : ne les présente pas comme déjà traités.
- Si comparaison_cellules est vrai : une transformation du script qui n'apparaît ni dans
  valeurs_modifiees_par_colonne, ni dans types_modifies, ni dans colonnes_supprimees/colonnes_ajoutees
  n'a eu aucun effet : ne la présente pas comme un traitement. Si comparaison_cellules est faux
  (lignes supprimées), n'affirme pas qu'une transformation a eu ou n'a pas eu d'effet sur les valeurs.
- Ne cite comme conversion de type que les colonnes présentes dans types_modifies.
- Dans « Limites et recommandations », ne cite que des éléments des points d'attention ou des
  résultats, sans hypothèse sur la nature des données qui n'y figure pas.

Structure (titres Markdown) : Résumé (2 phrases pour un lecteur non technique, sans jargon), Contexte, Préparation des données, Résultats, Limites et recommandations.
Pour les résultats : compare au modèle de référence (baseline) ; si plusieurs modèles sont listés
comme équivalents, dis clairement qu'on ne peut pas en désigner un meilleur ; précise la métrique
utilisée. Écris en langage simple pour un lecteur non technique : dis « méthode » plutôt que « modèle », et
explique en quelques mots chaque terme technique que tu emploies (ROC AUC, baseline, etc.). Maximum 300 mots.

CONTEXTE : {contexte}
POINTS D'ATTENTION DE L'ANALYSE (constats, pas des actions) : {points}
SCRIPT DE NETTOYAGE APPLIQUÉ :
{code}
MODIFICATIONS CONSTATÉES (calculées par le code, font foi) : {modifications}
{preparation}
RÉSULTATS D'ENTRAÎNEMENT : {resultats}
COMPARAISONS CALCULÉES : {synthese}
"""


def rediger_rapport(contexte: str, points: list[str], code_nettoyage: str, modifications: dict,
                   res: dict, retour: str = "") -> str:
    prompt = PROMPT_RAPPORT.format(
        contexte=contexte,
        points=json.dumps(points, ensure_ascii=False),
        code=code_nettoyage or "Aucun nettoyage spécifique.",
        modifications=json.dumps(modifications, ensure_ascii=False),
        preparation=PREPARATION_AUTOMATIQUE,
        resultats=json.dumps(res, ensure_ascii=False),
        synthese=json.dumps(analyser_resultats(res), ensure_ascii=False),
    )
    return llm.invoke(prompt + retour).content

# ---------- Vérification du rapport par le code ----------

def _nombres(texte: str) -> list[float]:
    return [float(x.replace(",", ".")) for x in re.findall(r"\d+(?:[.,]\d+)?", texte)]


def verifier_rapport(rapport: str, faits: str, modifications: dict, colonnes: list[str]) -> list[str]:
    """Repère ce que le rapport affirme sans que le code le confirme (vide = rien à signaler)."""
    problemes = []
    # 1) Dans « Préparation », une colonne citée doit avoir été touchée (si la comparaison est fiable)
    if modifications.get("comparaison_cellules"):
        touchees = (set(modifications["colonnes_supprimees"]) | set(modifications["colonnes_ajoutees"])
                    | set(modifications["valeurs_modifiees_par_colonne"]) | set(modifications["types_modifies"]))
        m = re.search(r"^#+\s*Préparation.*?(?=^#+\s|\Z)", rapport, re.S | re.M)
        if m:
            citees = {c for c in re.findall(r"`([^`]+)`", m.group(0)) if c in colonnes}
            for c in sorted(citees - touchees):
                problemes.append(f"La colonne « {c} » est citée dans la préparation alors que le code n'a constaté "
                                 f"aucune modification sur elle (vérifiez qu'elle n'est pas présentée comme traitée)")
    # 2) Tout nombre du rapport doit figurer dans les faits (à l'arrondi près)
    connus = _nombres(faits)
    for texte in sorted(set(re.findall(r"\d+(?:[.,]\d+)?", rapport))):
        x = float(texte.replace(",", "."))
        if x < 10 and "." not in texte and "," not in texte:
            continue                                      # petits entiers (« 5 plis », « 3 modèles »)
        d = len(texte.replace(",", ".").split(".")[1]) if re.search(r"[.,]", texte) else 0
        if not any(round(f, d) == x for f in connus):
            problemes.append(f"Le nombre « {texte} » ne figure pas dans les faits calculés")
    return problemes


def rediger_rapport_verifie(contexte: str, points: list[str], code_nettoyage: str,
                            modifications: dict, res: dict, colonnes: list[str]) -> tuple[str, list[str]]:
    """Rédige le rapport, le vérifie, et le régénère une fois avec la liste des problèmes."""
    faits = json.dumps([contexte, points, modifications, res, analyser_resultats(res)],
                       ensure_ascii=False) + PREPARATION_AUTOMATIQUE
    rapport = rediger_rapport(contexte, points, code_nettoyage, modifications, res)
    problemes = verifier_rapport(rapport, faits, modifications, colonnes)
    if problemes:
        retour = ("\n\nTON RAPPORT PRÉCÉDENT CONTENAIT DES AFFIRMATIONS NON CONFIRMÉES PAR LE CODE : "
                  f"{problemes}\nRéécris-le en les retirant.")
        rapport = rediger_rapport(contexte, points, code_nettoyage, modifications, res, retour)
        problemes = verifier_rapport(rapport, faits, modifications, colonnes)
    return rapport, problemes
