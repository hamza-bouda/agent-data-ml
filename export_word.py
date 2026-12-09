import io
import re

from docx import Document


def _texte_riche(paragraphe, texte: str) -> None:
    """Écrit un texte avec **gras** et `code` dans un paragraphe Word."""
    for morceau in re.split(r"(\*\*.+?\*\*|`.+?`)", texte):
        if morceau.startswith("**") and morceau.endswith("**"):
            paragraphe.add_run(morceau[2:-2]).bold = True
        elif morceau.startswith("`") and morceau.endswith("`"):
            paragraphe.add_run(morceau[1:-1]).font.name = "Consolas"
        elif morceau:
            paragraphe.add_run(morceau)


def _tableau(doc, entetes: list[str], lignes: list[list]) -> None:
    t = doc.add_table(rows=1, cols=len(entetes), style="Light Grid Accent 1")
    for i, e in enumerate(entetes):
        t.rows[0].cells[i].text = str(e)
    for ligne in lignes:
        cellules = t.add_row().cells
        for i, v in enumerate(ligne):
            cellules[i].text = str(v)


def construire_docx(a: dict) -> bytes:
    """Rapport Word : tout vient du résultat de l'analyse (chiffres calculés par le code)."""
    r = a["resultat"]
    res, s, m, d = r["resultats"], r["synthese"], r["modifications"], r.get("diagnostics", {})
    met = s["metrique"]

    doc = Document()
    doc.add_heading(f"Rapport d'analyse : {a['fichier']}", 0)
    doc.add_paragraph(f"Cible : {res['cible']} ({res['tache']}) · {res['nb_lignes']} lignes · "
                      f"{res['nb_variables']} variables utilisées · {a.get('date', '').replace('T', ' ')}")

    # Rapport rédigé (mini Markdown : titres, listes, gras, code)
    for ligne in r["rapport"].split("\n"):
        t = ligne.strip()
        titre, item = re.match(r"^(#{1,3})\s+(.*)", t), re.match(r"^[-*]\s+(.*)", t)
        if titre:
            doc.add_heading(titre.group(2), min(len(titre.group(1)), 3) if len(titre.group(1)) > 1 else 1)
        elif item:
            _texte_riche(doc.add_paragraph(style="List Bullet"), item.group(1))
        elif t:
            _texte_riche(doc.add_paragraph(), t)

    if r.get("avertissements"):
        doc.add_heading("Points à vérifier (non confirmés par le code)", 2)
        for x in r["avertissements"]:
            doc.add_paragraph(x, style="List Bullet")

    doc.add_heading(f"Scores par modèle ({met})", 1)
    _tableau(doc, ["Modèle", "Moyenne", "Écart-type", ""],
             [[n, v[met]["moyenne"], v[met]["ecart_type"],
               "équivalent au meilleur" if n in s["modeles_equivalents_au_meilleur"] else ""]
              for n, v in res["resultats"].items()])
    doc.add_paragraph(f"Meilleur modèle : {res['meilleur_modele']} · baseline : {s['score_baseline']} · "
                      f"gain : {s['gain_vs_baseline']}")

    if d.get("importance_variables"):
        doc.add_heading("Variables les plus influentes", 1)
        _tableau(doc, ["Variable", "Importance", "Écart-type"],
                 [[i["colonne"], i["importance"], i["ecart_type"]] for i in d["importance_variables"]])
    if d.get("matrice_confusion"):
        mc = d["matrice_confusion"]
        doc.add_heading("Matrice de confusion (lignes = réel, colonnes = prédit)", 2)
        _tableau(doc, [""] + mc["classes"], [[c] + v for c, v in zip(mc["classes"], mc["valeurs"])])

    doc.add_heading("Modifications constatées lors du nettoyage", 1)
    doc.add_paragraph(f"Lignes : {m['lignes_avant']} → {m['lignes_apres']}", style="List Bullet")
    doc.add_paragraph("Colonnes supprimées : " + (", ".join(m["colonnes_supprimees"]) or "aucune"), style="List Bullet")
    doc.add_paragraph("Colonnes ajoutées : " + (", ".join(m["colonnes_ajoutees"]) or "aucune"), style="List Bullet")
    types = [f"{c} ({t})" for c, t in m.get("types_modifies", {}).items()]
    doc.add_paragraph("Types modifiés : " + (", ".join(types) or "aucun"), style="List Bullet")
    if m.get("comparaison_cellules"):
        vals = [f"{c} ({n})" for c, n in m["valeurs_modifiees_par_colonne"].items()]
        doc.add_paragraph("Valeurs modifiées : " + (", ".join(vals) or "aucune"), style="List Bullet")

    tampon = io.BytesIO()
    doc.save(tampon)
    return tampon.getvalue()
