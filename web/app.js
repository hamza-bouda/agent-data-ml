const $ = (id) => document.getElementById(id);
const VUES = ["import", "attente", "cible", "script", "resultat", "compare", "erreur"];
let analyseId = null, timer = null, nomFichier = null, codeInitial = "";

function montrer(nom) {
  VUES.forEach((v) => ($("vue-" + v).hidden = v !== nom));
  $("etapes").hidden = !["attente", "cible", "script"].includes(nom);
  $("nouvelle").hidden = nom === "import";
  if (nom === "import") chargerHistorique();
}

// Échappe le HTML : tout texte venant du serveur ou du LLM est affiché comme du texte
function esc(t) {
  return String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
// Noms lisibles pour l'affichage
const NOMS_MODELES = { baseline_majoritaire: "Référence (réponse la plus fréquente)", baseline_moyenne: "Référence (moyenne)",
  logistique: "Régression logistique", random_forest: "Forêt aléatoire", boosting: "Boosting", ridge: "Régression linéaire (ridge)" };
const nomModele = (n) => NOMS_MODELES[n] || String(n).replace(/_/g, " ");
const NOMS_METRIQUES = { roc_auc: "Capacité à distinguer les cas (ROC AUC)", f1_macro: "Équilibre précision / rappel (F1)",
  balanced_accuracy: "Bonnes réponses équilibrées", r2: "Part des variations expliquée (R²)",
  rmse: "Erreur moyenne (RMSE)", mae: "Erreur absolue moyenne (MAE)" };
const nomMetrique = (m) => NOMS_METRIQUES[m] || m;
const NOMS_ROLES = { numerique_discrete: "nombre (peu de valeurs)", numerique_continue: "nombre", categorielle: "catégorie",
  identifiant_probable: "identifiant", constante: "toujours la même valeur", texte_libre_ou_haute_cardinalite: "texte libre" };
const nomFormat = (t) => (/int|float/.test(t) ? "nombre" : /bool/.test(t) ? "oui / non" : /date/.test(t) ? "date" : "texte");
const NOMS_STATUTS = { termine: "terminée", en_cours: "en cours", attente_cible: "en attente de vous", attente_script: "en attente de vous",
  erreur: "échec", interrompue: "interrompue", annulee: "annulée" };
const nomTache = (t) => (t === "classification" ? "catégorie à prédire" : "nombre à prédire");
const fmt = (v) => (typeof v === "number" ? String(Math.round(v * 10000) / 10000).replace(".", ",") : esc(v));
const api = async (url, opts) => {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || "Erreur serveur");
  return r.json();
};

// Mini rendu Markdown (titres, gras, code, listes) pour le rapport
function markdown(src) {
  const inline = (s) => esc(s).replace(/\*\*(.+?)\*\*/g, "<b>$1</b>").replace(/`(.+?)`/g, "<code>$1</code>");
  let html = "", liste = false;
  for (const l of src.split("\n")) {
    const t = l.trim();
    const titre = t.match(/^(#{1,3})\s+(.*)/), item = t.match(/^[-*]\s+(.*)/);
    if (liste && !item) { html += "</ul>"; liste = false; }
    if (titre) html += `<h${titre[1].length}>${inline(titre[2])}</h${titre[1].length}>`;
    else if (item) { if (!liste) { html += "<ul>"; liste = true; } html += `<li>${inline(item[1])}</li>`; }
    else if (t) html += `<p>${inline(t)}</p>`;
  }
  return html + (liste ? "</ul>" : "");
}

// ---------- Import et aperçu ----------
async function choisir(f) {
  if (!f) return;
  $("erreur-import").hidden = true;
  $("zone-titre").textContent = f.name;
  $("zone-info").textContent = "Lecture du fichier…";
  const fd = new FormData();
  fd.append("fichier", f);
  try {
    const r = await api("/api/apercu", { method: "POST", body: fd });
    nomFichier = r.nom;
    afficherApercu(r);
    $("zone-info").textContent = (f.size / 1024).toFixed(0) + " Ko";
  } catch (e) {
    $("apercu").hidden = true;
    $("erreur-import").textContent = e.message;
    $("erreur-import").hidden = false;
    $("zone-info").textContent = "50 Mo maximum";
  }
}
$("fichier").onchange = (e) => choisir(e.target.files[0]);
const zone = $("zone");
zone.ondragover = (e) => { e.preventDefault(); zone.classList.add("survol"); };
zone.ondragleave = () => zone.classList.remove("survol");
zone.ondrop = (e) => { e.preventDefault(); zone.classList.remove("survol"); choisir(e.dataTransfer.files[0]); };

function miniHisto(h) {
  const max = Math.max(...h.comptes) || 1;
  return `<span class="mini" title="de ${fmt(h.min)} à ${fmt(h.max)}">${h.comptes.map((c) => `<i style="height:${Math.max(2, c / max * 22)}px"></i>`).join("")}</span>`;
}

function afficherApercu({ apercu: a, script_disponible }) {
  $("apercu-kpis").innerHTML = [[a.lignes, "lignes"], [a.nb_colonnes, "colonnes"],
    [a.manquants_total_pct + " %", "de cases vides"], [a.doublons, "lignes en double"]]
    .map(([v, l]) => `<div class="kpi"><div class="val">${esc(v)}</div><div class="lib">${l}</div></div>`).join("");
  const e = a.echantillon;
  $("apercu-echantillon").innerHTML = `<tr>${e.colonnes.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>` +
    e.lignes.map((l) => `<tr>${l.map((v) => `<td>${esc(v)}</td>`).join("")}</tr>`).join("");
  $("apercu-colonnes").innerHTML = "<tr><th>Colonne</th><th>Format</th><th>Contenu probable</th><th>Cases vides</th><th>Valeurs différentes</th><th>Répartition</th></tr>" +
    a.colonnes.map((c) => `<tr><td><b>${esc(c.nom)}</b></td><td>${esc(nomFormat(c.type_pandas))}</td><td>${esc(NOMS_ROLES[c.role_probable] || c.role_probable)}</td>
      <td class="${c.manquants_pct > 20 ? "manque" : ""}">${c.manquants_pct} %</td><td>${c.valeurs_uniques}</td>
      <td>${c.histogramme ? miniHisto(c.histogramme) : c.repartition_top ? esc(Object.entries(c.repartition_top).slice(0, 3).map(([k, v]) => `${k} ${Math.round(v * 100)} %`).join(" · ")) : ""}</td></tr>`).join("");
  $("apercu-correlations").innerHTML = a.correlations_fortes.length
    ? `<h3>Colonnes qui évoluent ensemble</h3><p class="aide">${a.correlations_fortes.map((p) => `<code>${esc(p.colonnes[0])}</code> et <code>${esc(p.colonnes[1])}</code> (lien : ${fmt(p.correlation)})`).join(" · ")}</p>` : "";
  $("case-rejouer").hidden = !script_disponible;
  $("rejouer").checked = false;
  $("apercu").hidden = false;
}

$("lancer").onclick = async () => {
  const fd = new FormData();
  fd.append("nom", nomFichier);
  fd.append("rejouer", $("rejouer").checked);
  try {
    analyseId = (await api("/api/analyses", { method: "POST", body: fd })).id;
    montrer("attente");
    suivre();
  } catch (e) { $("erreur-import").textContent = e.message; $("erreur-import").hidden = false; }
};

// ---------- Historique et comparaison ----------
async function chargerHistorique() {
  const liste = await api("/api/analyses");
  $("historique").hidden = !liste.length;
  $("liste-historique").innerHTML = "<tr><th></th><th>Date</th><th>Fichier</th><th>À prédire</th><th>Meilleure méthode</th><th>État</th></tr>" +
    liste.map((a) => `<tr class="clic" data-id="${esc(a.id)}">
      <td>${a.statut === "termine" ? `<input type="checkbox" class="cmp-case" value="${esc(a.id)}">` : ""}</td>
      <td>${esc(a.date.replace("T", " "))}</td><td>${esc(a.fichier)}</td><td>${esc(a.cible ?? "—")}</td>
      <td>${a.meilleur_modele ? esc(nomModele(a.meilleur_modele)) + " (score " + fmt(a.score) + ")" : "—"}</td>
      <td><span class="statut ${esc(a.statut)}">${esc(NOMS_STATUTS[a.statut] || a.statut)}</span></td></tr>`).join("");
  document.querySelectorAll("#liste-historique tr.clic").forEach((tr) => {
    tr.onclick = (e) => { if (!e.target.matches("input")) { analyseId = tr.dataset.id; rafraichir(); } };
  });
  document.querySelectorAll(".cmp-case").forEach((c) => (c.onchange = () => {
    const n = document.querySelectorAll(".cmp-case:checked").length;
    $("comparer").disabled = n !== 2;
    $("comparer").textContent = n === 2 ? "Comparer les 2 analyses" : "Comparer (cochez 2)";
  }));
  $("comparer").disabled = true;
}

$("comparer").onclick = async () => {
  const ids = [...document.querySelectorAll(".cmp-case:checked")].map((c) => c.value);
  const [a, b] = await Promise.all(ids.map((i) => api("/api/analyses/" + i)));
  const ra = a.resultat, rb = b.resultat;
  const exA = new Set(ra.resultats.variables_exclues), exB = new Set(rb.resultats.variables_exclues);
  const diff = (x, y) => [...x].filter((c) => !y.has(c));
  const ligne = (l, va, vb) => `<tr><td>${l}</td><td>${va}</td><td>${vb}</td></tr>`;
  const metA = ra.resultats.metrique_principale, metB = rb.resultats.metrique_principale;
  const modeles = [...new Set([...Object.keys(ra.resultats.resultats), ...Object.keys(rb.resultats.resultats)])];
  const sc = (r, met, m) => (r.resultats[m] ? `${fmt(r.resultats[m][met].moyenne)} ± ${fmt(r.resultats[m][met].ecart_type)}` : "—");
  $("compare").innerHTML = `<table class="cmp"><tr><th></th><th>Analyse A</th><th>Analyse B</th></tr>` +
    ligne("Fichier", esc(a.fichier), esc(b.fichier)) + ligne("Date", esc(a.date), esc(b.date)) +
    ligne("À prédire", esc(ra.resultats.cible), esc(rb.resultats.cible)) +
    ligne("Lignes / colonnes utilisées", `${ra.resultats.nb_lignes} / ${ra.resultats.nb_variables}`, `${rb.resultats.nb_lignes} / ${rb.resultats.nb_variables}`) +
    ligne("Colonnes ignorées", [...exA].map(esc).join(", ") || "—", [...exB].map(esc).join(", ") || "—") +
    ligne("Lignes avant → après nettoyage", `${ra.modifications.lignes_avant} → ${ra.modifications.lignes_apres}`, `${rb.modifications.lignes_avant} → ${rb.modifications.lignes_apres}`) +
    `<tr><th colspan="3">Score par méthode ${metA === metB ? "(" + esc(nomMetrique(metA)) + ")" : "(mesures différentes : " + esc(nomMetrique(metA)) + " / " + esc(nomMetrique(metB)) + ")"}</th></tr>` +
    modeles.map((m) => ligne(esc(nomModele(m)), sc(ra, metA, m), sc(rb, metB, m))).join("") + "</table>";
  montrer("compare");
};
$("retour-compare").onclick = () => montrer("import");

// ---------- Suivi de l'analyse ----------
function suivre() { clearInterval(timer); timer = setInterval(rafraichir, 1500); rafraichir(); }

const ORDRE = ["analyser", "valider_cible", "nettoyer", "entrainer", "diagnostiquer", "rediger"];
const TITRES = { analyser: "Lecture et analyse de votre fichier…", valider_cible: "Préparation du nettoyage…",
  nettoyer: "Nettoyage des données…", entrainer: "Test de plusieurs méthodes de prédiction…",
  diagnostiquer: "Préparation des graphiques…", rediger: "Rédaction et vérification du rapport…" };

function majEtapes(a) {
  const finies = new Set(a.etapes_finies);
  const actuelle = ORDRE.find((e) => !finies.has(e));
  const visible = actuelle === "diagnostiquer" ? "entrainer" : actuelle;
  document.querySelectorAll("#etapes li").forEach((li) => {
    li.className = finies.has(li.dataset.e) ? "fait" : li.dataset.e === visible ? "actif" : "";
  });
  $("attente-titre").textContent = TITRES[actuelle] || "Terminé";
}

async function rafraichir() {
  const a = await api("/api/analyses/" + analyseId);
  majEtapes(a);
  if (a.statut === "en_cours") return montrer("attente");
  clearInterval(timer);
  if (a.statut === "attente_cible") afficherCible(a);
  else if (a.statut === "attente_script") afficherScript(a);
  else if (a.statut === "termine") afficherResultat(a);
  else {
    $("titre-erreur").textContent = a.statut === "annulee" ? "Analyse annulée" : "L'analyse n'a pas abouti";
    $("msg-erreur").textContent = a.erreur || "Erreur inconnue";
    montrer("erreur");
  }
}
$("annuler").onclick = async () => { await api(`/api/analyses/${analyseId}/annuler`, { method: "POST" }); rafraichir(); };

// ---------- Validation 1 : la cible ----------
function afficherCible(a) {
  const p = a.attente.proposition, fuites = a.attente.fuites;
  $("contexte").textContent = p.contexte;
  $("candidates").innerHTML = p.cibles_candidates.map((c) => {
    const reco = c.colonne === p.cible_recommandee;
    const alertes = (fuites[c.colonne] || []).map((f) =>
      `<div class="alerte">⚠ « <b>${esc(f.colonne)}</b> » donne presque à elle seule la réponse (score ${esc(f.score)}). C'est suspect : elle est sans doute connue seulement après coup. Elle sera ignorée.</div>`).join("") +
      c.colonnes_a_exclure.map((e) =>
      `<div class="alerte">Colonne ignorée : <b>${esc(e.colonne)}</b> — ${esc(e.raison)}</div>`).join("");
    return `<label class="option">
      <input type="radio" name="cible" value="${esc(c.colonne)}" ${reco ? "checked" : ""}>
      <span class="titre">${esc(c.colonne)}</span><span class="badge">${esc(nomTache(c.tache))}</span>${reco ? '<span class="badge reco">recommandée</span>' : ""}
      <div class="detail">${esc(c.justification)}</div>${alertes}</label>`;
  }).join("");
  const qs = p.questions_utilisateur || [];
  $("questions").hidden = !qs.length;
  $("questions").innerHTML = qs.length ? "<b>Questions pour vous</b><ul>" + qs.map((q) => `<li>${esc(q)}</li>`).join("") + "</ul>" : "";
  $("notes").value = "";
  $("exclusions").innerHTML = a.colonnes.map((c) =>
    `<label class="puce"><input type="checkbox" value="${esc(c)}">${esc(c)}</label>`).join("");
  montrer("cible");
}

$("valider-cible").onclick = async () => {
  const cible = document.querySelector("input[name=cible]:checked").value;
  const exclues = [...document.querySelectorAll("#exclusions input:checked")].map((i) => i.value).filter((c) => c !== cible);
  await envoyer({ cible, exclues, notes: $("notes").value });
};

// ---------- Validation 2 : le script (modifiable) ----------
function afficherScript(a) {
  codeInitial = a.attente.code;
  $("code").value = codeInitial;
  $("script-erreur").hidden = !a.attente.erreur;
  $("script-erreur").textContent = a.attente.erreur || "";
  $("refus").hidden = true;
  $("remarque").value = "";
  montrer("script");
}
$("approuver").onclick = () => envoyer({ approuve: true, code: $("code").value });
$("refuser").onclick = () => ($("refus").hidden = false);
$("refus-envoyer").onclick = () => envoyer({ approuve: false, remarque: $("remarque").value });

async function envoyer(corps) {
  try {
    await api(`/api/analyses/${analyseId}/reponse`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(corps) });
  } catch (e) { alert(e.message); return; }
  montrer("attente");
  suivre();
}

// ---------- Graphiques (SVG, une seule teinte) ----------
const EXPLICATIONS = {
  roc_auc: (v) => `Comment lire le score (${fmt(v)}) : si on prend un cas « oui » et un cas « non » au hasard, la meilleure méthode les remet dans le bon ordre dans environ ${Math.round(v * 100)} % des cas. 50 % = autant que le hasard, 100 % = parfait.`,
  f1_macro: (v) => `Comment lire le score (${fmt(v)}) : il mesure si la méthode se trompe peu, pour chacune des catégories. 0 = très mauvais, 1 = parfait.`,
  balanced_accuracy: (v) => `Comment lire le score (${fmt(v)}) : part de bonnes réponses, en donnant le même poids à chaque catégorie. 1 = parfait.`,
  r2: (v) => `Comment lire le score (${fmt(v)}) : la meilleure méthode explique environ ${Math.round(v * 100)} % des variations de ce que vous cherchez à prédire. 0 % = pas mieux que deviner la moyenne, 100 % = parfait.`,
  rmse: () => "Comment lire le score : c'est l'erreur moyenne de la méthode, dans la même unité que ce que vous prédisez. Plus il est petit, mieux c'est.",
  mae: () => "Comment lire le score : c'est l'écart moyen entre la prédiction et la réalité, dans la même unité. Plus il est petit, mieux c'est.",
};

function importanceHtml(items) {
  const max = Math.max(...items.map((i) => i.importance), 1e-9);
  return items.map((i) => `<div class="imp-ligne" title="écart-type ${fmt(i.ecart_type)}"><span class="nom">${esc(i.colonne)}</span>
    <div class="jauge"><i style="width:${Math.max(0, i.importance / max * 100)}%"></i></div><span class="val">${fmt(i.importance)}</span></div>`).join("");
}

function matriceHtml(m) {
  const max = Math.max(...m.valeurs.flat()) || 1;
  return `<table class="matrice"><tr><th></th><th colspan="${m.classes.length}">Prédit</th></tr>
    <tr><th>Réel</th>${m.classes.map((c) => `<th>${esc(c)}</th>`).join("")}</tr>` +
    m.valeurs.map((l, i) => `<tr><th>${esc(m.classes[i])}</th>${l.map((v) => {
      const a = v / max;
      return `<td style="background:rgba(0,113,227,${(0.08 + a * 0.85).toFixed(2)});color:${a > 0.55 ? "#fff" : "#1d1d1f"}">${v}</td>`;
    }).join("")}</tr>`).join("") + "</table>";
}

function axes(titreX, titreY) {
  return `<rect x="36" y="8" width="176" height="176" fill="none" stroke="#e8e8ed"/>
    <text x="124" y="212" text-anchor="middle">${esc(titreX)}</text>
    <text transform="translate(10 96) rotate(-90)" text-anchor="middle">${esc(titreY)}</text>`;
}

function rocSvg(r) {
  const X = (v) => 36 + v * 176, Y = (v) => 184 - v * 176;
  const pts = r.fpr.map((f, i) => `${X(f)},${Y(r.tpr[i])}`).join(" ");
  return `<svg viewBox="0 0 220 220" width="100%" style="max-width:300px" role="img" aria-label="Courbe ROC">${axes("Fausses alertes", "Bonnes détections")}
    <line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="#aeaeb2" stroke-dasharray="4 3"/>
    <polyline points="${pts}" fill="none" stroke="#0071e3" stroke-width="2" stroke-linejoin="round"/></svg>`;
}

function nuageSvg(points) {
  const vals = points.flatMap((p) => [p.reel, p.predit]);
  const lo = Math.min(...vals), hi = Math.max(...vals), E = (v) => (v - lo) / (hi - lo || 1);
  const X = (v) => 36 + E(v) * 176, Y = (v) => 184 - E(v) * 176;
  return `<svg viewBox="0 0 220 220" width="100%" style="max-width:300px" role="img" aria-label="Valeurs prédites contre valeurs réelles">${axes("Valeur réelle", "Valeur prédite")}
    <line x1="${X(lo)}" y1="${Y(lo)}" x2="${X(hi)}" y2="${Y(hi)}" stroke="#aeaeb2" stroke-dasharray="4 3"/>` +
    points.map((p) => `<circle cx="${X(p.reel)}" cy="${Y(p.predit)}" r="2.5" fill="#0071e3" fill-opacity=".55"><title>réel ${fmt(p.reel)} · prédit ${fmt(p.predit)}</title></circle>`).join("") + "</svg>";
}

// ---------- Résultats ----------
function afficherResultat(a) {
  const { rapport, avertissements = [], modifications: m, exemples = {}, resultats: res, synthese: s, diagnostics: d = {} } = a.resultat;
  const met = s.metrique, gain = s.gain_vs_baseline;
  $("synthese").innerHTML = [
    [nomModele(res.meilleur_modele), "Meilleure méthode"], [s.score_meilleur, "Son score"],
    [s.score_baseline, "Score de référence (prédiction simple)"], [(gain >= 0 ? "+" : "") + gain, "Amélioration par rapport à la référence"],
  ].map(([v, l]) => `<div class="kpi"><div class="val">${esc(v)}</div><div class="lib">${esc(l)}</div></div>`).join("");
  const expl = EXPLICATIONS[met];
  $("explication-metrique").hidden = !expl;
  if (expl) $("explication-metrique").textContent = expl(s.score_meilleur);

  const lignes = Object.entries(res.resultats);
  const maxi = Math.max(...lignes.map(([, r]) => Math.abs(r[met].moyenne))) || 1;
  $("tableau").innerHTML = `<tr><th>Méthode</th><th>Score moyen (± variation d'un test à l'autre)</th><th></th></tr>` +
    lignes.map(([n, r]) => `<tr class="${n === res.meilleur_modele ? "top" : ""}"><td>${esc(nomModele(n))}${s.modeles_equivalents_au_meilleur.includes(n) ? ' <span class="badge">aussi bonne que la meilleure</span>' : ""}</td>
      <td>${fmt(r[met].moyenne)} ± ${fmt(r[met].ecart_type)}</td>
      <td class="barre"><div class="jauge"><i style="width:${Math.abs(r[met].moyenne) / maxi * 100}%"></i></div></td></tr>`).join("");
  $("note-metrique").textContent = `Mesure du score : ${nomMetrique(met)}. ${res.nb_lignes} lignes et ${res.nb_variables} colonnes utilisées pour prédire « ${res.cible} » (${nomTache(res.tache)}). Chaque méthode a été testée 5 fois sur des parties différentes des données.`;

  // Diagnostics
  $("carte-diag").hidden = !d.importance_variables;
  if (d.importance_variables) {
    $("diag-titre").textContent = `Méthode étudiée : ${nomModele(d.modele)}. Ces graphiques sont calculés par le programme, pas rédigés par l'IA.`;
    let h = `<div><h3>Colonnes qui comptent le plus</h3><p class="aide">Plus la barre est longue, plus le résultat se dégrade quand on brouille cette colonne : elle est donc importante.</p>${importanceHtml(d.importance_variables)}</div>`;
    h += `<div><h3>Stabilité des tests</h3><p class="aide">Score obtenu à chacun des 5 tests. Des valeurs proches = résultat fiable.</p><div class="plis">${d.scores_par_pli.map((v, i) =>
      `<div><i style="height:${Math.max(2, Math.abs(v) / Math.max(...d.scores_par_pli.map(Math.abs)) * 70)}px" title="test ${i + 1}"></i>${fmt(v)}</div>`).join("")}</div></div>`;
    if (d.matrice_confusion) h += `<div><h3>Bonnes et mauvaises réponses</h3><p class="aide">Chaque ligne = la réalité, chaque colonne = ce que la méthode a répondu. Les cases de la diagonale sont les réponses justes.</p>${matriceHtml(d.matrice_confusion)}</div>`;
    if (d.roc) h += `<div><h3>Courbe de performance</h3><p class="aide">Plus la courbe monte vers le coin en haut à gauche, meilleure est la méthode. La ligne pointillée = le hasard.</p>${rocSvg(d.roc)}</div>`;
    if (d.predit_vs_reel) h += `<div><h3>Prédit contre réel</h3><p class="aide">Plus les points sont proches de la ligne pointillée, plus la prédiction est juste.</p>${nuageSvg(d.predit_vs_reel)}<p class="aide">Écart moyen ${fmt(d.residus.moyenne)} (dispersion ${fmt(d.residus.ecart_type)}).</p></div>`;
    $("diagnostics").innerHTML = h;
  } else if (d.erreur) {
    $("carte-diag").hidden = false;
    $("diag-titre").textContent = "Graphiques indisponibles : " + d.erreur;
    $("diagnostics").innerHTML = "";
  }

  // Modifications du nettoyage
  const mod = Object.entries(m.valeurs_modifiees_par_colonne), types = Object.entries(m.types_modifies || {});
  const liste = (cs) => (cs.length ? cs.map((c) => `<code>${esc(c)}</code>`).join(" ") : "aucune");
  $("modifs").innerHTML = `<ul class="liste-modifs">
    <li>Lignes : <b>${m.lignes_avant}</b> → <b>${m.lignes_apres}</b></li>
    <li>Colonnes supprimées : ${liste(m.colonnes_supprimees)}</li>
    <li>Colonnes ajoutées : ${liste(m.colonnes_ajoutees)}</li>
    <li>Format changé : ${types.length ? types.map(([c, t]) => `<code>${esc(c)}</code> (${esc(t.replace(/float\d*|int\d*/g, "nombre").replace(/object|str\w*/g, "texte"))})`).join(", ") : "aucun"}</li>
    <li>Valeurs changées : ${!m.comparaison_cellules ? "non vérifiable (le nombre de lignes a changé)"
      : mod.length ? mod.map(([c, n]) => `<code>${esc(c)}</code> (${n})`).join(", ") : "aucune"}</li>
    </ul>` + Object.entries(exemples).map(([c, ex]) => `<div class="exemples"><code>${esc(c)}</code> : ` +
      ex.slice(0, 3).map((e) => `${esc(e.avant)} → ${esc(e.apres)}`).join(" · ") + "</div>").join("");

  $("avertissements").hidden = !avertissements.length;
  $("avertissements").innerHTML = avertissements.length
    ? "<b>À vérifier : ces phrases du rapport n'ont pas pu être confirmées par les calculs</b><ul>" + avertissements.map((x) => `<li>${esc(x)}</li>`).join("") + "</ul>" : "";
  $("rapport").innerHTML = markdown(rapport);
  $("telecharger").href = `/api/analyses/${analyseId}/rapport.md`;
  $("word").href = `/api/analyses/${analyseId}/rapport.docx`;
  $("dossier").href = `/api/analyses/${analyseId}/dossier.zip`;
  montrer("resultat");
}
$("imprimer").onclick = () => window.print();

// ---------- Navigation ----------
function recommencer() {
  clearInterval(timer);
  nomFichier = null; analyseId = null;
  $("fichier").value = ""; $("apercu").hidden = true;
  $("zone-titre").textContent = "Glissez un CSV ici ou cliquez pour parcourir";
  $("zone-info").textContent = "50 Mo maximum";
  montrer("import");
}
$("nouvelle").onclick = recommencer;
$("recommencer").onclick = recommencer;
montrer("import");
