# Assistant Données (agent-data-ml)

Un assistant qui prend **n'importe quel fichier CSV** et fait tout le parcours d'une analyse de données :

> **lire** le fichier → **nettoyer** (avec votre validation) → **tester plusieurs méthodes de prédiction** → **écrire un rapport**

Il s'utilise depuis une **interface web** simple (pensée pour un consultant) ou en **ligne de commande** (pour un analyste de données).

---

## L'idée en une phrase

> **L'IA décide et explique ; le code calcule et exécute.**

Tout chiffre qui apparaît dans un rapport vient d'un calcul du programme, jamais d'une estimation de l'IA. Rien n'est écrit en dur pour un jeu de données précis : aucun nom de colonne, aucun nom de dataset.

```mermaid
flowchart LR
    subgraph IA["🧠 L'IA (DeepSeek) décide et explique"]
        A1[Propose la cible à prédire]
        A2[Écrit le script de nettoyage]
        A3[Rédige le rapport]
    end
    subgraph CODE["⚙️ Le code calcule et exécute"]
        B1[Profil des colonnes, fuites, corrélations]
        B2[Exécute le nettoyage dans un processus isolé]
        B3[Entraîne, compare, mesure]
        B4[Vérifie chaque phrase du rapport]
    end
    A1 --- B1
    A2 --- B2
    B3 --- A3
    A3 --- B4
```

---

## Le parcours

Deux étapes demandent **votre validation** : rien n'est exécuté sans que vous ayez lu et accepté.

```mermaid
flowchart TD
    S([📂 Votre fichier CSV]) --> N1[1. Analyse<br/>profil calculé par le code<br/>+ proposition de l'IA]
    N1 --> V1{{"✋ Validation 1<br/>Que voulez-vous prédire ?<br/>Colonnes à ignorer, précisions"}}
    V1 --> N2[2. Nettoyage<br/>l'IA écrit un script]
    N2 --> V2{{"✋ Validation 2<br/>Vous lisez, modifiez,<br/>acceptez ou refusez le script"}}
    V2 -- refus + remarque --> N2
    V2 -- accepté --> N3[Script contrôlé puis exécuté<br/>dans un processus isolé]
    N3 --> N4[3. Entraînement<br/>plusieurs méthodes comparées<br/>par validation croisée, suivi MLflow]
    N4 --> N5[4. Diagnostics<br/>colonnes importantes, matrice de confusion,<br/>courbe ROC ou prédit vs réel]
    N5 --> N6[5. Rapport<br/>rédigé par l'IA,<br/>vérifié par le code]
    N6 --> E([📄 Rapport + graphiques<br/>Word, texte, PDF, dossier complet])
```

### Ce qui est contrôlé automatiquement

| Risque | Protection |
|---|---|
| L'IA écrit un script dangereux | Inspection du code **sans l'exécuter** (pas d'accès aux fichiers, au réseau, à `eval`/`exec`…), puis exécution dans un **processus séparé** avec limite de temps |
| Une colonne « triche » (elle contient déjà la réponse) | Détection de **fuites** par le code, ces colonnes sont ignorées à l'entraînement |
| Le nettoyage détruit les données | Contrôles de bon sens : la cible est intacte, pas plus de 10 % de lignes perdues |
| Le rapport raconte des choses fausses | Le code relit le rapport : toute **colonne citée comme traitée** sans modification constatée, et tout **nombre absent des calculs**, est signalé (et le rapport est réécrit une fois) |
| L'IA invente des colonnes | Les noms de colonnes proposés sont comparés au vrai fichier |

---

## L'interface web

```
┌──────────────────────────────────────────────────────────────┐
│ ●  Assistant Données                       + Nouvelle analyse │
├──────────────────────────────────────────────────────────────┤
│   Objectif ─── Nettoyage ─── Prédiction ─── Rapport           │
│                                                               │
│  ┌─────────────────────────────────────────────────────────┐ │
│  │  Importez votre fichier                                  │ │
│  │  ┌───────────────────────────────────────────────────┐  │ │
│  │  │     Glissez un CSV ici ou cliquez pour parcourir   │  │ │
│  │  └───────────────────────────────────────────────────┘  │ │
│  └─────────────────────────────────────────────────────────┘ │
│  ┌─────────────────────────────────────────────────────────┐ │
│  │  Aperçu : 1309 lignes · 14 colonnes · 21 % de cases vides│ │
│  │  Premières lignes · Colonnes · Corrélations              │ │
│  │                              [ Lancer l'analyse ]        │ │
│  └─────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

Ce que voit le consultant, dans l'ordre :

1. **Aperçu des données** avant de lancer quoi que ce soit.
2. **Étape 1 : que voulez-vous prédire ?** Cartes de choix, alertes sur les colonnes suspectes, champ de précisions.
3. **Étape 2 : nettoyage proposé.** Le script est affiché et **modifiable** ; on peut le refuser avec une remarque pour en obtenir un autre.
4. **Résultats** : meilleure méthode, score expliqué en langage simple, comparaison des méthodes.
5. **Comprendre la prédiction** : colonnes qui comptent le plus, stabilité des tests, bonnes et mauvaises réponses, courbes.
6. **Ce que le nettoyage a changé** : lignes, colonnes, formats, exemples avant → après (calculé par le code).
7. **Rapport** avec avertissements éventuels, et exports **Word**, **texte**, **PDF** (Imprimer), **dossier complet .zip**.
8. **Historique** des analyses et **comparaison** de deux analyses.

---

## Installation (Windows)

Prérequis : Python 3.11 ou plus, et une clé API DeepSeek.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install langgraph langchain langchain-deepseek pandas scikit-learn mlflow python-dotenv fastapi uvicorn python-multipart python-docx
```

Créez un fichier `.env` à la racine (il est ignoré par git, ne le partagez jamais) :

```
DEEPSEEK_API_KEY=votre_cle
DEEPSEEK_MODEL=deepseek-chat
```

## Utilisation

### Interface web

```powershell
lancer.bat            # ou : python serveur.py
```

Puis ouvrez http://127.0.0.1:8000. Le serveur n'écoute que sur votre machine.

### Ligne de commande

```powershell
python run_graphe.py data\titanic.csv             # parcours complet avec les 2 validations
python run_graphe.py data\titanic.csv --rejouer   # réutilise le nettoyage déjà validé, sans nouvelle génération par l'IA
python pipeline.py data\titanic.csv               # version linéaire simple, gardée pour comparaison
```

Le script de nettoyage validé est sauvegardé dans `data/scripts/<nom>_nettoyage.py` : on peut le **rejouer** sur le même fichier sans refaire appel à l'IA.

---

## Structure du projet

| Fichier | Rôle |
|---|---|
| `analyste.py` | Profil des colonnes (calculé), détection de fuites, proposition de l'IA (cible, points d'attention) |
| `nettoyage.py` | Inspection du script (AST), exécution isolée, contrôles, résumé des modifications, rejeu |
| `entrainement.py` | Pipeline scikit-learn, validation croisée, suivi MLflow, diagnostics du modèle |
| `rapport.py` | Rédaction du rapport et **vérification par le code** |
| `graphe.py` | Le graphe LangGraph : 6 étapes, 2 interruptions pour validation humaine |
| `run_graphe.py` | Lanceur en ligne de commande du graphe |
| `serveur.py` | Serveur web (FastAPI) : import, suivi, historique, exports |
| `exploration.py` | Aperçu des données avant analyse |
| `export_word.py` | Export du rapport en `.docx` |
| `web/` | L'interface : `index.html`, `style.css`, `app.js` (sans framework) |
| `pipeline.py` | Version linéaire de référence |
| `test/` | Tests (voir ci-dessous) |

> `agent.py`, `tools.py`, `run_agent.py`, `api.py` et le `Dockerfile` appartiennent à une **ancienne version** de l'agent, conservée pour mémoire et destinée à être remplacée.

### Le graphe LangGraph

```mermaid
stateDiagram-v2
    [*] --> analyser
    analyser --> valider_cible
    valider_cible --> nettoyer: ✋ interruption 1
    nettoyer --> entrainer: ✋ interruption 2 (script)
    nettoyer --> [*]: nettoyage refusé ou échoué
    entrainer --> diagnostiquer
    diagnostiquer --> rediger
    rediger --> [*]
```

Chaque nœud ne fait qu'appeler les fonctions existantes : la logique métier reste dans les modules, pas dans le graphe.

---

## Tests

```powershell
python test\test_resumer_modifications.py   # résumé avant/après du nettoyage, sans réseau
python test\test_graphe.py                  # graphe complet avec un FAUX LLM, sans réseau
```

`test_graphe.py` vérifie le parcours complet, le rejeu, un script modifié interdit, le refus avec remarque, le refus simple, la vérification du rapport et les diagnostics en régression.

---

## Limites connues

- Une analyse **en attente de validation** ne survit pas à un redémarrage du serveur (le point de reprise est en mémoire) : elle apparaît « interrompue ».
- **Annuler** n'arrête pas le calcul déjà lancé : son résultat est simplement ignoré.
- Le choix de la métrique, des méthodes ou du nombre de tests (5) n'est pas encore paramétrable.
- Le dossier `data/` n'est pas versionné (il peut contenir des données clients) : placez-y vos propres CSV.
- Les graphiques sont dans l'interface et dans l'impression PDF ; l'export Word contient des tableaux, pas les graphiques.
