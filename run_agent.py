from langchain_core.messages import HumanMessage
from agent import app

demande = (
    "bonjour comment ça va ? , Analyse data/brut.csv, nettoie-le vers data/test_propre.csv, puis entraîne "
    "un modèle pour prédire la colonne prix, et résume les résultats."
)

entree = {"messages": [HumanMessage(content=demande)]}
for etat in app.stream(entree, config={"recursion_limit": 15, "configurable": {"thread_id": "test"}}, stream_mode="values"):
    etat["messages"][-1].pretty_print()      # affiche chaque nouveau message