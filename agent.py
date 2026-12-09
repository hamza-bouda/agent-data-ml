from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver



from llm import llm
from tools import entrainer_modele, nettoyer_donnees, profiler_csv

# 1) Les outils et le LLM
outils = [tool(profiler_csv), tool(nettoyer_donnees), tool(entrainer_modele)]
llm_outils = llm.bind_tools(outils)

# 2) Les consignes permanentes de l'agent
CONSIGNES = SystemMessage(content=(
    "Tu es un assistant data. Tu dois profiler, nettoyer, puis entraîner un modèle "
    "sur le CSV indiqué par l'utilisateur. Appelle UN SEUL outil à la fois et attends "
    "son résultat. N'invente jamais de nom de colonne ni de fichier : utilise ceux "
    "fournis ou renvoyés par les outils. Ne modifie jamais le fichier source. "
    "À la fin, résume en français : problèmes détectés, actions de nettoyage, "
    "métriques (accuracy et f1), et une limite du modèle."
))

# 3) Le nœud "agent" : le LLM réfléchit
def noeud_agent(state: MessagesState):
    reponse = llm_outils.invoke([CONSIGNES] + state["messages"])
    return {"messages": [reponse]}

# 4) Le graphe
graphe = StateGraph(MessagesState)
graphe.add_node("agent", noeud_agent)
graphe.add_node("tools", ToolNode(outils))
graphe.add_edge(START, "agent")
graphe.add_conditional_edges("agent", tools_condition)
graphe.add_edge("tools", "agent")

app = graphe.compile(checkpointer=MemorySaver())