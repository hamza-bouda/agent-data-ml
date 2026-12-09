import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # racine du projet

from llm import llm
from langchain_core.tools import tool
from tools import profiler_csv

profiler = tool(profiler_csv)                  # transforme ta fonction en outil LangChain
                                               # (le nom, la docstring et les types sont lus automatiquement)
llm_outils = llm.bind_tools([profiler])        # dit au LLM : "voici l'outil que tu peux appeler"

rep = llm_outils.invoke("Analyse le fichier data/brut.csv")
print(rep.tool_calls)                          # l'appel d'outil décidé par le LLM