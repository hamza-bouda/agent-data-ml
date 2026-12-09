import os
from dotenv import load_dotenv                 # lit le fichier .env
from langchain_deepseek import ChatDeepSeek

load_dotenv()                                  # charge DEEPSEEK_API_KEY dans l'environnement

llm = ChatDeepSeek(
    model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),  # nom du modèle lu dans .env
    temperature=0,                             # 0 = réponses stables, mieux pour un agent
    max_retries=2,                             # réessaie 2 fois en cas d'erreur réseau
)