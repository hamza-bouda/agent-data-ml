import uuid
from fastapi import FastAPI
from langchain_core.messages import HumanMessage
from pydantic import BaseModel

from agent import app as agent

api = FastAPI(title="Agent Data/ML")


class Requete(BaseModel):                        # forme du JSON attendu
    demande: str
    conversation_id: str | None = None           # facultatif : pour continuer une discussion


@api.post("/agent")
def lancer_agent(req: Requete):
    cid = req.conversation_id or str(uuid.uuid4())          # nouvelle conversation si absent
    config = {"configurable": {"thread_id": cid}, "recursion_limit": 15}

    resultat = agent.invoke(
        {"messages": [HumanMessage(content=req.demande)]}, config=config
    )
    messages = resultat["messages"]
    outils = [tc["name"] for m in messages for tc in getattr(m, "tool_calls", [])]

    return {
        "conversation_id": cid,                  # à renvoyer pour continuer la discussion
        "reponse": messages[-1].content,         # dernier message = réponse finale
        "outils_appeles": outils,                # trace des outils utilisés
    }