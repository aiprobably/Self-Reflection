#Langgraph -> 
# Node -> discrete processing step (ret, genrate, crotiw)
# Edges -> routing rules that dictactes node runs next?
# State -> TypedDict that every node read and mutate

# Chain -> Linear and seq (a -> b -> c)
# graph -> branch, loop, skip step 

from __future__ import annotations

import os
from typing import Annotated, TypedDict

from langchain_community.vectorstores import FAISS
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
#langgraph
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from config import embeddings, langfuse_handler, llm
from self_critique import run_self_critique

FAISS_INDEX_PATH = "./faiss_index"
TOP_K = 4

#State Schema - 
"""add_messages is a reducer, new messagesa re appended not replaced"""
class AgentState(TypedDict):
    messages: Annotated[list[BaseMessage],add_messages]
    chat_history: list[BaseMessage]
    context : str
    answer : str 
    critique_passed : bool
    
def _load_retriever():
    if not os.path.exists(FAISS_INDEX_PATH):
        raise FileNotFoundError(
            f"FAISS index not found at '{FAISS_INDEX_PATH}'."
            "Run: python ingest.py ./docs"
        )
    vs = FAISS.load_local(
        FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True
    )
    return vs.as_retriever(search_kwargs={"k": TOP_K})

retriever = _load_retriever()

try:
    from langchain_community.tools import TavilySearchResults
    tavily = TavilySearchResults(max_results=3)
    TAVILY_ENABLED = True
except Exception:
    tavily = None
    TAVILY_ENABLED = False


_SYSTEM = (
    "You are a helpful assistant. The context nelow is content extarcted from"
    "documents that have alreasy been uploaded and processed. it is the document"
    "Answer the question using ONLY the provided context"
    "If the answer is present in the context, state it clearly"
    "if the asnwer os geuinely not in the context, say"
    "'I could not find that in the provided documents.'"
    "Never say 'no document was provided' tne context below is the document \n\n"
    "Context :\n{context}"
)

_prompt= ChatPromptTemplate.from_messages(
    [
        ("system",_SYSTEM),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human","{question}")
    ]
)
#LCEL 
_gen_chain = _prompt | llm | StrOutputParser()


def _callbacks():
    return [langfuse_handler] if langfuse_handler else []

#Node functions agents

def _latest_human(state: AgentState):
    for msg in reversed(state.get("messages",[])):
        if isinstance(msg, HumanMessage):
            return msg.content
    return ""

#FAISS - vector db VECTOR STORE
def retrieve_node(state: AgentState):
    """Fetch top-k chuks from FAISS"""
    question = _latest_human(state)
    if not question:
        return {"context":""}
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs) if docs else ""
    return {"context": context}
    
def tool_node(state:AgentState):
    """Fallback -> if the ret from vecrtor i will fo internet"""
    question = _latest_human(state)
    if not TAVILY_ENABLED or tavily is None:
        print("[agent] Tavily not available no fallback to go to")
        return {"context":""}
    print(" [agent] Noe local docs found - falling back to web search")
    try:
        results = tavily.invoke(question)
        web_context = "\n\n".join(
            f"[Web] {r.get('title', '')}: {r.get('content', '')}"
            for r in results
        )
    except Exception as e:
        print(f"[agent] Web search failed: {e}")
        web_context = ""
    combined = (web_context + "\n\n" + state.get("context","")).strip()
    return {"context": combined}

def generate_node(state: AgentState):
    """Call LLM with retreived cniotex and conversaio history"""
    question = _latest_human(state)
    answer = _gen_chain.invoke(
        {
            "context":state.get("context",""),
            "chat_history":state.get("chat_history",[]),
            "question": question,
        },
        config = {"callbacks":_callbacks()},
    )
    return {"answer": answer}

def critique_node(state:AgentState):
    """replace answer if the crique"""
    question = _latest_human(state)
    final_answer = run_self_critique(
        question, state["answer"],state.get("context","")
    )
    return {"answer": final_answer, "critique_passed":True}

def output_node(state:AgentState):
    """Append final asnwer to messages langgaph expose AIMessage"""
    return {"messages":[AIMessage(content=state["answer"])]}

#- Routing logic------
def _route_after_retrieve(state: AgentState):
    if not state.get("context","").strip():
        return "tool_node"
    return "generate_node"

# ---------------- assemble graph ------
def build_graph():
    g = StateGraph(AgentState)
    
    g.add_node("retrieve_node", retrieve_node)
    g.add_node("tool_node", tool_node)
    g.add_node("generate_node", generate_node)
    g.add_node("critique_node",critique_node)
    g.add_node("output_node",output_node)
    
    g.add_edge(START, "retrieve_node")
    g.add_conditional_edges(
        "retrieve_node", _route_after_retrieve,
        {"tool_node":"tool_node", "generate_node":"generate_node"}
    )
    g.add_edge("tool_node","generate_node")
    g.add_edge("generate_node", "critique_node")
    g.add_edge("critique_node","output_node")
    g.add_edge("output_node",END)
    return g.compile()
