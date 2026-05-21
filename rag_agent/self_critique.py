from __future__ import annotations

import json
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from config import langfuse_handler, llm

_CRITIQUE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a strict technical reviewer. You are given a context (extracted"
            "from documents), a questions and an answer. Evaluate the answer ONLY"
            "against the provided context, do not introduce information from outside.\n"
            "Respond with ONLY a valid JSON object, no markdown fences\n"
            'Schema {{"score":<int 1-10>, "critique":<brief response>}}", '
            '"improved_answer":"<rewritten answer grounded in context, or null if score >=7>"}}'
        ),
        ("human", 
        "Context: \n{context}\n\nQuestion: {question}\n\nAnswer: {answer}"
        ),
    ]
)
_critique_chain = _CRITIQUE_PROMPT | llm | StrOutputParser()

def _build_callbacks():
    return [langfuse_handler] if langfuse_handler else []

def run_self_critique(question, answer, context:str=""):
    try:
        raw = _critique_chain.invoke(
            {"context":context, "question":question, "answer":answer},
            config = {"callbacks": _build_callbacks()}
        )
        
        cleaned = re.sub(r"```(?:json)?|```", "", raw).strip()
        result = json.loads(cleaned)
        
        score = int(result.get("score",10))
        improved = result.get("improved_answer", None)
        
        if score < 7 and improved and improved.lower() != "null":
            print(f"[self-critique] Score {score}/10")
            return improved
        print(f"[self-critique] Score {score}/10 - answer accepted")
        return answer
    except Exception as e:
        print(f"[self-critique] Parse error keeping the original answer {e}")
        return answer