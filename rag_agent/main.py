"""all scripts this is script that run """

import logging
import traceback

from langchain_core.messages import HumanMessage

from agent import build_graph
from config import LANGFUSE_ENABLED, langfuse_handler
from guardrails import input_guardrail, output_guardrail
from memory import build_memory
import __main__

_BANNER = """
+--------------------------------------------------------------+
|           LANGCHAIN RAG AGENT 🦜🔗                            |
|                                                              |
|        Ask anything about a document in this chatbot         |
|        Type 'quit' or 'exit' to end the session              |
+--------------------------------------------------------------+
"""

def main():
    print(_BANNER)
    
    graph = build_graph()
    memory = build_memory()
    
    #persistnent state across session
    session_state = {
        "messages":[],
        "chat_history":[],
        "context":"",
        "answer":"",
        "critique_passed":False
    }
    
    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n[main] Session Ended")
            break
        
        if not user_input:
            continue
        if user_input.lower() in {"quit","exit"}:
            print(f"[main] Goodbye. Ending the Chat!")
            break
        
        #input guardrail
        block_reason = input_guardrail(user_input)
        if block_reason:
            print(f"[Guardrail] Input blocked: {block_reason}")
            continue
        
        turn_state = {
            **session_state, 
            "messages":session_state['messages'] + [HumanMessage(content=user_input)],
        }
        
        #invoke langgraph
        try:
            result = graph.invoke(turn_state)
        except Exception as e:
            print(f"[main] Graph invocation failed: {e}")
            traceback.print_exc()
            continue
        
        raw_answer = result.get("answer","")
        
        #output guardrail
        flagged = output_guardrail(raw_answer)
        final_answer = flagged if flagged else raw_answer
        
        print(f"\n Agent: {final_answer}")
        
        #update session state
        session_state["messages"] = result.get("messages",turn_state['messages'])
        session_state['context'] = result.get("context","")
        session_state["critique_passed"] = result.get("critique_passed", False)
        
        memory.add_user_message(user_input)
        memory.add_ai_message(final_answer)
        session_state['chat_history'] = memory.messages 
        
        if LANGFUSE_ENABLED and langfuse_handler:
            try:
                trace_url = langfuse_handler.get_trace_url()
                if trace_url:
                    print(f"[Langfuse] TRace: {trace_url}")
            except Exception:
                logging.debug("Langfuse trace URL unavailable", exc_info=True)
if __name__ == "__main__":
    main()

        
        
