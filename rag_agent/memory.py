#conversation history -> per session
#store multi-
# turn context 

#InMeoryCHatMessageHistory - HumanMessage, AiMessage
# memory.message -> inject  
#RAM -> 

from langchain_core.chat_history import InMemoryChatMessageHistory

def build_memory():
    return InMemoryChatMessageHistory()