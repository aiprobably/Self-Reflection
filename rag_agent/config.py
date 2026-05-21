## Shared infrastructure singletion pattern
#chage 

import os
from dotenv import load_dotenv
from langchain_aws import ChatBedrockConverse
from langchain_community.embeddings import FastEmbedEmbeddings

load_dotenv()

#Bedrock api langchain 
# ChatPromptAdapter.convert_messages_to_prompt()
# 
llm = ChatBedrockConverse(
    model = os.getenv("AWS_MODEL_ID"),
    region_name = os.getenv("AWS_DEFAULT_REGION"),
    max_tokens = 1024,
    temperature = 0.3
)

#emdebdding -> text -> FastEmbed
embeddings = FastEmbedEmbeddings(model_name="BAAI/bge-small-en-v1.5")

#langfuse
try:
    from langfuse.callback import CallbackHandler as LangfuseCallbackHandler
    
    langfuse_handler = LangfuseCallbackHandler(
        public_key = os.getenv("LANGFUSE_PUBLIC_KEY"),
        secret_key = os.getenv("LANGFUSE_SECRET_KEY"),
        host = os.getenv("LANGFUSE_HOST")
    )
    LANGFUSE_ENABLED = True
except Exception as e:
    print(f"Langfuse callback handler could not be initialized: {e}")
    LANGFUSE_ENABLED = False
    langfuse_handler = None
