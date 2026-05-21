# RAG split my doc in chunks, embed -> vector db
from __future__ import annotations

import argparse
import os
import sys

from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import embeddings

#faiss - path
FAISS_INDEX_PATH = "./faiss_index"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

def _load_folder(folder):
    """Load all .pdf and .txt files from folder, return combined document list"""
    docs = []
    
    #pdf, split by page, presereve page number in metadata
    pdf_loader = DirectoryLoader(
        folder,
        glob = "**/*.pdf",
        loader_cls = PyPDFLoader,
        show_progress = True
    )
    docs.extend(pdf_loader.load())
    
    #txt, load as single document, store filename in metadata
    txt_loader = DirectoryLoader(
        folder,
        glob = "**/*.txt",
        loader_cls = TextLoader,
        loader_kwargs = {"encoding": "utf-8"},
        show_progress = True
    )
    docs.extend(txt_loader.load())
    return docs

def ingest(folder):
    if not os.path.isdir(folder):
        print(f"[ingest] Error: {folder} is not a valid directory")
        sys.exit(1)
    print(f"[ingest] Loading documents from {folder}")
    docs = _load_folder(folder)
    
    if not docs:
        print(f"[ingest] no .pdf or .txt document are found. Add diles the /docs folder.")
        sys.exit(1)
    
    # split ---------------------------------------------------------------
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = CHUNK_SIZE,
        chunk_overlap = CHUNK_OVERLAP,
        separators = ["\n\n","\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(docs)
    print(f"[ingest] split {len(docs)} documents ->> into {len(chunks)} chunks")
    
    # Embed + index ---------------------------------------------------------------
    print("[ingest] Creating vectorstore index... (this may take some time)")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(FAISS_INDEX_PATH)
    print(f"[ingest] Ingestion complete. Index saved to {FAISS_INDEX_PATH}")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest documents in to FAISS")
    parser.add_argument(
        "folder",  #name argument
        nargs = "?", # ? optional variable ?, +, * 
        default = "./docs", #folder , ./docs
        help = "Folder containing .txt files (default : ./docs)"
    )
    args = parser.parse_args()
    ingest(args.folder)
        