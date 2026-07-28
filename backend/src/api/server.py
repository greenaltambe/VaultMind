# API server hosting endpoints for plugin interactions
import os
import sys
import json
from typing import Optional, List, Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure parent directory is in sys.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

app = FastAPI(title="Obsidian RAG Chatbot API")

# Add CORS middleware to support Obsidian app protocol and localhost
app.add_middleware(
    CORSMiddleware,
    allow_origins=["app://obsidian.md", "http://localhost", "https://localhost"],
    allow_origin_regex=r"https?://localhost(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class IngestRequest(BaseModel):
    vault_path: str

class QueryRequest(BaseModel):
    question: str
    provider: str
    api_key: Optional[str] = None
    model: Optional[str] = None
    base_url: Optional[str] = None
    max_output_tokens: Optional[int] = Field(default=None, ge=1, le=32768)


class SourceCitation(BaseModel):
    note_title: str
    note_path: str
    heading: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[SourceCitation]

@app.get("/health")
def health():
    """Simple health check endpoint."""
    return {"status": "ok"}

@app.post("/ingest")
def ingest(req: IngestRequest):
    """Walks the vault path, parses markdown notes, embeds them, and indexes in Qdrant."""
    vault_path = req.vault_path
    if not os.path.exists(vault_path):
        # If running inside container, translate absolute host path to container-relative path
        parts = vault_path.replace("\\", "/").split("/")
        parts_lower = [p.lower() for p in parts]
        if "vaultmind" in parts_lower:
            idx = parts_lower.index("vaultmind")
            relative_path = os.path.join(*parts[idx+1:])
            app_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            candidate = os.path.join(app_dir, relative_path)
            if os.path.exists(candidate):
                vault_path = candidate

    if not os.path.exists(vault_path):
        raise HTTPException(status_code=400, detail=f"Provided vault path does not exist: {req.vault_path}")

    try:
        from ingestion.parser import parse_vault
        from embedding import Embedder
        from vector_store import VectorStore
        import retrieval_graph

        # 1. Parse notes in vault
        chunks = parse_vault(vault_path)
        if not chunks:
            return {"chunks_indexed": 0}

        # 2. Embed chunks
        embedder = Embedder()
        embedded_chunks = embedder.embed_chunks(chunks)

        # 3. Upsert to vector store
        vector_store = VectorStore()
        vector_size = len(embedded_chunks[0]["embedding"])
        vector_store.create_collection("obsidian_vault", vector_size)
        vector_store.upsert_chunks("obsidian_vault", embedded_chunks)

        # 4. Persist to embedded_chunks.json for the retrieval graph to load
        src_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        embedded_path = os.path.join(src_dir, "embedded_chunks.json")
        with open(embedded_path, "w", encoding="utf-8") as f:
            json.dump(embedded_chunks, f, indent=2, default=str)

        # 5. Rebuild and update the singleton link graph in memory
        global_link_graph = {}
        for chunk in embedded_chunks:
            title = chunk.get("note_title")
            if title not in global_link_graph:
                global_link_graph[title] = set()
            for link in chunk.get("links", []):
                global_link_graph[title].add(link)

        retrieval_graph._link_graph = global_link_graph

        return {"chunks_indexed": len(embedded_chunks)}

    except Exception as e:
        # Don't leak details in case of server exceptions, log standard error
        print(f"Error during ingestion: {e}", file=sys.stderr)
        raise HTTPException(status_code=500, detail="An internal error occurred during ingestion.")

@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest):
    """Orchestrates query resolution through LangGraph using the selected LLM provider."""
    try:
        from retrieval_graph import run_pipeline
        
        res = run_pipeline(
            query=req.question,
            provider=req.provider,
            api_key=req.api_key,
            model=req.model,
            base_url=req.base_url,
            max_output_tokens=req.max_output_tokens,
        )
        return {
            "answer": res.get("answer", ""),
            "sources": res.get("sources", [])
        }
    except ValueError as e:
        # ValueError is raised by get_provider for unknown providers or missing keys
        error_msg = str(e)
        # Redact the api_key from error messages to prevent leakage
        if req.api_key and req.api_key in error_msg:
            error_msg = error_msg.replace(req.api_key, "[REDACTED]")
        raise HTTPException(status_code=400, detail=error_msg)
    except Exception as e:
        print(f"Error during query execution: {e}", file=sys.stderr)
        raise HTTPException(status_code=500, detail="An internal error occurred during query execution.")
