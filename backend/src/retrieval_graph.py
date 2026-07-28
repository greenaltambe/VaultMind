# Orchestrates the retrieval flow including search, graph expansion, and reranking
import os
import sys
import json
from typing import TypedDict, List, Dict, Any, Optional
from langgraph.graph import StateGraph, START, END

# Ensure python path includes source directory
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retrieval.hybrid_search import hybrid_retrieve
from generate import generate_answer

# Define graph state
class GraphState(TypedDict, total=False):
    query: str
    retrieved_chunks: List[Dict[str, Any]]
    answer: str
    sources: List[Any]
    provider: str
    api_key: str
    model: Optional[str]
    base_url: Optional[str]
    max_output_tokens: Optional[int]

# Global resource holders for lazy loading
_embedder = None
_vector_store = None
_link_graph = None

def get_resources():
    """Lazily load and cache RAG pipeline resources."""
    global _embedder, _vector_store, _link_graph
    
    if _embedder is None:
        from embedding import Embedder
        _embedder = Embedder()
        
    if _vector_store is None:
        from vector_store import VectorStore
        _vector_store = VectorStore()
        
    if _link_graph is None:
        src_dir = os.path.dirname(os.path.abspath(__file__))
        embedded_chunks_path = os.path.join(src_dir, "embedded_chunks.json")
        _link_graph = {}
        if os.path.exists(embedded_chunks_path):
            try:
                with open(embedded_chunks_path, "r", encoding="utf-8") as f:
                    chunks = json.load(f)
                for chunk in chunks:
                    title = chunk.get("note_title")
                    if title not in _link_graph:
                        _link_graph[title] = set()
                    for link in chunk.get("links", []):
                        _link_graph[title].add(link)
            except Exception as e:
                print(f"Warning: Failed to load embedded_chunks.json for link graph: {e}", file=sys.stderr)
                
    return _embedder, _vector_store, _link_graph

# Define Nodes
def retrieve_node(state: GraphState) -> Dict[str, Any]:
    """Retrieves context chunks using hybrid search."""
    query = state["query"]
    embedder, vector_store, link_graph = get_resources()
    
    chunks = hybrid_retrieve(
        query=query,
        vector_store=vector_store,
        embedder=embedder,
        link_graph=link_graph,
        top_k=5
    )
    
    return {"retrieved_chunks": chunks}

def generate_node(state: GraphState) -> Dict[str, Any]:
    """Generates an answer using the retrieved context and chosen LLM provider."""
    query = state["query"]
    chunks = state["retrieved_chunks"]
    provider = state.get("provider", "claude")
    api_key = state.get("api_key")
    model = state.get("model")
    base_url = state.get("base_url")
    max_output_tokens = state.get("max_output_tokens")
    
    # Fallback to environment variables if api_key is missing
    if not api_key:
        if provider == "claude":
            api_key = os.environ.get("ANTHROPIC_API_KEY")
        elif provider in ("openai", "gpt"):
            api_key = os.environ.get("OPENAI_API_KEY")
        elif provider == "grok":
            api_key = os.environ.get("GROK_API_KEY")
        elif provider == "gemini":
            api_key = os.environ.get("GEMINI_API_KEY")
            
    res = generate_answer(
        query=query,
        chunks=chunks,
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        max_output_tokens=max_output_tokens,
    )
    
    return {
        "answer": res.get("answer", ""),
        "sources": res.get("sources", [])
    }

# Build Graph
workflow = StateGraph(GraphState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("generate", generate_node)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "generate")
workflow.add_edge("generate", END)

app = workflow.compile()

def run_pipeline(
    query: str,
    provider: str = "claude",
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    max_output_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """Invokes the LangGraph pipeline and returns answer and sources."""
    initial_state = {
        "query": query,
        "retrieved_chunks": [],
        "answer": "",
        "sources": [],
        "provider": provider,
        "api_key": api_key,
        "model": model,
        "base_url": base_url,
        "max_output_tokens": max_output_tokens,
    }
    result = app.invoke(initial_state)
    return {
        "answer": result.get("answer", ""),
        "sources": result.get("sources", [])
    }
