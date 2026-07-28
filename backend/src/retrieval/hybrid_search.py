# Performs hybrid keyword and semantic search over vector database
import os
import sys
from typing import List, Dict, Any, Optional
from qdrant_client.models import Filter, FieldCondition, MatchValue

# Ensure parent or sibling directories are in path for relative import robustness
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from graph_expand import expand_via_links

def hit_to_chunk_dict(hit: Any, source: str) -> Dict[str, Any]:
    """Helper to convert Qdrant hit (dict or ScoredPoint) to a flat chunk dictionary."""
    if isinstance(hit, dict):
        payload = hit.get("payload") or {}
        chunk_id = hit.get("id")
        score = hit.get("score")
    else:
        payload = hit.payload or {}
        chunk_id = hit.id
        score = hit.score

    return {
        "chunk_id": chunk_id,
        "note_title": payload.get("note_title"),
        "note_path": payload.get("note_path"),
        "heading": payload.get("chunk_heading", payload.get("heading")),
        "chunk_heading": payload.get("chunk_heading", payload.get("heading")),
        "text": payload.get("text"),
        "tags": payload.get("tags", []),
        "links": payload.get("links", []),
        "score": score,
        "retrieval_source": source
    }

def hybrid_retrieve(
    query: str,
    vector_store,
    embedder,
    link_graph: Dict[str, set],
    top_k: int = 5
) -> List[Dict[str, Any]]:
    """
    Retrieves chunks matching the query using vector search and graph link expansion.
    """
    # 1. Embed the query
    query_vectors = embedder.embed_texts([query])
    if not query_vectors:
        return []
    query_vector = query_vectors[0]

    # 2. Vector search the store for top_k chunks
    vector_results = vector_store.search(
        collection_name="obsidian_vault",
        query_vector=query_vector,
        top_k=top_k
    )

    # 3. Collect distinct note titles from those results
    seed_titles = []
    for hit in vector_results:
        payload = hit.get("payload") if isinstance(hit, dict) else hit.payload
        if payload and payload.get("note_title"):
            seed_titles.append(payload["note_title"])
    seed_titles = list(set(seed_titles))

    # 4. Expand via links with hops=1
    all_titles = expand_via_links(seed_titles, link_graph, hops=1)

    # 5. Look up chunks for newly-added notes in Qdrant by note_title
    newly_added_titles = all_titles - set(seed_titles)
    graph_chunks = []

    for title in newly_added_titles:
        filter_condition = Filter(
            must=[
                FieldCondition(
                    key="note_title",
                    match=MatchValue(value=title)
                )
            ]
        )
        try:
            # Simple payload-filtered lookup
            res = vector_store.client.query_points(
                collection_name="obsidian_vault",
                query=None,
                query_filter=filter_condition,
                limit=1
            ).points
            graph_chunks.extend(res)
        except Exception as e:
            print(f"Error querying note '{title}' from vector store: {e}", file=sys.stderr)

    # 6. Merge, deduplicate, and tag results
    seen_ids = set()
    merged_results = []

    for hit in vector_results:
        chunk_dict = hit_to_chunk_dict(hit, "vector")
        cid = chunk_dict["chunk_id"]
        if cid not in seen_ids:
            seen_ids.add(cid)
            merged_results.append(chunk_dict)

    for hit in graph_chunks:
        chunk_dict = hit_to_chunk_dict(hit, "graph")
        cid = chunk_dict["chunk_id"]
        if cid not in seen_ids:
            seen_ids.add(cid)
            merged_results.append(chunk_dict)

    return merged_results
