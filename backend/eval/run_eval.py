# Runs evaluation pipeline using the golden dataset
import os
import sys
import json
from typing import List, Dict, Any, Set, Tuple

# Add backend/src to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from ingestion.parser import parse_vault
from embedding import Embedder
from vector_store import VectorStore
from retrieval.hybrid_search import hybrid_retrieve
import retrieval_graph

def prepare_database() -> Tuple[VectorStore, Embedder, Dict[str, Set[str]]]:
    """Ensures Qdrant is populated with vault-temp chunks before eval starts."""
    vault_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "vault-temp"))
    if not os.path.exists(vault_path):
        print(f"Error: vault-temp directory not found at: {vault_path}", file=sys.stderr)
        sys.exit(1)

    print("Step 1: Parsing vault-temp notes...")
    chunks = parse_vault(vault_path)
    if not chunks:
        print("Error: No markdown notes found in vault-temp.", file=sys.stderr)
        sys.exit(1)
    print(f"Parsed {len(chunks)} note chunks.")

    print("Step 2: Generating text embeddings...")
    embedder = Embedder()
    embedded_chunks = embedder.embed_chunks(chunks)

    print("Step 3: Indexing chunks into Qdrant collection 'obsidian_vault'...")
    store = VectorStore()
    vector_size = len(embedded_chunks[0]["embedding"])
    store.create_collection("obsidian_vault", vector_size)
    store.upsert_chunks("obsidian_vault", embedded_chunks)
    print("Database indexing complete.")

    # Save to embedded_chunks.json
    src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))
    embedded_path = os.path.join(src_dir, "embedded_chunks.json")
    with open(embedded_path, "w", encoding="utf-8") as f:
        json.dump(embedded_chunks, f, indent=2, default=str)
    print(f"Saved cache to {embedded_path}")

    # Build and cache the link graph
    link_graph = {}
    for chunk in embedded_chunks:
        title = chunk.get("note_title")
        if title not in link_graph:
            link_graph[title] = set()
        for link in chunk.get("links", []):
            link_graph[title].add(link)

    retrieval_graph._link_graph = link_graph
    return store, embedder, link_graph

def compute_metrics(retrieved_titles: List[str], expected_titles: List[str]) -> Tuple[float, float]:
    """Computes Recall@5 and Reciprocal Rank (RR) for a query."""
    expected_set = set(expected_titles)
    if not expected_set:
        return 0.0, 0.0

    # Recall@5
    top5_retrieved = retrieved_titles[:5]
    intersection = set(top5_retrieved) & expected_set
    recall = len(intersection) / len(expected_set)

    # Reciprocal Rank
    rr = 0.0
    for idx, title in enumerate(retrieved_titles):
        if title in expected_set:
            rr = 1.0 / (idx + 1)
            break

    return recall, rr

def main():
    # Setup directories
    eval_dir = os.path.dirname(os.path.abspath(__file__))
    golden_set_path = os.path.join(eval_dir, "golden_set.json")
    results_path = os.path.join(eval_dir, "results.json")

    if not os.path.exists(golden_set_path):
        print(f"Error: {golden_set_path} not found.", file=sys.stderr)
        sys.exit(1)

    # Reindex database
    store, embedder, link_graph = prepare_database()

    # Load golden set
    with open(golden_set_path, "r", encoding="utf-8") as f:
        golden_set = json.load(f)

    print(f"\nRunning evaluation on {len(golden_set)} queries...")
    
    vector_recalls = []
    vector_rrs = []
    hybrid_recalls = []
    hybrid_rrs = []

    detailed_results = []

    for item in golden_set:
        question = item["question"]
        expected = item["expected_note_titles"]

        # Run vector-only retrieval
        query_vector = embedder.embed_texts([question])[0]
        vector_hits = store.search("obsidian_vault", query_vector, top_k=5)
        # Extract note titles
        vector_titles = []
        for hit in vector_hits:
            title = hit["payload"].get("note_title") if isinstance(hit, dict) else hit.payload.get("note_title")
            if title:
                vector_titles.append(title)
        
        # Deduplicate while preserving order
        seen = set()
        vector_titles = [x for x in vector_titles if not (x in seen or seen.add(x))]

        # Run hybrid retrieval
        hybrid_hits = hybrid_retrieve(
            query=question,
            vector_store=store,
            embedder=embedder,
            link_graph=link_graph,
            top_k=5
        )
        hybrid_titles = []
        for hit in hybrid_hits:
            title = hit.get("note_title")
            if title:
                hybrid_titles.append(title)
        
        seen_h = set()
        hybrid_titles = [x for x in hybrid_titles if not (x in seen_h or seen_h.add(x))]

        # Compute metrics
        v_recall, v_rr = compute_metrics(vector_titles, expected)
        h_recall, h_rr = compute_metrics(hybrid_titles, expected)

        vector_recalls.append(v_recall)
        vector_rrs.append(v_rr)
        hybrid_recalls.append(h_recall)
        hybrid_rrs.append(h_rr)

        detailed_results.append({
            "question": question,
            "expected_note_titles": expected,
            "vector_only": {
                "retrieved": vector_titles,
                "recall@5": v_recall,
                "rr": v_rr
            },
            "hybrid": {
                "retrieved": hybrid_titles,
                "recall@5": h_recall,
                "rr": h_rr
            }
        })

    # Average metrics
    avg_v_recall = sum(vector_recalls) / len(vector_recalls)
    avg_v_mrr = sum(vector_rrs) / len(vector_rrs)
    avg_h_recall = sum(hybrid_recalls) / len(hybrid_recalls)
    avg_h_mrr = sum(hybrid_rrs) / len(hybrid_rrs)

    # Print Comparison Table
    print("\n" + "="*47)
    print(f"{'Metric':<15} | {'Vector-Only':<13} | {'Hybrid':<13}")
    print("-"*47)
    print(f"{'Recall@5':<15} | {avg_v_recall:<13.4f} | {avg_h_recall:<13.4f}")
    print(f"{'MRR':<15} | {avg_v_mrr:<13.4f} | {avg_h_mrr:<13.4f}")
    print("="*47 + "\n")

    # Optionally write results to results.json
    try:
        output_data = {
            "metrics": {
                "vector_only": {
                    "mean_recall@5": avg_v_recall,
                    "mrr": avg_v_mrr
                },
                "hybrid": {
                    "mean_recall@5": avg_h_recall,
                    "mrr": avg_h_mrr
                }
            },
            "queries": detailed_results
        }
        with open(results_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2)
        print(f"Detailed evaluation results written to {results_path}")
    except Exception as e:
        print(f"Error saving results: {e}", file=sys.stderr)

if __name__ == "__main__":
    main()
