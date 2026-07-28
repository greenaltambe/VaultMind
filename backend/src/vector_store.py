# Interfaces with the vector database for storing and searching embeddings
import os
import sys
import json
import uuid
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from config import QDRANT_URL

def get_uuid_from_string(s: str) -> str:
    """Generates a deterministic UUID based on a string input."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, s))

class VectorStore:
    def __init__(self, url: str = QDRANT_URL, path: Optional[str] = None):
        """
        Connects to Qdrant instance.
        If path is provided, connects in local mode.
        If connection to url fails, falls back to local storage at 'qdrant_storage'.
        """
        if path:
            print(f"Connecting to Qdrant client in local mode at path: {path}")
            self.client = QdrantClient(path=path)
        else:
            try:
                # Attempt connection to url
                self.client = QdrantClient(url=url)
                # Test connection (will raise exception if server is not reachable)
                self.client.get_collections()
                print(f"Connected to Qdrant server at {url}")
            except Exception as e:
                project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
                fallback_path = os.path.join(project_root, "backend", "qdrant_storage")
                print(f"Could not connect to Qdrant at {url}: {e}")
                print(f"Falling back to local storage at '{fallback_path}'")
                self.client = QdrantClient(path=fallback_path)

    def create_collection(self, name: str, vector_size: int):
        """Creates the collection if it does not exist using Cosine distance."""
        try:
            collections = self.client.get_collections().collections
            exists = any(c.name == name for c in collections)
        except Exception:
            exists = False

        if not exists:
            self.client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE)
            )
            print(f"Collection '{name}' created.")
        else:
            print(f"Collection '{name}' already exists.")

    def upsert_chunks(self, collection_name: str, embedded_chunks: List[Dict[str, Any]]):
        """Upserts each chunk's embedding as a point, with metadata stored as payload."""
        points = []
        for chunk in embedded_chunks:
            chunk_id = chunk.get("chunk_id")
            embedding = chunk.get("embedding")
            if not chunk_id or not embedding:
                continue

            payload = {
                "note_title": chunk.get("note_title"),
                "note_path": chunk.get("note_path"),
                "heading": chunk.get("heading"),
                "chunk_heading": chunk.get("chunk_heading", chunk.get("heading")),
                "text": chunk.get("text"),
                "tags": chunk.get("tags", []),
                "links": chunk.get("links", [])
            }

            point_id = get_uuid_from_string(chunk_id)
            points.append(PointStruct(
                id=point_id,
                vector=embedding,
                payload=payload
            ))

        self.client.upsert(
            collection_name=collection_name,
            points=points
        )

    def search(self, collection_name: str, query_vector: List[float], top_k: int = 5, tag_filter: Optional[str] = None) -> List[Dict[str, Any]]:
        """Returns top_k matches with their payload, optionally filtered by tag."""
        query_filter = None
        if tag_filter:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="tags",
                        match=MatchValue(value=tag_filter)
                    )
                ]
            )

        results = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
            query_filter=query_filter
        ).points

        return [
            {
                "id": hit.id,
                "score": hit.score,
                "payload": hit.payload
            }
            for hit in results
        ]

if __name__ == "__main__":
    src_dir = os.path.dirname(os.path.abspath(__file__))
    embedded_path = os.path.join(src_dir, "embedded_chunks.json")

    if not os.path.exists(embedded_path):
        print(f"Error: {embedded_path} not found. Please run embedding.py first.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading embedded chunks from {embedded_path}...")
    with open(embedded_path, "r", encoding="utf-8") as f:
        embedded_chunks = json.load(f)

    if not embedded_chunks:
        print("No embedded chunks found to upsert.", file=sys.stderr)
        sys.exit(0)

    # Initialize store (falls back to local qdrant_storage directory automatically)
    store = VectorStore()

    collection_name = "obsidian_vault"
    vector_size = len(embedded_chunks[0]["embedding"])

    store.create_collection(collection_name, vector_size)

    print(f"Upserting {len(embedded_chunks)} chunks to collection '{collection_name}'...")
    store.upsert_chunks(collection_name, embedded_chunks)

    print("Upsert complete!")
