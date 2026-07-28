# Generates vector embeddings for text chunks
import os
import sys
import json
from typing import List, Dict, Any

# Ensure parent directory is in sys.path to import ingestion.parser
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from ingestion.parser import Chunk

class Embedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        """Loads the sentence-transformers model once on initialization."""
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Generates embeddings for a list of texts using batched encode with normalization."""
        if not texts:
            return []
        embeddings = self.model.encode(texts, normalize_embeddings=True)
        return embeddings.tolist()

    def embed_chunks(self, chunks: List[Any]) -> List[Dict[str, Any]]:
        """Returns each chunk's original metadata/dict representation with an added 'embedding' key."""
        if not chunks:
            return []

        texts = []
        for chunk in chunks:
            if isinstance(chunk, dict):
                texts.append(chunk.get("text", ""))
            elif hasattr(chunk, "text"):
                texts.append(chunk.text)
            else:
                raise ValueError("Chunks must be dictionaries or Chunk instances with a 'text' attribute.")

        embeddings = self.embed_texts(texts)

        embedded_chunks = []
        for chunk, embedding in zip(chunks, embeddings):
            if isinstance(chunk, dict):
                # Copy dictionary to avoid mutating input in-place
                chunk_dict = dict(chunk)
            elif hasattr(chunk, "__dataclass_fields__"):
                from dataclasses import asdict
                chunk_dict = asdict(chunk)
            else:
                # Fallback mapping
                chunk_dict = {
                    "chunk_id": getattr(chunk, "chunk_id", ""),
                    "note_title": getattr(chunk, "note_title", ""),
                    "note_path": getattr(chunk, "note_path", ""),
                    "heading": getattr(chunk, "heading", ""),
                    "chunk_heading": getattr(chunk, "heading", ""),
                    "text": getattr(chunk, "text", ""),
                    "tags": getattr(chunk, "tags", []),
                    "links": getattr(chunk, "links", []),
                    "frontmatter": getattr(chunk, "frontmatter", {})
                }
            chunk_dict["embedding"] = embedding
            # Keep an explicit name alongside the legacy ``heading`` field.
            # This makes it clear that the heading is chunk metadata, never
            # the target used to open an Obsidian note.
            chunk_dict.setdefault("chunk_heading", chunk_dict.get("heading"))
            embedded_chunks.append(chunk_dict)

        return embedded_chunks

if __name__ == "__main__":
    src_dir = os.path.dirname(os.path.abspath(__file__))
    chunks_path = os.path.join(src_dir, "chunks.json")
    output_path = os.path.join(src_dir, "embedded_chunks.json")

    if not os.path.exists(chunks_path):
        print(f"Error: {chunks_path} not found. Please run the parser first to generate it.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading chunks from {chunks_path}...")
    with open(chunks_path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Generating embeddings for {len(chunks)} chunks using BAAI/bge-small-en-v1.5...")
    embedder = Embedder()
    embedded_chunks = embedder.embed_chunks(chunks)

    print(f"Saving embedded chunks to {output_path}...")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(embedded_chunks, f, indent=2, default=str)

    print("Embedding generation complete!")
