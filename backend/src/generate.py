"""
Generation node: builds the citation-enforcing prompt and calls whichever
LLM provider the user selected in the plugin, using their own API key.
"""

import re
import os
import sys

# Ensure import works when run or imported from different directories
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from llm_providers import get_provider

SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions using ONLY the "
    "user's own Obsidian notes provided below as context. "
    "If the context does not contain enough information to answer, say "
    "\"I don't have enough information in your notes to answer that.\" "
    "Do not use outside knowledge. "
    "End your answer with a final line starting exactly with 'Sources:' "
    "followed by a comma-separated list of the source note titles you actually "
    "used. Use the note title, never a section heading. If you used none, write "
    "'Sources: none'."
)

SOURCES_RE = re.compile(r"^Sources:\s*(.*)$", re.IGNORECASE | re.MULTILINE)


def _build_context(chunks: list[dict]) -> str:
    parts = []
    for c in chunks:
        heading = f" - {c['heading']}" if c.get("heading") else ""
        parts.append(f"[Note: {c['note_title']}{heading}]\n{c['text']}")
    return "\n\n---\n\n".join(parts)


def _normalise_source_name(source: str) -> str:
    """Normalise an LLM-produced source label for metadata lookup."""
    source = source.strip().strip("`")
    if source.startswith("[[") and source.endswith("]]" ):
        source = source[2:-2]
    source = source.split("|")[0].split("#")[0].strip()
    return source.casefold()


def _build_source_citations(source_names: list[str], chunks: list[dict]) -> list[dict]:
    """Resolve model source labels to real vault notes from retrieved chunks.

    The model can occasionally emit a chunk heading in its ``Sources:`` line.
    This resolver maps that heading back to its chunk's note metadata instead of
    returning the heading as an Obsidian link target.
    """
    by_name: dict[str, list[dict]] = {}
    for chunk in chunks:
        note_title = chunk.get("note_title")
        note_path = chunk.get("note_path")
        if not note_title or not note_path:
            continue

        citation = {
            "note_title": note_title,
            "note_path": note_path,
            "heading": chunk.get("chunk_heading", chunk.get("heading")),
        }
        names = [note_title, note_path]
        if note_path.lower().endswith(".md"):
            names.append(note_path[:-3])
        if citation["heading"]:
            names.append(citation["heading"])

        for name in names:
            by_name.setdefault(_normalise_source_name(name), []).append(citation)

    citations: list[dict] = []
    seen_paths: set[str] = set()
    for source_name in source_names:
        for citation in by_name.get(_normalise_source_name(source_name), []):
            if citation["note_path"] not in seen_paths:
                seen_paths.add(citation["note_path"])
                citations.append(citation)
    return citations


def generate_answer(
    query: str,
    chunks: list[dict],
    provider: str,
    api_key: str | None,
    model: str | None = None,
    base_url: str | None = None,
    max_output_tokens: int | None = None,
) -> dict:
    """
    provider: "claude" | "openai" | "gpt" | "grok" | "gemini" | "local"
    api_key: supplied by the user via the plugin's settings, per request.
             Never logged, never persisted server-side.
    """
    llm = get_provider(provider, api_key, model, base_url, max_output_tokens)

    context = _build_context(chunks)
    user_prompt = f"Notes:\n\n{context}\n\nQuestion: {query}"

    raw_answer = llm.generate(SYSTEM_PROMPT, user_prompt)

    match = SOURCES_RE.search(raw_answer)
    if match:
        sources_line = match.group(1).strip()
        source_names = (
            []
            if sources_line.lower() == "none"
            else [s.strip() for s in sources_line.split(",") if s.strip()]
        )
        sources = _build_source_citations(source_names, chunks)
        answer_text = raw_answer[: match.start()].strip()
    else:
        sources = []
        answer_text = raw_answer.strip()

    return {"answer": answer_text, "sources": sources}
