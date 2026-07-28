# Parses Markdown files and extracts contents and metadata
import os
import sys
import re
import json
import frontmatter
from dataclasses import dataclass, asdict
from typing import List, Set, Dict, Any, Optional

@dataclass
class Chunk:
    chunk_id: str
    note_title: str
    note_path: str
    heading: Optional[str]
    text: str
    tags: List[str]
    links: List[str]
    frontmatter: Dict[str, Any]

# Regex patterns
WIKILINK_RE = re.compile(r'\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]')
TAG_RE = re.compile(r'(?<![\w/])#([a-zA-Z_0-9/-]*[a-zA-Z_/-][a-zA-Z_0-9/-]*)')

def extract_links(text: str) -> List[str]:
    links = WIKILINK_RE.findall(text)
    return sorted(list(set(link.strip() for link in links if link.strip())))

def extract_tags(text: str) -> List[str]:
    tags = TAG_RE.findall(text)
    return sorted(list(set(tag.strip() for tag in tags if tag.strip())))

def parse_frontmatter_tags(metadata: Dict[str, Any]) -> List[str]:
    frontmatter_tags = []
    raw_tags = metadata.get("tags") or metadata.get("tag")
    if raw_tags:
        if isinstance(raw_tags, str):
            for t in re.split(r'[,\s]+', raw_tags):
                t = t.strip().lstrip('#')
                if t:
                    frontmatter_tags.append(t)
        elif isinstance(raw_tags, list):
            for t in raw_tags:
                if isinstance(t, str):
                    t = t.strip().lstrip('#')
                    if t:
                        frontmatter_tags.append(t)
                elif isinstance(t, (int, float)):
                    frontmatter_tags.append(str(t))
    return sorted(list(set(frontmatter_tags)))

def chunk_note_body(body: str) -> List[tuple[Optional[str], str]]:
    lines = body.splitlines()
    chunks = []
    current_heading = None
    current_lines = []
    inside_code_block = False
    
    for line in lines:
        if line.strip().startswith("```"):
            inside_code_block = not inside_code_block
            current_lines.append(line)
            continue
            
        if not inside_code_block:
            match = re.match(r'^(#{1,6})\s+(.*)$', line)
            if match:
                chunk_text = "\n".join(current_lines)
                if current_heading is not None or chunk_text.strip():
                    chunks.append((current_heading, chunk_text))
                
                current_heading = match.group(2).rstrip("#").strip()
                current_lines = []
                continue
                
        current_lines.append(line)
        
    chunk_text = "\n".join(current_lines)
    if current_heading is not None or chunk_text.strip():
        chunks.append((current_heading, chunk_text))
        
    return chunks

def parse_vault(vault_dir: str) -> List[Chunk]:
    chunks = []
    vault_dir = os.path.abspath(vault_dir)
    
    for root, _, files in os.walk(vault_dir):
        for file in files:
            if file.endswith(".md"):
                filepath = os.path.join(root, file)
                rel_path = os.path.relpath(filepath, vault_dir)
                note_title = os.path.splitext(file)[0]
                
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        post = frontmatter.load(f)
                except Exception as e:
                    print(f"Error reading {filepath}: {e}", file=sys.stderr)
                    continue
                
                metadata = post.metadata
                body = post.content
                
                fm_tags = parse_frontmatter_tags(metadata)
                note_chunks = chunk_note_body(body)
                
                for idx, (heading, text) in enumerate(note_chunks):
                    chunk_id = f"{note_title}#chunk-{idx}"
                    inline_tags = extract_tags(text)
                    inline_links = extract_links(text)
                    
                    merged_tags = sorted(list(set(fm_tags) | set(inline_tags)))
                    
                    chunk = Chunk(
                        chunk_id=chunk_id,
                        note_title=note_title,
                        note_path=rel_path,
                        heading=heading,
                        text=text,
                        tags=merged_tags,
                        links=inline_links,
                        frontmatter=metadata
                    )
                    chunks.append(chunk)
                    
    return chunks

def build_link_graph(chunks: List[Chunk]) -> Dict[str, Set[str]]:
    graph = {}
    for chunk in chunks:
        if chunk.note_title not in graph:
            graph[chunk.note_title] = set()
    for chunk in chunks:
        for link in chunk.links:
            graph[chunk.note_title].add(link)
    return graph

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python parser.py <vault_path>", file=sys.stderr)
        sys.exit(1)
        
    vault_path = sys.argv[1]
    chunks = parse_vault(vault_path)
    
    print(f"Parsed {len(chunks)} chunks from {vault_path}")
    
    output_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "chunks.json"))
    
    # Save as list of dicts
    chunks_dict = [asdict(c) for c in chunks]
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(chunks_dict, f, indent=2, default=str)
        print(f"Saved chunks to {output_path}")
    except Exception as e:
        print(f"Error writing to {output_path}: {e}", file=sys.stderr)
        sys.exit(1)
