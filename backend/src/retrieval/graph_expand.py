# Expands search query and results utilizing the document knowledge graph
from collections import defaultdict
from typing import List, Dict, Set

def expand_via_links(seed_note_titles: List[str], link_graph: Dict[str, Set[str]], hops: int = 1) -> Set[str]:
    """
    Returns seed_note_titles plus all note titles reachable within `hops` hops
    in the undirected link graph built from `link_graph`.
    """
    # Build undirected adjacency list
    adj = defaultdict(set)
    for u, neighbors in link_graph.items():
        for v in neighbors:
            adj[u].add(v)
            adj[v].add(u)
            
    # Perform BFS up to hops depth
    visited = set(seed_note_titles)
    current_level = set(seed_note_titles)
    
    for _ in range(hops):
        next_level = set()
        for node in current_level:
            for neighbor in adj[node]:
                if neighbor not in visited:
                    visited.add(neighbor)
                    next_level.add(neighbor)
        current_level = next_level
        if not current_level:
            break
            
    return visited
