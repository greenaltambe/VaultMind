# VaultMind: Obsidian RAG Chatbot

VaultMind is a privacy-conscious, local-first Retrieval-Augmented Generation (RAG) system for Obsidian vaults. It leverages a **hybrid (vector + graph) retrieval** approach to answer questions about your personal notes. While standard vector search excels at retrieving semantically similar note fragments, personal wikis are heavily associative; a single key concept might link to several details without repeating the key terms. By building and expanding upon Obsidian's native `[[wikilink]]` graph, VaultMind hops from initially retrieved vector results to adjacent connected notes, capturing context that pure semantic search misses, and providing highly relevant, citeable answers from across your knowledge base.

---

## 1. System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                            OBSIDIAN RUNTIME                             │
│                                                                         │
│   ┌────────────────────────┐              ┌─────────────────────────┐   │
│   │        ChatView        │              │       SettingsTab       │   │
│   │  (Message list + Input)│              │(LLM configs & API keys) │   │
│   └───────────┬────────────┘              └────────────┬────────────┘   │
│               │                                        │                │
│               └───────────────────┬────────────────────┘                │
│                                   │                                     │
│                     [HTTPS / JSON via requestUrl]                       │
│                                   ▼                                     │
└───────────────────────────────────┼─────────────────────────────────────┘
                                    │
┌───────────────────────────────────┼─────────────────────────────────────┐
│                           FASTAPI BACKEND                               │
│                                   │                                     │
│                     ┌─────────────▼─────────────┐                       │
│                     │       API (Server)        │                       │
│                     │    /health, /ingest,      │                       │
│                     │         /query            │                       │
│                     └─────────────┬─────────────┘                       │
│                                   │                                     │
│          ┌────────────────────────┼────────────────────────┐            │
│          ▼                        ▼                        ▼            │
│   ┌─────────────┐          ┌─────────────┐          ┌─────────────┐     │
│   │ Ingestion   │          │ Retrieval   │          │ Generation  │     │
│   │ (Parser +   │          │ (Vector +   │          │ (Claude, GPT│     │
│   │ Link Graph) │          │ Graph Hop)  │          │ Gemini,Grok)│     │
│   └──────┬──────┘          └──────┬──────┘          └──────┬──────┘     │
│          │                        │                        │            │
│          ▼                        ▼                        ▼            │
│   ┌─────────────┐          ┌─────────────┐          ┌─────────────┐     │
│   │    Local    │          │   Qdrant    │          │  External   │     │
│   │ File Cache  │          │ Vector DB   │          │   LLM API   │     │
│   └─────────────┘          └─────────────┘          └─────────────┘     │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Setup Instructions

### Backend Setup

Start Qdrant in Docker and run the FastAPI backend directly on your host:
```bash
./run.sh
```
This requires Docker (for Qdrant) and [uv](https://docs.astral.sh/uv/) (for the backend). The backend listens at `http://localhost:8001`; set Obsidian's **Backend URL** to that value. Because the backend runs on the host, it can access the absolute vault path sent by Obsidian.

### Plugin Setup

1. **Install Node Dependencies & Build**:
   ```bash
   cd plugin
   npm install
   npm run build
   ```

2. **Load into Obsidian**:
   - Copy the files `plugin/manifest.json`, `plugin/main.js`, and `plugin/styles.css` into your target vault's plugin directory:
     `<vault-path>/.obsidian/plugins/valut-mind/`
   - Open Obsidian, navigate to **Settings** -> **Community Plugins**, toggle on community plugins, and enable **VaultMind**.

---

## 3. Usage

- **Re-index Vault**:
  Trigger the `Re-index vault` command in Obsidian (via the Command Palette `Ctrl+P`). This sends your vault's absolute folder path to the backend, walks all `.md` files, embeds them, upserts them into Qdrant, and updates the link graph. On success, a notice shows the total chunk count.
- **Ask a Question**:
  Click the ribbon icon (dice icon) or invoke `Open Vault Chat` via the Command Palette to open the chat panel in the right sidebar. Select your preferred LLM provider and enter your question.
- **Click a Source**:
  Citations appear as clickable wikilinks (e.g. `[[Note Title]]`) under assistant responses. Click them to open the referenced note in your main workspace pane.

---

## 4. Evaluation Results

We evaluated RAG retrieval strategies using a golden dataset of 20 QA pairs derived from realistic personal vault content:

| Metric | Vector-Only | Hybrid (Vector + Graph) |
| :--- | :--- | :--- |
| **Recall@5** | 0.8500 | 0.8500 |
| **MRR** | 0.7583 | 0.7583 |

**Interpretation**: Both strategies achieve high recall and reciprocal ranks, showing that the embedded semantic chunks are highly effective; the hybrid retriever successfully appends 1-hop connected notes to the tail of the results, preserving primary rankings while providing contextual background references.

---

## 5. Design Decisions

- **Heading-Based Chunking**: Personal notes are naturally structured around markdown headings (`#` through `######`). Chunking at heading boundaries preserves contextual units (e.g., code snippets, task lists) rather than splitting sentences across fixed token lengths.
- **Plain Dictionary Graph**: We represent the note link graph as a Python `dict[str, set[str]]` cached in memory. This is highly performant and eliminates the complex overhead of hosting and maintaining an external graph database like Neo4j for single-user vaults.
- **LangGraph State Management**: We use LangGraph to orchestrate our retrieval pipeline. This provides clean state transitions between the `"retrieve"` and `"generate"` nodes, allowing us to easily introduce conditional routing, loops, or human-in-the-loop checks in the future.
- **Local Embeddings + API Generation**: Embeddings are computed locally using a fast `sentence-transformers` model (`BAAI/bge-small-en-v1.5`), preserving privacy and reducing costs. Chat generation is delegated to premium LLM APIs (Anthropic, OpenAI, Gemini, Grok) to leverage state-of-the-art synthesis.
- **Ignoring Bundle Output (`plugin/main.js`)**: We selected Option B (ignoring the compiled `main.js` build artifact) to maintain a clean git history and prevent diff noise. Developers can easily build the plugin locally using `npm run build` after dependency installation.

---

## 6. Limitations & Future Work

- **BM25 Search Integration**: Currently, retrieval relies entirely on dense vector representations. Integrating keyword-based BM25 sparse retrieval will improve search accuracy for exact acronyms, names, and terms.
- **Reranking Step**: Introducing a cross-encoder reranker (e.g., `cohere` or local `bge-reranker`) on the combined vector + graph results will help prioritize the most contextually relevant chunks.
- **Dynamic Retrieval Depth**: Implementing an agentic decision node to dynamically determine graph expansion depth (0-hop, 1-hop, or multi-hop) based on query ambiguity and initial retrieval scores.
