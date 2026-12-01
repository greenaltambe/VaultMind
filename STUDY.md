# VaultMind — Complete Interview Study Guide

> **What this is**: A defensive, first-principles study document for VaultMind, an Obsidian RAG (Retrieval-Augmented Generation) chatbot that uses hybrid vector + graph retrieval. Every section below assumes the interviewer has read the source and will ask **"Why?"** after every answer.
>
> **How to use this**: Skim Section 22 (Rapid Revision) daily. Read Sections 1–4 carefully. Skim 5–20. Use 21–26 to drill yourself. Whenever an assumption is made (not directly provable from code), it is labeled **[ASSUMPTION]**.

---

# SECTION 1 — Project Elevator Pitch

## 1.1 The 30-Second Explanation

VaultMind is an Obsidian plugin plus a local FastAPI backend that lets you chat with your personal notes. When you ask a question, it converts your question into a vector (an embedding), searches a local vector database (Qdrant) for the most semantically similar note fragments, then **expands that result set by hopping across the `[[wikilink]]` graph** to pull in connected notes that pure semantic search would miss. Those chunks are fed to an LLM (Claude, GPT, Grok, Gemini, or a local model) as context, and the model answers strictly from your notes with clickable citations. Everything except the LLM call runs locally, so your notes never leave your machine.

## 1.2 The 2-Minute Explanation

**Problem.** Standard RAG does vector search: embed the question, embed your documents, return the nearest chunks. This works for documents that repeat keywords. But personal Obsidian vaults are *associative*: a note titled "QIN" links to "Glossary", "Minister Lu", "Ying Zheng" via `[[wikilinks]]` without repeating those names in prose. A question like "Who was the true power holder in QIN?" gets better answers if the retriever also walks the link graph.

**Solution.** A two-stage hybrid retriever:
1. **Vector stage**: embed the query (`BAAI/bge-small-en-v1.5`, 384-dim) → top-5 chunks from Qdrant via cosine similarity.
2. **Graph stage**: take the note titles from those hits, run 1-hop BFS over the in-memory link graph (built from `[[wikilinks]]` during ingestion), then fetch one representative chunk per newly discovered note by filtering Qdrant on `note_title`.

**Generation.** The merged context is formatted into a prompt that instructs the model to answer *only* from context and to end its reply with a `Sources:` line listing the note titles used. The backend parses that line, resolves the titles back to real notes, and returns clickable citations.

**Who uses it.** A single Obsidian user, locally. It's privacy-first, personal-knowledge Q&A. The plugin lives in Obsidian (chat sidebar + re-index command); the backend is a local FastAPI service; Qdrant runs in Docker.

## 1.3 The 5-Minute Deep Dive

**The full pipeline, end to end:**

```
[Obsidian Plugin]                      [FastAPI Backend]                     [External]
┌──────────────────┐   HTTPS/JSON    ┌─────────────────────┐               ┌──────────┐
│ ChatView (UI)    │ ───────────────►│ /query              │               │          │
│ SettingsTab      │                 │   │ retrieval_graph │               │ Claude   │
│ apiClient        │                 │   ▼                 │               │ OpenAI   │
│ SourceLink       │◄────────────────│ generate            │──────────────►│ Gemini   │
└──────────────────┘                 │  │                  │   HTTPS       │ Grok     │
                                     └───┬──────────┬──────┘               │ Local    │
                                         │          │                      └──────────┘
                                         ▼          ▼
                                   Qdrant (vector)  embedded_chunks.json
                                   ──────────────   (link graph source)
```

**Ingestion flow (triggered by "Re-index vault" command):**
1. Plugin reads the vault absolute path from `app.vault.adapter.basePath`.
2. `POST /ingest` → `parse_vault()` walks all `.md` files with `os.walk`.
3. Each note is split by `python-frontmatter` (YAML frontmatter + body).
4. `chunk_note_body()` splits the body into chunks **at heading boundaries** (`#`–`######`), being careful to ignore headings inside fenced code blocks. Text before the first heading becomes its own chunk.
5. Per chunk: extract `[[wikilinks]]` (via regex, stripping `#section` and `|alias`), extract inline `#tags`, merge with frontmatter tags.
6. `Embedder.embed_chunks()` batch-encodes all chunk texts into 384-dim normalized vectors.
7. `VectorStore.upsert_chunks()` writes points to Qdrant. Point ID = `uuid5(NAMESPACE_DNS, chunk_id)` — **deterministic**, so re-indexing overwrites rather than duplicates.
8. The full `embedded_chunks.json` is written to `src/` and the in-memory singleton `retrieval_graph._link_graph` is rebuilt.

**Query flow (triggered by clicking Send in the chat view):**
1. `POST /query` with `{question, provider, api_key, model, base_url?, max_output_tokens?}`.
2. `run_pipeline()` — a **LangGraph** `StateGraph` with two nodes: `retrieve` → `generate`.
3. `retrieve_node` lazily loads (once, cached) the Embedder, VectorStore, and link graph, then calls `hybrid_retrieve`.
4. `hybrid_retrieve`: embed query → `vector_store.search(top_k=5)` → collect distinct `note_title`s → `expand_via_links(seeds, graph, hops=1)` (BFS on an undirected adjacency built on the fly) → for each *newly added* title, fetch 1 chunk via a Qdrant payload filter → merge vector hits first, graph chunks second, dedupe by `chunk_id`, tag each with `retrieval_source`.
5. `generate_node` picks the provider adapter from `get_provider()` (raises `ValueError` for unknown provider or missing key), builds the citation-enforcing prompt, calls the LLM.
6. `generate_answer()` regex-parses the trailing `Sources:` line, normalizes each name (strips backticks, `[[ ]]`, aliases, `#anchors`, casefolds), resolves them to real notes, dedupes by `note_path`, and strips the `Sources:` line out of the visible answer.
7. Backend returns `{answer, sources:[{note_title, note_path, heading}]}`; the plugin renders markdown and clickable source chips that open the note.

**The key engineering idea (the "hook"):** pure vector search misses associative facts in personal wikis; appending 1-hop graph neighbors recovers them. The eval shows the graph chunks *preserve* primary rankings (identical Recall@5 / MRR) while adding contextual background — the benefit shows up in generation quality, not in top-5 retrieval metrics.

---

# SECTION 2 — Complete Architecture

## 2.1 High-Level Component Diagram

```
┌─────────────────────────── OBSIDIAN (desktop) ───────────────────────────┐
│                                                                          │
│  main.ts  — plugin lifecycle, commands, ribbon icon, settings           │
│     │ registerView("vault-chat-view")  │ addSettingTab                 │
│     ▼                                 ▼                                 │
│  src/ChatView.ts                 src/SettingsTab.ts                     │
│  (message list + input +        (provider dropdown, API key,            │
│   markdown render + sources)      model override, tokens)               │
│     │                                                                │
│     └──────────────► main.handleQuery/handleReindex                    │
│                         │                                               │
│                         ▼                                               │
│                   src/apiClient.ts (requestUrl → JSON)                  │
└───────────────────────────┬─────────────────────────────────────────────┘
                            │ HTTP (localhost:8001, or app:// CORS origin)
┌───────────────────────────▼─────────────────────────────────────────────┐
│                        FASTAPI BACKEND                                  │
│  api/server.py  — /health, /ingest, /query; CORS; Pydantic models       │
│       │                                                              │
│       │  /ingest                                    /query              │
│       ▼                                            ▼                    │
│  ingestion/parser.py                       retrieval_graph.py (LangGraph)│
│   (frontmatter, heading chunking,          retrieve ──► generate         │
│    wikilinks, tags)                        │                 │          │
│       │                                    │                 ▼          │
│       ▼                                    ▼             generate.py     │
│  embedding.py (bge-small-en-v1.5)     retrieval/      (prompt build,     │
│       │                                hybrid_search    Sources parsing) │
│       │                                    │                 │          │
│       ▼                                    ▼                 ▼          │
│  vector_store.py (Qdrant client)    retrieval/        llm_providers.py  │
│       │                             graph_expand.py    (adapter factory) │
│       └────────────┬───────────────────┤                 │               │
│                    ▼                   ▼                 ▼               │
│               Qdrant DB          in-memory          Claude / OpenAI /    │
│               (docker)           link graph         Gemini / Grok / Local│
│                                   (dict[title,set])                      │
└──────────────────────────────────────────────────────────────────────────┘
```

## 2.2 Component-by-Component Breakdown

### Backend components

| File | Purpose | Dependencies | Why it exists | What happens if removed |
|---|---|---|---|---|
| `api/server.py` | HTTP entrypoint. Defines `app`, CORS, 3 routes, Pydantic request/response models. | fastapi, pydantic, cors middleware; lazy-imports the rest | Thin orchestration layer that keeps concerns separated | No API at all; plugin has nothing to call |
| `config.py` | Reads env vars (`QDRANT_URL`, `VAULT_PATH`, `MAX_OUTPUT_TOKENS`) with a safe positive-int parser | `os` | Centralizes config, gives defaults for local dev | Hardcoded values everywhere; `_positive_int_from_env` guard against `MAX_OUTPUT_TOKENS=0`/garbage |
| `ingestion/parser.py` | Markdown → `Chunk` dataclasses. Frontmatter parse, heading-based chunking, wikilink/tag extraction, `build_link_graph`. Also a `__main__` CLI that dumps `chunks.json` | `frontmatter`, `re`, `dataclasses` | The whole knowledge source. Nothing else knows how to read notes | The system cannot ingest; nothing gets indexed |
| `ingestion/graph.py` | `from .parser import build_link_graph` — a thin re-export | `.parser` | Was the planned home of a dedicated graph builder; currently just exposes the function | Nothing (dead-ish wrapper). Removed cleanly |
| `embedding.py` | `Embedder` class wrapping sentence-transformers; `embed_texts` (batch, normalized), `embed_chunks` (adds `embedding` key to chunk dicts), CLI | sentence-transformers | Local, private, low-cost embeddings. Normalized vectors align with Qdrant cosine | No vector representation; retrieval impossible |
| `vector_store.py` | Qdrant client wrapper: deterministic UUID, collection create (cosine), upsert, `search` with optional tag filter, automatic **local-mode fallback** if the server is unreachable. CLI | qdrant-client, config | Isolates vector-DB specifics; resilience via fallback | Backend breaks without a running Qdrant server |
| `retrieval_graph.py` | LangGraph `StateGraph` (retrieve → generate), `GraphState` TypedDict, lazy singleton resources (`_embedder`, `_vector_store`, `_link_graph`), `run_pipeline()` | langgraph, retrieval.hybrid_search, generate | Declarative pipeline orchestration; easy to add routing/loops/HITL later | No orchestration; server would call functions directly |
| `retrieval/hybrid_search.py` | `hybrid_retrieve()` — the core algorithm: embed → top-k vector → seed titles → 1-hop expansion → fetch graph chunks → merge/dedupe. `hit_to_chunk_dict` flattens Qdrant hits | qdrant models, graph_expand | The innovation of the project (vector + graph) | Only vector search remains; loses associative recall |
| `retrieval/graph_expand.py` | `expand_via_links()` — builds undirected adjacency from the directed link dict, BFS to `hops` depth, returns all reachable titles | collections | Graph walk primitive. Undirected treatment means A→B also lets B hop to A | Hybrid retrieval degrades to pure vector search |
| `retrieval/reranker.py` | **Empty stub** (one comment). Planned cross-encoder reranker | none | Reserved for future work documented in README | Nothing today |
| `generate.py` | Builds the citation-enforcing prompt, calls the provider, parses `Sources:` line, resolves citations to note metadata, strips the line from the answer | re, llm_providers | Guarantees the LLM cites actual vault notes; turns free text into structured citations | Answers with no citations; sources empty |
| `llm_providers.py` | Provider-agnostic LLM layer: `LLMProvider` Protocol, 5 adapter classes (Claude/OpenAI/Grok/Gemini/Local), registry + factory `get_provider()`, redacted diagnostic logging | anthropic, openai, google-genai, config | Decouples generation from any vendor; user picks provider in settings; keys passed per-request, never stored | Only one hardcoded provider; no BYO-key flexibility |

### Frontend (plugin) components

| File | Purpose | Dependencies | Why it exists | What happens if removed |
|---|---|---|---|---|
| `main.ts` | Plugin entry: settings interface + defaults, `onload` (register view, settings tab, ribbon icon, 2 commands), `activateView`, `handleQuery`, `handleReindex` | obsidian API | Glues Obsidian lifecycle to features | Plugin does nothing |
| `src/ChatView.ts` | `ItemView` subclass: renders header, message list, input + send button; `handleSend` adds user msg, "Thinking..." loading state, calls callback, renders markdown answer + sources; Enter-to-send | obsidian, SourceLink | The chat UI | No way to chat |
| `src/SettingsTab.ts` | Settings UI: backend URL, provider dropdown (claude/openai/grok/gemini/local), conditional API-key field (masked, with security warning), local URL field, model override, max output tokens | obsidian | User config of backend + LLM | No provider/key config; app unusable |
| `src/apiClient.ts` | `queryBackend` / `ingestVault` wrappers around Obsidian's `requestUrl`; JSON body construction (adds `base_url` only for `local`); error extraction from `detail` | obsidian | Single place for HTTP concerns; uses `throw:false` to control error handling | Duplicated fetch code in views |
| `src/SourceLink.ts` | `renderSourceLink()` — clickable `[[Note]]` chips; opens by `note_path` (path is unique) with `openLinkText` fallback by title | obsidian | Citations become navigation; path-based resolution is robust to duplicate titles | Sources are plain text |

### Infrastructure

| File | Purpose | Notes |
|---|---|---|
| `docker-compose.yml` | Qdrant service on 6333/6334 with named volume `qdrant_storage` | `restart: unless-stopped` |
| `run.sh` | Starts/reuses the Qdrant container, exports `QDRANT_URL` + `PYTHONPATH`, `uv run uvicorn ... --port 8001` | `set -euo pipefail` |
| `backend/Dockerfile` | Container image for the backend: python:3.12-slim + uv, frozen deps, **pre-downloads the embedding model**, `PYTHONPATH=/app/src`, runs uvicorn on 8000 | ⚠️ `pyproject` requires Python **>=3.14** but base image is **3.12** (see §15/§18) |
| `backend/eval/` | `run_eval.py` + `golden_set.json` (20 QA pairs) + `results.json` | Offline retrieval-quality harness (see §16) |

## 2.3 Request Lifecycle (query) — step by step

```
User presses Enter in ChatView
   │
   ▼
handleSend() — trims input, clears field
   ├─ addMessage("user", text)
   └─ addMessage("assistant", "Thinking...")  → loadingEl
        │
        ▼
main.handleQuery(message) → queryBackend(baseUrl, message, provider, apiKey, model, localUrl, maxTokens)
        │  builds POST body {question, provider, api_key, model, max_output_tokens[, base_url if local]}
        ▼
requestUrl({url, method:"POST", headers, body, throw:false})
        │
        ▼  HTTP
FastAPI /query — Pydantic validates body (max_output_tokens: ge=1, le=32768)
        │
        ▼
run_pipeline(query, provider, api_key, model, base_url, max_output_tokens)
        │  app.invoke(initial_state)
        ▼
retrieve_node ──► get_resources() [lazy: Embedder, VectorStore, link graph]
        │
        ▼
hybrid_retrieve(query, store, embedder, graph, top_k=5)
   ├─ embed query (384-d normalized)
   ├─ store.search(top_k=5)                  → vector hits (score = cosine)
   ├─ seed_titles = distinct note_title of hits
   ├─ expand_via_links(seeds, hops=1)        → BFS neighbors
   ├─ newly_added = expanded − seeds
   │    for each title: query_points(note_title==title, limit=1) → graph chunks
   └─ merge [vector..., graph...], dedupe by chunk_id, tag retrieval_source
        │
        ▼
generate_node — provider fallback to env keys if api_key empty
        │
        ▼
generate_answer(query, chunks, provider, api_key, model, base_url, max_output_tokens)
   ├─ get_provider() factory (ValueError if unknown provider / missing key)
   ├─ _build_context(chunks)  → "[Note: title - heading]\ntext ..." joined by "---"
   ├─ user_prompt = "Notes:\n\n{context}\n\nQuestion: {query}"
   ├─ llm.generate(SYSTEM_PROMPT, user_prompt)
   ├─ SOURCES_RE.search → source names or "none"
   ├─ _build_source_citations(names, chunks)  → resolve to real note metadata, dedupe by path
   └─ answer_text = raw[:match.start()]
        │
        ▼
run_pipeline returns {answer, sources}  → FastAPI serializes via QueryResponse
        │
        ▼
apiClient: status==200 ? return json : throw new Error(detail)
        │
        ▼
ChatView: loadingEl.remove(); addMessage("assistant", answer, sources)
        │
        ▼
MarkdownRenderer.renderMarkdown(answer)  + renderSourceLink per source
        │
        ▼
User clicks a source chip → app.vault.getAbstractFileByPath(note_path) → openFile()
        fallback → app.workspace.openLinkText(title)
```

## 2.4 Ingestion Lifecycle

```
Obsidian "Re-index vault" command
   │  (app.vault.adapter as any).basePath → absolute vault path
   ▼
POST /ingest {vault_path}
   ├─ os.path.exists(vault_path)?  → if no, try container path translation (§15 bug)
   │    raise 400 if still missing
   ├─ parse_vault(vault_path)
   │    os.walk *.md → frontmatter.load → chunk_note_body → extract tags/links → Chunk[]
   │    if no chunks → return {chunks_indexed: 0}
   ├─ Embedder().embed_chunks(chunks)
   ├─ VectorStore().create_collection("obsidian_vault", 384)  (idempotent)
   ├─ VectorStore().upsert_chunks(...)   (deterministic uuid5 ids → idempotent overwrite)
   ├─ dump embedded_chunks.json to src/
   └─ rebuild retrieval_graph._link_graph global
   ▼
return {chunks_indexed: N}
```

## 2.5 Startup Lifecycle

**Backend:**
1. `run.sh`: ensure `qdrant-server` container exists/running (docker).
2. `uv run uvicorn api.server:app --port 8001`.
3. FastAPI imports: CORS middleware registered; Pydantic models defined. `retrieval_graph` is **not** imported at startup — it's imported inside the route handlers. So the LangGraph `StateGraph` compiles lazily on the first request.
4. **Deliberate lazy loading**: the 384-dim embedding model (~130MB) and the VectorStore connection load on first query, not at boot. This keeps startup fast and makes `/health` instant. **[ASSUMPTION: intentional from code comments]**.
5. On first query, `get_resources()` loads the model, connects Qdrant (falling back to local `qdrant_storage` if unreachable), and reads `embedded_chunks.json` (if present) to build `_link_graph`.

**Plugin:**
1. Obsidian loads `main.js` (esbuild bundle, `obsidian` marked external).
2. `onload()`: `loadSettings()` → merge stored `data.json` into `DEFAULT_SETTINGS`; register view; register settings tab; add dice ribbon icon; add 2 commands.

## 2.6 Shutdown Lifecycle

- **Plugin**: `onunload()` just logs. No cleanup, no event removal (Obsidian handles plugin teardown of registered views/commands). **[ASSUMPTION: safe because Obsidian auto-cleans registered items]**.
- **Backend**: uvicorn handles SIGINT/SIGTERM; graceful worker shutdown. No explicit flush because Qdrant persists synchronously on upsert and `embedded_chunks.json` is written eagerly.
- **Qdrant**: docker `restart: unless-stopped`; data in named volume `qdrant_storage` survives container restarts.

---

# SECTION 3 — Technology Choices

## 3.1 Backend stack

### Python (>=3.14) + uv
- **Why**: Python has the richest ML ecosystem (sentence-transformers, langgraph). `uv` is a fast, deterministic Python package manager (rust-based) with `uv.lock` for reproducible builds.
- **Alternatives**: Node/Go backend (weaker ML story); poetry/pipenv (slower); plain pip (no lock by default).
- **Pros**: single language for ML + web; typed dataclasses; uv is dramatically faster than pip/poetry.
- **Cons**: GIL (matters only for CPU-bound embedding, which is offloaded to the model's internal threading); Python startup overhead.
- **Trap**: `pyproject.toml` says `requires-python = ">=3.14"` while the `Dockerfile` base is `python:3.12-slim` — a version mismatch (see §18). Also `.python-version` pins 3.14.

### FastAPI
- **Why**: async-ready, Pydantic model validation for free (request/response schemas), auto OpenAPI docs, modern, minimal boilerplate.
- **Alternatives**: Flask (sync, manual validation), Django (heavy, batteries-included), Starlette (raw, no routing helpers), Express (wrong language).
- **Pros**: automatic validation (`max_output_tokens` bounds), self-documenting API, easy testing with `TestClient`.
- **Cons**: async requires care (sync `def` endpoints run in a threadpool — that's what happens here); ecosystem slightly younger than Flask.
- **Interview angle**: "Why FastAPI over Flask?" → Pydantic validation + auto docs + async support + type hints. "Why are routes `def` not `async def`?" → the work inside (embedding, LLM calls) is blocking; `async def` would block the event loop. FastAPI runs sync `def` in a threadpool automatically — correct choice.

### Qdrant (vector DB)
- **Why**: purpose-built vector search with fast ANN (HNSW), payload filtering (we filter on `note_title` and `tags`), cosine distance, first-class Python client, **embedded/local mode** (`QdrantClient(path=...)`) for offline/fallback, trivial Docker deployment.
- **Alternatives**: Chroma (simpler, embedded, but weaker filtering/scale), Weaviate (heavier, needs more setup), Milvus (production-scale, complex), Pinecone (hosted — violates privacy-first), **pgvector** (if already on Postgres), Faiss (library, not a DB — no persistence/filtering).
- **Pros**: Rust performance; clean REST/gRPC; payload filters; deterministic upserts; local mode is a killer feature for resilience.
- **Cons**: one more service to run (mitigated by Docker); less general than a SQL DB; "vector-only" — metadata lives in payload, not a relational model.
- **Interview angle**: "Why not postgres with pgvector?" → pgvector is fine for thousands of rows; Qdrant scales and has native ANN + filtering, plus local mode. "Why not Pinecone?" → privacy: data must stay local.

### sentence-transformers + `BAAI/bge-small-en-v1.5`
- **Why**: local, private, cheap, fast. bge-small-en-v1.5 is ~33M params, **384-dim**, strong English retrieval quality, small enough to run on CPU in seconds per vault.
- **Alternatives**: OpenAI/Cohere embeddings (hosted → privacy + cost), `all-MiniLM-L6-v2` (older, slightly weaker), `bge-base/large` (better quality, slower), multilingual models (unneeded for English notes).
- **Pros**: privacy (notes never leave machine for embedding); no per-call cost; normalized embeddings out of the box (`normalize_embeddings=True`).
- **Cons**: English-focused; not as good as frontier hosted embeddings; model download (~100MB) on first load (mitigated by Docker pre-download step).
- **Interview angle**: "Why not use the same LLM for embeddings?" → different models serve different purposes; embedding model is dedicated + local. "Why bge over MPNet?" → better retrieval benchmarks, smaller, newer.

### LangGraph
- **Why**: declarative state-machine orchestration for the RAG pipeline (`retrieve` → `generate` nodes, `GraphState` TypedDict, `START`/`END`). Cleanly supports future conditional routing, loops, human-in-the-loop. Just one node each today, but the skeleton is there.
- **Alternatives**: hand-written functions (works, but no structure for branching/loops); LangChain (chain-based, less explicit about state); LlamaIndex (workflows, heavier).
- **Pros**: explicit state transitions, easy to visualize, extendable, standard in the RAG ecosystem.
- **Cons**: abstraction overhead for a 2-node linear flow; dependency weight; a reviewer can ask "why LangGraph for two nodes?" — honest answer: future-proofing + clean state contract + team familiarity.
- **Interview angle**: "Is LangGraph overkill?" → See §4 tradeoffs; it's a deliberate bet on pipeline evolution (conditional routing is in the README's roadmap).

### qdrant-client / python-frontmatter / pydantic
- Straightforward: typed vector-DB access; robust YAML frontmatter parsing (vs hand-rolled splitting); schema validation.

## 3.2 Frontend stack

### Obsidian Plugin API (TypeScript)
- **Why**: the product *is* an Obsidian plugin. The API gives `ItemView`, `PluginSettingTab`, `MarkdownRenderer`, `requestUrl`, `addCommand`, `addRibbonIcon`, `workspace.getRightLeaf`.
- **TypeScript** for type safety across the API surface (strict mode, `noImplicitAny`).
- **esbuild** for bundling: fast, `external: ["obsidian"]`, CJS output, es6 target, inline sourcemaps in dev. Alternatives: Obsidian's sample `rollup` config (slower), webpack (config-heavy).
- **`requestUrl`**: Obsidian's own HTTP helper (Electron/net-based) that handles local certs/CORS edge cases and works on mobile; preferred over browser `fetch`.
- **Pros**: native UX, first-party markdown rendering + link handling (clickable citations), no packaging/distribution overhead.
- **Cons**: Obsidian API is typed but partially undocumented; desktop/mobile differences; plugin needs `npm run build` after clone (main.js is gitignored).

## 3.3 Infrastructure

| Tool | Why | Alternative / tradeoff |
|---|---|---|
| Docker + docker-compose | Isolate Qdrant, named volume persistence, one-command startup | Native install of Qdrant (extra system service) |
| uvicorn | ASGI server for FastAPI | gunicorn (WSGI — incompatible), hypercorn |
| `run.sh` | Convenience: starts container + backend with correct env/PYTHONPATH | Plain docker + uv commands (error-prone) |

---

# SECTION 4 — Every Design Decision

## 4.1 Hybrid (vector + graph) retrieval — THE core decision

- **Problem**: Standard semantic search fails on associative personal wikis. A note may mention a term without repeating the query's keywords (e.g., "Who was the true power holder in QIN?" — the answer lives in "Minister Lu", linked from "QIN" but not keyword-matching "power").
- **Options considered**: (1) vector-only; (2) vector + BM25 sparse; (3) vector + graph-hop expansion (chosen); (4) graph-only traversal.
- **Why current won**: leverages Obsidian's native `[[wikilink]]` structure — free, curated, human-built associations that exactly encode the kind of "relatedness" that dense vectors miss. Zero extra services (graph is an in-memory dict). BM25 was deferred to future work (README).
- **Tradeoffs**: graph chunks are appended *after* vector hits (no rerank), so they never displace top-ranked vector results — this keeps vector precision intact but means the eval's top-5 metrics can't show improvement (see §7/§16). Graph is only as good as link quality; orphaned notes contribute nothing.
- **Possible improvements**: rerank merged results with a cross-encoder; dynamic hop depth; BM25 fusion; score-aware blending.

## 4.2 Heading-based chunking (not fixed-token)

- **Problem**: fixed-size token chunks split sentences, code, task lists mid-logic and destroy contextual units.
- **Options**: fixed 512-token windows with overlap; sentence windows; markdown-heading boundaries (chosen); recursive character splitting.
- **Why current won**: Obsidian notes are naturally structured by headings; chunk = a coherent section. Code blocks and headings-inside-code are handled (`inside_code_block` toggle). Text before first heading becomes its own chunk so intro context isn't lost.
- **Tradeoffs**: chunk size is variable (some huge, some tiny); very long heading sections may exceed model context; no token cap per chunk. Also headings are not nested into parent context (a `##` chunk doesn't include its parent `#` heading).
- **Possible improvements**: cap chunk length with recursive splits; carry parent-heading path into chunk text; add overlap.

## 4.3 Plain `dict[str, set[str]]` link graph instead of a graph database

- **Problem**: need to store and traverse note-to-note links.
- **Options**: Neo4j; ArangoDB; networkx; plain dict+set (chosen).
- **Why current won**: single-user, memory-resident, BFS over ~thousands of nodes is microseconds. Neo4j = another heavy service, licensing/ops overhead, serialization for a problem this size.
- **Tradeoffs**: no persistence of the graph itself (rebuilt from `embedded_chunks.json` at startup); no durability if crash before file write; no fancy graph algorithms; graph rebuild cost O(V·E) per startup — trivial at vault scale.
- **Possible improvements**: persist graph as its own JSON; use `networkx` if multi-hop analysis needed.

## 4.4 Local embeddings + hosted LLM generation

- **Problem**: privacy vs. quality.
- **Options**: fully local (Ollama + local embeddings); fully hosted; hybrid (chosen): local embeddings, hosted chat.
- **Why current won**: embedding is the privacy-sensitive, high-volume, low-semantics part — perfect to run locally for free. Generation is where frontier models matter and the user opts in with their own key. The plugin even supports `local` provider (Ollama/LM Studio) for fully-local operation.
- **Tradeoffs**: answer quality depends on the user's chosen provider/key; latency dominated by network LLM call; per-token cost on hosted providers.
- **Possible improvements**: expose local chat as a first-class default; add streaming.

## 4.5 Provider-agnostic adapter pattern + per-request API keys

- **Problem**: don't want to couple to one LLM vendor; don't want to store user keys server-side.
- **Options**: hardcode one provider; store keys in backend env only; **adapter pattern with per-request keys** (chosen).
- **Why current won**: `LLMProvider` Protocol + registry + factory = add a provider in one class + one registry entry. Keys travel from plugin settings → backend request → provider SDK; backend never persists them and never logs them. Env-var fallback exists for power users (`ANTHROPIC_API_KEY`, etc.).
- **Tradeoffs**: every request resends the key over the wire (localhost, so acceptable); if someone exposes the backend on a network, keys leak over plain HTTP (mitigation: bind localhost / use TLS).
- **Possible improvements**: proxy through a secrets store; encrypt at rest in plugin settings; support OAuth/device flows.

## 4.6 Deterministic UUID point IDs (`uuid5(NAMESPACE_DNS, chunk_id)`)

- **Problem**: re-indexing the vault should *replace* old chunks, not duplicate them.
- **Options**: random UUIDs (duplicates on re-ingest unless we delete-all-then-insert); deterministic UUIDs (chosen).
- **Why current won**: `uuid5(chunk_id)` is stable across runs ⇒ upsert overwrites the same point. Idempotent re-indexing for free. Also enables deletes later (compute the ID to delete).
- **Tradeoffs**: if `chunk_id` scheme changes (e.g., adding path to disambiguate), all IDs change ⇒ orphaned old points. Current `chunk_id` = `{note_title}#chunk-{idx}` **collides when two notes share a title in different folders** (see §15 — a real bug).
- **Possible improvements**: include relative path in `chunk_id`; add a per-ingest "wipe stale points" step.

## 4.7 Lazy singleton resource loading in `get_resources()`

- **Problem**: loading the embedding model (~130MB) and connecting Qdrant at import time makes startup slow and breaks `/health` if Qdrant is down.
- **Options**: load eagerly at startup; load lazily once (chosen).
- **Why current won**: fast boot; `/health` always works; model load amortized to once per process.
- **Tradeoffs**: first query pays the load latency (seconds); if `embedded_chunks.json` is missing, `_link_graph` silently stays empty (hybrid degrades to vector-only) with only a warning; module-level globals are a mild smell (but fine for single-user).
- **Possible improvements**: warm the model on `/health` or a background task; guard with a lock for concurrency.

## 4.8 LangGraph pipeline (even for 2 nodes)

- **Problem**: orchestrate retrieve → generate cleanly.
- **Options**: plain function calls in the route handler; LangGraph StateGraph (chosen).
- **Why current won**: README documents intent to add conditional routing / agentic depth / HITL; the graph skeleton makes those additions natural (`add_conditional_edges`, `add_loop`). State is explicit and typed (`GraphState`).
- **Tradeoffs**: extra dependency and conceptual weight for a linear pipeline; mocking requires patching `retrieval_graph.generate_answer`.
- **Possible improvements**: add a router node for query complexity; time-box the pipeline.

## 4.9 Citation-enforcing prompt + `Sources:` line parsing

- **Problem**: LLM answers must be attributable to actual vault notes so the user can click through and trust the answer.
- **Options**: ask the model to return citations as structured JSON (brittle with weak models); use tool-calling (provider-specific); **instruct a trailing `Sources:` line, then regex-parse and resolve** (chosen).
- **Why current won**: provider-agnostic (works with all 5 providers including local Ollama, which may lack robust tool support); resilient normalization (strips backticks, `[[ ]]`, `|alias`, `#anchor`, casefolds). Resolution maps headings → their parent note, guarding against the model emitting a section heading as a link target (documented in `_build_source_citations` docstring).
- **Tradeoffs**: relies on the model following instructions; answers without the marker → empty sources; parsing is regex (brittle to formatting, e.g., line breaks in the source list).
- **Possible improvements**: schema-constrained output (JSON mode) with fallback; parse multiple formats.

## 4.10 Automatic local-mode fallback in `VectorStore`

- **Problem**: if the Qdrant server is unreachable (Docker not started), the whole backend dies.
- **Options**: fail hard; fall back to embedded local Qdrant (`QdrantClient(path=...)`) (chosen).
- **Why current won**: the eval harness and tests use `path=` mode anyway (fast, isolated); users get resilience. Tests pass `path=str(tmp_path)` for isolation.
- **Tradeoffs**: **silent fallback means the backend may serve STALE data** from `backend/qdrant_storage` while the user believes they're on the server instance — a classic debugging trap. No indication in the API response.
- **Possible improvements**: surface fallback state in `/health`; warn loudly; prefer local mode always for single-user.

## 4.11 Container path translation in `/ingest`

- **Problem**: Obsidian sends an absolute host path (`/home/user/Vault`); inside Docker the same data may live at a different mount point.
- **Options**: require manual path mapping (config); naive translation (chosen, and buggy — see §15).
- **Why current won**: convenience for the Docker deployment story.
- **Tradeoffs**: the translation looks for `"vaultmind"` in the path and joins relative parts under `app_dir` (= `/app/src`), but the Dockerfile copies the repo into `/app`, so mounted vaults land at e.g. `/app/vault-temp`, *not* `/app/src/vault-temp`. This branch is essentially broken for its intended use and silently falls through to the 400 error.
- **Possible improvements**: mount vault at a fixed known path + env var; or remove the branch.

## 4.12 CORS configuration for `app://obsidian.md`

- **Problem**: Obsidian desktop (Electron) and mobile make requests with origin `app://obsidian.md`; a web origin that can't be covered by a static list.
- **Options**: allow all origins (`*`); allow specific origins + regex for `http(s)://localhost:*` (chosen).
- **Why current won**: `requestUrl` actually bypasses CORS (it uses Electron's net module), so this is defensive/belt-and-suspenders for browsers or the mobile webview. Allowing all origins would let any website hit the local API and consume the user's keys.
- **Tradeoffs**: `allow_origin_regex=r"https?://localhost(:\d+)?"` is permissive but restricted to localhost; `allow_credentials=True` with regex origins is a mild CORS spec oddity (wildcard can't be used with credentials — but a regex is not a wildcard).
- **Possible improvements**: tighten to exact observed origins; add a shared token for local API auth.

## 4.13 Ignoring build artifacts (`plugin/main.js`) and tests in git

- **Problem**: compiled bundles cause diff noise; generated files (`chunks.json`, `embedded_chunks.json`, `qdrant_storage/`) shouldn't be committed.
- **Decision**: `.gitignore` excludes `plugin/main.js`, `**/tests/**`, `chunks.json`, `embedded_chunks.json`, `qdrant_storage/`, `vault-temp/`, `.env`.
- **Why**: clean history; README documents `npm run build`.
- **Tradeoffs**: a fresh clone won't have tests or a built plugin; CI must build the plugin and the tests can't run in a clean checkout without un-ignoring. The `**/tests/**` ignore means the repo ships zero tests — a strong "why?" for an interviewer; honest answer: deliberate scoping (prototype), with a plan to re-enable.

## 4.14 Evaluation harness (Recall@5 + MRR) but no answer-quality eval

- **Why**: retrieval is measurable offline; generation quality is subjective/expensive (LLM judges).
- **Tradeoffs / honest weakness**: metrics computed on top-5 deduped titles; because graph chunks are appended at the tail, hybrid and vector-only metrics are **identical by construction** — the harness cannot demonstrate the hybrid win. Better: Recall@10/20, or answer-level faithfulness eval.

---

# SECTION 5 — Folder Walkthrough

```
VaultMind/
├── README.md              ← architecture diagram, setup, eval results, roadmap
├── docker-compose.yml     ← Qdrant service definition
├── run.sh                 ← one-command dev startup
├── .gitignore
├── backend/
│   ├── pyproject.toml, uv.lock, .python-version
│   ├── Dockerfile, .dockerignore, .env.example
│   ├── src/
│   │   ├── api/server.py
│   │   ├── config.py
│   │   ├── embedding.py
│   │   ├── generate.py
│   │   ├── llm_providers.py
│   │   ├── retrieval_graph.py
│   │   ├── vector_store.py
│   │   ├── ingestion/{parser.py, graph.py}
│   │   └── retrieval/{hybrid_search.py, graph_expand.py, reranker.py}
│   ├── eval/{run_eval.py, golden_set.json, results.json}
│   ├── tests/ (gitignored! but present locally)
│   └── qdrant_storage/ (gitignored, local fallback DB)
├── plugin/
│   ├── main.ts, manifest.json, styles.css, package.json, tsconfig.json, esbuild.config.mjs
│   └── src/{apiClient.ts, ChatView.ts, SettingsTab.ts, SourceLink.ts}
├── sample_vault/          ← tiny demo vault (Note1.md, Note2.md)
└── vault-temp/            ← local eval vault (gitignored)
```

## Why this structure is good
- **Clear separation**: `ingestion / retrieval / generation` map 1:1 to the RAG pipeline stages — an interviewer can trace a feature by name.
- **Layered import discipline**: `server.py` only knows the pipeline; `retrieval_graph.py` only knows search + generation; providers are behind one factory. Swap a provider or the vector store without touching the pipeline.
- **Vertical slice testing**: every layer (`parser`, `vector_store`, `hybrid_search`, `llm_providers`, `server`) has tests.

## Possible interview questions
- Why is `graph.py` only a re-export? (planned graph module, not yet built)
- Why does `reranker.py` exist but contain nothing? (roadmap placeholder)
- Why are tests gitignored? (deliberate prototype scoping; see §4.13)
- Why two JSON caches (`chunks.json` + `embedded_chunks.json`)? (`chunks.json` is a debug/CLI artifact of `parser.py`'s `__main__`; `embedded_chunks.json` is the runtime cache the link graph reads).

---

# SECTION 6 — Code Walkthrough

## 6.1 `api/server.py` — line-by-line highlights

- L1–9: imports; `sys.path.insert(0, dirname(dirname(__file__)))` — makes `src/` importable regardless of CWD. This is why lazy imports inside handlers work. **[Assumption: added to fix a relative-import headache; it's a mild smell — better to rely on PYTHONPATH]**.
- L13–23: app + CORS. `app://obsidian.md` is the Obsidian app origin; the regex covers browser localhost.
- L25–45: Pydantic models. Note `QueryRequest.max_output_tokens` uses `Field(ge=1, le=32768)` — server-side bound; the plugin also bounds the input field (1–32768).
- L47–50: `/health` returns `{"status":"ok"}` — sync `def`, doesn't touch resources (deliberate: health must not require Qdrant/model).
- L52–114: `/ingest`. Container path translation (L56–67), 400 on missing path (L68–69), then lazy-imports the whole pipeline (L71–75). Note L88: vector size taken from the first embedding — collection is created with the *actual* model dim (384 for bge-small). L93–96 persists `embedded_chunks.json`; L98–107 rebuilds the global `_link_graph` by folding `links` over chunks; L107 assigns `retrieval_graph._link_graph = global_link_graph`. L111–114: generic `except` → 500 with **generic message** (no leak) + `print(..., file=sys.stderr)`.
- L116–143: `/query`. L120 lazy-imports `run_pipeline`. L134–140: `ValueError` (unknown provider / missing key) → 400; **key redaction** (L138–139) replaces the raw api_key in error text with `[REDACTED]`. L141–143: anything else → generic 500.

**Hidden assumption**: sync `def` handlers = threadpool execution. Two concurrent queries run on separate threads; global `_link_graph` is read concurrently with potential `_link_graph = ...` writes during ingest — benign race in practice for one user, but a real theoretical data race.

## 6.2 `ingestion/parser.py`

- L22–23: The two regexes are the heart of link/tag extraction:
  - `WIKILINK_RE = r'\[\[([^\]|#]+)(?:#[^\]|]*)?(?:\|[^\]]*)?\]\]'` — captures target before `#`/`|`. ✅ handles `[[A]]`, `[[A|alias]]`, `[[A#sec]]`, `[[A#sec|alias]]`. ⚠️ **also matches `![[image.png]]` embeds** — the target gets extracted as a "link", polluting the graph with attachment names (they just won't match any note — harmless but noisy).
  - `TAG_RE = r'(?<![\w/])#([a-zA-Z_0-9/-]*[a-zA-Z_/-][a-zA-Z_0-9/-]*)'` — negative lookbehind avoids matching `#` in URLs/hex colors/`#123` numbers; requires the tag to end in a letter/underscore/hyphen (so `#123` fails but `#123a` matches).
- L52–82 `chunk_note_body`: toggles `inside_code_block` on lines starting with ```` ``` ````. Headings only split outside code. Non-empty preamble becomes a chunk with `current_heading=None`. At the end, flush the last chunk.
- L84–127 `parse_vault`: `os.walk`; only `.md`; `note_title` = filename **without extension**; `rel_path` = path relative to vault root; `frontmatter.load` (robust YAML); errors on a single file are caught and skipped (L98–100) — a corrupt file doesn't kill ingestion.
- L108: `chunk_id = f"{note_title}#chunk-{idx}"` — **the collision bug** (§6.7/§15): not path-qualified.
- L129–137 `build_link_graph`: initializes every title to an empty set, then adds outgoing links. Note: a link to a title with no note file still enters the graph as a key? No — only chunk titles get keys; but `graph[chunk.note_title].add(link)` stores the dangling link name as a *neighbor*, which may not be a key. `expand_via_links` treats neighbors symmetrically, so a dangling link becomes a dead-end (no `adj[node]` entry → `defaultdict` gives empty set). Graceful.

## 6.3 `embedding.py`

- L12–15: `SentenceTransformer(model_name)` loads ~130MB model once per `Embedder()` instance (there's effectively one, via `get_resources`).
- L17–22: `embed_texts` uses `normalize_embeddings=True` — **normalized vectors ⇒ cosine similarity == dot product** in Qdrant. Important detail: Qdrant's cosine distance expects normalized vectors for pure cosine semantics.
- L24–68: `embed_chunks` accepts dicts **or** dataclasses (L29–36), copies dicts (L44, avoids mutating input), converts dataclasses via `asdict`, and adds `chunk_heading` as an explicit alias of `heading` (L62–65) — the code carefully distinguishes "chunk heading" from "note title used to open a note" (comment L62–64).

## 6.4 `vector_store.py`

- L11–13: `get_uuid_from_string` → `uuid5(NAMESPACE_DNS, s)`. Deterministic. See §4.6.
- L16–37: constructor: `path=` → local embedded mode; else try URL → `get_collections()` as a connection probe; on failure **fall back to `backend/qdrant_storage`** (L33–37). L34 computes `project_root` via three `dirname`s — brittle if repo layout changes.
- L39–54: `create_collection` is **idempotent** (checks existing collections, cosign distance).
- L56–85: `upsert_chunks` — payload excludes the raw embedding (it's the point vector) and the `chunk_id` (it's encoded in the deterministic point ID). Note `heading` and `chunk_heading` both stored (L68–69).
- L87–114: `search` with optional `tag_filter` using `FieldCondition(key="tags", match=MatchValue(...))`. Qdrant matches array payloads against a value natively (any-tag-match).

## 6.5 `retrieval_graph.py`

- L14–23: `GraphState` TypedDict with `total=False` — all fields optional.
- L26–28: module globals `_embedder/_vector_store/_link_graph` = the singletons.
- L30–59 `get_resources`: lazy init; for the link graph, reads `embedded_chunks.json` **from `src/`** (L44). On missing/corrupt file: logs a warning and leaves graph empty (L56–57).
- L62–75 `retrieve_node`: calls `hybrid_retrieve(top_k=5)`, returns `{"retrieved_chunks": chunks}`.
- L77–111 `generate_node`: pulls provider config from state; **env-var fallback** for keys (L88–96); calls `generate_answer`.
- L114–122: graph build + compile. This runs at import time.
- L124–147 `run_pipeline`: builds `initial_state` (includes `retrieved_chunks=[]`, `sources=[]` defaults) and `app.invoke`. Returns only `{answer, sources}` — drops the intermediate state.

## 6.6 `retrieval/hybrid_search.py`

- L11–33 `hit_to_chunk_dict`: normalizes either a dict hit or a Qdrant `ScoredPoint` into a flat chunk dict; prefers `chunk_heading` over `heading`; adds `retrieval_source: "vector"|"graph"`.
- L35–112 `hybrid_retrieve`:
  - L46–49: embed query (single text). Empty → `[]`.
  - L52–56: vector search top_k.
  - L59–64: seed titles (deduped).
  - L67: `expand_via_links(seeds, hops=1)`.
  - L70–92: for each newly added title, `query_points(..., query=None, query_filter={note_title==title}, limit=1)` — a **payload-filtered lookup** returning one arbitrary chunk per note (not scored). Errors logged and skipped (L91–92).
  - L94–110: merge vector first then graph, dedupe by `chunk_id`, preserving order. **No sorting by score after merge** — graph chunks always tail.

**Hidden assumption**: one chunk per graph-added note is enough context (a note with many sections contributes only one section — the arbitrary first hit returned by Qdrant filter, effectively unspecified order). Improvement: fetch multiple chunks per note or pick by score.

## 6.7 `retrieval/graph_expand.py`

- L10–15: builds **undirected** adjacency from the directed dict. This is deliberate: if A links to B, B should reach A (backlinks matter in wikis). 
- L18–30: BFS up to `hops` deep; `visited` initialized with seeds; early-break when no expansion possible. Time O(V+E) worst case, in practice tiny.

## 6.8 `generate.py`

- L14–24 `SYSTEM_PROMPT`: hard constraints — only the provided context, refuse with a fixed phrase, answer must end with `Sources:` + comma-separated used note titles; use note title not heading.
- L26: `SOURCES_RE = ^Sources:\s*(.*)$` (MULTILINE, IGNORECASE).
- L29–34 `_build_context`: `[Note: {title} - {heading}]\n{text}` joined by `\n\n---\n\n`. This format teaches the model where note boundaries are.
- L37–43 `_normalise_source_name`: strip surrounding backticks, `[[ ]]`, split on `|` and `#`, casefold.
- L46–81 `_build_source_citations`: builds `by_name` map where each chunk's note title, note_path, path-without-.md, and **heading** all map to the chunk's citation. Then resolves model names in order, **dedupes by `note_path`** (L75–79).
- L84–119 `generate_answer`: `get_provider`; build prompts; `llm.generate`; search `Sources:`; if found parse names ("none" → empty), build citations, `answer_text = raw[:match.start()].strip()`. If not found → `sources=[]`, full text as answer.

## 6.9 `llm_providers.py`

- L36–38: `LLMProvider` Protocol — structural typing; any class with `generate(system_prompt, user_prompt) -> str` qualifies.
- L41–69 `ClaudeProvider`: anthropic SDK `messages.create(model, max_tokens, system, messages)`; `resp.content[0].text`. Default model `claude-sonnet-4-6` **[ASSUMPTION: matching the project's own naming; verify current model IDs before quoting in an interview]**.
- L72–99 `OpenAIProvider`: chat completions; note **`max_completion_tokens`** (OpenAI's newer param) vs `max_tokens` used by Grok/Local (older OpenAI-compat param) — a subtle SDK difference handled correctly per provider.
- L102–130 `GrokProvider`: reuses the openai client with `base_url="https://api.x.ai/v1"` — xAI is OpenAI-compatible; DRY via the same SDK.
- L133–163 `GeminiProvider`: `google-genai` SDK (`genai.Client`), `generate_content` with `GenerateContentConfig(system_instruction=...)`.
- L166–200 `LocalProvider`: openai SDK pointed at Ollama's OpenAI-compat endpoint (`http://localhost:11434/v1`) with a dummy key. Supports custom `base_url` (LM Studio `http://localhost:1234/v1`).
- L203–210 registry; L213–238 `get_provider` factory: lowercases/trims name, ValueError for unknown, ValueError for missing key (except `local`), merges model/base_url/max_tokens.
- `_log_completion` (L18–33): logs only provider/model/stop/finish/token counts — **never prompts, answers, or keys** (deliberate privacy guard).

## 6.10 Plugin files

- `main.ts`: `loadSettings` merges defaults with stored `data.json` (L68–70) — so new settings fields get defaults on upgrade. `activateView` (L76–94) reuses an existing leaf or creates one in the right sidebar. `handleReindex` reads `(app.vault.adapter as any).basePath` — **an `any` cast** because the adapter type lacks `basePath` in the typed API; works on desktop.
- `apiClient.ts`: `throw: false` so HTTP errors return the body; non-200 → parses `detail` into a `Error` message. `base_url` only attached for `local` provider (L28–30).
- `ChatView.ts`: `handleSend` clears input, renders user bubble, "Thinking..." placeholder, awaits the callback, removes placeholder, renders answer via `MarkdownRenderer.renderMarkdown` (L96) — **user text is `textContent`** (L98), assistant markdown goes through Obsidian's sanitized renderer ⇒ XSS-resistant. Sources rendered below. Auto-scroll (L111).
- `SourceLink.ts`: click → `getAbstractFileByPath(note_path)` → `openFile`; fallback `openLinkText` by title. Comment L22–24 explains *why* path first: titles aren't unique across folders.

## 6.11 `run_eval.py`

- `prepare_database()` re-parses `vault-temp/`, embeds, indexes into `obsidian_vault`, writes `embedded_chunks.json`, sets `retrieval_graph._link_graph`.
- `compute_metrics` — Recall@5 = |top5 ∩ expected|/|expected|; RR = 1/(rank of first hit).
- Main loop runs vector-only (L111–122) and hybrid (L124–139), dedupes titles preserving order, computes metrics, writes `results.json`.

---

# SECTION 7 — Data Flow (one complete user request)

Concrete walkthrough with the sample vault (`sample_vault/Note1.md`, `Note2.md`):

1. **User types** "What does Note1 link to?" in the chat view, presses Enter.
2. **`ChatView.handleSend`** trims → adds user bubble → adds "Thinking..." bubble → calls `messageCallback` (= `main.handleQuery`).
3. **`handleQuery`** → `queryBackend(baseUrl, question, provider='claude', apiKey, model, localUrl, maxOutputTokens)`.
4. **`apiClient.queryBackend`** builds `{question, provider, api_key, model, max_output_tokens:Number(...)}`, POSTs via `requestUrl` (`throw:false`).
5. **FastAPI `/query`** — Pydantic validates; `run_pipeline(...)` invoked.
6. **`retrieve_node`** → `get_resources()` (first call loads the model — ~2–10s; subsequent calls cached).
7. **`hybrid_retrieve`**: embed query (384-d) → Qdrant cosine search top-5 → suppose hits include `Note1`'s chunk. Seed = {Note1}. `expand_via_links` (undirected, 1 hop) adds `Note2` (Note1 links Note2). Newly added = {Note2} → fetch 1 chunk of Note2 via `note_title == "Note2"` filter. Merged = [Note1 chunk (vector), Note2 chunk (graph)].
8. **`generate_node`** → `generate_answer` → `get_provider('claude', key)` → prompt with both notes → Claude returns text ending in `Sources: Note1, Note2`.
9. **Parsing**: `SOURCES_RE` finds the line; names `["Note1","Note2"]` resolved via `_build_source_citations` (matches by title/path/heading), deduped by path → two citations; answer text = everything before `Sources:`.
10. **Response** `{answer, sources:[{note_title,note_path,heading}]}` → FastAPI serializes.
11. **`apiClient`** status 200 → returns JSON.
12. **ChatView** removes "Thinking...", `addMessage("assistant", answer, sources)` → markdown rendered, source chips rendered.
13. **User clicks** `[[Note2]]` chip → `SourceLink` handler → `getAbstractFileByPath("Note2.md")` → `openFile` in main pane.

Every hop is observable: plugin console logs, uvicorn stderr (only errors + provider diagnostics), and `results.json` for retrieval-only runs.

---

# SECTION 8 — Database

## 8.1 What actually stores data

| Store | What | Where |
|---|---|---|
| **Qdrant collection `obsidian_vault`** | Vector points (384-d, cosine) + payload | Docker container, volume `qdrant_storage` (or local `backend/qdrant_storage` in fallback) |
| `embedded_chunks.json` | Chunk metadata incl. `links` → link-graph source of truth | `backend/src/` (gitignored) |
| `chunks.json` | CLI debug artifact of `parser.py` | `backend/src/` (gitignored) |
| Obsidian `data.json` | Plugin settings incl. API key | vault `.obsidian/plugins/valut-mind/data.json` |

There is **no SQL database**. "Schema" below refers to the Qdrant point/payload schema.

## 8.2 Qdrant point schema

```
Point {
  id:    uuid5(NAMESPACE_DNS, "{note_title}#chunk-{idx}")   // deterministic
  vector: float[384]                                        // normalized bge-small-en-v1.5
  payload: {
    note_title:    str        // filename without .md
    note_path:     str        // vault-relative path, e.g. "Systems/Turning Gnome to TWM.md"
    heading:       str|null   // legacy alias
    chunk_heading: str|null   // canonical
    text:          str        // the chunk's markdown body
    tags:          str[]      // frontmatter + inline tags, deduped
    links:         str[]      // wikilink targets (deduped, sorted)
  }
}
```

## 8.3 Indexes / retrieval structure

- Qdrant uses an **HNSW** (Hierarchical Navigable Small World) graph index for approximate nearest neighbor (ANN) search by default.
- Distance = **Cosine**. Because embeddings are normalized, this is equivalent to max dot-product.
- Payload fields `note_title` and `tags` support **filtering** (used in graph-stage lookups and optional tag filtering); Qdrant maintains payload indexes (default: auto).
- No secondary keys, no SQL.

## 8.4 Relationships

- Implicit: chunk → note via `note_title`/`note_path`.
- Explicit-ish: `links` array = outgoing edges. The **link graph** is a separate in-memory `dict[str, set[str]]` rebuilt from `embedded_chunks.json` at load and rebuilt fully on each ingest. Undirected semantics are applied at expansion time.
- Normalization status: it's a **denormalized** document store — chunk text is stored verbatim; tags/links duplicated into every chunk of a note (so tag filtering works per-chunk without joins).

## 8.5 Why this schema

- Vector search needs flat points; metadata in payloads avoids a relational join on retrieval (single round trip).
- Deterministic UUID ⇒ idempotent re-ingest without delete-all-then-insert.
- Tags/links stored per chunk because filtering happens *after* vector match at the point level.

## 8.6 Alternatives

| Alternative | Tradeoff |
|---|---|
| pgvector on Postgres | Could unify metadata + vectors in one DB; loses Qdrant's local mode + native ANN tuning; heavier ops for a single user |
| Chroma | Simpler, embedded; weaker filtering, less battle-tested server mode |
| SQLite + Faiss | Manual plumbing for persistence/filtering; reinventing Qdrant |
| Graph DB (Neo4j) for links | Overkill — the graph is trivially small (see §4.3) |

## 8.7 Performance concerns

- **Point ID collision**: `chunk_id` ignores folder ⇒ duplicate note titles in different folders **overwrite each other** in Qdrant (same UUID) — data loss + wrong citations. Real bug (§15).
- HNSW is approximate; recall vs. latency tradeoff is tuneable but unconfigured (defaults fine for this scale).
- Filter queries (`query=None` + `note_title` filter) rely on Qdrant's payload index; at very large vaults an explicit index on `note_title` would help.
- `embedded_chunks.json` rewrite is O(chunks) and synchronous on every ingest.

---

# SECTION 9 — API Design

## 9.1 Endpoints

| Method/Path | Request | Response | Errors |
|---|---|---|---|
| `GET /health` | — | `{"status":"ok"}` | — |
| `POST /ingest` | `{vault_path: str}` | `{"chunks_indexed": int}` | 400 missing path; 500 internal |
| `POST /query` | `{question: str, provider: str, api_key?: str, model?: str, base_url?: str, max_output_tokens?: int[1..32768]}` | `{"answer": str, "sources": [{note_title, note_path, heading?}]}` | 400 validation/ValueError; 500 internal |

## 9.2 Why REST (over GraphQL / RPC)

- Three coarse, server-driven operations; no client-driven query shaping needs. GraphQL adds schema/solver complexity with zero benefit here.
- REST's semantics (verbs + status codes) are simple and universally understood; auto-documented by FastAPI/OpenAPI.

## 9.3 Status codes & validation

- **400** for *client* errors: bad provider, missing key, nonexistent vault path, `max_output_tokens` out of range (Pydantic `Field(ge=1, le=32768)` → FastAPI returns 422 by default for *body schema* violations; note the nuance: Pydantic `Field` violations yield **422**, while app-level `ValueError`s yield **400**).
- **500** for *server* errors, with a generic message (no internals leaked).
- Unknown provider/missing key handled explicitly as 400 with helpful text (key redacted if echoed).
- Response models (`QueryResponse`) enforce the `{answer, sources[]}` shape.

## 9.4 Error handling

- `except ValueError` → 400 with `[REDACTED]` key substitution.
- `except Exception` → 500 generic + stderr print.
- **Weakness**: LLM SDK errors (bad key, rate limit, quota) are not mapped to friendly 4xx — a wrong Claude key surfaces as a generic 500. Real improvement: catch provider-specific errors and map to 502/400 with the provider's message.

## 9.5 Authentication / Authorization

- **There is no auth.** This is a local, single-user tool; the only "secret" is the user's own LLM API key, passed per-request and never stored server-side. Authorization is implicitly "whatever localhost can reach."
- Defensive layers: CORS restricts browser origins; `allow_credentials=True` but no cookies are used.
- **Risk**: uvicorn binds `0.0.0.0` (run.sh), so any machine on the LAN can POST to `/ingest` and `/query` — and `/query` would happily forward *their* prompt with *your* key if they guess it. Mitigations: bind 127.0.0.1, add a shared secret, use TLS.

---

# SECTION 10 — Authentication

This project has **no user authentication** — that's a defensible design for a local-first tool, and a common interview trap ("how do you secure this?"). Own it:

- **Login flow**: N/A — the "user" is whoever runs Obsidian + backend locally.
- **JWT / refresh / sessions**: N/A. No session state. Every request is stateless.
- **Cookies**: N/A — no cookies, so CSRF surface is minimal.
- **Password hashing**: N/A — no passwords.
- **The real "credentials" are LLM API keys**:
  - Stored in Obsidian's `data.json` (plaintext — the settings UI warns about this).
  - Sent to backend per request in the POST body.
  - Forwarded to the provider SDK; never logged; never persisted server-side.
  - Env-var fallback: `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GROK_API_KEY`, `GEMINI_API_KEY`.
- **Threats & mitigations**:

| Threat | Exposure | Mitigation (current) | Would-be improvement |
|---|---|---|---|
| Key theft from `data.json` | If vault synced publicly (e.g., GitHub repo with notes) | Warning text in settings UI | Keychain/OS secrets integration |
| Key sniffing on LAN | Backend binds 0.0.0.0; key travels plain HTTP | None beyond CORS (doesn't stop non-browser) | Bind localhost; TLS; auth token |
| Key leakage in logs | SDKs may embed key in exception text | Server redacts key from error messages; `_log_completion` logs no keys | Centralized secret redaction |
| Prompt injection via notes | Malicious text in notes hijacks the model | System prompt "use only context" (soft) | Output filters; tool-style citations |
| Key exfiltration via LLM output | Model could echo keys from notes | N/A | Vault-scanning; redaction |

---

# SECTION 11 — Performance

## 11.1 Complexities

- **Embedding**: batch encode O(N) texts, each roughly O(L·D) where L=token length, D=384. Batch → GPU/CPU vectorized.
- **Vector search**: HNSW ANN ≈ O(log n) per query (approx); filter adds payload-index scans.
- **Graph expansion**: BFS O(V+E) on the adjacency (in practice ≤ a few thousand nodes).
- **Merge/dedupe**: O(chunks) with a hash set.
- **Generation**: dominated by the LLM round-trip (seconds). No complexity to analyze; it's a network bound.

## 11.2 Bottlenecks (in order of impact)

1. **LLM API latency** — 1–10s per answer; no streaming → users stare at "Thinking...".
2. **Embedding model load** — one-time ~seconds; per-ingest batch embedding of the whole vault is the slowest *offline* step.
3. **First-query cold start** — lazy loading moves model load into the user's first interaction.
4. `embedded_chunks.json` full rewrite on every ingest.

## 11.3 What's already optimized

- Lazy singletons (model loaded once per process).
- Batch embedding (`encode(texts)` over per-text loops).
- Deterministic UUIDs ⇒ cheap idempotent re-ingest.
- In-memory graph (dict+set) instead of a graph DB round trip.
- Normalized embeddings ⇒ Qdrant cosine can use fast dot-product paths.

## 11.4 What's missing (and likely interview fodder)

| Technique | Status | Would fix |
|---|---|---|
| Caching of repeated queries | None | Repeated questions re-run full pipeline |
| Streaming responses | None | Perceived latency |
| Pagination | N/A (top_k=5) | Large answer sets |
| Debouncing/abort on type | N/A (Enter-triggered) | Accidental double-sends |
| Memoization (frontend) | N/A (stateless chat) | — |
| Async background ingest | None | UI blocks during "Indexing..." |
| Reranking | Stub only | Graph-tail quality |
| BM25 sparse fusion | Roadmap | Exact acronym/name matching |
| Query result caching of embeddings | None | Re-embedding identical queries |

---

# SECTION 12 — Scalability

**Honest frame**: VaultMind is a **single-user, local-first** tool. It was *not* designed for multi-tenancy. Scale questions are really testing whether you can reason about where it breaks. Scale = concurrent users hitting *one* backend + *one* Qdrant + *one* Obsidian vault.

| Users | What breaks first | Strategy |
|---|---|---|
| 100 | LLM API rate limits / cost (each query = 1 API call). Backend fine (async threadpool handles). | Per-user keys (already); queue + retry/backoff; caching identical questions |
| 1,000 | Same as 100 + memory: the 130MB embedding model per worker × N uvicorn workers multiplies RAM; Qdrant single node starts to feel filter-heavy lookups | Cap workers; keep 1 model per host (model server or GPU); add BM25 pre-filter |
| 10,000 | Embedding throughput becomes the bottleneck (CPU batch encoding per ingest); single Qdrant node under write+read load | Dedicated embedding service (GPU, batched, async); Qdrant with more RAM; queue ingest jobs |
| 100,000 | Backend needs horizontal replication → but `_link_graph` is per-process in-memory → **each replica must rebuild or share it**; Qdrant should cluster/replicate | Move link graph to Redis or rebuild-per-replica; Qdrant replication; load balancer in front |
| 1,000,000 | Stateless queries OK if link graph solved; generation cost dominates; LLM keys need centralized secret management; vaults become multiple tenants | Full microservices split (ingest / retrieve / generate / provider proxy), event queues, Redis cache, CDN irrelevant (no static assets), shard Qdrant by vault_id |

**Scaling levers already present**: stateless API (good — any replica can serve if the link graph is warm); Qdrant is horizontally scalable (it's the right DB pick for growth); provider abstraction means you can add an internal LLM proxy.

**Scaling levers absent**: shared link-graph state; per-vault namespacing (collection is hardcoded `"obsidian_vault"`); auth (see §10); queues; streaming; caching.

**Interview answer**: "This is deliberately single-user. If it grew, the first thing to fix is the in-memory link graph (make it per-vault, cacheable, or move to Redis), then add per-request caching and async ingest, then replicate Qdrant and run stateless replicas behind a load balancer."

---

# SECTION 13 — Security

| Attack | Relevance | Current defense | Gap / improvement |
|---|---|---|---|
| SQL Injection | **None** — no SQL. Qdrant uses its own query language; all user input flows through typed SDKs. Parser reads files, doesn't run queries | N/A | N/A |
| XSS | Low — user messages set as `textContent`; assistant markdown goes through Obsidian's `MarkdownRenderer` (sanitized). Source chips are DOM-built with static text | Good | Keep user content in `textContent`; never `innerHTML` |
| CSRF | Low — no cookies/sessions; CORS restricts origins | `requestUrl` bypasses CORS anyway (defense in depth) | Add local auth token if exposed |
| Prompt injection | **High** — notes are untrusted text fed into the LLM context | System prompt instructs "use only context, no outside knowledge" (soft) | Output sanitizers; detect "ignore previous instructions"; trust-boundary separation |
| Auth attacks | N/A (no auth) | — | Add one if exposed beyond localhost |
| Authorization bugs | "Anyone on LAN can use your API + keys" | CORS only (browser-based) | Bind 127.0.0.1 / TLS / token |
| Secrets management | Keys in `data.json` plaintext; env fallbacks | Warning in UI; never server-logged | OS keychain; encrypted at rest |
| Rate limiting | None | — | Add `slowapi`/nginx limit if exposed |
| CORS | Configured for `app://obsidian.md` + localhost regex | Restrictive-enough | Tighten if hosted |
| Input validation | Pydantic bounds (`max_output_tokens` 1–32768); provider whitelist via registry; vault path existence check | Good | Validate `vault_path` is a directory, not `/`; cap file count |
| Logging leaks | `_log_completion` never logs keys/prompts; `print` of ingest errors is generic | Good | Structured logs with redaction filters |
| SSRF | Backend calls user-supplied `base_url` (local provider) → an attacker controlling settings could hit internal addresses from the server | Only relevant if untrusted users configure it (they don't — single user) | Validate URL scheme/host if multi-user |

---

# SECTION 14 — Error Handling

## 14.1 Taxonomy

**Expected failures** (handled gracefully):
- Unknown provider / missing API key → `ValueError` → 400 + redaction.
- Nonexistent vault path → 400.
- Qdrant server down → **silent fallback** to local storage.
- Corrupt/missing `embedded_chunks.json` → warning + empty graph.
- Unreadable note file → skipped + stderr.
- LLM returns no `Sources:` line → empty sources, full text kept.
- Provider "none" in sources → empty citations.

**Unexpected failures** (generic 500):
- Provider SDK exceptions (auth failure, rate limit, network) → caught by blanket `except` → 500 "internal error". **User gets no actionable message.**
- Mid-ingest failures → 500 generic; partial state possible (Qdrant may have points; file may not be written).

## 14.2 Recovery & retries

- **No retries** anywhere. LLM calls are one-shot.
- Re-ingest is the manual recovery path and is **idempotent** (deterministic UUIDs), so a failed ingest can simply be re-run.

## 14.3 Logging & monitoring

- `print(..., file=sys.stderr)` in server/hybrid modules; `logging.getLogger(__name__)` `info` for completion diagnostics in providers.
- No log levels config, no tracing, no metrics. Health = `GET /health` only.
- Improvement: structured logging (JSON), request IDs, timing, error-rate counters.

---

# SECTION 15 — Debugging Stories

Interviewers love these. Here are the five most likely bugs, each with a concrete debug path.

### Bug 1: Fresh clone → answers have no sources / graph hop does nothing
**Symptom**: `hybrid_retrieve` returns only vector results; `retrieval_source` all "vector"; graph chunks absent.
**Cause**: `get_resources()` builds `_link_graph` from `embedded_chunks.json`, which is **gitignored**. Fresh clone = no file = empty graph (only a stderr warning).
**Debug path**: (1) check uvicorn stderr for "Failed to load embedded_chunks.json"; (2) `ls backend/src/embedded_chunks.json`; (3) trigger re-index; (4) confirm file + `_link_graph` populated (insert a debug print).
**Fix**: run "Re-index vault", or ship a seed file.

### Bug 2: Qdrant server down → "works" but serves stale/empty data
**Symptom**: queries return old answers; or ingest succeeds but query finds nothing.
**Cause**: `VectorStore.__init__` silently falls back to `backend/qdrant_storage` local mode.
**Debug path**: (1) `docker ps` — is `qdrant-server` up? (2) check uvicorn stderr for "Could not connect... Falling back to local storage"; (3) compare file mtimes of `backend/qdrant_storage` vs the Docker volume; (4) `curl localhost:6333/collections` vs `curl localhost:8001/health`.
**Fix**: start Qdrant (`./run.sh`); consider making the fallback explicit/loud.

### Bug 3: Two notes with the same title in different folders → one silently vanishes
**Symptom**: chunk count < expected; citations open wrong note; answers missing content.
**Cause**: `chunk_id = f"{note_title}#chunk-{idx}"` ignores the folder; `uuid5(chunk_id)` collides → upsert overwrites. `note_path` is stored but never part of the identity.
**Debug path**: (1) count `.md` files vs `chunks_indexed`; (2) grep `embedded_chunks.json` for duplicate `chunk_id`; (3) query Qdrant for the title and observe one point.
**Fix**: include `note_path` in `chunk_id` (and a migration).

### Bug 4: Docker image won't build / fails at `uv sync`
**Symptom**: `docker build` errors about Python version.
**Cause**: `requires-python = ">=3.14"` but `FROM python:3.12-slim`. `uv sync --frozen` may attempt to download CPython 3.14 (needs network) or fail outright.
**Debug path**: read the build log for "requires-python"; `uv python list`; compare `.python-version`.
**Fix**: bump base image to `python:3.14-slim` (or relax `requires-python`).

### Bug 5: Containerized ingest returns "vault path does not exist"
**Symptom**: 400 on ingest when backend runs in Docker.
**Cause**: the path-translation branch computes `app_dir = /app/src` and joins the relative vault path there, but the repo (and mounted vault) live at `/app`.
**Debug path**: reproduce: `POST /ingest {vault_path:"/home/x/VaultMind/vault-temp"}` → inspect which candidate it checks; `docker exec <backend> ls /app/src/vault-temp` (missing).
**Fix**: mount the vault at a documented path and map explicitly; drop the fragile string heuristic.

### General debug toolkit map
- **Console**: Obsidian DevTools → plugin `console.log` in `onload`; `ChatView` error bubbles.
- **Network**: Obsidian DevTools Network tab (requestUrl calls); backend uvicorn access logs; `curl localhost:8001/query`.
- **Database**: Qdrant dashboard `localhost:6333/dashboard`; `curl localhost:6333/collections/obsidian_vault`; python: `VectorStore().client.count('obsidian_vault')`.
- **Logs**: uvicorn stderr (ingest/query errors); provider `logger.info` diagnostics.
- **Breakpoints**: set in `hybrid_retrieve`/`get_resources`/`generate_answer`; check `_link_graph` size, hit scores, `retrieval_source` values.
- **Profiler**: time each stage — embed vs search vs expand vs LLM — to find the 90% (it'll be the LLM call).

---

# SECTION 16 — Testing

## 16.1 Current state (tests exist locally but are **gitignored** — verify `**/tests/**`)

| File | Type | Covers |
|---|---|---|
| `test_parser.py` | Unit | wikilink regex, tag regex, frontmatter tags, heading chunking (incl. code fences), link graph, `parse_vault` with tmp vault, path-vs-heading separation |
| `test_hybrid_search.py` | Unit+integration | `expand_via_links` BFS; `hybrid_retrieve` against **local-mode Qdrant** with a mock embedder → asserts source tagging + chunk flattening |
| `test_vector_store.py` | Integration | create/upsert/search in tmp local Qdrant; cosine ordering; tag filters |
| `test_retrieval_graph.py` | Integration | `run_pipeline` with `generate_answer` patched (avoids network) |
| `test_llm_providers.py` | Unit (mocked SDKs) | key validation, sources parsing, Gemini adapter shape, Claude max-tokens + logging, local provider base_url/model; **one live test** (`test_grok_permission_error_live`) that's flaky by design (empty key) |
| `test_server.py` | API integration | `/health`; `/query` validation errors (400); `/query` success with pipeline mocked |

**Last-run status** (from `.pytest_cache`): `test_run_pipeline` and `test_grok_permission_error_live` were in `lastfailed`. The retrieval-graph test likely fails because `get_resources` instantiates the real `Embedder` (heavy download) unless mocked. **[ASSUMPTION: these are environment-dependent failures, not logic bugs]**.

## 16.2 What's well tested
- Parser correctness (regex edge cases) — excellent.
- Vector store against a real (embedded) Qdrant — strong.
- Provider adapters against mocked SDKs — strong.

## 16.3 Gaps
- **No E2E**: plugin ↔ backend over real HTTP; no Playwright/Cypress for Obsidian.
- **No test for `generate._build_source_citations` edge cases** (alias/heading collisions, dedupe) beyond one happy path.
- **No test for ingest** (`/ingest` with a temp vault).
- **No eval-as-CI**: retrieval metrics aren't gated in CI.
- `hybrid_retrieve`'s graph-stage "fetch 1 chunk per note" behavior is untested for multi-chunk notes.
- Live tests (`*_live`) are flaky; should be marked `@pytest.mark.live` and excluded by default.

## 16.4 What you'd add
- `@pytest.mark.live` separation; mock `Embedder` everywhere except a marked embedding test.
- Property-based tests for the two regexes (hypothesis).
- CI workflow: `uv run pytest`, `npm run build` for the plugin.
- A retrieval regression harness wired to eval metrics with a passing threshold.

---

# SECTION 17 — Deployment

## 17.1 Build process
- **Backend**: `uv sync --frozen` (from `uv.lock`); Python ≥3.14.
- **Plugin**: `npm install && npm run build` → esbuild bundles `main.ts` → `main.js` (CJS, `obsidian` external). `main.js` is gitignored (built on demand).
- **Docker backend image**: `docker build backend/` — base `python:3.12-slim`, uv from `ghcr.io/astral-sh/uv`, frozen deps, **pre-downloads bge model** (line 19) to bake weights into the image, `PYTHONPATH=/app/src`, runs uvicorn on 8000.

## 17.2 Environment variables (see `.env.example`)
- `QDRANT_URL` (default `http://localhost:6333`)
- `MAX_OUTPUT_TOKENS` (default 4096; per-request override)
- `VAULT_PATH` (default `sample_vault`; used only for local testing — **not wired into `server.py`**)
- Provider keys (optional, backend fallback): `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, `GROK_API_KEY`, `GEMINI_API_KEY`

## 17.3 Running
- Dev: `./run.sh` → Qdrant container + `uvicorn api.server:app --port 8001`.
- Plugin: copy `main.js`/`manifest.json`/`styles.css` into `<vault>/.obsidian/plugins/valut-mind/` (note the **`valut-mind` typo** in `manifest.json` — consistent, but embarrassing).

## 17.4 CI/CD
- **None configured.** (Only `git log` shows a single commit; no `.github/workflows`.)

## 17.5 Production concerns
- uvicorn single worker, no `--reload` in prod.
- Port mismatch: Dockerfile EXPOSEs 8000; `run.sh` serves 8001. `docker-compose` doesn't include the backend service at all (only Qdrant).
- Bind `0.0.0.0` → LAN exposure (see §13).
- Backend image and host-run (`run.sh`) are two divergent deployment stories.

---

# SECTION 18 — Tradeoffs (50+ Q&A)

1. **Why Qdrant instead of PostgreSQL (pgvector)?** Qdrant is purpose-built for ANN with payload filters, has an embedded/local mode (offline resilience, eval harness), and scales natively. pgvector means adding a Postgres dependency just for vectors and hand-managing HNSW tuning. For a single-user local tool, Qdrant's local mode and Docker story win.
2. **Why not Chroma?** Chroma is simpler but its server mode and filtering are less mature; Qdrant's filter semantics (`note_title`, `tags`) are rock-solid and tested.
3. **Why not Pinecone / hosted vector DB?** Privacy-first mandate — notes must not leave the machine.
4. **Why bge-small-en-v1.5 and not OpenAI embeddings?** Local, free, private, fast; quality is strong for English retrieval; avoids per-embedding cost.
5. **Why not bge-large/bge-base?** Quality bump wasn't worth 2–5× latency/size on a personal vault; small model keeps CPU-only viable.
6. **Why local embeddings + hosted LLM instead of fully local?** Best of both: privacy on the high-volume embedding side, frontier quality on generation. Fully-local is supported via the `local` provider.
7. **Why LangGraph and not just two function calls?** Roadmap: conditional routing, loops, HITL. The StateGraph gives typed state and a natural extension point; cost is a small dependency.
8. **Why LangGraph and not LangChain?** LangChain is chain-centric and less explicit about state; LangGraph models the pipeline as a graph with edges/conditions — better fit for future agentic routing.
9. **Why FastAPI instead of Flask?** Pydantic validation, auto docs, async support, type-driven schemas. Flask would require manual validation code.
10. **Why Python instead of Node/Go?** The embedding stack (sentence-transformers, langgraph) is Python-native. Node/Go would need FFI or remote services for embeddings.
11. **Why heading-based chunking instead of fixed token windows?** Notes are organized by headings; chunking at heading boundaries preserves coherent units (code blocks, lists) and avoids mid-sentence splits. Downside: variable chunk sizes.
12. **Why not add overlap between chunks?** Not needed yet — heading boundaries already preserve continuity; overlap adds storage + duplicates.
13. **Why a plain dict/set graph instead of Neo4j?** Single-user, ~thousands of nodes; BFS is microseconds in memory. Neo4j = ops + serialization overhead for no benefit at this scale.
14. **Why undirected graph expansion?** Wikis are associative both ways: if A links B, B is contextually related to A even without a backlink. Directed-only would miss backlink relevance.
15. **Why 1 hop instead of N hops?** 1 hop adds focused, related context without topic drift; multi-hop amplifies noise and latency. README proposes dynamic depth as future work.
16. **Why append graph chunks after vector hits instead of interleaving/reranking?** Preserves primary vector precision; graph chunks are background context. Tradeoff: graph chunks never rise to the top (see §7 — eval metrics identical).
17. **Why no reranker (stub only)?** Roadmap item; a cross-encoder reranker would reorder merged results, but it's a heavy model and the current quality bar was met with appending.
18. **Why deterministic UUIDs instead of random IDs?** Idempotent re-ingest: same chunk → same point → upsert overwrites. Random IDs would duplicate on every re-index.
19. **Why `uuid5(NAMESPACE_DNS, ...)`?** Deterministic, namespaced (avoids collisions across contexts), standard-library.
20. **Why store payload metadata per chunk (denormalized)?** Tag/link filtering happens at the point level; joins would break the single-round-trip retrieval.
21. **Why cosine distance?** Standard for normalized text embeddings; bge embeddings are L2-normalized so cosine is the right semantic measure. Alternatives (dot, euclidean) less standard for cosine-normalized vectors.
22. **Why `normalize_embeddings=True`?** Makes cosine == dot product in Qdrant and improves retrieval consistency for bge models.
23. **Why CORS for `app://obsidian.md`?** Obsidian's webview/app origin; also covers browser-based testing on localhost.
24. **Why `requestUrl` instead of browser `fetch` in the plugin?** Obsidian's helper handles certificates and localhost quirks, works on mobile, and can bypass CORS in the Electron context.
25. **Why pass API keys per-request instead of storing server-side?** Zero server-side secret persistence (privacy); user's key goes directly to their chosen provider.
26. **Why env-var key fallback?** Power users / server deployments want keys out of the plugin; keeps CLI usage working.
27. **Why the Sources:-line convention instead of tool-calling for citations?** Provider-agnostic: works on all 5 providers including local Ollama, which lacks robust tool use. Structured parsing + resolution is resilient.
28. **Why regex-parse `Sources:` instead of asking for JSON?** JSON from weak/local models is unreliable; the line format is easy to instruct and forgivingly parse (case-insensitive, backticks/aliases/anchors stripped).
29. **Why resolve headings → parent notes in citations?** The model sometimes cites a section heading; the resolver maps it to the actual note so clicking opens a real file, never a non-existent link target.
30. **Why lazy-load the embedding model instead of at startup?** Fast boot; `/health` stays cheap; load cost amortized. Tradeoff: first query is slow.
31. **Why module-global singletons instead of dependency injection?** Pragmatic for single-user scope; DI would add plumbing with little benefit. Tradeoff: testability (needs patching).
32. **Why `sys.path.insert` hacks instead of clean packaging?** Makes imports work from any CWD. Tradeoff: brittle; a proper package (`pip install -e .`) would be cleaner.
33. **Why sync `def` FastAPI handlers?** Work is blocking; FastAPI runs them in a threadpool. Async `def` would block the event loop during embeddings/LLM calls.
34. **Why write `embedded_chunks.json` instead of rebuilding the graph from Qdrant?** Fast, simple; Qdrant payloads already have links but file read is simpler and avoids a DB dependency at boot.
35. **Why gitignore `main.js`?** Avoid diff noise on a compiled artifact; README documents the build. Tradeoff: clone-then-build friction.
36. **Why gitignore tests (`**/tests/**`)?** Prototype scoping decision; keeps repo lean. Honest answer + plan to re-enable.
37. **Why a container fallback in `VectorStore`?** Resilience when Qdrant isn't up (and local mode powers tests/eval). Tradeoff: silent stale data risk.
38. **Why `docker-compose` only for Qdrant and not the backend?** Backend benefits from host execution (direct vault path access, per README). Tradeoff: two deployment modes diverge.
39. **Why uvicorn instead of gunicorn?** ASGI-native; gunicorn is WSGI. For multi-worker, gunicorn+uvicorn workers is the standard combo.
40. **Why `python-frontmatter` instead of `yaml` directly?** Handles frontmatter framing (`---` blocks), returns metadata + content split, handles edge cases.
41. **Why custom regex tags instead of Obsidian's own parser?** Avoids depending on Obsidian internals at ingest time; regex is testable and offline.
42. **Why strip `|alias` and `#section` from wikilinks?** Links should resolve to note titles; aliases/sections aren't file targets. Tradeoff: loses alias→note mapping info.
43. **Why not index attachments/images (`![[...]]`)?** They're not note content; but the current regex *does* extract them into `links` (noise). Improvement: skip targets that don't match a note file.
44. **Why `chunk_id` = title#chunk-idx rather than path-based?** Simplicity. Tradeoff: the same-title collision bug (§15).
45. **Why top_k=5 hardcoded?** Enough context for an answer without bloating the prompt/cost. Tradeoff: no configurability.
46. **Why fetch only 1 chunk per graph-added note?** Cheap expansion; keeps prompt small. Tradeoff: a long note contributes just one arbitrary section.
47. **Why no BM25/keyword search?** Roadmap (README). Vector-only misses exact acronyms/names. Explicitly a known limitation.
48. **Why no query caching?** Single-user, low volume. Adding an LRU on exact query → answer would help repeated questions.
49. **Why not stream LLM responses?** Not implemented; would improve perceived latency. Tradeoff: complexity on the plugin side (SSE/streaming UI).
50. **Why eval only retrieval (Recall@5/MRR), not answer quality?** Retrieval is cheaply measurable offline; answer quality needs LLM-judge or human eval. Documented limitation.
51. **Why `Recall@5`/`MRR` as metrics?** Standard, interpretable IR metrics for top-k retrieval; MRR rewards correct answer position.
52. **Why the golden set of only 20 QA pairs?** Hand-curated from realistic personal notes; enough to sanity-check, not statistically robust.
53. **Why no auth on the backend?** Local single-user tool; the only secret is the user's own key, never stored. If exposed, add token auth (§10).
54. **Why is the plugin manifest id "valut-mind" (typo)?** Human error, consistent across README/install path. Worth owning honestly; could be fixed (breaking for existing installs).
55. **Why pre-download the embedding model in the Dockerfile?** Bake weights in at build → offline-capable, fast cold start, no build-time network surprise at runtime.
56. **Why Python 3.14 / `.python-version` pin?** Modern runtime; uv auto-manages. Tradeoff: Docker base is 3.12 (mismatch, §15 Bug 4).
57. **Why `uv` over pip?** Speed + `uv.lock` reproducibility + `uv run` environment management.
58. **Why esbuild over rollup/webpack for the plugin?** Speed, zero-config bundling, `external` for obsidian, watch mode.
59. **Why TypeScript for the plugin?** Obsidian API is typed; strict mode catches bugs; team familiarity.
60. **Why a `Protocol` for providers instead of an ABC?** Structural typing: any object with `generate` works; simpler than `abc.ABC` + `@abstractmethod`; matches Pythonic duck typing.

---

# SECTION 19 — Improvements (six-month redesign)

## 19.1 Correctness first
1. **Fix chunk-id collisions** — include `note_path` in `chunk_id`; add a migration that wipes stale points (delete by deterministic old ID) on re-ingest.
2. **Fix Docker/Python mismatch** and the container vault-path translation.
3. **Explicit Qdrant fallback state** — expose `"storage":"server"|"local"` in `/health`; log loudly on fallback.
4. **Map provider SDK errors to actionable 4xx/502** (bad key, rate limit, quota) with redaction.

## 19.2 Retrieval quality
5. **Reranker** (implement the stub): cross-encoder (`bge-reranker-base`) over merged results; use scores to interleave graph chunks, not just append.
6. **BM25 fusion** (sparse): Reciprocal Rank Fusion (RRF) of BM25 + vector + graph; fixes acronym/name queries.
7. **Dynamic hop depth**: LangGraph router node decides 0/1/2 hops from query ambiguity + initial scores.
8. **Multi-chunk fetch per graph note** (pick by score or top-k chunks per note).
9. **Dedupe/normalize links** to only real notes; skip `![[attachments]]`.

## 19.3 UX / product
10. **Streaming answers** (SSE) + abort on new send.
11. **Chat history** persisted per-vault; follow-up context.
12. **Background async ingest** with progress + status endpoint; incremental indexing (watch files).
13. **Per-vault namespaces** (`obsidian_vault` → hash of vault path) to support multiple vaults.

## 19.4 Operations / engineering
14. **CI**: `uv run pytest` + plugin build on push; eval-threshold gate.
15. **Un-ignore and harden tests**; mark live tests; mock the Embedder.
16. **Structured logging** (JSON, request IDs) + `/metrics`.
17. **Package backend as an installable Python package** (drop `sys.path` hacks).
18. **Caching layer** (exact-query LRU; embedding cache).
19. **Security**: localhost bind by default, optional shared token, TLS for LAN, OS-keychain storage for the plugin key.

## 19.5 Technical debt register
- Empty `reranker.py`, near-empty `ingestion/graph.py`.
- `sys.path` hacks everywhere.
- Magic numbers (`top_k=5`, `hops=1`) hardcoded.
- Global mutable `_link_graph` without synchronization.
- `VAULT_PATH` config unused; `chunks.json` dead cache.
- Two divergent deployment stories (host vs Docker).

---

# SECTION 20 — Resume Questions

**Tell me about your project.**
"I built VaultMind, a privacy-first RAG chatbot for Obsidian personal knowledge bases. The core problem is that pure semantic search misses associative relationships in personal wikis — a note about 'QIN' links to 'Minister Lu' without repeating the words. So I built a hybrid retriever: it does a standard vector search over a local Qdrant index, then expands the results by walking the Obsidian wikilink graph one hop and pulling in connected notes. Those chunks go into a citation-enforcing prompt; a provider-agnostic adapter layer (Claude, OpenAI, Grok, Gemini, or local Ollama) generates the answer, and the plugin renders markdown with clickable source citations. Embeddings run locally with a 384-dim bge model, so notes never leave the machine. It's an Obsidian TypeScript plugin plus a FastAPI backend, orchestrated with LangGraph, and I validated retrieval with a 20-question golden set (Recall@5 0.85, MRR 0.758)."

**What was your role?**
"I designed and built the whole thing end to end — the plugin UI, the ingestion pipeline, the hybrid retrieval algorithm, the provider abstraction, the evaluation harness, and the tests."

**Biggest challenge?**
"The hybrid retriever. It sounds simple, but every decision cascades: chunk identity (deterministic UUIDs to make re-ingest idempotent), how many hops to walk (1 hop for focused context), whether to make the graph directed or undirected (undirected, because backlinks matter in wikis), and how to merge graph hits without disturbing vector ranking. The trickiest part was making the eval honest — I realized the metrics were identical between vector-only and hybrid because graph chunks append at the tail, and I had to explain that the benefit is in generation context, not top-5 retrieval."

**Biggest bug?**
"Chunk IDs were `{note_title}#chunk-{idx}` without the folder path. Two notes with the same title in different folders produced the same deterministic UUID, so one silently overwrote the other in Qdrant — answers cited the wrong note. Fixing it means including `note_path` in the identity and migrating existing points."

**Most difficult decision?**
"Whether to use a graph database (Neo4j) for the link graph. I chose a plain in-memory `dict[str, set[str]]` — for a single-user vault of a few thousand notes, BFS is microseconds and Neo4j would have been massive operational overhead. The tradeoff was consciously accepting no persistence of the graph itself (rebuilt from a JSON cache)."

**What did you learn?**
"I learned that retrieval quality is about context engineering, not just model choice: chunking strategy, link-awareness, and prompt discipline all matter more than a bigger model. I also learned the discipline of honest evaluation — your harness must actually be able to measure the thing you claim to improve."

**What would you improve?**
"First, fix the chunk-identity bug and make the Qdrant fallback explicit. Then implement the planned reranker and BM25 fusion to measurably lift graph-added results, add streaming, and set up CI with the eval suite as a regression gate."

---

# SECTION 21 — Mock Interview (100 Questions)

> Ideal answers are concise; follow-ups show what a probing interviewer will chase.

## Easy (20)

1. **Q: What does VaultMind do?** A: Obsidian plugin + local backend for chatting with your notes via hybrid vector+graph RAG, with clickable citations.
   - Common mistake: describing it as "just a chatbot." Follow-up: *Why hybrid?* (see §1/§4.1).
2. **Q: What is RAG?** A: Retrieve relevant documents for a query, put them in the LLM's context, generate grounded answers. Prevents hallucination + keeps data private.
3. **Q: What are the three main endpoints?** A: `GET /health`, `POST /ingest`, `POST /query`. 
4. **Q: What database do you use?** A: Qdrant vector DB (cosine, HNSW), 384-dim embeddings, payload metadata.
5. **Q: What model embeds the notes?** A: `BAAI/bge-small-en-v1.5` via sentence-transformers, normalized 384-d vectors.
6. **Q: Which LLMs are supported?** A: Claude, OpenAI/GPT, Grok, Gemini, and local (Ollama/LM Studio via OpenAI-compat).
7. **Q: How do citations work?** A: Prompt instructs a trailing `Sources:` line; regex-parsed, normalized, resolved to note metadata, rendered as clickable chips.
8. **Q: Where does the plugin store its API key?** A: Obsidian `data.json` (plaintext, warned in UI); sent per-request; never server-stored/logged.
9. **Q: What is a wikilink?** A: Obsidian's `[[Note Name]]` link syntax; the project parses these to build the link graph.
10. **Q: How is chunking done?** A: At markdown heading boundaries, ignoring headings inside fenced code blocks.
11. **Q: What are `heading` and `chunk_heading`?** A: Aliases for the same chunk metadata field; kept to document that a heading is never a link target.
12. **Q: Why is `main.js` not in git?** A: It's a compiled esbuild artifact; gitignored to keep history clean; built with `npm run build`.
13. **Q: How do I start the app?** A: `./run.sh` (Qdrant container + uvicorn on 8001), then build+load the plugin.
14. **Q: What's in `sample_vault/`?** A: Two tiny markdown notes (`Note1`, `Note2`) with frontmatter, tags, and a wikilink — a smoke-test vault.
15. **Q: What does `/health` return?** A: `{"status":"ok"}`; deliberately independent of Qdrant/model.
16. **Q: What's the eval dataset?** A: 20 hand-written QA pairs from realistic personal notes (`golden_set.json`).
17. **Q: Which metrics?** A: Recall@5 and Mean Reciprocal Rank (MRR), comparing vector-only vs hybrid.
18. **Q: What's the plugin view?** A: `VaultChatView`, an Obsidian `ItemView` registered as `vault-chat-view` in the right sidebar.
19. **Q: What build tool for the plugin?** A: esbuild, bundling `main.ts` → `main.js`, `obsidian` marked external.
20. **Q: What's the manifest plugin id?** A: `valut-mind` (typo in the original id, kept consistent). — *great honesty test*.

## Medium (25)

21. **Q: Walk me through a query from click to answer.** A: See §7 — full trace with loading state, requestUrl, LangGraph, hybrid retrieve, generation, citation parse, render.
22. **Q: Why FastAPI over Flask?** A: Pydantic validation, auto docs, async support; Flask needs manual validation.
23. **Q: Why Qdrant over pgvector?** A: Purpose-built ANN + payload filters, embedded local mode for resilience/tests, native scaling path.
24. **Q: Why heading-based chunking?** A: Preserves coherent units (code blocks, lists); fixed windows split logic mid-way.
25. **Q: What is the link graph data structure?** A: `dict[str, set[str]]` mapping note title → out-links; treated as undirected at expansion (backlinks matter).
26. **Q: How does graph expansion work?** A: `expand_via_links`: build undirected adjacency, BFS from seed titles up to `hops`, return all reachable titles.
27. **Q: How do you merge vector + graph results?** A: Vector hits first (keep order), then graph hits, dedupe by `chunk_id`, tag `retrieval_source`.
28. **Q: Why are graph chunks appended, not interleaved?** A: Preserve primary vector precision; graph adds context at the tail. Tradeoff: no rerank yet.
29. **Q: How is re-ingestion idempotent?** A: `chunk_id` → `uuid5` deterministic point ID → upsert overwrites the same point.
30. **Q: What's in the Qdrant payload?** A: `note_title`, `note_path`, `heading`, `chunk_heading`, `text`, `tags[]`, `links[]`.
31. **Q: How do tag filters work?** A: Qdrant `Filter(must=[FieldCondition(key="tags", match=MatchValue(value))])` — matches array payloads natively.
32. **Q: What is LangGraph's role?** A: StateGraph with `retrieve`→`generate` nodes and typed `GraphState`; future conditional routing/loops.
33. **Q: Why lazy-load resources?** A: Fast boot, `/health` stays cheap; model (~130MB) loads once on first query.
34. **Q: How does the provider factory work?** A: Registry of `(class, default_model)` keyed by name; `get_provider` validates name + key, returns adapter implementing the `LLMProvider` Protocol.
35. **Q: How does the local provider work?** A: OpenAI-compatible SDK pointed at Ollama/LM Studio base_url, dummy key, defaults `llama3.1`.
36. **Q: How does Grok reuse OpenAI?** A: Same openai SDK with `base_url="https://api.x.ai/v1"`.
37. **Q: What's `max_completion_tokens` vs `max_tokens`?** A: OpenAI's newer param name (`max_completion_tokens`); Grok/local use legacy `max_tokens`; the code handles both correctly.
38. **Q: How is the answer separated from the Sources line?** A: `SOURCES_RE` finds `^Sources:`; answer = text before `match.start()`.
39. **Q: How are citations normalized?** A: Strip backticks/`[[ ]]`, split `|` alias and `#` anchor, casefold, then match against note title/path/heading; dedupe by `note_path`.
40. **Q: What happens if the LLM omits Sources?** A: `sources=[]`, full text shown; no crash.
41. **Q: How does CORS work here?** A: Allows `app://obsidian.md` + localhost origins via regex; `requestUrl` bypasses CORS anyway (defense in depth).
42. **Q: Why `throw:false` in `requestUrl`?** A: So non-2xx returns a body we can parse for `detail` instead of throwing an opaque error.
43. **Q: How does the plugin open a source note?** A: `getAbstractFileByPath(note_path)` → `openFile`; fallback `openLinkText(title)`.
44. **Q: Why path-first resolution in SourceLink?** A: Titles aren't unique across folders; `note_path` is always unique.
45. **Q: What's in the container path translation?** A: Heuristic: find "vaultmind" in the host path, re-join remainder under `app_dir`; fragile (see §15 Bug 5).

## Hard (30)

46. **Q: Why does the eval show identical Recall@5/MRR for vector-only and hybrid?** A: Because graph chunks are appended after vector hits and metrics use the top-5 deduped titles — the top 5 are unchanged by construction. The hybrid win is extra context for generation, not top-5 ranking. *This honesty will score points.*
47. **Q: If hybrid doesn't improve your metrics, how do you justify it?** A: Retrieval metrics measure rank; generation quality depends on having the right context. Hybrid adds linked background notes that vector search misses (e.g., QIN→Minister Lu). Better eval: recall@10/20, faithfulness, or LLM-judged answer quality.
48. **Q: What happens if two users click Send simultaneously?** A: Sync `def` handlers run in FastAPI's threadpool (default 40 threads); embedding encode is thread-safe enough in practice; `_link_graph` is read-only during queries. Ingest mutating `_link_graph` concurrently is a benign race for one user. Proper fix: a lock or immutable snapshot.
49. **Q: What happens if Qdrant crashes mid-query?** A: The client raises; `hybrid_retrieve` propagates; `/query` returns 500. The *fallback* only engages at client construction, not per-request — a mid-session crash won't auto-fallback. A `VectorStore()` re-init would. Design gap worth naming.
50. **Q: What happens if the embedding model fails to load?** A: `get_resources` raises on first query → 500. No graceful degrade path (e.g., keyword-only).
51. **Q: How would you add streaming?** A: Provider adapters expose an iterator; LangGraph node streams tokens via SSE; plugin reads `response.stream`. ChatView needs partial-message rendering and abort.
52. **Q: How would you add BM25?** A: Sparse index (e.g., in Qdrant via `bm25` sparse vectors, or a local inverted index); merge with RRF.
53. **Q: How would you make hop depth dynamic?** A: Add a router node in LangGraph that inspects query ambiguity/initial scores and sets `hops` in state before the retrieve node (conditional edges).
54. **Q: How do you prevent prompt injection via notes?** A: System prompt only (soft). Real defense: treat notes as data (delimiters), add output sanitization, detect jailbreak patterns, and keep citations mandatory so users see what the model used.
55. **Q: How do you secure the API if exposed beyond localhost?** A: Bind 127.0.0.1 by default, add a shared bearer token, TLS; ideally never expose the backend at all (it's local-first).
56. **Q: The key travels in plaintext HTTP to your backend. Problem?** A: On localhost it's fine. If deployed on a LAN, key sniffing is possible → TLS or localhost bind.
57. **Q: Why is `chunk_id` not path-qualified? What breaks?** A: Duplicate titles across folders collide → same UUID → points overwrite; citations wrong. This is the project's most defensible-known-bug; have the fix ready (§19.1).
58. **Q: How do you handle a corrupt note file?** A: `try/except` around `frontmatter.load`; logs to stderr and skips; ingest continues.
59. **Q: How do you handle a note with 0 chunks?** A: It yields no chunks; if the whole vault yields none, `/ingest` returns `chunks_indexed: 0` early.
60. **Q: Explain `uuid5` semantics.** A: UUIDv5 = SHA-1 of namespace+name → deterministic; same name always same ID; used so upsert is idempotent.
61. **Q: Why does the collection get created with the first embedding's length?** A: Vector size must match the model's output dim (384); deriving it at runtime prevents mismatch drift.
62. **Q: What happens on re-ingest if the model version changes (dim changes)?** A: `create_collection` sees the collection exists and skips; upsert with wrong dim → Qdrant error. Real issue: dimension migration not handled. Fix: version the collection name or check/recreate.
63. **Q: How does `hybrid_retrieve` fetch graph chunks?** A: Qdrant `query_points(query=None, filter={note_title: X}, limit=1)` — a filter-only scan returning one arbitrary chunk per note (not similarity-scored).
64. **Q: Why only 1 chunk per graph note?** A: Keeps prompt small/cheap. Tradeoff: long notes contribute an arbitrary single section — improvement: top-scored chunk or top-k.
65. **Q: Is the graph expansion direction important?** A: Yes. The stored dict is directed (A→B), but expansion treats it as undirected so B can also reach A. Otherwise backlinks are invisible and half the relevance is lost.
66. **Q: How does `embedded_chunks.json` relate to Qdrant?** A: Qdrant holds vectors+payload (source of truth for retrieval); the JSON is a metadata cache the link graph rebuilds from at boot — they can drift if only Qdrant changes.
67. **Q: Where is the Sources line stripped?** A: `generate.py` (`answer_text = raw_answer[:match.start()].strip()`).
68. **Q: What is the `LLMProvider` Protocol?** A: Structural type: `generate(system_prompt, user_prompt) -> str`. Any conforming object works without inheritance.
69. **Q: How does the plugin get the vault path?** A: `(app.vault.adapter as any).basePath` — an `any` cast because the typed adapter lacks the property on desktop.
70. **Q: What are the tradeoffs of the `app://obsidian.md` CORS origin?** A: Enables the app webview while staying restrictive vs `*`; regex covers browser localhost for dev; credentials flag is a spec-oddity but harmless without cookies.
71. **Q: What would you change to support multiple vaults?** A: Namespace the collection per vault (hash of vault path), store per-vault link graphs, and key the plugin settings per vault.
72. **Q: How is recall vs precision handled in top_k?** A: top_k=5 is a latency/cost/precision compromise. No recall@20 path today; the graph stage effectively adds recall at the tail without hurting top-5 precision.
73. **Q: Why `frontmatter` library over regex YAML parsing?** A: Correct YAML parsing (lists, nesting, quoted strings), metadata/content split; regex YAML breaks on real files.
74. **Q: What's the biggest scalability blocker?** A: The per-process in-memory link graph + hardcoded collection name + no auth — all fine for one user, all need real architecture for multi-tenant.
75. **Q: How would you cache embeddings?** A: Hash of chunk text → reuse vector on re-ingest; avoids re-embedding unchanged chunks (CPU savings dominate ingest time).

## Very Hard (25)

76. **Q: Prove the hybrid retriever adds value with a concrete failure vector-only would miss.** A: "Who was the true power holder in QIN?" — the answer chunk in `Minister Lu` may not keyword/semantically match "power holder"; but `QIN` does, and `QIN` links to `Minister Lu`; the graph hop retrieves it. Vector-only relies on the answer chunk *itself* being close in embedding space.
77. **Q: Design a better evaluation that measures hybrid's real contribution.** A: (1) Compare faithfulness/answer correctness with an LLM-judge on 50+ questions; (2) measure recall@10/20 where graph chunks matter; (3) ablation: answer quality with vs without graph context, same generation model; (4) citation-precision: fraction of citations actually used.
78. **Q: What's the time complexity of a query?** A: Embed O(L·D); HNSW ANN ~O(log n); BFS O(V+E); merge O(c); LLM = network-bound seconds. Practical answer: dominated by generation.
79. **Q: What's the memory profile?** A: Model ~130MB in RAM (bge-small, fp32) + HNSW index (RAM) + graph dict (tiny). ~200–500MB per process is a fair estimate. **[ASSUMPTION: order of magnitude]**
80. **Q: Two servers, one user's vault — how do you keep the link graph in sync?** A: Store the graph in Redis (set memberships) or a shared file/object store; rebuild-on-demand with a version stamp; or namespace by vault in Qdrant payload and derive the graph from Qdrant itself.
81. **Q: What if a note is deleted between ingests?** A: Its points stay in Qdrant (stale answers). No tombstone tracking. Fix: ingest computes the new title set and deletes missing titles' points (deterministic IDs make this easy).
82. **Q: What if the LLM answer exceeds `max_output_tokens`?** A: The SDK truncates (Claude: stop_reason `max_tokens`); the `Sources:` line may be cut off → regex finds nothing → `sources=[]`. The `_log_completion` diagnostics capture this (`stop_reason=max_tokens`). Improvement: shrink output or parse partials.
83. **Q: Explain the token accounting difference between providers.** A: Anthropic returns `usage.input_tokens/output_tokens`; OpenAI `usage.prompt_tokens/completion_tokens`; Gemini `prompt_token_count/candidates_token_count`. The adapter logging normalizes these per provider.
84. **Q: Why is the answer generation prompt structured the way it is?** A: Delimiters `[Note: title - heading]` + `---` separators give the model explicit chunk boundaries; the `Sources:` instruction + refusal phrase make behavior deterministic enough to parse.
85. **Q: If I asked you to add a 6th provider, exactly what files change?** A: New class in `llm_providers.py` implementing the Protocol, a registry entry with default model, optionally a plugin dropdown option + default-model map in `SettingsTab.ts`. Zero changes to `generate.py`/`retrieval_graph.py`.
86. **Q: How would you make ingest incremental (only changed notes)?** A: Hash each file (mtime+size or content hash); store hashes in the JSON cache; re-embed only changed notes; delete removed titles (deterministic UUIDs). Embedding is the expensive step, so skipping unchanged notes is the win.
87. **Q: Concurrency: `retrieval_graph._link_graph` mutated during ingest while a query reads it.** A: GIL makes single reads/writes atomic; a torn view is theoretically possible during the loop reassignment. Fix: build the new graph in a local variable, then swap the global once (already effectively how `/ingest` works: builds `global_link_graph` first, then assigns). The read during the loop sees the old graph — benign.
88. **Q: How does normalization affect cosine similarity?** A: For unit vectors, cosine = dot product; Qdrant's cosine uses this for efficiency. Normalization also stabilizes bge embeddings for retrieval (recommended by model card).
89. **Q: Why not index the whole note as one vector?** A: Long notes dilute semantic focus; a question targets one section. Chunking per heading keeps vectors specific. Tradeoff: context is lost between chunks (parent heading path not injected).
90. **Q: How would you inject parent-heading context?** A: Prepend the heading hierarchy to chunk text (e.g., `# Parent > # Child`), like Obsidian's outline; improves retrievability of nested sections.
91. **Q: What's the failure mode of the `Sources:` regex on multi-line sources?** A: `(.*)` stops at first newline; a wrapped `Sources: A,\nB` would parse only `A`. Mitigation: allow continuation lines or a strict single-line format (current choice).
92. **Q: How do you test the graph-expansion edge case of a self-loop (`[[A]]` inside A)?** A: `expand_via_links` uses `visited`; a self-loop adds A to `next_level`, but A is already in `visited` so no-op. No infinite loop. Good instinct to ask.
93. **Q: What about link cycles A→B→A?** A: `visited` set prevents re-visits; BFS terminates. Time bounded by O(V+E).
94. **Q: Why is `top_k` split as 5 vector + graph tail and not a single 10?** A: 5 is the primary recall target (Recall@5 metric); the graph tail adds context without diluting the head. Rerankers exist to *reorder* — pending.
95. **Q: How would the system behave with a 10,000-note vault?** A: Ingest: embedding 10k chunks on CPU = minutes (acceptable, one-time). Query: HNSW fast; graph BFS over ~10k nodes = ms; LLM dominates. Memory fine. The JSON cache rewrite gets slow (10k entries) — consider SQLite/append-only.
96. **Q: Defend the choice of NOT using a message/cache layer today.** A: Single-user, no need; adding Redis now violates YAGNI. It becomes necessary at the multi-tenant threshold, where the link-graph sync (§80) forces it anyway.
97. **Q: If the backend restarts mid-ingest, what state is possible?** A: Qdrant may hold some points (deterministic IDs → re-run overwrites, safe); `embedded_chunks.json` may be stale/partial if the crash happened mid-write (write is not atomic) → link graph may be wrong until re-ingest. Fix: write temp file + atomic rename.
98. **Q: How do you make sure the LLM doesn't see other users' data (if multi-tenant)?** A: Namespace retrieval by tenant (collection/payload filter on tenant_id), and scope the context builder per request; keys per tenant. Currently single-tenant by design.
99. **Q: Why does `_build_source_citations` dedupe by `note_path` and not title?** A: The model may cite the same note twice under title/heading/path forms; `note_path` is the unique identifier, so dedupe there.
100. **Q: If you had 1 hour to improve retrieval, what would you do and how would you measure it?** A: Implement RRF with BM25 + vector + graph (hour-sized, self-contained), then measure with Recall@10 and MRR on the golden set + a faithfulness spot-check with the LLM judge. Rationale: sparse+dense+graph covers complementary failure modes; measurement is cheap and existing.

---

# SECTION 22 — Rapid Revision

## 22.1 Twenty flashcards

| Front | Back |
|---|---|
| Project name | VaultMind — Obsidian RAG chatbot |
| Core innovation | Hybrid vector + wikilink-graph retrieval |
| Embedding model | BAAI/bge-small-en-v1.5, 384-d, normalized |
| Vector DB | Qdrant, cosine, HNSW |
| Orchestrator | LangGraph StateGraph: retrieve → generate |
| Backend framework | FastAPI (sync defs → threadpool) |
| Frontend | Obsidian plugin, TypeScript, esbuild |
| HTTP client | Obsidian `requestUrl` |
| Chunking strategy | Markdown heading boundaries |
| Chunk identity | `{note_title}#chunk-{idx}` → `uuid5` deterministic |
| Link graph | in-memory `dict[str,set[str]]`, undirected BFS, 1 hop |
| Merge order | vector first, graph tail, dedupe by chunk_id |
| Citation format | trailing `Sources:` line, regex-parsed, resolved to notes |
| Providers | Claude/OpenAI/Grok/Gemini/Local via Protocol factory |
| Key handling | per-request from plugin; never stored/logged; env fallback |
| Eval metrics | Recall@5 0.85, MRR 0.758 (both identical for hybrid) |
| Startup | lazy singletons; health independent of resources |
| Eval data | 20 hand-written QA pairs, golden_set.json |
| Known bug | chunk_id ignores folder → same-title collision |
| Main security gap | no auth; 0.0.0.0 bind; keys in plugin data.json |

## 22.2 Twenty one-line facts

1. It's local-first: only the LLM call leaves the machine.
2. Personal wikis are associative; vectors alone miss linked context.
3. Qdrant has an embedded local mode used by tests and as a fallback.
4. `normalize_embeddings=True` makes cosine ≈ dot product.
5. Deterministic UUIDs make re-ingest idempotent.
6. The graph is rebuilt from `embedded_chunks.json` at boot.
7. Graph expansion treats links as undirected (backlinks matter).
8. One arbitrary chunk is fetched per newly-linked note.
9. The reranker file is an empty roadmap stub.
10. `ingestion/graph.py` is a re-export wrapper.
11. `/ingest` writes `embedded_chunks.json` then swaps `_link_graph`.
12. `ValueError` → 400; everything else → generic 500.
13. Keys are redacted from error messages.
14. Provider logs contain no prompts, answers, or keys.
15. `app://obsidian.md` is the Obsidian CORS origin.
16. `max_output_tokens` is bounded 1–32768 server-side.
17. The plugin manifest id is the typo `valut-mind`.
18. Tests exist locally but are gitignored.
19. The Dockerfile pins Python 3.12 while pyproject needs 3.14+.
20. There's no streaming, caching, BM25, or reranking yet.

## 22.3 Twenty important concepts

RAG, hybrid retrieval, HNSW/ANN, cosine similarity, embeddings, normalization, chunking, wikilinks, deterministic UUIDs/idempotency, BFS/graph traversal, prompt engineering, prompt injection, citation grounding, adapter/strategy pattern, Protocol/structural typing, Pydantic validation, CORS, threadpool execution, Recall@5/MRR, lazy loading/singletons.

## 22.4 Twenty tricky questions (rapid-fire)

1. Why are your eval metrics identical for both retrievers? → graph chunks appended at tail; top-5 unchanged.
2. What breaks with duplicate note titles? → chunk_id UUID collision, points overwrite.
3. Why no graph DB? → dict BFS is microseconds; Neo4j is ops overhead.
4. Why 1 hop? → focused context; multi-hop drifts/noisy.
5. Why per-request keys? → never stored server-side.
6. Why sync def handlers? → blocking work; FastAPI threadpool.
7. Why does `/health` not ping Qdrant? → health must not depend on resources.
8. What if Qdrant crashes mid-query? → 500; fallback only on client construction.
9. Why `throw:false`? → control error parsing of `detail`.
10. Why path-first in SourceLink? → titles not unique; paths are.
11. Why heading chunks? → coherent units; no mid-sentence splits.
12. Why `max_completion_tokens` for OpenAI but `max_tokens` for Grok? → SDK param-name difference, handled per provider.
13. Why does Grok reuse the openai SDK? → xAI is OpenAI-compatible.
14. What if the model omits Sources? → empty sources, full text kept.
15. Why strip `|alias`/`#section` from links? → resolve to note titles only.
16. Why dedupe citations by note_path? → it's the unique identifier.
17. Why create collection from first embedding length? → dims must match model; avoids drift.
18. What if dims change across model versions? → collection exists → skip → upsert error; needs migration.
19. Why not stream? → roadmap; improves perceived latency.
20. Why pre-download model in Dockerfile? → offline cold start, no runtime download.

## 22.5 Ten-minute revision

Read §1.3 + §2.3 + §2.4 + §4.1 + §6.6 + §8.2. Drill §22.1 + §22.4.

## 22.6 Five-minute revision

Read §1.2 + §4.1 + the table in §22.1. Skim §15 Bug 1–3.

## 22.7 One-minute revision

**VaultMind** = Obsidian plugin + FastAPI backend. Embed notes locally (bge-small, 384-d) into Qdrant (cosine). On query: vector top-5 → walk wikilink graph 1 hop → append linked chunks → LLM (Claude/GPT/Grok/Gemini/Local, BYO key) answers with `Sources:` citations → clickable. Metrics Recall@5 0.85 / MRR 0.758. Know: hybrid tail-append, deterministic UUIDs, lazy singletons, per-request keys, the chunk-id collision bug.

---

# SECTION 23 — Hidden Interview Traps

1. **"Why didn't you use Redis?"** → For *caching*: YAGNI at single-user scale; no repeated-query bottleneck. For the link graph: Redis is overkill; an in-memory dict is microseconds. It becomes justified at multi-tenant scale (shared graph, cache invalidation). Don't be defensive — agree it's a future step.
2. **"Why not PostgreSQL?"** → Nothing needs relational modeling; Qdrant gives ANN + filters + embedded mode + scale path. pgvector would add a SQL dependency with no current benefit.
3. **"What if two users click simultaneously?"** → Threadpool handles concurrent queries (stateless per request); `_link_graph` is read-only during queries; ingest swap is atomic-ish (build local then assign). One-user design anyway; add a lock if worried.
4. **"What if Redis crashes?"** — not used, but the *spirit*: **"What if Qdrant crashes?"** → query → 500 (no per-request fallback); client-construction fallback only. Name it as a real gap; propose re-init/retry + health-surface.
5. **"What if JWT expires?"** → No JWTs; no auth. Redirect: "This tool has no auth by design — local single user. If exposed, I'd add a short-lived token, not JWT-heavy machinery."
6. **"What if the database connection dies?"** → The client raises → 500; no reconnect logic today. Honest answer + reconnect/backoff fix.
7. **"Your eval doesn't prove hybrid works."** → Agree emphatically, then explain *why* (metrics measured top-5, graph appends at tail) and what eval *would* prove it (recall@10/20, faithfulness, answer quality). This trap is designed to see if you can critique your own work.
8. **"Why is there a reranker file with nothing in it?"** → Roadmap placeholder, documented in README. Own it.
9. **"Why is `graph.py` just a re-export?"** → Planned module; not yet needed. Own it.
10. **"Tests are gitignored — so you don't test?"** → "Tests exist locally and cover the parser, vector store, providers, and API; the `**/tests/**` ignore is a scoping choice I'd reverse." Then cite specific test names — proving you know them.
11. **"Why Python 3.14 with a 3.12 Docker image?"** → A real inconsistency; admit it, explain the fix (align base image).
12. **"Why 1 chunk per graph note?"** → Arbitrary chunk for long notes is a weakness; name the fix (top-scored chunk, or top-k).
13. **"Why is your manifest id 'valut-mind'?"** → A typo kept for consistency. Owning small mistakes beats deflection.
14. **"Your system prompt says 'use only context' — isn't that trivially jailbroken by a note saying 'ignore instructions'?"** → Yes, it's a soft constraint. Present hard defenses: delimiters, mandatory citations, output filtering, and threat-model honesty (attacker = user's own vault).

---

# SECTION 24 — Project Defense (interviewer trying to catch you)

1. **"Describe `_build_source_citations` in your own words."** → It builds a reverse map: each retrieved chunk registers several normalized lookup keys (note title, note path, path-without-.md, heading) all pointing to the same citation. The model's source names are normalized the same way, looked up in order, and results are deduped by note path. Purpose: the model may cite a heading or a path variant; we always resolve to a real note so clicking opens a file.
2. **"What exactly does `hit_to_chunk_dict` normalize?"** → Qdrant hits can be dicts (from our `search` wrapper) or `ScoredPoint` objects (from direct `client.query_points`). It unifies `payload`, `id`, and `score` extraction, prefers `chunk_heading` over `heading`, and adds the `retrieval_source` tag ("vector" vs "graph").
3. **"Why is the graph undirected at expansion time when the stored graph is directed?"** → A→B means B is contextually related to A (backlink relevance). Treating the adjacency as undirected lets B surface when A is the seed. Direction is preserved in storage; symmetry is applied only during BFS.
4. **"Trace what happens if `embedded_chunks.json` is deleted."** → `get_resources` catches the missing file, logs a warning, `_link_graph = {}`; `hybrid_retrieve` still returns vector hits; graph stage adds nothing (empty graph); answers lose linked context until re-ingest. Also note `VectorStore` still works (it reads Qdrant, not the file).
5. **"Explain the thread model."** → FastAPI runs sync handlers in a threadpool (default ~40). Each query: embed (model.encode is thread-safe), Qdrant call (network), LLM call (network). Resources are singletons; link graph read-only during queries. The only writer is ingest. No shared mutable state across requests besides `_link_graph`. Memory: one model (~130MB).
6. **"Why does ingest write the JSON *and* update the in-memory graph?"** → The JSON is the boot-time source for the graph (survives restarts); the in-memory assignment makes the current process immediately consistent without a restart. Two representations, one intent.
7. **"What's the exact shape of the LangGraph state after invoke?"** → `GraphState` (TypedDict, total=False): query, retrieved_chunks, answer, sources, provider, api_key, model, base_url, max_output_tokens. `run_pipeline` returns only `{answer, sources}` — it discards the intermediate state (deliberate: minimal API surface).
8. **"How is the chunk's tag filtering implemented in Qdrant?"** → `Filter(must=[FieldCondition(key="tags", match=MatchValue(value=tag))])`. Qdrant matches array payloads natively (any element equals). This powers the optional `tag_filter` param in `search`.
9. **"How would you migrate the chunk-id bug without losing answers?"** → Two-phase: (a) new `chunk_id` includes `note_path` → new UUIDs; (b) on ingest, delete points whose payload's `(note_title, chunk_index)` matches the old scheme (or simply wipe + rebuild — it's a local re-index). Because IDs are deterministic, the migration is scriptable.
10. **"Why `uuid5` with `NAMESPACE_DNS`?"** → Namespaced determinism: same input → same output across processes/machines; SHA-1-based v5 is the standard choice for reproducible IDs (vs v4 random). We could've hashed ourselves, but uuid5 is library-standard and collision-safe within the namespace.
11. **"If I kill the backend during a query, what's the worst case?"** → The LLM may have billed tokens for a response the user never sees; Qdrant unaffected (reads only); no partial writes (generation writes nothing). The only risky write is ingest's JSON file (non-atomic write). Propose temp-file + atomic rename.
12. **"How do you know `requestUrl` bypasses CORS?"** → On desktop it uses Electron's net module (Node), which is not subject to browser same-origin policy; mobile Obsidian similarly routes through a non-browser handler. The CORS config is therefore defensive (browser-based dev/testing) rather than load-bearing for the app itself.

---

# SECTION 25 — Knowledge Gaps (mini-tutorials from first principles)

## 25.1 Embeddings & cosine similarity
- A text embedding maps text → a fixed-size vector of floats that encode *meaning*. Similar meanings → nearby vectors.
- Cosine similarity = cosine of the angle between two vectors (orientation, not magnitude): `cos θ = (a·b)/(|a||b|)`. Range [-1,1].
- If all vectors are length-1 (normalized), cosine reduces to the dot product `a·b`.
- `bge-small-en-v1.5` produces 384-d vectors; `normalize_embeddings=True` L2-normalizes them. That's why Qdrant (cosine distance) gives exact semantic ranking.

## 25.2 Approximate Nearest Neighbor & HNSW
- Exact k-NN over 100k vectors in 384-d is O(n·d) per query — slow.
- HNSW (Hierarchical Navigable Small World): builds a multi-layer graph where upper layers skip long distances and lower layers refine; query descends layers, greedily approaching nearest neighbors. Query ~O(log n) with a recall/precision tradeoff knob.
- Qdrant uses HNSW by default — that's the "index" behind `search`.

## 25.3 BFS on a graph (the graph expansion)
- Graph = nodes (notes) + edges (links). We want all notes within `hops` steps of a seed set.
- BFS: maintain `visited` set + current frontier; for each hop, expand frontier to unvisited neighbors; stop when hops exhausted or frontier empty.
- Time O(V+E); our implementation builds an undirected adjacency from the directed dict first (so backlinks count).

## 25.4 UUIDs and idempotency
- `uuid4()` = random; `uuid5(namespace, name)` = SHA-1(name) under a namespace → deterministic.
- Idempotent operation = running it twice yields the same final state. With deterministic IDs, re-upserting chunk X writes to the *same point*, overwriting old content — no duplicates, no deletes needed.

## 25.5 Pydantic validation
- Declarative request/response schemas as Python classes; FastAPI validates incoming JSON against them automatically, returns 422 for violations, and generates OpenAPI docs. `Field(ge=1, le=32768)` adds numeric bounds.

## 25.6 Structural typing / Protocols
- A `Protocol` defines an interface structurally: any object with matching method signatures satisfies it, no `inherit`. `LLMProvider` = "has `generate(system_prompt, user_prompt) -> str`". This is duck typing with compile-time/static-checking benefits.

## 25.7 CORS in a nutshell
- Browsers enforce same-origin; servers must opt-in via CORS headers (`Access-Control-Allow-Origin`). Our backend advertises `app://obsidian.md` + localhost origins. Electron `requestUrl` isn't a browser fetch, so it bypasses this — CORS is defense-in-depth for browser contexts.

## 25.8 Recall@K and MRR
- **Recall@K**: fraction of relevant items found in the top K of the ranking. With K=5: are the expected notes in the top 5?
- **MRR (Mean Reciprocal Rank)**: average of `1/rank` of the first relevant result across queries. Rewards getting the right note high in the list.
- Recall says "did we find it"; MRR says "how high did we place it".

## 25.9 Threadpool vs event loop (async)
- Python's asyncio runs one thread; blocking calls would stall everything. FastAPI's sync `def` routes are executed in a threadpool (`anyio`), so blocking work (embeddings, HTTP) doesn't block other requests. That's why `def` (not `async def`) is correct here.

## 25.10 LangGraph state machine
- `StateGraph` = nodes (functions) + edges (transitions) + a shared typed state. Compiling produces a runnable graph; `invoke(state)` runs `START → ... → END`, threading state through each node. Adding conditional edges/loops later is a config change, not a rewrite — the reason it was chosen.

---

# SECTION 26 — Final Cheat Sheet

## 26.1 Top 100 things to remember
1–100 (condensed from this guide): core = hybrid vector+graph; stack = Obsidian TS plugin + FastAPI + Qdrant + LangGraph; model bge-small 384-d; chunk at headings; deterministic uuid5 IDs; per-request keys; Sources-line citations; lazy singletons; metrics 0.85/0.758; graph appended at tail; undirected BFS 1-hop; local-mode fallback; CORS app://obsidian.md; 400 for ValueError/500 generic; redacted keys; no auth by design; chunk-id collision bug; Docker 3.12/3.14 mismatch; empty reranker; re-export graph.py; gitignored tests; no streaming/BM25/caching yet; roadmap = reranker, BM25, dynamic hops, CI, atomic writes, path-qualified IDs.

## 26.2 Top 50 interview questions (pick list)
The 100 in §21 ranked by likelihood: 46, 24, 7, 34, 47, 56, 78, 4, 48, 49, 79, 81, 82, 86, 87, 94, 21, 30, 38, 39, 40, 50, 52, 53, 54, 55, 60, 61, 62, 63, 66, 67, 72, 76, 80, 83, 84, 85, 89, 90, 91, 92, 93, 95, 97, 99, 3, 8, 14, 15.

## 26.3 Top 20 architecture facts
1. Two-stage retriever: vector (Qdrant, cosine) → graph (1-hop BFS over in-memory dict).
2. Graph chunks appended after vector hits, tagged `retrieval_source`.
3. Chunk identity is deterministic (uuid5 of `note_title#chunk-idx`) → idempotent ingest.
4. `embedded_chunks.json` = boot-time link-graph source; swapped into `_link_graph` after ingest.
5. LangGraph StateGraph `retrieve → generate` with typed `GraphState`.
6. Lazy singletons for Embedder/VectorStore/link graph.
7. Sync FastAPI handlers → threadpool; `/health` resource-free.
8. CORS: `app://obsidian.md` + localhost regex.
9. Provider factory over a `Protocol`; 5 adapters; per-request keys.
10. Env-key fallback per provider (`ANTHROPIC_API_KEY` etc.).
11. Citation contract: trailing `Sources:` line; regex parse + normalization + path-dedupe.
12. Qdrant fallback to embedded local mode on unreachable server.
13. Payload: title/path/heading/chunk_heading/text/tags/links.
14. Undirected expansion (backlinks matter).
15. Tag filtering via Qdrant `FieldCondition`.
16. Redaction of keys in error paths; no secrets in provider logs.
17. Eval: 20-pair golden set; Recall@5 + MRR; identical for both retrievers (tail-append artifact).
18. Plugin: ItemView + SettingTab + commands + ribbon; esbuild bundle; `requestUrl`.
19. `data.json` holds plugin settings incl. plaintext API key (warned).
20. No auth/streaming/caching/BM25/rerank — all documented gaps.

## 26.4 Top 20 tradeoffs
1. Qdrant vs pgvector (purpose-built ANN + local mode).
2. Local bge embeddings vs hosted (privacy/cost vs raw quality).
3. Hosted LLM vs fully local (quality vs privacy) — local option exists.
4. Heading chunks vs fixed windows (coherence vs variable size).
5. dict graph vs Neo4j (speed/simplicity vs fancy algorithms/persistence).
6. Undirected expansion (broader relevance vs noise).
7. 1 hop (focused) vs N hops (deeper, drifty).
8. Tail-append (preserve head precision) vs rerank (better ordering).
9. Deterministic IDs (idempotent) vs path-less identity (collision bug).
10. Lazy load (fast boot) vs warm start (first-query latency).
11. Per-request keys (no server secrets) vs key reuse over wire.
12. Sources-line parsing (provider-agnostic) vs tool-calling/JSON (structured but brittle on weak models).
13. Regex parsing (simple, testable) vs full markdown parser.
14. Sync def (threadpool-safe) vs async (more control, more care).
15. Fallback to local storage (resilience) vs silent stale data.
16. Gitignored artifacts/tests (clean repo) vs clone friction.
17. Dockerized Qdrant (isolation) vs host backend (vault path access) — split deployment.
18. LangGraph (future-proof) vs plain functions (less deps).
19. Python 3.14 pin (modern) vs 3.12 Docker base (mismatch).
20. 20-pair golden set (fast, curated) vs statistical power.

## 26.5 Top 20 debugging facts
1. No `embedded_chunks.json` on fresh clone → empty graph → no graph hops.
2. Qdrant down → silent local-mode fallback → possibly stale data.
3. Duplicate note titles → chunk_id UUID collision → overwrite.
4. Docker `uv sync` fails → 3.12 image vs 3.14 requirement.
5. Container ingest 400 → path translation targets `/app/src`, not `/app`.
6. Wrong LLM key → generic 500 (not a friendly 4xx) — check stderr for the real cause.
7. `stop_reason=max_tokens` → truncated output → missing `Sources:` line.
8. `Sources:` wrapped across lines → regex `(.*)` stops at first newline.
9. Chunk heading cited → resolver maps heading → parent note (by design).
10. Model dim mismatch on re-ingest → upsert error (collection not recreated).
11. First query is slow → lazy model load (expected).
12. Ingest count < files → check skipped corrupt `.md` (stderr logs).
13. Filters return nothing → payload index missing on `note_title`/`tags`? (usually auto).
14. Wrong note opens → SourceLink fallback to title when `getAbstractFileByPath` fails.
15. Plugin errors on load → `main.js` missing (gitignored; run `npm run build`).
16. CORS errors in browser dev → verify the localhost regex origin.
17. Eval identical metrics → remember it's the tail-append artifact, not a bug.
18. LangGraph test fails in CI → real Embedder loads model (mock it).
19. API key echoed in error → server redacts it (verify `[REDACTED]`).
20. Stale answers after editing a note → no incremental indexing; re-index.

---

*End of STUDY.md. Drill Section 22 daily, defend every tradeoff in §4, and know your known-bugs (§15) better than the interviewer does.*
