# kosher-rag

Private Python RAG project: put PDFs in a folder, index their **text**, ask questions, get answers grounded in those files.

**v1 note:** PDF **images are ignored** (no OCR / vision yet). Text-only extraction via `pypdf`.

## Pipeline (small modules on purpose)

```
PDF → ingest → chunk → embed → store → retrieve → answer
```

| Module | Role |
|--------|------|
| `kosher_rag/ingest.py` | Load PDFs from `data/pdfs/`, extract text per page |
| `kosher_rag/chunk.py` | Split text into chunks (naive starter + TODOs) |
| `kosher_rag/embed.py` | OpenAI embeddings |
| `kosher_rag/store.py` | Persist vectors in **ChromaDB** |
| `kosher_rag/retrieve.py` | Similarity search for a question |
| `kosher_rag/answer.py` | Chat completion grounded in retrieved chunks |
| `main.py` | Simple CLI that wires the flow |

### Why ChromaDB (not FAISS) for now?

Chroma gives a local persistent store, metadata, and a query API with little boilerplate — better for learning the RAG *loop* before diving into raw ANN indexes. FAISS is a fine later upgrade if you want lower-level control.

Models (swappable via `.env`): chat `gpt-4o-mini`, embeddings `text-embedding-3-small`.

## Setup (Windows)

1. **Install Python 3.11+** if needed ([python.org](https://www.python.org/downloads/) — tick “Add to PATH”).
2. In PowerShell, from this folder:

```powershell
cd C:\Users\nitay\OneDrive\Desktop\kosher-rag
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
```

3. Copy env and add your key (when you have one):

```powershell
copy .env.example .env
# edit .env → set OPENAI_API_KEY=sk-...
```

4. Drop PDF files into `data/pdfs/`.

## Run

```powershell
python main.py status
python main.py ingest
python main.py ask "What does this document say about ...?"
```

- **`ingest` without an API key:** loads PDFs + chunks, then stops with a clear message (no embed/store).
- **`ingest` with a key:** also embeds and writes to `data/chroma/`.
- **`ask`:** needs a key and a prior successful ingest with embeddings.

## What’s working vs stubbed

| Piece | Status |
|-------|--------|
| Config / `.env` | Working |
| PDF text ingest | Working (images ignored) |
| Chunking | Working **naive** splitter — improve with Nitay (`chunk.py` TODOs) |
| Embed / store / retrieve / answer | Wired to OpenAI + Chroma; still has **learning TODOs** (batching, hybrid search, re-rank, weak-context handling, …) |

## Next learning step

1. Install Python + venv + deps (above).
2. Put one small text-heavy PDF in `data/pdfs/`.
3. Run `python main.py ingest` (with and without a key to see the stop point).
4. Open `kosher_rag/chunk.py` and decide a better chunking strategy together — that choice shapes retrieval quality more than fancy glue code.
