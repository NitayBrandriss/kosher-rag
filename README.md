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
| `kosher_rag/store.py` | Persist vectors locally (**numpy + JSON**) |
| `kosher_rag/retrieve.py` | Cosine similarity + top-k |
| `kosher_rag/answer.py` | Chat completion grounded in retrieved chunks |
| `main.py` | Simple CLI that wires the flow |

### Why a numpy + JSON store (not Chroma / FAISS)?

On **Python 3.15 Windows**, Chroma (needs `onnxruntime`) and `faiss-cpu` do not have installable wheels yet. A tiny local store keeps the project runnable and is better for learning: you can open `data/index/meta.json`, see the vectors file, and read the cosine / top-k code in `store.py`. Swap to Chroma or FAISS later when wheels catch up (or on 3.12).

Models (swappable via `.env`): chat `gpt-4o-mini`, embeddings `text-embedding-3-small`.

## Setup (Windows)

1. Use the Python you already have (3.12+; this machine uses 3.15).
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
.\.venv\Scripts\Activate.ps1
python main.py --help
python main.py status
python main.py ingest
python main.py ask "What does this document say about ...?"
```

- **`ingest` without an API key:** loads PDFs + chunks, then stops with a clear message (no embed/store).
- **`ingest` with a key:** also embeds and writes to `data/index/` (`vectors.npy` + `meta.json`).
- **`ask`:** needs a key and a prior successful ingest with embeddings.

## What’s working vs learning TODOs

| Piece | Status |
|-------|--------|
| Config / `.env` | Working |
| PDF text ingest | Working (images ignored) |
| Chunking | Working **naive** splitter — improve with Nitay (`chunk.py` TODOs) |
| Local vector store | Working (numpy cosine + top-k; inspectable on disk) |
| Embed / retrieve / answer | Wired to OpenAI; clear fail if key missing; learning TODOs remain |

## Next learning step

1. Put one small text-heavy PDF in `data/pdfs/`.
2. Copy `.env.example` → `.env` and set `OPENAI_API_KEY`.
3. Run `python main.py ingest`, then `python main.py ask "..."`.
4. Open `kosher_rag/chunk.py` / `kosher_rag/store.py` and decide better chunking + retrieval choices together.
