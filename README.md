# EnhancedRAG

A local, offline Retrieval-Augmented Generation (RAG) pipeline built with Python. It ingests documents from multiple formats, embeds them into a FAISS vector store, retrieves the most relevant chunks for a given query, and generates a summary using a locally-run HuggingFace model — no paid API required.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         INDEXING PIPELINE                           │
│                      (run once to build store)                      │
│                                                                     │
│  ┌─────────────┐     ┌──────────────────┐     ┌─────────────────┐  │
│  │  data/      │     │   DataLoader     │     │EmbeddingPipeline│  │
│  │  *.pdf      │────▶│ (data_loader.py) │────▶│ (embedding.py)  │  │
│  │  *.txt      │     │                  │     │                 │  │
│  │  *.csv      │     │ LangChain loaders│     │ 1. Chunk docs   │  │
│  │  *.xlsx     │     │ per file type    │     │  (1000 chars,   │  │
│  │  *.docx     │     │                  │     │   200 overlap)  │  │
│  │  *.json     │     │ Returns LangChain│     │                 │  │
│  └─────────────┘     │ Document objects │     │ 2. Embed chunks │  │
│                       └──────────────────┘     │  all-MiniLM-L6 │  │
│                                                │  (384-dim vec) │  │
│                                                └────────┬────────┘  │
│                                                         │           │
│                                                         ▼           │
│                                                ┌─────────────────┐  │
│                                                │ FaissVectorStore│  │
│                                                │(vectorstore.py) │  │
│                                                │                 │  │
│                                                │ IndexFlatL2     │  │
│                                                │ faiss_store/    │  │
│                                                │  ├ faiss.index  │  │
│                                                │  └ metadata.pkl │  │
│                                                └─────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                         QUERY PIPELINE                              │
│                    (runs on every user query)                       │
│                                                                     │
│   User Query                                                        │
│       │                                                             │
│       ▼                                                             │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │                    RAGSearch (search.py)                     │   │
│  │                                                              │   │
│  │  1. Embed query ──▶ all-MiniLM-L6-v2 ──▶ 384-dim vector     │   │
│  │                                                              │   │
│  │  2. FAISS search ──▶ Top-K nearest chunks (L2 distance)      │   │
│  │                                                              │   │
│  │  3. Build context ──▶ Join retrieved chunk texts             │   │
│  │                                                              │   │
│  │  4. Summarize ──▶ facebook/bart-large-cnn (local)            │   │
│  │              BartTokenizer + BartForConditionalGeneration     │   │
│  └──────────────────────────────────────────────────────────────┘   │
│       │                                                             │
│       ▼                                                             │
│   Summary Text                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
EnhancedRag/
├── app.py                  # Entry point — runs the full pipeline
├── data/                   # Drop your documents here
│   ├── Attention.pdf
│   └── Layoff.pdf
├── faiss_store/            # Auto-generated after first run
│   ├── faiss.index         # FAISS binary index
│   └── metadata.pkl        # Chunk texts & metadata
├── src/
│   ├── __init__.py
│   ├── data_loader.py      # Multi-format document loader
│   ├── embedding.py        # Chunking + embedding pipeline
│   ├── vectorstore.py      # FAISS index management
│   └── search.py           # RAG search + summarization
├── .env                    # HF_TOKEN (optional)
├── pyproject.toml          # Project dependencies (managed by uv)
└── requirements.txt        # Pip-compatible dependency list
```

---

## How It Works

### Step 1 — Document Loading (`src/data_loader.py`)

`load_all_documents(data_dir)` scans the `data/` folder recursively and loads every supported file using LangChain community loaders:

| File Type | Loader |
|-----------|--------|
| `.pdf` | `PyPDFLoader` |
| `.txt` | `TextLoader` |
| `.csv` | `CSVLoader` |
| `.xlsx` | `UnstructuredExcelLoader` |
| `.docx` | `Docx2txtLoader` |
| `.json` | `JSONLoader` |

All files are converted into a list of `LangChain Document` objects, each carrying `page_content` and `metadata`.

---

### Step 2 — Chunking & Embedding (`src/embedding.py`)

**`EmbeddingPipeline`** handles two tasks:

**Chunking** — splits documents using `RecursiveCharacterTextSplitter`:
- `chunk_size = 1000` characters
- `chunk_overlap = 200` characters
- Splits on `\n\n`, `\n`, space, then character as fallback

**Embedding** — encodes each chunk using `sentence-transformers/all-MiniLM-L6-v2`:
- Produces a **384-dimensional** dense vector per chunk
- Runs fully **locally** — no API call needed
- Fast: ~200 chunks in ~3–4 seconds on CPU

---

### Step 3 — Vector Store (`src/vectorstore.py`)

**`FaissVectorStore`** wraps a FAISS `IndexFlatL2` (exact L2 distance search):

| Method | Description |
|--------|-------------|
| `build_from_documents(docs)` | Chunks, embeds, indexes, and saves to disk |
| `add_embeddings(embeddings, metadatas)` | Adds vectors directly to the index |
| `save()` | Writes `faiss.index` + `metadata.pkl` to `faiss_store/` |
| `load()` | Loads the persisted index from disk |
| `query(text, top_k)` | Embeds query text and returns top-K results |
| `search(embedding, top_k)` | Raw vector search, returns indices + distances |

Metadata (the original chunk text) is stored alongside the index in a pickle file so results can be decoded back to readable text.

---

### Step 4 — RAG Search & Summarization (`src/search.py`)

**`RAGSearch`** ties everything together:

1. **Auto-loads or builds** the FAISS store on init
2. **Loads `facebook/bart-large-cnn` locally** — a 400M parameter encoder-decoder model fine-tuned on CNN/DailyMail summarization
3. On `search_and_summarize(query, top_k)`:
   - Embeds the query with `all-MiniLM-L6-v2`
   - Retrieves top-K chunks from FAISS
   - Joins retrieved texts into a context window (truncated to 1024 chars)
   - Runs BART to generate a summary (max 200 tokens)

---

## Setup & Installation

### Prerequisites
- Python 3.14+
- [`uv`](https://github.com/astral-sh/uv) package manager

### Install

```bash
git clone <repo-url>
cd EnhancedRag
uv sync
```

### Environment

Create a `.env` file in the project root:

```env
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
```

Get your token from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). The token is only needed if you switch to a HuggingFace Inference API model. The default setup runs fully offline.

---

## Usage

### 1. Add your documents

Drop any supported files into the `data/` folder:

```
data/
├── research_paper.pdf
├── notes.txt
└── dataset.csv
```

### 2. Build the vector store (first run only)

In `app.py`, make sure `build_from_documents` is called:

```python
store = FaissVectorStore("faiss_store")
store.build_from_documents(docs)   # run this once to index your docs
store.load()
```

After the store is built, you can skip `build_from_documents` on subsequent runs — just call `store.load()`.

### 3. Run

```bash
uv run python app.py
```

### 4. Change the query

Edit `app.py`:

```python
query = "Your question here"
summary = rag_search.search_and_summarize(query, top_k=3)
print("Summary:", summary)
```

---

## Models Used

| Role | Model | Size | Runs |
|------|-------|------|------|
| Embedding | `sentence-transformers/all-MiniLM-L6-v2` | ~90 MB | Local |
| Summarization | `facebook/bart-large-cnn` | ~1.6 GB | Local |

Both models are downloaded automatically from HuggingFace Hub on first run and cached at `~/.cache/huggingface/hub/`.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `langchain` | Core abstractions |
| `langchain-community` | File-type loaders (PDF, CSV, etc.) |
| `langchain-text-splitters` | `RecursiveCharacterTextSplitter` |
| `sentence-transformers` | Local embedding model |
| `faiss-cpu` | Vector similarity search |
| `transformers` | BART model for summarization |
| `pypdf` / `pymupdf` | PDF parsing backends |
| `python-dotenv` | `.env` file loading |

---

## Limitations

- **Context window**: Only the first 1024 characters of retrieved chunks are passed to BART. For longer context, consider a model with a larger context window.
- **BART output quality**: BART is a summarization model, not a question-answering model. For precise Q&A, swap it for an instruction-tuned model like `google/flan-t5-base`.
- **CPU speed**: BART inference on CPU takes 5–15 seconds per query. GPU acceleration can be added by passing `device=0` to the model.
- **Exact search**: FAISS `IndexFlatL2` does exact nearest-neighbour search — fast for thousands of chunks, but for millions of vectors consider switching to `IndexIVFFlat` for approximate search.
