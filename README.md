# API Scanner 🔍

Scan your Python repos to find which API endpoints you're calling,
and extract request/response key-value shapes using semantic
search + static analysis + optional local Ollama enrichment.

---

## How it works

```
Your code  →  chunk by function  →  embed (sentence-transformers)  →  ChromaDB (local)
                                                                            ↓
Your endpoint query  →  embed  →  find top chunks  →  AST analyzer + Ollama
                                                                            ↓
                               ✅ Found in file.py  |  Request keys  |  Response keys
```

---

## Setup

### 1. Install dependencies

```bash
cd api-scanner
pip install -r requirements.txt
```

### 2. Start Ollama (optional but recommended)

```bash
ollama run qwen2.5-coder:latest
```

### 3. Start the UI server

```bash
python ui/server.py
```

Open http://localhost:5000 in your browser.

---

## Usage

### Step 1 — Index one or more repos

- Go to **Index Repository** tab
- Enter one or more absolute repo paths
- Click **Run Indexer** — takes 30s to a few minutes depending on repo size
- The green dot means your workspace index is ready ✅

### Step 2 — Query endpoints

- Go to **Query Endpoints** tab
- Type endpoints and press Enter after each:
  ```
  /api/v1/auth/login
  /api/v2/payments/create
  /api/v1/users/{id}/profile
  ```
- Optionally keep Ollama enrichment enabled
- Click **Scan Endpoints**

### Step 3 — View results

Results tab shows for each endpoint:
- ✅ FOUND / ❌ NOT FOUND
- Which file and function uses it
- HTTP method (POST/GET/etc)
- All request keys (body, headers, query params)
- All response keys detected from code/comments

---

## CLI Usage (no UI)

### Index one or more repos
```bash
cd indexer
python index_repo.py /path/to/your/repo
python index_repo.py /path/to/repo-a /path/to/repo-b /path/to/repo-c
# Reset and re-index:
python index_repo.py /path/to/your/repo --reset
```

### Query an endpoint
```bash
cd indexer
python query_engine.py "/api/v1/auth/login"
# JSON output:
python query_engine.py "/api/v1/auth/login" --json
# Static-only mode:
python query_engine.py "/api/v1/auth/login" --no-ollama
```

---

## Tips

- **Re-index** when your codebase changes significantly (use the reset checkbox)
- Works best when API calls use **explicit dicts** for request bodies
- Dynamic URLs like `/api/users/{user_id}` — search for the static part: `/api/users/`
- Add multiple endpoints at once by pasting a comma-separated list
- If Ollama is unavailable, static analysis still returns deterministic results when the code is explicit
- Indexing is tuned for API discovery: Python source is included, while images, PDFs, logs, caches, build folders, and similar noise are skipped
- You can build one shared local index across multiple repos and query all of them together

---

## Project structure

```
api-scanner/
├── indexer/
│   ├── index_repo.py      # Chunker + embedder + ChromaDB writer
│   ├── query_engine.py    # Vector search + static analysis + Ollama enrichment
│   └── chroma_db/         # Local vector DB (auto-created)
├── ui/
│   ├── server.py          # Flask server
│   └── static/
│       └── index.html     # Web UI
├── requirements.txt
└── README.md
```
