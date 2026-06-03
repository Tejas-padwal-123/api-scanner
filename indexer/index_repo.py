#!/usr/bin/env python3
"""
API Scanner - Indexer
Walks your repo, chunks code at function level,
embeds with sentence-transformers, stores in ChromaDB.
"""

import os
import ast
import hashlib
import argparse
import json
import shutil
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

# ── Config ────────────────────────────────────────────────────────────────────
DB_PATH      = "./chroma_db"
COLLECTION   = "code_chunks"
MANIFEST_PATH = "./index_manifest.json"
EMBED_MODEL  = "all-MiniLM-L6-v2"   # fast, good quality, ~80 MB
# EMBED_MODEL  = "BAAI/bge-base-en-v1.5"
SUPPORTED_EXT = {".py"}
SKIP_DIRS    = {
    "__pycache__", ".git", ".hg", ".svn",
    "node_modules", "venv", ".venv", "env",
    "dist", "build", "target", ".mypy_cache", ".pytest_cache",
    ".ruff_cache", ".tox", ".idea", ".vscode", ".next",
    "coverage", "htmlcov", "site-packages", "vendor",
    "logs", "log", "tmp", "temp", "cache", ".cache",
    "uploads", "staticfiles", "media",
}
SKIP_FILE_EXTS = {
    ".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp", ".ico", ".bmp",
    ".pdf", ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx",
    ".zip", ".tar", ".gz", ".rar", ".7z",
    ".mp3", ".mp4", ".wav", ".avi", ".mov", ".mkv",
    ".log", ".out", ".err",
    ".sqlite", ".sqlite3", ".db",
    ".pyc", ".pyo", ".so", ".dylib",
}
SKIP_FILE_NAMES = {
    ".ds_store", "thumbs.db",
}


def repo_name_from_path(repo_path: str) -> str:
    return Path(os.path.abspath(repo_path)).name or os.path.abspath(repo_path)

def _extract_blueprint_prefixes(tree) -> dict[str, str]:
    """
    Scan module-level assignments for Blueprint(..., url_prefix='/foo') calls.
    Returns a mapping of variable_name -> url_prefix string.
    e.g. `mobile_api = Blueprint('mobile_api', __name__, url_prefix='/mobile_api')`
         -> {'mobile_api': '/mobile_api'}
    """
    prefixes = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        if not isinstance(node.value, ast.Call):
            continue
        call = node.value
        func_name = ""
        if isinstance(call.func, ast.Name):
            func_name = call.func.id
        elif isinstance(call.func, ast.Attribute):
            func_name = call.func.attr
        if func_name != "Blueprint":
            continue
        # Look for url_prefix keyword argument
        for kw in call.keywords:
            if kw.arg == "url_prefix" and isinstance(kw.value, ast.Constant):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        prefixes[target.id] = str(kw.value.value).rstrip("/")
    return prefixes

def load_manifest() -> dict:
    manifest_file = Path(MANIFEST_PATH)
    if not manifest_file.exists():
        return {"repos": []}
    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
    except Exception:
        return {"repos": []}

    if "repos" in data and isinstance(data["repos"], list):
        return data

    # Backward compatibility with the old single-repo manifest shape.
    if data.get("repo_path"):
        repo_path = data["repo_path"]
        return {
            "collection": data.get("collection", COLLECTION),
            "db_path": data.get("db_path", os.path.abspath(DB_PATH)),
            "repos": [{
                "repo_path": repo_path,
                "repo_name": data.get("repo_name", repo_name_from_path(repo_path)),
                "file_count": data.get("file_count", 0),
                "chunk_count": data.get("chunk_count", 0),
            }],
        }
    return {"repos": []}


def save_manifest(manifest: dict):
    manifest.setdefault("collection", COLLECTION)
    manifest.setdefault("db_path", os.path.abspath(DB_PATH))
    manifest.setdefault("repos", [])
    Path(MANIFEST_PATH).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

# ── Chunker ───────────────────────────────────────────────────────────────────

def _decorator_route(node) -> str | None:
    """
    If a function/async-function node has a Flask-style route decorator
    like @blueprint.route('/path', methods=[...]) or @app.route('/path'),
    return the route string. Otherwise return None.
    """
    for deco in getattr(node, 'decorator_list', []):
        # @something.route('/path') or @app.route('/path')
        if isinstance(deco, ast.Call):
            func = deco.func
            is_route = (
                (isinstance(func, ast.Attribute) and func.attr == 'route') or
                (isinstance(func, ast.Name)      and func.id  == 'route')
            )
            if is_route and deco.args:
                first = deco.args[0]
                if isinstance(first, ast.Constant):
                    return str(first.value)
    return None

def chunk_python_file(filepath: str) -> list[dict]:
    """
    Split a Python file into function/class level chunks.
    For Flask route-decorated functions, prepend the decorator lines
    so the chunk contains both the route and the handler body.
    Falls back to whole-file chunk if parsing fails.
    """
    source = Path(filepath).read_text(encoding="utf-8", errors="ignore")
    chunks = []

    try:
        tree = ast.parse(source)
        lines = source.splitlines()

        # ── NEW: extract blueprint url_prefix mappings ──
        blueprint_prefixes = _extract_blueprint_prefixes(tree)

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                # Include decorator lines so route info is in the chunk
                deco_start = node.lineno
                if node.decorator_list:
                    deco_start = node.decorator_list[0].lineno
                    
                start   = deco_start - 1          # 0-indexed
                end     = node.end_lineno
                snippet = "\n".join(lines[start:end])

                route = _decorator_route(node)
                chunk_type = type(node).__name__
                if route:
                    # ── NEW: prepend blueprint prefix ──
                    prefix = ""
                    for deco in getattr(node, 'decorator_list', []):
                        if isinstance(deco, ast.Call) and isinstance(deco.func, ast.Attribute):
                            owner = deco.func.value
                            if isinstance(owner, ast.Name) and owner.id in blueprint_prefixes:
                                prefix = blueprint_prefixes[owner.id]
                                break
                    route = prefix + route
                    chunk_type = f"FlaskRoute:{route}"

                chunks.append({
                    "text":     snippet,
                    "filepath": filepath,
                    "name":     node.name,
                    "start":    deco_start,
                    "end":      node.end_lineno,
                    "type":     chunk_type,
                    "route":    route or "",
                })
    except SyntaxError:
        pass

    # Always add a whole-file chunk so URL strings// Blueprint prefix  are never missed
    chunks.append({
        "text":     source,
        "filepath": filepath,
        "name":     "__file__",
        "start":    1,
        "end":      len(source.splitlines()),
        "type":     "Module",
        "route":    "",
    })

    return chunks


def collect_files(repo_path: str) -> list[str]:
    files = []
    for root, dirs, filenames in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for fn in filenames:
            path = Path(fn)
            suffix = path.suffix.lower()
            if path.name.lower() in SKIP_FILE_NAMES:
                continue
            if suffix in SKIP_FILE_EXTS:
                continue
            if suffix in SUPPORTED_EXT:
                files.append(os.path.join(root, fn))
    return files


def chunk_id(filepath: str, name: str, start: int) -> str:
    raw = f"{filepath}::{name}::{start}"
    return hashlib.md5(raw.encode()).hexdigest()

# ── Main ──────────────────────────────────────────────────────────────────────

def index_repos(repo_paths: list[str], reset: bool = False):
    repo_paths = [os.path.abspath(path) for path in repo_paths]
    repo_paths = list(dict.fromkeys(repo_paths))

    if reset and Path(DB_PATH).exists():
        shutil.rmtree(DB_PATH, ignore_errors=True)
        print("🗑   Removed existing Chroma DB directory.")

    if reset and Path(MANIFEST_PATH).exists():
        Path(MANIFEST_PATH).unlink(missing_ok=True)
        print("🗑   Removed existing index manifest.")

    client = chromadb.PersistentClient(path=DB_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )

    print(f"⚙️   Loading embedding model '{EMBED_MODEL}' …")
    model = SentenceTransformer(EMBED_MODEL)
    manifest = load_manifest()

    for repo_path in repo_paths:
        print(f"\n🔍  Scanning repo: {repo_path}")
        repo_name = repo_name_from_path(repo_path)
        try:
            collection.delete(where={"repo_path": repo_path})
            print("🧹  Removed older chunks for this repo.")
        except Exception:
            pass

        files = collect_files(repo_path)
        print(f"📂  Found {len(files)} Python file(s)")

        all_ids, all_docs, all_metas = [], [], []

        for fp in files:
            chunks = chunk_python_file(fp)
            for ch in chunks:
                cid = chunk_id(ch["filepath"], ch["name"], ch["start"])
                all_ids.append(cid)
                all_docs.append(ch["text"])
                all_metas.append({
                    "filepath": ch["filepath"],
                    "relative_path": os.path.relpath(ch["filepath"], repo_path),
                    "repo_path": repo_path,
                    "repo_name": repo_name,
                    "name": ch["name"],
                    "start": ch["start"],
                    "end": ch["end"],
                    "type": ch["type"],
                    "route": ch.get("route", ""),
                })

        print(f"🧩  Total chunks: {len(all_docs)}")

        BATCH = 64
        for i in range(0, len(all_docs), BATCH):
            batch_docs = all_docs[i:i + BATCH]
            batch_ids = all_ids[i:i + BATCH]
            batch_metas = all_metas[i:i + BATCH]
            embeddings = model.encode(batch_docs, show_progress_bar=False).tolist()
            collection.upsert(
                ids=batch_ids,
                documents=batch_docs,
                embeddings=embeddings,
                metadatas=batch_metas,
            )
            print(f"  ✅ Indexed chunks {i+1}–{min(i+BATCH, len(all_docs))}")

        repos = [entry for entry in manifest.get("repos", []) if entry.get("repo_path") != repo_path]
        repos.append({
            "repo_path": repo_path,
            "repo_name": repo_name,
            "file_count": len(files),
            "chunk_count": len(all_docs),
        })
        manifest["repos"] = sorted(repos, key=lambda entry: entry["repo_path"])
        save_manifest(manifest)
        print(f"✨  Finished repo: {repo_path}")

    total_repos = len(manifest.get("repos", []))
    print(f"\n✨  Indexing complete! {total_repos} repo(s) available in '{DB_PATH}'")


def index_repo(repo_path: str, reset: bool = False):
    index_repos([repo_path], reset=reset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Index a Python repo for API scanning")
    parser.add_argument("repo_path", nargs="+", help="One or more repo root paths")
    parser.add_argument("--reset", action="store_true", help="Clear existing index first")
    args = parser.parse_args()
    index_repos(args.repo_path, reset=args.reset)
