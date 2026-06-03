#!/usr/bin/env python3
"""
API Scanner - Local Web Server
Run this to get a nice UI at http://localhost:5000
"""

import os
import sys
import json
import importlib
import subprocess
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory

# Add parent dir so we can import query_engine
sys.path.insert(0, str(Path(__file__).parent.parent / "indexer"))

app = Flask(__name__, static_folder="static")

INDEXER_PATH = Path(__file__).parent.parent / "indexer" / "index_repo.py"
DB_PATH = Path(__file__).parent.parent / "indexer" / "chroma_db"
MANIFEST_PATH = Path(__file__).parent.parent / "indexer" / "index_manifest.json"


@app.route("/")
def index():
    return send_from_directory("static", "index.html")


@app.route("/api/index", methods=["POST"])
def run_indexer():
    data = request.json
    repo_paths = data.get("repo_paths")
    repo_path = data.get("repo_path", "").strip()
    reset = data.get("reset", False)

    if not repo_paths:
        repo_paths = [part.strip() for part in repo_path.replace(",", "\n").splitlines() if part.strip()]
    if not repo_paths:
        return jsonify({"error": "At least one repo path is required"}), 400

    invalid = [path for path in repo_paths if not Path(path).exists()]
    if invalid:
        return jsonify({"error": f"Path does not exist: {invalid[0]}"}), 400

    cmd = [sys.executable, str(INDEXER_PATH), *repo_paths]
    if reset:
        cmd.append("--reset")

    # Run from indexer dir so chroma_db lands there
    cwd = str(Path(__file__).parent.parent / "indexer")

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300, cwd=cwd
        )
        output = result.stdout + result.stderr
        if result.returncode != 0:
            return jsonify({"error": output}), 500
        return jsonify({"message": output})
    except subprocess.TimeoutExpired:
        return jsonify({"error": "Indexing timed out (>5 min)"}), 500


@app.route("/api/query", methods=["POST"])
def run_query():
    data = request.json
    endpoints = data.get("endpoints", [])
    use_ollama = data.get("use_ollama", True)

    if not endpoints:
        return jsonify({"error": "endpoints list is required"}), 400

    # Import here so DB path is set correctly
    os.chdir(str(Path(__file__).parent.parent / "indexer"))

    try:
        import query_engine
        query_engine = importlib.reload(query_engine)
        query_endpoint = query_engine.query_endpoint
    except Exception as e:
        return jsonify({"error": f"Failed to load query engine: {e}"}), 500

    results = {}
    for ep in endpoints:
        try:
            results[ep] = query_endpoint(ep.strip(), use_ollama=use_ollama)
        except Exception as e:
            results[ep] = {"found": False, "summary": str(e), "usages": []}

    return jsonify(results)


@app.route("/api/status")
def status():
    indexed = DB_PATH.exists() and MANIFEST_PATH.exists()
    repo_count = 0
    if indexed:
        try:
            manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            repo_count = len(manifest.get("repos", []))
        except Exception:
            repo_count = 0
    return jsonify({"indexed": indexed, "repo_count": repo_count})


if __name__ == "__main__":
    print("\n🚀  API Scanner UI → http://localhost:5000\n")
    app.run(debug=False, port=5000)
