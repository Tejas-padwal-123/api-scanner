#!/usr/bin/env python3
"""
API Scanner - Query Engine
Given an endpoint, finds relevant code chunks and extracts request/response
shapes using a hybrid of semantic search, static analysis, and optional Ollama
enrichment.
"""

import ast
import json
import os
import re
import subprocess
import textwrap
from pathlib import Path

import chromadb
import requests
from sentence_transformers import SentenceTransformer
from index_repo import chunk_python_file

try:
    import tree_sitter  # noqa: F401
    TREE_SITTER_AVAILABLE = True
except Exception:
    TREE_SITTER_AVAILABLE = False

DB_PATH = "./chroma_db"
COLLECTION = "code_chunks"
MANIFEST_PATH = "./index_manifest.json"
EMBED_MODEL = "all-MiniLM-L6-v2"
# EMBED_MODEL = "BAAI/bge-base-en-v1.5"
TOP_K = 16
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434/api/generate")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:latest")

HTTP_METHODS = {"get", "post", "put", "delete", "patch"}
DICT_KWARG_TO_REQUEST_SECTION = {
    "headers": "headers",
    "params": "query_params",
    "json": "body",
    "data": "body",
}

_model = None
_schema_registry_cache = {}
_django_route_registry_cache = {}

DjangoRouteEntry = dict
DJANGO_VIEWSET_METHODS = {
    "list": "GET",
    "retrieve": "GET",
    "create": "POST",
    "update": "PUT",
    "partial_update": "PATCH",
    "destroy": "DELETE",
}
DJANGO_ROUTER_CLASSES = {"DefaultRouter", "SimpleRouter", "NestedDefaultRouter", "NestedSimpleRouter"}


def repo_name_from_path(repo_path: str) -> str:
    return Path(os.path.abspath(repo_path)).name or os.path.abspath(repo_path)


def _repo_name_from_meta(meta: dict) -> str:
    repo_name = meta.get("repo_name", "")
    if repo_name:
        return repo_name
    repo_path = meta.get("repo_path", "")
    return repo_name_from_path(repo_path) if repo_path else ""


def _load_manifest() -> dict:
    manifest_file = Path(MANIFEST_PATH)
    if not manifest_file.exists():
        return {"repos": []}
    try:
        data = json.loads(manifest_file.read_text(encoding="utf-8"))
    except Exception:
        return {"repos": []}

    if "repos" in data and isinstance(data["repos"], list):
        return data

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


def _infer_schema_field(value_node) -> str:
    if isinstance(value_node, ast.Call):
        func = value_node.func
        if isinstance(func, ast.Attribute):
            return func.attr
        if isinstance(func, ast.Name):
            return func.id
    if isinstance(value_node, ast.Name):
        return value_node.id
    return "schema field"


def _extract_schema_class_fields(class_node) -> dict:
    fields = {}
    for stmt in class_node.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    fields[target.id] = _infer_schema_field(stmt.value)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            annotation = ""
            try:
                annotation = ast.unparse(stmt.annotation)
            except Exception:
                annotation = "field"
            fields[stmt.target.id] = annotation
    return fields


def _is_schema_class(class_node) -> bool:
    base_names = []
    for base in class_node.bases:
        try:
            base_names.append(ast.unparse(base))
        except Exception:
            continue
    schema_markers = ("Schema", "BaseModel", "Serializer", "ModelSerializer")
    return any(any(marker in base_name for marker in schema_markers) for base_name in base_names)


def load_schema_registry(repo_path: str) -> dict:
    repo_path = os.path.abspath(repo_path)
    cached = _schema_registry_cache.get(repo_path)
    if cached is not None:
        return cached

    registry = {}
    for root, dirs, filenames in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in {"__pycache__", ".git", "node_modules", "venv", ".venv", "dist", "build"}]
        for filename in filenames:
            lowered = filename.lower()
            if not lowered.endswith(".py"):
                continue
            if "schema" not in lowered and "serializer" not in lowered:
                continue
            filepath = os.path.join(root, filename)
            try:
                source = Path(filepath).read_text(encoding="utf-8", errors="ignore")
                tree = ast.parse(source)
            except Exception:
                continue

            relpath = os.path.relpath(filepath, repo_path)
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef) and _is_schema_class(node):
                    fields = _extract_schema_class_fields(node)
                    if fields:
                        registry[node.name] = {
                            "fields": fields,
                            "file": relpath,
                        }

    _schema_registry_cache[repo_path] = registry
    return registry


def _module_name_from_path(filepath: str, repo_path: str) -> str:
    relpath = os.path.relpath(filepath, repo_path)
    rel_no_ext = os.path.splitext(relpath)[0]
    return rel_no_ext.replace(os.sep, ".")


def _resolve_relative_module(current_module: str, module: str | None, level: int) -> str:
    package_parts = current_module.split(".")[:-1]
    if level > 0:
        package_parts = package_parts[:- (level - 1)] if level > 1 else package_parts
    if module:
        return ".".join([*package_parts, module] if package_parts else [module])
    return ".".join(package_parts)


def _join_route_segments(prefix: str, segment: str) -> str:
    prefix = prefix.strip("/")
    segment = segment.strip("/")
    parts = [part for part in (prefix, segment) if part]
    if not parts:
        return "/"
    return "/" + "/".join(parts)


def _extract_import_aliases(tree, current_module: str) -> dict:
    aliases = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            base_module = _resolve_relative_module(current_module, node.module, node.level)
            for alias in node.names:
                if alias.name == "*":
                    continue
                asname = alias.asname or alias.name
                if node.module is None:
                    aliases[asname] = {"kind": "module", "module": f"{base_module}.{alias.name}"}
                else:
                    aliases[asname] = {"kind": "symbol", "module": base_module, "symbol": alias.name}
        elif isinstance(node, ast.Import):
            for alias in node.names:
                asname = alias.asname or alias.name.split(".")[-1]
                aliases[asname] = {"kind": "module", "module": alias.name}
    return aliases


def _literal_str(node) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _resolve_django_include(node, imports: dict) -> dict | None:
    if not isinstance(node, ast.Call):
        return None
    if not isinstance(node.func, ast.Name) or node.func.id != "include" or not node.args:
        return None
    target = node.args[0]
    literal = _literal_str(target)
    if literal:
        return {"type": "module", "module": literal}
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.attr == "urls":
        return {"type": "router", "router": target.value.id}
    if isinstance(target, ast.Name):
        alias = imports.get(target.id)
        if alias and alias["kind"] == "module":
            return {"type": "module", "module": alias["module"]}
    return None


def _resolve_django_view(node, imports: dict) -> dict | None:
    class_based = False
    target = node
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "as_view":
        class_based = True
        target = node.func.value

    if isinstance(target, ast.Name):
        alias = imports.get(target.id)
        if not alias:
            return None
        if alias["kind"] == "symbol":
            return {
                "module": alias["module"],
                "symbol": alias["symbol"],
                "class_based": class_based,
            }
        return None

    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        alias = imports.get(target.value.id)
        if alias and alias["kind"] == "module":
            return {
                "module": alias["module"],
                "symbol": target.attr,
                "class_based": class_based,
            }
    return None


def _extract_urlpattern_calls(value_node) -> list:
    if isinstance(value_node, (ast.List, ast.Tuple)):
        return list(value_node.elts)
    if isinstance(value_node, ast.BinOp) and isinstance(value_node.op, ast.Add):
        return _extract_urlpattern_calls(value_node.left) + _extract_urlpattern_calls(value_node.right)
    return []


def _extract_router_registrations(tree, imports: dict) -> dict[str, list[dict]]:
    routers = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            func = node.value.func
            func_name = ""
            if isinstance(func, ast.Name):
                func_name = func.id
            elif isinstance(func, ast.Attribute):
                func_name = func.attr
            if func_name not in DJANGO_ROUTER_CLASSES:
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    routers[target.id] = []

    for node in tree.body:
        if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
            continue
        call = node.value
        if not isinstance(call.func, ast.Attribute) or call.func.attr != "register":
            continue
        if not isinstance(call.func.value, ast.Name):
            continue
        router_name = call.func.value.id
        if router_name not in routers or len(call.args) < 2:
            continue
        prefix = _literal_str(call.args[0])
        if prefix is None:
            continue
        view_info = _resolve_django_view(call.args[1], imports)
        if not view_info:
            continue
        routers[router_name].append({"prefix": prefix, **view_info})
    return routers


def _extract_django_action_routes(view_filepath: str, symbol: str, prefix: str) -> list[dict]:
    routes = []
    source = Path(view_filepath).read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return routes

    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or node.name != symbol:
            continue
        for item in node.body:
            if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            route = None
            method = None
            for deco in getattr(item, "decorator_list", []):
                if not isinstance(deco, ast.Call):
                    continue
                func = deco.func
                if not isinstance(func, ast.Name) or func.id != "action":
                    continue
                detail = False
                url_path = item.name
                methods = []
                for kw in deco.keywords:
                    if kw.arg == "detail":
                        detail = bool(_safe_literal(kw.value))
                    elif kw.arg == "url_path":
                        literal = _safe_literal(kw.value)
                        if isinstance(literal, str):
                            url_path = literal
                    elif kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple)):
                        methods = [m for m in (_safe_literal(elt) for elt in kw.value.elts) if isinstance(m, str)]
                base_route = _join_route_segments(prefix, "<lookup>") if detail else _join_route_segments(prefix, "")
                route = _join_route_segments(base_route, url_path)
                method = methods[0].upper() if methods else "GET"
                routes.append({
                    "route": normalize_endpoint(route),
                    "symbol": symbol,
                    "handler": item.name,
                    "method": method,
                    "class_based": True,
                    "detail": detail,
                })
        break
    return routes


def _parse_django_url_module(filepath: str, repo_path: str) -> dict:
    current_module = _module_name_from_path(filepath, repo_path)
    source = Path(filepath).read_text(encoding="utf-8", errors="ignore")
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {"module": current_module, "entries": []}

    imports = _extract_import_aliases(tree, current_module)
    routers = _extract_router_registrations(tree, imports)
    entries = []
    urlpatterns_nodes = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "urlpatterns":
                    urlpatterns_nodes.extend(_extract_urlpattern_calls(node.value))
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "urlpatterns":
            urlpatterns_nodes.extend(_extract_urlpattern_calls(node.value))

    for pattern_node in urlpatterns_nodes:
        if not isinstance(pattern_node, ast.Call):
            continue
        if not isinstance(pattern_node.func, ast.Name) or pattern_node.func.id not in {"path", "re_path"}:
            continue
        route_segment = _literal_str(pattern_node.args[0]) if pattern_node.args else None
        if route_segment is None or len(pattern_node.args) < 2:
            continue
        target = pattern_node.args[1]
        include_module = _resolve_django_include(target, imports)
        if include_module:
            if include_module["type"] == "module":
                entries.append({"kind": "include", "route": route_segment, "module": include_module["module"]})
            elif include_module["type"] == "router":
                for router_entry in routers.get(include_module["router"], []):
                    entries.append({"kind": "router", "route": route_segment, **router_entry})
            continue
        view_info = _resolve_django_view(target, imports)
        if view_info:
            entries.append({"kind": "view", "route": route_segment, **view_info})

    return {"module": current_module, "entries": entries}


def load_django_route_registry(repo_path: str) -> dict[str, list[DjangoRouteEntry]]:
    repo_path = os.path.abspath(repo_path)
    cached = _django_route_registry_cache.get(repo_path)
    if cached is not None:
        return cached

    module_files = {}
    url_modules = {}
    for root, dirs, filenames in os.walk(repo_path):
        dirs[:] = [d for d in dirs if d not in {"__pycache__", ".git", "node_modules", "venv", ".venv", "dist", "build"}]
        for filename in filenames:
            if not filename.endswith(".py"):
                continue
            filepath = os.path.join(root, filename)
            module_name = _module_name_from_path(filepath, repo_path)
            module_files[module_name] = filepath
            if filename == "urls.py":
                parsed = _parse_django_url_module(filepath, repo_path)
                if parsed["entries"]:
                    url_modules[parsed["module"]] = parsed["entries"]

    included_modules = {
        entry["module"]
        for entries in url_modules.values()
        for entry in entries
        if entry["kind"] == "include"
    }
    root_modules = [module for module in url_modules if module not in included_modules] or list(url_modules)

    registry: dict[str, list[DjangoRouteEntry]] = {}
    seen_states = set()

    def walk(module_name: str, prefix: str):
        state = (module_name, prefix)
        if state in seen_states:
            return
        seen_states.add(state)

        for entry in url_modules.get(module_name, []):
            full_route = _join_route_segments(prefix, entry["route"])
            if entry["kind"] == "include":
                if entry["module"] in url_modules:
                    walk(entry["module"], full_route)
                continue
            if entry["kind"] == "router":
                view_filepath = module_files.get(entry["module"])
                if not view_filepath:
                    continue
                action_routes = _extract_django_action_routes(view_filepath, entry["symbol"], _join_route_segments(full_route, entry["prefix"]))
                for action_route in action_routes:
                    registry.setdefault(action_route["route"], []).append({
                        "route": action_route["route"],
                        "module": entry["module"],
                        "symbol": entry["symbol"],
                        "handler": action_route["handler"],
                        "method": action_route["method"],
                        "class_based": True,
                        "filepath": view_filepath,
                    })
                continue

            view_filepath = module_files.get(entry["module"])
            if not view_filepath:
                continue
            registry.setdefault(normalize_endpoint(full_route), []).append({
                "route": normalize_endpoint(full_route),
                "module": entry["module"],
                "symbol": entry["symbol"],
                "handler": None,
                "method": None,
                "class_based": entry["class_based"],
                "filepath": view_filepath,
            })

    for root_module in root_modules:
        walk(root_module, "")

    _django_route_registry_cache[repo_path] = registry
    return registry


def _get_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBED_MODEL)
    return _model


def _get_collection():
    client = chromadb.PersistentClient(path=DB_PATH)
    return client.get_collection(COLLECTION)


def normalize_endpoint(endpoint: str) -> str:
    endpoint = endpoint.strip()
    if not endpoint:
        return endpoint
    if "://" in endpoint:
        match = re.search(r"https?://[^/]+(?P<path>/.*)", endpoint)
        if match:
            endpoint = match.group("path")
    endpoint = endpoint.strip("'\"")
    endpoint = endpoint.rstrip("/")
    if endpoint and not endpoint.startswith("/"):
        endpoint = "/" + endpoint
    return endpoint or "/"


def endpoint_variants(endpoint: str) -> list[str]:
    normalized = normalize_endpoint(endpoint)
    parts = [p for p in normalized.split("/") if p]
    variants = {normalized, normalized.lstrip("/")}
    if parts:
        variants.add("/" + "/".join(parts[-2:]))
        variants.add("/" + "/".join(parts[-3:]))
        variants.add("/" + parts[-1])
        variants.add("/".join(parts[-2:]))
        variants.add("/".join(parts[-3:]))
        variants.add(parts[-1])
    return sorted(v for v in variants if v)


def build_search_query(endpoint: str) -> str:
    variants = endpoint_variants(endpoint)
    return " ".join([endpoint] + variants)


def search_chunks(endpoint: str, top_k: int = TOP_K) -> list[dict]:
    """Embed the endpoint string and retrieve nearest code chunks."""
    model = _get_model()
    collection = _get_collection()

    query_vec = model.encode([build_search_query(endpoint)]).tolist()
    results = collection.query(
        query_embeddings=query_vec,
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    endpoint_paths = endpoint_variants(endpoint)
    chunks = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        doc_lower = doc.lower()
        exact_match = any(path.lower() in doc_lower for path in endpoint_paths)
        chunks.append({
            "text": doc,
            "filepath": meta["filepath"],
            "relative_path": meta.get("relative_path", meta["filepath"]),
            "repo_path": meta.get("repo_path", ""),
            "repo_name": _repo_name_from_meta(meta),
            "name": meta["name"],
            "start": meta["start"],
            "type": meta.get("type", ""),
            "route": meta.get("route", ""),
            "relevance": round(1 - dist, 3),
            "exact_match": exact_match,
        })

    chunks.sort(key=lambda ch: (ch["exact_match"], ch["relevance"]), reverse=True)
    return chunks


def _dedupe_chunks(chunks: list[dict]) -> list[dict]:
    seen = set()
    unique = []
    for chunk in chunks:
        signature = (
            chunk.get("filepath"),
            chunk.get("name"),
            chunk.get("start"),
            chunk.get("type"),
        )
        if signature in seen:
            continue
        seen.add(signature)
        unique.append(chunk)
    return unique


def _build_rg_patterns(endpoint: str) -> list[str]:
    patterns = []
    for variant in endpoint_variants(endpoint):
        cleaned = variant.strip("/")
        if not cleaned:
            continue
        patterns.extend({
            variant,
            cleaned,
            cleaned.replace("/", r"[/\\]"),
        })
    return sorted({p for p in patterns if p})


def _chunks_from_file(filepath: str, repo_path: str, endpoint: str) -> list[dict]:
    chunks = []
    repo_name = repo_name_from_path(repo_path)
    for chunk in chunk_python_file(filepath):
        route = chunk.get("route", "")
        text = chunk.get("text", "")
        if route and normalize_endpoint(route) == normalize_endpoint(endpoint):
            chunks.append({
                "text": text,
                "filepath": filepath,
                "relative_path": os.path.relpath(filepath, repo_path),
                "repo_path": repo_path,
                "repo_name": repo_name,
                "name": chunk.get("name", "__file__"),
                "start": chunk.get("start", 1),
                "type": chunk.get("type", "Module"),
                "route": route,
                "relevance": 1.0,
                "exact_match": True,
            })
        elif endpoint in text:
            chunks.append({
                "text": text,
                "filepath": filepath,
                "relative_path": os.path.relpath(filepath, repo_path),
                "repo_path": repo_path,
                "repo_name": repo_name,
                "name": chunk.get("name", "__file__"),
                "start": chunk.get("start", 1),
                "type": chunk.get("type", "Module"),
                "route": route,
                "relevance": 0.95,
                "exact_match": True,
            })
    return chunks


def _django_chunks_for_endpoint(endpoint: str, repo_path: str) -> list[dict]:
    route_entries = load_django_route_registry(repo_path).get(normalize_endpoint(endpoint), [])
    chunks = []
    repo_name = repo_name_from_path(repo_path)
    for entry in route_entries:
        for chunk in chunk_python_file(entry["filepath"]):
            if entry["class_based"]:
                matches = chunk.get("name") == entry["symbol"] and chunk.get("type") == "ClassDef"
            else:
                matches = chunk.get("name") == entry["symbol"] and chunk.get("type") in {"FunctionDef", "AsyncFunctionDef"}
            if not matches:
                continue
            chunks.append({
                "text": chunk["text"],
                "filepath": entry["filepath"],
                "relative_path": os.path.relpath(entry["filepath"], repo_path),
                "repo_path": repo_path,
                "repo_name": repo_name,
                "name": chunk.get("name", "__file__"),
                "start": chunk.get("start", 1),
                "type": f"DjangoRoute:{entry['route']}",
                "route": entry["route"],
                "handler": entry.get("handler"),
                "method": entry.get("method"),
                "relevance": 1.0,
                "exact_match": True,
            })
            break
    return chunks


def search_repo_with_rg(endpoint: str, repo_paths: list[str], max_files: int = 12) -> list[dict]:
    """Use ripgrep for exact/substring endpoint hits before semantic matching."""
    chunks = []
    for repo_path in sorted({path for path in repo_paths if path and os.path.isdir(path)}):
        chunks.extend(_django_chunks_for_endpoint(endpoint, repo_path))
        matched_files = set()
        for pattern in _build_rg_patterns(endpoint):
            try:
                result = subprocess.run(
                    ["rg", "-l", "-F", pattern, repo_path],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            except FileNotFoundError:
                return []

            for line in result.stdout.splitlines():
                filepath = line.strip()
                if not filepath.endswith(".py"):
                    continue
                matched_files.add(filepath)
                if len(matched_files) >= max_files:
                    break
            if len(matched_files) >= max_files:
                break

        for filepath in sorted(matched_files):
            try:
                chunks.extend(_chunks_from_file(filepath, repo_path, endpoint))
            except OSError:
                continue
    return chunks


def _safe_literal(node):
    try:
        return ast.literal_eval(node)
    except Exception:
        return None


def _flatten_value(value):
    if isinstance(value, dict):
        return {str(k): _flatten_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return "list"
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return type(value).__name__
    if isinstance(value, str):
        return value if value else "string"
    return type(value).__name__


def _extract_literal_keys(node, local_vars):
    if isinstance(node, ast.Dict):
        result = {}
        for key_node, value_node in zip(node.keys, node.values):
            if key_node is None:
                if isinstance(value_node, ast.Name):
                    result.update(local_vars.get(value_node.id, {}))
                continue
            key = _safe_literal(key_node)
            if key is None:
                continue
            nested = _extract_literal_keys(value_node, local_vars)
            if nested is not None:
                result[str(key)] = nested
            else:
                literal = _safe_literal(value_node)
                result[str(key)] = _flatten_value(literal) if literal is not None else "derived in code"
        return result

    if isinstance(node, ast.Name):
        return local_vars.get(node.id)

    literal = _safe_literal(node)
    if isinstance(literal, dict):
        return _flatten_value(literal)
    return None


def _merge_dicts(target, src):
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge_dicts(target[key], value)
        else:
            target[key] = value


def _expr_to_text(node):
    if isinstance(node, ast.Constant):
        return str(node.value)
    if isinstance(node, ast.Name):
        return "{" + node.id + "}"
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                parts.append(str(value.value))
            elif isinstance(value, ast.FormattedValue):
                parts.append("{" + ast.unparse(value.value).strip() + "}")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _expr_to_text(node.left) + _expr_to_text(node.right)
    try:
        return ast.unparse(node)
    except Exception:
        return ""


def _resolve_url_expr(node, local_vars):
    text = _expr_to_text(node)
    for name, value in local_vars.items():
        if not isinstance(value, str):
            continue
        text = text.replace("{" + name + "}", value)
        text = text.replace(name, value)
    return text


def _normalize_found_endpoint(raw_url: str) -> str:
    if not raw_url:
        return ""
    match = re.search(r"https?://[^/]+(?P<path>/.*)", raw_url)
    if match:
        return normalize_endpoint(match.group("path"))
    path_match = re.search(r"(?P<path>/?(?:api/)?v\d+/[A-Za-z0-9_./{}-]*)", raw_url)
    if path_match:
        return normalize_endpoint(path_match.group("path"))
    if "/" in raw_url:
        idx = raw_url.find("/")
        return normalize_endpoint(raw_url[idx:] if idx >= 0 else raw_url)
    return normalize_endpoint(raw_url)


def _comment_response_keys(lines):
    for line in lines:
        if "#" not in line:
            continue
        comment = line.split("#", 1)[1].strip()
        lowered = comment.lower()
        if any(marker in lowered for marker in ("response:", "result:", "data contains:", "res:", "returns:")):
            tail = comment.split(":", 1)[1] if ":" in comment else comment
            keys = [token.strip(" .") for token in tail.split(",") if token.strip()]
            return {key: "present in response payload" for key in keys if key}
    return {}


def _extract_json_access_keys(fn_node):
    keys = {}
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Subscript):
            slice_node = node.slice
            if isinstance(slice_node, ast.Constant) and isinstance(slice_node.value, str):
                keys[slice_node.value] = "read from parsed JSON response"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "get" and node.args:
                key = _safe_literal(node.args[0])
                if isinstance(key, str):
                    keys[key] = "read from parsed JSON response"
    return keys


def _extract_schema_usage(fn_node, schema_registry: dict):
    request_fields = {}
    response_fields = {}
    schema_instances = {}

    for node in ast.walk(fn_node):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Name) and call.func.id in schema_registry:
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        schema_instances[target.id] = call.func.id

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = node.func.value
            schema_name = None

            if isinstance(owner, ast.Name):
                schema_name = schema_instances.get(owner.id)
            elif isinstance(owner, ast.Call) and isinstance(owner.func, ast.Name):
                if owner.func.id in schema_registry:
                    schema_name = owner.func.id

            if not schema_name:
                continue

            fields = schema_registry[schema_name]["fields"]
            attr = node.func.attr
            if attr in {"load", "loads", "validate"}:
                _merge_dicts(request_fields, fields)
            elif attr in {"dump", "dumps", "json", "model_dump", "dict"}:
                _merge_dicts(response_fields, fields)

    return request_fields, response_fields


def _extract_request_from_inbound(fn_node, local_vars):
    request_data = {"headers": {}, "query_params": {}, "body": {}}

    for node in ast.walk(fn_node):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            owner = ast.unparse(node.func.value) if hasattr(ast, "unparse") else ""
            if owner == "request":
                if node.func.attr == "get_json":
                    request_data["body"]["_json"] = "JSON body is read by handler"
                elif node.func.attr == "args":
                    request_data["query_params"]["_query"] = "Query string is read by handler"
                elif node.func.attr == "form":
                    request_data["body"]["_form"] = "Form body is read by handler"
        elif isinstance(node, ast.Attribute):
            try:
                owner = ast.unparse(node.value)
            except Exception:
                owner = ""
            if owner == "request" and node.attr == "data":
                request_data["body"]["_body"] = "Request body is read from request.data"
            elif owner == "request" and node.attr == "query_params":
                request_data["query_params"]["_query"] = "Query params are read from request.query_params"

        if isinstance(node, ast.Subscript):
            try:
                owner = ast.unparse(node.value)
            except Exception:
                owner = ""
            key = _safe_literal(node.slice)
            if not isinstance(key, str):
                continue
            if owner.endswith("request.args"):
                request_data["query_params"][key] = "read from request.args"
            elif owner.endswith("request.query_params"):
                request_data["query_params"][key] = "read from request.query_params"
            elif owner.endswith("request.form"):
                request_data["body"][key] = "read from request.form"
            elif owner.endswith(".json") or owner.endswith("request.json") or owner.endswith("request.data"):
                request_data["body"][key] = "read from JSON body"

    return request_data


def _extract_response_from_inbound(fn_node, local_vars):
    response = {"keys": {}}
    for node in ast.walk(fn_node):
        if isinstance(node, ast.Return):
            value = node.value
            if isinstance(value, ast.Call):
                func_name = ""
                if isinstance(value.func, ast.Name):
                    func_name = value.func.id
                elif isinstance(value.func, ast.Attribute):
                    func_name = value.func.attr
                if func_name in {"jsonify", "Response", "JsonResponse"} and value.args:
                    extracted = _extract_literal_keys(value.args[0], local_vars)
                    if extracted:
                        _merge_dicts(response["keys"], extracted)
            elif isinstance(value, ast.Dict):
                extracted = _extract_literal_keys(value, local_vars)
                if extracted:
                    _merge_dicts(response["keys"], extracted)
    return response


class UsageExtractor(ast.NodeVisitor):
    def __init__(self, chunk, endpoint: str, schema_registry: dict | None = None):
        self.chunk = chunk
        self.endpoint = normalize_endpoint(endpoint)
        self.endpoint_options = endpoint_variants(endpoint)
        self.schema_registry = schema_registry or {}
        self.usages = []
        self.lines = chunk["text"].splitlines()
        self.target_handler = chunk.get("handler")
        self.target_method = chunk.get("method")

    def visit_FunctionDef(self, node):
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node):
        self._visit_function(node)

    def _visit_function(self, fn_node):
        if self.target_handler and fn_node.name != self.target_handler:
            return
        local_vars = {}
        response_comments = _comment_response_keys(
            self.lines[max(fn_node.lineno - 1, 0): min(fn_node.end_lineno + 2, len(self.lines))]
        )

        ordered_nodes = sorted(
            ast.walk(fn_node),
            key=lambda node: (getattr(node, "lineno", 10**9), getattr(node, "col_offset", 10**9)),
        )

        for node in ordered_nodes:
            if not isinstance(node, ast.Assign):
                continue
            value = node.value
            extracted = _extract_literal_keys(value, local_vars)
            literal = _safe_literal(value)
            resolved_text = _resolve_url_expr(value, local_vars)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    if extracted is not None:
                        local_vars[target.id] = extracted
                    elif isinstance(literal, str):
                        local_vars[target.id] = literal
                    elif any(token in resolved_text for token in ("/", "http", "{")):
                        local_vars[target.id] = resolved_text

        inbound_captured = False
        for node in ordered_nodes:
            if isinstance(node, ast.Call):
                self._maybe_capture_request_call(
                    node,
                    fn_node,
                    local_vars,
                    response_comments,
                    getattr(node, "lineno", fn_node.lineno),
                )
            elif isinstance(node, ast.Return) and not inbound_captured:
                self._maybe_capture_inbound(fn_node, local_vars, response_comments)
                inbound_captured = True

        self.generic_visit(fn_node)

    def _endpoint_matches(self, candidate: str) -> bool:
        normalized = normalize_endpoint(candidate)
        candidate_options = {normalized, normalized.lstrip("/")}
        return any(
            option and any(option in candidate_option for candidate_option in candidate_options)
            for option in self.endpoint_options
        )

    def _maybe_capture_inbound(self, fn_node, local_vars, response_comments):
        route = self.chunk.get("route")
        if not route or not self._endpoint_matches(route):
            return

        method = "GET"
        route_type = self.chunk.get("type", "")
        if route_type.startswith("DjangoRoute:"):
            method = self.target_method or DJANGO_VIEWSET_METHODS.get(
                fn_node.name.lower(),
                fn_node.name.upper() if fn_node.name.lower() in HTTP_METHODS else "GET",
            )
        else:
            for deco in getattr(fn_node, "decorator_list", []):
                if isinstance(deco, ast.Call):
                    for kw in deco.keywords:
                        if kw.arg == "methods" and isinstance(kw.value, (ast.List, ast.Tuple)) and kw.value.elts:
                            first = _safe_literal(kw.value.elts[0])
                            if isinstance(first, str):
                                method = first.upper()

        response = _extract_response_from_inbound(fn_node, local_vars)
        if response_comments:
            _merge_dicts(response["keys"], response_comments)
        request_schema_fields, response_schema_fields = _extract_schema_usage(fn_node, self.schema_registry)

        self.usages.append({
            "repo_name": self.chunk.get("repo_name", ""),
            "file": self.chunk["relative_path"],
            "function": fn_node.name,
            "line": self.chunk["start"] + fn_node.lineno - 1,
            "endpoint": route,
            "method": method,
            "usage_type": "inbound",
            "request": _extract_request_from_inbound(fn_node, local_vars),
            "response": response,
            "notes": "Matched Django-style route handler." if route_type.startswith("DjangoRoute:") else "Matched Flask-style route handler.",
        })
        _merge_dicts(self.usages[-1]["request"]["body"], request_schema_fields)
        _merge_dicts(self.usages[-1]["response"]["keys"], response_schema_fields)

    def _maybe_capture_request_call(self, call, fn_node, local_vars, response_comments, lineno, targets=None):
        if not isinstance(call.func, ast.Attribute):
            return
        if not isinstance(call.func.value, ast.Name) or call.func.value.id != "requests":
            return

        method_name = call.func.attr.lower()
        if method_name not in HTTP_METHODS or not call.args:
            return

        raw_url = _resolve_url_expr(call.args[0], local_vars)
        endpoint = _normalize_found_endpoint(raw_url)
        if not self._endpoint_matches(endpoint):
            return

        request_shape = {"headers": {}, "query_params": {}, "body": {}}
        for kw in call.keywords:
            section = DICT_KWARG_TO_REQUEST_SECTION.get(kw.arg)
            if not section:
                continue
            extracted = _extract_literal_keys(kw.value, local_vars)
            if extracted:
                _merge_dicts(request_shape[section], extracted)
            else:
                request_shape[section]["_dynamic"] = f"{kw.arg} built dynamically in code"

        response_shape = {"keys": dict(response_comments)}
        response_shape["keys"].update(_extract_json_access_keys(fn_node))
        request_schema_fields, response_schema_fields = _extract_schema_usage(fn_node, self.schema_registry)
        _merge_dicts(request_shape["body"], request_schema_fields)
        _merge_dicts(response_shape["keys"], response_schema_fields)

        notes = []
        if "{'" in raw_url or "{" in raw_url:
            notes.append("URL contains dynamic path segments.")
        if not response_shape["keys"]:
            notes.append("Response keys not explicit in code.")
        if request_schema_fields or response_schema_fields:
            notes.append("Merged fields from schema definitions.")

        self.usages.append({
            "repo_name": self.chunk.get("repo_name", ""),
            "file": self.chunk["relative_path"],
            "function": fn_node.name,
            "line": self.chunk["start"] + lineno - 1,
            "endpoint": endpoint,
            "method": method_name.upper(),
            "usage_type": "outbound",
            "request": request_shape,
            "response": response_shape,
            "notes": " ".join(notes).strip(),
        })


def analyze_with_static(endpoint: str, chunks: list[dict]) -> dict:
    usages = []
    seen = set()
    schema_registry = {}
    repo_paths = {chunk.get("repo_path", "") for chunk in chunks if chunk.get("repo_path")}
    for repo_path in repo_paths:
        _merge_dicts(schema_registry, load_schema_registry(repo_path))

    for chunk in chunks:
        try:
            tree = ast.parse(textwrap.dedent(chunk["text"]))
        except SyntaxError:
            continue

        extractor = UsageExtractor(chunk, endpoint, schema_registry=schema_registry)
        extractor.visit(tree)
        for usage in extractor.usages:
            signature = (
                usage["file"],
                usage["function"],
                usage["line"],
                usage["endpoint"],
                usage["method"],
                usage["usage_type"],
            )
            if signature in seen:
                continue
            seen.add(signature)
            usages.append(usage)

    if usages:
        summary = f"Found {len(usages)} matching API usage(s) in indexed code."
        return {"found": True, "summary": summary, "usages": usages}

    return {"found": False, "summary": "No matching API usage found in indexed code.", "usages": []}


def collect_candidate_chunks(endpoint: str, top_k: int = TOP_K) -> list[dict]:
    manifest = _load_manifest()
    vector_error = None
    try:
        vector_chunks = search_chunks(endpoint, top_k=top_k)
    except Exception as exc:
        vector_chunks = []
        vector_error = str(exc)

    repo_paths = [chunk.get("repo_path", "") for chunk in vector_chunks]
    repo_paths.extend(
        entry.get("repo_path", "")
        for entry in manifest.get("repos", [])
    )
    rg_chunks = search_repo_with_rg(endpoint, repo_paths)
    chunks = _dedupe_chunks(rg_chunks + vector_chunks)
    return chunks, vector_error


SYSTEM_PROMPT = textwrap.dedent(
    """
    You are a senior backend engineer analyzing Python source code.
    Extract only concrete endpoint usages that match the requested endpoint.
    Prefer exact request/response keys visible in code. Never invent fields.

    Return only JSON in this shape:
    {
      "found": true,
      "summary": "one line summary",
      "usages": [
        {
          "file": "relative/path.py",
          "function": "fn_name",
          "line": 10,
          "endpoint": "/api/v1/example",
          "method": "POST",
          "usage_type": "outbound",
          "request": {
            "headers": {},
            "query_params": {},
            "body": {}
          },
          "response": {
            "keys": {}
          },
          "notes": ""
        }
      ]
    }
    """
).strip()


def analyze_with_ollama(endpoint: str, chunks: list[dict]) -> dict:
    context_parts = []
    for i, ch in enumerate(chunks, 1):
        context_parts.append(
            f"--- Chunk {i} | File: {ch['relative_path']} | Function: {ch['name']} | Line: {ch['start']} ---\n"
            f"{ch['text']}\n"
        )
    context = "\n".join(context_parts)

    full_prompt = SYSTEM_PROMPT + f"\n\nEndpoint to find: {endpoint}\n\nCode snippets:\n{context}"
    resp = requests.post(
        OLLAMA_URL,
        json={"model": OLLAMA_MODEL, "prompt": full_prompt, "stream": False},
        timeout=120,
    )
    resp.raise_for_status()
    raw = resp.json()["response"].strip()

    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    return json.loads(raw)


def _merge_usage_lists(static_result: dict, llm_result: dict) -> dict:
    merged = []
    seen = set()

    for result in (static_result, llm_result):
        for usage in result.get("usages", []):
            signature = (
                usage.get("file"),
                usage.get("function"),
                usage.get("line"),
                usage.get("endpoint"),
                usage.get("method"),
                usage.get("usage_type"),
            )
            if signature in seen:
                continue
            seen.add(signature)
            merged.append(usage)

    found = bool(merged)
    summary = static_result.get("summary") if static_result.get("found") else llm_result.get("summary", "")
    if not summary:
        summary = "No matching API usage found in indexed code."
    return {"found": found, "summary": summary, "usages": merged}


def query_endpoint(endpoint: str, use_ollama: bool = True) -> dict:
    """
    Full pipeline: rg exact search + vector search -> static analysis -> optional Ollama enrichment.
    Returns a structured JSON-compatible dict.
    """
    chunks, vector_error = collect_candidate_chunks(endpoint)
    if not chunks:
        summary = "No relevant code found in index."
        if vector_error:
            summary += f" Vector search unavailable: {vector_error}"
        return {"found": False, "summary": summary, "usages": []}

    static_result = analyze_with_static(endpoint, chunks)
    if static_result.get("found"):
        static_result["summary"] += (
            f" Candidate discovery used rg + embeddings"
            f"{' + tree-sitter-ready pipeline' if TREE_SITTER_AVAILABLE else ''}."
        )
    elif vector_error and chunks:
        static_result["summary"] += f" Vector search unavailable: {vector_error}"
    if not use_ollama:
        return static_result

    try:
        llm_result = analyze_with_ollama(endpoint, chunks)
    except Exception as exc:
        if static_result.get("found"):
            static_result["summary"] += f" Ollama enrichment skipped: {exc}"
            return static_result
        return {
            "found": False,
            "summary": f"Static analysis found no usage and Ollama failed: {exc}",
            "usages": [],
        }

    return _merge_usage_lists(static_result, llm_result)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Query indexed repo for API usage")
    parser.add_argument("endpoint", help='Endpoint to search, e.g. "/api/v1/auth/login"')
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    parser.add_argument("--no-ollama", action="store_true", help="Use static analysis only")
    args = parser.parse_args()

    print(f"\n🔎  Searching for: {args.endpoint}\n")
    result = query_endpoint(args.endpoint, use_ollama=not args.no_ollama)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        found = result.get("found", False)
        print("✅  FOUND" if found else "❌  NOT FOUND")
        print(f"📝  {result.get('summary', '')}\n")
        for usage in result.get("usages", []):
            print(f"  📄 {usage['file']}  ->  {usage.get('function', '?')}()  (line {usage.get('line', '?')})")
            print(f"     Method:   {usage.get('method', '?')}  {usage.get('endpoint', '')}")
            print(f"     Request:  {json.dumps(usage.get('request', {}), indent=10)}")
            print(f"     Response: {json.dumps(usage.get('response', {}), indent=10)}")
            if usage.get("notes"):
                print(f"     Notes:    {usage['notes']}")
            print()
