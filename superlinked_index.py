"""Superlinked setup for the codebase mapper.

This module owns the vector layer:

* ``CodeChunkSchema`` - one searchable function / code chunk.
* ``TextSimilaritySpace`` - semantic search over code and docstrings.
* ``CategoricalSimilaritySpace`` - similarity between file types and layers.
* ``NumberSpace`` - boost for big or complex functions.
* ``Index`` + ``InMemoryExecutor`` - in-process vector store, no external server.

The engine keeps the full chunk text in Python next to the vector index. The
vector index returns ids and scores; we read the text from our own store. That
keeps the answer format stable across Superlinked versions.

Three query presets change the Superlinked weights: ``balanced``,
``semantic`` (code text first) and ``layer`` (architecture and complexity
first). The UI picks one for each search.

If Superlinked (or its embedding model) cannot load, the engine falls back to a
keyword retriever with the same interface, so the app still works offline.
"""

import asyncio
import logging
import os
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

logger = logging.getLogger(__name__)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

FILE_TYPES = [
    "python",
    "javascript",
    "typescript",
    "html",
    "css",
    "json",
    "yaml",
    "sql",
    "markdown",
    "shell",
    "other",
]

# Architecture layer of a chunk. This is the second categorical space.
LAYERS = ["route", "service", "db", "utility", "ui", "test", "other"]

# Layer preference used by the layer/complexity part of the ranking.
LAYER_PRIOR = {
    "route": 1.0,
    "service": 0.9,
    "db": 0.85,
    "ui": 0.65,
    "utility": 0.45,
    "test": 0.4,
    "other": 0.3,
}

# Focus presets. Each one changes the Superlinked query weights.
FOCUS_PRESETS: Dict[str, Dict[str, Any]] = {
    "balanced": {
        "label": "Balanced",
        "hint": "Code text and docstrings lead. Layers and size help a little.",
        "weights": {"text": 1.0, "doc": 0.55, "kind": 0.15, "complexity": 0.2, "layer": 0.25},
    },
    "semantic": {
        "label": "Semantic code focus",
        "hint": "The strongest weight on the code text itself, so exact code wins.",
        "weights": {"text": 1.7, "doc": 0.7, "kind": 0.05, "complexity": 0.1, "layer": 0.05},
    },
    "layer": {
        "label": "Architectural layer focus",
        "hint": "Layers and complexity lead, so route, service and db code rises.",
        "weights": {"text": 0.75, "doc": 0.3, "kind": 0.35, "complexity": 0.4, "layer": 0.9},
    },
}

try:  # Superlinked is the primary engine.
    from superlinked import framework as sl
except Exception as exc:  # pragma: no cover - depends on the install
    sl = None
    _IMPORT_ERROR = str(exc)
else:
    _IMPORT_ERROR = ""


if sl is not None:

    class CodeChunkSchema(sl.Schema):
        """A single function or code block from the user's project."""

        id: sl.IdField
        session_id: sl.String
        file_path: sl.String
        function_name: sl.String
        code_snippet: sl.String
        dependencies: sl.String
        docstring: sl.String
        file_type: sl.String
        layer: sl.String
        module: sl.String
        complexity: sl.Integer
        line_count: sl.Integer
        line_start: sl.Integer
        line_end: sl.Integer


_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")


def _tokenize(text: str) -> List[str]:
    """Split text into lower-case words and snake_case parts."""

    words: List[str] = []
    for raw in _TOKEN_RE.findall(text or ""):
        lowered = raw.lower()
        words.append(lowered)
        if "_" in lowered:
            words.extend(part for part in lowered.split("_") if part)
    return words


class CodeIndex:
    """Vector index for code chunks, with a keyword fallback."""

    def __init__(self) -> None:
        self.backend = "keyword"
        self.status = "fallback"
        self.error = _IMPORT_ERROR or "Superlinked is not installed."
        self.focus_presets = FOCUS_PRESETS
        self._app: Any = None
        self._queries: Dict[str, Any] = {}
        self._schema: Any = None
        self._source: Any = None
        self._chunks: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._tokens: Dict[str, Dict[str, List[str]]] = {}
        self._lock = threading.Lock()
        # Superlinked patches the event loop. Serialize engine calls, and never
        # run them on a server loop such as uvloop.
        self._engine_lock = threading.RLock()
        self._init_superlinked()

    @staticmethod
    def _off_loop(call: Callable[[], Any]) -> Any:
        """Run a Superlinked call away from a running asyncio loop."""

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return call()
        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(call).result()

    # ---------------------------------------------------------------- setup
    def _init_superlinked(self) -> None:
        if sl is None:
            logger.warning("Superlinked import failed: %s", _IMPORT_ERROR)
            return
        try:
            schema = CodeChunkSchema()
            text_space = sl.TextSimilaritySpace(
                text=schema.code_snippet, model=EMBEDDING_MODEL
            )
            doc_space = sl.TextSimilaritySpace(
                text=schema.docstring, model=EMBEDDING_MODEL
            )
            kind_space = sl.CategoricalSimilaritySpace(
                category_input=schema.file_type, categories=FILE_TYPES
            )
            layer_space = sl.CategoricalSimilaritySpace(
                category_input=schema.layer, categories=LAYERS
            )
            # Bigger, more complex functions get a higher score in this space.
            complexity_space = sl.NumberSpace(
                number=schema.complexity,
                min_value=1,
                max_value=80,
                mode=sl.Mode.MAXIMUM,
            )
            spaces = [text_space, doc_space, kind_space, layer_space, complexity_space]
            index = sl.Index(
                spaces,
                fields=[
                    schema.session_id,
                    schema.file_path,
                    schema.function_name,
                    schema.code_snippet,
                    schema.dependencies,
                    schema.docstring,
                    schema.file_type,
                    schema.layer,
                    schema.module,
                    schema.complexity,
                    schema.line_count,
                    schema.line_start,
                    schema.line_end,
                ],
            )
            source = sl.InMemorySource(schema)
            executor = sl.InMemoryExecutor(sources=[source], indices=[index])
            self._app = executor.run()

            # One query per focus preset. The weights differ per preset, so the
            # UI can change the ranking without a server restart.
            for name, preset in FOCUS_PRESETS.items():
                weights = preset["weights"]
                self._queries[name] = (
                    sl.Query(
                        index,
                        weights={
                            text_space: weights["text"],
                            doc_space: weights["doc"],
                            kind_space: weights["kind"],
                            layer_space: weights["layer"],
                            complexity_space: weights["complexity"],
                        },
                    )
                    .find(schema)
                    .similar(text_space, sl.Param("query_text"))
                    .limit(40)
                )
            self._schema = schema
            self._source = source
            self.backend = "superlinked"
            self.status = "ready"
            self.error = ""
            logger.info(
                "Superlinked index ready with model %s, spaces: text, doc, file type, layer, complexity",
                EMBEDDING_MODEL,
            )
        except Exception as exc:  # pragma: no cover - depends on the install
            self.error = f"Superlinked could not start: {exc}"
            logger.warning(self.error)
            self.backend = "keyword"
            self.status = "fallback"
            self._app = None
            self._queries = {}

    # ---------------------------------------------------------------- write
    def add_chunks(self, session_id: str, chunks: Iterable[Dict[str, Any]]) -> int:
        """Add chunks for one upload. Returns the number of stored chunks."""

        rows: List[Dict[str, Any]] = []
        local: Dict[str, Dict[str, Any]] = {}
        token_map: Dict[str, List[str]] = {}

        for chunk in chunks:
            chunk_id = str(chunk["id"])
            row = {
                "id": chunk_id,
                "session_id": session_id,
                "file_path": chunk.get("file_path", ""),
                "function_name": chunk.get("function_name", ""),
                "code_snippet": chunk.get("code_snippet", ""),
                "dependencies": chunk.get("dependencies", ""),
                "docstring": chunk.get("docstring", "") or "no docstring",
                "file_type": chunk.get("file_type", "other"),
                "layer": chunk.get("layer", "other"),
                "module": chunk.get("module", ""),
                "complexity": max(1, min(80, int(chunk.get("complexity", 1) or 1))),
                "line_count": max(1, int(chunk.get("line_count", 1) or 1)),
                "line_start": int(chunk.get("line_start", 0) or 0),
                "line_end": int(chunk.get("line_end", 0) or 0),
            }
            rows.append(row)
            local[chunk_id] = dict(row)
            token_map[chunk_id] = _tokenize(
                " ".join(
                    [
                        row["file_path"],
                        row["function_name"],
                        row["code_snippet"],
                        row["dependencies"],
                        row["docstring"],
                        row["layer"],
                    ]
                )
            )

        with self._lock:
            self._chunks[session_id] = local
            self._tokens[session_id] = token_map

        if self._app is not None and rows:
            try:
                # Superlinked accepts plain dicts for an InMemorySource.
                with self._engine_lock:
                    self._off_loop(lambda: self._source.put(rows))
            except Exception as exc:  # pragma: no cover
                logger.warning("Superlinked put failed, using keyword fallback: %s", exc)
                self.error = f"Superlinked put failed: {exc}"
                self.backend = "keyword"
                self.status = "fallback"
                self._app = None
                self._queries = {}
                return len(local)

        return len(local)

    # ---------------------------------------------------------------- read
    def search(
        self,
        query: str,
        session_id: str,
        limit: int = 6,
        file_type: Optional[str] = None,
        focus: str = "balanced",
        exclude_ids: Optional[Iterable[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Return the most relevant chunks, with a score and a layer."""

        with self._lock:
            local = dict(self._chunks.get(session_id, {}))

        if not local:
            return []

        focus = focus if focus in FOCUS_PRESETS else "balanced"
        preset = FOCUS_PRESETS[focus]
        weights = preset["weights"]
        total_weight = sum(weights.values()) or 1.0
        skip = {str(item) for item in (exclude_ids or [])}
        ranked = self._vector_scores(query, focus)
        top_raw = max([score for _, score in ranked] or [0.0])
        results: List[Dict[str, Any]] = []
        seen: set = set()

        def push(chunk_id: str, similarity: float, source: str) -> None:
            chunk = local.get(chunk_id)
            if chunk is None or chunk_id in seen or chunk_id in skip:
                return
            if file_type and chunk.get("file_type") != file_type:
                return
            similarity = max(0.0, min(1.0, float(similarity)))
            size = min(1.0, max(0.0, (float(chunk.get("complexity", 1)) - 1.0) / 20.0))
            prior = LAYER_PRIOR.get(str(chunk.get("layer", "other")), 0.3)
            blended = (
                weights["text"] * similarity
                + weights["doc"] * similarity * 0.8
                + weights["kind"] * 0.35
                + weights["layer"] * prior
                + weights["complexity"] * size
            ) / total_weight
            item = dict(chunk)
            item["score"] = round(max(0.0, min(1.0, blended)), 4)
            item["score_pct"] = round(item["score"] * 100, 1)
            item["similarity"] = round(similarity, 4)
            item["match"] = source
            item["focus"] = focus
            results.append(item)
            seen.add(chunk_id)

        for chunk_id, raw in ranked:
            push(
                chunk_id,
                (raw / top_raw) if top_raw > 0 else 0.0,
                "superlinked" if self._app is not None else "keyword",
            )

        if len(results) < limit:
            for chunk, score in self._keyword_rank(query, session_id):
                push(chunk["id"], score, "keyword")

        # Re-rank on the blended score so each focus preset changes the order.
        results.sort(key=lambda item: item["score"], reverse=True)
        return results[:limit]

    def _vector_scores(self, query: str, focus: str) -> List[Tuple[str, float]]:
        if self._app is None:
            return []
        preset_query = self._queries.get(focus) or self._queries.get("balanced")
        if preset_query is None:
            return []
        try:
            with self._engine_lock:
                result = self._off_loop(
                    lambda: self._app.query(preset_query, query_text=query or "code")
                )
            entries = getattr(result, "entries", None)
            if entries is not None:
                scored = [
                    (
                        str(entry.id),
                        float(getattr(getattr(entry, "metadata", None), "score", 0.0) or 0.0),
                    )
                    for entry in entries
                ]
                scored.sort(key=lambda pair: pair[1], reverse=True)
                return scored
            # Older versions expose a DataFrame.
            frame = result.to_pandas()
            if frame is None or len(frame) == 0:
                return []
            if "id" in frame.columns:
                return [(str(value), 0.5) for value in frame["id"].tolist()]
            return [(str(value), 0.5) for value in frame.iloc[:, 0].tolist()]
        except Exception as exc:  # pragma: no cover
            logger.warning("Superlinked query failed, using keyword fallback: %s", exc)
            self.error = f"Superlinked query failed: {exc}"
            self.backend = "keyword"
            self.status = "fallback"
            self._app = None
            self._queries = {}
            return []

    def _keyword_rank(self, query: str, session_id: str) -> List[Tuple[Dict[str, Any], float]]:
        with self._lock:
            local = self._chunks.get(session_id, {})
            token_map = self._tokens.get(session_id, {})

        wanted = set(_tokenize(query))
        if not wanted:
            return []

        scored: List[Tuple[Dict[str, Any], float]] = []
        best = 1.0
        for chunk_id, tokens in token_map.items():
            if not tokens:
                continue
            haystack = set(tokens)
            hits = len(wanted & haystack)
            if hits == 0:
                continue
            # A small boost for name / path matches keeps answers practical.
            chunk = local[chunk_id]
            boost = 0.0
            name = (chunk.get("function_name") or "").lower()
            path = (chunk.get("file_path") or "").lower()
            for word in wanted:
                if word and word in name:
                    boost += 1.2
                elif word and word in path:
                    boost += 0.4
            score = hits + boost
            best = max(best, score)
            scored.append((chunk, score))

        scored.sort(key=lambda pair: pair[1], reverse=True)
        return [(chunk, 0.35 + 0.6 * (score / best)) for chunk, score in scored]

    # ---------------------------------------------------------------- misc
    def stats(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            total = len(self._chunks.get(session_id, {}))
        return {"chunks": total, "backend": self.backend, "status": self.status}

    def drop_session(self, session_id: str) -> None:
        with self._lock:
            self._chunks.pop(session_id, None)
            self._tokens.pop(session_id, None)


# One shared engine for the whole process.
code_index = CodeIndex()
