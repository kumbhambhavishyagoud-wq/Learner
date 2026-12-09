"""Code reading, bug finding and agent answers.

The agent has three layers:

1. ``scan_project`` reads the uploaded files with Python's ``ast`` module and
   builds a call graph. This works without any API key.
2. ``superlinked_index.CodeIndex`` stores the chunks and finds the code that
   matches a question.
3. ``ask_llm`` adds an optional natural-language answer from OpenAI, a local
   Ollama server, or any OpenAI-compatible API.

Everything keeps exact file names and line numbers so the UI can point at the
problem.
"""

import ast
import builtins
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import requests

from superlinked_index import code_index

logger = logging.getLogger(__name__)

CODE_EXTENSIONS = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".html": "html",
    ".htm": "html",
    ".css": "css",
    ".scss": "css",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".sql": "sql",
    ".md": "markdown",
    ".sh": "shell",
    ".toml": "other",
    ".env": "other",
}

PARSE_EXTENSIONS = {".py", ".js", ".jsx", ".mjs", ".ts", ".tsx"}

SKIP_DIRS = {
    ".git",
    ".hg",
    ".svn",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "env",
    ".env",
    "dist",
    "build",
    ".next",
    ".nuxt",
    "coverage",
    ".pytest_cache",
    ".mypy_cache",
    "target",
    "vendor",
    ".idea",
    ".vscode",
    "site-packages",
    "migrations",
}

SKIP_FILE_NAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "pipfile.lock",
}

MAX_FILES = 300
MAX_FILE_BYTES = 400_000
MAX_TOTAL_BYTES = 12_000_000

ENTRY_DECORATORS = ("app.get", "app.post", "app.put", "app.patch", "app.delete",
                    "router.get", "router.post", "router.put", "router.patch",
                    "router.delete", "app.route", "bp.route", "blueprint.route",
                    "@app.", "@router.", "route(", "get(", "post(")

HTTP_METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def _safe_text(data: bytes) -> Optional[str]:
    """Return text if the bytes look like source code, else None."""

    if b"\x00" in data[:4096]:
        return None
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return None


def file_type_for(path: str) -> str:
    lowered = path.lower()
    for ext, kind in CODE_EXTENSIONS.items():
        if lowered.endswith(ext):
            return kind
    return "other"


def module_name_for(path: str) -> str:
    clean = path.replace("\\", "/")
    for ext in CODE_EXTENSIONS:
        if clean.endswith(ext):
            clean = clean[: -len(ext)]
            break
    return clean.replace("/", ".").strip(".")


def _short(text: str, limit: int = 60) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _load_env_file() -> None:
    """Read a local .env file once, so the demo works without exports."""

    path = Path(__file__).resolve().parent / ".env"
    if not path.exists():
        return
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return
    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'").strip()
        if key and value and not os.getenv(key):
            os.environ[key] = value


_load_env_file()

# Architecture layers, used by the categorical space and the UI badges.
_LAYER_RULES: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("route", ("routes", "route", "router", "controllers", "controller", "api", "handlers", "endpoints")),
    ("service", ("services", "service", "domain", "business", "usecase", "use_case")),
    ("db", ("db", "database", "models", "model", "repository", "repositories", "dao", "orm", "schema")),
    ("utility", ("utils", "util", "helpers", "helper", "lib", "common", "shared")),
    ("ui", ("frontend", "static", "templates", "components", "pages", "assets", "public", "css")),
    ("test", ("tests", "test", "spec", "specs", "__tests__")),
)


def _layer_for(path: str) -> str:
    """Guess the architecture layer of a file from its path."""

    lowered = path.lower().replace("\\", "/")
    parts = [part for part in re.split(r"[/._-]", lowered) if part]
    for layer, words in _LAYER_RULES:
        if any(part in words for part in parts):
            return layer
    if lowered.endswith((".html", ".css", ".jsx", ".tsx")):
        return "ui"
    return "other"


def _complexity(body: str) -> int:
    """Rough cyclomatic complexity: one plus the number of branches."""

    branches = re.findall(
        r"\b(?:if|elif|for|while|except|case|catch|switch|and|or)\b", body or ""
    )
    return max(1, min(80, 1 + len(branches)))


def _looks_like_sql(text: str) -> bool:
    return bool(
        re.search(
            r"\b(select|insert\s+into|update|delete\s+from|create\s+table|drop\s+table)\b",
            text or "",
            re.I,
        )
    )


def _sql_text(node: Any) -> Tuple[str, bool]:
    """Return (SQL text, is_built_at_runtime) for one argument node."""

    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value, False
    if isinstance(node, ast.JoinedStr):
        parts = []
        for value in node.values:
            if isinstance(value, ast.Constant):
                parts.append(str(value.value))
            else:
                parts.append("{?}")
        return "".join(parts), True
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod)):
        left, _ = _sql_text(node.left)
        return left, True
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        left, _ = _sql_text(node.func.value)
        return left, True
    return "", False


# --------------------------------------------------------------------------
# Python parsing
# --------------------------------------------------------------------------
class _PythonVisitor(ast.NodeVisitor):
    def __init__(self, path: str, lines: List[str]) -> None:
        self.path = path
        self.lines = lines
        self.functions: List[Dict[str, Any]] = []
        self.imports: List[Dict[str, Any]] = []
        self.imported_names: Dict[str, str] = {}
        self.global_names: Set[str] = set()
        self.calls: List[Dict[str, Any]] = []
        self._stack: List[Dict[str, Any]] = []

    # -- names -------------------------------------------------------------
    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            local = alias.asname or alias.name.split(".")[0]
            self.imported_names[local] = alias.name
            self.global_names.add(local)
            self.imports.append(
                {
                    "module": alias.name,
                    "name": None,
                    "alias": alias.asname,
                    "line": node.lineno,
                    "path": self.path,
                }
            )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = ("." * node.level) + (node.module or "")
        for alias in node.names:
            if alias.name == "*":
                continue
            local = alias.asname or alias.name
            self.imported_names[local] = module
            self.global_names.add(local)
            self.imports.append(
                {
                    "module": module,
                    "name": alias.name,
                    "alias": alias.asname,
                    "line": node.lineno,
                    "path": self.path,
                    "relative": node.level or 0,
                }
            )
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.global_names.add(node.name)
        self.generic_visit(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            for name in ast.walk(target):
                if isinstance(name, ast.Name):
                    self.global_names.add(name.id)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if isinstance(node.target, ast.Name):
            self.global_names.add(node.target.id)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._handle_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._handle_function(node)

    def _handle_function(self, node: Any) -> None:
        decorators = []
        for decorator in node.decorator_list:
            try:
                decorators.append(ast.unparse(decorator))
            except Exception:
                decorators.append(getattr(decorator, "id", ""))
        if self._stack:
            parent = self._stack[-1]
            qualname = f"{parent['name']}.{node.name}"
        else:
            qualname = node.name
        record: Dict[str, Any] = {
            "name": node.name,
            "qualname": qualname,
            "path": self.path,
            "line": node.lineno,
            "end_line": getattr(node, "end_lineno", node.lineno) or node.lineno,
            "docstring": (ast.get_docstring(node) or "").strip(),
            "decorators": decorators,
            "args": [arg.arg for arg in node.args.args],
            "is_async": isinstance(node, ast.AsyncFunctionDef),
            "calls": [],
            "body": "\n".join(self.lines[node.lineno - 1 : node.end_lineno]),
            "class": self._stack[-1]["name"] if self._stack else None,
        }
        self.global_names.add(node.name)
        self.functions.append(record)
        self._stack.append(record)
        for child in node.body:
            self.visit(child)
        # Calls made in default arguments and decorators still count.
        for decorator in node.decorator_list:
            for sub in ast.walk(decorator):
                if isinstance(sub, ast.Call):
                    self._record_call(sub, record)
        self._stack.pop()

    def visit_Call(self, node: ast.Call) -> None:
        if self._stack:
            self._record_call(node, self._stack[-1])
        self.generic_visit(node)

    def _record_call(self, node: ast.Call, owner: Dict[str, Any]) -> None:
        func = node.func
        name = None
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute):
            name = func.attr
            try:
                base = ast.unparse(func.value)
                if base not in ("self", "cls"):
                    name = f"{base}.{func.attr}"
            except Exception:
                pass
        if not name:
            return
        call = {
            "name": name,
            "line": node.lineno,
            "path": self.path,
            "caller": owner,
        }
        owner["calls"].append(call)
        self.calls.append(call)


def _parse_python(path: str, source: str) -> Dict[str, Any]:
    lines = source.splitlines()
    result: Dict[str, Any] = {
        "path": path,
        "functions": [],
        "imports": [],
        "calls": [],
        "global_names": set(),
        "imported_names": {},
        "syntax_error": None,
        "lines": lines,
    }
    try:
        tree = ast.parse(source, filename=path)
    except SyntaxError as exc:
        result["syntax_error"] = {
            "message": exc.msg or "invalid syntax",
            "line": exc.lineno or 1,
            "offset": exc.offset or 0,
            "text": (exc.text or "").strip(),
        }
        # Still show functions above the error when possible.
        try:
            lines[exc.lineno - 1] = ""
            partial = ast.parse("\n".join(lines), filename=path)
        except Exception:
            return result
        tree = partial

    visitor = _PythonVisitor(path, lines)
    visitor.visit(tree)
    result["functions"] = visitor.functions
    result["imports"] = visitor.imports
    result["calls"] = visitor.calls
    result["global_names"] = visitor.global_names
    result["imported_names"] = visitor.imported_names
    if isinstance(tree, ast.Module) and tree.body:
        first = tree.body[0]
        if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
            if isinstance(first.value.value, str):
                result["module_docstring"] = first.value.value.strip()
    return result


# --------------------------------------------------------------------------
# JavaScript / TypeScript parsing (light weight on purpose)
# --------------------------------------------------------------------------
_JS_FUNC_RE = re.compile(
    r"^\s*(?:export\s+)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)",
    re.MULTILINE,
)
_JS_ARROW_RE = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\(([^)]*)\)|([A-Za-z_$][\w$]*))\s*=>",
    re.MULTILINE,
)
_JS_METHOD_RE = re.compile(
    r"^\s*(?:async\s+)?([A-Za-z_$][\w$]*)\s*\(([^)]*)\)\s*\{", re.MULTILINE
)
_JS_IMPORT_RE = re.compile(
    r"^\s*import\s+(?:\{([^}]*)\}|([A-Za-z_$][\w$]*))\s+from\s+['\"]([^'\"]+)['\"]",
    re.MULTILINE,
)
_JS_REQUIRE_RE = re.compile(r"require\(\s*['\"]([^'\"]+)['\"]\s*\)")
_JS_CALL_RE = re.compile(r"(?<![\w.$])([A-Za-z_$][\w$]*)\s*\(")

JS_KEYWORDS = {
    "if", "for", "while", "switch", "catch", "return", "function", "await", "new",
    "typeof", "instanceof", "super", "this", "constructor", "do", "else", "try",
    "throw", "delete", "void", "yield", "async", "import", "export", "class",
    "const", "let", "var", "case", "break", "continue", "in", "of",
}


def _parse_javascript(path: str, source: str) -> Dict[str, Any]:
    lines = source.splitlines()

    def line_of(offset: int) -> int:
        return source.count("\n", 0, offset) + 1

    functions: List[Dict[str, Any]] = []
    seen: Set[Tuple[str, int]] = set()

    def add(name: str, offset: int, args: str) -> None:
        line = line_of(offset)
        if (name, line) in seen:
            return
        seen.add((name, line))
        # Find the closing brace by counting braces from the function start.
        depth = 0
        end_line = line
        started = False
        for number in range(line - 1, len(lines)):
            for char in lines[number]:
                if char == "{":
                    depth += 1
                    started = True
                elif char == "}":
                    depth -= 1
            if started and depth <= 0:
                end_line = number + 1
                break
        body = "\n".join(lines[line - 1 : end_line])
        functions.append(
            {
                "name": name,
                "qualname": name,
                "path": path,
                "line": line,
                "end_line": max(end_line, line),
                "docstring": _js_leading_comment(lines, line),
                "decorators": [],
                "args": [a.strip() for a in args.split(",") if a.strip()],
                "is_async": "async" in lines[line - 1],
                "calls": [],
                "body": body,
                "class": None,
            }
        )

    for match in _JS_FUNC_RE.finditer(source):
        add(match.group(1), match.start(), match.group(2))
    for match in _JS_ARROW_RE.finditer(source):
        add(match.group(1), match.start(), match.group(2) or match.group(3) or "")
    for match in _JS_METHOD_RE.finditer(source):
        name = match.group(1)
        if name in JS_KEYWORDS or name in {"function"}:
            continue
        add(name, match.start(), match.group(2))

    imports: List[Dict[str, Any]] = []
    imported_names: Dict[str, str] = {}
    for match in _JS_IMPORT_RE.finditer(source):
        module = match.group(3)
        names = match.group(1) or match.group(2) or ""
        imports.append(
            {
                "module": module,
                "name": None,
                "alias": None,
                "line": line_of(match.start()),
                "path": path,
            }
        )
        for part in names.split(","):
            local = part.strip().split(" as ")[-1].strip()
            if local:
                imported_names[local] = module
    for match in _JS_REQUIRE_RE.finditer(source):
        imports.append(
            {
                "module": match.group(1),
                "name": None,
                "alias": None,
                "line": line_of(match.start()),
                "path": path,
            }
        )

    calls: List[Dict[str, Any]] = []
    declared = {fn["name"] for fn in functions} | set(imported_names)
    for function in functions:
        start, end = function["line"], function["end_line"]
        segment = "\n".join(lines[start - 1 : end])
        for match in _JS_CALL_RE.finditer(segment):
            name = match.group(1)
            if name in JS_KEYWORDS or name in {"fetch", "console"}:
                continue
            if name == function["name"]:
                continue
            call = {
                "name": name,
                "line": start + segment.count("\n", 0, match.start()),
                "path": path,
                "caller": function,
            }
            if name not in {c["name"] for c in function["calls"]}:
                function["calls"].append(call)
                calls.append(call)
    # Remove obvious DOM / built-in noise from the graph.
    noise = {"querySelector", "getElementById", "addEventListener", "toString",
             "toFixed", "map", "filter", "forEach", "join", "push", "split",
             "then", "catch", "json", "log", "warn", "error", "setItem",
             "getItem", "stringify", "parse", "keys", "values", "entries"}

    for function in functions:
        function["calls"] = [c for c in function["calls"] if c["name"] not in noise]

    return {
        "path": path,
        "functions": functions,
        "imports": imports,
        "calls": calls,
        "global_names": declared,
        "imported_names": imported_names,
        "syntax_error": None,
        "lines": lines,
        "declared": declared,
    }


def _js_leading_comment(lines: List[str], line_no: int) -> str:
    index = line_no - 2
    collected: List[str] = []
    while index >= 0:
        text = lines[index].strip()
        if text.startswith("//") or text.startswith("*") or text.startswith("/*"):
            collected.insert(0, text.lstrip("/* ").strip())
            index -= 1
            continue
        if text == "":
            index -= 1
            continue
        break
    return " ".join(part for part in collected if part)


# --------------------------------------------------------------------------
# Project scan
# --------------------------------------------------------------------------
def scan_project(files: Dict[str, str], session_id: str) -> Dict[str, Any]:
    """Parse all files, build the graph, find bugs, index the chunks."""

    parsed: Dict[str, Dict[str, Any]] = {}
    skipped: List[str] = []
    bugs: List[Dict[str, Any]] = []

    for path in sorted(files):
        ext = os.path.splitext(path)[1].lower()
        if ext not in CODE_EXTENSIONS:
            skipped.append(path)
            continue
        source = files[path]
        if ext == ".py":
            info = _parse_python(path, source)
        elif ext in {".js", ".jsx", ".mjs", ".ts", ".tsx"}:
            info = _parse_javascript(path, source)
        else:
            info = {"path": path, "functions": [], "imports": [], "calls": [],
                    "lines": source.splitlines(), "syntax_error": None,
                    "global_names": set(), "imported_names": {}}
        info["source"] = source
        info["file_type"] = file_type_for(path)
        info["module"] = module_name_for(path)
        parsed[path] = info

    # All function names in the project, used to resolve calls.
    by_name: Dict[str, List[Dict[str, Any]]] = {}
    for info in parsed.values():
        for function in info["functions"]:
            by_name.setdefault(function["name"], []).append(function)

    project_modules = {info["module"] for info in parsed.values()}
    project_dirs = {p.split("/")[0] for p in parsed if "/" in p}

    # ------------------------------------------------------------ edges
    nodes: List[Dict[str, Any]] = []
    node_by_function: Dict[int, Dict[str, Any]] = {}
    for path, info in parsed.items():
        for function in info["functions"]:
            node_id = f"n{len(nodes) + 1}"
            node = {
                "id": node_id,
                "label": f"{function['name']}()",
                "function": function["name"],
                "qualname": function["qualname"],
                "file": path,
                "line": function["line"],
                "end_line": function["end_line"],
                "module": info["module"],
                "file_type": info["file_type"],
                "docstring": function["docstring"],
                "code": function["body"],
                "decorators": function["decorators"],
                "args": function["args"],
                "entry": _is_entry(function),
                "route": _route_of(function),
            }
            nodes.append(node)
            node_by_function[id(function)] = node

    edges: List[Dict[str, Any]] = []
    unresolved: List[Dict[str, Any]] = []
    edge_keys: Set[Tuple[str, str]] = set()

    for path, info in parsed.items():
        definitions = {fn["name"]: fn for fn in info["functions"]}
        for call in info["calls"]:
            caller_node = node_by_function.get(id(call["caller"]))
            if caller_node is None:
                continue
            target = _resolve_call(
                call["name"],
                path,
                info,
                parsed,
                definitions,
                by_name,
                project_modules,
            )
            if target is None:
                if _looks_local(call["name"], info, parsed):
                    unresolved.append(
                        {
                            "name": call["name"],
                            "file": path,
                            "line": call["line"],
                        }
                    )
                continue
            target_node = node_by_function.get(id(target))
            if target_node is None or target_node["id"] == caller_node["id"]:
                continue
            key = (caller_node["id"], target_node["id"])
            if key in edge_keys:
                continue
            edge_keys.add(key)
            edges.append(
                {
                    "source": caller_node["id"],
                    "target": target_node["id"],
                    "line": call["line"],
                    "label": "",
                }
            )

    # ------------------------------------------------------------ bugs
    for path, info in parsed.items():
        if info.get("syntax_error"):
            error = info["syntax_error"]
            bugs.append(
                {
                    "id": f"bug{len(bugs) + 1}",
                    "severity": "error",
                    "kind": "syntax",
                    "file": path,
                    "line": error["line"],
                    "title": "Python cannot read this file",
                    "detail": f'The parser stopped at "{_short(error["message"], 120)}". Every import of this file fails.',
                    "fix": "Add the missing symbol, for example a ':' after the function header.",
                    "code": error.get("text", ""),
                }
            )
        bugs.extend(_detect_bugs(path, info, parsed, project_modules, by_name))
        bugs.extend(_detect_undefined_calls(path, info, unresolved, by_name))

    # De-duplicate bugs by (file, line, kind).
    unique: Dict[Tuple[str, int, str], Dict[str, Any]] = {}
    for bug in bugs:
        key = (bug["file"], bug["line"], bug["kind"])
        if key not in unique:
            unique[key] = bug
    bugs = list(unique.values())
    severity_rank = {"error": 0, "warning": 1, "info": 2}
    bugs.sort(key=lambda b: (severity_rank.get(b["severity"], 3), b["file"], b["line"]))
    for index, bug in enumerate(bugs, start=1):
        bug["id"] = f"bug{index}"

    # ------------------------------------------------------------ chunks
    chunks = _build_chunks(parsed)
    stored = code_index.add_chunks(session_id, chunks)

    # One Superlinked query for all bug text, so every bug card shows the match
    # score and layer of the function it lives in.
    _attach_fix_patches(bugs, parsed)
    _attach_retrieval_scores(bugs, session_id)

    mermaid = build_mermaid(nodes, edges)
    flow = build_flow(nodes, edges, bugs)

    return {
        "session_id": session_id,
        "files": [
            {
                "path": path,
                "type": file_type_for(path),
                "lines": len(info["lines"]),
                "functions": len(info["functions"]),
                "has_error": bool(info.get("syntax_error")),
            }
            for path, info in parsed.items()
        ],
        "skipped_files": skipped[:40],
        "nodes": nodes,
        "edges": edges,
        "bugs": bugs,
        "flow": flow,
        "mermaid": mermaid,
        "stats": {
            "file_count": len(parsed),
            "function_count": len(nodes),
            "edge_count": len(edges),
            "bug_count": len(bugs),
            "error_count": sum(1 for b in bugs if b["severity"] == "error"),
            "warning_count": sum(1 for b in bugs if b["severity"] == "warning"),
            "chunks": stored,
            "retriever": code_index.backend,
            "layers": _count_layers(chunks),
            "spaces": ["code text", "docstring", "file type", "layer", "complexity"],
        },
        "summary": build_summary(parsed, nodes, bugs, flow),
        "imports": [
            {"file": info["path"], **imp}
            for info in parsed.values()
            for imp in info["imports"]
        ],
    }


def _is_entry(function: Dict[str, Any]) -> bool:
    if function["name"] == "main":
        return True
    for decorator in function["decorators"]:
        lowered = decorator.lower()
        if any(token in lowered for token in ("app.", "router.", "route", "blueprint", "get(", "post(")):
            return True
    return False


def _route_of(function: Dict[str, Any]) -> Optional[Dict[str, str]]:
    for decorator in function["decorators"]:
        match = re.search(r'(\w+)\.(get|post|put|patch|delete|route)\(\s*["\']([^"\']+)', decorator, re.I)
        if match:
            method = match.group(2).upper()
            if method == "ROUTE":
                method = "ANY"
            return {"method": method, "path": match.group(3)}
    return None


def _resolve_call(
    name: str,
    path: str,
    info: Dict[str, Any],
    parsed: Dict[str, Any],
    definitions: Dict[str, Any],
    by_name: Dict[str, List[Dict[str, Any]]],
    project_modules: Set[str],
) -> Optional[Dict[str, Any]]:
    """Find the function a call points to, or None."""

    plain = name.split(".")[-1]
    # 1. Same file.
    if plain in definitions and definitions[plain] is not None:
        return definitions[plain]
    # 2. Imported symbol.
    module = info.get("imported_names", {}).get(plain)
    if module:
        cleaned = module.lstrip(".").replace("/", ".")
        candidates = [
            parsed[p]["functions"]
            for p in parsed
            if parsed[p]["module"].endswith(cleaned) or parsed[p]["module"] == cleaned
        ]
        for functions in candidates:
            for function in functions:
                if function["name"] == plain:
                    return function
    # 3. Unique match in the project.
    matches = by_name.get(plain, [])
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        return matches[0]
    return None


def _looks_local(name: str, info: Dict[str, Any], parsed: Dict[str, Any]) -> bool:
    """True when a call looks like a project function that is missing."""

    plain = name.split(".")[-1]
    if plain in _BUILTIN_NAMES or "." in name:
        return False
    if plain in info.get("global_names", set()):
        return False
    if plain in info.get("imported_names", {}):
        return False
    return plain.isidentifier()


_BUILTIN_NAMES = set(dir(builtins)) | {
    "app", "router", "print", "len", "range", "str", "int", "float", "dict",
    "list", "set", "tuple", "open", "super", "self", "cls", "main",
}


def _detect_bugs(
    path: str,
    info: Dict[str, Any],
    parsed: Dict[str, Any],
    project_modules: Set[str],
    by_name: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    bugs: List[Dict[str, Any]] = []
    source = info.get("source", "")
    lines = info.get("lines", [])
    tree = None
    if info["file_type"] == "python" and not info.get("syntax_error"):
        try:
            tree = ast.parse(source)
        except SyntaxError:
            tree = None

    def add(severity: str, kind: str, line: int, title: str, detail: str, fix: str) -> None:
        snippet = ""
        if 0 < line <= len(lines):
            snippet = lines[line - 1].strip()
        bugs.append(
            {
                "id": "",
                "severity": severity,
                "kind": kind,
                "file": path,
                "line": max(1, line),
                "title": title,
                "detail": detail,
                "fix": fix,
                "code": snippet,
            }
        )

    # ---------------------------------------------------- imports
    for imp in info.get("imports", []):
        module = imp["module"]
        top = module.lstrip(".").split(".")[0].split("/")[0]
        relative = module.startswith(".")
        local = (
            relative
            or module.replace(".", "/") in {p[: -3] for p in parsed if p.endswith(".py")}
            or top in {info["module"].split(".")[0] for info in parsed.values()}
            or top in {p.split("/")[0] for p in parsed}
        )
        if not local:
            continue
        target_paths = [
            p
            for p in parsed
            if parsed[p]["module"] == module.lstrip(".")
            or parsed[p]["module"].endswith(module.lstrip(".").replace(".", "/").split("/")[-1])
        ]
        if relative:
            base_dir = os.path.dirname(path)
            cleaned = os.path.normpath(os.path.join(base_dir, module.lstrip(".").replace(".", "/")))
            target_paths = [
                p
                for p in parsed
                if p.endswith(cleaned.replace("\\", "/") + ".py")
                or p.endswith(cleaned.replace("\\", "/") + "/__init__.py")
            ] or target_paths
        if not target_paths:
            add(
                "error",
                "import",
                imp["line"],
                "Import points to a file that does not exist",
                f'This file imports "{module}", but no matching module is in the uploaded project.',
                "Create the module, or correct the import name.",
            )
            continue
        target = parsed.get(target_paths[0])
        if target and target.get("syntax_error"):
            add(
                "error",
                "import",
                imp["line"],
                "Import reaches a file with a syntax error",
                f'"{module}" cannot load because {target_paths[0]} has a syntax error on line {target["syntax_error"]["line"]}.',
                "Fix the syntax error in the imported file first.",
            )
            continue
        if imp.get("name") and target:
            names = {fn["name"] for fn in target["functions"]} | target.get("global_names", set())
            if imp["name"] not in names and imp["name"] not in ("*",):
                add(
                    "error",
                    "import",
                    imp["line"],
                    f"Imported name '{imp['name']}' is not defined",
                    f'{target_paths[0]} does not define "{imp["name"]}". The server stops with ImportError when it starts.',
                    f'Define "{imp["name"]}" in {target_paths[0]}, or import a name that exists.',
                )

    if tree is None:
        return bugs

    for node in ast.walk(tree):
        # Mutable default arguments.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for default in node.args.defaults + [d for d in node.args.kw_defaults if d]:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    add(
                        "warning",
                        "logic",
                        getattr(default, "lineno", node.lineno),
                        "List or dict used as a default argument",
                        f'"{node.name}" shares one object between calls. Data from an earlier call stays in the list.',
                        "Use None as the default, then create the list inside the function.",
                    )
                elif isinstance(default, ast.Call) and isinstance(default.func, ast.Name):
                    if default.func.id in {"list", "dict", "set"}:
                        add(
                            "warning",
                            "logic",
                            getattr(default, "lineno", node.lineno),
                            "List or dict used as a default argument",
                            f'"{node.name}" shares one object between calls. Data from an earlier call stays in the list.',
                            "Use None as the default, then create the list inside the function.",
                        )
        # Bare except.
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            only_pass = len(node.body) == 1 and isinstance(node.body[0], ast.Pass)
            add(
                "warning" if only_pass else "info",
                "logic",
                node.lineno,
                "Bare 'except' catches every error",
                "This also hides KeyboardInterrupt and your own bugs. "
                + ("The body only runs 'pass', so the error disappears silently." if only_pass else ""),
                "Catch the exact error type, for example 'except ValueError:'.",
            )
        # == None
        if isinstance(node, ast.Compare):
            for op, comparator in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(comparator, ast.Constant):
                    if comparator.value is None:
                        add(
                            "info",
                            "style",
                            node.lineno,
                            "Use 'is None' instead of '== None'",
                            "Both usually work, but 'is None' is the correct test for None.",
                            "Change '== None' to 'is None', and '!= None' to 'is not None'.",
                        )
        # Division by len(x) can fail on an empty list.
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            right = node.right
            if isinstance(right, ast.Call) and isinstance(right.func, ast.Name) and right.func.id == "len":
                add(
                    "warning",
                    "runtime",
                    node.lineno,
                    "Possible division by zero",
                    "This divides by the length of a value. When the value is empty, Python raises ZeroDivisionError.",
                    "Check for an empty value first and return 0 or a clear error.",
                )
        # Index access on a dict key that may be missing.
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            if isinstance(node.slice.value, str) and isinstance(node.value, ast.Name):
                if node.value.id in {"data", "response", "json"}:
                    add(
                        "info",
                        "runtime",
                        node.lineno,
                        "Dictionary key used without a check",
                        f'"{node.value.id}[\'{node.slice.value}\']" raises KeyError when the key is missing.',
                        "Use .get() with a default, or validate the input first.",
                    )
        # asyncio / async misuse: calling an async function without await.
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            func = node.value.func
            if isinstance(func, ast.Name) and func.id in by_name:
                target = by_name[func.id][0]
                if target.get("is_async"):
                    add(
                        "warning",
                        "runtime",
                        node.lineno,
                        f"Async function '{func.id}' is called without await",
                        "The call returns a coroutine object and the code inside the function never runs.",
                        f"Add 'await' before {func.id}(...).",
                    )
        # SQL built by string formatting is an injection risk.
        if isinstance(node, ast.Call) and node.args:
            called = ""
            if isinstance(node.func, ast.Name):
                called = node.func.id
            elif isinstance(node.func, ast.Attribute):
                called = node.func.attr
            if called.lower() in {"query", "execute", "executemany", "raw", "executescript"}:
                sql_text, dynamic = _sql_text(node.args[0])
                if dynamic and _looks_like_sql(sql_text):
                    add(
                        "error",
                        "sql",
                        node.lineno,
                        "SQL query built with text, not parameters",
                        "The query mixes code and data in one string. User input can change the SQL. "
                        "This is a SQL injection risk.",
                        "Pass placeholders in the SQL and the values as a second argument: query(\"... WHERE id = ?\", (value,)).",
                    )
        # Request input read from a dict without a check.
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            if isinstance(node.slice.value, str) and isinstance(node.value, ast.Name):
                if node.value.id in {"payload", "body", "request", "req", "data", "input"}:
                    add(
                        "warning",
                        "validation",
                        node.lineno,
                        "Request input used without validation",
                        f'"{node.value.id}[\'{node.slice.value}\']" raises KeyError when the client sends no value, and nothing checks the type or the range.',
                        "Read the field with a default, then check it is present and valid before you use it.",
                    )
    return bugs


def _detect_undefined_calls(
    path: str,
    info: Dict[str, Any],
    unresolved: List[Dict[str, Any]],
    by_name: Dict[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    bugs: List[Dict[str, Any]] = []
    known = set(by_name) | _BUILTIN_NAMES
    if info.get("file_type") != "python":
        return bugs
    for item in unresolved:
        if item.get("file") != path:
            continue
        name = item["name"]
        if name in known or "." in name:
            continue
        bugs.append(
            {
                "id": "",
                "severity": "error",
                "kind": "undefined",
                "file": path,
                "line": item["line"],
                "title": f"Function '{name}' is not defined",
                "detail": f'"{name}()" is called here, but no file in the project defines it and nothing imports it. Python raises NameError at runtime.',
                "fix": f"Write the function, or import it from the module that owns it.",
                "code": info["lines"][item["line"] - 1].strip() if 0 < item["line"] <= len(info["lines"]) else "",
            }
        )
    return bugs


def _build_chunks(parsed: Dict[str, Any]) -> List[Dict[str, Any]]:
    chunks: List[Dict[str, Any]] = []
    for path, info in sorted(parsed.items()):
        module = info["module"]
        layer = _layer_for(path)
        for function in info["functions"]:
            dependencies = sorted({c["name"] for c in function["calls"]})[:12]
            body = function["body"][:4000]
            chunks.append(
                {
                    "id": f"{path}::{function['qualname']}::{function['line']}",
                    "file_path": path,
                    "function_name": function["qualname"],
                    "code_snippet": body,
                    "dependencies": ", ".join(dependencies),
                    "docstring": function["docstring"][:1000],
                    "file_type": info["file_type"],
                    "layer": layer,
                    "module": module,
                    "complexity": _complexity(body),
                    "line_count": max(1, function["end_line"] - function["line"] + 1),
                    "line_start": function["line"],
                    "line_end": function["end_line"],
                }
            )
        if not info["functions"]:
            body = "\n".join(info["lines"][:200])[:4000]
            chunks.append(
                {
                    "id": f"{path}::module::{1}",
                    "file_path": path,
                    "function_name": "(module)",
                    "code_snippet": body,
                    "dependencies": ", ".join(i["module"] for i in info["imports"])[:400],
                    "docstring": str(info.get("module_docstring", ""))[:1000],
                    "file_type": info["file_type"],
                    "layer": layer,
                    "module": module,
                    "complexity": _complexity(body),
                    "line_count": max(1, len(info["lines"])),
                    "line_start": 1,
                    "line_end": len(info["lines"]),
                }
            )
    return chunks


# --------------------------------------------------------------------------
# Patch suggestions for the bug list
# --------------------------------------------------------------------------
def _count_layers(chunks: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for chunk in chunks:
        key = str(chunk.get("layer", "other"))
        counts[key] = counts.get(key, 0) + 1
    return counts


def _make_diff(path: str, lines: List[str], line_no: int, fixed: str, context: int = 3) -> str:
    """Small unified diff with one changed line."""

    lo = max(1, line_no - context)
    hi = min(len(lines), line_no + context)
    body: List[str] = []
    for number in range(lo, hi + 1):
        raw = lines[number - 1].rstrip()
        if number == line_no:
            body.append("-" + raw)
            body.append("+" + fixed.rstrip())
        else:
            body.append(" " + raw)
    count = hi - lo + 1
    header = f"@@ -{lo},{count} +{lo},{count} @@"
    return "\n".join([f"--- a/{path}", f"+++ b/{path}", header] + body)


def _sql_fix_line(raw: str) -> Optional[str]:
    """Turn an f-string SQL call into a parameterized call."""

    match = re.search(r"f([\"'])(.*?)\1", raw)
    if not match:
        return None
    body = match.group(2)
    params = re.findall(r"\{([^{}]+)\}", body)
    if not params:
        return None
    sql = re.sub(r"\{[^{}]+\}", "?", body)
    # A parameter never needs quotes around it.
    sql = sql.replace("'?'", "?").replace('"?"', "?")
    new_line = raw[: match.start()] + '"' + sql + '"' + raw[match.end():]
    close = new_line.rfind(")")
    if close == -1:
        return None
    params_text = ", ".join(part.strip() for part in params)
    if close > 0 and new_line[close - 1] == "(":
        insert = params_text
    else:
        insert = ", (" + params_text + ",)"
    return new_line[:close] + insert + new_line[close:]


def _first_quoted(text: str) -> str:
    match = re.search(r"[\"']([A-Za-z_][A-Za-z0-9_]*)[\"']", text or "")
    return match.group(1) if match else ""


def _fallback_snippet(bug: Dict[str, Any]) -> Optional[Dict[str, str]]:
    """A copyable code hint when a one-line diff is not possible."""

    title = bug.get("title") or ""
    kind = bug.get("kind") or ""
    if kind == "undefined":
        name = _first_quoted(title) or "missing_function"
        return {
            "patch": "",
            "snippet": (
                f"def {name}(*args, **kwargs):\n"
                f'    raise NotImplementedError("{name}() is not implemented yet")\n'
            ),
            "note": f"Add this function, or import the real {name}() from its module.",
        }
    if kind == "import":
        name = _first_quoted(title) or "missing_name"
        return {
            "patch": "",
            "snippet": (
                f"def {name}(*args, **kwargs):\n"
                f'    raise NotImplementedError("{name}() is not implemented yet")\n'
            ),
            "note": "Add this to the module that the import points to, or fix the import name.",
        }
    if kind == "validation":
        return {
            "patch": "",
            "snippet": (
                'value = payload.get("field")\n'
                "if value is None:\n"
                '    return {"error": "field is required"}\n'
            ),
            "note": "Read the field with a default, check it, then use it.",
        }
    if kind == "sql":
        return {
            "patch": "",
            "snippet": (
                'query("SELECT * FROM orders WHERE id = ?", (order_id,))\n'
            ),
            "note": "Keep the SQL text fixed and pass the values as the second argument.",
        }
    return None


def _suggest_fix(bug: Dict[str, Any], lines: List[str]) -> Optional[Dict[str, str]]:
    """Build a unified diff or a copyable snippet for one bug."""

    line_no = int(bug.get("line", 0) or 0)
    kind = bug.get("kind", "")
    title = (bug.get("title") or "").lower()
    if not 0 < line_no <= len(lines):
        return _fallback_snippet(bug)
    raw = lines[line_no - 1]
    fixed: Optional[str] = None

    if kind == "syntax":
        stripped = raw.rstrip()
        if re.match(r"\s*(async\s+def|def|class|if|elif|else|for|while|try|except|with)\b", stripped):
            if not stripped.endswith(":"):
                fixed = stripped + ":"
    elif kind == "style":
        if "== None" in raw:
            fixed = raw.replace("== None", "is None")
        elif "!= None" in raw:
            fixed = raw.replace("!= None", "is not None")
    elif kind == "logic":
        if "default argument" in title:
            fixed = re.sub(r"=\s*(\[\s*\]|\{\s*\}|list\(\)|dict\(\)|set\(\))", "=None", raw, count=1)
        elif "except" in title:
            fixed = re.sub(r"except\s*:", "except Exception:", raw, count=1)
    elif kind == "runtime":
        if "division" in title:
            fixed = re.sub(r"/\s*len\(([^()]+)\)", r"/ max(len(\1), 1)", raw, count=1)
        elif "dictionary key" in title:
            fixed = re.sub(r"\[\s*([\"'])([^\"']+)\1\s*\]", r'.get("\2")', raw, count=1)
    elif kind == "sql":
        fixed = _sql_fix_line(raw)

    if fixed and fixed != raw:
        return {
            "patch": _make_diff(bug.get("file", ""), lines, line_no, fixed),
            "snippet": "",
            "note": "Change the red line to the green line.",
        }
    return _fallback_snippet(bug)


def _attach_fix_patches(bugs: Sequence[Dict[str, Any]], parsed: Dict[str, Any]) -> None:
    for bug in bugs:
        info = parsed.get(bug.get("file", ""))
        if not info:
            continue
        suggestion = _suggest_fix(bug, info.get("lines", []))
        if suggestion:
            bug["fix_patch"] = suggestion.get("patch", "")
            bug["fix_snippet"] = suggestion.get("snippet", "")
            bug["fix_note"] = suggestion.get("note", "")


def _attach_retrieval_scores(bugs: Sequence[Dict[str, Any]], session_id: str) -> None:
    """One Superlinked search for all bug text, then score each bug."""

    if not bugs:
        return
    text = " ".join(
        f'{bug.get("title", "")} {str(bug.get("detail", ""))[:120]}' for bug in bugs[:15]
    )
    try:
        chunks = code_index.search(text, session_id, limit=40)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("Bug retrieval failed: %s", exc)
        chunks = []
    for bug in bugs:
        bug["layer"] = _layer_for(bug.get("file", ""))
        match = None
        for chunk in chunks:
            if (
                chunk["file_path"] == bug.get("file")
                and chunk["line_start"] <= int(bug.get("line", 0) or 0) <= chunk["line_end"]
            ):
                match = chunk
                break
        if match:
            bug["score"] = match.get("score", 0)
            bug["score_pct"] = match.get("score_pct", 0)
            bug["chunk"] = match.get("function_name", "")
        else:
            bug["score"] = None


# --------------------------------------------------------------------------
# Diagram and flow
# --------------------------------------------------------------------------
def _mermaid_label(node: Dict[str, Any]) -> str:
    name = node["function"].replace('"', "'")
    file_name = os.path.basename(node["file"]).replace('"', "'")
    route = node.get("route")
    if route:
        return f'{name}()<br/><small>{route["method"]} {route["path"]}</small>'
    return f"{name}()<br/><small>{file_name}:{node['line']}</small>"


def build_mermaid(nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]]) -> str:
    if not nodes:
        return 'flowchart TD\n  empty["No functions found"]'
    # Keep the diagram readable: entry points and their neighbourhood first.
    keep = {node["id"] for node in nodes if node["entry"]}
    if len(keep) < 6:
        keep |= {node["id"] for node in nodes[:20]}
    for edge in edges:
        if edge["source"] in keep or edge["target"] in keep:
            keep.add(edge["source"])
            keep.add(edge["target"])
    ordered = [node for node in nodes if node["id"] in keep][:60]
    ids = {node["id"] for node in ordered}

    lines = ["flowchart TD"]
    for node in ordered:
        lines.append(f'  {node["id"]}["{_mermaid_label(node)}"]')
    for edge in edges:
        if edge["source"] in ids and edge["target"] in ids:
            lines.append(f'  {edge["source"]} --> {edge["target"]}')
    entry_ids = [n["id"] for n in ordered if n["entry"]]
    normal_ids = [n["id"] for n in ordered if n["id"] not in entry_ids]
    lines.append("  classDef entry fill:#123c2e,stroke:#34d399,stroke-width:2px,color:#d1fae5")
    lines.append("  classDef normal fill:#1e2533,stroke:#3b465c,color:#dbe3f0")
    if entry_ids:
        lines.append(f'  class {",".join(entry_ids)} entry')
    if normal_ids:
        lines.append(f'  class {",".join(normal_ids)} normal')
    return "\n".join(lines)


def build_flow(
    nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]], bugs: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    """Beginner-friendly walk through the program, from entry to database."""

    by_id = {node["id"]: node for node in nodes}
    outgoing: Dict[str, List[str]] = {}
    for edge in edges:
        outgoing.setdefault(edge["source"], []).append(edge["target"])

    entries = [node for node in nodes if node["entry"]]
    if not entries:
        entries = nodes[:3]

    steps: List[Dict[str, Any]] = []
    seen: Set[str] = set()

    def add_step(node: Dict[str, Any], depth: int, note: str) -> None:
        if node["id"] in seen or len(steps) >= 24:
            return
        seen.add(node["id"])
        steps.append(
            {
                "order": len(steps) + 1,
                "depth": depth,
                "node_id": node["id"],
                "title": f"{node['function']}()",
                "file": node["file"],
                "line": node["line"],
                "detail": note,
            }
        )

    for entry in entries[:4]:
        route = entry.get("route")
        if route:
            note = (
                f'A request arrives on {route["path"]} with method {route["method"]}. '
                f'The web server calls this function. It is the front door of the app.'
            )
        elif entry["function"] == "main":
            note = "This is the start function. Python runs it when the program starts."
        else:
            note = "This function starts a path of work in the project."
        add_step(entry, 0, note)
        # Breadth first walk so the order reads like the real request.
        queue: List[Tuple[str, int]] = [(entry["id"], 0)]
        while queue:
            current_id, depth = queue.pop(0)
            if depth >= 5:
                continue
            for target_id in outgoing.get(current_id, [])[:4]:
                target = by_id.get(target_id)
                if target is None:
                    continue
                if target_id not in seen:
                    note = _flow_note(target)
                    add_step(target, depth + 1, note)
                queue.append((target_id, depth + 1))

    if not steps and nodes:
        add_step(nodes[0], 0, "The mapper found no entry point, so it starts with the first function.")

    # Point the reader at the first bug on the path.
    for step in steps:
        for bug in bugs:
            if bug["file"] == step["file"] and bug["severity"] == "error":
                step["warning"] = f'{bug["title"]} (line {bug["line"]})'
                break
    return steps


def _flow_note(node: Dict[str, Any]) -> str:
    name = node["function"].lower()
    file_name = node["file"].split("/")[-1]
    if any(word in name for word in ("query", "db", "database", "save", "insert", "select", "fetch")):
        return f"It talks to the database here ({file_name}, line {node['line']})."
    if any(word in name for word in ("render", "view", "page", "ui", "load")):
        return f"This part draws or loads the screen ({file_name})."
    if any(word in name for word in ("route", "handler", "endpoint", "api")):
        return f"This is a request handler. It decides what to send back ({file_name})."
    if any(word in name for word in ("validate", "check", "auth", "login")):
        return f"It checks the input or the user before the work continues ({file_name})."
    if any(word in name for word in ("service", "order", "cart", "create", "update")):
        return f"It runs the main business logic in {file_name}."
    if any(word in name for word in ("format", "helper", "util", "util")):
        return f"It is a small helper that other functions reuse ({file_name})."
    return f"It passes control to {file_name}, line {node['line']}."


def build_summary(
    parsed: Dict[str, Any],
    nodes: List[Dict[str, Any]],
    bugs: List[Dict[str, Any]],
    flow: List[Dict[str, Any]],
) -> str:
    py = sum(1 for info in parsed.values() if info["file_type"] == "python")
    web = sum(1 for info in parsed.values() if info["file_type"] in {"javascript", "typescript", "html"})
    data = sum(1 for info in parsed.values() if info["file_type"] in {"sql", "json", "yaml"})
    parts = [
        f"The project has {len(parsed)} code files: {py} Python, {web} web front-end, {data} data or config files.",
        f"The mapper found {len(nodes)} functions and {sum(1 for _ in flow)} steps in the main workflow.",
    ]
    errors = sum(1 for bug in bugs if bug["severity"] == "error")
    if errors:
        parts.append(f"There are {errors} errors that can stop the program. Fix the red items first.")
    else:
        parts.append("No blocking errors were found.")
    return " ".join(parts)


# --------------------------------------------------------------------------
# LLM layer
# --------------------------------------------------------------------------
def _ollama_url() -> str:
    raw = (
        os.getenv("OLLAMA_HOST")
        or os.getenv("OLLAMA_BASE_URL")
        or "http://localhost:11434"
    ).strip().rstrip("/")
    if raw and not raw.startswith(("http://", "https://")):
        raw = "http://" + raw
    return raw


def llm_config() -> Dict[str, Any]:
    """Read the model settings from the environment or a local .env file."""

    provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    ollama_set = bool(os.getenv("OLLAMA_HOST") or os.getenv("OLLAMA_BASE_URL"))
    if not provider:
        if openai_key:
            provider = "openai"
        elif gemini_key:
            provider = "gemini"
        elif ollama_set:
            provider = "ollama"
        else:
            provider = "none"
    if provider == "openai" and not openai_key:
        provider = "none"
    if provider == "gemini" and not gemini_key:
        provider = "none"
    if provider not in {"openai", "gemini", "ollama", "none"}:
        provider = "none"

    if provider == "gemini":
        model = os.getenv("GEMINI_MODEL", os.getenv("LLM_MODEL", "gemini-2.0-flash"))
    elif provider == "ollama":
        model = os.getenv("OLLAMA_MODEL", os.getenv("LLM_MODEL", "llama3.2"))
    else:
        model = os.getenv("LLM_MODEL", os.getenv("OPENAI_MODEL", "gpt-4o-mini"))

    return {
        "provider": provider,
        "model": model,
        "connected": provider != "none",
        "base_url": os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/"),
        "api_key": openai_key,
        "gemini_key": gemini_key,
        "ollama_url": _ollama_url(),
        "ollama_model": os.getenv("OLLAMA_MODEL", "llama3.2"),
    }


SYSTEM_PROMPT = (
    "You are a patient senior engineer who explains code to beginners. "
    "Use only the code context given to you. Never invent file names or line numbers. "
    "Write short sentences. Use simple words. "
    "When you describe a problem, give the file, the line, what goes wrong, and how to fix it."
)


def ask_llm(question: str, context: str, history: Optional[List[Dict[str, str]]] = None) -> Optional[str]:
    """Return the model's answer, or None when no model is configured/failed."""

    config = llm_config()
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in (history or [])[-6:]:
        role = "assistant" if turn.get("role") == "assistant" else "user"
        messages.append({"role": role, "content": str(turn.get("content", ""))[:2000]})
    messages.append(
        {
            "role": "user",
            "content": f"Code context:\n{context}\n\nQuestion: {question}",
        }
    )

    try:
        if config["provider"] == "openai" and config["api_key"]:
            response = requests.post(
                f'{config["base_url"]}/chat/completions',
                headers={
                    "Authorization": f'Bearer {config["api_key"]}',
                    "Content-Type": "application/json",
                },
                json={
                    "model": config["model"],
                    "messages": messages,
                    "temperature": 0.2,
                    "max_tokens": 900,
                },
                timeout=60,
            )
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        if config["provider"] == "ollama":
            response = requests.post(
                f'{config["ollama_url"]}/api/chat',
                json={
                    "model": config["ollama_model"],
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": 0.2},
                },
                timeout=120,
            )
            response.raise_for_status()
            return response.json()["message"]["content"].strip()
        if config["provider"] == "gemini" and config["gemini_key"]:
            contents = []
            for turn in (history or [])[-6:]:
                role = "model" if turn.get("role") == "assistant" else "user"
                contents.append(
                    {"role": role, "parts": [{"text": str(turn.get("content", ""))[:2000]}]}
                )
            contents.append(
                {
                    "role": "user",
                    "parts": [{"text": f"Code context:\n{context}\n\nQuestion: {question}"}],
                }
            )
            model = config["model"]
            response = requests.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                params={"key": config["gemini_key"]},
                json={
                    "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                    "contents": contents,
                    "generationConfig": {"temperature": 0.2, "maxOutputTokens": 900},
                },
                timeout=60,
            )
            response.raise_for_status()
            parts = response.json()["candidates"][0]["content"]["parts"]
            return "".join(part.get("text", "") for part in parts).strip()
        if config["provider"] == "openai":
            logger.warning("LLM_PROVIDER=openai but OPENAI_API_KEY is missing")
    except Exception as exc:
        logger.warning("LLM call failed: %s", exc)
    return None


def context_for(chunks: Sequence[Dict[str, Any]], limit: int = 6) -> str:
    blocks = []
    for chunk in chunks[:limit]:
        blocks.append(
            f'File: {chunk["file_path"]} (lines {chunk["line_start"]}-{chunk["line_end"]})\n'
            f'Function: {chunk["function_name"]}\n'
            f'Layer: {chunk.get("layer", "other")} (Superlinked match {chunk.get("score_pct", 0)}%, hop {chunk.get("hop", 1)})\n'
            f'Calls: {chunk["dependencies"] or "none"}\n'
            f'Docstring: {chunk["docstring"] or "none"}\n'
            f"```\n{chunk['code_snippet'][:1800]}\n```"
        )
    return "\n\n".join(blocks) if blocks else "No code chunks matched the question."


def local_answer(question: str, chunks: Sequence[Dict[str, Any]], analysis: Dict[str, Any]) -> str:
    """A useful answer with no model configured."""

    lowered = question.lower()
    asks_about_errors = any(
        word in lowered
        for word in ("fail", "error", "bug", "broken", "crash", "start", "import", "wrong", "fix")
    )
    errors = [bug for bug in analysis.get("bugs", []) if bug["severity"] == "error"]
    # Prefer errors that sit inside the code that retrieval just found.
    nearby = [
        bug
        for bug in errors
        if any(
            chunk["file_path"] == bug["file"]
            and chunk["line_start"] <= bug["line"] <= chunk["line_end"]
            for chunk in chunks[:6]
        )
    ]
    if nearby:
        errors = nearby
    if asks_about_errors and errors:
        lines = ["The most likely cause is an error in the code:", ""]
        for bug in errors[:4]:
            lines.append(f'- **{bug["title"]}** at `{bug["file"]}` line {bug["line"]}.')
            lines.append(f'  {bug["detail"]} Fix: {bug["fix"]}')
        lines.append("")
        if chunks:
            lines.append("The code around this area:")
            lines.append("")
    elif not chunks:
        return (
            "I could not find code for that question. Try a function name, a file name, "
            "or words from the code, such as 'order' or 'database'."
        )
    else:
        lines = ["Here is the code that matches your question:", ""]
    for chunk in chunks[:4]:
        callers = [
            edge
            for edge in analysis.get("edges", [])
            if any(n["id"] == edge["target"] and n["file"] == chunk["file_path"] and n["function"] == chunk["function_name"].split(".")[-1] for n in analysis.get("nodes", []))
        ]
        caller_names = []
        for edge in callers[:3]:
            node = next((n for n in analysis["nodes"] if n["id"] == edge["source"]), None)
            if node:
                caller_names.append(f'{node["function"]}() in {node["file"]}')
        lines.append(f'**{chunk["function_name"]}()** in `{chunk["file_path"]}` (line {chunk["line_start"]})')
        if chunk["docstring"] and chunk["docstring"] != "no docstring":
            lines.append(f'- What it does: {chunk["docstring"][:240]}')
        if chunk["dependencies"]:
            lines.append(f'- It calls: {chunk["dependencies"]}')
        if caller_names:
            lines.append(f'- It is called by: {", ".join(caller_names)}')
        lines.append("")
    related = [
        bug
        for bug in analysis.get("bugs", [])
        if any(bug["file"] == chunk["file_path"] for chunk in chunks[:4])
    ]
    if related:
        lines.append("Problems near this code:")
        for bug in related[:3]:
            lines.append(f'- {bug["severity"].upper()}: {bug["title"]} at `{bug["file"]}` line {bug["line"]}.')
    lines.append("")
    lines.append(
        "Note: no language model is connected, so this answer comes from the code map. "
        "Add OPENAI_API_KEY, GEMINI_API_KEY or OLLAMA_HOST for a written explanation."
    )
    return "\n".join(lines)


def retrieve_two_hop(
    question: str,
    analysis: Dict[str, Any],
    session_id: str,
    focus: str = "balanced",
    limit: int = 6,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Hop 1: Superlinked over the question. Hop 2: the callees of hop 1."""

    nodes = analysis.get("nodes", []) or []
    edges = analysis.get("edges", []) or []
    trace: List[Dict[str, Any]] = []

    first = code_index.search(question, session_id, limit=4, focus=focus)
    for chunk in first:
        chunk["hop"] = 1
    trace.append(
        {
            "hop": 1,
            "title": "Find the entry function",
            "query": question,
            "focus": focus,
            "results": [
                {
                    "function": chunk["function_name"],
                    "file": chunk["file_path"],
                    "layer": chunk.get("layer", "other"),
                    "score_pct": chunk.get("score_pct", 0),
                }
                for chunk in first[:4]
            ],
        }
    )

    node_by_key = {(node["file"], node["function"]): node for node in nodes}
    by_id = {node["id"]: node for node in nodes}
    seeds = []
    for chunk in first:
        name = chunk["function_name"].split(".")[-1]
        node = node_by_key.get((chunk["file_path"], name))
        if node and node not in seeds:
            seeds.append(node)

    callees: List[Dict[str, Any]] = []
    seen_names: Set[str] = set()
    for seed in seeds[:3]:
        for edge in edges:
            if edge.get("source") != seed["id"]:
                continue
            target = by_id.get(edge.get("target"))
            if target and target["function"] not in seen_names:
                seen_names.add(target["function"])
                callees.append(target)

    second: List[Dict[str, Any]] = []
    if callees:
        query = " ".join(node["function"] for node in callees[:6]) + " " + question
        second = code_index.search(
            query,
            session_id,
            limit=4,
            focus=focus,
            exclude_ids=[chunk["id"] for chunk in first],
        )
        for chunk in second:
            chunk["hop"] = 2
        trace.append(
            {
                "hop": 2,
                "title": "Follow the call graph downstream",
                "query": query,
                "focus": focus,
                "results": [
                    {
                        "function": chunk["function_name"],
                        "file": chunk["file_path"],
                        "layer": chunk.get("layer", "other"),
                        "score_pct": chunk.get("score_pct", 0),
                    }
                    for chunk in second[:4]
                ],
            }
        )
    else:
        trace.append(
            {
                "hop": 2,
                "title": "Follow the call graph downstream",
                "query": "",
                "focus": focus,
                "results": [],
                "note": "No outgoing call edges were found for the first matches.",
            }
        )

    return (first + second)[: max(limit, 4) + 4], trace


def answer_question(
    question: str,
    session: Dict[str, Any],
    history: Optional[List[Dict[str, str]]] = None,
    focus: str = "balanced",
) -> Dict[str, Any]:
    analysis = session["analysis"]
    chunks, trace = retrieve_two_hop(question, analysis, session["id"], focus=focus)
    used_llm = False
    answer = None
    if llm_config()["provider"] != "none":
        context = context_for(chunks)
        bugs = "\n".join(
            f'- {bug["severity"]} {bug["file"]}:{bug["line"]} {bug["title"]}'
            for bug in analysis.get("bugs", [])[:12]
        )
        flow = "\n".join(
            f'{step["order"]}. {step["title"]} ({step["file"]}:{step["line"]})'
            for step in analysis.get("flow", [])[:12]
        )
        full_context = (
            f"{context}\n\nWorkflow:\n{flow or 'none'}\n\nKnown problems:\n{bugs or 'none'}"
        )
        answer = ask_llm(question, full_context, history)
        used_llm = answer is not None
    if answer is None:
        answer = local_answer(question, chunks, analysis)
    return {
        "answer": answer,
        "used_llm": used_llm,
        "focus": focus,
        "trace": trace,
        "sources": [
            {
                "file": chunk["file_path"],
                "function": chunk["function_name"],
                "line": chunk["line_start"],
                "layer": chunk.get("layer", "other"),
                "score": chunk.get("score", 0),
                "score_pct": chunk.get("score_pct", 0),
                "hop": chunk.get("hop", 1),
            }
            for chunk in chunks
        ],
    }


def explain_flow(analysis: Dict[str, Any]) -> Dict[str, Any]:
    """Ask the model for a beginner walk-through of the computed flow."""

    flow = analysis.get("flow", [])
    if not flow:
        return {"text": "", "used_llm": False}
    outline = "\n".join(
        f'{step["order"]}. {step["title"]} in {step["file"]} at line {step["line"]}'
        for step in flow[:15]
    )
    bugs = "\n".join(
        f'- {bug["severity"]} {bug["file"]}:{bug["line"]} {bug["title"]}'
        for bug in analysis.get("bugs", [])[:10]
    )
    prompt = (
        "Explain this backend workflow to a beginner in 5 short numbered steps. "
        "Say what each step does and why it matters. Then name the first error to fix.\n\n"
        f"Flow:\n{outline}\n\nProblems:\n{bugs or 'none found'}"
    )
    answer = ask_llm(prompt, outline)
    if answer:
        return {"text": answer, "used_llm": True}
    text = "\n".join(
        f'{step["order"]}. **{step["title"]}** — {step["detail"]} (`{step["file"]}` line {step["line"]})'
        for step in flow[:12]
    )
    return {"text": text, "used_llm": False}
