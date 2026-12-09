"""FastAPI server for the Agentic Codebase Mapper & Debugger."""

import io
import logging
import os
import time
import uuid
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

import agent
from superlinked_index import code_index

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("mapper")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
SAMPLE_DIR = BASE_DIR / "sample_buggy_project"

MAX_FILES = agent.MAX_FILES
MAX_ZIP_BYTES = 40 * 1024 * 1024
MAX_TOTAL_BYTES = agent.MAX_TOTAL_BYTES
SESSION_TTL = 60 * 60 * 3

app = FastAPI(
    title="Agentic Codebase Mapper & Debugger",
    description="Upload a Python or web project. Get a call map, a workflow, and exact bug lines.",
    version="1.0.0",
)

# session_id -> {id, analysis, created, history}
SESSIONS: Dict[str, Dict[str, object]] = {}


class ChatTurn(BaseModel):
    role: str = "user"
    content: str = ""


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=3)
    message: str = Field(..., min_length=1, max_length=4000)
    history: List[ChatTurn] = []
    focus: str = "balanced"


class SearchRequest(BaseModel):
    session_id: str = Field(..., min_length=3)
    query: str = Field(..., min_length=1, max_length=2000)
    focus: str = "balanced"
    limit: int = 6


def _cleanup() -> None:
    now = time.time()
    for session_id in list(SESSIONS):
        if now - float(SESSIONS[session_id]["created"]) > SESSION_TTL:
            SESSIONS.pop(session_id, None)
            code_index.drop_session(session_id)


def _bad_zip_name(name: str) -> bool:
    return name.startswith("/") or ".." in Path(name).parts or "\\" in name


def _read_zip(data: bytes) -> Dict[str, str]:
    files: Dict[str, str] = {}
    total = 0
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="This file is not a valid ZIP archive.")

    with archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            name = info.filename.replace("\\", "/")
            if _bad_zip_name(name):
                continue
            parts = name.split("/")
            if any(part in agent.SKIP_DIRS for part in parts[:-1]):
                continue
            if any(part in agent.SKIP_FILE_NAMES or part == ".DS_Store" for part in parts):
                continue
            if Path(name).suffix.lower() not in agent.CODE_EXTENSIONS:
                continue
            if info.file_size > agent.MAX_FILE_BYTES:
                continue
            total += info.file_size
            if total > MAX_TOTAL_BYTES or len(files) >= MAX_FILES:
                break
            try:
                raw = archive.read(info)
            except Exception:
                continue
            text = agent._safe_text(raw)
            if text is None:
                continue
            files[_strip_common_root(name, archive)] = text
    return files


def _strip_common_root(name: str, archive: zipfile.ZipFile) -> str:
    """Remove a single wrapping folder such as 'my-project-main/'."""

    roots = set()
    for info in archive.infolist():
        if info.is_dir():
            continue
        clean = info.filename.replace("\\", "/")
        if "/" in clean:
            roots.add(clean.split("/")[0])
    prefix = next(iter(roots)) if len(roots) == 1 else None
    if prefix and name.startswith(prefix + "/"):
        return name[len(prefix) + 1 :]
    return name


def _read_uploads(files: List[UploadFile], paths: Optional[str]) -> Dict[str, str]:
    rel_paths: List[str] = []
    if paths:
        try:
            import json

            rel_paths = json.loads(paths)
        except Exception:
            rel_paths = []
    result: Dict[str, str] = {}
    total = 0
    for index, upload in enumerate(files):
        if len(result) >= MAX_FILES:
            break
        name = rel_paths[index] if index < len(rel_paths) else (upload.filename or f"file_{index}.txt")
        name = name.replace("\\", "/").lstrip("/")
        if not name or _bad_zip_name(name):
            continue
        if any(part in agent.SKIP_DIRS for part in name.split("/")[:-1]):
            continue
        if Path(name).suffix.lower() not in agent.CODE_EXTENSIONS:
            continue
        raw = upload.file.read()
        if len(raw) > agent.MAX_FILE_BYTES:
            continue
        total += len(raw)
        if total > MAX_TOTAL_BYTES:
            break
        text = agent._safe_text(raw)
        if text is None:
            continue
        result[name] = text
    return result


def _analyze(files: Dict[str, str], label: str) -> Dict[str, object]:
    if not files:
        raise HTTPException(
            status_code=400,
            detail="No readable code files were found. Upload a ZIP or a folder with .py, .js, .ts, .html, .css, .json, .sql, .yaml or .md files.",
        )
    _cleanup()
    session_id = uuid.uuid4().hex[:12]
    started = time.time()
    try:
        analysis = agent.scan_project(files, session_id)
    except Exception as exc:
        logger.exception("Analysis failed")
        raise HTTPException(status_code=500, detail=f"The analysis failed: {exc}")

    analysis["project_name"] = label
    analysis["duration_ms"] = int((time.time() - started) * 1000)
    analysis["retriever"] = {
        "backend": code_index.backend,
        "status": code_index.status,
        "error": code_index.error,
        "focus_presets": [
            {"id": key, "label": value["label"], "hint": value["hint"]}
            for key, value in code_index.focus_presets.items()
        ],
    }
    analysis["llm"] = {
        "provider": agent.llm_config()["provider"],
        "model": agent.llm_config()["model"],
    }
    SESSIONS[session_id] = {
        "id": session_id,
        "created": time.time(),
        "analysis": analysis,
        "files": files,
    }
    logger.info(
        "Analysed %s: %s files, %s functions, %s bugs in %sms",
        label,
        analysis["stats"]["file_count"],
        analysis["stats"]["function_count"],
        analysis["stats"]["bug_count"],
        analysis["duration_ms"],
    )
    return analysis


@app.get("/api/health")
def health() -> Dict[str, object]:
    config = agent.llm_config()
    return {
        "status": "ok",
        "retriever": {
            "backend": code_index.backend,
            "status": code_index.status,
            "spaces": ["code text", "docstring", "file type", "layer", "complexity"],
        },
        "llm": {
            "provider": config["provider"],
            "model": config["model"],
            "connected": config["connected"],
        },
        "focus_presets": [
            {"id": key, "label": value["label"], "hint": value["hint"]}
            for key, value in code_index.focus_presets.items()
        ],
        "sessions": len(SESSIONS),
    }


@app.post("/api/analyze")
async def analyze(
    request: Request,
    zip_file: Optional[UploadFile] = File(default=None),
    files: List[UploadFile] = File(default=[]),
    paths: Optional[str] = Form(default=None),
    project_name: Optional[str] = Form(default=None),
) -> JSONResponse:
    """Accept either one ZIP file or a folder upload (many files)."""

    label = (project_name or "uploaded-project").strip()[:80] or "uploaded-project"
    if zip_file is not None and zip_file.filename:
        data = await zip_file.read()
        if not data:
            raise HTTPException(status_code=400, detail="The ZIP file is empty.")
        if len(data) > MAX_ZIP_BYTES:
            raise HTTPException(status_code=400, detail="The ZIP file is larger than 40 MB.")
        label = Path(zip_file.filename).stem or label
        file_map = _read_zip(data)
    elif files:
        file_map = _read_uploads(files, paths)
    else:
        raise HTTPException(status_code=400, detail="Upload a ZIP file or a project folder.")
    # Parsing, embedding and the vector write must not block the server loop.
    analysis = await run_in_threadpool(_analyze, file_map, label)
    return JSONResponse(analysis)


@app.post("/api/sample")
def analyze_sample() -> JSONResponse:
    if not SAMPLE_DIR.exists():
        raise HTTPException(status_code=404, detail="The sample project is missing.")
    file_map: Dict[str, str] = {}
    for path in SAMPLE_DIR.rglob("*"):
        if path.is_file() and path.suffix.lower() in agent.CODE_EXTENSIONS:
            if any(part in agent.SKIP_DIRS for part in path.parts):
                continue
            try:
                text = agent._safe_text(path.read_bytes())
            except OSError:
                continue
            if text is not None:
                file_map[str(path.relative_to(SAMPLE_DIR)).replace("\\", "/")] = text
    return JSONResponse(_analyze(file_map, "sample-buggy-shop"))


@app.get("/api/session/{session_id}")
def get_session(session_id: str) -> Dict[str, object]:
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="This analysis is no longer in memory. Upload the project again.")
    return session["analysis"]  # type: ignore[return-value]


@app.get("/api/file/{session_id}")
def get_file(session_id: str, path: str) -> Dict[str, object]:
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="This analysis is no longer in memory.")
    files: Dict[str, str] = session["files"]  # type: ignore[assignment]
    if path not in files:
        raise HTTPException(status_code=404, detail=f"File '{path}' is not in this upload.")
    source = files[path]
    return {"path": path, "source": source, "lines": len(source.splitlines())}


@app.post("/api/chat")
def chat(payload: ChatRequest) -> Dict[str, object]:
    session = SESSIONS.get(payload.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="This analysis is no longer in memory. Upload the project again.")
    question = payload.message.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Write a question first.")
    try:
        result = agent.answer_question(
            question,
            session,
            [turn.model_dump() for turn in payload.history],
            focus=payload.focus,
        )
    except Exception as exc:
        logger.exception("Chat failed")
        raise HTTPException(status_code=500, detail=f"The answer failed: {exc}")
    return result


@app.post("/api/search")
def search_code(payload: SearchRequest) -> Dict[str, object]:
    """Run one Superlinked query and return the scores and layers."""

    session = SESSIONS.get(payload.session_id)
    if not session:
        raise HTTPException(status_code=404, detail="This analysis is no longer in memory. Upload the project again.")
    chunks = code_index.search(
        payload.query,
        payload.session_id,
        limit=max(1, min(20, payload.limit)),
        focus=payload.focus,
    )
    return {
        "focus": payload.focus,
        "backend": code_index.backend,
        "chunks": [
            {
                "file": chunk["file_path"],
                "function": chunk["function_name"],
                "line": chunk["line_start"],
                "layer": chunk.get("layer", "other"),
                "complexity": chunk.get("complexity", 1),
                "score": chunk.get("score", 0),
                "score_pct": chunk.get("score_pct", 0),
                "match": chunk.get("match", "superlinked"),
            }
            for chunk in chunks
        ],
    }


@app.post("/api/flow/{session_id}")
def flow_text(session_id: str) -> Dict[str, object]:
    session = SESSIONS.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="This analysis is no longer in memory.")
    try:
        return agent.explain_flow(session["analysis"])  # type: ignore[arg-type]
    except Exception as exc:
        logger.exception("Flow explanation failed")
        raise HTTPException(status_code=500, detail=f"The explanation failed: {exc}")


@app.exception_handler(HTTPException)
async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(Exception)
async def unexpected_error(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Something went wrong on the server. Try a smaller upload."},
    )


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    page = STATIC_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=500, detail="The UI file static/index.html is missing.")
    return FileResponse(page)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "3000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, log_level="info")
