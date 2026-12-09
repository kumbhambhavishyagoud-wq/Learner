# Codebase Mapper — Agentic Codebase Mapper & Debugger

Upload a project folder or a ZIP. The agent maps which function calls which,
explains the backend workflow in simple words, and points at the exact file and
line that causes an error. Every bug comes with a copyable fix.

Built for the Infer-a-thon with Superlinked hackathon, Agentic Engineering track.

## What it does

- **Reads the code.** Python files go through `ast`. JS/TS files use a light parser.
- **Builds a call map.** Mermaid diagram, clickable. Each node shows its code,
  callers, callees and an "Ask the agent" button.
- **Ranks code with Superlinked.** `CodeChunkSchema` with five spaces:
  `TextSimilaritySpace` for code, `TextSimilaritySpace` for docstrings,
  `CategoricalSimilaritySpace` for file type, `CategoricalSimilaritySpace` for
  architecture layer, and `NumberSpace` for complexity. All of it runs in an
  `InMemoryExecutor`.
- **Shows why a chunk ranked.** Every retrieved chunk and every bug card shows
  the match score and the layer: `route`, `service`, `db`, `utility`, `ui`, `test`.
- **Changes the ranking live.** Three focus presets set different Superlinked
  weights: `Balanced`, `Semantic code` and `Architecture layer`.
- **Two-hop agent retrieval.** Hop 1 finds the function that matches the question.
  Hop 2 walks the call graph and runs a second Superlinked query for the functions
  that entry calls. The chat shows the trace.
- **Finds bugs with line numbers.** Syntax errors, missing imports, undefined
  calls, SQL injection, unvalidated request input, mutable defaults, bare `except`,
  `== None`, division by zero, missing `await`.
- **Suggests a fix.** A unified diff for line-level bugs, or a code snippet when the
  fix needs a new function. Both are copyable.
- **Explains the flow.** Browser → route → service → database, with beginner notes.
- **Answers follow-up questions.** Superlinked retrieval picks the code, then
  OpenAI / Gemini / Ollama writes the answer.

The app works with no API key. You still get the map, the flow, the bugs and the
fixes. Add a model key to get written explanations and a smarter chat.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Optional but strongly recommended: CPU-only PyTorch (smaller and faster)
pip install torch --index-url https://download.pytorch.org/whl/cpu

uvicorn app:app --host 0.0.0.0 --port 3000
```

Open http://localhost:3000 and click **Try the sample project**.

The first run downloads the `all-MiniLM-L6-v2` embedding model (about 90 MB).

> If PyTorch is the CUDA build and your machine has little RAM, the vector engine
> can run out of memory. Install the CPU build as shown above. If Superlinked
> still cannot start, the app switches to keyword search and says so in the UI.

## Connect a model (optional)

Copy `.env.example` to `.env`. The app reads it on startup.

OpenAI or any compatible API:

```bash
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
```

Google Gemini:

```bash
GEMINI_API_KEY=...
GEMINI_MODEL=gemini-2.0-flash
```

Local Ollama:

```bash
ollama pull llama3.2
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

The header badge shows `Model: connected` when a key or host is found. Without
one, the server answers from the code map.

## Files

```
app.py                 FastAPI server, upload handling, sessions
superlinked_index.py   Schema, five spaces, three weight presets, scored retrieval
agent.py               Parser, call graph, bug rules, patches, two-hop retrieval, LLM
static/index.html      UI: drag & drop, Mermaid map, bugs with diffs, chat trace
requirements.txt
sample_buggy_project/  Small three-layer app with known bugs
.env.example
Dockerfile             Container image for Hugging Face Spaces (in deploy/)
```

## Try the sample

`sample_buggy_project/` is a small route → service → database app with:

- a SQL injection in `backend/services/order_service.py`
- a request field read with no check in `backend/routes.py`
- a division by zero on an empty table in `backend/utils/helpers.py`
- a call to `save_audit_log()`, which no file defines
- a shared list default argument

Upload the folder, or ZIP it, and the app reports each one with its line and fix.

## API

| Method | Path | Purpose |
| --- | --- | --- |
| POST | `/api/analyze` | Multipart: `zip_file`, or `files[]` + `paths` JSON |
| POST | `/api/sample` | Analyse the bundled buggy project |
| POST | `/api/search` | `{session_id, query, focus, limit}` - scores, layers, complexity |
| POST | `/api/chat` | `{session_id, message, history, focus}` - answer, sources, trace |
| POST | `/api/flow/{session_id}` | Beginner explanation of the workflow |
| GET | `/api/file/{session_id}?path=` | Source text for the file viewer |
| GET | `/api/health` | Retriever spaces, focus presets, model status |

## Limits

300 files, 400 KB per file, 12 MB in total, 40 MB per ZIP. Binary files and
folders such as `.git`, `node_modules` and `.venv` are skipped.
