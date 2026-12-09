---
title: Agentic Codebase Mapper
emoji: 🧭
colorFrom: indigo
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Map a codebase, see the flow, find bug lines
---

# Agentic Codebase Mapper & Debugger

Upload a Python or web project. The app maps which function calls which, explains
the backend flow in simple words, and points at the exact file and line of each bug.

- **Superlinked** vector search over code chunks (`CodeChunkSchema`, text and
  categorical spaces, `InMemoryExecutor`).
- **Call map** as a Mermaid diagram, with a clickable inspector.
- **Bug and error panel** with plain-English explanations and line numbers.
- **Chat** that answers with retrieved code as context.

Works without a model key: the map, the flow and the bugs come from static
analysis. Add `OPENAI_API_KEY` as a Space secret to get written explanations.

Source: the `static/` folder is the UI, `app.py` the API, `agent.py` the analyzer,
`superlinked_index.py` the vector layer.
