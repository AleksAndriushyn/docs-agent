# Docs Agent

[![CI](https://github.com/AleksAndriushyn/docs-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/AleksAndriushyn/docs-agent/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)

Agents that answer questions about your own code and documents, with every claim linked to
`file:line`. Runs fully on your machine (Ollama + Qdrant), or on the Claude API.

Point it at a folder, it indexes the files into a hybrid vector store, and a small team of agents
answers questions over them: one searches and reads, one writes and runs tests, a supervisor
delegates between them. It comes as a CLI, a desktop app and an MCP server, and every change is
measured with its own eval suite.

Built as a learning project for moving into AI engineering, on real material: the ArduPilot
documentation and the Mission Planner ground station source (C#).

## Highlights

- **Local first.** LLM (`qwen3.6`), embeddings and reranker run locally; nothing leaves the
  machine unless you pick the Claude provider. One agent loop serves both, with streaming,
  tool calling, token and cost accounting.
- **Hybrid retrieval.** Code is chunked by functions and classes (tree-sitter), docs by headings.
  Dense vectors and BM25 are fused with RRF in Qdrant, then a multilingual cross-encoder reranks
  the top candidates, so Russian questions find English code.
- **Citations that can't be invented.** The model cites `[n]`; code maps the numbers back to exact
  `file:line` refs, which also survive the supervisor rephrasing a sub-agent's answer.
- **Agents as tools.** The supervisor calls the researcher and the tester as tools, each in a fresh
  context. The tester writes pytest tests into a sandbox and runs them only after you approve.
- **Measured, not eyeballed.** Retrieval benchmark (hit@k, MRR) and answer evals: hand-checked
  references, an LLM judge, a deterministic check for parameter names and numbers that catches a
  lenient judge, and trap questions that have no answer in the base.
- **Desktop app.** FastAPI + React in a native window: add folders, watch indexing, chat with live
  agent activity, click a citation to open the file at that line.
- **MCP server.** The same index as tools for Claude Code, Claude Desktop or any MCP client.

## Results

Answer quality of the local agent (`qwen3.6` via Ollama), graded by Claude Opus as the judge:

| Dataset | Correct | Fact recall | Key terms in answer | Honest "not found" | Cites the right file | Median time |
|---|---|---|---|---|---|---|
| ArduPlane docs (15 + 3 traps) | 93% | 99% | 98% | 3 / 3 | 100% | 16 s |
| Mission Planner C# source (7 + 2 traps) | 71% | 89% | 96% | 1 / 2 | 71% | 25 s |

Code is harder than prose. The misses are about internals rather than invented APIs: the agent
named the fallback path for downloading parameters (`PARAM_REQUEST_LIST`) as the main one instead
of MAVFTP, left out details of a call chain, and answered one trap question with speculation after
correctly saying the feature doesn't exist.

Retrieval on Mission Planner questions, hybrid search alone vs. with the reranker:

| | hit@1 | hit@3 | hit@5 | MRR@5 | Added latency |
|---|---|---|---|---|---|
| Hybrid (dense + BM25, RRF) | 0.38 | 0.50 | 0.75 | 0.49 | |
| + cross-encoder rerank of 16 candidates | **0.50** | **0.88** | **0.88** | **0.67** | 1.9 s on CPU |

What the evals taught along the way:

- **Judges disagree.** On the same answers, `qwen3.6` judging itself scored 87% correct,
  `gemma4:26b` 80% and Claude Opus 73%. A model grading its own output is lenient, so the default
  report puts an independent deterministic check next to the judge.
- **The reference was wrong more than once.** Two "regressions" of the reranker turned out to be
  better answers than the reference allowed. Questions now accept several correct files.
- **Low temperature breaks thinking models.** At `temperature=0.2` qwen3.6 loops in its reasoning;
  0.6, the vendor's value, fixes it.

The datasets are small (27 questions), so treat differences under ~10 points as noise.
Raw results are in [`evals/results/`](evals/results).

## How it works

```mermaid
flowchart LR
    Q[Question] --> S[Supervisor]
    S -- ask_researcher --> R[Researcher]
    S -- ask_tester --> T[Tester]
    R -- rag_search --> H[Hybrid search<br/>dense + BM25, RRF]
    H --> RR[Cross-encoder<br/>rerank]
    RR --> QD[(Qdrant)]
    R -- grep / read_file / list_dir --> F[Working folder]
    T -- pytest, after approval --> SB[Sandbox]
    R --> C["Answer with [n]<br/>-> file:line sources"]
```

Indexing: `rag/loaders.py` reads code, Markdown/reST, `.docx` and `.xlsx`; `rag/chunking.py` splits
code by syntax tree and docs by headings; each chunk gets a dense vector (Ollama,
`qwen3-embedding:0.6b`) and a BM25 sparse vector. Re-indexing is incremental by file hash.

## Quick start

Requirements: Python 3.10+, [Ollama](https://ollama.com), Docker (for Qdrant), Node 20.19+ for the app UI.

```bash
git clone https://github.com/AleksAndriushyn/docs-agent.git && cd docs-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                  # add ANTHROPIC_API_KEY only to use Claude

ollama pull qwen3.6                   # agent model
ollama pull qwen3-embedding:0.6b      # embeddings
docker compose up -d                  # Qdrant on :6333, set QDRANT_URL=http://localhost:6333 in .env

python -m rag.ingest --src ./docs --collection docs
python agent.py --collection docs --root ./docs --provider local \
    -q "Which parameter enables throttle failsafe?"
```

The sample corpus in [`docs/`](docs) is 133 pages of the ArduPlane wiki. Without `QDRANT_URL`
an embedded store in `./qdrant_data` is used instead of the server.

## Usage

### Agents (CLI)

| `--agent` | What it does |
|---|---|
| `research` (default) | `rag_search` over the index plus `grep` / `read_file` / `list_dir` in `--root` |
| `research-lg` | the same researcher as a LangGraph graph, for comparison |
| `tester` | writes pytest tests for code in `--root`, runs them in `sandbox/` after `[y/N]` |
| `supervisor` | delegates to the researcher and the tester |

```bash
python agent.py --agent supervisor --collection docs --root ./docs --provider local -v
```

`-v` shows tool calls, sub-agent activity and the model's reasoning. After each answer the CLI
prints tokens and, for Claude, the cost.

### Indexing

```bash
python -m rag.ingest --src ~/code/project --collection work          # incremental
python -m rag.ingest --src ~/code/project --include 'src/**' --exclude '**/*.Designer.cs'
python -m rag.ingest @sources/missionplanner.args --dry-run          # args from a file
python -m rag.search "throttle failsafe" -k 5 --full                 # retrieval only, no LLM
```

Supported: `.py .cs .c .cpp .h .hpp` (by functions/classes), `.md .rst .txt` (by headings),
`.docx`, `.xlsx`. Globs: `*` stays in one folder, `**` spans folders.

### Desktop app

```bash
(cd app/web && npm install && npm run build)
python -m app              # native window
python -m app --browser    # same UI in the browser
```

Knowledge bases (Qdrant collections) with a switcher, folders and files added through native
pickers, indexing progress with Stop, saved chats per folder, live agent steps, clickable
citations, and Run / Decline before the tester executes anything.

### MCP server

```bash
claude mcp add docs-rag -- "$PWD/.venv/bin/python" -m mcp_servers.rag
```

Tools: `list_collections`, `rag_search` (hybrid + reranked), `read_file`. Ollama and Qdrant must
be running; the client starts the server itself.

### Docker

```bash
docker compose --profile app up -d --build    # app + Qdrant -> http://127.0.0.1:8765
```

Ollama stays on the host. The port is bound to `127.0.0.1` only: the app has no auth and the
tester runs code. Indexed folders are mounted read-only at their host paths (`SOURCES_DIR`,
default `~/Documents`).

### Evals

```bash
python -m evals.retrieval evals/retrieval_work.jsonl --collection work          # hit@k, MRR
python -m evals.run evals/qa_docs.jsonl --collection docs --provider local       # answers
python -m evals.run evals/results/<run>.json --rejudge --judge-model gemma4:26b  # re-grade only
python -m evals.report evals/results/*.json
```

Judges: the local model (default), another local model (`--judge-model`), Claude through the
Claude Code CLI (`--judge claude-code`, uses a Claude subscription) or the Claude API
(`--judge claude`). `--rejudge` grades saved answers again without rerunning the agent.

## Configuration

All settings live in `.env`; see [`.env.example`](.env.example). The main ones:

| Variable | Default | Meaning |
|---|---|---|
| `LOCAL_MODEL` | `qwen3.6` | Ollama model for the agents |
| `LOCAL_URL` | `http://localhost:11434/v1` | Ollama (OpenAI-compatible API) |
| `AGENT_MODEL` | `claude-opus-5-5` | model for `--provider anthropic` |
| `EMBED_MODEL` | `qwen3-embedding:0.6b` | embeddings |
| `QDRANT_URL` | unset (embedded store) | Qdrant server |
| `RERANK_MODEL` | `jinaai/jina-reranker-v2-base-multilingual` | empty disables reranking |

Ollama's default context window is small for agents: start it with
`OLLAMA_CONTEXT_LENGTH=32768 ollama serve`.

## Project layout

```
agent.py        CLI
core/           agent loop for both providers, tools, workspace sandboxing, usage and pricing
rag/            loaders, chunking, embeddings, Qdrant store, ingest, search, rerank
agents/         researcher, tester, supervisor, citations, LangGraph variant
mcp_servers/    MCP server over the index
app/            desktop app: FastAPI + pywebview, React UI in app/web
evals/          retrieval and answer evals, judges, deterministic checks, results
tests/          pytest (no Ollama or Qdrant needed; runs in CI)
docs/           ArduPlane wiki sample corpus (CC BY-SA 3.0)
```

## Roadmap

- MCP server for flight logs (`.bin` / `.tlog` via pymavlink), so answers can link a log event to
  the documentation.
- Tracing with Langfuse.
- Model routing: a light path for simple questions, measured with the evals.

## License

Code: [MIT](LICENSE). The ArduPlane pages in [`docs/`](docs) come from the
[ArduPilot wiki](https://github.com/ArduPilot/ardupilot_wiki) under CC BY-SA 3.0, see
[`docs/README.md`](docs/README.md).
