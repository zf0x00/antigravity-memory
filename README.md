<p align="center">
  <img src="assets/icon.png" alt="Antigravity Memory" width="112" />
</p>

# Antigravity Memory

Persistent, workspace-scoped cross-chat memory for **Google Antigravity** (Antigravity IDE, Antigravity 2.0, and `agy` CLI) — built as a native Antigravity plugin combining **SQLite FTS5**, **`alibaba/zvec` (`0.8.1`)**, and local **`fastembed` MTEB ONNX embeddings** with **zero Ollama or external daemon dependencies**.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

---

## Why This Exists

Out of the box, opening a new chat in the same workspace starts with zero memory of prior sessions' architectural decisions, conventions, or bug root causes. `antigravity-memory` solves this natively via Antigravity's plugin lifecycle (`hooks.json` + `mcp_config.json` + `rules/AGENTS.md` + `skills/memory/SKILL.md`) without modifying the Antigravity binary or running heavy local LLM daemons.

## Architecture

1. **Lifecycle Hooks ([`plugin/hooks.json`](plugin/hooks.json))**
   - **`SessionStart`** (~`85 ms` cold): Reads workspace-scoped learned facts, pending tasks, and recent session summaries from `~/.gemini/memory/memory.sqlite` (with automatic refresh of modified sibling sessions and fallback to Antigravity session summaries), injecting a bounded `<ANTIGRAVITY_MEMORY>` block before Turn 1.
   - **`PreInvocation`** (~`90 ms` via warm socket, ~`74 ms` FTS5 fallback): Runs once per unique user prompt (deduped across multi-step tool loops) and skips trivial confirmations (`"yes"`, `"continue"`, `"ok"`). Queries the MCP server's warm `RecallSocketServer` (`AF_UNIX`) for **`~12 ms`** hybrid semantic + BM25 recall without reloading ONNX weights.
   - **`Stop`** (~`68 ms`): Spawns a detached background worker to incrementally parse `transcript.jsonl` / `transcript_full.jsonl`, extract durable decisions/conventions/bugfixes, sanitize touched file paths, update session summaries, and sync `zvec` embeddings.
2. **Bounded Stdio MCP Server ([`plugin/mcp_config.json`](plugin/mcp_config.json))**
   - Exposes `memory_search`, `memory_save`, `memory_forget`, `memory_list`, `memory_session_detail` (with `offset` paging), `memory_reindex`, and `memory_prune` over JSON-RPC 2.0 `stdio`.
   - Enforces a strict **`7,500`-character** compact JSON payload cap across search, list, and detail tools so responses stay inline (~1.8K tokens max) and never bloat context windows or spill giant temp files.
   - Hosts `RecallSocketServer` so hooks share the already-warm ONNX runtime (`BAAI/bge-small-en-v1.5`, 384d quantized) and `zvec` HNSW index.
3. **Workspace Isolation & Graceful Degradation**
   - Matches exact workspace path, child subdirectories, or shared Git repository root (`repo_root`) while preventing generic parent folders (like `~`) from bleeding across unrelated repos.
   - Automatically degrades cleanly to zero-dependency SQLite FTS5 (`stdlib sqlite3`) if vector packages aren't installed.

---

## Quick Start

```bash
git clone https://github.com/zf0x00/antigravity-memory.git
cd antigravity-memory
./scripts/install.sh
```

What `./scripts/install.sh` does:
1. Creates `.venv` (prefers `uv venv --python 3.12`, falls back to `python3 -m venv` + `pip`) and installs `antigravity-memory[vector,dev]` (or FTS5-only `[dev]` with `--no-vectors`).
2. Symlinks [`plugin/`](plugin/) to `~/.gemini/config/plugins/antigravity-memory`.
3. Validates the plugin manifest/hooks with `agy plugin validate` if `agy` is installed.

### Backfill Existing Chats (Optional)

Import prior conversations across `~/.gemini/antigravity`, `~/.gemini/antigravity-cli`, and `~/.gemini/antigravity-ide`:

```bash
.venv/bin/python -m antigravity_memory.cli import
```

Then **restart Antigravity IDE** (or reload plugins/MCP) once so Antigravity loads the new plugin and starts the warm MCP server.

---

## Benchmarks & Measured Results

Measured on **Apple Silicon (`macOS-26.6.2-arm64`, Python `3.12.13`, `zvec 0.8.1`, `fastembed 0.9.1`, `BAAI/bge-small-en-v1.5`)**:

### 1. Retrieval Quality & Search Latency (12 queries: 5 exact + 7 paraphrase, 0 cross-workspace bleed)

| Mode | Recall@1 | Exact R@1 | Paraphrase R@1 | MRR | Latency p50 | Latency p95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FTS5 only** (SQLite BM25) | `0.667` | `1.000` | `0.429` | `0.667` | `0.42 ms` | `0.54 ms` |
| **zvec only** (`bge-small-en-v1.5`, 384d) | `0.833` | `1.000` | `0.714` | `0.896` | `8.22 ms` | `8.97 ms` |
| **Hybrid RRF (FTS5 + zvec)** | **`0.917`** | **`1.000`** | **`0.857`** | **`0.938`** | **`8.97 ms`** | **`9.45 ms`** |

### 2. Hooks, Warm Socket, MCP & Payload Caps

| Operation | Measured Result |
| :--- | :--- |
| Direct `RecallSocketServer` semantic search (`PreInvocation` backend) | **`11.71 ms` p50** (`10.58 ms` min, `12.50 ms` max) |
| Full `PreInvocation` hook subprocess via warm socket (`hook.sh`) | **`89.59 ms` p50** (`90.61 ms` mean) |
| Cold hook subprocesses (`FTS5` mode) | `SessionStart` **`85.11 ms` p50** · `PreInvocation` **`73.84 ms` p50** · `Loop dedup` **`69.65 ms` p50** · `Stop` **`67.83 ms` p50** |
| Cold MCP stdio `initialize` / 1st search (loads ONNX) | **`58.10 ms`** init / **`331.57 ms`** first search |
| Warm MCP `memory_search` (`595` sessions / `37.9 MB` SQLite / `174 MB` `zvec`) | **`57.66–60.31 ms`** (`10.41–10.96 ms` on compact synthetic index) |
| Full local history FTS5 backfill (`595` sessions, `2,783` turns) | **`2.32 s`** (`256.5 sessions/s`, `1,199.8 turns/s`) |
| Hard `7,500`-char cap under heavy stress (`30 × ~1.2 KB` turns, `limit=100`) | `memory_list`: **`7,064`** chars · `memory_search`: **`7,000`** chars · `memory_session_detail`: **`7,280`** chars |

### 3. Real Antigravity IDE Chat Comparisons (Before vs. After)

- **Project implementation status check (repo WITH vs WITHOUT memory):**
  - **With `antigravity-memory`:** **`29s`**, `28` steps, **`54.9K`** total tokens (`29.3K` conversation)
  - **Without memory:** `39s`, `32` steps, `60.0K` total tokens (`34.0K` conversation) → **`10s` faster & `5.1K` fewer tokens**
- **Conceptual recall of chat-only decisions not present on disk (`zvec` vs filename/log grep):**
  - **With `antigravity-memory`:** **`7s`**, `8` steps, **`24.8K`** total (`3K` conversation)
  - **Without memory:** `39s`, `16` steps, `44.9K` total (`20K` conversation) → **`5.5×` faster & `6.7×` smaller conversation**
- **Multi-session workspace recap (`10` prior sessions):** **`6s`**, `8` steps, **`30.2K`** total (`5.5K` conversation)
- **Live cross-chat save → recall (`SessionStart` + `PreInvocation`):** Zero extra tool calls in Chat 2, **`4%` context (`813` conversation tokens)**

---

## Reproduce Benchmarks & Tests

Run the full regression suite (`23` unit + end-to-end MCP/hook/`zvec` tests):

```bash
.venv/bin/pytest -v tests
```

Run the **reproducible synthetic benchmark** (isolated temporary SQLite + `zvec`, requires no existing Antigravity history — safe for clean machines and CI):

```bash
.venv/bin/python benchmarks/run_benchmark.py --synthetic-only
```

Run the **full local benchmark** (adds FTS5 backfill throughput, disk footprint, and warm MCP latency against your own `~/.gemini/memory` data if present):

```bash
.venv/bin/python benchmarks/run_benchmark.py --json-out benchmarks/latest_report.json
```

*(Optional Apple Silicon embedding comparison)* Benchmark `BAAI/bge-small-en-v1.5` vs `Qwen/Qwen3-Embedding-0.6B-Q` (`CoreML`/`CPU`/`MLX`). Note that this downloads ~580 MB from HuggingFace on first run:

```bash
.venv/bin/python benchmarks/compare_qwen3_mac.py
```

---

## MCP Tools & CLI

Exposed MCP tools ([`src/antigravity_memory/mcp_server.py`](src/antigravity_memory/mcp_server.py)):
- `memory_list`: List active memories and recent session summaries (recommended first call for recaps; `limit` default `8`, max `20`).
- `memory_search`: Hybrid BM25 + `zvec` RRF search across memories, sessions, and turns (`limit` default `6`, max `15`).
- `memory_session_detail`: Paginated (`limit` default `10`, max `25`, plus `offset`) turn-by-turn inspection for a single `conversation_id`.
- `memory_save` / `memory_forget`: Save or supersede (`replaces_id`) structured workspace or global facts (`fact`, `decision`, `preference`, `bugfix`, `architecture`, `convention`, `todo`), or delete stale memories.
- `memory_reindex` / `memory_prune`: Rebuild/refresh local Antigravity transcripts into SQLite + `zvec`, or prune old `hook_state` and soft-deleted entries.

Useful CLI subcommands ([`src/antigravity_memory/cli.py`](src/antigravity_memory/cli.py)):

```bash
.venv/bin/python -m antigravity_memory.cli status
.venv/bin/python -m antigravity_memory.cli search "your query" --workspace /path/to/repo
.venv/bin/python -m antigravity_memory.cli import --workspace /path/to/repo
.venv/bin/python -m antigravity_memory.cli prune
```

---

## Configuration

Optional settings can be passed via environment variables or `~/.gemini/memory/config.json`:

- `ANTIGRAVITY_MEMORY_DB`: Override SQLite path (default `~/.gemini/memory/memory.sqlite`)
- `ANTIGRAVITY_MEMORY_ZVEC_DIR`: Override `zvec` index directory (default `~/.gemini/memory/zvec_index`)
- `ANTIGRAVITY_MEMORY_EMBED_MODEL`: Embedding model (default `BAAI/bge-small-en-v1.5`; also supports `Qwen/Qwen3-Embedding-0.6B-Q` or `mlx-community/Qwen3-Embedding-0.6B-mxfp8`)
- `ANTIGRAVITY_MEMORY_EMBED_BACKEND`: `auto`, `fastembed`, or `mlx` (Apple Silicon Metal via `mlx-embeddings`)
- `ANTIGRAVITY_MEMORY_EMBED_DIM`: Optional Matryoshka dimension truncation (e.g. `384` or `256`)
- `ANTIGRAVITY_MEMORY_ORT_PROVIDERS`: Optional ONNX Runtime providers (e.g. `CoreMLExecutionProvider,CPUExecutionProvider`)
- `ANTIGRAVITY_MEMORY_ENABLE_VECTORS`: Set `false` to run SQLite FTS5-only mode
- `ANTIGRAVITY_MEMORY_STARTUP_CHARS` / `ANTIGRAVITY_MEMORY_PRE_CHARS`: Hook character budgets (defaults `2400` / `1200`)

> [!NOTE]
> If you update files under `src/antigravity_memory/` while Antigravity IDE is open, restart Antigravity (or reload the MCP server) so the long-lived `mcp-server.sh` process reloads the updated modules and schemas.

## License

[MIT](LICENSE)
