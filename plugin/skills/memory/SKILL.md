---
name: memory
description: >-
  Inspect, search, save, curate, or reindex Antigravity's persistent cross-chat
  workspace memory. Use when the user asks what was remembered from prior chats,
  wants to save or forget preferences/decisions, or wants to rebuild the local
  SQLite + zvec memory index across Antigravity App, CLI, and IDE sessions.
---

# Memory Management Workflow

Use the `antigravity-memory` MCP tools efficiently without bloating the context window:

1. **Broad recaps & session overview (`memory_list` first)**:
   Call `memory_list` once with the current `workspace_path` (`limit: 8`) to inspect saved facts, recent session summaries, touched files, and index counts. For general recap questions, synthesize directly from `<ANTIGRAVITY_MEMORY>` and `memory_list` without drilling into raw transcripts.
2. **Targeted topic lookup (`memory_search`)**:
   Call `memory_search` with **2–6 specific keywords** (`query`, `workspace_path`, `limit: 6`, optional `category`). Never issue broad catch-all/stopword queries.
3. **Single-session turn inspection (`memory_session_detail`)**:
   Call `memory_session_detail` only for a **single** specific `conversation_id` (`limit: 10`, paginate with `offset` only if needed) when summaries do not cover the exact decision or bug fix requested. Never fan out parallel `memory_session_detail` calls across multiple sessions.
4. **Save or replace facts**:
   Call `memory_save` with concise atomic statements (`content`, `category`, `scope`, `workspace_path`, optional `replaces_id`).
5. **Delete wrong or stale memories**:
   Call `memory_forget` with `memory_id`.
6. **Reindex existing Antigravity App / CLI / IDE conversations**:
   Call `memory_reindex` (optionally scoped to `workspace_path`) to ingest historical transcripts and refresh `zvec` embeddings.
7. **Prune stale metadata**:
   Call `memory_prune` to purge expired `hook_state` and old deleted/superseded entries.
