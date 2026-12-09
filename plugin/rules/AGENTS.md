# OneMemory Cross-Harness Workspace Memory Policy

When `<ONE_MEMORY>` context is present in a conversation (shared across **Antigravity**, **Claude Code**, **Codex**, and connected MCP harnesses), follow these guidelines:

1. **Ground prior context in current files:** Treat injected memories and past session summaries as reliable leads, not infallible truth — verify referenced file paths, symbols, or behaviors on disk before editing code.
2. **Keep recaps & lookups lightweight (strict token discipline):**
   - For broad workspace recap questions (e.g., *"what did we work on in previous chats?"*), summarize directly from `<ONE_MEMORY>` plus **at most 1 `memory_list`** call (default `limit`). Do **not** bulk-call `memory_session_detail`, run broad filler/stopword queries (`"the app fix"`), or launch external CLI transcript crawlers (like `ctx`) unless the user explicitly asks for verbatim turn logs.
   - Only when a specific topic is missing from `<ONE_MEMORY>` and `memory_list`, run **1 focused `memory_search`** (`2–6` specific keywords, `limit <= 8`). Reserve `memory_session_detail` for at most one specific `conversation_id` when summaries lack a needed decision or bug detail.
3. **Save durable learnings cleanly:** Call `memory_save` when the user states a lasting preference, convention, architectural decision, or non-obvious root cause so every harness stays on the same page. Use `scope: "global"` only for personal workflow preferences that apply across every project; use `scope: "workspace"` for repo-specific facts.
4. **Update rather than duplicate:** When a fact or decision replaces an older saved memory ID, pass `replaces_id` to `memory_save` (or remove stale items with `memory_forget`).
5. **Stay unobtrusive:** Use remembered context naturally without repeating raw `<ONE_MEMORY>` blocks verbatim unless the user asks to inspect stored memories.
