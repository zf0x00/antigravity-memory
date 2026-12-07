"""Lifecycle hook handlers (SessionStart, PreInvocation, Stop) for Antigravity."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import MemoryConfig, normalize_workspace_path
from .db import MemoryStore, build_fts_query, utc_now_iso
from .importer import index_single_session, read_direct_fallback_sessions
from .transcript import clean_user_content

_LOW_SIGNAL_PROMPTS = {
    "yes", "no", "ok", "okay", "sure", "continue", "proceed", "go ahead",
    "start", "do it", "yes do it", "run tests", "thanks", "thank you", "next",
}


def _extract_workspace(payload: dict[str, Any]) -> str:
    ws_paths = payload.get("workspacePaths")
    if isinstance(ws_paths, list) and ws_paths:
        norm = normalize_workspace_path(str(ws_paths[0]))
        if norm:
            return norm
    cwd = payload.get("cwd")
    return normalize_workspace_path(str(cwd)) if cwd else ""


def _spawn_background_cli(config: MemoryConfig, args: list[str]) -> None:
    """Launch a detached worker process so synchronous Antigravity hooks return immediately."""
    config.log_path.parent.mkdir(parents=True, exist_ok=True)
    src_root = str(Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_py}" if existing_py else src_root
    cmd = [sys.executable, "-m", "antigravity_memory.cli", *args]
    try:
        with open(config.log_path, "a", encoding="utf-8") as log_file:
            subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=log_file,
                env=env,
                start_new_session=True,
                close_fds=True,
            )
    except OSError:
        pass


def _is_import_stale(last_import_iso: str, stale_seconds: int) -> bool:
    if not last_import_iso:
        return True
    try:
        parsed = datetime.fromisoformat(last_import_iso.replace("Z", "+00:00"))
        age = (datetime.now(timezone.utc) - parsed).total_seconds()
        return age >= stale_seconds
    except ValueError:
        return True


def _format_startup_block(
    workspace_path: str,
    memories: list[dict[str, Any]],
    sessions: list[dict[str, Any]],
    char_budget: int,
) -> str:
    if not memories and not sessions:
        return ""
    lines: list[str] = [
        "<ANTIGRAVITY_MEMORY>",
        f"Persistent memory for workspace `{workspace_path or 'global'}` (treat as prior context; verify file paths/code on disk before acting):",
    ]
    if memories:
        lines.append("")
        lines.append("## Saved & Learned Facts")
        for mem in memories:
            tag = f"[{mem['category']}]"
            scope_note = " (global)" if mem["scope"] == "global" else ""
            lines.append(f"- {tag}{scope_note} {mem['content']} (id: {mem['id']})")

    if sessions:
        lines.append("")
        lines.append("## Recent Past Chats in This Folder")
        for sess in sessions:
            date_str = (sess.get("last_modified_at") or "")[:10]
            title = sess.get("title") or sess["conversation_id"][:8]
            goal = sess.get("user_goal") or ""
            outcome = sess.get("key_outcomes") or ""
            files = sess.get("files_touched") or []
            entry = f"- [{date_str}] **{title}** (`{sess['conversation_id'][:8]}`)"
            details: list[str] = []
            if goal:
                details.append(f"Goal: {goal[:160]}")
            if outcome:
                details.append(f"Outcome: {outcome[:180]}")
            if sess.get("open_tasks"):
                details.append(f"Pending: {sess['open_tasks'][:150]}")
            if files:
                details.append(f"Files: {', '.join(files[:5])}")
            if details:
                entry += " — " + " | ".join(details)
            lines.append(entry)

    lines.append("")
    lines.append(
        "Start with `<ANTIGRAVITY_MEMORY>` for workspace recaps; if specifics are missing, use a single `memory_list` or focused `memory_search` (reserve `memory_session_detail` for one target session), and call `memory_save` for durable decisions or conventions."
    )
    lines.append("</ANTIGRAVITY_MEMORY>")

    text = "\n".join(lines)
    if len(text) <= char_budget:
        return text
    trimmed = text[: char_budget - 30].rsplit("\n", 1)[0]
    return trimmed + "\n</ANTIGRAVITY_MEMORY>"


def _parse_iso_epoch(iso_str: str) -> float:
    if not iso_str:
        return 0.0
    try:
        ts = iso_str.strip().replace("Z", "+00:00")
        if " " in ts and "T" not in ts:
            ts = ts.replace(" ", "T", 1)
        dt = datetime.fromisoformat(ts)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return 0.0


def _refresh_stale_workspace_sessions(
    store: MemoryStore,
    config: MemoryConfig,
    workspace_path: str,
    exclude_conversation_id: str,
) -> bool:
    """Refresh up to 3 recent sibling transcripts in the same folder if modified on disk."""
    if not workspace_path:
        return False
    refreshed = False
    for sess in store.list_recent_sessions(
        workspace_path=workspace_path,
        exclude_conversation_id=exclude_conversation_id,
        limit=3,
    ):
        tpath_raw = sess.get("transcript_path") or ""
        if not tpath_raw:
            continue
        tpath = Path(tpath_raw)
        if not tpath.is_file():
            continue
        try:
            mtime = tpath.stat().st_mtime
        except OSError:
            continue
        last_epoch = _parse_iso_epoch(sess.get("last_modified_at", ""))
        if mtime > last_epoch + 2.0:
            res = index_single_session(
                store=store,
                config=config,
                conversation_id=sess["conversation_id"],
                transcript_path=tpath,
                workspace_path=sess["workspace_path"],
                source_app=sess.get("source_app", "antigravity"),
                title=sess.get("title", ""),
                parent_conversation_id=sess.get("parent_conversation_id", ""),
                nesting_depth=int(sess.get("nesting_depth", 0)),
                vector_store=None,
                sync_vectors=False,
            )
            if res.get("updated"):
                refreshed = True
    return refreshed


def _should_query_pre_invocation(cleaned_input: str) -> bool:
    if len(cleaned_input) < 8:
        return False
    low = cleaned_input.strip().rstrip(".!?").lower()
    if low in _LOW_SIGNAL_PROMPTS:
        return False
    if any(ch in cleaned_input for ch in ("/", ".", "_")):
        return True
    fts_and = build_fts_query(cleaned_input, "AND")
    token_count = fts_and.count(" AND ") + (1 if fts_and else 0)
    return token_count >= 2


def handle_session_start(
    payload: dict[str, Any],
    config: MemoryConfig,
    *,
    spawn_workers: bool = True,
) -> dict[str, Any]:
    """Handle SessionStart quickly and inject relevant workspace memory."""
    conv_id = str(payload.get("conversationId", ""))
    workspace_path = _extract_workspace(payload)

    with MemoryStore(config.db_path) as store:
        sibling_refreshed = _refresh_stale_workspace_sessions(
            store, config, workspace_path, conv_id
        )
        memories = store.list_memories(
            workspace_path=workspace_path,
            scope="all",
            limit=config.startup_memory_limit,
        )
        sessions = store.list_recent_sessions(
            workspace_path=workspace_path,
            exclude_conversation_id=conv_id,
            limit=config.startup_session_limit,
        )
        if not sessions and workspace_path:
            sessions = read_direct_fallback_sessions(
                config,
                workspace_path,
                exclude_conversation_id=conv_id,
                limit=config.startup_session_limit,
            )

        last_import = store.get_meta("last_import_at")
        if spawn_workers and (
            sibling_refreshed or _is_import_stale(last_import, config.import_stale_seconds)
        ):
            import_args = ["import"]
            if workspace_path:
                import_args.extend(["--workspace", workspace_path])
            _spawn_background_cli(config, import_args)

        block = _format_startup_block(
            workspace_path, memories, sessions, config.startup_char_budget
        )
        if conv_id:
            injected_ids = [m["id"] for m in memories] + [
                f"sess:{s['conversation_id']}" for s in sessions
            ]
            store.update_hook_state(
                conv_id,
                session_started_at=utc_now_iso(),
                add_injected_ids=injected_ids,
            )

    if not block:
        return {}
    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": block,
                }
            }
        ]
    }


def _query_warm_recall_socket(
    config: MemoryConfig,
    *,
    query: str,
    workspace_path: str,
    exclude_conversation_id: str,
    limit: int = 5,
) -> dict[str, Any] | None:
    """Query the warm MCP server recall socket if running for <15ms hybrid zvec recall."""
    sock_path = config.recall_socket_path
    if not sock_path.exists():
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(0.35)
            client.connect(str(sock_path))
            payload = json.dumps(
                {
                    "query": query,
                    "workspace_path": workspace_path,
                    "exclude_conversation_id": exclude_conversation_id,
                    "limit": limit,
                }
            ) + "\n"
            client.sendall(payload.encode("utf-8"))
            raw = b""
            while not raw.endswith(b"\n") and len(raw) < 262144:
                chunk = client.recv(8192)
                if not chunk:
                    break
                raw += chunk
        if not raw.strip():
            return None
        loaded = json.loads(raw.decode("utf-8", errors="replace"))
        return loaded if isinstance(loaded, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def handle_pre_invocation(payload: dict[str, Any], config: MemoryConfig) -> dict[str, Any]:
    """Inject query-relevant memories once per unique user prompt (never repeating in tool loops)."""
    conv_id = str(payload.get("conversationId", ""))
    raw_input = str(payload.get("lastUserInput", ""))
    cleaned_input = clean_user_content(raw_input)
    if not _should_query_pre_invocation(cleaned_input):
        return {}

    prompt_hash = hashlib.sha256(cleaned_input.encode("utf-8")).hexdigest()[:16]
    workspace_path = _extract_workspace(payload)

    with MemoryStore(config.db_path) as store:
        state = store.get_hook_state(conv_id) if conv_id else {"last_prompt_hash": "", "injected_ids": []}
        if conv_id and state["last_prompt_hash"] == prompt_hash:
            return {}

        already = set(state.get("injected_ids", []))
        warm_hits = _query_warm_recall_socket(
            config,
            query=cleaned_input,
            workspace_path=workspace_path,
            exclude_conversation_id=conv_id,
            limit=5,
        )
        if warm_hits is not None:
            new_memories = [
                m
                for m in warm_hits.get("memories", [])
                if m["id"] not in already
                and (m.get("vector_similarity", 0.0) >= 0.56 or m.get("rrf_score", 0.0) >= 0.025)
                and (m["scope"] == "workspace" or m["source_type"] == "explicit")
            ][:3]
            new_turns = [
                t
                for t in warm_hits.get("turns", [])
                if f"turn:{t['conversation_id']}:{t['step_index']}" not in already
                and (t.get("vector_similarity", 0.0) >= 0.58 or t.get("rrf_score", 0.0) >= 0.028)
            ][:2]
        else:
            hits = store.search(
                cleaned_input,
                workspace_path=workspace_path,
                scope="workspace" if workspace_path else "global",
                exclude_conversation_id=conv_id,
                limit=5,
            )
            new_memories = [
                m
                for m in hits["memories"]
                if m["id"] not in already
                and m.get("score", 0.0) >= 3.0
                and (m["scope"] == "workspace" or m["source_type"] == "explicit")
            ][:3]
            new_turns = [
                t
                for t in hits["turns"]
                if f"turn:{t['conversation_id']}:{t['step_index']}" not in already
                and t.get("score", 0.0) >= 3.2
            ][:2]

        if conv_id:
            add_ids = [m["id"] for m in new_memories] + [
                f"turn:{t['conversation_id']}:{t['step_index']}" for t in new_turns
            ]
            store.update_hook_state(
                conv_id,
                last_prompt_hash=prompt_hash,
                add_injected_ids=add_ids,
            )

    if not new_memories and not new_turns:
        return {}

    lines = [
        '<ANTIGRAVITY_MEMORY type="recall">',
        "Relevant past context matched to the current user request:",
    ]
    for mem in new_memories:
        lines.append(f"- [{mem['category']}] {mem['content']} (id: {mem['id']})")
    for turn in new_turns:
        title = turn.get("session_title") or turn["conversation_id"][:8]
        snippet = turn["snippet"].replace("\n", " ")[:220]
        lines.append(f"- [past chat: {title}] ({turn['role']}): {snippet}")
    lines.append("</ANTIGRAVITY_MEMORY>")

    text = "\n".join(lines)
    if len(text) > config.preinvocation_char_budget:
        text = text[: config.preinvocation_char_budget - 25].rsplit("\n", 1)[0] + "\n</ANTIGRAVITY_MEMORY>"

    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": text,
                }
            }
        ]
    }


def handle_stop(
    payload: dict[str, Any],
    config: MemoryConfig,
    *,
    spawn_workers: bool = True,
) -> dict[str, Any]:
    """Trigger background transcript indexing on turn termination and allow stop immediately."""
    conv_id = str(payload.get("conversationId", ""))
    transcript_raw = str(payload.get("transcriptPath", ""))
    workspace_path = _extract_workspace(payload)

    if spawn_workers and conv_id and transcript_raw:
        args = [
            "ingest-session",
            "--conversation-id",
            conv_id,
            "--transcript-path",
            transcript_raw,
        ]
        if workspace_path:
            args.extend(["--workspace", workspace_path])
        _spawn_background_cli(config, args)

    return {}


def dispatch_hook(
    event_name: str,
    stdin_text: str,
    config: MemoryConfig,
    *,
    spawn_workers: bool = True,
) -> dict[str, Any]:
    """Parse hook stdin JSON and dispatch to the matching Antigravity lifecycle handler."""
    try:
        payload = json.loads(stdin_text) if stdin_text.strip() else {}
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}

    resolved_event = event_name or str(payload.get("hookEventName", ""))
    if resolved_event == "SessionStart":
        return handle_session_start(payload, config, spawn_workers=spawn_workers)
    if resolved_event == "PreInvocation":
        return handle_pre_invocation(payload, config)
    if resolved_event == "Stop":
        return handle_stop(payload, config, spawn_workers=spawn_workers)
    return {}
