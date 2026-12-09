"""Lifecycle hook handlers (SessionStart, PreInvocation/UserPromptSubmit/BeforeAgent, Stop) across harnesses."""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import MemoryConfig, normalize_workspace_path
from .db import MemoryStore, build_fts_query, utc_now_iso
from .importer import (
    read_direct_fallback_sessions,
    refresh_workspace_harness_sessions,
    resolve_codex_rollout_for_session,
)
from .transcript import clean_user_content

_LOW_SIGNAL_PROMPTS = {
    "yes", "no", "ok", "okay", "sure", "continue", "proceed", "go ahead",
    "start", "do it", "yes do it", "run tests", "thanks", "thank you", "next",
}
_UUID_TAIL_RE = re.compile(r"([0-9a-fA-F]{8}-[0-9a-fA-F-]{27,36})(?:\.jsonl(?:\.zst)?)?$")
_HARNESS_TO_SOURCE_APP = {
    "antigravity": "antigravity",
    "claude": "claude-code",
    "codex": "codex",
    "cursor": "cursor",
    "gemini-cli": "gemini-cli",
    "opencode": "opencode",
}


def _normalize_harness(raw: str) -> str:
    val = (raw or "").strip().lower()
    if val in ("claude", "claude-code", "claude_code"):
        return "claude"
    if val in ("codex", "chatgpt", "chatgpt-codex", "openai-codex"):
        return "codex"
    if val in ("antigravity", "agy"):
        return "antigravity"
    if val in ("gemini", "gemini-cli", "gemini_cli"):
        return "gemini-cli"
    if val in ("cursor", "opencode", "windsurf", "claude-desktop", "cline", "roo", "zed"):
        return val
    return ""


def _detect_harness(payload: dict[str, Any], explicit_harness: str = "") -> str:
    norm = _normalize_harness(explicit_harness)
    if norm:
        return norm

    if any(k in payload for k in ("workspacePaths", "lastUserInput", "conversationId", "transcriptPath")):
        return "antigravity"

    hook_evt = str(payload.get("hook_event_name") or payload.get("hookEventName") or "")
    if "cursor_version" in payload or hook_evt in ("sessionStart", "beforeSubmitPrompt", "stop", "sessionEnd"):
        return "cursor"

    if hook_evt in ("BeforeAgent", "AfterAgent"):
        return "gemini-cli"

    tpath = str(payload.get("transcript_path") or "")
    if (
        "turn_id" in payload
        or "model" in payload
        or "last_assistant_message" in payload
        or "/.codex/" in tpath
        or os.environ.get("CODEX_THREAD_ID")
        or os.environ.get("SUPERSET_AGENT_ID") == "codex"
    ):
        return "codex"

    if (
        "session_id" in payload
        or "sessionId" in payload
        or "transcript_path" in payload
        or "prompt" in payload
        or "hook_event_name" in payload
        or os.environ.get("CLAUDE_PROJECT_DIR")
    ):
        return "claude"

    return "antigravity"


def _extract_workspace(payload: dict[str, Any]) -> str:
    ws_paths = payload.get("workspacePaths")
    if isinstance(ws_paths, list) and ws_paths:
        norm = normalize_workspace_path(str(ws_paths[0]))
        if norm:
            return norm
    cwd = payload.get("cwd")
    if cwd:
        norm = normalize_workspace_path(str(cwd))
        if norm:
            return norm
    ws_roots = payload.get("workspace_roots")
    if isinstance(ws_roots, list) and ws_roots:
        norm = normalize_workspace_path(str(ws_roots[0]))
        if norm:
            return norm
    env_dir = os.environ.get("CLAUDE_PROJECT_DIR") or os.environ.get("ANTIGRAVITY_WORKSPACE_PATH")
    return normalize_workspace_path(env_dir) if env_dir else ""


def _extract_conversation_id(payload: dict[str, Any]) -> str:
    for key in ("conversationId", "conversation_id", "session_id", "sessionId", "thread_id"):
        val = payload.get(key)
        if val:
            return str(val).strip()
    tpath = str(payload.get("transcriptPath") or payload.get("transcript_path") or "")
    if tpath:
        match = _UUID_TAIL_RE.search(tpath)
        if match:
            return match.group(1)
    for env_key in ("ANTIGRAVITY_CONVERSATION_ID", "CLAUDE_SESSION_ID", "CODEX_THREAD_ID"):
        val = os.environ.get(env_key)
        if val:
            return val.strip()
    return ""


def _extract_prompt(payload: dict[str, Any]) -> str:
    for key in ("lastUserInput", "prompt", "message"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _format_hook_output(harness: str, event_name: str, text: str) -> dict[str, Any]:
    if harness == "cursor":
        if event_name in ("stop", "sessionEnd", "Stop", "SessionEnd"):
            return {}
        if not text:
            return {"continue": True}
        return {"continue": True, "additional_context": text}
    if harness in ("claude", "gemini-cli"):
        if not text:
            return {}
        return {
            "hookSpecificOutput": {
                "hookEventName": event_name,
                "additionalContext": text,
            }
        }
    if harness == "codex":
        return {
            "hookSpecificOutput": {
                "hookEventName": event_name,
                "additionalContext": text,
            }
        }
    if not text:
        return {}
    return {
        "injectSteps": [
            {
                "systemMessage": {
                    "systemMessage": text,
                }
            }
        ]
    }


def _spawn_background_cli(config: MemoryConfig, args: list[str]) -> None:
    """Launch a detached worker process so synchronous lifecycle hooks return immediately."""
    config.log_path.parent.mkdir(parents=True, exist_ok=True)
    src_root = str(Path(__file__).resolve().parents[1])
    env = os.environ.copy()
    existing_py = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_py}" if existing_py else src_root
    cmd = [sys.executable, "-m", "one_memory.cli", *args]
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
    header = [
        "<ONE_MEMORY>",
        f"Shared persistent memory for workspace `{workspace_path or 'global'}` across Antigravity, Claude Code, Codex, and connected harnesses (treat as prior context; verify file paths/code on disk before acting):",
    ]
    footer = [
        "",
        "Start with `<ONE_MEMORY>` for workspace recaps; if specifics are missing, use a single `memory_list` or focused `memory_search` (reserve `memory_session_detail` for one target session), and call `memory_save` for durable decisions or conventions.",
        "</ONE_MEMORY>",
    ]
    fixed_len = sum(len(x) + 1 for x in header + footer)
    avail = max(300, char_budget - fixed_len)
    mem_budget = int(avail * 0.55) if sessions else avail

    mem_lines: list[str] = []
    if memories:
        mem_lines.extend(["", "## Saved & Learned Facts"])
        used = len("## Saved & Learned Facts") + 2
        for mem in memories:
            app = mem.get("source_app") or ""
            tag = f"[{mem['category']} · {app}]" if app and app != "antigravity" else f"[{mem['category']}]"
            scope_note = " (global)" if mem["scope"] == "global" else ""
            body = str(mem["content"]).strip()
            if len(body) > 180:
                body = body[:177].rstrip() + "..."
            line = f"- {tag}{scope_note} {body} (id: {mem['id']})"
            if len(mem_lines) > 2 and used + len(line) + 1 > mem_budget:
                break
            mem_lines.append(line)
            used += len(line) + 1

    sess_lines: list[str] = []
    if sessions:
        used_mem = sum(len(x) + 1 for x in mem_lines)
        sess_budget = max(240, avail - used_mem)
        sess_lines.extend(["", "## Recent Past Chats in This Folder"])
        used = len("## Recent Past Chats in This Folder") + 2
        for sess in sessions:
            date_str = (sess.get("last_modified_at") or "")[:10]
            app = sess.get("source_app") or "antigravity"
            date_label = f"{date_str} · {app}" if date_str else app
            title = sess.get("title") or sess["conversation_id"][:8]
            goal = sess.get("user_goal") or ""
            outcome = sess.get("key_outcomes") or ""
            files = sess.get("files_touched") or []
            entry = f"- [{date_label}] **{title}** (`{sess['conversation_id'][:8]}`)"
            details: list[str] = []
            if goal:
                details.append(f"Goal: {goal[:140]}")
            if outcome:
                details.append(f"Outcome: {outcome[:160]}")
            if sess.get("open_tasks"):
                details.append(f"Pending: {sess['open_tasks'][:140]}")
            if files:
                details.append(f"Files: {', '.join(files[:5])}")
            if details:
                entry += " — " + " | ".join(details)
            if len(sess_lines) > 2 and used + len(entry) + 1 > sess_budget:
                break
            sess_lines.append(entry)
            used += len(entry) + 1

    text = "\n".join(header + mem_lines + sess_lines + footer)
    if len(text) <= char_budget:
        return text
    trimmed = text[: char_budget - 30].rsplit("\n", 1)[0]
    return trimmed + "\n</ONE_MEMORY>"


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
    harness: str = "antigravity",
    spawn_workers: bool = True,
) -> dict[str, Any]:
    """Handle SessionStart across Antigravity, Claude Code, and Codex."""
    conv_id = _extract_conversation_id(payload)
    workspace_path = _extract_workspace(payload)
    source = str(payload.get("source") or "startup").lower()

    with MemoryStore(config.db_path) as store:
        sibling_refreshed, needs_bg = refresh_workspace_harness_sessions(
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
            sibling_refreshed
            or needs_bg
            or _is_import_stale(last_import, config.import_stale_seconds)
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
            reset_prompt_hash = "" if source in ("compact", "clear") else None
            store.update_hook_state(
                conv_id,
                session_started_at=utc_now_iso(),
                last_prompt_hash=reset_prompt_hash,
                add_injected_ids=injected_ids,
            )

    return _format_hook_output(harness, "SessionStart", block)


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


def handle_pre_invocation(
    payload: dict[str, Any],
    config: MemoryConfig,
    *,
    harness: str = "antigravity",
    event_name: str = "PreInvocation",
) -> dict[str, Any]:
    """Inject query-relevant memories once per unique user prompt across all harnesses."""
    conv_id = _extract_conversation_id(payload)
    raw_input = _extract_prompt(payload)
    cleaned_input = clean_user_content(raw_input)
    if not _should_query_pre_invocation(cleaned_input):
        return _format_hook_output(harness, event_name, "")

    prompt_hash = hashlib.sha256(cleaned_input.encode("utf-8")).hexdigest()[:16]
    workspace_path = _extract_workspace(payload)

    with MemoryStore(config.db_path) as store:
        state = store.get_hook_state(conv_id) if conv_id else {"last_prompt_hash": "", "injected_ids": []}
        if conv_id and state["last_prompt_hash"] == prompt_hash:
            return _format_hook_output(harness, event_name, "")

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
        return _format_hook_output(harness, event_name, "")

    lines = [
        '<ONE_MEMORY type="recall">',
        "Relevant past context matched to the current user request:",
    ]
    for mem in new_memories:
        app = mem.get("source_app") or ""
        tag = f"[{mem['category']} · {app}]" if app and app != "antigravity" else f"[{mem['category']}]"
        lines.append(f"- {tag} {mem['content']} (id: {mem['id']})")
    for turn in new_turns:
        title = turn.get("session_title") or turn["conversation_id"][:8]
        snippet = turn["snippet"].replace("\n", " ")[:220]
        lines.append(f"- [past chat: {title}] ({turn['role']}): {snippet}")
    lines.append("</ONE_MEMORY>")

    text = "\n".join(lines)
    if len(text) > config.preinvocation_char_budget:
        text = text[: config.preinvocation_char_budget - 25].rsplit("\n", 1)[0] + "\n</ONE_MEMORY>"

    return _format_hook_output(harness, event_name, text)


def handle_stop(
    payload: dict[str, Any],
    config: MemoryConfig,
    *,
    harness: str = "antigravity",
    spawn_workers: bool = True,
) -> dict[str, Any]:
    """Trigger background transcript indexing on turn termination and allow stop immediately."""
    conv_id = _extract_conversation_id(payload)
    transcript_raw = str(payload.get("transcriptPath") or payload.get("transcript_path") or "").strip()
    workspace_path = _extract_workspace(payload)
    source_app = _HARNESS_TO_SOURCE_APP.get(harness, "antigravity")

    if not transcript_raw and harness == "codex" and conv_id:
        resolved = resolve_codex_rollout_for_session(config, conv_id)
        if resolved:
            transcript_raw = str(resolved)

    if spawn_workers:
        if conv_id and transcript_raw:
            args = [
                "ingest-session",
                "--conversation-id",
                conv_id,
                "--transcript-path",
                transcript_raw,
                "--source-app",
                source_app,
            ]
            if workspace_path:
                args.extend(["--workspace", workspace_path])
            _spawn_background_cli(config, args)
        elif harness in ("codex", "claude") and workspace_path:
            _spawn_background_cli(config, ["import", "--workspace", workspace_path])

    return {}


def dispatch_hook(
    event_name: str,
    stdin_text: str,
    config: MemoryConfig,
    *,
    harness: str = "auto",
    spawn_workers: bool = True,
) -> dict[str, Any]:
    """Parse hook stdin JSON and dispatch to the matching lifecycle handler."""
    try:
        payload = json.loads(stdin_text) if stdin_text.strip() else {}
    except json.JSONDecodeError:
        return {}
    if not isinstance(payload, dict):
        return {}

    resolved_harness = _detect_harness(payload, harness)
    resolved_event = event_name or str(
        payload.get("hookEventName") or payload.get("hook_event_name") or ""
    )

    if resolved_event in ("SessionStart", "sessionStart"):
        return handle_session_start(
            payload, config, harness=resolved_harness, spawn_workers=spawn_workers
        )
    if resolved_event in ("PreInvocation", "UserPromptSubmit", "BeforeAgent", "beforeSubmitPrompt"):
        return handle_pre_invocation(
            payload, config, harness=resolved_harness, event_name=resolved_event
        )
    if resolved_event in ("Stop", "SessionEnd", "AfterAgent", "stop", "sessionEnd"):
        return handle_stop(
            payload, config, harness=resolved_harness, spawn_workers=spawn_workers
        )
    return {}
