"""Tests for cross-harness sync across Antigravity, Claude Code, and OpenAI Codex."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import tomllib
from pathlib import Path

from one_memory.config import MemoryConfig, find_git_root, normalize_workspace_path
from one_memory.db import MemoryStore
from one_memory.hooks import dispatch_hook
from one_memory.importer import (
    import_all_surfaces,
    read_direct_fallback_sessions,
    resolve_codex_rollout_for_session,
)
from one_memory.installer import apply_harness_install
from one_memory.mcp_server import MemoryMCPServer, RecallSocketServer
from one_memory.transcript import parse_transcript

REPO_ROOT = Path(__file__).resolve().parents[1]
HOOK_SH = REPO_ROOT / "plugin" / "scripts" / "hook.sh"


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def test_git_worktree_root_alignment_across_harnesses(tmp_path: Path, monkeypatch) -> None:
    repo = tmp_path / "my_project"
    (repo / ".git" / "worktrees" / "feat-a").mkdir(parents=True)
    wt = repo / ".claude" / "worktrees" / "feat-a"
    wt.mkdir(parents=True)
    (repo / ".git" / "worktrees" / "feat-a" / "commondir").write_text("../..\n", encoding="utf-8")
    (wt / ".git").write_text(f"gitdir: {repo / '.git' / 'worktrees' / 'feat-a'}\n", encoding="utf-8")

    norm_repo = normalize_workspace_path(str(repo))
    assert find_git_root(str(repo)) == norm_repo
    assert find_git_root(str(wt)) == norm_repo

    gemini = tmp_path / ".gemini"
    monkeypatch.setenv("ONE_MEMORY_GEMINI_HOME", str(gemini))
    monkeypatch.setenv("ONE_MEMORY_ENABLE_VECTORS", "false")
    cfg = MemoryConfig.load()

    with MemoryStore(cfg.db_path) as store:
        store.save_memory(
            "Worktree rule: always use Drizzle transaction wrappers.",
            category="convention",
            scope="workspace",
            workspace_path=str(wt),
            source_app="claude-code",
        )
        # Main repo workspace sees the memory saved inside the Claude worktree
        hits = store.list_memories(workspace_path=str(repo), scope="workspace")
        assert len(hits) == 1
        assert "Drizzle transaction wrappers" in hits[0]["content"]
        assert hits[0]["source_app"] == "claude-code"


def test_claude_transcript_and_memory_md_import(tmp_path: Path, monkeypatch) -> None:
    gemini = tmp_path / ".gemini"
    claude = tmp_path / ".claude"
    ws = tmp_path / "web_app"
    (ws / ".git").mkdir(parents=True)
    slug = "-tmp-web-app"
    proj_dir = claude / "projects" / slug

    session_file = proj_dir / "11111111-2222-3333-4444-555555555555.jsonl"
    _write_jsonl(
        session_file,
        [
            {"type": "queue-operation", "operation": "enqueue", "sessionId": session_file.stem},
            {
                "type": "user",
                "isMeta": True,
                "cwd": str(ws),
                "sessionId": session_file.stem,
                "message": {"role": "user", "content": "Internal meta init"},
                "timestamp": "2026-12-08T01:00:00Z",
            },
            {
                "type": "user",
                "cwd": str(ws),
                "sessionId": session_file.stem,
                "message": {
                    "role": "user",
                    "content": "<system-reminder>ignore me</system-reminder>Always use Bun workspaces for monorepo scripts.",
                },
                "timestamp": "2026-12-08T01:00:01Z",
            },
            {
                "type": "assistant",
                "cwd": str(ws),
                "sessionId": session_file.stem,
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Internal chain"},
                        {
                            "type": "tool_use",
                            "name": "Edit",
                            "input": {"file_path": str(ws / "src" / "server.ts")},
                        },
                        {
                            "type": "tool_use",
                            "name": "Bash",
                            "input": {"command": "pytest -q tests"},
                        },
                        {
                            "type": "tool_use",
                            "name": "TodoWrite",
                            "input": {
                                "todos": [
                                    {"content": "Done item", "status": "completed"},
                                    {"content": "Deploy worker to staging", "status": "pending"},
                                ]
                            },
                        },
                        {
                            "type": "text",
                            "text": "Root cause was missing CORS header on /api/auth; fixed by updating middleware.",
                        },
                    ],
                },
                "timestamp": "2026-12-08T01:00:05Z",
            },
            {
                "type": "user",
                "cwd": str(ws),
                "sessionId": session_file.stem,
                "message": {"role": "user", "content": [{"type": "tool_result", "content": "ok"}]},
                "timestamp": "2026-12-08T01:00:06Z",
            },
            {"type": "custom-title", "customTitle": "CORS Auth Fix", "sessionId": session_file.stem},
        ],
    )

    mem_dir = proj_dir / "memory"
    mem_dir.mkdir(parents=True)
    (mem_dir / "MEMORY.md").write_text("# Index\n- [Staging Port](staging-port.md)\n", encoding="utf-8")
    (mem_dir / "staging-port.md").write_text(
        "---\nname: Staging preview port\ndescription: Staging preview server runs on port 4321\ntype: feedback\n---\n\nAlways bind local preview to 4321.\n",
        encoding="utf-8",
    )

    parsed = parse_transcript(session_file, workspace_path=str(ws))
    assert parsed.title == "CORS Auth Fix"
    assert len(parsed.turns) == 2
    assert parsed.turns[0]["content"] == "Always use Bun workspaces for monorepo scripts."
    assert parsed.files_touched == ["src/server.ts"]
    assert parsed.tool_commands == ["pytest -q tests"]
    assert parsed.open_tasks == "Deploy worker to staging"

    monkeypatch.setenv("ONE_MEMORY_GEMINI_HOME", str(gemini))
    monkeypatch.setenv("ONE_MEMORY_CLAUDE_HOME", str(claude))
    monkeypatch.setenv("ONE_MEMORY_ENABLE_VECTORS", "false")
    cfg = MemoryConfig.load()

    rep = import_all_surfaces(cfg, sync_vectors=False)
    assert rep["sessions_indexed"] == 1
    assert rep["turns_added"] == 2
    assert rep["memories_added"] >= 2  # auto extracted + staging-port.md

    # Idempotent re-import
    rep2 = import_all_surfaces(cfg, sync_vectors=False)
    assert rep2["sessions_indexed"] == 0
    assert rep2["memories_added"] == 0

    with MemoryStore(cfg.db_path) as store:
        sess = store.get_session(session_file.stem)
        assert sess is not None
        assert sess["source_app"] == "claude-code"
        assert sess["open_tasks"] == "Deploy worker to staging"
        mems = store.list_memories(workspace_path=str(ws), scope="workspace")
        assert any("port 4321" in m["content"] and m["source_type"] == "claude_md" for m in mems)


def test_codex_transcript_and_external_import_dedup(tmp_path: Path, monkeypatch) -> None:
    gemini = tmp_path / ".gemini"
    codex = tmp_path / ".codex"
    ws = tmp_path / "codex_repo"
    (ws / ".git").mkdir(parents=True)

    native_id = "01a1c35a-1ff6-79d2-b8ba-eba30273289f"
    imported_id = "01a25462-e317-77c2-a756-3a9ca3b45850"
    native_file = codex / "sessions" / "2026" / "12" / "08" / f"rollout-2026-12-08T10-00-00-{native_id}.jsonl"
    imported_file = codex / "sessions" / "2026" / "12" / "08" / f"rollout-2026-12-08T10-05-00-{imported_id}.jsonl"

    _write_jsonl(
        native_file,
        [
            {
                "timestamp": "2026-12-08T02:00:00Z",
                "type": "session_meta",
                "payload": {"id": native_id, "cwd": str(ws), "source": "cli"},
            },
            {
                "timestamp": "2026-12-08T02:00:01Z",
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "# AGENTS.md instructions\n<INSTRUCTIONS>rules</INSTRUCTIONS>"}],
                },
            },
            {
                "timestamp": "2026-12-08T02:00:02Z",
                "type": "event_msg",
                "payload": {"type": "user_message", "message": "We decided to use SQLite FTS5 for search."},
            },
            {
                "timestamp": "2026-12-08T02:00:03Z",
                "type": "response_item",
                "payload": {
                    "type": "custom_tool_call",
                    "name": "apply_patch",
                    "input": "*** Begin Patch\n*** Update File: src/search.py\n@@\n*** End Patch\n",
                },
            },
            {
                "timestamp": "2026-12-08T02:00:04Z",
                "type": "response_item",
                "payload": {
                    "type": "custom_tool_call",
                    "name": "exec",
                    "input": 'tools.exec_command({cmd:"pytest -v tests"})',
                },
            },
            {
                "timestamp": "2026-12-08T02:00:05Z",
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Implemented hybrid FTS5 search in src/search.py."}],
                },
            },
        ],
    )

    _write_jsonl(
        imported_file,
        [
            {
                "timestamp": "2026-12-08T02:05:00Z",
                "type": "session_meta",
                "payload": {"id": imported_id, "cwd": str(ws), "source": "vscode"},
            },
            {
                "timestamp": "2026-12-08T02:05:01Z",
                "type": "event_msg",
                "payload": {"type": "task_started", "turn_id": "external-import-turn-1"},
            },
        ],
    )
    (codex / "external_agent_session_imports.json").write_text(
        json.dumps({"records": [{"imported_thread_id": imported_id}]}),
        encoding="utf-8",
    )

    state_db = codex / "state_5.sqlite"
    conn = sqlite3.connect(str(state_db))
    conn.execute(
        "CREATE TABLE threads (id TEXT PRIMARY KEY, rollout_path TEXT, created_at INTEGER, updated_at INTEGER, source TEXT, cwd TEXT, title TEXT)"
    )
    conn.execute("CREATE TABLE thread_spawn_edges (parent_thread_id TEXT, child_thread_id TEXT PRIMARY KEY)")
    conn.execute(
        "INSERT INTO threads VALUES (?, ?, ?, ?, ?, ?, ?)",
        (native_id, str(native_file), 1796700000, 1796700100, "cli", str(ws), "Codex FTS5 Search"),
    )
    conn.commit()
    conn.close()

    monkeypatch.setenv("ONE_MEMORY_GEMINI_HOME", str(gemini))
    monkeypatch.setenv("ONE_MEMORY_CODEX_HOME", str(codex))
    monkeypatch.setenv("ONE_MEMORY_ENABLE_VECTORS", "false")
    cfg = MemoryConfig.load()

    assert resolve_codex_rollout_for_session(cfg, native_id) == native_file
    fallback = read_direct_fallback_sessions(cfg, str(ws))
    assert [s["conversation_id"] for s in fallback] == [native_id]

    rep = import_all_surfaces(cfg, sync_vectors=False)
    assert rep["sessions_indexed"] == 1  # imported_id skipped cleanly
    with MemoryStore(cfg.db_path) as store:
        sess = store.get_session(native_id)
        assert sess is not None
        assert sess["source_app"] == "codex"
        assert sess["title"] == "Codex FTS5 Search"
        assert sess["files_touched"] == ["src/search.py"]
        assert store.get_session(imported_id) is None


def test_cross_harness_hooks_claude_codex_and_shell_wrapper(tmp_path: Path, monkeypatch) -> None:
    gemini = tmp_path / ".gemini"
    ws = tmp_path / "shared_repo"
    ws.mkdir(parents=True)
    monkeypatch.setenv("ONE_MEMORY_GEMINI_HOME", str(gemini))
    monkeypatch.setenv("ONE_MEMORY_ENABLE_VECTORS", "false")
    cfg = MemoryConfig.load()

    with MemoryStore(cfg.db_path) as store:
        store.save_memory(
            "Redis cache prefix must stay v3:tenant: across services.",
            category="architecture",
            scope="workspace",
            workspace_path=str(ws),
            source_app="claude-code",
        )
        store.upsert_session(
            conversation_id="codex-sess-1",
            source_app="codex",
            workspace_path=str(ws),
            title="Codex Billing Patch",
            summary="Patched Stripe idempotency keys",
            user_goal="Fix Stripe retries",
            key_outcomes="Added idempotency key header",
            files_touched=["src/stripe.ts"],
            transcript_path="",
            step_count=4,
            last_indexed_step=3,
            last_modified_at="2026-12-08T05:00:00Z",
            created_at="2026-12-08T04:50:00Z",
        )

    # Claude Code SessionStart auto-detected from payload
    claude_start = dispatch_hook(
        "SessionStart",
        json.dumps(
            {
                "session_id": "claude-new-1",
                "cwd": str(ws),
                "hook_event_name": "SessionStart",
                "source": "startup",
            }
        ),
        cfg,
        spawn_workers=False,
    )
    claude_ctx = claude_start["hookSpecificOutput"]["additionalContext"]
    assert claude_start["hookSpecificOutput"]["hookEventName"] == "SessionStart"
    assert "claude-code" in claude_ctx
    assert "codex" in claude_ctx
    assert "Codex Billing Patch" in claude_ctx

    # Trivial UserPromptSubmit returns {} for Claude, empty additionalContext for Codex
    assert (
        dispatch_hook(
            "UserPromptSubmit",
            json.dumps({"session_id": "claude-new-1", "cwd": str(ws), "prompt": "okay"}),
            cfg,
            harness="claude",
            spawn_workers=False,
        )
        == {}
    )
    codex_trivial = dispatch_hook(
        "UserPromptSubmit",
        json.dumps({"session_id": "codex-new-2", "cwd": str(ws), "turn_id": "t1", "prompt": "okay"}),
        cfg,
        harness="codex",
        spawn_workers=False,
    )
    assert codex_trivial == {
        "hookSpecificOutput": {"hookEventName": "UserPromptSubmit", "additionalContext": ""}
    }

    # Meaningful UserPromptSubmit in Codex matches Redis memory saved by Claude Code
    codex_recall = dispatch_hook(
        "UserPromptSubmit",
        json.dumps(
            {
                "session_id": "codex-new-2",
                "cwd": str(ws),
                "turn_id": "t2",
                "prompt": "What Redis cache prefix should our tenant service use?",
            }
        ),
        cfg,
        harness="codex",
        spawn_workers=False,
    )
    assert "v3:tenant:" in codex_recall["hookSpecificOutput"]["additionalContext"]

    # Real shell wrapper invocation for Claude Code
    proc = subprocess.run(
        [str(HOOK_SH), "SessionStart", "claude"],
        input=json.dumps({"session_id": "claude-sh-1", "cwd": str(ws), "source": "compact"}),
        text=True,
        capture_output=True,
        env={
            "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
            "HOME": str(tmp_path),
            "ONE_MEMORY_GEMINI_HOME": str(gemini),
            "ONE_MEMORY_ENABLE_VECTORS": "false",
        },
        timeout=5,
        check=True,
    )
    parsed_sh = json.loads(proc.stdout.strip())
    assert "hookSpecificOutput" in parsed_sh
    assert "Codex Billing Patch" in parsed_sh["hookSpecificOutput"]["additionalContext"]


    # Verify Cursor and Gemini CLI hook protocols also share the same memory
    cursor_start = dispatch_hook(
        "sessionStart",
        json.dumps({"conversation_id": "cursor-1", "workspace_roots": [str(ws)], "hook_event_name": "sessionStart"}),
        cfg,
        spawn_workers=False,
    )
    assert cursor_start["continue"] is True
    assert "<ONE_MEMORY>" in cursor_start["additional_context"]

    gemini_before = dispatch_hook(
        "BeforeAgent",
        json.dumps(
            {
                "session_id": "gemini-1",
                "cwd": str(ws),
                "prompt": "What Redis cache prefix should our tenant service use?",
                "hook_event_name": "BeforeAgent",
            }
        ),
        cfg,
        spawn_workers=False,
    )
    assert "v3:tenant:" in gemini_before["hookSpecificOutput"]["additionalContext"]


def test_recall_socket_multi_server_lock_no_clobber(tmp_path: Path, monkeypatch) -> None:
    gemini = tmp_path / ".gemini"
    monkeypatch.setenv("ONE_MEMORY_GEMINI_HOME", str(gemini))
    monkeypatch.setenv("ONE_MEMORY_ENABLE_VECTORS", "false")
    cfg = MemoryConfig.load()

    srv1 = MemoryMCPServer(cfg)
    srv2 = MemoryMCPServer(cfg)
    sock1 = RecallSocketServer(srv1, cfg.recall_socket_path)
    sock2 = RecallSocketServer(srv2, cfg.recall_socket_path)

    assert sock1.start() is True
    try:
        # Second concurrent MCP server must yield socket ownership instead of unlinking it
        assert sock2.start() is False
        sock2.close()
        assert cfg.recall_socket_path.exists()
    finally:
        sock1.close()
    assert not cfg.recall_socket_path.exists()


def test_installer_idempotent_backup_and_uninstall(tmp_path: Path, monkeypatch) -> None:
    gemini = tmp_path / ".gemini"
    claude = tmp_path / ".claude"
    codex = tmp_path / ".codex"
    claude.mkdir(parents=True)
    codex.mkdir(parents=True)

    claude_json = tmp_path / ".claude.json"
    claude_json.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "datagrip": {"type": "sse", "url": "http://127.0.0.1:64342/sse"},
                    "antigravity-memory": {"type": "stdio", "command": "/bin/sh", "args": ["-c", "old"]},
                }
            }
        ),
        encoding="utf-8",
    )
    (claude / "settings.json").write_text(
        json.dumps({"hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": "existing-orca"}]}]}}),
        encoding="utf-8",
    )
    (claude / "CLAUDE.md").write_text(
        "<!-- wigolo:start -->\nkeep me\n<!-- wigolo:end -->\n\n"
        "<!-- antigravity-memory:start -->\nold block\n<!-- antigravity-memory:end -->\n",
        encoding="utf-8",
    )

    (codex / "config.toml").write_text(
        'model = "gpt-6-luna"\n\n[mcp_servers.wigolo]\ncommand = "npx"\nargs = ["-y", "wigolo"]\n\n'
        '# antigravity-memory:start\n[mcp_servers.antigravity-memory]\ncommand = "/bin/sh"\n# antigravity-memory:end\n',
        encoding="utf-8",
    )
    (codex / "hooks.json").write_text(
        json.dumps({"hooks": {"SessionStart": [{"hooks": [{"type": "command", "command": "jcode"}]}]}}),
        encoding="utf-8",
    )
    (codex / "AGENTS.md").write_text("<!-- wigolo:start -->\nkeep me\n<!-- wigolo:end -->\n", encoding="utf-8")

    monkeypatch.setenv("ONE_MEMORY_GEMINI_HOME", str(gemini))
    monkeypatch.setenv("ONE_MEMORY_CLAUDE_HOME", str(claude))
    monkeypatch.setenv("ONE_MEMORY_CODEX_HOME", str(codex))
    cfg = MemoryConfig.load()

    res1 = apply_harness_install(REPO_ROOT, cfg, ["antigravity", "claude", "codex"], install=True)
    assert res1["harnesses"]["claude"]["mcp"]["changed"] is True
    assert res1["harnesses"]["codex"]["mcp"]["changed"] is True

    # Verify backups exist, legacy entries migrated away, and existing entries preserved
    assert any(tmp_path.glob(".claude.json.one-memory-bak-*"))
    cj = json.loads(claude_json.read_text(encoding="utf-8"))
    assert "datagrip" in cj["mcpServers"]
    assert "antigravity-memory" not in cj["mcpServers"]
    assert cj["mcpServers"]["one-memory"]["env"]["ONE_MEMORY_HARNESS"] == "claude-code"

    cs = json.loads((claude / "settings.json").read_text(encoding="utf-8"))
    assert len(cs["hooks"]["SessionStart"]) == 2
    assert len(cs["hooks"]["UserPromptSubmit"]) == 1
    assert len(cs["hooks"]["Stop"]) == 1

    ct_text = (codex / "config.toml").read_text(encoding="utf-8")
    parsed_toml = tomllib.loads(ct_text)
    assert parsed_toml["mcp_servers"]["wigolo"]["command"] == "npx"
    assert "antigravity-memory" not in parsed_toml["mcp_servers"]
    assert parsed_toml["mcp_servers"]["one-memory"]["env"]["ONE_MEMORY_HARNESS"] == "codex"
    assert "keep me" in (claude / "CLAUDE.md").read_text(encoding="utf-8")
    assert "old block" not in (claude / "CLAUDE.md").read_text(encoding="utf-8")
    assert "keep me" in (codex / "AGENTS.md").read_text(encoding="utf-8")
    assert (claude / "skills" / "one-memory").is_symlink()
    assert (codex / "skills" / "one-memory").is_symlink()
    assert (gemini / "config" / "plugins" / "one-memory").is_symlink()

    # Second install must be a complete no-op
    res2 = apply_harness_install(REPO_ROOT, cfg, ["antigravity", "claude", "codex"], install=True)
    assert res2["harnesses"]["claude"]["mcp"]["changed"] is False
    assert res2["harnesses"]["claude"]["hooks"]["changed"] is False
    assert res2["harnesses"]["codex"]["mcp"]["changed"] is False
    assert res2["harnesses"]["codex"]["hooks"]["changed"] is False

    # Uninstall restores clean state without touching existing hooks/MCP/rules
    apply_harness_install(REPO_ROOT, cfg, ["antigravity", "claude", "codex"], install=False)
    cj_after = json.loads(claude_json.read_text(encoding="utf-8"))
    assert list(cj_after["mcpServers"].keys()) == ["datagrip"]
    cs_after = json.loads((claude / "settings.json").read_text(encoding="utf-8"))
    assert len(cs_after["hooks"]["SessionStart"]) == 1
    assert "UserPromptSubmit" not in cs_after["hooks"]
    ct_after = tomllib.loads((codex / "config.toml").read_text(encoding="utf-8"))
    assert list(ct_after["mcp_servers"].keys()) == ["wigolo"]
    assert "one-memory" not in (codex / "AGENTS.md").read_text(encoding="utf-8")
    assert not (claude / "skills" / "one-memory").exists()
