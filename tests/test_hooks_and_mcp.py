"""End-to-end tests for lifecycle hook scripts and stdio JSON-RPC 2.0 MCP server."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

from antigravity_memory.config import MemoryConfig
from antigravity_memory.db import MemoryStore
from antigravity_memory.hooks import dispatch_hook

REPO_ROOT = Path(__file__).resolve().parents[1]
HOOK_SH = REPO_ROOT / "plugin" / "scripts" / "hook.sh"
MCP_SH = REPO_ROOT / "plugin" / "scripts" / "mcp-server.sh"


def test_hook_lifecycle_session_start_pre_invocation_and_stop(tmp_path: Path, monkeypatch) -> None:
    gemini = tmp_path / ".gemini"
    ws = tmp_path / "workspace"
    ws.mkdir(parents=True)
    monkeypatch.setenv("ANTIGRAVITY_GEMINI_HOME", str(gemini))
    monkeypatch.setenv("ANTIGRAVITY_MEMORY_ENABLE_VECTORS", "false")
    cfg = MemoryConfig.load()

    with MemoryStore(cfg.db_path) as store:
        store.save_memory(
            "Never mock PostgreSQL in integration tests.",
            category="convention",
            scope="workspace",
            workspace_path=str(ws),
        )
        store.save_memory(
            "Always run ruff check before opening a PR on payment billing service.",
            category="convention",
            scope="workspace",
            workspace_path=str(ws),
        )
        store.upsert_session(
            conversation_id="old-conv-1",
            source_app="antigravity",
            workspace_path=str(ws),
            title="Billing API Refactor",
            summary="Refactored Stripe webhook verification",
            user_goal="Verify Stripe webhook signatures",
            key_outcomes="Added HMAC verification and tests",
            files_touched=["src/billing.py"],
            transcript_path="",
            step_count=12,
            last_indexed_step=11,
            last_modified_at="2026-12-06T09:00:00Z",
            created_at="2026-12-06T08:50:00Z",
        )

    # Pre-seed hook_state on a fresh conversation or test SessionStart
    start_payload = json.dumps(
        {
            "conversationId": "new-conv-99",
            "workspacePaths": [str(ws)],
            "cwd": str(ws),
            "hookEventName": "SessionStart",
        }
    )
    start_out = dispatch_hook("SessionStart", start_payload, cfg, spawn_workers=False)
    injected = start_out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "<ANTIGRAVITY_MEMORY>" in injected
    assert "Never mock PostgreSQL" in injected
    assert "Billing API Refactor" in injected

    # Save a memory that wasn't in SessionStart top list, or verify PreInvocation matches fresh query
    with MemoryStore(cfg.db_path) as store:
        store.save_memory(
            "Redis cache key prefix must stay v2:user: to avoid session collisions.",
            category="architecture",
            scope="workspace",
            workspace_path=str(ws),
        )

    pre_payload = json.dumps(
        {
            "conversationId": "new-conv-99",
            "workspacePaths": [str(ws)],
            "cwd": str(ws),
            "invocationNum": 1,
            "lastUserInput": "What Redis cache key prefix should I use?",
            "hookEventName": "PreInvocation",
        }
    )
    pre_out_1 = dispatch_hook("PreInvocation", pre_payload, cfg, spawn_workers=False)
    assert "v2:user:" in pre_out_1["injectSteps"][0]["systemMessage"]["systemMessage"]

    # Repeated invocation during same tool loop must not re-inject duplicates
    pre_out_2 = dispatch_hook("PreInvocation", pre_payload, cfg, spawn_workers=False)
    assert pre_out_2 == {}

    # Stop must return {} cleanly (never blocking or forcing continuation)
    stop_payload = json.dumps(
        {
            "conversationId": "new-conv-99",
            "workspacePaths": [str(ws)],
            "transcriptPath": str(tmp_path / "missing.jsonl"),
            "terminationReason": "NO_TOOL_CALL",
            "hookEventName": "Stop",
        }
    )
    assert dispatch_hook("Stop", stop_payload, cfg, spawn_workers=False) == {}


def test_hook_shell_wrapper_latency_and_json(tmp_path: Path) -> None:
    gemini = tmp_path / ".gemini"
    ws = tmp_path / "ws"
    ws.mkdir(parents=True)
    env = {
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
        "HOME": str(tmp_path),
        "ANTIGRAVITY_GEMINI_HOME": str(gemini),
        "ANTIGRAVITY_MEMORY_ENABLE_VECTORS": "false",
    }
    payload = json.dumps(
        {
            "conversationId": "cli-conv-1",
            "workspacePaths": [str(ws)],
            "cwd": str(ws),
            "hookEventName": "SessionStart",
        }
    )
    t0 = time.monotonic()
    proc = subprocess.run(
        [str(HOOK_SH), "SessionStart"],
        input=payload,
        text=True,
        capture_output=True,
        env=env,
        timeout=5,
        check=True,
    )
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    assert elapsed_ms < 2000.0
    parsed = json.loads(proc.stdout.strip())
    assert isinstance(parsed, dict)


def test_mcp_stdio_end_to_end(tmp_path: Path) -> None:
    gemini = tmp_path / ".gemini"
    ws = tmp_path / "mcp_ws"
    ws.mkdir(parents=True)
    env = {
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
        "HOME": str(tmp_path),
        "ANTIGRAVITY_GEMINI_HOME": str(gemini),
        "ANTIGRAVITY_MEMORY_ENABLE_VECTORS": "false",
        "ANTIGRAVITY_WORKSPACE_PATH": str(ws),
    }

    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "memory_save",
                "arguments": {
                    "content": "Project builds frontend assets with Vite 6.",
                    "category": "architecture",
                    "scope": "workspace",
                    "workspace_path": str(ws),
                },
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "memory_search",
                "arguments": {"query": "Vite frontend", "workspace_path": str(ws)},
            },
        },
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "memory_list",
                "arguments": {"workspace_path": str(ws)},
            },
        },
    ]

    stdin_blob = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        [str(MCP_SH)],
        input=stdin_blob,
        text=True,
        capture_output=True,
        env=env,
        timeout=10,
        check=True,
    )

    lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert [resp["id"] for resp in lines] == [1, 2, 3, 4, 5, 6]
    assert lines[0]["result"]["serverInfo"]["name"] == "antigravity-memory"

    tool_names = {t["name"] for t in lines[2]["result"]["tools"]}
    assert {
        "memory_search",
        "memory_save",
        "memory_forget",
        "memory_list",
        "memory_session_detail",
        "memory_reindex",
    }.issubset(tool_names)

    saved_payload = json.loads(lines[3]["result"]["content"][0]["text"])
    mem_id = saved_payload["id"]

    search_payload = json.loads(lines[4]["result"]["content"][0]["text"])
    assert [m["id"] for m in search_payload["memories"]] == [mem_id]

    list_payload = json.loads(lines[5]["result"]["content"][0]["text"])
    assert list_payload["stats"]["workspace_active_memories"] == 1


def test_pre_invocation_intent_gating_and_session_start_freshness(tmp_path: Path, monkeypatch) -> None:
    import os
    import time as _time

    gemini = tmp_path / ".gemini"
    ws = tmp_path / "fresh_ws"
    ws.mkdir(parents=True)
    monkeypatch.setenv("ANTIGRAVITY_GEMINI_HOME", str(gemini))
    monkeypatch.setenv("ANTIGRAVITY_MEMORY_ENABLE_VECTORS", "false")
    cfg = MemoryConfig.load()

    with MemoryStore(cfg.db_path) as store:
        store.save_memory(
            "Always run tests with uv run pytest -q.",
            category="convention",
            scope="workspace",
            workspace_path=str(ws),
        )

    # Trivial confirmations must not trigger PreInvocation FTS lookup
    for trivial in ("yes do it", "okay", "continue", "run tests"):
        out = dispatch_hook(
            "PreInvocation",
            json.dumps(
                {
                    "conversationId": "conv-gate",
                    "workspacePaths": [str(ws)],
                    "lastUserInput": trivial,
                    "hookEventName": "PreInvocation",
                }
            ),
            cfg,
            spawn_workers=False,
        )
        assert out == {}, f"Expected empty recall for trivial prompt: {trivial}"

    # Create a sibling transcript modified after the recorded session timestamp
    tpath = tmp_path / "sibling" / ".system_generated" / "logs" / "transcript.jsonl"
    tpath.parent.mkdir(parents=True)
    tpath.write_text(
        json.dumps(
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "content": "Initial task",
                "created_at": "2026-12-06T00:00:00Z",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with MemoryStore(cfg.db_path) as store:
        store.upsert_session(
            conversation_id="sib-conv",
            source_app="antigravity",
            workspace_path=str(ws),
            title="Sibling Chat",
            summary="Old summary",
            user_goal="Initial task",
            key_outcomes="",
            files_touched=[],
            transcript_path=str(tpath),
            step_count=1,
            last_indexed_step=0,
            last_modified_at="2026-12-06T00:00:00Z",
            created_at="2026-12-06T00:00:00Z",
        )

    # Append a newer turn on disk and bump mtime
    tpath.write_text(
        tpath.read_text(encoding="utf-8")
        + json.dumps(
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "content": "Completed Redis rate-limiter refactor cleanly.",
                "created_at": "2026-12-07T08:00:00Z",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    future = _time.time() + 10
    os.utime(tpath, (future, future))

    start_out = dispatch_hook(
        "SessionStart",
        json.dumps(
            {
                "conversationId": "brand-new-chat",
                "workspacePaths": [str(ws)],
                "cwd": str(ws),
                "hookEventName": "SessionStart",
            }
        ),
        cfg,
        spawn_workers=False,
    )
    injected = start_out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert "Completed Redis rate-limiter refactor cleanly." in injected


def test_warm_recall_socket_and_prune(tmp_path: Path, monkeypatch) -> None:
    import math
    from antigravity_memory.mcp_server import MemoryMCPServer, RecallSocketServer
    from antigravity_memory.vector_store import ZvecVectorStore

    class _MiniEmbedder:
        def _vec(self, text: str) -> list[float]:
            low = text.lower()
            v = [0.05, 0.05, 0.05, 0.05]
            if any(w in low for w in ("oauth", "cookie", "login", "session")):
                v[0], v[1] = 1.0, 0.8
            norm = math.sqrt(sum(x * x for x in v))
            return [x / norm for x in v]

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [self._vec(t) for t in texts]

        def embed_query(self, query: str) -> list[float]:
            return self._vec(query)

    gemini = tmp_path / ".gemini"
    ws = tmp_path / "sock_ws"
    ws.mkdir(parents=True)
    monkeypatch.setenv("ANTIGRAVITY_GEMINI_HOME", str(gemini))
    monkeypatch.setenv("ANTIGRAVITY_MEMORY_ENABLE_VECTORS", "true")
    cfg = MemoryConfig.load()

    embedder = _MiniEmbedder()
    vstore = ZvecVectorStore(cfg, embedder=embedder)

    with MemoryStore(cfg.db_path) as store:
        saved = store.save_memory(
            "Refresh expired OAuth cookie before upstream API requests.",
            category="bugfix",
            scope="workspace",
            workspace_path=str(ws),
        )
        vstore.upsert_items(
            [
                {
                    "id": saved["id"],
                    "text": saved["content"],
                    "doc_kind": "memory",
                    "scope": "workspace",
                    "workspace_path": str(ws),
                    "category": "bugfix",
                    "source_id": saved["id"],
                }
            ]
        )
        store.upsert_session(
            conversation_id="prev-open-1",
            source_app="antigravity",
            workspace_path=str(ws),
            title="OAuth Investigation",
            summary="Debugging auth",
            user_goal="Fix login",
            key_outcomes="Cookie refresh patch",
            files_touched=["src/auth.py"],
            transcript_path="",
            step_count=2,
            last_indexed_step=1,
            last_modified_at="2026-12-07T00:00:00Z",
            created_at="2026-12-07T00:00:00Z",
            open_tasks="Add integration test for cookie refresh",
        )

    server = MemoryMCPServer(cfg)
    server._vector_store = vstore
    sock_srv = RecallSocketServer(server, cfg.recall_socket_path)
    assert sock_srv.start()
    try:
        # SessionStart shows Pending open tasks
        start_out = dispatch_hook(
            "SessionStart",
            json.dumps({"conversationId": "c2", "workspacePaths": [str(ws)], "hookEventName": "SessionStart"}),
            cfg,
            spawn_workers=False,
        )
        start_msg = start_out["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "Pending: Add integration test for cookie refresh" in start_msg

        # PreInvocation semantic query with zero literal keyword overlap ("login" vs "OAuth cookie")
        pre_out = dispatch_hook(
            "PreInvocation",
            json.dumps(
                {
                    "conversationId": "c3",
                    "workspacePaths": [str(ws)],
                    "lastUserInput": "why did user login session disconnect unexpectedly?",
                    "hookEventName": "PreInvocation",
                }
            ),
            cfg,
            spawn_workers=False,
        )
        recalled = pre_out["injectSteps"][0]["systemMessage"]["systemMessage"]
        assert "OAuth cookie" in recalled

        # Test memory_prune MCP tool
        prune_resp = server.handle_request(
            {"jsonrpc": "2.0", "id": 99, "method": "tools/call", "params": {"name": "memory_prune", "arguments": {}}}
        )
        assert not prune_resp["result"]["isError"]
    finally:
        sock_srv.close()


def test_mcp_response_budget_caps_search_list_and_session_detail(tmp_path: Path, monkeypatch) -> None:
    from antigravity_memory.mcp_server import MCP_MAX_RESPONSE_CHARS, MemoryMCPServer

    gemini = tmp_path / ".gemini"
    ws = tmp_path / "budget_ws"
    ws.mkdir()
    monkeypatch.setenv("ANTIGRAVITY_GEMINI_HOME", str(gemini))
    monkeypatch.setenv("ANTIGRAVITY_MEMORY_ENABLE_VECTORS", "false")
    cfg = MemoryConfig.load()

    with MemoryStore(cfg.db_path) as store:
        for i in range(18):
            store.save_memory(
                f"Architecture rule #{i}: token budget authentication migration pattern " + ("x" * 260),
                category="architecture",
                scope="workspace",
                workspace_path=str(ws),
            )
        for s_idx in range(10):
            store.upsert_session(
                conversation_id=f"sess-budget-{s_idx}",
                source_app="antigravity",
                workspace_path=str(ws),
                title=f"Session {s_idx} token architecture refactor",
                summary="Goal: refactor auth module " + ("detail " * 80),
                user_goal="Refactor auth module",
                key_outcomes="Done",
                files_touched=[f"src/file_{k}.ts" for k in range(15)],
                transcript_path="",
                step_count=40,
                last_indexed_step=39,
                last_modified_at=f"2026-12-07T00:{s_idx:02d}:00Z",
                created_at="2026-12-07T00:00:00Z",
            )
        big_turns = [
            {
                "step_index": t_idx,
                "role": "assistant" if t_idx % 2 else "user",
                "content": f"Turn {t_idx} token architecture detail: " + ("abc def ghi " * 150),
                "files": [f"src/mod_{t_idx}.ts"],
                "created_at": f"2026-12-07T00:00:{t_idx % 60:02d}Z",
            }
            for t_idx in range(30)
        ]
        store.insert_turns("sess-budget-0", str(ws), big_turns)

    server = MemoryMCPServer(cfg)

    list_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "memory_list", "arguments": {"workspace_path": str(ws), "limit": 50}},
        }
    )
    list_text = list_resp["result"]["content"][0]["text"]
    assert len(list_text) <= MCP_MAX_RESPONSE_CHARS
    list_data = json.loads(list_text)
    assert list_data["stats"]["workspace_sessions"] == 10

    search_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "memory_search",
                "arguments": {"query": "token architecture migration", "workspace_path": str(ws), "limit": 30},
            },
        }
    )
    search_text = search_resp["result"]["content"][0]["text"]
    assert len(search_text) <= MCP_MAX_RESPONSE_CHARS
    search_data = json.loads(search_text)
    assert search_data.get("memories") or search_data.get("sessions")

    detail_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "memory_session_detail",
                "arguments": {"conversation_id": "sess-budget-0", "limit": 100},
            },
        }
    )
    detail_text = detail_resp["result"]["content"][0]["text"]
    assert len(detail_text) <= MCP_MAX_RESPONSE_CHARS
    detail_data = json.loads(detail_text)
    assert detail_data["found"] is True
    assert detail_data["total_turns"] == 30
    assert detail_data["returned_turns"] < 30
    assert detail_data["has_more"] is True

    page2_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "memory_session_detail",
                "arguments": {
                    "conversation_id": "sess-budget-0",
                    "limit": 10,
                    "offset": detail_data["returned_turns"],
                },
            },
        }
    )
    page2_text = page2_resp["result"]["content"][0]["text"]
    assert len(page2_text) <= MCP_MAX_RESPONSE_CHARS
    page2_data = json.loads(page2_text)
    assert page2_data["turns"][0]["step_index"] == detail_data["returned_turns"]
