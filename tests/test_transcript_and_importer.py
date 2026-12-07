"""Tests for transcript parsing, truncated step resolution, extraction, and importing."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from antigravity_memory.config import MemoryConfig, normalize_workspace_path
from antigravity_memory.db import MemoryStore
from antigravity_memory.extractor import extract_memories, summarize_session
from antigravity_memory.importer import import_all_surfaces, read_direct_fallback_sessions
from antigravity_memory.transcript import parse_transcript


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def test_parse_transcript_resolves_truncated_and_strips_memory_tags(tmp_path: Path) -> None:
    ws = tmp_path / "app"
    ws.mkdir()
    target_file = ws / "src" / "auth.py"
    logs_dir = tmp_path / "brain" / "conv-1" / ".system_generated" / "logs"

    _write_jsonl(
        logs_dir / "transcript.jsonl",
        [
            {
                "step_index": 0,
                "source": "SYSTEM",
                "type": "SYSTEM_MESSAGE",
                "content": "<ANTIGRAVITY_MEMORY>Injected prior context</ANTIGRAVITY_MEMORY>",
                "created_at": "2026-12-07T01:00:00Z",
            },
            {
                "step_index": 1,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "content": "<USER_REQUEST>\nFix OAuth token refresh\n</USER_REQUEST>\n<ADDITIONAL_METADATA>time</ADDITIONAL_METADATA>",
                "created_at": "2026-12-07T01:00:01Z",
            },
            {
                "step_index": 2,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "tool_calls": [{"name": "edit_file", "args": {"Path": str(target_file)}}],
                "created_at": "2026-12-07T01:00:05Z",
            },
            {
                "step_index": 3,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "content": "Truncated preview...",
                "truncated_fields": ["content"],
                "created_at": "2026-12-07T01:00:10Z",
            },
        ],
    )
    _write_jsonl(
        logs_dir / "transcript_full.jsonl",
        [
            {
                "step_index": 3,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "content": "Root cause was expired cookie TTL; fixed by refreshing before expiry.",
                "created_at": "2026-12-07T01:00:10Z",
            }
        ],
    )

    parsed = parse_transcript(logs_dir / "transcript.jsonl", workspace_path=str(ws))
    assert len(parsed.turns) == 3
    assert parsed.turns[0]["content"] == "Fix OAuth token refresh"
    assert parsed.turns[2]["content"] == "Root cause was expired cookie TTL; fixed by refreshing before expiry."
    assert parsed.files_touched == ["src/auth.py"]

    extracted = extract_memories(parsed.turns)
    assert any(m["category"] == "bugfix" and "expired cookie TTL" in m["content"] for m in extracted)

    # JSON snippets and unrelated puzzle chatter must not be extracted as memories
    noisy = extract_memories(
        [
            {"role": "assistant", "content": '{"question_en": "If a person walks at 14 km/h instead of 10 km/h"}'},
            {"role": "user", "content": "If a person walks at 14 km/h instead of 10 km/h, he would have walked 20 km more."},
        ]
    )
    assert noisy == []

    summary = summarize_session(parsed.turns, parsed.files_touched)
    assert "Fix OAuth token refresh" in summary["user_goal"]
    assert "src/auth.py" in summary["summary"]


def test_import_all_surfaces_and_fallback(tmp_path: Path, monkeypatch) -> None:
    gemini = tmp_path / ".gemini"
    ws = tmp_path / "project_x"
    (ws / ".git").mkdir(parents=True)
    app_dir = gemini / "antigravity"
    ide_dir = gemini / "antigravity-ide"
    app_dir.mkdir(parents=True)
    ide_dir.mkdir(parents=True)

    # Seed App conversation_summaries.db + transcript
    summary_db = app_dir / "conversation_summaries.db"
    conn = sqlite3.connect(summary_db)
    conn.execute(
        """
        CREATE TABLE conversation_summaries (
            conversation_id TEXT PRIMARY KEY,
            title TEXT,
            preview TEXT,
            step_count INTEGER,
            last_modified_time TEXT,
            workspace_uris TEXT,
            last_user_input_time TEXT
        )
        """
    )
    conn.execute(
        "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            "conv-app-1",
            "Database Pool Migration",
            "Move Postgres pool to asyncpg",
            4,
            "2026-12-06T12:00:00Z",
            json.dumps([f"file://{ws}"]),
            "2026-12-06T12:00:00Z",
        ),
    )
    conn.commit()
    conn.close()

    _write_jsonl(
        app_dir / "brain" / "conv-app-1" / ".system_generated" / "logs" / "transcript.jsonl",
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "content": "Always use SQLite WAL mode in local tools.",
                "created_at": "2026-12-06T12:00:00Z",
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "content": "We decided to configure SQLite WAL mode for concurrent reads.",
                "created_at": "2026-12-06T12:00:05Z",
            },
        ],
    )

    # Seed IDE transcript without summary DB entry (workspace inferred via git root of file path)
    _write_jsonl(
        ide_dir / "brain" / "conv-ide-1" / ".system_generated" / "logs" / "transcript.jsonl",
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "content": "Inspect main router",
                "created_at": "2026-12-05T10:00:00Z",
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "tool_calls": [{"name": "read_file", "args": {"Path": str(ws / "router.py")}}],
                "content": "Updated router middleware.",
                "created_at": "2026-12-05T10:00:05Z",
            },
        ],
    )

    monkeypatch.setenv("ANTIGRAVITY_GEMINI_HOME", str(gemini))
    monkeypatch.setenv("ANTIGRAVITY_MEMORY_ENABLE_VECTORS", "false")
    cfg = MemoryConfig.load()

    fallback = read_direct_fallback_sessions(cfg, str(ws))
    assert len(fallback) == 1
    assert fallback[0]["conversation_id"] == "conv-app-1"

    report = import_all_surfaces(cfg, sync_vectors=False)
    assert report["sessions_indexed"] == 2
    assert report["turns_added"] == 4
    assert report["memories_added"] >= 1

    # Second run is incremental and idempotent
    report2 = import_all_surfaces(cfg, sync_vectors=False)
    assert report2["sessions_indexed"] == 0

    with MemoryStore(cfg.db_path) as store:
        sessions = store.list_recent_sessions(workspace_path=str(ws), limit=5)
        assert {s["conversation_id"] for s in sessions} == {"conv-app-1", "conv-ide-1"}
        assert normalize_workspace_path(sessions[0]["workspace_path"]) == normalize_workspace_path(str(ws))


def test_chunk_text_artifact_and_command_extraction(tmp_path: Path) -> None:
    from antigravity_memory.transcript import chunk_text

    long_body = ("Paragraph one explaining setup.\n\n" * 35) + "Final root cause was pool exhaustion."
    chunks = chunk_text(long_body, max_chars=500, overlap=80)
    assert len(chunks) >= 3
    assert "Final root cause was pool exhaustion." in chunks[-1]

    brain = tmp_path / "brain_x"
    brain.mkdir()
    (brain / "walkthrough.md").write_text(
        "# Done\n- We decided to isolate per-workspace indexes in SQLite WAL mode.\n",
        encoding="utf-8",
    )
    items = extract_memories(
        [{"role": "assistant", "content": "Short ok."}],
        brain_dir=brain,
        tool_commands=["pytest -v tests", "pytest -q tests"],
    )
    texts = [m["content"] for m in items]
    assert any("isolate per-workspace indexes" in t for t in texts)
    cmd_hits = [t for t in texts if "pytest tests" in t]
    assert len(cmd_hits) == 1


def test_abbreviation_cleanup_noise_path_filter_and_open_tasks(tmp_path: Path) -> None:
    ws = tmp_path / "app"
    ws.mkdir()
    brain = tmp_path / "brain_open"
    logs = brain / ".system_generated" / "logs"
    (brain / "task.md").parent.mkdir(parents=True, exist_ok=True)
    (brain / "task.md").write_text(
        "- [x] Initial scaffold\n- [ ] Wire Stripe webhook tests\n- [/] Deploy staging worker\n",
        encoding="utf-8",
    )
    _write_jsonl(
        logs / "transcript.jsonl",
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "content": "Remember that **every worker process (e.g. queue or cron)** must share WAL mode.",
                "created_at": "2026-12-07T01:00:00Z",
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "tool_calls": [
                    {"name": "read_file", "args": {"Path": "/Users/demo/.gemini/antigravity/skills/foo.md"}},
                    {"name": "read_file", "args": {"Path": str(ws / "README.md")}},
                    {"name": "edit_file", "args": {"Path": str(ws / "src" / "main.py")}},
                ],
                "content": "Edited main.py.",
                "created_at": "2026-12-07T01:00:05Z",
            },
        ],
    )
    parsed = parse_transcript(logs / "transcript.jsonl", workspace_path=str(ws))
    assert parsed.files_touched == ["src/main.py", "README.md"]
    extracted = extract_memories(parsed.turns, brain_dir=brain)
    assert any("queue or cron" in m["content"] and "**" not in m["content"] for m in extracted)

    summary = summarize_session(parsed.turns, parsed.files_touched, brain_dir=brain)
    assert "Wire Stripe webhook tests" in summary["open_tasks"]
    assert "Deploy staging worker" in summary["open_tasks"]
