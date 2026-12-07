"""Tests for zvec vector indexing, metadata filters, and RRF hybrid search."""

from __future__ import annotations

import math
from pathlib import Path

from antigravity_memory.config import MemoryConfig, normalize_workspace_path
from antigravity_memory.db import MemoryStore
from antigravity_memory.search import hybrid_search
from antigravity_memory.vector_store import ZvecVectorStore


class KeywordHashEmbedder:
    """Deterministic 8-dim semantic test embedder mapping topics onto orthogonal subspaces."""

    TOPICS = (
        ("oauth", "token", "login", "auth", "cookie", "session"),
        ("sqlite", "wal", "database", "fts5", "sql"),
        ("react", "tailwind", "css", "button", "ui"),
        ("docker", "container", "compose", "k8s"),
    )

    def _embed(self, text: str) -> list[float]:
        low = text.lower()
        vec = [0.05] * 8
        for idx, words in enumerate(self.TOPICS):
            if any(w in low for w in words):
                vec[idx * 2] += 1.0
                vec[idx * 2 + 1] += 0.5
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._embed(query)


def test_zvec_upsert_filter_delete_and_hybrid_search(tmp_path: Path, monkeypatch) -> None:
    gemini = tmp_path / ".gemini"
    ws_a = tmp_path / "repo's app"
    ws_b = tmp_path / "other app"
    ws_a.mkdir(parents=True)
    ws_b.mkdir(parents=True)

    monkeypatch.setenv("ANTIGRAVITY_GEMINI_HOME", str(gemini))
    monkeypatch.setenv("ANTIGRAVITY_MEMORY_ENABLE_VECTORS", "true")
    cfg = MemoryConfig.load()
    embedder = KeywordHashEmbedder()
    vstore = ZvecVectorStore(cfg, embedder=embedder)
    assert vstore.available()

    with MemoryStore(cfg.db_path) as store:
        mem_auth = store.save_memory(
            "Refresh expired OAuth cookie before upstream API requests.",
            category="bugfix",
            scope="workspace",
            workspace_path=str(ws_a),
        )
        mem_db = store.save_memory(
            "Other repo stores audit events in Postgres.",
            category="architecture",
            scope="workspace",
            workspace_path=str(ws_b),
        )
        mem_global = store.save_memory(
            "Prefer SQLite WAL mode for local tools.",
            category="preference",
            scope="global",
        )

    written = vstore.upsert_items(
        [
            {
                "id": mem_auth["id"],
                "text": mem_auth["content"],
                "doc_kind": "memory",
                "scope": "workspace",
                "workspace_path": str(ws_a),
                "category": "bugfix",
                "source_id": mem_auth["id"],
            },
            {
                "id": mem_db["id"],
                "text": mem_db["content"],
                "doc_kind": "memory",
                "scope": "workspace",
                "workspace_path": str(ws_b),
                "category": "architecture",
                "source_id": mem_db["id"],
            },
            {
                "id": mem_global["id"],
                "text": mem_global["content"],
                "doc_kind": "memory",
                "scope": "global",
                "workspace_path": "",
                "category": "preference",
                "source_id": mem_global["id"],
            },
        ]
    )
    assert written == 3

    # Query with words ("login", "session") absent from mem_auth text ("OAuth", "cookie")
    hits = vstore.search("login session problem", workspace_path=str(ws_a), scope="all", topk=5)
    hit_ids = [h["id"] for h in hits]
    assert mem_auth["id"] in hit_ids
    assert mem_db["id"] not in hit_ids
    assert hits[0]["id"] == mem_auth["id"]
    assert hits[0]["similarity"] > 0.8

    # Delete removes from zvec
    vstore.delete_ids([mem_auth["id"]])
    hits_after = vstore.search("login session problem", workspace_path=str(ws_a), scope="all", topk=5)
    assert mem_auth["id"] not in [h["id"] for h in hits_after]

    # Re-insert and verify hybrid_search injects vector embedder path
    vstore.upsert_items(
        [
            {
                "id": mem_auth["id"],
                "text": mem_auth["content"],
                "doc_kind": "memory",
                "scope": "workspace",
                "workspace_path": str(ws_a),
                "category": "bugfix",
                "source_id": mem_auth["id"],
            }
        ]
    )
    monkeypatch.setattr("antigravity_memory.search.ZvecVectorStore", lambda c: ZvecVectorStore(c, embedder=embedder))
    hybrid = hybrid_search(cfg, "login token issue", workspace_path=str(ws_a), use_vectors=True)
    assert hybrid["vector_search_used"] is True
    assert hybrid["memories"][0]["id"] == mem_auth["id"]
    assert normalize_workspace_path(hybrid["workspace_path"]) == normalize_workspace_path(str(ws_a))


def test_zvec_init_does_not_leak_to_stdout(tmp_path: Path, monkeypatch) -> None:
    """Ensure C++ zvec.init banner never leaks onto fd 1 (MCP stdio stdout)."""
    import subprocess, sys

    gemini = tmp_path / ".gemini"
    code = (
        "import antigravity_memory.vector_store as vs; "
        "from antigravity_memory.config import MemoryConfig; "
        "vs._ZVEC_INITIALIZED = False; "
        "v = vs.ZvecVectorStore(MemoryConfig.load()); "
        "v._init_zvec_logging()"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env={
            "PATH": "/usr/bin:/bin",
            "ANTIGRAVITY_GEMINI_HOME": str(gemini),
            "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        },
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout == ""


def test_zvec_subfolder_alignment_matryoshka_and_incremental_sync(tmp_path: Path, monkeypatch) -> None:
    from antigravity_memory.importer import sync_pending_vectors
    from antigravity_memory.vector_store import _truncate_and_normalize

    truncated = _truncate_and_normalize([3.0, 4.0, 99.0, 99.0], target_dim=2)
    assert len(truncated) == 2
    assert abs(truncated[0] - 0.6) < 1e-6 and abs(truncated[1] - 0.8) < 1e-6

    gemini = tmp_path / ".gemini"
    parent_ws = tmp_path / "non_git_workspace"
    sub_ws = parent_ws / "packages" / "api"
    sub_ws.mkdir(parents=True)

    monkeypatch.setenv("ANTIGRAVITY_GEMINI_HOME", str(gemini))
    monkeypatch.setenv("ANTIGRAVITY_MEMORY_ENABLE_VECTORS", "true")
    cfg = MemoryConfig.load()
    embedder = KeywordHashEmbedder()
    vstore = ZvecVectorStore(cfg, embedder=embedder)

    # First index with SQLite only (simulates --no-vectors), then incrementally backfill vectors
    with MemoryStore(cfg.db_path) as store:
        m1 = store.save_memory(
            "Subfolder API relies on SQLite FTS5 indexing.",
            category="architecture",
            scope="workspace",
            workspace_path=str(sub_ws),
        )
        m2 = store.save_memory(
            "Later memory added after initial zvec creation.",
            category="bugfix",
            scope="workspace",
            workspace_path=str(sub_ws),
        )
        assert sync_pending_vectors(store, vstore, workspace_path=str(parent_ws)) == 2
        # Add a third memory after zvec_index already exists; sync_pending_vectors still detects it
        m3 = store.save_memory(
            "OAuth cookie refresh fixes login expiry.",
            category="bugfix",
            scope="workspace",
            workspace_path=str(sub_ws),
        )
        assert sync_pending_vectors(store, vstore, workspace_path=str(parent_ws)) == 1
        assert sync_pending_vectors(store, vstore, workspace_path=str(parent_ws)) == 0

    # Querying parent_ws must still match sub_ws memories via ws_tree LIKE prefix
    hits = vstore.search("login cookie problem", workspace_path=str(parent_ws), topk=5)
    assert m3["id"] in [h["id"] for h in hits]
    assert {m1["id"], m2["id"], m3["id"]}.issuperset({h["id"] for h in hits})
