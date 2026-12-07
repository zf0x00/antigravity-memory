"""Retroactive importer and single-session indexer for Antigravity surfaces."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Optional

from .config import MemoryConfig, find_git_root, normalize_workspace_path, parse_workspace_uris
from .db import MemoryStore, utc_now_iso
from .extractor import extract_memories, summarize_session
from .transcript import chunk_text, infer_brain_dir, parse_transcript
from .vector_store import ZvecVectorStore


def _read_conversation_summaries_db(surface_dir: Path) -> dict[str, dict[str, Any]]:
    db_file = surface_dir / "conversation_summaries.db"
    if not db_file.is_file():
        return {}
    rows_map: dict[str, dict[str, Any]] = {}
    try:
        conn = sqlite3.connect(f"file:{db_file}?mode=ro", uri=True, timeout=3.0)
        conn.row_factory = sqlite3.Row
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(conversation_summaries)").fetchall()
        }
        has_parent = "parent_conversation_id" in cols
        has_depth = "nesting_depth" in cols
        select_extra = ""
        if has_parent:
            select_extra += ", parent_conversation_id"
        if has_depth:
            select_extra += ", nesting_depth"

        rows = conn.execute(
            f"""
            SELECT conversation_id, title, preview, step_count, last_modified_time,
                   workspace_uris, last_user_input_time{select_extra}
            FROM conversation_summaries
            """
        ).fetchall()
        for row in rows:
            uris = parse_workspace_uris(row["workspace_uris"])
            rows_map[str(row["conversation_id"])] = {
                "title": str(row["title"] or ""),
                "preview": str(row["preview"] or ""),
                "step_count": int(row["step_count"] or 0),
                "last_modified_time": str(row["last_modified_time"] or ""),
                "workspace_path": uris[0] if uris else "",
                "parent_conversation_id": str(row["parent_conversation_id"] or "") if has_parent else "",
                "nesting_depth": int(row["nesting_depth"] or 0) if has_depth else 0,
            }
        conn.close()
    except sqlite3.Error:
        return {}
    return rows_map


def _infer_workspace_from_files(files_touched: list[str]) -> str:
    for fpath in files_touched:
        if fpath.startswith("/"):
            root = find_git_root(fpath)
            if root:
                return root
    return ""


def sync_pending_vectors(
    store: MemoryStore,
    vstore: ZvecVectorStore,
    *,
    workspace_path: str = "",
) -> int:
    """Embed and upsert any memories, sessions, or turn chunks with vector_synced = 0."""
    if not vstore.available():
        return 0
    if vstore.needs_rebuild():
        store.reset_vector_sync_flags()

    total_upserted = 0
    while True:
        vec_items: list[dict[str, Any]] = []
        synced_mem_ids: list[str] = []
        synced_sess_ids: list[str] = []
        synced_turn_pairs: list[tuple[str, int]] = []

        for mem in store.list_unsynced_memories(workspace_path=workspace_path, limit=250):
            vec_items.append(
                {
                    "id": mem["id"],
                    "text": mem["content"],
                    "doc_kind": "memory",
                    "scope": mem["scope"],
                    "workspace_path": mem["workspace_path"],
                    "repo_root": mem["repo_root"],
                    "category": mem["category"],
                    "source_id": mem["id"],
                }
            )
            synced_mem_ids.append(mem["id"])

        for sess in store.list_unsynced_sessions(workspace_path=workspace_path, limit=200):
            cid = sess["conversation_id"]
            vec_items.append(
                {
                    "id": f"sess:{cid}",
                    "text": f"{sess['title']}\n{sess['summary']}",
                    "doc_kind": "session",
                    "scope": "workspace" if sess["workspace_path"] else "global",
                    "workspace_path": sess["workspace_path"],
                    "repo_root": sess["repo_root"],
                    "category": "session",
                    "source_id": cid,
                }
            )
            synced_sess_ids.append(cid)

        for turn in store.list_unsynced_turns(workspace_path=workspace_path, limit=300):
            cid = turn["conversation_id"]
            step_idx = int(turn["step_index"])
            synced_turn_pairs.append((cid, step_idx))
            if len(turn["content"]) < 30:
                continue
            chunks = chunk_text(turn["content"], max_chars=1000, overlap=150)
            if len(chunks) > 4:
                chunks = chunks[:2] + chunks[-2:]
            for c_idx, chunk in enumerate(chunks):
                vec_items.append(
                    {
                        "id": f"turn:{cid}:{step_idx}:{c_idx}",
                        "text": chunk,
                        "doc_kind": "turn",
                        "scope": "workspace" if turn["workspace_path"] else "global",
                        "workspace_path": turn["workspace_path"],
                        "repo_root": turn["repo_root"],
                        "category": turn["role"],
                        "source_id": cid,
                    }
                )

        if not synced_mem_ids and not synced_sess_ids and not synced_turn_pairs:
            break

        if vec_items:
            total_upserted += vstore.upsert_items(vec_items)
        store.mark_vectors_synced(
            memory_ids=synced_mem_ids,
            session_ids=synced_sess_ids,
            turn_pairs=synced_turn_pairs,
        )
        if not vec_items and not synced_turn_pairs:
            break

    return total_upserted


def index_single_session(
    *,
    store: MemoryStore,
    config: MemoryConfig,
    conversation_id: str,
    transcript_path: Path,
    workspace_path: str = "",
    source_app: str = "antigravity",
    title: str = "",
    preview: str = "",
    last_modified_at: str = "",
    parent_conversation_id: str = "",
    nesting_depth: int = 0,
    vector_store: Optional[ZvecVectorStore] = None,
    sync_vectors: bool = True,
) -> dict[str, Any]:
    """Incrementally index one transcript into SQLite FTS5 and optionally zvec."""
    norm_ws = normalize_workspace_path(workspace_path)
    existing = store.get_session(conversation_id)
    after_step = int(existing["last_indexed_step"]) if existing else -1

    parsed = parse_transcript(
        transcript_path,
        after_step_index=after_step,
        workspace_path=norm_ws,
    )
    if not norm_ws and parsed.files_touched:
        norm_ws = _infer_workspace_from_files(parsed.files_touched)

    if not parsed.turns and existing and existing["step_count"] >= parsed.step_count:
        return {"conversation_id": conversation_id, "updated": False, "new_turns": 0, "new_memories": 0}

    full_parsed = (
        parsed
        if after_step < 0
        else parse_transcript(transcript_path, after_step_index=-1, workspace_path=norm_ws)
    )
    brain_dir = infer_brain_dir(transcript_path)
    summary_info = summarize_session(
        full_parsed.turns,
        full_parsed.files_touched,
        brain_dir=brain_dir,
        existing_title=title or (existing["title"] if existing else ""),
        existing_preview=preview,
    )

    inserted_turns = store.insert_turns(conversation_id, norm_ws, parsed.turns)
    effective_modified = (
        last_modified_at
        or parsed.last_modified_at
        or (existing["last_modified_at"] if existing else "")
        or utc_now_iso()
    )
    store.upsert_session(
        conversation_id=conversation_id,
        source_app=source_app,
        workspace_path=norm_ws,
        title=summary_info["title"],
        summary=summary_info["summary"],
        user_goal=summary_info["user_goal"],
        key_outcomes=summary_info["key_outcomes"],
        files_touched=full_parsed.files_touched,
        transcript_path=str(transcript_path),
        step_count=max(full_parsed.step_count, parsed.step_count),
        last_indexed_step=max(parsed.max_step_index, after_step),
        last_modified_at=effective_modified,
        created_at=full_parsed.created_at or effective_modified,
        parent_conversation_id=parent_conversation_id,
        nesting_depth=nesting_depth,
        open_tasks=summary_info.get("open_tasks", ""),
    )

    saved_memories: list[dict[str, Any]] = []
    if norm_ws and nesting_depth == 0 and not parent_conversation_id:
        extracted = extract_memories(
            parsed.turns,
            max_items=config.max_auto_memories_per_session,
            brain_dir=brain_dir,
            tool_commands=full_parsed.tool_commands,
            llm_provider=config.llm_provider,
            llm_model=config.llm_model,
            llm_url=config.llm_url,
        )
        for cand in extracted:
            mem = store.save_memory(
                cand["content"],
                category=cand["category"],
                scope="workspace",
                workspace_path=norm_ws,
                source_conversation_id=conversation_id,
                source_type="auto_stop",
                confidence=cand["confidence"],
            )
            if not mem.get("deduplicated"):
                saved_memories.append(mem)

    vector_count = 0
    if sync_vectors and vector_store:
        vector_count = sync_pending_vectors(store, vector_store, workspace_path=norm_ws)

    return {
        "conversation_id": conversation_id,
        "workspace_path": norm_ws,
        "updated": True,
        "new_turns": inserted_turns,
        "new_memories": len(saved_memories),
        "vector_items": vector_count,
    }


def import_all_surfaces(
    config: MemoryConfig,
    *,
    workspace_filter: str = "",
    sync_vectors: bool = True,
    limit: int = 0,
) -> dict[str, Any]:
    """Import existing Antigravity App, CLI, and IDE sessions into memory.sqlite and zvec."""
    norm_filter = normalize_workspace_path(workspace_filter)
    sessions_indexed = 0
    turns_added = 0
    memories_added = 0
    vectors_added = 0

    with MemoryStore(config.db_path) as store:
        vstore = ZvecVectorStore(config) if sync_vectors else None

        for surface_name, surface_dir in config.surface_dirs():
            meta_map = _read_conversation_summaries_db(surface_dir)
            brain_dir = surface_dir / "brain"
            candidates: dict[str, Path] = {}
            if brain_dir.is_dir():
                for tfile in sorted(
                    brain_dir.glob("*/.system_generated/logs/transcript.jsonl"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                ):
                    conv_id = tfile.parent.parent.parent.name
                    candidates[conv_id] = tfile

            for conv_id, tfile in candidates.items():
                if limit and sessions_indexed >= limit:
                    break
                meta = meta_map.get(conv_id, {})
                ws_path = meta.get("workspace_path", "")
                if norm_filter and ws_path and normalize_workspace_path(ws_path) != norm_filter:
                    continue

                res = index_single_session(
                    store=store,
                    config=config,
                    conversation_id=conv_id,
                    transcript_path=tfile,
                    workspace_path=ws_path,
                    source_app=surface_name,
                    title=meta.get("title", ""),
                    preview=meta.get("preview", ""),
                    last_modified_at=meta.get("last_modified_time", ""),
                    parent_conversation_id=meta.get("parent_conversation_id", ""),
                    nesting_depth=int(meta.get("nesting_depth", 0)),
                    vector_store=None,
                    sync_vectors=False,
                )
                if res["updated"]:
                    sessions_indexed += 1
                    turns_added += res["new_turns"]
                    memories_added += res["new_memories"]

            for conv_id, meta in meta_map.items():
                ws_path = meta.get("workspace_path", "")
                if norm_filter and ws_path and normalize_workspace_path(ws_path) != norm_filter:
                    continue
                if conv_id in candidates or store.get_session(conv_id):
                    continue
                if limit and sessions_indexed >= limit:
                    break
                if meta.get("title") or meta.get("preview"):
                    store.upsert_session(
                        conversation_id=conv_id,
                        source_app=surface_name,
                        workspace_path=ws_path,
                        title=meta.get("title", ""),
                        summary=meta.get("preview", ""),
                        user_goal=meta.get("preview", ""),
                        key_outcomes="",
                        files_touched=[],
                        transcript_path="",
                        step_count=meta.get("step_count", 0),
                        last_indexed_step=-1,
                        last_modified_at=meta.get("last_modified_time", ""),
                        created_at=meta.get("last_modified_time", ""),
                        parent_conversation_id=meta.get("parent_conversation_id", ""),
                        nesting_depth=int(meta.get("nesting_depth", 0)),
                    )
                    sessions_indexed += 1

        if sync_vectors and vstore:
            vectors_added = sync_pending_vectors(store, vstore, workspace_path=norm_filter)

        store.set_meta("last_import_at", utc_now_iso())

    return {
        "sessions_indexed": sessions_indexed,
        "turns_added": turns_added,
        "memories_added": memories_added,
        "vectors_added": vectors_added,
    }


def read_direct_fallback_sessions(
    config: MemoryConfig,
    workspace_path: str,
    exclude_conversation_id: str = "",
    limit: int = 4,
) -> list[dict[str, Any]]:
    """Fast direct fallback read from Antigravity's conversation_summaries.db on cold first start."""
    norm_ws = normalize_workspace_path(workspace_path)
    if not norm_ws:
        return []
    found: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for surface_name, surface_dir in config.surface_dirs():
        meta_map = _read_conversation_summaries_db(surface_dir)
        for conv_id, meta in meta_map.items():
            if conv_id == exclude_conversation_id or conv_id in seen_ids:
                continue
            if meta.get("parent_conversation_id") or int(meta.get("nesting_depth", 0)) > 0:
                continue
            ws = normalize_workspace_path(meta.get("workspace_path", ""))
            if ws != norm_ws:
                continue
            seen_ids.add(conv_id)
            found.append(
                {
                    "conversation_id": conv_id,
                    "source_app": surface_name,
                    "workspace_path": ws,
                    "title": meta.get("title", ""),
                    "user_goal": meta.get("preview", ""),
                    "key_outcomes": "",
                    "files_touched": [],
                    "last_modified_at": meta.get("last_modified_time", ""),
                }
            )
    found.sort(key=lambda item: item["last_modified_at"], reverse=True)
    return found[:limit]
