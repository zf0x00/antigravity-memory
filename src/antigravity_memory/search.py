"""Shared hybrid retrieval combining SQLite FTS5 BM25 and zvec cosine similarity."""

from __future__ import annotations

import json
from typing import Any, Optional

from .config import MemoryConfig, find_git_root, normalize_workspace_path
from .db import MemoryStore, recency_boost
from .vector_store import ZvecVectorStore

_RRF_K = 60.0


def hybrid_search(
    config: MemoryConfig,
    query: str,
    *,
    workspace_path: str = "",
    scope: str = "all",
    category: str = "",
    exclude_conversation_id: str = "",
    limit: int = 8,
    use_vectors: bool = True,
    vector_store: Optional[ZvecVectorStore] = None,
) -> dict[str, Any]:
    """Run FTS5 keyword search and zvec semantic vector search fused via RRF."""
    norm_ws = normalize_workspace_path(workspace_path)
    repo_root = find_git_root(norm_ws) if norm_ws else ""

    with MemoryStore(config.db_path) as store:
        fts_res = store.search(
            query,
            workspace_path=norm_ws,
            scope=scope,
            category=category,
            exclude_conversation_id=exclude_conversation_id,
            limit=max(limit * 2, 10),
        )

        vec_hits: list[dict[str, Any]] = []
        vector_used = False
        if use_vectors and query.strip():
            vstore = vector_store or ZvecVectorStore(config)
            if vstore.available():
                try:
                    vec_hits = vstore.search(
                        query,
                        workspace_path=norm_ws,
                        repo_root=repo_root,
                        scope=scope,
                        category=category,
                        topk=max(limit * 2, 12),
                    )
                    vector_used = True
                except Exception:
                    vec_hits = []

        mem_map: dict[str, dict[str, Any]] = {}
        mem_scores: dict[str, float] = {}
        sess_map: dict[str, dict[str, Any]] = {}
        sess_scores: dict[str, float] = {}
        turn_map: dict[str, dict[str, Any]] = {}
        turn_scores: dict[str, float] = {}

        for rank, item in enumerate(fts_res["memories"], start=1):
            mid = item["id"]
            mem_map[mid] = item
            mem_scores[mid] = mem_scores.get(mid, 0.0) + (1.0 / (_RRF_K + rank))

        for rank, item in enumerate(fts_res["sessions"], start=1):
            cid = item["conversation_id"]
            sess_map[cid] = item
            sess_scores[cid] = sess_scores.get(cid, 0.0) + (1.0 / (_RRF_K + rank))

        for rank, item in enumerate(fts_res["turns"], start=1):
            tid = f"{item['conversation_id']}:{item['step_index']}"
            turn_map[tid] = item
            turn_scores[tid] = turn_scores.get(tid, 0.0) + (1.0 / (_RRF_K + rank))

        vec_mem_rank = 0
        vec_sess_rank = 0
        vec_turn_rank = 0
        for hit in vec_hits:
            kind = hit["doc_kind"]
            sim = float(hit["similarity"])
            if sim < 0.2:
                continue
            if kind == "memory":
                mid = hit["id"]
                if mid not in mem_map:
                    row = store.conn.execute(
                        "SELECT * FROM memories WHERE id = ? AND status = 'active'", (mid,)
                    ).fetchone()
                    if not row:
                        continue
                    mem_map[mid] = store._memory_row_to_dict(row)
                vec_mem_rank += 1
                recency = recency_boost(mem_map[mid].get("updated_at", ""), config.recency_half_life_days)
                mem_scores[mid] = (
                    mem_scores.get(mid, 0.0)
                    + (1.0 / (_RRF_K + vec_mem_rank))
                    + (sim * 0.01)
                    + (recency * 0.005)
                )
                mem_map[mid]["vector_similarity"] = sim
            elif kind == "session":
                cid = hit["source_id"]
                if exclude_conversation_id and cid == exclude_conversation_id:
                    continue
                if cid not in sess_map:
                    sess = store.get_session(cid)
                    if not sess:
                        continue
                    sess_map[cid] = sess
                vec_sess_rank += 1
                is_sub = sess_map[cid].get("nesting_depth", 0) > 0 or bool(
                    sess_map[cid].get("parent_conversation_id")
                )
                sub_adj = -0.004 if is_sub else 0.0
                recency = recency_boost(
                    sess_map[cid].get("last_modified_at", ""), config.recency_half_life_days
                )
                sess_scores[cid] = (
                    sess_scores.get(cid, 0.0)
                    + (1.0 / (_RRF_K + vec_sess_rank))
                    + (sim * 0.01)
                    + (recency * 0.005)
                    + sub_adj
                )
                sess_map[cid]["vector_similarity"] = sim
            elif kind == "turn":
                parts = hit["id"].split(":")
                if len(parts) < 3:
                    continue
                cid, step_str = parts[1], parts[2]
                if exclude_conversation_id and cid == exclude_conversation_id:
                    continue
                tid = f"{cid}:{step_str}"
                if tid not in turn_map:
                    row = store.conn.execute(
                        "SELECT t.*, s.title AS session_title FROM turns t "
                        "LEFT JOIN sessions s ON s.conversation_id = t.conversation_id "
                        "WHERE t.conversation_id = ? AND t.step_index = ?",
                        (cid, int(step_str)),
                    ).fetchone()
                    if not row:
                        continue
                    turn_map[tid] = {
                        "conversation_id": row["conversation_id"],
                        "session_title": row["session_title"] or "",
                        "step_index": int(row["step_index"]),
                        "role": row["role"],
                        "workspace_path": row["workspace_path"],
                        "snippet": row["content"][:500],
                        "files": json.loads(row["files_json"] or "[]"),
                        "created_at": row["created_at"],
                    }
                if sim > turn_map[tid].get("vector_similarity", 0.0):
                    vec_turn_rank += 1
                    recency = recency_boost(
                        turn_map[tid].get("created_at", ""), config.recency_half_life_days
                    )
                    turn_scores[tid] = max(
                        turn_scores.get(tid, 0.0),
                        (1.0 / (_RRF_K + vec_turn_rank)) + (sim * 0.01) + (recency * 0.005),
                    )
                    turn_map[tid]["vector_similarity"] = sim

    memories = sorted(mem_map.values(), key=lambda x: mem_scores.get(x["id"], 0.0), reverse=True)[:limit]
    for item in memories:
        item["rrf_score"] = round(mem_scores.get(item["id"], 0.0), 5)

    sessions = sorted(
        sess_map.values(),
        key=lambda x: sess_scores.get(x["conversation_id"], 0.0),
        reverse=True,
    )[: min(limit, 6)]
    for item in sessions:
        item["rrf_score"] = round(sess_scores.get(item["conversation_id"], 0.0), 5)

    turns = sorted(
        turn_map.values(),
        key=lambda x: turn_scores.get(f"{x['conversation_id']}:{x['step_index']}", 0.0),
        reverse=True,
    )[:limit]
    for item in turns:
        tid = f"{item['conversation_id']}:{item['step_index']}"
        item["rrf_score"] = round(turn_scores.get(tid, 0.0), 5)

    return {
        "query": query,
        "workspace_path": norm_ws,
        "vector_search_used": vector_used,
        "memories": memories,
        "sessions": sessions,
        "turns": turns,
    }
