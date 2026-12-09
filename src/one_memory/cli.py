"""Command-line interface for OneMemory hooks, MCP server, indexing, and multi-harness setup."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

from .config import MemoryConfig, normalize_workspace_path
from .db import VALID_CATEGORIES, VALID_SCOPES, MemoryStore
from .hooks import dispatch_hook
from .importer import import_all_surfaces, index_single_session
from .installer import apply_harness_install, resolve_harness_selection
from .mcp_server import serve_stdio
from .search import hybrid_search
from .vector_store import ZvecVectorStore


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="one-memory",
        description="OneMemory: local persistent cross-harness workspace memory across AI coding agents.",
    )
    parser.add_argument("--db", help="Override SQLite memory database path.")
    sub = parser.add_subparsers(dest="command", required=True)

    hook_p = sub.add_parser("hook", help="Handle a lifecycle hook via stdin/stdout JSON.")
    hook_p.add_argument(
        "event",
        nargs="?",
        default="",
        choices=[
            "",
            "SessionStart",
            "PreInvocation",
            "UserPromptSubmit",
            "BeforeAgent",
            "AfterAgent",
            "Stop",
            "SessionEnd",
            "sessionStart",
            "beforeSubmitPrompt",
            "stop",
            "sessionEnd",
        ],
    )
    hook_p.add_argument(
        "--harness",
        default="auto",
        choices=[
            "auto",
            "antigravity",
            "claude",
            "claude-code",
            "codex",
            "chatgpt-codex",
            "cursor",
            "gemini",
            "gemini-cli",
            "opencode",
        ],
        help="Target harness protocol (default: auto-detect from payload).",
    )

    sub.add_parser("mcp", help="Run the stdio JSON-RPC 2.0 MCP server.")

    imp_p = sub.add_parser("import", help="Import conversations across Antigravity, Claude Code, and Codex.")
    imp_p.add_argument("--workspace", default="", help="Optional workspace path filter.")
    imp_p.add_argument(
        "--surface",
        action="append",
        default=[],
        choices=["antigravity", "claude-code", "codex"],
        help="Optional harness surface filter (repeatable).",
    )
    imp_p.add_argument("--no-vectors", action="store_true", help="Skip zvec vector embedding sync.")
    imp_p.add_argument("--limit", type=int, default=0, help="Max sessions to index.")

    ing_p = sub.add_parser("ingest-session", help="Index one transcript file.")
    ing_p.add_argument("--conversation-id", required=True)
    ing_p.add_argument("--transcript-path", required=True)
    ing_p.add_argument("--workspace", default="")
    ing_p.add_argument("--source-app", default="antigravity")
    ing_p.add_argument("--no-vectors", action="store_true")

    search_p = sub.add_parser("search", help="Search workspace and global memory.")
    search_p.add_argument("query")
    search_p.add_argument("--workspace", default="")
    search_p.add_argument("--scope", default="all", choices=["all", "workspace", "global"])
    search_p.add_argument("--category", default="")
    search_p.add_argument("--limit", type=int, default=8)
    search_p.add_argument("--no-vectors", action="store_true")

    save_p = sub.add_parser("save", help="Save an explicit memory.")
    save_p.add_argument("content")
    save_p.add_argument("--workspace", default="")
    save_p.add_argument("--category", default="fact", choices=list(VALID_CATEGORIES))
    save_p.add_argument("--scope", default="workspace", choices=list(VALID_SCOPES))
    save_p.add_argument("--source-app", default="antigravity")
    save_p.add_argument("--tag", action="append", default=[])
    save_p.add_argument("--no-vectors", action="store_true")

    forget_p = sub.add_parser("forget", help="Delete a memory by ID.")
    forget_p.add_argument("memory_id")
    forget_p.add_argument("--reason", default="")

    stat_p = sub.add_parser("status", help="Show SQLite and zvec memory index status.")
    stat_p.add_argument("--workspace", default="")

    prune_p = sub.add_parser("prune", help="Prune stale hook_state and old deleted memories.")
    prune_p.add_argument("--days-hook-state", type=int, default=14)
    prune_p.add_argument("--days-deleted-memories", type=int, default=30)

    inst_p = sub.add_parser("install", help="Configure hooks, MCP, rules, and skills for selected harnesses.")
    inst_p.add_argument(
        "--harness",
        action="append",
        default=[],
        help="Harness to configure (auto, all, antigravity, claude, codex). Repeatable.",
    )
    inst_p.add_argument("--repo-root", default="", help="Override repository root path.")
    inst_p.add_argument("--dry-run", action="store_true")

    uninst_p = sub.add_parser("uninstall", help="Remove one-memory hooks, MCP, and rules from harnesses.")
    uninst_p.add_argument(
        "--harness",
        action="append",
        default=[],
        help="Harness to unconfigure (auto, all, antigravity, claude, codex). Repeatable.",
    )
    uninst_p.add_argument("--repo-root", default="", help="Override repository root path.")
    uninst_p.add_argument("--dry-run", action="store_true")

    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = MemoryConfig.load(db_override=args.db)

    if args.command == "hook":
        stdin_text = sys.stdin.read()
        out = dispatch_hook(
            args.event,
            stdin_text,
            config,
            harness=args.harness,
            spawn_workers=True,
        )
        sys.stdout.write(json.dumps(out, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0

    if args.command == "mcp":
        serve_stdio(config)
        return 0

    if args.command == "import":
        surfaces = set(args.surface) if args.surface else None
        res = import_all_surfaces(
            config,
            workspace_filter=args.workspace,
            sync_vectors=not args.no_vectors,
            limit=args.limit,
            surfaces=surfaces,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "ingest-session":
        with MemoryStore(config.db_path) as store:
            vstore = None if args.no_vectors else ZvecVectorStore(config)
            res = index_single_session(
                store=store,
                config=config,
                conversation_id=args.conversation_id,
                transcript_path=Path(args.transcript_path).expanduser(),
                workspace_path=args.workspace,
                source_app=args.source_app,
                vector_store=vstore,
                sync_vectors=not args.no_vectors,
            )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "search":
        ws = normalize_workspace_path(args.workspace or "")
        res = hybrid_search(
            config,
            args.query,
            workspace_path=ws,
            scope=args.scope,
            category=args.category,
            limit=args.limit,
            use_vectors=not args.no_vectors,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.command == "save":
        ws = "" if args.scope == "global" else normalize_workspace_path(args.workspace or "")
        with MemoryStore(config.db_path) as store:
            saved = store.save_memory(
                args.content,
                category=args.category,
                scope=args.scope,
                workspace_path=ws,
                source_type="explicit",
                source_app=args.source_app,
                tags=args.tag,
            )
        if not args.no_vectors:
            vstore = ZvecVectorStore(config)
            if vstore.available():
                vstore.upsert_items(
                    [
                        {
                            "id": saved["id"],
                            "text": saved["content"],
                            "doc_kind": "memory",
                            "scope": saved["scope"],
                            "workspace_path": saved["workspace_path"],
                            "repo_root": saved["repo_root"],
                            "category": saved["category"],
                            "source_id": saved["id"],
                        }
                    ]
                )
        print(json.dumps(saved, indent=2, ensure_ascii=False))
        return 0

    if args.command == "forget":
        with MemoryStore(config.db_path) as store:
            res = store.forget_memory(args.memory_id, reason=args.reason)
        vstore = ZvecVectorStore(config)
        if vstore.available():
            vstore.delete_ids([args.memory_id])
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "status":
        ws = normalize_workspace_path(args.workspace or "")
        with MemoryStore(config.db_path) as store:
            info = store.stats(ws)
        info["vector"] = ZvecVectorStore(config).status()
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "prune":
        with MemoryStore(config.db_path) as store:
            res = store.prune(
                days_hook_state=args.days_hook_state,
                days_deleted_memories=args.days_deleted_memories,
            )
        print(json.dumps(res, indent=2))
        return 0

    if args.command in ("install", "uninstall"):
        repo_root = (
            Path(args.repo_root).expanduser().resolve()
            if args.repo_root
            else Path(__file__).resolve().parents[2]
        )
        harnesses = resolve_harness_selection(args.harness, config)
        res = apply_harness_install(
            repo_root,
            config,
            harnesses,
            install=(args.command == "install"),
            dry_run=bool(args.dry_run),
        )
        print(json.dumps(res, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
