"""Parser for Antigravity App, CLI, and IDE transcript.jsonl logs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from .config import clean_extracted_path, normalize_workspace_path

_USER_REQ_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_STRIP_BLOCKS_RE = re.compile(
    r"<(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE|ANTIGRAVITY_MEMORY)>.*?"
    r"</(?:ADDITIONAL_METADATA|USER_SETTINGS_CHANGE|SYSTEM_MESSAGE|ANTIGRAVITY_MEMORY)>",
    re.DOTALL,
)
_IGNORED_STEP_TYPES = {
    "SYSTEM_MESSAGE",
    "CONVERSATION_HISTORY",
    "CHECKPOINT",
    "GENERIC",
    "KNOWLEDGE_ARTIFACTS",
}
_PATH_ARG_KEYS = (
    "Path",
    "AbsolutePath",
    "TargetFile",
    "DirectoryPath",
    "SearchPath",
    "path",
    "file_path",
)
_FILE_STEP_TYPES = {"VIEW_FILE", "CODE_ACTION", "LIST_DIRECTORY"}
_WRITE_TOOL_NAMES = {
    "write_file",
    "edit_file",
    "replace_file_content",
    "multi_replace_file_content",
}
_NOISE_PATH_FRAGMENTS = (
    "/.gemini/",
    "/.system_generated/",
    "/__pycache__/",
    "/.pytest_cache/",
    "/node_modules/",
    "/.venv/",
)


@dataclass
class ParsedTranscript:
    """Clean representation of a transcript's user/assistant turns and touched files."""

    turns: list[dict[str, Any]] = field(default_factory=list)
    files_touched: list[str] = field(default_factory=list)
    tool_commands: list[str] = field(default_factory=list)
    max_step_index: int = -1
    step_count: int = 0
    created_at: str = ""
    last_modified_at: str = ""


def chunk_text(text: str, max_chars: int = 1000, overlap: int = 150) -> list[str]:
    """Split long text into overlapping chunks without truncating trailing conclusions."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]
    chunks: list[str] = []
    start = 0
    total = len(cleaned)
    while start < total:
        end = min(total, start + max_chars)
        if end < total:
            split_at = cleaned.rfind("\n\n", start + max_chars // 2, end)
            if split_at == -1:
                split_at = cleaned.rfind("\n", start + max_chars // 2, end)
            if split_at == -1:
                split_at = cleaned.rfind(" ", start + max_chars // 2, end)
            if split_at > start:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= total:
            break
        start = max(end - overlap, start + 1)
    return chunks


def clean_user_content(raw: str) -> str:
    """Strip Antigravity prompt wrappers and injected metadata from a user input step."""
    if not raw:
        return ""
    match = _USER_REQ_RE.search(raw)
    text = match.group(1) if match else raw
    text = _STRIP_BLOCKS_RE.sub("", text)
    return text.strip()


def clean_assistant_content(raw: str) -> str:
    """Clean assistant text content while preserving code and Markdown decisions."""
    if not raw:
        return ""
    text = _STRIP_BLOCKS_RE.sub("", raw)
    return text.strip()


def _is_noise_path(path_str: str) -> bool:
    if not path_str:
        return True
    if path_str.startswith("/tmp/") or path_str.startswith("/private/tmp/"):
        return True
    return any(frag in path_str for frag in _NOISE_PATH_FRAGMENTS)


def _extract_paths_from_tool_calls(tool_calls: Any) -> tuple[list[str], list[str]]:
    if not isinstance(tool_calls, list):
        return [], []
    written: list[str] = []
    read: list[str] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        tool_name = str(call.get("name", ""))
        args = call.get("args")
        if not isinstance(args, dict):
            continue
        target = written if tool_name in _WRITE_TOOL_NAMES else read
        for key in _PATH_ARG_KEYS:
            val = args.get(key)
            if isinstance(val, str) and (val.startswith("/") or val.startswith("file://")):
                norm = clean_extracted_path(val)
                if norm and not _is_noise_path(norm):
                    target.append(norm)
    return written, read


def _extract_commands_from_tool_calls(tool_calls: Any) -> list[str]:
    if not isinstance(tool_calls, list):
        return []
    cmds: list[str] = []
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        if call.get("name") != "run_command":
            continue
        args = call.get("args")
        if isinstance(args, dict) and isinstance(args.get("CommandLine"), str):
            cmd = args["CommandLine"].strip()
            if cmd:
                cmds.append(cmd)
    return cmds


def _load_full_step_map(full_path: Path, wanted_steps: set[int]) -> dict[int, dict[str, Any]]:
    if not wanted_steps or not full_path.is_file():
        return {}
    mapping: dict[int, dict[str, Any]] = {}
    try:
        with open(full_path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                idx = obj.get("step_index")
                if isinstance(idx, int) and idx in wanted_steps:
                    mapping[idx] = obj
                    if len(mapping) == len(wanted_steps):
                        break
    except OSError:
        return {}
    return mapping


def parse_transcript(
    transcript_path: Path,
    *,
    after_step_index: int = -1,
    workspace_path: str = "",
) -> ParsedTranscript:
    """Parse transcript.jsonl cleanly, resolving truncated content from transcript_full.jsonl."""
    result = ParsedTranscript()
    if not transcript_path.is_file():
        return result

    raw_steps: list[dict[str, Any]] = []
    truncated_steps: set[int] = set()
    try:
        with open(transcript_path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(obj, dict):
                    continue
                raw_steps.append(obj)
                idx = obj.get("step_index")
                trunc = obj.get("truncated_fields") or []
                if isinstance(idx, int) and "content" in trunc:
                    truncated_steps.add(idx)
    except OSError:
        return result

    if not raw_steps:
        return result

    full_path = transcript_path.parent / "transcript_full.jsonl"
    full_map = _load_full_step_map(full_path, truncated_steps)

    norm_ws = normalize_workspace_path(workspace_path)
    edited_ws_set: set[str] = set()
    read_ws_set: set[str] = set()
    commands_list: list[str] = []

    for obj in raw_steps:
        step_idx = int(obj.get("step_index", len(raw_steps) - 1))
        created_at = str(obj.get("created_at", ""))
        if created_at and not result.created_at:
            result.created_at = created_at
        if created_at:
            result.last_modified_at = created_at
        if step_idx > result.max_step_index:
            result.max_step_index = step_idx
        result.step_count += 1

        step_type = str(obj.get("type", ""))
        source = str(obj.get("source", ""))
        if step_type in _IGNORED_STEP_TYPES or source == "SYSTEM":
            continue

        if step_idx in full_map:
            obj = full_map[step_idx]

        written_files, read_files = _extract_paths_from_tool_calls(obj.get("tool_calls"))
        if step_type in _FILE_STEP_TYPES and isinstance(obj.get("content"), str):
            for match in re.findall(r"(/[^\s\"'`:]+)", obj["content"]):
                norm_match = clean_extracted_path(match)
                if norm_match and "." in Path(norm_match).name and not _is_noise_path(norm_match):
                    read_files.append(norm_match)

        rel_files: list[str] = []
        for fpath in written_files:
            if norm_ws and fpath.startswith(norm_ws + "/"):
                rel = fpath[len(norm_ws) + 1 :]
                edited_ws_set.add(rel)
                rel_files.append(rel)
            elif not norm_ws:
                edited_ws_set.add(fpath)
                rel_files.append(fpath)

        for fpath in read_files:
            if norm_ws and fpath.startswith(norm_ws + "/"):
                rel = fpath[len(norm_ws) + 1 :]
                read_ws_set.add(rel)
                rel_files.append(rel)
            elif not norm_ws:
                read_ws_set.add(fpath)
                rel_files.append(fpath)

        if step_idx <= after_step_index:
            continue

        commands_list.extend(_extract_commands_from_tool_calls(obj.get("tool_calls")))

        if step_type == "USER_INPUT":
            text = clean_user_content(str(obj.get("content", "")))
            if text:
                result.turns.append(
                    {
                        "step_index": step_idx,
                        "role": "user",
                        "content": text,
                        "files": sorted(set(rel_files)),
                        "created_at": created_at,
                    }
                )
        elif step_type == "PLANNER_RESPONSE":
            text = clean_assistant_content(str(obj.get("content", "")))
            if text or rel_files:
                result.turns.append(
                    {
                        "step_index": step_idx,
                        "role": "assistant",
                        "content": text or f"Tool actions on: {', '.join(sorted(set(rel_files))[:6])}",
                        "files": sorted(set(rel_files)),
                        "created_at": created_at,
                    }
                )

    ordered_files = sorted(edited_ws_set) + sorted(read_ws_set - edited_ws_set)
    result.files_touched = ordered_files
    result.tool_commands = commands_list
    return result


def infer_brain_dir(transcript_path: Path) -> Optional[Path]:
    """Return the conversation brain directory for a transcript.jsonl path if structured as brain/<id>/..."""
    if (
        transcript_path.parent.name == "logs"
        and transcript_path.parent.parent.name == ".system_generated"
    ):
        return transcript_path.parent.parent.parent
    return None
