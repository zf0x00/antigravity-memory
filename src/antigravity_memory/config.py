"""Configuration and path normalization utilities for antigravity-memory."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional
from urllib.parse import unquote, urlparse

ANTIGRAVITY_SURFACES = ("antigravity", "antigravity-cli", "antigravity-ide")
_LINE_ANCHOR_RE = re.compile(r"#L?\d+(?:-L?\d+)?$")
_NOISE_PATH_SUBSTRINGS = (".system_generated/", "/steps/", "/tmp/", "/private/tmp/")


def clean_extracted_path(raw: Optional[str]) -> str:
    """Clean URL-encoded or markdown-punctuated file paths captured from transcripts."""
    if not raw:
        return ""
    value = raw.strip()
    if not value:
        return ""
    value = _LINE_ANCHOR_RE.sub("", value)
    value = value.rstrip(".,;:!?*'\"]}>")
    while value.endswith(")") and value.count("(") < value.count(")"):
        value = value[:-1].rstrip(".,;:!?*'\"]}>")
    if not value:
        return ""
    if value.startswith("file://"):
        value = normalize_workspace_path(value)
    else:
        value = unquote(value)
        if value.startswith("/"):
            value = normalize_workspace_path(value)
        else:
            if value.startswith("./"):
                value = value[2:]
            while "//" in value:
                value = value.replace("//", "/")
            if len(value) > 1:
                value = value.rstrip("/")
    return value


def clean_file_list(paths: list[str], *, limit: int = 40) -> list[str]:
    """Normalize, filter noise, and deduplicate a list of file paths in order."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        item = clean_extracted_path(str(raw))
        if not item or any(frag in item for frag in _NOISE_PATH_SUBSTRINGS):
            continue
        if item not in seen:
            seen.add(item)
            cleaned.append(item)
            if len(cleaned) >= limit:
                break
    return cleaned


def normalize_workspace_path(raw: Optional[str]) -> str:
    """Normalize a local path or file:// URI into a canonical POSIX path string."""
    if not raw:
        return ""
    value = raw.strip()
    if not value:
        return ""
    if value.startswith("file://"):
        parsed = urlparse(value)
        value = unquote(parsed.path or "")
        if not value:
            return ""
    expanded = os.path.expanduser(value)
    try:
        resolved = os.path.realpath(expanded)
    except OSError:
        resolved = os.path.abspath(expanded)
    if len(resolved) > 1 and resolved.endswith("/"):
        resolved = resolved.rstrip("/")
    return resolved


def parse_workspace_uris(raw: Optional[str]) -> list[str]:
    """Parse workspace_uris stored as a JSON array or plain path string."""
    if not raw:
        return []
    text = raw.strip()
    if not text:
        return []
    candidates: list[str] = []
    if text.startswith("["):
        try:
            loaded = json.loads(text)
            if isinstance(loaded, list):
                candidates = [str(item) for item in loaded if item]
        except json.JSONDecodeError:
            candidates = [text]
    else:
        candidates = [text]

    normalized: list[str] = []
    seen: set[str] = set()
    for item in candidates:
        norm = normalize_workspace_path(item)
        if norm and norm not in seen:
            seen.add(norm)
            normalized.append(norm)
    return normalized


def find_git_root(path: str) -> str:
    """Walk upward from path to locate the nearest ancestor containing .git."""
    norm = normalize_workspace_path(path)
    if not norm:
        return ""
    current = Path(norm)
    if current.is_file():
        current = current.parent
    for parent in (current, *current.parents):
        if (parent / ".git").exists():
            return str(parent)
    return ""


def workspace_family_match(
    candidate: str,
    target: str,
    candidate_repo: str = "",
    target_repo: str = "",
) -> int:
    """Return match strength between a stored workspace path and current target.

    Matches exact workspace, shared git repository root, or subdirectories inside
    the target workspace—without letting generic parent directories (like ``~``)
    bleed into unrelated child projects.

    Returns:
        3 for exact match, 2 for same repo root or child subdirectory, 0 otherwise.
    """
    if not candidate or not target:
        return 0
    if candidate == target:
        return 3
    if target_repo and (candidate == target_repo or candidate_repo == target_repo):
        return 2
    if candidate.startswith(target + "/"):
        return 2
    return 0


def _safe_socket_path(raw: Path) -> Path:
    """Keep AF_UNIX socket paths below macOS's 104-byte sun_path ceiling."""
    text = str(raw)
    if len(text.encode("utf-8")) <= 95:
        return raw
    base = Path("/tmp") if Path("/tmp").is_dir() else Path(tempfile.gettempdir())
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]
    return base / f"agymem_{digest}.sock"


@dataclass(frozen=True)
class MemoryConfig:
    """Runtime settings for database location, Antigravity paths, and budgets."""

    gemini_home: Path
    memory_dir: Path
    db_path: Path
    zvec_dir: Path
    models_cache_dir: Path
    log_path: Path
    recall_socket_path: Path
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_backend: str = "auto"
    embed_dim: int = 0
    ort_providers: tuple[str, ...] = ()
    enable_vectors: bool = True
    recency_half_life_days: float = 30.0
    startup_memory_limit: int = 8
    startup_session_limit: int = 4
    startup_char_budget: int = 2400
    preinvocation_char_budget: int = 1200
    max_auto_memories_per_session: int = 6
    import_stale_seconds: int = 900
    llm_provider: str = ""
    llm_model: str = ""
    llm_url: str = ""

    @classmethod
    def load(cls, db_override: Optional[str] = None) -> "MemoryConfig":
        """Load configuration from environment variables and optional config.json."""
        gemini_home = Path(
            os.path.expanduser(os.environ.get("ANTIGRAVITY_GEMINI_HOME", "~/.gemini"))
        )
        memory_dir = Path(
            os.path.expanduser(
                os.environ.get("ANTIGRAVITY_MEMORY_DIR", str(gemini_home / "memory"))
            )
        )
        file_cfg: dict = {}
        cfg_file = memory_dir / "config.json"
        if cfg_file.is_file():
            try:
                loaded = json.loads(cfg_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    file_cfg = loaded
            except (OSError, json.JSONDecodeError):
                file_cfg = {}

        env_db = db_override or os.environ.get("ANTIGRAVITY_MEMORY_DB")
        db_path = Path(
            os.path.expanduser(
                env_db or file_cfg.get("db_path") or str(memory_dir / "memory.sqlite")
            )
        )
        zvec_dir = Path(
            os.path.expanduser(
                os.environ.get("ANTIGRAVITY_MEMORY_ZVEC_DIR")
                or file_cfg.get("zvec_dir")
                or str(db_path.parent / "zvec_index")
            )
        )
        models_cache_dir = Path(
            os.path.expanduser(
                os.environ.get("ANTIGRAVITY_MEMORY_MODELS_DIR")
                or file_cfg.get("models_cache_dir")
                or str(memory_dir / "models")
            )
        )
        log_path = Path(
            os.path.expanduser(
                os.environ.get("ANTIGRAVITY_MEMORY_LOG")
                or file_cfg.get("log_path")
                or str(memory_dir / "worker.log")
            )
        )
        recall_socket_path = _safe_socket_path(
            Path(
                os.path.expanduser(
                    os.environ.get("ANTIGRAVITY_MEMORY_RECALL_SOCK")
                    or file_cfg.get("recall_socket_path")
                    or str(memory_dir / "recall.sock")
                )
            )
        )
        raw_enable_vec = os.environ.get(
            "ANTIGRAVITY_MEMORY_ENABLE_VECTORS",
            str(file_cfg.get("enable_vectors", True)),
        ).strip().lower()
        enable_vectors = raw_enable_vec not in ("0", "false", "no", "off")
        embed_model = str(
            os.environ.get("ANTIGRAVITY_MEMORY_EMBED_MODEL")
            or file_cfg.get("embed_model")
            or "BAAI/bge-small-en-v1.5"
        ).strip()
        embed_backend = str(
            os.environ.get("ANTIGRAVITY_MEMORY_EMBED_BACKEND")
            or file_cfg.get("embed_backend")
            or "auto"
        ).strip().lower()
        embed_dim = int(
            os.environ.get("ANTIGRAVITY_MEMORY_EMBED_DIM")
            or file_cfg.get("embed_dim", 0)
            or 0
        )
        raw_providers = os.environ.get("ANTIGRAVITY_MEMORY_ORT_PROVIDERS") or file_cfg.get(
            "ort_providers", ""
        )
        if isinstance(raw_providers, list):
            ort_providers = tuple(str(p).strip() for p in raw_providers if str(p).strip())
        else:
            ort_providers = tuple(
                p.strip() for p in str(raw_providers).split(",") if p.strip()
            )
        recency_half_life = float(
            os.environ.get("ANTIGRAVITY_MEMORY_RECENCY_DAYS")
            or file_cfg.get("recency_half_life_days", 30.0)
        )
        return cls(
            gemini_home=gemini_home,
            memory_dir=memory_dir,
            db_path=db_path,
            zvec_dir=zvec_dir,
            models_cache_dir=models_cache_dir,
            log_path=log_path,
            recall_socket_path=recall_socket_path,
            embed_model=embed_model,
            embed_backend=embed_backend,
            embed_dim=embed_dim,
            ort_providers=ort_providers,
            enable_vectors=enable_vectors,
            recency_half_life_days=recency_half_life,
            startup_memory_limit=int(
                os.environ.get(
                    "ANTIGRAVITY_MEMORY_STARTUP_LIMIT",
                    file_cfg.get("startup_memory_limit", 8),
                )
            ),
            startup_session_limit=int(
                os.environ.get(
                    "ANTIGRAVITY_MEMORY_SESSION_LIMIT",
                    file_cfg.get("startup_session_limit", 4),
                )
            ),
            startup_char_budget=int(
                os.environ.get(
                    "ANTIGRAVITY_MEMORY_STARTUP_CHARS",
                    file_cfg.get("startup_char_budget", 2400),
                )
            ),
            preinvocation_char_budget=int(
                os.environ.get(
                    "ANTIGRAVITY_MEMORY_PRE_CHARS",
                    file_cfg.get("preinvocation_char_budget", 1200),
                )
            ),
            max_auto_memories_per_session=int(
                file_cfg.get("max_auto_memories_per_session", 6)
            ),
            import_stale_seconds=int(file_cfg.get("import_stale_seconds", 900)),
            llm_provider=str(
                os.environ.get("ANTIGRAVITY_MEMORY_LLM_PROVIDER")
                or file_cfg.get("llm_provider", "")
            ).strip().lower(),
            llm_model=str(
                os.environ.get("ANTIGRAVITY_MEMORY_LLM_MODEL")
                or file_cfg.get("llm_model", "")
            ).strip(),
            llm_url=str(
                os.environ.get("ANTIGRAVITY_MEMORY_LLM_URL")
                or file_cfg.get("llm_url", "")
            ).strip(),
        )

    def surface_dirs(self) -> list[tuple[str, Path]]:
        """Return existing Antigravity state directories paired with surface names."""
        found: list[tuple[str, Path]] = []
        for name in ANTIGRAVITY_SURFACES:
            candidate = self.gemini_home / name
            if candidate.is_dir():
                found.append((name, candidate))
        return found
