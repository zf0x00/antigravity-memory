"""Side-by-side Apple Silicon benchmark for BGE-small vs Qwen3-Embedding-0.6B backends."""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(BENCH_DIR))

from _dataset import BENCHMARK_CORPUS as CORPUS
from _dataset import BENCHMARK_QUERIES as EVAL_QUERIES

from antigravity_memory.config import MemoryConfig
from antigravity_memory.db import MemoryStore
from antigravity_memory.vector_store import LocalEmbedder, ZvecVectorStore


def _eval_embedder(
    label: str,
    model_name: str,
    *,
    backend: str = "fastembed",
    target_dim: int = 0,
    providers: tuple[str, ...] = (),
    cache_dir: Path,
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        ws_main = tmp_dir / "ws_main"
        ws_other = tmp_dir / "ws_other"
        ws_main.mkdir()
        ws_other.mkdir()

        prev_env = {
            k: os.environ.get(k)
            for k in (
                "ANTIGRAVITY_GEMINI_HOME",
                "ANTIGRAVITY_MEMORY_MODELS_DIR",
                "ANTIGRAVITY_MEMORY_EMBED_MODEL",
                "ANTIGRAVITY_MEMORY_EMBED_BACKEND",
                "ANTIGRAVITY_MEMORY_EMBED_DIM",
                "ANTIGRAVITY_MEMORY_ORT_PROVIDERS",
                "ANTIGRAVITY_MEMORY_ENABLE_VECTORS",
            )
        }
        os.environ["ANTIGRAVITY_GEMINI_HOME"] = str(tmp_dir / ".gemini")
        os.environ["ANTIGRAVITY_MEMORY_MODELS_DIR"] = str(cache_dir)
        os.environ["ANTIGRAVITY_MEMORY_EMBED_MODEL"] = model_name
        os.environ["ANTIGRAVITY_MEMORY_EMBED_BACKEND"] = backend
        os.environ["ANTIGRAVITY_MEMORY_EMBED_DIM"] = str(target_dim)
        os.environ["ANTIGRAVITY_MEMORY_ORT_PROVIDERS"] = ",".join(providers)
        os.environ["ANTIGRAVITY_MEMORY_ENABLE_VECTORS"] = "true"
        try:
            cfg = MemoryConfig.load()
        finally:
            for k, v in prev_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

        vstore = ZvecVectorStore(cfg)
        embedder = vstore.embedder

        # Cold model load + warmup query timing
        t0 = time.perf_counter()
        _ = embedder.embed_query("warmup")
        cold_load_ms = (time.perf_counter() - t0) * 1000.0

        id_to_key: dict[str, str] = {}
        vec_items: list[dict[str, Any]] = []
        with MemoryStore(cfg.db_path) as store:
            for item in CORPUS:
                ws = "" if item["scope"] == "global" else str(ws_other if item["scope"] == "other_workspace" else ws_main)
                scope = "global" if item["scope"] == "global" else "workspace"
                saved = store.save_memory(
                    item["content"],
                    category=item["category"],
                    scope=scope,
                    workspace_path=ws,
                    source_type="explicit",
                )
                id_to_key[saved["id"]] = item["key"]
                vec_items.append(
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
                )

        t0 = time.perf_counter()
        vstore.upsert_items(vec_items)
        batch_embed_10_ms = (time.perf_counter() - t0) * 1000.0

        r1 = 0
        r3 = 0
        para_r1 = 0
        mrr = 0.0
        query_latencies: list[float] = []
        for q in EVAL_QUERIES:
            t0 = time.perf_counter()
            hits = vstore.search(q["query"], workspace_path=str(ws_main), scope="all", topk=5)
            query_latencies.append((time.perf_counter() - t0) * 1000.0)
            keys = [id_to_key.get(h["id"], "") for h in hits]
            if keys and keys[0] == q["expected"]:
                r1 += 1
                if q["kind"] == "paraphrase":
                    para_r1 += 1
            if q["expected"] in keys[:3]:
                r3 += 1
            if q["expected"] in keys:
                mrr += 1.0 / (keys.index(q["expected"]) + 1)

        para_n = sum(1 for q in EVAL_QUERIES if q["kind"] == "paraphrase")
        return {
            "label": label,
            "model": model_name,
            "backend": backend,
            "dim": vstore.status()["indexed_dim"],
            "cold_load_ms": round(cold_load_ms, 2),
            "embed_10_docs_ms": round(batch_embed_10_ms, 2),
            "warm_query_p50_ms": round(statistics.median(query_latencies), 2),
            "warm_query_mean_ms": round(statistics.mean(query_latencies), 2),
            "recall_at_1": round(r1 / len(EVAL_QUERIES), 3),
            "paraphrase_recall_at_1": round(para_r1 / para_n, 3),
            "recall_at_3": round(r3 / len(EVAL_QUERIES), 3),
            "mrr": round(mrr / len(EVAL_QUERIES), 3),
        }


def main() -> None:
    cfg = MemoryConfig.load()
    # Warm-cache Qwen/Qwen3-Embedding-0.6B-Q first so cold load timings measure load rather than HTTP download
    _ = LocalEmbedder("Qwen/Qwen3-Embedding-0.6B-Q", cfg.models_cache_dir).embed_query("prefetch")

    configs = [
        ("bge-small-en-v1.5 (CPU, 384d)", "BAAI/bge-small-en-v1.5", "fastembed", 0, ()),
        ("Qwen3-0.6B-Q (CPU, 1024d)", "Qwen/Qwen3-Embedding-0.6B-Q", "fastembed", 0, ("CPUExecutionProvider",)),
        ("Qwen3-0.6B-Q (CPU, MRL-384d)", "Qwen/Qwen3-Embedding-0.6B-Q", "fastembed", 384, ("CPUExecutionProvider",)),
        ("Qwen3-0.6B-Q (CoreML, MRL-384d)", "Qwen/Qwen3-Embedding-0.6B-Q", "fastembed", 384, ("CoreMLExecutionProvider", "CPUExecutionProvider")),
    ]

    try:
        import mlx_embeddings  # noqa: F401
        configs.append(("Qwen3-0.6B-mxfp8 (MLX GPU, MRL-384d)", "mlx-community/Qwen3-Embedding-0.6B-mxfp8", "mlx", 384, ()))
    except ImportError:
        pass

    results = []
    for label, model, backend, dim, providers in configs:
        results.append(
            _eval_embedder(
                label,
                model,
                backend=backend,
                target_dim=dim,
                providers=providers,
                cache_dir=cfg.models_cache_dir,
            )
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
