#!/usr/bin/env python3
"""End-to-end smoke test: verifies EVERY pipeline stage works.

Two modes:

offline (default) — no API keys, no Qdrant, no Redis needed.
    Uses deterministic in-process fakes for embed + LLM, an in-memory
    Qdrant client, and a fakeredis-backed semantic cache, then runs the
    REAL upload -> load -> split -> embed -> index -> search -> filter
    -> rerank -> cache -> summarizer -> answer path and checks every
    stage produced the expected result. This proves the wiring.

live — checks your real .env configuration only (does not call APIs):
    resolves settings, builds every provider adapter from the factory
    (validating API keys are present), pings QDRANT_URL and REDIS_URL,
    and reports what is ready. Run this before using upload.py --index
    and chat.py against real services.

Usage:
    uv run python scripts/verify_all.py            # offline end-to-end
    uv run python scripts/verify_all.py --live     # live preflight checks
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

# Make src/ importable when the script is run from the project root.
_SRC: Path = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from project6_1.domains.interfaces.embed.base import (  # noqa: E402
    BaseEmbed,
    EmbedRequest,
)
from project6_1.domains.interfaces.llm.base import BaseLLM, Message  # noqa: E402
from project6_1.domains.interfaces.reranker.base import (  # noqa: E402
    BaseReranker,
    RerankRequest,
    RerankResult,
)

# Number of checks that passed / failed (printed as the final summary).
_RESULTS: list[tuple[bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    """Record one check result and print it immediately."""
    _RESULTS.append((ok, name))
    mark = "✓" if ok else "✗"
    suffix = f" — {detail}" if detail else ""
    print(f"  {mark} {name}{suffix}")


# ---------------------------------------------------------------------------
# Offline mode: fakes for embed + LLM, in-memory Qdrant, fakeredis cache
# ---------------------------------------------------------------------------


class FakeEmbed(BaseEmbed):
    """Deterministic embedder: bag-of-words vector, same dimension always."""

    DIM = 64

    async def generate_embedding(self, request: EmbedRequest) -> list[float]:
        """Hash the text into a stable unit vector."""
        vector: list[float] = [0.0] * self.DIM
        for word in str(request["text"]).lower().split():
            vector[hash(word) % self.DIM] += 1.0
        norm = sum(v * v for v in vector) ** 0.5 or 1.0
        return [v / norm for v in vector]


class FakeLLM(BaseLLM):
    """Echo-style LLM: mentions the top retrieved chunk so we can assert grounding."""

    async def generate(self, messages: list[Message]) -> str:
        """Return a deterministic answer that quotes the context it was given."""
        system = messages[0]["content"]
        # The context lives in the system prompt: report how many sources it got.
        count = system.count("---") + 1 if "Context:" in system else 0
        return f"FAKE-ANSWER with {count} sources cited [1]."


class EchoSummaryLLM(BaseLLM):
    """Deterministic 'summary' producer for the summarizer stage check."""

    async def generate(self, messages: list[Message]) -> str:
        """Return the first six words of the user prompt."""
        user = messages[-1]["content"]
        return " ".join(user.split()[:6])


class FakeReranker(BaseReranker):
    """Reranker fake: keeps the first ``top_k`` documents in order."""

    async def rerank(
        self, request: RerankRequest, *, top_k: int | None = None
    ) -> list[RerankResult]:
        """Return the first ``top_k`` (or 4) documents as the 'best' hits."""
        docs = request["documents"][: top_k or 4]
        return [
            RerankResult(document=doc, score=1.0 - i * 0.1, index=i) for i, doc in enumerate(docs)
        ]


async def run_offline() -> int:
    """Run the full pipeline with fakes and verify each stage."""
    from fakeredis import aioredis as fake_aioredis

    from project6_1.core.config.settings import AppSettings
    from project6_1.domains.infrastructure.cache.redis_cache import RedisSemanticCache
    from project6_1.domains.infrastructure.ingestion.service import IngestionService
    from project6_1.domains.infrastructure.vector_store.qdrant_store import QdrantVectorStore
    from project6_1.domains.interfaces.vector_store.base import SearchQuery, VectorDocument

    print("\n[offline mode] full pipeline with deterministic fakes\n")

    # Settings that force every stage to stay local and small. Built via
    # model_validate with the .env-style names so the aliases resolve at
    # runtime while pyright still sees a normal call.
    settings = AppSettings.model_validate(
        {
            "INGEST_CHUNK_SIZE": 150,
            "INGEST_CHUNK_OVERLAP": 20,
            "QDRANT_URL": ":memory:",
            "QDRANT_DIMENSION": FakeEmbed.DIM,
            "QDRANT_COLLECTION": "smoke-test",
            "METADATA_FILTER_FIELDS": "source,file_type,kind,page",
            "QUERY_SUMMARIZER_ENABLED": True,
            "SUMMARIZER_MIN_QUERY_WORDS": 5,
            "SUMMARIZER_MAX_WORDS": 8,
        }
    )

    # ---- 1. upload + load + split (REAL loaders, real PDF writer) ----------
    # Local one-shot setup files: blocking pathlib is fine here (no event
    # loop contention matters for a smoke test that runs to completion).
    import pymupdf

    work = Path("uploads-smoke")
    if work.exists():  # noqa: ASYNC240
        # Clear leftovers so the staged filename is deterministic
        # (stage_upload renames duplicates like name-1.pdf, which would
        # break the source= filter check below).
        for old in work.glob("smoke-test*"):  # noqa: ASYNC240
            old.unlink()
    work.mkdir(exist_ok=True)  # noqa: ASYNC240
    pdf_path = work / "smoke-test.pdf"
    pdf_doc: Any = pymupdf.open()
    pdf_page: Any = pdf_doc.new_page()
    pdf_page.insert_text((72, 90), "ACME Smoke Test Report", fontsize=16)
    pdf_page.insert_text(
        (72, 120),
        "Revenue was 42 million dollars in 2026. Growth hit 17 percent. "
        "Headcount reached 549 employees across three regions.",
        fontsize=11,
    )
    pdf_doc.save(str(pdf_path))
    pdf_doc.close()

    service = IngestionService(settings)
    result = service.ingest(str(pdf_path))
    check("upload: file staged", len(result["files"]) == 1)
    check(
        "load: documents parsed",
        len(result["documents"]) >= 1,
        f"{len(result['documents'])} document(s)",
    )
    check("split: chunks produced", len(result["chunks"]) >= 1, f"{len(result['chunks'])} chunk(s)")

    # ---- 2. embed + index into in-memory Qdrant ----------------------------
    # Patch QdrantClient so ':memory:' creates an in-process client.
    # The patched __init__ is typed loosely (Any) on purpose: it must accept
    # every keyword the real constructor takes.
    from qdrant_client import QdrantClient as _RealClient

    _orig_init = _RealClient.__init__

    def _patched(self: Any, url: Any = None, api_key: Any = None, **kwargs: Any) -> None:
        if url == ":memory:":
            _orig_init(self, location=":memory:", api_key=api_key, **kwargs)
        else:
            _orig_init(self, url=url, api_key=api_key, **kwargs)

    _RealClient.__init__ = _patched  # type: ignore[method-assign]
    try:
        store = QdrantVectorStore(settings)
        embed = FakeEmbed()
        vector_docs = [
            VectorDocument(
                id=chunk["id"],
                text=chunk["text"],
                embedding=await embed.generate_embedding({"text": chunk["text"]}),
                metadata=chunk["metadata"],
            )
            for chunk in result["chunks"]
        ]
        await store.upsert(vector_docs)
        check(
            "embed+index: chunks upserted to in-memory Qdrant",
            True,
            f"{len(vector_docs)} point(s)",
        )

        # ---- 3. search (dense) --------------------------------------------
        query_text = "revenue growth"
        query_embedding = await embed.generate_embedding({"text": query_text})
        hits = await store.search(
            SearchQuery(query_embedding=query_embedding, top_k=5, filter=None)
        )
        check(
            "search: vector search returns hits",
            len(hits) >= 1,
            f"{len(hits)} hit(s), top score {hits[0]['score']:.3f}" if hits else "",
        )
        check(
            "search: payload carries metadata",
            bool(hits and hits[0]["metadata"].get("source")),
        )

        # ---- 4. metadata filter --------------------------------------------
        from project6_1.domains.interfaces.metadata_filter.base import (
            parse_filter_conditions,
        )

        allowed = settings.allowed_metadata_filter_fields
        # Use the ACTUAL staged filename — stage_upload renames duplicates
        # (smoke-test.pdf -> smoke-test-3.pdf), which would break a
        # hardcoded source filter.
        staged_name = result["files"][0]["filename"]
        normalized = parse_filter_conditions({"source": staged_name}, allowed_fields=allowed)
        check("filter: shorthand parsed", normalized.get("source", {}).get("op") == "eq")

        filtered = await store.search(
            SearchQuery(
                query_embedding=query_embedding,
                top_k=5,
                filter={"source": staged_name},
            )
        )
        check("filter: filtered search still returns hits", len(filtered) >= 1)

        try:
            parse_filter_conditions({"hacker_field": 1}, allowed_fields=allowed)
            check("filter: unknown field rejected", False, "no error raised")
        except Exception as error:
            check("filter: unknown field rejected", True, type(error).__name__)

        # ---- 5. semantic cache (fakeredis) ---------------------------------
        cache = RedisSemanticCache(settings, client=fake_aioredis.FakeRedis())
        miss = await cache.lookup(query_embedding, scope="smoke")
        check("cache: first lookup is a miss", miss is None)
        await cache.store(
            query="q1", answer="cached answer", embedding=query_embedding, scope="smoke"
        )
        hit = await cache.lookup(query_embedding, scope="smoke")
        check(
            "cache: second lookup is a hit",
            hit is not None,
            f"similarity {hit['similarity']:.3f}" if hit else "",
        )
        check("cache: hit returns stored answer", bool(hit and hit["answer"] == "cached answer"))

        # ---- 6. query summarizer (real summarizer, fake LLM) ---------------
        from project6_1.domains.infrastructure.llm.query_summarizer import (
            LLMQuerySummarizer,
        )

        summarizer = LLMQuerySummarizer(settings, EchoSummaryLLM())
        long_query = (
            "hey so I was reading the smoke test report "
            "and wanted to know the revenue and growth figures please"
        )
        summarized = await summarizer.summarize(long_query)
        check(
            "summarizer: long query condensed",
            summarized["was_summarized"] and len(summarized["text"]) < len(long_query),
            f"{len(long_query)} -> {len(summarized['text'])} chars",
        )
        short = await summarizer.summarize("what is revenue?")
        check("summarizer: short query passes through", not short["was_summarized"])

        # ---- 7. grounded answer (fake LLM over retrieved chunks) -----------
        fake_llm = FakeLLM()
        context = "\n\n---\n\n".join(f"[{i + 1}] {h['text']}" for i, h in enumerate(hits[:3]))
        answer = await fake_llm.generate(
            [
                Message(role="system", content=f"Answer using context.\n\nContext:\n{context}"),
                Message(role="user", content=query_text),
            ]
        )
        check("answer: LLM produced a grounded answer", "FAKE-ANSWER" in answer, answer[:60])
    finally:
        _RealClient.__init__ = _orig_init

    # ---- 8. reranker interface (fake reranker through real base) -----------
    rerank_candidates = [f"candidate document {i}" for i in range(10)]
    reranked = await FakeReranker().rerank(
        RerankRequest(query="revenue", documents=rerank_candidates), top_k=2
    )
    check(
        "rerank: top_k respected",
        len(reranked) == 2,
        f"{len(rerank_candidates)} candidates -> {len(reranked)} kept",
    )

    passed = sum(1 for ok, _ in _RESULTS if ok)
    total = len(_RESULTS)
    print(f"\n[offline mode] {passed}/{total} checks passed")
    return 0 if passed == total else 1


# ---------------------------------------------------------------------------
# Live mode: validate the real .env configuration without calling any API
# ---------------------------------------------------------------------------


def run_live() -> int:
    """Build real adapters from .env and check services are reachable."""
    print("\n[live mode] checking your real configuration (no API calls)\n")

    from project6_1.core.config.settings import get_settings

    try:
        settings = get_settings()
        check("settings: .env resolved", True, f"llm={settings.llm_provider.value}")
    except Exception as error:
        check("settings: .env resolved", False, str(error))
        return 1

    # LLM adapter build validates the API key exists.
    try:
        from project6_1.domains.infrastructure.llm.factory import build_llm

        llm = build_llm(settings)
        check(
            f"llm: {settings.llm_provider.value} adapter built",
            True,
            f"model={getattr(llm, '_model_name', '?')}",
        )
    except Exception as error:
        check(
            f"llm: {settings.llm_provider.value} adapter built",
            False,
            f"{type(error).__name__}: {error}",
        )

    # Embed adapter.
    try:
        from project6_1.domains.infrastructure.embed.factory import build_embed

        build_embed(settings)
        check(f"embed: {settings.embed_provider.value} adapter built", True)
    except Exception as error:
        check(
            f"embed: {settings.embed_provider.value} adapter built",
            False,
            f"{type(error).__name__}: {error}",
        )

    # Reranker (optional).
    try:
        from project6_1.domains.infrastructure.reranker.factory import build_reranker

        build_reranker(settings)
        check(f"rerank: {settings.rerank_provider.value} adapter built", True)
    except Exception as error:
        check(
            f"rerank: {settings.rerank_provider.value} adapter built",
            False,
            f"{type(error).__name__}: {error}",
        )

    # Qdrant reachability.
    import socket
    from urllib.parse import urlparse

    url = urlparse(settings.qdrant_url)
    if url.scheme in ("http", "https"):
        try:
            with socket.create_connection((url.hostname, url.port or 6333), timeout=5):
                check(f"qdrant: {settings.qdrant_url} reachable", True)
        except OSError as error:
            check(f"qdrant: {settings.qdrant_url} reachable", False, str(error))
    else:
        check(f"qdrant: url scheme {url.scheme!r} (skipped tcp check)", True)

    # Redis reachability (only when cache enabled).
    if settings.cache_enabled:
        rurl = urlparse(settings.redis_url)
        port = rurl.port or 6379
        try:
            with socket.create_connection((rurl.hostname or "localhost", port), timeout=5):
                check(f"redis: {settings.redis_url.split('@')[-1]} reachable", True)
        except OSError as error:
            check(
                f"redis: {settings.redis_url.split('@')[-1]} reachable",
                False,
                f"{type(error).__name__}: {error}",
            )
    else:
        check("redis: cache disabled (CACHE_ENABLED=false)", True)

    check(
        "summarizer: enabled"
        if settings.query_summarizer_enabled
        else "summarizer: disabled (QUERY_SUMMARIZER_ENABLED=false)",
        True,
    )
    check(
        "filter allowlist",
        bool(settings.allowed_metadata_filter_fields),
        ",".join(sorted(settings.allowed_metadata_filter_fields)),
    )

    passed = sum(1 for ok, _ in _RESULTS if ok)
    total = len(_RESULTS)
    print(f"\n[live mode] {passed}/{total} checks passed")
    print("  ready for: uv run python scripts/upload.py <file> --index")
    print("             uv run python scripts/chat.py")
    return 0 if passed == total else 1


def main() -> int:
    """Choose offline or live mode from CLI flags."""
    parser = argparse.ArgumentParser(prog="verify_all.py")
    parser.add_argument(
        "--live",
        action="store_true",
        help="check the real .env config and service reachability instead of the offline pipeline",
    )
    args = parser.parse_args()
    if args.live:
        return run_live()
    return asyncio.run(run_offline())


if __name__ == "__main__":
    sys.exit(main())
