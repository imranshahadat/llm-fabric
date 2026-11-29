#!/usr/bin/env python3
"""Terminal RAG chat: ask questions about your uploaded documents.

Pipeline per question (exactly what this verifies):
  query -> [summarizer] -> embed -> [semantic cache] -> Qdrant search
        -> (optional metadata filter) -> [reranker] -> LLM answer with sources

Usage (from the project root):
    uv run python scripts/chat.py                          # interactive session
    uv run python scripts/chat.py -q "what is the revenue?"  # one-shot question

In-session commands:
    /filter source=report.pdf       only search chunks from that file
    /filter page>=3                 operator filters: eq, neq, in, nin, gt, gte, lt, lte
    /filter kind=in table,text      multi-value filter (in)
    /filter clear                   remove the filter
    /filter show                    display the active filter
    /sources on|off                 toggle printing retrieved chunk sources
    /topk 8                         change how many chunks are retrieved
    /cache on|off                   toggle semantic cache use
    /reset                          clear chat history (keeps the filter)
    /help                           show commands
    /quit                           exit
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import re
import sys
from pathlib import Path
from typing import Any

# Make src/ importable when the script is run from the project root.
_SRC: Path = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from project6_1.core.config.settings import AppSettings, get_settings  # noqa: E402
from project6_1.core.exceptions.base import APIKeyMissingError  # noqa: E402
from project6_1.core.exceptions.llm import LLMError  # noqa: E402
from project6_1.domains.interfaces.embed.base import BaseEmbed  # noqa: E402
from project6_1.domains.interfaces.llm.base import BaseLLM, Message  # noqa: E402
from project6_1.domains.interfaces.query_summarizer.base import (  # noqa: E402
    BaseQuerySummarizer,
)
from project6_1.domains.interfaces.reranker.base import BaseReranker  # noqa: E402
from project6_1.domains.interfaces.semantic_cache.base import (  # noqa: E402
    BaseSemanticCache,
)
from project6_1.domains.interfaces.vector_store.base import (  # noqa: E402
    BaseVectorStore,
    SearchQuery,
    SearchResult,
)

BANNER = r"""
┌─────────────────────────────────────────────────────────────┐
│  RAG Terminal Chat — ask anything about your documents      │
│  /help for commands · /quit to exit                         │
└─────────────────────────────────────────────────────────────┘
"""

# How many past turns the LLM sees (keep small: chunks already eat context).
_HISTORY_TURNS = 4
# Chunks fetched from Qdrant before reranking.
_FETCH_K = 20
# Chunks shown to the LLM after reranking.
_TOP_K = 4


def parse_session_filter(spec: str) -> dict[str, Any] | None:
    """Turn a `/filter` command argument into a raw filter dict (or None)."""
    if spec in ("clear", "none", "off"):
        return None
    if "=" not in spec and ">" not in spec and "<" not in spec:
        raise ValueError(f"cannot parse filter {spec!r} — use field=value or field>=3")
    m = re.match(r"^(\w+)\s*(>=|<=|!=|>|<|=)\s*(.+)$", spec.strip())
    if not m:
        raise ValueError(f"cannot parse filter {spec!r}")
    field, op, raw_value = m.group(1), m.group(2), m.group(3).strip()

    op_map = {"=": "eq", "!=": "neq", ">": "gt", ">=": "gte", "<": "lt", "<=": "lte"}
    if op == "=" and raw_value.startswith("in "):  # kind=in table,text
        values = [v.strip() for v in raw_value[3:].split(",") if v.strip()]
        return {field: {"op": "in", "value": values}}
    value: str | int | float = raw_value
    try:
        value = int(raw_value)
    except ValueError:
        with contextlib.suppress(ValueError):
            value = float(raw_value)
    return {field: {"op": op_map[op], "value": value}}


class RagChat:
    """Wires every pipeline component once, then answers questions."""

    def __init__(self) -> None:
        from project6_1.core.dependency.providers import (
            get_llm,
            get_query_summarizer,
            get_semantic_cache,
        )
        from project6_1.domains.infrastructure.embed.factory import build_embed
        from project6_1.domains.infrastructure.vector_store.factory import (
            build_vector_store,
        )

        self.settings: AppSettings = get_settings()
        self.llm: BaseLLM = get_llm()
        self.embed: BaseEmbed = build_embed(self.settings)
        self.vector_store: BaseVectorStore = build_vector_store(self.settings)
        self.summarizer: BaseQuerySummarizer = get_query_summarizer()
        self.cache: BaseSemanticCache | None = get_semantic_cache()
        self.reranker: BaseReranker | None = self._build_reranker_optional()

        self.filter: dict[str, Any] | None = None
        self.show_sources = True
        self.use_cache = self.cache is not None
        self.top_k = _TOP_K
        self.history: list[Message] = []

    def _build_reranker_optional(self) -> BaseReranker | None:
        """Build the reranker, or None when it is disabled or not installed."""
        try:
            from project6_1.domains.infrastructure.reranker.factory import build_reranker

            return build_reranker(self.settings)
        except Exception as error:
            print(f"  (reranker off: {type(error).__name__}: {error})")
            return None

    # ---- one full RAG turn --------------------------------------------------

    async def ask(self, question: str) -> str:
        """Run the complete RAG pipeline for one question and return the answer."""
        stats: list[str] = []

        # 1) optional query summarizer (falls back to original on any failure)
        effective = question
        if self.settings.query_summarizer_enabled:
            summarized = await self.summarizer.summarize(question)
            effective = summarized["text"]
            if summarized["was_summarized"]:
                stats.append(f"summary: {len(question)} -> {len(effective)} chars")

        # 2) embed the (possibly condensed) query
        query_embedding = await self.embed.generate_embedding({"text": effective})

        # 3) semantic cache — a hit skips retrieval AND the LLM entirely
        if self.use_cache and self.cache is not None:
            hit = await self.cache.lookup(query_embedding, scope="chat-cli")
            if hit is not None:
                stats.append(f"cache HIT ({hit['similarity']:.3f})")
                return self._render(hit["answer"], [], stats)

        # 4) vector search, with the session filter if one is active
        search_query: SearchQuery = {
            "query_embedding": query_embedding,
            "top_k": _FETCH_K,
            "filter": self.filter,
        }
        results = await self.vector_store.search(search_query)
        stats.append(f"search: {len(results)} hits")
        if not results:
            no_evidence_msg = (
                "You are a helpful assistant. The knowledge base has no "
                "relevant documents for this question; say so briefly."
            )
            answer = await self.llm.generate(
                [
                    Message(role="system", content=no_evidence_msg),
                    Message(role="user", content=question),
                ]
            )
            return self._render(answer, [], stats)

        # 5) optional rerank (Cohere) — keep the best top_k chunks
        if self.reranker is not None:
            try:
                reranked = await self.reranker.rerank(
                    {"query": effective, "documents": [r["text"] for r in results]},
                    top_k=self.top_k,
                )
                results = [results[r["index"]] for r in reranked if r["index"] < len(results)][
                    : self.top_k
                ]
                stats.append(f"rerank: kept {len(results)}")
            except Exception as error:
                print(f"  (rerank failed, using raw search order: {error})")
                results = results[: self.top_k]
        else:
            results = results[: self.top_k]

        # 6) answer with the LLM, grounded in the retrieved chunks
        context = "\n\n---\n\n".join(
            f"[{i + 1}] ({self._source_label(r['metadata'])})\n{r['text']}"
            for i, r in enumerate(results)
        )
        system = (
            "Answer the user's question using ONLY the context below. "
            "Cite sources like [1], [2] when you use them. If the context "
            "does not contain the answer, say so plainly.\n\n"
            f"Context:\n{context}"
        )
        messages: list[Message] = [
            Message(role="system", content=system),
            *self.history[-_HISTORY_TURNS * 2 :],
            Message(role="user", content=question),
        ]
        answer = await self.llm.generate(messages)

        # 7) store in the semantic cache for next time
        if self.use_cache and self.cache is not None:
            await self.cache.store(
                query=question,
                answer=answer,
                embedding=query_embedding,
                scope="chat-cli",
            )
            stats.append("cache: stored")

        self.history.append(Message(role="user", content=question))
        self.history.append(Message(role="assistant", content=answer))
        return self._render(answer, results, stats)

    # ---- helpers -------------------------------------------------------------

    @staticmethod
    def _source_label(metadata: dict[str, Any]) -> str:
        """Short human label for a chunk's origin, e.g. ``report.pdf p.2 table``."""
        parts = [str(metadata.get("source", "?"))]
        if metadata.get("page") is not None:
            parts.append(f"p.{metadata['page']}")
        if metadata.get("kind"):
            parts.append(str(metadata["kind"]))
        return " ".join(parts)

    def _render(
        self,
        answer: str,
        results: list[SearchResult],
        stats: list[str],
    ) -> str:
        """Assemble the final terminal output for one turn."""
        lines = [answer]
        if self.show_sources and results:
            lines.append("\n  sources:")
            for i, r in enumerate(results, 1):
                label = self._source_label(r["metadata"])
                lines.append(f"    [{i}] {label}  (score {r['score']:.3f})")
        if stats:
            lines.append(f"  pipeline: {' | '.join(stats)}")
        return "\n".join(lines)


HELP_TEXT = """commands:
  /filter source=report.pdf     filter by file
  /filter page>=3               numeric filter (eq, neq, gt, gte, lt, lte, in)
  /filter kind=in table,text    match any of these values
  /filter clear                 remove filter
  /filter show                  show active filter
  /sources on|off               toggle source display
  /topk N                       chunks passed to the LLM (default 4)
  /cache on|off                 toggle semantic cache (needs Redis)
  /reset                        clear chat history
  /quit                         exit
"""


async def run_onboard(question: str) -> None:
    """Answer a single -q question then exit."""
    chat = RagChat()
    print(await chat.ask(question))


async def run_interactive() -> None:
    """REPL loop with slash commands."""
    print(BANNER)
    chat = RagChat()
    print(
        f"  llm={chat.settings.llm_provider.value}/{chat.settings.llm_model or '(default)'}"
        f"  embed={chat.settings.embed_provider.value}"
        f"  store={chat.settings.vector_store_provider}"
        f"  rerank={'on' if chat.reranker else 'off'}"
        f"  cache={'on' if chat.cache else 'off'}"
    )
    print(f"  collection={chat.settings.qdrant_collection_name}\n")

    from project6_1.domains.interfaces.metadata_filter.base import (
        parse_filter_conditions,
    )

    while True:
        try:
            # Blocking on purpose: this is a terminal REPL, not a server.
            line = input("you> ").strip()  # noqa: ASYNC250
        except (EOFError, KeyboardInterrupt):
            print("\nbye.")
            return
        if not line:
            continue
        if line in ("/quit", "/exit", "/q"):
            print("bye.")
            return
        if line == "/help":
            print(HELP_TEXT)
            continue
        if line == "/reset":
            chat.history.clear()
            print("  history cleared.")
            continue
        if line.startswith("/sources"):
            chat.show_sources = line.split()[-1].lower() != "off"
            print(f"  sources display: {'on' if chat.show_sources else 'off'}")
            continue
        if line.startswith("/topk"):
            try:
                chat.top_k = max(1, int(line.split()[1]))
                print(f"  top_k = {chat.top_k}")
            except (IndexError, ValueError):
                print("  usage: /topk 8")
            continue
        if line.startswith("/cache"):
            if chat.cache is None:
                print("  cache disabled in .env (CACHE_ENABLED=false)")
                continue
            chat.use_cache = line.split()[-1].lower() != "off"
            print(f"  cache: {'on' if chat.use_cache else 'off'}")
            continue
        if line.startswith("/filter"):
            arg = line[len("/filter") :].strip()
            if arg in ("", "show"):
                print(f"  active filter: {chat.filter or '(none)'}")
                continue
            try:
                candidate = parse_session_filter(arg)
            except ValueError as error:
                print(f"  {error}")
                continue
            try:
                parse_filter_conditions(
                    candidate, allowed_fields=chat.settings.allowed_metadata_filter_fields
                )
            except Exception as error:
                print(f"  rejected: {error}")
                continue
            chat.filter = candidate
            print(f"  filter set: {chat.filter}")
            continue

        # a real question
        try:
            print("\n" + await chat.ask(line) + "\n")
        except (LLMError, APIKeyMissingError) as error:
            print(f"\n  pipeline error: {type(error).__name__}: {error}\n")
        except KeyboardInterrupt:
            print("\n  (interrupted)")


def main() -> int:
    """CLI entry: -q for one-shot, otherwise interactive REPL."""
    parser = argparse.ArgumentParser(prog="chat.py", description="Chat with your documents.")
    parser.add_argument("-q", "--question", help="ask one question and exit")
    args = parser.parse_args()

    try:
        if args.question:
            asyncio.run(run_onboard(args.question))
        else:
            asyncio.run(run_interactive())
    except (LLMError, APIKeyMissingError) as error:
        print(f"\n✗ cannot start: {type(error).__name__}: {error}", file=sys.stderr)
        print(
            "  Fix .env: LLM_PROVIDER + its API key, EMBED_PROVIDER + key,\n"
            "  and make sure QDRANT_URL is reachable (or run a local Qdrant).",
            file=sys.stderr,
        )
        return 1
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
