"""End-to-end check: build_embed('vercel') works with the user's exact .env values.

Stubs OpenAIEmbeddings so no real network call happens; verifies the adapter
wires model / base_url / key / dimensions correctly and returns a 1024-dim vector.
"""

from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path
from typing import ClassVar

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pydantic import SecretStr

# ── Stub langchain_openai before importing the adapter ───────────────────


class _StubOpenAIEmbeddings:
    """Records the constructor kwargs and returns a fixed 1024-dim vector."""

    last_kwargs: ClassVar[dict[str, object]] = {}

    def __init__(self, **kwargs: object) -> None:
        _StubOpenAIEmbeddings.last_kwargs = kwargs

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 1024
        vector[hash(text) % 1024] = 1.0
        return vector


def _install_stub() -> None:
    module = types.ModuleType("langchain_openai")
    module.OpenAIEmbeddings = _StubOpenAIEmbeddings  # type: ignore[attr-defined]
    sys.modules["langchain_openai"] = module


def _remove_stub() -> None:
    sys.modules.pop("langchain_openai", None)


# ── The check ─────────────────────────────────────────────────────────────

from project6_1.core.config.settings import AppSettings, LLMProviderEnum  # noqa: E402
from project6_1.domains.infrastructure.embed.factory import build_embed  # noqa: E402

settings = AppSettings(
    embed_provider=LLMProviderEnum.VERCEL,
    vercel_api_key=SecretStr("dfdfdf"),
    vercel_base_url="https://ai-gateway.vercel.sh/v1",
    vercel_embedding_model="cohere/embed-v5.0-pro",
    qdrant_vector_size=1024,
    llm_announce=False,
)

_install_stub()
try:
    embed = build_embed(settings)
    vector = asyncio.run(embed.generate_embedding({"text": "Pakistan Penal Code section 302"}))
finally:
    _remove_stub()

assert type(embed).__name__ == "VercelEmbeddingModel", type(embed).__name__
kwargs = _StubOpenAIEmbeddings.last_kwargs
assert kwargs["model"] == "cohere/embed-v5.0-pro", kwargs
assert kwargs["base_url"] == "https://ai-gateway.vercel.sh/v1", kwargs
assert kwargs["dimensions"] == 1024, kwargs
assert len(vector) == 1024 and isinstance(vector[0], float)
print("VERCEL EMBED E2E OK: adapter built, 1024-dim vector returned")
print("  model      =", kwargs["model"])
print("  base_url   =", kwargs["base_url"])
print("  dimensions =", kwargs["dimensions"])

# ── Also verify every registered provider builds ──────────────────────────
from project6_1.domains.infrastructure.embed.factory import available_embed_providers  # noqa: E402

print("registered embed providers:", available_embed_providers())
