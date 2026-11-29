"""Vercel AI Gateway embedding adapter — OpenAI-compatible gateway built on LangChain."""

from __future__ import annotations

from ....core.config.settings import AppSettings
from ....core.exceptions.llm import LLMError
from ...interfaces.embed.base import EmbedRequest
from ._base import BaseLangChainEmbed


class VercelEmbeddingModel(BaseLangChainEmbed):
    """Adapter that generates text embeddings through the Vercel AI Gateway.

    The gateway speaks the OpenAI embeddings API, so this reuses
    ``langchain_openai.OpenAIEmbeddings`` pointed at the gateway base URL,
    exactly like the OpenRouter embed adapter.
    """

    PROVIDER = "vercel"
    DEFAULT_EMBED_MODEL = "cohere/embed-v5.0-pro"

    def __init__(self, settings: AppSettings) -> None:
        super().__init__(settings)

        try:
            from langchain_openai import OpenAIEmbeddings
        except ImportError as import_error:  # pragma: no cover
            raise LLMError(
                "langchain-openai is not installed; run `uv sync --extra vercel_ai`",
                provider=self.PROVIDER,
            ) from import_error

        # Pass the SecretStr straight through — OpenAIEmbeddings.api_key wants SecretStr.
        self._client = OpenAIEmbeddings(
            model=self._embed_model_name,
            api_key=self._settings.vercel_api_key,
            base_url=self._settings.vercel_base_url,
            dimensions=self._settings.qdrant_vector_size,
            # The gateway docs recommend identifying your app.
            default_headers={"X-Title": "project6-1"},
        )

    def _get_configured_model_name(self) -> str:
        """Return the Vercel embedding model name from settings, or the default."""
        return self._settings.vercel_embedding_model or self.DEFAULT_EMBED_MODEL

    def _get_provider_api_key(self) -> str | None:
        """Return the Vercel API key as plain text, or None if unset."""
        secret_api_key = self._settings.vercel_api_key
        return secret_api_key.get_secret_value() if secret_api_key else None

    def _generate_embedding_sync(self, request: EmbedRequest) -> list[float]:
        """Request an embedding vector from the Vercel gateway and return it."""
        try:
            return self._client.embed_query(request["text"])
        except Exception as provider_error:
            # One line — picks LLMAuthError / LLMRateLimitError / etc. automatically.
            raise LLMError.from_provider_error(
                provider_error, provider=self.PROVIDER
            ) from provider_error
