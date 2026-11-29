"""Cohere embedding model adapter built on the Cohere SDK (v2 API)."""

from __future__ import annotations

from ....core.config.settings import AppSettings
from ....core.exceptions.llm import LLMError
from ...interfaces.embed.base import EmbedRequest
from ._base import BaseLangChainEmbed


class CohereEmbeddingModel(BaseLangChainEmbed):
    """Adapter that generates text embeddings using Cohere's v2 embed API.

    Uses the raw Cohere SDK instead of langchain-cohere because the
    LangChain wrapper does not expose ``output_dimension``, and Cohere's
    default dimension (2048 for embed-v5.0-fast, 1536 for embed-v4.0)
    would not match the Qdrant collection (1024 by default).
    """

    PROVIDER = "cohere"
    DEFAULT_EMBED_MODEL = "embed-v5.0-fast"

    def __init__(self, settings: AppSettings) -> None:
        super().__init__(settings)

        try:
            import cohere
        except ImportError as import_error:  # pragma: no cover
            raise LLMError(
                "cohere is not installed; run `uv sync --extra cohere`",
                provider=self.PROVIDER,
            ) from import_error

        secret = self._settings.cohere_api_key
        api_key_value = secret.get_secret_value() if secret else None
        # co_api_url default "https://api.cohere.com/v2" is exactly where the
        # SDK's v2 namespace routes (v2/embed), verified against the live API.
        self._client = cohere.Client(
            api_key=api_key_value,
            base_url=self._settings.co_api_url,
            client_name="project6-1",
        )

    def _get_configured_model_name(self) -> str:
        """Return the Cohere embedding model name from settings, or the default."""
        return self._settings.cohere_embed_models or self.DEFAULT_EMBED_MODEL

    def _get_provider_api_key(self) -> str | None:
        """Return the Cohere API key as plain text, or None if unset."""
        secret_api_key = self._settings.cohere_api_key
        return secret_api_key.get_secret_value() if secret_api_key else None

    def _generate_embedding_sync(self, request: EmbedRequest) -> list[float]:
        """Request an embedding from Cohere, sized to match the vector store."""
        try:
            response = self._client.v2.embed(
                model=self._embed_model_name,
                texts=[request["text"]],
                input_type="search_query",
                embedding_types=["float"],
                # Force the collection's dimension — never trust the model
                # default (2048/1536), it would break every Qdrant upsert.
                output_dimension=self._settings.qdrant_vector_size,
            )
            return list(response.embeddings.float[0])
        except Exception as provider_error:
            # One line — picks LLMAuthError / LLMRateLimitError / etc. automatically.
            raise LLMError.from_provider_error(
                provider_error, provider=self.PROVIDER
            ) from provider_error
