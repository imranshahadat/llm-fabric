#!/usr/bin/env python3
"""Terminal upload script: stage + parse + (optionally) embed & index documents.

Usage (from the project root):
    uv run python scripts/upload.py <path>              # upload only (stage+load+split)
    uv run python scripts/upload.py <path> --index      # full pipeline: upload -> load -> split -> embed -> Qdrant
    uv run python scripts/upload.py --list              # show already staged files
    uv run python scripts/upload.py --supported         # show supported file types

<path> can be a file, a directory (walked recursively), or an http(s):// URL.

Examples:
    uv run python scripts/upload.py ./mydoc.pdf
    uv run python scripts/upload.py ./docs/ --index
    uv run python scripts/upload.py "https://example.com/report.pdf" --index
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from pathlib import Path

# Make src/ importable when the script is run from the project root.
_SRC: Path = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from project6_1.core.config.settings import AppSettings, get_settings  # noqa: E402
from project6_1.core.exceptions.ingestion import IngestionError  # noqa: E402
from project6_1.domains.infrastructure.ingestion.factory import (  # noqa: E402
    available_loaders,
)
from project6_1.domains.infrastructure.ingestion.service import (  # noqa: E402
    IngestionService,
)
from project6_1.domains.interfaces.ingestion.base import Chunk  # noqa: E402
from project6_1.domains.interfaces.vector_store.base import VectorDocument  # noqa: E402

# Chunks embedded per vector-store upsert round (mirrors the service default).
_INDEX_BATCH_SIZE = 16


def human_size(num_bytes: int) -> str:
    """Return a human-readable size like ``4.2 MB``."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GB"


def list_staged(settings: AppSettings) -> int:
    """Print every file already sitting in the upload directory."""
    upload_dir = Path(settings.ingest_upload_dir).resolve()
    if not upload_dir.exists():
        print(f"Upload directory {upload_dir} does not exist yet — nothing staged.")
        return 0

    supported = set(available_loaders())
    files = sorted(p for p in upload_dir.rglob("*") if p.is_file())
    if not files:
        print(f"Upload directory {upload_dir} is empty.")
        return 0

    print(f"Staged files in {upload_dir}:")
    total = 0
    for path in files:
        size = path.stat().st_size
        total += size
        flag = "" if path.suffix.lstrip(".").lower() in supported else "  (no loader)"
        print(f"  {path.name:<40} {human_size(size):>10}{flag}")
    print(f"  {'TOTAL':<40} {human_size(total):>10}  ({len(files)} files)")
    return 0


async def _index_chunks(chunks: list[Chunk], settings: AppSettings) -> None:
    """Embed chunks and upsert them into the vector store, batch by batch.

    Uses the public factories (``build_embed`` / ``build_vector_store``)
    so no service internals are touched. Chunk ids are 32-char hex
    strings; Qdrant point ids must be UUIDs, hence the conversion.
    """
    from project6_1.domains.infrastructure.embed.factory import build_embed
    from project6_1.domains.infrastructure.vector_store.factory import build_vector_store

    embed = build_embed(settings)
    vector_store = build_vector_store(settings)

    total = len(chunks)
    for start in range(0, total, _INDEX_BATCH_SIZE):
        batch = chunks[start : start + _INDEX_BATCH_SIZE]
        vector_documents: list[VectorDocument] = []
        for chunk in batch:
            embedding = await embed.generate_embedding({"text": chunk["text"]})
            vector_documents.append(
                VectorDocument(
                    id=str(uuid.UUID(hex=chunk["id"])),
                    text=chunk["text"],
                    embedding=embedding,
                    metadata=chunk["metadata"],
                )
            )
        await vector_store.upsert(vector_documents)
        print(f"    indexed {min(start + _INDEX_BATCH_SIZE, total)}/{total} chunks")


def main() -> int:
    """Parse CLI args, run the requested ingestion stages, print a report."""
    parser = argparse.ArgumentParser(
        prog="upload.py",
        description="Upload documents into the RAG pipeline from the terminal.",
    )
    parser.add_argument("source", nargs="?", help="file, directory, or http(s):// URL")
    parser.add_argument(
        "--index",
        action="store_true",
        help="also embed chunks and upsert them into the vector store",
    )
    parser.add_argument("--list", action="store_true", help="list staged files and exit")
    parser.add_argument(
        "--supported", action="store_true", help="print supported file types and exit"
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="print the first chunk of each document after parsing",
    )
    args = parser.parse_args()

    if args.supported:
        print("Supported file types:", ", ".join(available_loaders()))
        return 0

    settings = get_settings()
    service = IngestionService(settings)

    if args.list:
        return list_staged(settings)

    if not args.source:
        parser.print_help()
        return 2

    # ---- upload -> load -> split ------------------------------------------
    print(f"Uploading: {args.source}")
    try:
        result = service.ingest(args.source)
    except IngestionError as error:
        print(f"\n✗ Upload failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1

    print(f"\n  staged     {len(result['files'])} file(s)")
    for file in result["files"]:
        print(f"    - {file['filename']} ({file['file_type']}, {human_size(file['size_bytes'])})")

    kinds: dict[str, int] = {}
    for doc in result["documents"]:
        kind = str(doc["metadata"].get("kind", "?"))
        kinds[kind] = kinds.get(kind, 0) + 1
    print(f"  parsed     {len(result['documents'])} document(s)  {dict(sorted(kinds.items()))}")
    print(
        f"  chunks     {len(result['chunks'])}"
        f" (chunk_size={settings.ingest_chunk_size},"
        f" overlap={settings.ingest_chunk_overlap})"
    )
    for warning in result["warnings"]:
        print(f"  warning:   {warning}")

    if args.preview and result["chunks"]:
        preview = result["chunks"][0]
        source_name = str(preview["metadata"].get("source", "?"))
        print(f"\n  first chunk preview ({source_name}):")
        text = preview["text"]
        print("    " + text[:400].replace("\n", "\n    ") + ("…" if len(text) > 400 else ""))

    if not args.index:
        print("\n✓ Upload complete (stage + parse + split only).")
        print("  Re-run with --index to embed and store chunks in the vector store.")
        return 0

    # ---- embed -> index (async) -------------------------------------------
    print("\nEmbedding chunks and upserting into the vector store …")
    try:
        asyncio.run(_index_chunks(result["chunks"], settings))
    except Exception as error:
        print(f"\n✗ Indexing failed: {type(error).__name__}: {error}", file=sys.stderr)
        print(
            "  Check your .env: EMBED_PROVIDER / GEMINI_API_KEY and "
            "VECTOR_STORE_PROVIDER / QDRANT_URL must be reachable.",
            file=sys.stderr,
        )
        return 1

    print(f"\n✓ Indexing complete — {len(result['chunks'])} chunk(s) are now searchable.")
    print("  Chat with it:  uv run python scripts/chat.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
