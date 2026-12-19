"""
Knowledge Base Ingestion Script.

Project: Enterprise AI Support Copilot

Responsibilities:
1. Load IT support documents.
2. Split documents into smaller chunks.
3. Load the configured embedding model.
4. Initialize the ChromaDB vector store.
5. Replace existing chunks for each source.
6. Verify the final collection count.

Run from the project root:
    python -m scripts.ingest_knowledge_base
"""

import logging
from collections import defaultdict
from pathlib import Path

from config.settings import settings

from src.rag.ingestion import load_documents
from src.rag.splitter import split_documents
from src.rag.embeddings import load_embedding_model

from src.rag.vector_store import (
    initialize_vector_store,
    replace_documents_by_source,
    get_collection_count,
)

# ==================================================
# 1. PATH CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "data" / "knowledge_base"


# ==================================================
# 2. LOGGING CONFIGURATION
# ==================================================

logging.basicConfig(
    level=settings.app.application.log_level,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ==================================================
# 3. MAIN INGESTION PIPELINE
# ==================================================


def ingest_knowledge_base():

    logger.info("Starting knowledge-base ingestion.")

    # Step 1: Validate knowledge-base directory.
    if not KNOWLEDGE_BASE_DIR.exists():
        raise FileNotFoundError(
            f"Knowledge-base directory not found: {KNOWLEDGE_BASE_DIR}"
        )

    # Step 2: Load source documents.
    documents = load_documents(
        sources=KNOWLEDGE_BASE_DIR,
        recursive=True,
        strict=True,
    )

    if not documents:
        raise ValueError(
            "No documents were loaded. "
            "Please add supported documents to data/knowledge_base."
        )

    logger.info("Loaded %d document(s).", len(documents))

    # Step 3: Split documents into chunks.
    chunks = split_documents(
        documents=documents,
        chunk_size=settings.app.rag.chunk_size,
        chunk_overlap=settings.app.rag.chunk_overlap,
    )

    if not chunks:
        raise ValueError("Document splitting produced no chunks.")

    logger.info("Generated %d document chunks.", len(chunks))

    # Step 4: Load the configured embedding model.
    embedding_model = load_embedding_model(model_name=settings.app.embeddings.model)

    # Step 5: Initialize ChromaDB.
    persist_directory = Path(settings.app.vector_store.persist_directory)

    if not persist_directory.is_absolute():
        persist_directory = PROJECT_ROOT / persist_directory

    vector_store = initialize_vector_store(
        embedding_model=embedding_model,
        persist_directory=str(persist_directory),
        collection_name=settings.app.vector_store.collection_name,
    )

    # Step 6: Group chunks by original source.
    chunks_by_source = defaultdict(list)

    for chunk in chunks:
        source = chunk.metadata.get("source")

        if not source:
            raise ValueError("A document chunk is missing its source metadata.")

        chunks_by_source[str(source)].append(chunk)

    # Step 7: Replace existing chunks for each source.
    total_indexed = 0

    for source, source_chunks in chunks_by_source.items():

        indexed_ids = replace_documents_by_source(
            vector_store=vector_store,
            source=source,
            documents=source_chunks,
        )

        total_indexed += len(indexed_ids)

        logger.info(
            "Indexed %d chunks for source: %s",
            len(indexed_ids),
            Path(source).name,
        )

    # Step 8: Verify ChromaDB collection.
    collection_count = get_collection_count(vector_store=vector_store)

    if collection_count == 0:
        raise RuntimeError("Ingestion completed but the ChromaDB collection is empty.")

    logger.info("Knowledge-base ingestion completed successfully.")
    logger.info("Source documents loaded: %d", len(documents))
    logger.info("Chunks processed: %d", total_indexed)
    logger.info("Total ChromaDB records: %d", collection_count)

    print("\n" + "=" * 55)
    print("KNOWLEDGE BASE INGESTION COMPLETED")
    print("=" * 55)
    print(f"Documents loaded : {len(documents)}")
    print(f"Chunks indexed   : {total_indexed}")
    print(f"ChromaDB records : {collection_count}")
    print(f"Collection       : {settings.app.vector_store.collection_name}")
    print("=" * 55)


# ==================================================
# 4. SCRIPT ENTRY POINT
# ==================================================

if __name__ == "__main__":

    try:
        ingest_knowledge_base()

    except Exception:
        logger.exception("Knowledge-base ingestion failed.")
        raise
