"""
Module: Vector Store
Project: Enterprise AI Support Copilot

Description:
    This module manages vector storage using ChromaDB.

    It connects the Sentence Transformers embedding model
    with ChromaDB through LangChain's Embeddings interface.

    Responsibilities:
        1. Initialize a persistent ChromaDB collection.
        2. Generate embeddings during document insertion.
        3. Store document chunks with metadata.
        4. Generate deterministic document IDs.
        5. Retrieve all stored documents for Hybrid Search.
        6. Delete documents belonging to a specific source.
        7. Replace outdated document chunks.
        8. Check the number of stored records.

    Note:
        Document ingestion and splitting are handled by
        separate RAG modules.

        Application configuration is managed centrally
        through config/settings.py.
"""

import hashlib
import logging

from pathlib import Path
from typing import List, Optional, Sequence

from sentence_transformers import SentenceTransformer

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma

from src.rag.embeddings import (
    generate_embeddings,
    generate_query_embedding,
    load_embedding_model,
)

# Centralized application configuration
from config.settings import settings

# --------------------------------------------------
# Logging Configuration
# --------------------------------------------------

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Vector Store Configuration
# --------------------------------------------------

DEFAULT_COLLECTION_NAME = settings.app.vector_store.collection_name

DEFAULT_PERSIST_DIRECTORY = settings.app.vector_store.persist_directory

DEFAULT_EMBEDDING_MODEL = settings.app.embeddings.model


# --------------------------------------------------
# Sentence Transformer Embedding Adapter
# --------------------------------------------------


class SentenceTransformerEmbeddingFunction(Embeddings):
    """
    Adapter class connecting Sentence Transformers
    with LangChain's Embeddings interface.

    LangChain Chroma expects two methods:

        1. embed_documents()
        2. embed_query()

    This adapter reuses our existing embedding model.
    """

    def __init__(self, model: SentenceTransformer):
        """Initialize the adapter with an embedding model."""

        if model is None:
            raise ValueError("Embedding model cannot be None.")

        self.model = model

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Generate document embeddings using the shared embedding module."""

        if not texts:
            return []

        embeddings = generate_embeddings(
            texts=texts,
            model=self.model,
        )

        return embeddings.tolist()

    def embed_query(self, text: str) -> List[float]:
        """Generate a query embedding using the shared embedding module."""

        embedding = generate_query_embedding(
            query=text,
            model=self.model,
        )

        return embedding.tolist()


# --------------------------------------------------
# Validate Documents
# --------------------------------------------------


def _validate_documents(
    documents: Sequence[Document],
) -> None:
    """
    Validate document objects before storing them.

    Checks:
        1. Documents are provided.
        2. Every item is a LangChain Document.
        3. Document content is a non-empty string.
        4. Metadata is a dictionary.
    """

    if documents is None or isinstance(documents, (str, bytes)):
        raise TypeError("documents must be a sequence of LangChain Document objects.")

    if not documents:
        raise ValueError("No documents provided for storage.")

    for index, document in enumerate(documents):

        if not isinstance(document, Document):
            raise TypeError(f"Item at position {index} " "is not a LangChain Document.")

        if not isinstance(document.page_content, str):
            raise TypeError(
                f"Document at position {index} " "must contain string content."
            )

        if not document.page_content.strip():
            raise ValueError(f"Document at position {index} has empty content.")

        if not isinstance(document.metadata, dict):
            raise TypeError(f"Document at position {index} has invalid metadata.")


# --------------------------------------------------
# Generate Deterministic Document IDs
# --------------------------------------------------


def _generate_document_ids(
    documents: Sequence[Document],
) -> List[str]:
    """
    Generate deterministic IDs for document chunks.

    IDs are generated using:
        1. Document source.
        2. Document location metadata.
        3. Document content.

    Identical chunks from the same source and location
    receive identical IDs.
    """

    document_ids = []

    for document in documents:

        source = str(document.metadata.get("source", "unknown"))

        # Capture metadata identifying document location.
        location_metadata = {
            key: document.metadata[key]
            for key in (
                "page",
                "page_number",
                "sheet_name",
                "row",
                "row_number",
                "slide_number",
                "start_index",
            )
            if key in document.metadata
        }

        unique_content = f"{source}|{location_metadata}|{document.page_content}"

        document_hash = hashlib.sha256(unique_content.encode("utf-8")).hexdigest()

        document_ids.append(document_hash)

    # Ensure IDs are unique within this batch.
    if len(document_ids) != len(set(document_ids)):
        raise ValueError(
            "Duplicate document IDs generated. "
            "Check source and document location metadata."
        )

    return document_ids


# --------------------------------------------------
# Initialize ChromaDB Vector Store
# --------------------------------------------------


def initialize_vector_store(
    embedding_model: SentenceTransformer,
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """
    Initialize or load a persistent ChromaDB collection.

    Creates the persistence directory if necessary.
    Opens an existing collection if it already exists.
    """

    if embedding_model is None:
        raise ValueError("Embedding model cannot be None.")

    if not isinstance(collection_name, str) or not collection_name.strip():
        raise ValueError("Collection name cannot be empty.")

    if (
        not isinstance(persist_directory, (str, Path))
        or not str(persist_directory).strip()
    ):
        raise ValueError("Persistence directory cannot be empty.")

    # Create persistence directory if it does not exist.
    storage_path = Path(persist_directory).expanduser()

    storage_path.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Wrap Sentence Transformer model for LangChain.
    embedding_function = SentenceTransformerEmbeddingFunction(model=embedding_model)

    logger.info(
        "Initializing ChromaDB collection: %s",
        collection_name,
    )

    # Create or open persistent ChromaDB collection.
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embedding_function,
        persist_directory=str(storage_path),
    )

    logger.info(
        "ChromaDB initialized successfully at: %s",
        storage_path.resolve(),
    )

    return vector_store


# --------------------------------------------------
# Add Documents to ChromaDB
# --------------------------------------------------


def add_documents_to_vector_store(
    vector_store: Chroma,
    documents: List[Document],
) -> List[str]:
    """
    Add document chunks to an existing ChromaDB collection.

    Stores:
        1. Original document text.
        2. Generated embeddings.
        3. Associated document metadata.

    Deterministic IDs are used to make repeated insertion
    of the same chunks idempotent at the ID level.
    """

    if vector_store is None:
        raise ValueError("Vector store cannot be None.")

    _validate_documents(documents)

    # Generate deterministic document IDs.
    document_ids = _generate_document_ids(documents)

    logger.info(
        "Adding %d document chunks to ChromaDB.",
        len(documents),
    )

    # Chroma integration generates embeddings internally.
    vector_store.add_documents(
        documents=list(documents),
        ids=document_ids,
    )

    logger.info(
        "Successfully added %d document chunks.",
        len(documents),
    )

    return document_ids


# --------------------------------------------------
# Retrieve All Stored Documents
# --------------------------------------------------


def get_all_stored_documents(
    vector_store: Chroma,
) -> List[Document]:
    """
    Retrieve all stored documents from ChromaDB.

    Used to build the BM25 keyword index
    for Hybrid Search.

    Note:
        This implementation loads the complete collection
        into memory. Suitable for our capstone knowledge base.
    """

    if vector_store is None:
        raise ValueError("Vector store cannot be None.")

    stored_data = vector_store.get(include=["documents", "metadatas"])

    contents = stored_data.get("documents") or []
    metadatas = stored_data.get("metadatas") or []

    documents = []

    for content, metadata in zip(contents, metadatas):

        if not content:
            continue

        documents.append(
            Document(
                page_content=content,
                metadata=metadata or {},
            )
        )

    logger.info(
        "Retrieved %d documents from ChromaDB.",
        len(documents),
    )

    return documents


# --------------------------------------------------
# Delete Documents by Source
# --------------------------------------------------


def delete_documents_by_source(
    vector_store: Chroma,
    source: str,
) -> int:
    """
    Delete all document chunks belonging to one source.

    Example:
        Delete all chunks belonging to a specific
        PDF, TXT file or URL.

    Returns:
        Number of deleted records.
    """

    if vector_store is None:
        raise ValueError("Vector store cannot be None.")

    if not isinstance(source, str) or not source.strip():
        raise ValueError("Source cannot be empty.")

    # Find existing records belonging to the source.
    existing_records = vector_store.get(
        where={"source": source},
        include=["metadatas"],
    )

    existing_ids = existing_records.get("ids") or []

    if not existing_ids:
        logger.info(
            "No existing records found for source: %s",
            source,
        )
        return 0

    # Delete only matching records.
    vector_store.delete(ids=existing_ids)

    logger.info(
        "Deleted %d records for source: %s",
        len(existing_ids),
        source,
    )

    return len(existing_ids)


# --------------------------------------------------
# Replace Documents Belonging to a Source
# --------------------------------------------------


def replace_documents_by_source(
    vector_store: Chroma,
    source: str,
    documents: List[Document],
) -> List[str]:
    """
    Replace all chunks belonging to a source.

    Used when an existing knowledge-base document
    has been updated.

    All incoming documents must belong to the
    specified source.

    Important:
        This is a delete-then-insert operation,
        not an atomic database transaction.
    """

    if vector_store is None:
        raise ValueError("Vector store cannot be None.")

    if not isinstance(source, str) or not source.strip():
        raise ValueError("Source cannot be empty.")

    _validate_documents(documents)

    # Verify that all incoming documents belong to this source.
    for document in documents:

        document_source = str(document.metadata.get("source", ""))

        if document_source != source:
            raise ValueError("All documents must belong to the specified source.")

    # Generate IDs before deleting existing records.
    document_ids = _generate_document_ids(documents)

    # Validate embedding generation before deleting old data.
    embedding_function = vector_store.embeddings

    if embedding_function is None:
        raise ValueError("Vector store embedding function is missing.")

    embedding_function.embed_documents(
        [document.page_content for document in documents]
    )

    # Delete old chunks belonging to this source.
    deleted_count = delete_documents_by_source(
        vector_store=vector_store,
        source=source,
    )

    logger.info(
        "Replacing %d old records for source: %s",
        deleted_count,
        source,
    )

    # Insert updated document chunks.
    vector_store.add_documents(
        documents=list(documents),
        ids=document_ids,
    )

    logger.info(
        "Successfully indexed %d updated chunks for source: %s",
        len(documents),
        source,
    )

    return document_ids


# --------------------------------------------------
# Create Complete Vector Store
# --------------------------------------------------


def create_vector_store(
    documents: List[Document],
    embedding_model: Optional[SentenceTransformer] = None,
    persist_directory: str = DEFAULT_PERSIST_DIRECTORY,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """
    Create or load ChromaDB and store document chunks.

    Workflow:
        1. Validate document input.
        2. Load the embedding model if necessary.
        3. Initialize ChromaDB.
        4. Add document chunks.
        5. Return the vector store.
    """

    _validate_documents(documents)

    # Load default embedding model when not supplied.
    if embedding_model is None:

        logger.info("Loading default embedding model.")

        embedding_model = load_embedding_model(model_name=DEFAULT_EMBEDDING_MODEL)

    # Initialize ChromaDB.
    vector_store = initialize_vector_store(
        embedding_model=embedding_model,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )

    # Add document chunks.
    add_documents_to_vector_store(
        vector_store=vector_store,
        documents=documents,
    )

    logger.info("Vector store creation completed successfully.")

    return vector_store


# --------------------------------------------------
# Get Collection Count
# --------------------------------------------------


def get_collection_count(
    vector_store: Chroma,
) -> int:
    """
    Return the number of records stored in ChromaDB.

    Used to verify successful document insertion.
    """

    if vector_store is None:
        raise ValueError("Vector store cannot be None.")

    count = vector_store._collection.count()

    logger.info(
        "Total records in ChromaDB collection: %d",
        count,
    )

    return count
