
"""
Module: Document Splitter
Project: Enterprise AI Support Copilot

Description:
    Splits ingested LangChain Documents into smaller,
    overlapping chunks for the RAG pipeline.
"""

import logging
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Centralized application configuration
from config.settings import settings


# --------------------------------------------------
# Logging
# --------------------------------------------------

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Default splitting configuration
# --------------------------------------------------

DEFAULT_CHUNK_SIZE = settings.app.rag.chunk_size
DEFAULT_CHUNK_OVERLAP = settings.app.rag.chunk_overlap


# --------------------------------------------------
# Document splitting function
# --------------------------------------------------

def split_documents(
    documents: List[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[Document]:
    """
    Split a list of LangChain Documents into smaller chunks.

    Args:
        documents:
            List of documents returned by ingestion.

        chunk_size:
            Maximum target size of each chunk in characters.

        chunk_overlap:
            Number of overlapping characters between chunks.

    Returns:
        List of smaller LangChain Document chunks.
    """

    # Validate input documents
    if not documents:
        logger.warning("No documents provided for splitting.")
        return []

    # Validate chunk configuration
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap cannot be negative.")

    if chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be smaller than chunk_size."
        )

    logger.info(
        "Starting document splitting. Documents: %d, "
        "Chunk size: %d, Chunk overlap: %d",
        len(documents),
        chunk_size,
        chunk_overlap,
    )

    # Initialize recursive character text splitter
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""],
        add_start_index=True,
    )

    # Split documents and preserve their metadata.
    # Each chunk also receives its starting character position.
    chunks = text_splitter.split_documents(documents)

    logger.info(
        "Document splitting completed. Total chunks: %d",
        len(chunks),
    )

    return chunks
