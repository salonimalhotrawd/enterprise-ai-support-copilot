"""
Module: Embedding Generation
Project: Enterprise AI Support Copilot

Description:
    This module converts text and LangChain Documents into
    numerical vector representations (embeddings) using
    the Sentence Transformers library.

    These embeddings are used by the RAG pipeline to perform
    semantic similarity search.

Embedding Model:
    all-MiniLM-L6-v2

Embedding Dimension:
    384

Main Responsibilities:
    1. Load the embedding model.
    2. Generate embeddings for multiple text inputs.
    3. Generate embeddings from LangChain Documents.
    4. Generate embeddings for user queries.
    5. Validate embedding output.

Note:
    This module only generates embeddings.
    Storing and retrieving vectors is handled separately
    by vector_store.py and retriever.py.
"""

import logging
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer

from langchain_core.documents import Document

# --------------------------------------------------
# Logging Configuration
# --------------------------------------------------

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Embedding Model Configuration
# --------------------------------------------------

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"

DEFAULT_EMBEDDING_DIMENSION = 384


# --------------------------------------------------
# Load Embedding Model
# --------------------------------------------------


def load_embedding_model(
    model_name: str = DEFAULT_EMBEDDING_MODEL,
) -> SentenceTransformer:
    """
    Load and initialize the Sentence Transformers embedding model.

    Args:
        model_name:
            Name or local path of the Sentence Transformers model.

    Returns:
        Initialized SentenceTransformer model.

    Raises:
        ValueError:
            If the model name is empty.

        RuntimeError:
            If the embedding model cannot be loaded.

    Description:
        This function loads the embedding model into memory.
        The loaded model can then be reused to generate
        embeddings for documents and user queries.

        The model is loaded once and reused rather than
        reloaded for every embedding operation.
    """

    # Validate model name
    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError("Model name cannot be empty.")

    logger.info("Loading embedding model: %s", model_name)

    try:
        model = SentenceTransformer(model_name)

        logger.info("Embedding model loaded successfully.")

        return model

    except Exception as error:
        logger.exception("Failed to load embedding model.")

        raise RuntimeError(f"Unable to load embedding model: {model_name}") from error


# --------------------------------------------------
# Get Embedding Dimension
# --------------------------------------------------


def get_embedding_dimension(
    model: SentenceTransformer,
) -> int:
    """
    Return the output vector dimension of the embedding model.

    Args:
        model:
            Initialized SentenceTransformer model.

    Returns:
        Number of dimensions in each generated embedding.

    Description:
        Different embedding models generate vectors
        with different dimensions.

        For all-MiniLM-L6-v2, the dimension is 384.

        This value is important when configuring the
        vector database.
    """

    if model is None:
        raise ValueError("Embedding model cannot be None.")

    try:
        dimension = model.get_embedding_dimension()
    except Exception as error:
        logger.exception("Unable to read embedding dimension from model.")
        raise RuntimeError("Unable to determine embedding dimension.") from error

    if not isinstance(dimension, int) or dimension <= 0:
        raise ValueError("Unable to determine a valid embedding dimension.")

    logger.info("Embedding dimension: %d", dimension)

    return dimension


# --------------------------------------------------
# Generate Text Embeddings
# --------------------------------------------------


def generate_embeddings(
    texts: Sequence[str],
    model: SentenceTransformer,
) -> np.ndarray:
    """
    Generate numerical embeddings for multiple text inputs.

    Args:
        texts:
            A sequence of strings to convert into embeddings.

        model:
            Initialized SentenceTransformer model.

    Returns:
        NumPy array containing generated embeddings.

        Shape:
            (number_of_texts, embedding_dimension)

    Description:
        Each input text is converted into a numerical vector
        representing its semantic meaning.

        These vectors can later be stored in ChromaDB
        for semantic similarity search.

        Normalized embeddings are generated so that
        cosine similarity can be calculated efficiently.
    """

    # Validate model
    if model is None:
        raise ValueError("Embedding model cannot be None.")

    # Validate input
    if isinstance(texts, (str, bytes)):
        raise TypeError("texts must be a sequence of strings, not a single string.")

    try:
        text_list = list(texts)
    except TypeError as error:
        raise TypeError("texts must be an iterable sequence of strings.") from error

    if not text_list:
        raise ValueError("No text provided for embedding generation.")

    # Validate individual text values
    if any(not isinstance(text, str) or not text.strip() for text in text_list):
        raise ValueError("All inputs must be non-empty strings.")

    logger.info("Generating embeddings for %d text inputs.", len(text_list))

    try:
        # Convert text into numerical vectors
        embeddings = model.encode(
            text_list,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        # Ensure output is a NumPy array before validating its shape.
        embeddings = np.asarray(embeddings)

        # Validate output shape before accessing embeddings.shape[1].
        if embeddings.ndim != 2:
            raise ValueError(
                f"Expected a 2D embedding array, received {embeddings.ndim}D."
            )

        if embeddings.shape[0] != len(text_list):
            raise ValueError(
                "Number of generated embeddings does not match "
                "the number of input texts."
            )

        # Get expected dimension from the existing helper function.
        expected_dimension = get_embedding_dimension(model)
        actual_dimension = embeddings.shape[1]

        if actual_dimension != expected_dimension:
            raise ValueError(
                f"Embedding dimension mismatch. Expected "
                f"{expected_dimension}, received {actual_dimension}."
            )

        # Validate generated embeddings
        if not np.isfinite(embeddings).all():
            raise ValueError("Generated embeddings contain invalid values.")

        logger.info(
            "Embeddings generated successfully. Shape: %s",
            embeddings.shape,
        )

        return embeddings

    except Exception:
        logger.exception("Failed to generate text embeddings.")
        raise


# --------------------------------------------------
# Generate Document Embeddings
# --------------------------------------------------


def generate_document_embeddings(
    documents: Sequence[Document],
    model: SentenceTransformer,
) -> np.ndarray:
    """
    Generate embeddings for a list of LangChain Documents.

    Args:
        documents:
            List of LangChain Document objects generated
            by the ingestion and splitting modules.

        model:
            Initialized SentenceTransformer model.

    Returns:
        NumPy array containing document embeddings.

    Description:
        Extracts page_content from each LangChain Document
        and converts it into a numerical vector.

        Document metadata is not embedded. It remains
        associated with the original Document objects
        and is passed separately to the vector store.

        This function is used during the document indexing
        stage of the RAG pipeline.
    """

    if documents is None or isinstance(documents, (str, bytes)):
        raise TypeError("documents must be a sequence of LangChain Document objects.")

    document_list = list(documents)

    if not document_list:
        raise ValueError("No documents provided for embedding generation.")

    if any(not isinstance(document, Document) for document in document_list):
        raise TypeError("All items must be LangChain Document objects.")

    # Extract text from LangChain Documents.
    # The shared embedding function validates that every text is non-empty.
    texts = [document.page_content for document in document_list]

    logger.info(
        "Generating embeddings for %d document chunks.",
        len(texts),
    )

    # Generate embeddings using the common function
    return generate_embeddings(
        texts=texts,
        model=model,
    )


# --------------------------------------------------
# Generate User Query Embedding
# --------------------------------------------------


def generate_query_embedding(
    query: str,
    model: SentenceTransformer,
) -> np.ndarray:
    """
    Generate an embedding for a user's search query.

    Args:
        query:
            Question or search text entered by the employee.

        model:
            Initialized SentenceTransformer model.

    Returns:
        One-dimensional NumPy array representing the query.

    Description:
        During runtime, an employee may ask a question such as:

            "How can I reset my corporate password?"

        This function converts the question into an embedding.

        The query embedding is compared with stored document
        embeddings to identify semantically relevant chunks.

        The same embedding model must be used for document
        and query embeddings.
    """

    # Validate query
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query cannot be empty.")

    logger.info("Generating embedding for user query.")

    # Generate query embedding
    embeddings = generate_embeddings(
        texts=[query],
        model=model,
    )

    # Return the first vector rather than a 2D array
    query_embedding = embeddings[0]

    logger.info(
        "Query embedding generated. Dimension: %d",
        len(query_embedding),
    )

    return query_embedding
