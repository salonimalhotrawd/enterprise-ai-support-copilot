"""
Module: Document Retrieval
Project: Enterprise AI Support Copilot

Responsibilities:
    1. Support semantic retrieval using ChromaDB.
    2. Support similarity score threshold retrieval.
    3. Support keyword retrieval using BM25.
    4. Support Hybrid Search using Reciprocal Rank Fusion (RRF).
    5. Validate retrieval configuration and user queries.
    6. Handle empty retrieval results safely.

Note:
    LLM response generation and fallback handling
    are managed by the orchestration layer.
"""

import logging
import math
import re
import json

from typing import Any, Dict, List, Optional, Tuple

from rank_bm25 import BM25Okapi

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore, VectorStoreRetriever

from src.rag.vector_store import get_all_stored_documents

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Supported Retrieval Strategies
# --------------------------------------------------

SUPPORTED_RETRIEVER_TYPES = {
    "similarity",
    "similarity_score_threshold",
    "hybrid",
}


# --------------------------------------------------
# Text Tokenization for BM25
# --------------------------------------------------


def tokenize_text(text: str) -> List[str]:
    """
    Convert text into lowercase word tokens.

    Example:
        "Reset Corporate Password!"
        becomes
        ["reset", "corporate", "password"]
    """

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    return re.findall(r"\b\w+\b", text.lower())


# --------------------------------------------------
# Hybrid Retriever
# --------------------------------------------------


class HybridRetriever:
    """
    Combines semantic search and BM25 keyword search.

    Workflow:
        1. Search ChromaDB using semantic similarity.
        2. Search stored documents using BM25.
        3. Filter weak semantic and keyword matches using configured cutoffs.
        4. Combine accepted result lists using RRF.
        5. Return the top-ranked documents.
    """

    def __init__(
        self,
        vector_store: VectorStore,
        documents: List[Document],
        top_k: int = 3,
        candidate_k: int = 10,
        rrf_k: int = 60,
        semantic_weight: float = 1.0,
        bm25_weight: float = 1.0,
        max_semantic_distance: float = 0.90,
        min_bm25_score: float = 3.0,
    ):
        if vector_store is None:
            raise ValueError("Vector store cannot be None.")

        if not documents:
            raise ValueError("Cannot initialize Hybrid Retriever without documents.")

        self.vector_store = vector_store
        self.documents = documents

        self.top_k = top_k
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

        self.semantic_weight = semantic_weight
        self.bm25_weight = bm25_weight
        self.max_semantic_distance = max_semantic_distance
        self.min_bm25_score = min_bm25_score

        # Build BM25 index once during initialization.
        tokenized_documents = [
            tokenize_text(document.page_content) for document in documents
        ]

        self.bm25 = BM25Okapi(tokenized_documents)

        logger.info(
            "Hybrid Retriever initialized | documents=%s | top_k=%s",
            len(documents),
            top_k,
        )

    def _document_key(self, document: Document) -> str:
        """
        Generate a stable key to identify duplicate documents.

        Source and content together distinguish chunks
        belonging to different knowledge-base files.
        """

        identity = {
            "source": document.metadata.get("source"),
            "content": document.page_content,
        }

        return json.dumps(identity, sort_keys=True, default=str)

    def _semantic_search(self, query: str) -> List[Document]:
        """Retrieve semantic candidates and reject distant matches.

        Chroma returns raw distance values here (lower is closer). These
        are not probabilities or normalized relevance scores.
        """

        scored_results = self.vector_store.similarity_search_with_score(
            query,
            k=self.candidate_k,
        )

        accepted_results = [
            (document, float(distance))
            for document, distance in scored_results
            if math.isfinite(float(distance))
            and float(distance) <= self.max_semantic_distance
        ]

        logger.info(
            "Semantic filtering | candidates=%s | accepted=%s | max_distance=%s",
            len(scored_results),
            len(accepted_results),
            self.max_semantic_distance,
        )

        return [document for document, _ in accepted_results]

    def _keyword_search(self, query: str) -> List[Document]:
        """Retrieve BM25 candidates and reject weak keyword matches."""

        query_tokens = tokenize_text(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        # Keep only documents whose BM25 score meets the configured cutoff.
        ranked_indexes = [
            index
            for index in sorted(
                range(len(scores)),
                key=lambda item: scores[item],
                reverse=True,
            )
            if math.isfinite(float(scores[index]))
            and float(scores[index]) >= self.min_bm25_score
        ]

        logger.info(
            "BM25 filtering | candidates=%s | accepted=%s | min_score=%s",
            len(scores),
            min(len(ranked_indexes), self.candidate_k),
            self.min_bm25_score,
        )

        return [
            self.documents[index]
            for index in ranked_indexes[: self.candidate_k]
        ]

    def _reciprocal_rank_fusion(
        self,
        semantic_results: List[Document],
        keyword_results: List[Document],
    ) -> List[Document]:
        """
        Combine ranked results using Reciprocal Rank Fusion.

        RRF formula:

            Score(document) =
                semantic_weight / (rrf_k + semantic_rank)
                +
                bm25_weight / (rrf_k + keyword_rank)

        Ranks start at 1.
        """

        fused_scores: Dict[str, float] = {}
        document_lookup: Dict[str, Document] = {}

        ranked_lists: List[Tuple[List[Document], float]] = [
            (semantic_results, self.semantic_weight),
            (keyword_results, self.bm25_weight),
        ]

        for documents, weight in ranked_lists:

            for rank, document in enumerate(documents, start=1):

                document_key = self._document_key(document)

                # Store the document once.
                document_lookup[document_key] = document

                # Calculate the RRF contribution.
                rrf_score = weight / (self.rrf_k + rank)

                fused_scores[document_key] = (
                    fused_scores.get(document_key, 0.0) + rrf_score
                )

        # Sort documents using their combined RRF scores.
        ranked_keys = sorted(
            fused_scores,
            key=lambda key: fused_scores[key],
            reverse=True,
        )

        return [document_lookup[key] for key in ranked_keys[: self.top_k]]

    def invoke(self, query: str) -> List[Document]:
        """
        Execute complete Hybrid Search.

        This invoke() method keeps the same calling style
        as a standard LangChain retriever.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query must be a non-empty string.")

        clean_query = query.strip()

        logger.info("Starting Hybrid Search.")

        # Step 1: Semantic retrieval.
        semantic_results = self._semantic_search(clean_query)

        logger.info(
            "Semantic candidates retrieved: %s",
            len(semantic_results),
        )

        # Step 2: BM25 keyword retrieval.
        keyword_results = self._keyword_search(clean_query)

        logger.info(
            "BM25 candidates retrieved: %s",
            len(keyword_results),
        )

        # Step 3: Combine results using RRF.
        hybrid_results = self._reciprocal_rank_fusion(
            semantic_results=semantic_results,
            keyword_results=keyword_results,
        )

        logger.info(
            "Hybrid Search completed | final_results=%s",
            len(hybrid_results),
        )

        return hybrid_results


# --------------------------------------------------
# Configuration Validation
# --------------------------------------------------


def _validate_positive_integer(value: Any, field_name: str) -> None:
    """Validate that a configuration value is a positive integer."""

    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")


def _validate_weight(value: Any, field_name: str) -> None:
    """Validate that a retrieval weight is finite and non-negative."""

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{field_name} must be a finite, non-negative number.")


# --------------------------------------------------
# Create Retriever
# --------------------------------------------------


def create_retriever(
    vector_store: VectorStore,
    retriever_config: dict,
) -> Any:
    """
    Create a configured document retriever.

    Supported types:
        1. similarity
        2. similarity_score_threshold
        3. hybrid

    For hybrid retrieval, the complete ChromaDB collection
    is loaded to build the BM25 index.
    """

    # Validate vector store.
    if vector_store is None:
        raise ValueError("Vector store cannot be None.")

    # Validate configuration.
    if not isinstance(retriever_config, dict):
        raise TypeError("Retriever configuration must be a dictionary.")

    # Read configuration.
    retriever_type = retriever_config.get("type", "similarity")

    top_k = retriever_config.get("top_k", 3)

    # Validate retrieval type.
    if retriever_type not in SUPPORTED_RETRIEVER_TYPES:
        raise ValueError(
            f"Unsupported retriever type: {retriever_type}. "
            f"Supported types: {SUPPORTED_RETRIEVER_TYPES}"
        )

    _validate_positive_integer(top_k, "top_k")

    # ----------------------------------------------
    # Hybrid Retrieval
    # ----------------------------------------------

    if retriever_type == "hybrid":

        candidate_k = retriever_config.get("candidate_k", 10)
        rrf_k = retriever_config.get("rrf_k", 60)

        semantic_weight = retriever_config.get("semantic_weight", 1.0)

        bm25_weight = retriever_config.get("bm25_weight", 1.0)
        max_semantic_distance = retriever_config.get("max_semantic_distance", 0.90)
        min_bm25_score = retriever_config.get("min_bm25_score", 3.0)

        _validate_positive_integer(candidate_k, "candidate_k")
        _validate_positive_integer(rrf_k, "rrf_k")

        _validate_weight(semantic_weight, "semantic_weight")
        _validate_weight(bm25_weight, "bm25_weight")
        _validate_weight(max_semantic_distance, "max_semantic_distance")
        _validate_weight(min_bm25_score, "min_bm25_score")

        if max_semantic_distance <= 0:
            raise ValueError("max_semantic_distance must be greater than zero.")

        if semantic_weight == 0 and bm25_weight == 0:
            raise ValueError("At least one retrieval weight must be greater than zero.")

        # Load all documents stored in ChromaDB.
        stored_documents = get_all_stored_documents(vector_store=vector_store)

        if not stored_documents:
            raise ValueError(
                "No documents found in ChromaDB. "
                "Please ingest documents before creating Hybrid Retriever."
            )

        logger.info(
            "Creating Hybrid Retriever | top_k=%s | candidate_k=%s",
            top_k,
            candidate_k,
        )

        return HybridRetriever(
            vector_store=vector_store,
            documents=stored_documents,
            top_k=top_k,
            candidate_k=candidate_k,
            rrf_k=rrf_k,
            semantic_weight=float(semantic_weight),
            bm25_weight=float(bm25_weight),
            max_semantic_distance=float(max_semantic_distance),
            min_bm25_score=float(min_bm25_score),
        )

    # ----------------------------------------------
    # Existing Semantic Retrieval
    # ----------------------------------------------

    score_threshold = retriever_config.get("score_threshold", 0.65)

    if (
        isinstance(score_threshold, bool)
        or not isinstance(score_threshold, (int, float))
        or not math.isfinite(score_threshold)
        or not 0 <= score_threshold <= 1
    ):
        raise ValueError("score_threshold must be a finite number between 0 and 1.")

    search_kwargs: Dict[str, Any] = {"k": top_k}

    if retriever_type == "similarity_score_threshold":
        search_kwargs["score_threshold"] = float(score_threshold)

    logger.info(
        "Creating retriever | type=%s | top_k=%s",
        retriever_type,
        top_k,
    )

    retriever = vector_store.as_retriever(
        search_type=retriever_type,
        search_kwargs=search_kwargs,
    )

    logger.info("Retriever created successfully.")

    return retriever


# --------------------------------------------------
# Retrieve Documents
# --------------------------------------------------


def retrieve_documents(
    retriever: Any,
    query: str,
) -> List[Document]:
    """
    Retrieve relevant document chunks for a user query.

    Works with both:
        1. Standard LangChain VectorStoreRetriever.
        2. Our custom HybridRetriever.
    """

    if retriever is None:
        raise ValueError("Retriever cannot be None.")

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    clean_query = query.strip()

    logger.info(
        "Starting document retrieval | query_length=%s",
        len(clean_query),
    )

    # Both retriever implementations expose invoke().
    documents = retriever.invoke(clean_query)

    if not documents:
        logger.warning("No relevant documents found for the query.")
        return []

    logger.info(
        "Successfully retrieved %s document(s).",
        len(documents),
    )

    return documents
