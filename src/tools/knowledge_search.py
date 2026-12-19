"""
Knowledge Search Tool.

Project: Enterprise AI Support Copilot

Responsibilities:
    1. Expose the existing RAG retrieval functionality as an AI tool.
    2. Search the enterprise IT knowledge base.
    3. Return relevant document content and source information.
    4. Reuse the existing hybrid retriever.
"""

import logging
from collections.abc import Mapping

from langchain_core.documents import Document
from langchain_core.tools import tool

from src.rag.retriever import retrieve_documents

logger = logging.getLogger(__name__)


# ==================================================
# 1. CREATE KNOWLEDGE SEARCH TOOL
# ==================================================


def create_knowledge_search_tool(retriever):
    """
    Create a knowledge search tool using an initialized retriever.

    Args:
        retriever: Existing initialized semantic or hybrid retriever.

    Returns:
        StructuredTool: LangChain knowledge search tool.

    Raises:
        ValueError: If retriever is None.
    """

    if retriever is None:
        raise ValueError("Retriever cannot be None.")

    # --------------------------------------------------
    # 2. DEFINE KNOWLEDGE SEARCH FUNCTION
    # --------------------------------------------------

    @tool("knowledge_search")
    def knowledge_search(query: str) -> dict:
        """
        Search the enterprise IT knowledge base for relevant information.

        Use this tool when an employee asks questions about:
            - IT troubleshooting
            - VPN connectivity
            - Password and MFA issues
            - Email and Outlook
            - Printer configuration
            - Network connectivity
            - Remote work security
            - Enterprise IT policies

        Args:
            query: Employee's IT-related question.

        Returns:
            dict: Retrieved document content and source information.
        """

        if not isinstance(query, str) or not query.strip():

            return {
                "success": False,
                "message": "Search query cannot be empty.",
                "documents": [],
            }

        logger.info("Knowledge search started.")

        try:

            # Reuse the existing retrieval implementation.
            documents = retrieve_documents(
                retriever=retriever,
                query=query.strip(),
            )

            if not documents:

                logger.info("No relevant knowledge-base documents found.")

                return {
                    "success": True,
                    "message": (
                        "No relevant information was found "
                        "in the enterprise knowledge base."
                    ),
                    "documents": [],
                    "sources": [],
                }

            # Convert LangChain Documents into serializable dictionaries.
            retrieved_documents = []
            sources = []

            for document in documents:

                # Ignore unexpected retrieval results safely.
                if not isinstance(document, Document):
                    logger.warning(
                        "Skipping unexpected retrieval result of type: %s",
                        type(document).__name__,
                    )
                    continue

                content = document.page_content

                if not isinstance(content, str) or not content.strip():
                    logger.warning("Skipping a retrieved document with empty content.")
                    continue

                metadata = document.metadata or {}

                if not isinstance(metadata, Mapping):
                    logger.warning("Skipping document with invalid metadata.")
                    metadata = {}

                source = (
                    metadata.get("filename")
                    or metadata.get("source")
                    or "Unknown source"
                )

                # Keep source values safe and serializable for the tool response.
                source = str(source)

                retrieved_documents.append(
                    {
                        "content": content.strip(),
                        "source": source,
                    }
                )

                if source not in sources:
                    sources.append(source)

            # A retriever may return items that are unusable after validation.
            if not retrieved_documents:
                logger.info("No usable knowledge-base documents were retrieved.")

                return {
                    "success": True,
                    "message": (
                        "No relevant information was found "
                        "in the enterprise knowledge base."
                    ),
                    "documents": [],
                    "sources": [],
                }

            logger.info(
                "Knowledge search completed | documents=%s | sources=%s",
                len(retrieved_documents),
                len(sources),
            )

            return {
                "success": True,
                "message": "Relevant knowledge-base information retrieved.",
                "documents": retrieved_documents,
                "sources": sources,
            }

        except Exception:

            logger.exception("Knowledge search failed.")

            return {
                "success": False,
                "message": (
                    "Unable to search the enterprise " "knowledge base at this time."
                ),
                "documents": [],
                "sources": [],
            }

    # --------------------------------------------------
    # 3. RETURN LANGCHAIN TOOL
    # --------------------------------------------------

    return knowledge_search
