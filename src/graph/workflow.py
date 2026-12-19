"""
Support Agent Workflow.

Responsibilities:
- Initialize the LLM when one is not provided.
- Register all support-agent nodes.
- Connect nodes using conditional routing.
- Compile and return the LangGraph workflow.
"""

import logging
from typing import Any

from langgraph.graph import StateGraph

from src.graph.state import SupportAgentState
from src.graph.nodes import (
    create_intent_classification_node,
    create_retrieval_node,
    create_generation_node,
    create_ticket_node,
    lookup_ticket_node,
    lookup_employee_tickets_node,
    unknown_node,
)
from src.graph.edges import connect_workflow_edges
from src.rag.generator import initialize_llm

logger = logging.getLogger(__name__)


def create_support_workflow(
    retriever: Any,
    llm: Any = None,
):
    """
    Create and compile the Enterprise AI Support Copilot workflow.

    Args:
        retriever: Initialized vector-store retriever.
        llm: Initialized language model. If None, the default
             configured LLM will be initialized.

    Returns:
        Compiled LangGraph support workflow.
    """

    if retriever is None:
        raise ValueError("Retriever cannot be None.")

    logger.info("Creating Enterprise AI Support Copilot workflow.")

    # --------------------------------------------------
    # 1. Initialize LLM
    # --------------------------------------------------

    if llm is None:
        logger.info("Initializing default language model.")
        llm = initialize_llm()

    # --------------------------------------------------
    # 2. Create graph builder
    # --------------------------------------------------

    graph_builder = StateGraph(SupportAgentState)

    # --------------------------------------------------
    # 3. Register workflow nodes
    # --------------------------------------------------

    graph_builder.add_node(
        "classify_intent",
        create_intent_classification_node(llm=llm),
    )

    graph_builder.add_node(
        "retrieve",
        create_retrieval_node(retriever=retriever),
    )

    graph_builder.add_node(
        "generate",
        create_generation_node(llm=llm),
    )

    graph_builder.add_node(
        "create_ticket",
        create_ticket_node(llm=llm),
    )

    graph_builder.add_node(
        "lookup_ticket",
        lookup_ticket_node,
    )

    graph_builder.add_node(
        "lookup_employee_tickets",
        lookup_employee_tickets_node,
    )

    graph_builder.add_node(
        "unknown",
        unknown_node,
    )

    logger.info("All support-agent nodes registered.")

    # --------------------------------------------------
    # 4. Connect workflow edges
    # --------------------------------------------------

    connect_workflow_edges(graph_builder)

    # --------------------------------------------------
    # 5. Compile workflow
    # --------------------------------------------------

    support_workflow = graph_builder.compile()

    logger.info("Enterprise AI Support Copilot workflow " "compiled successfully.")

    return support_workflow
