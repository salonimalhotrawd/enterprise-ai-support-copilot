"""
Workflow Edges.

Responsibilities:
- Define intent-based conditional routing.
- Connect the workflow's entry point.
- Connect each processing node to its next node.
"""

import logging
from typing import Literal

from langgraph.graph import START, END

from src.graph.state import SupportAgentState

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Intent-based routing
# --------------------------------------------------


def route_by_intent(
    state: SupportAgentState,
) -> Literal[
    "retrieve",
    "create_ticket",
    "lookup_ticket",
    "lookup_employee_tickets",
    "unknown",
]:
    """
    Route the workflow based on the classified intent.

    Args:
        state: Current support-agent state.

    Returns:
        Name of the next workflow node.
    """

    intent = state.get("intent", "unknown")

    routing_map = {
        "knowledge_search": "retrieve",
        "create_ticket": "create_ticket",
        "lookup_ticket": "lookup_ticket",
        "lookup_employee_tickets": "lookup_employee_tickets",
        "unknown": "unknown",
    }

    next_node = routing_map.get(intent, "unknown")

    logger.info(
        "Intent '%s' routed to node '%s'.",
        intent,
        next_node,
    )

    return next_node


# --------------------------------------------------
# Workflow connections
# --------------------------------------------------


def connect_workflow_edges(graph_builder):
    """
    Connect all nodes using conditional and normal edges.

    Workflow:

        START
          |
          v
    classify_intent
          |
          v
    Conditional routing
          |
          +---- retrieve ---- generate ---- END
          |
          +---- create_ticket ------------ END
          |
          +---- lookup_ticket ------------ END
          |
          +---- lookup_employee_tickets -- END
          |
          +---- unknown ------------------ END
    """

    # ----------------------------------------------
    # 1. Entry point
    # ----------------------------------------------

    graph_builder.add_edge(
        START,
        "classify_intent",
    )

    # ----------------------------------------------
    # 2. Conditional routing after intent detection
    # ----------------------------------------------

    graph_builder.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "retrieve": "retrieve",
            "create_ticket": "create_ticket",
            "lookup_ticket": "lookup_ticket",
            "lookup_employee_tickets": "lookup_employee_tickets",
            "unknown": "unknown",
        },
    )

    # ----------------------------------------------
    # 3. Knowledge-search flow
    # ----------------------------------------------

    graph_builder.add_edge(
        "retrieve",
        "generate",
    )

    graph_builder.add_edge(
        "generate",
        END,
    )

    # ----------------------------------------------
    # 4. Ticket creation flow
    # ----------------------------------------------

    graph_builder.add_edge(
        "create_ticket",
        END,
    )

    # ----------------------------------------------
    # 5. Individual ticket lookup flow
    # ----------------------------------------------

    graph_builder.add_edge(
        "lookup_ticket",
        END,
    )

    # ----------------------------------------------
    # 6. Employee ticket lookup flow
    # ----------------------------------------------

    graph_builder.add_edge(
        "lookup_employee_tickets",
        END,
    )

    # ----------------------------------------------
    # 7. Unknown intent flow
    # ----------------------------------------------

    graph_builder.add_edge(
        "unknown",
        END,
    )

    logger.info("Conditional workflow edges connected successfully.")
