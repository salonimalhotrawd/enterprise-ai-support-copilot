"""
Support Agent State.

Defines the shared state used by all nodes
in the Enterprise AI Support Copilot workflow.
"""

from typing import Any, List, Literal, NotRequired, TypedDict

from langchain_core.documents import Document

# --------------------------------------------------
# Supported user intents
# --------------------------------------------------

SupportIntent = Literal[
    "knowledge_search",
    "create_ticket",
    "lookup_ticket",
    "lookup_employee_tickets",
    "unknown",
]


# --------------------------------------------------
# Pending conversational actions
# --------------------------------------------------

PendingAction = Literal[
    "create_ticket",
    "confirm_ticket",
    "resolve_duplicate",
]


# --------------------------------------------------
# Conversation history
# --------------------------------------------------


class ConversationMessage(TypedDict):
    """Represents one message in the conversation."""

    role: Literal["user", "assistant"]
    content: str


# --------------------------------------------------
# Main graph state
# --------------------------------------------------


class SupportAgentState(TypedDict):

    # ----------------------------------------------
    # User input
    # ----------------------------------------------

    question: str

    # ----------------------------------------------
    # Intent classification
    # ----------------------------------------------

    intent: NotRequired[SupportIntent]

    # ----------------------------------------------
    # RAG information
    # ----------------------------------------------

    documents: NotRequired[List[Document]]

    answer: NotRequired[str]

    sources: NotRequired[List[str]]

    contextual_question: NotRequired[str]

    # ----------------------------------------------
    # Employee information
    # ----------------------------------------------

    employee_id: NotRequired[str]

    employee_name: NotRequired[str]

    email: NotRequired[str]

    # ----------------------------------------------
    # Ticket information
    # ----------------------------------------------

    ticket_number: NotRequired[str]

    ticket_data: NotRequired[dict[str, Any]]

    # Stores a possible existing ticket while the employee
    # decides whether to use it or create a separate ticket.
    duplicate_ticket: NotRequired[dict[str, Any] | None]

    # ----------------------------------------------
    # Conversational workflow information
    # ----------------------------------------------

    pending_action: NotRequired[PendingAction | None]

    conversation_history: NotRequired[List[ConversationMessage]]
