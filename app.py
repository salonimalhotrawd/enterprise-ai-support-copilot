"""
Main Streamlit Application.

Project: Enterprise AI Support Copilot

Responsibilities:
    1. Initialize RAG dependencies.
    2. Load the existing ChromaDB collection.
    3. Initialize the SQLite database.
    4. Create the configured retriever.
    5. Build the LangGraph workflow.
    6. Maintain employee and conversational state.
    7. Provide an employee-facing IT support dashboard.
"""

import logging
import re

import streamlit as st

from config.settings import settings

from src.rag.embeddings import load_embedding_model
from src.rag.vector_store import (
    initialize_vector_store,
    get_collection_count,
)
from src.rag.retriever import create_retriever

from src.database.connection import initialize_database

from src.graph.workflow import create_support_workflow

# ==================================================
# 1. LOGGING CONFIGURATION
# ==================================================

logging.basicConfig(
    level=settings.app.application.log_level,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ==================================================
# 2. STREAMLIT PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title=settings.app.application.name,
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# 2A. UI STYLING
# ==================================================

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1250px;
    }

    [data-testid="stChatMessage"] {
        border: 1px solid rgba(128, 128, 128, 0.18);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.85rem;
        background: var(--secondary-background-color);
    }

    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
        line-height: 1.65;
    }

    [data-testid="stChatMessage"] table {
        width: 100%;
        border-collapse: collapse;
        margin: 0.75rem 0;
    }

    [data-testid="stChatMessage"] th {
        text-align: left;
        background: rgba(128, 128, 128, 0.12);
        font-weight: 600;
    }

    [data-testid="stChatMessage"] th,
    [data-testid="stChatMessage"] td {
        padding: 0.65rem 0.8rem;
        border: 1px solid rgba(128, 128, 128, 0.22);
    }

    [data-testid="stChatMessage"] h3 {
        margin-top: 0.25rem;
        margin-bottom: 0.65rem;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, 0.18);
    }

    div[data-testid="stStatusWidget"] {
        visibility: hidden;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# 3. APPLICATION INITIALIZATION
# ==================================================


@st.cache_resource(show_spinner="Initializing AI Support Copilot...")
def initialize_application():
    """
    Initialize and cache all application dependencies.

    Returns:
        Compiled support workflow and document count.
    """

    logger.info("Initializing Enterprise AI Support Copilot.")

    # Step 1: Initialize SQLite database.
    initialize_database()

    logger.info("SQLite database initialized successfully.")

    # Step 2: Load the configured embedding model.
    embedding_model = load_embedding_model(model_name=settings.app.embeddings.model)

    # Step 3: Connect to the existing ChromaDB collection.
    vector_store = initialize_vector_store(
        embedding_model=embedding_model,
        persist_directory=settings.app.vector_store.persist_directory,
        collection_name=settings.app.vector_store.collection_name,
    )

    # Step 4: Check knowledge-base documents.
    document_count = get_collection_count(vector_store=vector_store)

    if document_count == 0:
        raise RuntimeError(
            "The ChromaDB collection is empty. "
            "Please ingest your knowledge-base documents first."
        )

    # Step 5: Create the configured retriever.
    retriever = create_retriever(
        vector_store=vector_store,
        retriever_config=settings.app.retriever.model_dump(),
    )

    # Step 6: Build the LangGraph workflow.
    support_workflow = create_support_workflow(retriever=retriever)

    logger.info(
        "Application initialized successfully | documents=%s",
        document_count,
    )

    return support_workflow, document_count


# ==================================================
# 4. SESSION STATE INITIALIZATION
# ==================================================


def initialize_session_state():
    """
    Initialize application session variables.

    Session state preserves information across Streamlit reruns.
    """

    defaults = {
        "messages": [],
        # demo identity for the capstone prototype.
        "employee_profile": {
            "employee_id": "EMP-1001",
            "employee_name": "Saloni Malhotra",
            "email": "salonimalhotra1ind@gmail.com",
        },
        "ticket_data": {},
        "duplicate_ticket": None,
        "pending_action": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


initialize_session_state()


def get_demo_employee():
    """Return the fixed, read-only demo employee profile."""
    return {
        "employee_id": "EMP-1001",
        "employee_name": "Saloni Malhotra",
        "email": "salonimalhotra1ind@gmail.com",
    }


def format_assistant_response(response):
    """
    Normalize assistant Markdown before displaying it in Streamlit.

    Some graph messages may contain escaped newline sequences (\\n)
    instead of real line breaks. Convert them so headings, lists and
    Markdown tables render as intended.
    """
    if not isinstance(response, str):
        return str(response)

    return response.replace("\\r\\n", "\n").replace("\\n", "\n").strip()


# ==================================================
# 5. APPLICATION HEADER
# ==================================================

st.title("💻 Enterprise AI Support Copilot")

st.caption(
    "Your intelligent IT support assistant. "
    "Get help with IT troubleshooting, knowledge-base queries "
    "and support ticket management."
)

st.divider()


# ==================================================
# 6. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("IT Support Dashboard")

    st.markdown("""
        Welcome to the Enterprise AI Support Copilot.

        Available services:

        - IT troubleshooting
        - VPN connectivity
        - Password and MFA issues
        - Email and Outlook
        - Printer configuration
        - Support ticket management
        """)

    st.divider()

    # ----------------------------------------------
    # Employee profile (read-only)
    # ----------------------------------------------

    st.subheader("Employee Profile")

    employee_profile = get_demo_employee()
    st.session_state.employee_profile = employee_profile

    st.caption(
        "Welcome to your IT Support Workspace. Your central place to get technical assistance, find solutions, and manage support requests."
    )

    st.text_input(
        "Employee ID",
        value=employee_profile["employee_id"],
        disabled=True,
    )

    st.text_input(
        "Employee Name",
        value=employee_profile["employee_name"],
        disabled=True,
    )

    st.text_input(
        "Corporate Email",
        value=employee_profile["email"],
        disabled=True,
    )

    st.divider()

    # ----------------------------------------------
    # Clear conversation
    # ----------------------------------------------

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True,
    ):

        st.session_state.messages = []
        st.session_state.ticket_data = {}
        st.session_state.duplicate_ticket = None
        st.session_state.pending_action = None

        st.rerun()

    st.divider()

    # ----------------------------------------------
    # Current conversation status
    # ----------------------------------------------

    st.subheader("Conversation Status")

    if st.session_state.pending_action == "create_ticket":
        st.info("Ticket creation in progress.")

    elif st.session_state.pending_action == "confirm_ticket":
        st.warning("Ticket confirmation required.")

    elif st.session_state.pending_action == "resolve_duplicate":
        st.warning("Duplicate ticket decision required.")

    else:
        st.success("Ready to assist.")

    st.caption("Powered by LangGraph, LangChain and RAG")


# ==================================================
# 7. INITIALIZE WORKFLOW
# ==================================================

try:

    with st.spinner("Loading AI Support Copilot..."):

        support_workflow, document_count = initialize_application()

    st.success(f"Knowledge base connected | " f"{document_count} records available")

except Exception as error:

    logger.exception("Application initialization failed.")

    st.error(
        "Unable to initialize the AI Support Copilot. "
        "Please check the application logs or configuration."
    )

    st.stop()


# ==================================================
# 8. DISPLAY PREVIOUS CONVERSATION
# ==================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        content = message["content"]
        if message["role"] == "assistant":
            content = format_assistant_response(content)

        st.markdown(content, unsafe_allow_html=False)

        # Display sources for assistant responses.
        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("Source Documents"):

                    for source in sources:
                        st.markdown(f"- `{source}`")


# ==================================================
# 9. HANDLE NEW USER QUERY
# ==================================================

user_query = (st.chat_input("Ask your IT support question...") or "").strip()


if user_query:
    employee_profile = get_demo_employee()
    st.session_state.employee_profile = employee_profile

    # ----------------------------------------------
    # Save and display user message
    # ----------------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_query,
        }
    )

    with st.chat_message("user"):
        st.markdown(user_query)

    # ----------------------------------------------
    # Execute LangGraph workflow
    # ----------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner("Finding the best solution..."):

            try:

                employee_profile = st.session_state.employee_profile

                # ----------------------------------
                # Build initial graph state
                # ----------------------------------

                # Keep recent messages from BEFORE the current question.
                # The current question is already supplied separately as "question".
                # This prevents sending the same user message twice to the graph.
                conversation_history = [
                    {
                        "role": message["role"],
                        "content": message["content"],
                    }
                    for message in st.session_state.messages[:-1][-6:]
                    if message.get("role") in ("user", "assistant")
                    and message.get("content")
                ]

                initial_state = {
                    "question": user_query,
                    # Trusted employee information supplied by the application.
                    "employee_id": employee_profile.get("employee_id", ""),
                    "employee_name": employee_profile.get("employee_name", ""),
                    "email": employee_profile.get("email", ""),
                    # Existing conversational ticket-creation state.
                    "ticket_data": st.session_state.ticket_data,
                    "duplicate_ticket": st.session_state.duplicate_ticket,
                    "pending_action": st.session_state.pending_action,
                    # Recent conversation context for follow-up questions.
                    "conversation_history": conversation_history,
                    # RAG state.
                    "documents": [],
                    "answer": "",
                    "sources": [],
                }

                # ----------------------------------
                # Invoke LangGraph
                # ----------------------------------

                workflow_result = support_workflow.invoke(initial_state)

                # ----------------------------------
                # Preserve conversational state
                # ----------------------------------

                st.session_state.ticket_data = workflow_result.get("ticket_data") or {}

                st.session_state.duplicate_ticket = workflow_result.get(
                    "duplicate_ticket"
                )

                st.session_state.pending_action = workflow_result.get("pending_action")

                # ----------------------------------
                # Extract response
                # ----------------------------------

                answer = workflow_result.get(
                    "answer", "I could not generate a response. Please try again."
                )

                answer = format_assistant_response(answer)
                sources = workflow_result.get("sources", [])

                # ----------------------------------
                # Display assistant response
                # ----------------------------------

                st.markdown(answer, unsafe_allow_html=False)

                if sources:

                    with st.expander("Source Documents"):

                        for source in sources:
                            st.markdown(f"- `{source}`")

                # ----------------------------------
                # Save assistant response
                # ----------------------------------

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )

                logger.info(
                    "User query processed successfully | intent=%s",
                    workflow_result.get("intent"),
                )

                # Refresh sidebar status after state changes.
                st.rerun()

            except Exception:

                logger.exception("Failed to process user query.")

                error_message = (
                    "Sorry, something went wrong while processing "
                    "your request. Please try again."
                )

                st.error(error_message)

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": error_message,
                        "sources": [],
                    }
                )
