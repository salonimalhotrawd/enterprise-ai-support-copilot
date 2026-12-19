"""
Support Ticket Creation Tool.

Project: Enterprise AI Support Copilot

Responsibilities:
    1. Expose ticket creation functionality to the AI agent.
    2. Validate inputs using Pydantic.
    3. Delegate database operations to the ticket repository.
"""

import logging

from langchain_core.tools import tool

from src.database.models import CreateTicketInput
from src.database.ticket_repository import create_ticket

logger = logging.getLogger(__name__)


# ==================================================
# 1. CREATE SUPPORT TICKET TOOL
# ==================================================


@tool(
    "create_support_ticket",
    args_schema=CreateTicketInput,
)
def create_support_ticket(
    employee_id: str,
    employee_name: str,
    email: str,
    category: str,
    priority: str,
    subject: str,
    description: str,
) -> dict:
    """
    Create a new IT support ticket for an employee.

    Use this tool when an employee reports an IT issue
    that requires formal support or issue tracking.

    Returns:
        dict: Created support ticket details.
    """

    try:

        ticket = create_ticket(
            employee_id=employee_id,
            employee_name=employee_name,
            email=email,
            category=category,
            priority=priority,
            subject=subject,
            description=description,
        )

        logger.info(
            "Ticket creation tool executed successfully: %s",
            ticket["ticket_number"],
        )

        return {
            "success": True,
            "message": "Support ticket created successfully.",
            "ticket": ticket,
        }

    except (ValueError, RuntimeError) as error:

        logger.warning(
            "Ticket creation validation failed: %s",
            error,
        )

        return {
            "success": False,
            "message": str(error),
        }

    except Exception:

        logger.exception("Unexpected error while creating support ticket.")

        return {
            "success": False,
            "message": (
                "Unable to create the support ticket " "because of an unexpected error."
            ),
        }
