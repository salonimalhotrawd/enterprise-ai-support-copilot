"""
Support Ticket Lookup Tools.

Project: Enterprise AI Support Copilot

Responsibilities:
    1. Retrieve a ticket using its ticket number.
    2. Retrieve all tickets belonging to an employee.
    3. Return structured results to the AI agent.
"""

import logging

from langchain_core.tools import tool

from src.database.models import (
    TicketNumberInput,
    EmployeeTicketLookupInput,
)

from src.database.ticket_repository import (
    get_ticket_by_number,
    get_tickets_by_employee,
)

logger = logging.getLogger(__name__)


# ==================================================
# 1. LOOKUP TICKET BY TICKET NUMBER
# ==================================================


@tool(
    "lookup_ticket",
    args_schema=TicketNumberInput,
)
def lookup_ticket(ticket_number: str) -> dict:
    """
    Retrieve a support ticket using its ticket number.

    Use this tool when an employee asks about
    the status or details of a specific ticket.

    Returns:
        dict: Ticket details or not-found information.
    """

    try:

        ticket = get_ticket_by_number(
            ticket_number=ticket_number,
        )

        if ticket is None:

            return {
                "success": False,
                "message": (f"No ticket found with number {ticket_number}."),
            }

        logger.info(
            "Ticket lookup successful: %s",
            ticket_number,
        )

        return {
            "success": True,
            "message": "Ticket retrieved successfully.",
            "ticket": ticket,
        }

    except ValueError as error:

        return {
            "success": False,
            "message": str(error),
        }

    except Exception:

        logger.exception("Unexpected error during ticket lookup.")

        return {
            "success": False,
            "message": "Unable to retrieve the requested ticket.",
        }


# ==================================================
# 2. LOOKUP TICKETS BY EMPLOYEE
# ==================================================


@tool(
    "lookup_employee_tickets",
    args_schema=EmployeeTicketLookupInput,
)
def lookup_employee_tickets(employee_id: str) -> dict:
    """
    Retrieve all support tickets belonging to an employee.

    Use this tool when an employee asks to see
    their existing support tickets.

    Returns:
        dict: Employee ticket records.
    """

    try:

        tickets = get_tickets_by_employee(
            employee_id=employee_id,
        )

        logger.info(
            "Retrieved %d tickets for employee: %s",
            len(tickets),
            employee_id,
        )

        if not tickets:

            return {
                "success": True,
                "message": "No support tickets found for this employee.",
                "tickets": [],
                "total_tickets": 0,
            }

        return {
            "success": True,
            "message": "Employee tickets retrieved successfully.",
            "tickets": tickets,
            "total_tickets": len(tickets),
        }

    except ValueError as error:

        return {
            "success": False,
            "message": str(error),
        }

    except Exception:

        logger.exception("Unexpected error retrieving employee tickets.")

        return {
            "success": False,
            "message": "Unable to retrieve employee tickets.",
            "tickets": [],
        }
