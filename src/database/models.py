
"""
Support Ticket Models.

Project: Enterprise AI Support Copilot

Responsibilities:
    1. Define ticket creation input schema.
    2. Define ticket lookup input schemas.
    3. Validate ticket information before database operations.
"""

from typing import Literal

from pydantic import BaseModel, Field


# ==================================================
# 1. TICKET CREATION INPUT MODEL
# ==================================================

class CreateTicketInput(BaseModel):
    """Input schema for creating a support ticket."""

    employee_id: str = Field(
        ...,
        min_length=1,
        description="Unique employee identifier.",
    )

    employee_name: str = Field(
        ...,
        min_length=1,
        description="Full name of the employee.",
    )

    email: str = Field(
        ...,
        min_length=3,
        description="Employee's corporate email address.",
    )

    category: str = Field(
        ...,
        min_length=1,
        description="Issue category, such as Network, Hardware, Software, or Email.",
    )

    priority: Literal[
        "Low",
        "Medium",
        "High",
        "Critical",
    ] = Field(
        ...,
        description="Priority of the support ticket.",
    )

    subject: str = Field(
        ...,
        min_length=3,
        description="Short title describing the issue.",
    )

    description: str = Field(
        ...,
        min_length=5,
        description="Detailed description of the IT issue.",
    )


# ==================================================
# 2. TICKET NUMBER LOOKUP MODEL
# ==================================================

class TicketNumberInput(BaseModel):
    """Input schema for looking up a ticket by ticket number."""

    ticket_number: str = Field(
        ...,
        min_length=1,
        description="Unique support ticket number, for example TKT-A12B34CD.",
    )


# ==================================================
# 3. EMPLOYEE TICKET LOOKUP MODEL
# ==================================================

class EmployeeTicketLookupInput(BaseModel):
    """Input schema for retrieving an employee's tickets."""

    employee_id: str = Field(
        ...,
        min_length=1,
        description="Unique employee identifier.",
    )
