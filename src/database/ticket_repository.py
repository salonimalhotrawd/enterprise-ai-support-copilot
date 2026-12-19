"""
Support Ticket Repository.

Project: Enterprise AI Support Copilot

Responsibilities:
    1. Create new support tickets.
    2. Retrieve tickets using ticket numbers.
    3. Retrieve tickets belonging to an employee.
    4. Update existing ticket statuses.
"""

import logging
import sqlite3
import uuid

from typing import Optional

from src.database.connection import get_db_connection

logger = logging.getLogger(__name__)


# ==================================================
# 1. CONSTANTS
# ==================================================

VALID_PRIORITIES = (
    "Low",
    "Medium",
    "High",
    "Critical",
)

VALID_STATUSES = (
    "Open",
    "In Progress",
    "Resolved",
    "Closed",
)

ACTIVE_TICKET_STATUSES = (
    "Open",
    "In Progress",
)


# ==================================================
# 2. INPUT VALIDATION
# ==================================================


def _validate_required_fields(**fields) -> None:
    """
    Validate that required string fields are not empty.

    Raises:
        ValueError: If any required field is invalid.
    """

    for field_name, value in fields.items():

        if not isinstance(value, str) or not value.strip():

            raise ValueError(f"{field_name} cannot be empty.")


def _validate_email(email: str) -> None:
    """
    Perform basic email address validation.

    This checks the general email structure.
    It does not verify whether the address exists.
    """

    if "@" not in email:

        raise ValueError("Invalid email address.")

    local_part, domain = email.rsplit("@", 1)

    if (
        not local_part
        or not domain
        or "." not in domain
        or domain.startswith(".")
        or domain.endswith(".")
    ):

        raise ValueError("Invalid email address.")


def _normalize_priority(priority: str) -> str:
    """
    Normalize and validate ticket priority.
    """

    normalized_priority = priority.strip().title()

    if normalized_priority not in VALID_PRIORITIES:

        raise ValueError(
            f"Invalid priority: {priority}. " f"Allowed values: {VALID_PRIORITIES}"
        )

    return normalized_priority


def _normalize_status(status: str) -> str:
    """
    Normalize and validate ticket status.

    Supports values such as:
        in progress
        IN PROGRESS
        In Progress
    """

    normalized_status = " ".join(status.strip().split()).title()

    if normalized_status not in VALID_STATUSES:

        raise ValueError(
            f"Invalid status: {status}. " f"Allowed values: {VALID_STATUSES}"
        )

    return normalized_status


# ==================================================
# 3. GENERATE UNIQUE TICKET NUMBER
# ==================================================


def _generate_ticket_number() -> str:
    """
    Generate a UUID-based ticket number.

    Returns:
        str: Unique ticket identifier.
    """

    return f"TKT-{uuid.uuid4().hex[:8].upper()}"


def _normalize_comparison_text(value: str) -> str:
    """Normalize text for case-insensitive duplicate comparisons."""

    return " ".join(value.casefold().split())


def find_potential_duplicate_ticket(
    employee_id: str,
    category: str,
    subject: str,
) -> Optional[dict]:
    """
    Find an active ticket with the same employee, category and subject.

    Matching is case-insensitive and ignores leading, trailing and repeated
    whitespace. Only Open and In Progress tickets are considered.

    This function only identifies a potential duplicate. It does not prevent
    ticket creation; the application should ask the employee whether to use
    the existing ticket or continue creating a new one.

    Args:
        employee_id: Unique employee identifier.
        category: Category of the proposed ticket.
        subject: Subject of the proposed ticket.

    Returns:
        dict | None: Matching active ticket, or None when no match is found.

    Raises:
        ValueError: If any required input is empty or invalid.
        sqlite3.Error: If the database query fails.
    """

    _validate_required_fields(
        employee_id=employee_id,
        category=category,
        subject=subject,
    )

    normalized_category = _normalize_comparison_text(category)
    normalized_subject = _normalize_comparison_text(subject)

    connection = get_db_connection()

    try:
        placeholders = ", ".join("?" for _ in ACTIVE_TICKET_STATUSES)
        tickets = connection.execute(
            f"""
            SELECT *
            FROM tickets
            WHERE employee_id = ?
              AND status IN ({placeholders})
            ORDER BY created_at DESC, id DESC
            """,
            (employee_id.strip(), *ACTIVE_TICKET_STATUSES),
        ).fetchall()

        for ticket_row in tickets:
            ticket = dict(ticket_row)

            if (
                _normalize_comparison_text(ticket.get("category", ""))
                == normalized_category
                and _normalize_comparison_text(ticket.get("subject", ""))
                == normalized_subject
            ):
                logger.info(
                    "Potential duplicate ticket found | employee_id=%s | "
                    "ticket_number=%s",
                    employee_id,
                    ticket.get("ticket_number"),
                )
                return ticket

        logger.info(
            "No potential duplicate ticket found | employee_id=%s",
            employee_id,
        )
        return None

    except sqlite3.Error:
        logger.exception(
            "Failed to check for duplicate tickets | employee_id=%s",
            employee_id,
        )
        raise

    finally:
        connection.close()


# ==================================================
# 4. CREATE SUPPORT TICKET
# ==================================================


def create_ticket(
    employee_id: str,
    employee_name: str,
    email: str,
    category: str,
    priority: str,
    subject: str,
    description: str,
) -> dict:
    """
    Create a new support ticket.

    Args:
        employee_id: Unique employee identifier.
        employee_name: Employee's full name.
        email: Employee's email address.
        category: Ticket category.
        priority: Ticket priority.
        subject: Short issue description.
        description: Detailed issue description.

    Returns:
        dict: Newly created support ticket.

    Raises:
        ValueError: If input validation fails.
        sqlite3.Error: If database operation fails.
    """

    # Validate required fields.
    _validate_required_fields(
        employee_id=employee_id,
        employee_name=employee_name,
        email=email,
        category=category,
        priority=priority,
        subject=subject,
        description=description,
    )

    # Normalize and validate priority.
    priority = _normalize_priority(priority)

    # Basic email validation.
    email = email.strip()

    _validate_email(email)

    connection = get_db_connection()

    try:

        # Retry if the generated ticket number collides.
        for attempt in range(3):

            ticket_number = _generate_ticket_number()

            try:

                cursor = connection.execute(
                    """
                    INSERT INTO tickets (
                        ticket_number,
                        employee_id,
                        employee_name,
                        email,
                        category,
                        priority,
                        subject,
                        description
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ticket_number,
                        employee_id.strip(),
                        employee_name.strip(),
                        email,
                        category.strip(),
                        priority,
                        subject.strip(),
                        description.strip(),
                    ),
                )

                break

            except sqlite3.IntegrityError as error:

                # Retry only if the ticket number caused
                # the uniqueness constraint violation.
                if "tickets.ticket_number" in str(error) and attempt < 2:

                    logger.warning("Ticket number collision. Retrying.")

                    continue

                raise

        else:

            raise RuntimeError("Unable to generate a unique ticket number.")

        # Retrieve the newly created ticket before committing. If retrieval
        # fails, the exception handler can still roll back the insertion.
        ticket = connection.execute(
            """
            SELECT *
            FROM tickets
            WHERE id = ?
            """,
            (cursor.lastrowid,),
        ).fetchone()

        if ticket is None:
            raise RuntimeError("Ticket was created but could not be retrieved.")

        connection.commit()

        logger.info(
            "Support ticket created successfully: %s",
            ticket_number,
        )

        return dict(ticket)

    except (sqlite3.Error, RuntimeError):

        connection.rollback()

        logger.exception("Failed to create support ticket.")

        raise

    finally:

        connection.close()


# ==================================================
# 5. GET TICKET BY TICKET NUMBER
# ==================================================


def get_ticket_by_number(
    ticket_number: str,
) -> Optional[dict]:
    """
    Retrieve a support ticket using its ticket number.

    Args:
        ticket_number: Unique ticket identifier.

    Returns:
        dict | None: Ticket details or None if not found.
    """

    _validate_required_fields(
        ticket_number=ticket_number,
    )

    ticket_number = ticket_number.strip().upper()

    connection = get_db_connection()

    try:

        ticket = connection.execute(
            """
            SELECT *
            FROM tickets
            WHERE ticket_number = ?
            """,
            (ticket_number,),
        ).fetchone()

        if ticket is None:

            logger.info(
                "Ticket not found: %s",
                ticket_number,
            )

            return None

        return dict(ticket)

    except sqlite3.Error:

        logger.exception(
            "Failed to retrieve ticket: %s",
            ticket_number,
        )

        raise

    finally:

        connection.close()


# ==================================================
# 6. GET TICKETS BY EMPLOYEE
# ==================================================


def get_tickets_by_employee(
    employee_id: str,
) -> list[dict]:
    """
    Retrieve all support tickets belonging to an employee.

    Args:
        employee_id: Unique employee identifier.

    Returns:
        list[dict]: Employee's support tickets.
    """

    _validate_required_fields(
        employee_id=employee_id,
    )

    connection = get_db_connection()

    try:

        tickets = connection.execute(
            """
            SELECT *
            FROM tickets
            WHERE employee_id = ?
            ORDER BY created_at DESC, id DESC
            """,
            (employee_id.strip(),),
        ).fetchall()

        return [dict(ticket) for ticket in tickets]

    except sqlite3.Error:

        logger.exception(
            "Failed to retrieve tickets for employee: %s",
            employee_id,
        )

        raise

    finally:

        connection.close()


# ==================================================
# 7. UPDATE TICKET STATUS
# ==================================================


def update_ticket_status(
    ticket_number: str,
    status: str,
) -> Optional[dict]:
    """
    Update the status of an existing support ticket.

    Args:
        ticket_number: Unique ticket identifier.
        status: New ticket status.

    Returns:
        dict | None: Updated ticket or None if not found.
    """

    _validate_required_fields(
        ticket_number=ticket_number,
        status=status,
    )

    # Normalize and validate status.
    status = _normalize_status(status)

    ticket_number = ticket_number.strip().upper()

    connection = get_db_connection()

    try:

        cursor = connection.execute(
            """
            UPDATE tickets
            SET
                status = ?,
                updated_at = CURRENT_TIMESTAMP
            WHERE ticket_number = ?
            """,
            (
                status,
                ticket_number,
            ),
        )

        if cursor.rowcount == 0:

            logger.info(
                "Cannot update status. Ticket not found: %s",
                ticket_number,
            )

            return None

        # Read the updated record before committing so a retrieval failure
        # does not leave the caller with an apparent failure after a commit.
        ticket = connection.execute(
            """
            SELECT *
            FROM tickets
            WHERE ticket_number = ?
            """,
            (ticket_number,),
        ).fetchone()

        if ticket is None:
            raise RuntimeError("Ticket status was updated but could not be retrieved.")

        connection.commit()

        logger.info(
            "Ticket status updated: %s -> %s",
            ticket_number,
            status,
        )

        return dict(ticket)

    except sqlite3.Error:

        connection.rollback()

        logger.exception(
            "Failed to update ticket status: %s",
            ticket_number,
        )

        raise

    finally:

        connection.close()
