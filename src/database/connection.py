"""
SQLite Database Connection Manager.

Project: Enterprise AI Support Copilot

Responsibilities:
    1. Establish SQLite database connections.
    2. Resolve the database path from application settings.
    3. Initialize the support tickets table.
    4. Create database indexes for efficient queries.
"""

import logging
import sqlite3

from pathlib import Path

from config.settings import settings, PROJECT_ROOT

logger = logging.getLogger(__name__)


# ==================================================
# 1. DATABASE PATH CONFIGURATION
# ==================================================


def get_database_path() -> Path:
    """
    Resolve the SQLite database path.

    Relative paths are resolved from the project root.

    Returns:
        Path: Absolute database file path.
    """

    configured_path = Path(settings.app.database.path)

    if configured_path.is_absolute():
        return configured_path

    return PROJECT_ROOT / configured_path


# ==================================================
# 2. CREATE DATABASE CONNECTION
# ==================================================


def get_db_connection() -> sqlite3.Connection:
    """
    Create and return a SQLite database connection.

    Returns:
        sqlite3.Connection: Active SQLite connection.
    """

    database_path = get_database_path()

    # Ensure the database directory exists.
    database_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    connection = sqlite3.connect(
        database_path,
        timeout=30,
    )

    # Return query results as dictionary-like rows.
    connection.row_factory = sqlite3.Row

    # Enable foreign key constraints.
    connection.execute("PRAGMA foreign_keys = ON")

    # Configure database busy timeout.
    connection.execute("PRAGMA busy_timeout = 30000")

    logger.debug(
        "SQLite connection established: %s",
        database_path,
    )

    return connection


# ==================================================
# 3. INITIALIZE DATABASE SCHEMA
# ==================================================


def initialize_database() -> None:
    """
    Initialize the support ticket database.

    Creates the tickets table and indexes
    if they do not already exist.

    This function is safe to call multiple times.
    """

    connection = get_db_connection()

    try:

        connection.executescript("""
            CREATE TABLE IF NOT EXISTS tickets (

                id INTEGER PRIMARY KEY AUTOINCREMENT,

                ticket_number TEXT NOT NULL UNIQUE,

                employee_id TEXT NOT NULL,

                employee_name TEXT NOT NULL,

                email TEXT NOT NULL,

                category TEXT NOT NULL,

                priority TEXT NOT NULL
                    CHECK (
                        priority IN (
                            'Low',
                            'Medium',
                            'High',
                            'Critical'
                        )
                    ),

                subject TEXT NOT NULL,

                description TEXT NOT NULL,

                status TEXT NOT NULL DEFAULT 'Open'
                    CHECK (
                        status IN (
                            'Open',
                            'In Progress',
                            'Resolved',
                            'Closed'
                        )
                    ),

                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,

                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            );


            CREATE INDEX IF NOT EXISTS idx_tickets_employee_id
            ON tickets(employee_id);


            CREATE INDEX IF NOT EXISTS idx_tickets_ticket_number
            ON tickets(ticket_number);


            CREATE INDEX IF NOT EXISTS idx_tickets_status
            ON tickets(status);


            CREATE INDEX IF NOT EXISTS idx_tickets_created_at
            ON tickets(created_at);
            """)

        connection.commit()

        logger.info("Support ticket database initialized successfully.")

    except sqlite3.Error:

        connection.rollback()

        logger.exception("Failed to initialize support ticket database.")

        raise

    finally:

        connection.close()
