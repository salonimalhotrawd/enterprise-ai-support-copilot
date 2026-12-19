"""Simple tests for the support ticket repository."""

import sqlite3

import pytest

from src.database import ticket_repository


@pytest.fixture
def test_database(tmp_path, monkeypatch):
    """Use a temporary database so the real project database stays unchanged."""
    database_path = tmp_path / "test_tickets.db"

    connection = sqlite3.connect(database_path)
    connection.row_factory = sqlite3.Row
    connection.execute("""
        CREATE TABLE tickets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_number TEXT NOT NULL UNIQUE,
            employee_id TEXT NOT NULL,
            employee_name TEXT NOT NULL,
            email TEXT NOT NULL,
            category TEXT NOT NULL,
            priority TEXT NOT NULL,
            subject TEXT NOT NULL,
            description TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'Open',
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """)
    connection.commit()
    connection.close()

    def get_test_connection():
        test_connection = sqlite3.connect(database_path)
        test_connection.row_factory = sqlite3.Row
        return test_connection

    monkeypatch.setattr(
        ticket_repository,
        "get_db_connection",
        get_test_connection,
    )


@pytest.fixture
def sample_ticket():
    """A small sample ticket used in the tests."""
    return {
        "employee_id": "EMP-1001",
        "employee_name": "Saloni Malhotra",
        "email": "salonimalhotra1ind@gmail.com",
        "category": "Hardware",
        "priority": "High",
        "subject": "Laptop running very slowly",
        "description": "My laptop takes too long to start.",
    }


def test_create_ticket(test_database, sample_ticket):
    ticket = ticket_repository.create_ticket(**sample_ticket)

    assert ticket["ticket_number"].startswith("TKT-")
    assert ticket["employee_id"] == "EMP-1001"
    assert ticket["status"] == "Open"


def test_create_ticket_rejects_invalid_email(test_database, sample_ticket):
    sample_ticket["email"] = "invalid-email"

    with pytest.raises(ValueError):
        ticket_repository.create_ticket(**sample_ticket)


def test_get_ticket_by_number(test_database, sample_ticket):
    created_ticket = ticket_repository.create_ticket(**sample_ticket)

    ticket = ticket_repository.get_ticket_by_number(created_ticket["ticket_number"])

    assert ticket is not None
    assert ticket["ticket_number"] == created_ticket["ticket_number"]


def test_get_tickets_by_employee(test_database, sample_ticket):
    ticket_repository.create_ticket(**sample_ticket)

    tickets = ticket_repository.get_tickets_by_employee("EMP-1001")

    assert len(tickets) == 1
    assert tickets[0]["employee_id"] == "EMP-1001"


def test_duplicate_detection_finds_existing_ticket(test_database, sample_ticket):
    created_ticket = ticket_repository.create_ticket(**sample_ticket)

    duplicate = ticket_repository.find_potential_duplicate_ticket(
        employee_id="EMP-1001",
        category="hardware",
        subject="  LAPTOP running very slowly  ",
    )

    assert duplicate is not None
    assert duplicate["ticket_number"] == created_ticket["ticket_number"]


def test_duplicate_detection_ignores_closed_ticket(test_database, sample_ticket):
    created_ticket = ticket_repository.create_ticket(**sample_ticket)

    ticket_repository.update_ticket_status(
        ticket_number=created_ticket["ticket_number"],
        status="Closed",
    )

    duplicate = ticket_repository.find_potential_duplicate_ticket(
        employee_id="EMP-1001",
        category="Hardware",
        subject="Laptop running very slowly",
    )

    assert duplicate is None
