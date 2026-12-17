"""Small SQLite database with seeded sample operations data."""

from __future__ import annotations

import sqlite3
from pathlib import Path

PRODUCTS = [
    (1, "Analytics Suite", 499.0),
    (2, "Data Pipeline Pro", 899.0),
    (3, "Agent Builder", 1299.0),
    (4, "Support Desk", 299.0),
]
CUSTOMERS = [
    (1, "Northwind Retail", "enterprise"),
    (2, "Bluepeak Health", "enterprise"),
    (3, "Cedar Logistics", "midmarket"),
    (4, "Harbor Finance", "enterprise"),
    (5, "Summit Education", "midmarket"),
    (6, "Atlas Manufacturing", "midmarket"),
]
# id, customer_id, product_id, quantity, order_date
ORDERS = [
    (1, 1, 3, 2, "2026-11-02"),
    (2, 2, 2, 1, "2026-11-05"),
    (3, 4, 3, 3, "2026-11-09"),
    (4, 3, 1, 4, "2026-11-12"),
    (5, 5, 4, 2, "2026-11-15"),
    (6, 1, 2, 2, "2026-11-18"),
    (7, 2, 3, 1, "2026-11-21"),
    (8, 4, 1, 1, "2026-11-25"),
    (9, 6, 2, 5, "2026-11-27"),
    (10, 3, 4, 3, "2026-11-29"),
]
# id, severity, status, resolution_hours, opened_date
INCIDENTS = [
    (1, "sev1", "closed", 3.5, "2026-11-03"),
    (2, "sev2", "closed", 9.0, "2026-11-06"),
    (3, "sev2", "closed", 12.5, "2026-11-10"),
    (4, "sev3", "closed", 30.0, "2026-11-14"),
    (5, "sev1", "closed", 5.0, "2026-11-19"),
    (6, "sev3", "open", None, "2026-11-26"),
    (7, "sev2", "open", None, "2026-11-28"),
]


def init_db(db_path: Path) -> Path:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS products (
                id INTEGER PRIMARY KEY, name TEXT, price REAL);
            CREATE TABLE IF NOT EXISTS customers (
                id INTEGER PRIMARY KEY, name TEXT, segment TEXT);
            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY, customer_id INTEGER,
                product_id INTEGER, quantity INTEGER, order_date TEXT);
            CREATE TABLE IF NOT EXISTS incidents (
                id INTEGER PRIMARY KEY, severity TEXT, status TEXT,
                resolution_hours REAL, opened_date TEXT);
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT, status TEXT DEFAULT 'open',
                created_by TEXT DEFAULT 'agent');
            CREATE TABLE IF NOT EXISTS saved_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT, body TEXT,
                created_by TEXT DEFAULT 'agent');
            """
        )
        if conn.execute("SELECT COUNT(*) FROM products").fetchone()[0] == 0:
            conn.executemany("INSERT INTO products VALUES (?, ?, ?)", PRODUCTS)
            conn.executemany("INSERT INTO customers VALUES (?, ?, ?)", CUSTOMERS)
            conn.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?)", ORDERS)
            conn.executemany(
                "INSERT INTO incidents VALUES (?, ?, ?, ?, ?)", INCIDENTS)
        conn.commit()
    finally:
        conn.close()
    return db_path


def connect(db_path: Path) -> sqlite3.Connection:
    init_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn
