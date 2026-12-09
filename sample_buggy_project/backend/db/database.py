"""Very small stand-in for a database layer. The SQL text is fixed here."""

import sqlite3

CONNECTION = None


def connect(path="shop.db"):
    global CONNECTION
    CONNECTION = sqlite3.connect(path, check_same_thread=False)
    CONNECTION.execute(
        "CREATE TABLE IF NOT EXISTS orders (id INTEGER PRIMARY KEY, item TEXT, qty INTEGER, price REAL)"
    )
    return CONNECTION


def query(sql, params=()):
    conn = CONNECTION or connect()
    cursor = conn.execute(sql, params)
    conn.commit()
    if cursor.description is None:
        return []
    columns = [column[0] for column in cursor.description]
    return [dict(zip(columns, row)) for row in cursor.fetchall()]
