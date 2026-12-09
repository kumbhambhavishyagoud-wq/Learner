"""Business layer: order rules. This file holds the SQL injection bug."""

from backend.db.database import query
from backend.utils.helpers import average_item_price, format_money


def list_orders():
    return query("SELECT id, item, qty, price FROM orders")


def find_by_name(item):
    # BUG: the item is pasted into the SQL text. A value like  x' OR '1'='1
    # returns every row. This is a SQL injection.
    rows = query(f"SELECT id, item, qty, price FROM orders WHERE item = '{item}'")
    return rows


def create_order(item, qty, tags=[]):
    # BUG: the list default is shared by every call, so tags grow forever.
    tags.append(item)
    order = {"item": item, "qty": qty, "price": 9.5 * qty, "tags": list(tags)}
    query(
        "INSERT INTO orders (item, qty, price) VALUES (?, ?, ?)",
        (order["item"], order["qty"], order["price"]),
    )
    order["label"] = format_money(order["price"])
    return order


def summarize_orders(user_name):
    rows = list_orders()
    # BUG: save_audit_log() is called but no module defines it.
    save_audit_log(f"summary for {user_name}")
    # BUG: average_item_price raises ZeroDivisionError when the table is empty.
    average = average_item_price(rows)
    return {"count": len(rows), "average": average, "user": user_name}
