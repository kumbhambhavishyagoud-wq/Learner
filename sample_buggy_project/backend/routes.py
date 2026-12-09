"""HTTP layer: read the request, check it, then call the service layer."""

from backend.services.order_service import create_order, list_orders, summarize_orders


def list_orders_route():
    rows = list_orders()
    return {"orders": rows, "count": len(rows)}


def create_order_route(payload):
    # BUG: the request field is read without a check.
    # A client that sends no "qty" gets a KeyError instead of a clear 400 error.
    qty = payload["qty"]
    item = payload.get("item", "unknown")
    if qty <= 0:
        return {"error": "qty must be greater than zero"}
    return create_order(item, qty)


def summary_route(user_name):
    return summarize_orders(user_name)
