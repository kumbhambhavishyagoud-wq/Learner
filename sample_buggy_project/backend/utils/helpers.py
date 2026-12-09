"""Small helpers that the service layer reuses."""


def format_money(amount):
    return "${:,.2f}".format(amount)


def average_item_price(orders):
    total = sum(order["price"] for order in orders)
    # BUG: there is no guard for an empty table.
    # An empty list makes len(orders) zero, so this raises ZeroDivisionError.
    return total / len(orders)
