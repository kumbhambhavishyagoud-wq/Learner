# Buggy Shop (sample project)

A small three-layer web app: route, service, database. It has mistakes on
purpose, so the mapper has something to find.

## The four main bugs

1. `backend/services/order_service.py` — `find_by_name` pastes the item into the
   SQL text. This is a SQL injection.
2. `backend/routes.py` — `create_order_route` reads `payload["qty"]` with no
   check. A request without `qty` raises KeyError.
3. `backend/utils/helpers.py` — `average_item_price` divides by the number of
   rows with no guard. An empty table raises ZeroDivisionError.
4. `backend/services/order_service.py` — `summarize_orders` calls
   `save_audit_log()`, which no file defines. This is a NameError.

## Smaller problems

- `items`/`tags` list default argument in `create_order` is shared by every call.
- `except:` in the old code hid every error.

## Run it

```bash
uvicorn backend.main:app --reload
```
