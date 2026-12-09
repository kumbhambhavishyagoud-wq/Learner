"""Demo shop API. It has realistic mistakes on purpose, for the mapper demo."""

from fastapi import FastAPI

from backend.routes import create_order_route, list_orders_route, summary_route
from backend.db.database import connect

app = FastAPI(title="Buggy Shop API")


@app.on_event("startup")
def startup():
    connect()


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/orders")
def orders():
    return list_orders_route()


@app.post("/orders")
def new_order(payload: dict):
    return create_order_route(payload)


@app.get("/summary")
def summary(user_name: str = "guest"):
    return summary_route(user_name)
