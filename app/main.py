from fastapi import FastAPI
from sqlalchemy import text

from app.api import orders, tickets
from app.db.session import engine

app = FastAPI(title="Customer Support Resolution Agent")
app.include_router(tickets.router)
app.include_router(orders.router)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/health/db")
def health_db() -> dict:
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
        has_vector = conn.execute(
            text("SELECT 1 FROM pg_extension WHERE extname = 'vector'")
        ).first() is not None
    return {"database": "ok", "pgvector_enabled": has_vector}
