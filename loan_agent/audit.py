"""Durable, tamper-evident append-only audit log backed by SQLAlchemy.

Events are hash-chained: hash = sha256(prev_hash + payload_json).
Database URL is read from DATABASE_URL (default: sqlite:///audit.db).
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any

from sqlalchemy import Engine, Float, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from agentkit.config import env

GENESIS_HASH = "0" * 64
_write_lock = threading.Lock()
_engines: dict[str, Engine] = {}


class Base(DeclarativeBase):
    pass


class AuditEvent(Base):
    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ts: Mapped[float] = mapped_column(Float, nullable=False)
    application_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    actor: Mapped[str] = mapped_column(String(64), nullable=False)
    event: Mapped[str] = mapped_column(String(64), nullable=False)
    payload_json: Mapped[str] = mapped_column(Text, nullable=False)
    prev_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    hash: Mapped[str] = mapped_column(String(64), nullable=False)


def _db_url() -> str:
    return env("DATABASE_URL", "sqlite:///audit.db") or "sqlite:///audit.db"


def get_engine(url: str | None = None) -> Engine:
    target = url or _db_url()
    eng = _engines.get(target)
    if eng is None:
        connect_args = {"check_same_thread": False} if target.startswith("sqlite") else {}
        eng = create_engine(target, connect_args=connect_args, future=True)
        Base.metadata.create_all(eng)
        _engines[target] = eng
    else:
        Base.metadata.create_all(eng)
    return eng


def _compute_hash(prev_hash: str, payload_json: str) -> str:
    return hashlib.sha256(f"{prev_hash}{payload_json}".encode("utf-8")).hexdigest()


def record_event(
    application_id: str,
    actor: str,
    event: str,
    payload: dict[str, Any] | None = None,
    *,
    db_url: str | None = None,
) -> dict[str, Any]:
    """Append an audit event and link it to the previous row's SHA-256 hash."""
    payload_json = json.dumps(payload or {}, sort_keys=True, default=str)
    with _write_lock:
        engine = get_engine(db_url)
        with Session(engine) as session:
            last_hash = session.execute(
                select(AuditEvent.hash).order_by(AuditEvent.id.desc()).limit(1)
            ).scalar_one_or_none()
            prev_hash = last_hash or GENESIS_HASH
            row = AuditEvent(
                ts=time.time(),
                application_id=application_id,
                actor=actor,
                event=event,
                payload_json=payload_json,
                prev_hash=prev_hash,
                hash=_compute_hash(prev_hash, payload_json),
            )
            session.add(row)
            session.commit()
            session.refresh(row)
            return _row_to_dict(row)


def _row_to_dict(row: AuditEvent) -> dict[str, Any]:
    return {
        "id": row.id,
        "ts": row.ts,
        "application_id": row.application_id,
        "actor": row.actor,
        "event": row.event,
        "payload": json.loads(row.payload_json),
        "payload_json": row.payload_json,
        "prev_hash": row.prev_hash,
        "hash": row.hash,
    }


def get_events(application_id: str | None = None, *, db_url: str | None = None) -> list[dict[str, Any]]:
    """Return audit events in chronological order, optionally filtered by application_id."""
    engine = get_engine(db_url)
    with Session(engine) as session:
        stmt = select(AuditEvent).order_by(AuditEvent.id.asc())
        if application_id is not None:
            stmt = stmt.where(AuditEvent.application_id == application_id)
        rows = session.execute(stmt).scalars().all()
        return [_row_to_dict(r) for r in rows]


def verify_chain(*, db_url: str | None = None) -> bool:
    """Verify the entire hash chain; returns False if any row was modified or broken."""
    engine = get_engine(db_url)
    with Session(engine) as session:
        rows = session.execute(select(AuditEvent).order_by(AuditEvent.id.asc())).scalars().all()
    expected_prev = GENESIS_HASH
    for row in rows:
        if row.prev_hash != expected_prev:
            return False
        if _compute_hash(row.prev_hash, row.payload_json) != row.hash:
            return False
        expected_prev = row.hash
    return True
