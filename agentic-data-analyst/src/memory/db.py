"""Application database (SQLite in development, PostgreSQL via DATABASE_URL).

Tables: sessions, messages, task_runs, step_log, datasets.
`messages.role` is an extra column (user / assistant) beyond the report's fields.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from src.config import settings


class Base(DeclarativeBase):
    pass


class SessionRow(Base):
    __tablename__ = "sessions"
    session_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    start_time: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    user: Mapped[str] = mapped_column(String(100), default="anonymous")


class MessageRow(Base):
    __tablename__ = "messages"
    message_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.session_id"), index=True)
    role: Mapped[str] = mapped_column(String(16), default="user")
    text: Mapped[str] = mapped_column(Text)
    time: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class TaskRun(Base):
    __tablename__ = "task_runs"
    run_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    session_id: Mapped[str] = mapped_column(ForeignKey("sessions.session_id"), index=True)
    goal: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32), default="running")
    retries: Mapped[int] = mapped_column(Integer, default=0)
    started: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    finished: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class StepLog(Base):
    __tablename__ = "step_log"
    step_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    run_id: Mapped[str] = mapped_column(ForeignKey("task_runs.run_id"), index=True)
    tool: Mapped[str] = mapped_column(String(64))
    input: Mapped[str] = mapped_column(Text)
    result: Mapped[str] = mapped_column(Text)
    time: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class DatasetRow(Base):
    __tablename__ = "datasets"
    dataset_id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), unique=True)
    s3_location: Mapped[str] = mapped_column(String(500))  # S3 URI or local path
    description: Mapped[str] = mapped_column(Text, default="")
    columns: Mapped[str] = mapped_column(Text, default="[]")  # JSON list of {name, dtype}


_engine = None


def get_engine():
    global _engine
    if _engine is None:
        url = settings.database_url
        kwargs = {}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False}
            path = url.replace("sqlite:///", "", 1)
            if path and path != ":memory:":
                Path(path).parent.mkdir(parents=True, exist_ok=True)
        _engine = create_engine(url, future=True, **kwargs)
    return _engine


def init_db() -> None:
    Base.metadata.create_all(get_engine())


def _clip(text: str, n: int = 8000) -> str:
    return text if len(text) <= n else text[:n] + f"... [{len(text) - n} chars cut]"


# ---- sessions and messages -------------------------------------------------
def create_session(user: str = "anonymous") -> str:
    sid = str(uuid.uuid4())
    with Session(get_engine()) as s:
        s.add(SessionRow(session_id=sid, user=user))
        s.commit()
    return sid


def ensure_session(session_id: str | None, user: str = "anonymous") -> str:
    if not session_id:
        return create_session(user)
    with Session(get_engine()) as s:
        if s.get(SessionRow, session_id) is None:
            s.add(SessionRow(session_id=session_id, user=user))
            s.commit()
    return session_id


def add_message(session_id: str, role: str, text: str) -> int:
    with Session(get_engine()) as s:
        row = MessageRow(session_id=session_id, role=role, text=text)
        s.add(row)
        s.commit()
        return row.message_id


def get_messages(session_id: str) -> list[dict]:
    with Session(get_engine()) as s:
        rows = s.scalars(
            select(MessageRow).where(MessageRow.session_id == session_id).order_by(MessageRow.message_id)
        ).all()
        return [{"role": r.role, "text": r.text, "time": r.time.isoformat()} for r in rows]


def recent_messages(session_id: str, n: int = 6) -> list[dict]:
    return get_messages(session_id)[-n:]


def list_sessions(limit: int = 30) -> list[dict]:
    with Session(get_engine()) as s:
        rows = s.scalars(select(SessionRow).order_by(SessionRow.start_time.desc()).limit(limit)).all()
        out = []
        for r in rows:
            first = s.scalars(
                select(MessageRow)
                .where(MessageRow.session_id == r.session_id, MessageRow.role == "user")
                .order_by(MessageRow.message_id)
                .limit(1)
            ).first()
            out.append(
                {
                    "session_id": r.session_id,
                    "start_time": r.start_time.isoformat(timespec="minutes"),
                    "title": (first.text[:48] if first else "(empty)"),
                }
            )
        return out


# ---- task runs and step log ------------------------------------------------
def start_run(session_id: str, goal: str) -> str:
    rid = str(uuid.uuid4())
    with Session(get_engine()) as s:
        s.add(TaskRun(run_id=rid, session_id=session_id, goal=goal))
        s.commit()
    return rid


def finish_run(run_id: str, status: str, retries: int) -> None:
    with Session(get_engine()) as s:
        run = s.get(TaskRun, run_id)
        if run:
            run.status, run.retries, run.finished = status, retries, datetime.utcnow()
            s.commit()


def log_step(run_id: str, tool: str, tool_input: dict | str, result: dict | str) -> None:
    to_text = lambda v: v if isinstance(v, str) else json.dumps(v, default=str)
    with Session(get_engine()) as s:
        s.add(StepLog(run_id=run_id, tool=tool, input=_clip(to_text(tool_input)), result=_clip(to_text(result))))
        s.commit()


def get_steps(run_id: str) -> list[dict]:
    with Session(get_engine()) as s:
        rows = s.scalars(select(StepLog).where(StepLog.run_id == run_id).order_by(StepLog.step_id)).all()
        return [
            {"tool": r.tool, "input": r.input, "result": r.result, "time": r.time.isoformat(timespec="seconds")}
            for r in rows
        ]


# ---- datasets --------------------------------------------------------------
def upsert_dataset(name: str, location: str, description: str, columns: list[dict]) -> dict:
    with Session(get_engine()) as s:
        row = s.scalars(select(DatasetRow).where(DatasetRow.name == name)).first()
        if row is None:
            row = DatasetRow(name=name, s3_location=location)
            s.add(row)
        row.s3_location, row.description, row.columns = location, description, json.dumps(columns)
        s.commit()
        return _dataset_dict(row)


def _dataset_dict(r: DatasetRow) -> dict:
    return {
        "dataset_id": r.dataset_id,
        "name": r.name,
        "location": r.s3_location,
        "description": r.description,
        "columns": json.loads(r.columns or "[]"),
    }


def get_dataset(name: str) -> dict | None:
    with Session(get_engine()) as s:
        row = s.scalars(select(DatasetRow).where(DatasetRow.name == name)).first()
        return _dataset_dict(row) if row else None


def list_datasets() -> list[dict]:
    with Session(get_engine()) as s:
        return [_dataset_dict(r) for r in s.scalars(select(DatasetRow).order_by(DatasetRow.name)).all()]
