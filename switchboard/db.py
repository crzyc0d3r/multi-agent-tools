"""Postgres access. A single pool, plain SQL, no ORM.

The router's read path must not touch the network and must not do per-request
query planning against a cold cache -- the whole index for the live fit is small
enough to hold in memory and is refreshed on a timer, not per request.
"""

from __future__ import annotations

import atexit
import json
from contextlib import contextmanager
from typing import Any, Iterator

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from switchboard.config import settings

_pool: ConnectionPool | None = None


def pool() -> ConnectionPool:
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            settings.dsn,
            min_size=1,
            max_size=8,
            kwargs={"row_factory": dict_row},
            open=True,
        )
        # Without this a short-lived CLI process (catalog sync, the scheduler's
        # one-shot jobs) exits with the pool's worker threads still running and
        # prints a wall of "couldn't stop thread" warnings over its own output.
        atexit.register(close)
    return _pool


def close() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None


@contextmanager
def conn() -> Iterator[psycopg.Connection]:
    with pool().connection() as c:
        yield c


def fetchall(sql: str, params: tuple | dict | None = None) -> list[dict]:
    with conn() as c, c.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchall()


def fetchone(sql: str, params: tuple | dict | None = None) -> dict | None:
    with conn() as c, c.cursor() as cur:
        cur.execute(sql, params)
        return cur.fetchone()


def execute(sql: str, params: tuple | dict | None = None) -> None:
    with conn() as c, c.cursor() as cur:
        cur.execute(sql, params)


def jsonb(value: Any) -> str:
    return json.dumps(value, default=str)
