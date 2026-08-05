from __future__ import annotations

import sqlite3
from pathlib import Path

from explanation_reward_benchmark.schemas import ModelRequest, ModelResponse


class ResponseCache:
    """A resumable SQLite cache keyed by canonical model requests."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS responses (
                    cache_key TEXT PRIMARY KEY,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def get(self, request: ModelRequest) -> ModelResponse | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT response_json FROM responses WHERE cache_key = ?",
                (request.cache_key(),),
            ).fetchone()
        if row is None:
            return None
        response = ModelResponse.model_validate_json(row[0])
        return response.model_copy(update={"cached": True})

    def put(self, request: ModelRequest, response: ModelResponse) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT OR IGNORE INTO responses(cache_key, response_json)
                VALUES (?, ?)
                """,
                (request.cache_key(), response.model_dump_json()),
            )

    def count(self) -> int:
        with self._connect() as connection:
            row = connection.execute("SELECT COUNT(*) FROM responses").fetchone()
        return int(row[0])

    def total_cost_usd(self) -> float:
        """Return the cost of unique paid responses stored in this cache."""

        with self._connect() as connection:
            rows = connection.execute("SELECT response_json FROM responses").fetchall()
        return sum(
            ModelResponse.model_validate_json(row[0]).cost_usd
            for row in rows
        )
