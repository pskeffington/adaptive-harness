import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from .canonical import canonicalize, sha256_hex
from .config import MIGRATIONS_DIR
from .policy import utc_now

GENESIS = "0" * 64
JSON_FIELDS = ("eligible", "features", "metrics", "trajectory")
BOOLEAN_FIELDS = ("explored", "passed")
RECORD_FIELDS = (
    "experience_id", "created_at", "task_id", "task_signature", "policy_version", "secondary_version", "secondary_share",
    "arm_id", "arm_sha256", "propensity", "explored", "eligible", "features", "feature_version", "quality_signal",
    "quality", "passed", "error_class", "reward", "metrics", "trajectory",
)
COLUMNS = tuple(f"{name}_json" if name in JSON_FIELDS else name for name in RECORD_FIELDS) + ("prev_hash", "record_hash")
INSERT_EXPERIENCE = f"INSERT INTO experiences ({', '.join(COLUMNS)}) VALUES ({', '.join('?' * len(COLUMNS))})"
POLICY_COLUMNS = ("version", "parent_version", "comparator_version", "status", "confirmed", "body_json", "sha256", "reason", "created_at")
MUTABLE_POLICY_FIELDS = frozenset({"status", "confirmed", "looks_done", "quality_offset", "comparator_version", "window_start"})
MAX_LESSONS_PER_SIGNATURE = 5


def _dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _decode(row) -> dict:
    record = {"seq": row["seq"]}
    for name in RECORD_FIELDS:
        if name in JSON_FIELDS:
            record[name] = json.loads(row[f"{name}_json"])
        elif name in BOOLEAN_FIELDS:
            record[name] = bool(row[name])
        else:
            record[name] = row[name]
    return record


def record_digest(previous: str, record: dict) -> str:
    return sha256_hex(previous + canonicalize({name: record[name] for name in RECORD_FIELDS}))


class Store:
    def __init__(self, path: str, now=utc_now):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.now = now
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA busy_timeout = 5000")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.execute("PRAGMA synchronous = NORMAL")
        self._migrate()
        self._head = self._load_head()

    def _migrate(self) -> None:
        self.conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)")
        applied = set(self.migrations())
        for file in sorted(MIGRATIONS_DIR.glob("*.sql")):
            if file.name in applied:
                continue
            with self.transaction() as conn:
                for statement in file.read_text(encoding="utf-8").split(";"):
                    if statement.strip():
                        conn.execute(statement)
                conn.execute("INSERT INTO schema_migrations VALUES (?, ?)", (file.name, self.now()))

    @contextmanager
    def transaction(self):
        with self.lock:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield self.conn
            except BaseException:
                self.conn.execute("ROLLBACK")
                raise
            self.conn.execute("COMMIT")

    def _all(self, sql, parameters=()) -> list:
        with self.lock:
            return self.conn.execute(sql, parameters).fetchall()

    def _one(self, sql, parameters=()):
        with self.lock:
            return self.conn.execute(sql, parameters).fetchone()

    def migrations(self) -> list:
        return [row["version"] for row in self._all("SELECT version FROM schema_migrations ORDER BY version")]

    def ping(self) -> bool:
        return self._one("SELECT 1")[0] == 1

    def _load_head(self) -> str:
        row = self._one("SELECT record_hash FROM experiences ORDER BY seq DESC LIMIT 1") or self._one("SELECT record_hash FROM chain_anchor")
        return row["record_hash"] if row else GENESIS

    def append_experience(self, record: dict) -> tuple:
        with self.lock:
            digest = record_digest(self._head, record)
            values = [
                _dumps(record[name]) if name in JSON_FIELDS else int(record[name]) if name in BOOLEAN_FIELDS else record[name]
                for name in RECORD_FIELDS
            ]
            with self.transaction() as conn:
                seq = conn.execute(INSERT_EXPERIENCE, (*values, self._head, digest)).lastrowid
            self._head = digest
            return seq, digest

    def experience(self, experience_id: str):
        row = self._one("SELECT * FROM experiences WHERE experience_id = ?", (experience_id,))
        return {**_decode(row), "record_hash": row["record_hash"]} if row else None

    def recent_experiences(self, limit: int) -> list:
        return [_decode(row) for row in reversed(self._all("SELECT * FROM experiences ORDER BY seq DESC LIMIT ?", (limit,)))]

    def pair_experiences(self, pair, after: int, limit: int) -> list:
        rows = self._all(
            "SELECT * FROM experiences WHERE policy_version = ? AND secondary_version IS ? AND seq > ? ORDER BY seq DESC LIMIT ?", (*pair, after, limit)
        )
        return [_decode(row) for row in reversed(rows)]

    def policy_experiences(self, version: int, after: int, until: int) -> list:
        rows = self._all("SELECT * FROM experiences WHERE policy_version = ? AND seq > ? AND seq <= ? ORDER BY seq", (version, after, until))
        return [_decode(row) for row in rows]

    def experience_count(self) -> int:
        return self._one("SELECT COUNT(*) FROM experiences")[0]

    def verify_chain(self) -> dict:
        anchor = self._one("SELECT seq, record_hash FROM chain_anchor")
        previous, count = (anchor["record_hash"] if anchor else GENESIS), 0
        with self.lock:
            for row in self.conn.execute("SELECT * FROM experiences ORDER BY seq"):
                if row["prev_hash"] != previous or record_digest(previous, _decode(row)) != row["record_hash"]:
                    return {"valid": False, "records": count, "first_invalid_seq": row["seq"], "head": None}
                previous, count = row["record_hash"], count + 1
        return {"valid": True, "records": count, "first_invalid_seq": None, "head": previous}

    def prune(self, keep: int) -> int:
        with self.transaction() as conn:
            row = conn.execute("SELECT seq, record_hash FROM experiences ORDER BY seq DESC LIMIT 1 OFFSET ?", (keep,)).fetchone()
            if row is None:
                return 0
            conn.execute(
                "INSERT INTO chain_anchor VALUES (1, ?, ?) ON CONFLICT (anchor_id) DO UPDATE SET seq = excluded.seq, record_hash = excluded.record_hash",
                (row["seq"], row["record_hash"]),
            )
            return conn.execute("DELETE FROM experiences WHERE seq <= ?", (row["seq"],)).rowcount

    def add_feedback(self, experience_id: str, source: str, value: float) -> bool:
        with self.transaction() as conn:
            return conn.execute("INSERT OR IGNORE INTO feedback VALUES (?, ?, ?, ?)", (experience_id, source, value, self.now())).rowcount == 1

    def feedback(self, experience_id: str) -> list:
        rows = self._all("SELECT source, value FROM feedback WHERE experience_id = ? ORDER BY source", (experience_id,))
        return [(row["source"], row["value"]) for row in rows]

    def feedback_since(self, seq: int) -> dict:
        grouped = {}
        rows = self._all(
            "SELECT f.experience_id, f.source, f.value FROM feedback f JOIN experiences e USING (experience_id) "
            "WHERE e.seq >= ? ORDER BY f.experience_id, f.source",
            (seq,),
        )
        for row in rows:
            grouped.setdefault(row["experience_id"], []).append((row["source"], row["value"]))
        return grouped

    def policy(self, version: int):
        row = self._one("SELECT * FROM policies WHERE version = ?", (version,))
        return dict(row) if row else None

    def policy_with_status(self, status: str):
        row = self._one("SELECT * FROM policies WHERE status = ?", (status,))
        return dict(row) if row else None

    def next_policy_version(self) -> int:
        return self._one("SELECT COALESCE(MAX(version), 0) + 1 FROM policies")[0]

    def policy_epoch(self) -> int:
        return self._one("SELECT COALESCE(MAX(event_id), 0) FROM policy_events")[0]

    def policy_transition(self, event, updates=(), insert=None) -> None:
        version, name, detail, created_at = event
        with self.transaction() as conn:
            for target, fields in updates:
                self._update_policy(conn, target, fields)
            if insert is not None:
                conn.execute(
                    f"INSERT INTO policies ({', '.join(POLICY_COLUMNS)}) VALUES ({', '.join('?' * len(POLICY_COLUMNS))})",
                    [insert[column] for column in POLICY_COLUMNS],
                )
            conn.execute("INSERT INTO policy_events (version, event, detail_json, created_at) VALUES (?, ?, ?, ?)", (version, name, _dumps(detail), created_at))

    def update_policy(self, version: int, fields: dict) -> None:
        with self.transaction() as conn:
            self._update_policy(conn, version, fields)

    @staticmethod
    def _update_policy(conn, version, fields) -> None:
        if not set(fields) <= MUTABLE_POLICY_FIELDS:
            raise ValueError("immutable policy field")
        assignments = ", ".join(f"{name} = ?" for name in fields)
        conn.execute(f"UPDATE policies SET {assignments} WHERE version = ?", (*fields.values(), version))

    def policy_history(self, limit: int) -> list:
        rows = self._all("SELECT version, parent_version, status, confirmed, quality_offset, sha256, reason, created_at FROM policies ORDER BY version DESC LIMIT ?", (limit,))
        return [dict(row) for row in rows]

    def policy_events(self, limit: int) -> list:
        rows = self._all("SELECT event_id, version, event, detail_json, created_at FROM policy_events ORDER BY event_id DESC LIMIT ?", (limit,))
        return [
            {"event_id": row["event_id"], "version": row["version"], "event": row["event"], "detail": json.loads(row["detail_json"]), "created_at": row["created_at"]}
            for row in rows
        ]

    def add_lesson(self, signature: str, text: str) -> None:
        with self.transaction() as conn:
            conn.execute("INSERT OR IGNORE INTO lessons (task_signature, text, created_at) VALUES (?, ?, ?)", (signature, text, self.now()))
            conn.execute(
                "DELETE FROM lessons WHERE task_signature = ? AND lesson_id NOT IN "
                "(SELECT lesson_id FROM lessons WHERE task_signature = ? ORDER BY lesson_id DESC LIMIT ?)",
                (signature, signature, MAX_LESSONS_PER_SIGNATURE),
            )

    def lessons(self, signature: str, limit: int) -> list:
        return [row["text"] for row in self._all("SELECT text FROM lessons WHERE task_signature = ? ORDER BY lesson_id DESC LIMIT ?", (signature, limit))]

    def add_recovery(self, error_class: str, arm_id: str, reward: float) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO recovery_stats VALUES (?, ?, 1, ?) ON CONFLICT (error_class, arm_id) "
                "DO UPDATE SET pulls = pulls + 1, reward_sum = reward_sum + excluded.reward_sum",
                (error_class, arm_id, reward),
            )

    def recovery_stats(self, error_class: str) -> dict:
        rows = self._all("SELECT arm_id, pulls, reward_sum FROM recovery_stats WHERE error_class = ?", (error_class,))
        return {row["arm_id"]: (row["pulls"], row["reward_sum"]) for row in rows}

    def add_tool_outcome(self, capability: str, tool: str, success: bool) -> None:
        with self.transaction() as conn:
            conn.execute(
                "INSERT INTO tool_stats VALUES (?, ?, ?, ?) ON CONFLICT (capability, tool) "
                "DO UPDATE SET successes = successes + excluded.successes, failures = failures + excluded.failures",
                (capability, tool, int(success), int(not success)),
            )

    def tool_stats(self, capability: str) -> dict:
        rows = self._all("SELECT tool, successes, failures FROM tool_stats WHERE capability = ?", (capability,))
        return {row["tool"]: (row["successes"], row["failures"]) for row in rows}

    def close(self) -> None:
        with self.lock:
            self.conn.close()
