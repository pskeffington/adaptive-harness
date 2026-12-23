import json
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path

from .canonical import canonicalize, sha256_hex
from .config import MIGRATIONS_DIR
from .policy import utc_now

GENESIS = "0" * 64
HASHED_FIELDS = (
    "experience_id", "created_at", "task_id", "task_signature", "kind", "policy_version", "arm_id", "propensity",
    "explored", "eligible", "features", "feature_version", "verifier_score", "success", "passed", "verified",
    "error_class", "quality", "reward", "metrics", "trajectory",
)
MAX_REFLECTIONS_PER_SIGNATURE = 5


def _dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


class Store:
    def __init__(self, path: str):
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.conn.execute("PRAGMA foreign_keys = ON")
            self.conn.execute("PRAGMA busy_timeout = 5000")
            if path != ":memory:":
                self.conn.execute("PRAGMA journal_mode = WAL")
                self.conn.execute("PRAGMA synchronous = NORMAL")
        self._migrate()
        row = self.conn.execute("SELECT record_hash FROM experiences ORDER BY seq DESC LIMIT 1").fetchone()
        self._last_hash = row["record_hash"] if row else GENESIS

    def _migrate(self) -> None:
        with self.lock:
            self.conn.execute("CREATE TABLE IF NOT EXISTS schema_migrations (version TEXT PRIMARY KEY, applied_at TEXT NOT NULL)")
            applied = {row["version"] for row in self.conn.execute("SELECT version FROM schema_migrations")}
            for file in sorted(MIGRATIONS_DIR.glob("*.sql")):
                if file.name in applied:
                    continue
                with self.transaction():
                    for statement in file.read_text(encoding="utf-8").split(";"):
                        if statement.strip():
                            self.conn.execute(statement)
                    self.conn.execute("INSERT INTO schema_migrations VALUES (?, ?)", (file.name, utc_now()))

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

    def migrations(self) -> list:
        return [row["version"] for row in self.conn.execute("SELECT version FROM schema_migrations ORDER BY version")]

    def ping(self) -> bool:
        with self.lock:
            return self.conn.execute("SELECT 1").fetchone()[0] == 1

    def append_experience(self, record: dict) -> int:
        body = {name: record[name] for name in HASHED_FIELDS}
        with self.transaction() as conn:
            prev = self._last_hash
            digest = sha256_hex(prev + canonicalize(body))
            cursor = conn.execute(
                "INSERT INTO experiences (experience_id, created_at, task_id, task_signature, kind, policy_version, arm_id, "
                "propensity, explored, eligible_json, features_json, feature_version, verifier_score, success, passed, verified, "
                "error_class, quality, reward, metrics_json, trajectory_json, prev_hash, record_hash) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    body["experience_id"], body["created_at"], body["task_id"], body["task_signature"], body["kind"],
                    body["policy_version"], body["arm_id"], body["propensity"], int(body["explored"]), _dumps(body["eligible"]),
                    _dumps(body["features"]), body["feature_version"], body["verifier_score"], int(body["success"]),
                    int(body["passed"]), int(body["verified"]), body["error_class"], body["quality"], body["reward"],
                    _dumps(body["metrics"]), _dumps(body["trajectory"]), prev, digest,
                ),
            )
            self._last_hash = digest
            return cursor.lastrowid

    @staticmethod
    def _experience(row) -> dict:
        return {
            "seq": row["seq"],
            "experience_id": row["experience_id"],
            "created_at": row["created_at"],
            "task_id": row["task_id"],
            "task_signature": row["task_signature"],
            "kind": row["kind"],
            "policy_version": row["policy_version"],
            "arm_id": row["arm_id"],
            "propensity": row["propensity"],
            "explored": bool(row["explored"]),
            "eligible": json.loads(row["eligible_json"]),
            "features": json.loads(row["features_json"]),
            "feature_version": row["feature_version"],
            "verifier_score": row["verifier_score"],
            "success": bool(row["success"]),
            "passed": bool(row["passed"]),
            "verified": bool(row["verified"]),
            "error_class": row["error_class"],
            "quality": row["quality"],
            "reward": row["reward"],
            "metrics": json.loads(row["metrics_json"]),
            "trajectory": json.loads(row["trajectory_json"]),
        }

    def experience(self, experience_id: str):
        with self.lock:
            row = self.conn.execute("SELECT * FROM experiences WHERE experience_id = ?", (experience_id,)).fetchone()
        return self._experience(row) if row else None

    def recent_decisions(self, limit: int) -> list:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM experiences WHERE kind = 'decision' ORDER BY seq DESC LIMIT ?", (limit,)
            ).fetchall()
        return [self._experience(row) for row in reversed(rows)]

    def experience_count(self) -> int:
        with self.lock:
            return self.conn.execute("SELECT COUNT(*) FROM experiences").fetchone()[0]

    def pass_rate(self, policy_version: int, limit: int):
        with self.lock:
            rows = self.conn.execute(
                "SELECT passed FROM experiences WHERE policy_version = ? AND kind = 'decision' AND verified = 1 "
                "ORDER BY seq DESC LIMIT ?",
                (policy_version, limit),
            ).fetchall()
        return sum(row[0] for row in rows) / len(rows) if rows else None

    def verify_chain(self) -> dict:
        previous = GENESIS
        count = 0
        with self.lock:
            rows = self.conn.execute("SELECT * FROM experiences ORDER BY seq").fetchall()
        for row in rows:
            record = self._experience(row)
            body = {name: record[name] for name in HASHED_FIELDS}
            expected = sha256_hex(previous + canonicalize(body))
            if row["prev_hash"] != previous or row["record_hash"] != expected:
                return {"valid": False, "records": count, "first_invalid_seq": row["seq"]}
            previous = row["record_hash"]
            count += 1
        return {"valid": True, "records": count, "first_invalid_seq": None, "head": previous}

    def add_feedback(self, experience_id: str, source: str, value: float) -> bool:
        with self.transaction() as conn:
            cursor = conn.execute(
                "INSERT OR IGNORE INTO feedback (experience_id, source, value, created_at) VALUES (?, ?, ?, ?)",
                (experience_id, source, value, utc_now()),
            )
            return cursor.rowcount == 1

    def feedback_for(self, experience_ids) -> dict:
        result = {}
        ids = list(experience_ids)
        with self.lock:
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                marks = ",".join("?" * len(chunk))
                for row in self.conn.execute(f"SELECT experience_id, value FROM feedback WHERE experience_id IN ({marks})", chunk):
                    result.setdefault(row["experience_id"], []).append(row["value"])
        return result

    def active_policy_version(self):
        with self.lock:
            row = self.conn.execute("SELECT version FROM policies WHERE status = 'active'").fetchone()
        return row["version"] if row else None

    def max_policy_version(self) -> int:
        with self.lock:
            return self.conn.execute("SELECT COALESCE(MAX(version), 0) FROM policies").fetchone()[0]

    def policy(self, version: int):
        with self.lock:
            row = self.conn.execute("SELECT * FROM policies WHERE version = ?", (version,)).fetchone()
        return dict(row) if row else None

    def policy_history(self, limit: int = 50) -> list:
        with self.lock:
            rows = self.conn.execute(
                "SELECT version, parent_version, status, sha256, reason, created_at FROM policies ORDER BY version DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def policy_events(self, limit: int = 100) -> list:
        with self.lock:
            rows = self.conn.execute("SELECT * FROM policy_events ORDER BY event_id DESC LIMIT ?", (limit,)).fetchall()
        return [{**dict(row), "detail_json": json.loads(row["detail_json"])} for row in rows]

    def activate_policy(self, version, parent_version, body_json, digest, reason, event, detail) -> None:
        now = utc_now()
        with self.transaction() as conn:
            conn.execute("UPDATE policies SET status = 'retired' WHERE status = 'active'")
            conn.execute(
                "INSERT INTO policies (version, parent_version, status, body_json, sha256, reason, created_at) VALUES (?, ?, 'active', ?, ?, ?, ?)",
                (version, parent_version, body_json, digest, reason, now),
            )
            conn.execute("INSERT INTO policy_events (version, event, detail_json, created_at) VALUES (?, ?, ?, ?)", (version, event, _dumps(detail), now))

    def rollback_policy(self, version, parent_version, reason, detail) -> None:
        now = utc_now()
        with self.transaction() as conn:
            conn.execute("UPDATE policies SET status = 'rolled_back' WHERE version = ?", (version,))
            conn.execute("UPDATE policies SET status = 'active' WHERE version = ?", (parent_version,))
            conn.execute(
                "INSERT INTO policy_events (version, event, detail_json, created_at) VALUES (?, 'rolled_back', ?, ?)",
                (version, _dumps({"reason": reason, "restored": parent_version, **detail}), now),
            )

    def add_reflection(self, signature: str, text: str) -> None:
        with self.transaction() as conn:
            conn.execute("INSERT INTO reflections (task_signature, text, created_at) VALUES (?, ?, ?)", (signature, text, utc_now()))
            conn.execute(
                "DELETE FROM reflections WHERE task_signature = ? AND reflection_id NOT IN "
                "(SELECT reflection_id FROM reflections WHERE task_signature = ? ORDER BY reflection_id DESC LIMIT ?)",
                (signature, signature, MAX_REFLECTIONS_PER_SIGNATURE),
            )

    def reflections(self, signature: str, limit: int = 3) -> list:
        with self.lock:
            rows = self.conn.execute(
                "SELECT text FROM reflections WHERE task_signature = ? ORDER BY reflection_id DESC LIMIT ?", (signature, limit)
            ).fetchall()
        return [row["text"] for row in rows]

    def _bump(self, table, key_columns, key, success) -> None:
        column = "successes" if success else "failures"
        with self.transaction() as conn:
            conn.execute(
                f"INSERT INTO {table} ({key_columns[0]}, {key_columns[1]}, {column}) VALUES (?, ?, 1) "
                f"ON CONFLICT ({key_columns[0]}, {key_columns[1]}) DO UPDATE SET {column} = {column} + 1",
                key,
            )

    def _stats(self, table, key_column, value_column, key) -> dict:
        with self.lock:
            rows = self.conn.execute(f"SELECT {value_column}, successes, failures FROM {table} WHERE {key_column} = ?", (key,)).fetchall()
        return {row[0]: (row[1], row[2]) for row in rows}

    def bump_recovery(self, error_class, arm_id, success) -> None:
        self._bump("recovery_stats", ("error_class", "arm_id"), (error_class, arm_id), success)

    def recovery_stats(self, error_class) -> dict:
        return self._stats("recovery_stats", "error_class", "arm_id", error_class)

    def bump_tool(self, capability, tool, success) -> None:
        self._bump("tool_stats", ("capability", "tool"), (capability, tool), success)

    def tool_stats(self, capability) -> dict:
        return self._stats("tool_stats", "capability", "tool", capability)

    def close(self) -> None:
        with self.lock:
            self.conn.close()
