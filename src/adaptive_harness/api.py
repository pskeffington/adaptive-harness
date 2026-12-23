import collections
import hmac
import ipaddress
import json
import os
import threading
import time
from concurrent.futures import TimeoutError as FutureTimeout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from .aqc import AqcImportError, task_from_aqc
from .canonical import parse_strict
from .config import load_schema
from .engine import NoEligibleArm
from .policy import PolicyRejected
from .schema import validate
from .scheduler import DeadlineExceeded, Overloaded
from .task import Task, TaskValidationError
from .text import approx_tokens

TOKEN_ENV = "AH_API_TOKEN"


class ApiError(Exception):
    def __init__(self, status, code, message, headers=None):
        super().__init__(message)
        self.status, self.code, self.headers = status, code, headers or {}


class SourceRateLimiter:
    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute = per_minute
        self.clock = clock
        self.events = collections.defaultdict(collections.deque)
        self.lock = threading.Lock()

    def allow(self, source: str) -> bool:
        with self.lock:
            now = self.clock()
            window = self.events[source]
            while window and now - window[0] > 60.0:
                window.popleft()
            if len(window) >= self.per_minute:
                return False
            window.append(now)
            return True


class HarnessApp:
    def __init__(self, runtime, token=None):
        self.runtime = runtime
        self.token = token if token is not None else os.environ.get(TOKEN_ENV, "")
        self.limiter = SourceRateLimiter(runtime.config.feedback["rate_limit_per_source_per_min"])
        self.feedback_lock = threading.Lock()

    def authorized(self, header: str) -> bool:
        if not self.token:
            return True
        return hmac.compare_digest(header.encode("utf-8"), f"Bearer {self.token}".encode("utf-8"))

    def run_task(self, body: dict) -> dict:
        errors = validate(load_schema("task-request"), body)
        if errors:
            raise ApiError(422, "invalid_request", "; ".join(errors[:5]))
        try:
            if "task" in body:
                task = Task.from_dict(body["task"])
            else:
                spec = body["aqc"]
                task = task_from_aqc(spec["package"], spec["task_id"], spec.get("inputs"))
        except (TaskValidationError, AqcImportError, KeyError, TypeError) as error:
            raise ApiError(422, "invalid_task", str(error)[:500]) from None
        timeout = float(body.get("timeout_s", self.runtime.config.scheduler["default_timeout_s"]))
        deadline = time.monotonic() + timeout
        estimate = approx_tokens(task.objective) + sum(approx_tokens(c) for c in task.context)
        try:
            future = self.runtime.scheduler.submit(lambda: self.runtime.engine.execute(task, deadline), estimate, deadline)
        except Overloaded as error:
            raise ApiError(429, "overloaded", str(error), {"Retry-After": "1"}) from None
        try:
            return future.result(timeout=timeout + 1.0).to_dict()
        except FutureTimeout:
            raise ApiError(504, "deadline_exceeded", "task did not finish before its deadline") from None
        except DeadlineExceeded as error:
            raise ApiError(504, "deadline_exceeded", str(error)) from None
        except NoEligibleArm as error:
            raise ApiError(422, "no_eligible_arm", str(error)) from None

    def feedback(self, body: dict) -> dict:
        errors = validate(load_schema("feedback-request"), body)
        if errors:
            raise ApiError(422, "invalid_request", "; ".join(errors[:5]))
        if not self.limiter.allow(body["source"]):
            raise ApiError(429, "rate_limited", "feedback rate limit reached for this source", {"Retry-After": "60"})
        store = self.runtime.store
        with self.feedback_lock:
            record = store.experience(body["experience_id"])
            if record is None:
                raise ApiError(404, "not_found", "unknown experience")
            previous = store.feedback_for([record["experience_id"]]).get(record["experience_id"], [])
            if not store.add_feedback(record["experience_id"], body["source"], float(body["value"])):
                raise ApiError(409, "duplicate_feedback", "this source already rated the experience")
            current = previous + [float(body["value"])]
            applied = self.runtime.learner.apply_feedback(record, previous, current)
        return {"accepted": True, "applied_to_learner": applied}

    def policy(self) -> dict:
        registry = self.runtime.registry
        active = registry.active()
        body = registry.body(active.version)
        return {"active_version": active.version, "parent_version": body["parent_version"], "training": body["training"],
                "history": self.runtime.store.policy_history(20), "events": self.runtime.store.policy_events(20)}

    def rollback(self, body: dict) -> dict:
        reason = str(body.get("reason", "operator_request"))[:200]
        try:
            restored = self.runtime.registry.rollback(reason, {"source": "api"})
        except PolicyRejected as error:
            raise ApiError(409, "rollback_unavailable", str(error)) from None
        self.runtime.learner.rebuild()
        return {"restored_version": restored}

    def learn(self) -> dict:
        return self.runtime.learner.step()

    def ready(self) -> dict:
        checks = {"database": self.runtime.store.ping(), "policy": self.runtime.store.active_policy_version() is not None}
        return {"status": "ready" if all(checks.values()) else "not_ready", "checks": checks, "migrations": self.runtime.store.migrations()}


def make_handler(app: HarnessApp):
    max_body = app.runtime.config.api["max_body_bytes"]

    class Handler(BaseHTTPRequestHandler):
        server_version = f"adaptive-harness/{__version__}"
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def _send(self, status, payload, content_type="application/json", headers=None):
            data = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def _fail(self, error: ApiError):
            app.runtime.metrics.inc("ah_api_errors_total", code=error.code)
            self._send(error.status, {"error": {"code": error.code, "message": str(error)}}, headers=error.headers)

        def _body(self) -> dict:
            length = self.headers.get("Content-Length")
            if length is None:
                raise ApiError(411, "length_required", "Content-Length is required")
            try:
                size = int(length)
            except ValueError:
                raise ApiError(400, "invalid_length", "Content-Length must be an integer") from None
            if size < 0 or size > max_body:
                self.close_connection = True
                raise ApiError(413, "payload_too_large", f"request body exceeds {max_body} bytes")
            if (self.headers.get("Content-Type") or "").split(";")[0].strip() != "application/json":
                raise ApiError(415, "unsupported_media_type", "Content-Type must be application/json")
            try:
                body = parse_strict(self.rfile.read(size))
            except (ValueError, UnicodeDecodeError):
                raise ApiError(400, "invalid_json", "request body is not strict JSON") from None
            if not isinstance(body, dict):
                raise ApiError(400, "invalid_json", "request body must be an object")
            return body

        def _route(self, method):
            path = self.path.split("?", 1)[0]
            if method == "GET" and path == "/health":
                return 200, {"status": "ok", "service": "adaptive-harness", "version": __version__}
            if method == "GET" and path == "/ready":
                result = app.ready()
                return (200 if result["status"] == "ready" else 503), result
            if not app.authorized(self.headers.get("Authorization", "")):
                raise ApiError(401, "unauthorized", "missing or invalid bearer token", {"WWW-Authenticate": "Bearer"})
            routes = {
                ("GET", "/metrics"): lambda: (200, app.runtime.metrics.render().encode("utf-8")),
                ("GET", "/v1/policy"): lambda: (200, app.policy()),
                ("POST", "/v1/tasks"): lambda: (200, app.run_task(self._body())),
                ("POST", "/v1/feedback"): lambda: (202, app.feedback(self._body())),
                ("POST", "/v1/policy/rollback"): lambda: (200, app.rollback(self._body())),
                ("POST", "/v1/learn"): lambda: (200, app.learn()),
            }
            handler = routes.get((method, path))
            if handler is None:
                raise ApiError(404, "not_found", "unknown route")
            return handler()

        def _handle(self, method):
            try:
                status, payload = self._route(method)
                content_type = "text/plain; version=0.0.4" if isinstance(payload, bytes) else "application/json"
                self._send(status, payload, content_type)
            except ApiError as error:
                self._fail(error)
            except Exception as error:
                app.runtime.logger.log("api_error", path=self.path.split("?", 1)[0], reason=type(error).__name__)
                self._fail(ApiError(500, "internal_error", "internal error"))

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

    return Handler


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def create_server(app: HarnessApp, host: str, port: int) -> ThreadingHTTPServer:
    if not is_loopback(host) and not app.token:
        raise RuntimeError(f"{TOKEN_ENV} must be set when binding a non-loopback address")
    server = ThreadingHTTPServer((host, port), make_handler(app))
    server.daemon_threads = True
    return server
