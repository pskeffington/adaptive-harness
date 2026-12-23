import json
import queue
import subprocess
import threading
import time
from dataclasses import dataclass

from . import __version__
from .canonical import parse_strict
from .schema import SchemaError, validate

SUPPORTED_PROTOCOL_VERSIONS = ("2025-06-18", "2025-03-26", "2024-11-05")
MAX_TOOL_OUTPUT_CHARS = 32_000
MAX_LIST_PAGES = 10


class McpError(Exception):
    pass


@dataclass(frozen=True)
class ToolResult:
    text: str
    is_error: bool
    structured: object


class McpStdioClient:
    def __init__(self, name, command, allowed_tools, timeout_s: float = 10.0, max_message_bytes: int = 1_048_576, env=None):
        self.name = name
        self.command = list(command)
        self.allowed = frozenset(allowed_tools)
        self.timeout_s = timeout_s
        self.max_message_bytes = max_message_bytes
        self.env = env
        self.process = None
        self.messages = queue.Queue()
        self.next_id = 0
        self.call_lock = threading.Lock()
        self.write_lock = threading.Lock()
        self.tools = {}
        self.protocol_version = None
        self.server_info = {}

    def start(self) -> "McpStdioClient":
        self.process = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=self.env)
        threading.Thread(target=self._read, name=f"mcp-{self.name}", daemon=True).start()
        result = self._request("initialize", {
            "protocolVersion": SUPPORTED_PROTOCOL_VERSIONS[0],
            "capabilities": {},
            "clientInfo": {"name": "adaptive-harness", "version": __version__},
        })
        version = result.get("protocolVersion")
        if version not in SUPPORTED_PROTOCOL_VERSIONS:
            self.close()
            raise McpError(f"server negotiated unsupported protocol version {version!r}")
        self.protocol_version = version
        self.server_info = result.get("serverInfo") or {}
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.list_tools()
        return self

    def _read(self) -> None:
        stream = self.process.stdout
        while True:
            line = stream.readline(self.max_message_bytes + 1)
            if not line:
                self.messages.put(None)
                return
            if len(line) > self.max_message_bytes and not line.endswith(b"\n"):
                while line and not line.endswith(b"\n"):
                    line = stream.readline(self.max_message_bytes)
                self.messages.put({"_oversize": True})
                continue
            try:
                self.messages.put(parse_strict(line))
            except ValueError:
                continue

    def _send(self, message: dict) -> None:
        data = (json.dumps(message, ensure_ascii=False) + "\n").encode("utf-8")
        with self.write_lock:
            try:
                self.process.stdin.write(data)
                self.process.stdin.flush()
            except (BrokenPipeError, OSError, ValueError) as error:
                raise McpError("server input stream is closed") from error

    def _request(self, method: str, params: dict) -> dict:
        with self.call_lock:
            self.next_id += 1
            request_id = self.next_id
            self._send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
            deadline = time.monotonic() + self.timeout_s
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise McpError(f"{method} timed out")
                try:
                    message = self.messages.get(timeout=remaining)
                except queue.Empty:
                    raise McpError(f"{method} timed out") from None
                if message is None:
                    raise McpError("server closed the connection")
                if message.get("_oversize"):
                    raise McpError("server message exceeded the size limit")
                if not isinstance(message, dict):
                    continue
                if "method" in message and "id" in message:
                    if message["method"] == "ping":
                        self._send({"jsonrpc": "2.0", "id": message["id"], "result": {}})
                    else:
                        self._send({"jsonrpc": "2.0", "id": message["id"], "error": {"code": -32601, "message": "method not supported by client"}})
                    continue
                if message.get("id") != request_id:
                    continue
                if "error" in message:
                    error = message["error"] if isinstance(message["error"], dict) else {}
                    raise McpError(f"{method} failed: {str(error.get('message', 'error'))[:200]}")
                result = message.get("result")
                return result if isinstance(result, dict) else {}

    def list_tools(self) -> dict:
        tools, cursor = {}, None
        for _ in range(MAX_LIST_PAGES):
            result = self._request("tools/list", {"cursor": cursor} if cursor else {})
            for tool in result.get("tools") or []:
                if isinstance(tool, dict) and tool.get("name") in self.allowed:
                    tools[tool["name"]] = tool
            cursor = result.get("nextCursor")
            if not cursor:
                break
        self.tools = tools
        return tools

    def call_tool(self, name: str, arguments: dict) -> ToolResult:
        if name not in self.allowed:
            raise McpError(f"tool {name} is not allowlisted")
        tool = self.tools.get(name)
        if tool is None:
            raise McpError(f"tool {name} is not offered by server {self.name}")
        if not isinstance(arguments, dict):
            raise McpError("tool arguments must be an object")
        schema = tool.get("inputSchema") or {"type": "object"}
        try:
            errors = validate(schema, arguments)
        except (SchemaError, KeyError, TypeError) as error:
            raise McpError(f"tool {name} input schema is unsupported") from error
        if errors:
            raise McpError(f"arguments rejected: {errors[0]}")
        result = self._request("tools/call", {"name": name, "arguments": arguments})
        content = result.get("content") or []
        text = "\n".join(str(item.get("text", "")) for item in content if isinstance(item, dict) and item.get("type") == "text")
        return ToolResult(text[:MAX_TOOL_OUTPUT_CHARS], bool(result.get("isError")), result.get("structuredContent"))

    def openai_tool(self, name: str) -> dict:
        tool = self.tools[name]
        return {"type": "function", "function": {
            "name": name,
            "description": str(tool.get("description", ""))[:1024],
            "parameters": tool.get("inputSchema") or {"type": "object"},
        }}

    def close(self) -> None:
        if self.process is None:
            return
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
