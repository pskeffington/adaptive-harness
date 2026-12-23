import json
import random
import threading
import time
from dataclasses import dataclass

from .canonical import parse_strict, sha256_hex
from .mcp import McpError
from .sandbox import EvaluationTimeout


class ToolUnavailable(Exception):
    pass


@dataclass(frozen=True)
class ToolSelection:
    definitions: tuple
    capabilities: dict


class ToolBroker:
    def __init__(self, config, clients, store, seed: int = 0, clock=time.perf_counter):
        self.capabilities = config.mcp["tool_capabilities"]
        self.limit = config.mcp["max_tool_calls"]
        self.clients = clients
        self.store = store
        self.clock = clock
        self.rng = random.Random(seed)
        self.lock = threading.Lock()

    def _owner(self, tool: str):
        return next((client for client in self.clients.values() if tool in client.tools), None)

    def _sample(self, capability: str, candidates):
        stats = self.store.tool_stats(capability)
        with self.lock:
            draws = [self.rng.betavariate(1 + stats.get(tool, (0, 0))[0], 1 + stats.get(tool, (0, 0))[1]) for tool in candidates]
        return candidates[draws.index(max(draws))]

    def select(self, required) -> ToolSelection:
        chosen = {}
        for capability in required:
            candidates = [tool for tool in self.capabilities.get(capability, ()) if self._owner(tool)]
            if not candidates:
                raise ToolUnavailable(f"no connected MCP tool provides {capability}")
            chosen[candidates[0] if len(candidates) == 1 else self._sample(capability, candidates)] = capability
        return ToolSelection(tuple(self._owner(tool).definition(tool) for tool in chosen), chosen)

    def repeatable(self, tool: str) -> bool:
        owner = self._owner(tool)
        return owner is None or tool in owner.idempotent

    def invoke(self, call: dict, selection: ToolSelection):
        function = call.get("function") if isinstance(call.get("function"), dict) else {}
        requested, raw = str(function.get("name", "")), function.get("arguments") or "{}"
        known = requested in selection.capabilities
        owner, started = self._owner(requested) if known else None, self.clock()
        is_error, text = True, "tool is not available for this task"
        if owner is not None:
            try:
                outcome = owner.call_tool(requested, parse_strict(raw) if isinstance(raw, str) else raw)
                is_error, text = outcome.is_error, outcome.text
            except (McpError, EvaluationTimeout, ValueError) as error:
                text = str(error)[:500]
            self.store.add_tool_outcome(selection.capabilities[requested], requested, not is_error)
        content = json.dumps({"untrusted_tool_result": text, "is_error": is_error}, ensure_ascii=False)
        record = {
            "server": owner.name if owner else None,
            "tool": requested if known else "<unlisted>",
            "capability": selection.capabilities.get(requested),
            "arguments_sha256": sha256_hex(raw if isinstance(raw, str) else json.dumps(raw)),
            "result_sha256": sha256_hex(content),
            "is_error": is_error,
            "latency_ms": round((self.clock() - started) * 1000.0, 3),
        }
        return {"role": "tool", "tool_call_id": str(call.get("id", "")), "content": content}, record
