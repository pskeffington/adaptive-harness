import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .canonical import canonical_sha256, parse_strict
from .schema import validate

PACKAGE_DIR = Path(__file__).resolve().parent
SCHEMA_DIR = PACKAGE_DIR / "schemas"
MIGRATIONS_DIR = PACKAGE_DIR / "migrations"


class ConfigError(ValueError):
    pass


@lru_cache(maxsize=None)
def load_schema(name: str) -> dict:
    return json.loads((SCHEMA_DIR / f"{name}.schema.json").read_text(encoding="utf-8"))


@dataclass(frozen=True)
class ModelSpec:
    name: str
    provider: str
    model: str
    capabilities: tuple
    price_in_per_mtok: float
    price_out_per_mtok: float
    timeout_s: float
    max_retries: int
    base_url: str = ""
    api_key_env: str = ""
    profile: str = "generic"
    extra_body: dict = field(default_factory=dict)
    simulation: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Arm:
    arm_id: str
    model: str
    template: str
    compression: str
    temperature: float
    max_output_tokens: int


@dataclass(frozen=True)
class HarnessConfig:
    raw: dict
    models: dict
    arms: tuple
    default_arm: str
    objective: dict
    exploration: dict
    learning: dict
    regression: dict
    feedback: dict
    recovery: dict
    scheduler: dict
    mcp: dict
    api: dict
    registry_sha256: str
    objective_sha256: str

    @property
    def arm_ids(self) -> list:
        return [arm.arm_id for arm in self.arms]

    def arm(self, arm_id: str) -> Arm:
        for arm in self.arms:
            if arm.arm_id == arm_id:
                return arm
        raise KeyError(arm_id)


def load_config(source) -> HarnessConfig:
    raw = source if isinstance(source, dict) else parse_strict(Path(source).read_text(encoding="utf-8"))
    errors = validate(load_schema("harness-config"), raw)
    if errors:
        raise ConfigError("; ".join(errors[:10]))
    models = {}
    for name, spec in raw["models"].items():
        if spec["provider"] == "openai_compatible" and not spec.get("base_url"):
            raise ConfigError(f"model {name} requires base_url")
        if spec["provider"] == "simulated" and "simulation" not in spec:
            raise ConfigError(f"model {name} requires simulation parameters")
        models[name] = ModelSpec(
            name=name,
            provider=spec["provider"],
            model=spec["model"],
            capabilities=tuple(spec["capabilities"]),
            price_in_per_mtok=float(spec["price_in_per_mtok"]),
            price_out_per_mtok=float(spec["price_out_per_mtok"]),
            timeout_s=float(spec["timeout_s"]),
            max_retries=int(spec["max_retries"]),
            base_url=spec.get("base_url", ""),
            api_key_env=spec.get("api_key_env", ""),
            profile=spec.get("profile", "generic"),
            extra_body=dict(spec.get("extra_body", {})),
            simulation=dict(spec.get("simulation", {})),
        )
    arms = tuple(Arm(**arm) for arm in raw["arms"])
    ids = [arm.arm_id for arm in arms]
    if len(set(ids)) != len(ids):
        raise ConfigError("arm identifiers must be unique")
    for arm in arms:
        if arm.model not in models:
            raise ConfigError(f"arm {arm.arm_id} references unknown model {arm.model}")
    if raw["default_arm"] not in ids:
        raise ConfigError("default_arm must reference a configured arm")
    weights = raw["objective"]["weights"]
    if sum(weights.values()) >= 1.0:
        raise ConfigError("objective weights must sum to less than 1")
    exploration = raw["exploration"]
    if exploration["epsilon"] > exploration["epsilon_max"] or exploration["alpha"] > exploration["alpha_max"] or exploration["epsilon_floor"] > exploration["epsilon"]:
        raise ConfigError("exploration parameters exceed their configured maxima")
    learning = raw["learning"]
    if learning["max_window"] < learning["min_window"]:
        raise ConfigError("learning.max_window must be at least learning.min_window")
    for order_id in raw["recovery"].get("prior_order", []):
        if order_id not in ids:
            raise ConfigError(f"recovery.prior_order references unknown arm {order_id}")
    servers = {server["name"] for server in raw["mcp"]["servers"]}
    allowed = {tool for server in raw["mcp"]["servers"] for tool in server["allowed_tools"]}
    for capability, tools in raw["mcp"]["tool_capabilities"].items():
        for tool in tools:
            if tool not in allowed:
                raise ConfigError(f"tool capability {capability} references tool {tool} outside every allowlist")
    if len(servers) != len(raw["mcp"]["servers"]):
        raise ConfigError("MCP server names must be unique")
    registry_view = {
        "arms": raw["arms"],
        "models": {name: {"model": spec["model"], "capabilities": spec["capabilities"]} for name, spec in raw["models"].items()},
    }
    return HarnessConfig(
        raw=raw,
        models=models,
        arms=arms,
        default_arm=raw["default_arm"],
        objective=raw["objective"],
        exploration=exploration,
        learning=learning,
        regression=raw["regression"],
        feedback=raw["feedback"],
        recovery=raw["recovery"],
        scheduler=raw["scheduler"],
        mcp=raw["mcp"],
        api=raw["api"],
        registry_sha256=canonical_sha256(registry_view),
        objective_sha256=canonical_sha256(raw["objective"]),
    )
