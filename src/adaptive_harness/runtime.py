import time
from dataclasses import dataclass

from .adapters import OpenAICompatibleAdapter
from .engine import Engine
from .feedback import FeedbackService
from .learner import Learner, LearnerWorker
from .mcp import McpStdioClient
from .policy import PolicyRegistry, utc_now
from .sandbox import Evaluator
from .scheduler import ResourceScheduler
from .simulator import SimulatedAdapter, SimulatedWorld
from .store import Store
from .telemetry import JsonLogger, Metrics
from .tools import ToolBroker


@dataclass
class Runtime:
    config: object
    store: Store
    registry: PolicyRegistry
    learner: Learner
    engine: Engine
    feedback: FeedbackService
    metrics: Metrics
    logger: JsonLogger
    evaluator: Evaluator
    clients: dict
    worker: LearnerWorker | None
    world: SimulatedWorld | None
    scheduler: ResourceScheduler | None = None

    def start_scheduler(self) -> ResourceScheduler:
        limits = self.config.scheduler
        self.scheduler = ResourceScheduler(limits["max_concurrency"], limits["queue_capacity"], limits["tokens_per_minute"], self.metrics)
        return self.scheduler

    def close(self) -> None:
        if self.scheduler:
            self.scheduler.shutdown()
        if self.worker:
            self.worker.stop()
        for client in self.clients.values():
            client.close()
        self.evaluator.close()
        self.store.close()


def build_runtime(config, db_path: str = ":memory:", seed: int = 0, world=None, background_learning: bool = False, static_arm=None,
                  logger=None, connect_tools: bool = True, id_factory=None, now=utc_now, breaker_clock=time.monotonic) -> Runtime:
    logger, metrics, evaluator = logger or JsonLogger(), Metrics(), Evaluator()
    store = Store(db_path, now)
    registry = PolicyRegistry(store, config, now)
    learner = Learner(config, store, registry, metrics, logger)
    learner.rebuild()
    clients = {}
    for server in config.mcp["servers"] if connect_tools else ():
        client = McpStdioClient(server["name"], server["command"], server["allowed_tools"], evaluator, server.get("idempotent_tools", ()),
                                server.get("env_passthrough", ()), server.get("timeout_s", 10.0))
        clients[server["name"]] = client.start()
        for tool, reason in client.excluded.items():
            logger.log("tool_excluded", server=server["name"], tool=tool, reason=reason)
    simulated = any(model.provider == "simulated" for model in config.models.values())
    world = world or (SimulatedWorld(seed) if simulated else None)
    adapters = {
        name: SimulatedAdapter(world, spec) if spec.provider == "simulated" else OpenAICompatibleAdapter(spec, seed)
        for name, spec in config.models.items()
    }
    worker = LearnerWorker(learner) if background_learning else None
    engine = Engine(config, store, registry, learner, adapters, evaluator, metrics, logger, ToolBroker(config, clients, store, seed), worker,
                    seed, static_arm, id_factory, now, breaker_clock=breaker_clock)
    if worker:
        worker.start()
    return Runtime(config, store, registry, learner, engine, FeedbackService(config, store, learner), metrics, logger, evaluator, clients, worker, world)
