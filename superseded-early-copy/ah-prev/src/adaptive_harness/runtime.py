from dataclasses import dataclass

from .adapters import OpenAICompatibleAdapter
from .engine import Engine
from .learner import Learner, LearnerWorker
from .mcp import McpStdioClient
from .policy import PolicyRegistry
from .scheduler import ResourceScheduler
from .simulator import SimulatedAdapter, SimulatedWorld
from .store import Store
from .telemetry import JsonLogger, Metrics


@dataclass
class Runtime:
    config: object
    store: Store
    registry: PolicyRegistry
    learner: Learner
    engine: Engine
    scheduler: ResourceScheduler
    metrics: Metrics
    logger: JsonLogger
    worker: LearnerWorker | None
    mcp_clients: dict
    world: SimulatedWorld | None

    def close(self) -> None:
        if self.worker:
            self.worker.stop()
        self.scheduler.shutdown()
        for client in self.mcp_clients.values():
            client.close()
        self.store.close()


def build_adapters(config, world=None, seed: int = 0) -> dict:
    adapters = {}
    for name, spec in config.models.items():
        if spec.provider == "simulated":
            adapters[name] = SimulatedAdapter(world or SimulatedWorld(seed), spec)
        else:
            adapters[name] = OpenAICompatibleAdapter(spec, seed=seed)
    return adapters


def build_runtime(config, db_path=":memory:", seed: int = 0, world=None, background_learning: bool = True,
                  synchronous_learning: bool = False, static_arm=None, adapters=None, logger=None, start_mcp: bool = True,
                  id_factory=None) -> Runtime:
    metrics = Metrics()
    logger = logger or JsonLogger()
    store = Store(db_path)
    registry = PolicyRegistry(store, config)
    learner = Learner(config, store, registry, metrics, logger)
    learner.rebuild()
    mcp_clients = {}
    if start_mcp:
        for server in config.mcp["servers"]:
            client = McpStdioClient(server["name"], server["command"], server["allowed_tools"], server.get("timeout_s", 10.0))
            mcp_clients[server["name"]] = client.start()
    world = world if world is not None else (SimulatedWorld(seed) if any(m.provider == "simulated" for m in config.models.values()) else None)
    adapters = adapters or build_adapters(config, world, seed)
    worker = LearnerWorker(learner) if background_learning and not synchronous_learning and static_arm is None else None
    engine = Engine(config, store, registry, learner, adapters, metrics, logger, seed=seed, mcp_clients=mcp_clients,
                    static_arm=static_arm, synchronous_learning=synchronous_learning, worker=worker, id_factory=id_factory)
    scheduler = ResourceScheduler(config.scheduler["max_concurrency"], config.scheduler["queue_capacity"],
                                  config.scheduler["tokens_per_minute"], metrics)
    if worker:
        worker.start()
    return Runtime(config, store, registry, learner, engine, scheduler, metrics, logger, worker, mcp_clients, world)
