import argparse
import json
import signal
import sys
import threading

from .api import HarnessApp, create_server
from .canonical import parse_strict
from .config import load_config
from .runtime import build_runtime
from .task import Task


def _runtime(args, **kwargs):
    return build_runtime(load_config(args.config), args.db, seed=args.seed, **kwargs)


def command_serve(args) -> int:
    runtime = _runtime(args)
    app = HarnessApp(runtime)
    server = create_server(app, args.host or runtime.config.api["host"], args.port if args.port is not None else runtime.config.api["port"])
    stop = threading.Event()

    def shutdown(*_):
        if not stop.is_set():
            stop.set()
            threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    host, port = server.server_address[:2]
    runtime.logger.log("listening", detail=f"http://{host}:{port}")
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()
        runtime.close()
    return 0


def command_run(args) -> int:
    runtime = _runtime(args, background_learning=False, synchronous_learning=True)
    try:
        with open(args.task, encoding="utf-8") as handle:
            task = Task.from_dict(parse_strict(handle.read()))
        print(json.dumps(runtime.engine.execute(task).to_dict(), indent=2))
    finally:
        runtime.close()
    return 0


def command_learn(args) -> int:
    runtime = _runtime(args, background_learning=False)
    try:
        print(json.dumps(runtime.learner.step(), indent=2, default=str))
    finally:
        runtime.close()
    return 0


def command_rollback(args) -> int:
    runtime = _runtime(args, background_learning=False, start_mcp=False)
    try:
        print(json.dumps({"restored_version": runtime.registry.rollback(args.reason, {"source": "cli"})}))
    finally:
        runtime.close()
    return 0


def command_verify_chain(args) -> int:
    runtime = _runtime(args, background_learning=False, start_mcp=False)
    try:
        result = runtime.store.verify_chain()
        print(json.dumps(result))
        return 0 if result["valid"] else 3
    finally:
        runtime.close()


def command_demo(args) -> int:
    runtime = _runtime(args, background_learning=False, synchronous_learning=True, start_mcp=False)
    try:
        passed = 0
        for index in range(args.tasks):
            result = runtime.engine.execute(runtime.world.generate(index))
            passed += result.status == "succeeded"
        print(json.dumps({"tasks": args.tasks, "succeeded": passed, "active_policy": runtime.registry.active().version,
                          "chain": runtime.store.verify_chain()["valid"]}))
    finally:
        runtime.close()
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="adaptive_harness")
    parser.add_argument("--config", default="config/simulation.json")
    parser.add_argument("--db", default="data/harness.sqlite")
    parser.add_argument("--seed", type=int, default=0)
    sub = parser.add_subparsers(dest="command", required=True)
    serve = sub.add_parser("serve")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    serve.set_defaults(handler=command_serve)
    run = sub.add_parser("run")
    run.add_argument("--task", required=True)
    run.set_defaults(handler=command_run)
    sub.add_parser("learn").set_defaults(handler=command_learn)
    rollback = sub.add_parser("rollback")
    rollback.add_argument("--reason", default="operator_request")
    rollback.set_defaults(handler=command_rollback)
    sub.add_parser("verify-chain").set_defaults(handler=command_verify_chain)
    demo = sub.add_parser("demo")
    demo.add_argument("--tasks", type=int, default=500)
    demo.set_defaults(handler=command_demo)
    args = parser.parse_args(argv)
    try:
        return args.handler(args)
    except (ValueError, OSError) as error:
        print(json.dumps({"error": type(error).__name__, "message": str(error)[:500]}), file=sys.stderr)
        return 2
