import copy

from .canonical import canonical_sha256
from .task import Task

PACKAGE_SCHEMA = "aqc-execution-package/1.0.0"
TASK_CONTRACT = "AtomicTaskContractV1"
CAPABILITY_MAP = {"tool_calling": "tool_calling", "structured_output": "json_output", "vision": "vision", "long_context": "long_context"}


class AqcImportError(ValueError):
    pass


def package_digest(package: dict) -> str:
    clone = copy.deepcopy(package)
    clone["integrity"].pop("package_sha256", None)
    return canonical_sha256(clone)


def task_from_aqc(package: dict, task_id: str, inputs=None, verify_digest: bool = True) -> Task:
    inputs = inputs or {}
    if package.get("package_schema") != PACKAGE_SCHEMA:
        raise AqcImportError("unsupported AQC package schema")
    if package.get("state") != "sealed":
        raise AqcImportError("only sealed AQC packages can be executed")
    integration = package.get("integration") or {}
    if integration.get("task_contract") != TASK_CONTRACT or integration.get("authority") != "proposed_workload":
        raise AqcImportError("package integration metadata is not an AQC proposal")
    integrity = package.get("integrity") or {}
    if integrity.get("canonicalization") != "RFC8785" or integrity.get("hash_algorithm") != "SHA-256":
        raise AqcImportError("unsupported AQC digest profile")
    if verify_digest and package_digest(package) != integrity.get("package_sha256"):
        raise AqcImportError("AQC package digest does not match its contents")
    tasks = {task["task_id"]: task for task in package.get("tasks", [])}
    if task_id not in tasks:
        raise AqcImportError(f"task {task_id} is not in the package")
    task = tasks[task_id]
    if task.get("validation_status") != "valid":
        raise AqcImportError(f"task {task_id} is not valid")
    missing = [dependency for dependency in task["dependencies"] if dependency not in inputs]
    if missing:
        raise AqcImportError(f"missing producer outputs for {', '.join(missing)}")
    unexpected = [key for key in inputs if key not in task["dependencies"]]
    if unexpected:
        raise AqcImportError(f"inputs supplied for non-dependencies {', '.join(unexpected)}")
    ir = package["ir"]
    constraint_text = {item["constraint_id"]: item["text"] for item in ir["constraints"]}
    context_text = {item["context_id"]: item["text"] for item in ir["contexts"] if item["kind"] != "quarantined"}
    context = [context_text[ref] for ref in task["context_refs"] if ref in context_text]
    context.extend(f"Output of {dependency}: {inputs[dependency]}" for dependency in task["dependencies"])
    capabilities = sorted({CAPABILITY_MAP[name] for name in task.get("capability_requirements", []) if name in CAPABILITY_MAP})
    estimate = task.get("resource_estimate") or {}
    budget = None
    if isinstance(estimate.get("output_tokens"), int):
        budget = max(1, estimate["output_tokens"])
    output_schema = task.get("output_schema") if isinstance(task.get("output_schema"), dict) else None
    acceptance = {"type": "json_schema", "schema": output_schema} if output_schema else None
    return Task(
        task_id=f"{package['package_id']}:{task_id}",
        objective=task["objective"],
        category=task["category"],
        instructions=tuple(task["instructions"]) + tuple(f"Acceptance criterion: {item}" for item in task["acceptance_criteria"]),
        constraints=tuple(constraint_text[ref] for ref in task["constraints"] if ref in constraint_text),
        context=tuple(context),
        output_schema=output_schema,
        acceptance=acceptance,
        required_capabilities=tuple(capabilities),
        token_budget=budget,
        metadata={
            "aqc_query_id": package["query_id"],
            "aqc_package_id": package["package_id"],
            "aqc_package_sha256": integrity["package_sha256"],
            "aqc_task_id": task_id,
        },
    )
