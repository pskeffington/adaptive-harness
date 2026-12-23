import math

from .text import approx_tokens

CATEGORIES = ("research", "design", "implement", "analyze", "transform", "verify", "document", "coordinate", "explain", "general")
FEATURE_VERSION = "f2"
FEATURE_NAMES = ("bias",) + tuple(f"category_{name}" for name in CATEGORIES) + (
    "log_objective_tokens",
    "log_context_tokens",
    "has_output_schema",
    "constraint_density",
    "requires_tools",
    "has_acceptance",
    "difficulty_hint",
    "system_load",
)
DIMENSION = len(FEATURE_NAMES)


def featurize(task, load: float = 0.0) -> list:
    objective_tokens = approx_tokens(task.objective) + sum(approx_tokens(item) for item in task.instructions)
    context_tokens = sum(approx_tokens(item) for item in task.context)
    difficulty = 0.5 if task.difficulty_hint is None else float(task.difficulty_hint)
    return [1.0] + [1.0 if task.category == name else 0.0 for name in CATEGORIES] + [
        min(1.0, math.log1p(objective_tokens) / 8.0),
        min(1.0, math.log1p(context_tokens) / 10.0),
        1.0 if task.output_schema else 0.0,
        min(1.0, len(task.constraints) / 8.0),
        1.0 if task.required_tools else 0.0,
        1.0 if task.acceptance else 0.0,
        min(1.0, max(0.0, difficulty)),
        min(1.0, max(0.0, load)),
    ]
