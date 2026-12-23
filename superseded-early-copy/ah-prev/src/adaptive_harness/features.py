import math

from .text import approx_tokens

CATEGORIES = ("research", "design", "implement", "analyze", "transform", "verify", "document", "coordinate", "explain", "general")
FEATURE_VERSION = "f1"
FEATURE_NAMES = ("bias",) + tuple(f"category_{name}" for name in CATEGORIES) + (
    "log_objective_tokens",
    "log_context_tokens",
    "has_output_schema",
    "constraint_density",
    "requires_tools",
    "has_verifier",
    "difficulty_hint",
)
DIMENSION = len(FEATURE_NAMES)


def featurize(task) -> list:
    x = [0.0] * DIMENSION
    x[0] = 1.0
    category = task.category if task.category in CATEGORIES else "general"
    x[1 + CATEGORIES.index(category)] = 1.0
    base = 1 + len(CATEGORIES)
    objective_tokens = approx_tokens(task.objective) + sum(approx_tokens(item) for item in task.instructions)
    context_tokens = sum(approx_tokens(item) for item in task.context)
    x[base] = min(1.0, math.log1p(objective_tokens) / 8.0)
    x[base + 1] = min(1.0, math.log1p(context_tokens) / 10.0)
    x[base + 2] = 1.0 if task.output_schema else 0.0
    x[base + 3] = min(1.0, len(task.constraints) / 8.0)
    x[base + 4] = 1.0 if task.required_tools else 0.0
    x[base + 5] = 1.0 if task.acceptance else 0.0
    x[base + 6] = 0.5 if task.difficulty_hint is None else min(1.0, max(0.0, float(task.difficulty_hint)))
    return x
