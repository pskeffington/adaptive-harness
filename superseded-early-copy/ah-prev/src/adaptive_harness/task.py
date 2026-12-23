from dataclasses import dataclass, field

from .config import load_schema
from .schema import validate
from .text import short_hash, terms
from .verify import validate_spec


class TaskValidationError(ValueError):
    pass


@dataclass(frozen=True)
class Task:
    task_id: str
    objective: str
    category: str = "general"
    instructions: tuple = ()
    constraints: tuple = ()
    context: tuple = ()
    output_schema: dict | None = None
    acceptance: dict | None = None
    required_tools: tuple = ()
    required_capabilities: tuple = ()
    token_budget: int | None = None
    difficulty_hint: float | None = None
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "Task":
        errors = validate(load_schema("task"), data)
        if errors:
            raise TaskValidationError("; ".join(errors[:10]))
        if "acceptance" in data:
            try:
                validate_spec(data["acceptance"])
            except ValueError as error:
                raise TaskValidationError(f"acceptance: {error}") from error
        return cls(
            task_id=data["task_id"],
            objective=data["objective"],
            category=data.get("category", "general"),
            instructions=tuple(data.get("instructions", ())),
            constraints=tuple(data.get("constraints", ())),
            context=tuple(data.get("context", ())),
            output_schema=data.get("output_schema"),
            acceptance=data.get("acceptance"),
            required_tools=tuple(data.get("required_tools", ())),
            required_capabilities=tuple(data.get("required_capabilities", ())),
            token_budget=data.get("token_budget"),
            difficulty_hint=data.get("difficulty_hint"),
            metadata=dict(data.get("metadata", {})),
        )

    def signature(self) -> str:
        return short_hash(self.category, " ".join(sorted(set(terms(self.objective)))))
