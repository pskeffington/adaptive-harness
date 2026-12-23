import json
import re

from .schema import validate

MAX_VERIFIED_CHARS = 200_000
KINDS = ("exact", "contains_all", "regex", "json_schema", "numeric", "all")
NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def validate_spec(spec: dict, depth: int = 0) -> None:
    if depth > 4:
        raise ValueError("acceptance specification is nested too deeply")
    kind = spec.get("type")
    if kind not in KINDS:
        raise ValueError(f"unknown verifier type {kind!r}")
    threshold = spec.get("pass_threshold", 1.0)
    if not isinstance(threshold, (int, float)) or not 0.0 < threshold <= 1.0:
        raise ValueError("pass_threshold must be in (0, 1]")
    if kind == "exact" and not isinstance(spec.get("expected"), str):
        raise ValueError("exact requires a string expected value")
    if kind == "contains_all":
        values = spec.get("terms")
        if not isinstance(values, list) or not values or not all(isinstance(v, str) and v for v in values):
            raise ValueError("contains_all requires non-empty string terms")
    if kind == "regex":
        if not isinstance(spec.get("pattern"), str) or len(spec["pattern"]) > 512:
            raise ValueError("regex requires a pattern of at most 512 characters")
        re.compile(spec["pattern"])
    if kind == "json_schema" and not isinstance(spec.get("schema"), dict):
        raise ValueError("json_schema requires a schema object")
    if kind == "numeric":
        if not isinstance(spec.get("expected"), (int, float)) or not isinstance(spec.get("tolerance", 0.0), (int, float)):
            raise ValueError("numeric requires numeric expected and tolerance")
    if kind == "all":
        checks = spec.get("checks")
        if not isinstance(checks, list) or not checks:
            raise ValueError("all requires a non-empty checks list")
        for check in checks:
            validate_spec(check, depth + 1)


def extract_json(text: str):
    body = text.strip()
    if body.startswith("```"):
        body = body.split("\n", 1)[1] if "\n" in body else ""
        if body.rstrip().endswith("```"):
            body = body.rstrip()[:-3]
    return json.loads(body, parse_constant=lambda name: (_ for _ in ()).throw(ValueError(name)))


def verify(spec: dict, text: str):
    text = text[:MAX_VERIFIED_CHARS]
    kind = spec["type"]
    if kind == "exact":
        if text.strip() == spec["expected"].strip():
            return 1.0, "output matched the expected value"
        return 0.0, "output did not equal the expected value"
    if kind == "contains_all":
        sensitive = spec.get("case_sensitive", True)
        haystack = text if sensitive else text.lower()
        needed = spec["terms"] if sensitive else [term.lower() for term in spec["terms"]]
        missing = sum(1 for term in needed if term not in haystack)
        return (len(needed) - missing) / len(needed), f"missing {missing} of {len(needed)} required terms"
    if kind == "regex":
        if re.search(spec["pattern"], text):
            return 1.0, "output matched the required pattern"
        return 0.0, "output did not match the required pattern"
    if kind == "json_schema":
        try:
            data = extract_json(text)
        except ValueError:
            return 0.0, "output was not valid JSON"
        errors = validate(spec["schema"], data)
        if errors:
            return 0.0, f"output violated the schema at {errors[0].split(':')[0]}"
        return 1.0, "output conformed to the schema"
    if kind == "numeric":
        match = NUMBER_RE.search(text)
        if match and abs(float(match.group()) - float(spec["expected"])) <= float(spec.get("tolerance", 0.0)):
            return 1.0, "numeric result within tolerance"
        return 0.0, "numeric result missing or outside tolerance"
    scores, messages = [], []
    for check in spec["checks"]:
        score, message = verify(check, text)
        scores.append(score)
        if score < check.get("pass_threshold", 1.0):
            messages.append(message)
    return sum(scores) / len(scores), "; ".join(messages) if messages else "all checks passed"


def passed(spec: dict, score: float) -> bool:
    return score >= spec.get("pass_threshold", 1.0)
