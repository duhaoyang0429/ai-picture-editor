"""Validate proposed calls locally before accepting at most one correction."""

import json
import re
from dataclasses import asdict, dataclass

from jsonschema import Draft202012Validator


@dataclass(frozen=True)
class Issue:
    index: int
    path: tuple
    kind: str
    message: str


def verify(calls: list[dict], schemas: dict[str, dict]) -> list[Issue]:
    issues = []
    for index, call in enumerate(calls):
        schema = schemas.get(call["tool"])
        if schema is None:
            issues.append(Issue(index, (), "unknown_tool", "Tool is not available"))
            continue
        for error in Draft202012Validator(schema).iter_errors(call["params"]):
            path = tuple(error.absolute_path)
            if error.validator == "required":
                fields = set(error.validator_value) - error.instance.keys()
            elif error.validator == "additionalProperties" and not error.validator_value:
                fields = error.instance.keys() - error.schema.get("properties", {}).keys()
                patterns = error.schema.get("patternProperties", {})
                fields = {k for k in fields if not any(re.search(p, k) for p in patterns)}
            else:
                fields = ()
            if fields:
                for field in sorted(fields):
                    issues.append(Issue(index, (*path, field), error.validator, error.message))
            else:
                issues.append(Issue(index, path, error.validator, error.message))
    return list(dict.fromkeys(issues))


def repair_prompt(calls: list[dict], issues: list[Issue]) -> str:
    return (
        "Correct the listed argument errors once. Preserve tool names, order, and every "
        "unflagged argument. Return the complete tool calls.\n"
        + json.dumps({"calls": calls, "issues": [asdict(e) for e in issues]})
    )


def drifted(original: list[dict], revised: list[dict], issues: list[Issue]) -> bool:
    if [s["tool"] for s in original] != [s["tool"] for s in revised]:
        return True

    def locked(value, path, editable):
        if path in editable:
            return None
        if isinstance(value, dict):
            return {
                k: locked(v, (*path, k), editable)
                for k, v in value.items()
                if (*path, k) not in editable
            }
        if isinstance(value, list):
            return [locked(v, (*path, i), editable) for i, v in enumerate(value)]
        return value

    for i, (before, after) in enumerate(zip(original, revised, strict=True)):
        editable = {e.path for e in issues if e.index == i}
        left = locked(before["params"], (), editable)
        right = locked(after["params"], (), editable)
        if json.dumps(left, sort_keys=True) != json.dumps(right, sort_keys=True):
            return True
    return False
