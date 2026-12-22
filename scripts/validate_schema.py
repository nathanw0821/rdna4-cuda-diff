#!/usr/bin/env python3
"""Zero-dependency JSON Schema validator for results/history.jsonl rows."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

DEFAULT_SCHEMA = Path(__file__).resolve().parent.parent / "schemas" / "history_row.schema.json"


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    return False


def validate_node(value: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    """Validate value against a subset of JSON Schema draft 2020-12."""
    errors: list[str] = []

    expected_type = schema.get("type")
    if expected_type is not None:
        types = expected_type if isinstance(expected_type, list) else [expected_type]
        if not any(_matches_type(value, t) for t in types):
            errors.append(f"{path}: expected type {types}, got {type(value).__name__}")
            return errors

    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: value {value!r} not in enum {schema['enum']}")

    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: string length {len(value)} < minLength {schema['minLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path}: string {value!r} does not match pattern {schema['pattern']!r}")

    if isinstance(value, dict):
        props = schema.get("properties", {})
        addl = schema.get("additionalProperties", True)
        for req in schema.get("required", []):
            if req not in value:
                errors.append(f"{path}: missing required key {req!r}")
        for k, v in value.items():
            if k in props:
                errors.extend(validate_node(v, props[k], f"{path}.{k}"))
            elif addl is False:
                errors.append(f"{path}: unexpected additional key {k!r}")
            elif isinstance(addl, dict):
                errors.extend(validate_node(v, addl, f"{path}.{k}"))

    if isinstance(value, list) and "items" in schema:
        item_schema = schema["items"]
        for idx, item in enumerate(value):
            errors.extend(validate_node(item, item_schema, f"{path}[{idx}]"))

    return errors


def validate_row(row: Any, schema: dict[str, Any] | None = None) -> list[str]:
    if schema is None:
        schema = json.loads(DEFAULT_SCHEMA.read_text(encoding="utf-8"))
    return validate_node(row, schema)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate history JSON or JSONL against schema.")
    parser.add_argument("target", help="Path to JSON object file or JSONL history file")
    parser.add_argument("--schema", default=str(DEFAULT_SCHEMA))
    parser.add_argument("--jsonl", action="store_true", help="Treat input as newline-delimited JSON")
    args = parser.parse_args(argv)

    schema = json.loads(Path(args.schema).read_text(encoding="utf-8"))
    target_path = Path(args.target)
    if not target_path.exists():
        print(f"ERROR: file not found: {target_path}", file=sys.stderr)
        return 1

    text = target_path.read_text(encoding="utf-8")
    all_errors: list[str] = []
    if args.jsonl:
        for lineno, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                all_errors.append(f"line {lineno}: invalid JSON: {exc}")
                continue
            for err in validate_node(obj, schema, f"line[{lineno}]"):
                all_errors.append(err)
    else:
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as exc:
            print(f"ERROR: invalid JSON: {exc}", file=sys.stderr)
            return 1
        all_errors.extend(validate_node(obj, schema))

    if all_errors:
        for err in all_errors:
            print(f"SCHEMA ERROR: {err}", file=sys.stderr)
        return 1

    print(f"SCHEMA OK: {target_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
