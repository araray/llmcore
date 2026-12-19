"""Refresh or check the OpenAI specification and async SDK operation index offline."""

from __future__ import annotations

import argparse
import ast
import asyncio
import functools
import gzip
import inspect
import json
import sys
import textwrap
import tomllib
from pathlib import Path

DESTINATION = Path(__file__).resolve().parents[1] / "src/llmcore/providers/openai_contract"


def _resources(obj, prefix=""):
    """Follow the SDK's typed resource tree, including endpoints omitted from api.md."""
    members = {}
    for cls in reversed(type(obj).__mro__):
        if cls is type(obj) or cls.__module__.startswith("openai.resources."):
            members.update(vars(cls))
    for name, attr in members.items():
        if name.startswith("_") or name in ("with_raw_response", "with_streaming_response"):
            continue
        if isinstance(attr, functools.cached_property):
            yield from _resources(getattr(obj, name), f"{prefix}{name}.")
        elif prefix and inspect.isfunction(attr):
            yield prefix + name, attr


def _operation_details(method):
    definition = ast.parse(textwrap.dedent(inspect.getsource(inspect.unwrap(method))))
    routes = set()
    headers = {}
    for node in ast.walk(definition):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values, strict=True):
                if (
                    isinstance(key, ast.Constant)
                    and key.value in ("OpenAI-Beta", "Accept")
                    and isinstance(value, ast.Constant)
                ):
                    headers[key.value] = value.value
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        verb = node.func.attr.removeprefix("_")
        if verb == "get_api_list":
            verb = next((kw.value.value for kw in node.keywords if kw.arg == "method"), "get")
        if verb not in {"get", "post", "put", "patch", "delete"} or not node.args:
            continue
        path = node.args[0]
        if isinstance(path, ast.Call) and path.args:
            path = path.args[0]
        if (
            isinstance(path, ast.Constant)
            and isinstance(path.value, str)
            and path.value.startswith("/")
        ):
            routes.add((verb, path.value))
    return routes, headers


def _request_fields(document: dict, operation: dict) -> set[str]:
    """Compare top-level arguments after resolving unions, aliases and array names."""

    def resolve(schema):
        if "$ref" in schema:
            _, _, section, name = schema["$ref"].split("/")
            return document["components"][section][name]
        return schema

    def properties(schema):
        value = resolve(schema)
        yield from value.get("properties", {})
        for keyword in ("allOf", "anyOf", "oneOf"):
            for branch in value.get(keyword, []):
                yield from properties(branch)

    fields = set()
    for ref in operation.get("parameters", []):
        param = resolve(ref)
        name = param["name"].removesuffix("[]").lower().replace("-", "_")
        fields.add(param["schema"].get("x-stainless-param", name))
    for content in operation.get("requestBody", {}).get("content", {}).values():
        fields.update(properties(content["schema"]))
    return fields


def _example_audit(document: dict) -> dict:
    """Keep upstream example problems visible without changing the contract."""
    from jsonschema import Draft202012Validator

    valid = 0
    malformed = []
    mismatches = []
    for name, schema in document["components"]["schemas"].items():
        example = schema.get("x-oaiMeta", {}).get("example")
        if example is None:
            continue
        try:
            data = json.loads(example) if isinstance(example, str) else example
        except json.JSONDecodeError:
            malformed.append(name)
            continue
        validator = Draft202012Validator({"components": document["components"], **schema})
        if validator.is_valid(data):
            valid += 1
        else:
            mismatches.append(name)
    return {
        "valid": valid,
        "malformed_json": sorted(malformed),
        "schema_mismatch": sorted(mismatches),
    }


def sdk_index(sdk: Path, document: dict) -> dict:
    sys.path.insert(0, str(sdk / "src"))
    import openai

    if not Path(openai.__file__).resolve().is_relative_to(sdk.resolve()):
        raise RuntimeError("The loaded SDK does not match the supplied checkout")
    operations = {
        (method, path): operation
        for path, methods in document["paths"].items()
        for method, operation in methods.items()
    }
    methods = {}
    arguments = {}
    defaults = {}
    per_method = {}
    helpers = []
    client = openai.AsyncOpenAI(api_key="offline", base_url="https://example.invalid/v1")
    try:
        for name, method in _resources(client):
            routes, headers = _operation_details(method)
            if not routes:
                helpers.append(name)
            for route in routes:
                if route not in operations:
                    raise ValueError(f"SDK endpoint absent from the specification: {name} {route}")
                operation = operations[route]["operationId"]
                methods.setdefault(operation, []).append(name)
                arguments.setdefault(operation, set()).update(inspect.signature(method).parameters)
                per_method[name] = headers
                if headers:
                    defaults[operation] = headers
    finally:
        asyncio.run(client.close())
    differences = {}
    count = 0
    for op in operations.values():
        name = op["operationId"]
        if name not in methods:
            continue
        fields = _request_fields(document, op)
        count += len(fields)
        params = arguments[name] - {"self", "extra_query", "extra_headers", "extra_body", "timeout"}
        if fields != params:
            differences[name] = {
                "spec_only": sorted(fields - params),
                "sdk_only": sorted(params - fields),
            }
    return {
        "version": tomllib.loads((sdk / "pyproject.toml").read_text())["project"]["version"],
        "methods": {name: sorted(values) for name, values in methods.items()},
        "headers": defaults,
        # A deprecated alias can return a different representation of the same
        # resource. Preserve its actual wire defaults separately.
        "header_overrides": {
            name: per_method[name]
            for operation, names in methods.items()
            for name in names
            if per_method[name] != defaults.get(operation, {})
        },
        "helpers": sorted(helpers),
        "spec_only": sorted({op["operationId"] for op in operations.values()} - methods.keys()),
        "request_fields": count,
        "parameter_differences": differences,
        "examples": _example_audit(document),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, type=Path, help="openai-openapi checkout")
    parser.add_argument("--sdk", required=True, type=Path, help="openai-python checkout")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    raw = (args.spec / "openapi.json").read_bytes()
    document = json.loads(raw)
    index = sdk_index(args.sdk, document)
    payloads = {
        "openapi.json.gz": raw,
        "LICENSE": (args.spec / "LICENSE").read_bytes(),
        "sdk.json": (json.dumps(index, sort_keys=True, indent=2) + "\n").encode(),
    }
    for name, payload in payloads.items():
        path = DESTINATION / name
        if args.check:
            stored = path.read_bytes()
            if (gzip.decompress(stored) if name.endswith(".gz") else stored) != payload:
                parser.error(f"{name} is stale. Run again without --check.")
        else:
            path.write_bytes(gzip.compress(payload, mtime=0) if name.endswith(".gz") else payload)
    print(
        f"SDK {index['version']}: {len(index['methods'])} mapped operations, "
        f"{len(index['helpers'])} helpers, {len(index['spec_only'])} additional REST operations."
    )
    print(
        f"{len(document['components']['schemas'])} schemas, {len(document['webhooks'])} webhooks."
    )
    examples = index["examples"]
    print(
        f"{index['request_fields']} request fields, {len(index['parameter_differences'])} operations with differences. "
        f"Examples: {examples['valid']} valid, {len(examples['malformed_json'])} malformed, "
        f"{len(examples['schema_mismatch'])} schema mismatches."
    )


if __name__ == "__main__":
    main()
