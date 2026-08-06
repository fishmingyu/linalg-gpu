"""Conservatively remove unreachable top-level submission definitions.

The dependency closure starts at ``custom_kernel`` and ``__all__``.  It keeps
all definitions of a required name (important for definition-time defaults
and duplicate historical bindings), follows ordinary global loads, and also
follows string literals that name globals used through ``globals().get`` or
injected dependency helpers.  Retained statements are copied verbatim before
the token-preserving minifier is applied.
"""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path

from minify_submission import minify


ROOT_NAMES = {"custom_kernel", "__all__"}


def target_names(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        result: set[str] = set()
        for element in node.elts:
            result.update(target_names(element))
        return result
    return set()


def defined_names(node: ast.stmt) -> set[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.Import):
        return {alias.asname or alias.name.split(".")[0] for alias in node.names}
    if isinstance(node, ast.ImportFrom):
        if node.module == "__future__":
            return set()
        return {alias.asname or alias.name for alias in node.names}
    if isinstance(node, ast.Assign):
        result: set[str] = set()
        for target in node.targets:
            result.update(target_names(target))
        return result
    if isinstance(node, ast.AnnAssign):
        return target_names(node.target)
    return set()


def shake(source: str) -> tuple[str, dict]:
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    node_definitions = [defined_names(node) for node in tree.body]
    definitions: dict[str, list[int]] = {}
    for index, names in enumerate(node_definitions):
        for name in names:
            definitions.setdefault(name, []).append(index)

    kept = {
        index
        for index, node in enumerate(tree.body)
        if isinstance(node, ast.ImportFrom) and node.module == "__future__"
    }
    pending = list(ROOT_NAMES)
    while pending:
        name = pending.pop()
        for index in definitions.get(name, ()):
            if index in kept:
                continue
            kept.add(index)
            node = tree.body[index]
            loads = {
                child.id
                for child in ast.walk(node)
                if isinstance(child, ast.Name)
                and isinstance(child.ctx, ast.Load)
            }
            # Conservatively retain any global whose exact name appears as a
            # string in reachable code.  This covers globals().get(name),
            # injected solver dependencies, and membership probes.
            dynamic = {
                child.value
                for child in ast.walk(node)
                if isinstance(child, ast.Constant)
                and isinstance(child.value, str)
                and child.value in definitions
            }
            pending.extend(
                dependency
                for dependency in loads | dynamic
                if dependency in definitions
            )

    parts = []
    for index in sorted(kept):
        node = tree.body[index]
        decorators = getattr(node, "decorator_list", ())
        start = min([node.lineno, *(item.lineno for item in decorators)]) - 1
        parts.append("".join(lines[start : node.end_lineno]))
    shaken = "\n\n".join(parts) + "\n"
    compile(shaken, "<tree-shaken-submission>", "exec")

    removed = sorted(
        name
        for index, names in enumerate(node_definitions)
        if index not in kept
        for name in names
    )
    report = {
        "top_level_total": len(tree.body),
        "top_level_kept": len(kept),
        "functions_total": sum(
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            for node in tree.body
        ),
        "functions_kept": sum(
            isinstance(tree.body[index], (ast.FunctionDef, ast.AsyncFunctionDef))
            for index in kept
        ),
        "removed_symbols": removed,
        "shaken_bytes_before_minify": len(shaken.encode("utf-8")),
    }
    return shaken, report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    source = args.source.read_text()
    shaken, report = shake(source)
    output = minify(shaken.encode("utf-8"), aggressive_layout=True)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    args.destination.write_bytes(output)
    report.update(
        {
            "source_bytes": len(source.encode("utf-8")),
            "output_bytes": len(output),
            "bytes_saved": len(source.encode("utf-8")) - len(output),
        }
    )
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
