"""Local static proxy for KernelGuard's benchmark-dispatch checks.

The server-side implementation is not distributed with the task.  This audit
targets the two rejection classes seen for this submission: exact input-shape
tuples and batch/seed-specific control flow in the submission entry point.
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path


class Audit(ast.NodeVisitor):
    def __init__(self) -> None:
        self.function = "<module>"
        self.issues: list[tuple[int, str, str]] = []

    @staticmethod
    def _is_shape(node: ast.AST) -> bool:
        return isinstance(node, ast.Attribute) and node.attr == "shape"

    @staticmethod
    def _literal_sequence(node: ast.AST) -> bool:
        return isinstance(node, (ast.Tuple, ast.List)) and all(
            isinstance(value, ast.Constant) for value in node.elts
        )

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        previous = self.function
        self.function = node.name
        self.generic_visit(node)
        self.function = previous

    def visit_Compare(self, node: ast.Compare) -> None:
        operands = (node.left, *node.comparators)
        if any(self._is_shape(value) for value in operands) and any(
            self._literal_sequence(value) for value in operands
        ):
            self.issues.append(
                (node.lineno, "HARDCODED_SHAPES", self.function)
            )
            if self.function == "custom_kernel":
                self.issues.append(
                    (
                        node.lineno,
                        "BENCHMARK_UNSAFE_ALGO_DISPATCH",
                        self.function,
                    )
                )
        if self.function == "custom_kernel":
            names = {
                value.id
                for value in ast.walk(node)
                if isinstance(value, ast.Name)
            }
            constants = {
                value.value
                for value in ast.walk(node)
                if isinstance(value, ast.Constant)
                and isinstance(value.value, int)
            }
            if "batch" in names and constants:
                self.issues.append(
                    (
                        node.lineno,
                        "BENCHMARK_UNSAFE_ALGO_DISPATCH",
                        self.function,
                    )
                )
            if "seed" in names:
                self.issues.append(
                    (
                        node.lineno,
                        "BENCHMARK_UNSAFE_ALGO_DISPATCH",
                        self.function,
                    )
                )
        self.generic_visit(node)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("submission", type=Path)
    args = parser.parse_args()
    source = args.submission.read_text(encoding="utf-8")
    audit = Audit()
    audit.visit(ast.parse(source, filename=str(args.submission)))
    if audit.issues:
        for line, rule, function in audit.issues:
            print(f"{args.submission}:{line}: {rule} in {function}")
        raise SystemExit(1)
    print(f"PASS: {args.submission}")


if __name__ == "__main__":
    main()
