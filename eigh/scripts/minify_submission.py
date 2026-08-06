"""Token-preserving minifier for the single-file competition submission.

Only Python comments and layout whitespace are removed.  String tokens are
kept byte-for-byte, which is important because submission.py embeds CUDA
translation units that are compiled at runtime.
"""

from __future__ import annotations

import argparse
import ast
import io
from pathlib import Path
import tokenize


IGNORED = {tokenize.COMMENT, tokenize.ENCODING}


def removable_docstrings(source: bytes) -> set[tuple[int, int]]:
    tree = ast.parse(source)
    result: set[tuple[int, int]] = set()
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list) or len(body) < 2:
            continue
        first = body[0]
        if (
            isinstance(first, ast.Expr)
            and isinstance(first.value, ast.Constant)
            and isinstance(first.value.value, str)
        ):
            result.add((first.value.lineno, first.value.col_offset))
    return result


def semantic_tokens(
    source: bytes, *, aggressive_layout: bool = False
) -> list[tuple[int, str]]:
    docstrings = removable_docstrings(source) if aggressive_layout else set()
    result: list[tuple[int, str]] = []
    skip_docstring_newline = False
    for token in tokenize.tokenize(io.BytesIO(source).readline):
        if token.type in IGNORED:
            continue
        if aggressive_layout and token.type == tokenize.NL:
            continue
        if token.type == tokenize.STRING and token.start in docstrings:
            skip_docstring_newline = True
            continue
        if skip_docstring_newline and token.type == tokenize.NEWLINE:
            skip_docstring_newline = False
            continue
        result.append((token.type, token.string))
    return result


def minify(source: bytes, *, aggressive_layout: bool = False) -> bytes:
    tokens = semantic_tokens(source, aggressive_layout=aggressive_layout)
    output = tokenize.untokenize(tokens).encode("utf-8")
    compile(output, "<minified-submission>", "exec")
    if semantic_tokens(output, aggressive_layout=aggressive_layout) != tokens:
        raise RuntimeError("token stream changed during minification")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--aggressive-layout", action="store_true")
    args = parser.parse_args()

    source = args.source.read_bytes()
    output = minify(source, aggressive_layout=args.aggressive_layout)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    args.destination.write_bytes(output)
    print(
        f"{args.source}: {len(source)} bytes -> "
        f"{args.destination}: {len(output)} bytes "
        f"({len(source) - len(output)} bytes saved)"
    )


if __name__ == "__main__":
    main()
