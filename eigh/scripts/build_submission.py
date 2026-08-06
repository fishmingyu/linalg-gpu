"""Build the single-file competition artifact from the readable source.

The lexically ordered files in ``src/submission_parts`` are the canonical
development source.  They are concatenated into one Python module before the
root ``submission.py`` artifact is generated under the 1,000,000-byte limit.
Minification is deliberately conservative: it changes layout only and disables
name rewriting, annotation removal, constant folding, and signature
transformations.
"""

from __future__ import annotations

import argparse
import ast
import os
import tempfile
from pathlib import Path

import python_minifier


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "src" / "submission_parts"
DEFAULT_OUTPUT = ROOT / "submission.py"


def read_source(path: Path) -> str:
    if path.is_file():
        return path.read_text()
    if not path.is_dir():
        raise FileNotFoundError(path)
    parts = sorted(path.glob("*.py"))
    if not parts:
        raise RuntimeError(f"no Python source parts found in {path}")
    chunks = []
    for part in parts:
        chunk = part.read_text()
        if not chunk.endswith("\n"):
            chunk += "\n"
        chunks.append(chunk)
    return "".join(chunks)


def semantic_tree(source: str, *, ignore_docstrings: bool = False) -> str:
    tree = ast.parse(source)
    if ignore_docstrings:
        for node in ast.walk(tree):
            body = getattr(node, "body", None)
            if not isinstance(body, list) or not body:
                continue
            first = body[0]
            if (
                isinstance(first, ast.Expr)
                and isinstance(first.value, ast.Constant)
                and isinstance(first.value.value, str)
            ):
                body.pop(0)
    return ast.dump(tree, include_attributes=False)


def build(source: str, filename: str) -> str:
    output = python_minifier.minify(
        source,
        filename=filename,
        remove_annotations=False,
        remove_pass=False,
        combine_imports=False,
        hoist_literals=False,
        rename_locals=False,
        rename_globals=False,
        remove_object_base=False,
        convert_posargs_to_args=False,
        remove_asserts=False,
        remove_debug=False,
        remove_explicit_return_none=False,
        remove_builtin_exception_brackets=False,
        constant_folding=False,
        prefer_single_line=True,
    )
    compile(output, "<generated-submission>", "exec")
    if semantic_tree(source) != semantic_tree(output):
        raise RuntimeError("minification changed the Python AST")
    return output


def atomic_write(path: Path, contents: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(contents)
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-bytes", type=int, default=1_000_000)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify that the existing output is semantically current without writing",
    )
    args = parser.parse_args()

    source = read_source(args.source)
    output = build(source, str(args.source))
    output_bytes = len(output.encode())
    if output_bytes > args.max_bytes:
        raise RuntimeError(
            f"generated artifact is {output_bytes} bytes, limit is {args.max_bytes}"
        )

    if args.check:
        existing = args.output.read_text()
        if semantic_tree(existing, ignore_docstrings=True) != semantic_tree(
            output, ignore_docstrings=True
        ):
            raise RuntimeError(f"{args.output} is not generated from {args.source}")
        print(
            f"PASS: {args.source} -> {args.output}; "
            f"semantic AST matches, generated size {output_bytes} bytes"
        )
        return

    atomic_write(args.output, output)
    print(
        f"built {args.output}: {output_bytes} bytes "
        f"from {len(source.encode())} readable-source bytes"
    )


if __name__ == "__main__":
    main()
