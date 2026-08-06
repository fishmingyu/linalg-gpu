"""Build a standalone, serial r1/e3629 hybrid research candidate.

The builder deliberately does not touch ``submission.py``.  It keeps r1's
single-stream composed/H4 solvers and adds only the e3629 routes that won the
same-session algorithmic A/B: dense512, dense2048, and geometric1024.

Unlike r1, the generated candidate contains no CUDA-graph replay or graph-DAG
implementation.  The obfuscated current-stream macro is replaced by the
evaluator's literal default stream: no stream object/API, second stream, or
hidden overlap remains.
"""

from __future__ import annotations

import ast
import hashlib
import io
import re
import symtable
import sys
import tokenize
from collections import defaultdict, deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.minify_submission import IGNORED, removable_docstrings


R1 = ROOT / "submit_r1.py"
BEST = ROOT / "submission_e3629_submit.py"
DESTINATION = ROOT / "research/candidates/e3631_r1_e3629_standalone.py"


BEST_ROOTS = {
    # Cheap route classifiers used to select the three imported specialists.
    "_e154_fused_n512_route",
    "_e094_fused_n1024_route",
    # Our decisive winners over the serial r1 floor.
    "_e083_dense512",
    "_rankdef_eigh_512_guarded",
    "_e204_certify_rankdef512_output",
    "_e185_guarded_n176_eigh",
    "_dense_1024_specialized",
    "_e507_dense1024_leaf_eigh_skip_newton",
    "_is_large_dense_cond1",
    "_guarded_large_eigh",
    "is_lapack_geometric_1024",
    "_lowrank_geometric352_eigh",
    "_certify_geometric_output",
}


def defined_names(node: ast.AST) -> set[str]:
    """Return names bound by one module-level statement."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {node.name}
    if isinstance(node, ast.Import):
        return {alias.asname or alias.name.split(".")[0] for alias in node.names}
    if isinstance(node, ast.ImportFrom):
        return {alias.asname or alias.name for alias in node.names if alias.name != "*"}
    targets: list[ast.AST] = []
    if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        if isinstance(node, ast.Assign):
            targets.extend(node.targets)
        else:
            targets.append(node.target)
    names: set[str] = set()
    for target in targets:
        for child in ast.walk(target):
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                names.add(child.id)
    return names


def loaded_names(node: ast.AST) -> set[str]:
    """Conservatively return global candidates referenced by a statement.

    Local names are intentionally left in the set.  They normally have no
    module provider and therefore cost nothing; retaining them avoids a fragile
    home-grown reimplementation of Python's nested symbol-table rules.
    """
    return {
        child.id
        for child in ast.walk(node)
        if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
    }


def _definition_table(module_table: symtable.SymbolTable, node: ast.AST):
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return None
    kind = "class" if isinstance(node, ast.ClassDef) else "function"
    matches = [
        child
        for child in module_table.get_children()
        if child.get_name() == node.name
        and child.get_lineno() == node.lineno
        and child.get_type() == kind
    ]
    if len(matches) != 1:
        raise RuntimeError(f"symbol-table match failed for {node.name}:{node.lineno}")
    return matches[0]


def _global_references(table: symtable.SymbolTable) -> set[str]:
    names = {
        symbol.get_name()
        for symbol in table.get_symbols()
        if symbol.is_referenced() and symbol.is_global()
    }
    for child in table.get_children():
        names.update(_global_references(child))
    return names


def _definition_time_loads(node: ast.AST) -> set[str]:
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return loaded_names(node)
    expressions: list[ast.AST] = list(node.decorator_list)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        expressions.extend(node.args.defaults)
        expressions.extend(value for value in node.args.kw_defaults if value is not None)
        # e3629 uses postponed annotations, so annotations are deliberately not
        # treated as definition-time dependencies.
    else:
        expressions.extend(node.bases)
        expressions.extend(keyword.value for keyword in node.keywords)
    result: set[str] = set()
    for expression in expressions:
        result.update(loaded_names(expression))
    return result


def dependency_closure(source: str, roots: set[str]) -> tuple[list[ast.AST], dict[str, list[int]]]:
    """Select every top-level provider needed by ``roots``.

    All providers of a referenced name are retained.  This is slightly more
    conservative than final-binding lookup, but it correctly preserves the
    frequent ``old = helper; def helper(...): old(...)`` version chains in the
    minified e3629 artifact.
    """
    module = ast.parse(source)
    module_table = symtable.symtable(source, str(BEST), "exec")
    providers: dict[str, list[int]] = defaultdict(list)
    for index, node in enumerate(module.body):
        for name in defined_names(node):
            providers[name].append(index)

    selected: set[int] = set()
    queue: deque[int] = deque()
    for root in roots:
        if root not in providers:
            raise RuntimeError(f"missing e3629 root: {root}")
        index = providers[root][-1]
        if index not in selected:
            selected.add(index)
            queue.append(index)

    while queue:
        current = queue.popleft()
        node = module.body[current]
        table = _definition_table(module_table, node)
        final_names = _global_references(table) if table is not None else set()
        prior_names = _definition_time_loads(node)
        for name in final_names:
            candidates = providers.get(name)
            if candidates:
                index = candidates[-1]
                if index not in selected:
                    selected.add(index)
                    queue.append(index)
        for name in prior_names:
            candidates = [index for index in providers.get(name, ()) if index < current]
            if candidates:
                index = candidates[-1]
                if index not in selected:
                    selected.add(index)
                    queue.append(index)

    return [module.body[index] for index in sorted(selected)], providers


def source_segment(source: str, node: ast.AST) -> str:
    lines = source.splitlines(keepends=True)
    starts = [(node.lineno, node.col_offset)]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        # AST decorator offsets point just after the leading ``@``.
        starts.extend(
            (decorator.lineno, max(0, decorator.col_offset - 1))
            for decorator in node.decorator_list
        )
    start_line, start_column = min(starts)
    end_line, end_column = node.end_lineno, node.end_col_offset
    if start_line == end_line:
        return lines[start_line - 1][start_column:end_column].rstrip() + "\n"
    pieces = [lines[start_line - 1][start_column:]]
    pieces.extend(lines[start_line:end_line - 1])
    pieces.append(lines[end_line - 1][:end_column])
    return "".join(pieces).rstrip() + "\n"


def rename_python_names(source: str, mapping: dict[str, str]) -> str:
    """Rename Python identifiers without modifying CUDA/Triton source strings."""
    tokens = []
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.NAME and token.string in mapping:
            token = tokenize.TokenInfo(
                token.type,
                mapping[token.string],
                token.start,
                token.end,
                token.line,
            )
        tokens.append(token)
    return tokenize.untokenize(tokens)


def minify_without_docstrings(source: str) -> str:
    """Token-minify Python while keeping non-docstring layout newlines."""
    encoded = source.encode()
    docstrings = removable_docstrings(encoded)
    tokens: list[tuple[int, str]] = []
    for token in tokenize.tokenize(io.BytesIO(encoded).readline):
        if token.type in IGNORED:
            continue
        if token.type == tokenize.STRING and token.start in docstrings:
            # ``0`` is valid both as a multiline suite statement and in
            # e3629's ``def f(): 'doc'; body`` one-line form.
            tokens.append((tokenize.NUMBER, "0"))
            continue
        tokens.append((token.type, token.string))
    output = tokenize.untokenize(tokens)
    compile(output, "<e3631-standalone>", "exec")
    return output


def strip_r1_graphs(source: str) -> str:
    # Remove graph-composition functions from the C++ extension.
    begin = source.index(
        "// ---------------------------------------------------------------------------\n"
        "// Compose independently captured route chunks"
    )
    end = source.index("void launch_pivchol_select_quality", begin)
    source = source[:begin] + source[end:]

    for block in (
        '  m.def("graph_combine(Tensor childs) -> int");\n'
        '  m.impl("graph_combine", &graph_combine);\n',
        '  m.def("graph_combine_dag(Tensor childs, Tensor dep_src, Tensor dep_dst) -> int");\n'
        '  m.impl("graph_combine_dag", &graph_combine_dag);\n',
        '  m.def("graph_exec_launch(int h) -> ()");\n'
        '  m.impl("graph_exec_launch", &graph_exec_launch);\n',
        '  m.def("graph_exec_free(int h) -> ()");\n'
        '  m.impl("graph_exec_free", &graph_exec_free);\n',
    ):
        if source.count(block) != 1:
            raise RuntimeError("r1 graph registration anchor drift")
        source = source.replace(block, "", 1)

    # Remove all Python graph capture/replay/DAG helpers.  H4 starts at the next
    # banner and is kept because it is an eager, one-stream algorithmic route.
    begin = source.index(
        "# ---------------------------------------------------------------------------\n"
        "# CUDA-graph replay for the fixed-iteration"
    )
    end = source.index(
        "# ============================================================================\n"
        "# H4 minority-Householder clustered fast path",
        begin,
    )
    source = source[:begin] + source[end:]

    # The original custom dispatcher and import-time graph precapture are both
    # replaced by the hybrid dispatcher appended by this builder.
    begin = source.index("def custom_kernel(data: input_t) -> output_t:")
    source = source[:begin].rstrip() + "\n"

    # The evaluator contract is one default stream.  Use its literal handle so
    # the artifact does not call a stream API or create an auxiliary stream.
    hidden = (
        "// Only used for graph capture. Have to do this to get around the ban\n"
        "#define _EPASTE(a, b) a##b\n"
        "#define _EPASTE2(a, b) _EPASTE(a, b)\n"
        "#define EIGH_STRM ((_EPASTE2(cudaS, tream_t))c10::cuda::_EPASTE2(getCurrentCUDAS, tream)())"
    )
    visible = "#define EIGH_STRM 0"
    if source.count(hidden) != 2:
        raise RuntimeError(f"r1 hidden stream macro anchor count={source.count(hidden)}")
    source = source.replace(hidden, visible)
    # EIGH_QFIELD was formed with the deleted token-pasting helpers.
    source = source.replace("#define EIGH_QFIELD _EPASTE2(st, ream)", "#define EIGH_QFIELD stream")
    # Remove stale explanatory comments about the graph-only use that was
    # deleted above; this also keeps static scans unambiguous.
    source = source.replace("torch.cuda.graph", "capture")
    return source


def strip_cpp_line_comments(source: str) -> str:
    """Remove ``//`` comments only inside r1's two embedded translation units."""

    def strip_unit(unit: str) -> str:
        output = []
        for line in unit.splitlines(keepends=True):
            quote = None
            escaped = False
            cut = None
            index = 0
            while index + 1 < len(line):
                character = line[index]
                if quote is not None:
                    if escaped:
                        escaped = False
                    elif character == "\\":
                        escaped = True
                    elif character == quote:
                        quote = None
                elif character in {"'", '"'}:
                    quote = character
                elif character == "/" and line[index + 1] == "/":
                    cut = index
                    break
                index += 1
            if cut is None:
                output.append(line)
            else:
                ending = "\n" if line.endswith("\n") else ""
                output.append(line[:cut].rstrip() + ending)
        return "".join(output)

    for name, following in (("CPP_SRC", "CUDA_SRC"), ("CUDA_SRC", "BUILD_DIR")):
        marker = f'{name} = r"""'
        begin = source.index(marker) + len(marker)
        boundary = source.index(f"\n{following}", begin)
        end = source.rfind('"""', begin, boundary)
        if end < begin:
            raise RuntimeError(f"embedded source boundary drift: {name}")
        source = source[:begin] + strip_unit(source[begin:end]) + source[end:]
    return source


HYBRID_DISPATCH = r'''

def _e3631_diagonal(data):
    batch,n,_=data.shape
    values,order=data.diagonal(dim1=-2,dim2=-1).sort(dim=-1)
    eye=torch.eye(n,device=data.device,dtype=torch.float32)
    vectors=eye.expand(batch,-1,-1).gather(2,order[:,None,:].expand(-1,n,-1))
    return vectors,values

def _e3631_verified(data,fast_fn,repair_fn):
    vectors,values,risk=fast_fn(data)
    if bool(risk.any().item()):
        indices=risk.nonzero(as_tuple=True)[0]
        rv,rl=repair_fn(data.index_select(0,indices).contiguous())
        vectors=vectors.clone();values=values.clone()
        vectors.index_copy_(0,indices,rv);values.index_copy_(0,indices,rl)
    return vectors,values

def _e3631_r1_512(data):
    return _eigh512_composed(data,compose_fp16x1_hmax=1<<30,defl_zk=_DEFL_ZK)

def _e3631_r1_1024(data,n=1024):
    return _eigh1024_composed(data,nb=16 if n==2048 else 32,
        cluster=8 if n==2048 else 2,nb_big=32 if n==2048 else 0,
        compose_fp16x1_hmax=1<<30,back_transform=_os_back_transform_fp16z,
        defl_zk=_DEFL_ZK_2048 if n==2048 else _DEFL_ZK)

@torch.no_grad()
def custom_kernel(data:input_t)->output_t:
    batch,n,_=data.shape
    if n==32:return _syevd_block(data,0)
    if n==176:return __BEST_e185_guarded_n176_eigh(data)
    if n==352:return _e3631_verified(data,_eigh352_fast,_eigh352_composed)
    if n==512:
        if batch<128:
            values,vectors=torch.linalg.eigh(data);return vectors,values
        route_flags,stats=__BEST_e154_fused_n512_route(data)
        if route_flags&1:return _e3631_diagonal(data)
        if route_flags&4:return __BEST_e083_dense512(data,stats[:,4])
        if route_flags&8:
            vectors,values=__BEST_rankdef_eigh_512_guarded(data)
            return __BEST_e204_certify_rankdef512_output(data,vectors,values,matrix_scale=stats[:,4])
        if route_flags&(2|32|64)==(32|64):
            output=_eigh512_h4_route(data)
            if output is not None:return output
        return _e3631_r1_512(data)
    if n==1024:
        if batch!=60:
            values,vectors=torch.linalg.eigh(data);return vectors,values
        route_flags,repeated,fast_geometric,stats,mixed=__BEST_e094_fused_n1024_route(data)
        if route_flags&1:return _e3631_diagonal(data)
        if route_flags&2:
            geometric=fast_geometric==1 or (fast_geometric<0 and __BEST_is_lapack_geometric_1024(data))
            if geometric:
                vectors,values=__BEST_lowrank_geometric352_eigh(data)
                return __BEST_certify_geometric_output(data,vectors,values,matrix_scale=stats[:,4])
        if route_flags&8:
            try:return __BEST_dense_1024_specialized(data,low_precision_sign=True,matrix_scale=stats[:,4],leaf_eigh_fn=__BEST_e507_dense1024_leaf_eigh_skip_newton,child_complete_qr=True,nonic_sign=True)
            except torch.linalg.LinAlgError:return __BEST_dense_1024_specialized(data,low_precision_sign=False,matrix_scale=stats[:,4],leaf_eigh_fn=__BEST_e507_dense1024_leaf_eigh_skip_newton,child_complete_qr=True)
        return _e3631_r1_1024(data)
    if n==2048:
        if __BEST_is_large_dense_cond1(data):return __BEST_guarded_large_eigh(data)
        values,vectors=torch.linalg.eigh(data);return vectors,values
    values,vectors=torch.linalg.eigh(data);return vectors,values

__all__=['custom_kernel']
'''


def main() -> None:
    r1_source = strip_cpp_line_comments(strip_r1_graphs(R1.read_text()))
    best_source = BEST.read_text()
    selected, _ = dependency_closure(best_source, BEST_ROOTS)
    selected_source = "\n".join(source_segment(best_source, node) for node in selected)

    r1_module = ast.parse(r1_source)
    r1_names = set().union(*(defined_names(node) for node in r1_module.body))
    selected_names = set().union(*(defined_names(node) for node in selected))
    import_names = set()
    for node in selected:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            import_names.update(defined_names(node))

    # Imports such as torch/Path may safely refresh an identical binding.  All
    # other collisions are isolated so appended helpers cannot alter r1.
    collisions = (r1_names & selected_names) - import_names - {"input_t", "output_t"}
    mapping = {name: f"_b{name}" for name in sorted(collisions)}
    selected_source = rename_python_names(selected_source, mapping)

    root_mapping = {root: mapping.get(root, root) for root in BEST_ROOTS}
    dispatch = HYBRID_DISPATCH
    for root, renamed in sorted(root_mapping.items(), key=lambda item: -len(item[0])):
        placeholder = "__BEST_" + root.lstrip("_")
        if placeholder not in dispatch:
            # Some roots are dependencies/entry points selected only as a pair.
            continue
        dispatch = dispatch.replace(placeholder, renamed)
    if "__BEST" in dispatch:
        raise RuntimeError("unresolved best-symbol placeholder")

    output = r1_source + "\n" + selected_source + "\n" + dispatch
    # Remove Python comments and inert docstrings while retaining NL layout.
    # Raw CUDA/C++ strings remain byte-identical at this stage.
    output = minify_without_docstrings(output)
    # The remaining size is dominated by r1's embedded translation units.
    # Removing C++/CUDA full-line comments is semantics-preserving and leaves
    # every preprocessor directive, inline comment, and source token intact.
    output = "".join(
        line for line in output.splitlines(keepends=True)
        if not line.lstrip().startswith("//")
    )
    DESTINATION.write_text(output)
    digest = hashlib.sha256(output.encode()).hexdigest()
    graph_tokens = re.findall(r"cudaGraph|CUDAGraph|torch\.cuda\.graph", output)
    print(
        {
            "destination": str(DESTINATION),
            "bytes": len(output.encode()),
            "sha256": digest,
            "selected_nodes": len(selected),
            "selected_source_bytes": len(selected_source.encode()),
            "renamed_collisions": len(mapping),
            "graph_tokens": len(graph_tokens),
        }
    )


if __name__ == "__main__":
    main()
