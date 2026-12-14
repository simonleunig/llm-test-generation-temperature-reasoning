from __future__ import annotations

import ast
from typing import Optional


HELPER_DEPTH = 1


def module_import_path_from_source_file(source_file: str) -> str:
    parts = source_file.replace("\\", "/").split("/")
    if parts and parts[-1].endswith(".py"):
        parts[-1] = parts[-1][:-3]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    if parts and parts[0] in {"src", "lib"}:
        parts = parts[1:]
    return ".".join(p for p in parts if p)


def _empty_metadata() -> dict[str, object]:
    return {
        "imports": [],
        "globals": [],
        "helpers": [],
        "exceptions": [],
        "is_method": False,
        "helper_depth": HELPER_DEPTH,
        "context_extraction_error": None,
    }


def _source_segment(source: str, node: ast.AST) -> str:
    segment = ast.get_source_segment(source, node)
    if segment is not None:
        return segment
    start = getattr(node, "lineno", None)
    end = getattr(node, "end_lineno", None)
    if not isinstance(start, int) or not isinstance(end, int):
        return ""
    return "\n".join(source.splitlines()[start - 1 : end])


def _decorator_start(node: ast.AST) -> Optional[int]:
    decorators = getattr(node, "decorator_list", None) or []
    starts = [getattr(d, "lineno", None) for d in decorators]
    starts = [s for s in starts if isinstance(s, int)]
    return min(starts) if starts else None


def _node_sort_key(node: ast.AST) -> tuple[int, int]:
    line = getattr(node, "lineno", 10**9)
    deco = _decorator_start(node)
    if isinstance(deco, int):
        line = min(line, deco)
    col = getattr(node, "col_offset", 0)
    return line, col


def _qual_join(prefix: str, name: str) -> str:
    return f"{prefix}.{name}" if prefix else name


def _iter_function_defs(tree: ast.AST):
    def visit(node: ast.AST, qual: str, parents: tuple[ast.AST, ...]):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                yield from visit(child, _qual_join(qual, child.name), parents + (child,))
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fn_qual = _qual_join(qual, child.name)
                yield fn_qual, child, parents
                yield from visit(child, fn_qual, parents + (child,))
            else:
                yield from visit(child, qual, parents)

    yield from visit(tree, "", ())


def _find_function(tree: ast.AST, qualified_function_name: str) -> tuple[ast.AST, tuple[ast.AST, ...]]:
    matches = [(node, parents) for qual, node, parents in _iter_function_defs(tree) if qual == qualified_function_name]
    if not matches:
        raise KeyError(f"Function qualname not found in AST: {qualified_function_name}")
    if len(matches) > 1:
        raise KeyError(f"Ambiguous qualname: {qualified_function_name}")
    return matches[0]


def collect_referenced_names(func_node) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(func_node):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            names.add(node.id)
    return names


def collect_called_names(func_node) -> set[str]:
    # Only bare calls like helper(x). Counting x.helper() too would match
    # unrelated module functions by name (keras 31: tf.expand_dims).
    called: set[str] = set()
    for node in ast.walk(func_node):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            called.add(node.func.id)
    return called


def _collect_self_cls_called_names(func_node) -> set[str]:
    called: set[str] = set()
    for node in ast.walk(func_node):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
            continue
        value = node.func.value
        if isinstance(value, ast.Name) and value.id in {"self", "cls"}:
            called.add(node.func.attr)
    return called


def _collect_self_cls_attr_names(func_node) -> set[str]:
    attrs: set[str] = set()
    for node in ast.walk(func_node):
        if not isinstance(node, ast.Attribute):
            continue
        value = node.value
        if isinstance(value, ast.Name) and value.id in {"self", "cls"}:
            attrs.add(node.attr)
    return attrs


def _import_bound_names(node: ast.AST) -> set[str]:
    names: set[str] = set()
    if isinstance(node, ast.Import):
        for alias in node.names:
            names.add(alias.asname or alias.name.split(".", 1)[0])
    elif isinstance(node, ast.ImportFrom):
        for alias in node.names:
            if alias.name == "*":
                continue
            names.add(alias.asname or alias.name)
    return names


def find_relevant_imports(tree, referenced_names) -> list[str]:
    return [
        node
        for node in getattr(tree, "body", [])
        if isinstance(node, (ast.Import, ast.ImportFrom)) and _import_bound_names(node) & referenced_names
    ]


def _assigned_names(node: ast.AST) -> set[str]:
    targets: list[ast.AST] = []
    if isinstance(node, ast.Assign):
        targets = list(node.targets)
    elif isinstance(node, ast.AnnAssign):
        targets = [node.target]
    elif isinstance(node, ast.AugAssign):
        targets = [node.target]

    names: set[str] = set()
    for target in targets:
        for child in ast.walk(target):
            if isinstance(child, ast.Name):
                names.add(child.id)
    return names


def find_referenced_globals(tree, referenced_names) -> list[str]:
    return [
        node
        for node in getattr(tree, "body", [])
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)) and _assigned_names(node) & referenced_names
    ]


def find_direct_helpers(tree, called_names) -> list[str]:
    return [
        node
        for node in getattr(tree, "body", [])
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in called_names
    ]


def _exception_names_in_func(func_node: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(func_node):
        if isinstance(node, ast.Raise) and node.exc is not None:
            exc = node.exc
            if isinstance(exc, ast.Call):
                exc = exc.func
            if isinstance(exc, ast.Name):
                names.add(exc.id)
            elif isinstance(exc, ast.Attribute):
                names.add(exc.attr)
        elif isinstance(node, ast.ExceptHandler) and node.type is not None:
            exc_type = node.type
            candidates = list(exc_type.elts) if isinstance(exc_type, ast.Tuple) else [exc_type]
            for candidate in candidates:
                if isinstance(candidate, ast.Name):
                    names.add(candidate.id)
                elif isinstance(candidate, ast.Attribute):
                    names.add(candidate.attr)
    return names


def find_custom_exceptions(tree, func_node) -> list[str]:
    referenced = _exception_names_in_func(func_node)
    return [
        node
        for node in getattr(tree, "body", [])
        if isinstance(node, ast.ClassDef) and node.name in referenced
    ]


def _class_header(source: str, class_node: ast.ClassDef) -> str:
    lines = source.splitlines()
    start = _decorator_start(class_node) or class_node.lineno
    line = lines[class_node.lineno - 1]
    indent = line[: len(line) - len(line.lstrip())]
    header_lines = lines[start - 1 : class_node.lineno - 1]
    class_line = line
    end_line = class_node.lineno
    while not class_line.rstrip().endswith(":") and end_line < len(lines):
        end_line += 1
        class_line += "\n" + lines[end_line - 1]
    return "\n".join(header_lines + [class_line, f"{indent}    ..."])


def _find_enclosing_class(parents: tuple[ast.AST, ...]) -> Optional[ast.ClassDef]:
    classes = [p for p in parents if isinstance(p, ast.ClassDef)]
    return classes[-1] if classes else None


def _class_level_assignment_names(node: ast.AST) -> set[str]:
    if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        return set()
    return _assigned_names(node)


def _find_class_def(tree: ast.AST, name: str) -> Optional[ast.ClassDef]:
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    return None


def _iter_mro_classdefs(tree: ast.AST, class_node: ast.ClassDef, seen: Optional[set] = None):
    """The class and its base classes defined in the same file, depth-first."""
    if seen is None:
        seen = set()
    if class_node.name in seen:
        return
    seen.add(class_node.name)
    yield class_node
    for base in class_node.bases:
        if isinstance(base, ast.Name):
            base_def = _find_class_def(tree, base.id)
            if base_def is not None:
                yield from _iter_mro_classdefs(tree, base_def, seen)


def _resolve_member(tree: ast.AST, class_node: ast.ClassDef, name: str):
    """First method `name` along the MRO, as (node, owning class) or (None, None)."""
    for cls in _iter_mro_classdefs(tree, class_node):
        for child in cls.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == name:
                return child, cls
    return None, None


def _member_segment(source: str, node: ast.AST) -> str:
    """Source lines of a class member with their indentation.
    ast.get_source_segment drops the indent of the first line only."""
    lines = source.splitlines()
    start = _decorator_start(node) or getattr(node, "lineno", None)
    end = getattr(node, "end_lineno", None)
    if not isinstance(start, int) or not isinstance(end, int):
        return _source_segment(source, node)
    return "\n".join(l.rstrip() for l in lines[start - 1 : end]).rstrip()


def _method_signature(source: str, node: ast.AST) -> str:
    """Decorators and def line, body replaced by `...`."""
    lines = source.splitlines()
    sig_start = _decorator_start(node) or node.lineno
    body_start = node.body[0].lineno if node.body else node.lineno + 1
    sig = "\n".join(l.rstrip() for l in lines[sig_start - 1 : body_start - 1]).rstrip()
    def_line = lines[node.lineno - 1]
    indent = def_line[: len(def_line) - len(def_line.lstrip())]
    return f"{sig}\n{indent}    ..."


def _selected_class_members(tree: ast.AST, class_node: ast.ClassDef, focal_qualname: str,
                            called_names: set[str], referenced_attrs: set[str]) -> list[tuple]:
    """Class context for a method, as (node, mode, owner):
    - __init__ in full (Python has no field declarations),
    - signatures of the sibling methods it calls, private ones included,
    - class attributes it reads."""
    focal_parts = focal_qualname.split(".")
    focal_method = focal_parts[-1]
    focal_class = focal_parts[-2] if len(focal_parts) >= 2 else None

    def is_focal(owner, name):
        return owner.name == focal_class and name == focal_method

    selected: list[tuple] = []
    seen_methods: set[str] = set()

    # class-level attributes the method references, across the MRO
    for cls in _iter_mro_classdefs(tree, class_node):
        for child in cls.body:
            if isinstance(child, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                if _class_level_assignment_names(child) & referenced_attrs:
                    selected.append((child, "full", cls))

    init_node, init_owner = _resolve_member(tree, class_node, "__init__")
    if init_node is not None and not is_focal(init_owner, "__init__"):
        selected.append((init_node, "full", init_owner))
        seen_methods.add("__init__")

    for name in sorted(called_names):
        if name in seen_methods:
            continue
        node, owner = _resolve_member(tree, class_node, name)
        if node is not None and not is_focal(owner, name):
            selected.append((node, "signature", owner))
            seen_methods.add(name)

    return sorted(selected, key=lambda t: _node_sort_key(t[0]))


def _selected_class_context_nodes(class_node: ast.ClassDef, focal_name: str, called_names: set[str], referenced_attrs: set[str]) -> list[ast.AST]:
    selected: list[ast.AST] = []
    for child in class_node.body:
        if isinstance(child, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            if _class_level_assignment_names(child) & referenced_attrs:
                selected.append(child)
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if child.name == focal_name:
                continue
            if child.name == "__init__" or child.name in called_names:
                selected.append(child)
    return sorted(selected, key=_node_sort_key)


def extract_class_context_for_method(tree, qualified_function_name, called_names) -> str:
    func_node, parents = _find_function(tree, qualified_function_name)
    class_node = _find_enclosing_class(parents)
    if class_node is None:
        return ""
    selected_nodes = _selected_class_context_nodes(
        class_node,
        getattr(func_node, "name", ""),
        called_names,
        _collect_self_cls_attr_names(func_node),
    )
    parts = [f"class {class_node.name}:\n    ..."]
    for node in selected_nodes:
        parts.append(ast.unparse(node))
    return "\n\n".join(parts)


def _extract_class_context(tree: ast.AST, source: str, class_node: Optional[ast.ClassDef], func_node: ast.AST, focal_qualname: str, called_names: set[str]) -> tuple[str, list[str], list[ast.AST]]:
    if class_node is None:
        return "", [], []

    referenced_attrs = _collect_self_cls_attr_names(func_node)
    members = _selected_class_members(tree, class_node, focal_qualname, called_names, referenced_attrs)
    parts = [_class_header(source, class_node)]
    names: list[str] = []
    nodes: list[ast.AST] = []
    for node, mode, _owner in members:
        segment = _method_signature(source, node) if mode == "signature" else _member_segment(source, node)
        if not segment:
            continue
        parts.append(segment)
        nodes.append(node)
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            names.extend(sorted(_class_level_assignment_names(node)))
        else:
            names.append(getattr(node, "name", "<unknown>"))
    return "\n\n".join(parts), names, nodes


def _format_section(title: str, snippets: list[str] | str) -> str:
    body = snippets if isinstance(snippets, str) else "\n\n".join(s for s in snippets if s)
    return f"# {title}\n{body}".rstrip()


def _safe_context_error(error: Exception) -> tuple[str, dict[str, object]]:
    metadata = _empty_metadata()
    metadata["context_extraction_error"] = f"{type(error).__name__}: {error}"
    return "", metadata


def build_minimal_context(source: str, qualified_function_name: str) -> tuple[str, dict]:
    try:
        tree = ast.parse(source)
        func_node, parents = _find_function(tree, qualified_function_name)
        class_node = _find_enclosing_class(parents)
        is_method = class_node is not None and parents and parents[-1] is class_node

        focal_names = collect_referenced_names(func_node)
        called_names = collect_called_names(func_node)
        self_cls_calls = _collect_self_cls_called_names(func_node)

        global_nodes = find_referenced_globals(tree, focal_names)
        helper_nodes = find_direct_helpers(tree, called_names)
        exception_nodes = find_custom_exceptions(tree, func_node)
        class_context, class_context_names, class_context_nodes = _extract_class_context(
            tree,
            source,
            class_node if is_method else None,
            func_node,
            qualified_function_name,
            self_cls_calls,
        )

        selected_for_imports: list[ast.AST] = [func_node]
        selected_for_imports.extend(global_nodes)
        selected_for_imports.extend(helper_nodes)
        selected_for_imports.extend(exception_nodes)
        selected_for_imports.extend(class_context_nodes)
        import_names: set[str] = set()
        for node in selected_for_imports:
            import_names.update(collect_referenced_names(node))
        import_nodes = find_relevant_imports(tree, import_names)

        import_snippets = [_source_segment(source, node) for node in sorted(import_nodes, key=_node_sort_key)]
        global_snippets = [_source_segment(source, node) for node in sorted(global_nodes, key=_node_sort_key)]
        exception_snippets = [_source_segment(source, node) for node in sorted(exception_nodes, key=_node_sort_key)]
        helper_snippets = [_source_segment(source, node) for node in sorted(helper_nodes, key=_node_sort_key)]

        context = "\n\n".join(
            [
                _format_section("Relevant imports", import_snippets),
                _format_section("Relevant constants and globals", global_snippets),
                _format_section("Relevant custom exceptions", exception_snippets),
                _format_section("Relevant class context, if focal target is a method", class_context),
                _format_section("Direct helper functions", helper_snippets),
            ]
        )

        metadata = _empty_metadata()
        metadata["imports"] = sorted({name for node in import_nodes for name in _import_bound_names(node)})
        metadata["globals"] = sorted({name for node in global_nodes for name in _assigned_names(node)})
        metadata["helpers"] = sorted(getattr(node, "name", "") for node in helper_nodes if getattr(node, "name", ""))
        metadata["exceptions"] = sorted(getattr(node, "name", "") for node in exception_nodes if getattr(node, "name", ""))
        metadata["is_method"] = is_method
        if class_context_names:
            metadata["class_context"] = sorted(class_context_names)
        return context, metadata
    except Exception as exc:
        return _safe_context_error(exc)
