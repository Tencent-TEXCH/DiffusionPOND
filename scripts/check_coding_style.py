"""Stdlib-only coding-style gate for DiffusionPOND (src/, scripts/, tests/)."""

from __future__ import annotations

import ast
import io
import sys
import tokenize
from pathlib import Path

MAX_LINES = 400
MAX_DOCSTRING_LINES = 3
BANNED_TYPING_NAMES = frozenset(
    {
        "Any",
        "AnyStr",
        "Callable",
        "Concatenate",
        "Dict",
        "FrozenSet",
        "Generic",
        "List",
        "Optional",
        "ParamSpec",
        "Set",
        "TYPE_CHECKING",
        "Tuple",
        "Type",
        "TypeVar",
        "TypeVarTuple",
        "Union",
        "cast",
    }
)
BANNED_ABC_NAMES = frozenset({"Callable"})
UNPARAMETERIZED_GENERICS = frozenset(
    {"dict", "list", "tuple", "set", "frozenset", "Sequence", "Mapping", "Iterable", "Iterator"}
)
LOGGER_METHODS = frozenset({"debug", "info", "warning", "error", "exception", "critical"})
MUTABLE_DEFAULT_NODES = (ast.List, ast.Dict, ast.Set)


def _check_comments_and_docstrings(
    path: str, source: str, tree: ast.AST, errors: list[str]
) -> None:
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type != tokenize.COMMENT:
            continue
        comment = token.string
        if "`" in comment:
            errors.append(f"{path}:{token.start[0]}: backtick in comment")
        if "type: ignore" in comment:
            errors.append(f"{path}:{token.start[0]}: type: ignore comment disallowed")
        if "# noqa" in comment and "# noqa:" not in comment:
            errors.append(f"{path}:{token.start[0]}: bare noqa without rule code disallowed")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc is None:
                continue
            lineno = getattr(node, "lineno", 1)
            if "`" in doc:
                errors.append(f"{path}:{lineno}: backtick in docstring")
            lines = doc.strip().splitlines()
            if len(lines) > MAX_DOCSTRING_LINES:
                name = getattr(node, "name", "<module>")
                errors.append(
                    f"{path}:{lineno}: docstring on {name} has {len(lines)} lines (> {MAX_DOCSTRING_LINES})"
                )


def _check_annotation(
    path: str, lineno: int, label: str, annotation: ast.AST, errors: list[str]
) -> None:
    if isinstance(annotation, ast.Subscript):
        if isinstance(annotation.value, ast.Name) and annotation.value.id == "Literal":
            return
        _check_annotation(path, lineno, label, annotation.slice, errors)
        return
    if isinstance(annotation, ast.Name) and annotation.id in UNPARAMETERIZED_GENERICS:
        errors.append(f"{path}:{lineno}: unparameterized generic {annotation.id} in {label}")
        return
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        errors.append(f"{path}:{lineno}: quoted annotation {annotation.value!r} in {label}")
        return
    for child in ast.iter_child_nodes(annotation):
        _check_annotation(path, lineno, label, child, errors)


def _is_triton_jit(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for decorator in node.decorator_list:
        if isinstance(decorator, ast.Attribute) and decorator.attr == "jit":
            return True
        if isinstance(decorator, ast.Name) and decorator.id == "jit":
            return True
    return False


def _check_function_rules(
    path: str,
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    is_cli_scope: bool,
    errors: list[str],
) -> None:
    args = node.args
    all_args = [*args.posonlyargs, *args.args, *args.kwonlyargs]
    if args.vararg is not None:
        all_args.append(args.vararg)
    if args.kwarg is not None:
        all_args.append(args.kwarg)
    if not _is_triton_jit(node):
        for idx, arg in enumerate(all_args):
            if idx == 0 and arg.arg in ("self", "cls"):
                continue
            if arg.annotation is None:
                errors.append(
                    f"{path}:{node.lineno}: missing parameter annotation for {arg.arg} in {node.name}"
                )
            else:
                _check_annotation(path, node.lineno, f"{node.name}({arg.arg})", arg.annotation, errors)
        if node.returns is None:
            errors.append(f"{path}:{node.lineno}: missing return annotation in {node.name}")
        else:
            _check_annotation(path, node.lineno, f"{node.name}->return", node.returns, errors)
    for default in (*args.defaults, *(d for d in args.kw_defaults if d is not None)):
        if isinstance(default, MUTABLE_DEFAULT_NODES):
            errors.append(f"{path}:{node.lineno}: mutable default argument in {node.name}")
    param_names = {arg.arg for arg in all_args}
    in_cli = is_cli_scope or node.name == "main"
    for child in ast.walk(node):
        if isinstance(child, ast.Delete):
            for target in child.targets:
                if isinstance(target, ast.Name) and target.id in param_names:
                    errors.append(f"{path}:{child.lineno}: del on parameter {target.id} in {node.name}")
        elif isinstance(child, ast.ImportFrom) and child.module and child.module.startswith("visual_rl"):
            errors.append(f"{path}:{child.lineno}: lazy internal import {child.module} in {node.name}")
        elif isinstance(child, ast.Import):
            for alias in child.names:
                if alias.name.startswith("visual_rl"):
                    errors.append(f"{path}:{child.lineno}: lazy internal import {alias.name} in {node.name}")
        elif (
            not in_cli
            and path.startswith("src/")
            and isinstance(child, ast.Call)
            and isinstance(child.func, ast.Name)
            and child.func.id == "print"
        ):
            errors.append(f"{path}:{child.lineno}: library print() call in {node.name}")


def _check_src_or_script(path: Path, errors: list[str]) -> None:
    rel = path.as_posix()
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    if len(lines) > MAX_LINES:
        errors.append(f"{rel}: {len(lines)} lines (> {MAX_LINES})")
    tree = ast.parse(source, filename=rel)
    _check_comments_and_docstrings(rel, source, tree, errors)
    is_cli_module = rel.startswith("scripts/") or rel in {
        "src/visual_rl/train.py",
        "src/visual_rl/check_environment.py",
        "src/visual_rl/evaluation/vbench.py",
        "src/visual_rl/evaluation/vbench_sample.py",
        "src/visual_rl/evaluation/vbench_score.py",
        "src/visual_rl/evaluation/vbench_report.py",
        "src/visual_rl/evaluation/vidprom_eval.py",
        "src/visual_rl/evaluation/offline_eval.py",
        "src/visual_rl/evaluation/evaluate_vidprom_gemini.py",
        "src/visual_rl/evaluation/package_i2v.py",
        "src/visual_rl/evaluation/prepare_i2v.py",
        "src/visual_rl/evaluation/select_prompts.py",
        "src/visual_rl/export.py",
        "src/visual_rl/prepare_data.py",
        "src/visual_rl/models/convert_rcm_wan.py",
        "src/visual_rl/models/convert_wan.py",
        "src/visual_rl/models/prepare_hunyuan.py",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level > 0:
                errors.append(f"{rel}:{node.lineno}: relative import disallowed")
            for alias in node.names:
                if alias.name == "*":
                    errors.append(f"{rel}:{node.lineno}: wildcard import disallowed")
                if node.module == "typing" and alias.name in BANNED_TYPING_NAMES:
                    errors.append(f"{rel}:{node.lineno}: banned typing import {alias.name}")
                if node.module == "collections.abc" and alias.name in BANNED_ABC_NAMES:
                    errors.append(f"{rel}:{node.lineno}: banned collections.abc import {alias.name}")
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "sys" and node.attr == "path":
                errors.append(f"{rel}:{node.lineno}: sys.path access/mutation disallowed")
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Subscript):
                    errors.append(f"{rel}:{node.lineno}: use .pop() instead of del mapping[key]")
        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                errors.append(f"{rel}:{node.lineno}: bare except disallowed")
            if len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                errors.append(f"{rel}:{node.lineno}: silent except: pass disallowed")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if (
                isinstance(node.func.value, ast.Name)
                and node.func.value.id in ("logger", "logging", "LOG")
                and node.func.attr in LOGGER_METHODS
                and len(node.args) > 1
            ):
                errors.append(f"{rel}:{node.lineno}: use f-strings instead of %-style logging args")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _check_function_rules(rel, node, is_cli_scope=is_cli_module, errors=errors)


def _check_test_file(path: Path, errors: list[str]) -> None:
    rel = path.as_posix()
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    if len(lines) > MAX_LINES:
        errors.append(f"{rel}: {len(lines)} lines (> {MAX_LINES})")
    tree = ast.parse(source, filename=rel)
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("test_"):
            errors.append(f"{rel}:{node.lineno}: cross-test import from {node.module}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("test_"):
                    errors.append(f"{rel}:{node.lineno}: cross-test import {alias.name}")
        elif isinstance(node, ast.Delete):
            for target in node.targets:
                if isinstance(target, ast.Subscript):
                    errors.append(f"{rel}:{node.lineno}: use .pop() instead of del mapping[key]")


def main(argv: list[str] | None = None) -> int:
    targets = [Path(arg) for arg in (argv or ())]
    errors: list[str] = []
    if targets:
        paths = [p for p in targets if p.suffix == ".py" and p.exists()]
    else:
        paths = sorted(
            [
                *Path("src").rglob("*.py"),
                *Path("scripts").rglob("*.py"),
                *Path("tests").rglob("*.py"),
            ]
        )
    for path in paths:
        rel = path.as_posix()
        if rel.startswith(("src/", "scripts/")):
            _check_src_or_script(path, errors)
        elif rel.startswith("tests/"):
            _check_test_file(path, errors)
    if errors:
        for item in errors:
            print(item, file=sys.stderr)
        print(f"Coding-style check failed with {len(errors)} violation(s).", file=sys.stderr)
        return 1
    print(f"Coding-style check passed ({len(paths)} files, 0 violations).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
