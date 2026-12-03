---
name: coding-style
description: >-
  Enforce strict Python coding style, naming, typing, import, control-flow,
  logging, error-handling, and testing conventions derived from sglang-omni's
  coding-style guide. Use this skill when writing new Python code, refactoring
  existing modules, or performing code reviews to check style compliance.
---

# Coding Style

Apply the full coding style specification in [coding-style.md](./references/coding-style.md) whenever writing, refactoring, or reviewing Python code and tests.

## When to Read the Full Reference

Always read [coding-style.md](./references/coding-style.md) before authoring non-trivial code or running a style review so that every rule, exception, and do/don't example is applied accurately.

## Core Non-Negotiable Rules (Quick Checklist)

1. **Simplicity & Non-Duplication**: Only extract a helper, wrapper, or abstraction when it has at least 2 call sites now and clarifies callers. Do not reinvent stdlib/imported utilities or add speculative base classes/registries before a second concrete implementation exists.
2. **Language & Comments**: English only; one-line prose paragraphs (no mid-sentence wraps); sparse one-line *why*-only comments; no backticks in Python comments or docstrings; no process markers (`# P1`, `# TODO` without ticket, section banners) or provenance leakage; Google-style 1–3 line docstrings.
3. **Naming**:
   - Name the physical unit in full words everywhere (no clipped words, jargon shorthand, or generic roles like `op`, `rid`, `seq`, `ctx`, `req`, `fn`, `cb`, `data`, `info`, `feat`, `cond`, `cu_seqlens`, `spks`). Keep external contracts (checkpoint/YAML keys, callee kwargs) intact.
   - Do **not** prefix names with `_` by default; only use `_` when a helper must stay invisible outside its defining class/module.
4. **Typing & Signatures**:
   - Full type hints using modern syntax (`X | Y`, `list[int]`, `dict[str, int]`, `X | None`). Never use `Optional`, `Union`, `Any`, `object` (except at untrusted boundaries immediately narrowed via `isinstance`), `Callable`, `TypeVar`, `Generic`, `ParamSpec`, `cast`, or unparameterized containers.
   - Define callbacks as `Protocol` classes with named parameters.
   - Never use `if TYPE_CHECKING:` or quote annotations to dodge imports.
   - Never accept unused parameters only to `del` them.
5. **Imports**:
   - Import at **module scope** only (never inside functions, methods, or factories). Break circular imports structurally by placing dataclasses in the module that constructs them.
   - Group stdlib / third-party / local (alphabetical within each group). Use full package paths for repo-internal imports rather than `__init__.py` re-exports; no wildcard imports.
6. **Data Structures & Control Flow**:
   - Use `@dataclass(kw_only=True)` for internal value objects and `pydantic.BaseModel` for cross-boundary validated schemas.
   - Remove mapping entries with `mapping.pop(key)`, never `del mapping[key]`.
   - Every `if` must have an explicit `else` (use `else: pass` when the other branch is a no-op).
7. **Error Handling & Logging**:
   - Use `assert` for internal invariants; raise specific exceptions for user/environment errors; no bare `except:` or silent `pass`; no speculative `try/except`, `getattr` defaults, or `hasattr` probes on known types.
   - Use stdlib `logging.getLogger(__name__)` with f-strings (no `%`-style interpolation, no manual `[Info]` prefixes).
8. **Config & Tests**:
   - No hardcoded URLs/paths/hostnames; parameters flow top-down without duplicating defaults across layers.
   - Every test must answer "which future diff turns this red?" Test public contracts, fold repetitive cases with parametrize, and avoid testing fakes or internal layout snapshots.

## Review Workflow

When reviewing a diff or file against this skill:

1. Read [coding-style.md](./references/coding-style.md) in full.
2. Inspect the target code section by section against: Simplicity, Language & Comments, Naming, Typing & Signatures, Data Structures, File Structure, Error Handling, Control Flow, Logging, Config & Magic Values, Imports, and Tests.
3. Report concrete violations with file paths, line numbers, the specific rule broken, and a direct fix.
4. If the repository configures `.pre-commit-config.yaml`, run `pre-commit run --all-files` before finishing edits.
