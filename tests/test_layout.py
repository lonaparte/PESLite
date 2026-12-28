"""The package has five code parts; the root examples directory contains simulation files."""

import ast
from pathlib import Path

import pytest

import peslite

pytestmark = pytest.mark.static

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "peslite"
PARTS = ("solver", "control", "components", "assembly", "addons")

# What each part may import. The numerical solver kernel is at the bottom; the application runner
# (solver.simulation) is deliberately at the top. Optional analysis addons consume observations,
# completed simulations and shared solver primitives; core execution does not depend on them.
BELOW = {
    "solver": {"solver"},
    "control": {"solver", "control"},
    "components": {"solver", "control", "components"},
    "assembly": {"solver", "control", "components", "assembly"},
    "addons": {"solver", "control", "components", "assembly", "addons"},
}
TOP = {"solver/simulation.py"}
INTEGRATIONS = {"gui"}
ROOT_MODULES = {"__init__.py", "__main__.py", "cli.py", "defaults.py"}
SHARED = {"defaults"}


def _imports(path):
    """Return package-relative module paths imported by one source file."""
    rel = path.relative_to(PACKAGE).with_suffix("")
    here = list(rel.parts[:-1])
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.level:
            base = here[:len(here) - (node.level - 1)]
            target = base + (node.module.split(".") if node.module else [])
            if target:
                out.add(tuple(target))
    return out


def test_the_package_has_five_code_parts_and_shared_defaults():
    entries = {p.name for p in PACKAGE.iterdir() if p.name != "__pycache__"}
    assert entries == {"gui", *ROOT_MODULES, *PARTS}


def test_the_root_examples_directory_contains_only_simulation_files():
    examples = ROOT / "examples"
    assert examples.is_dir()
    from peslite.cli import CASE_SUFFIXES
    assert {path.suffix for path in examples.iterdir() if path.is_file()} <= set(CASE_SUFFIXES)


def test_each_part_imports_only_the_parts_below_it():
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(PACKAGE)
        if rel.as_posix() in (*ROOT_MODULES, *TOP) or rel.parts[0] in INTEGRATIONS:
            continue
        allowed = BELOW[rel.parts[0]] | SHARED
        wrong = {
            target for target in _imports(path)
            if target[0] not in allowed
            and not (rel.parts[0] == "components"
                     and target[:2] == ("assembly", "elements"))
        }
        assert not wrong, f"{rel} imports {sorted(wrong)}"


def test_the_package_is_imported_from_src():
    assert Path(peslite.__file__).resolve() == PACKAGE / "__init__.py"
