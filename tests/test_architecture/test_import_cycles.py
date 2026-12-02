"""Guard the lazy-import convention that keeps bfs2's package cycles from biting.

Several bfs2 subpackages depend on each other in both directions. Each of those
cycles is broken in exactly one direction by a *function-local* import, so the
module-level import graph stays acyclic and Python never hits a circular import.

That property is currently held by convention alone: promoting one of those
in-function imports to module level would reintroduce a real cycle, and the
failure would show up as an ImportError at runtime rather than in review. These
tests pin the convention so CI catches the regression instead.

The check parses with ``ast`` and collects *module-scope* imports: every scope
entered while the module body runs. That is top-level statements plus anything
nested in a ``try``/``except``/``else``/``finally``, ``if``, ``for``, ``while``,
``with`` or ``match`` block, or a class body - all of those execute during
import and create eager dependencies just like a bare top-level import. Only
imports inside functions and methods, or inside an ``if TYPE_CHECKING`` guard,
are excluded, since neither runs at import time.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

BFS2_ROOT = Path(__file__).resolve().parents[2] / "bfs2"

# Directed edges that MUST NOT exist at module level. Each is the lazy half of a
# real package cycle; see docs and `graphify` analysis for how they were found.
BANNED_MODULE_LEVEL_EDGES = [
    ("preprocessing", "segmentation"),
    ("config", "io"),
    ("types", "training"),
]

# bfs2.utils is the stable core: everything depends on it, it depends on no other
# bfs2 subpackage (Martin instability I = 0.00). Keep it that way.
DEPENDENCY_FREE_PACKAGES = ["utils"]


def module_scope_import_nodes(tree: ast.Module) -> list[ast.Import | ast.ImportFrom]:
    """Return every import that executes when the module is imported.

    That is every scope entered while the module body runs: top-level
    statements, ``try`` blocks (a ``try: import x except ImportError: ...`` is
    an eager dependency, so a cycle hiding in one is a real circular import),
    and equally ``if`` / ``for`` / ``while`` / ``with`` / ``match`` blocks and
    class bodies, which all execute at import time too.

    Only two scopes are skipped, because neither runs on import: function and
    method bodies, and the body of an ``if TYPE_CHECKING:`` guard. That guard's
    ``else`` branch *does* run, so it is still traversed.
    """
    found: list[ast.Import | ast.ImportFrom] = []

    # Names currently bound to the `typing` module, so that only *typing's*
    # TYPE_CHECKING is treated as a deferred guard. An unrelated attribute that
    # happens to be spelled the same (`RuntimeConfig.TYPE_CHECKING`) guards a
    # branch that really does run at import time.
    #
    # This is maintained as the traversal walks the module in execution order,
    # not collected up front: a name that is rebound before the guard
    # (`import typing as t` ... `t = RuntimeConfig`) no longer refers to typing,
    # and treating it as a guard would silently defer a branch that runs. Names
    # bound inside a function body never enter the set, because those bodies are
    # not traversed at all.
    typing_aliases = {"typing"}

    def rebind(node: ast.AST) -> None:
        """Drop any alias this statement rebinds to something that is not typing."""
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = list(node.targets)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
            targets = [node.target]
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            targets = [item.optional_vars for item in node.items if item.optional_vars]
        for target in targets:
            for name in ast.walk(target):
                if isinstance(name, ast.Name):
                    typing_aliases.discard(name.id)

    def bind_imports(node: ast.Import | ast.ImportFrom) -> None:
        """Add aliases bound to typing; drop those rebound to anything else."""
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                typing_aliases.discard(alias.asname or alias.name)
            return
        for alias in node.names:
            if alias.name == "typing":
                typing_aliases.add(alias.asname or "typing")
            else:
                typing_aliases.discard(alias.asname or alias.name.split(".")[0])

    def is_type_checking_guard(node: ast.If) -> bool:
        """True for ``if TYPE_CHECKING:`` / ``if typing.TYPE_CHECKING:``."""
        test = node.test
        if isinstance(test, ast.Name):
            return test.id == "TYPE_CHECKING"
        return (
            isinstance(test, ast.Attribute)
            and test.attr == "TYPE_CHECKING"
            and isinstance(test.value, ast.Name)
            and test.value.id in typing_aliases
        )

    def visit(node: ast.AST) -> None:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            found.append(node)
            bind_imports(node)
            return
        # A function body runs on call, not on import.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return
        rebind(node)
        if isinstance(node, ast.If) and is_type_checking_guard(node):
            for statement in node.orelse:
                visit(statement)
            return
        for child in ast.iter_child_nodes(node):
            visit(child)

    visit(tree)
    return found


def module_level_bfs2_imports(source: str) -> set[str]:
    """Return bfs2 subpackage names imported at module scope by ``source``.

    An import inside a function or an ``if TYPE_CHECKING`` block does not create
    an import-time dependency and is ignored; a top-level ``try`` block does.
    """
    tree = ast.parse(source)
    found: set[str] = set()
    for node in module_scope_import_nodes(tree):
        dotted: list[str] = []
        if isinstance(node, ast.Import):
            dotted = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level >= 2 and node.module:
                # `from ..segmentation import x` inside bfs2/<pkg>/ -> bfs2.segmentation
                dotted = [f"bfs2.{node.module}"]
            elif not node.level and node.module:
                dotted = [node.module]
        for name in dotted:
            parts = name.split(".")
            if parts[0] == "bfs2" and len(parts) > 1:
                found.add(parts[1])
    return found


def _package_of(path: Path) -> str:
    """Subpackage a bfs2 file belongs to ('cli.py' -> 'bfs2(root)')."""
    rel = path.relative_to(BFS2_ROOT).as_posix().split("/")
    return rel[0] if len(rel) > 1 else "bfs2(root)"


def _module_level_edges() -> dict[str, set[tuple[str, str]]]:
    """Map 'importer -> imported' subpackage edges to the files that create them."""
    edges: dict[str, set[tuple[str, str]]] = {}
    for path in sorted(BFS2_ROOT.rglob("*.py")):
        owner = _package_of(path)
        try:
            imports = module_level_bfs2_imports(path.read_text(encoding="utf-8"))
        except SyntaxError:  # pragma: no cover - a broken file fails other tests first
            continue
        for dep in imports:
            if dep == owner:
                continue
            edges.setdefault(f"{owner}->{dep}", set()).add((path.relative_to(BFS2_ROOT.parent).as_posix(), dep))
    return edges


@pytest.mark.unit
@pytest.mark.parametrize(("importer", "imported"), BANNED_MODULE_LEVEL_EDGES)
def test_cycle_breaking_imports_stay_function_local(importer: str, imported: str):
    """Test that a lazy cycle-breaking import was not promoted to module level."""
    offenders = _module_level_edges().get(f"{importer}->{imported}", set())
    assert not offenders, (
        f"bfs2/{importer}/ imports bfs2.{imported} at module level in: "
        f"{sorted(f for f, _ in offenders)}. This reintroduces a package import "
        f"cycle. Move the import inside the function that needs it, as the other "
        f"cycle-breaking imports in this codebase do."
    )


@pytest.mark.unit
@pytest.mark.parametrize("package", DEPENDENCY_FREE_PACKAGES)
def test_stable_core_package_has_no_bfs2_dependencies(package: str):
    """Test that bfs2.utils imports no other bfs2 subpackage at module level."""
    offenders = {edge: files for edge, files in _module_level_edges().items() if edge.startswith(f"{package}->")}
    assert not offenders, (
        f"bfs2/{package}/ must not depend on any other bfs2 subpackage - it is the "
        f"stable core that everything else imports. Found: "
        f"{ {e: sorted(f for f, _ in v) for e, v in offenders.items()} }"
    )


@pytest.mark.unit
def test_module_level_bfs2_imports_ignores_function_local_imports():
    """Test that the parser counts top-level imports and skips nested ones."""
    source = (
        "import os\n"
        "import bfs2.utils.xp\n"
        "from bfs2.config.params_io import get_param\n"
        "from ..io import metadata_extractor\n"
        "if TYPE_CHECKING:\n"
        "    from bfs2.types.requests import PreprocessRequest\n"
        "def f():\n"
        "    from bfs2.training.sampling import parse_class_fraction_rule\n"
        "    return parse_class_fraction_rule\n"
    )
    assert module_level_bfs2_imports(source) == {"utils", "config", "io"}


@pytest.mark.unit
def test_module_level_bfs2_imports_ignores_non_bfs2_packages():
    """Test that third-party and stdlib imports are not reported as bfs2 deps."""
    source = "import numpy as np\nfrom pathlib import Path\nimport bfs2\n"
    assert module_level_bfs2_imports(source) == set()


@pytest.mark.unit
def test_module_level_bfs2_imports_counts_top_level_try_blocks():
    """Test that imports inside a module-scope try block are counted."""
    source = (
        "try:\n"
        "    from bfs2.segmentation.steps import thing\n"
        "except ImportError:\n"
        "    from bfs2.tracking.orchestrator import fallback\n"
        "else:\n"
        "    from bfs2.features.image_utils import extra\n"
        "finally:\n"
        "    from bfs2.analytics.catalog import always\n"
    )
    assert module_level_bfs2_imports(source) == {
        "segmentation",
        "tracking",
        "features",
        "analytics",
    }


# ---------------------------------------------------------------------------
# Module-level acyclicity
#
# The package-level guards above pin the three edges we know about. This one is
# the general invariant underneath them: bfs2's *module* import graph must have
# no cycles at all. It is what actually keeps Python from raising ImportError,
# and it catches a new cycle between packages we never thought to enumerate.
#
# `io` and `preprocessing` genuinely import each other at module level
# (io/filelist_generator.py -> preprocessing.crop, and
# preprocessing/orchestrator.py -> io.metadata_extractor). That is safe only
# because the individual *modules* form a DAG. This test is what makes that
# safety explicit instead of accidental.
# ---------------------------------------------------------------------------


def build_module_import_graph(root: Path) -> dict[str, set[str]]:
    """Map each bfs2 module to the modules it imports at module level.

    Importing ``a.b.c`` also executes ``a/__init__.py`` and ``a/b/__init__.py``,
    so ancestor packages of a target are edges too. Ancestors of the *importing*
    module are skipped: a submodule reaching its own package's ``__init__`` is
    the ordinary Python layout, not a dependency cycle.
    """
    modules: dict[str, Path] = {}
    for path in sorted(root.rglob("*.py")):
        parts = path.relative_to(root.parent).with_suffix("").as_posix().split("/")
        if parts[-1] == "__init__":
            parts = parts[:-1]
        modules[".".join(parts)] = path
    known = set(modules)

    def resolve(dotted: str) -> str | None:
        """Longest known module that ``dotted`` refers to (module or package)."""
        while dotted and dotted not in known:
            dotted = dotted.rsplit(".", 1)[0] if "." in dotted else ""
        return dotted or None

    graph: dict[str, set[str]] = {name: set() for name in modules}
    for name, path in modules.items():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:  # pragma: no cover - a broken file fails other tests first
            continue
        anchor = name if path.name == "__init__.py" else name.rpartition(".")[0] or name
        for node in module_scope_import_nodes(tree):
            candidates: list[str] = []
            if isinstance(node, ast.Import):
                candidates = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    upward = anchor.split(".")
                    if node.level > 1:
                        upward = upward[: len(upward) - (node.level - 1)]
                    prefix = ".".join(upward)
                    base = f"{prefix}.{node.module}" if node.module else prefix
                    candidates = [f"{base}.{a.name}" for a in node.names] + [base]
                elif node.module:
                    candidates = [f"{node.module}.{a.name}" for a in node.names] + [node.module]
            for candidate in candidates:
                if not candidate.startswith("bfs2"):
                    continue
                target = resolve(candidate)
                if not target or target == name:
                    continue
                pieces = target.split(".")
                reached = [target] + [".".join(pieces[:i]) for i in range(1, len(pieces))]
                for dep in reached:
                    if dep not in known or dep == name:
                        continue
                    if name.startswith(dep + "."):  # own package's __init__
                        continue
                    graph[name].add(dep)
    return graph


def find_import_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    """Return one cycle as a readable chain, or None if the graph is a DAG."""
    UNVISITED, ACTIVE, DONE = 0, 1, 2
    state = dict.fromkeys(graph, UNVISITED)

    for start in graph:
        if state[start] != UNVISITED:
            continue
        # Iterative DFS: bfs2 is deep enough that recursion is a needless risk.
        stack: list[tuple[str, list[str]]] = [(start, [start])]
        state[start] = ACTIVE
        while stack:
            node, chain = stack[-1]
            nxt = next((d for d in sorted(graph.get(node, ())) if state.get(d) != DONE), None)
            if nxt is None:
                state[node] = DONE
                stack.pop()
                continue
            if state.get(nxt) == ACTIVE:
                return chain[chain.index(nxt) :] + [nxt] if nxt in chain else [node, nxt]
            state[nxt] = ACTIVE
            stack.append((nxt, chain + [nxt]))
    return None


@pytest.mark.unit
def test_bfs2_module_import_graph_is_acyclic():
    """Test that no bfs2 modules import each other in a cycle at module level."""
    cycle = find_import_cycle(build_module_import_graph(BFS2_ROOT))
    assert cycle is None, (
        "Circular module-level import detected in bfs2: "
        + " -> ".join(cycle or [])
        + ". Break it by moving one of these imports inside the function that "
        "needs it, as the other cycle-breaking imports in this codebase do."
    )


@pytest.mark.unit
def test_find_import_cycle_detects_a_planted_cycle(tmp_path: Path):
    """Test that the detector reports a real cycle instead of silently passing."""
    pkg = tmp_path / "bfs2" / "alpha"
    pkg.mkdir(parents=True)
    (tmp_path / "bfs2" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "one.py").write_text("from bfs2.alpha.two import thing\n", encoding="utf-8")
    (pkg / "two.py").write_text("from bfs2.alpha.one import other\n", encoding="utf-8")

    cycle = find_import_cycle(build_module_import_graph(tmp_path / "bfs2"))
    assert cycle is not None, (
        f"Expected a cycle in the planted package at {tmp_path / 'bfs2'}: "
        "bfs2.alpha.one imports bfs2.alpha.two and bfs2.alpha.two imports "
        "bfs2.alpha.one. Getting None means the detector missed a real cycle."
    )
    assert {"bfs2.alpha.one", "bfs2.alpha.two"}.issubset(set(cycle)), (
        f"Cycle must name both planted modules bfs2.alpha.one and bfs2.alpha.two; got {cycle}."
    )


@pytest.mark.unit
def test_find_import_cycle_detects_a_cycle_hidden_in_a_try_block(tmp_path: Path):
    """Test that a cycle closed by a top-level try-block import is still caught.

    ``try: import x except ImportError:`` at module scope runs during import, so
    it closes a cycle exactly like a bare top-level import would.
    """
    pkg = tmp_path / "bfs2" / "gamma"
    pkg.mkdir(parents=True)
    (tmp_path / "bfs2" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "one.py").write_text("from bfs2.gamma.two import thing\n", encoding="utf-8")
    (pkg / "two.py").write_text(
        "try:\n    from bfs2.gamma.one import other\nexcept ImportError:\n    other = None\n",
        encoding="utf-8",
    )

    cycle = find_import_cycle(build_module_import_graph(tmp_path / "bfs2"))
    assert cycle is not None, (
        f"Expected a cycle in the planted package at {tmp_path / 'bfs2'}: "
        "bfs2.gamma.two closes it with an import inside a top-level try block, "
        "which runs at import time. Getting None means the detector stopped "
        "descending into try blocks."
    )
    assert {"bfs2.gamma.one", "bfs2.gamma.two"}.issubset(set(cycle)), (
        f"Cycle must name both planted modules bfs2.gamma.one and bfs2.gamma.two; got {cycle}."
    )


@pytest.mark.unit
def test_find_import_cycle_returns_none_for_a_dag(tmp_path: Path):
    """Test that a clean one-directional import chain is not reported."""
    pkg = tmp_path / "bfs2" / "beta"
    pkg.mkdir(parents=True)
    (tmp_path / "bfs2" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "leaf.py").write_text("import os\n", encoding="utf-8")
    (pkg / "trunk.py").write_text("from bfs2.beta.leaf import thing\n", encoding="utf-8")

    cycle = find_import_cycle(build_module_import_graph(tmp_path / "bfs2"))
    assert cycle is None, (
        f"Expected no cycle in the planted package at {tmp_path / 'bfs2'}: "
        "bfs2.beta.trunk imports bfs2.beta.leaf and nothing imports back, so "
        f"the graph is a DAG. Reporting {cycle} is a false positive."
    )


@pytest.mark.unit
def test_find_import_cycle_detects_a_cycle_hidden_in_a_top_level_conditional(
    tmp_path: Path,
):
    """Test that a cycle closed by an import in a top-level ``if`` is caught.

    A module-scope ``if`` runs during import just like a ``try`` does, so an
    import nested in one is an eager dependency. Only function bodies and
    ``if TYPE_CHECKING:`` guards are deferred.
    """
    pkg = tmp_path / "bfs2" / "delta"
    pkg.mkdir(parents=True)
    (tmp_path / "bfs2" / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "one.py").write_text("from bfs2.delta.two import thing\n", encoding="utf-8")
    (pkg / "two.py").write_text(
        "import sys\n\nif sys.version_info >= (3, 11):\n    from bfs2.delta.one import other\n",
        encoding="utf-8",
    )

    cycle = find_import_cycle(build_module_import_graph(tmp_path / "bfs2"))
    assert cycle is not None, (
        f"Expected a cycle in the planted package at {tmp_path / 'bfs2'}: "
        "bfs2.delta.two closes it with an import inside a top-level "
        "'if sys.version_info' block, which runs at import time. Getting None "
        "means the detector only descends into try blocks."
    )
    assert {"bfs2.delta.one", "bfs2.delta.two"}.issubset(set(cycle)), (
        f"Cycle must name both planted modules bfs2.delta.one and bfs2.delta.two; got {cycle}."
    )


@pytest.mark.unit
def test_module_scope_import_nodes_skips_type_checking_guard_body():
    """Test that ``if TYPE_CHECKING:`` imports are ignored but its else is not.

    The guard body never runs at import time, so it cannot close a cycle; the
    ``else`` branch does run and must still be collected.
    """
    tree = ast.parse(
        "from typing import TYPE_CHECKING\n\n"
        "if TYPE_CHECKING:\n    from bfs2.deferred import Deferred\n"
        "else:\n    from bfs2.eager import Eager\n"
    )
    modules = {
        node.module for node in module_scope_import_nodes(tree) if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "bfs2.deferred" not in modules, (
        "An 'if TYPE_CHECKING:' import is deferred and must not be treated as "
        f"an import-time dependency; collected {sorted(modules)}."
    )
    assert "bfs2.eager" in modules, (
        "The else branch of an 'if TYPE_CHECKING:' guard runs at import time "
        f"and must be collected; collected {sorted(modules)}."
    )


@pytest.mark.unit
def test_module_scope_import_nodes_only_defers_typings_type_checking():
    """Test that a look-alike ``X.TYPE_CHECKING`` guard is not treated as deferred.

    Only ``typing.TYPE_CHECKING`` defers execution. An unrelated attribute that
    happens to share the name guards a branch that really runs at import time,
    so imports inside it are eager dependencies and must be collected.
    """
    tree = ast.parse(
        "import typing\n"
        "from bfs2.config import RuntimeConfig\n\n"
        "if typing.TYPE_CHECKING:\n    from bfs2.deferred import Deferred\n"
        "if RuntimeConfig.TYPE_CHECKING:\n    from bfs2.lookalike import Eager\n"
    )
    modules = {
        node.module for node in module_scope_import_nodes(tree) if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "bfs2.deferred" not in modules, (
        f"'if typing.TYPE_CHECKING:' is deferred and must not be collected; collected {sorted(modules)}."
    )
    assert "bfs2.lookalike" in modules, (
        "'if RuntimeConfig.TYPE_CHECKING:' is an ordinary runtime branch that "
        "executes at import time, so its imports are real edges and must be "
        f"collected; collected {sorted(modules)}."
    )


@pytest.mark.unit
def test_module_scope_import_nodes_honours_a_typing_module_alias():
    """Test that ``import typing as t`` still defers ``t.TYPE_CHECKING``."""
    tree = ast.parse(
        "import typing as t\n\n"
        "if t.TYPE_CHECKING:\n    from bfs2.deferred import Deferred\n"
        "else:\n    from bfs2.eager import Eager\n"
    )
    modules = {
        node.module for node in module_scope_import_nodes(tree) if isinstance(node, ast.ImportFrom) and node.module
    }
    assert modules == {"bfs2.eager"}, (
        "An aliased 'import typing as t' guard must still defer its body while "
        f"collecting the else branch; collected {sorted(modules)}."
    )


@pytest.mark.unit
def test_module_scope_import_nodes_drops_a_rebound_typing_alias():
    """Test that rebinding a typing alias stops it deferring a later guard.

    ``import typing as t`` then ``t = RuntimeConfig`` leaves ``t.TYPE_CHECKING``
    an ordinary runtime branch, so its imports run at import time and are real
    edges.
    """
    tree = ast.parse(
        "import typing as t\n"
        "from bfs2.config import RuntimeConfig\n\n"
        "t = RuntimeConfig\n"
        "if t.TYPE_CHECKING:\n    from bfs2.rebound import Eager\n"
    )
    modules = {
        node.module for node in module_scope_import_nodes(tree) if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "bfs2.rebound" in modules, (
        "'t' was rebound to RuntimeConfig before the guard, so "
        "'if t.TYPE_CHECKING:' is an ordinary runtime branch and its imports "
        f"must be collected; collected {sorted(modules)}."
    )


@pytest.mark.unit
def test_module_scope_import_nodes_ignores_a_typing_alias_bound_in_a_function():
    """Test that a function-local ``import typing as t`` does not leak out.

    The function body never runs at import time, so its binding must not make a
    module-level ``t.TYPE_CHECKING`` look like typing's.
    """
    tree = ast.parse(
        "from bfs2.config import RuntimeConfig\n\n"
        "def helper():\n    import typing as t\n    return t\n\n"
        "t = RuntimeConfig\n"
        "if t.TYPE_CHECKING:\n    from bfs2.leaked import Eager\n"
    )
    modules = {
        node.module for node in module_scope_import_nodes(tree) if isinstance(node, ast.ImportFrom) and node.module
    }
    assert "bfs2.leaked" in modules, (
        f"A typing alias bound inside a function body must not defer a module-level guard; collected {sorted(modules)}."
    )


@pytest.mark.unit
def test_tach_declares_every_subpackage_bfs2_types_imports():
    """Test that tach.toml's ``bfs2.types`` entry matches what the code imports.

    ``tach.toml`` is the repo's declared architecture and nothing in CI runs
    ``tach check`` (it ships in the optional ``dev-graph`` extra), so a
    declaration only stays true if something asserts it. ``bfs2/types`` reaches
    ``bfs2.config.params_io`` for the CSV coercion helpers, which has to be
    declared even though the imports are function-local: tach models an edge
    either way, and the point of the file is to record which packages may
    depend on which.

    Scope is deliberately one module. The wider graph has pre-existing drift in
    most of its entries and only ``bfs2.types`` is in this PR's diff. The
    ``bfs2`` root module is excluded for the same reason: ``bfs2.types``
    reaches ``bfs2.training.sampling``, and ``bfs2.training`` has no entry of
    its own, so tach folds it into the root -- undeclared on ``main`` already
    and not something to change here.
    """
    import tomllib

    repo_root = BFS2_ROOT.parent
    config = tomllib.loads((repo_root / "tach.toml").read_text(encoding="utf-8"))
    declared_modules = {module["path"] for module in config["modules"]}
    declared_deps = next(
        set(module.get("depends_on", [])) for module in config["modules"] if module["path"] == "bfs2.types"
    )

    imported: set[str] = set()
    for source in sorted((BFS2_ROOT / "types").rglob("*.py")):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                parts = name.split(".")
                if len(parts) < 2 or parts[0] != "bfs2":
                    continue
                package = f"bfs2.{parts[1]}"
                # Only packages tach models as their own module; anything else
                # belongs to the bfs2 root, which is out of scope (see above).
                if package in declared_modules and package != "bfs2.types":
                    imported.add(package)

    missing = sorted(imported - declared_deps)
    assert not missing, (
        f"bfs2/types imports {missing}, but tach.toml declares "
        f"bfs2.types depends_on = {sorted(declared_deps)}. Add the package(s) there, "
        f"or move the import so the declaration stays true."
    )


@pytest.mark.unit
def test_tach_declares_that_bfs2_api_depends_on_bfs2_analytics():
    """``bfs2.api`` reaches ``bfs2.analytics`` (batch QC, the multi-project store) lazily.

    tach models a function-local import as an edge too, so the declaration must name it. Scope is
    this one edge: ``bfs2.api``'s entry has older drift (``bfs2.plugins``, ``bfs2.postprocessing``)
    that is not this test's to settle.
    """
    import tomllib

    config = tomllib.loads((BFS2_ROOT.parent / "tach.toml").read_text(encoding="utf-8"))
    declared = next(set(m.get("depends_on", [])) for m in config["modules"] if m["path"] == "bfs2.api")
    tree = ast.parse((BFS2_ROOT / "api.py").read_text(encoding="utf-8"))
    imports_analytics = any(
        isinstance(node, ast.ImportFrom)
        and node.module is not None
        and (
            (node.level == 1 and node.module.split(".")[0] == "analytics")
            or (node.level == 0 and node.module.split(".")[:2] == ["bfs2", "analytics"])
        )
        for node in ast.walk(tree)
    )
    assert imports_analytics, "bfs2/api.py no longer imports bfs2.analytics; drop this test and the declaration"
    assert "bfs2.analytics" in declared, (
        f"bfs2/api.py imports bfs2.analytics, but tach.toml declares bfs2.api depends_on = {sorted(declared)}."
    )
