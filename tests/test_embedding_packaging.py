"""Packaging of the Data Viewer's embedding methods (UMAP default, PaCMAP opt-in).

umap-learn ships with every install through [analytics]: that extra is in the
locked resolve (LOCK_EXTRAS), the standalone installer's always-installed set
(BASE_INSTALL_EXTRAS) and the generated conda envs. PaCMAP is an opt-in extra
that none of those may pull in, because faiss-cpu stopped publishing cp314t
wheels after 1.12.0.
"""

from __future__ import annotations

import re
import sys
import tomllib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import sync_deps  # noqa: E402


def _pyproject() -> dict:
    return tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))


def _extras(pyproject: dict) -> dict[str, list[str]]:
    return pyproject["project"]["optional-dependencies"]


def _requirement(extra: list[str], name: str) -> Requirement | None:
    return next((Requirement(dep) for dep in extra if Requirement(dep).name.lower() == name), None)


def _self_referenced_extras(extra: list[str]) -> set[str]:
    """The extras an aggregate like ``all = ["bfs2[gpu,dev,...]"]`` pulls in."""
    names: set[str] = set()
    for dep in extra:
        req = Requirement(dep)
        if req.name.lower() == "bfs2":
            names.update(req.extras)
    return names


def umap_in_analytics_problems(pyproject: dict) -> list[str]:
    """Why umap-learn would not reach the default install, or [] when it does."""
    umap = _requirement(_extras(pyproject).get("analytics", []), "umap-learn")
    if umap is None:
        return ["umap-learn is not in [analytics]"]
    if umap.marker is not None:
        return [f"umap-learn in [analytics] carries a marker ({umap.marker}); every interpreter must get it"]
    if umap.specifier.contains(Version("0.5.11")):
        return [f"{umap} admits umap-learn below 0.5.12, the oldest release the viewer was measured on"]
    return []


def pacmap_opt_in_problems(pyproject: dict, lock_extras: list[str], base_install_extras: list[str]) -> list[str]:
    """Why [pacmap] would not be a strictly opt-in extra, or [] when it is."""
    extras = _extras(pyproject)
    pacmap = _requirement(extras.get("pacmap", []), "pacmap")
    problems = []
    if pacmap is None:
        problems.append("there is no [pacmap] extra declaring pacmap")
    for name, deps in extras.items():
        if name != "pacmap" and _requirement(deps, "pacmap") is not None:
            problems.append(f"[{name}] requires pacmap directly")
    if "pacmap" in _self_referenced_extras(extras.get("all", [])):
        problems.append("[all] includes [pacmap]")
    if "pacmap" in lock_extras:
        problems.append("LOCK_EXTRAS includes pacmap")
    if "pacmap" in base_install_extras:
        problems.append("the installer's BASE_INSTALL_EXTRAS includes pacmap")
    return problems


@pytest.mark.unit
def test_umap_in_analytics_problems_none_on_the_current_pyproject():
    assert umap_in_analytics_problems(_pyproject()) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    ("analytics", "expected"),
    [
        (["duckdb>=1.4"], "umap-learn is not in [analytics]"),
        (["umap-learn>=0.5"], "admits umap-learn below 0.5.12"),
        (["umap-learn>=0.5.12; python_version < '3.14'"], "carries a marker"),
    ],
)
def test_umap_in_analytics_problems_reports_each_gap(analytics, expected):
    pyproject = {"project": {"optional-dependencies": {"analytics": analytics}}}
    (problem,) = umap_in_analytics_problems(pyproject)
    assert expected in problem


@pytest.mark.unit
def test_umap_reaches_every_default_install_route():
    """[analytics] is what the locks, the installer and the conda envs install."""
    assert "analytics" in sync_deps.LOCK_EXTRAS
    assert "analytics" in sync_deps.parse_installer_constants()["BASE_INSTALL_EXTRAS"]
    assert "analytics" in _self_referenced_extras(_extras(_pyproject())["all"])


@pytest.mark.unit
def test_pacmap_opt_in_problems_none_on_the_current_tree():
    base = sync_deps.parse_installer_constants()["BASE_INSTALL_EXTRAS"]
    assert pacmap_opt_in_problems(_pyproject(), sync_deps.LOCK_EXTRAS, base) == []


@pytest.mark.unit
def test_pacmap_opt_in_problems_reports_every_route_that_would_ship_it():
    pyproject = {
        "project": {
            "optional-dependencies": {
                "analytics": ["pacmap>=0.9.1"],
                "all": ["bfs2[analytics,pacmap]"],
            }
        }
    }
    problems = pacmap_opt_in_problems(pyproject, ["analytics", "pacmap"], ["pacmap"])
    assert problems == [
        "there is no [pacmap] extra declaring pacmap",
        "[analytics] requires pacmap directly",
        "[all] includes [pacmap]",
        "LOCK_EXTRAS includes pacmap",
        "the installer's BASE_INSTALL_EXTRAS includes pacmap",
    ]


@pytest.mark.unit
def test_self_referenced_extras_reads_the_aggregate_and_ignores_other_requirements():
    assert _self_referenced_extras(["bfs2[gpu,analytics]", "numpy>=2"]) == {"gpu", "analytics"}
    assert _self_referenced_extras([]) == set()


@pytest.mark.unit
@pytest.mark.parametrize("generator", [sync_deps.generate_env_bfs2_cpu, sync_deps.generate_env_bfs2_gpu])
def test_generated_conda_envs_install_umap_and_never_pacmap(generator):
    data = _pyproject()
    output = generator(sync_deps.deps_dict(data["project"]["dependencies"]), _extras(data))
    assert re.search(r"^\s*-\s*umap-learn>=0\.5\.12\s*$", output, re.M)
    assert not re.search(r"^\s*-\s*(pacmap|faiss)", output, re.M | re.I)
