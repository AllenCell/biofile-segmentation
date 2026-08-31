"""Guards on the GitHub Actions workflow definitions (C8, C9, C28).

These are config files no other test covers, and the failure modes are silent:
a third-party action left on a mutable branch ref keeps working right up until
its owner repoints the branch, and a missing vulnerability scan produces no
signal at all.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_DIR = REPO_ROOT / ".github" / "workflows"

# Namespaces resolved by the same service that runs the job. A SHA pin buys no
# isolation there, so they are allowed to stay on major tags.
_USES_RE = re.compile(r"^\s*-?\s*uses:\s*(?P<ref>\S+)", re.MULTILINE)
def _iter_uses() -> list[tuple[Path, str]]:
    found: list[tuple[Path, str]] = []
    for wf in sorted(WORKFLOW_DIR.glob("*.yml")) + sorted(WORKFLOW_DIR.glob("*.yaml")):
        for match in _USES_RE.finditer(wf.read_text(encoding="utf-8")):
            found.append((wf, match.group("ref")))
    return found


def test_workflow_dir_exists_and_has_uses_lines():
    """Guard the guard: a broken glob must not make the checks below vacuous."""
    uses = _iter_uses()
    assert len(uses) > 20, f"expected the workflow scan to find actions, got {len(uses)}"


def test_no_action_is_pinned_to_a_mutable_branch():
    """A branch ref (`@main`, `@master`, `@develop`) is repointable by the
    action's owner at any time. `docker.yml`'s publish job holds
    `packages: write` on ghcr.io, so code pulled through such a ref can push an
    image under our namespace with no change on our side. A version tag is the
    repo-wide convention and is what Dependabot maintains; SHA pinning was
    considered and rejected as a per-workflow policy."""
    offenders = [
        f"{wf.name}: {ref}"
        for wf, ref in _iter_uses()
        if "@" in ref and ref.rsplit("@", 1)[1] in {"main", "master", "develop", "HEAD"}
    ]
    assert not offenders, (
        "Actions pinned to a mutable branch: "
        + ", ".join(offenders)
        + ". Use a maintained version tag (e.g. `@v1.3.1`), which is what every "
        "other workflow here does and what Dependabot bumps weekly. Do not "
        "SHA-pin in a single workflow: mixing the two policies makes action "
        "maintenance inconsistent across the repo."
    )


def test_lint_job_runs_a_dependency_vulnerability_scan():
    """Nothing scanned dependency advisories before this step existed, so a
    known-vulnerable pin could sit in install/requirements/ indefinitely."""
    workflow = yaml.safe_load((WORKFLOW_DIR / "test.yml").read_text(encoding="utf-8"))
    steps = workflow["jobs"]["lint"]["steps"]
    audit = [s for s in steps if "pip-audit --no-deps" in str(s.get("run", ""))]
    assert audit, "the Lint job must run pip-audit over the pinned requirements files"

    body = audit[0]["run"]
    # Only fully-pinned, index-line-free files can be audited without a real pip
    # resolve (which fails building numba on 3.13); requirements-ci.txt is the
    # set CI installs.
    assert "install/requirements/requirements-ci.txt" in body
    # A `cmd | tee` pipeline reports tee's status, so every finding would be
    # silently reported as a pass without pipefail.
    assert "set -o pipefail" in body
    # Advisory databases change with no commit of ours; a blocking gate would
    # red unrelated PRs the day a new CVE lands in a transitive dependency.
    assert audit[0].get("continue-on-error") is True

    installs = [s for s in steps if "uv pip install" in str(s.get("run", ""))]
    assert any("pip-audit" in s["run"] for s in installs), "pip-audit must be installed in the Lint job"


def test_precommit_type_check_hook_matches_ci():
    """The mypy hook was commented out, so pre-commit enforced neither typing
    nor tests. It must invoke the project's own mypy with the flags CI uses —
    mirrors-mypy runs in an isolated venv without our dependencies and reports
    import failures CI never sees."""
    config = yaml.safe_load((REPO_ROOT / ".pre-commit-config.yaml").read_text(encoding="utf-8"))
    hooks = [h for repo in config["repos"] for h in repo["hooks"]]
    mypy_hooks = [h for h in hooks if h["id"] == "mypy"]
    assert mypy_hooks, "the mypy pre-commit hook must be enabled"

    hook = mypy_hooks[0]
    assert hook["language"] == "system", "run the project's mypy, not an isolated mirrors-mypy venv"
    # mypy over a subset of files resolves different types than mypy over the
    # package, so a per-file hook disagrees with CI in both directions.
    assert hook.get("pass_filenames") is False

    # [tool.mypy] lives in pyproject.toml. A `^bfs2/`-only trigger skips the
    # hook for a commit that changes the type config, so CI Lint would be the
    # first place the new settings run.
    trigger = re.compile(hook["files"])
    assert trigger.match("pyproject.toml"), f"mypy hook must re-run on config changes; files={hook['files']!r}"
    assert trigger.match("bfs2/utils/run_logger.py")
    assert not trigger.match("docs/index.md"), "a docs-only commit must not pay for a full-package mypy run"

    ci = yaml.safe_load((WORKFLOW_DIR / "test.yml").read_text(encoding="utf-8"))
    ci_cmd = next(
        s["run"].strip() for s in ci["jobs"]["lint"]["steps"] if str(s.get("run", "")).strip().startswith("mypy ")
    )
    assert hook["entry"].strip() == ci_cmd, f"hook runs {hook['entry']!r}, CI runs {ci_cmd!r}"
