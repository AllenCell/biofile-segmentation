"""Guards on the GitHub Actions workflow definitions (C8, C9, C28).

These are config files no other test covers, and the failure modes are silent:
a third-party action left on a mutable branch ref keeps working right up until
its owner repoints the branch, and a missing vulnerability scan produces no
signal at all.
"""

from __future__ import annotations

import importlib.util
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


def test_workflow_runs_a_dependency_vulnerability_scan():
    """Nothing scanned dependency advisories before this step existed, so a
    known-vulnerable pin could sit in install/requirements/ indefinitely.

    Deliberately not pinned to a named job. The step lives in its own `audit`
    job rather than in `lint`, because `lint` is what the test jobs gate on via
    `needs:` and pip-audit was ~48s of its ~62s — a wait the test jobs paid for
    a scan that cannot fail them. What this guards is that test.yml runs the
    scan at all, with the flags that make it report rather than silently pass.
    """
    workflow = yaml.safe_load((WORKFLOW_DIR / "test.yml").read_text(encoding="utf-8"))
    jobs = workflow["jobs"]
    hits = [
        (job_id, step)
        for job_id, job in jobs.items()
        for step in job.get("steps", [])
        if str(step.get("name", "")).startswith("Audit dependencies")
    ]
    assert hits, "test.yml must run pip-audit over the pinned requirements files"
    audit_job_id, audit_step = hits[0]
    audit = [audit_step]
    steps = jobs[audit_job_id]["steps"]

    body = audit[0]["run"]
    assert "pip-audit" in body
    # requirements-ci.txt is the set CI installs.
    assert "install/requirements/requirements-ci.txt" in body
    assert "--no-deps" in body
    # --no-deps alone still sends pip-audit through a real `pip install --dry-run`.
    # requirements-ci.txt pins pillow==12.3.0, which resolves only under
    # pyproject's [tool.uv] override-dependencies — a table uv reads and pip
    # cannot — so without --disable-pip the audit dies on ResolutionImpossible
    # instead of reporting anything.
    assert "--disable-pip" in body
    # A `cmd | tee` pipeline reports tee's status, so every finding would be
    # silently reported as a pass without pipefail.
    assert "set -o pipefail" in body
    # Advisory databases change with no commit of ours; a blocking gate would
    # red unrelated PRs the day a new CVE lands in a transitive dependency.
    assert audit[0].get("continue-on-error") is True

    installs = [s for s in steps if "uv pip install" in str(s.get("run", ""))]
    assert any("pip-audit" in s["run"] for s in installs), (
        f"pip-audit must be installed in the '{audit_job_id}' job that runs it"
    )


def _tests_workflow() -> dict:
    return yaml.safe_load((WORKFLOW_DIR / "test.yml").read_text(encoding="utf-8"))


def test_pull_request_trigger_lists_ready_for_review():
    """The draft gates below are inert without it.

    The default `pull_request` types are opened/synchronize/reopened, none of
    which fire when a draft is marked ready. A PR drafted from its first commit
    would then reach "ready for review" having never run a test job.
    """
    # `on:` parses as the YAML boolean True, not the string "on".
    triggers = _tests_workflow()[True]["pull_request"]["types"]
    assert "ready_for_review" in triggers, f"pull_request types={triggers}"
    # Naming any type replaces the defaults, so the ordinary ones must be listed too.
    assert {"opened", "synchronize", "reopened"} <= set(triggers)


def test_test_jobs_are_gated_off_for_draft_pull_requests():
    """Draft PRs must not pay for the test matrix (it was ~10 runs per branch).

    Both halves matter: `github.event_name != 'pull_request'` keeps push and
    workflow_dispatch running, and `draft == false` is what skips drafts —
    `github.event.pull_request.draft` is null on a push event, and null does not
    equal false in an Actions expression, so the guard alone would skip main.
    """
    jobs = _tests_workflow()["jobs"]
    for name in ("test-linux", "test-windows"):
        condition = " ".join(jobs[name]["if"].split())
        assert "github.event_name != 'pull_request'" in condition, name
        assert "github.event.pull_request.draft == false" in condition, name


def test_windows_job_does_not_run_on_every_review_fix_push():
    """Test (Windows) bills at 2x and was ~60% of this workflow's spend.

    It runs when a PR first presents itself for review, on push to main, and on
    demand via the `ci:windows` label — not on `synchronize`.
    """
    condition = " ".join(_tests_workflow()["jobs"]["test-windows"]["if"].split())
    assert "github.event.action == 'ready_for_review'" in condition
    assert "github.event.action == 'opened'" in condition
    assert "ci:windows" in condition
    assert "synchronize" not in condition, "synchronize is the case this gate exists to skip"


def test_status_check_does_not_fail_on_a_skipped_test_job():
    """The aggregate gate is what branch protection requires.

    test-linux/test-windows are conditional now, so "skipped" is a legitimate
    outcome. The original body asserted `result != "success"` for each, which
    would block every draft PR and every review-fix push.
    """
    status = _tests_workflow()["jobs"]["status-check"]
    body = next(s["run"] for s in status["steps"] if s["name"] == "Check results")

    assert "skipped" in body, "skipped must be handled explicitly, not fall through to failure"
    for job in ("test-linux", "test-windows", "docs"):
        assert f'needs.{job}.result }}}}" != "success"' not in body, (
            f"{job} is conditional; a strict success check blocks drafts and fix pushes"
        )
    # Lint is unconditional, so it stays strict -- that is also what catches a
    # downstream job skipped BECAUSE lint failed.
    assert 'needs.lint.result }}" != "success"' in body


def test_every_runner_in_tests_falls_back_to_a_hosted_label():
    """A self-hosted label with no fallback would hang the public mirror.

    test.yml is mirrored verbatim to AllenCell/biofile-segmentation (it is not
    in NEVER_SYNC_RE), which has no self-hosted runner registered — a job pinned
    to a bare custom label there queues until it times out, on every push.
    Clearing the variable is also the rollback when the workstation is down, so
    every indirected `runs-on` must name a hosted default.
    """
    hosted = {"ubuntu-latest", "windows-latest"}
    for name, job in _tests_workflow()["jobs"].items():
        runs_on = job["runs-on"]
        if runs_on in hosted:
            continue
        match = re.fullmatch(r"\$\{\{ vars\.[A-Z_]+ \|\| '(?P<default>[a-z0-9-]+)' \}\}", runs_on)
        assert match, f"{name}: runs-on={runs_on!r} is neither a hosted label nor `vars.X || 'hosted'`"
        assert match.group("default") in hosted, f"{name}: fallback {match.group('default')!r} is not hosted"


def test_tests_workflow_installs_into_a_venv_not_the_system_interpreter():
    """`--system` on a self-hosted runner mutates the developer's machine.

    Hosted runners are thrown away after each job, so --system was free there.
    A self-hosted box keeps whatever the job installed, which both pollutes the
    workstation and lets one job's leftovers decide the next job's result.
    """
    workflow = _tests_workflow()
    for name, job in workflow["jobs"].items():
        steps = job.get("steps") or []
        bodies = "\n".join(str(s.get("run", "")) for s in steps)
        assert "--system" not in bodies, f"{name} still installs with --system"
        if "uv pip install" in bodies:
            assert any("virtualenv" in str(s.get("name", "")).lower() for s in steps), (
                f"{name} installs packages but never creates a venv to install them into"
            )


def _gpu_workflow() -> dict:
    return yaml.safe_load((WORKFLOW_DIR / "gpu-tests.yml").read_text(encoding="utf-8"))


def test_gpu_jobs_skip_when_no_self_hosted_runner_is_registered():
    """Unlike test.yml these cannot fall back — a hosted runner has no GPU.

    So the gate is the `if:`, and it has to be there: a job pinned to an
    unregistered label does not fail, it queues, showing a pending check on
    every push to the public mirror until it times out.
    """
    for name, job in _gpu_workflow()["jobs"].items():
        condition = " ".join(job["if"].split())
        runs_on = job["runs-on"]
        var = re.fullmatch(r"\$\{\{ vars\.([A-Z_]+) \}\}", runs_on)
        assert var, f"{name}: runs-on={runs_on!r} must be a bare vars reference"
        assert f"vars.{var.group(1)} != ''" in condition, (
            f"{name} must skip when vars.{var.group(1)} is unset, or it queues forever"
        )


def test_gpu_jobs_never_set_an_empty_cuda_visible_devices():
    """CUDA_VISIBLE_DEVICES="" hides every device rather than none of them.

    An unset repository variable renders as the empty string, so a bare
    `${{ vars.X }}` would turn the entire GPU suite into silent skips — a green
    run that tested nothing. Every default must name a device.
    """
    for name, job in _gpu_workflow()["jobs"].items():
        devices = job["env"]["CUDA_VISIBLE_DEVICES"]
        match = re.fullmatch(r"\$\{\{ vars\.[A-Z_]+ \|\| '(?P<default>[0-9,]+)' \}\}", devices)
        assert match, f"{name}: CUDA_VISIBLE_DEVICES={devices!r} needs a non-empty literal default"


SELF_HOSTED_CAPABLE = ("test.yml", "gpu-tests.yml")


@pytest.mark.parametrize("workflow", SELF_HOSTED_CAPABLE)
def test_self_hosted_workflows_request_least_privilege(workflow):
    """A workflow that can land on the developer's own machine must not take the
    repository's default token scope.

    With no `permissions:` block the GITHUB_TOKEN inherits the repository
    default, which on this repo is read/write. Nothing in either workflow does
    an authenticated git operation — the Codecov uploads use CODECOV_TOKEN — so
    `contents: read` covers it.
    """
    wf = yaml.safe_load((WORKFLOW_DIR / workflow).read_text(encoding="utf-8"))
    perms = wf.get("permissions")
    assert perms == {"contents": "read"}, (
        f"{workflow}: permissions is {perms!r}, expected {{'contents': 'read'}}. "
        f"Add a top-level `permissions:\n  contents: read` block to "
        f".github/workflows/{workflow}"
        + (
            " — with none declared, GITHUB_TOKEN takes the repository default, which is read/write on this repo."
            if perms is None
            else " — a wider scope reaches a self-hosted runner's workspace."
        )
    )


def test_installer_workflow_scopes_the_token_per_job():
    """build-installer.yml must not hand its jobs the repository default scope.

    The `build` job freezes third-party wheels with PyInstaller and only checks
    out and downloads public release assets, so it gets `contents: read`. Only
    `upload-to-release` writes (it attaches the installers to the release).
    """
    wf = yaml.safe_load((WORKFLOW_DIR / "build-installer.yml").read_text(encoding="utf-8"))
    assert wf.get("permissions") == {}, (
        f"build-installer.yml: top-level permissions is {wf.get('permissions')!r}, "
        "expected `permissions: {}` so no job inherits a workflow-wide grant."
    )
    for job, spec in wf["jobs"].items():
        assert "permissions" in spec, (
            f"build-installer.yml:{job}: no job-level `permissions:` block. "
            "Declare the scopes this job uses explicitly."
        )
    build = wf["jobs"]["build"]["permissions"]
    # Exactly this grant: `{}` would also have "no write scopes" and would break the
    # checkout and the `gh release download` wheel staging, which need contents: read.
    assert build == {"contents": "read"}, f"build-installer.yml:build must grant exactly contents: read, got {build!r}"
    assert wf["jobs"]["upload-to-release"]["permissions"] == {"contents": "write"}


@pytest.mark.parametrize("workflow", SELF_HOSTED_CAPABLE)
def test_self_hosted_workflows_do_not_persist_checkout_credentials(workflow):
    """`persist-credentials` defaults to true, writing the token into .git/config.

    On a hosted runner the VM is destroyed afterwards, so that was harmless. A
    self-hosted runner keeps the workspace between jobs unless registered
    `--ephemeral`, which leaves a usable token sitting on the machine. No step
    in either workflow runs an authenticated git command.
    """
    wf = yaml.safe_load((WORKFLOW_DIR / workflow).read_text(encoding="utf-8"))
    checkouts = [
        (job, step)
        for job, spec in wf["jobs"].items()
        for step in (spec.get("steps") or [])
        if "actions/checkout" in str(step.get("uses", ""))
    ]
    assert checkouts, f"{workflow}: no checkout steps found — has the guard gone stale?"
    for job, step in checkouts:
        observed = (step.get("with") or {}).get("persist-credentials")
        assert observed is False, (
            f"{workflow}:{job}: actions/checkout has persist-credentials={observed!r}, "
            f"expected False. Set `with:\n  persist-credentials: false` on that step"
            + (" (omitting it defaults to true)." if observed is None else ".")
            + " Otherwise the GITHUB_TOKEN is written into .git/config and survives"
            " in the workspace of a non-ephemeral self-hosted runner."
        )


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


def _step_run(workflow: str, name_prefix: str) -> str:
    """Return the `run:` body of the first step whose name starts with a prefix."""
    wf = yaml.safe_load((WORKFLOW_DIR / workflow).read_text(encoding="utf-8"))
    for job in wf["jobs"].values():
        for step in job.get("steps") or []:
            if str(step.get("name", "")).startswith(name_prefix) and "run" in step:
                return str(step["run"])
    raise AssertionError(f"no step named {name_prefix!r} with a run: body in {workflow}")


@pytest.mark.personal_repo_only
def test_asset_mirror_fails_the_run_when_a_release_fails_to_mirror():
    """A ::warning:: reaches nobody, so mirror failures must fail the job.

    mirror_one used to `return 0` after a failed create/upload, and the
    ASSET_FAILED it fed was never checked — so a run that mirrored nothing
    reported success and a wheel release could sit unmirrored indefinitely.
    """
    run = _step_run("mirror-release-assets-to-allencell.yml", "Mirror newest version release")

    assert "ASSET_FAILED=1" in run, "failures must be recorded, not just warned about"
    assert re.search(r'if \[ "\$ASSET_FAILED" = "1" \]; then\s*\n\s*echo "::error::', run), (
        "ASSET_FAILED must gate the step's exit status"
    )
    assert "exit 1" in run.split('"$ASSET_FAILED"')[-1], "the gate must exit non-zero"

    # The three paths that used to swallow a failure.
    for failure in ("create failed for", "asset upload failed for", "asset download failed for"):
        idx = run.index(failure)
        tail = run[idx : idx + 200]
        assert "return 1" in tail, f"{failure!r} must return 1 so ASSET_FAILED is set"


@pytest.mark.personal_repo_only
def test_asset_mirror_reads_the_source_asset_count_before_downloading():
    """`gh release download` fails both when assets are not built yet and when
    the download breaks; conflating them reported 'no assets' for a real error."""
    run = _step_run("mirror-release-assets-to-allencell.yml", "Mirror newest version release")
    assert "--json assets --jq '.assets | length'" in run
    # The benign case must stay benign: nothing built yet is a skip, not a failure.
    idx = run.index("No assets on personal")
    assert "return 0" in run[idx : idx + 120]


def test_installer_staging_rejects_a_wheel_whose_hash_is_not_pinned():
    """The installer refuses an unpinned bundled wheel at install time, so the
    build must refuse to ship one — otherwise the drift reaches users' machines."""
    run = _step_run("build-installer.yml", "Stage prebuilt dependency wheels")
    assert "sha256sum" in run
    assert 'grep -q "$SHA" install/bfs2_installer.py' in run
    assert "UNPINNED=1" in run
    assert re.search(r'if \[ "\$UNPINNED" = "1" \]; then\s*\n\s*exit 1', run), (
        "an unpinned staged wheel must fail the build"
    )


def test_windows_tests_keep_their_temp_files_inside_a_defender_exclusion():
    """pytest's tmp tree must sit somewhere Defender is told to leave alone.

    Left at the default, tmp_path lands in the runner service's own %TEMP%,
    which none of the exclusion paths cover. Real-time scanning then holds a
    brief handle on each newly written file, and zarr's LocalStore._atomic_write
    ends every write with ``os.replace(tmp, final)`` -- which Windows fails with
    "[WinError 5] Access is denied" whenever anything else has the destination
    open. The OME-Zarr suites write hundreds of tiny files per store, so the
    failure landed on a different test almost every run instead of a stable one.

    Every assertion below is line-anchored against an executable statement. A
    substring check would pass on the prose in these steps' own comments, which
    name RUNNER_TEMP and %TEMP% while explaining why they are used.
    """
    steps = _tests_workflow()["jobs"]["test-windows"]["steps"]

    exclusion = next(s for s in steps if "Defender" in s.get("name", ""))
    assert re.search(r'(?m)^\s*"\$\{\{ runner\.temp \}\}",\s*$', exclusion["run"]), (
        "RUNNER_TEMP must be excluded; it is the parent of the temp root the tests are redirected into"
    )
    assert not re.search(r"(?m)^\s*\$env:TEMP,\s*$", exclusion["run"]), (
        "do not exclude the service account's whole %TEMP% -- Add-MpPreference persists and nothing "
        "removes it, so a self-hosted runner would be left permanently unscanned there"
    )

    run_tests = next(s for s in steps if s.get("name") == "Run tests")
    body = run_tests["run"]
    assert re.search(r"(?m)^\s*\$tempRoot = Join-Path \$env:RUNNER_TEMP 'pytest'\s*$", body), (
        "the temp root must be derived from RUNNER_TEMP, which is excluded"
    )
    assert re.search(r'--basetemp="\$tempRoot\\bt"', body), "pytest must be told where to put tmp_path"
    for var in ("$env:TMP", "$env:TEMP"):
        assert re.search(rf"(?m)^\s*{re.escape(var)} = \$tempRoot\s*$", body), (
            f"{var} must be redirected too, so tempfile-using libraries follow pytest"
        )


@pytest.mark.unit
@pytest.mark.personal_repo_only
def test_verify_gate_hook_mypy_flags_match_ci():
    """Test that the Stop-hook's mypy invocation matches CI's exactly.

    The hook blocks turn-end; CI blocks merges. If the hook is STRICTER than CI it fails on
    errors nobody is required to fix, which trains people to ignore it. Bare `mypy bfs2/`
    enables the PEP-484 implicit-Optional error that CI suppresses -- 245 errors across 59
    files on a tree CI reports clean (mypy 1.19.1, 2026-08-24). Keep the two in step.
    """
    wf = (REPO_ROOT / ".github/workflows/test.yml").read_text(encoding="utf-8")
    m = re.search(r"Run type checking with mypy\s*\n\s*run:\s*(?P<cmd>.+)", wf)
    assert m, "could not find CI's mypy step in test.yml"
    ci_cmd = m.group("cmd").strip()

    # Load the hook and read the argv it ACTUALLY runs. Reconstructing the command from the
    # MYPY_CI_FLAGS constant would pass even if CHECKS stopped using it (a bare `mypy bfs2/`
    # entry alongside an untouched constant), which is precisely the drift under test. The
    # module is import-safe: only assignments and defs at module level, main() is __main__-gated.
    spec = importlib.util.spec_from_file_location("bfs2_verify_gate_hook", REPO_ROOT / ".claude/hooks/verify_gate.py")
    assert spec and spec.loader, "could not load .claude/hooks/verify_gate.py"
    hook_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hook_mod)

    mypy_argvs = [argv for argv, _name in hook_mod.CHECKS if argv and argv[0] == "mypy"]
    assert len(mypy_argvs) == 1, f"expected exactly one mypy entry in CHECKS, got {mypy_argvs}"
    hook_cmd = " ".join(mypy_argvs[0])

    assert hook_cmd == ci_cmd, (
        f"Stop-hook mypy command drifted from CI.\n  CI  : {ci_cmd}\n  hook: {hook_cmd}\n"
        f"Update MYPY_CI_FLAGS in .claude/hooks/verify_gate.py to match test.yml."
    )
    # The flags must come from the shared constant, not be re-typed inline in CHECKS.
    assert hook_mod.MYPY_CI_FLAGS, "verify_gate.py no longer declares MYPY_CI_FLAGS"
    for flag in hook_mod.MYPY_CI_FLAGS:
        assert flag in mypy_argvs[0], f"CHECKS' mypy entry does not carry MYPY_CI_FLAGS ({flag} missing)"


@pytest.mark.unit
def test_workflow_docs_have_no_broken_internal_anchors():
    """Test that every #anchor in docs/workflows/** resolves to a generated heading id.

    The HTML generator slugifies headings by collapsing runs of hyphens, so a hand-written
    slug like `#experiment-3--the-2026-08-sweep` (from `### Experiment 3 — the …`) silently
    resolves to nothing. Nothing else catches it: the build succeeds, --check passes, and the
    link is simply dead in the rendered page. Validate against the GENERATED ids rather than
    re-implementing the slugifier, so this test cannot drift from the generator.
    """
    doc_dir = REPO_ROOT / "docs" / "workflows"
    ids: dict[str, set[str]] = {}
    for html in doc_dir.rglob("*.html"):
        ids[html.stem] = set(re.findall(r'id="([^"]+)"', html.read_text(encoding="utf-8")))

    broken: list[str] = []
    for md in doc_dir.rglob("*.md"):
        if md.stem not in ids:
            continue  # markdown with no generated page (e.g. CONTRIBUTING) — nothing to check
        text = md.read_text(encoding="utf-8")
        for anchor in sorted(set(re.findall(r"\]\(#([^)]+)\)", text))):
            if anchor not in ids[md.stem]:
                broken.append(f"{md.name}#{anchor}")
        for target, anchor in re.findall(r"\]\(([\w.-]+)\.md#([^)]+)\)", text):
            if target in ids and anchor not in ids[target]:
                broken.append(f"{md.name} -> {target}.md#{anchor}")

    assert not broken, "Broken internal anchors in docs/workflows (regenerate HTML first):\n  " + "\n  ".join(broken)


def _github_heading_slug(heading: str) -> str:
    """GitHub's heading slug: lowercase, drop punctuation, spaces to hyphens, runs KEPT."""
    return re.sub(r"\s", "-", re.sub(r"[^\w\s-]", "", heading.strip().lower()))


@pytest.mark.unit
def test_workflow_doc_anchors_also_resolve_when_github_renders_the_markdown():
    """Test that every #anchor also resolves in GitHub's renderer, not just the generated page.

    The two sluggers disagree: build_workflow_html.py COLLAPSES runs of hyphens, GitHub does
    not. So `## Crop budget: ``--tile-overlap`` is ...` becomes
    `crop-budget-tile-overlap-...` in the published page but `crop-budget---tile-overlap-...`
    on github.com. A link written for one is dead in the other, and validating against the
    generated ids alone (the test above) passes happily -- 11 such links shipped that way.
    Anything the two sluggers disagree about needs an explicit `<a id="...">`, which both honour.
    """
    doc_dir = REPO_ROOT / "docs" / "workflows"
    broken: list[str] = []
    for md in doc_dir.rglob("*.md"):
        text = md.read_text(encoding="utf-8")
        targets = {
            _github_heading_slug(line.lstrip("#").strip()) for line in text.splitlines() if re.match(r"^#{1,6}\s", line)
        }
        targets |= set(re.findall(r'<a id="([^"]+)">', text))
        for anchor in sorted(set(re.findall(r"\]\(#([^)]+)\)", text))):
            if anchor not in targets:
                broken.append(f"{md.name}#{anchor}")

    assert not broken, (
        "Internal anchors that GitHub's markdown renderer cannot resolve (add an explicit "
        '<a id="..."></a> before the heading):\n  ' + "\n  ".join(broken)
    )


# The five files that each carry their own copy of NEVER_SYNC_RE. The sync is a
# tree-replacement, so a path missing from any one of them can still cross to the
# public mirror through whichever workflow runs.
_NEVER_SYNC_FILES = (
    ".github/workflows/sync-pr-to-allencell.yml",
    ".github/workflows/bootstrap-allencell.yml",
    ".github/workflows/pull-pr-from-allencell.yml",
    ".github/workflows/batch-pull-prs-from-allencell.yml",
    ".github/scripts/sync_one_pr.sh",
)


def _never_sync_patterns() -> dict[str, str]:
    found = {}
    for name in _NEVER_SYNC_FILES:
        path = REPO_ROOT / name
        match = re.search(r"NEVER_SYNC_RE='([^']*)'", path.read_text(encoding="utf-8"))
        assert match, f"{name}: no NEVER_SYNC_RE assignment found"
        found[name] = match.group(1)
    return found


@pytest.mark.personal_repo_only
def test_every_copy_of_never_sync_re_is_identical():
    """Five files each hold their own copy, and CLAUDE.md requires they match.

    Nothing enforced it until this test. Divergence is silent and one-directional:
    a path dropped from a single copy still crosses to the public mirror through
    whichever workflow happens to run, and the mirror is public.
    """
    patterns = _never_sync_patterns()
    distinct = set(patterns.values())
    assert len(distinct) == 1, "NEVER_SYNC_RE copies have diverged:\n" + "\n".join(
        f"  {name}: {value}" for name, value in sorted(patterns.items())
    )


@pytest.mark.personal_repo_only
@pytest.mark.parametrize(
    "path",
    [
        ".claude/settings.json",
        "planning/gui-workstation-handoff/workstation-findings.md",
        ".github/workflows/sync-pr-to-allencell.yml",
        ".github/dependabot.yml",
    ],
)
def test_never_sync_re_matches_the_paths_it_must_strip(path):
    """Guard the intent, not just the string: these must never reach the mirror.

    `planning/` holds workstation notes carrying absolute local paths, hardware
    detail and dataset identifiers; it is not source and must not be published.
    """
    pattern = next(iter(set(_never_sync_patterns().values())))
    assert re.search(pattern, path), f"{path} would cross to the public mirror"


@pytest.mark.personal_repo_only
@pytest.mark.parametrize("path", ["bfs2/cli.py", "tests/test_ci_workflow_hygiene.py", "docs/PLUGINS.md"])
def test_never_sync_re_does_not_strip_ordinary_source(path):
    """The mirror still has to receive the actual project."""
    pattern = next(iter(set(_never_sync_patterns().values())))
    assert not re.search(pattern, path), f"{path} would be stripped from the mirror"


# The three places that DELETE never-sync paths from a tree before it is pushed.
# (The other uses of NEVER_SYNC_RE only detect, to refuse a PR, where a
# whitespace filename cannot cause a leak.)
_STRIP_SITES = (
    ".github/workflows/bootstrap-allencell.yml",
    ".github/workflows/batch-pull-prs-from-allencell.yml",
    ".github/scripts/sync_one_pr.sh",
)


@pytest.mark.personal_repo_only
@pytest.mark.parametrize("name", _STRIP_SITES)
def test_never_sync_strip_is_nul_delimited(name):
    """`git ls-files | grep | xargs rm` splits a path containing whitespace.

    The split path is not removed, so it survives into the tree that is then
    force-pushed to the PUBLIC mirror. planning/ holds hand-authored notes, which
    is exactly where a filename with a space shows up.
    """
    body = (REPO_ROOT / name).read_text(encoding="utf-8")
    assert "git ls-files -z" in body, f"{name}: strip must read NUL-delimited paths"
    assert "grep -zE" in body, f"{name}: strip must filter NUL-delimited paths"
    assert re.search(r"mapfile -d '' -t", body), f"{name}: strip must collect paths NUL-delimited"
    assert not re.search(r'echo "\$\{?(ITER_)?STRIP', body), f"{name}: still echoes the path list into a pipe"
    assert not re.search(r"xargs -r rm", body), f"{name}: still deletes through whitespace-splitting xargs"


@pytest.mark.personal_repo_only
def test_never_sync_strip_removes_a_planning_path_containing_a_space(tmp_path):
    """Run the real pipeline over a real tree, not just grep the source."""
    import shlex
    import subprocess

    pattern = next(iter(set(_never_sync_patterns().values())))
    repo = tmp_path / "tree"
    (repo / "planning" / "gui handoff").mkdir(parents=True)
    (repo / "planning" / "gui handoff" / "workstation findings.md").write_text("F:\\local\n", encoding="utf-8")
    (repo / "bfs2").mkdir()
    (repo / "bfs2" / "cli.py").write_text("code\n", encoding="utf-8")
    for args in (
        ["init", "-q", "."],
        ["add", "-A"],
        ["-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "x"],
    ):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    script = (
        "set -euo pipefail\n"
        f"NEVER_SYNC_RE={shlex.quote(pattern)}\n"
        "mapfile -d '' -t STRIP < <(git ls-files -z | grep -zE \"$NEVER_SYNC_RE\" || true)\n"
        'if [ ${#STRIP[@]} -gt 0 ]; then rm -rf -- "${STRIP[@]}"; fi\n'
    )
    subprocess.run(["bash", "-c", script], cwd=repo, check=True, capture_output=True)

    # rm -rf on a file leaves its now-empty parents; git does not track empty
    # directories, so the file itself is what must be gone.
    assert not (repo / "planning" / "gui handoff" / "workstation findings.md").exists(), (
        "a planning path containing a space survived the strip and would reach the public mirror"
    )
    assert not list((repo / "planning").rglob("*.md")), "some planning file survived the strip"
    assert (repo / "bfs2" / "cli.py").exists(), "the strip removed ordinary source"


def _runs_full_sync(run: str) -> bool:
    """A step that compiles the lockfiles: sync_deps.py without --skip-locks."""
    for line in run.splitlines():
        if "scripts/sync_deps.py" in line and not line.lstrip().startswith("#"):
            if "--skip-locks" not in line and "--print-lock-pythons" not in line:
                return True
    return False


def test_every_full_dependency_sync_first_installs_the_lock_interpreters():
    """sync_deps compiles each lock with ``--python <ver>+gil`` and uv never downloads one.

    Since #765 added that pin, sync-main and build-installer both died on a fresh
    runner with "No interpreter found for Python 3.14+gil" -- sync-main on every
    pyproject push, build-installer on the next release. Any job running a full
    sync must install ``sync_deps.py --print-lock-pythons`` in an earlier step.
    """
    offenders = []
    for path in sorted(WORKFLOW_DIR.glob("*.yml")):
        workflow = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for job_name, job in (workflow.get("jobs") or {}).items():
            installed = False
            for step in job.get("steps") or []:
                run = step.get("run") or ""
                if "uv python install" in run and "--print-lock-pythons" in run:
                    installed = True
                if _runs_full_sync(run) and not installed:
                    offenders.append(f"{path.name}:{job_name}:{step.get('name', '?')}")
    assert offenders == [], f"full sync without the lock interpreters installed first: {offenders}"


def test_secret_scan_workflow_verifies_the_gitleaks_download_and_avoids_the_licensed_action():
    """`gitleaks/gitleaks-action` needs a paid license on org-owned repos and this
    workflow is mirrored to AllenCell, so the job must run the binary directly --
    and pin the tarball by SHA-256 so a changed download fails instead of running."""
    lines = (WORKFLOW_DIR / "secret-scan.yml").read_text(encoding="utf-8").splitlines()
    text = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
    assert "gitleaks/gitleaks-action" not in text
    assert re.search(r'GITLEAKS_SHA256:\s*"[0-9a-f]{64}"', text)
    assert "sha256sum --check" in text
    assert "paths:" not in text, "a path filter would skip, not enforce, the scan"


def test_gitleaks_allowlists_need_path_and_match_and_cover_one_rule():
    """Keep the allowlist narrow. Gitleaks defaults an allowlist to OR, so a `paths`
    entry alone would hide every finding in that file, and `regexTarget = "line"`
    would let unrelated text on a line suppress a real secret. Each entry must
    therefore be scoped to the one rule whose 25 historical hits were verified as
    non-secrets, require a path AND a regex, and test the regex against the match."""
    import tomllib

    config = tomllib.loads((WORKFLOW_DIR.parents[1] / ".gitleaks.toml").read_text(encoding="utf-8"))
    assert config["extend"]["useDefault"] is True
    assert config["allowlists"], "expected at least one allowlist"
    for allowlist in config["allowlists"]:
        assert allowlist["targetRules"] == ["generic-api-key"], allowlist["description"]
        assert allowlist["condition"] == "AND", allowlist["description"]
        assert allowlist["regexTarget"] == "match", allowlist["description"]
        assert allowlist["paths"] and allowlist["regexes"], allowlist["description"]


def _jobs_running_the_cuda_container() -> list[tuple[str, str, list[dict]]]:
    jobs = []
    for wf in sorted(WORKFLOW_DIR.glob("*.yml")):
        data = yaml.safe_load(wf.read_text(encoding="utf-8")) or {}
        for name, job in (data.get("jobs") or {}).items():
            steps = job.get("steps") or []
            if any("run_in_cuda_container.sh" in str(step.get("run", "")) for step in steps):
                jobs.append((wf.name, name, steps))
    return jobs


def test_container_builds_hand_their_files_back_to_the_runner_user():
    """Rootless podman on the self-hosted Linux runner left build-pyside6-linux's dist/*.whl owned
    by sub-uid 100999, and the next job's checkout failed ("Permission denied", then "not a git
    repository"). Every job that builds in the container must return the workspace in an always()
    step, after the build, with `podman unshare` (inside it the runner user is uid 0)."""
    jobs = _jobs_running_the_cuda_container()
    assert {(wf, name) for wf, name, _ in jobs} >= {
        ("build-freethreaded-wheels.yml", "build-pyside6-linux"),
        ("build-tensorrt-wheels.yml", "linux"),
    }, jobs
    for wf, name, steps in jobs:
        build = next(i for i, s in enumerate(steps) if "run_in_cuda_container.sh" in str(s.get("run", "")))
        cleanup = [
            i
            for i, s in enumerate(steps)
            if re.search(r"podman unshare chown -R 0:0 \"\$GITHUB_WORKSPACE\"", str(s.get("run", "")))
        ]
        assert cleanup and cleanup[-1] > build, f"{wf}:{name} leaves container-owned files in the workspace"
        assert str(steps[cleanup[-1]].get("if", "")).replace(" ", "") == "${{always()}}", (
            f"{wf}:{name}: the cleanup must run after a failed or cancelled build too"
        )


def test_the_container_script_chowns_to_the_repo_owner_as_the_container_sees_it():
    """`chown $(id -u)` inside a rootless container maps the host uid to a sub-uid; the owner of
    the read-only repo mount is the runner user's uid as the container sees it (0 when rootless)."""
    script = (REPO_ROOT / "install" / "wheel_builds" / "run_in_cuda_container.sh").read_text(encoding="utf-8")
    command = script[script.index('"${CUDA_IMAGE}"') :]
    assert "stat -c %u:%g /bfs" in command and 'chown -R \\"\\${owner}\\" /dist' in command
    assert 'chown -R \\"\\${HOST_UID}:\\${HOST_GID}\\" /dist' not in command
