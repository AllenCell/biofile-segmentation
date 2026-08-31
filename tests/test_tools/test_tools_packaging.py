"""Packaging guarantees for `bfs2.tools`.

These tools used to live in the repo's `scripts/`, which is excluded from the wheel — so using BFS2
meant cloning the source *in addition to* installing it. They now ship inside the package. These
tests pin that, since nothing else would catch a regression until a user hit it on a fresh install.
"""

from __future__ import annotations

import importlib
import inspect
import re
import subprocess
import sys
from pathlib import Path

import pytest

from bfs2 import tools

pytestmark = pytest.mark.unit

#: The workflow modules the numbered wrappers drive.
WORKFLOW_MODULES = [
    "align_channels",
    "batch_norm",
    "build_filelists_from_issues",
    "cnr_report",
    "compare_processing",
    "labelfree_train",
    "process_and_train",
    "_winpy",
    "fms_barcode_filelist",
    "github_issue_state",
]


@pytest.mark.parametrize("name", WORKFLOW_MODULES)
def test_workflow_module_is_importable_from_the_package(name):
    """Each tool imports as `bfs2.tools.<name>` — i.e. it ships with an install."""
    assert importlib.import_module(f"bfs2.tools.{name}") is not None


@pytest.mark.parametrize("name", WORKFLOW_MODULES)
def test_workflow_module_does_not_pollute_the_top_level_namespace(name):
    """As flat `scripts/` modules these would have installed as top-level `_winpy`, `batch_norm`,
    `compare_processing` — names collision-prone enough to shadow unrelated packages."""
    if name in ("batch_norm", "compare_processing", "labelfree_train", "process_and_train"):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(name)


def test_wrappers_ship_with_the_package():
    """The .bat/.sh the users double-click are package data, so a plain pip install has them."""
    win = tools.wrappers_dir("windows")
    lin = tools.wrappers_dir("linux")
    assert win.is_dir() and lin.is_dir()
    # The numbered workflow set, not just a stray file.
    assert len(list(win.glob("*.bat"))) >= 10
    assert len(list(lin.glob("*.sh"))) >= 9
    assert (win / "9_align_channels.bat").is_file()


def test_wrappers_do_not_require_a_source_checkout():
    """Every wrapper runs the installed package now. A lingering %SRC%/$SRC reference would mean a
    user still needs to clone the repo — the exact problem this move fixes."""
    offenders = []
    for path in [*tools.wrappers_dir("windows").iterdir(), *tools.wrappers_dir("linux").iterdir()]:
        if not path.is_file():
            continue
        text = path.read_text(errors="replace")
        # AICSFILES_SRC is a different variable (the aicsfiles checkout), so match SRC on its own.
        for token in ("%SRC%", "$SRC/", '"$SRC"'):
            if token in text.replace("AICSFILES_SRC", ""):
                offenders.append(f"{path.name}: {token}")
    assert not offenders, f"wrappers still reference a source checkout: {offenders}"


def test_wrappers_invoke_the_installed_package():
    """Spot-check that the invocations were repointed, not just the guards removed."""
    text = (tools.wrappers_dir("linux") / "6_cnr_report.sh").read_text()
    assert "-m bfs2.tools.cnr_report" in text
    assert "scripts/cnr_report.py" not in text


def test_windows_wrappers_keep_crlf_line_endings():
    """.bat files are CRLF in this repo; rewriting them with LF would break them on Windows and
    produce a whole-file diff."""
    for path in tools.wrappers_dir("windows").glob("*.bat"):
        raw = path.read_bytes()
        assert raw.count(b"\n") == raw.count(b"\r\n"), f"{path.name} has bare LF line endings"


def test_linux_wrappers_keep_lf_line_endings():
    """The mirror of the above: a CR in a .sh makes bash fail on the shebang and on every quoted
    argument, so a bulk edit must not carry Windows endings across."""
    for path in tools.wrappers_dir("linux").glob("*.sh"):
        assert b"\r" not in path.read_bytes(), f"{path.name} has CRLF line endings"


#: Wrappers that only read/write configuration and never launch a tool.
CONFIG_ONLY_WRAPPERS = {"0_configure", "clear_github_token", "1_install_aicsfiles"}

#: Which module each numbered wrapper drives, for the flag contract below.
WRAPPER_TARGETS = {
    "2_build_filelists_from_issues": "build_filelists_from_issues",
    "3_batch_process": "process_and_train",
    "4_train_labelfree": "labelfree_train",
    "5_process_and_train": "process_and_train",
    "6_cnr_report": "cnr_report",
    "7_batch_norm": "batch_norm",
    "8_compare_gui_headless": "compare_processing",
    "9_align_channels": "align_channels",
}


def _wrappers(suffix: str) -> list[Path]:
    plat = "windows" if suffix == ".bat" else "linux"
    return sorted(p for p in tools.wrappers_dir(plat).glob(f"*{suffix}"))


def _bat_ids(suffix: str) -> list[str]:
    return [p.stem for p in _wrappers(suffix)]


def _bat_depth_trace(text: str) -> list[tuple[int, str, int]]:
    """Running paren depth after each line of a .bat, as (lineno, line, depth)."""
    trace, depth = [], 0
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped.lower().startswith(("rem ", "::")) and stripped.lower() != "rem":
            # ^( and ^) are escaped literals printed by `echo`, not block delimiters.
            for token in re.sub(r"\^.", "", stripped):
                depth += (token == "(") - (token == ")")
        trace.append((lineno, line, depth))
    return trace


@pytest.mark.parametrize("name", _bat_ids(".bat"), ids=_bat_ids(".bat"))
def test_bat_wrapper_parenthesised_blocks_are_balanced(name):
    """An `if (` whose body and `)` went missing is silently accepted by every static check except
    this one — and then fails at runtime on the user's machine. Editing these files
    programmatically (as the scripts/ -> bfs2.tools move did) is exactly how that happens."""
    path = tools.wrappers_dir("windows") / f"{name}.bat"
    trace = _bat_depth_trace(path.read_text(errors="replace"))
    negative = [(n, ln) for n, ln, d in trace if d < 0]
    assert not negative, f"{name}.bat closes an unopened block at {negative[0][0]}: {negative[0][1]!r}"
    assert trace[-1][2] == 0, f"{name}.bat ends inside an unclosed block (depth {trace[-1][2]})"


#: An invocation: the interpreter/console quoted at the *start* of a statement. Anchoring matters —
#: `if not exist "%PY%" (` mentions the same token but is a guard, not a launch.
_INVOCATION_RE = re.compile(r'^"(%PY%|%BFSEXE%|\$PY|\$BFSEXE)"(?:\s+-m\s+\S+)?(?:\s+(\S+))?')


def _arg_variables(text: str) -> dict[str, list[str]]:
    """EVERY value each `*_ARG` variable can expand to, so the contract check sees them all.

    Most flags never appear literally on an invocation line — they are stashed by a conditional
    (`set "QC_ARG=--no-qc"`, `QC_ARG=(--no-qc)`) and spliced in as `%QC_ARG%`. Those are exactly
    the flags that broke here, so resolving them is the point of the check, not a refinement.

    A list per name, not a single value: a variable is often assigned once per branch, and keeping
    only the last would leave every earlier branch unchecked. `3_batch_process` and
    `5_process_and_train` do this today — `RUNTYPE_ARG` gets a plain `--run-type` and, for
    batch_norm, a second value that also carries `--scaffold-from-run`.
    """
    # Unanchored: the assignment is normally the tail of a conditional
    # (`if /I "%NOQC%"=="y" set "QC_ARG=--no-qc"` / `[ "$NOQC" = y ] && QC_ARG=(--no-qc)`).
    assignments = re.findall(r'set "([A-Z_]+)=(--[^"]*)"', text)  # .bat
    assignments += re.findall(r"([A-Z_]+)=\((--[^)]*)\)", text)  # .sh
    values: dict[str, list[str]] = {}
    for name, value in assignments:
        values.setdefault(name, []).append(value)
    return values


def _logical_lines(text: str) -> list[str]:
    """Physical lines with backslash continuations joined — every .sh invocation wraps, so the
    flags that matter sit on the continuation lines, not the line the interpreter appears on."""
    joined, buffer = [], ""
    for line in text.splitlines():
        buffer += line.rstrip()[:-1] + " " if line.rstrip().endswith("\\") else line
        if not line.rstrip().endswith("\\"):
            joined.append(buffer)
            buffer = ""
    return joined + ([buffer] if buffer else [])


def _invocations(path: Path) -> list[tuple[re.Match[str], str]]:
    """Every launch in the file, as (match, command line with all branch values spliced in).

    A variable expands to the UNION of its branch values, not one of them: the flag check only asks
    whether each flag is accepted, so the union covers every branch in a single pass.
    """
    text = path.read_text(errors="replace")
    variables = _arg_variables(text)
    out = []
    for line in _logical_lines(text):
        match = _INVOCATION_RE.match(line.strip())
        if not match:
            continue
        for name, values in variables.items():
            union = " ".join(values)
            line = line.replace(f"%{name}%", union).replace(f'"${{{name}[@]}}"', union)
        out.append((match, line))
    return out


@pytest.mark.parametrize("suffix", [".bat", ".sh"])
def test_every_workflow_wrapper_still_launches_something(suffix):
    """A wrapper that prompts for ten parameters and then runs nothing is the failure mode of a
    bad bulk edit. Only the config-only wrappers are allowed to have no invocation."""
    missing = [p.name for p in _wrappers(suffix) if p.stem not in CONFIG_ONLY_WRAPPERS and not _invocations(p)]
    assert not missing, f"wrappers with no invocation line: {missing}"


@pytest.mark.parametrize("name", _bat_ids(".bat"), ids=_bat_ids(".bat"))
def test_bat_wrapper_sets_the_install_root_unconditionally(name):
    """`set "BFS=<default>"` must not sit behind an `if defined ...`. Gating the default on an
    env var leaves %BFS% empty for anyone who doesn't have that var, and every path derived from
    it ("%BFS%\\.venv\\Scripts\\python.exe") then points at the filesystem root."""
    text = (tools.wrappers_dir("windows") / f"{name}.bat").read_text(errors="replace")
    if 'set "BFS=' not in text:
        pytest.skip(f"{name}.bat does not derive paths from %BFS%")
    assert re.search(r'^set "BFS=[^%]', text, re.M), f'{name}.bat has no unconditional `set "BFS=<default>"` line'


@pytest.mark.parametrize("name", _bat_ids(".bat"), ids=_bat_ids(".bat"))
def test_bat_wrapper_honours_bfs_install_path(name):
    """`0_configure.bat` persists BFS_INSTALL_PATH, so every other wrapper must apply it behind
    exactly one condition. A second `if defined` stacked in front (as a bad line-merge produces)
    makes the whole install silently ignore what the user configured."""
    text = (tools.wrappers_dir("windows") / f"{name}.bat").read_text(errors="replace")
    if "BFS_INSTALL_PATH" not in text:
        pytest.skip(f"{name}.bat does not consume BFS_INSTALL_PATH")
    assert re.search(r'^if defined BFS_INSTALL_PATH set "BFS=%BFS_INSTALL_PATH%"', text, re.M), (
        f"{name}.bat does not apply BFS_INSTALL_PATH unconditionally"
    )


def _module_flags(module: str) -> set[str]:
    """Option strings the module's argparse accepts, read from source (no import needed)."""
    src = (Path(tools.__file__).parent / f"{module}.py").read_text()
    flags = set(re.findall(r'add_argument\(\s*"(--[a-z0-9-]+)"', src))
    # BooleanOptionalAction silently adds the --no-<flag> spelling alongside --<flag>.
    for match in re.finditer(r'add_argument\(\s*"--([a-z0-9-]+)",\s*\n?\s*action=argparse\.BooleanOptionalAction', src):
        flags.add(f"--no-{match.group(1)}")
    return flags


def _console_flags(command: str) -> set[str]:
    """Flags Python Fire accepts for a console subcommand: its keyword parameters, hyphenated."""
    from bfs2.cli_entry import BFS2Console

    params = inspect.signature(getattr(BFS2Console, command)).parameters
    return {f"--{n.replace('_', '-')}" for n in params if n != "self"}


@pytest.mark.parametrize("wrapper,module", sorted(WRAPPER_TARGETS.items()))
def test_wrapper_invocation_flags_are_accepted_by_its_target(wrapper, module):
    """Every `--flag` on an invocation line must exist in the thing that line invokes — argparse
    for a `python -m` line, the Fire signature for a `bfs` console line. Fire does NOT accept
    argparse's `--no-x` negation, so the two targets genuinely differ and are checked separately.

    Scoped to invocation lines: `echo` help text mentions flags forwarded through %TRAIN_EXTRA%
    (labelfree_train uses parse_known_args), which are not the wrapper's own contract.
    """
    py_flags = _module_flags(module)
    unknown = []
    for path in (tools.wrappers_dir("windows") / f"{wrapper}.bat", tools.wrappers_dir("linux") / f"{wrapper}.sh"):
        if not path.is_file():
            continue
        for invoked, line in _invocations(path):
            known = py_flags if "PY" in invoked.group(1) else _console_flags(invoked.group(2))
            unknown += [f"{path.name}: {f}" for f in re.findall(r"(?<![\w-])--[a-z0-9-]+", line) if f not in known]
    assert not unknown, f"wrapper flags rejected by their target: {unknown}"


def _tracked_shell_scripts() -> list[Path]:
    """Every .sh/.bat tracked in the repo — NOT just the packaged wrappers."""
    repo = Path(__file__).resolve().parents[2]
    out = subprocess.run(
        ["git", "-C", str(repo), "ls-files", "*.sh", "*.bat"], capture_output=True, text=True, check=True
    )
    return [repo / line for line in out.stdout.split("\n") if line]


def test_no_shell_script_passes_a_command_to_wslpath():
    """`wslpath` converts a PATH; `-m` is one of its own flags. The scripts/ -> bfs2.tools move
    rewrote `wslpath -w "$SRC/scripts/x.py"` into `wslpath -w python -m bfs2.tools.x`, which
    silently yields an empty/garbage value in scripts that use `set -uo pipefail` (no -e).

    Deliberately repo-wide: the rest of this file reaches files only through `wrappers_dir()`,
    which is why the same bulk edit's damage to scripts/converge_resume/ went unnoticed.
    """
    offenders = []
    for path in _tracked_shell_scripts():
        for lineno, line in enumerate(path.read_text(errors="replace").splitlines(), start=1):
            for operand in re.findall(r"wslpath\s+(?:-[a-z]\s+)*([^)|;&\n]+)", line):
                if re.search(r"(^|\s)-m(\s|$)", operand.strip()):
                    offenders.append(f"{path.name}:{lineno}: {line.strip()}")
    assert not offenders, f"wslpath is being handed a command, not a path: {offenders}"


@pytest.mark.parametrize("module", sorted(set(WRAPPER_TARGETS.values())))
def test_workflow_module_runs_as_python_dash_m(module):
    """The wrappers all use `python -m bfs2.tools.<module>`. That form only works if the module
    has a `__main__` guard and imports cleanly from an install."""
    proc = subprocess.run(
        [sys.executable, "-m", f"bfs2.tools.{module}", "--help"], capture_output=True, text=True, timeout=180
    )
    assert proc.returncode == 0, f"python -m bfs2.tools.{module} --help failed:\n{proc.stderr[-2000:]}"


def test_bfs_tools_path_locates_the_wrappers(capsys):
    """`bfs tools-path` is how a plain pip install finds the wrappers."""
    from bfs2.cli_entry import BFS2Console

    assert BFS2Console().tools_path(platform="linux") == 0
    printed = Path(capsys.readouterr().out.strip())
    assert printed.is_dir()
    assert list(printed.glob("*.sh"))


def test_bfs_tools_path_rejects_an_unknown_platform(capsys):
    from bfs2.cli_entry import BFS2Console

    assert BFS2Console().tools_path(platform="solaris") == 2


# --- The parsing helpers above, exercised directly ------------------------------------------
# They are regex-driven and only ever run over the wrappers as they happen to be written today, so
# the parametrized tests can't distinguish "the wrappers are fine" from "the parser sees nothing".


def test_bat_depth_trace_ignores_comments_and_escaped_parens():
    """`REM`/`::` lines and `^(`/`^)` are text `echo` prints, not block delimiters. Counting them
    would report a balanced file as broken (and, worse, an unbalanced one as fine)."""
    text = "REM  a comment with ( and )\n:: another ( one\necho Transform: affine ^| translation ^(rigid^)\n"
    assert _bat_depth_trace(text)[-1][2] == 0


def test_bat_depth_trace_reports_the_line_where_a_block_opens_and_closes():
    trace = _bat_depth_trace('if not "%X%"=="" (\n    echo hi\n)\necho done\n')
    assert [d for _, _, d in trace] == [1, 1, 0, 0]


def test_bat_depth_trace_goes_negative_on_an_unopened_close():
    """Negative depth is a distinct failure from ending unbalanced, and is asserted separately."""
    assert min(d for _, _, d in _bat_depth_trace("echo hi\n)\n")) == -1


def test_logical_lines_joins_backslash_continuations():
    """Every .sh invocation wraps, so the flags live on continuation lines."""
    joined = _logical_lines('"$PY" -m mod --a "$A" \\\n    --b "$B" \\\n    --c\necho next\n')
    assert joined[1] == "echo next"
    assert joined[0].split() == ['"$PY"', "-m", "mod", "--a", '"$A"', "--b", '"$B"', "--c"]


def test_arg_variables_reads_conditional_assignments_in_both_dialects():
    """The assignment is normally the tail of a conditional, not at column 0."""
    assert _arg_variables('if /I "%NOQC%"=="y" set "QC_ARG=--no-qc"\n') == {"QC_ARG": ["--no-qc"]}
    assert _arg_variables('QC_ARG=(); [ "$NOQC" = y ] && QC_ARG=(--no-qc)\n') == {"QC_ARG": ["--no-qc"]}


def test_arg_variables_keeps_every_branch_not_just_the_last():
    """One value per name would hide every branch but the last, so a flag only reachable through an
    earlier branch would never be checked against the target's parser."""
    bat = 'set "X_ARG=--only-in-first"\nif /I "%A%"=="b" set "X_ARG=--only-in-second"\n'
    assert _arg_variables(bat) == {"X_ARG": ["--only-in-first", "--only-in-second"]}


def test_invocations_expands_a_multi_branch_variable_to_every_flag():
    """`3_batch_process` assigns RUNTYPE_ARG twice; --scaffold-from-run only exists on one branch."""
    (_, line), *_ = _invocations(tools.wrappers_dir("windows") / "3_batch_process.bat")
    assert "--run-type" in line and "--scaffold-from-run" in line


def test_invocations_anchors_on_the_launch_and_skips_guards():
    """`if not exist "%PY%" (` names the same token but is a guard. Only real launches count."""
    text = 'if not exist "%PY%" ( echo ERROR & exit /b 1 )\n"%PY%" -m bfs2.tools.cnr_report --stride-z 4\n'
    path = Path(tools.wrappers_dir("windows") / "6_cnr_report.bat")
    got = [line for _, line in _invocations(path)]
    assert all("if not exist" not in line for line in got)
    assert _INVOCATION_RE.match(text.splitlines()[0]) is None
    assert _INVOCATION_RE.match(text.splitlines()[1]).group(1) == "%PY%"


def test_invocations_expands_arg_variables_into_the_command_line():
    (_, line), *_ = _invocations(tools.wrappers_dir("linux") / "9_align_channels.sh")
    assert "--no-qc" in line and "${QC_ARG[@]}" not in line


def test_module_flags_includes_the_boolean_optional_negation():
    """argparse's BooleanOptionalAction silently adds --no-<flag>; the wrappers pass `--no-qc`."""
    flags = _module_flags("align_channels")
    assert {"--qc", "--no-qc", "--transform"} <= flags


def test_console_flags_hyphenates_the_fire_signature():
    flags = _console_flags("align")
    assert {"--project-root", "--ref-camera-channels", "--no-qc"} <= flags
    assert "--self" not in flags


#: `set "VAR="` DELETES the variable, and `set /p` leaves it untouched when the user just
#: presses Enter — so it is still UNDEFINED at the dequote. `%VAR:"=%` does not expand for an
#: undefined variable: it yields the literal `"=`, which turns the next `if not "%VAR%"==""`
#: into `if not ""="=="" ...` and aborts the script with "was unexpected at this time" — on the
#: DOCUMENTED blank/default path, before any `pause`, so a double-clicked wrapper just vanishes.
#: Guarding with `if defined VAR` keeps blank blank. Nothing else catches this: no CI job runs a
#: .bat and there is no cmd.exe in the dev container, so a broken guard ships green.
#:
#: Only variables that are *emptied* somewhere (`set "VAR="`) can reach the dequote undefined;
#: one holding a real default (0_configure's BFS) is always defined, so it needs no guard.
_DEQUOTE = re.compile(r'^\s*set\s+"(?P<var>\w+)=%(?P=var):"=%"', re.IGNORECASE)
_GUARDED_DEQUOTE = re.compile(r'^\s*if\s+defined\s+(?P<var>\w+)\s+set\s+"(?P=var)=%(?P=var):"=%"', re.IGNORECASE)
_EMPTIED = re.compile(r'^\s*set\s+"(?P<var>\w+)="\s*$', re.IGNORECASE)


def _bat_code_lines(text: str):
    """(lineno, line) for lines cmd actually executes — REM/:: comments dropped."""
    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if stripped.lower().startswith(("rem ", "::")) or stripped.lower() == "rem":
            continue
        yield lineno, line


@pytest.mark.parametrize("name", _bat_ids(".bat"), ids=_bat_ids(".bat"))
def test_bat_wrapper_dequotes_are_guarded_against_undefined_variables(name):
    """A `set "V=%V:"=%"` on a variable that `set "V="` empties must be `if defined`-guarded."""
    path = tools.wrappers_dir("windows") / f"{name}.bat"
    text = path.read_text(errors="replace")
    emptied = {m.group("var").upper() for _, line in _bat_code_lines(text) if (m := _EMPTIED.match(line))}
    offenders = [
        f"{name}.bat:{lineno}: {line.strip()}"
        for lineno, line in _bat_code_lines(text)
        if not _GUARDED_DEQUOTE.match(line) and (m := _DEQUOTE.match(line)) and m.group("var").upper() in emptied
    ]
    assert not offenders, (
        'unguarded quote-strip — cmd expands `%VAR:"=%` to the literal `"=` when VAR is '
        "undefined, so pressing Enter at the prompt aborts the script:\n  "
        + "\n  ".join(offenders)
        + "\nPrefix each with `if defined VAR` (see 2_build_filelists_from_issues.bat)."
    )
