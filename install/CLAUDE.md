# Installer lessons

Loaded by Claude Code when working on files under this directory. Moved verbatim from the
root `CLAUDE.md` (which keeps a one-line index of every section here). Same rules apply:
add a lesson here when Claude gets something wrong in this area.

## `[tool.uv]` does not follow the bundled installer (CRITICAL — GPL leak)
`pyproject.toml`'s `[tool.uv] override-dependencies` is what keeps GPL-3.0 PyQt6 out of the tree (nellie declares `napari[all]` → `napari[pyqt]` → PyQt6). uv only reads that table when a `pyproject.toml` is in the resolve's working directory — true for `uv pip compile` in the repo (locked requirements) and for `uv pip install -e .` in install.sh/install.ps1, and **false for `install/bfs2_installer.py`**, which installs BFS2 from a bundled wheel `--no-deps` and then resolves an explicit requirement list in the *install* directory. So PR #586 cleaned every locked artifact and the 2.29.5 Windows installer still pulled `pyqt6`/`pyqt6-qt6`/`pyqt6-sip` next to PySide6 — both bindings, ~100 MB of GPL.
- **Nothing caught it.** `test_installers_do_not_fetch_gpl_wheels` greps installer *source text* for the literal `pyqt6`; a transitive pull has no literal to find. The tell in a real install log is `Downloading pyqt6-qt6` plus unrequested `napari[all]` siblings (`napari-console`, `qtconsole`).
- **Fix pattern:** the installer writes an overrides file and passes `uv pip install --overrides <file>`; the body is injected at build time from pyproject by `build_installer.py` (`BFS2_OVERRIDE_DEPS` / `__OVERRIDE_DEPS__`), same mechanism as `BFS2_BASE_DEPS`, so it cannot drift. On cp314t it emits the always-false-marker form (`napari ; python_version < "0"`) instead — forcing `napari[pyside6]` there is unsatisfiable.
- **Verify resolves against real uv, never by reading the spec**: `uv pip compile in.txt [--overrides ov.txt] --python-version 3.13 --python-platform x86_64-pc-windows-msvc` and count `^pyqt6` lines (3 without the override, 0 with).
- **General rule:** any new `uv pip install` that resolves outside the repo root needs `--overrides` passed explicitly. Adding a dep whose transitive tree includes `napari[all]` re-opens this.

## `.bat` Guards — parse-state bugs CI cannot catch (CRITICAL)
No CI job runs `.bat` files and there is no cmd.exe in the dev container, so a broken
guard ships green. Every edit to `scripts/windows/*.bat` or `install/*.bat` must be
re-read against cmd's *parse* rules, not just its runtime semantics. Hit three times in
one PR (#578), each time while "fixing" the previous one:
- **Count the quotes on every line you touch.** An ODD number leaves cmd inside a quoted
  region for the rest of the line, so `>nul`, `&&` and `&` become literal arguments and
  the guard silently never fires. `echo("%~2"| findstr /b /c:"\"-" >nul && goto x` has
  five quotes and is completely inert. A quote inside a `findstr` character class cannot
  be made to balance on one line — drop the pipe and read the value out-of-band instead
  (`powershell -NoProfile -Command "exit ([int]($env:VAR -notmatch '^[0-9,!-]+$'))"`).
- **Converting an `if ... ( ... )` block to a `goto`/label guard leaves an orphan `)`.**
  A bare `)` is a hard syntax error that aborts the script on its first line of real
  work — strictly worse than the bug being fixed. cmd parses a `( )` block as one unit,
  so a label inside it is unreachable; that is *why* the guard must be flat, and it means
  there is no paren to close after the label. **After any `.bat` edit, run a paren-balance
  scan** (ignore `REM`/`::` lines, don't count parens inside quotes) and require depth 0
  with no intermediate negative.
- **Use `%PAUSE%`, never bare `pause`, in new failure paths** when the script defines
  `set "PAUSE=pause"` / `if defined BFS_NONINTERACTIVE set "PAUSE=rem"` — a bare `pause`
  hangs unattended runs forever.
- **`if errorlevel 1`, not `"%ERRORLEVEL%"=="0"`, inside a `for /d ... do ( )` block** —
  `%ERRORLEVEL%` is expanded once at parse time and reads stale.
- **A script that overwrites a canonical file per-variant must restore it on the default
  path too**, or "default" silently runs the last variant while reporting `default`.

- **`install.ps1` runs under Windows PowerShell 5.1, which does not escape `"` in native arguments.**
  `& $python -c 'print("x")'` reaches Python as truncated code. The venv probe did this from #261 on: it
  failed every time, `$actualPyMinor` stayed empty, and every gate keyed on it silently did nothing (the
  cp314t Qt exclusion, fork-wheel pre-installs, mahotas), so a 3.14t install died on an unsatisfiable
  pyside6 resolve. A pwsh 7 parse/run shows nothing -- reproduce 5.1 with `$PSNativeCommandArgumentPassing
  = 'Legacy'`. Python passed via `-c` uses single quotes only (a test enforces it).

## Installer version resource + signing — the Windows half CI cannot see
The Linux installer job builds an ELF and the Windows job is the only place any of this
exists, so every bug here ships green. **Files**: `install/build_installer.py`,
`.github/workflows/build-installer.yml`, `docs/code-signing.md`.
- **PyInstaller emits a COMPLETELY EMPTY version block unless `EXE(version=<file>)` is
  set** — no `FileDescription`, no `FileVersion`, no `ProductName`. Paired with
  mark-of-the-web on a download, SmartScreen refuses the launch with Win32 **1223**
  (`ERROR_CANCELLED`) and **Explorer's double-click path swallows that code**: no window,
  no dialog, nothing. It reads as a broken build, not a security block; running the exe
  from PowerShell surfaces it. `Unblock-File` is the per-download workaround, signing is
  the fix. The workflow asserts the three fields are non-empty because nothing on Linux
  can observe whether the version file was applied.
- **A `StringTable` whose langid is not also in the `VarFileInfo` `Translation` is
  ignored by Explorer** — that is how a populated version block still reads blank.
  `040904B0` must pair with `[1033, 1200]`.
- **Secrets are unreadable inside an `if:` expression on a `workflow_call` workflow.**
  Gating a step on `secrets.X != ''` silently never fires. Resolve the choice in a `run:`
  step and gate on `steps.<id>.outputs.*`. Separately, a reusable workflow receives **no**
  secrets unless the caller passes them — so `release-please.yml` maps each signing secret
  explicitly under `secrets:` (never `secrets: inherit`, see below).
  Declare every signing secret `required: false`, or a repo without a certificate cannot
  release at all.
- **`secrets: inherit` does NOT filter by the callee's `secrets:` block** — it hands the
  called workflow *every* repository secret. Using it to pass two signing secrets into
  `build-installer.yml` would have run a job that pip-installs PyInstaller and freezes
  third-party wheels with `ALLENCELL_PAT`, `DEPS_SYNC_PAT`, `WHEELS_REPO_PAT` and
  `CLAUDE_CODE_OAUTH_TOKEN` in its environment, for zero benefit until a certificate
  exists. Name the secrets explicitly in the caller;
  `test_no_reusable_workflow_call_inherits_every_secret` now enforces it repo-wide.
- **Do not derive metadata from the wall clock in a build artifact.** Re-dispatching
  `build-installer.yml` for an already-released tag is a supported recovery path, so a
  `datetime.date.today().year` in the copyright string makes the rebuild differ from the
  asset already attached to that release, with nothing in the log saying why.
  `COPYRIGHT_YEAR` is pinned.
- **`upx=True` works against both goals**: packing is a first-order Defender/SmartScreen
  heuristic, it saves little on an exe that is mostly compressed wheels, and it
  invalidates the PE checksum Authenticode writes. Keep `upx=False`.
- **Parse-check every `shell: pwsh` block, like the `.bat` guards above.** Extract the
  `run:` body, substitute `${{ ... }}`, and run
  `[System.Management.Automation.Language.Parser]::ParseFile`. Prefer `-as [version]` over
  `[version]::TryParse(..., [ref]$x)` when filtering SDK directories: under
  `$ErrorActionPreference = 'Stop'` a failed cast inside `Sort-Object` aborts the step, and
  `bin\x64` (old SDK layout) and `bin\arm64\x64` are both non-version parents that hit it.
- **Public CAs have not issued code-signing certs as downloadable PFX since June 2023**
  (CA/Browser Forum: keys must live on FIPS 140-2 L2 hardware). The PFX path is for an
  internal-CA cert — which is the right answer for a WDAC/AppLocker block on domain-joined
  machines — not for public SmartScreen trust. Do not promise a "just get an OV pfx" fix.

## Default-encoding file I/O is a Windows-only break — fix the WRITE, not just the read
`read_text`/`write_text` with no `encoding=` use the platform default: UTF-8 on Linux,
the **ANSI codepage (cp1252)** on Windows. Every workflow-reading test in
`tests/test_ci_workflow_hygiene.py` passes `encoding="utf-8"` for this reason. Two
separate failures on one PR (#729), and the second was caused by "fixing" the first:
- **Reading a repo file** (UTF-8 on disk) with the default: a test that globs
  `.github/workflows/*.yml` dies on `test.yml`'s `⏭️` (U+23ED = `E2 8F AD`) because
  `0x8F` is **undefined** in cp1252. Em dashes alone are NOT enough — `E2 80 94` maps to
  three defined characters, so it decodes to mojibake and YAML still parses. Only the
  undefined bytes raise: `0x81 0x8D 0x8F 0x90 0x9D`.
- **Reading a file the program itself WROTE with the default** is the opposite bug, and
  adding `encoding="utf-8"` to the read makes it worse. `build_spec` wrote the `.spec`
  and the patched `bfs2_installer.py` with no encoding, so on a cp1252 runner the spec's
  em dash landed as byte `0x97` and the now-UTF-8 read raised
  `can't decode byte 0x97`. **Fix the writer.**
- **That writer bug was real, not just a test artifact.** PyInstaller loads both files as
  `compile(f.read(), ...)` on raw bytes, which PEP 263 decodes as **UTF-8** — so a
  cp1252-written spec is a `SyntaxError` at build time, and `bfs2_installer.py`'s 149
  non-ASCII runs include `→` (U+2192), which cp1252 **cannot encode at all**
  (`UnicodeEncodeError` on the write). The Windows installer build was one runner locale
  away from failing outright, and nothing on Linux could see it.
- **Check without a Windows box**: `p.read_bytes().decode("cp1252")` for reads,
  `text.encode("cp1252")` for writes. Patching `locale.getencoding` does NOT reproduce it
  — `open()` resolves the default in C and ignores the Python-level attribute.
- `test_build_installer_never_relies_on_the_platform_default_encoding` now greps the
  module for a bare `read_text`/`write_text`; verify a new guard like that is not vacuous
  by regressing one call site and watching it fail.
