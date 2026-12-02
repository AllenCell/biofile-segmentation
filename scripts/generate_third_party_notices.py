#!/usr/bin/env python3
"""Generate THIRD_PARTY_NOTICES.md for a BFS2 release channel.

Most open-source licences BFS2 depends on -- MIT, BSD, Apache-2.0 -- require that
the copyright notice and licence text travel with the software, in source *and*
binary form. BFS2 ships only its own LICENSE, so every release channel is short
of that today. This script closes the gap.

Modes, and the differences matter:

``--from-lock [LOCK]`` (what the committed THIRD_PARTY_NOTICES.md uses)
    Unpacks every package a committed ``uv pip compile`` lock pins -- for the
    platform recorded in its header, default
    ``install/requirements/locked/py313-windows.txt`` -- into a temporary
    directory, then reads it as ``--from-env`` would. Nothing is imported, so a
    Linux runner builds a Windows notice; this was verified byte-identical to the
    same set read from a real Windows install. The output records which lock it
    describes, so ``--check`` can tell when it no longer does.

``--check [LOCK]`` (offline, writes nothing)
    Exit 1 if the notice's recorded pin set differs from LOCK as committed, and
    name every pin that moved. Deterministic: no resolve, no network. Lint runs
    it on every PR; sync-main regenerates the notice with the locks.

``--from-env PYTHON`` (complete, for an environment that already exists)
    Reads the installed distributions of that interpreter. Every wheel carries
    its licence files in ``*.dist-info/`` (``licenses/`` since PEP 639, a bare
    ``LICENSE`` before it), so this recovers the real text -- including the
    per-package copyright lines that MIT and BSD specifically require -- at zero
    network cost, because the packages are already on disk.

``--from-resolve REQUIREMENTS`` (inventory only)
    Reads a pinned ``name==version`` list and asks PyPI for each licence
    identifier. Useful in CI, or before an environment exists, but it yields an
    *inventory*, not a complete notice: PyPI metadata rarely carries full licence
    text, and never carries a per-package copyright line. Output generated this
    way says so at the top, so it cannot be mistaken for the real thing.

The channels differ in what they ship, so generate per channel and say which:
a Conda environment file names packages the user's own machine fetches, while
the container image genuinely carries the binaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import urllib.request
from collections import defaultdict
from datetime import date
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CURATED_LICENCES_PATH = Path(__file__).resolve().parent / "curated_licences.json"

# Reciprocal licences get their own section in the output: LGPL grants the
# recipient a right (replace the library, relink, and keep using the program)
# that the notice file is the natural place to tell them about.
# A License field may hold a licence *identifier* ("BSD-3-Clause") or the whole
# licence *text*. Only the first can be matched against, so anything this long is
# treated as text and the classifiers are used instead.
MAX_LICENCE_ID_CHARS = 80

LGPL_RE = re.compile(r"\blgpl|lesser general public", re.I)
GPL_RE = re.compile(r"(?<!l)\bgpl|general public licence|general public license", re.I)


def requires_gpl(declared: str) -> bool:
    """True only when every alternative in the declaration is GPL-family.

    "GPL-3.0-only OR MIT" is a choice, so the recipient may take MIT and owes
    the GPL nothing. Listing it under a heading that says there is no
    non-copyleft option would state the opposite of what the package grants.
    Only OR splits an expression here: "GPL-2.0 AND MIT" means both apply.
    """
    text = (declared or "").strip()
    if not text:
        return False
    alternatives = [a for a in re.split(r"\s+or\s+", text, flags=re.I) if a.strip()]
    for alternative in alternatives:
        if not (GPL_RE.search(alternative) and not LGPL_RE.search(alternative)):
            return False  # this alternative is an escape from the GPL
    return True


# Package metadata spells the same licence many ways -- "Apache 2", "Apache 2.0",
# "Apache License 2.0", "Apache Software License" and "Apache-2.0" all appeared in
# one resolve. Grouping on the raw string splits one licence across five headings
# and makes the notice read as though it covered five different grants. These
# patterns group by licence; each package still shows the string it actually
# declared, because that declaration, not our tidying of it, is what governs.
_CANONICAL: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"^\s*(apache[\s_-]*(software\s*)?(licen[sc]e)?[\s,]*(v|version)?\s*2(\.0)?"
            r"|asl[\s-]*2(\.0)?)\s*$",
            re.I,
        ),
        "Apache-2.0",
    ),
    (
        re.compile(
            r"^\s*(bsd[\s_-]*3[\s_-]*(clause)?|3[\s_-]*clause[\s_-]*bsd"
            r"|bsd[\s_-]*3)(\s*licen[sc]e)?\s*$",
            re.I,
        ),
        "BSD-3-Clause",
    ),
    (
        re.compile(
            r"^\s*(bsd[\s_-]*2[\s_-]*(clause)?|2[\s_-]*clause[\s_-]*bsd)"
            r"(\s*licen[sc]e)?\s*$",
            re.I,
        ),
        "BSD-2-Clause",
    ),
    # Bare "BSD" / "BSD License" is genuinely ambiguous between the 2- and
    # 3-clause forms, so it keeps its own heading rather than being folded into
    # either: guessing would misstate which grant applies.
    (re.compile(r"^\s*bsd(\s*licen[sc]e)?\s*$", re.I), "BSD (clause count not declared)"),
    (re.compile(r"^\s*mit(\s*licen[sc]e)?\s*$", re.I), "MIT"),
    (re.compile(r"^\s*isc(\s*licen[sc]e)?\s*$", re.I), "ISC"),
    (re.compile(r"^\s*(mpl|mozilla public licen[sc]e)[\s_-]*2(\.0)?\s*$", re.I), "MPL-2.0"),
    (
        re.compile(
            r"^\s*(psf(-2\.0)?|python software foundation(\s*licen[sc]e)?"
            r"|python-2\.0)\s*$",
            re.I,
        ),
        "Python-2.0 (PSF)",
    ),
    (re.compile(r"^\s*lgpl[\s_-]*3(\.0)?[\s_-]*only\s*$", re.I), "LGPL-3.0-only"),
    (
        re.compile(
            r"^\s*(lgpl[\s_-]*3(\.0)?[\s_-]*(or[\s_-]*later|\+)"
            r"|(gnu\s*)?lesser general public licen[sc]e\s*,?\s*v(ersion)?\s*3(\.0)?"
            r"\s*or\s*later)\s*$",
            re.I,
        ),
        "LGPL-3.0-or-later",
    ),
    # Unqualified: "LGPL-3.0" and "GNU Lesser General Public License v3" do not
    # say whether a later LGPL may be used. Appending "-only" would add a
    # restriction the package never stated -- the same reason a bare "BSD" is
    # not folded into a clause count above.
    (
        re.compile(
            r"^\s*(lgpl[\s_-]*v?3(\.0)?"
            r"|(gnu\s*)?lesser general public licen[sc]e\s*,?\s*v(ersion)?\s*3(\.0)?"
            r"(\s*\(lgplv3\))?)\s*$",
            re.I,
        ),
        "LGPL-3.0 (only-or-later not declared)",
    ),
    (re.compile(r"^\s*zlib(\s*licen[sc]e)?\s*$", re.I), "Zlib"),
    (re.compile(r"^\s*(unlicen[sc]e|public domain)\s*$", re.I), "Unlicense / public domain"),
)


def canonical_license(declared: str) -> str:
    """Group-by name for a declared licence string; the raw string still governs."""
    text = (declared or "").strip()
    if not text:
        return "UNDETERMINED"
    for pattern, name in _CANONICAL:
        if pattern.match(text):
            return name
    return text


def _pypi_license(name: str, version: str) -> str:
    """Declared licence for one pinned package, from PyPI metadata.

    Only the release-specific endpoint is consulted. The project-level endpoint
    answers for the *latest* release, whose licence can differ from the pinned
    one, and attributing that to the pin would misstate the pinned release's
    terms. An unreachable pin reports UNDETERMINED instead.
    """
    for url in (f"https://pypi.org/pypi/{name}/{version}/json",):
        try:
            with urllib.request.urlopen(url, timeout=30) as fh:
                info = json.load(fh)["info"]
        except Exception:  # noqa: BLE001 - any network/JSON failure falls through to the next URL
            continue
        expr = (info.get("license_expression") or "").strip()
        if expr:
            return expr
        classifiers = [c.split("::")[-1].strip() for c in (info.get("classifiers") or []) if c.startswith("License ::")]
        raw = (info.get("license") or "").strip().replace("\n", " ")
        if raw and len(raw) < MAX_LICENCE_ID_CHARS:
            return raw
        if classifiers:
            return "; ".join(classifiers)
        return raw[:MAX_LICENCE_ID_CHARS] or "UNDETERMINED"
    return "UNDETERMINED"


def _dist_key(name: str, version: str) -> str:
    """Comparison key for a pin. Distribution names vary in case and separator."""
    return f"{name.replace('_', '-').lower()}=={version}"


def load_curated_licences(path: Path = CURATED_LICENCES_PATH) -> dict[str, dict[str, str]]:
    """Human-verified licences for packages whose own metadata declares none.

    Keys starting with "_" are documentation, not entries. Every entry must
    carry both a licence and the source it was read from: an unsourced claim in
    a licence notice cannot be checked by the person relying on it, which is the
    only reason this file is allowed to exist.
    """
    if not path.exists():
        return {}
    curated = {}
    for key, entry in json.loads(path.read_text(encoding="utf-8")).items():
        if key.startswith("_"):
            continue
        if not isinstance(entry, dict) or not entry.get("license") or not entry.get("source"):
            sys.exit(
                f"error: curated licence entry {key!r} in {path} needs both a\n"
                f"'license' and a 'source' URL. An unsourced entry cannot be verified."
            )
        name, _, version = key.partition("==")
        curated[_dist_key(name, version)] = entry
    return curated


def apply_curated_licences(packages: list[dict], curated: dict[str, dict[str, str]]) -> int:
    """Fill UNDETERMINED packages from the curated file. Returns how many.

    A curated entry never overrides a declaration -- it applies only where the
    package itself is silent, so a stale entry cannot misstate a package that
    has since started declaring its licence. Such an entry is reported so it can
    be deleted, but it is not an error: the same file serves every channel, and
    an entry for a package this channel does not install is normal.
    """
    by_key = {_dist_key(p["name"], p["version"]): p for p in packages}
    applied = 0
    for key, entry in sorted(curated.items()):
        pkg = by_key.get(key)
        if pkg is None:
            continue  # not installed in this channel
        if pkg["license"] != "UNDETERMINED":
            print(
                f"note: curated entry {key} is obsolete -- the package now declares "
                f'"{pkg["license"]}" itself, so the curated value was not used.',
                file=sys.stderr,
            )
            continue
        pkg["license"] = entry["license"]
        pkg["curated_source"] = entry["source"]
        applied += 1
    return applied


# The notice is anchored to a committed lockfile rather than a live resolve.
# A live resolve moves whenever anything upstream publishes a release, so a
# freshness check against one goes red on unrelated PRs -- the reason
# sync_deps.py's CI check skips the locks. The lock only changes when
# sync-main regenerates it, and sync-main regenerates this file in the same
# commit, so the two cannot drift without a check failing.
DEFAULT_LOCK = REPO / "install" / "requirements" / "locked" / "py313-windows.txt"

_PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;]+)\s*(;.*)?$")
_MANIFEST_RE = re.compile(
    r"^<!-- source-lock: (?P<path>\S+) pins=(?P<pins>\d+) "
    r"sha256=(?P<digest>[0-9a-f]{64}) options=(?P<options>[0-9a-f]{64}) -->$",
    re.M,
)
_PLATFORM_LABELS = {
    "x86_64-pc-windows-msvc": "Windows x86_64",
    "x86_64-unknown-linux-gnu": "Linux x86_64",
    "x86_64-manylinux_2_28": "Linux x86_64",
}


def normalize_name(name: str) -> str:
    """PEP 503 name normalisation, so "PyJWT" and "pyjwt" are one package."""
    return re.sub(r"[-_.]+", "-", name).lower()


def read_lock(path: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Pins of a `uv pip compile` lockfile, and the options it was compiled with.

    The options come from the command line uv writes into the header, which is
    the only record of the platform the pins were resolved for -- a notice built
    for any other platform would describe wheels this lock never selects.
    """
    pins: dict[str, str] = {}
    options: dict[str, str] = {}
    extras: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("#") and "uv pip compile" in stripped:
            words = stripped.lstrip("#").split()
            for i, word in enumerate(words[:-1]):
                if word in ("--python-version", "--python-platform", "--index-strategy"):
                    options[word[2:]] = words[i + 1]
                elif word == "--extra":
                    extras.append(words[i + 1])
            continue
        match = _PIN_RE.match(stripped)
        if not match:
            continue
        if match.group(3):
            sys.exit(
                f"error: {path} pins {stripped!r} with an environment marker. A lock\n"
                f"compiled for one --python-platform has none; this file is not one."
            )
        pins[normalize_name(match.group(1))] = match.group(2)
    if extras:
        options["extras"] = ", ".join(extras)
    return pins, options


def pins_digest(pins: dict[str, str]) -> str:
    """Order-independent fingerprint of a pin set."""
    body = "\n".join(sorted(f"{normalize_name(n)}=={v}" for n, v in pins.items()))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def options_digest(options: dict[str, str]) -> str:
    """Fingerprint of the options a lock was compiled with.

    The channel caption is derived from them (platform, Python, extras), so a
    change to any of them can leave every pin in place and still make the
    caption false -- dropping an extra that contributed no packages, say.
    """
    body = "\n".join(f"{key}={value}" for key, value in sorted(options.items()))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def lock_channel(lock: Path, options: dict[str, str]) -> str:
    """Human-readable channel label derived from the lock itself."""
    platform = _PLATFORM_LABELS.get(options.get("python-platform", ""), options.get("python-platform", "?"))
    extras = f"; extras: {options['extras']}" if options.get("extras") else ""
    return f"locked install set, {platform}, Python {options.get('python-version', '?')}{extras}"


def _repo_relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return path.as_posix()


def _notice_pins(text: str) -> dict[str, str]:
    """name -> version from the notice's "Packages by licence" section only.

    Licence texts below that section contain their own "- " bullets ("- the
    names of its contributors ..."), so the section boundary matters.
    """
    start = text.find("## Packages by licence")
    end = text.find("## Licence texts", start if start >= 0 else 0)
    section = text[start : end if end >= 0 else len(text)] if start >= 0 else ""
    return {
        normalize_name(m.group(1)): m.group(2)
        for m in re.finditer(r"^- ([A-Za-z0-9][A-Za-z0-9._-]*) (\S+)", section, re.M)
    }


def describe_pin_mismatch(expected: dict[str, str], actual: dict[str, str]) -> str:
    """Every way ``actual`` differs from ``expected``; empty when they agree.

    Names missing, extra and re-versioned packages alike: a refusal that only
    lists what is missing reads "missing: []" when the difference is an extra
    package or a version, and gives the person fixing it nothing to go on.
    """
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    moved = sorted(f"{n} {expected[n]} -> {actual[n]}" for n in set(expected) & set(actual) if expected[n] != actual[n])
    parts = [
        f"{label}: {', '.join(items[:10])}{' ...' if len(items) > 10 else ''}"
        for label, items in (("missing", missing), ("extra", extra), ("version", moved))
        if items
    ]
    return "; ".join(parts)


def check_notice(notice: Path, lock: Path) -> list[str]:
    """Why ``notice`` no longer describes ``lock``; empty when it still does.

    Offline and deterministic: it compares the pin set recorded when the notice
    was generated against the lock as committed now.
    """
    if not notice.exists():
        return [f"{_repo_relative(notice)} does not exist"]
    text = notice.read_text(encoding="utf-8")
    manifest = _MANIFEST_RE.search(text)
    if manifest is None:
        return [f"{_repo_relative(notice)} records no source lock; regenerate it with --from-lock"]
    pins, options = read_lock(lock)
    problems = []
    if manifest["path"] != _repo_relative(lock):
        problems.append(f"it was generated from {manifest['path']}, not {_repo_relative(lock)}")
    if manifest["digest"] != pins_digest(pins):
        recorded = _notice_pins(text)
        added = sorted(set(pins) - set(recorded))
        removed = sorted(set(recorded) - set(pins))
        changed = sorted(f"{n} {recorded[n]} -> {pins[n]}" for n in set(pins) & set(recorded) if pins[n] != recorded[n])
        problems.append(f"{_repo_relative(lock)} has changed since the notice was generated")
        problems += [f"  added:   {n}=={pins[n]}" for n in added]
        problems += [f"  removed: {n}" for n in removed]
        problems += [f"  changed: {c}" for c in changed]
    if manifest["options"] != options_digest(options):
        problems.append(
            f"{_repo_relative(lock)} compile options have changed since the notice was "
            "generated, so its channel caption may no longer describe the lock"
        )
    return problems


def unpack_lock(lock: Path, target: Path, options: dict[str, str]) -> None:
    """Unpack every package the lock pins into ``target``, for the lock's platform.

    Nothing is imported afterwards, so a Linux runner can unpack Windows wheels:
    only their metadata and licence files are read. uv picks the lock's
    platform's wheel wherever one exists. A package that publishes only an sdist
    (antlr4-python3-runtime, via hydra-core) is built here exactly as it would be
    on a user's machine; its METADATA and licence files come from the sdist, not
    the build platform. Those are reported, so a source build is never silent.
    """
    cmd = [
        "uv",
        "pip",
        "install",
        "--no-deps",
        "--target",
        str(target),
        "-r",
        str(lock),
    ]
    for key in ("python-version", "python-platform", "index-strategy"):
        if options.get(key):
            cmd += [f"--{key}", options[key]]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"error: could not unpack {_repo_relative(lock)}\n{result.stderr.strip()}")
    built = sorted(re.findall(r"^\s*Built (\S+)", result.stderr, re.M))
    if built:
        print(f"note: built from sdist (no wheel published): {', '.join(built)}", file=sys.stderr)


def collect_from_env(python: str, site_dir: Path | None = None) -> tuple[list[dict], list[str]]:
    """Installed distributions of `python`, with licence text read from dist-info.

    Runs inside the target interpreter because that is the only place the
    environment's own ``importlib.metadata`` view is authoritative -- BFS2's
    venvs are not this script's venv.

    With ``site_dir``, only that directory is searched instead of the
    interpreter's sys.path. That is how a notice for another platform is built:
    its wheels are unpacked into a target directory (``uv pip install --target
    --python-platform ...``), and reading their metadata and licence files needs
    no interpreter of that platform, because nothing is imported.
    """
    probe = r"""
import json, pathlib, sys
from importlib.metadata import distributions

FIRST_PARTY = {"bfs2"}
# A guard against a pathological file (a mis-named binary), not a size budget.
# torch's +cu132 wheel ships one 434,792-byte LICENSE bundling the CUDA and
# third-party notices it requires be reproduced; 200 KB refused it.
MAX_TEXT_BYTES = 1_000_000
PREFERRED_URL_LABELS = ("homepage", "home-page", "source", "repository", "code")

out, skipped = [], []
for dist in (distributions(path=sys.argv[1:]) if sys.argv[1:] else distributions()):
    meta = dist.metadata
    name = meta["Name"]
    if not name:
        continue
    if name.replace("-", "_").lower() in FIRST_PARTY:
        continue  # BFS2 is the first-party project; the notice names it separately
    texts = {}
    base = getattr(dist, "_path", None)
    if base is not None and pathlib.Path(base).is_dir():
        root = pathlib.Path(base)
        candidates = list(root.glob("licenses/**/*")) + [
            p for p in root.iterdir()
            if p.is_file() and p.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE"))
        ]
        for path in candidates:
            if not path.is_file():
                continue
            # Key by the path relative to the .dist-info directory. PEP 639 allows
            # licenses/component-a/LICENSE and licenses/component-b/LICENSE in one
            # wheel; keying on the basename lets the second overwrite the first and
            # drops a licence text from the notice without saying so.
            key = path.relative_to(root).as_posix()
            size = path.stat().st_size
            if size > MAX_TEXT_BYTES:
                skipped.append(name + " " + key + ": " + str(size) + " bytes over the " + str(MAX_TEXT_BYTES) + "-byte cap")
                continue
            try:
                texts[key] = path.read_text("utf8", "replace")
            except OSError as exc:
                skipped.append(name + " " + key + ": " + str(exc))
    # Home-page is deprecated in core metadata in favour of Project-URL, and the
    # LGPL section points recipients at this link to find source and build
    # instructions -- so an empty link there is a real gap, not cosmetic.
    project_urls = {}
    for entry in (meta.get_all("Project-URL") or []):
        if "," in entry:
            label, _, value = entry.partition(",")
            project_urls[label.strip().lower()] = value.strip()
    url = ""
    for label in PREFERRED_URL_LABELS:
        if project_urls.get(label):
            url = project_urls[label]
            break
    if not url and project_urls:
        url = next(iter(project_urls.values()))
    if not url:
        url = meta.get("Home-page") or ""
    out.append({
        "name": name,
        "version": meta["Version"] or "",
        "license_expression": (meta.get("License-Expression") or "").strip(),
        "license": (meta.get("License") or "").strip(),
        "classifiers": [c.split("::")[-1].strip() for c in meta.get_all("Classifier", [])
                        if c.startswith("License ::")],
        "url": url,
        "texts": texts,
    })
print(json.dumps({"packages": out, "skipped": skipped}))
"""
    extra = [str(site_dir)] if site_dir is not None else []
    result = subprocess.run([python, "-c", probe, *extra], capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"error: could not read the environment at {python}\n{result.stderr.strip()}")
    payload = json.loads(result.stdout)
    packages = payload["packages"]
    for pkg in packages:
        # License-Expression is SPDX by definition, so it is an identifier at any
        # length and is taken verbatim. torch declares a 99-character one
        # ("Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND ..."), which the
        # length rule below would otherwise throw away.
        expression = pkg.pop("license_expression", "")
        if expression:
            pkg["license"] = expression
        # License, by contrast, may hold a licence TEXT. Matching LGPL_RE/GPL_RE
        # against that classifies a package by what it VENDORS rather than by its
        # own terms: scipy ships its entire 46 KB notice there, bundled
        # components included, so BSD-3-Clause scipy landed under "Your rights to
        # the LGPL components". 13 packages in the default channel carry such a
        # blob; matplotlib's is 64 KB.
        elif len(pkg["license"]) >= MAX_LICENCE_ID_CHARS:
            pkg["license"] = ""
        if not pkg["license"] and pkg["classifiers"]:
            pkg["license"] = "; ".join(pkg["classifiers"])
        if not pkg["license"]:
            pkg["license"] = "UNDETERMINED"
    return packages, payload["skipped"]


def collect_from_resolve(path: Path, cache_path: Path | None) -> list[dict]:
    """Pinned `name==version` lines, with licences from PyPI (cached on disk).

    A line carrying an environment marker is refused rather than counted. For a
    Windows notice, `example==1.0; sys_platform == "linux"` names a package that
    channel never installs, and listing it would misreport what was shipped. A
    resolve produced for one platform (`uv pip compile --python-platform ...`)
    has already applied its markers and has none left.
    """
    pins = []
    marked = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        match = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;]+)\s*(;.*)?$", stripped)
        if not match:
            continue
        if match.group(3):
            marked.append(stripped)
            continue
        pins.append((match.group(1), match.group(2)))

    if marked:
        listed = "\n  ".join(marked[:10])
        more = f"\n  ... and {len(marked) - 10} more" if len(marked) > 10 else ""
        sys.exit(
            f"error: {len(marked)} requirement(s) carry environment markers, so which\n"
            f"packages this channel installs is undecided. Resolve for one platform\n"
            f"first (uv pip compile --python-platform ...), then generate:\n  "
            f"{listed}{more}"
        )

    cache: dict[str, str] = {}
    if cache_path and cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    packages = []
    for name, version in pins:
        key = f"{name}=={version}"
        if key not in cache:
            cache[key] = _pypi_license(name, version)
        packages.append(
            {
                "name": name,
                "version": version,
                "license": cache[key] or "UNDETERMINED",
                "classifiers": [],
                "url": f"https://pypi.org/project/{name}/{version}/",
                "texts": {},
            }
        )
    if cache_path:
        cache_path.write_text(json.dumps(cache, indent=1), encoding="utf-8", newline="\n")
    return packages


def render(
    packages: list[dict],
    *,
    channel: str,
    bfs2_version: str,
    complete: bool,
    source_lock: tuple[str, dict[str, str], dict[str, str]] | None = None,
) -> str:
    packages = sorted(packages, key=lambda p: p["name"].lower())
    by_license: dict[str, list[dict]] = defaultdict(list)
    for pkg in packages:
        pkg["canonical"] = canonical_license(pkg["license"])
        by_license[pkg["canonical"]].append(pkg)

    lgpl = [p for p in packages if LGPL_RE.search(p["license"])]
    gpl = [p for p in packages if requires_gpl(p["license"])]

    lines: list[str] = []
    add = lines.append

    add(f"# Third-party software notices — BFS2 {bfs2_version}")
    add("")
    add(f"Channel: **{channel}**  ")
    add(f"Generated: {date.today().isoformat()}  ")
    add(f"Third-party packages: **{len(packages)}**")
    if source_lock is not None:
        lock_path, lock_pins, lock_options = source_lock
        add("")
        add(f"Generated from `{lock_path}`, which pins every package listed here.")
        # Read by --check. Invisible when rendered; do not edit by hand.
        add(
            f"<!-- source-lock: {lock_path} pins={len(lock_pins)} sha256={pins_digest(lock_pins)} "
            f"options={options_digest(lock_options)} -->"
        )
    add("")
    add("BFS2 itself is licensed under BSD-3-Clause; see `LICENSE`. This file covers")
    add("the third-party packages this channel installs. Each remains under its own")
    add("licence, held by its own copyright holders, and nothing here modifies those")
    add("terms or BFS2's.")
    add("")

    if not complete:
        add("> **This file is an inventory, not a complete notice.** It was generated")
        add("> from package metadata, which gives each licence's identifier but rarely")
        add("> its full text and never the per-package copyright line that MIT and BSD")
        add("> require. Before shipping a release, regenerate it against a built")
        add("> environment (`--from-env`), which reads the real licence files the")
        add("> installed wheels carry.")
        add("")

    if lgpl:
        add("## Your rights to the LGPL components")
        add("")
        add("These packages are under the GNU Lesser General Public License:")
        add("")
        for pkg in lgpl:
            add(f"- **{pkg['name']}** {pkg['version']} — {pkg['license']}")
        add("")
        add("BFS2 uses each of them as a separate, unmodified, prebuilt library, loaded")
        add("while BFS2 runs. None is modified, compiled into BFS2's own files, or copied")
        add("into BFS2's source tree.")
        add("")
        add("The LGPL entitles you to replace any of these libraries with your own")
        add("version and keep using BFS2 with it. Each is installed as an ordinary,")
        add("separately versioned package in BFS2's environment, so you can do that with")
        add("the package manager alone and without access to any other part of BFS2:")
        add("")
        add("```")
        add("# inside BFS2's environment")
        add("pip install --upgrade <package>        # newer version")
        add("pip install --force-reinstall <path>   # your own build")
        add("```")
        add("")
        add("Each project's own source and build instructions are reachable from its")
        add("link in the inventory below. Some of these projects publish a source")
        add("archive alongside their prebuilt packages and some publish only built")
        add("packages, so this notice does not claim that a source archive exists for")
        add("every one of them. Where a licence obliges the Allen Institute for Cell")
        add("Science to provide the corresponding source for a library shipped in a")
        add("release, it will be provided on request.")
        add("")

    if gpl:
        add("## GPL-licensed components")
        add("")
        add("The following are under a GPL-family licence with no non-copyleft option:")
        add("")
        for pkg in gpl:
            add(f"- **{pkg['name']}** {pkg['version']} — {pkg['license']}")
        add("")
        add("BFS2's default installation contains none of these. They reach an")
        add("environment only when a user explicitly requests an optional component")
        add("(for example `pip install bfs2[czi]`), and they are excluded from the")
        add("`bfs2[all]` bundle. If this section is non-empty for a default channel,")
        add("treat it as a defect and not as a notice.")
        add("")

    add("## Packages by licence")
    add("")
    for license_name in sorted(by_license, key=lambda s: (s == "UNDETERMINED", s.lower())):
        group = by_license[license_name]
        add(f"### {license_name}  ({len(group)})")
        add("")
        for pkg in group:
            url = f" — <{pkg['url']}>" if pkg["url"] else ""
            # Show the package's own wording whenever it differs from the
            # heading, so the grouping never stands in for the declaration.
            declared = "" if pkg["license"] == license_name else f' — declared as "{pkg["license"]}"'
            # A curated licence is not the package's own claim, so it is never
            # presented as one: say where it was read from, in the line itself.
            if pkg.get("curated_source"):
                declared = f" — not declared by the package; read from <{pkg['curated_source']}>"
            add(f"- {pkg['name']} {pkg['version']}{declared}{url}")
        add("")

    texts = [(p, name, body) for p in packages for name, body in sorted(p["texts"].items())]
    if texts:
        add("## Licence texts")
        add("")
        add("Reproduced from the licence files each installed package carries.")
        add("")
        for pkg, filename, body in texts:
            add(f"### {pkg['name']} {pkg['version']} — {filename}")
            add("")
            add("```text")
            lines.extend(body.rstrip().splitlines())
            add("```")
            add("")

    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--from-lock",
        metavar="LOCK",
        type=Path,
        nargs="?",
        const=DEFAULT_LOCK,
        help="unpack a committed uv lock's wheels for its platform and read them (complete output); "
        f"default {_repo_relative(DEFAULT_LOCK)}",
    )
    source.add_argument(
        "--check",
        metavar="LOCK",
        type=Path,
        nargs="?",
        const=DEFAULT_LOCK,
        help="exit 1 if the notice no longer matches LOCK's pins; offline, writes nothing",
    )
    source.add_argument(
        "--from-env", metavar="PYTHON", help="interpreter whose installed packages to read (complete output)"
    )
    source.add_argument(
        "--from-resolve",
        metavar="REQUIREMENTS",
        type=Path,
        help="pinned name==version list; licences come from PyPI (inventory only)",
    )
    parser.add_argument(
        "--channel",
        help='release channel this covers, e.g. "container image (linux)"; derived from the lock with --from-lock',
    )
    parser.add_argument("-o", "--output", type=Path, default=REPO / "THIRD_PARTY_NOTICES.md")
    parser.add_argument("--license-cache", type=Path, help="JSON cache of name==version -> licence, for --from-resolve")
    args = parser.parse_args()

    if args.check is not None:
        problems = check_notice(args.output, args.check)
        if not problems:
            print(f"{_repo_relative(args.output)} matches {_repo_relative(args.check)}")
            return 0
        print(f"error: {_repo_relative(args.output)} is stale:", file=sys.stderr)
        for line in problems:
            print(f"  {line}", file=sys.stderr)
        print(
            "\nsync-main regenerates the notice together with the locks after a\n"
            "pyproject.toml change lands on main, so a PR normally never needs to.\n"
            "If this PR regenerates the lock itself, regenerate the notice with it:\n"
            f"  python scripts/generate_third_party_notices.py --from-lock {_repo_relative(args.check)}",
            file=sys.stderr,
        )
        return 1
    if args.channel is None and args.from_lock is None:
        parser.error("--channel is required unless --from-lock derives it from the lock")

    version = "unknown"
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.M)
    if match:
        version = match.group(1)

    source_lock = None
    if args.from_lock is not None:
        lock_pins, options = read_lock(args.from_lock)
        if "python-platform" not in options:
            sys.exit(f"error: {_repo_relative(args.from_lock)} does not record --python-platform in its header")
        with tempfile.TemporaryDirectory(prefix="notice-wheels-") as target:
            unpack_lock(args.from_lock, Path(target), options)
            packages, skipped = collect_from_env(sys.executable, site_dir=Path(target))
        mismatch = describe_pin_mismatch(lock_pins, {normalize_name(p["name"]): p["version"] for p in packages})
        if mismatch:
            sys.exit(f"error: the unpacked set differs from the lock ({mismatch}); refusing to write")
        complete = not skipped
        source_lock = (_repo_relative(args.from_lock), lock_pins, options)
        args.channel = args.channel or lock_channel(args.from_lock, options)
    elif args.from_env:
        packages, skipped = collect_from_env(args.from_env)
        complete = not skipped
    else:
        packages = collect_from_resolve(args.from_resolve, args.license_cache)
        skipped = []
        complete = False
    if skipped:
        # Silently dropping a licence file and still calling the result
        # complete is the one failure this file must not have.
        print(
            f"warning: {len(skipped)} licence file(s) could not be read, so this\n"
            "notice is marked incomplete. Resolve these and regenerate:",
            file=sys.stderr,
        )
        for item in skipped:
            print(f"  {item}", file=sys.stderr)

    if not packages:
        sys.exit("error: no packages found; refusing to write an empty notice file")

    curated = apply_curated_licences(packages, load_curated_licences())

    args.output.write_text(
        render(packages, channel=args.channel, bfs2_version=version, complete=complete, source_lock=source_lock),
        encoding="utf-8",
        newline="\n",
    )
    kind = "complete" if complete else "inventory-only"
    curated_note = f", {curated} curated" if curated else ""
    try:
        shown = args.output.relative_to(REPO)
    except ValueError:  # -o outside the repo is fine; just show it in full
        shown = args.output
    print(f"wrote {shown} — {len(packages)} packages, {kind}{curated_note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
