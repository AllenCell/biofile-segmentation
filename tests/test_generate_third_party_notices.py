"""Tests for scripts/generate_third_party_notices.py — third-party licence notices."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# Add scripts/ to path so we can import generate_third_party_notices
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import generate_third_party_notices as notices

# ---------------------------------------------------------------------------
# canonical_license
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCanonicalLicense:
    """Grouping name for a declared licence string."""

    @pytest.mark.parametrize(
        "declared",
        [
            "Apache-2.0",
            "Apache 2.0",
            "Apache 2",
            "Apache License 2.0",
            "Apache Software License 2.0",
            "ASL 2.0",
        ],
    )
    def test_apache_spellings_collapse_to_one_heading(self, declared):
        """One resolve produced five spellings; they are one licence, not five."""
        assert notices.canonical_license(declared) == "Apache-2.0"

    @pytest.mark.parametrize(
        "declared",
        ["BSD-3-Clause", "BSD 3-Clause", "BSD 3 Clause License", "3-Clause BSD License", "BSD-3"],
    )
    def test_bsd_three_clause_spellings_collapse(self, declared):
        assert notices.canonical_license(declared) == "BSD-3-Clause"

    @pytest.mark.parametrize("declared", ["MIT", "MIT License", "mit licence"])
    def test_mit_spellings_collapse(self, declared):
        assert notices.canonical_license(declared) == "MIT"

    @pytest.mark.parametrize("declared", ["BSD", "BSD License"])
    def test_bare_bsd_is_not_guessed_into_a_clause_count(self, declared):
        """A bare "BSD" does not say 2- or 3-clause.

        Folding it into either would tell the reader which grant applies when the
        package never said. It keeps its own heading instead.
        """
        result = notices.canonical_license(declared)
        assert result == "BSD (clause count not declared)"
        assert result not in {"BSD-2-Clause", "BSD-3-Clause"}

    def test_unversioned_apache_is_not_guessed_into_a_version(self):
        """ "Apache Software License" with no version is 1.0 or 2.0, unstated."""
        assert notices.canonical_license("Apache Software License") != "Apache-2.0"

    @pytest.mark.parametrize(
        ("declared", "expected"),
        [
            ("LGPL-3.0-only", "LGPL-3.0-only"),
            ("lgpl 3.0 only", "LGPL-3.0-only"),
        ],
    )
    def test_an_explicit_only_is_kept(self, declared, expected):
        assert notices.canonical_license(declared) == expected

    @pytest.mark.parametrize(
        "declared",
        [
            "LGPL-3.0-or-later",
            "LGPL-3.0+",
            "GNU Lesser General Public License v3 or later",
        ],
    )
    def test_an_explicit_or_later_is_never_narrowed_to_only(self, declared):
        """ "or later" grants use of a future LGPL; "only" withholds it."""
        assert notices.canonical_license(declared) == "LGPL-3.0-or-later"

    @pytest.mark.parametrize(
        "declared",
        ["LGPL-3.0", "LGPLv3", "GNU Lesser General Public License v3 (LGPLv3)"],
    )
    def test_an_unqualified_lgpl_is_not_given_an_only(self, declared):
        """Appending "-only" would add a restriction the package never stated.

        Same reasoning as the bare-BSD case: the heading must not decide a term
        the declaration left open.
        """
        result = notices.canonical_license(declared)
        assert result == "LGPL-3.0 (only-or-later not declared)"
        assert "only" not in result.replace("only-or-later", "")

    def test_a_disjunction_is_left_intact(self):
        """PySide6's three-way choice is the legally interesting part; keep it."""
        declared = "LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only"
        assert notices.canonical_license(declared) == declared

    @pytest.mark.parametrize("declared", ["", "   ", None])
    def test_missing_licence_is_undetermined(self, declared):
        assert notices.canonical_license(declared) == "UNDETERMINED"

    def test_an_unrecognised_licence_passes_through_unchanged(self):
        assert notices.canonical_license("LicenseRef-NVIDIA-Proprietary") == ("LicenseRef-NVIDIA-Proprietary")


# ---------------------------------------------------------------------------
# render
# ---------------------------------------------------------------------------


def _pkg(name, version="1.0", license_="MIT", url="", texts=None):
    return {
        "name": name,
        "version": version,
        "license": license_,
        "classifiers": [],
        "url": url,
        "texts": texts or {},
    }


@pytest.mark.unit
class TestRender:
    """The notice body."""

    def test_lgpl_section_states_the_replacement_right(self):
        """The LGPL entitles the recipient to swap the library and keep going.

        The notice file is where they are told so, which is what makes a bundled
        release leave them able to isolate, modify and upgrade the component.
        """
        out = notices.render(
            [_pkg("pyside6", "6.11.2", "LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only")],
            channel="container image",
            bfs2_version="2.34.0",
            complete=True,
        )
        assert "## Your rights to the LGPL components" in out
        assert "replace" in out
        assert "without access to any other part of BFS2" in out
        assert "pip install --force-reinstall" in out

    def test_no_lgpl_section_when_no_lgpl_package(self):
        out = notices.render(
            [_pkg("numpy", "2.5.3", "BSD-3-Clause")],
            channel="default install",
            bfs2_version="2.34.0",
            complete=True,
        )
        assert "## Your rights to the LGPL components" not in out

    def test_gpl_is_called_out_separately_from_lgpl(self):
        """LGPL must not be swept into the GPL section, or every default install
        would appear to ship copyleft it does not ship."""
        out = notices.render(
            [
                _pkg("readlif", "0.6.6", "GPLv3"),
                _pkg("fastremap", "1.20.0", "LGPL-3.0"),
            ],
            channel="bfs2[lif]",
            bfs2_version="2.34.0",
            complete=True,
        )
        gpl_section = out.split("## GPL-licensed components")[1].split("##")[0]
        assert "readlif" in gpl_section
        assert "fastremap" not in gpl_section

    def test_inventory_output_says_it_is_incomplete(self):
        out = notices.render([_pkg("numpy")], channel="c", bfs2_version="2.34.0", complete=False)
        assert "inventory, not a complete notice" in out

    def test_complete_output_carries_no_incompleteness_banner(self):
        out = notices.render([_pkg("numpy")], channel="c", bfs2_version="2.34.0", complete=True)
        assert "inventory, not a complete notice" not in out

    def test_a_packages_own_wording_is_shown_when_it_differs_from_the_heading(self):
        """The declaration governs; the heading is only our grouping of it."""
        out = notices.render(
            [_pkg("deprecation", "2.1.0", "Apache 2")],
            channel="c",
            bfs2_version="2.34.0",
            complete=True,
        )
        assert "### Apache-2.0" in out
        assert 'declared as "Apache 2"' in out

    def test_no_redundant_wording_when_declaration_matches_the_heading(self):
        out = notices.render(
            [_pkg("numpy", "2.5.3", "BSD-3-Clause")],
            channel="c",
            bfs2_version="2.34.0",
            complete=True,
        )
        assert "declared as" not in out

    def test_licence_text_is_reproduced_when_the_package_carries_it(self):
        out = notices.render(
            [_pkg("certifi", "2026.7.22", "MPL-2.0", texts={"LICENSE": "Mozilla Public..."})],
            channel="c",
            bfs2_version="2.34.0",
            complete=True,
        )
        assert "## Licence texts" in out
        assert "Mozilla Public..." in out

    def test_header_records_channel_version_and_count(self):
        """Channels ship different sets, so a notice that does not name its own
        channel cannot be checked against what was released."""
        out = notices.render(
            [_pkg("a"), _pkg("b")],
            channel="container image (linux)",
            bfs2_version="2.34.0",
            complete=True,
        )
        assert "BFS2 2.34.0" in out
        assert "container image (linux)" in out
        assert "**2**" in out


# ---------------------------------------------------------------------------
# collect_from_resolve
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCollectFromResolve:
    """Reading a pinned requirement list."""

    def test_reads_pins_and_uses_the_cache_without_network(self, tmp_path):
        req = tmp_path / "req.txt"
        req.write_text(
            "# a comment\nnumpy==2.5.3\n    # via bfs2\ntifffile==2026.2.1\n",
            encoding="utf-8",
        )
        cache = tmp_path / "cache.json"
        cache.write_text(
            json.dumps({"numpy==2.5.3": "BSD-3-Clause", "tifffile==2026.2.1": "BSD-3-Clause"}),
            encoding="utf-8",
        )

        packages = notices.collect_from_resolve(req, cache)

        assert [(p["name"], p["version"]) for p in packages] == [
            ("numpy", "2.5.3"),
            ("tifffile", "2026.2.1"),
        ]
        assert {p["license"] for p in packages} == {"BSD-3-Clause"}

    def test_ignores_comments_and_continuation_lines(self, tmp_path):
        req = tmp_path / "req.txt"
        req.write_text(
            "numpy==2.5.3\n    # via\n    #   bfs2 (pyproject.toml)\n--index-url https://x\n",
            encoding="utf-8",
        )
        cache = tmp_path / "cache.json"
        cache.write_text(json.dumps({"numpy==2.5.3": "BSD-3-Clause"}), encoding="utf-8")

        assert len(notices.collect_from_resolve(req, cache)) == 1


# ---------------------------------------------------------------------------
# collect_from_env
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCollectFromEnv:
    """Turning one environment's metadata into licence identifiers."""

    @staticmethod
    def _run(monkeypatch, packages):
        """Stand in for the probe subprocess, which needs a real interpreter."""

        class Result:
            returncode = 0
            stdout = json.dumps({"packages": packages, "skipped": []})
            stderr = ""

        monkeypatch.setattr(notices.subprocess, "run", lambda *a, **k: Result())
        collected, _ = notices.collect_from_env("python")
        return collected

    def test_a_licence_text_in_the_license_field_falls_back_to_classifiers(self, monkeypatch):
        """scipy ships its whole notice in License; matching it would misclassify.

        The bundled-component text contains "LGPL", so using it as the identifier
        files BSD-3-Clause scipy under the LGPL heading.
        """
        blob = (
            "Copyright (c) 2001-2002 Enthought, Inc.\n"
            + "Redistribution and use in source and binary forms are permitted.\n" * 5
            + "This binary distribution bundles components under the LGPL.\n"
        )
        assert len(blob) >= notices.MAX_LICENCE_ID_CHARS

        (pkg,) = self._run(
            monkeypatch,
            [
                {
                    "name": "scipy",
                    "version": "1.18.1",
                    "license": blob,
                    "license_expression": "",
                    "classifiers": ["BSD License"],
                    "url": "",
                    "texts": {},
                }
            ],
        )

        assert pkg["license"] == "BSD License"
        assert not notices.LGPL_RE.search(pkg["license"])

    def test_a_short_identifier_is_kept_verbatim(self, monkeypatch):
        (pkg,) = self._run(
            monkeypatch,
            [
                {
                    "name": "numpy",
                    "version": "2.5.3",
                    "license": "BSD-3-Clause",
                    "license_expression": "",
                    "classifiers": ["BSD License"],
                    "url": "",
                    "texts": {},
                }
            ],
        )

        assert pkg["license"] == "BSD-3-Clause"

    def test_a_long_spdx_expression_survives_the_length_rule(self, monkeypatch):
        """torch declares a 99-character License-Expression.

        The rule that a long value is a licence text applies to License only.
        License-Expression is SPDX by definition, so length says nothing about
        whether it is an identifier, and discarding it loses the one
        authoritative declaration the package makes.
        """
        expression = (
            "Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND MIT"
        )
        assert len(expression) >= notices.MAX_LICENCE_ID_CHARS

        (pkg,) = self._run(
            monkeypatch,
            [
                {
                    "name": "torch",
                    "version": "2.14.0",
                    "license": "",
                    "license_expression": expression,
                    "classifiers": [],
                    "url": "",
                    "texts": {},
                }
            ],
        )

        assert pkg["license"] == expression

    def test_an_expression_wins_over_a_text_license_field(self, monkeypatch):
        (pkg,) = self._run(
            monkeypatch,
            [
                {
                    "name": "widget",
                    "version": "1.0",
                    "license": "text " * 40,
                    "license_expression": "MIT",
                    "classifiers": ["BSD License"],
                    "url": "",
                    "texts": {},
                }
            ],
        )

        assert pkg["license"] == "MIT"

    def test_a_blob_with_no_classifiers_is_undetermined_not_text(self, monkeypatch):
        (pkg,) = self._run(
            monkeypatch,
            [
                {
                    "name": "widget",
                    "version": "1.0",
                    "license": "x" * 200,
                    "license_expression": "",
                    "classifiers": [],
                    "url": "",
                    "texts": {},
                }
            ],
        )

        assert pkg["license"] == "UNDETERMINED"


# ---------------------------------------------------------------------------
# curated licences
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestCuratedLicences:
    """Human-verified licences for packages whose metadata declares none."""

    @staticmethod
    def _pkg(name, version, licence):
        return {"name": name, "version": version, "license": licence, "classifiers": [], "url": "", "texts": {}}

    def test_fills_an_undetermined_package_and_records_the_source(self):
        packages = [self._pkg("nellie", "1.0.4", "UNDETERMINED")]
        curated = {"nellie==1.0.4": {"license": "CC-BY-4.0", "source": "https://example/LICENSE"}}

        assert notices.apply_curated_licences(packages, curated) == 1
        assert packages[0]["license"] == "CC-BY-4.0"
        assert packages[0]["curated_source"] == "https://example/LICENSE"

    def test_never_overrides_a_package_that_declares_its_own(self, capsys):
        """A curated value must not be able to contradict the package itself."""
        packages = [self._pkg("nellie", "1.0.4", "MIT")]
        curated = {"nellie==1.0.4": {"license": "CC-BY-4.0", "source": "https://example/LICENSE"}}

        assert notices.apply_curated_licences(packages, curated) == 0
        assert packages[0]["license"] == "MIT"
        assert "obsolete" in capsys.readouterr().err

    def test_a_version_bump_invalidates_the_entry(self):
        """The claim was verified against one release; it does not carry forward."""
        packages = [self._pkg("nellie", "1.1.0", "UNDETERMINED")]
        curated = {"nellie==1.0.4": {"license": "CC-BY-4.0", "source": "https://example/LICENSE"}}

        assert notices.apply_curated_licences(packages, curated) == 0
        assert packages[0]["license"] == "UNDETERMINED"

    def test_matches_across_name_normalisation(self):
        packages = [self._pkg("cp_measure", "0.2.0", "UNDETERMINED")]
        curated = notices.load_curated_licences(notices.CURATED_LICENCES_PATH)

        assert notices.apply_curated_licences(packages, curated) == 1
        assert packages[0]["license"] == "MIT"

    def test_an_entry_without_a_source_is_refused(self, tmp_path):
        path = tmp_path / "curated.json"
        path.write_text(json.dumps({"widget==1.0": {"license": "MIT"}}), encoding="utf-8")

        with pytest.raises(SystemExit) as excinfo:
            notices.load_curated_licences(path)

        assert "source" in str(excinfo.value)

    def test_the_shipped_file_parses_and_every_entry_is_sourced(self):
        curated = notices.load_curated_licences(notices.CURATED_LICENCES_PATH)

        assert curated
        for key, entry in curated.items():
            assert entry["license"], key
            assert entry["source"].startswith("https://"), key


# ---------------------------------------------------------------------------
# lock anchoring (--from-lock / --check)
# ---------------------------------------------------------------------------

LOCK_HEADER = (
    "# This file was autogenerated by uv via the following command:\n"
    "#    uv pip compile pyproject.toml --python-version 3.13 --python-platform "
    "x86_64-pc-windows-msvc --index-strategy unsafe-best-match --extra gpu --extra logging\n"
)


@pytest.mark.unit
class TestLockAnchoring:
    """The notice is tied to a committed lock, and --check notices when it drifts."""

    @staticmethod
    def _lock(tmp_path, body):
        lock = tmp_path / "py313-windows.txt"
        lock.write_text(LOCK_HEADER + body, encoding="utf-8")
        return lock

    @staticmethod
    def _notice(tmp_path, lock, packages):
        pins, options = notices.read_lock(lock)
        text = notices.render(
            packages,
            channel="test",
            bfs2_version="0",
            complete=True,
            source_lock=(notices._repo_relative(lock), pins, options),
        )
        out = tmp_path / "THIRD_PARTY_NOTICES.md"
        out.write_text(text, encoding="utf-8")
        return out

    def test_read_lock_returns_pins_and_the_options_it_was_compiled_with(self, tmp_path):
        lock = self._lock(tmp_path, "numpy==2.5.3\n    # via bfs2\nPyJWT==2.15.0\n--index-url https://x\n")

        pins, options = notices.read_lock(lock)

        assert pins == {"numpy": "2.5.3", "pyjwt": "2.15.0"}
        assert options == {
            "python-version": "3.13",
            "python-platform": "x86_64-pc-windows-msvc",
            "index-strategy": "unsafe-best-match",
            "extras": "gpu, logging",
        }

    def test_read_lock_refuses_a_marked_pin(self, tmp_path):
        """A platform lock has no markers left; one means the wrong file was passed."""
        lock = self._lock(tmp_path, 'pywin32==311 ; sys_platform == "win32"\n')

        with pytest.raises(SystemExit):
            notices.read_lock(lock)

    def test_digest_ignores_order_and_name_spelling_but_not_versions(self):
        assert notices.pins_digest({"PyJWT": "2.15.0", "numpy": "2.5.3"}) == notices.pins_digest(
            {"numpy": "2.5.3", "pyjwt": "2.15.0"}
        )
        assert notices.pins_digest({"numpy": "2.5.3"}) != notices.pins_digest({"numpy": "2.5.4"})

    def test_check_passes_for_the_lock_the_notice_was_built_from(self, tmp_path):
        lock = self._lock(tmp_path, "numpy==2.5.3\n")
        notice = self._notice(tmp_path, lock, [_pkg("numpy", "2.5.3", "BSD-3-Clause")])

        assert notices.check_notice(notice, lock) == []

    def test_check_fails_when_the_compile_options_change_but_no_pin_moves(self, tmp_path):
        """The channel caption comes from the options, so they must be checked too.

        Dropping an extra that contributed no packages changes what the caption
        says the notice covers while leaving every pin where it was.
        """
        lock = self._lock(tmp_path, "numpy==2.5.3\n")
        notice = self._notice(tmp_path, lock, [_pkg("numpy", "2.5.3")])
        lock.write_text(LOCK_HEADER.replace(" --extra logging", "") + "numpy==2.5.3\n", encoding="utf-8")

        problems = "\n".join(notices.check_notice(notice, lock))

        assert "compile options have changed" in problems

    def test_check_names_every_pin_that_moved(self, tmp_path):
        lock = self._lock(tmp_path, "numpy==2.5.3\ntifffile==2026.9.20\n")
        notice = self._notice(tmp_path, lock, [_pkg("numpy", "2.5.3"), _pkg("tifffile", "2026.9.20")])
        lock.write_text(LOCK_HEADER + "numpy==2.5.4\nmcp==2.2.0\n", encoding="utf-8")

        problems = "\n".join(notices.check_notice(notice, lock))

        assert "has changed since the notice was generated" in problems
        assert "changed: numpy 2.5.3 -> 2.5.4" in problems
        assert "added:   mcp==2.2.0" in problems
        assert "removed: tifffile" in problems

    def test_check_does_not_read_bullets_inside_licence_texts_as_packages(self, tmp_path):
        """BSD texts carry "- Neither the name ..." bullets below the package list."""
        lock = self._lock(tmp_path, "numpy==2.5.3\n")
        texts = {"LICENSE.txt": "- Neither the name of the copyright holder\n- Redistributions of source"}
        notice = self._notice(tmp_path, lock, [_pkg("numpy", "2.5.3", texts=texts)])
        lock.write_text(LOCK_HEADER + "numpy==2.5.4\n", encoding="utf-8")

        problems = "\n".join(notices.check_notice(notice, lock))

        assert "removed" not in problems
        assert "Neither" not in problems

    def test_check_refuses_a_notice_that_records_no_lock(self, tmp_path):
        lock = self._lock(tmp_path, "numpy==2.5.3\n")
        notice = tmp_path / "THIRD_PARTY_NOTICES.md"
        notice.write_text(
            notices.render([_pkg("numpy", "2.5.3")], channel="c", bfs2_version="0", complete=True),
            encoding="utf-8",
        )

        (problem,) = notices.check_notice(notice, lock)

        assert "--from-lock" in problem

    def test_check_exit_code_follows_freshness(self, tmp_path, monkeypatch, capsys):
        lock = self._lock(tmp_path, "numpy==2.5.3\n")
        notice = self._notice(tmp_path, lock, [_pkg("numpy", "2.5.3")])
        argv = ["generate_third_party_notices.py", "--check", str(lock), "-o", str(notice)]
        monkeypatch.setattr(sys, "argv", argv)
        assert notices.main() == 0

        lock.write_text(LOCK_HEADER + "numpy==2.5.4\n", encoding="utf-8")
        assert notices.main() == 1
        assert "--from-lock" in capsys.readouterr().err

    def test_unpack_lock_selects_wheels_for_the_locks_platform(self, tmp_path, monkeypatch):
        seen = []

        class Result:
            returncode, stdout, stderr = 0, "", ""

        monkeypatch.setattr(notices.subprocess, "run", lambda cmd, **kw: seen.append(cmd) or Result())
        lock = self._lock(tmp_path, "numpy==2.5.3\n")
        _, options = notices.read_lock(lock)

        notices.unpack_lock(lock, tmp_path / "site", options)

        (cmd,) = seen
        joined = " ".join(cmd)
        assert "--python-platform x86_64-pc-windows-msvc" in joined
        assert "--python-version 3.13" in joined
        assert "--index-strategy unsafe-best-match" in joined
        assert "--only-binary" not in joined, "sdist-only packages must still be unpacked"
        assert "--no-deps" in cmd
        assert f"--target {tmp_path / 'site'}" in joined

    def test_unpack_lock_failure_stops_instead_of_writing_a_partial_notice(self, tmp_path, monkeypatch):
        class Result:
            returncode, stdout, stderr = 1, "", "no wheel for win_amd64"

        monkeypatch.setattr(notices.subprocess, "run", lambda cmd, **kw: Result())
        lock = self._lock(tmp_path, "numpy==2.5.3\n")

        with pytest.raises(SystemExit) as excinfo:
            notices.unpack_lock(lock, tmp_path / "site", notices.read_lock(lock)[1])

        assert "no wheel for win_amd64" in str(excinfo.value)

    def test_collect_from_env_reads_only_the_given_site_dir(self, tmp_path):
        """A target dir must not be mixed with the running interpreter's own packages."""
        dist = tmp_path / "widget-1.0.dist-info"
        (dist / "licenses").mkdir(parents=True)
        (dist / "METADATA").write_text(
            "Metadata-Version: 2.4\nName: widget\nVersion: 1.0\nLicense-Expression: MIT\n", encoding="utf-8"
        )
        (dist / "licenses" / "LICENSE").write_text("MIT License\n", encoding="utf-8")

        packages, skipped = notices.collect_from_env(sys.executable, site_dir=tmp_path)

        assert [(p["name"], p["version"], p["license"]) for p in packages] == [("widget", "1.0", "MIT")]
        assert "licenses/LICENSE" in packages[0]["texts"]
        assert skipped == []

    @pytest.mark.parametrize(("size", "kept"), [(434_792, True), (1_000_001, False)])
    def test_a_torch_sized_licence_is_kept_and_a_pathological_one_is_reported(self, tmp_path, size, kept):
        """torch +cu132's LICENSE is 434,792 bytes and must be reproduced, not dropped."""
        dist = tmp_path / "torch-2.12.1+cu132.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(
            "Metadata-Version: 2.4\nName: torch\nVersion: 2.12.1+cu132\nLicense-Expression: BSD-3-Clause\n",
            encoding="utf-8",
        )
        (dist / "LICENSE").write_text("x" * size, encoding="utf-8")

        (pkg,), skipped = notices.collect_from_env(sys.executable, site_dir=tmp_path)

        assert ("LICENSE" in pkg["texts"]) is kept
        assert bool(skipped) is not kept

    def test_pin_mismatch_names_missing_extra_and_moved_packages(self):
        """An extra or re-versioned package must not read as "missing: []"."""
        expected = {"numpy": "2.5.3", "torch": "2.12.1+cu132", "zipp": "3.23.0"}
        actual = {"numpy": "2.5.3", "torch": "2.14.0", "pyqt6": "6.11.0"}

        message = notices.describe_pin_mismatch(expected, actual)

        assert message == "missing: zipp; extra: pyqt6; version: torch 2.12.1+cu132 -> 2.14.0"
        assert notices.describe_pin_mismatch(expected, dict(expected)) == ""

    def test_lock_channel_names_platform_python_and_extras(self, tmp_path):
        lock = self._lock(tmp_path, "numpy==2.5.3\n")

        label = notices.lock_channel(lock, notices.read_lock(lock)[1])

        assert label == "locked install set, Windows x86_64, Python 3.13; extras: gpu, logging"


# ---------------------------------------------------------------------------
# requires_gpl
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestRequiresGpl:
    """Whether a declaration leaves the recipient no non-copyleft option."""

    @pytest.mark.parametrize("declared", ["GPL-3.0-only", "GPLv3", "GPL-2.0-or-later"])
    def test_a_plain_gpl_requires_gpl(self, declared):
        assert notices.requires_gpl(declared) is True

    @pytest.mark.parametrize(
        "declared",
        [
            "GPL-3.0-only OR MIT",
            "MIT OR GPL-2.0-only",
            "LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only",
            "AFL-2.1 OR GPL-2.0-or-later",
        ],
    )
    def test_a_choice_with_a_non_gpl_option_does_not(self, declared):
        """The recipient may elect the other option and owes the GPL nothing."""
        assert notices.requires_gpl(declared) is False

    def test_a_conjunction_still_requires_gpl(self):
        """AND is not a choice: both grants apply, so the GPL still binds."""
        assert notices.requires_gpl("GPL-2.0 AND MIT") is True

    @pytest.mark.parametrize("declared", ["MIT", "LGPL-3.0", "", None])
    def test_non_gpl_declarations_do_not(self, declared):
        assert notices.requires_gpl(declared) is False


@pytest.mark.unit
class TestRenderCopyleftClaims:
    """Claims the notice makes about copyleft must hold for what it lists."""

    def test_a_gpl_choice_is_not_listed_as_having_no_alternative(self):
        out = notices.render(
            [_pkg("dual", "1.0", "GPL-3.0-only OR MIT")],
            channel="c",
            bfs2_version="2.34.0",
            complete=True,
        )
        assert "## GPL-licensed components" not in out

    def test_the_lgpl_section_promises_no_pypi_source_archive(self):
        """PySide6 ships wheels only, so an unconditional archive claim is false."""
        out = notices.render(
            [_pkg("pyside6", "6.11.2", "LGPL-3.0-only OR GPL-2.0-only OR GPL-3.0-only")],
            channel="container image",
            bfs2_version="2.34.0",
            complete=True,
        )
        assert "source archives alongside the prebuilt wheels" not in out
        assert "does not claim that a source archive exists for" in out


# ---------------------------------------------------------------------------
# collect_from_resolve — environment markers
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestResolveMarkers:
    """A marked line makes the channel's contents undecided."""

    def test_a_marked_requirement_is_refused_not_counted(self, tmp_path):
        """Counting a linux-only pin in a Windows notice misreports the release."""
        req = tmp_path / "req.txt"
        req.write_text('numpy==2.5.3\nexample==1.0; sys_platform == "linux"\n', encoding="utf-8")
        cache = tmp_path / "cache.json"
        cache.write_text(json.dumps({"numpy==2.5.3": "BSD-3-Clause"}), encoding="utf-8")

        with pytest.raises(SystemExit) as excinfo:
            notices.collect_from_resolve(req, cache)

        assert "environment markers" in str(excinfo.value)

    def test_an_unmarked_resolve_is_accepted(self, tmp_path):
        req = tmp_path / "req.txt"
        req.write_text("numpy==2.5.3\n", encoding="utf-8")
        cache = tmp_path / "cache.json"
        cache.write_text(json.dumps({"numpy==2.5.3": "BSD-3-Clause"}), encoding="utf-8")

        assert len(notices.collect_from_resolve(req, cache)) == 1
