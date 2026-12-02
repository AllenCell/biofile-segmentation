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
