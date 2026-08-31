"""Tests for the centrosome pillow-cap rewrite (#659).

centrosome 1.3.3 declares `pillow>=7.1.0,<12`, pinning every install to a Pillow with
~25 open advisories. `[tool.uv] override-dependencies` (#658) neutralises that for every
uv-resolved path, but conda's pip section has no override mechanism, so the bound has to
come out of the wheel itself.

The rewrite must be METADATA-only: compiled extensions copied byte-for-byte, so a
repacked wheel cannot differ from upstream in behaviour.
"""

import base64
import csv
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from relax_centrosome_pillow_cap import (  # noqa: E402
    _drop_upper_bounds,
    main,
    pillow_requirement,
    relax_metadata,
    repack,
)

_METADATA = """Metadata-Version: 2.1
Name: centrosome
Version: 1.3.3
Requires-Dist: numpy>=1.18.2
Requires-Dist: pillow<12,>=7.1.0
Requires-Dist: scipy>=1.4.1

Centrosome is a library.
"""


def _record_hash(data: bytes) -> str:
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")


def _make_wheel(path: Path, metadata: str = _METADATA, payload: bytes = b"\x7fELF fake extension") -> Path:
    """A minimal wheel with a binary payload, a METADATA and a matching RECORD."""
    ext = "centrosome/_cpmorphology2.so"
    meta_name = "centrosome-1.3.3.dist-info/METADATA"
    record_name = "centrosome-1.3.3.dist-info/RECORD"
    rows = [
        [ext, _record_hash(payload), str(len(payload))],
        [meta_name, _record_hash(metadata.encode()), str(len(metadata.encode()))],
        [record_name, "", ""],
    ]
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(ext, payload)
        z.writestr(meta_name, metadata)
        z.writestr(record_name, buf.getvalue())
    return path


@pytest.mark.unit
@pytest.mark.parametrize(
    "spec,expected",
    [
        ("<12,>=7.1.0", ">=7.1.0"),
        (">=7.1.0,<12", ">=7.1.0"),
        (">=7.1.0,<12.0.0", ">=7.1.0"),
        ("<12", ""),
        ("<=12,>=7.1.0", ">=7.1.0"),
        (">=7.1.0", ">=7.1.0"),
    ],
)
def test_drop_upper_bounds_keeps_every_other_clause(spec, expected):
    """Test the specifier is rebuilt by clause, not regex-deleted.

    Deleting `<12` in place from `<12,>=7.1.0` leaves a leading comma, which is not
    something to hand to a resolver.
    """
    assert _drop_upper_bounds(spec) == expected


@pytest.mark.unit
def test_relax_metadata_produces_a_valid_requirement():
    """Test the rewritten line parses as PEP 440 and admits Pillow 12 but not 7.0."""
    packaging = pytest.importorskip("packaging.requirements")

    new_meta, old_line, new_line = relax_metadata(_METADATA)
    assert old_line == "Requires-Dist: pillow<12,>=7.1.0"
    assert new_line == "Requires-Dist: pillow>=7.1.0"
    assert new_line in new_meta and old_line not in new_meta

    req = packaging.Requirement(new_line.split(":", 1)[1].strip())
    assert req.specifier.contains("12.3.0"), "must admit the Pillow that fixes the advisories"
    assert not req.specifier.contains("7.0.0"), "the lower bound must survive"


@pytest.mark.unit
def test_relax_metadata_refuses_when_there_is_no_cap():
    """Test an already-relaxed wheel raises rather than silently rewriting nothing."""
    with pytest.raises(ValueError, match="no upper bound"):
        relax_metadata(_METADATA.replace("pillow<12,>=7.1.0", "pillow>=7.1.0"))


@pytest.mark.unit
def test_relax_metadata_refuses_a_wheel_without_pillow():
    """Test a non-centrosome wheel is reported, not quietly passed through."""
    with pytest.raises(ValueError, match="no 'Requires-Dist: pillow'"):
        relax_metadata(_METADATA.replace("Requires-Dist: pillow<12,>=7.1.0\n", ""))


@pytest.mark.unit
def test_repack_changes_only_metadata_and_record(tmp_path):
    """Test every other member is copied byte-for-byte.

    This is the safety property the whole approach rests on: nothing is recompiled, so
    a repacked wheel cannot behave differently from upstream.
    """
    src = _make_wheel(tmp_path / "in.whl")
    dst = tmp_path / "out.whl"
    repack(src, dst)

    with zipfile.ZipFile(src) as a, zipfile.ZipFile(dst) as b:
        assert set(a.namelist()) == set(b.namelist())
        differing = {n for n in a.namelist() if a.read(n) != b.read(n)}
    assert differing == {"centrosome-1.3.3.dist-info/METADATA", "centrosome-1.3.3.dist-info/RECORD"}


@pytest.mark.unit
def test_repack_updates_the_record_hash_for_the_edited_metadata(tmp_path):
    """Test RECORD stays consistent -- a stale hash makes `pip check`/installers complain."""
    src = _make_wheel(tmp_path / "in.whl")
    dst = tmp_path / "out.whl"
    repack(src, dst)

    with zipfile.ZipFile(dst) as z:
        meta = z.read("centrosome-1.3.3.dist-info/METADATA")
        rows = list(csv.reader(io.StringIO(z.read("centrosome-1.3.3.dist-info/RECORD").decode())))
    row = next(r for r in rows if r and r[0].endswith("METADATA"))
    assert row[1] == _record_hash(meta), "RECORD hash does not match the rewritten METADATA"
    assert row[2] == str(len(meta)), "RECORD size does not match the rewritten METADATA"


@pytest.mark.unit
def test_pillow_requirement_reports_the_declared_bound(tmp_path):
    """Test the --check helper reads the bound back for CI verification."""
    src = _make_wheel(tmp_path / "in.whl")
    assert pillow_requirement(src) == "Requires-Dist: pillow<12,>=7.1.0"
    dst = tmp_path / "out.whl"
    repack(src, dst)
    assert pillow_requirement(dst) == "Requires-Dist: pillow>=7.1.0"


@pytest.mark.unit
def test_check_mode_exit_codes_distinguish_capped_from_clean(tmp_path, capsys):
    """Test main(--check): non-zero on a capped wheel, zero once relaxed.

    CI relies on the exit code -- a checker that always returned 0 would let a future
    centrosome whose metadata the matcher no longer recognises slip through silently.
    """
    src = _make_wheel(tmp_path / "in.whl")
    assert main(["--check", str(src)]) == 1
    assert "CAPPED" in capsys.readouterr().err

    dst = tmp_path / "out.whl"
    assert main([str(src), str(dst)]) == 0
    assert main(["--check", str(dst)]) == 0


@pytest.mark.unit
def test_check_mode_flags_a_less_than_or_equal_cap(tmp_path):
    """Test that `<=12` is detected, not just `<12`.

    _drop_upper_bounds strips both, so a checker seeing only `<` would call such a
    wheel clean while the rewriter was still changing it.
    """
    src = _make_wheel(tmp_path / "le.whl", metadata=_METADATA.replace("pillow<12,", "pillow<=12,"))
    assert main(["--check", str(src)]) == 1


@pytest.mark.unit
def test_rewrite_requires_an_output_path(tmp_path):
    """Test the arg parser rejects a rewrite with no destination rather than guessing."""
    src = _make_wheel(tmp_path / "in.whl")
    with pytest.raises(SystemExit):
        main([str(src)])


@pytest.mark.unit
def test_duplicate_member_names_keep_their_own_payloads(tmp_path):
    """Test each member is read by ZipInfo, not by name.

    A zip may legally hold two members with the same name. `read(name)` returns the
    LAST of them for every one, so repacking by name would overwrite the first
    duplicate's payload with the second's -- silently, and in a tool whose whole
    premise is that nothing but METADATA changes.
    """
    src = tmp_path / "dup.whl"
    meta_name = "centrosome-1.3.3.dist-info/METADATA"
    with zipfile.ZipFile(src, "w") as z:
        z.writestr("centrosome/dup.txt", b"FIRST")
        z.writestr("centrosome/dup.txt", b"SECOND")
        z.writestr(meta_name, _METADATA)
        z.writestr("centrosome-1.3.3.dist-info/RECORD", "")

    dst = tmp_path / "out.whl"
    repack(src, dst)

    with zipfile.ZipFile(src) as a, zipfile.ZipFile(dst) as b:
        before = [a.read(i) for i in a.infolist() if i.filename == "centrosome/dup.txt"]
        after = [b.read(i) for i in b.infolist() if i.filename == "centrosome/dup.txt"]
    assert before == [b"FIRST", b"SECOND"], "fixture did not produce two distinct members"
    assert after == before, "a duplicate member's payload was swapped during repack"
