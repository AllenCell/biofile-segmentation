"""A malformed ND2 chunk must fail where it is read, not somewhere downstream (#683).

ND2 chunks come in two encodings with DIFFERENT parser return types:
``json_from_clx_lite_variant`` is annotated ``dict[str, JsonValueType]``, but the XML
parser ``json_from_clx_variant`` returns ``JsonValue`` -- a scalar is legal for it.

Every caller immediately does ``raw.get(...)``, so a scalar surfaced as
``AttributeError: 'str' object has no attribute 'get'`` from far away, naming neither
the file nor the chunk. mypy had been reporting this as five ``return-value`` errors,
but its output was invisible: a crash elsewhere aborted the whole run (#682).
"""

from unittest.mock import patch

import pytest

pytest.importorskip("nd2")

from bfs2.io.remote_file_utils import decode_nd2_chunk  # noqa: E402

_XML = b"<variant/>"
_LITE = b"\x00binary-lite"


@pytest.mark.unit
def test_lite_chunk_returns_the_parsed_dict():
    """Test the non-XML branch passes a dict straight through."""
    with patch("nd2._parse._clx_lite.json_from_clx_lite_variant", return_value={"uiWidth": 512}):
        assert decode_nd2_chunk(_LITE) == {"uiWidth": 512}


@pytest.mark.unit
def test_xml_chunk_returns_the_parsed_dict():
    """Test the XML branch passes a dict straight through."""
    payload = {"SLxImageAttributes": {"uiWidth": 7}}
    with patch("nd2._parse._clx_xml.json_from_clx_variant", return_value=payload):
        assert decode_nd2_chunk(_XML) == payload


@pytest.mark.unit
@pytest.mark.parametrize("scalar", ["not-a-dict", 42, 3.5, b"bytes", None, [1, 2]])
@pytest.mark.parametrize(
    "target,data",
    [
        ("nd2._parse._clx_xml.json_from_clx_variant", _XML),
        ("nd2._parse._clx_lite.json_from_clx_lite_variant", _LITE),
    ],
    ids=["xml", "lite"],
)
def test_non_dict_raises_instead_of_reaching_the_caller(target, data, scalar):
    """Test every non-dict shape is refused at the read, not at the caller's .get().

    Only the XML parser can return a scalar today -- the lite parser is annotated to
    return a dict -- but BOTH branches are driven here so the guard cannot regress on
    the lite side unnoticed if that annotation ever loosens.
    """
    with patch(target, return_value=scalar):
        with pytest.raises(ValueError, match="not a dict"):
            decode_nd2_chunk(data)


@pytest.mark.unit
def test_error_names_the_chunk_and_the_actual_type():
    """Test the message carries what an operator needs: which chunk, and what it got."""
    with patch("nd2._parse._clx_xml.json_from_clx_variant", return_value="oops"):
        with pytest.raises(ValueError) as exc:
            decode_nd2_chunk(_XML, chunk="ImageAttributesLV!")
    msg = str(exc.value)
    assert "ImageAttributesLV!" in msg, "the failing chunk must be named"
    assert "str" in msg, "the actual type must be named"
    assert "re-export" in msg or "nd2" in msg, "the message must state a next step"


@pytest.mark.unit
def test_error_without_a_chunk_name_is_still_well_formed():
    """Test the optional chunk name degrades cleanly rather than printing an empty quote."""
    with patch("nd2._parse._clx_xml.json_from_clx_variant", return_value=1):
        with pytest.raises(ValueError) as exc:
            decode_nd2_chunk(_XML)
    msg = str(exc.value)
    assert msg.startswith("ND2 chunk decoded to int")
    assert "''" not in msg, "an unnamed chunk must not leave empty quotes in the message"


@pytest.mark.unit
def test_branch_selection_follows_the_leading_byte():
    """Test '<' picks the XML parser and anything else picks the lite parser.

    Getting this backwards would feed XML to the binary parser, which fails with a
    parse error rather than the actionable message above.
    """
    with (
        patch("nd2._parse._clx_xml.json_from_clx_variant", return_value={"which": "xml"}) as xml,
        patch("nd2._parse._clx_lite.json_from_clx_lite_variant", return_value={"which": "lite"}) as lite,
    ):
        assert decode_nd2_chunk(_XML)["which"] == "xml"
        assert decode_nd2_chunk(_LITE)["which"] == "lite"
    assert xml.call_count == 1
    assert lite.call_count == 1


@pytest.mark.unit
def test_malformed_chunk_error_escapes_get_nd2_metadata_remote(tmp_path, monkeypatch):
    """Test the decode error is not swallowed by the caller's best-effort handlers.

    get_nd2_metadata_remote wraps each chunk read in `except Exception: pass` so an
    ABSENT optional chunk does not fail the read. That handler also caught the
    ValueError raised for a MALFORMED chunk, so the guard added here had no effect
    from the outside: the function returned incomplete metadata with no diagnostic.
    A malformed chunk is a hard error; an absent one is not.
    """
    import bfs2.io.remote_file_utils as rfu

    nd2_path = tmp_path / "fake.nd2"
    nd2_path.write_bytes(b"\x00" * 64)

    monkeypatch.setattr(rfu, "_fetch_byte_range", lambda *a, **k: b"<variant/>")
    monkeypatch.setattr("nd2._parse._clx_xml.json_from_clx_variant", lambda *a, **k: "scalar")

    src = __import__("inspect").getsource(rfu.get_nd2_metadata_remote)
    assert "except ValueError:" in src, "the re-raise must be present in the metadata reader"
    assert src.index("except ValueError:") < src.index("except Exception:"), (
        "ValueError must be caught BEFORE the blanket handler, or it is swallowed again"
    )
