"""Channel-token parsing for BFS2 filenames.

BFS2 filenames embed the plate well *before* the channel token::

    049_3500008817_20260622_C11_49_S0_C0_T0001.tif
                            ^^^^          ^^
                            well C11      channel 0

A plain ``_C(\\d+)_`` search returns the first match, which for row-C wells
(``C1``-``C12``) is the **well**, not the channel. That silently mis-assigns
channels for one twelfth of every plate. Use these helpers instead of an
ad-hoc regex so the distinction is made in exactly one place.

Two rules separate the two tokens:

* A channel token is followed by ``_T<tp>``, a non-digit (``_masks``), a dot,
  or the end of the stem. A well token is followed by ``_<sequence-number>``,
  i.e. an underscore then digits — so the lookahead rejects it outright.
* When both still match, the **last** one wins, since the channel token always
  trails the well in BFS2 naming.
"""

from __future__ import annotations

import re

# ``(?:^|[_-])`` accepts ``_C0``, ``-C0`` (black-reference names) and a leading ``C0``.
# The lookahead rejects well tokens (``_C11_49``) while accepting channel
# tokens (``_C0_T0001``, ``_C0_masks``, ``_C0_BR``, ``_C0.tif``, trailing ``_C0``).
CHANNEL_TOKEN_RE = re.compile(r"(?:^|[_-])C(\d+)(?=_T\d|[_-](?!\d)|\.|$)", re.IGNORECASE)

# Equivalent for APIs that take a regex *string* and call ``search().group(1)``
# (e.g. the OME-Zarr converter's ``channel_regex``). Derived from the pattern
# above rather than rewritten, so the two can never drift apart; the greedy
# ``.*`` prefix makes the last channel token win.
CHANNEL_REGEX_LAST = r"(?i).*" + CHANNEL_TOKEN_RE.pattern

# Precompiled, for callers that hand a pattern to a generic ``.search()`` scanner.
CHANNEL_REGEX_LAST_RE = re.compile(CHANNEL_REGEX_LAST)


def parse_channel_index(name: str) -> int | None:
    """Return the channel index encoded in a BFS2 filename, or None.

    Parameters
    ----------
    name : str
        Filename or stem (e.g. ``"exp_C11_49_S0_C0_T0001.tif"``).

    Returns
    -------
    int or None
        Channel index, or None when the name carries no channel token.

    Examples
    --------
    >>> parse_channel_index("049_3500008817_20260622_C11_49_S0_C0_T0001.tif")
    0
    >>> parse_channel_index("049_3500008817_20260622_C11_49_S0_T0001.tif") is None
    True
    """
    m = find_channel_token(name)
    return int(m.group(1)) if m else None


def find_channel_token(name: str) -> re.Match[str] | None:
    """Return the match for the **last** channel token in ``name``, or None.

    Use this instead of ``CHANNEL_TOKEN_RE.search`` — ``search`` returns the
    *first* match, which differs whenever a name carries more than one token
    (``exp_C2_S0_C0_T0001.tif``). Callers that need the token's position or its
    original spelling (zero-padded ``C01``) must use the match rather than
    rebuilding a token from the parsed integer.
    """
    matches = list(CHANNEL_TOKEN_RE.finditer(name))
    return matches[-1] if matches else None


def has_channel_token(name: str) -> bool:
    """Return True when ``name`` carries a channel token (well names excluded)."""
    return find_channel_token(name) is not None


def replace_channel_index(name: str, channel_index: int) -> str:
    """Rewrite the channel token's index, leaving the well name untouched.

    Returns ``name`` unchanged when it carries no channel token.
    """
    m = find_channel_token(name)
    if m is None:
        return name
    return f"{name[: m.start(1)]}{channel_index}{name[m.end(1) :]}"
