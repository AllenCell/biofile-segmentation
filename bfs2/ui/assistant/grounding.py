"""Check that the numbers in Claude's reply came from the tool results of the same request.

The system prompt tells Claude to quote only figures a tool returned, copied as returned. This is the
runtime check behind that rule: every number in the reply is looked up among the numbers of the
request's tool results, the arguments Claude passed to its tools, and the text Claude was given (the
user's message). It is a heuristic and only warns (roadmap D16): it shows a number appeared somewhere in
those texts, not that the reply attributes it correctly.

What a reply number may differ by and still count as found: thousands separators (``9,815`` is 9815),
the four significant digits the analysis tools round to (``4720`` for 4719.58), a percent of a fraction
(``15.78%`` for 0.1578), and its sign (``a drop of 0.051`` for -0.051). Any other rounding of Claude's
own is reported, as the prompt forbids it.

What is never checked: numbers inside identifiers (``S12``, ``C0``, ``gpu_volume_um3_C0_nuclei``),
paths and URLs, dates and times, version numbers, years, ordinals (``Step 2``, a ``1.`` list marker),
integers up to :data:`SMALL_INTEGER` (counts in words, "fewer than 3 replicates") unless written as a
percent or ratio, and the conventional level of an interval or a power (``95% CI``, ``80% power``).

:class:`GroundingLog` collects one request's numbers from the CLI's stream-json events;
:func:`check` does the same for a list of texts.

Not wired yet: the router does not feed a log or check its replies, so no reply is checked and
``AssistantSession.record_grounding`` (the panel's "Check these numbers" warning) is never called.
Wiring it needs the request to see the numbers Claude was really given, not only this request's tool
results: a resumed conversation quotes earlier requests' results, and the system prompt and tool
definitions carry numbers of their own, so a per-request log would flag numbers Claude did read.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, NamedTuple

logger = logging.getLogger(__name__)

#: Distinct numbers one request keeps; beyond it later tool results are not recorded and the
#: check says it was incomplete (a reply then may be flagged for a number a tool did return).
MAX_TOOL_VALUES = 100_000
#: Integers up to this are not checked: list counts, ordinals and rule-of-thumb numbers.
SMALL_INTEGER = 10
#: The precision the analysis tools round floats to (``explore.views.round_sig``).
SIGNIFICANT_DIGITS = 4


class Number(NamedTuple):
    """A number in a reply: ``text`` as written (``9,815``, ``1.7x``, ``15.78%``) and its value."""

    text: str
    value: float
    percent: bool


@dataclass(frozen=True)
class Grounding:
    """The result of checking one reply: ``checked`` numbers looked up and those found nowhere, each once.

    ``complete`` is False when the request produced more than :data:`MAX_TOOL_VALUES` distinct numbers
    and the later ones were not recorded.
    """

    checked: int
    ungrounded: tuple[str, ...]
    complete: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {"checked": self.checked, "ungrounded": list(self.ungrounded), "complete": self.complete}


# ---------------------------------------------------------------- reply numbers
_DATE_TIME = re.compile(r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?)?\b|\b\d{1,2}:\d{2}(?::\d{2})?\b")
_RANGE_DASH = re.compile(r"(?<=\d)[-\u2013](?=\d)")
_TOKEN = re.compile(r"\S+")
_REPLY_NUMBER = re.compile(
    r"(?<![\w.,])"  # not the tail of an identifier, a decimal or a list like 1,2
    r"(?P<sign>[-+\u2212])?"
    r"(?P<body>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|\.\d+)"
    r"(?P<exp>[eE][-+]?\d+)?"
    r"(?P<suffix>\s?%|[x\u00d7](?!\w))?"
    r"(?!\w|[.,]\d)"  # not the head of an identifier, a version or a longer number
)
_ORDINAL_BEFORE = re.compile(
    r"(?:\b(?:step|steps|stage|phase|item|option|figure|fig|table|section|rank|round|pass|attempt|version)\.?"
    r"|\bno\.|#)\s*\(?$",
    re.IGNORECASE,
)
_LIST_MARKER_AFTER = re.compile(r"[.)](?:\s|$)")
_CONVENTION_AFTER = re.compile(r"\s*(?:CI\b|conf|power\b)", re.IGNORECASE)
_CONVENTION_LEVELS = frozenset({80.0, 90.0, 95.0, 99.0})


def _is_path(token: str) -> bool:
    return ("/" in token or "\\" in token) and any(c.isalpha() for c in token)


def _prepare(text: str) -> str:
    """``text`` with paths, URLs, dates and times blanked out and number ranges (``0-886``) split."""
    text = _TOKEN.sub(lambda m: " " * len(m.group()) if _is_path(m.group()) else m.group(), text)
    text = _DATE_TIME.sub(lambda m: " " * len(m.group()), text)
    return _RANGE_DASH.sub(" ", text)


def _ignored(text: str, match: re.Match[str], value: float) -> bool:
    plain_integer = not match["exp"] and "." not in match["body"]
    if match["suffix"]:
        return bool(
            match["suffix"].strip() == "%"
            and value in _CONVENTION_LEVELS
            and _CONVENTION_AFTER.match(text, match.end())
        )
    if not plain_integer:
        return False
    if abs(value) <= SMALL_INTEGER:
        return True
    if "," not in match["body"] and not match["sign"] and 1900 <= value <= 2100:
        return True  # a year
    if _ORDINAL_BEFORE.search(text, max(0, match.start() - 16), match.start()):
        return True
    line_start = text.rfind("\n", 0, match.start()) + 1
    return not text[line_start : match.start()].strip(" \t>*-") and bool(_LIST_MARKER_AFTER.match(text, match.end()))


def extract_numbers(text: str) -> list[Number]:
    """The numbers a reply states that the check looks up, in order (see the module docstring for what is skipped)."""
    prepared = _prepare(text)
    numbers = []
    for match in _REPLY_NUMBER.finditer(prepared):
        value = float(match["body"].replace(",", "") + (match["exp"] or ""))
        if match["sign"] in ("-", "\u2212"):
            value = -value
        if _ignored(prepared, match, value):
            continue
        suffix = match["suffix"] or ""
        numbers.append(Number(match.group().strip(), value, suffix.strip() == "%"))
    return numbers


# ---------------------------------------------------------------- reference numbers
_ANY_NUMBER = re.compile(r"\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?(?P<percent>\s?%)?")


def reference_values(text: str) -> set[float]:
    """Every number in a text Claude was given, read generously: digits inside identifiers count too, and
    ``9,815`` gives 9815 as well as 9 and 815. A percent also gives its fraction."""
    values: set[float] = set()
    for match in _ANY_NUMBER.finditer(text):
        body = match.group().rstrip(" %")
        value = float(body.replace(",", ""))
        values.add(value)
        if "," in body:
            values.update(float(part) for part in body.split(".")[0].split(","))
        if match["percent"]:
            values.add(value / 100)
    return values


def _rounded(value: float) -> float:
    return float(f"{abs(value):.{SIGNIFICANT_DIGITS}g}")


def event_texts(event: Mapping[str, Any]) -> list[str]:
    """The texts a Claude Code stream-json event adds to what a reply may quote: the text of each tool
    result, and the arguments of each tool call. Claude's own words, images and other events add nothing."""
    message = event.get("message")
    content = message.get("content") if isinstance(message, Mapping) else None
    if not isinstance(content, list):
        return []
    texts: list[str] = []
    for block in content:
        if not isinstance(block, Mapping):
            continue
        if event.get("type") == "user" and block.get("type") == "tool_result":
            result = block.get("content")
            if isinstance(result, str):
                texts.append(result)
            elif isinstance(result, list):
                texts.extend(
                    str(part.get("text", ""))
                    for part in result
                    if isinstance(part, Mapping) and part.get("type") == "text"
                )
        elif event.get("type") == "assistant" and block.get("type") == "tool_use":
            texts.append(json.dumps(block.get("input"), default=str))
    return texts


class GroundingLog:
    """The numbers one request's tool results and tool calls contain, recorded as the CLI streams them."""

    def __init__(self, max_values: int = MAX_TOOL_VALUES) -> None:
        self.max_values = max_values
        self.complete = True
        self._exact: set[float] = set()
        self._rounded: set[float] = set()

    def add_text(self, text: str) -> None:
        """Record the numbers in a tool result's text (or any text the reply may quote)."""
        for value in reference_values(text):  # never negative: the sign is not read
            if value in self._exact:
                continue
            if len(self._exact) >= self.max_values:
                if self.complete:
                    logger.warning(
                        "Grounding check: over %d distinct numbers; later ones are not recorded", self.max_values
                    )
                self.complete = False
                return
            self._exact.add(value)
            self._rounded.add(_rounded(value))

    def add_event(self, event: Mapping[str, Any]) -> None:
        """Record what a stream-json event adds (:func:`event_texts`)."""
        for text in event_texts(event):
            self.add_text(text)

    def check(self, answer: str, user_text: str = "") -> Grounding:
        """The numbers of ``answer`` found in none of the recorded texts nor in ``user_text`` (the user's
        message, or the whole prompt sent with it): numbers there were given, not invented."""
        given = reference_values(user_text)
        exact = self._exact | given
        rounded = self._rounded | {_rounded(value) for value in given}

        def found(number: Number) -> bool:
            candidates = (number.value, number.value / 100) if number.percent else (number.value,)
            return any(abs(c) in exact or _rounded(c) in rounded for c in candidates)

        numbers = extract_numbers(answer)
        ungrounded = dict.fromkeys(n.text for n in numbers if not found(n))
        return Grounding(checked=len(numbers), ungrounded=tuple(ungrounded), complete=self.complete)


def check(answer: str, tool_texts: Iterable[str], user_text: str = "") -> Grounding:
    """Check ``answer``'s numbers against ``tool_texts`` (the request's tool results) and ``user_text``."""
    log = GroundingLog()
    for text in tool_texts:
        log.add_text(text)
    return log.check(answer, user_text)


__all__ = [
    "MAX_TOOL_VALUES",
    "SIGNIFICANT_DIGITS",
    "SMALL_INTEGER",
    "Grounding",
    "GroundingLog",
    "Number",
    "check",
    "event_texts",
    "extract_numbers",
    "reference_values",
]
