#!/usr/bin/env python3
"""Refuse conventional-commit breaking-change markers so releases stay on major 2.

release-please's default versioning strategy bumps the MAJOR version whenever any
commit it parses is breaking, and it treats a commit as breaking in two ways: a
``!`` before the colon in the header (``feat(installer)!: ...``), or a
``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` token anywhere in the body or footer.
Either one takes 2.x.y straight to 3.0.0.

That is how PR #718 turned the pending release PR into ``chore(main): release
3.0.0``. BFS2 stays on major 2, so this check fails a PR carrying either marker in
its title or in any of its commits. Describe the removal in prose instead, and
prefer ``feat`` (minor) or ``fix`` (patch).
"""

from __future__ import annotations

import argparse
import json
import re
import sys

# ``type(scope)!:`` — the ``!`` must sit immediately before the colon, which is
# the only position the conventional-commits parser reads as a breaking marker.
HEADER_BANG_RE = re.compile(r"^[a-zA-Z]+(\([^)]*\))?!:")

# ``BREAKING CHANGE:`` / ``BREAKING-CHANGE:`` / ``BREAKING CHANGE #123``, at the
# start of a line. The parser honours it in the body as well as the footer.
BREAKING_TOKEN_RE = re.compile(r"^BREAKING[ -]CHANGE\s*[:#]")


def find_breaking_markers(message: str) -> list[str]:
    """Return human-readable reasons ``message`` would read as breaking.

    Empty list means release-please would not bump the major version for it.
    """
    reasons: list[str] = []
    header = message.lstrip().splitlines()[0] if message.strip() else ""
    if HEADER_BANG_RE.match(header):
        reasons.append(f"`!` breaking marker in the header: {header!r}")
    for line in message.splitlines():
        if BREAKING_TOKEN_RE.match(line):
            reasons.append(f"`BREAKING CHANGE` footer: {line.strip()!r}")
    return reasons


def iter_commit_messages(payload: object) -> list[str]:
    """Pull commit messages out of whatever shape the commits JSON arrived in.

    ``gh api --paginate --slurp`` merges the page *responses* into an array, so the
    result is a list of pages, each a list of commit objects — not the flat list the
    name suggests. Handle both, plus a bare list of message strings, so the checker
    does not depend on that detail.
    """
    messages: list[str] = []
    if isinstance(payload, str):
        messages.append(payload)
    elif isinstance(payload, list):
        for entry in payload:
            messages.extend(iter_commit_messages(entry))
    elif isinstance(payload, dict):
        commit = payload.get("commit")
        if isinstance(commit, dict) and isinstance(commit.get("message"), str):
            messages.append(commit["message"])
        elif isinstance(payload.get("message"), str):
            messages.append(payload["message"])
    return messages


def check_messages(title: str, commit_messages: list[str]) -> list[str]:
    """Return one violation line per offending PR title or commit message."""
    violations = [f"PR title: {reason}" for reason in find_breaking_markers(title)]
    for message in commit_messages:
        sha_hint = message.strip().splitlines()[0] if message.strip() else "<empty>"
        violations.extend(f"commit {sha_hint!r}: {reason}" for reason in find_breaking_markers(message))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--title", default="", help="Pull request title.")
    parser.add_argument(
        "--commits-json",
        default="",
        help="Path to a JSON file: either a list of commit-message strings, or the "
        "GitHub API's list of commit objects with a .commit.message field.",
    )
    args = parser.parse_args(argv)

    messages: list[str] = []
    if args.commits_json:
        with open(args.commits_json, encoding="utf-8") as handle:
            messages = iter_commit_messages(json.load(handle))
        if not messages:
            print(
                f"No commit messages found in {args.commits_json}. Refusing to pass "
                "on an empty read — the guard would be vacuous."
            )
            return 1

    violations = check_messages(args.title, messages)
    if not violations:
        print("OK: no breaking-change markers. release-please will stay on major 2.")
        return 0

    print("Breaking-change marker(s) found — release-please would cut a 3.0.0:\n")
    for violation in violations:
        print(f"  - {violation}")
    print(
        "\nBFS2 stays on major version 2. Remove the `!` from the header and any\n"
        "`BREAKING CHANGE:` footer, and describe the removal in prose instead.\n"
        "Use `feat` for a minor bump or `fix` for a patch bump.\n"
        "\nNote: with squash merges the commit messages land in the merge commit\n"
        "body, so a `BREAKING CHANGE:` footer in any commit reaches release-please\n"
        "even when the PR title is clean."
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
