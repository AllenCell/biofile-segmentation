#!/usr/bin/env python3
"""Headless GitHub issue-state helper for the ``/process-datasets`` durable watcher.

The ``/process-datasets`` skill reads and writes dataset-tracking issues on the
SSO-gated ``AllenCell/lumenoid-program`` repo via the **GitHub MCP tools** — which
work inside a live Claude Code session but are absent from an unattended cron
tick on the GPU/data host. This module is the cron tier's GitHub access path: it
hits the GitHub REST API directly with a ``GITHUB_TOKEN`` (an SSO-authorized
fine-grained PAT), so ``watcher_tick.sh`` can list the queue and record outcomes
without a Claude session.

It handles GitHub *state* only — listing issues, reading their labels, adding /
removing the ``bfs-processing`` / ``bfs-done`` / ``bfs-failed`` status labels, and
posting comments. Barcode / black-reference **parsing is not duplicated here**:
compose with ``bfs2.tools.fms_barcode_filelist`` (``parse_issue``) downstream.

Usage (cron tier)::

    export GITHUB_TOKEN=<SSO-authorized PAT>
    # the processable queue (open `dataset` issues minus already-handled ones):
    python -m bfs2.tools.github_issue_state list --repo AllenCell/lumenoid-program \
        --label dataset --skip-done
    # record an outcome (swaps status label + comments):
    python -m bfs2.tools.github_issue_state record --repo AllenCell/lumenoid-program \
        --number 72 --outcome done --comment "run abc123 -> /data/project/3500008771"

The pure helpers (``label_names``, ``filter_processable``,
``plan_label_transition``) are unit-tested; the thin REST calls take an injectable
``session`` so tests never touch the network.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any
from urllib.parse import quote

API_ROOT = "https://api.github.com"

# Never wait forever on a stalled connection — an unattended cron tick must not
# hang the whole watcher on one slow GitHub request.
_TIMEOUT = 30

# The status labels the watcher owns on each dataset issue.
STATUS_LABELS = {
    "processing": "bfs-processing",
    "done": "bfs-done",
    "failed": "bfs-failed",
}
# An issue carrying any of these has already been claimed / finished / broken —
# ``--skip-done`` drops it from the queue so a tick never reprocesses it.
SKIP_LABELS = frozenset(STATUS_LABELS.values())


# ---------------------------------------------------------------------------
# Pure helpers (unit-tested; no network)
# ---------------------------------------------------------------------------


def label_names(issue: dict[str, Any]) -> set[str]:
    """The set of label names on an issue dict (GitHub REST shape)."""
    out: set[str] = set()
    for lab in issue.get("labels", []) or []:
        if isinstance(lab, str):
            out.add(lab)
        elif isinstance(lab, dict) and lab.get("name"):
            out.add(lab["name"])
    return out


def filter_processable(
    issues: list[dict[str, Any]],
    *,
    skip_labels: frozenset[str] = SKIP_LABELS,
    done_barcodes: set[str] | None = None,
    barcode_of: Any = None,
) -> list[dict[str, Any]]:
    """Drop issues already handled — by a status label or the local state file.

    ``done_barcodes`` (+ ``barcode_of(issue)->barcode``) is the secondary dedupe
    guard: an issue whose barcode is already recorded locally is skipped even if
    its labels were never written (e.g. ``state_mode=local``).
    """
    done = done_barcodes or set()
    keep: list[dict[str, Any]] = []
    for issue in issues:
        if label_names(issue) & skip_labels:
            continue
        if barcode_of is not None and done:
            try:
                bc = barcode_of(issue)
            except Exception:  # noqa: BLE001 — a parse miss just means "not yet done"
                bc = None
            if bc and bc in done:
                continue
        keep.append(issue)
    return keep


def plan_label_transition(current: set[str], outcome: str) -> tuple[list[str], list[str]]:
    """Return (labels_to_add, labels_to_remove) for a status transition.

    ``outcome`` is ``claim`` | ``done`` | ``failed``. The three status labels are
    mutually exclusive, so each transition adds one and removes the other two
    (only those actually present are removed).
    """
    targets = {
        "claim": STATUS_LABELS["processing"],
        "done": STATUS_LABELS["done"],
        "failed": STATUS_LABELS["failed"],
    }
    if outcome not in targets:
        raise ValueError(f"Unknown outcome {outcome!r}; valid: claim | done | failed.")
    add_label = targets[outcome]
    add = [] if add_label in current else [add_label]
    remove = [lab for lab in STATUS_LABELS.values() if lab != add_label and lab in current]
    return add, remove


# ---------------------------------------------------------------------------
# Thin REST layer (session-injected so tests never hit the network)
# ---------------------------------------------------------------------------


def _token(token: str | None = None) -> str:
    tok = token or os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if not tok:
        raise RuntimeError(
            "No GitHub token. Set GITHUB_TOKEN (an SSO-authorized fine-grained PAT with "
            "issues:read+write on the repo) before running the headless watcher."
        )
    return tok


def _headers(token: str | None = None) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {_token(token)}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _default_session() -> Any:
    import requests  # deferred: only the network path needs it

    return requests.Session()


def list_open_issues(
    repo: str,
    *,
    label: str = "",
    token: str | None = None,
    session: Any = None,
    per_page: int = 100,
) -> list[dict[str, Any]]:
    """List open issues on ``repo`` (optionally filtered by ``label``), paginated."""
    sess = session or _default_session()
    headers = _headers(token)
    issues: list[dict[str, Any]] = []
    page = 1
    while True:
        params = {"state": "open", "per_page": per_page, "page": page}
        if label:
            params["labels"] = label
        resp = sess.get(f"{API_ROOT}/repos/{repo}/issues", headers=headers, params=params, timeout=_TIMEOUT)
        _raise_for_status(resp, f"list issues on {repo}")
        raw = resp.json()
        # /issues also returns PRs; drop them — but page on the RAW count, since
        # GitHub counts PRs against per_page (filtering first would stop early
        # whenever a full page happens to contain a PR).
        issues.extend(i for i in raw if "pull_request" not in i)
        if len(raw) < per_page:
            break
        page += 1
    return issues


def list_issue_comments(
    repo: str,
    number: int,
    *,
    token: str | None = None,
    session: Any = None,
    per_page: int = 100,
) -> list[str]:
    """Return every comment body on an issue (paginated), oldest first."""
    sess = session or _default_session()
    headers = _headers(token)
    bodies: list[str] = []
    page = 1
    while True:
        params = {"per_page": per_page, "page": page}
        resp = sess.get(
            f"{API_ROOT}/repos/{repo}/issues/{number}/comments",
            headers=headers,
            params=params,
            timeout=_TIMEOUT,
        )
        _raise_for_status(resp, f"list comments on {repo}#{number}")
        raw = resp.json()
        bodies.extend((c.get("body") or "") for c in raw)
        if len(raw) < per_page:
            break
        page += 1
    return bodies


def issue_full_text(
    repo: str,
    issue: dict[str, Any],
    *,
    token: str | None = None,
    session: Any = None,
) -> str:
    """Issue body followed by every comment body — bead/black-ref blocks are often
    posted in a later comment (per barcode), not the opening body, so callers that
    parse those blocks must scan the whole thread, not just ``issue['body']``."""
    body = issue.get("body", "") or ""
    number = issue.get("number")
    if number is None:
        return body
    comments = list_issue_comments(repo, number, token=token, session=session)
    parts = [body, *comments]
    return "\n\n".join(p for p in parts if p.strip())


def apply_labels(
    repo: str,
    number: int,
    *,
    add: list[str] | tuple[str, ...] = (),
    remove: list[str] | tuple[str, ...] = (),
    token: str | None = None,
    session: Any = None,
) -> None:
    """Add and/or remove labels on an issue."""
    sess = session or _default_session()
    headers = _headers(token)
    if add:
        resp = sess.post(
            f"{API_ROOT}/repos/{repo}/issues/{number}/labels",
            headers=headers,
            json={"labels": list(add)},
            timeout=_TIMEOUT,
        )
        _raise_for_status(resp, f"add labels {list(add)} to {repo}#{number}")
    for lab in remove:
        resp = sess.delete(
            f"{API_ROOT}/repos/{repo}/issues/{number}/labels/{quote(lab, safe='')}",
            headers=headers,
            timeout=_TIMEOUT,
        )
        # 404 = label wasn't set; that's fine.
        if getattr(resp, "status_code", 200) not in (200, 404):
            _raise_for_status(resp, f"remove label {lab} from {repo}#{number}")


def post_comment(
    repo: str,
    number: int,
    body: str,
    *,
    token: str | None = None,
    session: Any = None,
) -> None:
    """Post a comment on an issue."""
    sess = session or _default_session()
    resp = sess.post(
        f"{API_ROOT}/repos/{repo}/issues/{number}/comments",
        headers=_headers(token),
        json={"body": body},
        timeout=_TIMEOUT,
    )
    _raise_for_status(resp, f"comment on {repo}#{number}")


def record_outcome(
    repo: str,
    number: int,
    outcome: str,
    *,
    comment: str = "",
    current_labels: set[str] | None = None,
    token: str | None = None,
    session: Any = None,
) -> None:
    """Swap the status label for ``outcome`` and (optionally) post ``comment``."""
    if current_labels is None:
        sess = session or _default_session()
        resp = sess.get(f"{API_ROOT}/repos/{repo}/issues/{number}", headers=_headers(token), timeout=_TIMEOUT)
        _raise_for_status(resp, f"read {repo}#{number}")
        current_labels = label_names(resp.json())
        session = sess
    add, remove = plan_label_transition(current_labels, outcome)
    apply_labels(repo, number, add=add, remove=remove, token=token, session=session)
    if comment:
        post_comment(repo, number, comment, token=token, session=session)


def _raise_for_status(resp: Any, what: str) -> None:
    code = getattr(resp, "status_code", 200)
    if code >= 400:
        body = ""
        try:
            body = resp.text
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError(f"GitHub API error {code} while trying to {what}: {body[:300]}")


# ---------------------------------------------------------------------------
# CLI (for watcher_tick.sh)
# ---------------------------------------------------------------------------


def _load_done_barcodes(state_file: str | None) -> set[str]:
    if not state_file:
        return set()
    try:
        with open(state_file) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return set()
    # Accept either {"3500008771": {...}} or {"processed": ["3500008771", ...]}.
    if isinstance(data, dict) and "processed" in data and isinstance(data["processed"], list):
        return {str(b) for b in data["processed"]}
    if isinstance(data, dict):
        return {str(k) for k in data}
    if isinstance(data, list):
        return {str(b) for b in data}
    return set()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pl = sub.add_parser("list", help="Print processable open issues as JSON.")
    pl.add_argument("--repo", required=True)
    pl.add_argument("--label", default="", help="Filter to this label (e.g. dataset).")
    pl.add_argument("--skip-done", action="store_true", help="Drop issues carrying a bfs-* status label.")
    pl.add_argument("--state-file", default="", help="Local processed.json (barcodes already done).")

    pr = sub.add_parser("record", help="Record an outcome (status label + comment) on an issue.")
    pr.add_argument("--repo", required=True)
    pr.add_argument("--number", type=int, required=True)
    pr.add_argument("--outcome", required=True, choices=["claim", "done", "failed"])
    pr.add_argument("--comment", default="")

    args = p.parse_args(argv)

    if args.cmd == "list":
        issues = list_open_issues(args.repo, label=args.label)
        if args.skip_done:
            done = _load_done_barcodes(args.state_file)
            barcode_of = None
            if done:
                # Lazy import: the light label-only path shouldn't pull FMS deps.
                from bfs2.tools.fms_barcode_filelist import parse_issue

                def barcode_of(issue: dict[str, Any]) -> str:
                    return parse_issue(issue.get("title", ""), issue.get("body", "") or "").barcode

            issues = filter_processable(issues, done_barcodes=done, barcode_of=barcode_of)
        slim = [
            {
                "number": i["number"],
                "title": i.get("title", ""),
                "body": i.get("body", "") or "",
                "labels": sorted(label_names(i)),
            }
            for i in issues
        ]
        print(json.dumps(slim, indent=2))
        return 0

    if args.cmd == "record":
        record_outcome(args.repo, args.number, args.outcome, comment=args.comment)
        print(f"recorded {args.outcome} on {args.repo}#{args.number}")
        return 0

    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
