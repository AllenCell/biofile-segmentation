#!/usr/bin/env python3
"""Compose the personal-side PR body from an AllenCell PR's metadata.

Reverse of `build_allencell_pr_body.py`. Used by the reverse-sync workflows
(pull-pr-from-allencell.yml, batch-pull-prs-from-allencell.yml) to mirror
an AllenCell PR onto personal with full conversation fidelity.

Usage:
    build_personal_pr_body.py PR_JSON COMMENTS_JSON REVIEW_COMMENTS_JSON REVIEWS_JSON OUT_PREFIX

Reads four JSON files and writes one or more markdown chunks to disk under
OUT_PREFIX. The first chunk (OUT_PREFIX.md) is the personal PR body; any
additional chunks (OUT_PREFIX-cont-001.md, -002.md, ...) are continuation
files the workflow posts as PR comments on the same personal PR.

Writes the comma-separated list of continuation file paths to stdout
(empty string if no overflow).
"""

import json
import sys
from pathlib import Path

CHUNK_LIMIT = 64000


def load(path: str):
    text = Path(path).read_text().strip()
    if not text:
        return []
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]


def build_sections(pr, comments, review_comments, reviews) -> list[str]:
    """Return the body as a list of sections separated by '---'."""
    author = pr.get("author") or {}
    author_login = author.get("login", "unknown")
    merge_commit = (pr.get("mergeCommit") or {}).get("oid", "unknown")
    labels = pr.get("labels") or []
    head_ref = pr.get("headRefName", "unknown")

    sections: list[str] = []

    header = [
        "## Synced from AllenCell mirror PR",
        "",
        f"- **Source PR:** {pr.get('url', 'unknown')}",
        f"- **Original author:** @{author_login}",
        f"- **Merged at:** {pr.get('mergedAt', 'unknown')}",
        f"- **Merge commit:** `{merge_commit}`",
        f"- **AllenCell head branch:** `{head_ref}`",
    ]
    if labels:
        header.append("- **Labels (AllenCell):** " + ", ".join(f"`{l.get('name')}`" for l in labels))
    sections.append("\n".join(header))

    description = [
        "## Original PR description",
        "",
        pr.get("body") or "_(no description on the original PR)_",
    ]
    sections.append("\n".join(description))

    if reviews:
        reviews_block = ["## Reviews on AllenCell PR", ""]
        for r in reviews:
            state = r.get("state", "?")
            login = (r.get("user") or {}).get("login", "?")
            submitted = r.get("submitted_at", "")
            body = r.get("body") or "_(no review body)_"
            reviews_block.append(f"### {state} — @{login} ({submitted})")
            reviews_block.append("")
            reviews_block.append(body)
            reviews_block.append("")
        sections.append("\n".join(reviews_block).rstrip())

    if review_comments:
        rc_block = ["## Inline review comments", ""]
        for c in review_comments:
            login = (c.get("user") or {}).get("login", "?")
            path = c.get("path", "?")
            line = c.get("line") or c.get("original_line") or "?"
            body = c.get("body") or ""
            rc_block.append(f"**`{path}` L{line}** — @{login}:")
            rc_block.append("")
            for ln in body.splitlines() or [""]:
                rc_block.append(f"> {ln}")
            rc_block.append("")
        sections.append("\n".join(rc_block).rstrip())

    if comments:
        conv_block = ["## Conversation", ""]
        for c in comments:
            login = (c.get("user") or {}).get("login", "?")
            created = c.get("created_at", "")
            body = c.get("body") or ""
            conv_block.append(f"**@{login}** ({created}):")
            conv_block.append("")
            conv_block.append(body)
            conv_block.append("")
        sections.append("\n".join(conv_block).rstrip())

    return sections


def chunk_sections(sections: list[str], limit: int) -> list[str]:
    """Pack sections into chunks no larger than `limit` chars each."""
    sep = "\n\n---\n\n"
    chunks: list[str] = []
    current = ""
    for section in sections:
        candidate = current + (sep if current else "") + section
        if len(candidate) <= limit:
            current = candidate
            continue
        if current:
            chunks.append(current)
            current = ""
        if len(section) <= limit:
            current = section
            continue
        lines = section.splitlines(keepends=True)
        buf = ""
        for ln in lines:
            if len(buf) + len(ln) > limit:
                if buf:
                    chunks.append(buf.rstrip())
                    buf = ""
                # A single line longer than the limit (rare — would need
                # one comment > 64KB). Hard-slice it into limit-sized
                # substrings so we never emit an oversized chunk.
                while len(ln) > limit:
                    chunks.append(ln[:limit].rstrip())
                    ln = ln[limit:]
            buf += ln
        if buf:
            current = buf.rstrip()
    if current:
        chunks.append(current)
    return chunks


def main() -> int:
    pr_path, comments_path, rc_path, reviews_path, out_prefix = sys.argv[1:6]
    pr = load(pr_path)
    comments = load(comments_path) or []
    review_comments = load(rc_path) or []
    reviews = load(reviews_path) or []

    sections = build_sections(pr, comments, review_comments, reviews)
    chunks = chunk_sections(sections, CHUNK_LIMIT)

    if not chunks:
        chunks = ["_(no content)_"]

    body_path = Path(out_prefix + ".md")
    body_path.write_text(chunks[0])

    continuation_paths: list[Path] = []
    for i, chunk in enumerate(chunks[1:], start=1):
        cont = Path(f"{out_prefix}-cont-{i:03d}.md")
        cont.write_text(f"_(continuation {i}/{len(chunks) - 1} of synced AllenCell-PR conversation)_\n\n" + chunk)
        continuation_paths.append(cont)

    sys.stdout.write(",".join(str(p) for p in continuation_paths))
    return 0


if __name__ == "__main__":
    sys.exit(main())
