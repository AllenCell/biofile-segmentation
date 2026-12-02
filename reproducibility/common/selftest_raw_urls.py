"""Self-test of raw_urls.py and move_public_urls.py: a raw source moved to a new bucket resolves everywhere.

    python3 -I reproducibility/common/selftest_raw_urls.py

Standard library only; nothing is fetched. It checks that
1. every public_url in public_data_manifest.csv resolves to itself, and a URL the manifest does not know is
   returned unchanged;
2. after move_public_urls.py moves one source (on a copy of the manifest), its old URL and its new URL both resolve
   to the new one, ${RAW:<source_id>} gives the new one, the move is idempotent, and every other row is unchanged;
3. beaker_run.rewrite maps a file-list cell that names the old URL to the new URL, and to its upload when the plan
   streams that URL;
4. regen.py's route files expand: each ${RAW:...} they use names a source with a public URL.
"""

import csv
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import raw_urls  # noqa: E402

FAIL = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAIL.append(what)


def main() -> int:
    rows = list(csv.DictReader(raw_urls.MANIFEST.open(encoding="utf-8", newline="")))
    public = [r for r in rows if r["public_url"].startswith("https://")]
    check(all(raw_urls.current(r["public_url"]) == r["public_url"] for r in public), "1: public URLs map to themselves")
    check(raw_urls.current("https://example.org/x.nd2") == "https://example.org/x.nd2", "1: unknown URL unchanged")
    check(raw_urls.current("F:\\x\\y.tif") == "F:\\x\\y.tif", "1: a path is not a URL")
    s3 = [
        r
        for r in public
        if r["public_url"].startswith("https://s3.us-west-2.amazonaws.com/production.files.allencell.org/")
    ]
    spelled = (
        "s3://production.files.allencell.org/" + s3[0]["public_url"].split("production.files.allencell.org/", 1)[1]
    )
    check(raw_urls.current(spelled) == s3[0]["public_url"], "1: the s3:// spelling of an FMS URL resolves")

    src = public[0]
    new = "https://new-public-bucket.example.org/" + src["public_url"].rsplit("/", 1)[-1]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        copy = d / "public_data_manifest.csv"
        copy.write_bytes(raw_urls.MANIFEST.read_bytes())
        moves = d / "moves.tsv"
        moves.write_text(f"source_id\tnew_url\n{src['source_id']}\t{new}\n", encoding="utf-8")
        script = (HERE / "move_public_urls.py").read_text(encoding="utf-8")
        mover = d / "move_public_urls.py"
        (d / "raw_urls.py").write_bytes((HERE / "raw_urls.py").read_bytes())  # move_public_urls imports it
        mover.write_text(
            script.replace("Path(__file__).resolve().parents[1] / ", f"Path({str(d)!r}) / "), encoding="utf-8"
        )
        for _ in range(2):  # the second run must change nothing
            subprocess.run([sys.executable, "-I", str(mover), str(moves)], check=True, capture_output=True)
        raw_urls._rows.cache_clear()
        check(raw_urls.current(src["public_url"], copy) == new, "2: the old URL resolves to the new one")
        check(raw_urls.current(new, copy) == new, "2: the new URL resolves to itself")
        check(raw_urls.url_for(src["source_id"], copy) == new, "2: ${RAW:id} is the new URL")
        after = list(csv.DictReader(copy.open(encoding="utf-8", newline="")))
        moved = [r for r in after if r["source_id"] == src["source_id"]][0]
        check(moved["previous_urls"] == src["public_url"], "2: the old URL is kept once in previous_urls")
        same = all(
            {k: v for k, v in a.items() if k != "previous_urls"} == b
            for a, b in zip(after, rows, strict=True)
            if a["source_id"] != src["source_id"]
        )
        check(same and len(after) == len(rows), "2: every other row is unchanged")

        # 3: beaker_run.rewrite on the moved manifest
        os.environ.setdefault("BFS_REPRO_VAST_MOUNT", str(d / "mount"))
        import beaker_run  # noqa: E402

        orig, cur = raw_urls.MANIFEST, raw_urls.current.__defaults__
        raw_urls.MANIFEST = copy
        raw_urls._rows.cache_clear()
        try:
            raw_urls.current.__defaults__ = (copy,)
            check(beaker_run.rewrite(src["public_url"], [], []) == new, "3: a file-list cell's old URL -> new URL")
            mapping = [(new, "/data/run/inputs/" + new.rsplit("/", 1)[-1])]
            check(beaker_run.rewrite(src["public_url"], mapping, []) == mapping[0][1], "3: -> its streamed upload")
        finally:
            raw_urls.current.__defaults__ = cur
            raw_urls.MANIFEST = orig
            raw_urls._rows.cache_clear()

    used = set()
    for f in (HERE.parent / "regen/routes").glob("*.yaml"):
        used |= set(re.findall(r"\$\{RAW:([^}]+)\}", f.read_text(encoding="utf-8")))
    bad = []
    for sid in sorted(used):
        try:
            raw_urls.url_for(sid)
        except KeyError as e:
            bad.append(str(e))
    check(used and not bad, f"4: the {len(used)} ${{RAW:...}} names in the route files have public URLs {bad}")
    print("PASS" if not FAIL else f"FAIL ({len(FAIL)})")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
