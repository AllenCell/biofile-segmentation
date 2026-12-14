"""Self-test of raw_urls.py and move_public_urls.py: a raw source moved to a new bucket resolves everywhere.

    python3 -I reproducibility/common/selftest_raw_urls.py

Standard library only; nothing is fetched. It checks that
1. every public_url in public_data_manifest.csv resolves to itself, and a URL the manifest does not know is
   returned unchanged;
2. after move_public_urls.py moves one source (on a copy of the manifest), its old URL and its new URL both resolve
   to the new one, ${RAW:<source_id>} gives the new one, the move is idempotent, every other row is unchanged, and
   raw_data_manifest.csv's rows of that source follow (check_manifests.py requires the two public_urls to agree);
   further moves.tsv columns set those cells of the moved row (and raw_data_manifest.csv's copy of public_url_check
   follows), and a column the manifest does not have, or one the move itself owns, is refused, also when a second
   header row follows it (a moves.tsv has one header);
3. beaker_run.rewrite maps a file-list cell that names the old URL to the new URL, and to its upload when the plan
   streams that URL;
4. regen.py's route files expand: each ${RAW:...} they use names a source with a public URL;
5. with every source in an S3 bucket (the public release bucket since 2026-12-09) moved to another bucket,
   --recipes (on a copy of bfs2/recipe_library) leaves no moved source's old URL (in any spelling raw_urls knows; the
   bucket also holds other objects a recipe may name, such as model weights) in a file list, example settings file or
   recipe.json, keeps each recipe's dataset.uris among its full file list's cells, leaves every other file as it
   was, and changes nothing when run again; --dry-run previews the same changes and writes nothing; a recipe.json
   that names a moved URL outside dataset.uris (in any JSON spelling or as an object key, even with dataset.uris unchanged) stops the
   run before either manifest or any recipe file is written; a quoted cell's line break survives.
"""

import contextlib
import csv
import io
import json
import os
import re
import shutil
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
    s3 = next(m for r in public if (m := raw_urls._S3_HTTPS.match(r["public_url"])))  # FMS now, a public bucket later
    spelled = f"s3://{s3.group(1)}/{s3.group(2)}"
    check(raw_urls.current(spelled) == s3.group(0), "1: the s3:// spelling of an S3 URL resolves")

    raw_manifest = HERE.parent / "raw_data_manifest.csv"
    raw_before = list(csv.DictReader(raw_manifest.open(encoding="utf-8", newline="")))
    in_raw = {r["source_id"] for r in raw_before}
    src = next(r for r in public if r["source_id"] in in_raw)  # one that raw_data_manifest.csv also names
    new = "https://new-public-bucket.example.org/" + src["public_url"].rsplit("/", 1)[-1]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        copy = d / "public_data_manifest.csv"
        copy.write_bytes(raw_urls.MANIFEST.read_bytes())
        raw_copy = d / "raw_data_manifest.csv"
        raw_copy.write_bytes(raw_manifest.read_bytes())
        moves = d / "moves.tsv"
        check_text = "HEAD 200 on 2099-01-01 (selftest)"
        moves.write_text(
            f"source_id\tnew_url\ts3_etag\tpublic_url_check\n{src['source_id']}\t{new}\tselftest-etag\t{check_text}\n",
            encoding="utf-8",
        )
        script = (HERE / "move_public_urls.py").read_text(encoding="utf-8")
        mover = d / "move_public_urls.py"
        (d / "raw_urls.py").write_bytes((HERE / "raw_urls.py").read_bytes())  # move_public_urls imports it
        moved_script = script.replace("Path(__file__).resolve().parents[1] / ", f"Path({str(d)!r}) / ")
        if moved_script.count(repr(str(d))) != 2:  # MANIFEST and RAW; else the run would write the real manifests
            raise SystemExit("move_public_urls.py no longer defines MANIFEST and RAW as this test expects")
        mover.write_text(moved_script, encoding="utf-8")
        for _ in range(2):  # the second run must change nothing
            subprocess.run([sys.executable, "-I", str(mover), str(moves)], check=True, capture_output=True)
        raw_urls._rows.cache_clear()
        check(raw_urls.current(src["public_url"], copy) == new, "2: the old URL resolves to the new one")
        check(raw_urls.current(new, copy) == new, "2: the new URL resolves to itself")
        check(raw_urls.url_for(src["source_id"], copy) == new, "2: ${RAW:id} is the new URL")
        after = list(csv.DictReader(copy.open(encoding="utf-8", newline="")))
        moved = [r for r in after if r["source_id"] == src["source_id"]][0]
        # after a real move the manifest already has previous_urls; the new old URL is appended to what was there
        kept = ";".join(u for u in (src.get("previous_urls", ""), src["public_url"]) if u)
        check(moved["previous_urls"] == kept, "2: the old URL is kept once in previous_urls")
        check(
            moved["s3_etag"] == "selftest-etag" and moved["public_url_check"] == check_text,
            "2: further moves.tsv columns set those cells of the moved row",
        )
        for column in ("no_such_column", "previous_urls"):
            refused = d / f"refused_{column}.tsv"
            refused.write_text(f"source_id\tnew_url\t{column}\n{src['source_id']}\t{new}\tx\n", encoding="utf-8")
            before_bytes = copy.read_bytes()
            run = subprocess.run([sys.executable, "-I", str(mover), str(refused)], capture_output=True, text=True)
            check(
                run.returncode != 0 and column in run.stderr and copy.read_bytes() == before_bytes,
                f"2: a moves.tsv column {column!r} is refused and nothing is written",
            )
        # the first header names a column the move owns; a later header must not hide it from the check
        two_headers = d / "refused_second_header.tsv"
        two_headers.write_text(
            f"source_id\tnew_url\tprevious_urls\n{src['source_id']}\t{new}\tx\nsource_id\tnew_url\ts3_etag\n",
            encoding="utf-8",
        )
        before_bytes = copy.read_bytes()
        run = subprocess.run([sys.executable, "-I", str(mover), str(two_headers)], capture_output=True, text=True)
        check(
            run.returncode != 0 and "header" in run.stderr and copy.read_bytes() == before_bytes,
            "2: a second header row in moves.tsv is refused and nothing is written",
        )
        same = all(
            a == {**b, "previous_urls": b.get("previous_urls", "")}
            for a, b in zip(after, rows, strict=True)
            if a["source_id"] != src["source_id"]
        )
        check(same and len(after) == len(rows), "2: every other row is unchanged")
        raw_after = list(csv.DictReader(raw_copy.open(encoding="utf-8", newline="")))
        mine = [r for r in raw_after if r["source_id"] == src["source_id"]]
        check(
            mine and all(r["public_url"] == new and r["public_url_check"] == check_text for r in mine),
            "2: raw_data_manifest.csv's rows follow the move (public_url and public_url_check)",
        )
        others = [(a, b) for a, b in zip(raw_after, raw_before, strict=True) if a["source_id"] != src["source_id"]]
        check(all(a == b for a, b in others), "2: every other raw_data_manifest.csv row is unchanged")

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
    check_recipes(rows)
    print("PASS" if not FAIL else f"FAIL ({len(FAIL)})")
    return 1 if FAIL else 0


def check_recipes(rows: list[dict[str, str]]) -> None:
    import move_public_urls as mpu  # noqa: E402

    # every source in an S3 bucket (FMS now; the public bucket after the real move) moves to another bucket
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        lib = shutil.copytree(mpu.LIBRARY, d / "recipe_library")
        before = {p: p.read_bytes() for p in lib.rglob("*") if p.is_file()}
        moved = [dict(r) for r in rows]
        for r in moved:
            m = raw_urls._S3_HTTPS.match(r["public_url"])
            # figure assets are not raw sources: recipes name them only as models (seg_model_*), which no move rewrites
            if m and not r["role"].startswith("figure_asset"):
                # as move_public_urls.py does: the current URL joins any earlier ones
                earlier = [u for u in (r.get("previous_urls") or "").split(";") if u]
                r["previous_urls"] = ";".join([*earlier, r["public_url"]])
                key = m.group(2).rstrip("/")  # a folder URL keeps its trailing slash
                r["public_url"] = (
                    "https://s3.us-west-2.amazonaws.com/new.bucket.example/raw/"
                    + key.split("/")[-1]
                    + m.group(2)[len(key) :]
                )
        manifest = d / "public_data_manifest.csv"
        with manifest.open("w", encoding="utf-8", newline="") as f:
            fields = [*rows[0]] + ([] if "previous_urls" in rows[0] else ["previous_urls"])
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(moved)
        moves = d / "moves.tsv"
        pairs = [
            (a["source_id"], b["public_url"])
            for a, b in zip(rows, moved, strict=True)
            if a["public_url"] != b["public_url"]
        ]
        moves.write_text("source_id\tnew_url\n" + "".join(f"{s}\t{u}\n" for s, u in pairs), encoding="utf-8")
        unmoved, raw_copy = d / "unmoved.csv", d / "raw_data_manifest.csv"
        unmoved.write_bytes(raw_urls.MANIFEST.read_bytes())
        raw_copy.write_bytes((HERE.parent / "raw_data_manifest.csv").read_bytes())
        saved = mpu.MANIFEST, mpu.RAW, mpu.LIBRARY, sys.argv
        mpu.MANIFEST, mpu.RAW, mpu.LIBRARY = unmoved, raw_copy, lib
        try:
            sys.argv = ["move_public_urls.py", str(moves), "--recipes", "--dry-run"]
            with contextlib.redirect_stdout(io.StringIO()) as preview:
                mpu.main()
            dry_untouched = (
                unmoved.read_bytes() == raw_urls.MANIFEST.read_bytes()
                and raw_copy.read_bytes() == (HERE.parent / "raw_data_manifest.csv").read_bytes()
                and all(p.read_bytes() == b for p, b in before.items())
            )
            with contextlib.redirect_stdout(io.StringIO()) as real:
                mpu.rewrite_recipes(manifest, dry=False)
            after = {p: p.read_bytes() for p in before}
            with contextlib.redirect_stdout(io.StringIO()) as again:
                mpu.rewrite_recipes(manifest, dry=False)
        finally:
            mpu.MANIFEST, mpu.RAW, mpu.LIBRARY, sys.argv = saved
            raw_urls._rows.cache_clear()
        would = re.search(r"recipes: (\d+) cells would change", preview.getvalue())
        did = re.search(r"recipes: (\d+) cells changed", real.getvalue())
        check(
            dry_untouched and would and did and would.group(1) == did.group(1) != "0",
            f"5: --dry-run --recipes previews the {did and did.group(1)} cells the move changes, and writes nothing",
        )
        old = {
            u.encode()
            for a, b in zip(rows, moved, strict=True)
            if a["public_url"] != b["public_url"]
            for u in raw_urls._spellings(a["public_url"])
        }
        named = {p for p, b in before.items() if any(u in b for u in old)}
        kinds = {p.name.split("_")[0] if p.suffix == ".csv" else p.name for p in named}
        left = [str(p.relative_to(lib)) for p, b in after.items() if any(u in b for u in old)]
        check(
            named and not left,
            f"5: no old-bucket URL left in the {len(named)} recipe files that named one ({kinds}) {left}",
        )
        check(all(after[p] == before[p] for p in before if p not in named), "5: every other recipe file is unchanged")
        bad = []
        for recipe in lib.glob("*/recipe.json"):
            uris = set(json.loads(recipe.read_text(encoding="utf-8"))["dataset"]["uris"])
            full = recipe.parent / "file_list_full.csv"
            if full.exists():
                cells = {r["path"] for r in csv.DictReader(full.open(encoding="utf-8-sig", newline=""))}
                bad += [f"{recipe.parent.name}: {u}" for u in uris - cells]
        check(not bad, f"5: each recipe's dataset.uris is still a cell of its full file list {bad}")
        check(
            all(p.read_bytes() == after[p] for p in before) and " 0 cells" in again.getvalue(),
            "5: a second run changes nothing",
        )

        # a recipe.json that names a moved URL outside dataset.uris stops a real run before anything is written
        old = next(a["public_url"] for a, b in zip(rows, moved, strict=True) if a["public_url"] != b["public_url"])
        odd = d / "odd_library"
        (odd / "r").mkdir(parents=True)
        recipe = odd / "r" / "recipe.json"
        file_list = odd / "r" / "file_list.csv"
        file_list.write_text(f'path,note\n{old},"two\nlines"\n', encoding="utf-8", newline="\n")
        escaped = json.dumps(old).replace("/", "\\/")  # the same URL as JSON may also spell it
        variants = {
            "beside the same URL in dataset.uris": json.dumps({"dataset": {"uris": [old]}, "note": old}, indent=1),
            "with dataset.uris empty, slashes escaped": '{"dataset": {"uris": []}, "note": ' + escaped + "}",
            "as an object key": json.dumps({"dataset": {"uris": []}, "lookup": {old: 1}}),
        }
        for what, text in variants.items():
            recipe.write_text(text + "\n", encoding="utf-8", newline="\n")
            kept = {p: p.read_bytes() for p in (unmoved, raw_copy, recipe, file_list)}
            mpu.MANIFEST, mpu.RAW, mpu.LIBRARY = unmoved, raw_copy, odd
            sys.argv = ["move_public_urls.py", str(moves), "--recipes"]
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    mpu.main()
                refused = False
            except SystemExit as e:
                refused = "outside dataset.uris" in str(e)
            finally:
                mpu.MANIFEST, mpu.RAW, mpu.LIBRARY, sys.argv = saved
                raw_urls._rows.cache_clear()
            check(
                refused and all(p.read_bytes() == b for p, b in kept.items()),
                f"5: a moved URL named outside dataset.uris ({what}) stops the run; nothing is written",
            )

        recipe.unlink()
        mpu.LIBRARY = odd
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                mpu.rewrite_recipes(manifest, dry=False)
        finally:
            mpu.LIBRARY = saved[2]
            raw_urls._rows.cache_clear()
        cells = list(csv.reader(file_list.open(encoding="utf-8", newline="")))[1]
        check(cells[0] != old and cells[1] == "two\nlines", "5: a quoted cell's line break survives a rewrite")


if __name__ == "__main__":
    sys.exit(main())
