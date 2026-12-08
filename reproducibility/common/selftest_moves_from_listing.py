"""Self-test of moves_from_listing.py: new URLs come from where the objects are, never from their metadata.

    python3 -I reproducibility/common/selftest_moves_from_listing.py

Standard library only; nothing is fetched (the listing is a file written here, and the bucket listing is a fake
urlopen), and the manifest is a fixture written here, so the test does not depend on the real manifest still
naming FMS (after the move it does not). With FMS-sourced files shaped like the real ones it checks that
1. a source copied under a folder named for another plate (the plate-3500008054 ND2s under raw_nd2/3500008044/) is
   found at the key it is at and reported; so is a file with no barcode in its name under a plate folder, at any
   depth; a source in its own plate's folder is not reported;
2. an object with the right name and the wrong size is not taken for the source: it is missing, the run fails and
   writes nothing, and --allow-missing writes the other moves;
3. one name and size at two keys is ambiguous and fails the run even with --allow-missing; one key listed twice is
   one object;
4. only sources whose public_url is in the FMS bucket are moved (the URL's bucket, not a substring of it);
5. keys are spelled as the manifest spells them: a space as %20, parentheses as they are;
6. the live listing is path-style (a bucket name with dots), follows continuation tokens, and an object two
   overlapping prefixes both list counts once;
7. the moves.tsv written, applied by move_public_urls.py to copies of the manifests, makes each old FMS URL resolve
   to the found key.
"""

import csv
import io
import subprocess
import sys
import tempfile
import urllib.parse
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import moves_from_listing as mfl  # noqa: E402
import raw_urls  # noqa: E402

FAIL = []
BUCKET, REL = "release.bucket.example.org", "release/raw/"
BASE = f"https://s3.us-west-2.amazonaws.com/{BUCKET}/"


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAIL.append(what)


def write_listing(path, objects):
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write("key\tsize\n")
        f.writelines(f"{k}\t{s}\n" for k, s in objects)


def fake_bucket(objects, page=2):
    """An urlopen that answers ListObjectsV2 for `objects`, `page` keys per response."""
    calls = []

    def urlopen(url, timeout=None):
        calls.append(url)
        q = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
        keys = sorted(k for k in objects if k.startswith(q["prefix"][0]))
        start = int(q.get("continuation-token", ["0"])[0])
        chunk, more = keys[start : start + page], start + page < len(keys)
        ns = "http://s3.amazonaws.com/doc/2006-03-01/"
        body = f'<ListBucketResult xmlns="{ns}"><IsTruncated>{"true" if more else "false"}</IsTruncated>'
        body += "".join(f"<Contents><Key>{k}</Key><Size>{objects[k]}</Size></Contents>" for k in chunk)
        body += f"<NextContinuationToken>{start + page}</NextContinuationToken>" if more else ""
        return io.BytesIO((body + "</ListBucketResult>").encode())

    return urlopen, calls


def fixture_row(source_id: str, file_name: str, size: int, url: str = "") -> dict[str, str]:
    """A manifest row; by default an FMS URL spelled as the manifest spells one (a space %20, parentheses as is)."""
    fms = f"https://s3.us-west-2.amazonaws.com/{mfl.FMS_BUCKET}/643/9cb/7ac/"
    return {
        "source_id": source_id,
        "file_name": file_name,
        "size_bytes": str(size),
        "public_url": url or fms + urllib.parse.quote(file_name, safe="()"),
    }


# one of each shape the real manifest has: the four plate-3500008054 ND2s FMS files under 3500008044, a name with
# spaces, a name with parentheses, a name with no barcode, two ordinary plate files, and a source not on FMS
misfiled = fixture_row("raw_nd2_3500008054_a", "3500008054_20251119_Nikon1_12.6_20.3.nd2", 1001)
spaced = fixture_row("recipe_lls_concatenated", "20260220_H2B lumenoid_concatenated_4 stacks_5min.czi", 1002)
paren = fixture_row("raw_czi_3500008063_02_1", "3500008063_20251118_20x_timelapse_02(1).czi", 1003)
unnamed = fixture_row("recipe_cellsorting_b5", "20260126_96well_glass_001_40x_WI_timelapse_B5.nd2", 1004)
a = fixture_row("nikon_3500008161_hi", "3500008161_20251118_Nikon1_25.23_40.6.nd2", 1005)
b = fixture_row("nikon_3500008161_lo", "3500008161_20251118_Nikon1_12.6_20.3.nd2", 1006)
other = fixture_row("emt_dataset", "emt_dataset.html", 7, "https://open.quiltdata.com/b/allencell/emt_dataset/")
ROWS = [misfiled, spaced, paren, unnamed, a, b, other]


def main() -> int:
    own = mfl._BARCODE.search(a["file_name"]).group(0)

    wrong_plate = f"{REL}3500008044/{misfiled['file_name']}"
    deep = f"{REL}3500008044/sub/{unnamed['file_name']}"
    objects = [
        (wrong_plate, int(misfiled["size_bytes"])),
        (f"{REL}{own}/{a['file_name']}", int(a["size_bytes"])),
        (f"{REL}{own}/{b['file_name']}", int(b["size_bytes"]) + 1),
        (f"{REL}no_barcode/{spaced['file_name']}", int(spaced["size_bytes"])),
        (f"{REL}x/{paren['file_name']}", int(paren["size_bytes"])),
        (deep, int(unnamed["size_bytes"])),
        (f"{REL}x/{other['file_name']}", int(other["size_bytes"])),
    ]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        listing, out, manifest = d / "listing.tsv", d / "moves.tsv", d / "fixture_manifest.csv"
        with manifest.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(ROWS[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(ROWS)
        write_listing(listing, objects)
        r = mfl.plan(manifest, mfl.read_listing(listing, [REL]), BUCKET, "us-west-2")
        moved = dict(r["moves"])
        reported = {sid for sid, _ in r["misfiled"]}
        check(moved.get(misfiled["source_id"]) == BASE + wrong_plate, "1: a source under another plate is found there")
        check(misfiled["source_id"] in reported, "1: ... and reported")
        check(unnamed["source_id"] in reported, "1: a name with no barcode two folders under a plate is reported")
        check(a["source_id"] in moved and a["source_id"] not in reported, "1: a source in its own plate is not")
        check(b["source_id"] in r["missing"] and b["source_id"] not in moved, "2: a size mismatch is missing")
        check(other["source_id"] not in moved, "4: a source outside the FMS bucket is not moved")
        want_space = BASE + f"{REL}no_barcode/{spaced['file_name']}".replace(" ", "%20")
        check(moved.get(spaced["source_id"]) == want_space, "5: a space is %20")
        check(moved.get(paren["source_id"]) == BASE + f"{REL}x/{paren['file_name']}", "5: parentheses stay as they are")

        args = [BUCKET, REL, "--listing", str(listing), "--out", str(out), "--manifest", str(manifest)]
        check(mfl.main(args) == 1 and not out.exists(), "2: a missing source fails the run and writes nothing")
        check(mfl.main([*args, "--allow-missing"]) == 0 and out.exists(), "2: --allow-missing writes the moves found")

        write_listing(listing, [*objects, (f"{REL}copy/{a['file_name']}", int(a["size_bytes"]))])
        out.unlink()
        r2 = mfl.plan(manifest, mfl.read_listing(listing, [REL]), BUCKET, "us-west-2")
        check([s for s, _ in r2["ambiguous"]] == [a["source_id"]], "3: one name and size at two keys is ambiguous")
        check(
            mfl.main([*args, "--allow-missing"]) == 1 and not out.exists(),
            "3: ambiguity fails even with --allow-missing",
        )
        write_listing(listing, [*objects, objects[1]])
        code = mfl.main([*args, "--allow-missing"])
        written = out.read_text(encoding="utf-8").splitlines() if out.exists() else []
        repeated = [ln for ln in written if ln.startswith(a["source_id"] + "\t")]
        check(code == 0 and len(repeated) == 1, "3: a line repeated in a listing file is one object, not ambiguous")

        decoy = d / "decoy_manifest.csv"
        decoy.write_text(
            "source_id,file_name,size_bytes,public_url\n"
            f"decoy,decoy.nd2,10,https://s3.us-west-2.amazonaws.com/other-bucket/{mfl.FMS_BUCKET}/decoy.nd2\n",
            encoding="utf-8",
        )
        r3 = mfl.plan(decoy, [(f"{REL}x/decoy.nd2", 10)], BUCKET, "us-west-2")
        check(not r3["moves"] and not r3["missing"], "4: a key naming the FMS bucket inside another bucket is not FMS")

        urlopen, calls = fake_bucket(dict(objects))
        with mock.patch.object(mfl.urllib.request, "urlopen", urlopen):
            live = mfl.list_bucket(BUCKET, "us-west-2", REL)
            check(sorted(live) == sorted(objects), "6: the live listing follows continuation tokens")
            check(len(calls) > 1 and all(c.startswith(BASE + "?") for c in calls), "6: ... path-style, page by page")
            code = mfl.main(
                [BUCKET, REL, f"{REL}{own}/", "--out", str(out), "--manifest", str(manifest), "--allow-missing"]
            )
            written = out.read_text(encoding="utf-8").splitlines()[1:] if out.exists() else []
            check(code == 0 and len(written) == len(set(written)) == 5, "6: overlapping prefixes count once")

        write_listing(listing, objects)
        mfl.main([*args, "--allow-missing"])
        (d / "public_data_manifest.csv").write_bytes(manifest.read_bytes())
        (d / "raw_data_manifest.csv").write_text(
            "source_id,public_url\n" + "".join(f"{r['source_id']},{r['public_url']}\n" for r in ROWS), encoding="utf-8"
        )
        (d / "raw_urls.py").write_bytes((HERE / "raw_urls.py").read_bytes())
        script = (HERE / "move_public_urls.py").read_text(encoding="utf-8")
        moved_script = script.replace("Path(__file__).resolve().parents[1] / ", f"Path({str(d)!r}) / ")
        if moved_script.count(repr(str(d))) != 2:  # MANIFEST and RAW; else the run would write the real manifests
            raise SystemExit("move_public_urls.py no longer defines MANIFEST and RAW as this test expects")
        (d / "move_public_urls.py").write_text(moved_script, encoding="utf-8")
        subprocess.run(
            [sys.executable, "-I", str(d / "move_public_urls.py"), str(out)], check=True, capture_output=True
        )
        copy = d / "public_data_manifest.csv"
        raw_urls._rows.cache_clear()
        for src in (misfiled, spaced, paren):
            check(
                raw_urls.current(src["public_url"], copy) == moved[src["source_id"]], f"7: {src['source_id']} follows"
            )
        raw_urls._rows.cache_clear()

    print("PASS" if not FAIL else f"FAIL ({len(FAIL)})")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
