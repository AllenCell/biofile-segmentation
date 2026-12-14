"""Self-test of fetch_raw.py's folder sources (an S3 public_url ending in `/`).

    python3 -I reproducibility/common/selftest_fetch_raw.py

Standard library only; nothing is fetched: a fake S3 ListObjectsV2 answers in two pages. It checks that
1. folder_objects follows the continuation token, percent-encodes each object's key in its URL, gives each object's
   path below the folder, and skips a zero-byte folder marker, of the folder itself or of a folder inside it;
2. `check` compares a folder's total with size_bytes (ok when they agree, SIZE when not); folder_objects refuses a
   URL that is not an S3 folder URL, and `check` sends a web page that ends in `/` (the CTC home page) a HEAD;
3. `download` writes a folder's objects under DIR/<folder name>/, creates empty objects without a request, skips an
   object already complete and fetches the rest with curl; it skips a web page that ends in `/`; a second run
   empties a target that should be empty and fetches nothing; a folder with no object stops the download before
   anything is fetched, naming its source and URL.
"""

import argparse
import contextlib
import io
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch_raw  # noqa: E402

FAIL = []
BASE = "https://s3.us-east-1.amazonaws.com/example-bucket/"
FOLDER = BASE + "release/inputs/my%20store.ome.zarr/"
EMPTY = BASE + "release/inputs/missing.ome.zarr/"
PAGE = "https://celltrackingchallenge.net/"
PAGES = {
    None: [("release/inputs/my store.ome.zarr/", 0), ("release/inputs/my store.ome.zarr/zarr.json", 10)],
    "t2": [
        ("release/inputs/my store.ome.zarr/0/", 0),  # the marker of a folder inside the store
        ("release/inputs/my store.ome.zarr/0/c/0 0", 5),
        ("release/inputs/my store.ome.zarr/0/empty", 0),
    ],
}


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        FAIL.append(what)


def fake_urlopen(url, timeout=None):
    if isinstance(url, urllib.request.Request):  # a HEAD
        assert url.get_method() == "HEAD" and url.full_url == PAGE, url.full_url
        return contextlib.nullcontext(argparse.Namespace(headers={"Content-Length": "123"}))
    query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
    assert url.startswith(BASE + "?"), url
    if query["prefix"] == ["release/inputs/missing.ome.zarr/"]:
        pages = {None: []}  # a prefix with no object
    else:
        assert query["prefix"] == ["release/inputs/my store.ome.zarr/"], url
        pages = PAGES
    token = (query.get("continuation-token") or [None])[0]
    contents = "".join(f"<Contents><Key>{k}</Key><Size>{n}</Size></Contents>" for k, n in pages[token])
    more = ""
    if token is None and len(pages) > 1:
        more = "<IsTruncated>true</IsTruncated><NextContinuationToken>t2</NextContinuationToken>"
    body = f'<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">{contents}{more}</ListBucketResult>'
    return contextlib.nullcontext(io.BytesIO(body.encode()))


def main() -> int:
    fetch_raw.urllib.request.urlopen = fake_urlopen
    objects = fetch_raw.folder_objects(FOLDER)
    check(
        [(rel, n) for _, rel, n in objects] == [("zarr.json", 10), ("0/c/0 0", 5), ("0/empty", 0)],
        "1: both pages listed, paths below the folder, the folder marker and a nested one skipped",
    )
    check(objects[1][0] == FOLDER + "0/c/0%200", "1: an object's URL percent-encodes its key")
    try:
        fetch_raw.folder_objects("https://example.org/not-s3/")
        check(False, "2: a URL that is not an S3 folder URL is refused")
    except ValueError:
        check(True, "2: a URL that is not an S3 folder URL is refused")

    args = argparse.Namespace(source=None, role=None, file=None, figure=None, in_figure=False, indirect=False)
    for size, expect in (("15", "ok  "), ("16", "SIZE")):
        source = {
            "source_id": "s",
            "public_url": FOLDER,
            "size_bytes": size,
            "role": "raw_acquisition",
            "file_name": "my store.ome.zarr",
            "used_by_figures": "",
            "public_status": "public_s3",
        }
        code = "no exit"  # cmd_check always ends with sys.exit
        with contextlib.redirect_stdout(io.StringIO()) as out:
            try:
                fetch_raw.cmd_check([source], [], args)
            except SystemExit as e:
                code = e.code
        check(
            out.getvalue().startswith(f"{expect} 15 (3 objects) ") and code == (expect == "SIZE"),
            f"2: check prints {expect.strip()} for a folder of 15 B when size_bytes is {size}",
        )

    page = {**source, "public_url": PAGE, "size_bytes": ""}
    with contextlib.redirect_stdout(io.StringIO()) as out:
        try:
            fetch_raw.cmd_check([page], [], args)
        except SystemExit as e:
            code = e.code
    check(out.getvalue() == f"ok   123 {PAGE}\n" and code == 0, "2: a web page ending in / gets a HEAD, not a listing")

    calls = []
    fetch_raw.shutil.which = lambda name: "/usr/bin/curl"
    fetch_raw.subprocess.run = lambda cmd, check: calls.append(cmd) or Path(cmd[5]).write_bytes(b"x" * 5)
    with tempfile.TemporaryDirectory() as d:
        dest = Path(d)
        done = dest / "my store.ome.zarr" / "zarr.json"
        done.parent.mkdir(parents=True)
        done.write_bytes(b"y" * 10)  # complete already
        args.dir = str(dest)
        source["size_bytes"] = "15"
        with contextlib.redirect_stdout(io.StringIO()) as out:
            fetch_raw.cmd_download([source, page], [], args)
        check(done.read_bytes() == b"y" * 10, "3: an object already complete is not fetched again")
        check(f"skipped, a web page, not a file: s: {PAGE}" in out.getvalue(), "3: a web page ending in / is skipped")
        check([c[-1] for c in calls] == [FOLDER + "0/c/0%200"], "3: only the incomplete object is fetched, by curl")
        check((dest / "my store.ome.zarr/0/c/0 0").stat().st_size == 5, "3: it lands at DIR/<folder name>/<path>")
        empty = dest / "my store.ome.zarr/0/empty"
        check(empty.is_file() and empty.stat().st_size == 0, "3: an empty object is created without a request")
        empty.write_bytes(b"stale")  # a leftover that is not the empty object
        with contextlib.redirect_stdout(io.StringIO()):
            fetch_raw.cmd_download([source], [], args)
        check(
            empty.stat().st_size == 0 and len(calls) == 1,
            "3: a second run empties a target that should be empty and fetches nothing",
        )
        missing = {**source, "source_id": "gone", "public_url": EMPTY}
        code = None
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                fetch_raw.cmd_download([missing, source], [], args)
            except SystemExit as e:
                code = e.code
        check(
            isinstance(code, str) and "gone" in code and EMPTY in code and len(calls) == 1,
            "3: a folder with no object stops the download and names its source and URL",
        )
    print("PASS" if not FAIL else f"FAIL ({len(FAIL)})")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
