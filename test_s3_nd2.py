"""Test S3 ND2 file reading using nd2's low-level parsing (no mmap).

The nd2 library requires mmap for full file access, but its low-level
parsing functions only need seek() and read(). We use these directly
to extract metadata from remote ND2 files via HTTP byte-range requests.
"""
import os

# URL from user
url = "https://s3.us-west-2.amazonaws.com/production.files.allencell.org/1ec/c24/341/f2b/c8a/3a9/e45/760/02a/524/76/3500008049_20251125_NIKON1_3.1_5.1.nd2"

# Test 0: Check package versions first
print("=" * 60)
print("Package versions")
print("=" * 60)

try:
    import importlib.metadata
    print(f"bioio: {importlib.metadata.version('bioio')}")
    print(f"bioio-nd2: {importlib.metadata.version('bioio-nd2')}")
    print(f"nd2: {importlib.metadata.version('nd2')}")
    print(f"fsspec: {importlib.metadata.version('fsspec')}")
except Exception as e:
    print(f"Could not get versions: {e}")

print()

# Test 1: Direct use of nd2's low-level parsing functions (no mmap!)
print("=" * 60)
print("Test 1: Direct nd2 low-level parsing (no mmap)")
print("=" * 60)
print(f"URL: {url[:70]}...")

try:
    import fsspec
    from nd2._parse._chunk_decode import get_chunkmap, get_version, read_nd2_chunk

    print("Opening file with fsspec.open (1MB block size)...")
    f = fsspec.open(url, mode='rb', block_size=1024 * 1024).open()

    # Add 'name' attribute that some nd2 functions check
    class NamedFile:
        def __init__(self, file_obj, name):
            self._file = file_obj
            self.name = name
        def __getattr__(self, attr):
            return getattr(self._file, attr)

    wrapped = NamedFile(f, url)

    print("Getting ND2 version...")
    version = get_version(wrapped)
    print(f"  Version: {version}")

    print("Reading chunkmap (from end of file)...")
    chunkmap = get_chunkmap(wrapped)
    print(f"  Found {len(chunkmap)} chunks")

    # List some chunk names
    print("  Chunk names (first 20):")
    for name in list(chunkmap.keys())[:20]:
        offset, size = chunkmap[name]
        print(f"    {name.decode('utf-8', 'replace')}: offset={offset}, size={size}")

    # Check for specific chunks we need
    print("\n  Checking for metadata chunks:")
    for key in [b'ImageAttributesLV!', b'ImageAttributes!', b'ImageMetadataSeqLV|0!', b'ImageMetadataLV!', b'ImageTextInfoLV!']:
        if key in chunkmap:
            print(f"    FOUND: {key.decode()}")
        else:
            print(f"    MISSING: {key.decode()}")

    print("\nSUCCESS! Low-level parsing works without mmap!")

    wrapped.close()

except Exception as e:
    import traceback
    print(f"FAILED: {type(e).__name__}: {e}")
    traceback.print_exc()

print()

# Test 2: Using get_nd2_metadata_remote helper (full metadata extraction)
print("=" * 60)
print("Test 2: Using bfs2.io.get_nd2_metadata_remote helper")
print("=" * 60)

try:
    # Debug: manually parse to see what's failing
    import fsspec
    from nd2._parse._chunk_decode import get_chunkmap, get_version, read_nd2_chunk
    from nd2._parse._clx_lite import json_from_clx_lite_variant
    from nd2._parse._clx_xml import json_from_clx_variant

    def decode_chunk_data(data: bytes) -> dict:
        """Decode raw chunk bytes to Python dict using appropriate parser."""
        if data.startswith(b"<"):
            return json_from_clx_variant(data, strip_prefix=False)
        else:
            return json_from_clx_lite_variant(data, strip_prefix=False)

    print("Opening file...")
    f = fsspec.open(url, mode='rb', block_size=1024 * 1024).open()

    class NamedFile:
        def __init__(self, file_obj, name):
            self._file = file_obj
            self.name = name
        def __getattr__(self, attr):
            return getattr(self._file, attr)

    wrapped = NamedFile(f, url)
    chunkmap = get_chunkmap(wrapped)

    # Try reading ImageAttributesLV!
    if b'ImageAttributesLV!' in chunkmap:
        print("  Reading ImageAttributesLV! chunk...")
        offset, size = chunkmap[b'ImageAttributesLV!']
        print(f"    offset={offset}, size={size}")
        try:
            attr_data = read_nd2_chunk(wrapped, offset)
            print(f"    Got {len(attr_data)} bytes")
            raw_attrs = decode_chunk_data(attr_data)
            print(f"    Parsed raw_attrs keys: {list(raw_attrs.keys()) if isinstance(raw_attrs, dict) else 'not a dict'}")
            # For v3+ files, attributes are nested
            raw_attrs = raw_attrs.get('SLxImageAttributes', raw_attrs)
            print(f"    Inner raw_attrs keys: {list(raw_attrs.keys())[:15] if isinstance(raw_attrs, dict) else 'not a dict'}")
            print(f"    uiWidth = {raw_attrs.get('uiWidth')}")
            print(f"    uiHeight = {raw_attrs.get('uiHeight')}")
            print(f"    uiSequenceCount = {raw_attrs.get('uiSequenceCount')}")
        except Exception as e:
            import traceback
            print(f"    ERROR: {type(e).__name__}: {e}")
            traceback.print_exc()
    else:
        print("  ImageAttributesLV! not found, checking all keys containing 'Attr':")
        for k in chunkmap.keys():
            if b'Attr' in k:
                print(f"    {k.decode()}")

    # Try reading ImageMetadataSeqLV|0!
    if b'ImageMetadataSeqLV|0!' in chunkmap:
        print("\n  Reading ImageMetadataSeqLV|0! chunk...")
        offset, size = chunkmap[b'ImageMetadataSeqLV|0!']
        print(f"    offset={offset}, size={size}")
        try:
            meta_data = read_nd2_chunk(wrapped, offset)
            print(f"    Got {len(meta_data)} bytes")
            raw_meta = decode_chunk_data(meta_data)
            if isinstance(raw_meta, dict):
                print(f"    Parsed raw_meta keys: {list(raw_meta.keys())[:10]}")
            # For v3+ files, metadata is nested
            raw_meta = raw_meta.get('SLxPictureMetadata', raw_meta)
            print(f"    Inner raw_meta keys: {list(raw_meta.keys())[:10]}")
            # Look for planes
            planes = raw_meta.get('sPicturePlanes', {})
            print(f"    sPicturePlanes keys: {list(planes.keys())[:10]}")
            plane_list = planes.get('sPlaneNew', planes.get('sPlane', {}))
            print(f"    plane_list type: {type(plane_list)}, keys: {list(plane_list.keys())[:5] if isinstance(plane_list, dict) else 'n/a'}")
            if isinstance(plane_list, dict) and plane_list:
                first_key = next(iter(plane_list.keys()))
                first_plane = plane_list[first_key]
                print(f"    First plane keys: {list(first_plane.keys())[:10]}")
        except Exception as e:
            import traceback
            print(f"    ERROR: {type(e).__name__}: {e}")
            traceback.print_exc()

    wrapped.close()

except Exception as e:
    import traceback
    print(f"FAILED: {type(e).__name__}: {e}")
    traceback.print_exc()

print()

# Test 3: Using the actual helper function
print("=" * 60)
print("Test 3: Using bfs2.io.get_nd2_metadata_remote()")
print("=" * 60)

try:
    from bfs2.io.remote_file_utils import get_nd2_metadata_remote

    print("Getting metadata with get_nd2_metadata_remote()...")
    metadata = get_nd2_metadata_remote(url)
    print(f"SUCCESS!")
    print(f"  Keys returned: {list(metadata.keys())}")
    for key, value in metadata.items():
        # Truncate long values
        val_str = str(value)
        if len(val_str) > 100:
            val_str = val_str[:100] + "..."
        print(f"  {key}: {val_str}")
except Exception as e:
    import traceback
    print(f"FAILED: {type(e).__name__}: {e}")
    traceback.print_exc()

print()
print("=" * 60)
print("SUMMARY")
print("=" * 60)
print("""
ND2 metadata CAN be extracted from remote URLs using nd2's low-level parsing!

The key insight:
- nd2.ND2File uses mmap which requires a local file descriptor
- BUT nd2's parsing functions (get_chunkmap, read_nd2_chunk) only use seek() and read()
- These work with fsspec's HTTP file which uses byte-range requests

How it works:
1. fsspec opens the URL as a seekable file-like object
2. HTTP Range headers fetch only the bytes needed
3. nd2's low-level functions parse the chunkmap and metadata chunks
4. No need to download the entire file!

The ND2 format stores metadata in a "chunkmap" at the end of the file.
We read the last 40 bytes to find the chunkmap, then read specific chunks
for attributes, channel info, voxel sizes, etc.
""")
