"""Test S3 CZI file reading with bioio."""
import sys

# URL to test
url = "https://s3.us-west-2.amazonaws.com/production.files.allencell.org/4d0/635/08f/460/c47/348/542/8d5/e51/f27/20/3500008063_20251118_20X_Timelapse-02(2).czi"


# Test 0: Check package versions first
print("=" * 60)
print("Package versions")
print("=" * 60)

try:
    import importlib.metadata
    print(f"bioio: {importlib.metadata.version('bioio')}")
    print(f"bioio-czi: {importlib.metadata.version('bioio-czi')}")
    print(f"pylibczirw: {importlib.metadata.version('pylibczirw')}")
    print(f"aicspylibczi: {importlib.metadata.version('aicspylibczi')}")
except Exception as e:
    print(f"Could not get versions: {e}")

print()

# Test 1: Direct pylibczirw (bypassing bioio entirely) - should work
print("=" * 60)
print("Test 1: Direct pylibczirw.czi.open_czi with Curl (user URL)")
print("=" * 60)
print(f"URL: {url[:70]}...")

try:
    import pylibczirw.czi as czi
    with czi.open_czi(url, czi.ReaderFileInputTypes.Curl) as czidoc:
        print(f"SUCCESS! Total bounding box: {czidoc.total_bounding_box_no_pyramid}")
        print(f"Scenes: {list(czidoc.scenes_bounding_rectangle_no_pyramid.keys())}")
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {e}")

print()

# Test 2: Use PylibCziReader directly (bypassing bioio_czi.Reader wrapper)
print("=" * 60)
print("Test 2: Direct PylibCziReader (bioio_czi internal)")
print("=" * 60)

try:
    from bioio_czi.pylibczirw_reader import Reader as PylibCziReader
    reader = PylibCziReader(url)
    print(f"SUCCESS! Dims: {reader.dims}")
    print(f"Shape: {reader.shape}")
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {e}")

print()

# Test 3: bioio_czi.Reader with use_aicspylibczi=False (bypassing BioImage)
print("=" * 60)
print("Test 3: bioio_czi.Reader directly with use_aicspylibczi=False")
print("=" * 60)

try:
    import bioio_czi
    reader = bioio_czi.Reader(url, use_aicspylibczi=False)
    print(f"SUCCESS! Dims: {reader.dims}")
    print(f"Shape: {reader.shape}")
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {e}")

print()

# Test 4: BioImage with example URL (from docs)
print("=" * 60)
print("Test 4: BioImage with example URL (from bioio-czi docs)")
print("=" * 60)
print(f"URL: {example_url[:70]}...")

try:
    from bioio import BioImage
    img = BioImage(example_url)
    print(f"SUCCESS! Shape: {img.shape}")
    print(f"Dims: {img.dims}")
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {e}")

print()

# Test 5: BioImage with user URL (no extra kwargs)
print("=" * 60)
print("Test 5: BioImage with user URL (no extra kwargs)")
print("=" * 60)
print(f"URL: {url[:70]}...")

try:
    from bioio import BioImage
    img = BioImage(url)
    print(f"SUCCESS! Shape: {img.shape}")
    print(f"Dims: {img.dims}")
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {e}")

print()

# Test 6: BioImage with explicit reader=bioio_czi.Reader
print("=" * 60)
print("Test 6: BioImage with reader=bioio_czi.Reader, use_aicspylibczi=False")
print("=" * 60)

try:
    import bioio_czi
    from bioio import BioImage
    img = BioImage(url, reader=bioio_czi.Reader, use_aicspylibczi=False)
    print(f"SUCCESS! Shape: {img.shape}")
    print(f"Dims: {img.dims}")
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {e}")

print()

# Test 7: BioImage with PylibCziReader directly as reader
print("=" * 60)
print("Test 7: BioImage with reader=PylibCziReader (bypass wrapper)")
print("=" * 60)

try:
    from bioio_czi.pylibczirw_reader import Reader as PylibCziReader
    from bioio import BioImage
    img = BioImage(url, reader=PylibCziReader)
    print(f"SUCCESS! Shape: {img.shape}")
    print(f"Dims: {img.dims}")
except Exception as e:
    print(f"FAILED: {type(e).__name__}: {e}")
