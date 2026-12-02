"""Does np.savez_compressed write the same bytes for the same arrays at different times?"""
import hashlib, io, time, zipfile
import numpy as np
a = np.arange(1000, dtype=np.uint16)
blobs = []
for _ in range(2):
    b = io.BytesIO(); np.savez_compressed(b, x=a); blobs.append(b.getvalue()); time.sleep(2.1)
print("numpy", np.__version__, "same bytes", blobs[0] == blobs[1],
      [zipfile.ZipFile(io.BytesIO(x)).infolist()[0].date_time for x in blobs])
