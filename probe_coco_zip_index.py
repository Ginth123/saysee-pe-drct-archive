import time
import zipfile

import fsspec


URL = "http://images.cocodataset.org/zips/train2017.zip"
start = time.monotonic()
with fsspec.open(URL, "rb", block_size=262144).open() as stream:
    with zipfile.ZipFile(stream) as zf:
        infos = zf.infolist()
        print("COUNT", len(infos), "FIRST", [item.filename for item in infos[:3]],
              "SECONDS", time.monotonic() - start, flush=True)
