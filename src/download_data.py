from __future__ import annotations

import io
import ssl
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
    data = urllib.request.urlopen(req, timeout=60, context=ctx).read()
    (RAW / "ml-100k.zip").write_bytes(data)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(RAW)
    print(f"downloaded {len(data)} bytes to {RAW}")


if __name__ == "__main__":
    main()
