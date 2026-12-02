"""Download the FNSPID slice FinBot is built from (80 MB, not the 23 GB file).

    python scripts/download_data.py

Uses an HTTP Range request to fetch only the first N bytes. The last row is
cut off mid-article; the loader drops it (see finbot/data.py).
Dataset licence: CC BY-NC 4.0 — see data/README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from finbot.config import get_settings  # noqa: E402

URL = "https://huggingface.co/datasets/Zihan1004/FNSPID/resolve/main/Stock_news/nasdaq_exteral_data.csv"
DEFAULT_BYTES = 80 * 1024 * 1024


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bytes", type=int, default=DEFAULT_BYTES)
    args = parser.parse_args()
    out = get_settings().raw_csv
    out.parent.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(URL, headers={"Range": f"bytes=0-{args.bytes - 1}"})
    h = hashlib.sha256()
    done = 0
    with urllib.request.urlopen(req) as resp, open(out, "wb") as f:
        while chunk := resp.read(1 << 20):
            f.write(chunk)
            h.update(chunk)
            done += len(chunk)
            print(f"\r{done / 1e6:.0f} MB", end="", flush=True)
    print(f"\nSaved {out} ({done:,} bytes, sha256 {h.hexdigest()})")


if __name__ == "__main__":
    main()
