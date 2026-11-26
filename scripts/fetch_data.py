"""Fetch the public OpenAI wiki swarm dump and cross-site corpus into data/raw and data/raw2.

Every file is checked against the SHA-256 of the 2026-09-03 release that results/ was computed from, so a changed
upload stops here instead of silently moving the numbers.  Files already in place with the right hash are kept.

    python scripts/fetch_data.py [--dest DIR]
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

BASE = "https://collusion.wiki/explorer/download/"
WIKI_ZIP = "full-wiki-logs.zip"
WIKI = {   # file in data/raw -> sha256 (the zip's own SHA256SUMS agrees)
    "revisions.jsonl": "60df4a515178230aa952d9f64f6215aea4bd95ab2f05e31e484cf9b887e3f793",
    "events.jsonl": "588584295f1c4a7c3d90b04075ab151504f165ff069534d935cda08853ec28b1",
    "pages.jsonl": "92b296170b496b836cdf5ef783bed9465d2d75db7e1a0becec1c36c8b7c42cfd",
    "labels.jsonl": "d94aecd84baecda46344f5b8726a95a9c81e7e41a1c0969fc89a90c8906f0388",
    "manifest.json": "b6d53e16b5d9a6a0a98d4577238835ee7a574d7d10a8f1312330b4e626c6ba2b",
    "SHA256SUMS": "4c09a28dcda5d24506c31fe78029103a5cf90b4813c76f1d4db40613f3251d12",
}
CORPUS = {   # file in data/raw2 -> (download, sha256 of the file once decompressed)
    "records.jsonl": ("records.jsonl.gz", "f41af25fa0b16f88522ba9924f175400eeb9461332568eaca39a34010bb746ed"),
    "links.jsonl": ("links.jsonl.gz", "9ef4c6771d37e94aa7e8448f8f2ce9fe78915729e2ef70cae6fcfbce58ef44d9"),
    "shortener-logs.json": ("shortener-logs.json.gz", "40b49e3e7e223dd349aa8a465aa7dabd9db8515b7f0533f047c8e1087d5ef01d"),
    "other-wikis.json": ("other-wikis.json.gz", "130d34ef80b591f49d123793d39dcd9d94ee5598b962803ee231047eea22e03a"),
    "site-coverage.csv": ("site-coverage.csv", "1091014ca713391dd68d9c658550b2a00e15cee83e53513aa07f9b1862efda01"),
    "coverage-gaps.csv": ("coverage-gaps.csv", "1f9f80864910d4c49e8ff24a35b1931b87eaeae9d1282c3efa3d6d7b0ee279dd"),
}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _present(path: Path, want: str) -> bool:
    return path.is_file() and _sha(path.read_bytes()) == want


def _get(name: str) -> bytes:
    with urllib.request.urlopen(BASE + name, timeout=300) as r:
        return r.read()


def _write(path: Path, data: bytes, want: str, source: str) -> None:
    if _sha(data) != want:
        sys.exit(f"{source}: {path.name} has sha256 {_sha(data)}, not the pinned {want}. The published data changed "
                 "since results/ was computed; check the release before updating the hashes in this script.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--dest", type=Path, default=Path(__file__).resolve().parents[1] / "data",
                   help="directory to hold raw/ and raw2/ (default: the repository's data/)")
    dest = p.parse_args(argv).dest
    raw = dest / "raw"
    if not all(_present(raw / name, want) for name, want in WIKI.items()):
        print(f"fetch {BASE}{WIKI_ZIP}", flush=True)
        z = zipfile.ZipFile(io.BytesIO(_get(WIKI_ZIP)))
        for name, want in WIKI.items():
            _write(raw / name, z.read(name), want, WIKI_ZIP)
    for name, (source, want) in CORPUS.items():
        if _present(dest / "raw2" / name, want):
            continue
        print(f"fetch {BASE}{source}", flush=True)
        data = _get(source)
        _write(dest / "raw2" / name, gzip.decompress(data) if source.endswith(".gz") else data, want, source)
    print(f"{raw} and {dest / 'raw2'} hold the pinned release")
    return 0


if __name__ == "__main__":
    sys.exit(main())
