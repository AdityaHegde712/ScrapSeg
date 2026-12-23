#!/usr/bin/env python3
"""Download SteelDS dataset archives from Zenodo (record 20271102).

Uses only the Python standard library. Supports --list to inspect available
files and --filter to download specific archives (e.g. a4 first, then a3).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

ZENODO_API_URL = "https://zenodo.org/api/records/20271102"
CHUNK_SIZE = 1024 * 1024  # 1 MiB


def fetch_record() -> dict:
    req = urllib.request.Request(
        ZENODO_API_URL,
        headers={"User-Agent": "ScrapSeg-SteelDS-Downloader/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def format_size(num_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024 or unit == "GB":
            return f"{num_bytes:.2f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.2f} GB"


def download_file(url: str, dest: Path, expected_size: int) -> None:
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    existing = tmp_path.stat().st_size if tmp_path.exists() else 0

    headers = {"User-Agent": "ScrapSeg-SteelDS-Downloader/1.0"}
    mode = "wb"
    if 0 < existing < expected_size:
        headers["Range"] = f"bytes={existing}-"
        mode = "ab"
    elif existing == expected_size:
        tmp_path.replace(dest)
        return

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp, tmp_path.open(mode) as fh:
        downloaded = existing if mode == "ab" else 0
        while chunk := resp.read(CHUNK_SIZE):
            fh.write(chunk)
            downloaded += len(chunk)
            pct = (downloaded / expected_size * 100) if expected_size else 0.0
            print(
                f"\r  {dest.name}: {format_size(downloaded)} / {format_size(expected_size)} ({pct:.1f}%)",
                end="",
                flush=True,
            )
    print()
    tmp_path.replace(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download SteelDS from Zenodo.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/steelds"),
        help="Destination directory (default: data/steelds)",
    )
    parser.add_argument(
        "--filter",
        nargs="+",
        default=None,
        help="Only download files whose name contains one of these substrings (e.g. a4 a3).",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List available files and exit without downloading.",
    )
    parser.add_argument(
        "--skip-checksum",
        action="store_true",
        help="Skip MD5 verification after download.",
    )
    args = parser.parse_args()

    try:
        record = fetch_record()
    except (urllib.error.URLError, TimeoutError) as exc:
        print(f"Failed to fetch Zenodo record: {exc}", file=sys.stderr)
        return 1

    files = record.get("files", [])
    if not files:
        print("No files found in Zenodo record 20271102.", file=sys.stderr)
        return 1

    print(f"Zenodo record: {record.get('metadata', {}).get('title', 'SteelDS')}")
    print(f"Available files ({len(files)}):")
    for entry in files:
        print(f"  - {entry['key']} ({format_size(entry.get('size', 0))})")

    if args.list:
        return 0

    selected = files
    if args.filter:
        selected = [
            f for f in files if any(tok.lower() in f["key"].lower() for tok in args.filter)
        ]
        if not selected:
            print(f"No files matched filter: {args.filter}", file=sys.stderr)
            return 1

    args.out.mkdir(parents=True, exist_ok=True)
    for entry in selected:
        name = entry["key"]
        size = int(entry.get("size", 0))
        checksum = entry.get("checksum", "")
        url = entry["links"]["self"]
        dest = args.out / name

        if dest.exists() and dest.stat().st_size == size:
            print(f"Already downloaded: {dest}")
            continue

        print(f"Downloading {name} ({format_size(size)}) -> {dest}")
        try:
            download_file(url, dest, size)
        except (urllib.error.URLError, TimeoutError) as exc:
            print(f"\nError downloading {name}: {exc}", file=sys.stderr)
            print("Re-run the same command to resume.", file=sys.stderr)
            return 1

        if not args.skip_checksum and checksum.startswith("md5:"):
            expected = checksum.split(":", 1)[1]
            print(f"  Verifying MD5 for {name}...", flush=True)
            actual = md5_file(dest)
            if actual != expected:
                print(
                    f"  MD5 mismatch for {name}: expected {expected}, got {actual}",
                    file=sys.stderr,
                )
                return 1
            print("  MD5 OK.")

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
