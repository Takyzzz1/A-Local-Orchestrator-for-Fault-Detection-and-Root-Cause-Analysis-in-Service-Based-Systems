"""Download, validate and convert one Zenodo RCAEval archive at a time."""

import argparse
import csv
import hashlib
import json
import msvcrt
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from rcaeval_disk_guard import MIN_FREE_BYTES, check_resources
from rcaeval_to_parquet import SOURCE_MD5, convert

RECORD = "https://zenodo.org/records/14590730/files"
CHUNK = 8 * 1024**2
WORKERS = 8


def download(subset, root):
    url = f"{RECORD}/{subset}.zip"
    target = root / f"{subset}.zip"
    if target.exists():
        return target
    partial = target.with_suffix(".zip.part")
    with urlopen(Request(url, method="HEAD"), timeout=40) as response:
        size = int(response.headers["Content-Length"])
    completed = partial.stat().st_size if partial.exists() else 0
    free, _ = check_resources(root)
    # Budget for the archive and a conservative Parquet planning allowance.
    allowance = size * 2
    print(f"{subset}: ZIP={size}, Parquet planning allowance={allowance}, free={free}", flush=True)
    if completed > size or free - MIN_FREE_BYTES < size - completed + allowance:
        raise RuntimeError(f"Insufficient ingestion budget for {subset}")

    def fetch(start):
        end = min(start + CHUNK, size) - 1
        for attempt in range(5):
            try:
                request = Request(f"{url}?download=1&chunk={start}&try={attempt}",
                                  headers={"Range": f"bytes={start}-{end}"})
                with urlopen(request, timeout=45) as response:
                    if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError("Unexpected HTTP range")
                    data = response.read(end - start + 1)
                if len(data) != end - start + 1:
                    raise EOFError("Truncated HTTP range")
                return data
            except (OSError, ValueError, EOFError):
                if attempt == 4:
                    raise
                time.sleep(attempt + 1)

    with partial.open("ab") as stream, ThreadPoolExecutor(WORKERS) as pool:
        for block in range(completed, size, CHUNK * WORKERS):
            offsets = range(block, min(block + CHUNK * WORKERS, size), CHUNK)
            for data in pool.map(fetch, offsets):
                check_resources(root)
                stream.write(data)
            stream.flush()
            print(f"{subset}: {stream.tell()}/{size} downloaded", flush=True)
    with partial.open("rb") as stream:
        if hashlib.file_digest(stream, "md5").hexdigest() != SOURCE_MD5[subset]:
            raise RuntimeError(f"Zenodo MD5 mismatch for {partial}")
    partial.rename(target)
    return target


def write_status(root):
    rows = []
    for subset in SOURCE_MD5:
        output = root / f"parquet-{subset}"
        manifest = output / "MANIFEST.csv"
        if manifest.exists():
            with manifest.open(newline="", encoding="utf-8") as stream:
                entry = next(csv.DictReader(stream))
            details = json.loads((output / "validation.json").read_text(encoding="utf-8"))
            counts = {}
            for case in details["cases"]:
                for name, table in case["tables"].items():
                    counts[name] = counts.get(name, 0) + table["rows"]
            rows.append([subset + ".zip", entry["cases"], sum(counts.values()), entry["parquet_bytes"],
                         "verified", json.dumps(counts, sort_keys=True)])
        else:
            rows.append([subset + ".zip", "", "", "", "pending", ""])
    temporary = root / "INGESTION_STATUS.part"
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["zip", "cases", "rows", "parquet_bytes", "status", "rows_by_table"])
        writer.writerows(rows)
    temporary.replace(root / "INGESTION_STATUS.csv")


def ingest(root):
    write_status(root)
    for subset in SOURCE_MD5:
        output = root / f"parquet-{subset}"
        check_resources(root)
        if (output / "MANIFEST.csv").is_file():
            continue
        foreign = [p.name for p in root.glob("*.zip*") if p.name not in {f"{subset}.zip", f"{subset}.zip.part"}]
        if foreign:
            raise RuntimeError(f"Another archive is present: {foreign}")
        archive = download(subset, root)
        convert(archive, output)
        archive.unlink()
        write_status(root)
        print(f"{subset}: validated and deleted archive, free disk/RAM={check_resources(root)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    destination = parser.parse_args().destination
    destination.mkdir(parents=True, exist_ok=True)
    with (destination / ".ingestion.lock").open("a+b") as lock:
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            parser.exit(1, f"Ingestion is already running or cannot acquire its lock: {error}\n")
        ingest(destination)
