"""Check available disk and physical memory before RCAEval ingestion."""

import argparse
import ctypes
import os
import shutil
from ctypes import wintypes
from pathlib import Path

MIN_FREE_BYTES = 3 * 1024**3


class MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", wintypes.DWORD),
        ("memory_load", wintypes.DWORD),
        ("total_physical", ctypes.c_uint64),
        ("available_physical", ctypes.c_uint64),
        ("total_page_file", ctypes.c_uint64),
        ("available_page_file", ctypes.c_uint64),
        ("total_virtual", ctypes.c_uint64),
        ("available_virtual", ctypes.c_uint64),
        ("available_extended_virtual", ctypes.c_uint64),
    ]


def check_resources(destination: Path) -> tuple[int, int]:
    """Return free bytes and fail closed if either resource is below 3 GiB."""
    volume_path = destination.resolve()
    while not volume_path.exists():
        volume_path = volume_path.parent
    disk = shutil.disk_usage(volume_path).free
    if os.name != "nt":
        line = next(x for x in Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
        ram = int(line.split()[1]) * 1024
        if min(disk, ram) < MIN_FREE_BYTES:
            raise RuntimeError(f"Below 3 GiB threshold: disk={disk} bytes, RAM={ram} bytes")
        return disk, ram
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise RuntimeError("Could not measure available physical memory")
    ram = status.available_physical
    if min(disk, ram) < MIN_FREE_BYTES:
        raise RuntimeError(f"Below 3 GiB threshold: disk={disk} bytes, RAM={ram} bytes")
    return disk, ram


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    try:
        disk, ram = check_resources(args.destination)
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(f"{args.destination.resolve()}: disk={disk} bytes, RAM={ram} bytes")
