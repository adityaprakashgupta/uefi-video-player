#!/usr/bin/env python3
"""Build a bootable UEFI ISO containing the player and a runtime video.

The ISO contains an El Torito EFI boot image. That boot image is a FAT
filesystem containing:

    EFI/BOOT/BOOTX64.EFI
    VIDEO.MP4        (or VIDEO.MKV)

The video is not embedded in the EFI binary. The player opens VIDEO.MP4 /
VIDEO.MKV from the FAT filesystem at runtime.
"""

from __future__ import annotations

import argparse
import math
import tempfile
from pathlib import Path

import fatfs
import pycdlib


def write_fat_file(path: bytes, data: bytes) -> None:
    handle = fatfs.FIL_Handle()
    # 0x0a = FA_WRITE | FA_CREATE_ALWAYS
    if fatfs.pyf_open(handle, path, 0x0A) != 0:
        raise RuntimeError(f"failed to create {path!r} in boot image")
    result, written = fatfs.pyf_write(handle, data)
    if result != 0 or written != len(data):
        raise RuntimeError(f"failed to write {path!r} into boot image")
    if fatfs.pyf_close(handle) != 0:
        raise RuntimeError(f"failed to close {path!r} in boot image")


def make_esp_image(efi_path: Path, video_path: Path | None, esp_path: Path) -> None:
    efi_data = efi_path.read_bytes()
    video_data = video_path.read_bytes() if video_path else b""
    needed = len(efi_data) + len(video_data) + 4 * 1024 * 1024
    size_mib = max(16, math.ceil(needed / (1024 * 1024)))
    storage = bytearray(size_mib * 1024 * 1024)
    disk = fatfs.RamDisk(storage)
    _partition = fatfs.Partition(disk)

    if fatfs.pyf_mkfs(b"0:") != 0:
        raise RuntimeError("failed to format FAT boot image")
    filesystem = fatfs.FATFS_Handle()
    if fatfs.pyf_mount(filesystem, b"0:", 1) != 0:
        raise RuntimeError("failed to mount FAT boot image")
    if fatfs.pyf_mkdir(b"0:/EFI") != 0:
        raise RuntimeError("failed to create EFI directory")
    if fatfs.pyf_mkdir(b"0:/EFI/BOOT") != 0:
        raise RuntimeError("failed to create EFI/BOOT directory")

    write_fat_file(b"0:/EFI/BOOT/BOOTX64.EFI", efi_data)
    if video_path:
        suffix = video_path.suffix.upper()
        if suffix not in {".MP4", ".MKV", ".WEBM"}:
            raise RuntimeError("video must be .mp4, .mkv, or .webm")
        write_fat_file(f"0:/VIDEO{suffix}".encode(), video_data)

    esp_path.write_bytes(storage)


def make_iso(efi_path: Path, video_path: Path | None, iso_path: Path) -> None:
    with tempfile.TemporaryDirectory() as temp_dir:
        esp_path = Path(temp_dir) / "esp.img"
        make_esp_image(efi_path, video_path, esp_path)
        iso = pycdlib.PyCdlib()
        iso.new(interchange_level=3, vol_ident="UEFI_VIDEO")
        iso.add_file(str(esp_path), iso_path="/EFI.IMG;1")
        iso.add_file(str(efi_path), iso_path="/BOOTX64.EFI;1")
        if video_path:
            iso.add_file(
                str(video_path),
                iso_path=f"/VIDEO{video_path.suffix.upper()};1",
            )
        iso.add_eltorito("/EFI.IMG;1", platform_id=0xEF, efi=True, media_name="noemul")
        iso.write(str(iso_path))
        iso.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("efi", type=Path, help="path to uefi-video-player.efi")
    parser.add_argument(
        "video",
        type=Path,
        nargs="?",
        help="runtime VIDEO.MP4 / VIDEO.MKV to place in the FAT boot image",
    )
    parser.add_argument("iso", type=Path, help="path for the output .iso file")
    args = parser.parse_args()
    if not args.efi.is_file():
        parser.error(f"EFI file does not exist: {args.efi}")
    if args.video and not args.video.is_file():
        parser.error(f"video file does not exist: {args.video}")
    args.iso.parent.mkdir(parents=True, exist_ok=True)
    make_iso(args.efi, args.video, args.iso)
    print(f"created {args.iso}")


if __name__ == "__main__":
    main()
