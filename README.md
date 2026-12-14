# UEFI Video Player

A Rust UEFI application that loads a video file at runtime and plays it
before any operating system starts.

- Video: H.264/AVC decoded by `rust_h264`, rendered through UEFI GOP.
- Containers: MP4 (`shiguredo_mp4`) and MKV/WebM (`broadcast-matroska`).
- Audio: decoded by the `nanoaudio` crates (MP3, Opus, FLAC, PCM) and
  played through a directly programmed HD Audio device (physical laptops,
  VirtualBox/QEMU "Intel HD Audio") or ICH AC97 device (VirtualBox/QEMU).
  The player scans PCI at boot and picks whichever controller exists.
- Runtime loading: the video is **not** embedded in the EFI binary. At boot
  the player searches FAT filesystems for `VIDEO.MP4`, `VIDEO.MKV`, or
  `VIDEO.WEBM` in the root or in `EFI/BOOT/`.

## Quick start in VirtualBox

Use `uefi-video-player.iso`, which already contains the player and an
8-second sample `VIDEO.MP4` (H.264 + Opus).

1. Create a VM: Type **Other**, Version **Other/Unknown (64-bit)**.
2. RAM **2048 MB** (do not use 64 MB; VirtualBox UEFI firmware triple-faults).
3. No virtual hard disk is needed.
4. Settings → System → Motherboard: enable **EFI (special OSes only)**.
   Keep Secure Boot off if the option is shown.
5. Settings → Display: Video Memory **64 MB**, Graphics Controller **VMSVGA**.
6. Settings → Audio: enable audio, Audio Controller **Intel HD Audio**
   (default) or **ICH AC97**; both are driven directly.
7. Settings → Storage: attach `uefi-video-player.iso` to the optical drive.
8. Start the VM. Press **Esc** during playback to stop.

## Supported media

- Video must be **H.264/AVC, 8-bit**. HEVC/VP9/AV1 are not decoded.
- MP4 audio: **Opus or FLAC** (MP3-in-MP4 also works). Ordinary MP4 files
  usually have **AAC** audio, which `nanoaudio` cannot decode; those play
  silently with an on-screen message.
- MKV audio: **MP3, Opus, FLAC, or PCM**. AAC in MKV is likewise silent.
- Recommended: 640x360 or 1280x720, yuv420p, 24-30 fps. Decoding is pure
  software scalar Rust in UEFI, so 1080p60 will drop frames.
- The whole file is loaded into RAM (max 512 MiB) and audio is decoded to
  PCM before playback, so give the VM 2 GB RAM for anything beyond samples.

Convert any video into a compatible file with FFmpeg:

```powershell
.\tools\convert-video.ps1 -InputFile my-video.mkv -OutputFile VIDEO.MP4
```

or manually:

```bash
ffmpeg -i input.mkv -vf "scale='min(1280,iw)':'min(720,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,fps=30" \
  -c:v libx264 -profile:v high -pix_fmt yuv420p -crf 23 \
  -c:a libopus -b:a 96k -ar 48000 -ac 2 -movflags +faststart VIDEO.MP4
```

MKV with MP3 audio also works:

```bash
ffmpeg -i input.mp4 -c:v libx264 -pix_fmt yuv420p -c:a libmp3lame -b:a 128k -ar 48000 VIDEO.MKV
```

## Play your own video without rebuilding

- USB: copy `EFI/BOOT/BOOTX64.EFI` and your `VIDEO.MP4` to a FAT32 partition.
  The EFI binary is unsigned, so Secure Boot must be off to run it.
  Turn Secure Boot back on afterwards.
- ISO: rebuild only the ISO, not the player:

```powershell
py -m pip install -r tools/requirements.txt
py tools/make_iso.py target/x86_64-unknown-uefi/release/uefi-video-player.efi VIDEO.MP4 uefi-video-player.iso
```

## Build from source

```bash
rustup target add x86_64-unknown-uefi
cargo build --release
```

`.cargo/config.toml` selects the UEFI target and enables SSE/SSE2, which the
Opus decoder needs; the player enables SSE in CR0/CR4 at startup.
`vendor/rust_h264` is rust_h264 0.6.1 with one change: scalar kernels on
UEFI, because `x86_64-unknown-uefi` is soft-float and cannot compile its
SSE/SSSE3/AVX path. `wide` is pinned to 1.7.0 for the same target.

## How it works

1. UEFI firmware loads `EFI/BOOT/BOOTX64.EFI` from the FAT boot image.
2. The player scans Simple File System handles and reads `VIDEO.MP4` /
   `VIDEO.MKV` into RAM at runtime.
3. `shiguredo_mp4` or `broadcast-matroska` demuxes packets with PTS values.
4. `nanoaudio` decodes audio to 48 kHz stereo PCM; raw Opus packets from
   MP4/MKV are wrapped into a synthetic Ogg Opus stream in memory because
   nanoaudio's Opus decoder consumes Ogg.
5. The HDA driver scans PCI for class `04:03`, resets the controller,
   configures the codec over CORB/RIRB verbs (discovers a DAC-to-pin path,
   unmutes amplifiers, enables the pin/EAPD), and streams PCM from a DMA
   buffer-descriptor list. The AC97 driver does the equivalent for
   `8086:2415`.
6. `rust_h264::OrderedDecoder` decodes H.264 in decode order and emits
   frames in display order with their PTS; frames are converted from
   BT.601 YUV to RGB, scaled to fit, and blitted through GOP on a TSC clock.
