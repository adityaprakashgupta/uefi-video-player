# UEFI Video Player

A `no_std` Rust UEFI application that plays video with sound before any operating system starts. The video file is loaded at runtime from a FAT filesystem, so replacing it does not require rebuilding the player.

## Features

- H.264/AVC decoding with SSSE3 SIMD kernels and frame-threaded decoding across CPU cores through the UEFI MP Services Protocol
- VP9 decoding with tile-column parallelism across CPU cores
- VP8 decoding for WebM files
- AV1 decoding (8/10-bit) with scalar kernels and tile threading across CPU cores
- MPEG-1/MPEG-2 and MPEG-4 Part 2 (Xvid/DivX) decoding for legacy files
- 10/12-bit rendering with BT.601, BT.709 and BT.2020 colour matrices, limited and full range
- MP4, MKV/WebM and AVI containers
- AAC, Vorbis, ALAC, AC-3, DTS, TrueHD, WMA, AMR-NB/WB, Opus, MP3, FLAC and PCM audio decoding, with multichannel downmix to stereo
- Direct HD Audio driver for physical laptops and desktops, with an ICH AC97 driver for VirtualBox/QEMU
- GOP rendering with PTS-based frame dropping, so playback stays in real time and in sync with audio even when the source frame rate is higher than the display path can sustain
- Playback controls: pause, seek, volume up to 200% with a soft limiter, mute, a toggleable progress bar and a stats-for-nerds overlay

Tested on an MSI Bravo 15 (Ryzen 7 5800H, Realtek ALC256): 1280x720 at 30 fps and 1920x1080 at 60 fps H.264 play at their native frame rate on the CPU decode path, and a 1920x1038 24 fps Matroska movie plays at its native rate with lazy background indexing.

## Supported media

- Video: H.264/AVC (8/10-bit), VP9 (8/10/12-bit), VP8, AV1 (8/10-bit), MPEG-1/MPEG-2 and MPEG-4 Part 2, with BT.601/BT.709/BT.2020 colour conversion in limited or full range as signalled by the bitstream. HEVC is not decoded.
- MP4 audio: AAC/HE-AAC, ALAC, AC-3, DTS, TrueHD, AMR-NB/WB, Opus, FLAC or MP3.
- AVI audio: MP3, AC-3, DTS, WMA v1/v2, AMR-NB/WB, AAC or PCM.
- MKV audio: AAC/HE-AAC, Vorbis, ALAC, AC-3, DTS, TrueHD, WMA v1/v2, Opus, MP3, FLAC or PCM. E-AC-3, DTS-HD extensions and WMA Pro/Lossless are not decoded; DTS plays its Core stream and TrueHD its channel presentations without Atmos object rendering.
- Playback streams from disk: the container is indexed (one small metadata entry per packet), Matroska files index lazily so a multi-hour movie starts immediately while the rest of the index builds during playback and far seeks jump through the Cues, video packets are read on demand into a reused buffer, and audio is decoded a few seconds ahead into a fixed-size PCM ring. There is no file-size cap, so multi-hour movies play from the same bounded memory as short clips. FAT32 itself limits a single file to 4 GiB; larger files need an exFAT or NTFS volume the firmware can read.

Convert a video into a compatible file with FFmpeg:

```bash
ffmpeg -i input.mkv -c:v libx264 -profile:v high -pix_fmt yuv420p -crf 20 \
  -c:a libopus -b:a 96k -ar 48000 -ac 2 -movflags +faststart VIDEO.MP4
```

Helper scripts are in `tools/convert-video.sh` and `tools/convert-video.ps1`.

## Running from USB

1. Format a USB partition as FAT32.
2. Copy the built EFI binary to `EFI/BOOT/BOOTX64.EFI` on that partition.
3. Copy video files (MP4/MKV/WEBM/AVI) to the root of the partition or a `TEST` folder. With more than one file, a picker lets you choose with Up/Down and Enter; playback returns to the picker when it ends or you press Esc. A single file plays directly.
4. Disable Secure Boot in firmware setup, since the binary is unsigned, and boot from the USB drive.
5. Re-enable Secure Boot afterwards.

## Running in VirtualBox

Build a bootable ISO containing the player and a video file:

```bash
pip install -r tools/requirements.txt
python3 tools/make_iso.py \
  target/x86_64-unknown-uefi/release/uefi-video-player.efi VIDEO.MP4 uefi-video-player.iso
```

Create a VM with type Other / Other 64-bit, at least 2048 MB RAM, EFI enabled, Secure Boot off, 64 MB video memory with VMSVGA, and Intel HD Audio or ICH AC97. Attach the ISO to the optical drive and start the VM.

## Controls

| Key | Action |
| --- | --- |
| Space / P | Play / pause |
| Right / Left | Seek +10s / -10s |
| Up / Down | Volume up / down (0-200%, soft-limited above 100%) |
| M | Mute |
| T | Show / hide progress bar |
| I | Show / hide stats overlay (codec, fps, rendered/skipped, bitrate, buffer, memory, workers) |
| Esc | Stop, back to file picker |

## Building

```bash
rustup target add x86_64-unknown-uefi
cargo build --release
```

`.cargo/config.toml` selects the UEFI target and enables SSE through SSE4.1. The player enables SSE in CR0/CR4 at startup and detects SSSE3 with CPUID before using SIMD decode kernels.

`vendor/rust_h264` is rust_h264 0.6.1 (MIT/Apache-2.0, licenses included) with changes for this environment: SIMD kernels enabled on the UEFI target with runtime CPU detection, and the frame-threaded decoder ported to `no_std` on top of an MP Services worker pool. The Symphonia Vorbis and ALAC decoders and the Symphonia AAC fallback (MPL-2.0), the oxideav-aac AAC/HE-AAC decoder (MIT, vendored as `vendor/oxideav-aac`, decoder-only; multichannel is downmixed to stereo in the player), the oxideav-ac3 AC-3 decoder (MIT), the vp9-mt VP9 decoder (Apache-2.0) and the oximedia-codec VP8 decoder (Apache-2.0, vendored as `vendor/oximedia-vp8`), the rav1d AV1 decoder (BSD-2-Clause, vendored as `vendor/rav1d`) and the oxideav MPEG-1/2 and MPEG-4 Part 2 decoders (MIT, vendored as `vendor/oxideav-mpeg12video` and `vendor/oxideav-mpeg4video`, decoder-only with serialised slice/assembly work), the oxideav-dts DTS Core decoder (MIT), the oxideav-wma WMA v1/v2 decoder (MIT), the amr-nb and amr-wb AMR decoders (Apache-2.0) and the truehd TrueHD decoder (Apache-2.0, without its Atmos object-metadata parser) are likewise vendored under `vendor/` and patched for `no_std`; only the decoders are used, demuxing is done by the player. vp9-mt tile-column jobs run on the same MP Services worker pool instead of std threads, and its AVX2 kernels are disabled on the UEFI target in favour of the scalar paths. rav1d runs with scalar kernels, spin-lock shims in place of parking_lot, and tile workers on dedicated application-processor slots with large stacks.

## Memory model

The player behaves like a small operating system for memory. At entry it reads the UEFI memory map and claims most conventional RAM as its own pool: 8-12 GiB when available, always leaving firmware a reserve for file-system, graphics, MP Services, DMA and stack allocations. Every Rust allocation is then served by the player's own allocator, so application-processor decode workers never call Boot Services to allocate or free memory. Audio DMA buffers still come from firmware PCI mapping, which is what the reserve is for.

The pool has a permanent region for the file picker and session data, and a playback epoch region for the packet index, PCM ring, decoder state and frames. The media file itself stays on disk. Within a play, free lists recycle blocks across seeks. Between plays the epoch resets, so fragmentation from one codec cannot starve the next file. Allocations still live at reset, such as codec lookup tables, are survivor-reserved at 1 MiB segment granularity instead of being reused underneath their owners.

## How it works

1. Firmware loads `EFI/BOOT/BOOTX64.EFI` and the player scans Simple File System handles for a video file.
2. The container is indexed into packet metadata (offset, length, presentation timestamp, keyframe flag) through random-access reads; packet payloads stay on disk. Matroska indexing is lazy: tracks, Cues and the first seconds are read up front, the walk continues in small budgets between frames, and a seek outside the indexed segment jumps through the Cues instead of scanning the file.
3. Audio packets are decoded on demand to 48 kHz stereo PCM, a few seconds ahead of the DAC, into a fixed-size ring. A dedicated application-processor core refills the HD Audio DMA ring from that window so video load cannot starve it.
4. H.264 pictures are decoded in parallel across cores with row-level reference synchronisation and emitted in display order.
5. Frames are converted from YUV to RGB, scaled to fit the GOP mode, and presented on a TSC-based clock. Frames that are already stale are dropped before conversion, which keeps video in sync with audio at any source frame rate.

The HD Audio driver scans PCI for class `04:03` controllers, resets the controller, discovers a DAC-to-pin path on the codec over CORB/RIRB verbs, unmutes amplifiers, enables the pin and EAPD, and streams PCM from a DMA buffer-descriptor list.

## AMD VCN hardware decode (proof of concept)

An experimental AMD VCN backend for the Cezanne integrated GPU (VCN 2.2) lives in `src/vcn_probe.rs`, with notes in `docs/gpu-vcn-poc.md`. It powers the VCN block through the SMU mailbox, loads user-supplied VCN and SDMA firmware through the PSP, and has decoded H.264 frames on the GPU whose pixels match the CPU decoder bit-for-bit, including a full 1920x1080 frame and inter-frame P/B sequences. The firmware files (`GREEN_SARDINE_VCN.BIN` and `GREEN_SARDINE_SDMA.BIN`) are not in this repository; they are read from the boot volume when present, and the proof is skipped when they are absent.

Hardware decode is not used for playback yet. Moving decoded frames from VRAM to system RAM fast enough for presentation is still unproven: direct GTT decode targets timed out, BAR0 readback was far too slow at 1080p, and the SDMA copy proof is halted after it regressed playback latency. Playback therefore stays on the proven CPU path, and GPU presentation stays disabled until a fast frame path passes both a hash check and a full-frame timing check on real hardware. AV1 also stays on the CPU, since Cezanne VCN cannot decode it, and HEVC is not decoded at all.

## Limitations

- x86_64 UEFI only. ARM systems are not supported.
- Secure Boot must be off because the binary is unsigned.
- Speaker output on some laptops needs model-specific codec settings; on such machines headphones may work while speakers stay silent.
- Seeking lands on the nearest keyframe before the target, so it is not frame-exact.
- Without MP Services in firmware the player falls back to a single core and will drop more frames.
- HEVC is not decoded, and AV1 decoding is CPU-only with scalar kernels, so high-resolution AV1 can lag.
- The AMD VCN hardware decode path is a gated proof of concept, not the playback path; see the section above.
