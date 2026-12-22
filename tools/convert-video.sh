#!/usr/bin/env bash
set -euo pipefail
input="${1:?usage: convert-video.sh INPUT [VIDEO.MP4]}"
output="${2:-VIDEO.MP4}"
# H.264 video + Opus audio: the combination nanoaudio can decode in UEFI.
ffmpeg -y -i "$input" \
  -vf "scale='min(1280,iw)':'min(720,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,fps=30" \
  -c:v libx264 -profile:v high -pix_fmt yuv420p -preset medium -crf 23 \
  -c:a libopus -b:a 96k -ar 48000 -ac 2 \
  -movflags +faststart "$output"
