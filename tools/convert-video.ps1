param(
    [Parameter(Mandatory = $true)][string]$InputFile,
    [string]$OutputFile = "VIDEO.MP4"
)

# H.264 video + Opus audio: the combination nanoaudio can decode in UEFI.
# Scale down to at most 1280x720 and cap at 30 fps for software decoding.
ffmpeg -y -i $InputFile `
    -vf "scale='min(1280,iw)':'min(720,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,fps=30" `
    -c:v libx264 -profile:v high -pix_fmt yuv420p -preset medium -crf 23 `
    -c:a libopus -b:a 96k -ar 48000 -ac 2 `
    -movflags +faststart $OutputFile
