# UEFI Video Player | BUILD v22

**Confirmed in VirtualBox with Intel HD Audio. Physical MSI audio is still unverified.**

## Boot the MSI Bravo 15 B5ED

1. Use the existing FAT32 test USB. Back up any old boot file, video or log you want to keep. Copy the **contents** of the included `USB` folder to the volume root. Keep the folder names below. No reformat or change to the installed OS is needed.

   | Path on the USB | Purpose |
   |---|---|
   | `\EFI\BOOT\BOOTX64.EFI` | The exact v22 application from the tested ISO |
   | `\VIDEO.MP4` | Included H.264 and Opus sample |
   | `\HDA22.LOG` | Opt-in diagnostic file with its required header |

2. Disconnect wired headphones for the first test. Boot this USB in UEFI mode with the same firmware settings used for the previous player. A one-second 1 kHz probe precedes the eight-second diagnostics screen. The video should then start with its own sound. Let playback finish and wait for the player to exit before removing the drive.
3. Report **tone yes/no** and **video sound yes/no**, and send the updated log from the drive root. If the speaker test is silent, a second boot with wired headphones plugged in from the start tests the other route. Keep the headphones off your ears during the initial tone. The file appends both runs. Avoid overwriting it with the original between boots.
4. The log is on the volume the player reads the video from. Look for `Audio diagnostics saved to HDA22.LOG`. The player only appends to an existing file beginning with `UEFI-VIDEO-HDA22` on writable media, up to 128 KiB. The first block records initialization and the probe, and the final line records the video stream after a normal stop. A header-only file means logging was not confirmed. In that case report the build, last error or last visible line. VM optical media are read-only.

## What the laptop test decides

| Reading or result | Interpretation |
|---|---|
| `BUILD v22`, `07:00.6 1022:15e3`, `1462:13ab`, `10ec:0256` | Expected AMD analog controller and Realtek codec. A different device or build invalidates the comparison. |
| `DMA PCI_MAP cpu=... bus=...` | Firmware accepted the common buffer. Different addresses show translation. Equal addresses are also valid. `legacy` means the PCI I/O protocol could not be matched. A mapping failure is reported explicitly. |
| `stream_offset=0x100 tag=5`, `SDCTL=0x500002`, `FMT=0x0011` | Expected first playback engine on GCAP 0x4401 with RUN set. A different tag in the converter readback points to a binding problem. |
| `DAC 02` and `DAC 03` with `fmt=0011 stream=50`, pin 14 ctl=40 and pin 21 ctl=c0, EAPD=02 | Expected routes for the reported topology. An absent route, mute bit, wrong selector or power error shifts attention to codec setup. |
| `errors=0` and command mode | Normal zero SET acknowledgements are counted. PIO indicates where the ring fallback began. A nonzero count or first failed verb narrows down a transport failure. |
| Probe LPIB and DMApos near 192,000 bytes, SDSTS usually 0x20 and WALCLK delta near 24,000,000 | Expected after one second at 48,000 stereo frames per second. The two positions need not match exactly. Stalled counters or status bits 0x08 or 0x10 point at stream or DMA trouble. Matching counters alone cannot establish nonzero audio at the DAC. |
| Both audible | Confirms playback on that output. The build changes multiple things, so this cannot isolate one cause. |
| Only the probe audible | The output can play a signal. Examine the second prepare, PCM refill and restart. The final queued frame count includes padding and ring look-ahead. |
| Only the video audible | Look at initial power-up and settling time. |
| Only one physical output works | Compare the two pin paths, jack sense and speaker amp. |
| Both silent with healthy counters and readbacks | v22 is insufficient. Compare against an audibly working Fedora analog stream before additional codec writes. The historical audit has the conditional read-only Fedora commands. Start with the USB log alone. |

## Changes and evidence

**VirtualBox.** In the v21 HDA log, Stream5 started twice without the read and write counters visible on the older Stream4 run. v22 uses the first playback descriptor and tag 1 on VirtualBox. With Intel HD Audio selected, the host output measurement showed the 1 kHz probe and a separate roughly 660 Hz sample signal after the diagnostic interval. The user heard both. The sample signal lasted approximately 6.4 seconds in that capture. The host decoder produced 8.01 seconds, so complete duration is unverified. The AC97 source was unchanged. The user reported AC97 audio on the earlier version and the v22 run tested HDA only.

**Physical laptop, ranked open questions.** This ranking orders follow-up checks and does not assign a proven cause.

1. **Shared controller and converter startup.** Earlier output positions advanced, but both physical routes failed with independent PCM. v22 prepares the controller before binding each unique DAC, rebinds it after the probe and gates the Raven start on FIFO readiness with a bounded wait. The earlier failed tag-5 experiment makes tag alone a weak explanation.
2. **Device-visible DMA addressing.** Earlier cache flushes and healthy LPIB weaken a simple cache explanation. v22 requests a per-device DMA mapping for the rings, descriptors, samples and position buffer. Comparing CPU and bus addresses plus position writeback tests more than LPIB alone. It cannot prove what samples left the link.
3. **ALC256 path activation and jack timing.** The speaker and headphone pins now each use one selected route, preferring separate DACs. The headphone sequence is jack-dependent. Blind coefficient overrides 0x30 and 0x35 and the extra AFG reset were removed. Fedora's earlier dump has no audibility confirmation.
4. **Board-specific hardware or unused pins.** The earlier kernel source check found no matching 1462:13ab fixup. The Windows Realtek device matches the supplied SSID. Nahimic software components alone establish no external amp requirement. A speaker-only amp would also leave the simultaneous headphone failure unexplained. No speculative GPIO, pin 1b or PCI reset changes were added.

## Source and scope

The Rust playback code implements selected HDA behavior for a polling UEFI player. It omits the Linux kernel audio framework, recording, a mixer service, unsolicited jack events, runtime power management and HDMI playback. Digital and input pins are excluded. Both analog routes can be enabled at once. No new driver crate is required. The prior controller, stream, codec and MSI quirk audit is included as historical context in `reference/HDA-Audit-v21.md`. Use this guide for v22 settings and test values.

| Rust implementation | Reference |
|---|---|
| `Hda::prepare` and `setup_stream` | [azx_pcm_prepare](https://codebrowser.dev/linux/linux/sound/hda/common/controller.c.html#152), [snd_hdac_stream_reset and snd_hdac_stream_setup](https://codebrowser.dev/linux/linux/sound/hda/core/stream.c.html#224) |
| `bind_converters`, repeated on prepare | [snd_hda_multi_out_analog_prepare](https://codebrowser.dev/linux/linux/sound/hda/common/codec.c.html#3752), [update_pcm_format and snd_hda_codec_setup_stream](https://codebrowser.dev/linux/linux/sound/hda/common/codec.c.html#1092) |
| `run_stream` on Raven | [azx_pcm_trigger](https://codebrowser.dev/linux/linux/sound/hda/common/controller.c.html#201), [snd_hdac_stream_sync](https://codebrowser.dev/linux/linux/sound/hda/core/stream.c.html#742) |
| `amp_gpio`, `init_alc256` | [alc_subsystem_id](https://codebrowser.dev/linux/linux/sound/hda/codecs/realtek/realtek.c.html#639), [alc256_init](https://codebrowser.dev/linux/linux/sound/hda/codecs/realtek/alc269.c.html#454) |
| `Dma::new` and `release` | [UEFI PCI I/O common-buffer mapping](https://uefi.org/specs/UEFI/2.10/14_Protocols_PCI_Bus_Support.html) |

## Reproduce and undo

Run from the extracted project directory with the Rust UEFI target and the Python packages in `tools/requirements.txt` installed.

```powershell
cargo build --release --locked
cargo test --manifest-path tools/host-check/Cargo.toml --target x86_64-pc-windows-msvc --test hda --release --locked
python tools/make_iso.py target/x86_64-unknown-uefi/release/uefi-video-player.efi sample/VIDEO.MP4 rebuilt.iso
```

The supplied release was built offline. Six host playback tests and nine simulated command-transport tests passed. The simulation uses a snapshot of the v22 methods and fake registers in `reference/v22_mock_transport.rs`. To run the snapshot locally, use `rustc --edition=2021 --test reference/v22_mock_transport.rs -o transport.exe` and then `.\transport.exe`. These checks do not exercise the MSI hardware. The El Torito UEFI platform ID, boot record checksum and FAT contents were validated against the release binary and sample.

The source already contains the five-file patch. The patch was checked in both directions against v21. To revert the source in a clean v22 tree use `git -c core.autocrlf=false apply -R v21-to-v22.patch`. To revert the USB, restore the saved test USB boot file or replace only the USB boot file with `rollback/v21/BOOTX64.EFI`. The v21 file is included for comparison. It was reported silent on the laptop and VirtualBox HDA.

SHA-256 of the tested EFI is `fceeafb1407ffa7a53fa7e05a8b696d513e1341eae34911d217d765131f811ad`. See `SHA256SUMS.txt` for all payload files.
