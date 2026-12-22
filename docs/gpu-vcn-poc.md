# AMD VCN hardware-decode proof of concept

Goal: decode one H.264 frame on the Cezanne iGPU VCN block from UEFI and
match its pixels bit-for-bit against the existing CPU decoder. Only after
that proof should hardware decode be wired into playback, with CPU fallback
for unsupported codecs and GPUs.

## Confirmed laptop hardware

Checked from Windows on 2026-12-29:

- iGPU: AMD Radeon Graphics, PCI `1002:1638`, subsystem `1462:13ab`,
  revision `c5`, bus 7. This is Cezanne; amdgpu lists VCN 2.2, MP0
  11.0.3, and MP1 12.0.1 for the Renoir/Cezanne family.
- dGPU: AMD Radeon RX 6500M, PCI `1002:743f`, subsystem `1462:13ab`,
  revision `c3`, bus 3. This is Navi 24 with VCN 3.0.

The iGPU is first because it owns the display path used by GOP and avoids
the extra VRAM/PCIe work of the discrete GPU.

## Step 1: read-only probe

`src/vcn_probe.rs` runs once at startup and logs to `HDA37.LOG`:

- every AMD display PCI function, class, revision, subsystem, command and
  status;
- raw BAR0-BAR5 values decoded as 32/64-bit memory or I/O BARs;
- PCI capability chain and PMCSR power state;
- when firmware already enabled memory decode, BAR5 bootstrap registers:
  IP-discovery version, `RCC_CONFIG_MEMSIZE`, `DRIVER_SCRATCH_0..2`, and
  PSP MP0 `C2PMSG_33/35/64` status values.

Safety boundary: no PCI configuration writes, no BAR sizing, no PSP or SMU
mailbox commands, no firmware loading, and no reset. The SMU MP1 mailbox
base is not guessed; it must come from IP-discovery data or verified
Renoir register-base data before any SMU access.

Run `tools/check-vcn-probe.py HDA37.LOG` after a boot. It fails unless both
expected GPUs and the PSP/IP-discovery lines are present, so one restart
produces a machine-checkable result.

## Next steps

1. Parse the IP-discovery table if firmware exposes a valid TMR offset and
   size, otherwise use verified Renoir/Cezanne register bases from amdgpu.
   Record GC, VCN, MP0, MP1, SDMA, and MMHUB bases.
2. Determine whether firmware already loaded VCN firmware or whether PSP
   must load `green_sardine_vcn.bin`. Do not redistribute firmware blobs in
   the repository without a licence decision; a user-supplied file on the
   boot volume is the safe PoC route.
3. Bring up only the minimum path: SMU power/clock request if required,
   GMC/GART page tables, VCN ring and doorbell, fence completion.
4. Submit one H.264 decode job using CPU-parsed SPS/PPS/slice data, read
   back NV12, convert with the existing renderer path, and compare frame
   hashes against `rust_h264` for the same packet.
5. Add a common hardware-decoder interface with CPU fallback, then repeat
   for Intel QuickSync, AMD dGPU, Intel Arc, and finally Nvidia NVDEC.
