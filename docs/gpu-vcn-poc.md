# AMD VCN hardware-decode proof of concept

Goal: decode one H.264 frame on the Cezanne iGPU VCN block from UEFI and
match its pixels bit-for-bit against the existing CPU decoder. Only after
that proof should hardware decode be wired into playback, with CPU fallback
for unsupported codecs and GPUs.

Current status: that decode proof has passed on the laptop, including a
full 1920x1080 frame and inter-frame P/B sequences matching the CPU decoder
bit-for-bit. Playback still uses the CPU path, because moving decoded
frames from VRAM to system RAM fast enough for presentation is unproven:
GTT decode targets timed out, BAR0 readback was far too slow at 1080p, and
the SDMA copy proof is halted after it regressed playback latency. The
sections below record how the proof was brought up, stage by stage.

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

Stage 1 result (2026-12-29 boot): IP discovery parsed through the MM index
window. VCN is hw_id=12, version 2.2.0, bases `[0x7800, 0x7e00, 0x2403000]`
(dword offsets in BAR5; VCN registers use base index 1, so `0x7e00`).
MP1/SMU is hw_id=1, version 12.0.1, base `0x16000`. MP0/PSP is hw_id=255,
same base list, PSP ready bit set. GC is hw_id=11
version 9.3.0, MMHUB hw_id=34, SDMA0 hw_id=42.

## Step 2: SMU power probe

With those verified bases, the probe now also, in the same boot:

- reads VCN status/power/PGFSM/clock-gate/context/GPCOM registers, the
  firmware cache window BAR, and the decode ring base/size/rptr/wptr
  (offsets from amdgpu `vcn_2_0_0_offset.h`, base index 1);
- sends SMU mailbox messages through MP1 `C2PMSG_66/82/90`
  (offsets `0x282/0x292/0x29a` from the MP1 base, protocol from
  `smu_v12_0.c`): `GetSmuVersion` (0x2), `PowerUpVcn` (0xc), then
  `PowerDownVcn` (0xb) to restore the default gated state, with bounded
  polling so a dead mailbox logs a timeout instead of hanging;
- reads the VCN registers again after power-up and after power-down.

This proves the SMU path and VCN power-gating response before any
firmware load. It does not load VCN firmware, program GMC/GART, or submit
ring work yet.

## Next steps

1. PSP firmware load: allocate a TMR buffer, build the PSP command
   buffer, and load `green_sardine_vcn.bin` (Cezanne is Green Sardine;
   Renoir uses `renoir_vcn.bin`). Do not redistribute firmware blobs in
   the repository without a licence decision; a user-supplied file on the
   boot volume is the safe PoC route. Check the stage-2 log first: if the
   firmware cache BAR is already programmed, firmware may have loaded it.
2. GMC/GART page tables so the VCN ring, bitstream, and NV12 surfaces
   have GPU virtual addresses; VCN ring and doorbell setup; fence
   completion polling.
3. Submit one H.264 decode job using CPU-parsed SPS/PPS/slice data, read
   back NV12, convert with the existing renderer path, and compare frame
   hashes against `rust_h264` for the same packet.
4. Add a common hardware-decoder interface with CPU fallback, then repeat
   for Intel QuickSync, AMD dGPU, Intel Arc, and finally Nvidia NVDEC.
