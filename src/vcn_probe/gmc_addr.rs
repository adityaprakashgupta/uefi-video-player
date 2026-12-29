//! Pure GMC address helpers for the GTT system-memory target.
//!
//! Kernel model (amdgpu_gmc.c, gfxhub_v1_0.c, mmhub_v1_0.c): the
//! VM_CONTEXT0 page-table base register does not take the page
//! table's MC address. It takes the physical address
//! `table_addr - vram_start + vram_base_offset`, masked to page
//! alignment, with the valid bit set. `vram_base_offset` is
//! `MC_VM_FB_OFFSET << 24` from the GC block (the physical address
//! of the APU VRAM carveout); on this laptop the MC framebuffer
//! base is 0xf400000000, so writing the MC address put the walker
//! at a physical address that does not exist and the stage-5 GTT
//! decode fence timed out with the target untouched and no MMHub
//! fault. The MMHub system-aperture default address uses the same
//! MC-to-PA conversion. These helpers are pure so they can be
//! host-tested before any boot test:
//! `rustc --edition 2021 --test src/vcn_probe/gmc_addr.rs`.

/// GC register offsets (gc_9_0_offset.h, dword indices). The base
/// index they belong to is not assumed: the caller reads them from
/// every GC discovery base and only trusts a base whose
/// FB_LOCATION registers reproduce the MMHub framebuffer range.
pub const GC_MC_VM_FB_OFFSET: u32 = 0x096b;
pub const GC_MC_VM_FB_LOCATION_BASE: u32 = 0x0980;
pub const GC_MC_VM_FB_LOCATION_TOP: u32 = 0x0981;

/// FB_LOCATION base/top fields are 24 bits wide, in 16 MiB units.
pub const FB_LOCATION_MASK: u32 = 0x00ff_ffff;

/// amdgpu_gmc_vram_mc2pa: MC address to physical address.
pub fn vram_mc2pa(mc_addr: u64, vram_start: u64, vram_base_offset: u64) -> u64 {
    mc_addr
        .wrapping_sub(vram_start)
        .wrapping_add(vram_base_offset)
}

/// Page-table base register value for a VRAM-resident GART table:
/// physical address, page-aligned, valid bit set. This matches
/// gfxhub_v1_0_init_gart_pt_regs; amdgpu_gmc_pd_addr reaches the
/// same value through get_vm_pde for a VRAM page-directory BO.
pub fn gart_pt_base(table_mc: u64, vram_start: u64, vram_base_offset: u64) -> u64 {
    (vram_mc2pa(table_mc, vram_start, vram_base_offset) & 0x0000_ffff_ffff_f000) | 1
}

/// MMHub default-address register pair (LSB, MSB) for a physical
/// page address, as mmhub_v1_0_init_system_aperture_regs writes
/// them: value >> 12 and value >> 44.
pub fn default_addr_regs(phys_addr: u64) -> (u32, u32) {
    ((phys_addr >> 12) as u32, (phys_addr >> 44) as u32)
}

/// Whether a default-address register pair should be rewritten:
/// firmware left it zero, or it still holds the old MC-address
/// encoding this probe used before the PA conversion.
pub fn default_regs_need_fix(current: (u32, u32), scratch_mc: u64) -> bool {
    current == (0, 0) || current == default_addr_regs(scratch_mc)
}

/// One GART PTE for a system-memory page: physical page | VALID |
/// SYSTEM | SNOOPED | EXECUTABLE | READABLE | WRITEABLE |
/// MTYPE_UC << 57. gmc_v9_0_gart_init sets gart_pte_flags to
/// AMDGPU_PTE_MTYPE_VG10(MTYPE_UC) | AMDGPU_PTE_EXECUTABLE
/// (MTYPE_UC is 3) and the bind path adds the rest.
pub fn gtt_pte(phys_page: u64) -> u64 {
    (phys_page & !0xfff) | 0x77 | (3u64 << 57)
}

/// One user-VM PTE for a system-memory page, the encoding a
/// normal Linux/Mesa BO gets on Cezanne: physical page | VALID |
/// SYSTEM | SNOOPED | EXECUTABLE | READABLE | WRITEABLE, with
/// the MTYPE field left clear. gmc_v9_0_get_coherence_flags
/// (GC 9.3 default branch) picks MTYPE_NC (0) and snoop=true
/// for a non-VRAM BO unless coherent/uncached GEM flags were
/// requested; MTYPE_UC is only the GART-table encoding above.
/// The 2026-12-29 VMID1 boots hung on the decode target, the
/// first and only SYSTEM-bit PTE accessed, with UC copied from
/// the GART style, while every UC VRAM PTE worked.
pub fn user_vm_system_pte(phys_page: u64) -> u64 {
    (phys_page & !0xfff) | 0x77
}

/// AGP aperture placement, amdgpu_gmc_agp_location for the
/// fb-after-gart layout: the hole before FB (16 GiB aligned)
/// against the hole after FB up to the 40-bit MC mask. Returns
/// (agp_start, agp_end). mmhub_v1_0_init_system_aperture_regs
/// then programs AGP_BOT=agp_start>>24, AGP_TOP=agp_end>>24,
/// SYSTEM_APERTURE_LOW=min(fb_start, agp_start)>>18 and, on
/// Renoir/Green Sardine, HIGH=max((fb_end>>18)+1, agp_end>>18).
/// Linux enables this aperture on Cezanne (gmc_v9_0 calls
/// amdgpu_gmc_agp_location unless amdgpu_agp=0); disabling it
/// and starting the system aperture at FB was a deviation.
pub fn agp_location(fb_start: u64, fb_end: u64, gart_end: u64) -> (u64, u64) {
    const SIXTEEN_GB: u64 = 16 << 30;
    const MC_MASK: u64 = (1 << 40) - 1;
    let align16 = |v: u64| (v + SIXTEEN_GB - 1) & !(SIXTEEN_GB - 1);
    let size_bf = (fb_start & !(SIXTEEN_GB - 1)).saturating_sub(align16(gart_end + 1));
    let size_af = (MC_MASK + 1).saturating_sub(align16(fb_end + 1));
    if size_bf > size_af {
        let start = gart_end + 1;
        (start, start + size_bf - 1)
    } else {
        let start = fb_end + 1;
        (start, start + size_af - 1)
    }
}

/// One PTE for a VRAM carveout page in a userspace VM: physical
/// page | VALID | EXECUTABLE | READABLE | WRITEABLE |
/// MTYPE_UC<<57. The SYSTEM and SNOOPED bits of gtt_pte are for
/// system-memory pages only (amdgpu_vm.h flag definitions); a
/// VRAM BO mapping carries neither. MTYPE_UC keeps the VCN
/// firmware, which writes DPB/target through this mapping, out
/// of any L2-cached view the CPU MM_INDEX writes would miss.
pub fn vram_pte(phys_page: u64) -> u64 {
    (phys_page & !0xfff) | 0x71 | (3u64 << 57)
}

/// VM_CONTEXT1_CNTL for the kernel-shaped user VM on Cezanne.
/// gmc_v9_0 sw_init adjusts the VM to 256 TiB, block size 9,
/// max level 3 for GC 9.3 (Renoir/Green Sardine), so
/// amdgpu_vm_adjust_size leaves num_level=3, root PDB2,
/// block_size=9 and max_pfn=2^36; translate_further is only
/// set for GC 9.4.2. mmhub_v1_0_setup_vmid_config therefore
/// programs contexts 1-15 with ENABLE_CONTEXT=1,
/// PAGE_TABLE_DEPTH=3, PAGE_TABLE_BLOCK_SIZE=9-9=0 and every
/// *_PROTECTION_FAULT_ENABLE_DEFAULT=1 (mmhub_1_0_sh_mask.h:
/// depth bits 1-2, block size bits 3-6, fault defaults at
/// bits 10, 12, 14, 16, 18, 20, 22). The retry field is
/// cleared here even though Linux keeps it set on GC 9.3:
/// Linux pairs retry with an IH fault handler, this probe
/// has none, and the 2026-12-29 boots hung silently with
/// fault_status=0 and the scratch page untouched, exactly
/// what an infinitely retried target fault looks like.
/// Clearing it (as ctx0 already does) makes a faulting
/// access latch fault_status/fault_addr and complete
/// through the default page instead of wedging firmware.
/// The single-level depth-0 VMID1 table
/// is not a shape Linux ever programs for a user VM, and the
/// 2026-12-29 boot with it created a session and wrote the
/// DPB but hung on the system-RAM decode target with no
/// MMHub fault, so the proof now uses the real hierarchy.
pub fn ctx1_cntl_kernel(current: u32) -> u32 {
    const FAULT_DEFAULTS: u32 = (1 << 10)
        | (1 << 12)
        | (1 << 14)
        | (1 << 16)
        | (1 << 18)
        | (1 << 20)
        | (1 << 22);
    (current & !(0b11 << 1) & !(0b1111 << 3) & !(1 << 7)) | 1 | (3 << 1) | FAULT_DEFAULTS
}

/// One page-directory entry pointing at a VRAM-resident child
/// table, encoded the way amdgpu_vm_pde_update plus
/// gmc_v9_0_get_vm_pde encode it for Cezanne. Base flags come
/// from amdgpu_ttm_tt_pde_flags: page-table BOs are USWC
/// (amdgpu_vm_pt_create), not ttm_cached, so a VRAM child
/// carries VALID only, no SNOOPED and no SYSTEM.
/// get_vm_pde converts the MC address to a physical address
/// (done by the caller here, which passes the carveout
/// physical page) and then returns immediately when
/// translate_further is false, which it is on Renoir/Green
/// Sardine: the block-fragment-size and translate-further
/// bits are only added in translate-further mode (Raven
/// legacy), where PAGE_TABLE_DEPTH is reduced by one to
/// compensate. With depth 3 programmed, the walker knows
/// the full hierarchy and child PDEs are plain pointers.
/// PDE format (gmc_v9_0.c): bits 63:59 block fragment size,
/// 54 P, 47:6 physical base, bit 2 C, bit 1 system,
/// bit 0 valid.
pub fn vm_pde(child_phys_page: u64) -> u64 {
    (child_phys_page & 0x0000_ffff_ffff_f000) | 1
}

/// Cleared-entry encodings from amdgpu_vm_pt_clear: entries
/// in a page directory are cleared to AMDGPU_PDE_PTE
/// (bit 54) with address zero, and leaf PTB entries to
/// AMDGPU_PTE_EXECUTABLE (bit 4) only, the GMC9 fault
/// priority workaround. Zero-filled tables are not the
/// kernel shape.
pub const VM_PDE_CLEARED: u64 = 1 << 54;
pub const VM_PTE_CLEARED: u64 = 1 << 4;

/// Byte offset of a VA's leaf PTE inside the probe's packed
/// 4-level tables, relative to the PDB2 base. Layout: PDB2
/// at +0, PDB1 at +0x1000, PDB0 at +0x2000, then one PTB per
/// PDB0 entry used (VA < 16 MiB, so PDB0 indices 0..8) at
/// +0x3000 + index*0x1000. With block_size=9 each PTB covers
/// 512 pages (2 MiB): PDB0 index is VA>>21, PTB index is
/// (VA>>12)&0x1ff, matching amdgpu_vm_pt_level_shift.
pub fn vm_leaf_pte_offset(va: u64) -> u64 {
    0x3000 + ((va >> 21) & 0x1ff) * 0x1000 + ((va >> 12) & 0x1ff) * 8
}

/// MC_VM_MX_L1_TLB_CNTL exactly as mmhub_v1_0_init_tlb_regs
/// leaves it (mmhub_1_0_sh_mask.h): ENABLE_L1_TLB bit 0,
/// SYSTEM_ACCESS_MODE bits 3-4 set to 3 (NOT_IN_SYS: addresses
/// outside the system aperture go through the page table),
/// SYSTEM_APERTURE_UNMAPPED_ACCESS bit 5 cleared,
/// ENABLE_ADVANCED_DRIVER_MODEL bit 6, MTYPE bits 11-12 set to
/// MTYPE_UC (3, vega10_enum.h), ATC_EN bit 13. Firmware on this
/// laptop leaves SYSTEM_ACCESS_MODE, the advanced model and
/// MTYPE at zero (0x00002501), so the kernel value is 0x00003d59;
/// the ECO_BITS field (bits 7-10) is firmware state the kernel
/// preserves, and so does this helper.
pub fn l1_tlb_cntl_kernel(current: u32) -> u32 {
    (current & !((0b11 << 3) | (1 << 5) | (0b11 << 11)))
        | 1
        | (3 << 3)
        | (1 << 6)
        | (3 << 11)
        | (1 << 13)
}

/// VM_L2_CNTL exactly as mmhub_v1_0_init_cache_regs leaves it
/// (mmhub_1_0_sh_mask.h): ENABLE_L2_CACHE bit 0 and
/// ENABLE_L2_FRAGMENT_PROCESSING bit 1 set,
/// L2_PDE0_CACHE_TAG_GENERATION_MODE bit 8 and
/// PDE_FAULT_CLASSIFICATION bit 18 cleared,
/// CONTEXT1_IDENTITY_ACCESS_MODE bits 19-20 set to 1,
/// IDENTITY_MODE_FRAGMENT_SIZE bits 21-25 cleared. Firmware
/// 0x00080602 becomes 0x00080603; every other bit is preserved.
pub fn l2_cntl_kernel(current: u32) -> u32 {
    (current & !((1 << 8) | (1 << 18) | (0b11 << 19) | (0b11111 << 21)))
        | 0b11
        | (1 << 19)
}

/// VM_L2_CNTL3 exactly as mmhub_v1_0_init_cache_regs leaves it
/// for the non-translate-further case (this APU): the kernel
/// starts from regVM_L2_CNTL3_DEFAULT 0x80100007, sets
/// BANK_SELECT (bits 0-5) to 9 and L2_CACHE_BIGK_FRAGMENT_SIZE
/// (bits 15-19) to 6. Firmware leaves the bare default, whose
/// bank select 7 and fragment size 0 do not match the L2 cache
/// geometry the walker was built for.
pub fn l2_cntl3_kernel() -> u32 {
    (0x8010_0007 & !0x3f & !(0b11111 << 15)) | 9 | (6 << 15)
}

/// VM_L2_CNTL4 exactly as mmhub_v1_0_init_cache_regs leaves it
/// when XGMI is not connected to the CPU (this APU): start from
/// regVM_L2_CNTL4_DEFAULT 0x000000c1 and clear
/// VMC_TAP_PDE_REQUEST_PHYSICAL bit 6 and
/// VMC_TAP_PTE_REQUEST_PHYSICAL bit 7, so page-table requests
/// are not forced physical. Firmware leaves both bits set.
pub fn l2_cntl4_kernel() -> u32 {
    0x0000_00c1 & !(1 << 6) & !(1 << 7)
}

/// VM_L2_PROTECTION_FAULT_CNTL2 with the one field
/// mmhub_v1_0_init_system_aperture_regs sets:
/// ACTIVE_PAGE_MIGRATION_PTE_READ_RETRY bit 18
/// (mmhub_1_0_sh_mask.h). All other bits are preserved.
pub fn fault_cntl2_kernel(current: u32) -> u32 {
    current | (1 << 18)
}

/// VM_CONTEXT0_CNTL with the mmhub_v1_0_enable_system_domain
/// fields (mmhub_1_0_sh_mask.h; Cezanne takes the default
/// mmhub_v1_0 funcs, v1_7 is MMHUB 9.4.2 only): ENABLE_CONTEXT
/// bit 0 set, PAGE_TABLE_DEPTH bits 1-2 zero, and
/// RETRY_PERMISSION_OR_INVALID_PAGE_FAULT bit 7 cleared. The
/// kernel leaves PAGE_TABLE_BLOCK_SIZE bits 3-6 alone; firmware
/// already has them zero for the single-level GART table, and
/// clearing them keeps that state explicit. Firmware
/// leaves the retry bit set (0x007ffe81 on this laptop); with it
/// set, a permission/invalid-page fault is retried instead of
/// completing, which matches the stage-5 GTT decode fence timing
/// out while the MMHub fault registers show the VCN write faulting
/// on the target page. The fault interrupt/default enable bits
/// above bit 8 are firmware state and are preserved.
pub fn ctx0_cntl_kernel(current: u32) -> u32 {
    (current & !0xfe) | 1
}

/// VM_INVALIDATE_ENG17_REQ value for a VMID, as
/// gmc_v9_0_get_invalidate_req builds it with the
/// mmhub_1_0_sh_mask.h field positions: PER_VMID_INVALIDATE_REQ
/// bits 0-15 (1 << vmid), FLUSH_TYPE bits 16-17 (0, legacy),
/// INVALIDATE_L2_PTES bit 18, INVALIDATE_L2_PDE0 bit 19,
/// INVALIDATE_L2_PDE1 bit 20, INVALIDATE_L2_PDE2 bit 21,
/// INVALIDATE_L1_PTES bit 22, CLEAR_PROTECTION_FAULT_STATUS_ADDR
/// bit 23 clear, LOG_REQUEST bit 24 clear. The firmware value
/// logged on this laptop before any flush, 0x017c0000, is the
/// same invalidate bits plus LOG_REQUEST with the per-VMID bits
/// already cleared by hardware, which confirms the layout.
pub fn eng17_invalidate_req(vmid: u32) -> u32 {
    (1u32 << vmid) | (0b11111 << 18)
}

/// ENG17 request invalidating every VMID at once: all sixteen
/// PER_VMID_INVALIDATE_REQ bits plus the same L1/L2 invalidate
/// bits. The GART setup runs before the VCN firmware starts, so
/// no VMID can hold a live translation yet; flushing all of them
/// removes any stale firmware-era entry regardless of which VMID
/// the decode engine later presents, instead of assuming VMID 0.
pub fn eng17_invalidate_req_all() -> u32 {
    0xffff | (0b11111 << 18)
}

/// One VCN decode-ring register write, exactly as
/// vcn_v2_0_dec_ring_emit_wreg emits it: GPCOM data0 = reg << 2,
/// data1 = val, cmd = VCN_DEC_KMD_CMD | VCN_DEC_CMD_WRITE_REG << 1
/// (amdgpu_vcn.h: KMD 0x80000000, WRITE_REG 4). Internal offsets:
/// data0 0x504, data1 0x505, cmd 0x503.
pub fn vcn_emit_wreg(reg: u32, val: u32) -> [u32; 6] {
    [0x504, reg << 2, 0x505, val, 0x503, 0x8000_0000 | (4 << 1)]
}

/// One VCN decode-ring register wait, exactly as
/// vcn_v2_0_dec_ring_emit_reg_wait emits it: data0 = reg << 2,
/// data1 = val, gp_scratch8 (0x54a) = mask, cmd =
/// VCN_DEC_KMD_CMD | VCN_DEC_CMD_REG_READ_COND_WAIT << 1
/// (REG_READ_COND_WAIT is 6).
pub fn vcn_emit_reg_wait(reg: u32, val: u32, mask: u32) -> [u32; 8] {
    [
        0x504,
        reg << 2,
        0x505,
        val,
        0x54a,
        mask,
        0x503,
        0x8000_0000 | (6 << 1),
    ]
}

/// The in-ring VM flush Linux emits before every VCN decode IB
/// (amdgpu_ib_schedule -> amdgpu_vm_flush ->
/// vcn_v2_0_dec_ring_emit_vm_flush -> gmc_v9_0_emit_flush_gpu_tlb,
/// then the PT-base register wait). Cezanne uses the default
/// mmhub_v1_0 funcs (gmc_v9_0_set_mmhub_funcs only picks v1_7 for
/// MMHUB 9.4.2), and the MMHub invalidate semaphore form applies
/// on MMHUB0. Sequence: acquire the engine semaphore by reg-wait
/// (a read of 1 is the acquire), write PT base lo/hi, write the
/// invalidate request and wait for its ack bit, release the
/// semaphore, then wait for the PT base write to land. Register
/// offsets are relative to the MMHub discovery base, in the same
/// segment this probe already uses: semaphore block ends at ENG17
/// 0x6e2, request block at 0x6f4, ack block at 0x706 (18 engines,
/// eng_distance 1), PT base lo/hi at 0x72b/0x72c with
/// ctx_addr_distance 2. The engine is the ring's vm_inv_eng in
/// Linux (allocated per ring, never 17, which is reserved for
/// GART MMIO flushes); this probe has one ring and uses engine 4,
/// the first engine amdgpu_gmc_allocate_vm_inv_eng hands out.
pub fn vcn_vm_flush_dwords(mmhub_base: u32, pt_base: u64, vmid: u32, eng: u32) -> [u32; 48] {
    let sem = mmhub_base + 0x6d1 + eng;
    let req = mmhub_base + 0x6e3 + eng;
    let ack = mmhub_base + 0x6f5 + eng;
    let pt_lo = mmhub_base + 0x72b + 2 * vmid;
    let pt_hi = pt_lo + 1;
    let mut out = [0u32; 48];
    out[0..8].copy_from_slice(&vcn_emit_reg_wait(sem, 1, 1));
    out[8..14].copy_from_slice(&vcn_emit_wreg(pt_lo, pt_base as u32));
    out[14..20].copy_from_slice(&vcn_emit_wreg(pt_hi, (pt_base >> 32) as u32));
    out[20..26].copy_from_slice(&vcn_emit_wreg(req, eng17_invalidate_req(vmid)));
    out[26..34].copy_from_slice(&vcn_emit_reg_wait(ack, 1 << vmid, 1 << vmid));
    out[34..40].copy_from_slice(&vcn_emit_wreg(sem, 0));
    out[40..48].copy_from_slice(&vcn_emit_reg_wait(pt_lo, pt_base as u32, 0xffff_ffff));
    out
}

/// Reassemble a 64-bit register or PTE value read back as two
/// 32-bit halves, low half first.
pub fn join_lo_hi(lo: u32, hi: u32) -> u64 {
    (lo as u64) | ((hi as u64) << 32)
}

/// Pick `vram_base_offset` from GC candidate reads. Each candidate
/// is (fb_location_base_raw, fb_location_top_raw, fb_offset_raw)
/// read from one discovery base. A candidate only counts when its
/// FB_LOCATION fields reproduce the expected MMHub range, which
/// proves the base index instead of guessing it. All matching
/// candidates must agree on the offset, and the offset must be a
/// plausible APU carveout physical address: nonzero (zero is the
/// discrete-card value and would point the walker into low RAM)
/// and below 1 TiB.
pub fn select_vram_base_offset(
    candidates: &[(u32, u32, u32)],
    expected_fb_base: u32,
    expected_fb_top: u32,
) -> Option<u64> {
    let mut selected: Option<u32> = None;
    for &(loc_base, loc_top, fb_offset) in candidates {
        if loc_base & FB_LOCATION_MASK != expected_fb_base & FB_LOCATION_MASK
            || loc_top & FB_LOCATION_MASK != expected_fb_top & FB_LOCATION_MASK
        {
            continue;
        }
        match selected {
            None => selected = Some(fb_offset),
            Some(prev) if prev == fb_offset => {}
            Some(_) => return None,
        }
    }
    let vram_base_offset = (selected? as u64) << 24;
    if vram_base_offset == 0 || vram_base_offset >= (1u64 << 40) {
        return None;
    }
    Some(vram_base_offset)
}

/// x86 PAT helpers for the BAR0 write-combining readback proof.
/// Linux maps the visible VRAM aperture write-combining
/// (amdgpu_device.c: ioremap_wc(aper_base, visible_vram_size))
/// and programs the PAT MSR itself in arch/x86/mm/pat.c
/// pat_init: entry 1 and entry 5 become WC (memory type 1),
/// selected by PTE bits PAT|PCD|PWT = 001, i.e. pgprot_writecombine
/// sets only PWT (bit 3). UEFI firmware leaves the aperture
/// uncacheable, which measured ~500 ms per 1080p frame readback
/// on this laptop (2026-12-29); WC is the mapping Linux uses
/// for exactly this aperture. These helpers only compute
/// values; the caller logs firmware state, applies, times,
/// and restores.

/// One 8-bit entry of IA32_CR_PAT (MSR 0x277).
pub fn pat_entry(pat_msr: u64, index: u32) -> u8 {
    (pat_msr >> ((index & 7) * 8)) as u8
}

/// PAT MSR with entries 1 and 5 set to WC (type 1), every
/// other entry preserved from firmware. Linux pat_init sets
/// the full table; preserving the rest is the conservative
/// form for a UEFI app that must hand the machine back.
pub fn pat_msr_with_wc(pat_msr: u64) -> u64 {
    let clear = !(0xffu64 << 8) & !(0xffu64 << 40);
    (pat_msr & clear) | (1u64 << 8) | (1u64 << 40)
}

/// Cache-type index a leaf entry selects: PAT|PCD|PWT. The
/// PAT bit is bit 7 in a 4 KiB PTE and bit 12 in a large-page
/// PDE; PCD is bit 4 and PWT is bit 3 in both.
pub fn pte_cache_index(entry: u64, large: bool) -> u32 {
    let pat_bit = if large { 12 } else { 7 };
    (((entry >> pat_bit) & 1) as u32) << 2
        | (((entry >> 4) & 1) as u32) << 1
        | ((entry >> 3) & 1) as u32
}

/// Leaf entry rewritten to select PAT entry 1 (WC once
/// pat_msr_with_wc is applied): PAT and PCD cleared, PWT set,
/// address and every other flag preserved.
pub fn pte_set_wc(entry: u64, large: bool) -> u64 {
    let pat_bit = if large { 12 } else { 7 };
    (entry & !(1u64 << pat_bit) & !(1u64 << 4)) | (1u64 << 3)
}

/// 4-level page-walk indices for an identity-mapped address:
/// (PML4, PDPT, PD, PT), each 9 bits.
pub fn page_walk_indices(addr: u64) -> (usize, usize, usize, usize) {
    (
        ((addr >> 39) & 0x1ff) as usize,
        ((addr >> 30) & 0x1ff) as usize,
        ((addr >> 21) & 0x1ff) as usize,
        ((addr >> 12) & 0x1ff) as usize,
    )
}

/// SDMA packet builders (vega10_sdma_pkt_open.h, sdma_v4_0.c).
/// Header: op in bits 7:0, sub-op in bits 15:8. Ops: NOP 0,
/// COPY 1, WRITE 2, FENCE 5, TRAP 6. Sub-ops: COPY_LINEAR 0,
/// WRITE_LINEAR 0.
pub const SDMA_OP_NOP: u32 = 0;
pub const SDMA_OP_COPY: u32 = 1;
pub const SDMA_OP_WRITE: u32 = 2;
pub const SDMA_OP_FENCE: u32 = 5;
pub const SDMA_OP_TRAP: u32 = 6;

/// COPY_LINEAR count field is 22 bits holding bytes - 1
/// (SDMA_PKT_COPY_LINEAR_COUNT_count_mask 0x003fffff), so one
/// packet copies at most 4 MiB.
pub const SDMA_COPY_MAX_BYTES: u32 = 0x40_0000;

/// sdma_v4_0_vm_copy_pte packet: header, bytes - 1, endian-swap
/// parameter 0, source lo/hi, destination lo/hi. Addresses are
/// GPU addresses: MC for VRAM, GART aperture VA for system RAM.
pub fn sdma_copy_linear_packet(src: u64, dst: u64, bytes: u32) -> [u32; 7] {
    debug_assert!(bytes >= 1 && bytes <= SDMA_COPY_MAX_BYTES);
    [
        SDMA_OP_COPY,
        bytes - 1,
        0,
        src as u32,
        (src >> 32) as u32,
        dst as u32,
        (dst >> 32) as u32,
    ]
}

/// Ring-test WRITE_LINEAR packet (sdma_v4_0_ring_test_ib):
/// header, address lo/hi, count - 1 dwords, then data. One
/// dword here, padded with NOPs to the kernel's 8-dword IB.
pub fn sdma_write_linear_packet(addr: u64, value: u32) -> [u32; 5] {
    [
        SDMA_OP_WRITE,
        addr as u32,
        (addr >> 32) as u32,
        0,
        value,
    ]
}

/// sdma_v4_0_ring_emit_fence: FENCE header, address lo/hi,
/// sequence low dword. The caller appends TRAP separately,
/// like the kernel fence emit does.
pub fn sdma_fence_packet(addr: u64, seq: u32) -> [u32; 4] {
    [
        SDMA_OP_FENCE,
        addr as u32,
        (addr >> 32) as u32,
        seq,
    ]
}

/// TRAP packet: header plus interrupt context 0.
pub fn sdma_trap_packet() -> [u32; 2] {
    [SDMA_OP_TRAP, 0]
}

/// sdma_v4_0_ring_emit_wreg: SRBM_WRITE (op 14) with byte_en
/// 0xf at header shift 28, register dword offset, value
/// (vega10_sdma_pkt_open.h SDMA_PKT_SRBM_WRITE).
pub fn sdma_emit_wreg(reg: u32, value: u32) -> [u32; 3] {
    [14 | (0xf << 28), reg & 0x3_ffff, value]
}

/// sdma_v4_0_ring_emit_reg_wait: POLL_REGMEM (op 8), func 3
/// (equal) at header shift 28, register byte address (dword
/// offset << 2), 0, reference, mask, retry 0xfff at shift 16
/// with poll interval 10.
pub fn sdma_emit_reg_wait(reg: u32, value: u32, mask: u32) -> [u32; 6] {
    [8 | (3 << 28), reg << 2, 0, value, mask, (0xfff << 16) | 10]
}

/// In-ring VM flush for an SDMA job touching translated memory,
/// the SDMA-packet form of gmc_v9_0_emit_flush_gpu_tlb that
/// Linux emits before every SDMA job (amdgpu_ib_schedule ->
/// amdgpu_vm_flush -> sdma_v4_0_ring_emit_vm_flush): rewrite
/// PT base lo/hi, write the invalidate request, wait for its
/// ack bit, wait for the PT base write. No semaphore acquire/
/// release: gmc_v9_0_use_invalidate_semaphore only enables it
/// for MMHub under SR-IOV VF, so bare-metal Linux never emits
/// it. The first version of this proof included the semaphore
/// and stage D still timed out with rptr exactly on the COPY
/// packet and the copy engine/UTCL1 idle, so match the
/// bare-metal sequence exactly instead of the SR-IOV one.
/// Engine 5 here: never 17 (GART MMIO flush), distinct from
/// the VCN ring's engine 4.
pub fn sdma_vm_flush_packets(mmhub_base: u32, pt_base: u64, vmid: u32, eng: u32) -> [u32; 21] {
    let req = mmhub_base + 0x6e3 + eng;
    let ack = mmhub_base + 0x6f5 + eng;
    let pt_lo = mmhub_base + 0x72b + 2 * vmid;
    let pt_hi = pt_lo + 1;
    let mut out = [0u32; 21];
    out[0..3].copy_from_slice(&sdma_emit_wreg(pt_lo, pt_base as u32));
    out[3..6].copy_from_slice(&sdma_emit_wreg(pt_hi, (pt_base >> 32) as u32));
    out[6..9].copy_from_slice(&sdma_emit_wreg(req, eng17_invalidate_req(vmid)));
    out[9..15].copy_from_slice(&sdma_emit_reg_wait(ack, 1 << vmid, 1 << vmid));
    out[15..21].copy_from_slice(&sdma_emit_reg_wait(pt_lo, pt_base as u32, 0xffff_ffff));
    out
}

/// Golden-register read-modify-write, matching
/// amdgpu_device_program_register_sequence: bits outside the
/// mask survive from the current value, the table value is
/// ORed in unmasked (several SDMA golden entries carry value
/// bits outside their mask, e.g. UTCL1_WATERMK).
pub fn golden_rmw(current: u32, mask: u32, value: u32) -> u32 {
    (current & !mask) | value
}

/// NBIO BIF_SDMA0_DOORBELL_RANGE value, same field layout the
/// proven MMSCH0 range programming uses: OFFSET (doorbell
/// dword index) at shift 2 mask 0x0ffc, SIZE at shift 16
/// mask 0x001f_0000. Kernel: OFFSET = ring doorbell_index
/// (0x1e0 for SDMA engine 0), SIZE = sdma_doorbell_range (4
/// dwords on the Vega10/Renoir assignment).
pub fn sdma_doorbell_range_value(current: u32, index_dw: u32, size_dw: u32) -> u32 {
    (current & !0x001f_0ffc) | ((index_dw & 0x3ff) << 2) | ((size_dw & 0x1f) << 16)
}

/// SDMA0_GFX_DOORBELL_OFFSET value: OFFSET field shift 2,
/// mask 0x0ffffffc, programmed with the doorbell dword index.
pub fn sdma_gfx_doorbell_offset_value(current: u32, index_dw: u32) -> u32 {
    (current & !0x0fff_fffc) | ((index_dw << 2) & 0x0fff_fffc)
}

/// SDMA0_GFX_RB_CNTL for a ring of `ring_bytes`: RB_SIZE field
/// (shift 1, mask 0x3e) takes order_base_2(ring_bytes / 4),
/// RPTR_WRITEBACK_ENABLE (bit 12) set, RB_ENABLE (bit 0) and
/// RB_VMID (bits 27:24) left for the caller, swap bits clear
/// on little-endian. Mirrors sdma_v4_0_gfx_resume.
pub fn sdma_rb_cntl(current: u32, ring_bytes: u32) -> u32 {
    let rb_size = (ring_bytes / 4).trailing_zeros();
    let mut cntl = current & !0x3e;
    cntl |= (rb_size << 1) & 0x3e;
    cntl |= 1 << 12;
    cntl
}

/// Ring write pointer as the hardware/doorbell sees it: byte
/// offset, software dword pointer shifted left by 2
/// (sdma_v4_0_ring_set_wptr).
pub fn sdma_wptr_bytes(wptr_dw: u32) -> u32 {
    wptr_dw << 2
}

/// True when the half-open byte ranges [a_off, a_off+a_len) and
/// [b_off, b_off+b_len) share any byte. Used to refuse staging a
/// second PSP firmware payload over the first: the green_sardine
/// VCN ucode is 406,976 bytes, so staging SDMA 384 KiB after it
/// silently overwrote its tail and PSP rejected the load.
pub fn ranges_overlap(a_off: u64, a_len: u64, b_off: u64, b_len: u64) -> bool {
    a_len > 0 && b_len > 0 && a_off < b_off + b_len && b_off < a_off + a_len
}

/// Whether a PSP LOAD_IP_FW for SDMA counts as loaded. Linux
/// `psp_cmd_submit_buf` (amdgpu_psp.c) decides success from the
/// fence plus `resp.status == 0` only; it copies `resp.fw_addr`
/// into `ucode->tmr_mc_addr` unconditionally and never checks that
/// it lands inside the TMR. Only VCN consumes that address (its
/// LMI VCPU cache BAR in `vcn_v*_mc_resume`); SDMA start never
/// reads it, and on Cezanne PSP returns fw_addr=0 for SDMA0 with
/// resp_status=0. Gating SDMA on an in-TMR fw_addr therefore
/// skipped a firmware load PSP had already accepted.
pub fn sdma_firmware_loaded(submit_ok: bool, _resp_fw_addr: u64) -> bool {
    submit_ok
}

/// Whether the staged SDMA proof may run before the picker.
/// It is gated off after the 2026-12-29 latency regression:
/// boots where the proof did not run held CPU decode near
/// 600 us/frame, while boots where its system-RAM copy
/// wedged rose to about 2000 us/frame with frame drops,
/// although convert and present time were unchanged. Loaded
/// firmware alone must never re-enable it; re-enabling needs
/// a proof that cannot leave the engine wedged before
/// playback, plus a boot log showing decode latency back in
/// the roughly 500-600 us range.
pub fn sdma_proof_should_run(enabled: bool, firmware_loaded: bool) -> bool {
    enabled && firmware_loaded
}

#[cfg(test)]
mod tests {
    use super::*;

    // Laptop values: MC framebuffer base and the GTT page table at
    // VRAM offset 502 MiB. The carveout physical base used here is
    // representative only; the real one is read from hardware.
    const FB_BASE: u64 = 0xf400_0000_00;
    const PT_OFF: u64 = 502 << 20;
    const VRAM_BASE_OFFSET: u64 = 0x3e0000000;

    #[test]
    fn pt_base_is_physical_not_mc() {
        let pt_mc = FB_BASE + PT_OFF;
        assert_eq!(pt_mc, 0xf41f_6000_00);
        assert_eq!(vram_mc2pa(pt_mc, FB_BASE, VRAM_BASE_OFFSET), 0x3ff6_00000);
        assert_eq!(gart_pt_base(pt_mc, FB_BASE, VRAM_BASE_OFFSET), 0x3ff6_00001);
        // The old encoding wrote the MC address with the valid bit.
        assert_ne!(gart_pt_base(pt_mc, FB_BASE, VRAM_BASE_OFFSET), pt_mc | 1);
    }

    #[test]
    fn pt_base_masks_to_page_alignment() {
        let pt_mc = FB_BASE + PT_OFF + 0x123;
        assert_eq!(gart_pt_base(pt_mc, FB_BASE, VRAM_BASE_OFFSET), 0x3ff6_00001);
    }

    #[test]
    fn scratch_default_uses_physical_address() {
        let scratch_mc = FB_BASE + (504 << 20);
        let scratch_pa = vram_mc2pa(scratch_mc, FB_BASE, VRAM_BASE_OFFSET);
        assert_eq!(scratch_pa, 0x3ff8_00000);
        assert_eq!(default_addr_regs(scratch_pa), (0x3ff800, 0));
        assert_ne!(default_addr_regs(scratch_pa), default_addr_regs(scratch_mc));
    }

    #[test]
    fn default_regs_split_at_44_bits() {
        assert_eq!(default_addr_regs(0x1234_5678_9a000), (0x3456_789a, 0x12));
    }

    #[test]
    fn default_regs_fix_zero_and_old_mc_encoding() {
        let scratch_mc = FB_BASE + (504 << 20);
        assert!(default_regs_need_fix((0, 0), scratch_mc));
        assert!(default_regs_need_fix(
            default_addr_regs(scratch_mc),
            scratch_mc
        ));
        let scratch_pa = vram_mc2pa(scratch_mc, FB_BASE, VRAM_BASE_OFFSET);
        assert!(!default_regs_need_fix(
            default_addr_regs(scratch_pa),
            scratch_mc
        ));
    }

    #[test]
    fn pte_encoding_matches_kernel_gart_flags() {
        assert_eq!(gtt_pte(0x1234_5000), 0x0600_0000_1234_5077);
        assert_eq!(gtt_pte(0x1234_5abc), 0x0600_0000_1234_5077);
    }

    #[test]
    fn user_vm_system_pte_is_nc_not_uc() {
        // Linux user BO on GC 9.3: MTYPE_NC, field left clear.
        assert_eq!(user_vm_system_pte(0x1234_5000), 0x1234_5077);
        assert_eq!(user_vm_system_pte(0x1234_5abc), 0x1234_5077);
    }

    #[test]
    fn agp_location_matches_kernel_hole_choice() {
        // Laptop layout: FB 0xf400000000..0xf41fffffff, GART
        // 16 MiB at 0. Hole before FB wins.
        let (start, end) = agp_location(0xf400_0000_00, 0xf41f_ffff_ff, (16 << 20) - 1);
        assert_eq!(start, 16 << 20);
        assert_eq!(end, 0xf000_ffff_ff);
        assert_eq!(start >> 24, 1);
        assert_eq!(end >> 24, 0xf000);
        assert_eq!(start >> 18, 0x40);
    }

    #[test]
    fn vram_pte_has_no_system_or_snooped_bits() {
        assert_eq!(vram_pte(0x4300_0000), 0x0600_0000_4300_0071);
        assert_eq!(vram_pte(0x4300_0abc), 0x0600_0000_4300_0071);
        assert_eq!(vram_pte(0x4300_0000) & 0b110, 0);
    }

    #[test]
    fn ctx1_cntl_is_kernel_four_level() {
        // Firmware ctx1 value logged on the laptop: retry set,
        // fault interrupt/default pairs set, depth/block zero.
        // Enable and depth 3 are set, retry is cleared so a
        // fault latches instead of retrying forever.
        assert_eq!(ctx1_cntl_kernel(0x007f_fe80), 0x007f_fe07);
        assert_eq!(ctx1_cntl_kernel(0x007f_fe87), 0x007f_fe07);
        // From zero: enable, depth 3, fault defaults only.
        assert_eq!(ctx1_cntl_kernel(0), 0x0055_5407);
        // A stale block-size field does not survive.
        assert_eq!(ctx1_cntl_kernel(0b1111 << 3), 0x0055_5407);
    }

    #[test]
    fn vm_pde_is_plain_valid_pointer() {
        // Cezanne is not translate-further: no BFS, no TF, and
        // USWC page-table BOs carry no SNOOPED bit.
        assert_eq!(vm_pde(0x44f6_1000), 0x44f6_1001);
        assert_eq!(vm_pde(0x44f6_1abc), 0x44f6_1001);
        assert_eq!(VM_PDE_CLEARED, 1 << 54);
        assert_eq!(VM_PTE_CLEARED, 1 << 4);
    }

    #[test]
    fn vm_leaf_offsets_match_stage5_vas() {
        // Target VA 1 MiB: PDB0 index 0, PTB index 256.
        assert_eq!(vm_leaf_pte_offset(0x10_0000), 0x3000 + 256 * 8);
        // Session VA 8 MiB: PDB0 index 4, PTB index 0.
        assert_eq!(vm_leaf_pte_offset(0x80_0000), 0x3000 + 4 * 0x1000);
        // Fence VA 0x9a0000: PDB0 index 4, PTB index 0x1a0.
        assert_eq!(vm_leaf_pte_offset(0x9a_0000), 0x3000 + 4 * 0x1000 + 0x1a0 * 8);
        // Last page of the 16 MiB window stays in PTB 7.
        assert_eq!(
            vm_leaf_pte_offset(0xff_f000),
            0x3000 + 7 * 0x1000 + 0x1ff * 8
        );
    }

    #[test]
    fn l1_tlb_cntl_sets_system_access_and_advanced_model() {
        // Firmware value logged on the laptop, before and after.
        // MTYPE_UC (3 << 11) and ATC_EN (1 << 13) included; the
        // firmware ECO_BITS 0x500 survive.
        assert_eq!(l1_tlb_cntl_kernel(0x0000_2501), 0x0000_3d59);
        // Idempotent, and unrelated firmware bits survive.
        assert_eq!(l1_tlb_cntl_kernel(0x0000_3d59), 0x0000_3d59);
        assert_eq!(l1_tlb_cntl_kernel(0xffff_ffff), 0xffff_ffdf);
        assert_eq!(l1_tlb_cntl_kernel(0), 0x3859);
    }

    #[test]
    fn l2_cntl_matches_kernel_cache_init() {
        // Firmware value logged on the laptop, before and after.
        assert_eq!(l2_cntl_kernel(0x0008_0602), 0x0008_0603);
        assert_eq!(l2_cntl_kernel(0x0008_0603), 0x0008_0603);
        assert_eq!(l2_cntl_kernel(0), 0x0008_0003);
        // Fields the kernel clears do not survive.
        assert_eq!(
            l2_cntl_kernel((1 << 8) | (1 << 18) | (0b11 << 19) | (0b11111 << 21)),
            0x0008_0003
        );
    }

    #[test]
    fn l2_cntl3_and_cntl4_match_kernel_defaults() {
        // regVM_L2_CNTL3_DEFAULT with BANK_SELECT 9 and
        // L2_CACHE_BIGK_FRAGMENT_SIZE 6 (non-translate-further).
        assert_eq!(l2_cntl3_kernel(), 0x8013_0009);
        // regVM_L2_CNTL4_DEFAULT with both VMC_TAP physical
        // request bits cleared (no XGMI-to-CPU on this APU).
        assert_eq!(l2_cntl4_kernel(), 0x0000_0001);
    }

    #[test]
    fn fault_cntl2_sets_migration_read_retry() {
        assert_eq!(fault_cntl2_kernel(0), 1 << 18);
        assert_eq!(fault_cntl2_kernel(0xffff_ffff), 0xffff_ffff);
        assert_eq!(fault_cntl2_kernel(0x1234), 0x1234 | (1 << 18));
    }

    #[test]
    fn ctx0_cntl_clears_retry_depth_and_block_size() {
        // Firmware value logged on the laptop, before and after.
        assert_eq!(ctx0_cntl_kernel(0x007f_fe81), 0x007f_fe01);
        assert_eq!(ctx0_cntl_kernel(0x007f_fe01), 0x007f_fe01);
        assert_eq!(ctx0_cntl_kernel(0xffff_ffff), 0xffff_ff01);
        assert_eq!(ctx0_cntl_kernel(0), 1);
    }

    #[test]
    fn eng17_req_matches_kernel_fields() {
        assert_eq!(eng17_invalidate_req(0), 0x007c_0001);
        assert_eq!(eng17_invalidate_req(1), 0x007c_0002);
        assert_eq!(eng17_invalidate_req(3), 0x007c_0008);
        // Firmware's logged value is these invalidate bits plus
        // LOG_REQUEST, per-VMID bits cleared after completion.
        assert_eq!(eng17_invalidate_req(0) & !1 | (1 << 24), 0x017c_0000);
    }

    #[test]
    fn eng17_req_all_covers_every_vmid() {
        assert_eq!(eng17_invalidate_req_all(), 0x007c_ffff);
        for vmid in 0..16 {
            assert_eq!(
                eng17_invalidate_req_all() & eng17_invalidate_req(vmid),
                eng17_invalidate_req(vmid)
            );
        }
        // LOG_REQUEST and CLEAR_PROTECTION_FAULT_STATUS_ADDR stay
        // clear, matching the single-VMID kernel request.
        assert_eq!(eng17_invalidate_req_all() & (0b11 << 23), 0);
    }

    #[test]
    fn vcn_emit_wreg_and_reg_wait_match_kernel_packets() {
        // vcn_v2_0_dec_ring_emit_wreg: data0=reg<<2, data1=val,
        // cmd=KMD|WRITE_REG<<1.
        assert_eq!(
            vcn_emit_wreg(0x1234, 0xdead_beef),
            [0x504, 0x48d0, 0x505, 0xdead_beef, 0x503, 0x8000_0008]
        );
        // vcn_v2_0_dec_ring_emit_reg_wait: gp_scratch8 carries the
        // mask, cmd=KMD|REG_READ_COND_WAIT<<1.
        assert_eq!(
            vcn_emit_reg_wait(0x1234, 1, 1),
            [0x504, 0x48d0, 0x505, 1, 0x54a, 1, 0x503, 0x8000_000c]
        );
    }

    #[test]
    fn vm_flush_sequence_matches_gmc_v9_0_emit_flush() {
        // Synthetic MMHub base; the laptop PT base from the
        // 2026-12-29 boot log, VMID 0, ring engine 4.
        let d = vcn_vm_flush_dwords(0x6000, 0x0000_0004_4f60_0001, 0, 4);
        // Semaphore acquire first: reg-wait sem (0x6000+0x6d5) == 1.
        assert_eq!(d[0..8], vcn_emit_reg_wait(0x66d5, 1, 1));
        // PT base lo/hi writes.
        assert_eq!(d[8..14], vcn_emit_wreg(0x672b, 0x4f60_0001));
        assert_eq!(d[14..20], vcn_emit_wreg(0x672c, 4));
        // Invalidate request on engine 4, VMID 0 only.
        assert_eq!(d[20..26], vcn_emit_wreg(0x66e7, 0x007c_0001));
        // Ack wait for bit 0, semaphore release, PT-base wait.
        assert_eq!(d[26..34], vcn_emit_reg_wait(0x66f9, 1, 1));
        assert_eq!(d[34..40], vcn_emit_wreg(0x66d5, 0));
        assert_eq!(
            d[40..48],
            vcn_emit_reg_wait(0x672b, 0x4f60_0001, 0xffff_ffff)
        );
        // Engine 17 offsets reproduce the MMIO flush registers the
        // boot log already proved (sem 0x6e2, req 0x6f4, ack 0x706
        // relative to the MMHub base).
        let e17 = vcn_vm_flush_dwords(0, 1, 0, 17);
        assert_eq!(e17[1], 0x6e2 << 2);
        assert_eq!(e17[21], 0x6f4 << 2);
        assert_eq!(e17[27], 0x706 << 2);
    }

    #[test]
    fn join_lo_hi_reassembles_pte_readback() {
        // First target PTE from the 2026-12-29 boot log.
        assert_eq!(
            join_lo_hi(0x607e_c077, 0x0600_0001),
            0x0600_0001_607e_c077
        );
        assert_eq!(join_lo_hi(0, 0), 0);
        assert_eq!(join_lo_hi(u32::MAX, u32::MAX), u64::MAX);
    }

    #[test]
    fn select_requires_fb_location_match() {
        // fb_base 0xf400000000 >> 24, fb_top for 512 MiB above it.
        let expected_base = 0xf4000;
        let expected_top = 0xf41ff;
        let candidates = [
            (0, 0, 0x3e0),
            (expected_base, expected_top, 0x3e0),
            (expected_base, expected_top, 0x3e0),
        ];
        assert_eq!(
            select_vram_base_offset(&candidates, expected_base, expected_top),
            Some(VRAM_BASE_OFFSET)
        );
        assert_eq!(
            select_vram_base_offset(&[(0, 0, 0x3e0)], expected_base, expected_top),
            None
        );
    }

    #[test]
    fn pat_wc_entries_match_linux_pat_init() {
        // Reset-default PAT: WB,WT,UC-,UC,WB,WT,UC-,UC.
        let reset = 0x0007_0406_0007_0406u64;
        assert_eq!(pat_entry(reset, 0), 6);
        assert_eq!(pat_entry(reset, 1), 4);
        let wc = pat_msr_with_wc(reset);
        assert_eq!(pat_entry(wc, 1), 1);
        assert_eq!(pat_entry(wc, 5), 1);
        // Every other entry preserved.
        for i in [0, 2, 3, 4, 6, 7] {
            assert_eq!(pat_entry(wc, i), pat_entry(reset, i));
        }
    }

    #[test]
    fn pte_wc_selects_pat_entry_1() {
        // UC 4 KiB PTE: PAT|PCD|PWT = 011 plus address/flags.
        let uc = 0xb000_0000u64 | 0x63 | (1 << 7) | (1 << 4) | (1 << 3);
        assert_eq!(pte_cache_index(uc, false), 0b111);
        let wc = pte_set_wc(uc, false);
        assert_eq!(pte_cache_index(wc, false), 0b001);
        assert_eq!(wc & !0x98, uc & !0x98);
        // 2 MiB PDE: PAT bit is 12, PS bit 7 must survive.
        let uc_large = 0xb000_0000u64 | 0x63 | (1 << 7) | (1 << 12) | (1 << 4) | (1 << 3);
        assert_eq!(pte_cache_index(uc_large, true), 0b111);
        let wc_large = pte_set_wc(uc_large, true);
        assert_eq!(pte_cache_index(wc_large, true), 0b001);
        assert_eq!(wc_large & (1 << 7), 1 << 7);
        assert_eq!(wc_large & !0x1018, uc_large & !0x1018);
    }

    #[test]
    fn page_walk_indices_split_address() {
        // BAR0 proof window: 0xb0000000 + 240 MiB.
        assert_eq!(page_walk_indices(0xbf00_0000), (0, 2, 504, 0));
        assert_eq!(page_walk_indices(0), (0, 0, 0, 0));
        assert_eq!(
            page_walk_indices((1u64 << 48) - 1),
            (511, 511, 511, 511)
        );
    }

    #[test]
    fn select_rejects_ambiguous_zero_and_implausible() {
        let expected_base = 0xf4000;
        let expected_top = 0xf41ff;
        let ambiguous = [
            (expected_base, expected_top, 0x3e0),
            (expected_base, expected_top, 0x3d0),
        ];
        assert_eq!(
            select_vram_base_offset(&ambiguous, expected_base, expected_top),
            None
        );
        assert_eq!(
            select_vram_base_offset(
                &[(expected_base, expected_top, 0)],
                expected_base,
                expected_top
            ),
            None
        );
        assert_eq!(
            select_vram_base_offset(
                &[(expected_base, expected_top, u32::MAX)],
                expected_base,
                expected_top
            ),
            None
        );
    }

    #[test]
    fn sdma_copy_packet_layout() {
        // 1080p NV12 frame, VRAM MC source to GART VA target.
        let pkt = sdma_copy_linear_packet(0xf41e_b000_00, 0x20_0000, 3_110_400);
        assert_eq!(
            pkt,
            [1, 3_110_399, 0, 0x1eb0_0000, 0xf4, 0x20_0000, 0]
        );
        // Count field holds bytes - 1 in 22 bits: 4 MiB max.
        assert_eq!(SDMA_COPY_MAX_BYTES - 1, 0x3f_ffff);
        let canary = sdma_copy_linear_packet(0xf400_0000_00, 0x20_0000, 4096);
        assert_eq!(canary[1], 4095);
    }

    #[test]
    fn sdma_write_fence_trap_packets() {
        assert_eq!(
            sdma_write_linear_packet(0xf41e_a100_00, 0xdead_beef),
            [2, 0x1ea1_0000, 0xf4, 0, 0xdead_beef]
        );
        assert_eq!(
            sdma_fence_packet(0xf41e_a100_08, 0x5a5a),
            [5, 0x1ea1_0008, 0xf4, 0x5a5a]
        );
        assert_eq!(sdma_trap_packet(), [6, 0]);
    }

    #[test]
    fn golden_rmw_preserves_unmasked_bits() {
        // CHICKEN_BITS golden entry for SDMA 4.1.2.
        assert_eq!(
            golden_rmw(0xffff_ffff, 0xfe93_1f07, 0x0283_1f07),
            0x0283_1f07 | 0x016c_e0f8
        );
        assert_eq!(golden_rmw(0x1234_5678, 0xffff_ffff, 0x3f00_0100), 0x3f00_0100);
        // Value bits outside the mask are still written, like the
        // kernel sequence programmer: UTCL1_WATERMK golden entry.
        assert_eq!(
            golden_rmw(0, 0xfc00_0000, 0x03fb_e1fe),
            0x03fb_e1fe
        );
        assert_eq!(
            golden_rmw(0xffff_ffff, 0xfc00_0000, 0x03fb_e1fe),
            0x03ff_ffff
        );
    }

    #[test]
    fn sdma_doorbell_range_fields() {
        // Engine 0: dword index 0x1e0, range 4 dwords.
        assert_eq!(sdma_doorbell_range_value(0, 0x1e0, 4), (0x1e0 << 2) | (4 << 16));
        // Unrelated bits survive; stale OFFSET/SIZE do not.
        let stale = 0x8000_0000 | (0x1f0 << 2) | (8 << 16);
        assert_eq!(
            sdma_doorbell_range_value(stale, 0x1e0, 4),
            0x8000_0000 | (0x1e0 << 2) | (4 << 16)
        );
        assert_eq!(
            sdma_gfx_doorbell_offset_value(0xffff_ffff, 0x1e0),
            0xf000_0003 | (0x1e0 << 2)
        );
    }

    #[test]
    fn sdma_rb_cntl_ring_size_and_writeback() {
        // 64 KiB ring: order_base_2(16384) = 14 at shift 1.
        assert_eq!(sdma_rb_cntl(0, 64 * 1024), (14 << 1) | (1 << 12));
        // RB_ENABLE and VMID bits from the current value survive
        // for the caller to manage; stale RB_SIZE does not.
        let current = 1 | (3 << 24) | (31 << 1);
        assert_eq!(
            sdma_rb_cntl(current, 64 * 1024),
            1 | (3 << 24) | (14 << 1) | (1 << 12)
        );
        assert_eq!(sdma_wptr_bytes(16), 64);
    }

    #[test]
    fn firmware_staging_ranges_must_not_overlap() {
        // Exact laptop payloads and stage-3 offsets (relative):
        // VCN ucode 406,976 B at +0x2_0000 ends at +0x8_35c0.
        assert!(ranges_overlap(0x2_0000, 406_976, 0x8_0000, 17_152));
        assert!(!ranges_overlap(0x2_0000, 406_976, 0x9_0000, 17_152));
        // SDMA staging must also stay clear of the PSP TMR.
        assert!(!ranges_overlap(0x9_0000, 17_152, 0x10_0000, 0x40_0000));
        // Touching ranges and empty ranges do not overlap.
        assert!(!ranges_overlap(0, 16, 16, 16));
        assert!(!ranges_overlap(0, 0, 0, 16));
    }

    #[test]
    fn sdma_load_success_ignores_resp_fw_addr() {
        // Exact laptop boot: load_ip_fw_sdma0 fence_ok=true,
        // resp_status=0x0, fw_addr=0. PSP accepted the firmware;
        // the old in-TMR gate wrongly reported not-loaded.
        assert!(sdma_firmware_loaded(true, 0));
        // A nonzero in-TMR address changes nothing either way.
        assert!(sdma_firmware_loaded(true, 0xf41e_2000_00));
        // Fence timeout or nonzero resp.status is still failure,
        // whatever fw_addr says.
        assert!(!sdma_firmware_loaded(false, 0));
        assert!(!sdma_firmware_loaded(false, 0xf41e_2000_00));
    }

    #[test]
    fn disabled_sdma_proof_never_runs() {
        // The staged proof wedged on the system-RAM copy and
        // playback decode latency rose from about 600 us to
        // about 2000 us per frame. While the proof is gated
        // off, loaded firmware must not be enough to run it.
        assert!(!sdma_proof_should_run(false, true));
        assert!(!sdma_proof_should_run(false, false));
        assert!(!sdma_proof_should_run(true, false));
        assert!(sdma_proof_should_run(true, true));
    }

    #[test]
    fn sdma_vm_flush_packet_encoding() {
        // Laptop MMHub base 0x1a000, ctx0 PT base from the
        // 2026-12-29 log, VMID0, engine 5.
        let p = sdma_vm_flush_packets(0x1a000, 0x44f6_00001, 0, 5);
        // Bare-metal sequence: no semaphore packets at all
        // (gmc_v9_0_use_invalidate_semaphore is SR-IOV only).
        assert_eq!(p.len(), 21);
        // PT base lo/hi SRBM writes.
        assert_eq!(p[0], 0xf000_000e);
        assert_eq!(p[1], 0x1a000 + 0x72b);
        assert_eq!(p[2], 0x4f60_0001);
        assert_eq!(p[4], 0x1a000 + 0x72c);
        assert_eq!(p[5], 0x4);
        // Invalidate request for VMID0, ack wait on bit 0.
        assert_eq!(p[7], 0x1a000 + 0x6e8);
        assert_eq!(p[8], eng17_invalidate_req(0));
        assert_eq!(p[9], 0x3000_0008);
        assert_eq!(p[10], (0x1a000 + 0x6fa) << 2);
        assert_eq!(p[12], 1);
        assert_eq!(p[14], (0xfff << 16) | 10);
        // PT base wait last.
        assert_eq!(p[16], (0x1a000 + 0x72b) << 2);
        assert_eq!(p[18], 0x4f60_0001);
        assert_eq!(p[19], 0xffff_ffff);
    }
}
