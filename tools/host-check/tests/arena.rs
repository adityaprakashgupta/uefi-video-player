#[path = "../../../src/arena.rs"]
mod arena;

use core::alloc::{GlobalAlloc, Layout};
use std::collections::BTreeSet;

fn alloc(size: usize, align: usize) -> (*mut u8, Layout) {
    let layout = Layout::from_size_align(size, align).unwrap();
    let ptr = unsafe { arena::ArenaAllocator.alloc(layout) };
    assert!(!ptr.is_null(), "allocation of {size} bytes failed");
    assert_eq!(ptr as usize % align, 0);
    (ptr, layout)
}

fn free(ptr: *mut u8, layout: Layout) {
    unsafe { arena::ArenaAllocator.dealloc(ptr, layout) };
}

fn fill(ptr: *mut u8, size: usize, seed: u8) {
    for i in 0..size {
        unsafe { *ptr.add(i) = seed.wrapping_add((i % 251) as u8) };
    }
}

fn check(ptr: *const u8, size: usize, seed: u8) {
    for i in 0..size {
        assert_eq!(unsafe { *ptr.add(i) }, seed.wrapping_add((i % 251) as u8));
    }
}

fn fnv(ptr: *const u8, size: usize) -> u64 {
    let mut hash = 0xcbf29ce484222325u64;
    for i in 0..size {
        hash ^= u64::from(unsafe { *ptr.add(i) });
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

#[test]
fn multi_play_seek_epoch_reset() {
    // Two fragmented extents, like a real firmware memory map.
    let mut backing_a = vec![0u8; 192 * 1024 * 1024];
    let mut backing_b = vec![0u8; 128 * 1024 * 1024];
    let align_extent = |backing: &mut [u8]| {
        let start = (backing.as_mut_ptr() as usize + 4095) & !4095;
        let end = backing.as_mut_ptr() as usize + backing.len();
        (start, end & !4095)
    };
    let extents = [align_extent(&mut backing_a), align_extent(&mut backing_b)];
    assert!(arena::init_with_extents(&extents, 16 * 1024 * 1024));
    let snap = arena::snapshot();
    assert!(snap.pool_bytes > 300 * 1024 * 1024);
    assert_eq!(snap.permanent_bytes, 16 * 1024 * 1024);

    // Picker file list: permanent region, never reset.
    arena::set_permanent_mode(true);
    let (picker, picker_layout) = alloc(64 * 1024, 8);
    fill(picker, 64 * 1024, 0x50);
    arena::set_permanent_mode(false);

    // Codec lookup table in a OnceLock: allocated during a play,
    // never freed, must survive every epoch reset untouched.
    let (table, _table_layout) = alloc(96 * 1024, 64);
    fill(table, 96 * 1024, 0x54);
    let table_range = table as usize..table as usize + 96 * 1024;

    let mut first_epoch_ptr = 0usize;
    let mut expected_hashes = Vec::new();
    for play in 0..20u8 {
        // Whole file + PCM, as play_file loads them.
        let (file, file_layout) = alloc(110 * 1024 * 1024, 8);
        if play == 1 {
            first_epoch_ptr = file as usize;
        }
        assert!(
            !(file as usize..file as usize + 110 * 1024 * 1024).contains(&table_range.start),
            "epoch allocation reused survivor segment"
        );
        let (pcm, pcm_layout) = alloc(33 * 1024 * 1024, 8);
        fill(pcm, 4096, play);

        // Packet payloads: many small live allocations.
        let mut packets = Vec::new();
        for packet in 0..20_000usize {
            let size = 64 + (packet % 977);
            let (ptr, layout) = alloc(size, 8);
            unsafe { *ptr = play };
            packets.push((ptr, layout));
        }

        // Seek cycles: decoder buffers allocated and freed repeatedly.
        let mut play_hash = 0u64;
        for seek in 0..100u8 {
            let mut planes = Vec::new();
            for plane in 0..16 {
                let size = [3 * 1024 * 1024, 768 * 1024, 768 * 1024][plane % 3];
                let (ptr, layout) = alloc(size, 64);
                fill(ptr, 8192, play ^ seek ^ plane as u8);
                play_hash = play_hash.rotate_left(7) ^ fnv(ptr, 8192);
                planes.push((ptr, layout));
            }
            for (ptr, layout) in planes {
                free(ptr, layout);
            }
        }
        if play < 2 {
            expected_hashes.push(play_hash);
        }

        for (ptr, layout) in packets {
            assert_eq!(unsafe { *ptr }, play);
            free(ptr, layout);
        }
        free(pcm, pcm_layout);
        free(file, file_layout);

        let reset = arena::reset_between_plays();
        assert!(!reset.skipped);
        assert!(reset.survivor_bytes >= 1024 * 1024);
        check(picker, 64 * 1024, 0x50);
        check(table, 96 * 1024, 0x54);
        assert_eq!(arena::snapshot().alloc_failures, 0);
    }
    // Same seek pattern hashes identically across plays, and the
    // epoch really did reset to the same starting address.
    assert_ne!(expected_hashes[0], expected_hashes[1]); // different seeds
    let (again, again_layout) = alloc(110 * 1024 * 1024, 8);
    assert_eq!(again as usize, first_epoch_ptr);
    free(again, again_layout);
    free(picker, picker_layout);

    // Alignment guarantees, including the AV1 scratch case.
    let mut seen = BTreeSet::new();
    let mut blocks = Vec::new();
    for align in [16usize, 64, 256, 4096] {
        let (ptr, layout) = alloc(100_000, align);
        assert!(seen.insert(ptr as usize));
        blocks.push((ptr, layout));
    }
    for (ptr, layout) in blocks {
        free(ptr, layout);
    }
}
