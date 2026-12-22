//! Frame-level multithreaded decoding with row-level reference
//! synchronization.
//!
//! The macroblock loop is inherently serial within a picture (CABAC and
//! intra/MV prediction depend on already-decoded neighbours), so parallelism
//! comes from decoding several *pictures* at once. [`ThreadedDecoder`] runs
//! all header-level work in coded order on the calling thread: parameter
//! sets, slice headers, POC and reference lists via `prepare_slice`, and
//! reference marking on a DPB of pictures that may still be decoding. Each
//! complete picture is handed to a worker thread.
//!
//! A worker deblocks and publishes its picture one macroblock row at a time
//! (see `RowSync`). Pictures that reference it wait only for the rows they
//! actually read: motion compensation waits for the reference rows its
//! interpolation filter touches, and direct-mode prediction waits for the
//! co-located picture to finish. A P-picture can therefore start while its
//! reference is still being decoded, so even a pure P chain is pipelined.
//!
//! The DPB bookkeeping is exactly the serial [`Decoder`]'s, performed in the
//! same order with the same metadata, and every sample a worker reads is
//! final when read, so the output is bit-identical to the serial decoder.
//! The reorder buffer reproduces [`OrderedDecoder`] semantics, so the
//! display-order frame sequence is the same as well; the tests decode every
//! test stream both ways and compare byte for byte.
//!
//! On streams with macroblock-level decode errors the threaded decoder
//! conceals rather than drops: a picture whose slices all fail becomes a
//! mid-grey stand-in, and rows published before a slice failed are kept.
//! Output can then differ from the serial decoder.
//!
//! Field pictures and MBAFF are supported.
//!
//! [`Decoder`]: crate::decoder::Decoder
//! [`OrderedDecoder`]: crate::decoder::OrderedDecoder

use alloc::boxed::Box;
use alloc::collections::{BTreeMap, VecDeque};
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// Executor hook for no_std targets: the host registers a function that
/// runs a job on another core (UEFI MP Services AP pool in our player).
pub type Executor = fn(Box<dyn FnOnce() + Send>);
static EXECUTOR: AtomicUsize = AtomicUsize::new(0);
pub fn set_executor(executor: Executor) {
    EXECUTOR.store(executor as usize, Ordering::Release);
}
fn spawn_job(job: Box<dyn FnOnce() + Send>) -> JoinHandle {
    let done = Arc::new(AtomicBool::new(false));
    let flag = Arc::clone(&done);
    let wrapped: Box<dyn FnOnce() + Send> = Box::new(move || {
        job();
        flag.store(true, Ordering::Release);
    });
    let executor = EXECUTOR.load(Ordering::Acquire);
    if executor != 0 {
        // SAFETY: set_executor stores a valid fn pointer.
        let executor: Executor = unsafe { core::mem::transmute(executor) };
        executor(wrapped);
    } else {
        wrapped();
    }
    JoinHandle(done)
}
pub struct JoinHandle(Arc<AtomicBool>);
impl JoinHandle {
    fn is_finished(&self) -> bool { self.0.load(Ordering::Acquire) }
    fn join(self) -> Result<(), ()> {
        while !self.is_finished() { core::hint::spin_loop(); }
        Ok(())
    }
}
// Minimal spin channel replacing std::sync::mpsc.
struct Chan<T> { lock: AtomicBool, queue: UnsafeCell<VecDeque<T>> }
unsafe impl<T: Send> Sync for Chan<T> {}
impl<T> Chan<T> {
    fn lock(&self) {
        while self.lock.swap(true, Ordering::AcqRel) { core::hint::spin_loop(); }
    }
    fn unlock(&self) { self.lock.store(false, Ordering::Release); }
}
struct Sender<T>(Arc<Chan<T>>);
impl<T> Clone for Sender<T> { fn clone(&self) -> Self { Self(Arc::clone(&self.0)) } }
impl<T> Sender<T> {
    fn send(&self, value: T) -> Result<(), T> {
        self.0.lock();
        unsafe { (*self.0.queue.get()).push_back(value); }
        self.0.unlock();
        Ok(())
    }
}
struct Receiver<T>(Arc<Chan<T>>);
impl<T> Receiver<T> {
    fn try_recv(&self) -> Result<T, ()> {
        self.0.lock();
        let value = unsafe { (*self.0.queue.get()).pop_front() };
        self.0.unlock();
        value.ok_or(())
    }
    fn recv_timeout(&self) -> Result<T, ()> {
        for _ in 0..2_000_000 {
            if let Ok(value) = self.try_recv() { return Ok(value); }
            core::hint::spin_loop();
        }
        Err(())
    }
}
fn channel<T>() -> (Sender<T>, Receiver<T>) {
    let chan = Arc::new(Chan { lock: AtomicBool::new(false), queue: UnsafeCell::new(VecDeque::new()) });
    (Sender(Arc::clone(&chan)), Receiver(chan))
}

use crate::bitstream::BitstreamReader;
use crate::decoder::{
    apply_reference_marking, decoded_numbering, finish_output, has_mmco5, is_redundant_slice,
    prepare_slice, run_slice, store_parameter_set, Frame, PictureState, RowSync, SlicePlan,
};
use crate::dpb::{DecodedPicture, Dpb, PictureMeta, PictureStructure, PictureWriter};
use crate::error::DecodeError;
use crate::nal::{NalUnit, NalUnitType};
use crate::pps::Pps;
use crate::slice::SliceType;
use crate::sps::Sps;

type WorkerResult = Result<PictureState, DecodeError>;

/// Picture currently accumulating slices on the coordinator.
struct OpenPicture {
    seq: u64,
    slices: Vec<SlicePlan>,
}

/// H.264 decoder that decodes several pictures concurrently and emits
/// frames in display order: the threaded counterpart of
/// [`OrderedDecoder`](crate::decoder::OrderedDecoder), with byte-identical
/// output.
///
pub struct ThreadedDecoder {
    threads: usize,
    sps_table: BTreeMap<u32, Arc<Sps>>,
    pps_table: BTreeMap<u32, Arc<Pps>>,
    /// DPB of pictures that may still be decoding on workers.
    dpb: Dpb,
    open: Option<OpenPicture>,
    next_seq: u64,
    /// Next picture (in coded order) to hand to the output stage.
    commit_next: u64,
    /// Reorder-buffer GOP tag per dispatched picture.
    gops: BTreeMap<u64, u32>,
    metas: BTreeMap<u64, i64>,
    open_meta: Option<i64>,
    results: BTreeMap<u64, WorkerResult>,
    done_tx: Sender<(u64, WorkerResult)>,
    done_rx: Receiver<(u64, WorkerResult)>,
    inflight: VecDeque<JoinHandle>,
    /// First field of a field pair awaiting its complement (serial
    /// `Decoder::pending_field` equivalent; handled at commit time).
    pending_field: Option<Frame>,
    /// Whether the most recent commit produced an output frame.
    last_commit_output: bool,
    first_error: Option<DecodeError>,
    // Display-order reorder buffer with OrderedDecoder semantics.
    buffer: Vec<(u32, Frame, i64)>,
    gop_id: u32,
    max_depth: usize,
}

impl ThreadedDecoder {
    /// Create a decoder that keeps up to `threads` pictures decoding
    /// concurrently (clamped to at least 1), with the default reorder depth.
    pub fn new(threads: usize) -> Self {
        Self::with_max_depth(threads, 16)
    }

    /// Like [`new`](Self::new) with an explicit reorder-buffer depth
    /// (see [`OrderedDecoder::with_max_depth`](crate::decoder::OrderedDecoder::with_max_depth)).
    pub fn with_max_depth(threads: usize, max_depth: usize) -> Self {
        let (done_tx, done_rx) = channel();
        Self {
            threads: threads.max(1),
            sps_table: BTreeMap::new(),
            pps_table: BTreeMap::new(),
            dpb: Dpb::new(0),
            open: None,
            next_seq: 0,
            commit_next: 0,
            gops: BTreeMap::new(),
            metas: BTreeMap::new(),
            open_meta: None,
            results: BTreeMap::new(),
            done_tx,
            done_rx,
            inflight: VecDeque::new(),
            pending_field: None,
            last_commit_output: false,
            first_error: None,
            buffer: Vec::new(),
            gop_id: 0,
            max_depth: max_depth.max(1),
        }
    }

    /// Number of pictures this decoder may decode concurrently.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Frame rate from the most recently parsed SPS's VUI timing info, as
    /// `(numerator, denominator)`. See [`Decoder::frame_rate`](crate::decoder::Decoder::frame_rate).
    pub fn frame_rate(&self) -> Option<(u32, u32)> {
        self.sps_table.values().find_map(|s| s.frame_rate())
    }

    /// Frame rate as a single floating-point value.
    pub fn frame_rate_f64(&self) -> Option<f64> {
        let (n, d) = self.frame_rate()?;
        Some(n as f64 / d as f64)
    }

    /// Feed one NAL unit and return any frames that have become ready, in
    /// display order.
    ///
    /// Errors from slice headers are reported immediately; errors from
    /// macroblock decoding on a worker are reported on a later call.
    pub fn decode_nal_with_meta(&mut self, nal: &NalUnit, meta: i64) -> Result<Vec<(Frame, i64)>, DecodeError> {
        let mut out = Vec::new();
        match nal.nal_unit_type {
            NalUnitType::Sps | NalUnitType::Pps => {
                store_parameter_set(&mut self.sps_table, &mut self.pps_table, &mut self.dpb, nal)?;
            }
            NalUnitType::SliceIdr | NalUnitType::Slice => {
                if is_redundant_slice(&self.sps_table, &self.pps_table, nal) {
                    return Ok(out);
                }
                let mut peek = BitstreamReader::new(&nal.rbsp);
                let first_mb = peek.read_ue().unwrap_or(0);
                let is_new_picture = first_mb == 0;

                if is_new_picture {
                    // Same point at which the serial decoder finalizes the
                    // previous picture.
                    self.close_open_picture();
                    self.pump(&mut out);
                    while self.inflight.len() >= self.threads {
                        self.wait_one_completion();
                        self.pump(&mut out);
                    }
                }

                match prepare_slice(&self.sps_table, &self.pps_table, &mut self.dpb, nal) {
                    Ok(plan) => {
                        if self.open.is_none() {
                            let seq = self.next_seq;
                            self.next_seq += 1;
                            self.open_meta = Some(meta);
                            self.open = Some(OpenPicture {
                                seq,
                                slices: Vec::new(),
                            });
                        }
                        self.open.as_mut().unwrap().slices.push(plan);
                    }
                    // The serial decoder swallows a failed continuation slice
                    // when it already holds part of the picture.
                    Err(_) if self.open.is_some() => {}
                    Err(e) => return Err(e),
                }

                // OrderedDecoder bumps the GOP on every IDR NAL after pushing
                // the previous picture's frame; the open picture closed above
                // was tagged with the pre-bump value.
                if nal.nal_unit_type == NalUnitType::SliceIdr {
                    self.gop_id += 1;
                }
            }
            _ => {}
        }
        self.pump(&mut out);
        if let Some(e) = self.first_error.take() {
            return Err(e);
        }
        Ok(out)
    }

    /// Finish all in-flight pictures and return every remaining frame in
    /// display order. Call once after the last `decode_nal`.
    pub fn flush_with_meta(&mut self) -> Vec<(Frame, i64)> {
        let closed = self.close_open_picture();
        let mut out = Vec::new();
        while let Some(handle) = self.inflight.pop_front() {
            let _ = handle.join();
            self.pump(&mut out);
        }
        self.pump(&mut out);
        self.first_error = None;
        // Serial flush: finalize the last picture; if that produced no frame,
        // output a lone pending field as a half-height frame.
        if !closed || !self.last_commit_output {
            if let Some(field) = self.pending_field.take() {
                self.buffer.push((self.gop_id, field, self.open_meta.take().unwrap_or(0)));
            }
        }
        self.buffer.sort_by_key(|(g, f, _)| (*g, f.pic_order_cnt));
        out.extend(self.buffer.drain(..).map(|(_, f, m)| (f, m)));
        out
    }

    /// Dispatch the open picture (if any) to a worker. Returns whether a
    /// picture was dispatched.
    fn close_open_picture(&mut self) -> bool {
        let Some(open) = self.open.take() else {
            return false;
        };
        let (Some(first), Some(last)) = (open.slices.first(), open.slices.last()) else {
            return false;
        };

        // The DPB picture is created now, empty, and filled by the worker.
        // Geometry comes from the slice that creates the PictureState, the
        // rest from the last slice, as in the serial decoder's finalize.
        let (frame_num, pic_order_cnt, field_poc) = decoded_numbering(
            &last.header.mmco_ops,
            last.header.frame_num,
            last.current_poc,
            last.field_poc,
        );
        let meta = PictureMeta {
            width: first.coded_width,
            height: first.coded_height,
            frame_num,
            pic_order_cnt,
            field_poc,
            mb_width: first.mb_width,
            is_intra: last.header.slice_type == SliceType::I,
            structure: if last.header.field_pic_flag {
                if last.header.bottom_field_flag {
                    PictureStructure::BottomField
                } else {
                    PictureStructure::TopField
                }
            } else {
                PictureStructure::Frame
            },
            chroma_422: first.sps.chroma_format_idc == 2,
            sample_bytes: if first.sps.bit_depth_luma_minus8 > 0 {
                2
            } else {
                1
            },
        };
        let (pic, writer) = DecodedPicture::new_in_progress(meta);
        apply_reference_marking(
            &mut self.dpb,
            pic,
            last.nal_unit_type,
            last.nal_ref_idc,
            last.header.frame_num,
            1u32 << (last.sps.log2_max_frame_num_minus4 + 4).min(31),
            last.header.field_pic_flag,
            &last.header.mmco_ops,
            last.header.adaptive_ref_pic_marking,
            last.header.long_term_reference_flag,
        );
        // A picture with MMCO 5 starts a new output period, as in
        // OrderedDecoder: it and later pictures are output after all earlier
        if has_mmco5(&last.header.mmco_ops) {
            self.gop_id += 1;
        }
        self.gops.insert(open.seq, self.gop_id);

        let seq = open.seq;
        if let Some(meta) = self.open_meta.take() {
            self.metas.insert(seq, meta);
        }
        let slices = open.slices;
        let done_tx = self.done_tx.clone();
        let handle = spawn_job(Box::new(move || {
            let result = run_picture(slices, writer);
            let _ = done_tx.send((seq, result));
        }));
        self.inflight.push_back(handle);
        true
    }

    /// Collect finished pictures and hand them to the output stage in coded
    /// order, emitting display-ready frames into `out`.
    fn pump(&mut self, out: &mut Vec<(Frame, i64)>) {
        while let Ok((seq, res)) = self.done_rx.try_recv() {
            self.results.insert(seq, res);
        }
        self.inflight.retain(|h| !h.is_finished());

        while let Some(res) = self.results.remove(&self.commit_next) {
            let gop = self.gops.remove(&self.commit_next).unwrap_or(self.gop_id);
            let meta = self.metas.remove(&self.commit_next).unwrap_or(0);
            self.commit_next += 1;
            match res {
                Ok(ps) => match finish_output(ps, &mut self.pending_field) {
                    Some(frame) => {
                        self.last_commit_output = true;
                        self.push_frame(gop, frame, meta, out);
                    }
                    None => self.last_commit_output = false,
                },
                Err(e) => {
                    if self.first_error.is_none() {
                        self.first_error = Some(e);
                    }
                    self.last_commit_output = false;
                }
            }
        }
    }

    /// Block until a worker result arrives or a short timeout passes. The
    /// timeout matters because a result may already have been drained by an
    /// earlier `pump` while its handle still reads as running.
    fn wait_one_completion(&mut self) {
        if let Ok((seq, res)) = self.done_rx.recv_timeout() {
            self.results.insert(seq, res);
        }
    }

    /// Reorder-buffer push with `OrderedDecoder` semantics. Commits arrive in
    /// coded order, so the first frame of a newer GOP proves every older GOP
    /// is complete: drain them as one POC-sorted batch (what OrderedDecoder
    /// does when the IDR NAL arrives), then push and bound the depth.
    fn push_frame(&mut self, gop: u32, frame: Frame, meta: i64, out: &mut Vec<(Frame, i64)>) {
        if self.buffer.iter().any(|(g, _, _)| *g < gop) {
            let mut completed: Vec<(u32, Frame, i64)> = Vec::new();
            let mut remaining: Vec<(u32, Frame, i64)> = Vec::with_capacity(self.buffer.len());
            for entry in self.buffer.drain(..) {
                if entry.0 < gop {
                    completed.push(entry);
                } else {
                    remaining.push(entry);
                }
            }
            completed.sort_by_key(|(g, f, _)| (*g, f.pic_order_cnt));
            out.extend(completed.into_iter().map(|(_, f, m)| (f, m)));
            self.buffer = remaining;
        }
        self.buffer.push((gop, frame, meta));
        while self.buffer.len() > self.max_depth {
            let idx = self
                .buffer
                .iter()
                .enumerate()
                .min_by_key(|(_, (g, f, _))| (*g, f.pic_order_cnt))
                .map(|(i, _)| i)
                .unwrap();
            let (_, f, m) = self.buffer.remove(idx); out.push((f, m));
        }
    }
}

impl Drop for ThreadedDecoder {
    fn drop(&mut self) {
        // Workers only wait on each other, never on the coordinator, so they
        // all finish on their own.
        while let Some(handle) = self.inflight.pop_front() {
            let _ = handle.join();
        }
    }
}

/// First macroblock index a slice writes (MB-pair addresses with MBAFF).
fn first_mb_index(plan: &SlicePlan) -> usize {
    let first = plan.header.first_mb_in_slice as usize;
    if plan.header.mbaff_frame_flag {
        first * 2
    } else {
        first
    }
}

/// Worker side: decode every slice of one picture, deblocking and publishing
/// rows as they become final, then complete the shared picture.
fn run_picture(slices: Vec<SlicePlan>, writer: PictureWriter) -> WorkerResult {
    let starts: Vec<usize> = slices.iter().map(first_mb_index).collect();
    let mut sync = RowSync {
        writer,
        next_unit: 0,
        limit_mb: 0,
    };
    let mut pending: Option<PictureState> = None;
    let mut first_error: Option<DecodeError> = None;
    for (k, plan) in slices.iter().enumerate() {
        // Rows a later slice may still write must not be deblocked or
        // published yet.
        sync.limit_mb = starts[k + 1..].iter().copied().min().unwrap_or(usize::MAX);
        // Mirror the serial decoder's recovery: a failed slice leaves the
        // picture as it was before that slice.
        let backup = pending.clone();
        let saved_unit = sync.next_unit;
        match run_slice(plan, pending.take(), Some(&mut sync)) {
            Ok(ps) => pending = Some(ps),
            Err(e) => {
                pending = backup;
                sync.next_unit = saved_unit;
                if first_error.is_none() {
                    first_error = Some(e);
                }
            }
        }
    }
    // With no decoded state, dropping `sync` completes the picture as a
    // stand-in.
    let mut ps = match pending {
        Some(ps) => ps,
        None => return Err(first_error.unwrap_or(DecodeError::InvalidSyntax("empty picture"))),
    };
    sync.finish(&mut ps);
    Ok(ps)
}

