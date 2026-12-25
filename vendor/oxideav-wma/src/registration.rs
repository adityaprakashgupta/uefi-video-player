//! Decoder entry point over the vendor decode chain: packet
//! assembly, frame parse, mid/side and dequantisation, lapped
//! reconstruction. One packet is exactly `block_align` bytes; the
//! bit reservoir means output for packet k appears after packet
//! k+1 arrives (or at flush). Output is interleaved f32 in the
//! reference +-1.0 convention.

#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, collections::VecDeque, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;

use crate::header::Version;
use crate::packet::PacketAssembler;
use crate::stream_config::StreamConfig;
use crate::vendor_decode::BlockSynth;
use crate::vendor_frame::FrameParser;

/// Per-stream state derived once the first packet fixes `block_align`.
struct StreamState {
    cfg: StreamConfig,
    asm: PacketAssembler,
    parser: FrameParser,
    synth: BlockSynth,
    /// Index of the next packet whose frames have not been decoded.
    next_to_decode: usize,
    /// Bit cursor in the assembled stream.
    cursor: u64,
    /// Whether the previous packet ended as clean padding (zero-carry
    /// successor) rather than a mis-parse.
    clean_pad: bool,
}

/// A registered WMA decoder ([`Decoder`] impl over the vendor decode
/// chain: §1 packet assembly → §2–§4 frame parse → §5 mid/side +
/// calibrated dequantisation → variable-size lapped reconstruction).
pub struct WmaDecoder {
    version: Version,
    sample_rate: u32,
    channels: u8,
    bit_rate: u32,
    extradata: Vec<u8>,
    state: Option<StreamState>,
    out: VecDeque<Vec<f32>>,
    eof: bool,
}

impl WmaDecoder {
    /// Build a decoder from codec parameters. `sample_rate`,
    /// `channels`, `bit_rate` and the version-length `extradata` are
    /// required (all four are wire-level configuration: the §0
    /// derivation needs them before the first bit can be read).
    /// Build a decoder. `sample_rate`, `channels` (1 or 2),
    /// `bit_rate` and the version-length `extradata` are required:
    /// the stream configuration derivation needs them before the
    /// first bit can be read.
    pub fn new(
        version: Version,
        sample_rate: u32,
        channels: u8,
        bit_rate: u32,
        extradata: Vec<u8>,
    ) -> Result<Self, String> {
        if !(1..=2).contains(&channels) {
            return Err(String::from("oxideav-wma: 1 or 2 channels required"));
        }
        if bit_rate == 0 {
            return Err(String::from("oxideav-wma: bit_rate is required"));
        }
        if extradata.len() < version.extradata_len() {
            return Err(format!(
                "oxideav-wma: extradata must carry at least {} bytes",
                version.extradata_len()
            ));
        }
        Ok(Self {
            version,
            sample_rate,
            channels,
            bit_rate,
            extradata,
            state: None,
            out: VecDeque::new(),
            eof: false,
        })
    }

    /// Derive the stream state from the first packet's size.
    fn init_state(&self, block_align: usize) -> Result<StreamState, String> {
        let block_align = u16::try_from(block_align)
            .ok()
            .filter(|&b| b > 0)
            .ok_or_else(|| String::from("oxideav-wma: packet size out of range"))?;
        // Validate the full header (extradata length, sample-rate
        // normalisation) before deriving the §0 configuration.
        let header = crate::header::WmaHeader::parse(
            self.version,
            self.sample_rate,
            self.channels,
            self.bit_rate,
            block_align,
            &self.extradata,
        )
        .map_err(|e| format!("oxideav-wma: {e}"))?;
        let cfg = StreamConfig::derive(
            self.version,
            header.sample_rate,
            self.channels,
            self.bit_rate / 8,
            block_align,
            header.flags2,
        )
        .map_err(|e| format!("oxideav-wma: {e}"))?;
        let asm = PacketAssembler::new(&cfg);
        let parser = FrameParser::new(&cfg, &[]);
        let synth = BlockSynth::new(&cfg);
        Ok(StreamState {
            cfg,
            asm,
            parser,
            synth,
            next_to_decode: 0,
            cursor: 0,
            clean_pad: false,
        })
    }

    /// Decode the frames of packet `k` (its successor's body — the
    /// carry landing zone — must already be assembled, or `last`
    /// must be set for the flush path).
    fn decode_packet(&mut self, k: usize, last: bool) {
        let st = self.state.as_mut().expect("state exists");
        let rec = st.asm.packets()[k];
        if st.cursor != rec.frames_start_bit() {
            // Padding skip or upstream mis-parse: resynchronise at
            // the §1 carry boundary, as the decoder does at every
            // packet header.
            st.cursor = rec.frames_start_bit();
            st.parser.raise_latch();
            if !st.clean_pad {
                st.synth.reset();
            }
        }
        let frame_len = usize::from(st.cfg.frame_length);
        let channels = usize::from(st.cfg.channels);
        let mut reader = st.asm.reader_at(st.cursor);
        let mut failed = false;
        for f in 0..rec.header.frame_count {
            if failed {
                break;
            }
            match st.parser.parse_frame(&mut reader) {
                Ok(frame) => {
                    let mut pcm: Vec<Vec<f64>> = vec![Vec::with_capacity(frame_len); channels];
                    for block in &frame.blocks {
                        for (ch, chan) in st.synth.block(block).into_iter().enumerate() {
                            pcm[ch].extend_from_slice(&chan);
                        }
                    }
                    self.out.push_back(interleave_f32(&pcm));
                }
                Err(_) => {
                    // §1 keeps the timeline: silence for the
                    // remaining declared frames.
                    let remaining = usize::from(rec.header.frame_count - f);
                    let silent = vec![vec![0.0f64; frame_len * remaining]; channels];
                    self.out.push_back(interleave_f32(&silent));
                    st.synth.reset();
                    failed = true;
                }
            }
        }
        st.cursor = reader.position() as u64;
        st.clean_pad = if last {
            false
        } else {
            let next = st.asm.packets()[k + 1];
            !failed && next.header.carry_bits == 0 && st.cursor <= next.body_start_bit
        };
        st.next_to_decode = k + 1;
    }
}

impl WmaDecoder {
    /// Feed one `block_align`-byte codec packet.
    pub fn send_packet(&mut self, data: &[u8]) -> Result<(), String> {
        if self.eof {
            return Err(String::from(
                "oxideav-wma: send_packet after flush (reset the decoder first)",
            ));
        }
        if self.state.is_none() {
            self.state = Some(self.init_state(data.len())?);
        }
        let st = self.state.as_mut().expect("just initialised");
        let rec = st
            .asm
            .push_packet(data)
            .map_err(|e| format!("oxideav-wma: {e}"))?;
        st.parser.note_body_start(rec.body_start_bit);
        if st.next_to_decode == 0 {
            st.cursor = st.asm.packets()[0].frames_start_bit();
        }
        // Decode every packet whose successor has arrived (the §1
        // reservoir carry means a frame can end inside the next
        // packet's body).
        while self
            .state
            .as_ref()
            .is_some_and(|s| s.next_to_decode + 1 < s.asm.packets().len())
        {
            let k = self.state.as_ref().expect("checked").next_to_decode;
            self.decode_packet(k, false);
        }
        Ok(())
    }

    /// Take the next decoded frame: interleaved f32 samples.
    pub fn receive_frame(&mut self) -> Option<Vec<f32>> {
        self.out.pop_front()
    }

    /// Decode the held-back last packet and the synthesiser tail.
    pub fn flush(&mut self) {
        if let Some(st) = self.state.as_ref() {
            let pending = st.next_to_decode < st.asm.packets().len();
            if pending {
                let k = self.state.as_ref().expect("checked").next_to_decode;
                self.decode_packet(k, true);
            }
            let st = self.state.as_mut().expect("state exists");
            let tail = st.synth.flush();
            if tail.iter().any(|c| !c.is_empty()) {
                self.out.push_back(interleave_f32(&tail));
            }
        }
        self.eof = true;
    }
}

/// Interleave per-channel `f64` PCM into interleaved f32.
fn interleave_f32(pcm: &[Vec<f64>]) -> Vec<f32> {
    let channels = pcm.len().max(1);
    let samples = pcm.first().map_or(0, |c| c.len());
    let mut out = Vec::with_capacity(samples * channels);
    for t in 0..samples {
        for chan in pcm {
            out.push(chan.get(t).copied().unwrap_or(0.0) as f32);
        }
    }
    out
}
