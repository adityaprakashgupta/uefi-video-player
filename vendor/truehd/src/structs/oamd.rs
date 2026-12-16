//! Object audio metadata stub. The upstream `oamd` crate parser is
//! not vendored: Atmos object metadata is not rendered by this
//! player, so payloads are reported unreadable and playback uses
//! the channel presentations. `BedAssignment` keeps the shape the
//! channel code reads.

#[allow(unused_imports)]
use alloc::{borrow::ToOwned, boxed::Box, format, string::{String, ToString}, vec, vec::Vec};
#[allow(unused_imports)]
use crate::float_ext::FloatExt as _;

/// Speaker bed assignment for spatial audio channels.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
#[repr(C)]
pub struct BedAssignment(pub [bool; 17]);

impl BedAssignment {
    pub fn from_non_std(value: u32) -> Self {
        let mut ret = Self::default();
        ret.0.iter_mut().enumerate().for_each(|(i, x)| *x = (value >> i) & 1 == 1);
        ret
    }
    pub fn from_std(_value: u16) -> Self {
        Self::default()
    }
    pub fn with_lfe_only() -> Self {
        let mut ret = Self::default();
        ret.0[3] = true;
        ret
    }
}

/// Parsed object audio metadata payload. Parsing is not vendored;
/// `read` always fails and the caller logs and continues.
#[derive(Clone, Debug, Default)]
pub struct ObjectAudioMetadataPayload {
    pub evo_sample_offset: u64,
}

impl ObjectAudioMetadataPayload {
    pub fn read(_buf: &[u8]) -> anyhow::Result<Self> {
        anyhow::bail!("object audio metadata parsing is not vendored")
    }
}
