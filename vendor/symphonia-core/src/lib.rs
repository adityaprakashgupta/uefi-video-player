// Symphonia
// Copyright (c) 2019-2022 The Project Symphonia Developers.
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.
#![forbid(unsafe_code)]
// The following lints are allowed in all Symphonia crates. Please see clippy.toml for their
// justification.
#![allow(clippy::comparison_chain)]
#![allow(clippy::excessive_precision)]
#![allow(clippy::identity_op)]
#![allow(clippy::manual_range_contains)]

#![no_std]
#[macro_use]
extern crate alloc;
pub mod audio;
pub mod checksum;
pub mod codecs;
pub mod conv;
pub mod dsp;
pub mod errors;
pub mod formats;
pub mod io;
pub mod meta;
pub mod probe;
pub mod sample;
pub mod units;
pub mod util;

/// Float math for `no_std`, backed by `libm` (vendored patch).
pub trait FloatExt: Copy {
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn atan(self) -> Self;
    fn exp(self) -> Self;
    fn floor(self) -> Self;
    fn sqrt(self) -> Self;
    fn powf(self, e: Self) -> Self;
    fn powi(self, e: i32) -> Self;
    fn trunc(self) -> Self;
    fn fract(self) -> Self;
}
impl FloatExt for f32 {
    fn sin(self) -> Self { libm::sinf(self) }
    fn cos(self) -> Self { libm::cosf(self) }
    fn atan(self) -> Self { libm::atanf(self) }
    fn exp(self) -> Self { libm::expf(self) }
    fn floor(self) -> Self { libm::floorf(self) }
    fn sqrt(self) -> Self { libm::sqrtf(self) }
    fn powf(self, e: Self) -> Self { libm::powf(self, e) }
    fn powi(self, e: i32) -> Self { libm::powf(self, e as f32) }
    fn trunc(self) -> Self { libm::truncf(self) }
    fn fract(self) -> Self { self - libm::truncf(self) }
}
impl FloatExt for f64 {
    fn sin(self) -> Self { libm::sin(self) }
    fn cos(self) -> Self { libm::cos(self) }
    fn atan(self) -> Self { libm::atan(self) }
    fn exp(self) -> Self { libm::exp(self) }
    fn floor(self) -> Self { libm::floor(self) }
    fn sqrt(self) -> Self { libm::sqrt(self) }
    fn powf(self, e: Self) -> Self { libm::pow(self, e) }
    fn powi(self, e: i32) -> Self { libm::pow(self, e as f64) }
    fn trunc(self) -> Self { libm::trunc(self) }
    fn fract(self) -> Self { self - libm::trunc(self) }
}
