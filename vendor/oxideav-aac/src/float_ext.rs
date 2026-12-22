//! Float math that `core` does not provide, backed by `libm`. On the
//! host the inherent `std` methods win over these trait methods, so
//! host and UEFI builds decode identically.

pub trait FloatExt: Copy {
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn asin(self) -> Self;
    fn acos(self) -> Self;
    fn atan(self) -> Self;
    fn atan2(self, other: Self) -> Self;
    fn exp(self) -> Self;
    fn exp2(self) -> Self;
    fn ln(self) -> Self;
    fn log2(self) -> Self;
    fn log10(self) -> Self;
    fn powf(self, exponent: Self) -> Self;
    fn powi(self, exponent: i32) -> Self;
    fn sqrt(self) -> Self;
    fn cbrt(self) -> Self;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn round(self) -> Self;
    fn trunc(self) -> Self;
}

macro_rules! impl_float_ext {
    ($t:ty, $sin:path, $cos:path, $asin:path, $acos:path, $atan:path, $atan2:path,
     $exp:path, $exp2:path, $ln:path, $log2:path, $log10:path, $pow:path,
     $sqrt:path, $cbrt:path, $floor:path, $ceil:path, $round:path, $trunc:path) => {
        impl FloatExt for $t {
            fn sin(self) -> Self { $sin(self) }
            fn cos(self) -> Self { $cos(self) }
            fn sin_cos(self) -> (Self, Self) { ($sin(self), $cos(self)) }
            fn asin(self) -> Self { $asin(self) }
            fn acos(self) -> Self { $acos(self) }
            fn atan(self) -> Self { $atan(self) }
            fn atan2(self, other: Self) -> Self { $atan2(self, other) }
            fn exp(self) -> Self { $exp(self) }
            fn exp2(self) -> Self { $exp2(self) }
            fn ln(self) -> Self { $ln(self) }
            fn log2(self) -> Self { $log2(self) }
            fn log10(self) -> Self { $log10(self) }
            fn powf(self, exponent: Self) -> Self { $pow(self, exponent) }
            fn powi(self, exponent: i32) -> Self { $pow(self, exponent as $t) }
            fn sqrt(self) -> Self { $sqrt(self) }
            fn cbrt(self) -> Self { $cbrt(self) }
            fn floor(self) -> Self { $floor(self) }
            fn ceil(self) -> Self { $ceil(self) }
            fn round(self) -> Self { $round(self) }
            fn trunc(self) -> Self { $trunc(self) }
        }
    };
}

impl_float_ext!(
    f32, libm::sinf, libm::cosf, libm::asinf, libm::acosf, libm::atanf, libm::atan2f,
    libm::expf, libm::exp2f, libm::logf, libm::log2f, libm::log10f, libm::powf,
    libm::sqrtf, libm::cbrtf, libm::floorf, libm::ceilf, libm::roundf, libm::truncf
);
impl_float_ext!(
    f64, libm::sin, libm::cos, libm::asin, libm::acos, libm::atan, libm::atan2,
    libm::exp, libm::exp2, libm::log, libm::log2, libm::log10, libm::pow,
    libm::sqrt, libm::cbrt, libm::floor, libm::ceil, libm::round, libm::trunc
);
