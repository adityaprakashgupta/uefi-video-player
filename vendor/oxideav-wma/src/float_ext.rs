//! Float math that `core` does not provide, backed by `libm`. On the
//! host the inherent `std` methods win over these trait methods, so
//! host and UEFI builds decode identically.

pub trait FloatExt: Copy {
    fn cos(self) -> Self;
    fn sin(self) -> Self;
    fn sqrt(self) -> Self;
    fn powf(self, exponent: Self) -> Self;
    fn log10(self) -> Self;
    fn powi(self, exponent: i32) -> Self;
    fn round(self) -> Self;
    fn trunc(self) -> Self;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn atan(self) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn round_ties_even(self) -> Self;
}

impl FloatExt for f32 {
    fn cos(self) -> Self {
        libm::cosf(self)
    }
    fn sin(self) -> Self {
        libm::sinf(self)
    }
    fn sqrt(self) -> Self {
        libm::sqrtf(self)
    }
    fn powf(self, exponent: Self) -> Self {
        libm::powf(self, exponent)
    }
    fn log10(self) -> Self {
        libm::log10f(self)
    }
    fn powi(self, exponent: i32) -> Self {
        libm::powf(self, exponent as f32)
    }
    fn round(self) -> Self {
        libm::roundf(self)
    }
    fn trunc(self) -> Self { libm::truncf(self) }
    fn floor(self) -> Self { libm::floorf(self) }
    fn ceil(self) -> Self { libm::ceilf(self) }
    fn atan(self) -> Self { libm::atanf(self) }
    fn sin_cos(self) -> (Self, Self) { (libm::sinf(self), libm::cosf(self)) }
    fn round_ties_even(self) -> Self { libm::rintf(self) }
}

impl FloatExt for f64 {
    fn cos(self) -> Self {
        libm::cos(self)
    }
    fn sin(self) -> Self {
        libm::sin(self)
    }
    fn sqrt(self) -> Self {
        libm::sqrt(self)
    }
    fn powf(self, exponent: Self) -> Self {
        libm::pow(self, exponent)
    }
    fn log10(self) -> Self {
        libm::log10(self)
    }
    fn powi(self, exponent: i32) -> Self {
        libm::pow(self, exponent as f64)
    }
    fn round(self) -> Self {
        libm::round(self)
    }
    fn trunc(self) -> Self { libm::trunc(self) }
    fn floor(self) -> Self { libm::floor(self) }
    fn ceil(self) -> Self { libm::ceil(self) }
    fn atan(self) -> Self { libm::atan(self) }
    fn sin_cos(self) -> (Self, Self) { (libm::sin(self), libm::cos(self)) }
    fn round_ties_even(self) -> Self { libm::rint(self) }
}
