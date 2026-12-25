//! `f64::exp2` via libm for the no_std build.
pub trait FloatExt {
    fn exp2(self) -> Self;
}
impl FloatExt for f64 {
    fn exp2(self) -> Self { libm::exp2(self) }
}
