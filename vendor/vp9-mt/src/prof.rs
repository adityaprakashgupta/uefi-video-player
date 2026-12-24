//! No-op profiler stub for the no_std UEFI vendor patch. The upstream
//! stage profiler needs std::time and thread-locals; decode behaviour
//! is unchanged with profiling compiled out.

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum S {
    Other = 0,
    Header,
    ModeInfo,
    Detokenize,
    IntraPred,
    InterPred,
    InvTxAdd,
    LoopFilter,
    FrameSetup,
    Adapt,
    RefUpdate,
}

pub struct Scope;
impl Scope {
    #[inline]
    pub fn new(_stage: S) -> Self {
        Scope
    }
}

#[macro_export]
macro_rules! dprof {
    ($stage:expr, $body:expr) => {
        $body
    };
}
pub use dprof;

pub fn dump() {}
pub fn set_enabled(_on: bool) {}
