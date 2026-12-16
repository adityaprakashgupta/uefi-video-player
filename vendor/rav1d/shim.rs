//! `no_std` shims replacing the std/parking_lot pieces rav1d uses.
//!
//! The player runs the decoder single-threaded (`n_threads = 1`), so
//! locks are uncontended spin locks and the condvar only ever needs
//! to compile; worker-thread spawning is not supported here.

pub mod parking_lot {
    use core::cell::UnsafeCell;
    use core::ops::{Deref, DerefMut};
    use core::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

    pub struct Mutex<T> {
        locked: AtomicBool,
        data: UnsafeCell<T>,
    }

    unsafe impl<T: Send> Send for Mutex<T> {}
    unsafe impl<T: Send> Sync for Mutex<T> {}

    pub struct MutexGuard<'a, T> {
        mutex: &'a Mutex<T>,
    }

    impl<T> Mutex<T> {
        pub const fn new(data: T) -> Self {
            Self {
                locked: AtomicBool::new(false),
                data: UnsafeCell::new(data),
            }
        }

        pub fn lock(&self) -> MutexGuard<'_, T> {
            loop {
                if let Some(guard) = self.try_lock() {
                    return guard;
                }
                core::hint::spin_loop();
            }
        }

        pub fn try_lock(&self) -> Option<MutexGuard<'_, T>> {
            if self
                .locked
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                Some(MutexGuard { mutex: self })
            } else {
                None
            }
        }

        pub fn get_mut(&mut self) -> &mut T {
            self.data.get_mut()
        }

        pub fn into_inner(self) -> T {
            self.data.into_inner()
        }
    }

    impl<T: Default> Default for Mutex<T> {
        fn default() -> Self {
            Self::new(T::default())
        }
    }

    impl<T> Deref for MutexGuard<'_, T> {
        type Target = T;
        fn deref(&self) -> &T {
            // SAFETY: the guard holds the lock.
            unsafe { &*self.mutex.data.get() }
        }
    }

    impl<T> DerefMut for MutexGuard<'_, T> {
        fn deref_mut(&mut self) -> &mut T {
            // SAFETY: the guard holds the lock exclusively.
            unsafe { &mut *self.mutex.data.get() }
        }
    }

    impl<T> Drop for MutexGuard<'_, T> {
        fn drop(&mut self) {
            self.mutex.locked.store(false, Ordering::Release);
        }
    }

    /// Spin rwlock: state 0 = free, usize::MAX = write-locked,
    /// otherwise the reader count.
    pub struct RwLock<T> {
        state: AtomicUsize,
        data: UnsafeCell<T>,
    }

    unsafe impl<T: Send> Send for RwLock<T> {}
    unsafe impl<T: Send + Sync> Sync for RwLock<T> {}

    pub struct RwLockReadGuard<'a, T> {
        lock: &'a RwLock<T>,
    }

    pub struct RwLockWriteGuard<'a, T> {
        lock: &'a RwLock<T>,
    }

    impl<T> RwLock<T> {
        pub const fn new(data: T) -> Self {
            Self {
                state: AtomicUsize::new(0),
                data: UnsafeCell::new(data),
            }
        }

        pub fn read(&self) -> RwLockReadGuard<'_, T> {
            loop {
                if let Some(guard) = self.try_read() {
                    return guard;
                }
                core::hint::spin_loop();
            }
        }

        pub fn try_read(&self) -> Option<RwLockReadGuard<'_, T>> {
            let state = self.state.load(Ordering::Acquire);
            if state == usize::MAX {
                return None;
            }
            if self
                .state
                .compare_exchange(state, state + 1, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                Some(RwLockReadGuard { lock: self })
            } else {
                None
            }
        }

        pub fn write(&self) -> RwLockWriteGuard<'_, T> {
            loop {
                if let Some(guard) = self.try_write() {
                    return guard;
                }
                core::hint::spin_loop();
            }
        }

        pub fn try_write(&self) -> Option<RwLockWriteGuard<'_, T>> {
            if self
                .state
                .compare_exchange(0, usize::MAX, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                Some(RwLockWriteGuard { lock: self })
            } else {
                None
            }
        }

        pub fn get_mut(&mut self) -> &mut T {
            self.data.get_mut()
        }

        pub fn into_inner(self) -> T {
            self.data.into_inner()
        }
    }

    impl<T: Default> Default for RwLock<T> {
        fn default() -> Self {
            Self::new(T::default())
        }
    }

    pub struct RwLockReadGuardMap<'a, T, U> {
        _guard: RwLockReadGuard<'a, T>,
        ptr: *const U,
    }

    impl<'a, T> RwLockReadGuard<'a, T> {
        pub fn map<U, F>(guard: Self, f: F) -> RwLockReadGuardMap<'a, T, U>
        where
            F: FnOnce(&T) -> &U,
        {
            let ptr = f(&guard) as *const U;
            RwLockReadGuardMap { _guard: guard, ptr }
        }
    }

    impl<T, U> Deref for RwLockReadGuardMap<'_, T, U> {
        type Target = U;
        fn deref(&self) -> &U {
            // SAFETY: the read guard is held for the map's lifetime.
            unsafe { &*self.ptr }
        }
    }

    impl<T> Deref for RwLockReadGuard<'_, T> {
        type Target = T;
        fn deref(&self) -> &T {
            // SAFETY: the guard holds a read lock.
            unsafe { &*self.lock.data.get() }
        }
    }

    impl<T> Drop for RwLockReadGuard<'_, T> {
        fn drop(&mut self) {
            self.lock.state.fetch_sub(1, Ordering::Release);
        }
    }

    impl<T> Deref for RwLockWriteGuard<'_, T> {
        type Target = T;
        fn deref(&self) -> &T {
            // SAFETY: the guard holds the write lock.
            unsafe { &*self.lock.data.get() }
        }
    }

    impl<T> DerefMut for RwLockWriteGuard<'_, T> {
        fn deref_mut(&mut self) -> &mut T {
            // SAFETY: the guard holds the write lock exclusively.
            unsafe { &mut *self.lock.data.get() }
        }
    }

    impl<T> Drop for RwLockWriteGuard<'_, T> {
        fn drop(&mut self) {
            self.lock.state.store(0, Ordering::Release);
        }
    }

    /// Generation-counting condvar. `wait` releases the mutex and
    /// spins until a notify bumps the generation, then relocks.
    /// Only multi-threaded paths wait, and those are disabled in
    /// this build; this exists so they compile.
    pub struct Condvar {
        generation: AtomicU32,
    }

    impl Default for Condvar {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Condvar {
        pub const fn new() -> Self {
            Self {
                generation: AtomicU32::new(0),
            }
        }

        pub fn wait<T>(&self, guard: &mut MutexGuard<'_, T>) {
            let generation = self.generation.load(Ordering::Acquire);
            let mutex = guard.mutex;
            // Release without running the guard's drop twice: the
            // guard is relocked in place before returning.
            mutex.locked.store(false, Ordering::Release);
            while self.generation.load(Ordering::Acquire) == generation {
                core::hint::spin_loop();
            }
            loop {
                if mutex
                    .locked
                    .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    break;
                }
                core::hint::spin_loop();
            }
        }

        pub fn notify_one(&self) {
            self.generation.fetch_add(1, Ordering::Release);
        }

        pub fn notify_all(&self) {
            self.generation.fetch_add(1, Ordering::Release);
        }
    }
}

/// Spin `Once`, enough for one-time CPU init on a single core.
pub struct Once {
    state: AtomicU32Shim,
}

struct AtomicU32Shim(core::sync::atomic::AtomicU32);

impl Once {
    pub const fn new() -> Self {
        Self {
            state: AtomicU32Shim(core::sync::atomic::AtomicU32::new(0)),
        }
    }

    pub fn call_once<F: FnOnce()>(&self, f: F) {
        use core::sync::atomic::Ordering;
        if self
            .state
            .0
            .compare_exchange(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            f();
            self.state.0.store(2, Ordering::Release);
        } else {
            while self.state.0.load(Ordering::Acquire) != 2 {
                core::hint::spin_loop();
            }
        }
    }
}

/// Minimal `OnceLock` over the spin mutex.
pub struct OnceLock<T> {
    inner: parking_lot::Mutex<Option<T>>,
}

impl<T> OnceLock<T> {
    pub const fn new() -> Self {
        Self {
            inner: parking_lot::Mutex::new(None),
        }
    }

    pub fn get_or_init<F: FnOnce() -> T>(&self, f: F) -> &T {
        let mut guard = self.inner.lock();
        if guard.is_none() {
            *guard = Some(f());
        }
        drop(guard);
        // SAFETY: initialised above and never cleared; the reference
        // outlives the lock because the value is never moved out.
        let guard = self.inner.lock();
        let ptr = guard.as_ref().unwrap() as *const T;
        drop(guard);
        unsafe { &*ptr }
    }
}

/// Thread shim: spawning is unsupported (single-threaded build),
/// `park` spins. Only the `n_threads > 1` paths touch these.
pub mod thread {
    pub struct JoinHandle<T>(core::marker::PhantomData<T>);

    pub struct Thread;

    impl Thread {
        pub fn unpark(&self) {}
        pub fn id(&self) -> ThreadId {
            ThreadId(1)
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct ThreadId(u64);

    pub fn current() -> Thread {
        Thread
    }

    pub fn park() {
        core::hint::spin_loop();
    }

    pub struct Builder {
        name: Option<alloc::string::String>,
    }

    impl Builder {
        pub fn new() -> Self {
            Self { name: None }
        }

        pub fn name(mut self, name: alloc::string::String) -> Self {
            self.name = Some(name);
            self
        }

        pub fn spawn<F, T>(self, _f: F) -> Result<JoinHandle<T>, ()>
        where
            F: FnOnce() -> T,
        {
            Err(())
        }
    }

    impl<T> JoinHandle<T> {
        pub fn thread(&self) -> &Thread {
            &Thread
        }

        pub fn join(self) -> Result<T, ()> {
            Err(())
        }
    }
}

/// Backtrace stub for debug-only overlap diagnostics.
pub mod backtrace {
    #[derive(Debug)]
    pub struct Backtrace;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum BacktraceStatus {
        Unsupported,
        Captured,
    }

    impl Backtrace {
        pub fn disabled() -> Self {
            Self
        }

        pub fn capture() -> Self {
            Self
        }

        pub fn status(&self) -> BacktraceStatus {
            BacktraceStatus::Unsupported
        }
    }

    impl core::fmt::Display for Backtrace {
        fn fmt(&self, _f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            Ok(())
        }
    }
}
