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
            // Loop on reader-count races: a single CAS attempt made
            // concurrent readers spuriously fail, and rav1d unwraps
            // try_read in task completion paths.
            loop {
                let state = self.state.load(Ordering::Acquire);
                if state == usize::MAX {
                    return None;
                }
                if self
                    .state
                    .compare_exchange(state, state + 1, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
                {
                    return Some(RwLockReadGuard { lock: self });
                }
                core::hint::spin_loop();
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

    /// Ticket condvar with a timeout backstop. `wait` takes a
    /// ticket while still holding the mutex, releases it, and spins
    /// until its ticket is served or a deadline passes; the timeout
    /// makes a lost wakeup self-healing because every rav1d wait
    /// site rechecks its predicate. `notify_one` serves the oldest
    /// waiting ticket only, so waiters do not thundering-herd the
    /// task lock; `notify_all` serves every registered ticket.
    pub struct Condvar {
        next_ticket: AtomicU32,
        served: AtomicU32,
    }

    impl Default for Condvar {
        fn default() -> Self {
            Self::new()
        }
    }

    impl Condvar {
        pub const fn new() -> Self {
            Self {
                next_ticket: AtomicU32::new(0),
                served: AtomicU32::new(0),
            }
        }

        pub fn wait<T>(&self, guard: &mut MutexGuard<'_, T>) {
            let ticket = self.next_ticket.fetch_add(1, Ordering::AcqRel);
            let mutex = guard.mutex;
            mutex.locked.store(false, Ordering::Release);
            // Deadline backstop (~2M spins): a notify that raced the
            // ticket registration cannot strand this waiter forever.
            let mut spins = 0u32;
            while self.served.load(Ordering::Acquire) <= ticket {
                spins = spins.wrapping_add(1);
                if spins > 2_000_000 {
                    break;
                }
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
            // Serve one more ticket, but never run ahead of the
            // tickets actually taken: a notify with no waiter must
            // not pre-serve a future waiter.
            loop {
                let served = self.served.load(Ordering::Acquire);
                if served >= self.next_ticket.load(Ordering::Acquire) {
                    return;
                }
                if self
                    .served
                    .compare_exchange(served, served + 1, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    return;
                }
            }
        }

        pub fn notify_all(&self) {
            let next = self.next_ticket.load(Ordering::Acquire);
            loop {
                let served = self.served.load(Ordering::Acquire);
                if served >= next {
                    return;
                }
                if self
                    .served
                    .compare_exchange(served, next, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    return;
                }
            }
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

/// Thread shim over a host-registered spawner. The UEFI player
/// registers dedicated AP slots; host builds register std threads.
/// Without a spawner, spawn fails and the decoder must stay
/// single-threaded (the caller clamps n_threads accordingly).
pub mod thread {
    use alloc::boxed::Box;
    use alloc::sync::Arc;
    use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// Runs `job` on another core; returns false if no slot is free.
    pub type Spawner = fn(Box<dyn FnOnce() + Send>) -> bool;
    static SPAWNER: AtomicUsize = AtomicUsize::new(0);
    static NEXT_ID: AtomicUsize = AtomicUsize::new(2);

    pub fn set_spawner(spawner: Spawner) {
        SPAWNER.store(spawner as usize, Ordering::Release);
    }

    pub fn has_spawner() -> bool {
        SPAWNER.load(Ordering::Acquire) != 0
    }

    pub struct JoinHandle<T> {
        done: Arc<AtomicBool>,
        _marker: core::marker::PhantomData<T>,
    }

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

        pub fn spawn<F, T>(self, f: F) -> Result<JoinHandle<T>, ()>
        where
            F: FnOnce() -> T + Send + 'static,
            T: Send + 'static,
        {
            let spawner = SPAWNER.load(Ordering::Acquire);
            if spawner == 0 {
                return Err(());
            }
            // SAFETY: set_spawner stores a valid fn pointer.
            let spawner: Spawner = unsafe { core::mem::transmute(spawner) };
            let done = Arc::new(AtomicBool::new(false));
            let done2 = done.clone();
            let _id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let job: Box<dyn FnOnce() + Send> = Box::new(move || {
                let _ = f();
                done2.store(true, Ordering::Release);
            });
            if spawner(job) {
                Ok(JoinHandle {
                    done,
                    _marker: core::marker::PhantomData,
                })
            } else {
                Err(())
            }
        }
    }

    impl<T> JoinHandle<T> {
        pub fn thread(&self) -> &Thread {
            &Thread
        }

        /// Spin until the worker closure has returned.
        pub fn wait(&self) {
            while !self.done.load(Ordering::Acquire) {
                core::hint::spin_loop();
            }
        }

        pub fn join(self) -> Result<T, ()> {
            self.wait();
            // The return value is dropped in the worker closure;
            // rav1d workers return unit.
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
