//! A pool of worker threads kept alive for the life of the program.
//!
//! A forward pass runs hundreds of small parallel steps per token; starting threads for each one
//! would cost more than the work. `run(n, f)` calls `f(0..n)` across the pool and waits.

use std::any::Any;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

thread_local! {
    static IN_PARALLEL: Cell<bool> = const { Cell::new(false) };
}

/// Returns `true` when the calling thread is currently executing inside a parallel worker section.
pub fn in_parallel() -> bool {
    IN_PARALLEL.with(Cell::get)
}

type Job = Box<dyn Fn(usize) + Send + Sync>;

struct State {
    job: Option<Arc<Job>>,
    /// Workers currently holding a local `Arc<Job>` clone for the current generation.
    holders: usize,
    generation: u64,
    panic: Option<Box<dyn Any + Send>>,
}

struct Pool {
    state: Mutex<State>,
    /// Lock-free work counter for fast task claiming without mutex contention.
    next_task: AtomicUsize,
    total_tasks: AtomicUsize,
    panicked: AtomicBool,
    work: Condvar,
    finished: Condvar,
    size: usize,
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        // MODELDIVE_THREADS (set from the app's settings) caps the pool; otherwise every core.
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        let size = std::env::var("MODELDIVE_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 0).unwrap_or(cores).min(cores.max(1) * 2);
        let pool: &'static Pool = Box::leak(Box::new(Pool {
            state: Mutex::new(State { job: None, holders: 0, generation: 0, panic: None }),
            next_task: AtomicUsize::new(0),
            total_tasks: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            work: Condvar::new(),
            finished: Condvar::new(),
            size,
        }));
        for _ in 0..size.saturating_sub(1) {
            std::thread::spawn(move || worker(pool));
        }
        pool
    })
}

/// Mark the calling thread as work the user is waiting for, but below the window's own thread, so
/// drawing stays smooth while a model runs on every core.
pub fn below_interface() {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn pthread_set_qos_class_self_np(class: u32, relative: i32) -> i32;
        }
        // QOS_CLASS_USER_INITIATED
        unsafe { pthread_set_qos_class_self_np(0x19, 0) };
    }
}

fn worker(pool: &'static Pool) {
    below_interface();
    IN_PARALLEL.with(|f| f.set(true));
    let mut seen = 0u64;
    loop {
        let job = {
            let mut s = pool.state.lock().unwrap_or_else(|e| e.into_inner());
            while s.generation == seen || s.job.is_none() {
                s = pool.work.wait(s).unwrap_or_else(|e| e.into_inner());
                if s.job.is_some() && s.generation != seen {
                    break;
                }
            }
            seen = s.generation;
            s.holders += 1;
            s.job.clone().unwrap()
        };
        drain(pool, &job);
        // Drop local `Arc<Job>` BEFORE decrementing `holders` so `run()` never returns while a
        // worker still holds an `Arc<Job>` pointing at stack-borrowed closure state.
        drop(job);
        let mut s = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        s.holders -= 1;
        if s.holders == 0 {
            pool.finished.notify_all();
        }
    }
}

/// Take task numbers until none are left (or another task panicked).
/// Uses lock-free `AtomicUsize::fetch_add` to avoid mutex thrashing on fine-grained workloads.
fn drain(pool: &Pool, job: &Arc<Job>) {
    let total = pool.total_tasks.load(Ordering::Acquire);
    loop {
        if pool.panicked.load(Ordering::Acquire) {
            return;
        }
        let task = pool.next_task.fetch_add(1, Ordering::Relaxed);
        if task >= total {
            return;
        }
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(task)));
        if let Err(payload) = res {
            pool.panicked.store(true, Ordering::Release);
            let mut s = pool.state.lock().unwrap_or_else(|e| e.into_inner());
            if s.panic.is_none() {
                s.panic = Some(payload);
            }
            pool.finished.notify_all();
            return;
        }
    }
}

/// Call `f(i)` for every `i` in `0..n`, spread over all cores, and return when all are done.
pub fn run<F: Fn(usize) + Sync>(n: usize, f: F) {
    if n == 0 {
        return;
    }
    if n == 1 {
        f(0);
        return;
    }
    let pool = pool();
    // Only one parallel step at a time; nested calls run inline. Atomic flag avoids mutex poison.
    static BUSY: AtomicBool = AtomicBool::new(false);
    if BUSY.compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        (0..n).for_each(f);
        return;
    }
    struct BusyGuard(bool);
    impl Drop for BusyGuard {
        fn drop(&mut self) {
            IN_PARALLEL.with(|flag| flag.set(self.0));
            BUSY.store(false, Ordering::Release);
        }
    }
    let prev_par = IN_PARALLEL.with(|flag| flag.replace(true));
    let _busy = BusyGuard(prev_par);

    let boxed: Box<dyn Fn(usize) + Send + Sync + '_> = Box::new(&f);
    // SAFETY: Only the lifetime is erased from `'_` to `'static` (identical trait object vtable).
    // `s.job` is cleared under the lock and we wait until `s.active == 0` AND `s.holders == 0`
    // (every worker has dropped its `Arc<Job>` clone) before `run` returns or unwinds.
    let job: Job = unsafe { std::mem::transmute::<Box<dyn Fn(usize) + Send + Sync + '_>, Job>(boxed) };
    let job = Arc::new(job);
    {
        let mut s = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        pool.total_tasks.store(n, Ordering::Release);
        pool.next_task.store(0, Ordering::Release);
        pool.panicked.store(false, Ordering::Release);
        s.job = Some(job.clone());
        s.panic = None;
        s.generation = s.generation.wrapping_add(1);
    }
    pool.work.notify_all();
    drain(pool, &job);
    let panic = {
        let mut s = pool.state.lock().unwrap_or_else(|e| e.into_inner());
        s.job = None;
        while s.holders > 0 {
            s = pool.finished.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.panic.take()
    };
    drop(job);
    drop(_busy);
    if let Some(payload) = panic {
        std::panic::resume_unwind(payload);
    }
}

pub fn size() -> usize {
    pool().size
}

/// Configured worker thread count (honors `MODELDIVE_THREADS`).
pub fn threads() -> usize {
    pool().size
}
