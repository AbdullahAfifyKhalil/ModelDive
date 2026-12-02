//! A pool of worker threads kept alive for the life of the program.
//!
//! A forward pass runs hundreds of small parallel steps per token; starting threads for each one
//! would cost more than the work. `run(n, f)` calls `f(0..n)` across the pool and waits.

use std::sync::{Arc, Condvar, Mutex, OnceLock};

type Job = Box<dyn Fn(usize) + Send + Sync>;

struct State {
    job: Option<Arc<Job>>,
    next: usize,
    total: usize,
    done: usize,
    generation: u64,
}

struct Pool {
    state: Mutex<State>,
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
            state: Mutex::new(State { job: None, next: 0, total: 0, done: 0, generation: 0 }),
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
    let mut seen = 0u64;
    loop {
        let job = {
            let mut s = pool.state.lock().unwrap();
            while s.generation == seen || s.job.is_none() {
                s = pool.work.wait(s).unwrap();
                if s.job.is_some() && s.generation != seen {
                    break;
                }
            }
            seen = s.generation;
            s.job.clone().unwrap()
        };
        drain(pool, &job);
    }
}

/// Take task numbers until none are left.
fn drain(pool: &Pool, job: &Arc<Job>) {
    loop {
        let task = {
            let mut s = pool.state.lock().unwrap();
            if s.next >= s.total || !s.job.as_ref().is_some_and(|j| Arc::ptr_eq(j, job)) {
                return;
            }
            s.next += 1;
            s.next - 1
        };
        job(task);
        let mut s = pool.state.lock().unwrap();
        s.done += 1;
        if s.done == s.total {
            pool.finished.notify_all();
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
    // Only one parallel step at a time; nested calls run inline.
    static BUSY: Mutex<()> = Mutex::new(());
    let Ok(_guard) = BUSY.try_lock() else {
        (0..n).for_each(f);
        return;
    };
    let f_ref: &(dyn Fn(usize) + Sync) = &f;
    // The job only lives until this function returns, and this function waits for every task, so
    // the borrow outlives every use of it.
    let job: Job = unsafe { std::mem::transmute::<Box<dyn Fn(usize) + Sync + '_>, Job>(Box::new(f_ref)) };
    let job = Arc::new(job);
    {
        let mut s = pool.state.lock().unwrap();
        s.job = Some(job.clone());
        s.next = 0;
        s.total = n;
        s.done = 0;
        s.generation += 1;
    }
    pool.work.notify_all();
    drain(pool, &job);
    let mut s = pool.state.lock().unwrap();
    while s.done < s.total {
        s = pool.finished.wait(s).unwrap();
    }
    s.job = None;
}

pub fn size() -> usize {
    pool().size
}
