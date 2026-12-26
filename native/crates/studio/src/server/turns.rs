//! The queue in front of the model: one answer is written at a time, and requests that come
//! together are answered in the order they came.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Requests that may stand in line; the next one is told to come back later (429).
const PLACES: usize = 64;
/// The longest a request stands in line.
const PATIENCE: Duration = Duration::from_secs(600);

#[derive(Default)]
struct Line {
    next: u64,
    waiting: VecDeque<u64>,
}

#[derive(Default)]
pub struct Turns {
    line: Mutex<Line>,
    moved: Condvar,
}

/// The right to use the model; the next in line gets it when this is dropped.
pub struct Turn<'a> {
    of: &'a Turns,
    ticket: u64,
}

impl Turns {
    fn lock(&self) -> MutexGuard<'_, Line> {
        self.line.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn leave(&self, ticket: u64) {
        self.lock().waiting.retain(|t| *t != ticket);
        self.moved.notify_all();
    }

    /// Stand in line until it is this request's turn. None when the line is full, the server
    /// stops, or it took too long.
    pub fn wait(&self, stop: &AtomicBool) -> Option<Turn<'_>> {
        let mut line = self.lock();
        if line.waiting.len() >= PLACES {
            return None;
        }
        let ticket = line.next;
        line.next += 1;
        line.waiting.push_back(ticket);
        let since = Instant::now();
        while line.waiting.front() != Some(&ticket) {
            if stop.load(Ordering::Relaxed) || since.elapsed() > PATIENCE {
                drop(line);
                self.leave(ticket);
                return None;
            }
            line = self.moved.wait_timeout(line, Duration::from_millis(200)).unwrap_or_else(|e| e.into_inner()).0;
        }
        Some(Turn { of: self, ticket })
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        self.of.leave(self.ticket);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn requests_are_answered_one_at_a_time_in_the_order_they_came() {
        let (turns, stop) = (Arc::new(Turns::default()), Arc::new(AtomicBool::new(false)));
        let order = Arc::new(Mutex::new(Vec::new()));
        let first = turns.wait(&stop).unwrap();
        let threads: Vec<_> = (0..6)
            .map(|i| {
                let (t, s, o) = (turns.clone(), stop.clone(), order.clone());
                let h = std::thread::spawn(move || {
                    let _turn = t.wait(&s).unwrap();
                    o.lock().unwrap().push(i);
                });
                while turns.lock().waiting.len() < i + 2 {
                    std::thread::yield_now();
                }
                h
            })
            .collect();
        assert!(order.lock().unwrap().is_empty(), "someone went before the first had finished");
        drop(first);
        for t in threads {
            t.join().unwrap();
        }
        assert_eq!(*order.lock().unwrap(), vec![0, 1, 2, 3, 4, 5]);
        assert!(turns.lock().waiting.is_empty());
    }

    #[test]
    fn a_full_line_and_a_stopping_server_turn_requests_away() {
        let (turns, stop) = (Turns::default(), AtomicBool::new(false));
        let first = turns.wait(&stop).unwrap();
        turns.lock().waiting.extend(1000..1000 + PLACES as u64);
        assert!(turns.wait(&stop).is_none());
        turns.lock().waiting.retain(|t| *t < 1000);
        stop.store(true, Ordering::Relaxed);
        assert!(turns.wait(&stop).is_none());
        drop(first);
        assert!(turns.lock().waiting.is_empty());
    }
}
