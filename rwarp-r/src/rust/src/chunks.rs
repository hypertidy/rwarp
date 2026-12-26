//! `warp_exec()`'s chunk loop on several threads.
//!
//! The calling thread reads, as `read_fn` is R code and R runs on one
//! thread; the others warp what has been read. When enough chunks are
//! waiting, and once all are read, the calling thread warps too.
//!
//! Nothing here calls R but `read`, on the calling thread. `read` returns R's
//! errors: a longjmp from it would skip joining the threads.

use rwarp::warp::KernelScaling;
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

/// One chunk, read.
pub struct ChunkWork<T> {
    /// As read, band-sequential, until the first job interleaves it.
    raw: Mutex<Vec<T>>,
    data: OnceLock<Vec<T>>,
    pub dst_off: [usize; 2],
    pub dst_size: [usize; 2],
    pub src_off: [usize; 2],
    pub src_size: [usize; 2],
    pub scale: KernelScaling,
    /// Bands not yet in the target.
    left: AtomicUsize,
}

impl<T: Copy> ChunkWork<T> {
    pub fn new(
        raw: Vec<T>, dst_off: [usize; 2], dst_size: [usize; 2],
        src_off: [usize; 2], src_size: [usize; 2], scale: KernelScaling,
    ) -> Self {
        Self { raw: Mutex::new(raw), data: OnceLock::new(), dst_off, dst_size, src_off, src_size, scale, left: AtomicUsize::new(0) }
    }

    /// The source window, pixel-interleaved.
    pub fn data(&self, nb: usize) -> &[T] {
        self.data.get_or_init(|| {
            let raw = std::mem::take(&mut *lock(&self.raw));
            super::interleave(raw, self.src_size[0] * self.src_size[1], nb)
        })
    }
}

/// Some rows of a chunk's target window.
pub struct Job<T> {
    pub chunk: Arc<ChunkWork<T>>,
    pub rows: Range<usize>,
    /// Its place in the plan's order.
    seq: usize,
}

struct Queue<T> {
    jobs: VecDeque<Job<T>>,
    /// Chunks read and not yet wholly in the target.
    held: usize,
    /// No more jobs will come.
    closed: bool,
    error: Option<String>,
}

/// Tiles go into the target in the plan's order; one that is early waits.
struct Placed<T> {
    out: Vec<T>,
    next: usize,
    waiting: BTreeMap<usize, (Job<T>, Vec<T>)>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Read chunks `0..n` in order, warp each as up to `per_chunk` bands of rows,
/// each a multiple of `whole` rows but a chunk's last, and place them into `out`. At most `threads` chunks are held at once. The
/// calling thread warps through `t`; each other one through its own `build()`,
/// as a transformer over libproj can't be shared.
#[allow(clippy::too_many_arguments)]
pub fn run<T, X, S>(
    n: usize,
    per_chunk: usize,
    whole: usize,
    threads: usize,
    out: Vec<T>,
    mut read: impl FnMut(usize) -> Result<ChunkWork<T>, String>,
    t: &X,
    build: &(impl Fn() -> Result<X, String> + Sync),
    warp: impl Fn(&X, &Job<T>, &mut Option<S>) -> Result<Vec<T>, String> + Sync,
    place: impl Fn(&mut Vec<T>, &Job<T>, &[T]) + Sync,
) -> Result<Vec<T>, String>
where
    T: Copy + Send + Sync,
{
    let queue = Mutex::new(Queue { jobs: VecDeque::new(), held: 0, closed: false, error: None });
    let changed = Condvar::new();
    let placed = Mutex::new(Placed { out, next: 0, waiting: BTreeMap::new() });

    let fail = |e: String| {
        let mut q = lock(&queue);
        q.error.get_or_insert(e);
        q.jobs.clear();
        q.closed = true;
        changed.notify_all();
    };
    let work = |t: &X, job: Job<T>, state: &mut Option<S>| {
        let done = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
            let tile = warp(t, &job, state)?;
            let mut finished = 0;
            let mut g = lock(&placed);
            let p = &mut *g;
            p.waiting.insert(job.seq, (job, tile));
            while let Some((job, tile)) = p.waiting.remove(&p.next) {
                place(&mut p.out, &job, &tile);
                p.next += 1;
                if job.chunk.left.fetch_sub(1, Ordering::AcqRel) == 1 { finished += 1; }
            }
            drop(g);
            if finished > 0 {
                lock(&queue).held -= finished;
                changed.notify_all();
            }
            Ok(())
        }));
        match done {
            Ok(Ok(())) => {}
            Ok(Err(e)) => fail(e),
            Err(_) => fail("a warp thread panicked".into()),
        }
    };
    // the next job, waiting for one; None when there will be none
    let take = || {
        let mut q = lock(&queue);
        loop {
            if let Some(j) = q.jobs.pop_front() { return Some(j); }
            if q.closed { return None; }
            q = changed.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    };

    std::thread::scope(|s| {
        for _ in 1..threads.min(n.saturating_mul(per_chunk)) {
            s.spawn(|| {
                let Some(mut job) = take() else { return };
                let t = match catch_unwind(AssertUnwindSafe(build)) {
                    Ok(Ok(t)) => t,
                    Ok(Err(e)) => return fail(e),
                    Err(_) => return fail("a warp thread panicked".into()),
                };
                let mut state = None;
                loop {
                    work(&t, job, &mut state);
                    job = match take() { Some(j) => j, None => return };
                }
            });
        }

        // the calling thread
        let mut state = None;
        let mut seq = 0;
        for i in 0..n {
            // room for another chunk, warping until there is
            loop {
                let mut q = lock(&queue);
                if q.error.is_some() { return; }
                if q.held < threads { break; }
                match q.jobs.pop_front() {
                    Some(job) => {
                        drop(q);
                        work(t, job, &mut state);
                    }
                    None => drop(changed.wait(q).unwrap_or_else(|e| e.into_inner())),
                }
            }
            let chunk = match catch_unwind(AssertUnwindSafe(|| read(i))) {
                Ok(Ok(c)) => Arc::new(c),
                Ok(Err(e)) => return fail(e),
                Err(_) => return fail("reading a chunk panicked".into()),
            };
            let rows = chunk.dst_size[1];
            let per = rows.div_ceil(per_chunk).max(1).next_multiple_of(whole);
            let bands: Vec<Range<usize>> = (0..rows).step_by(per).map(|r| r..(r + per).min(rows)).collect();
            if bands.is_empty() { continue; }
            chunk.left.store(bands.len(), Ordering::Release);
            let mut q = lock(&queue);
            if q.error.is_some() { return; }
            q.held += 1;
            for rows in bands {
                q.jobs.push_back(Job { chunk: chunk.clone(), rows, seq });
                seq += 1;
            }
            drop(q);
            changed.notify_all();
        }
        lock(&queue).closed = true;
        changed.notify_all();
        while let Some(job) = take() { work(t, job, &mut state); }
    });

    let error = lock(&queue).error.take();
    match error {
        Some(e) => Err(e),
        None => Ok(placed.into_inner().unwrap_or_else(|e| e.into_inner()).out),
    }
}
