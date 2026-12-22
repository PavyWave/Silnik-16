//! One tracing setup for every binary.
//!
//! Filter with `LARP_LOG` (falls back to `RUST_LOG`), e.g.
//! `LARP_LOG=larp_loader=trace,info`. A plain release build logs info
//! and above whatever the filter asks for; a build with the `diagnostics`
//! feature can log every level and by default logs the layer's own debug
//! lines too.
//!
//! # Levels
//!
//! - `error`: something failed and has consequences the layer cannot
//!   cover (the device is removed, a call with no fallback fails).
//! - `warn`: something went wrong or is not supported and the layer fell
//!   back in a way that may show (a feature refused, a file missing, a view
//!   left null). Once per kind, with a count if it repeats; never for an
//!   expected event.
//! - `info`, what a release build shows: what is running (build, console,
//!   title, device, the settings and switches in effect, the upscaler),
//!   milestones (the world is running, the title exited), and the periodic
//!   frame line with the presents' timing. A few dozen lines at the start,
//!   then a few lines each report.
//! - `debug`, what a diagnostics build shows: the periodic reports of
//!   counters, once-per-kind notes, the debugging switches' states, and
//!   events that come at most a few hundred times a run.
//! - `trace`: one line per object, call or frame beyond that; shown only
//!   when `LARP_LOG` asks for it.
//!
//! # Form
//!
//! - A message starts with its subject and a colon (`copy queue: ...`,
//!   `pipelines: ...`): the thing it is about, in plain words, not the
//!   module, which the target already names.
//! - Then what happened, in plain words. A report says what it counts and
//!   over what (`per frame`, `since the last line`).
//! - Every number has a label and a unit (`sent 12.3 MB/frame`,
//!   `waited 0.4 ms`); identifiers are fields (`hash=...`).
//! - No history and no commentary: no "as before", run names, or why the
//!   code is as it is. That is for comments.
//! - A count that shows a wrong premise when it is not 0 says `expected 0`.
//! - A long report continues on lines indented two spaces; no line much
//!   past 200 characters.

use tracing_subscriber::EnvFilter;
use tracing_subscriber::filter::LevelFilter;
use tracing_subscriber::layer::SubscriberExt;
use tracing_subscriber::util::SubscriberInitExt;

/// The most verbose level this build can log.
const CAP: LevelFilter = if cfg!(feature = "diagnostics") {
    LevelFilter::TRACE
} else {
    LevelFilter::INFO
};

/// The filter without `LARP_LOG`: info, and in a diagnostics build the
/// debug lines of the layer's own crates (every target starting `larp`).
const DEFAULT: &str = if cfg!(feature = "diagnostics") {
    "info,larp=debug"
} else {
    "info"
};

/// Log lines waiting for the writer thread: game threads (the frame thread logs every few
/// seconds) only append here and never wait on the file, which can stall for seconds (S130: the
/// frame thread 10 s in WriteFile, 1-2 fps). `LARP_LOG_SYNC=1` writes from the logging thread as
/// before.
mod queue {
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Condvar, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    /// Past this much waiting, lines are counted and dropped instead of queued.
    pub(super) const CAP: usize = 64 << 20;

    pub(super) struct Queue {
        pending: Mutex<Vec<u8>>,
        ready: Condvar,
        /// Held while bytes go to the sink, so they leave in the order they were queued.
        writing: Mutex<()>,
        dropped: AtomicU64,
        cap: usize,
    }

    impl Queue {
        pub(super) const fn new(cap: usize) -> Self {
            Self { pending: Mutex::new(Vec::new()), ready: Condvar::new(), writing: Mutex::new(()), dropped: AtomicU64::new(0), cap }
        }

        #[cfg(test)]
        pub(super) fn writing_lock(&self) -> std::sync::MutexGuard<'_, ()> {
            self.writing.lock().unwrap()
        }

        pub(super) fn push(&self, line: &[u8]) {
            let mut p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
            if p.len() + line.len() > self.cap {
                self.dropped.fetch_add(1, Ordering::Relaxed);
                return;
            }
            p.extend_from_slice(line);
            drop(p);
            self.ready.notify_one();
        }

        /// What is queued, with a note first for lines dropped since the last drain.
        fn take(&self) -> Vec<u8> {
            let mut out = std::mem::take(&mut *self.pending.lock().unwrap_or_else(|e| e.into_inner()));
            let dropped = self.dropped.swap(0, Ordering::Relaxed);
            if dropped > 0 {
                let note = format!("log: {dropped} lines dropped while the writer was behind (expected 0)\n");
                out.splice(0..0, note.into_bytes());
            }
            out
        }

        /// Writes everything queued so far to `sink`. A writer that does not let go within
        /// `patience` (a crash with other threads stopped) is not waited for.
        pub(super) fn drain(&self, sink: &mut dyn Write, patience: Duration) {
            let start = Instant::now();
            let guard = loop {
                match self.writing.try_lock() {
                    Ok(g) => break Some(g),
                    Err(std::sync::TryLockError::Poisoned(e)) => break Some(e.into_inner()),
                    Err(std::sync::TryLockError::WouldBlock) if start.elapsed() < patience => std::thread::sleep(Duration::from_millis(1)),
                    Err(std::sync::TryLockError::WouldBlock) => break None,
                }
            };
            let bytes = self.take();
            if !bytes.is_empty() {
                let _ = sink.write_all(&bytes);
                let _ = sink.flush();
            }
            drop(guard);
        }

        /// The writer thread: waits for lines, then writes them out.
        fn run(&self, sink: &mut dyn Write) -> ! {
            loop {
                {
                    let p = self.pending.lock().unwrap_or_else(|e| e.into_inner());
                    drop(self.ready.wait_while(p, |p| p.is_empty() && self.dropped.load(Ordering::Relaxed) == 0));
                }
                self.drain(sink, Duration::MAX);
            }
        }
    }

    pub(super) static QUEUE: Queue = Queue::new(CAP);
    static STARTED: OnceLock<bool> = OnceLock::new();

    /// Starts the writer thread; false if it could not start (the caller writes directly).
    pub(super) fn start() -> bool {
        *STARTED.get_or_init(|| {
            std::thread::Builder::new()
                .name("larp log writer".into())
                .spawn(|| QUEUE.run(&mut std::io::stderr()))
                .is_ok()
        })
    }

    pub(super) fn started() -> bool {
        STARTED.get().copied().unwrap_or(false)
    }

    /// One event's bytes, queued whole when the formatter is done with it.
    pub(super) struct Line(pub(super) Vec<u8>);

    impl Write for Line {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl Drop for Line {
        fn drop(&mut self) {
            QUEUE.push(&self.0);
        }
    }
}

/// Writes out every queued log line now, on this thread (before writing to stderr directly,
/// before the process ends). Waits at most half a second for a writer holding the file.
pub fn flush() {
    if queue::started() {
        queue::QUEUE.drain(&mut std::io::stderr(), std::time::Duration::from_millis(500));
    }
}

/// Flushes the log when dropped: held by `main`, so lines queued last are written when it returns.
pub struct FlushOnDrop;

impl Drop for FlushOnDrop {
    fn drop(&mut self) {
        flush();
    }
}

fn queued_writer() -> queue::Line {
    queue::Line(Vec::with_capacity(256))
}

pub fn init() {
    let filter = std::env::var("LARP_LOG")
        .or_else(|_| std::env::var("RUST_LOG"))
        .ok()
        .and_then(|v| EnvFilter::try_new(v).ok())
        .unwrap_or_else(|| EnvFilter::new(DEFAULT));
    let sync = std::env::var("LARP_LOG_SYNC").is_ok_and(|v| v == "1");
    let writer = if !sync && queue::start() {
        tracing_subscriber::fmt::writer::BoxMakeWriter::new(queued_writer)
    } else {
        tracing_subscriber::fmt::writer::BoxMakeWriter::new(std::io::stderr)
    };
    let _ = tracing_subscriber::registry()
        .with(CAP)
        .with(filter)
        .with(
            tracing_subscriber::fmt::layer()
                .with_target(true)
                .with_timer(LocalTime)
                .with_ansi(std::io::IsTerminal::is_terminal(&std::io::stderr()))
                .with_writer(writer),
        )
        .try_init();
}

/// The PC's local date and time, to the second: `2026-12-12 18:25:02`.
pub fn local_now() -> String {
    #[cfg(windows)]
    {
        let mut t = windows_sys::Win32::Foundation::SYSTEMTIME {
            wYear: 0,
            wMonth: 0,
            wDayOfWeek: 0,
            wDay: 0,
            wHour: 0,
            wMinute: 0,
            wSecond: 0,
            wMilliseconds: 0,
        };
        // SAFETY: fills the struct it is given.
        unsafe { windows_sys::Win32::System::SystemInformation::GetLocalTime(&mut t) };
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond
        )
    }
    #[cfg(not(windows))]
    {
        let s = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        format!("{s}")
    }
}

/// Each log line starts with the PC's local date and time (`local_now`),
/// so a log reads in the player's own clock rather than UTC.
struct LocalTime;

impl tracing_subscriber::fmt::time::FormatTime for LocalTime {
    fn format_time(&self, w: &mut tracing_subscriber::fmt::format::Writer<'_>) -> std::fmt::Result {
        w.write_str(&local_now())
    }
}

#[cfg(test)]
mod tests {
    use super::queue::Queue;
    use std::time::Duration;

    #[test]
    fn queued_lines_come_out_whole_and_in_order() {
        let q = Queue::new(1 << 20);
        q.push(b"one\n");
        q.push(b"two\n");
        let mut out = Vec::new();
        q.drain(&mut out, Duration::from_millis(10));
        assert_eq!(out, b"one\ntwo\n");
        q.drain(&mut out, Duration::from_millis(10));
        assert_eq!(out, b"one\ntwo\n", "nothing twice");
    }

    #[test]
    fn lines_past_the_cap_are_dropped_and_counted() {
        let q = Queue::new(8);
        q.push(b"12345\n");
        q.push(b"67890\n");
        let mut out = Vec::new();
        q.drain(&mut out, Duration::from_millis(10));
        assert_eq!(String::from_utf8(out).unwrap(), "log: 1 lines dropped while the writer was behind (expected 0)\n12345\n");
    }

    #[test]
    fn a_drain_does_not_wait_forever_on_a_stuck_writer() {
        let q = Queue::new(1 << 20);
        q.push(b"x\n");
        // SAFETY of the test: the lock is held here as a stopped writer thread would hold it.
        let held = q_writing(&q);
        let mut out = Vec::new();
        let t = std::time::Instant::now();
        q.drain(&mut out, Duration::from_millis(50));
        assert!(t.elapsed() < Duration::from_secs(2));
        assert_eq!(out, b"x\n");
        drop(held);
    }

    fn q_writing(q: &Queue) -> std::sync::MutexGuard<'_, ()> {
        q.writing_lock()
    }
}