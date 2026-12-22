//! The title's `Sleep`, passed to the host with the call's place in the
//! title noted for the frame's waits (`larp_gpu::framewaits`): its
//! polls sleep where its render thread ends a frame and where one of its
//! pools has run out, and only the place tells those apart.
#![allow(non_snake_case)]

use crate::{HleModule, hle_export, runtime};

/// `Sleep(ms)`: the return address is the place, and it is on the stack
/// only here, before any frame of ours.
#[unsafe(naked)]
extern "system" fn Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from)
}

/// `Sleep(ms)` called from `caller`.
extern "system" fn sleep_from(ms: u32, caller: usize) {
    // An offset past the image's end is a caller above the title, and
    // reads as one.
    let place = runtime::main_image().and_then(|base| caller.checked_sub(base)).unwrap_or(0);
    // SAFETY: plain wait.
    larp_gpu::framewaits::title_sleep(place, ms, || unsafe { windows_sys::Win32::System::Threading::Sleep(ms) });
}

pub(crate) fn module() -> HleModule {
    let mut exports = vec![hle_export!(Sleep)];
    if releasers::marks().is_some() {
        exports.extend([
            crate::HleExport { name: "WaitForSingleObject", address: releasers::WaitForSingleObject as *const () as usize },
            crate::HleExport { name: "ReleaseSemaphore", address: releasers::ReleaseSemaphore as *const () as usize },
            crate::HleExport { name: "SetEvent", address: releasers::SetEvent as *const () as usize },
        ]);
    }
    HleModule {
        name: "waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports,
    }
}

/// `XCL_WAIT_RELEASERS=<rva>[,<rva>...]` (diagnostics): for the title's waits on a semaphore
/// whose call chain passes a marked return address (the frame thread's job wait, +0x4e7f358),
/// which title code released the semaphore last before each wait returned: what the frame
/// waited for. Logged every 10 s as `WAIT_RELEASERS`.
pub mod releasers {
    use std::collections::{HashMap, HashSet};
    use std::ffi::c_void;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    /// Maps a return address in translated code to its guest instruction (set by the host).
    pub static GUEST_OF: OnceLock<fn(usize) -> Option<usize>> = OnceLock::new();

    const FRAMES: usize = 48;
    /// Title frames kept for a releaser (innermost first).
    const PATH: usize = 6;

    pub(super) fn marks() -> Option<&'static [usize]> {
        static MARKS: OnceLock<Option<Vec<usize>>> = OnceLock::new();
        MARKS.get_or_init(|| {
            let v = std::env::var("XCL_WAIT_RELEASERS").ok()?;
            let m = parse_marks(&v);
            (!m.is_empty()).then_some(m)
        }).as_deref()
    }

    /// Hex RVAs, with or without 0x, comma-separated.
    pub(crate) fn parse_marks(spec: &str) -> Vec<usize> {
        spec.split(',').filter_map(|x| usize::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).collect()
    }

    #[derive(Default)]
    struct State {
        /// Semaphores a marked wait waited on.
        watched: HashSet<usize>,
        /// The last releaser's title path per watched semaphore.
        last: HashMap<usize, Vec<usize>>,
        /// Marked waits ended, by the path that released last: (count, ms waited).
        woke: HashMap<Vec<usize>, (u64, f64)>,
        waits: u64,
        waited_ms: f64,
        since: Option<Instant>,
    }

    fn state() -> &'static Mutex<State> {
        static S: OnceLock<Mutex<State>> = OnceLock::new();
        S.get_or_init(|| Mutex::new(State::default()))
    }

    /// The title RVAs on this thread's stack, innermost first (translated code as its guest).
    fn title_path(max: usize) -> Vec<usize> {
        let Some(base) = crate::runtime::main_image() else { return Vec::new() };
        let size = crate::runtime::image_size(base);
        let mut frames = [std::ptr::null_mut::<c_void>(); FRAMES];
        // SAFETY: a buffer of FRAMES pointers.
        let n = unsafe { windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace(1, FRAMES as u32, frames.as_mut_ptr(), std::ptr::null_mut()) } as usize;
        frames[..n].iter().filter_map(|&f| {
            let a = f as usize;
            let g = if a >= base && a < base + size { Some(a) } else { GUEST_OF.get().and_then(|m| m(a)) };
            g.filter(|&g| g >= base && g < base + size).map(|g| g - base)
        }).take(max).collect()
    }

    #[allow(non_snake_case)]
    pub extern "system" fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32 {
        let path = title_path(10);
        let at = marks().and_then(|m| path.iter().position(|r| m.contains(r)));
        let marked = at.is_some();
        // the waiter: the title frames past the mark (the place that waits through it)
        let waiter: Vec<usize> = at.map_or_else(Vec::new, |i| path[i + 1..].iter().copied().take(3).collect());
        if !marked {
            // SAFETY: the title's own wait.
            return unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(handle, ms) };
        }
        state().lock().unwrap_or_else(|e| e.into_inner()).watched.insert(handle as usize);
        let t0 = Instant::now();
        // SAFETY: the title's own wait.
        let r = unsafe { windows_sys::Win32::System::Threading::WaitForSingleObject(handle, ms) };
        let waited = t0.elapsed().as_secs_f64() * 1000.0;
        let mut s = state().lock().unwrap_or_else(|e| e.into_inner());
        let mut who = waiter;
        who.push(usize::MAX);
        who.extend(s.last.get(&(handle as usize)).cloned().unwrap_or_default());
        let e = s.woke.entry(who).or_default();
        e.0 += 1;
        e.1 += waited;
        s.waits += 1;
        s.waited_ms += waited;
        let since = *s.since.get_or_insert_with(Instant::now);
        if since.elapsed().as_secs() >= 10 {
            report(&mut s);
            s.since = Some(Instant::now());
        }
        r
    }

    #[allow(non_snake_case)]
    pub extern "system" fn ReleaseSemaphore(handle: *mut c_void, count: i32, previous: *mut i32) -> i32 {
        let watched = state().lock().unwrap_or_else(|e| e.into_inner()).watched.contains(&(handle as usize));
        if watched {
            let mut path = title_path(PATH);
            // the releasing thread, last (after the title RVAs)
            // SAFETY: no arguments.
            path.push(usize::MAX - unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as usize);
            state().lock().unwrap_or_else(|e| e.into_inner()).last.insert(handle as usize, path);
        }
        // SAFETY: the title's own call.
        unsafe { windows_sys::Win32::System::Threading::ReleaseSemaphore(handle, count, previous) }
    }

    /// An event a marked wait waited on, set: who set it last (the setter's innermost title
    /// frames, then its outermost ones: the job it runs in), like `ReleaseSemaphore`.
    #[allow(non_snake_case)]
    pub extern "system" fn SetEvent(handle: *mut c_void) -> i32 {
        let watched = state().lock().unwrap_or_else(|e| e.into_inner()).watched.contains(&(handle as usize));
        if watched {
            let full = title_path(32);
            let mut path: Vec<usize> = full.iter().copied().take(3).collect();
            if full.len() > 3 {
                path.push(0); // "..." between the innermost and the outermost frames
                path.extend(full.iter().copied().skip(3.max(full.len().saturating_sub(4))));
            }
            // SAFETY: no arguments.
            path.push(usize::MAX - unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as usize);
            state().lock().unwrap_or_else(|e| e.into_inner()).last.insert(handle as usize, path);
        }
        // SAFETY: the title's own call.
        unsafe { windows_sys::Win32::System::Threading::SetEvent(handle) }
    }

    fn report(s: &mut State) {
        let mut w: Vec<_> = s.woke.drain().collect();
        w.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
        let parts: Vec<String> = w.iter().take(12).map(|(path, (n, ms))| {
            let p: Vec<String> = path.iter().map(|&r| if r == usize::MAX { "] released by [".to_string() } else if r == 0 { "..".to_string() } else if r > usize::MAX - (1 << 32) { format!("thread {}", usize::MAX - r) } else { format!("+{r:#x}") }).collect();
            format!("{n} waits {ms:.0} ms: waiter [{}]", p.join("<").replace("<] released by [<", "] released by [").replace("<] released by [", "] released by [no release seen"))
        }).collect();
        tracing::info!("WAIT_RELEASERS {} marked waits, {:.0} ms waited (semaphores {}); last releaser before each wait ended: {}",
            s.waits, s.waited_ms, s.watched.len(), parts.join("; "));
        s.waits = 0;
        s.waited_ms = 0.0;
    }

    #[test]
    fn marks_are_hex_rvas() {
        assert_eq!(parse_marks("4e7f358, 0x6259,zz"), vec![0x4e7f358, 0x6259]);
    }
}
