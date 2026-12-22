//! `XCL_CPU_SAMPLE=<interval ms>,<report s>` (diagnostics): where the process spends its CPU time.
//!
//! Every interval each thread that ran since the last look (its cycle count grew) is stopped for a
//! moment, its context and a copy of its stack are taken, and after it goes on its frames are
//! unwound from the copy (as `dump_threads` does). The sample counts with the cycles the thread
//! used since the last look, so the shares are of CPU time, not of samples. It is put down to:
//! - `emulate <title fn>`: XCL's exception handling of an instruction in that title function
//!   (the frame below `KiUserExceptionDispatcher`), with the instruction counted separately;
//! - `title <fn>`: the title's own code;
//! - `xcl <entry> from <title fn>`: XCL code the title called (the outermost XCL frame);
//! - `<module> from <title fn>`: other modules (driver, system), with the title function above.
//!
//! The cycle-weighted shares above are put down where a thread is when it is looked at: a thread
//! that ran a short job and blocked again has the job's cycles put down to its wait (S90: 34% of
//! all at `ZwWaitForSingleObject`). The `running` view counts each look at a thread that is not
//! in a blocking wait as one sample (looks are even in time, so samples stand for running time)
//! and leaves the blocked ones out; it also tells translated title code (`westmere_block`, hot
//! regions) from the title's own.
//!
//! Every report interval the log gets the CPU cores in use, the busiest threads and the largest
//! shares. Nothing of the title is changed; the stop is as short as the thread dump's.

use std::collections::HashMap;
use std::ffi::c_void;

use windows_sys::Win32::Foundation::CloseHandle;
use windows_sys::Win32::System::Diagnostics::Debug::{GetThreadContext, RtlLookupFunctionEntry, CONTEXT, CONTEXT_CONTROL_AMD64, CONTEXT_INTEGER_AMD64};
use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
use windows_sys::Win32::System::Threading::{
    GetCurrentProcessId, GetCurrentThreadId, GetExitCodeThread, ResumeThread, SuspendThread,
    THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME,
};

// kernel32 (windows-sys has it behind a feature this crate does not enable)
#[link(name = "kernel32")]
extern "system" {
    fn QueryThreadCycleTime(thread: *mut c_void, cycles: *mut u64) -> i32;
}

#[link(name = "ntdll")]
extern "system" {
    fn NtGetNextThread(process: *mut c_void, thread: *mut c_void, access: u32, attributes: u32, flags: u32, next: *mut *mut c_void) -> i32;
}

/// Handles (with `access`) to this process's threads but the calling one, with their ids; the
/// caller closes them. Unlike a Toolhelp snapshot, which lists every thread of the system
/// (tens of thousands on a busy machine, seconds to walk), this walks only this process's.
pub(crate) unsafe fn own_threads(access: u32) -> Vec<(u32, *mut c_void)> {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetThreadId};
    let me = GetCurrentThreadId();
    let mut out = Vec::new();
    let mut prev: *mut c_void = std::ptr::null_mut();
    loop {
        let mut next: *mut c_void = std::ptr::null_mut();
        let status = NtGetNextThread(GetCurrentProcess(), prev, access, 0, 0, &mut next);
        if !prev.is_null() {
            match out.last() {
                Some(&(_, h)) if h == prev => {}
                _ => { CloseHandle(prev); }
            }
        }
        if status < 0 || next.is_null() {
            break;
        }
        let id = GetThreadId(next);
        if id != 0 && id != me {
            out.push((id, next));
        }
        prev = next;
    }
    out
}

const STACK: usize = 0x1_0000;
const FRAMES: usize = 32;

/// `<interval ms>,<report s>`: 5..=1000 ms, 1..=600 s (defaults 20 ms, 10 s).
pub(crate) fn parse(spec: &str) -> (u64, u64) {
    let mut it = spec.split(',').map(|v| v.trim().parse::<u64>().ok());
    let interval = it.next().flatten().unwrap_or(20).clamp(5, 1000);
    let report = it.next().flatten().unwrap_or(10).clamp(1, 600);
    (interval, report)
}

/// What a sample is put down to, from its frames (innermost first). `start` gives a code
/// address's function start; `title` and `xcl` say whose image an address is in; `dispatcher`
/// is `KiUserExceptionDispatcher`'s function start. Returns the bucket's key and, for an
/// emulated instruction, its address.
pub(crate) fn classify(
    frames: &[usize],
    start: &dyn Fn(usize) -> usize,
    title: &dyn Fn(usize) -> bool,
    xcl: &dyn Fn(usize) -> bool,
    dispatcher: usize,
) -> (Key, Option<usize>) {
    let Some(&leaf) = frames.first() else { return (Key::Unknown, None) };
    let first_title = |from: usize| frames.iter().skip(from).position(|&f| title(f)).map(|i| i + from);
    if let Some(i) = frames.iter().position(|&f| dispatcher != 0 && start(f) == dispatcher) {
        if let Some(&site) = frames.get(i + 1).filter(|&&s| title(s)) {
            return (Key::Emulate(start(site)), Some(site));
        }
    }
    if title(leaf) {
        return (Key::Title(start(leaf)), None);
    }
    let caller = first_title(0);
    if xcl(leaf) {
        // the outermost frame of the XCL code the leaf is in: the entry that was called
        let run = frames.iter().position(|&f| !xcl(f)).unwrap_or(frames.len());
        let entry = frames[run - 1];
        return (Key::Xcl(start(entry), caller.map(|j| start(frames[j]))), None);
    }
    (Key::Other(start(leaf), caller.map(|j| start(frames[j]))), None)
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum Key {
    Emulate(usize),
    Title(usize),
    Xcl(usize, Option<usize>),
    Other(usize, Option<usize>),
    Unknown,
}

fn describe(key: &Key) -> String {
    let d = |a: usize| crate::modules::describe_address(a);
    let from = |c: &Option<usize>| c.map_or(String::new(), |c| format!(" from {}", d(c)));
    match key {
        Key::Emulate(f) => format!("emulate {}", d(*f)),
        Key::Title(f) => format!("title {}", d(*f)),
        Key::Xcl(e, c) => format!("xcl {}{}", d(*e), from(c)),
        Key::Other(f, c) => format!("{}{}", d(*f), from(c)),
        Key::Unknown => "unknown".into(),
    }
}

struct Thread {
    handle: *mut c_void,
    cycles: u64,
    name: String,
}

pub fn start(spec: &str) {
    let (interval_ms, report_s) = parse(spec);
    let _ = std::thread::Builder::new().name("xcl-cpu-sample".into()).spawn(move || unsafe { run(interval_ms, report_s) });
}

unsafe fn image_range(module: *mut c_void) -> (usize, usize) {
    if module.is_null() {
        return (0, 0);
    }
    let base = module as usize;
    let pe = base + *((base + 0x3c) as *const u32) as usize;
    (base, base + *((pe + 0x50) as *const u32) as usize)
}

struct Sampler {
    pid: u32,
    me: u32,
    dispatcher: usize,
    xcl: (usize, usize),
    threads: HashMap<u32, Thread>,
    stack: Vec<u8>,
    buckets: HashMap<Key, u64>,
    sites: HashMap<usize, u64>,
    per_thread: HashMap<u32, u64>,
    /// Samples per (thread, bucket): what each busy thread runs.
    thread_buckets: HashMap<(u32, Key), u64>,
    /// Samples outside the title and XCL with no title caller (system code called by system
    /// code: the exception dispatcher, locks), by the function starts of their first frames.
    chains: HashMap<[usize; CHAIN], u64>,
    sampled: u64,
    used: u64,
    /// ntdll's blocking wait stubs: a look at a thread in one finds it blocked.
    blocking: Vec<usize>,
    /// The running view: one per look at a thread that ran and is not blocked.
    run_buckets: HashMap<Key, u64>,
    run_threads: HashMap<(u32, Key), u64>,
    run_per_thread: HashMap<u32, u64>,
    /// Running looks whose innermost frame is translated title code.
    run_translated: u64,
    run_translated_threads: HashMap<u32, u64>,
    /// Running samples in translated code by the guest instruction they run.
    run_translated_sites: HashMap<usize, u64>,
    /// Blocked samples by thread and place (a wait's caller): what a thread waits for.
    blocked_threads: HashMap<(u32, Key), u64>,
    /// Blocked samples by thread and the title return addresses on the stack (innermost first,
    /// at most WAIT_CHAIN): whose work a wait is for.
    blocked_chains: HashMap<(u32, Vec<usize>), u64>,
    /// Running samples outside title code by thread and their innermost RUN_CHAIN frames (any
    /// module): what a thread runs when it is in a system call or the host layer.
    run_chains: HashMap<(u32, Vec<usize>), u64>,
    /// Looks by how many threads were running title code in them (16: 16 or more).
    parallel: [u64; 17],
    /// What title code ran in looks where only one or two threads ran title code: the work
    /// everything else waited for.
    serial: HashMap<Key, u64>,
    /// `XCL_CPU_CRITICAL=<rva>[,<rva>...]`: title return addresses that mark a wait as the one
    /// that holds the frame (e.g. the frame thread's wait for its jobs).
    critical_marks: Vec<usize>,
    /// Looks in which a thread was in such a wait.
    critical_looks: u64,
    /// In those looks: title code running on other threads, by innermost function, and by job
    /// (the function starts of the outermost CRITICAL_JOB title frames): the work the frame waits for.
    critical: HashMap<Key, u64>,
    critical_jobs: HashMap<Vec<usize>, u64>,
    /// (the job's innermost listed function, the sample's leaf key): what each critical job runs.
    critical_leaves: HashMap<(usize, Key), u64>,
    /// `XCL_PEEK=<rva>:<f32|u32|u64|i64>[,...]`: title globals read at every look; min, max and
    /// last per report (`CPU_PEEK`).
    peeks: Vec<(usize, PeekKind, f64, f64, f64)>,
    /// `XCL_CPU_INSN=<rva>[,...]`: title functions whose running samples are counted per guest
    /// instruction (`CPU_INSN`), split by whether the leaf was in translated code.
    insn_funcs: Vec<usize>,
    insn: HashMap<(usize, bool), u64>,
    blocked: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum PeekKind {
    F32,
    U32,
    U64,
    I64,
}

/// The sample's guest leaf: the first frame (translated leaves already mapped to their guest
/// instruction), else the native leaf.
fn leaf_guest(frames: &[usize], leaf: usize) -> usize {
    frames.first().copied().unwrap_or(leaf)
}

/// `XCL_CPU_CRITICAL_DEPTH=<n>`: outer title frames that name a job (default `CRITICAL_JOB`).
fn critical_depth() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("XCL_CPU_CRITICAL_DEPTH").ok().and_then(|v| v.parse().ok()).unwrap_or(CRITICAL_JOB))
}

/// `<rva hex>:<kind>` items.
pub(crate) fn parse_peeks(spec: &str) -> Vec<(usize, PeekKind)> {
    spec.split(',').filter_map(|item| {
        let (rva, kind) = item.trim().split_once(':')?;
        let rva = usize::from_str_radix(rva.trim_start_matches("0x"), 16).ok()?;
        let kind = match kind { "f32" => PeekKind::F32, "u32" => PeekKind::U32, "u64" => PeekKind::U64, "i64" => PeekKind::I64, _ => return None };
        Some((rva, kind))
    }).collect()
}

/// The value at `address` (readable) as `kind`.
unsafe fn peek(address: usize, kind: PeekKind) -> f64 {
    match kind {
        PeekKind::F32 => f64::from((address as *const f32).read_unaligned()),
        PeekKind::U32 => f64::from((address as *const u32).read_unaligned()),
        PeekKind::U64 => (address as *const u64).read_unaligned() as f64,
        PeekKind::I64 => (address as *const i64).read_unaligned() as f64,
    }
}

/// Outermost title frames that name a job (thread entry, worker loop, job function).
const CRITICAL_JOB: usize = 4;

/// The title RVAs of `XCL_CPU_CRITICAL` (hex, with or without 0x), as addresses in `base`.
pub(crate) fn critical_marks(spec: &str, base: usize) -> Vec<usize> {
    spec.split(',')
        .filter_map(|x| usize::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok())
        .map(|rva| base + rva)
        .collect()
}

/// Whether a wait's title frames include one of `marks`.
pub(crate) fn is_critical_wait(title_frames: &[usize], marks: &[usize]) -> bool {
    !marks.is_empty() && title_frames.iter().any(|f| marks.contains(f))
}

/// The title frames a wait chain keeps.
const WAIT_CHAIN: usize = 6;
/// The frames a running chain keeps.
const RUN_CHAIN: usize = 10;

/// Whether `rip` is in one of the `stubs` (each a syscall stub of 0x20 bytes: a thread waiting
/// in the kernel is seen right after its `syscall`).
pub(crate) fn is_blocking(stubs: &[usize], rip: usize) -> bool {
    stubs.iter().any(|&s| rip >= s && rip < s + 0x20)
}

unsafe fn function_start(a: usize) -> usize {
    let mut base = 0u64;
    let f = RtlLookupFunctionEntry(a as u64, &mut base, std::ptr::null_mut());
    if f.is_null() { a } else { base as usize + (*f).BeginAddress as usize }
}

impl Sampler {
    unsafe fn new() -> Self {
        let ntdll = GetModuleHandleA(b"ntdll.dll\0".as_ptr());
        let dispatcher = GetProcAddress(ntdll, b"KiUserExceptionDispatcher\0".as_ptr()).map_or(0, |f| function_start(f as usize));
        Sampler {
            pid: GetCurrentProcessId(),
            me: GetCurrentThreadId(),
            dispatcher,
            xcl: image_range(GetModuleHandleA(std::ptr::null())),
            threads: HashMap::new(),
            stack: vec![0u8; STACK + 0x1_0000],
            buckets: HashMap::new(),
            sites: HashMap::new(),
            per_thread: HashMap::new(),
            thread_buckets: HashMap::new(),
            chains: HashMap::new(),
            sampled: 0,
            used: 0,
            blocking: [
                &b"ZwWaitForSingleObject\0"[..],
                b"ZwWaitForMultipleObjects\0",
                b"NtWaitForAlertByThreadId\0",
                b"ZwRemoveIoCompletion\0",
                b"ZwRemoveIoCompletionEx\0",
                b"ZwWaitForWorkViaWorkerFactory\0",
                b"ZwSignalAndWaitForSingleObject\0",
                b"ZwWaitForKeyedEvent\0",
                b"NtUserMsgWaitForMultipleObjectsEx\0",
            ]
            .iter()
            .filter_map(|n| GetProcAddress(ntdll, n.as_ptr()).map(|f| f as usize))
            .collect(),
            run_buckets: HashMap::new(),
            run_threads: HashMap::new(),
            run_per_thread: HashMap::new(),
            run_translated: 0,
            run_translated_threads: HashMap::new(),
            run_translated_sites: HashMap::new(),
            blocked_threads: HashMap::new(),
            blocked_chains: HashMap::new(),
            run_chains: HashMap::new(),
            parallel: [0; 17],
            serial: HashMap::new(),
            critical_marks: std::env::var("XCL_CPU_CRITICAL").ok().map_or_else(Vec::new, |v| {
                critical_marks(&v, crate::modules::main_module().map_or(0, |m| m.base))
            }),
            peeks: std::env::var("XCL_PEEK").ok().map_or_else(Vec::new, |v| {
                parse_peeks(&v).into_iter().map(|(rva, k)| (rva, k, f64::INFINITY, f64::NEG_INFINITY, 0.0)).collect()
            }),
            insn_funcs: std::env::var("XCL_CPU_INSN").ok().map_or_else(Vec::new, |v| critical_marks(&v, 0)),
            insn: HashMap::new(),
            critical_looks: 0,
            critical: HashMap::new(),
            critical_jobs: HashMap::new(),
            critical_leaves: HashMap::new(),
            blocked: 0,
        }
    }

    /// One look at every thread: the cycles each used since the last look, and where the
    /// ones that ran are.
    unsafe fn tick(&mut self) {
        let title = crate::modules::main_module().map_or((0, 0), |m| (m.base, m.base + m.size));
        let xcl = self.xcl;
        let mut in_title_now: Vec<Key> = Vec::new();
        let mut critical_wait = false;
        let mut running_jobs: Vec<(Key, Vec<usize>)> = Vec::new();
        for (&tid, t) in self.threads.iter_mut() {
            let mut c = 0u64;
            if QueryThreadCycleTime(t.handle, &mut c) == 0 {
                continue;
            }
            let delta = c.saturating_sub(t.cycles);
            t.cycles = c;
            if delta == 0 {
                continue;
            }
            self.used += delta;
            *self.per_thread.entry(tid).or_default() += delta;
            #[repr(align(16))]
            struct Aligned(CONTEXT);
            let mut ctx: Aligned = std::mem::zeroed();
            ctx.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
            let mut len = 0;
            // only the context and a copy of the stack while the thread is stopped (see dump_threads)
            let stack = &mut self.stack;
            let got = SuspendThread(t.handle) != u32::MAX && {
                let ok = GetThreadContext(t.handle, &mut ctx.0) != 0
                    && super::copy_stack(ctx.0.Rsp, &mut stack[..STACK]).inspect(|&n| len = n).is_some();
                ResumeThread(t.handle);
                ok
            };
            if !got {
                continue;
            }
            let mut frames = super::unwind(&mut ctx.0, FRAMES, &stack[..len]);
            let leaf = frames.first().copied().unwrap_or(0);
            let blocked = leaf != 0 && is_blocking(&self.blocking, leaf);
            let translated_at = if leaf != 0 { crate::westmere_hot_region::sampled_guest(leaf) } else { None };
            let translated = translated_at.is_some();
            // Hot-region stubs run title code: count them at their guest instructions.
            for frame in frames.iter_mut() {
                if let Some(guest) = crate::westmere_hot_region::sampled_guest(*frame) {
                    *frame = guest;
                }
            }
            let (key, site) = classify(
                &frames,
                &|a| function_start(a),
                &|a| a >= title.0 && a < title.1,
                &|a| a >= xcl.0 && a < xcl.1,
                self.dispatcher,
            );
            *self.buckets.entry(key).or_default() += delta;
            *self.thread_buckets.entry((tid, key)).or_default() += delta;
            if let Some(s) = site {
                *self.sites.entry(s).or_default() += delta;
            }
            if blocked {
                self.blocked += 1;
                *self.blocked_threads.entry((tid, key)).or_default() += 1;
                let all_title: Vec<usize> = frames.iter().copied().filter(|&f| f >= title.0 && f < title.1).collect();
                critical_wait |= is_critical_wait(&all_title, &self.critical_marks);
                let in_title: Vec<usize> = all_title.into_iter().take(WAIT_CHAIN).collect();
                if !in_title.is_empty() {
                    *self.blocked_chains.entry((tid, in_title)).or_default() += 1;
                }
            } else {
                *self.run_buckets.entry(key).or_default() += 1;
                *self.run_threads.entry((tid, key)).or_default() += 1;
                *self.run_per_thread.entry(tid).or_default() += 1;
                if let Key::Title(f) = key {
                    if !self.insn_funcs.is_empty() && self.insn_funcs.contains(&(f - title.0)) {
                        *self.insn.entry((leaf_guest(&frames, leaf), translated)).or_default() += 1;
                    }
                }
                if matches!(key, Key::Title(_)) {
                    in_title_now.push(key);
                }
                // every running sample under a title job (layer and emulator time in it too)
                if !self.critical_marks.is_empty() {
                    let outer: Vec<usize> = frames.iter().copied().filter(|&f| f >= title.0 && f < title.1).collect();
                    if !outer.is_empty() {
                        let job = outer.iter().rev().take(critical_depth()).map(|&f| function_start(f)).collect();
                        running_jobs.push((key, job));
                    }
                }
                if !translated && !(leaf >= title.0 && leaf < title.1) {
                    *self.run_chains.entry((tid, frames.iter().copied().take(RUN_CHAIN).collect())).or_default() += 1;
                }
                if translated {
                    self.run_translated += 1;
                    *self.run_translated_threads.entry(tid).or_default() += 1;
                    if let Some(g) = translated_at {
                        *self.run_translated_sites.entry(g).or_default() += 1;
                    }
                }
            }
            if matches!(key, Key::Other(_, None)) {
                *self.chains.entry(chain(&frames, &|a| function_start(a))).or_default() += delta;
            }
            self.sampled += delta;
        }
        if !self.peeks.is_empty() {
            let base = crate::modules::main_module().map_or(0, |m| m.base);
            for p in self.peeks.iter_mut() {
                if base != 0 && crate::gpu::shader::readable(base + p.0, 8) {
                    let v = peek(base + p.0, p.1);
                    (p.2, p.3, p.4) = (p.2.min(v), p.3.max(v), v);
                }
            }
        }
        if critical_wait {
            self.critical_looks += 1;
            for (k, job) in running_jobs {
                *self.critical.entry(k).or_default() += 1;
                if let Some(&inner) = job.last() {
                    *self.critical_leaves.entry((inner, k)).or_default() += 1;
                }
                *self.critical_jobs.entry(job).or_default() += 1;
            }
        }
        self.parallel[in_title_now.len().min(16)] += 1;
        if (1..=2).contains(&in_title_now.len()) {
            for k in in_title_now {
                *self.serial.entry(k).or_default() += 1;
            }
        }
    }

    fn clear(&mut self) {
        self.buckets.clear();
        self.chains.clear();
        self.sites.clear();
        self.per_thread.clear();
        self.thread_buckets.clear();
        (self.sampled, self.used) = (0, 0);
        self.run_buckets.clear();
        self.run_threads.clear();
        self.run_per_thread.clear();
        self.run_translated_threads.clear();
        self.run_translated_sites.clear();
        self.blocked_threads.clear();
        self.blocked_chains.clear();
        self.run_chains.clear();
        self.parallel = [0; 17];
        self.serial.clear();
        self.critical_looks = 0;
        for p in self.peeks.iter_mut() {
            (p.2, p.3) = (f64::INFINITY, f64::NEG_INFINITY);
        }
        self.insn.clear();
        self.critical.clear();
        self.critical_jobs.clear();
        self.critical_leaves.clear();
        (self.run_translated, self.blocked) = (0, 0);
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        for t in self.threads.values() {
            unsafe { CloseHandle(t.handle) };
        }
    }
}

unsafe fn run(interval_ms: u64, report_s: u64) {
    let mut s = Sampler::new();
    let mut window = std::time::Instant::now();
    let mut tsc0 = core::arch::x86_64::_rdtsc();
    let mut refreshed = std::time::Instant::now() - std::time::Duration::from_secs(10);
    // a thread snapshot is of the whole system: at most 5% of the time goes to it
    let mut refresh_every = std::time::Duration::from_secs(1);
    crate::xlog_info!("CPU_SAMPLE: every {interval_ms} ms, reports every {report_s} s");
    loop {
        std::thread::sleep(std::time::Duration::from_millis(interval_ms));
        if refreshed.elapsed() >= refresh_every {
            refreshed = std::time::Instant::now();
            refresh(&mut s.threads, s.pid, s.me);
            refresh_every = (refreshed.elapsed() * 20).max(std::time::Duration::from_secs(1));
        }
        s.tick();
        if window.elapsed().as_secs() >= report_s {
            let secs = window.elapsed().as_secs_f64();
            let tsc1 = core::arch::x86_64::_rdtsc();
            let hz = (tsc1 - tsc0) as f64 / secs;
            report(secs, hz, s.used, s.sampled, &s.buckets, &s.sites, &s.per_thread, &s.threads);
            report_threads(secs, hz, &s.per_thread, &s.thread_buckets);
            report_chains(secs, hz, s.sampled, &s.chains);
            report_running(&s);
            s.clear();
            window = std::time::Instant::now();
            tsc0 = tsc1;
        }
    }
}

unsafe fn refresh(threads: &mut HashMap<u32, Thread>, _pid: u32, _me: u32) {
    threads.retain(|_, t| {
        let mut code = 0u32;
        let alive = GetExitCodeThread(t.handle, &mut code) != 0 && code == 259;
        if !alive {
            CloseHandle(t.handle);
        }
        alive
    });
    for (id, h) in own_threads(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION) {
        if threads.contains_key(&id) {
            CloseHandle(h);
        } else {
            let mut cycles = 0u64;
            QueryThreadCycleTime(h, &mut cycles);
            threads.insert(id, Thread { handle: h, cycles, name: super::thread_name(h) });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn report(
    secs: f64,
    hz: f64,
    used: u64,
    sampled: u64,
    buckets: &HashMap<Key, u64>,
    sites: &HashMap<usize, u64>,
    per_thread: &HashMap<u32, u64>,
    threads: &HashMap<u32, Thread>,
) {
    let cores = |c: u64| c as f64 / hz / secs;
    let mut top: Vec<_> = per_thread.iter().collect();
    top.sort_by(|a, b| b.1.cmp(a.1));
    let busiest: Vec<String> = top
        .iter()
        .take(12)
        .map(|(tid, c)| format!("{tid} '{}' {:.2}", threads.get(tid).map_or("", |t| t.name.as_str()), cores(**c)))
        .collect();
    crate::xlog_info!(
        "CPU_SAMPLE window={secs:.1}s cores={:.2} sampled={:.0}% threads: {}",
        cores(used),
        100.0 * sampled as f64 / used.max(1) as f64,
        busiest.join(", ")
    );
    let mut shares: Vec<_> = buckets.iter().collect();
    shares.sort_by(|a, b| b.1.cmp(a.1));
    let emulated: u64 = buckets.iter().filter(|(k, _)| matches!(k, Key::Emulate(_))).map(|(_, c)| c).sum();
    crate::xlog_info!("CPU_SAMPLE emulation {:.2} cores ({:.0}% of sampled)", cores(emulated), 100.0 * emulated as f64 / sampled.max(1) as f64);
    for (key, c) in shares.into_iter().take(30) {
        crate::xlog_info!("CPU_SAMPLE {:5.1}% {:.2} cores {}", 100.0 * *c as f64 / sampled.max(1) as f64, cores(*c), describe(key));
    }
    let mut hot: Vec<_> = sites.iter().collect();
    hot.sort_by(|a, b| b.1.cmp(a.1));
    let hot: Vec<String> = hot
        .into_iter()
        .take(40)
        .map(|(s, c)| format!("{}={:.1}%", crate::modules::describe_address(*s), 100.0 * *c as f64 / sampled.max(1) as f64))
        .collect();
    if !hot.is_empty() {
        crate::xlog_info!("CPU_SAMPLE emulated sites: {}", hot.join(", "));
    }
}

/// The running view (see the module's doc): shares of running samples by kind, the largest
/// buckets, and the busiest running threads with their translated share.
fn report_running(s: &Sampler) {
    let running: u64 = s.run_per_thread.values().sum();
    let pct = |n: u64| 100.0 * n as f64 / running.max(1) as f64;
    let kind = |f: &dyn Fn(&Key) -> bool| s.run_buckets.iter().filter(|(k, _)| f(k)).map(|(_, n)| *n).sum::<u64>();
    let emulate = kind(&|k| matches!(k, Key::Emulate(_)));
    let title = kind(&|k| matches!(k, Key::Title(_)));
    let xcl = kind(&|k| matches!(k, Key::Xcl(..)));
    crate::xlog_info!(
        "CPU_RUNNING {running} samples ({} blocked left out): emulate {:.1}%, title {:.1}% (translated {:.1}%, own {:.1}%), xcl {:.1}%, other {:.1}%",
        s.blocked,
        pct(emulate),
        pct(title),
        pct(s.run_translated),
        pct(title.saturating_sub(s.run_translated)),
        pct(xcl),
        pct(running.saturating_sub(emulate + title + xcl))
    );
    let mut top: Vec<_> = s.run_buckets.iter().collect();
    top.sort_by(|a, b| b.1.cmp(a.1));
    let parts: Vec<String> = top.into_iter().take(30).map(|(k, n)| format!("{:.1}% {}", pct(*n), describe(k))).collect();
    crate::xlog_info!("CPU_RUNNING top: {}", parts.join("; "));
    // translated time by guest instruction (the sample's map entry: the guest instruction whose
    // native code ran)
    let mut sites: Vec<_> = s.run_translated_sites.iter().collect();
    sites.sort_by(|a, b| b.1.cmp(a.1));
    let parts: Vec<String> = sites.into_iter().take(40).map(|(g, n)| format!("{:.2}% {}", pct(*n), crate::modules::describe_address(*g))).collect();
    crate::xlog_info!("CPU_RUNNING translated sites: {}", parts.join("; "));
    // the same time by kind of guest instruction (mnemonic, its widest vector register), every site
    let mut classes: HashMap<String, u64> = HashMap::new();
    for (&g, &n) in &s.run_translated_sites {
        let bytes = crate::westmere_block::guest_source(g, g + 15);
        let ins = iced_x86::Decoder::with_ip(64, &bytes, g as u64, iced_x86::DecoderOptions::NONE).decode();
        let class = if ins.is_invalid() {
            "invalid".to_string()
        } else {
            let wide = (0..ins.op_count()).any(|i| ins.op_kind(i) == iced_x86::OpKind::Register && ins.op_register(i).is_ymm())
                || (ins.memory_size().size() == 32);
            let enc = match ins.encoding() { iced_x86::EncodingKind::Legacy => "", _ => "vex " };
            format!("{enc}{:?}{}", ins.mnemonic(), if wide { " ymm" } else { "" })
        };
        *classes.entry(class).or_default() += n;
    }
    let mut classes: Vec<_> = classes.into_iter().collect();
    classes.sort_by(|a, b| b.1.cmp(&a.1));
    let parts: Vec<String> = classes.into_iter().take(40).map(|(c, n)| format!("{:.2}% {c}", pct(n))).collect();
    crate::xlog_info!("CPU_RUNNING translated by kind: {}", parts.join("; "));
    let mut threads: Vec<_> = s.run_per_thread.iter().collect();
    threads.sort_by(|a, b| b.1.cmp(a.1));
    for (&tid, &n) in threads.into_iter().take(4) {
        let mut mine: Vec<_> = s.run_threads.iter().filter(|((t, _), _)| *t == tid).collect();
        mine.sort_by(|a, b| b.1.cmp(a.1));
        let parts: Vec<String> = mine
            .into_iter()
            .take(12)
            .map(|((_, k), c)| format!("{:.1}% {}", 100.0 * *c as f64 / n.max(1) as f64, describe(k)))
            .collect();
        let tr = s.run_translated_threads.get(&tid).copied().unwrap_or(0);
        crate::xlog_info!(
            "CPU_RUNNING thread {tid} {n} samples, translated {:.1}%: {}",
            100.0 * tr as f64 / n.max(1) as f64,
            parts.join("; ")
        );
    }
    let looks: u64 = s.parallel.iter().sum();
    let hist: Vec<String> = s.parallel.iter().enumerate().filter(|(_, &n)| n > 0).map(|(k, &n)| format!("{k}:{:.0}%", 100.0 * n as f64 / looks.max(1) as f64)).collect();
    crate::xlog_info!("CPU_PARALLEL looks by threads in title code: {}", hist.join(" "));
    let serial_total: u64 = s.serial.values().sum();
    let mut serial: Vec<_> = s.serial.iter().collect();
    serial.sort_by(|a, b| b.1.cmp(a.1));
    let parts: Vec<String> = serial.into_iter().take(20).map(|(k, n)| format!("{:.1}% {}", 100.0 * *n as f64 / serial_total.max(1) as f64, describe(k))).collect();
    crate::xlog_info!("CPU_SERIAL {serial_total} samples: {}", parts.join("; "));
    if !s.insn.is_empty() {
        let base = crate::modules::main_module().map_or(0, |m| m.base);
        let total: u64 = s.insn.values().sum();
        let mut v: Vec<_> = s.insn.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        let parts: Vec<String> = v.into_iter().take(60).map(|((a, t), n)| format!("{n} +{:#x}{}", a.wrapping_sub(base), if *t { "" } else { " (untranslated)" })).collect();
        crate::xlog_info!("CPU_INSN {total} samples: {}", parts.join("; "));
    }
    if !s.peeks.is_empty() {
        let parts: Vec<String> = s.peeks.iter().map(|p| format!("+{:#x} ({:?}) min {} max {} last {}", p.0, p.1, p.2, p.3, p.4)).collect();
        crate::xlog_info!("CPU_PEEK {}", parts.join("; "));
    }
    if !s.critical_marks.is_empty() {
        let base = crate::modules::main_module().map_or(0, |m| m.base);
        let looks = s.critical_looks.max(1) as f64;
        let mut c: Vec<_> = s.critical.iter().collect();
        c.sort_by(|a, b| b.1.cmp(a.1));
        let parts: Vec<String> = c.into_iter().take(24).map(|(k, n)| format!("{:.2} {}", *n as f64 / looks, describe(k))).collect();
        crate::xlog_info!("CPU_CRITICAL {} looks with the frame waiting; threads per look running: {}", s.critical_looks, parts.join("; "));
        let mut j: Vec<_> = s.critical_jobs.iter().collect();
        j.sort_by(|a, b| b.1.cmp(a.1));
        let parts: Vec<String> = j.into_iter().take(16).map(|(job, n)| {
            let path: Vec<String> = job.iter().map(|&f| format!("+{:#x}", f.wrapping_sub(base))).collect();
            format!("{:.2} {}", *n as f64 / looks, path.join(">"))
        }).collect();
        crate::xlog_info!("CPU_CRITICAL_JOBS (outermost first): {}", parts.join("; "));
        let mut v: Vec<_> = s.critical_leaves.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        let parts: Vec<String> = v.into_iter().take(40).map(|((job, k), n)| format!("{:.2} +{:#x}: {}", *n as f64 / looks, job.wrapping_sub(base), describe(k))).collect();
        crate::xlog_info!("CPU_CRITICAL_LEAVES (job's inner function: leaf): {}", parts.join("; "));
    }
    thread_lines(s);
}

/// Every busy-enough thread in one line each: running and blocked samples, where it runs and
/// where it waits (matched by thread id against larp-gpu's FRAME_THREAD line).
fn thread_lines(s: &Sampler) {
    let mut ids: Vec<u32> = s.run_per_thread.keys().copied().collect();
    for &(t, _) in s.blocked_threads.keys() {
        if !ids.contains(&t) {
            ids.push(t);
        }
    }
    let running = |t: u32| s.run_per_thread.get(&t).copied().unwrap_or(0);
    let blocked = |t: u32| s.blocked_threads.iter().filter(|((x, _), _)| *x == t).map(|(_, n)| *n).sum::<u64>();
    ids.sort_by_key(|&t| std::cmp::Reverse(running(t)));
    let top = |m: &HashMap<(u32, Key), u64>, t: u32, n: usize| -> String {
        let mut v: Vec<_> = m.iter().filter(|((x, _), _)| *x == t).collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        v.into_iter().take(n).map(|((_, k), c)| format!("{c} {}", describe(k))).collect::<Vec<_>>().join(", ")
    };
    // `XCL_CPU_THREADS=<n>`: how many threads get lines (default 16, the busiest first).
    let n = std::env::var("XCL_CPU_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
    for t in ids.into_iter().take(n) {
        crate::xlog_info!("CPU_THREAD {t}: running {} blocked {}; runs: {}; waits: {}", running(t), blocked(t), top(&s.run_threads, t, 3), top(&s.blocked_threads, t, 3));
        let mut chains: Vec<_> = s.blocked_chains.iter().filter(|((x, _), _)| *x == t).collect();
        chains.sort_by(|a, b| b.1.cmp(a.1));
        for ((_, c), n) in chains.into_iter().take(2) {
            let c: Vec<String> = c.iter().map(|&a| crate::modules::describe_address(a)).collect();
            crate::xlog_info!("CPU_WAITCHAIN {t}: {n} at {}", c.join(" < "));
        }
        let mut chains: Vec<_> = s.run_chains.iter().filter(|((x, _), _)| *x == t).collect();
        chains.sort_by(|a, b| b.1.cmp(a.1));
        for ((_, c), n) in chains.into_iter().take(3) {
            let c: Vec<String> = c.iter().map(|&a| crate::modules::describe_address(a)).collect();
            crate::xlog_info!("CPU_RUNCHAIN {t}: {n} at {}", c.join(" < "));
        }
    }
}

/// The frames a chain keeps.
const CHAIN: usize = 5;

/// The function starts of the first `CHAIN` frames (0 past the last).
pub(crate) fn chain(frames: &[usize], start: &dyn Fn(usize) -> usize) -> [usize; CHAIN] {
    let mut c = [0; CHAIN];
    for (slot, &f) in c.iter_mut().zip(frames) {
        *slot = start(f);
    }
    c
}

/// The largest system-code chains (`chains`), callers to the right.
fn report_chains(secs: f64, hz: f64, sampled: u64, chains: &HashMap<[usize; CHAIN], u64>) {
    let mut top: Vec<_> = chains.iter().collect();
    top.sort_by(|a, b| b.1.cmp(a.1));
    for (c, n) in top.into_iter().take(15) {
        let frames: Vec<String> = c.iter().take_while(|&&f| f != 0).map(|&f| crate::modules::describe_address(f)).collect();
        crate::xlog_info!("CPU_SAMPLE chain {:5.1}% {:.2} cores {}", 100.0 * *n as f64 / sampled.max(1) as f64, *n as f64 / hz / secs, frames.join(" < "));
    }
}

/// The four busiest threads' top buckets (by share of that thread's samples).
fn report_threads(secs: f64, hz: f64, per_thread: &HashMap<u32, u64>, thread_buckets: &HashMap<(u32, Key), u64>) {
    let mut top: Vec<_> = per_thread.iter().collect();
    top.sort_by(|a, b| b.1.cmp(a.1));
    for (&tid, _) in top.into_iter().take(4) {
        let mut mine: Vec<_> = thread_buckets.iter().filter(|((t, _), _)| *t == tid).collect();
        let total: u64 = mine.iter().map(|(_, c)| **c).sum();
        mine.sort_by(|a, b| b.1.cmp(a.1));
        let parts: Vec<String> = mine.into_iter().take(6)
            .map(|((_, key), c)| format!("{:.0}% {}", 100.0 * *c as f64 / total.max(1) as f64, describe(key)))
            .collect();
        crate::xlog_info!("CPU_SAMPLE thread {tid} {:.2} cores: {}", total as f64 / hz / secs, parts.join("; "));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thread_blocked_in_a_wait_is_seen_in_its_stub() {
        use windows_sys::Win32::System::Threading::{CreateEventA, WaitForSingleObject, SetEvent};
        unsafe {
            let ntdll = GetModuleHandleA(b"ntdll.dll\0".as_ptr());
            let stub = GetProcAddress(ntdll, b"ZwWaitForSingleObject\0".as_ptr()).unwrap() as usize;
            let event = CreateEventA(std::ptr::null(), 1, 0, std::ptr::null()) as usize;
            let (tx, rx) = std::sync::mpsc::channel();
            let t = std::thread::spawn(move || {
                tx.send(windows_sys::Win32::System::Threading::GetCurrentThreadId()).unwrap();
                WaitForSingleObject(event as _, 10_000);
            });
            let id = rx.recv().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(200));
            let h = windows_sys::Win32::System::Threading::OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, 0, id);
            #[repr(align(16))]
            struct Aligned(CONTEXT);
            let mut ctx: Aligned = std::mem::zeroed();
            ctx.0.ContextFlags = CONTEXT_CONTROL_AMD64;
            assert_ne!(SuspendThread(h), u32::MAX);
            assert_ne!(GetThreadContext(h, &mut ctx.0), 0);
            ResumeThread(h);
            CloseHandle(h);
            let rip = ctx.0.Rip as usize;
            assert!(is_blocking(&[stub], rip), "rip {rip:#x}, stub {stub:#x}");
            assert!(!is_blocking(&[stub], stub + 0x20));
            SetEvent(event as _);
            t.join().unwrap();
            CloseHandle(event as _);
        }
    }

    #[test]
    fn own_threads_lists_this_process_threads_only() {
        use windows_sys::Win32::System::Threading::{GetCurrentThreadId, THREAD_QUERY_LIMITED_INFORMATION};
        let (tx, rx) = std::sync::mpsc::channel();
        let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
        let t = std::thread::spawn(move || {
            tx.send(unsafe { GetCurrentThreadId() }).unwrap();
            done_rx.recv().unwrap();
        });
        let id = rx.recv().unwrap();
        let start = std::time::Instant::now();
        let list = unsafe { own_threads(THREAD_QUERY_LIMITED_INFORMATION) };
        let took = start.elapsed();
        let ids: Vec<u32> = list.iter().map(|&(i, _)| i).collect();
        list.into_iter().for_each(|(_, h)| unsafe { CloseHandle(h); });
        assert!(ids.contains(&id));
        assert!(!ids.contains(&unsafe { GetCurrentThreadId() }));
        assert!(ids.len() < 1000, "{} threads", ids.len());
        println!("own_threads: {} threads in {took:?}", ids.len());
        done_tx.send(()).unwrap();
        t.join().unwrap();
    }

    #[test]
    fn peeks_are_rvas_with_a_kind() {
        assert_eq!(parse_peeks("7453f28:f32, 98f84ac:u32,x:f32,10:zz"), vec![(0x7453f28, PeekKind::F32), (0x98f84ac, PeekKind::U32)]);
    }

    #[test]
    fn critical_marks_are_title_rvas_and_mark_waits_through_them() {
        let m = critical_marks("2481f73, 0x6259,zz", 0x1_4000_0000);
        assert_eq!(m, vec![0x1_4248_1f73, 0x1_4000_6259]);
        assert!(is_critical_wait(&[0x1_4000_0010, 0x1_4248_1f73], &m));
        assert!(!is_critical_wait(&[0x1_4000_0010], &m));
        assert!(!is_critical_wait(&[0x1_4248_1f73], &[]));
    }

    #[test]
    fn interval_and_report_are_parsed_and_bounded() {
        assert_eq!(parse("20,10"), (20, 10));
        assert_eq!(parse("1,0"), (5, 1));
        assert_eq!(parse("x"), (20, 10));
        assert_eq!(parse("5000,9999"), (1000, 600));
    }

    #[test]
    fn busy_threads_are_sampled_while_threads_come_and_go() {
        use std::sync::atomic::{AtomicBool, Ordering};
        static STOP: AtomicBool = AtomicBool::new(false);
        let busy: Vec<_> = (0..3u64)
            .map(|i| std::thread::spawn(move || {
                let mut n = i;
                while !STOP.load(Ordering::Relaxed) {
                    n = std::hint::black_box(n.wrapping_mul(6364136223846793005).wrapping_add(1));
                }
                n
            }))
            .collect();
        let churn = std::thread::spawn(|| {
            while !STOP.load(Ordering::Relaxed) {
                std::thread::spawn(|| std::hint::black_box((0..10_000u64).sum::<u64>())).join().unwrap();
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        });
        unsafe {
            let mut s = Sampler::new();
            let (mut in_refresh, mut in_tick) = (std::time::Duration::ZERO, std::time::Duration::ZERO);
            for _ in 0..40 {
                let t = std::time::Instant::now();
                refresh(&mut s.threads, s.pid, s.me);
                in_refresh += t.elapsed();
                std::thread::sleep(std::time::Duration::from_millis(5));
                let t = std::time::Instant::now();
                s.tick();
                in_tick += t.elapsed();
            }
            println!("refresh {in_refresh:?}, tick {in_tick:?}, {} threads tracked", s.threads.len());
            STOP.store(true, Ordering::Relaxed);
            // every sampled cycle went to a bucket, and the busy threads ran in this image
            assert!(s.used > 0 && s.sampled > 0 && s.sampled <= s.used);
            assert!(s.buckets.keys().any(|k| matches!(k, Key::Xcl(..))), "{:?}", s.buckets.keys().collect::<Vec<_>>());
            assert!(s.per_thread.len() >= 3);
            refresh(&mut s.threads, s.pid, s.me);
        }
        churn.join().unwrap();
        busy.into_iter().for_each(|t| { t.join().unwrap(); });
    }

    #[test]
    fn samples_are_put_down_to_emulation_title_xcl_or_other() {
        // title 0x1000..0x2000 (functions start at each 0x100), xcl 0x5000..0x6000, ntdll 0x9000..
        let start = |a: usize| a & !0xff;
        let title = |a: usize| (0x1000..0x2000).contains(&a);
        let xcl = |a: usize| (0x5000..0x6000).contains(&a);
        let disp = 0x9100;
        let c = |f: &[usize]| classify(f, &start, &title, &xcl, disp);
        // XCL's handler under the dispatcher, the faulting title instruction below it
        assert_eq!(c(&[0x5010, 0x5220, 0x9020, 0x9150, 0x1234, 0x1300]), (Key::Emulate(0x1200), Some(0x1234)));
        assert_eq!(c(&[0x1234, 0x1300]), (Key::Title(0x1200), None));
        // XCL called by the title: the outermost XCL frame is the entry
        assert_eq!(c(&[0x5010, 0x5230, 0x5440, 0x1550, 0x1600]), (Key::Xcl(0x5400, Some(0x1500)), None));
        // the driver called from XCL called from the title
        assert_eq!(c(&[0x7010, 0x5230, 0x1550]), (Key::Other(0x7000, Some(0x1500)), None));
        // an exception outside the title is not emulation
        assert_eq!(c(&[0x5010, 0x9150, 0x7000]), (Key::Xcl(0x5000, None), None));
        assert_eq!(c(&[]), (Key::Unknown, None));
        // a chain keeps the first frames' function starts, zero past the last frame
        assert_eq!(chain(&[0x7010, 0x7234, 0x8001], &start), [0x7000, 0x7200, 0x8000, 0, 0]);
        assert_eq!(chain(&[0x1010, 0x2010, 0x3010, 0x4010, 0x5010, 0x6010], &start), [0x1000, 0x2000, 0x3000, 0x4000, 0x5000]);
    }
}
