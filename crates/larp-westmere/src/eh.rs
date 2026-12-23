//! Exception-handling support for manually mapped images.
//!
//! * `.pdata` is registered with `RtlAddFunctionTable` so the unwinder finds our frames.
//! * `RtlPcToFileHeader` is hooked: x64 C++ `throw` (`_CxxThrowException`) and the
//!   catch matching code use it to find the image base of the thrower's `ThrowInfo`;
//!   the real function only knows modules on the Windows loader list.
//! * An unhandled-exception filter logs crashes with module+RVA and writes the report.

use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use windows_sys::Win32::System::Diagnostics::Debug::{
    RtlAddFunctionTable, SetUnhandledExceptionFilter, EXCEPTION_POINTERS, IMAGE_RUNTIME_FUNCTION_ENTRY,
};

use crate::hooks;
use crate::modules;

pub fn register_function_table(base: usize, rva: u32, size: u32) -> bool {
    let count = size / std::mem::size_of::<IMAGE_RUNTIME_FUNCTION_ENTRY>() as u32;
    let ok = unsafe {
        RtlAddFunctionTable((base + rva as usize) as *const IMAGE_RUNTIME_FUNCTION_ENTRY, count, base as u64)
    };
    if !ok {
        crate::xlog_warn!("RtlAddFunctionTable({base:#x}) failed");
    }
    ok
}

static ORIG_PC_TO_FILE_HEADER: AtomicUsize = AtomicUsize::new(0);
type PcToFileHeader = unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> *mut c_void;

unsafe extern "system" fn hk_rtl_pc_to_file_header(pc: *mut c_void, base_out: *mut *mut c_void) -> *mut c_void {
    if let Some(b) = modules::image_base_for_addr(pc as usize) {
        if !base_out.is_null() {
            *base_out = b as *mut c_void;
        }
        return b as *mut c_void;
    }
    let orig: PcToFileHeader = std::mem::transmute(ORIG_PC_TO_FILE_HEADER.load(Ordering::Acquire));
    orig(pc, base_out)
}

pub fn install_pc_hook() -> Result<(), String> {
    unsafe {
        hooks::hook(
            "ntdll.dll",
            "RtlPcToFileHeader",
            hk_rtl_pc_to_file_header as usize,
            &ORIG_PC_TO_FILE_HEADER,
        )
    }
}

/// The title's unhandled-exception filter (0: none), called after XCL's report.
static TITLE_FILTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The title sets its filter: kept behind XCL's; returns the title's previous one.
pub fn set_title_filter(f: usize) -> usize {
    TITLE_FILTER.swap(f, Ordering::AcqRel)
}

pub(crate) fn describe_fault_pc(native: usize) -> String {
    match crate::westmere_framed::registered_guest_pc(native) {
        Some(guest) => format!("{} (translated PC {native:#x}, guest PC {guest:#x})", modules::describe_address(guest)),
        None => modules::describe_address(native),
    }
}

unsafe extern "system" fn unhandled_filter(info: *const EXCEPTION_POINTERS) -> i32 {
    log_westmere_profile();
    crate::hle::d3d12x::real::log_device_removed();
    if !info.is_null() && !(*info).ExceptionRecord.is_null() {
        let rec = &*(*info).ExceptionRecord;
        let addr = rec.ExceptionAddress as usize;
        let mut extra = String::new();
        if rec.ExceptionCode as u32 == 0xC000_0005 && rec.NumberParameters >= 2 {
            let op = match rec.ExceptionInformation[0] {
                0 => "read",
                1 => "write",
                8 => "execute",
                _ => "?",
            };
            extra = format!(" ({op} at address {:#x})", rec.ExceptionInformation[1]);
        }
        if rec.ExceptionCode as u32 == ILLEGAL_INSTRUCTION {
            extra = format!(" (code bytes: {})", code_at(addr));
        }
        let ctx = (*info).ContextRecord;
        let regs = if ctx.is_null() {
            String::new()
        } else {
            let c = &*ctx;
            // registers that point at objects: the module of their vtable (which object it is)
            let obj = |v: u64| -> String {
                let p = v as usize;
                if p < 0x10000 || !crate::gpu::shader::readable(p, 8) {
                    return String::new();
                }
                let vt = (p as *const usize).read_unaligned();
                let d = modules::describe_address(vt);
                if d.contains('+') { format!(" (vtable {d})") } else { String::new() }
            };
            let regs = [
                ("rax", c.Rax), ("rbx", c.Rbx), ("rcx", c.Rcx), ("rdx", c.Rdx),
                ("rsi", c.Rsi), ("rdi", c.Rdi), ("rbp", c.Rbp), ("r8", c.R8),
                ("r9", c.R9), ("r10", c.R10), ("r11", c.R11), ("r12", c.R12),
                ("r13", c.R13), ("r14", c.R14), ("r15", c.R15), ("rsp", c.Rsp),
            ];
            let callers = stack_callers(c.Rsp as usize);
            regs.iter().map(|(n, v)| format!(" {n}={v:#x}{}", obj(*v))).collect::<String>() + &if callers.is_empty() { String::new() } else { format!("; on the stack: {callers}") }
        };
        let msg = format!(
            "unhandled exception {:#010x} in {}{extra}{regs}",
            rec.ExceptionCode as u32,
            describe_fault_pc(addr)
        );
        crate::xlog_error!("{msg}");
        // what happened lately at the title pages the registers point into
        if !ctx.is_null() {
            let c = &*ctx;
            let mut seen: Vec<usize> = Vec::new();
            for (n, v) in [("rax", c.Rax), ("rbx", c.Rbx), ("rcx", c.Rcx), ("rdx", c.Rdx), ("rsi", c.Rsi), ("rdi", c.Rdi), ("rbp", c.Rbp), ("r8", c.R8), ("r9", c.R9), ("r10", c.R10), ("r11", c.R11), ("r12", c.R12), ("r13", c.R13), ("r14", c.R14), ("r15", c.R15)] {
                let p = v as usize;
                if p < 0x1_0000 || seen.contains(&(p & !0xFFFF)) {
                    continue;
                }
                seen.push(p & !0xFFFF);
                let d = crate::hle::kernelx::pagelog::describe(p);
                if !d.is_empty() {
                    crate::xlog_error!("page of {n}={p:#x}: {d}");
                }
            }
            crate::xlog_error!("page events so far: {}", crate::hle::kernelx::pagelog::counts());
        }
        log_crash_dump(ctx);
        crate::report::write_final(Some(msg));
        crate::log::flush();
    }
    match TITLE_FILTER.load(Ordering::Acquire) {
        0 => 0, // EXCEPTION_CONTINUE_SEARCH
        f => std::mem::transmute::<usize, unsafe extern "system" fn(*const EXCEPTION_POINTERS) -> i32>(f)(info),
    }
}

static ORIG_NT_TERMINATE: AtomicUsize = AtomicUsize::new(0);
static ENDING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// ntdll!NtTerminateProcess: the process ending (ExitProcess, abort()'s _exit(3),
/// TerminateProcess of itself) is logged once – status, the calls that led there and, when the
/// status is not 0, every other thread – and the log written out. abort() leaves no other
/// trace: the buffered log lines went with the process.
unsafe extern "system" fn hk_nt_terminate_process(h: isize, status: i32) -> i32 {
    if (h == 0 || h == -1) && !ENDING.swap(true, Ordering::AcqRel) {
        let probe = 0usize;
        let (tid, stack) = (windows_sys::Win32::System::Threading::GetCurrentThreadId(), stack_callers_n(&probe as *const usize as usize, 16));
        if status != 0 {
            crate::xlog_error!("process ends with status {status:#x} (thread {tid}); on the stack: {stack}");
            dump_threads();
        } else {
            crate::xlog_info!("process ends (thread {tid}); on the stack: {stack}");
        }
        crate::log::flush();
        crate::hle::d3d12x::pso_async::flush_used_bounded(std::time::Duration::from_millis(100));
        crate::hle::d3d12x::real::flush_indirect_split_records(std::time::Duration::from_millis(100));
    }
    let orig: unsafe extern "system" fn(isize, i32) -> i32 = std::mem::transmute(ORIG_NT_TERMINATE.load(Ordering::Acquire));
    orig(h, status)
}

/// Ends the process past the hook above, which allocates: a suspended thread may hold the heap.
pub(crate) unsafe fn end_process_now(status: i32) {
    let orig = ORIG_NT_TERMINATE.load(Ordering::Acquire);
    if orig != 0 {
        let f: unsafe extern "system" fn(isize, i32) -> i32 = std::mem::transmute(orig);
        f(-1, status);
    }
    windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), status as u32);
}

/// The illegal-instruction part of `cpp_exception_logger`, last in line, for a host that keeps
/// its own crash handling (VODKA): an exception a hot-region stub raised reaches the emulator
/// here, after `show_guest` showed it at its guest instruction (the first-in-line handler, which
/// runs before `show_guest`, leaves addresses a region claims alone).
pub fn install_illegal_instruction_last() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(0, Some(illegal_instruction_last));
    });
}

unsafe extern "system" fn illegal_instruction_last(info: *mut EXCEPTION_POINTERS) -> i32 {
    if info.is_null() || (*info).ExceptionRecord.is_null() || (*info).ContextRecord.is_null() {
        return 0;
    }
    let rec = &*(*info).ExceptionRecord;
    if rec.ExceptionCode as u32 != ILLEGAL_INSTRUCTION {
        return 0;
    }
    if UD_SEEN_FIRST.with(|seen| seen.replace(0)) == rec as *const _ as usize {
        // the first-in-line handler ran this one and passed it on: not a second time
        return 0;
    }
    profile_exception(rec.ExceptionCode as u32, rec.ExceptionAddress as usize, rec.ExceptionInformation[1]);
    dispatch_illegal_instruction(info)
}

pub fn install_crash_handler() {
    westmere_initialize();
    unsafe {
        if let Err(e) = hooks::hook("ntdll.dll", "NtTerminateProcess", hk_nt_terminate_process as usize, &ORIG_NT_TERMINATE) {
            crate::xlog_warn!("{e}");
        }
        SetUnhandledExceptionFilter(Some(unhandled_filter));
        install_invalid_parameter_handler();
        windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(0, Some(cpp_exception_logger));
    }
}

/// MSVC's x64 `__security_check_cookie` (vcruntime): `cmp rcx, [__security_cookie]; jne fail;
/// rol rcx, 16; test cx, 0xFFFF; jne restore; ret; restore: ror rcx, 16; fail: jmp
/// __report_gsfailure` – fixed but for the cookie's address (`None`) and the jump. The
/// console's vcruntime has `bnd` prefixes (F2) on the branches and the return.
const GS_CHECKS: [&[Option<u8>]; 2] = [
    &[Some(0x48), Some(0x3B), Some(0x0D), None, None, None, None, Some(0x75), Some(0x10), Some(0x48), Some(0xC1), Some(0xC1), Some(0x10), Some(0x66), Some(0xF7), Some(0xC1), Some(0xFF), Some(0xFF), Some(0x75), Some(0x01), Some(0xC3), Some(0x48), Some(0xC1), Some(0xC9), Some(0x10), Some(0xE9)],
    &[
        Some(0x48), Some(0x3B), Some(0x0D), None, None, None, None, Some(0xF2), Some(0x75), Some(0x12), Some(0x48), Some(0xC1), Some(0xC1), Some(0x10), Some(0x66), Some(0xF7), Some(0xC1), Some(0xFF), Some(0xFF), Some(0xF2), Some(0x75), Some(0x02),
        Some(0xF2), Some(0xC3), Some(0x48), Some(0xC1), Some(0xC9), Some(0x10), Some(0xE9),
    ],
];

/// The offset of `__security_check_cookie`'s jump to `__report_gsfailure` (E9 rel32) in
/// `code` (None: not there).
pub fn find_gs_check(code: &[u8]) -> Option<usize> {
    for p in GS_CHECKS {
        if code.len() < p.len() + 4 {
            continue;
        }
        if let Some(i) = (0..code.len() - p.len() - 4).find(|&i| code[i] == 0x48 && p.iter().enumerate().all(|(k, b)| b.map_or(true, |b| code[i + k] == b))) {
            return Some(i + p.len() - 1);
        }
    }
    None
}

pub(crate) fn clzero_loop_sites(code: &[u8]) -> impl Iterator<Item = (usize, u8)> + '_ {
    code.windows(12).enumerate()
        .filter(|(i, bytes)| bytes.starts_with(&[0x0f, 0x01, 0xfc]) && (*i == 0 || code[*i - 1] != 0x67))
        .filter_map(|(i, bytes)| match crate::insn::decode(bytes) {
            Some((crate::insn::ConsoleOnly::ClzeroLoop { end_reg }, 12)) if end_reg != 4 => Some((i, end_reg)),
            _ => None,
        })
}

/// The CPU has CLZERO (CPUID 8000_0008h, EBX bit 0): AMD's since Zen, no Intel CPU.
pub fn cpu_has_clzero() -> bool {
    static HAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HAS.get_or_init(|| unsafe {
        std::arch::x86_64::__cpuid(0x8000_0000).eax >= 0x8000_0008 && std::arch::x86_64::__cpuid(0x8000_0008).ebx & 1 != 0
    })
}

/// The code of a CLZERO loop's stand-in for a CPU without CLZERO, entered by a `call` in the
/// loop's place: `[rax & !63 .. )` zeroed in whole lines up to `end_reg`, at least one line, rax
/// and the flags left as the loop's last `add rax, 0x40; cmp rax, <end_reg>` leaves them. No
/// other register changes.
fn clzero_loop_thunk(end_reg: u8) -> Vec<u8> {
    let r = end_reg & 15;
    let mut c: Vec<u8> = vec![0x57, 0x51, 0x50]; // push rdi; push rcx; push rax
    c.extend_from_slice(&[0x48 | (r >> 3), 0x8B, 0xC8 | (r & 7)]); // mov rcx, <end_reg>
    c.extend_from_slice(&[0x48, 0x89, 0xC7]); // mov rdi, rax
    c.extend_from_slice(&[0x48, 0x83, 0xE7, 0xC0]); // and rdi, -64
    c.extend_from_slice(&[0x48, 0x29, 0xC1]); // sub rcx, rax
    c.extend_from_slice(&[0x76, 0x0A]); // jbe one
    c.extend_from_slice(&[0x48, 0x83, 0xC1, 0x3F]); // add rcx, 63
    c.extend_from_slice(&[0x48, 0xC1, 0xE9, 0x06]); // shr rcx, 6
    c.extend_from_slice(&[0xEB, 0x05]); // jmp go
    c.extend_from_slice(&[0xB9, 0x01, 0x00, 0x00, 0x00]); // one: mov ecx, 1
    c.extend_from_slice(&[0x48, 0xC1, 0xE1, 0x06]); // go: shl rcx, 6
    c.extend_from_slice(&[0x48, 0x01, 0x0C, 0x24]); // add [rsp], rcx (the rax to leave)
    c.extend_from_slice(&[0x31, 0xC0]); // xor eax, eax
    c.extend_from_slice(&[0xF3, 0xAA]); // rep stosb
    c.extend_from_slice(&[0x58, 0x59, 0x5F]); // pop rax; pop rcx; pop rdi
    c.extend_from_slice(&[0x48 | ((r >> 3) << 2), 0x39, 0xC0 | ((r & 7) << 3)]); // cmp rax, <end_reg>
    c.push(0xC3); // ret
    c
}

/// Executable memory a `call rel32` at `site` reaches (64 KiB, committed), made in the first free
/// place above it. None: none within 1 GiB.
unsafe fn code_near(site: usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE};
    let mut at = (site + 0x1_0000) & !0xFFFF;
    while at - site < 0x4000_0000 {
        let p = VirtualAlloc(at as *const std::ffi::c_void, 0x1_0000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
        if p != 0 {
            return Some(p);
        }
        at += 0x1_0000;
    }
    None
}

/// Executable memory `[at, at + len)` of a title image on a CPU without CLZERO: each
/// `clzero; add rax, 0x40; cmp rax, <reg>; jb` loop (`insn::ConsoleOnly::ClzeroLoop`, 12 bytes)
/// becomes a call of a stand-in that zeroes the same lines (`clzero_loop_thunk`).
/// `XCL_CLZERO_PATCH=0` leaves the loops as they are. The patched loops.
///
/// Left alone, every run of such a loop is an illegal-instruction exception that
/// `emulate_console_only` answers: a retail title's memset is such a loop, and while its world
/// loaded one of its threads was in that exception at every look (thread dumps at 300, 360 and
/// 400 s of several runs on an Intel CPU), with the GPU measured at 0.2 to 0.5 s of work in world
/// frames of 17 to 43 s.
pub unsafe fn patch_clzero_loops(at: usize, len: usize, image: &str) -> usize {
    use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_EXECUTE_READWRITE};
    if len < 12 || std::env::var("XCL_CLZERO_PATCH").is_ok_and(|v| v.trim() == "0") {
        return 0;
    }
    let code = std::slice::from_raw_parts(at as *const u8, len);
    let sites: Vec<_> = clzero_loop_sites(code).collect();
    if sites.is_empty() {
        return 0;
    }
    let Some(arena) = code_near(at + len) else {
        crate::xlog_warn!("{image}: {} CLZERO loops stay emulated (no executable memory near the image)", sites.len());
        return 0;
    };
    // one stand-in for each end register
    let mut thunks = [0usize; 16];
    let mut next = arena;
    let mut done = 0;
    for &(i, reg) in &sites {
        if thunks[reg as usize] == 0 {
            let t = clzero_loop_thunk(reg);
            std::ptr::copy_nonoverlapping(t.as_ptr(), next as *mut u8, t.len());
            thunks[reg as usize] = next;
            next += (t.len() + 15) & !15;
        }
        let site = at + i;
        let Ok(rel) = i32::try_from(thunks[reg as usize] as i64 - (site as i64 + 5)) else { continue };
        let mut patch = [0xE8u8, 0, 0, 0, 0, 0x0F, 0x1F, 0x80, 0, 0, 0, 0]; // call thunk; nop (7 bytes)
        patch[1..5].copy_from_slice(&rel.to_le_bytes());
        let mut old = 0u32;
        if VirtualProtect(site as *const std::ffi::c_void, 12, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            continue;
        }
        std::ptr::copy_nonoverlapping(patch.as_ptr(), site as *mut u8, 12);
        VirtualProtect(site as *const std::ffi::c_void, 12, old, &mut old);
        done += 1;
    }
    if done != 0 {
        windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache(windows_sys::Win32::System::Threading::GetCurrentProcess(), at as *const std::ffi::c_void, len);
        crate::xlog_info!("{image}: {done} CLZERO loops run as native code on this CPU, which has no CLZERO (XCL_CLZERO_PATCH=0: emulated, one exception a loop)");
    }
    done
}

/// Executable memory `[at, at + len)` of a title image: its `__report_gsfailure` (the target of
/// `__security_check_cookie`'s failure jump) is redirected to a report that names the
/// function whose stack cookie did not match (the return address on the stack), then ends
/// the process with the same code (0xC0000409) – a stack-cookie failure is a `__fastfail`,
/// which no exception filter sees, and often means a function of XCL's wrote more into a
/// title's buffer than the title expects.
pub unsafe fn hook_gs_failure(at: usize, len: usize, image: &str) {
    use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_EXECUTE_READWRITE};
    let code = std::slice::from_raw_parts(at as *const u8, len);
    let Some(i) = find_gs_check(code) else { return };
    let jmp = at + i;
    let rel = (jmp as *const u8).add(1).cast::<i32>().read_unaligned();
    let target = (jmp as isize + 5 + rel as isize) as usize;
    // thunk: rdx = [rsp] (the checked function's return address), then the report
    let t = crate::stubs::alloc_code(32);
    let mut c: Vec<u8> = vec![0x48, 0x8B, 0x14, 0x24, 0x48, 0xB8];
    c.extend_from_slice(&(gs_failure as usize).to_le_bytes());
    c.extend_from_slice(&[0xFF, 0xE0]);
    std::ptr::copy_nonoverlapping(c.as_ptr(), t, c.len());
    // __report_gsfailure: mov rax, thunk; jmp rax
    let mut j: Vec<u8> = vec![0x48, 0xB8];
    j.extend_from_slice(&(t as usize).to_le_bytes());
    j.extend_from_slice(&[0xFF, 0xE0]);
    let mut old = 0u32;
    if VirtualProtect(target as *const std::ffi::c_void, j.len(), PAGE_EXECUTE_READWRITE, &mut old) == 0 {
        return;
    }
    std::ptr::copy_nonoverlapping(j.as_ptr(), target as *mut u8, j.len());
    VirtualProtect(target as *const std::ffi::c_void, j.len(), old, &mut old);
    crate::xlog_info!("{image}: stack-cookie failures are reported (__report_gsfailure at {target:#x})");
}

unsafe extern "system" fn gs_failure(cookie: usize, ret: usize) {
    let here = 0usize;
    crate::xlog_error!(
        "stack cookie check failed (cookie {cookie:#x}) in the function returning to {} – its stack frame was overwritten; on the stack: {}",
        modules::describe_address(ret),
        stack_callers(&here as *const usize as usize)
    );
    crate::log::flush();
    windows_sys::Win32::System::Threading::TerminateProcess(windows_sys::Win32::System::Threading::GetCurrentProcess(), 0xC000_0409);
}

/// First-chance C++ exceptions (0xE06D7363), the first 16: type, what() and where they were
/// thrown. One nobody catches ends the process through std::terminate → abort → __fastfail
/// (0xC0000409), which leaves no other trace (a static initializer in a title DLL's DllMain).
/// The C string at `p`, at most `max` bytes, read only as far as the memory is readable (a
/// vectored handler faulting on an unmapped byte after a title's string would turn the
/// exception it looks at into a fatal one).
unsafe fn bounded_cstr(p: usize, max: usize) -> String {
    let mut bytes = Vec::new();
    let mut a = p;
    while bytes.len() < max {
        // readability is checked page by page: at the start and at every page crossed
        if (a == p || a & 0xFFF == 0) && !crate::gpu::shader::readable(a, 1) {
            break;
        }
        let b = *(a as *const u8);
        if b == 0 {
            break;
        }
        bytes.push(b);
        a += 1;
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

/// Code-page protection is page-wide. Serialize these rare first-fault rewrites so two sites on
/// one page cannot restore stale protection over each other.
static CODE_REWRITE: Mutex<()> = Mutex::new(());
/// A second thread may have faulted at a wait site before the first thread replaced it, then enter
/// the handler after replacement. Recognize that stale exception and retry the now-native bytes.
static REWRITTEN_WAITS: Mutex<Vec<(usize, Vec<u8>)>> = Mutex::new(Vec::new());

fn rewritten_wait(at: usize, code: &[u8]) -> bool {
    let _serial = CODE_REWRITE.lock().unwrap_or_else(|e| e.into_inner());
    let mut sites = REWRITTEN_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    let Some(index) = sites.iter().position(|(site, _)| *site == at) else { return false };
    if code.starts_with(&sites[index].1) {
        true
    } else {
        sites.swap_remove(index);
        false
    }
}

fn remember_rewritten_wait(at: usize, replacement: &[u8]) {
    let mut sites = REWRITTEN_WAITS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, bytes)) = sites.iter_mut().find(|(site, _)| *site == at) {
        bytes.clear();
        bytes.extend_from_slice(replacement);
    } else {
        sites.push((at, replacement.to_vec()));
    }
}

#[cfg(test)]
fn forget_rewritten_waits(start: usize, end: usize) {
    let _serial = CODE_REWRITE.lock().unwrap_or_else(|e| e.into_inner());
    REWRITTEN_WAITS.lock().unwrap_or_else(|e| e.into_inner()).retain(|(site, _)| *site < start || *site >= end);
}

/// Atomically replace `expected` at `off` in an aligned instruction word. A failed compare is
/// retried from the newly observed word so an adjacent rewrite is never overwritten or mistaken
/// for success.
fn replace_code_word(cell: &std::sync::atomic::AtomicU64, off: usize, expected: &[u8], new: &[u8]) -> bool {
    replace_code_word_from(cell, off, expected, new, cell.load(Ordering::Acquire))
}

fn replace_code_word_from(cell: &std::sync::atomic::AtomicU64, off: usize, expected: &[u8], new: &[u8], mut was: u64) -> bool {
    loop {
        let mut bytes = was.to_le_bytes();
        if bytes[off..off + new.len()] == *new {
            return true;
        }
        if bytes[off..off + expected.len()] != *expected {
            return false;
        }
        bytes[off..off + new.len()].copy_from_slice(new);
        match cell.compare_exchange(was, u64::from_le_bytes(bytes), Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return true,
            Err(now) => was = now,
        }
    }
}

/// Rewrite one console-only instruction in place when it fits in an aligned 8-byte word. Threads
/// executing it observe either the complete old instruction or the complete replacement.
fn rewrite_code(at: usize, expected: &[u8], new: &[u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_EXECUTE_READWRITE};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let word = at & !7;
    let off = at - word;
    if expected.is_empty() || expected.len() != new.len() || off + new.len() > 8 {
        return false;
    }
    let _serial = CODE_REWRITE.lock().unwrap_or_else(|e| e.into_inner());
    let mut old = 0u32;
    unsafe {
        if VirtualProtect(word as *const c_void, 8, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return false;
        }
        let cell = &*(word as *const std::sync::atomic::AtomicU64);
        let replaced = replace_code_word(cell, off, expected, new);
        // Publish while CODE_REWRITE is still held. A stale exception lookup takes the same lock
        // first, so it cannot observe the replacement without its registry entry. The bytes have
        // changed even if restoring protection or flushing the cache below reports failure.
        if replaced {
            remember_rewritten_wait(at, new);
        }
        let mut ignored = 0u32;
        let restored = VirtualProtect(word as *const c_void, 8, old, &mut ignored) != 0;
        let flushed = FlushInstructionCache(GetCurrentProcess(), word as *const c_void, 8) != 0;
        replaced && restored && flushed
    }
}

fn is_writable(va: usize, bytes: usize) -> bool {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READWRITE, PAGE_READWRITE};
    // a committed window of unified memory is read-write as a whole and is not asked about, as in
    // `gpu::shader::readable`: `VirtualQuery` walks a region to its end to size it, and a title's
    // memset there asked at every emulated CLZERO loop
    if bytes > 0 && crate::gpu::uma::get().is_some_and(|u| u.in_committed_window(va, bytes)) {
        return true;
    }
    if crate::hle::d3d12x::sparse::known_writable(va, bytes) {
        return true;
    }
    let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    let found = unsafe { VirtualQuery(va as *const std::ffi::c_void, &mut m, std::mem::size_of_val(&m)) } != 0;
    found
        && m.State == MEM_COMMIT
        && m.Protect & (PAGE_READWRITE | PAGE_EXECUTE_READWRITE) != 0
        && m.BaseAddress as usize + m.RegionSize >= va + bytes
}

const ILLEGAL_INSTRUCTION: u32 = 0xC000_001D;

/// The first 16 code bytes at `rip`, as hex (as far as they are readable).
unsafe fn code_at(rip: usize) -> String {
    let n = (1..=16).rev().find(|&n| crate::gpu::shader::readable(rip, n)).unwrap_or(0);
    crate::insn::hex(std::slice::from_raw_parts(rip as *const u8, n))
}

/// Update the x86-64 arithmetic flags (CF, PF, AF, ZF, SF, OF) for `cmp lhs, rhs`, keeping all
/// other EFLAGS bits intact.
fn cmp_eflags(eflags: u32, lhs: u64, rhs: u64) -> u32 {
    const ARITH: u32 = 0x001 | 0x004 | 0x010 | 0x040 | 0x080 | 0x800;
    let (res, cf) = lhs.overflowing_sub(rhs);
    let (_, of) = (lhs as i64).overflowing_sub(rhs as i64);
    let mut f = eflags & !ARITH;
    if cf {
        f |= 0x001;
    }
    if (res as u8).count_ones() % 2 == 0 {
        f |= 0x004;
    }
    if (lhs & 0xF) < (rhs & 0xF) {
        f |= 0x010;
    }
    if res == 0 {
        f |= 0x040;
    }
    if (res as i64) < 0 {
        f |= 0x080;
    }
    if of {
        f |= 0x800;
    }
    f
}

/// How many of the `most` code bytes at `rip`, where an instruction just raised an exception,
/// are there to read. The page `rip` is on is – the instruction was fetched from it – so only
/// bytes on the next page are asked about. `readable` asks `VirtualQuery`, which walks a region
/// to its end to size it: for a title's code section at every emulated instruction, twice.
unsafe fn code_bytes_at(rip: usize, most: usize) -> usize {
    let in_page = 0x1000 - (rip & 0xFFF);
    if in_page >= most {
        return most;
    }
    (in_page + 1..=most).rev().find(|&n| crate::gpu::shader::readable(rip, n)).unwrap_or(in_page)
}

/// A title's STATUS_ILLEGAL_INSTRUCTION: an instruction the console's Zen 2 has and this CPU
/// lacks (`insn`) is emulated and stepped over (EXCEPTION_CONTINUE_EXECUTION); anything else is
/// logged with its code bytes and goes on to the title's handlers.
#[path = "selective_avx.rs"] pub(crate) mod selective_avx;
#[path = "cpu_sample.rs"] pub(crate) mod cpu_sample;
#[path = "selective_bitcount.rs"] mod selective_bitcount;
pub use selective_bitcount::patch_image_section as patch_selective_bitcount;
pub(crate) use selective_bitcount::rewrite_ranges as bitcount_rewrite_ranges;
static WESTMERE_PROFILE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static WESTMERE_PROFILE_ENTRIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WESTMERE_PROFILE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WESTMERE_PROFILE_PAIRS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WESTMERE_PROFILE_REJECTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

const WESTMERE_PROFILE_SAMPLE_SHIFT: u32 = 12;
static WESTMERE_PROFILE_PCS: [std::sync::atomic::AtomicUsize; 64] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; 64];

pub(crate) fn log_westmere_profile() {
    use std::sync::atomic::Ordering::Relaxed;
    if WESTMERE_PROFILE.get() != Some(&true) { return; }
    let [working_set_ms, virtual_query_ms, read, write, shim] = westmere_runtime::memory_profile_ns().map(|ns| ns as f64 / 1e6);
    let query = working_set_ms + virtual_query_ms;
    let [working_set_calls, virtual_query_calls] = westmere_runtime::memory_query_counts();
    crate::xlog_info!("WESTMERE_PROFILE registry_entries={} elapsed_handler_ms={:.3} pairs={} rejects={} query_ms={query:.3} read_ms={read:.3} write_ms={write:.3} shim_ms={shim:.3} working_set_calls={working_set_calls} virtual_query_calls={virtual_query_calls} working_set_ms={working_set_ms:.3} virtual_query_ms={virtual_query_ms:.3}",
        WESTMERE_PROFILE_ENTRIES.load(Relaxed), WESTMERE_PROFILE_NS.load(Relaxed) as f64 / 1e6,
        WESTMERE_PROFILE_PAIRS.load(Relaxed), WESTMERE_PROFILE_REJECTS.load(Relaxed));
    if let Some((samples, ranked)) = ranked_sites(&WESTMERE_PROFILE_PCS) {
        let sites = ranked.into_iter().take(8).map(|(pc, count)| format!("{}={count}", describe_fault_pc(pc))).collect::<Vec<_>>().join(", ");
        crate::xlog_info!("WESTMERE_PROFILE_SITES recent_samples={samples}: {sites}");
    }
}

/// The sampled PCs of a ring, most frequent first (ties by address), with the number of samples;
/// None for an empty ring.
fn ranked_sites(ring: &[std::sync::atomic::AtomicUsize]) -> Option<(usize, Vec<(usize, usize)>)> {
    let mut counts = std::collections::BTreeMap::new();
    for slot in ring {
        let pc = slot.load(std::sync::atomic::Ordering::Relaxed);
        if pc != 0 { *counts.entry(pc).or_insert(0usize) += 1; }
    }
    if counts.is_empty() { return None; }
    let mut ranked: Vec<_> = counts.into_iter().collect();
    ranked.sort_unstable_by_key(|&(pc, count)| (std::cmp::Reverse(count), pc));
    Some((ranked.iter().map(|&(_, count)| count).sum(), ranked))
}

/// Every 4096th VEX run the cached-register path executes, by RIP (`XCL_WESTMERE_PROFILE=1`): that
/// path bypasses the registry dispatch, so its sites were missing from WESTMERE_PROFILE_SITES and
/// from every review built from those samples (a loader worker's functions, session 14).
static CACHED_RUN_PCS: [std::sync::atomic::AtomicUsize; 64] = [const { std::sync::atomic::AtomicUsize::new(0) }; 64];

fn record_cached_run(runs: usize, rip: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    if !*WESTMERE_PROFILE.get_or_init(|| std::env::var("XCL_WESTMERE_PROFILE").is_ok_and(|value| value == "1")) { return; }
    if runs & 0xfff == 0 {
        CACHED_RUN_PCS[(runs >> 12) % CACHED_RUN_PCS.len()].store(rip, Relaxed);
    }
    // The last 64 samples at each power of two and every 2^20 runs.
    if runs.is_power_of_two() || runs & 0xf_ffff == 0 {
        if let Some((samples, ranked)) = ranked_sites(&CACHED_RUN_PCS) {
            let sites = ranked.into_iter().take(16).map(|(pc, count)| format!("{}={count}", describe_fault_pc(pc))).collect::<Vec<_>>().join(", ");
            crate::xlog_info!("WESTMERE_CACHED_RUN_SITES runs={runs} recent_samples={samples}: {sites}");
        }
    }
}

fn record_westmere_profile(start: Option<std::time::Instant>, result: usize, rip: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(start) = start else { return; };
    let elapsed = start.elapsed();
    WESTMERE_PROFILE_NS.fetch_add(elapsed.as_nanos() as u64, Relaxed);
    if elapsed >= std::time::Duration::from_millis(50) {
        static SLOW_HANDLERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if SLOW_HANDLERS.fetch_add(1, Relaxed) < 32 {
            crate::xlog_info!("WESTMERE_SLOW_HANDLER ms={:.3} result={result} at {}",
                elapsed.as_secs_f64() * 1000.0, describe_fault_pc(rip));
        }
    }
    if result >= 2 { WESTMERE_PROFILE_PAIRS.fetch_add(1, Relaxed); }
    if result == 0 { WESTMERE_PROFILE_REJECTS.fetch_add(1, Relaxed); }
    let entries = WESTMERE_PROFILE_ENTRIES.fetch_add(1, Relaxed) + 1;
    if entries & ((1 << WESTMERE_PROFILE_SAMPLE_SHIFT) - 1) == 0 {
        let slot = (entries >> WESTMERE_PROFILE_SAMPLE_SHIFT) as usize % WESTMERE_PROFILE_PCS.len();
        WESTMERE_PROFILE_PCS[slot].store(rip, Relaxed);
    }
    if entries.is_power_of_two() { log_westmere_profile(); }
}

// Optional loop progress diagnostic for an already-faulting instruction.
// The stack displacement must be an aligned, nonnegative frame-local offset.
fn profile_westmere_loop(ctx: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static PROBE: std::sync::OnceLock<Option<(usize, u64)>> = std::sync::OnceLock::new();
    static HITS: AtomicUsize = AtomicUsize::new(0);
    let Some(&(rva, offset)) = PROBE.get_or_init(|| {
        let value = std::env::var("XCL_WESTMERE_LOOP_PROGRESS").ok()?;
        let (rva, offset) = value.split_once(',')?;
        let rva = usize::from_str_radix(rva, 16).ok()?;
        let offset = u64::from_str_radix(offset, 16).ok()?;
        (offset <= 0xff8 && offset % 8 == 0).then_some((rva, offset))
    }).as_ref() else { return; };
    let rip = ctx.Rip as usize;
    if rip & 4095 != rva & 4095 { return; }
    if modules::image_base_for_addr(rip).and_then(|base| rip.checked_sub(base)) != Some(rva) { return; }
    let hits = HITS.fetch_add(1, Relaxed) + 1;
    if !hits.is_power_of_two() { return; }
    let mut bytes = [0; 8];
    if ctx.Rsp.checked_add(offset).is_some_and(|addr| westmere_runtime::read_guest(addr, &mut bytes)) {
        crate::xlog_info!("WESTMERE_LOOP_PROGRESS {} hits={hits} rcx={:#x} stack_bound={:#x}",
            describe_fault_pc(rip), ctx.Rcx, u64::from_le_bytes(bytes));
    }
}

/// An emulated access took a fault (`westmere_runtime::direct_access`): the title's handlers get
/// it as the native instruction's – its code and parameters, at the guest instruction the
/// context is at (the one whose access faulted; instructions before it in a batch are done), with
/// the guest's own state.
fn deliver_guest_fault(record: &mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD,
    context: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, fault: westmere_runtime::GuestFault) {
    record.ExceptionCode = fault.code as i32;
    record.ExceptionAddress = context.Rip as *mut core::ffi::c_void;
    record.NumberParameters = fault.parameters;
    record.ExceptionInformation = [0; 15];
    record.ExceptionInformation[..3].copy_from_slice(&fault.information);
    static N: AtomicUsize = AtomicUsize::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 16 {
        crate::xlog_info!("Westmere emulated access fault {:#010x} at {} (access {:#x}, address {:#x}): delivered to the title",
            fault.code, describe_fault_pc(context.Rip as usize), fault.information[0], fault.information[1]);
    }
}

pub(crate) unsafe fn emulate_console_only(ctx: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) -> i32 {
    use crate::insn::ConsoleOnly;
    if crate::westmere_block::indirect_miss(ctx) {
        return -1;
    }
    let rip = ctx.Rip as usize;
    let Some(remaining) = modules::image_bytes_remaining(rip).or_else(|| modules::host_copy_bytes_remaining(rip)) else { return 0; };
    let n = code_bytes_at(rip, 16.min(remaining));
    // An exception a hot-region stub shows at a guest instruction (an FMA with an unmasked MXCSR
    // exception, an operand the stub may not address): the guest bytes there are the region's
    // jump and INT3, so the instruction is decoded from the region's original bytes.
    let mut original = [0u8; 16];
    let in_region = crate::westmere_hot_region::original_code(rip, &mut original[..n]);
    // A jmp (e9) never raises #UD: there, an entry jump this engine wrote over the guest's
    // instruction, which is decoded from the guest's own bytes.
    // (also an instruction starting inside one: the jump's e9 up to 4 bytes before)
    let jump_before = (0..5).any(|k| rip >= k && ((rip & 0xfff) >= k || modules::image_bytes_remaining(rip - k).is_some()) && *((rip - k) as *const u8) == 0xe9);
    let patched = !in_region && n >= 5 && jump_before && crate::westmere_block::entry_original_code(rip, &mut original[..n]);
    let code: &[u8] = if in_region || patched { &original[..n] } else { std::slice::from_raw_parts(rip as *const u8, n) };
    profile_westmere_loop(ctx);
    // A guest block translated at run time continues from here (`westmere_block`).
    if !in_region && matches!(code.first().copied(), Some(0xc4 | 0xc5 | 0xf3)) {
        if let Some(native) = crate::westmere_block::enter(rip, ctx.Rsp as usize) {
            ctx.Rip = native as u64;
            return -1;
        }
    }
    westmere_runtime::begin_dispatch();
    if selective_bitcount::emulate(ctx, code) { return -1; }
    if westmere_runtime::emulate_movbe(ctx, code) { return -1; }
    if westmere_runtime::guest_fault_pending() { return 0; }
    static CACHED_REGISTERS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !in_region && matches!(code.first().copied(), Some(0xc4 | 0xc5))
        && *CACHED_REGISTERS.get_or_init(|| std::env::var("XCL_WESTMERE_CACHED_REGISTERS").is_ok_and(|v| v == "1")
            && !std::is_x86_feature_detected!("avx2")) {
        // Never batch across a page, even when the adjacent page is readable.
        let len = selective_avx::cached_register_window(rip).min(remaining);
        let window = std::slice::from_raw_parts(rip as *const u8, len);
        if let Some(count) = selective_avx::run_cached_registers(ctx, window) {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static RUNS: AtomicUsize = AtomicUsize::new(0);
            let runs = RUNS.fetch_add(1, Ordering::Relaxed) + 1;
            if runs.is_power_of_two() { crate::xlog_info!("WESTMERE_CACHED_REGISTER_RUNS: {runs}, last rip={rip:#x} instructions={count}"); }
            record_cached_run(runs, rip);
            return -1;
        }
    }
    if let Some(registry)=WESTMERE_REGISTRY.get() {
        let timing = (*WESTMERE_PROFILE.get_or_init(|| std::env::var("XCL_WESTMERE_PROFILE").is_ok_and(|value| value == "1")))
            .then(std::time::Instant::now);
        static BATCH_STORES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !in_region && matches!(code.first(), Some(0xc4 | 0xc5)) && n >= 8 && (rip & 4095) + n <= 4096
            && *BATCH_STORES.get_or_init(|| std::env::var("XCL_WESTMERE_BATCH_STORES").is_ok_and(|value| value == "1")) {
            // Stores are at most 10 bytes long. Keep lookahead on the faulting
            // instruction's readable code page and inside the mapped image.
            let len = 40.min(remaining).min(4096 - (rip & 4095));
            let window = std::slice::from_raw_parts(rip as *const u8, len);
            let count = selective_avx::westmere_with_upper(|upper| registry.execute_store_batch(ctx, upper, window)).unwrap_or(0);
            if count != 0 {
                record_westmere_profile(timing, count, rip);
                if count >= 2 {
                    static BATCHES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
                    let batches = BATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                    if batches.is_power_of_two() { crate::xlog_info!("WESTMERE_BATCH_STORES: {batches} batches, last at {} ({count} stores)", describe_fault_pc(rip)); }
                }
                return -1;
            }
        }
        if selective_avx::westmere_with_upper(|upper| registry.execute_live(ctx,upper,code)).unwrap_or(false) {
            record_westmere_profile(timing, 1, rip);
            return -1;
        }
        record_westmere_profile(timing, 0, rip);
        // an emulated access faulted: delivered as it is (no other path may repeat the access)
        if westmere_runtime::guest_fault_pending() { return 0; }
        if let [0xc4, extension, control, opcode @ (0x96..=0x9f | 0xa6..=0xaf | 0xb6..=0xbf), modrm, ..] = code {
            if extension & 31 == 2 && modrm >> 6 == 3 {
                let dst = usize::from(((modrm >> 3) & 7) | ((!extension & 0x80) >> 4));
                let lhs = usize::from((!control >> 3) & 15);
                let rhs = usize::from((modrm & 7) | ((!extension & 0x20) >> 2));
                let x = &ctx.Anonymous.FltSave.XmmRegisters;
                let low = |i: usize| [x[i].Low, x[i].High as u64];
                crate::xlog_warn!("Westmere register FMA rejected at {}: opcode {opcode:#04x}, MXCSR {:#06x}, dst {:x?}, lhs {:x?}, rhs {:x?}",
                    describe_fault_pc(rip), ctx.MxCsr, low(dst), low(lhs), low(rhs));
            }
        }
    }

    // Opt-in prototype; never intercept native AVX hosts or unknown opcodes.
    static SELECTIVE_AVX: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if (*SELECTIVE_AVX.get_or_init(|| std::env::var("XCL_SELECTIVE_AVX").is_ok_and(|v| v == "1") && !std::is_x86_feature_detected!("avx2"))
            || test_selective_avx())
        && matches!(code.first().copied(), Some(0xc4 | 0xc5))
    {
        let x = &mut ctx.Anonymous.FltSave.XmmRegisters;
        let mut lo = [[0u64; 2]; 16];
        for (dst, reg) in lo.iter_mut().zip(x.iter()) { *dst = [reg.Low, reg.High as u64]; }
        let mut gpr = [ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx, ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi,
            ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15];
        static AVX_TRACE_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let trace = AVX_TRACE_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64;
        if trace {
            crate::xlog_info!("SELECTIVE_AVX_TRACE attempt rip={rip:#x} bytes={}", crate::insn::hex(code));
        }
        let mut bmi_flags = ctx.EFlags;
        if let Some(step) = selective_avx::emulate_bmi1(code, &mut gpr, &mut bmi_flags, rip as u64, |addr, size| {
            if !unsafe { crate::gpu::shader::readable(addr, size) } { return None; }
            let mut bytes = [0u8; 32];
            westmere_runtime::read_guest(addr as u64, &mut bytes[..size]).then_some(bytes)
        }) {
            ctx.Rax = gpr[0];
            ctx.Rcx = gpr[1];
            ctx.Rdx = gpr[2];
            ctx.Rbx = gpr[3];
            ctx.Rsp = gpr[4];
            ctx.Rbp = gpr[5];
            ctx.Rsi = gpr[6];
            ctx.Rdi = gpr[7];
            ctx.R8 = gpr[8];
            ctx.R9 = gpr[9];
            ctx.R10 = gpr[10];
            ctx.R11 = gpr[11];
            ctx.R12 = gpr[12];
            ctx.R13 = gpr[13];
            ctx.R14 = gpr[14];
            ctx.R15 = gpr[15];
            ctx.EFlags = bmi_flags;
            ctx.Rip += step as u64;
            static BMI_TRACE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if BMI_TRACE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                crate::xlog_info!("SELECTIVE_BMI1: rip={rip:#x} bytes={}", crate::insn::hex(&code[..step]));
            }
            return -1;
        }
        if let Some(step) = selective_avx::emulate_scalar_register(code, &mut lo, &mut gpr) {
            for (reg, src) in x.iter_mut().zip(lo.iter()) { reg.Low = src[0]; reg.High = src[1] as i64; }
            ctx.Rax = gpr[0];
            ctx.Rcx = gpr[1];
            ctx.Rdx = gpr[2];
            ctx.Rbx = gpr[3];
            ctx.Rsp = gpr[4];
            ctx.Rbp = gpr[5];
            ctx.Rsi = gpr[6];
            ctx.Rdi = gpr[7];
            ctx.R8 = gpr[8];
            ctx.R9 = gpr[9];
            ctx.R10 = gpr[10];
            ctx.R11 = gpr[11];
            ctx.R12 = gpr[12];
            ctx.R13 = gpr[13];
            ctx.R14 = gpr[14];
            ctx.R15 = gpr[15];
            ctx.Rip += step as u64;
            static SCALAR_TRACE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            if SCALAR_TRACE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 12 {
                crate::xlog_info!("SELECTIVE_AVX_SCALAR: rip={rip:#x} bytes={}", crate::insn::hex(&code[..step]));
            }
            return -1;
        }
        let step = selective_avx::emulate(code, &mut lo).or_else(|| {
            selective_avx::emulate_memory(code, &mut lo, &gpr, rip as u64,
                |addr, size| {
                    if !unsafe { crate::gpu::shader::readable(addr, size) } { return None; }
                    let mut bytes = [0u8; 32];
                    westmere_runtime::read_guest(addr as u64, &mut bytes[..size]).then_some(bytes)
                },
                |addr, bytes| {
                    let Some(end) = addr.checked_add(bytes.len()) else { return false; };
                    // Do not write over the instruction bytes being decoded.
                    if addr < rip.saturating_add(n) && end > rip { return false; }
                    if !unsafe { is_writable(addr, bytes.len()) } { return false; }
                    if trace {
                        crate::xlog_info!("SELECTIVE_AVX_TRACE store addr={addr:#x} size={} zero={}", bytes.len(), bytes.iter().all(|&b| b == 0));
                    }
                    westmere_runtime::write_guest(addr as u64, bytes)
                })
        });
        if trace {
            crate::xlog_info!("SELECTIVE_AVX_TRACE result rip={rip:#x} step={step:?} xmm0={:x?}", lo[0]);
        }
        if let Some(step) = step {
            for (reg, src) in x.iter_mut().zip(lo.iter()) { reg.Low = src[0]; reg.High = src[1] as i64; }
            ctx.Rip += step as u64;
            return -1;
        }
        // Single-precision FMA (exact, in the handler).
        if let Some(len) = crate::westmere_vex_trap::emulate_fma(ctx, code, rip, &gpr, westmere_runtime::read_guest) {
            ctx.Rip += len as u64;
            return -1;
        }
        // Last: a form the hot-region lowering admits runs as SSE in a stub of its own, which
        // returns to the next instruction (`westmere_vex_trap`).
        // Not for a hot-region instruction: the stub would jump back into the region's INT3
        // fill, which only an exception's continuation maps to the region's stub.
        if let Some(stub) = (!in_region).then(|| crate::westmere_vex_trap::stub_for(rip, code, &gpr)).flatten() {
            ctx.Rip = stub as u64;
            return -1;
        }
    }
    let Some((what, len)) = crate::insn::decode(code) else {
        if rewritten_wait(rip, code) {
            return -1;
        }
        crate::xlog_error!("illegal instruction in {}: code bytes {}", modules::describe_address(rip), crate::insn::hex(code));
        return 0;
    };
    static SEEN: std::sync::Mutex<Vec<std::mem::Discriminant<ConsoleOnly>>> = std::sync::Mutex::new(Vec::new());
    if let Ok(mut seen) = SEEN.lock() {
        if !seen.contains(&std::mem::discriminant(&what)) {
            seen.push(std::mem::discriminant(&what));
            if what == ConsoleOnly::Ud2 {
                crate::xlog_error!("ud2 in {} – the title's own trap; on the stack: {}", modules::describe_address(rip), stack_callers(ctx.Rsp as usize));
            } else {
                crate::xlog_warn!("{what:?} in {} – a console CPU instruction this CPU lacks: emulated (logged once)", modules::describe_address(rip));
            }
        }
    }
    let mut step = len;
    match what {
        ConsoleOnly::Ud2 => return 0,
        ConsoleOnly::Clwb => {
            use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_EXECUTE_READWRITE};
            let mut old = 0u32;
            // TF requests single-instruction stepping: preserve its boundary on later visits.
            if !in_region && ctx.EFlags & 0x100 == 0 && unsafe { VirtualProtect(rip as *const std::ffi::c_void, len, PAGE_EXECUTE_READWRITE, &mut old) } != 0 {
                let code = unsafe { std::slice::from_raw_parts_mut(rip as *mut u8, len) };
                code.fill(0x90);
                unsafe { VirtualProtect(rip as *const std::ffi::c_void, len, old, &mut old) };
            }
        }
        ConsoleOnly::Monitorx => {
            let mut expected = [0u8; 16];
            expected[..len].copy_from_slice(&code[..len]);
            let replacement = &[0x90; 16][..len];
            rewrite_code(rip, &expected[..len], replacement);
        }
        ConsoleOnly::Mwaitx => {
            std::hint::spin_loop();
            let mut expected = [0u8; 16];
            expected[..len].copy_from_slice(&code[..len]);
            let mut replacement = [0x90u8; 16];
            replacement[0] = 0xF3;
            rewrite_code(rip, &expected[..len], &replacement[..len]);
        }
        ConsoleOnly::Clzero => {
            // with an address-size prefix (0x67, among the prefixes before 0F 01 FC) the line
            // is at EAX, zero-extended – as a Zen 5 runs it
            let a32 = code[..len - 3].contains(&0x67);
            let line = (if a32 { ctx.Rax & 0xFFFF_FFFF } else { ctx.Rax } as usize) & !63;
            if is_writable(line, 64) {
                std::ptr::write_bytes(line as *mut u8, 0, 64);
            } else {
                return 0; // the real instruction faults there too
            }
        }
        ConsoleOnly::ClzeroLoop { end_reg } => {
            let regs: [&u64; 16] = [
                &ctx.Rax, &ctx.Rcx, &ctx.Rdx, &ctx.Rbx, &ctx.Rsp, &ctx.Rbp, &ctx.Rsi, &ctx.Rdi,
                &ctx.R8, &ctx.R9, &ctx.R10, &ctx.R11, &ctx.R12, &ctx.R13, &ctx.R14, &ctx.R15,
            ];
            let end = *regs[end_reg as usize & 15];
            let start = ctx.Rax;
            let line = (start as usize) & !63;
            let fast = (end > start)
                .then(|| (end - start).div_ceil(64).checked_mul(64))
                .flatten()
                .filter(|&b| b < 2 * 1024 * 1024 * 1024)
                .and_then(|b| {
                    let bytes = usize::try_from(b).ok()?;
                    line.checked_add(bytes)?;
                    Some((bytes, start.checked_add(b)?))
                });
            match fast {
                Some((bytes, final_rax)) if is_writable(line, bytes) => {
                    std::ptr::write_bytes(line as *mut u8, 0, bytes);
                    ctx.Rax = final_rax;
                    ctx.EFlags = cmp_eflags(ctx.EFlags, final_rax, end);
                }
                _ if is_writable(line, 64) => {
                    // Fall back to stepping the single `clzero` (len - 9) so the title's own
                    // `add / cmp / jb` runs natively for end <= start, huge/wrapping, or partial ranges.
                    std::ptr::write_bytes(line as *mut u8, 0, 64);
                    step = len - 9;
                }
                _ => return 0,
            }
        }
        ConsoleOnly::Rdpru => {
            let mut v = 0i64;
            windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut v);
            let v = if ctx.Rcx as u32 <= 1 { v as u64 } else { 0 };
            ctx.Rax = v & 0xFFFF_FFFF;
            ctx.Rdx = v >> 32;
        }
        ConsoleOnly::Rdpid(r) => {
            let cpu = windows_sys::Win32::System::Threading::GetCurrentProcessorNumber() as u64;
            let regs: [&mut u64; 16] = [
                &mut ctx.Rax, &mut ctx.Rcx, &mut ctx.Rdx, &mut ctx.Rbx, &mut ctx.Rsp, &mut ctx.Rbp, &mut ctx.Rsi, &mut ctx.Rdi,
                &mut ctx.R8, &mut ctx.R9, &mut ctx.R10, &mut ctx.R11, &mut ctx.R12, &mut ctx.R13, &mut ctx.R14, &mut ctx.R15,
            ];
            *regs[r as usize & 15] = cpu;
        }
        // the low quadword changes; the high one, undefined in AMD's manual, is zeroed – what a
        // Zen 5 does in all of 32 779 cases compared (Kalmarv on #209)
        ConsoleOnly::Extrq { dst, src, len, idx } => {
            let x = &mut ctx.Anonymous.FltSave.XmmRegisters;
            let (len, idx) = match src {
                Some(s) => {
                    let c = x[s as usize & 15].Low;
                    (c as u8, (c >> 8) as u8)
                }
                None => (len, idx),
            };
            let d = &mut x[dst as usize & 15];
            d.Low = crate::insn::extrq(d.Low, len, idx);
            d.High = 0;
        }
        ConsoleOnly::Insertq { dst, src, reg, len, idx } => {
            let x = &mut ctx.Anonymous.FltSave.XmmRegisters;
            let s = x[src as usize & 15];
            let (len, idx) = if reg { (s.High as u8, (s.High >> 8) as u8) } else { (len, idx) };
            let d = &mut x[dst as usize & 15];
            d.Low = crate::insn::insertq(d.Low, s.Low, len, idx);
            d.High = 0;
        }
    }
    ctx.Rip += step as u64;
    -1 // EXCEPTION_CONTINUE_EXECUTION
}

/// `XCL_EXCEPTION_PROFILE=1`: every 256th exception this handler sees is counted by code and
/// address (an access violation also by its data page's module or 64 KiB block); the top
/// entries are logged at each power of two of the total from 2^16.
fn profile_exception(code: u32, address: usize, data: usize) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var("XCL_EXCEPTION_PROFILE").is_ok_and(|v| v == "1")) {
        return;
    }
    static TOTAL: AtomicUsize = AtomicUsize::new(0);
    static SEEN: std::sync::Mutex<Option<std::collections::HashMap<(u32, usize, usize), usize>>> = std::sync::Mutex::new(None);
    let n = TOTAL.fetch_add(1, Ordering::Relaxed) + 1;
    if n % 256 == 0 {
        // Access violations: the 64 KiB data block. #UD: whether the guest byte there is the
        // original instruction (1) or a hot-region patch or its INT3 fill (2: the exception came
        // from a stub and was shown at the guest instruction).
        let block = match code {
            0xC000_0005 => data & !0xffff,
            0xC000_001D => if matches!(unsafe { *(address as *const u8) }, 0xe9 | 0xcc) { 2 } else { 1 },
            _ => 0,
        };
        if let Ok(mut seen) = SEEN.try_lock() {
            *seen.get_or_insert_with(Default::default).entry((code, address, block)).or_default() += 1;
        }
    }
    if n >= 1 << 16 && n.is_power_of_two() {
        let Ok(seen) = SEEN.lock() else { return };
        let mut top: Vec<_> = seen.iter().flatten().collect();
        top.sort_by(|a, b| b.1.cmp(a.1));
        let rows: Vec<String> = top.into_iter().take(16).map(|((code, at, block), k)| {
            let data = if *code == 0xC000_0005 && *block != 0 { format!(" data {}", modules::describe_address(*block)) } else { String::new() };
            format!("{code:#010x} at {}{data} ×{}", modules::describe_address(*at), k * 256)
        }).collect();
        crate::xlog_info!("EXCEPTION_PROFILE {n} exceptions; sampled: {}", rows.join(", "));
        // Every sampled #UD site (for the hot-region census), most frequent first.
        let mut sites: Vec<(usize, usize, usize)> = seen.iter().flatten().filter(|((code, _, _), _)| *code == 0xC000_001D)
            .map(|((_, at, from), k)| (*at, *from, *k)).collect();
        sites.sort_by(|a, b| b.2.cmp(&a.2));
        let list: Vec<String> = sites.iter()
            .map(|(at, from, k)| format!("{}={}{}", modules::describe_address(*at), k * 256, if *from == 2 { ":s" } else { "" })).collect();
        crate::xlog_info!("EXCEPTION_SITES {}", list.join(", "));
        let bink: Vec<_> = sites.iter().filter(|(at, _, _)| modules::describe_address(*at).starts_with("bink")).take(3).collect();
        for (at, _, k) in sites.iter().take(3).chain(bink) {
            let near = unsafe { std::slice::from_raw_parts((*at - 0x20) as *const u8, 0x30) };
            crate::xlog_info!("EXCEPTION_PROFILE site {} raw {at:#x} ×{}: bytes from -0x20 {:02x?}", modules::describe_address(*at), k * 256, near);
        }
        let (regions, original, first) = crate::westmere_hot_region::regions_with_original_bytes();
        let first: Vec<String> = first.iter().map(|at| modules::describe_address(*at)).collect();
        crate::xlog_info!("EXCEPTION_PROFILE hot regions: {original} of {regions} hold their original bytes: {}", first.join(", "));
    }
}

/// The illegal-instruction branch of `cpp_exception_logger` (also run by `illegal_instruction_first`).
unsafe fn dispatch_illegal_instruction(info: *mut EXCEPTION_POINTERS) -> i32 {
    if emulate_framed_guard_store(&mut *(*info).ContextRecord) {
        return -1;
    }
    let result = emulate_console_only(&mut *(*info).ContextRecord);
    if let Some(fault) = westmere_runtime::end_dispatch() {
        deliver_guest_fault(&mut *(*info).ExceptionRecord, &*(*info).ContextRecord, fault);
        return 0;
    }
    if result == 0 {
        log_declined(&*(*info).ContextRecord);
    }
    result
}

/// An illegal instruction the engine passed on (the first 64): where, the bytes it decoded and
/// the guest's MXCSR, so a refusal can be told from an instruction no path covers.
fn log_declined(ctx: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static LOGGED: AtomicUsize = AtomicUsize::new(0);
    if LOGGED.fetch_add(1, Ordering::Relaxed) >= 64 { return; }
    let rip = ctx.Rip as usize;
    let mut code = [0u8; 15];
    let in_region = crate::westmere_hot_region::original_code(rip, &mut code);
    let n = if in_region { 15 } else {
        let n = modules::image_bytes_remaining(rip).or_else(|| modules::host_copy_bytes_remaining(rip)).unwrap_or(0).min(15);
        unsafe { std::ptr::copy_nonoverlapping(rip as *const u8, code.as_mut_ptr(), n) };
        n
    };
    let site = modules::image_base_for_addr(rip).map_or(format!("{rip:#x}"), |base| format!("+{:#x}", rip - base));
    let bytes: String = code[..n].iter().map(|b| format!("{b:02x}")).collect();
    crate::xlog_warn!("WESTMERE_DECLINED: #UD at {site} in_region={in_region} mxcsr={:#x} code={bytes} rsp={:#x}",
        ctx.MxCsr, ctx.Rsp);
}

thread_local! {
    /// The exception record `illegal_instruction_first` passed on (0: none), so that
    /// `cpp_exception_logger`, later in line, does not run the same #UD again.
    static UD_SEEN_FIRST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Whether the front-of-line #UD handler takes the exception: it is an illegal instruction at
/// an address none of the handlers registered before it rewrites (hot region stubs and VEX trap
/// points show their guest instruction first; nothing else acts on a #UD before the logger).
#[cfg(test)]
pub(crate) fn first_in_line_takes_for_tests(code: u32, pc: usize) -> bool {
    first_in_line_takes(code, pc)
}

fn first_in_line_takes(code: u32, pc: usize) -> bool {
    code == ILLEGAL_INSTRUCTION && !crate::westmere_hot_region::claims(pc) && !crate::westmere_vex_trap::claims(pc)
        && !crate::westmere_block::claims(pc)
}

/// `XCL_WESTMERE_UD_FIRST=1`: illegal instructions go to the emulator from the front of the
/// vectored handler list. Windows takes its handler-list lock exclusively twice for every
/// handler it calls; behind the other first-in-line handlers, every #UD paid for each of them,
/// and threads emulating at once queued on that lock.
/// A #UD a stub or a translated block raised, once `show_guest` has put it at its guest
/// instruction: emulated now, as one raised there would be from the front of the list, instead
/// of passing every other handler first (the loader's crash handler reports each illegal
/// instruction that reaches it with a stack walk and a log write: sessions 61 and 67).
#[cfg(test)]
thread_local! {
    /// A test's thread runs as with XCL_SELECTIVE_AVX=1 (the title's launch sets it; the test
    /// binary's environment is read once, by whichever test dispatches first).
    pub(crate) static TEST_SELECTIVE_AVX: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn test_selective_avx() -> bool {
    #[cfg(test)]
    {
        return TEST_SELECTIVE_AVX.with(|on| on.get()) && !std::is_x86_feature_detected!("avx");
    }
    #[allow(unreachable_code)]
    false
}

pub(crate) unsafe fn shown_illegal_instruction(info: *mut EXCEPTION_POINTERS) -> i32 {
    if !front_shared() {
        return 0;
    }
    illegal_instruction_first(info)
}

unsafe extern "system" fn illegal_instruction_first(info: *mut EXCEPTION_POINTERS) -> i32 {
    if info.is_null() || (*info).ExceptionRecord.is_null() || (*info).ContextRecord.is_null() {
        return 0;
    }
    let rec = &*(*info).ExceptionRecord;
    if rec.ExceptionCode as u32 == ILLEGAL_INSTRUCTION && crate::westmere_block::indirect_miss(&mut *(*info).ContextRecord) {
        return -1;
    }
    if !first_in_line_takes(rec.ExceptionCode as u32, (*(*info).ContextRecord).Rip as usize) {
        return 0;
    }
    if UD_TRIED_FAST.with(|t| t.replace(0)) == rec as *const _ as usize {
        // `fast_illegal_instruction` ran it and passed it on (UD_SEEN_FIRST is already set)
        return 0;
    }
    profile_exception(rec.ExceptionCode as u32, rec.ExceptionAddress as usize, rec.ExceptionInformation[1]);
    let record = rec as *const _ as usize;
    let result = dispatch_illegal_instruction(info);
    if result == 0 {
        UD_SEEN_FIRST.with(|seen| seen.set(record));
    }
    result
}

/// The vectored handler type XCL's first-in-line handlers have.
pub type FrontHandler = unsafe extern "system" fn(*mut EXCEPTION_POINTERS) -> i32;

/// The most handlers `add_front_handler` keeps.
const FRONT_SLOTS: usize = 16;

/// XCL's first-in-line handlers in the order they were added (`add_front_handler`).
static FRONT: [AtomicUsize; FRONT_SLOTS] = [const { AtomicUsize::new(0) }; FRONT_SLOTS];
static FRONT_LEN: AtomicUsize = AtomicUsize::new(0);
static FRONT_ADD: Mutex<()> = Mutex::new(());

/// Whether XCL's first-in-line handlers share one entry in Windows' list (`XCL_WESTMERE_UD_FIRST=1`).
#[cfg(test)]
thread_local! {
    /// Tests: this thread's shown illegal instructions are emulated at once, as with
    /// XCL_WESTMERE_UD_FIRST=1 (which a test process cannot set before the setting is read).
    pub(crate) static TEST_FRONT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn front_shared() -> bool {
    #[cfg(test)]
    if TEST_FRONT.with(|on| on.get()) {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_WESTMERE_UD_FIRST").is_ok_and(|v| v.trim() == "1"))
}

/// Register `handler` first in line, as `AddVectoredExceptionHandler(1, handler)` does (true:
/// registered). With `XCL_WESTMERE_UD_FIRST=1` XCL's first-in-line handlers share one entry at
/// the front of Windows' list, `front_dispatch`, which calls them newest first and stops at the
/// first that continues execution, as Windows does. Windows takes its list lock exclusively twice
/// for every handler it calls, and every emulated instruction went past each of XCL's handlers in
/// turn: with them in one entry it takes it twice.
pub fn add_front_handler(handler: FrontHandler) -> bool {
    if !front_shared() {
        return unsafe { !windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(1, Some(handler)).is_null() };
    }
    let _g = FRONT_ADD.lock().unwrap_or_else(|e| e.into_inner());
    let n = FRONT_LEN.load(Ordering::Acquire);
    if n == 0 && unsafe { windows_sys::Win32::System::Diagnostics::Debug::AddVectoredExceptionHandler(1, Some(front_dispatch)).is_null() } {
        return false;
    }
    if n == FRONT_SLOTS {
        crate::xlog_error!("XCL_WESTMERE_UD_FIRST: more than {FRONT_SLOTS} first-in-line handlers");
        return false;
    }
    FRONT[n].store(handler as usize, Ordering::Release);
    FRONT_LEN.store(n + 1, Ordering::Release);
    true
}

/// Call `handlers` newest first; the first that does not return EXCEPTION_CONTINUE_SEARCH (0)
/// decides, as in Windows' own list.
fn run_front(handlers: &[AtomicUsize], len: usize, info: *mut EXCEPTION_POINTERS) -> i32 {
    for slot in handlers[..len].iter().rev() {
        let f = slot.load(Ordering::Acquire);
        if f == 0 {
            continue;
        }
        let f: FrontHandler = unsafe { std::mem::transmute(f) };
        let r = unsafe { f(info) };
        if r != 0 {
            return r;
        }
    }
    0
}

unsafe extern "system" fn front_dispatch(info: *mut EXCEPTION_POINTERS) -> i32 {
    run_front(&FRONT, FRONT_LEN.load(Ordering::Acquire), info)
}

#[cfg(test)]
pub(crate) fn run_front_for_tests(handlers: &[AtomicUsize], info: *mut EXCEPTION_POINTERS) -> i32 {
    run_front(handlers, handlers.len(), info)
}

/// `KiUserExceptionDispatcher`'s first instructions on Windows 10/11 x64: `cld; mov rax,
/// [rip+d32]` (the `Wow64PrepareForException` pointer, null in a native process), `test rax, rax;
/// jz +0xf; mov rcx, rsp; add rcx, 0x4f0; mov rdx, rsp; call rax` – a function called with the
/// exception record and the context before `RtlDispatchException`. None: another layout.
pub(crate) fn prepare_pointer_slot(code: &[u8], at: usize) -> Option<usize> {
    const HEAD: [u8; 4] = [0xfc, 0x48, 0x8b, 0x05];
    const TAIL: [u8; 23] = [0x48, 0x85, 0xc0, 0x74, 0x0f, 0x48, 0x8b, 0xcc, 0x48, 0x81, 0xc1, 0xf0, 0x04, 0x00, 0x00, 0x48, 0x8b, 0xd4, 0xff, 0xd0, 0x48, 0x8b, 0xcc];
    if code.len() < 31 || code[..4] != HEAD || code[8..31] != TAIL {
        return None;
    }
    let d = i32::from_le_bytes(code[4..8].try_into().ok()?) as isize;
    Some((at as isize + 8 + d) as usize)
}

thread_local! {
    /// The #UD record `fast_illegal_instruction` ran the emulator on and passed on: the
    /// first-in-line handler does not run it a second time.
    static UD_TRIED_FAST: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// `XCL_WESTMERE_FAST_UD=1` (with UD_FIRST): called by `KiUserExceptionDispatcher` before
/// `RtlDispatchException`. A #UD in a mapped guest image that no stub point claims is what
/// `illegal_instruction_first`, first in line, takes; when it continues execution, the continue
/// handler's mapping (`westmere_hot_region::resume_at`) is applied and the context restored as
/// the dispatcher itself does after a handler continues (`RtlRestoreContext(context, NULL)`),
/// without the vectored handler lists, whose lock Windows takes exclusively twice per handler
/// for every exception. Everything else returns to the ordinary dispatch unchanged.
unsafe extern "system" fn fast_illegal_instruction(record: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD, context: *mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) {
    // Called first for every exception: a marker left by one whose dispatch did not reach the
    // first-in-line handler is not taken for this one.
    UD_TRIED_FAST.with(|t| t.set(0));
    if record.is_null() || context.is_null() {
        return;
    }
    let pc = (*context).Rip as usize;
    if (*record).ExceptionCode as u32 != ILLEGAL_INSTRUCTION || crate::modules::image_base_for_addr(pc).is_none() || !first_in_line_takes(ILLEGAL_INSTRUCTION, pc) {
        return;
    }
    let mut pointers = EXCEPTION_POINTERS { ExceptionRecord: record, ContextRecord: context };
    if illegal_instruction_first(&mut pointers) != -1 {
        // (a guest fault the emulator delivered has another code: nothing for the handler)
        if (*record).ExceptionCode as u32 == ILLEGAL_INSTRUCTION {
            UD_TRIED_FAST.with(|t| t.set(record as usize));
        }
        return;
    }
    (*context).Rip = crate::westmere_hot_region::resume_at((*context).Rip as usize) as u64;
    RtlRestoreContext(context, std::ptr::null_mut());
}

#[link(name = "ntdll")]
extern "system" {
    fn RtlRestoreContext(context: *mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, record: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD) -> !;
}

/// Install `fast_illegal_instruction` in the dispatcher's prepare slot (`prepare_pointer_slot`),
/// once, when the layout is the known one and the slot is null.
fn install_fast_illegal_instruction() -> Result<(), String> {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_READWRITE};
    unsafe {
        let ntdll = GetModuleHandleA(b"ntdll.dll\0".as_ptr());
        let entry = GetProcAddress(ntdll, b"KiUserExceptionDispatcher\0".as_ptr()).ok_or("no KiUserExceptionDispatcher")? as usize;
        let code = std::slice::from_raw_parts(entry as *const u8, 31);
        let slot = prepare_pointer_slot(code, entry).ok_or_else(|| format!("KiUserExceptionDispatcher has another layout: {code:02x?}"))?;
        if std::ptr::read_volatile(slot as *const usize) != 0 {
            return Err("the prepare slot is in use".into());
        }
        let mut old = 0u32;
        if VirtualProtect(slot as *const c_void, 8, PAGE_READWRITE, &mut old) == 0 {
            return Err(format!("VirtualProtect: {}", std::io::Error::last_os_error()));
        }
        std::ptr::write_volatile(slot as *mut usize, fast_illegal_instruction as usize);
        let mut back = 0u32;
        VirtualProtect(slot as *const c_void, 8, old, &mut back);
    }
    Ok(())
}

/// Put `illegal_instruction_first` at the front of the vectored handlers (from `host.rs`, before
/// the title runs and after the loader's own handlers are in place), when `XCL_WESTMERE_UD_FIRST=1`.
pub fn install_illegal_instruction_first() {
    static DONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    DONE.get_or_init(|| {
        if !std::env::var("XCL_WESTMERE_UD_FIRST").is_ok_and(|v| v.trim() == "1") {
            return false;
        }
        let _ = westmere_runtime::FRONT_REGISTRAR.set(add_front_handler);
        let ok = add_front_handler(illegal_instruction_first);
        if ok {
            crate::xlog_info!("XCL_WESTMERE_UD_FIRST=1 - illegal instructions are emulated from the front of the exception handlers");
            if std::env::var("XCL_WESTMERE_FAST_UD").is_ok_and(|v| v.trim() == "1") {
                match install_fast_illegal_instruction() {
                    Ok(()) => crate::xlog_info!("XCL_WESTMERE_FAST_UD=1 - guest illegal instructions are emulated before Windows' handler lists"),
                    Err(e) => crate::xlog_warn!("XCL_WESTMERE_FAST_UD=1 not installed: {e}"),
                }
            }
        } else {
            crate::xlog_warn!("XCL_WESTMERE_UD_FIRST=1: the first-in-line #UD handler could not be registered");
        }
        ok
    });
}

unsafe extern "system" fn cpp_exception_logger(info: *mut EXCEPTION_POINTERS) -> i32 {
    const CPP: i32 = 0xE06D_7363_u32 as i32;
    const THREAD_NAME: i32 = 0x406D_1388;
    if info.is_null() || (*info).ExceptionRecord.is_null() || (*info).ContextRecord.is_null() {
        return 0;
    }
    let rec = &*(*info).ExceptionRecord;
    if rec.ExceptionCode as u32 == ILLEGAL_INSTRUCTION && UD_SEEN_FIRST.with(|seen| seen.replace(0)) == rec as *const _ as usize {
        // the first-in-line handler ran this one and passed it on: not a second time
        return 0;
    }
    profile_exception(rec.ExceptionCode as u32, rec.ExceptionAddress as usize, rec.ExceptionInformation[1]);
    // the debugger's thread-name exception (THREADNAME_INFO: 0x1000, name, thread id, flags):
    // the name goes to SetThreadDescription, where tools – and XCL's thread dump – see it
    if rec.ExceptionCode == THREAD_NAME && rec.NumberParameters >= 3 && rec.ExceptionInformation[0] == 0x1000 {
        let (name, tid) = (rec.ExceptionInformation[1], rec.ExceptionInformation[2] as u32);
        if name != 0 {
            let n: Vec<u16> = bounded_cstr(name, 256).encode_utf16().chain([0]).collect();
            if n.len() > 1 {
                name_thread(tid, &n);
            }
        }
        return 0;
    }
    if rec.ExceptionCode as u32 == ILLEGAL_INSTRUCTION {
        return dispatch_illegal_instruction(info);
    }
    // `XCL_TRACE_FAULTS=1`: access violations as they are raised (the first 32), before the
    // title's handlers – a title whose own crash filter ends the process leaves no other trace
    if rec.ExceptionCode as u32 == 0xC000_0005 && rec.NumberParameters >= 2 {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static N: AtomicUsize = AtomicUsize::new(0);
        if *ON.get_or_init(|| std::env::var_os("XCL_TRACE_FAULTS").is_some()) && N.fetch_add(1, Ordering::Relaxed) < 32 {
            let c = &*(*info).ContextRecord;
            let op = match rec.ExceptionInformation[0] {
                0 => "read",
                1 => "write",
                8 => "execute",
                _ => "?",
            };
            crate::xlog_warn!(
                "access violation ({op} at {:#x}) in {}; rax={:#x} rcx={:#x} rdx={:#x} r8={:#x}; on the stack: {}",
                rec.ExceptionInformation[1],
                describe_fault_pc(rec.ExceptionAddress as usize),
                c.Rax,
                c.Rcx,
                c.Rdx,
                c.R8,
                stack_callers(c.Rsp as usize)
            );
        }
    }
    if rec.ExceptionCode != CPP || rec.NumberParameters < 4 {
        return 0;
    }
    // thrown by the title's code (its image holds the throw info), not by XCL's libraries
    if !crate::modules::mapped_modules().iter().any(|m| m.base == rec.ExceptionInformation[3]) {
        return 0;
    }
    static N: AtomicUsize = AtomicUsize::new(0);
    if N.fetch_add(1, Ordering::Relaxed) >= 16 {
        return 0;
    }
    let (object, throw_info, base) = (rec.ExceptionInformation[1], rec.ExceptionInformation[2], rec.ExceptionInformation[3]);
    let rd32 = |a: usize| if crate::gpu::shader::readable(a, 4) { (a as *const i32).read_unaligned() } else { 0 };
    // ThrowInfo { attributes, unwind, forward compat, catchable type array } (image-relative)
    let mut name = String::from("?");
    if throw_info != 0 && base != 0 {
        let cta = rd32(throw_info + 12);
        if cta > 0 {
            let first = rd32(base + cta as usize + 4);
            if first > 0 {
                let td = rd32(base + first as usize + 4);
                if td > 0 {
                    let p = base + td as usize + 16;
                    if crate::gpu::shader::readable(p, 1) {
                        name = bounded_cstr(p, 256);
                    }
                }
            }
        }
    }
    // std::exception { vfptr, const char* what, … } – for other thrown types the second word is
    // whatever the object holds: read as a string only where it points at readable memory
    let mut what = String::new();
    if object != 0 && crate::gpu::shader::readable(object + 8, 8) {
        let s = (object as *const usize).add(1).read_unaligned();
        if s != 0 {
            what = bounded_cstr(s, 200);
        }
    }
    let ctx = &*(*info).ContextRecord;
    crate::xlog_warn!("C++ exception {name} \"{what}\" thrown; on the stack: {}", stack_callers(ctx.Rsp as usize));
    0
}

pub(crate) fn emulate_framed_guard_store(ctx: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) -> bool {
    let Some((guest, len)) = crate::westmere_framed::registered_guarded_store(ctx.Rip as usize) else { return false; };
    let Some(registry) = westmere_review_registry() else { return false; };
    let Some(guest_rsp) = ctx.Rdi.checked_add(32) else { return false; };
    // The marker can be present only in registered XCL code. Its paired
    // original bytes were validated by the loader before publication.
    let original = unsafe { std::slice::from_raw_parts(guest as *const u8, len) };
    if !registry.has_wide_store_encoding(original) { return false; }
    let mut projected = unsafe { std::ptr::read(ctx) };
    projected.Rip = guest as u64;
    projected.Rsp = guest_rsp;
    if selective_avx::westmere_with_upper(|upper| registry.execute_live(&mut projected, upper, original)) != Some(true) {
        return false;
    }
    ctx.Rip += 2;
    true
}

/// The UCRT's invalid-parameter handler for the whole process (titles and their DLLs share the
/// host's ucrtbase.dll): without one a CRT function given a bad argument ends the process with
/// `__fastfail` (0xC0000409), which no exception filter sees – the log then just stops. With
/// it the call is logged with the code that made it; functions that can return an error then
/// return EINVAL, the `_noreturn` ones still end the process.
unsafe fn install_invalid_parameter_handler() {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    let h = GetModuleHandleA(b"ucrtbase.dll\0".as_ptr());
    if h.is_null() {
        return;
    }
    let Some(set) = GetProcAddress(h, b"_set_invalid_parameter_handler\0".as_ptr()) else { return };
    type Handler = unsafe extern "C" fn(*const u16, *const u16, *const u16, u32, usize);
    let set: unsafe extern "C" fn(Option<Handler>) -> Option<Handler> = std::mem::transmute(set);
    set(Some(invalid_parameter));
}

unsafe extern "C" fn invalid_parameter(_expr: *const u16, _function: *const u16, _file: *const u16, _line: u32, _reserved: usize) {
    static N: AtomicUsize = AtomicUsize::new(0);
    if N.fetch_add(1, Ordering::Relaxed) < 16 {
        let here = 0usize;
        let callers = stack_callers(&here as *const usize as usize);
        crate::xlog_warn!("CRT: invalid parameter (the CRT would end the process with 0xC0000409); called from: {callers}");
    }
}

/// Return addresses into loaded modules (not the system's D3D12 / ntdll / kernel ones) among
/// the first 512 stack slots from `rsp`: the calls that led to a crash (heuristic: values on
/// the stack that point into code).
unsafe fn stack_callers(rsp: usize) -> String {
    stack_callers_n(rsp, 6)
}

/// `stack_callers` with up to `max` callers.
unsafe fn stack_callers_n(rsp: usize, max: usize) -> String {
    let mut callers = Vec::new();
    for k in 0..512usize {
        let at = rsp + 8 * k;
        if !crate::gpu::shader::readable(at, 8) {
            break;
        }
        let d = modules::describe_address((at as *const usize).read_unaligned());
        if d.contains('+') && !d.starts_with("D3D12") && !d.starts_with("ntdll") && !d.starts_with("KERNEL") && !d.ends_with("+0x0") {
            callers.push(d);
            if callers.len() == max {
                break;
            }
        }
    }
    callers.join(", ")
}

#[link(name = "kernel32")]
extern "system" {
    fn GetThreadDescription(thread: *mut std::ffi::c_void, description: *mut *mut u16) -> i32;
    fn LocalFree(mem: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
}

/// A thread's description (SetThreadDescription – engines name their threads).
unsafe fn thread_name(h: *mut std::ffi::c_void) -> String {
    let mut p: *mut u16 = std::ptr::null_mut();
    if GetThreadDescription(h, &mut p) < 0 || p.is_null() {
        return String::new();
    }
    let n = (0..256).take_while(|&i| *p.add(i) != 0).count();
    let s = String::from_utf16_lossy(std::slice::from_raw_parts(p, n));
    LocalFree(p as *mut _);
    s
}

#[link(name = "kernel32")]
extern "system" {
    fn SetThreadDescription(thread: *mut std::ffi::c_void, description: *const u16) -> i32;
}

/// Thread `tid` (u32::MAX: the current one) is called `name` (UTF-16, terminated).
unsafe fn name_thread(tid: u32, name: &[u16]) {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, OpenThread, THREAD_SET_LIMITED_INFORMATION};
    if tid == u32::MAX || tid == windows_sys::Win32::System::Threading::GetCurrentThreadId() {
        SetThreadDescription(GetCurrentThread(), name.as_ptr());
        return;
    }
    let h = OpenThread(THREAD_SET_LIMITED_INFORMATION, 0, tid);
    if !h.is_null() {
        SetThreadDescription(h, name.as_ptr());
        CloseHandle(h);
    }
}

/// Bytes of a thread's stack (from RSP up) a thread dump keeps
const DUMP_STACK: usize = 0x4_0000;

/// The stack from `rsp` up (to the end of its region, at most `buf.len()` bytes) copied to
/// `buf`: its length. Only system calls – no lock a suspended thread may hold.
unsafe fn copy_stack(rsp: u64, buf: &mut [u8]) -> Option<usize> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT};
    let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
    if VirtualQuery(rsp as *const c_void, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0 || mbi.State != MEM_COMMIT {
        return None;
    }
    let n = (mbi.BaseAddress as usize + mbi.RegionSize).saturating_sub(rsp as usize).min(buf.len());
    let mut read = 0usize;
    let cur = windows_sys::Win32::System::Threading::GetCurrentProcess();
    (n >= 8 && ReadProcessMemory(cur, rsp as *const c_void, buf.as_mut_ptr() as *mut c_void, n, &mut read) != 0 && read == n).then_some(n)
}

/// The return addresses of the frames from `ctx` on (its RIP first), unwound with the
/// functions' unwind data (registered for the title's images too); up to `n`. `stack` is the
/// thread's stack from `ctx.Rsp` on, copied while it was stopped: the thread has gone on (or
/// ended) since, so the unwinding reads the copy – addresses into the stack are moved to it –
/// and ends where a frame would leave it.
/// KiUserExceptionDispatcher's address and length (its unwind range), or (0, 0).
fn exception_dispatcher() -> (usize, usize) {
    static AT: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *AT.get_or_init(|| unsafe {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;
        use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
        let Some(f) = GetProcAddress(GetModuleHandleA(b"ntdll.dll\0".as_ptr()), b"KiUserExceptionDispatcher\0".as_ptr()) else { return (0, 0) };
        let mut base = 0u64;
        let e = RtlLookupFunctionEntry(f as u64, &mut base, std::ptr::null_mut());
        if e.is_null() { (0, 0) } else { (base as usize + (*e).BeginAddress as usize, ((*e).EndAddress - (*e).BeginAddress) as usize) }
    })
}

unsafe fn unwind(ctx: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, n: usize, stack: &[u8]) -> Vec<usize> {
    use windows_sys::Win32::System::Diagnostics::Debug::{RtlLookupFunctionEntry, RtlVirtualUnwind, UNW_FLAG_NHANDLER};
    let (orig, copy, len) = (ctx.Rsp, stack.as_ptr() as u64, stack.len() as u64);
    let in_copy = |v: u64| v >= copy && v < copy + len;
    let to_copy = |ctx: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT| {
        for r in [&mut ctx.Rax, &mut ctx.Rcx, &mut ctx.Rdx, &mut ctx.Rbx, &mut ctx.Rsp, &mut ctx.Rbp, &mut ctx.Rsi, &mut ctx.Rdi,
                  &mut ctx.R8, &mut ctx.R9, &mut ctx.R10, &mut ctx.R11, &mut ctx.R12, &mut ctx.R13, &mut ctx.R14, &mut ctx.R15] {
            if *r >= orig && *r < orig + len {
                *r = *r - orig + copy;
            }
        }
    };
    to_copy(ctx);
    let mut out = Vec::new();
    for _ in 0..n {
        let rip = ctx.Rip;
        if rip == 0 || !in_copy(ctx.Rsp) || ctx.Rsp + 8 > copy + len {
            break;
        }
        out.push(rip as usize);
        // KiUserExceptionDispatcher runs with RSP at the exception's CONTEXT (`call` of the
        // prepare function, `RtlDispatchException` and the handlers): the next frame is the
        // faulting instruction, CONTEXT.Rip (offset 0xF8).
        let (dispatcher, dispatcher_len) = exception_dispatcher();
        if dispatcher != 0 && (dispatcher..dispatcher + dispatcher_len).contains(&(rip as usize)) {
            if in_copy(ctx.Rsp) && ctx.Rsp + 0x100 <= copy + len {
                out.push(((ctx.Rsp + 0xf8) as *const u64).read_unaligned() as usize);
            }
            break;
        }
        let mut base = 0u64;
        let f = RtlLookupFunctionEntry(rip, &mut base, std::ptr::null_mut());
        if f.is_null() {
            // a leaf function: the return address is at RSP
            ctx.Rip = (ctx.Rsp as *const u64).read_unaligned();
            ctx.Rsp += 8;
        } else {
            // a frame register (UNWIND_INFO byte 3, low nibble) has to point into the copy too
            let info = (base + (*f).Anonymous.UnwindData as u64) as *const u8;
            let fp = (*info.add(3) & 0xF) as usize;
            let regs = [ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.Rbx, ctx.Rsp, ctx.Rbp, ctx.Rsi, ctx.Rdi, ctx.R8, ctx.R9, ctx.R10, ctx.R11, ctx.R12, ctx.R13, ctx.R14, ctx.R15];
            if fp != 0 && !in_copy(regs[fp]) {
                break;
            }
            // Every slot the unwind reads (saves, pushes, the return address) must be in the
            // copy: a frame larger than the copy (a title function allocates 315 KB and saves
            // XMM6–12 at its top) would make RtlVirtualUnwind read past it.
            let frame = if fp != 0 { regs[fp].saturating_sub(u64::from(*info.add(3) >> 4) * 16) } else { ctx.Rsp };
            let extent = frame_extent(info, base);
            if !in_copy(frame) || frame.saturating_add(extent).max(ctx.Rsp.saturating_add(extent)) > copy + len {
                break;
            }
            let mut data = std::ptr::null_mut();
            let mut frame = 0u64;
            RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, rip, f, ctx, &mut data, &mut frame, std::ptr::null_mut());
        }
        // registers restored from the copy hold addresses into the stack
        to_copy(ctx);
    }
    out
}

/// An upper bound of the stack bytes above a frame's base (RSP, or the frame register's base)
/// that unwinding it reads: every allocation and push, the furthest save slot, a machine frame,
/// and the return address, along the chained unwind infos (`base`: the image they are in).
unsafe fn frame_extent(info: *const u8, base: u64) -> u64 {
    let mut info = info;
    let (mut allocated, mut saves) = (0u64, 0u64);
    for _ in 0..32 {
        let (flags, count) = (*info >> 3, *info.add(2) as usize);
        let codes = info.add(4) as *const u16;
        let slot = |k: usize| u64::from(codes.add(k).read_unaligned());
        let mut k = 0;
        while k < count {
            let (op, op_info) = (slot(k) >> 8 & 0xf, slot(k) >> 12);
            match op {
                0 => { allocated += 8; k += 1; }
                1 if op_info == 0 => { allocated += slot(k + 1) * 8; k += 2; }
                1 => { allocated += slot(k + 1) | slot(k + 2) << 16; k += 3; }
                2 => { allocated += op_info * 8 + 8; k += 1; }
                3 => k += 1,
                4 => { saves = saves.max(slot(k + 1) * 8 + 8); k += 2; }
                5 => { saves = saves.max((slot(k + 1) | slot(k + 2) << 16) + 8); k += 3; }
                8 => { saves = saves.max(slot(k + 1) * 16 + 16); k += 2; }
                9 => { saves = saves.max((slot(k + 1) | slot(k + 2) << 16) + 16); k += 3; }
                10 => { allocated += if op_info == 0 { 40 } else { 48 }; k += 1; }
                // An unknown code: no bound.
                _ => return u64::MAX,
            }
        }
        if flags & 4 == 0 {
            return allocated + saves + 8;
        }
        // UNW_FLAG_CHAININFO: a RUNTIME_FUNCTION after the codes (their count rounded up to even).
        let chained = codes.add(count + (count & 1)) as *const u32;
        info = (base + u64::from(chained.add(2).read_unaligned())) as *const u8;
    }
    u64::MAX
}

/// `XCL_THREAD_DUMP_AT`: every other thread of the process stopped for a moment – where it is
/// (RIP) and the calls on its stack that lead there, in the log.
pub fn dump_threads() {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::Debug::{GetThreadContext, CONTEXT, CONTEXT_CONTROL_AMD64, CONTEXT_INTEGER_AMD64};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32};
    use windows_sys::Win32::System::Threading::{GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_QUERY_INFORMATION, THREAD_SUSPEND_RESUME};
    unsafe {
        let (pid, me) = (GetCurrentProcessId(), GetCurrentThreadId());
        let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
        if snap == INVALID_HANDLE_VALUE {
            return;
        }
        let mut lines = Vec::new();
        let mut translated_ips = 0;
        // allocated before any thread is stopped: it may hold the heap's lock. (The slack past
        // the copy: a frame's unwinding may read a little beyond where the copy ends.)
        let mut stack = vec![0u8; DUMP_STACK + 0x1_0000];
        let mut te: THREADENTRY32 = std::mem::zeroed();
        te.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        let mut ok = Thread32First(snap, &mut te) != 0;
        while ok {
            if te.th32OwnerProcessID == pid && te.th32ThreadID != me {
                let h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_INFORMATION, 0, te.th32ThreadID);
                if !h.is_null() {
                    // CONTEXT must be 16-byte aligned
                    #[repr(align(16))]
                    struct Aligned(CONTEXT);
                    let mut c: Aligned = std::mem::zeroed();
                    c.0.ContextFlags = CONTEXT_CONTROL_AMD64 | CONTEXT_INTEGER_AMD64;
                    // only the context and a copy of the stack are taken while the thread is
                    // suspended: the unwinding (RtlLookupFunctionEntry), the module lookup (loader
                    // lock), the name and the formatting (heap) take locks the suspended thread
                    // may hold (#106). The unwinding reads the copy: the thread goes on, or ends.
                    let mut len = 0;
                    let got = SuspendThread(h) != u32::MAX && {
                        let ok = GetThreadContext(h, &mut c.0) != 0 && copy_stack(c.0.Rsp, &mut stack[..DUMP_STACK]).inspect(|&n| len = n).is_some();
                        ResumeThread(h);
                        ok
                    };
                    if got {
                        // The saved IP describes where the thread was executing.
                        // Return addresses can identify translated callers, but do not count as hits.
                        if crate::westmere_framed::registered_guest_pc(c.0.Rip as usize).is_some() {
                            translated_ips += 1;
                        }
                        let frames: Vec<String> = unwind(&mut c.0, 14, &stack[..len])
                            .into_iter().map(describe_fault_pc).collect();
                        lines.push(format!("thread {} '{}': {}", te.th32ThreadID, thread_name(h), frames.join(" < ")));
                    }
                    CloseHandle(h);
                }
            }
            ok = Thread32Next(snap, &mut te) != 0;
        }
        CloseHandle(snap);
        crate::xlog_info!("WESTMERE_THREAD_SAMPLE captured_ips={} mapped_translated_ips={}",
            lines.len(), translated_ips);
        log_probe_totals();
        crate::xlog_info!("thread dump ({} threads):
{}", lines.len(), lines.join("
"));
        crate::log::flush();
    }
}

// ---------------------------------------------------------------------------------------
// write watchpoint (diagnostics): who overwrites a given 8 bytes
// ---------------------------------------------------------------------------------------

static WATCHED: AtomicUsize = AtomicUsize::new(0);
static WATCH_HITS: AtomicUsize = AtomicUsize::new(0);

/// the exception `watch_writes` raises: the handler arms the raising thread at once
const WATCH_ARM: u32 = 0xE0C1_A7E1;

unsafe extern "system" fn watch_handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    const SINGLE_STEP: u32 = 0x8000_0004;
    let rec = &*(*info).ExceptionRecord;
    let ctx = &mut *(*info).ContextRecord;
    let addr = WATCHED.load(Ordering::Acquire);
    if rec.ExceptionCode as u32 == WATCH_ARM {
        ctx.Dr0 = addr as u64;
        // L0, RW0 = 01 (writes), LEN0 = 10 (8 bytes)
        ctx.Dr7 = (ctx.Dr7 & !0xF_0003) | 1 | (0b01 << 16) | (0b10 << 18);
        ctx.ContextFlags |= windows_sys::Win32::System::Diagnostics::Debug::CONTEXT_DEBUG_REGISTERS_AMD64;
        return -1;
    }
    if rec.ExceptionCode as u32 != SINGLE_STEP || addr == 0 || ctx.Dr6 & 1 == 0 {
        return 0; // EXCEPTION_CONTINUE_SEARCH
    }
    ctx.Dr6 = 0;
    if WATCH_HITS.fetch_add(1, Ordering::Relaxed) < 32 {
        let callers = stack_callers(ctx.Rsp as usize);
        crate::xlog_warn!(
            "watch: {:#x} now {:#x}, written by the instruction before {} (thread {}); on the stack: {}",
            addr,
            (addr as *const u64).read_volatile(),
            modules::describe_address(ctx.Rip as usize),
            windows_sys::Win32::System::Threading::GetCurrentThreadId(),
            callers
        );
    }
    -1 // EXCEPTION_CONTINUE_EXECUTION
}

/// Arm a hardware write watchpoint on the 8 bytes at `addr` in every thread of the process
/// (threads created later are armed as they appear, for a minute); each write is logged
/// with the writing code's address. `XCL_WATCH_DEVICE=1`: on the title's D3D12 device.
pub fn watch_writes(addr: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, GetThreadContext, SetThreadContext, CONTEXT, CONTEXT_DEBUG_REGISTERS_AMD64};
    use windows_sys::Win32::System::Threading::{GetCurrentThreadId, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_SET_CONTEXT, THREAD_SUSPEND_RESUME};
    if WATCHED.swap(addr, Ordering::AcqRel) != 0 {
        return;
    }
    unsafe {
        AddVectoredExceptionHandler(1, Some(watch_handler));
        // the calling thread now (the others below, as the arming loop reaches them)
        windows_sys::Win32::System::Diagnostics::Debug::RaiseException(WATCH_ARM, 0, 0, std::ptr::null());
    }
    crate::xlog_warn!("watch: write watchpoint on {addr:#x}");
    std::thread::spawn(move || {
        let me = unsafe { GetCurrentThreadId() };
        let mut armed = std::collections::HashSet::new();
        let start = std::time::Instant::now();
        while start.elapsed().as_secs() < 60 {
            unsafe {
                // this process's threads only: a system-wide snapshot can take seconds to walk
                for (tid, h) in cpu_sample::own_threads(THREAD_GET_CONTEXT | THREAD_SET_CONTEXT | THREAD_SUSPEND_RESUME) {
                    if tid != me && armed.insert(tid) {
                        // CONTEXT must be 16-byte aligned
                        #[repr(align(16))]
                        struct Aligned(CONTEXT);
                        let mut c: Aligned = std::mem::zeroed();
                        c.0.ContextFlags = CONTEXT_DEBUG_REGISTERS_AMD64;
                        if SuspendThread(h) != u32::MAX {
                            if GetThreadContext(h, &mut c.0) != 0 {
                                c.0.Dr0 = addr as u64;
                                // L0, RW0 = 01 (writes), LEN0 = 10 (8 bytes)
                                c.0.Dr7 = (c.0.Dr7 & !0xF_0003) | 1 | (0b01 << 16) | (0b10 << 18);
                                SetThreadContext(h, &c.0);
                            }
                            ResumeThread(h);
                        } else {
                            armed.remove(&tid);
                        }
                    }
                    windows_sys::Win32::Foundation::CloseHandle(h);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    });
}

// ---------------------------------------------------------------------------------------
// call probes (diagnostics): `XCL_PROBE=rva,…` – what the title's code at those addresses
// is called with
// ---------------------------------------------------------------------------------------

/// probed addresses (DR1..DR3; DR0 stays the write watchpoint's)
static PROBES: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
static PROBE_HITS: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
/// the last logged values of each probe (a hit that repeats them is only counted)
static PROBE_LAST: Mutex<[u64; 3]> = Mutex::new([0; 3]);
static PROBE_LINES: [AtomicUsize; 3] = [const { AtomicUsize::new(0) }; 3];
static ARCHIVE_RETURN_PROBES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn archive_return_probes() -> bool {
    *ARCHIVE_RETURN_PROBES.get_or_init(|| std::env::var("XCL_ARCHIVE_RETURN_PROBES").is_ok_and(|v| v == "1"))
}

pub(crate) fn arm_archive_return_probes() {
    if archive_return_probes() {
        arm_current_thread();
    }
}

/// `XCL_CRASH_DUMP=rva:len,…` (hex, in the title's exe, up to 8 ranges of at most 0x2000 bytes):
/// at an unhandled exception those bytes are logged (only readable ones are read), with the
/// performance counter – the title's own state when it gives up, e.g. a watchdog's table.
unsafe fn log_crash_dump(ctx: *const windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) {
    let Ok(spec) = std::env::var("XCL_CRASH_DUMP") else { return };
    let Some(base) = modules::main_module().map(|m| m.base) else { return };
    let mut now = 0i64;
    windows_sys::Win32::System::Performance::QueryPerformanceCounter(&mut now);
    crate::xlog_error!("crash dump: performance counter {now:#x}");
    if !ctx.is_null() {
        // the low lanes of the callee-saved XMM registers, as raw bits and as f32
        let x = &(*ctx).Anonymous.FltSave.XmmRegisters;
        let lanes: Vec<String> = (6..16).map(|i| { let v = x[i].Low as u64; format!("xmm{i}={v:#018x}({})", f32::from_bits(v as u32)) }).collect();
        crate::xlog_error!("crash dump: {}", lanes.join(" "));
    }
    for range in parse_crash_dump(&spec) {
        let (rva, len) = range;
        match unsafe { probe_bytes((base + rva) as u64, len) } {
            Some(bytes) => {
                for (k, row) in bytes.chunks(32).enumerate() {
                    crate::xlog_error!("crash dump +{:#x}: {:02x?}", rva + 32 * k, row);
                }
            }
            None => crate::xlog_error!("crash dump +{rva:#x}: {len:#x} bytes not readable"),
        }
    }
}

fn parse_crash_dump(spec: &str) -> Vec<(usize, usize)> {
    let hex = |v: &str| usize::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok();
    spec.split(',')
        .filter_map(|r| { let (a, n) = r.split_once(':')?; Some((hex(a)?, hex(n)?)) })
        .filter(|&(_, n)| n > 0 && n <= 0x2000)
        .take(8)
        .collect()
}

/// One `XCL_MEMORY_SAMPLE` range: title RVA, then (if `deref`) the pointer stored there plus
/// `offset`, `len` bytes.
#[derive(Debug, PartialEq)]
struct MemorySample {
    rva: usize,
    deref: Option<usize>,
    len: usize,
}

/// `<period ms>@<rva>[><offset>]:<len>,…` (hex RVAs, offsets and lengths): the period (100 ms to
/// 60 s) and at most eight ranges of 8..=0x200 bytes.
fn parse_memory_sample(spec: &str) -> Option<(u64, Vec<MemorySample>)> {
    let hex = |v: &str| usize::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok();
    let (period, ranges) = spec.split_once('@')?;
    let period: u64 = period.trim().parse().ok().filter(|ms| (100..=60_000).contains(ms))?;
    let ranges: Vec<MemorySample> = ranges.split(',').filter_map(|r| {
        let (at, len) = r.split_once(':')?;
        let (rva, deref) = match at.split_once('>') {
            Some((rva, offset)) => (hex(rva)?, Some(hex(offset)?)),
            None => (hex(at)?, None),
        };
        Some(MemorySample { rva, deref, len: hex(len).filter(|n| (8..=0x200).contains(n))? })
    }).take(8).collect();
    (!ranges.is_empty()).then_some((period, ranges))
}

/// `XCL_MEMORY_SAMPLE` (diagnostics, read-only): logs title memory as u64 words every period, with
/// the process time, so a counter's progress can be followed (title loader state, for example).
pub(crate) fn start_memory_sample(spec: &str) {
    let Some((period, ranges)) = parse_memory_sample(spec) else {
        crate::xlog_warn!("XCL_MEMORY_SAMPLE: expected <ms>@<rva>[><offset>]:<len>,… (hex), got {spec:?}");
        return;
    };
    let _ = std::thread::Builder::new().name("xcl-memory-sample".into()).spawn(move || loop {
        std::thread::sleep(std::time::Duration::from_millis(period));
        let Some(base) = modules::main_module().map(|m| m.base) else { continue };
        for range in &ranges {
            let at = match range.deref {
                None => Some((base + range.rva) as u64),
                Some(offset) => unsafe { probe_bytes((base + range.rva) as u64, 8) }
                    .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
                    .filter(|&p| p != 0)
                    .map(|p| p.wrapping_add(offset as u64)),
            };
            let label = match range.deref { Some(o) => format!("+{:#x}>{o:#x}", range.rva), None => format!("+{:#x}", range.rva) };
            match at.and_then(|at| unsafe { probe_bytes(at, range.len) }) {
                Some(bytes) => {
                    let words: Vec<String> = bytes.chunks(8).map(|w| { let mut v = [0u8; 8]; v[..w.len()].copy_from_slice(w); format!("{:#x}", u64::from_le_bytes(v)) }).collect();
                    crate::xlog_info!("memory sample {label}: {}", words.join(" "));
                }
                None => crate::xlog_info!("memory sample {label}: not readable"),
            }
        }
    });
}

unsafe fn probe_bytes(at: u64, n: usize) -> Option<Vec<u8>> {
    (at > 0x10000 && crate::gpu::shader::readable(at as usize, n)).then(|| std::slice::from_raw_parts(at as *const u8, n).to_vec())
}

/// the exception `arm_current_thread` raises: the handler arms the raising thread
const PROBE_ARM: u32 = 0xE0C1_A7E0;

/// The probes in the calling thread at once (XCL's own short-lived threads that run title
/// callbacks end before the arming loop sees them).
pub fn arm_current_thread() {
    if PROBES[0].load(Ordering::Acquire) != 0 {
        unsafe { windows_sys::Win32::System::Diagnostics::Debug::RaiseException(PROBE_ARM, 0, 0, std::ptr::null()) };
    }
}

unsafe fn arm_context(c: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) {
    for k in 0..3 {
        let a = PROBES[k].load(Ordering::Acquire) as u64;
        if a == 0 {
            continue;
        }
        match k {
            0 => c.Dr1 = a,
            1 => c.Dr2 = a,
            _ => c.Dr3 = a,
        }
        // L(k+1) enabled; RW = 00 (execution), LEN = 00
        let i = k as u32 + 1;
        c.Dr7 = (c.Dr7 & !(0xF_u64 << (16 + 4 * i)) & !(3_u64 << (2 * i))) | (1 << (2 * i));
    }
}

unsafe extern "system" fn probe_handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    const SINGLE_STEP: u32 = 0x8000_0004;
    let rec = &*(*info).ExceptionRecord;
    let ctx = &mut *(*info).ContextRecord;
    if rec.ExceptionCode as u32 == PROBE_ARM {
        arm_context(ctx);
        ctx.ContextFlags |= windows_sys::Win32::System::Diagnostics::Debug::CONTEXT_DEBUG_REGISTERS_AMD64;
        return -1;
    }
    if rec.ExceptionCode as u32 != SINGLE_STEP {
        return 0;
    }
    let Some(k) = (0..3).find(|&k| ctx.Dr6 & (2 << k) != 0 && PROBES[k].load(Ordering::Relaxed) == ctx.Rip as usize) else { return 0 };
    ctx.Dr6 = 0;
    // resume flag: the instruction runs without breaking again
    ctx.EFlags |= 0x1_0000;
    if archive_return_probes() {
        // Each execution breakpoint is one-shot on this thread.
        ctx.Dr7 &= !(1 << (2 * (k + 1)));
        crate::xlog_info!("ARCHIVE_RETURN site={} value={:#x}",
            modules::describe_address(ctx.Rip as usize), ctx.Rax as u32);
        return -1;
    }
    let n = PROBE_HITS[k].fetch_add(1, Ordering::Relaxed) + 1;
    // at a function's entry: arguments 5 and 6 above the return address and the home area
    let stack = |i: u64| probe_bytes(ctx.Rsp + 8 * i, 8).map_or(0, |b| u64::from_le_bytes(b.try_into().unwrap()));
    let (s5, s6) = (stack(5), stack(6));
    let at_r8 = probe_bytes(ctx.R8, 24);
    let at_rcx = probe_bytes(ctx.Rcx, 48);
    // values that tell calls apart (pointers left out: they differ per call)
    let mut h = std::collections::hash_map::DefaultHasher::new();
    // `XCL_PROBE_RDX_AT=offset` (hex): also the 8 bytes at rdx+offset, e.g. a field of an object argument
    static RDX_AT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    let at_rdx = RDX_AT
        .get_or_init(|| std::env::var("XCL_PROBE_RDX_AT").ok().and_then(|v| u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()))
        .and_then(|off| probe_bytes(ctx.Rdx.wrapping_add(off), 8));
    // the call site and a null rdx tell calls apart as well (one line per caller)
    std::hash::Hash::hash(&(ctx.Rax as u32, ctx.Rdx as u32 & 0xFF, ctx.Rdx == 0, ctx.R9 as u32, s5 as u8, s6 as u8, &at_r8, &at_rcx, &at_rdx, stack(0)), &mut h);
    let key = std::hash::Hasher::finish(&h);
    let new = {
        let mut g = PROBE_LAST.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::replace(&mut g[k], key) != key
    };
    // `XCL_PROBE_CALLERS=lo-hi` (hex RVAs in the title): calls from there are always logged
    static CALLERS: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
    let callers = *CALLERS.get_or_init(|| {
        let base = modules::main_module()?.base as u64;
        let (lo, hi) = std::env::var("XCL_PROBE_CALLERS").ok()?.split_once('-').map(|(a, b)| (a.trim().to_string(), b.trim().to_string()))?;
        let hex = |v: &str| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok();
        Some((base + hex(&lo)?, base + hex(&hi)?))
    });
    let watched_caller = callers.is_some_and(|(lo, hi)| (lo..hi).contains(&stack(0)));
    if watched_caller || ((new || n.is_power_of_two()) && PROBE_LINES[k].fetch_add(1, Ordering::Relaxed) < 200) {
        crate::xlog_info!(
            "probe {}: hit #{n} (thread {}): rcx {:#x} rdx {:#x} r8 {:#x} r9 {:#x} rax {:#x}, stack args 5/6 {s5:#x} {s6:#x}; at r8 {:x?}; at rcx {:x?}; at rdx+ {:x?}; from {}",
            modules::describe_address(ctx.Rip as usize),
            windows_sys::Win32::System::Threading::GetCurrentThreadId(),
            ctx.Rcx,
            ctx.Rdx,
            ctx.R8,
            ctx.R9,
            ctx.Rax,
            at_r8,
            at_rcx,
            at_rdx,
            modules::describe_address(stack(0) as usize)
        );
    }
    -1
}

/// `XCL_PROBE`: how often each probed address ran so far (logged with every thread dump), so
/// calls can be counted against each other – work handed out against work completed.
fn log_probe_totals() {
    let totals: Vec<String> = (0..3)
        .filter_map(|k| {
            let at = PROBES[k].load(Ordering::Relaxed);
            (at != 0).then(|| format!("{}={}", modules::describe_address(at), PROBE_HITS[k].load(Ordering::Relaxed)))
        })
        .collect();
    if !totals.is_empty() {
        crate::xlog_info!("probe totals: {}", totals.join(", "));
    }
}

/// `XCL_PROBE=rva,…` (hex, up to three, in the title's exe): hardware breakpoints on those
/// instructions in every thread; each hit with new argument values is logged (registers,
/// stack arguments 5 and 6, the bytes at rcx and r8) and the title goes on – which of the
/// title's code runs, with what, without changing it.
pub fn start_probes() {
    // `XCL_WATCH=rva` (hex, in the title's exe): every write to those 8 bytes is logged with
    // the writing code (`watch_writes`) – who fills a field the title later trips over
    if let Some(rva) = std::env::var("XCL_WATCH").ok().and_then(|v| usize::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()) {
        let _ = std::thread::Builder::new().name("xcl-watch".into()).spawn(move || loop {
            if let Some(m) = modules::main_module() {
                watch_writes(m.base + rva);
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        });
    }
    let rvas: Vec<usize> = std::env::var("XCL_PROBE").unwrap_or_default().split(',').filter_map(|v| usize::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok()).take(3).collect();
    if rvas.is_empty() {
        return;
    }
    use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, GetThreadContext, SetThreadContext, CONTEXT, CONTEXT_DEBUG_REGISTERS_AMD64};
    use windows_sys::Win32::System::Threading::{GetCurrentThreadId, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_SET_CONTEXT, THREAD_SUSPEND_RESUME};
    unsafe {
        AddVectoredExceptionHandler(1, Some(probe_handler));
    }
    let _ = std::thread::Builder::new().name("xcl-probe".into()).spawn(move || {
        let base = loop {
            if let Some(m) = modules::main_module() {
                break m.base;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        };
        for (k, rva) in rvas.iter().enumerate() {
            PROBES[k].store(base + rva, Ordering::Release);
            crate::xlog_info!("probe: {}", modules::describe_address(base + rva));
        }
        if archive_return_probes() { return; }
        let me = unsafe { GetCurrentThreadId() };
        let mut armed = std::collections::HashSet::new();
        loop {
            unsafe {
                // this process's threads only: a system-wide snapshot can take seconds to walk
                for (tid, h) in cpu_sample::own_threads(THREAD_GET_CONTEXT | THREAD_SET_CONTEXT | THREAD_SUSPEND_RESUME) {
                    if tid != me && armed.insert(tid) {
                        #[repr(align(16))]
                        struct Aligned(CONTEXT);
                        let mut c: Aligned = std::mem::zeroed();
                        c.0.ContextFlags = CONTEXT_DEBUG_REGISTERS_AMD64;
                        if SuspendThread(h) != u32::MAX {
                            if GetThreadContext(h, &mut c.0) != 0 {
                                arm_context(&mut c.0);
                                SetThreadContext(h, &c.0);
                            }
                            ResumeThread(h);
                        } else {
                            armed.remove(&tid);
                        }
                    }
                    windows_sys::Win32::Foundation::CloseHandle(h);
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
    });
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_unwind_reaching_the_exception_dispatcher_ends_at_the_faulting_instruction() {
        let (dispatcher, len) = super::exception_dispatcher();
        assert!(dispatcher != 0 && len > 0x40, "KiUserExceptionDispatcher's unwind range");
        // a stack copy holding a CONTEXT at its start, RSP there, RIP in the dispatcher
        let mut stack = vec![0u64; 0x200];
        stack[0xf8 / 8] = 0x1_4123_4567;
        let mut ctx: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Rsp = stack.as_ptr() as u64;
        ctx.Rip = (dispatcher + 0x1e) as u64;
        let bytes = unsafe { std::slice::from_raw_parts(stack.as_ptr() as *const u8, stack.len() * 8) };
        let frames = unsafe { super::unwind(&mut ctx, 8, bytes) };
        assert_eq!(frames, vec![dispatcher + 0x1e, 0x1_4123_4567]);
    }

    #[test]
    fn the_dispatchers_prepare_slot_is_found_only_in_the_known_layout() {
        // ntdll 10.0.19041 KiUserExceptionDispatcher at 0xa1450: mov rax, [rip+0xdfdd8] -> 0x181230
        let code = [0xfc, 0x48, 0x8b, 0x05, 0xd8, 0xfd, 0x0d, 0x00, 0x48, 0x85, 0xc0, 0x74, 0x0f, 0x48, 0x8b, 0xcc, 0x48, 0x81, 0xc1, 0xf0,
            0x04, 0x00, 0x00, 0x48, 0x8b, 0xd4, 0xff, 0xd0, 0x48, 0x8b, 0xcc];
        assert_eq!(super::prepare_pointer_slot(&code, 0xa1450), Some(0x181230));
        let mut other = code;
        other[12] = 0x10; // another jump distance: another layout
        assert_eq!(super::prepare_pointer_slot(&other, 0xa1450), None);
        assert_eq!(super::prepare_pointer_slot(&code[..30], 0xa1450), None);
        // this machine's own ntdll has the layout
        unsafe {
            use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
            let entry = GetProcAddress(GetModuleHandleA(b"ntdll.dll\0".as_ptr()), b"KiUserExceptionDispatcher\0".as_ptr()).unwrap() as usize;
            let slot = super::prepare_pointer_slot(std::slice::from_raw_parts(entry as *const u8, 31), entry).expect("the known layout");
            assert_eq!(std::ptr::read_volatile(slot as *const usize), 0, "null in a native process");
        }
    }

    #[test]
    fn the_shared_front_entry_calls_handlers_newest_first_and_stops_where_windows_would() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS;
        static CALLS: std::sync::Mutex<Vec<u8>> = std::sync::Mutex::new(Vec::new());
        unsafe extern "system" fn a(_: *mut EXCEPTION_POINTERS) -> i32 { CALLS.lock().unwrap().push(b'a'); 0 }
        unsafe extern "system" fn b(_: *mut EXCEPTION_POINTERS) -> i32 { CALLS.lock().unwrap().push(b'b'); -1 }
        unsafe extern "system" fn c(_: *mut EXCEPTION_POINTERS) -> i32 { CALLS.lock().unwrap().push(b'c'); 0 }
        let slots = |fs: &[super::FrontHandler]| fs.iter().map(|&f| AtomicUsize::new(f as usize)).collect::<Vec<_>>();
        let run = |s: &[AtomicUsize]| {
            CALLS.lock().unwrap().clear();
            let r = super::run_front_for_tests(s, std::ptr::null_mut());
            (r, String::from_utf8(CALLS.lock().unwrap().clone()).unwrap())
        };
        // added a, b, c: Windows calls c, then b, which continues execution, and a never
        assert_eq!(run(&slots(&[a, b, c])), (-1, "cb".into()));
        // nobody takes it: every handler, newest first, then the search goes on
        assert_eq!(run(&slots(&[a, c])), (0, "ca".into()));
        // a slot not filled in yet is passed over
        let s = slots(&[a, c]);
        s[1].store(0, Ordering::Release);
        assert_eq!(run(&s), (0, "a".into()));
    }

    #[test]
    fn a_frame_extent_covers_every_slot_the_unwind_reads() {
        // The title's 0x5132790: eight pushes, a 322,088-byte allocation, XMM6..12 saved at
        // 20123..20129 * 16 (codes as stored: offset, op | info << 4, then the operands).
        let mut info = vec![1u8, 88, 24, 0];
        for (i, xmm) in (6u8..=12).enumerate() {
            info.extend_from_slice(&[88 - 9 * i as u8, 8 | xmm << 4]);
            info.extend_from_slice(&(20123u16 + i as u16).to_le_bytes());
        }
        info.extend_from_slice(&[25, 1]);
        info.extend_from_slice(&40261u16.to_le_bytes());
        for (off, reg) in [(12u8, 3u8), (11, 5), (10, 7), (9, 6), (8, 12), (6, 13), (4, 14), (2, 15)] {
            info.extend_from_slice(&[off, reg << 4]);
        }
        let extent = unsafe { super::frame_extent(info.as_ptr(), 0) };
        assert_eq!(extent, 8 * 8 + 40261 * 8 + (20129 * 16 + 16) + 8);
        assert!(extent > super::DUMP_STACK as u64);
        // A chained info: its parent's push and allocation count too.
        let mut parent = vec![1u8, 6, 2, 0, 6, 0x32, 2, 0x30];
        parent.resize(16, 0);
        let mut child = vec![1u8 | 4 << 3, 4, 1, 0, 4, 0x02];
        child.extend_from_slice(&[0, 0]);
        let base = child.len() as u32 + 12;
        let mut image = child;
        image.extend_from_slice(&[0u8; 8]);
        image.extend_from_slice(&base.to_le_bytes());
        image.extend_from_slice(&parent);
        let extent = unsafe { super::frame_extent(image.as_ptr(), image.as_ptr() as u64) };
        assert_eq!(extent, 8 + (3 * 8 + 8) + 8 + 8);
        // An unknown code bounds nothing.
        assert_eq!(unsafe { super::frame_extent([1u8, 0, 1, 0, 0, 0x07].as_ptr(), 0) }, u64::MAX);
    }

    use super::*;

    #[test]
    fn only_an_illegal_instruction_nobody_rewrites_is_taken_first_in_line() {
        // A #UD at a title address no stub map or trap point covers: taken.
        let title = 0x1_4553_4535usize;
        assert!(first_in_line_takes(ILLEGAL_INSTRUCTION, title));
        // Other exceptions stay with the handlers in their usual order.
        for code in [0xC000_0005u32, 0x8000_0001, 0x8000_0004, 0xC000_00FD, 0xE06D_7363, 0x406D_1388] {
            assert!(!first_in_line_takes(code, title), "{code:#x}");
        }
    }

    #[test]
    fn sampled_sites_rank_by_count_then_address() {
        use std::sync::atomic::AtomicUsize;
        let ring: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];
        assert_eq!(ranked_sites(&ring), None, "an empty ring has no sites");
        for (slot, pc) in [0x30, 0x10, 0x30, 0x20, 0x10, 0x30].into_iter().enumerate() {
            ring[slot].store(pc, std::sync::atomic::Ordering::Relaxed);
        }
        // two empty slots are not samples
        assert_eq!(ranked_sites(&ring), Some((6, vec![(0x30, 3), (0x10, 2), (0x20, 1)])));
    }

    #[test]
    fn memory_sample_specs_parse_period_ranges_and_pointers() {
        let (period, ranges) = super::parse_memory_sample("1000@764b240>15f70:78,0x71b6338:8").unwrap();
        assert_eq!(period, 1000);
        assert_eq!(ranges, vec![
            MemorySample { rva: 0x764b240, deref: Some(0x15f70), len: 0x78 },
            MemorySample { rva: 0x71b6338, deref: None, len: 8 },
        ]);
        // bad period, malformed and oversized ranges
        assert!(super::parse_memory_sample("50@10:8").is_none());
        assert!(super::parse_memory_sample("1000@zz:8,10:201,10:4").is_none());
        assert_eq!(super::parse_memory_sample(&format!("1000@{}", vec!["1:8"; 12].join(","))).unwrap().1.len(), 8);
    }

    #[test]
    fn crash_dump_ranges_are_bounded_hex_pairs() {
        assert_eq!(super::parse_crash_dump("6844a20:1200, 0x9e4f5c0:4"), vec![(0x6844a20, 0x1200), (0x9e4f5c0, 4)]);
        // malformed, empty and oversized ranges are dropped; at most eight are kept
        assert_eq!(super::parse_crash_dump("zz:4,10,20:0,30:2001,40:2000"), vec![(0x40, 0x2000)]);
        assert_eq!(super::parse_crash_dump(&vec!["1:1"; 12].join(",")).len(), 8);
    }

    #[test]
    fn an_emulated_access_fault_reaches_the_title_as_the_native_one() {
        // a #UD at 0x1000 whose emulation ran one batched store and faulted on the next at 0x1004
        let mut record: windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD = unsafe { std::mem::zeroed() };
        record.ExceptionCode = ILLEGAL_INSTRUCTION as i32;
        record.ExceptionAddress = 0x1000 as *mut _;
        record.ExceptionInformation[5] = 0x55;
        let mut context: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT = unsafe { std::mem::zeroed() };
        context.Rip = 0x1004;
        let fault = westmere_runtime::GuestFault { code: 0x8000_0001, parameters: 2, information: [1, 0x7000, 0] };
        deliver_guest_fault(&mut record, &context, fault);
        assert_eq!(record.ExceptionCode as u32, 0x8000_0001);
        assert_eq!(record.ExceptionAddress as u64, 0x1004);
        assert_eq!(record.NumberParameters, 2);
        assert_eq!(&record.ExceptionInformation[..3], &[1, 0x7000, 0]);
        assert_eq!(record.ExceptionInformation[5], 0, "nothing of the #UD's parameters is left");
    }

    /// recursion whose frames hold return addresses and saved registers that change as it runs
    #[inline(never)]
    fn churn_stack(depth: u32, seed: u64) -> u64 {
        let local = std::hint::black_box([seed; 8]);
        if depth == 0 {
            return local.iter().fold(0u64, |a, &x| a.wrapping_add(x));
        }
        churn_stack(depth - 1, seed.wrapping_mul(6364136223846793005).wrapping_add(depth as u64)) ^ local[depth as usize % 8]
    }

    /// Thread dumps while threads run, start and end around them (#106: a dump read a near-null
    /// address inside RtlVirtualUnwind).
    #[test]
    fn thread_dumps_while_threads_run_and_exit() {
        use std::sync::atomic::AtomicBool;
        static STOP: AtomicBool = AtomicBool::new(false);
        let busy: Vec<_> = (0..4u64)
            .map(|i| std::thread::spawn(move || {
                let mut n = 0u64;
                while !STOP.load(Ordering::Relaxed) {
                    n = n.wrapping_add(churn_stack((n % 40) as u32 + 1, n ^ i));
                }
                n
            }))
            .collect();
        let churn: Vec<_> = (0..4u64)
            .map(|i| std::thread::spawn(move || {
                let mut n = 0u64;
                while !STOP.load(Ordering::Relaxed) {
                    n = std::thread::spawn(move || churn_stack((n % 24) as u32 + 1, n ^ i)).join().unwrap();
                }
            }))
            .collect();
        for _ in 0..40 {
            dump_threads();
        }
        STOP.store(true, Ordering::Relaxed);
        churn.into_iter().for_each(|t| t.join().unwrap());
        busy.into_iter().for_each(|t| { t.join().unwrap(); });
    }

    #[test]
    fn bounded_cstr_stops_at_nul_limit_and_unreadable_memory() {
        unsafe {
            let s = b"hello\0tail";
            assert_eq!(bounded_cstr(s.as_ptr() as usize, 64), "hello");
            assert_eq!(bounded_cstr(s.as_ptr() as usize, 3), "hel");
            assert_eq!(bounded_cstr(0, 64), "");
            // a string running to the end of a page followed by an unmapped one
            use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
            let p = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE, PAGE_READWRITE) as usize;
            assert_ne!(p, 0);
            assert_ne!(VirtualAlloc(p as *const _, 0x1000, MEM_COMMIT, PAGE_READWRITE) as usize, 0);
            std::ptr::write_bytes(p as *mut u8, b'x', 0x1000);
            assert_eq!(bounded_cstr(p + 0x1000 - 4, 64), "xxxx");
            VirtualFree(p as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn finds_both_cookie_checks() {
        let pc = [0x48, 0x3B, 0x0D, 1, 2, 3, 4, 0x75, 0x10, 0x48, 0xC1, 0xC1, 0x10, 0x66, 0xF7, 0xC1, 0xFF, 0xFF, 0x75, 0x01, 0xC3, 0x48, 0xC1, 0xC9, 0x10, 0xE9, 0, 0, 0, 0, 0xCC];
        assert_eq!(find_gs_check(&pc), Some(25));
        let console: Vec<u8> = [0xCC, 0x48, 0x3B, 0x0D, 0x99, 0x7E, 0x54, 0x00, 0xF2, 0x75, 0x12, 0x48, 0xC1, 0xC1, 0x10, 0x66, 0xF7, 0xC1, 0xFF, 0xFF, 0xF2, 0x75, 0x02, 0xF2, 0xC3, 0x48, 0xC1, 0xC9, 0x10, 0xE9, 0x4F, 0x06, 0, 0, 0xCC].to_vec();
        assert_eq!(find_gs_check(&console), Some(29));
        assert_eq!(find_gs_check(&[0x48; 64]), None);
    }

    #[test]
    fn monitorx_and_mwaitx_are_rewritten_at_their_first_fault() {
        use std::sync::{atomic::AtomicBool, Arc};
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE};
        let code = unsafe { VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) as usize };
        assert_ne!(code, 0);
        modules::register_mapped(Arc::new(modules::MappedModule {
            name: "wait_rewrite.exe".into(), path: "wait_rewrite.exe".into(), base: code, size: 0x1000, entry_rva: 0, is_dll: false,
            exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()), no_thread_calls: AtomicBool::new(false),
            westmere_exports: Default::default(),
            westmere_main_archive: None,
            initialized: AtomicBool::new(true), stack_reserve: 0,
        }));
        for (offset, before, after) in [
            (0x10usize, [0x0F, 0x01, 0xFA], [0x90, 0x90, 0x90]),
            (0x20usize, [0x0F, 0x01, 0xFB], [0xF3, 0x90, 0x90]),
        ] {
            unsafe {
                std::ptr::copy_nonoverlapping(before.as_ptr(), (code + offset) as *mut u8, before.len());
                let mut ctx: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT = std::mem::zeroed();
                ctx.Rip = (code + offset) as u64;
                assert_eq!(emulate_console_only(&mut ctx), -1);
                assert_eq!(ctx.Rip, (code + offset + before.len()) as u64);
                assert_eq!(std::slice::from_raw_parts((code + offset) as *const u8, before.len()), &after);
                // A second exception may already be in flight with RIP at the old instruction.
                // Retry the replacement at the same RIP instead of treating its NOPs as unknown.
                ctx.Rip = (code + offset) as u64;
                assert_eq!(emulate_console_only(&mut ctx), -1);
                assert_eq!(ctx.Rip, (code + offset) as u64);
            }
        }
        forget_rewritten_waits(code, code + 0x1000);
        modules::unregister_mapped(code);
        unsafe { VirtualFree(code as *mut c_void, 0, MEM_RELEASE) };
    }

    #[test]
    fn the_last_in_line_handler_emulates_a_real_illegal_instruction() {
        use std::sync::{atomic::AtomicBool, Arc};
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE};
        if std::is_x86_feature_detected!("movbe") {
            eprintln!("SKIPPED the_last_in_line_handler_emulates_a_real_illegal_instruction: this CPU has MOVBE");
            return;
        }
        let code = unsafe { VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) as usize };
        assert_ne!(code, 0);
        // movbe eax, [rcx]; ret
        unsafe { std::ptr::copy_nonoverlapping([0x0F, 0x38, 0xF0, 0x01, 0xC3].as_ptr(), code as *mut u8, 5) };
        modules::register_mapped(Arc::new(modules::MappedModule {
            name: "last_in_line.exe".into(), path: "last_in_line.exe".into(), base: code, size: 0x1000, entry_rva: 0, is_dll: false,
            exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()), no_thread_calls: AtomicBool::new(false),
            westmere_exports: Default::default(),
            westmere_main_archive: None,
            initialized: AtomicBool::new(true), stack_reserve: 0,
        }));
        install_illegal_instruction_last();
        let value: u32 = 0x1122_3344;
        let run: extern "win64" fn(*const u32) -> u32 = unsafe { std::mem::transmute(code) };
        assert_eq!(run(&value), 0x4433_2211);
        modules::unregister_mapped(code);
        unsafe { VirtualFree(code as *mut c_void, 0, MEM_RELEASE) };
    }

    #[test]
    fn a_lost_compare_reloads_and_preserves_an_adjacent_rewrite() {
        use std::sync::atomic::AtomicU64;
        let original = u64::from_le_bytes([0x0F, 0x01, 0xFA, 0xCC, 0x0F, 0x01, 0xFB, 0xCC]);
        let cell = AtomicU64::new(original);
        let stale = cell.load(Ordering::Acquire);
        // The other site wins after our initial load, exactly the raw PR's lost-CAS window.
        cell.store(u64::from_le_bytes([0x0F, 0x01, 0xFA, 0xCC, 0xF3, 0x90, 0x90, 0xCC]), Ordering::Release);
        assert!(replace_code_word_from(&cell, 0, &[0x0F, 0x01, 0xFA], &[0x90; 3], stale));
        assert_eq!(cell.load(Ordering::Acquire).to_le_bytes(), [0x90, 0x90, 0x90, 0xCC, 0xF3, 0x90, 0x90, 0xCC]);
    }

    #[test]
    fn concurrent_adjacent_rewrites_preserve_bytes_and_page_protection() {
        use std::sync::{Arc, Barrier};
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION,
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE,
        };
        let page = unsafe { VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize };
        assert_ne!(page, 0);
        let first = [0x0F, 0x01, 0xFA];
        let second = [0x0F, 0x01, 0xFB];
        unsafe {
            std::ptr::copy_nonoverlapping(first.as_ptr(), page as *mut u8, first.len());
            std::ptr::copy_nonoverlapping(second.as_ptr(), (page + 4) as *mut u8, second.len());
            let mut old = 0u32;
            assert_ne!(VirtualProtect(page as *const c_void, 0x1000, PAGE_EXECUTE_READ, &mut old), 0);
        }
        // Enough simultaneous callers to force the raw PR's word-CAS and page-protection windows
        // to overlap. Serialization makes every caller observe the completed adjacent update.
        const THREADS: usize = 32;
        let start = Arc::new(Barrier::new(THREADS + 1));
        let mut workers = Vec::new();
        for n in 0..THREADS {
            let start = start.clone();
            workers.push(std::thread::spawn(move || {
                start.wait();
                if n & 1 == 0 {
                    rewrite_code(page, &first, &[0x90; 3])
                } else {
                    rewrite_code(page + 4, &second, &[0xF3, 0x90, 0x90])
                }
            }));
        }
        start.wait();
        for worker in workers {
            assert!(worker.join().unwrap());
        }
        unsafe {
            assert_eq!(std::slice::from_raw_parts(page as *const u8, 3), &[0x90; 3]);
            assert_eq!(std::slice::from_raw_parts((page + 4) as *const u8, 3), &[0xF3, 0x90, 0x90]);
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            assert_ne!(VirtualQuery(page as *const c_void, &mut info, std::mem::size_of_val(&info)), 0);
            assert_eq!(info.Protect, PAGE_EXECUTE_READ, "concurrent rewrites must restore RX, not stale RWX");
            forget_rewritten_waits(page, page + 0x1000);
            VirtualFree(page as *mut c_void, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn a_rewrite_crossing_an_atomic_word_stays_emulated() {
        let mut buf = [0xCCu8; 24];
        let word = (buf.as_mut_ptr() as usize + 7) & !7;
        let at = word + 6;
        let before = [0x0F, 0x01, 0xFA];
        unsafe { std::ptr::copy_nonoverlapping(before.as_ptr(), at as *mut u8, before.len()) };
        assert!(!rewrite_code(at, &before, &[0x90; 3]));
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 3) }, &before);
    }

    /// `67 0F 01 FC`: CLZERO at EAX. rax's upper half set, and memory mapped at both the 64- and
    /// the 32-bit address: only the 32-bit one's line is zeroed.
    #[test]
    fn clzero_with_an_address_size_prefix_zeroes_at_eax() {
        use std::sync::{atomic::AtomicBool, Arc};
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE};
        let alloc = |at: usize| unsafe { VirtualAlloc(at as *const _, 0x1_0000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize };
        let low = (1..64).map(|n| alloc(n << 26)).find(|&p| p != 0).expect("a buffer below 4 GiB");
        let high = (1..256).map(|n| alloc(low + (n << 32))).find(|&p| p != 0).expect("a buffer at low + n << 32");
        let code = alloc(0);
        modules::register_mapped(Arc::new(modules::MappedModule {
            name: "clzero_a32.exe".into(), path: "clzero_a32.exe".into(), base: code, size: 0x1_0000, entry_rva: 0, is_dll: false,
            exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()), no_thread_calls: AtomicBool::new(false),
            westmere_exports: Default::default(),
            westmere_main_archive: None,
            initialized: AtomicBool::new(true), stack_reserve: 0,
        }));
        // alone, and as the first of a loop to rdx (add rax, 0x40; cmp rax, rdx; jb back to the 0F)
        for bytes in [&[0x67u8, 0x0F, 0x01, 0xFC][..], &[0x67, 0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF4]] {
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), code as *mut u8, bytes.len());
                std::ptr::write_bytes(low as *mut u8, 0xA5, 0x100);
                std::ptr::write_bytes(high as *mut u8, 0xA5, 0x100);
                let mut ctx: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT = std::mem::zeroed();
                (ctx.Rip, ctx.Rax, ctx.Rdx) = (code as u64, (high + 0x47) as u64, (high + 0x100) as u64);
                assert_eq!(emulate_console_only(&mut ctx), -1);
                assert_eq!(ctx.Rip, code as u64 + 4);
                let (l, h) = (std::slice::from_raw_parts(low as *const u8, 0x100), std::slice::from_raw_parts(high as *const u8, 0x100));
                assert!(l[0x40..0x80].iter().all(|&b| b == 0) && l[..0x40].iter().chain(&l[0x80..]).all(|&b| b == 0xA5), "the line at EAX");
                assert!(h.iter().all(|&b| b == 0xA5), "nothing at RAX");
            }
        }
        modules::unregister_mapped(code);
    }

    #[test]
    fn cmp_eflags_matches_x86_64_sub_flags() {
        // equal: ZF=1, PF=1 (0 has even parity), CF=AF=SF=OF=0; IF (0x200) preserved
        assert_eq!(cmp_eflags(0x202 | 0x891, 0x100, 0x100), 0x202 | 0x040 | 0x004);
        // 0xD0 - 0xC0 = 0x10 (1 one-bit -> PF=0): all arithmetic flags 0
        assert_eq!(cmp_eflags(0x202 | 0x8D5, 0xD0, 0xC0), 0x202);
        // unsigned borrow + AF + SF: 0x00 - 0x01 = -1 (0xFF has 8 one-bits -> PF=1)
        assert_eq!(cmp_eflags(0x202, 0, 1), 0x202 | 0x001 | 0x004 | 0x010 | 0x080);
        // signed overflow: i64::MIN - 1 = i64::MAX (0xFF -> PF=1, AF=1, OF=1, CF=0, SF=0)
        assert_eq!(cmp_eflags(0x202, 0x8000_0000_0000_0000, 1), 0x202 | 0x004 | 0x010 | 0x800);
    }

    /// A CLZERO loop patched for a CPU without CLZERO (`patch_clzero_loops`) zeroes the same
    /// lines and leaves rax, the flags and every other register as the loop does.
    #[test]
    fn a_patched_clzero_loop_zeroes_whole_lines_and_keeps_registers() {
        unsafe {
            // clzero; add rax, 0x40; cmp rax, r10; jb -12; setb cl (the flags, seen); ret
            let code = crate::stubs::alloc_code(64);
            let bytes = [0x0Fu8, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x4C, 0x39, 0xD0, 0x72, 0xF4, 0x0F, 0x92, 0xC1, 0xC3];
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), code, bytes.len());
            assert_eq!(patch_clzero_loops(code as usize, bytes.len(), "test"), 1);
            assert_eq!(*code, 0xE8, "a call in the loop's place");
            let run = |start: usize, end: usize| -> (usize, usize, usize, usize) {
                let (rax, rcx, rdi, rdx): (usize, usize, usize, usize);
                std::arch::asm!("call {f}", f = in(reg) code, inout("rax") start => rax, in("r10") end, inout("rcx") 0xAA00usize => rcx, inout("rdi") 0x1111usize => rdi, inout("rdx") 0x2222usize => rdx);
                (rax, rcx, rdi, rdx)
            };
            #[repr(align(64))]
            struct Lines([u8; 64 * 6]);
            let mut m = Lines([0xEE; 64 * 6]);
            let base = m.0.as_mut_ptr() as usize;
            // from the middle of line 1 to the middle of line 3: two passes (rax reaches the end
            // after the second), the lines 1 and 2 whole
            let (rax, rcx, rdi, rdx) = run(base + 64 + 8, base + 64 * 3 + 8);
            assert_eq!(rax, base + 64 * 3 + 8);
            assert_eq!(rcx, 0xAA00, "rcx is the caller's but for cl: rax is not below the end");
            assert_eq!((rdi, rdx), (0x1111, 0x2222), "no other register changes");
            assert!(m.0[..64].iter().all(|&b| b == 0xEE) && m.0[64..64 * 3].iter().all(|&b| b == 0) && m.0[64 * 3..].iter().all(|&b| b == 0xEE));
            // end at or before the start: one line, as the loop's first pass
            m.0.fill(0xEE);
            let (rax, _, _, _) = run(base + 64 * 2, base + 64);
            assert_eq!(rax, base + 64 * 3);
            assert!(m.0[..64 * 2].iter().all(|&b| b == 0xEE) && m.0[64 * 2..64 * 3].iter().all(|&b| b == 0) && m.0[64 * 3..].iter().all(|&b| b == 0xEE));
        }
    }

    #[test]
    fn clzero_loop_aligns_updates_flags_and_falls_back_when_end_le_start() {
        use std::sync::{atomic::AtomicBool, Arc};
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        let alloc = || unsafe { VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize };
        let (buf, code) = (alloc(), alloc());
        assert_ne!(buf, 0);
        assert_ne!(code, 0);
        modules::register_mapped(Arc::new(modules::MappedModule {
            name: "clzero_loop_test.exe".into(), path: "clzero_loop_test.exe".into(), base: code, size: 0x1000, entry_rva: 0, is_dll: false,
            exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()), no_thread_calls: AtomicBool::new(false),
            westmere_exports: Default::default(),
            westmere_main_archive: None,
            initialized: AtomicBool::new(true), stack_reserve: 0,
        }));
        // clzero; add rax, 0x40; cmp rax, rdx; jb -12
        let loop_bytes: [u8; 12] = [0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF4];
        unsafe {
            std::ptr::copy_nonoverlapping(loop_bytes.as_ptr(), code as *mut u8, loop_bytes.len());

            // 1) Aligned exact multiple: [0x40..0x100), Rax -> 0x100, ZF=1, CF=0
            std::ptr::write_bytes(buf as *mut u8, 0xA5, 0x140);
            let mut ctx: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT = std::mem::zeroed();
            (ctx.Rip, ctx.Rax, ctx.Rdx, ctx.EFlags) = (code as u64, (buf + 0x40) as u64, (buf + 0x100) as u64, 0x202 | 0x001);
            assert_eq!(emulate_console_only(&mut ctx), -1);
            assert_eq!(ctx.Rip, code as u64 + 12);
            assert_eq!(ctx.Rax, (buf + 0x100) as u64);
            assert_eq!(ctx.EFlags, 0x202 | 0x040 | 0x004);
            let s = std::slice::from_raw_parts(buf as *const u8, 0x140);
            assert!(s[..0x40].iter().all(|&b| b == 0xA5));
            assert!(s[0x40..0x100].iter().all(|&b| b == 0));
            assert!(s[0x100..0x140].iter().all(|&b| b == 0xA5));

            // 2) Unaligned start + non-64B-multiple length: start = +0x50, end = +0xC0 -> 2 cache lines [0x40..0xC0), Rax -> +0xD0, ZF=0, CF=0
            std::ptr::write_bytes(buf as *mut u8, 0xA5, 0x140);
            ctx = std::mem::zeroed();
            (ctx.Rip, ctx.Rax, ctx.Rdx, ctx.EFlags) = (code as u64, (buf + 0x50) as u64, (buf + 0xC0) as u64, 0x202 | 0x041);
            assert_eq!(emulate_console_only(&mut ctx), -1);
            assert_eq!(ctx.Rip, code as u64 + 12);
            assert_eq!(ctx.Rax, (buf + 0xD0) as u64);
            assert_eq!(ctx.EFlags, 0x202);
            let s = std::slice::from_raw_parts(buf as *const u8, 0x140);
            assert!(s[..0x40].iter().all(|&b| b == 0xA5));
            assert!(s[0x40..0xC0].iter().all(|&b| b == 0));
            assert!(s[0xC0..0x140].iter().all(|&b| b == 0xA5));

            // 3) end <= start: executes the single first clzero line [0x40..0x80) and steps only 3 bytes so add/cmp/jb runs natively
            for end in [buf + 0x40, buf] {
                std::ptr::write_bytes(buf as *mut u8, 0xA5, 0x140);
                ctx = std::mem::zeroed();
                (ctx.Rip, ctx.Rax, ctx.Rdx, ctx.EFlags) = (code as u64, (buf + 0x53) as u64, end as u64, 0x202);
                assert_eq!(emulate_console_only(&mut ctx), -1);
                assert_eq!(ctx.Rip, code as u64 + 3);
                assert_eq!(ctx.Rax, (buf + 0x53) as u64);
                let s = std::slice::from_raw_parts(buf as *const u8, 0x140);
                assert!(s[..0x40].iter().all(|&b| b == 0xA5));
                assert!(s[0x40..0x80].iter().all(|&b| b == 0));
                assert!(s[0x80..0x140].iter().all(|&b| b == 0xA5));
            }
        }
        modules::unregister_mapped(code);
        unsafe {
            VirtualFree(buf as *mut _, 0, MEM_RELEASE);
            VirtualFree(code as *mut _, 0, MEM_RELEASE);
        }
    }

    /// The code bytes of an instruction that raised an exception: its own page without asking,
    /// the next page only as far as it is there – and an instruction that ends its page, with
    /// nothing mapped after it, is still emulated.
    #[test]
    fn code_bytes_on_the_instructions_page_are_not_asked_about() {
        use std::sync::{atomic::AtomicBool, Arc};
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
        unsafe {
            let code = VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            let buf = VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize;
            assert!(code != 0 && buf != 0);
            // 16 bytes or more left on the page; fewer, with the next page there
            assert_eq!(code_bytes_at(code + 0x100, 16), 16);
            assert_eq!(code_bytes_at(code + 0xFF0, 16), 16);
            assert_eq!(code_bytes_at(code + 0xFFD, 16), 16);
            // … and with the next page not there: what is left of this one
            assert_ne!(VirtualFree((code + 0x1000) as *mut _, 0x1000, MEM_DECOMMIT), 0);
            assert_eq!(code_bytes_at(code + 0xFFD, 16), 3);
            assert_eq!(code_bytes_at(code + 0xFFF, 16), 1);
            assert_eq!(code_bytes_at(code + 0x800, 16), 16);

            // clzero in the last three bytes of the page
            modules::register_mapped(Arc::new(modules::MappedModule {
                name: "page_end.exe".into(), path: "page_end.exe".into(), base: code, size: 0x2000, entry_rva: 0, is_dll: false,
                exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()), no_thread_calls: AtomicBool::new(false),
                westmere_exports: Default::default(),
                westmere_main_archive: None,
                initialized: AtomicBool::new(true), stack_reserve: 0,
            }));
            std::ptr::copy_nonoverlapping([0x0Fu8, 0x01, 0xFC].as_ptr(), (code + 0xFFD) as *mut u8, 3);
            std::ptr::write_bytes(buf as *mut u8, 0xA5, 0x100);
            let mut ctx: windows_sys::Win32::System::Diagnostics::Debug::CONTEXT = std::mem::zeroed();
            (ctx.Rip, ctx.Rax) = ((code + 0xFFD) as u64, (buf + 0x47) as u64);
            assert_eq!(emulate_console_only(&mut ctx), -1);
            assert_eq!(ctx.Rip as usize, code + 0x1000);
            let b = std::slice::from_raw_parts(buf as *const u8, 0x100);
            assert!(b[0x40..0x80].iter().all(|&x| x == 0) && b[..0x40].iter().chain(&b[0x80..]).all(|&x| x == 0xA5));
            modules::unregister_mapped(code);
            VirtualFree(code as *mut _, 0, MEM_RELEASE);
            VirtualFree(buf as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn clwb_single_step_keeps_code_and_normal_faults_still_patch() {
        use std::sync::{atomic::AtomicBool, Arc};
        use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
        use windows_sys::Win32::System::Memory::{
            VirtualAlloc, VirtualFree, VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION,
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE,
        };
        struct Code(usize);
        impl Drop for Code {
            fn drop(&mut self) {
                modules::unregister_mapped(self.0);
                unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE); }
            }
        }
        // Ordinary CLWBs only: no recognized loop or local batching is involved.
        for instruction in [
            &[0x66, 0x0F, 0xAE, 0x30][..],                  // [rax]
            &[0x66, 0x0F, 0xAE, 0x74, 0x24, 0x08][..],     // [rsp+8]
            &[0x66, 0x41, 0x0F, 0xAE, 0x30][..],           // [r8]
        ] {
            for flags in [0x302, 0x202] { // TF on, then the normal hot-patching control
                unsafe {
                    let code = Code(VirtualAlloc(std::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize);
                    assert_ne!(code.0, 0);
                    let mut original = [0xCCu8; 16];
                    original[..instruction.len()].copy_from_slice(instruction);
                    std::ptr::copy_nonoverlapping(original.as_ptr(), code.0 as *mut u8, original.len());
                    let mut old = 0;
                    assert_ne!(VirtualProtect(code.0 as *const _, 0x1000, PAGE_EXECUTE_READ, &mut old), 0);
                    modules::register_mapped(Arc::new(modules::MappedModule {
                        name: "clwb_single_step.exe".into(), path: "clwb_single_step.exe".into(),
                        base: code.0, size: 0x1000, entry_rva: 0, is_dll: false,
                        exports: Default::default(), tls_callbacks: Mutex::new(Vec::new()),
                        westmere_exports: Default::default(),
                        westmere_main_archive: None,
                        no_thread_calls: AtomicBool::new(false), initialized: AtomicBool::new(true), stack_reserve: 0,
                    }));
                    let mut ctx: CONTEXT = std::mem::zeroed();
                    (ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.R8, ctx.Rsp, ctx.EFlags) = (0x1234, 0x2345, 0x3456, 0x4567, 0x5678, flags);
                    for _ in 0..if flags & 0x100 != 0 { 2 } else { 1 } {
                        ctx.Rip = code.0 as u64;
                        assert_eq!(emulate_console_only(&mut ctx), -1);
                        assert_eq!(ctx.Rip, (code.0 + instruction.len()) as u64);
                        assert_eq!((ctx.Rax, ctx.Rcx, ctx.Rdx, ctx.R8, ctx.Rsp, ctx.EFlags), (0x1234, 0x2345, 0x3456, 0x4567, 0x5678, flags));
                        let actual = std::slice::from_raw_parts(code.0 as *const u8, original.len());
                        if flags & 0x100 != 0 {
                            assert_eq!(actual, original, "TF must not replace one CLWB with several instructions on a later visit");
                        } else {
                            assert!(actual[..instruction.len()].iter().all(|&b| b == 0x90), "retain normal hot-patching");
                            assert_eq!(actual[instruction.len()..], original[instruction.len()..]);
                        }
                        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                        assert_ne!(VirtualQuery(code.0 as *const _, &mut m, std::mem::size_of_val(&m)), 0);
                        assert_eq!(m.Protect, PAGE_EXECUTE_READ);
                    }
                }
            }
        }
    }

}

#[path = "westmere_runtime.rs"] mod westmere_runtime;
static WESTMERE_REGISTRY: std::sync::OnceLock<westmere_runtime::Registry> = std::sync::OnceLock::new();
pub(crate) fn westmere_review_registry() -> Option<&'static westmere_runtime::Registry> {
    WESTMERE_REGISTRY.get()
}
pub(crate) fn westmere_initialize() {
    if std::is_x86_feature_detected!("avx2") {return;}
    let Some(dir)=std::env::var_os("XCL_WESTMERE_REGISTRY_DIR") else {return;};
    match westmere_runtime::Registry::load(std::path::Path::new(&dir)) {
        Ok(r)=>{let n=r.len();if WESTMERE_REGISTRY.set(r).is_ok(){crate::xlog_info!("WESTMERE_REGISTRY: {n} observed encodings loaded; bounded memory, masked loads and basic SSE arithmetic active");}},
        Err(e)=>crate::xlog_warn!("WESTMERE_REGISTRY disabled: {e}"),
    }
}
