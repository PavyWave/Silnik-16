//! The engine in VODKA's loader. XCL mapped the title itself and ran the engine's steps while
//! the image was still its own writable copy; under VODKA the Windows loader maps it, VODKA
//! binds it and places its detours, and only then (before any title code runs) does
//! [`install`] run the same steps in XCL's order on the mapped image, made writable for them
//! and given back its own protections after:
//!
//! 1. the TLS-prefix and direct-call routes (`XCL_WESTMERE_PREFIX_REVIEW`, `…_CALL_REVIEW`),
//! 2. hot regions (`XCL_WESTMERE_HOT_REGIONS`; DLLs: `XCL_WESTMERE_MODULE_HOT_REGIONS`),
//! 3. BMI stubs (`XCL_WESTMERE_BMI_STUBS`) and in-place stores (`XCL_WESTMERE_INPLACE_STORES`),
//! 4. the module list the exception handlers ask, then the selective bitcount patch,
//! 5. the illegal-instruction front (`XCL_WESTMERE_UD_FIRST`, `XCL_WESTMERE_FAST_UD`).
//!
//! Each step compares the bytes it replaces with the file's and leaves alone what differs, so
//! a function VODKA detoured (or an instruction it aimed elsewhere) keeps VODKA's code.

use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use crate::modules::{self, MappedModule};
use crate::pe::{Layout, OwnedExports, Pe};

/// A title image as VODKA mapped it.
pub struct Image<'a> {
    /// The original file (its bytes are what the reviews were made of and hashed).
    pub file: &'a Path,
    /// The name the title knows it by, e.g. `game_scarlett_master.exe`.
    pub name: &'a str,
    pub base: usize,
    pub size: usize,
    pub is_main: bool,
}

/// Whether the host lacks what the title's instructions need (the engine does nothing on an
/// AVX2 processor; hosts with AVX but no AVX2, like Ivy Bridge, still need it).
pub fn needed() -> bool {
    !std::is_x86_feature_detected!("avx2")
}

/// Before VODKA allocates anything: the address space above the title's preferred base that the
/// engine's stubs must reach with rel32 (and the preferred range itself, given back by
/// [`before_map`]).
pub fn reserve(exe: &Path) {
    if needed() {
        crate::westmere_dispatch::reserve_arena_space(exe);
    }
}

/// The copy of the title VODKA hands to the Windows loader, asked to stay at its preferred base:
/// `IMAGE_DLLCHARACTERISTICS_DYNAMIC_BASE` cleared, so the loader does not move it (it still
/// relocates it if something holds that range). The engine's reviews were made of the image there,
/// its stubs are reserved within rel32 reach of it, and its byte checks compare the file's bytes.
pub fn keep_preferred_base(bytes: &mut [u8]) -> bool {
    const DYNAMIC_BASE: u16 = 0x40;
    if !needed() { return false; }
    let Some(nt) = bytes.get(0x3c..0x40).map(|b| u32::from_le_bytes(b.try_into().unwrap()) as usize) else { return false };
    if bytes.get(nt..nt + 4) != Some(b"PE\0\0") || bytes.get(nt + 24..nt + 26) != Some(&[0x0b, 0x02]) { return false; }
    let at = nt + 24 + 70;
    let Some(field) = bytes.get_mut(at..at + 2) else { return false };
    let flags = u16::from_le_bytes([field[0], field[1]]);
    field.copy_from_slice(&(flags & !DYNAMIC_BASE).to_le_bytes());
    flags & DYNAMIC_BASE != 0
}

/// Right before the loader maps the title at its preferred base: the range [`reserve`] kept.
pub fn before_map(exe: &Path) {
    if let Some((base, end)) = preferred_span(exe) {
        crate::westmere_dispatch::release_image_space(base, end - base);
    }
}

fn preferred_span(exe: &Path) -> Option<(usize, usize)> {
    use std::io::Read;
    let mut head = [0u8; 4096];
    let n = std::fs::File::open(exe).and_then(|mut f| f.read(&mut head)).ok()?;
    let head = &head[..n];
    let nt = u32::from_le_bytes(head.get(0x3c..0x40)?.try_into().ok()?) as usize;
    if head.get(nt..nt + 4)? != b"PE\0\0" { return None; }
    let optional = nt + 24;
    if head.get(optional..optional + 2)? != [0x0b, 0x02] { return None; }
    let base = u64::from_le_bytes(head.get(optional + 24..optional + 32)?.try_into().ok()?) as usize;
    let size = u32::from_le_bytes(head.get(optional + 56..optional + 60)?.try_into().ok()?) as usize;
    Some((base, base + size))
}

/// The image's pages made writable for `f`, and each range given back the protection it had.
pub(crate) unsafe fn writable<R>(base: usize, size: usize, f: impl FnOnce(&mut [u8]) -> R) -> Result<R, String> {
    use windows_sys::Win32::System::Memory::{VirtualProtect, VirtualQuery, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READWRITE};
    let mut ranges = Vec::new();
    let mut at = base;
    while at < base + size {
        let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(at as *const _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
            return Err(format!("VirtualQuery at {at:#x} failed"));
        }
        let end = (info.BaseAddress as usize + info.RegionSize).min(base + size);
        ranges.push((at, end - at, info.Protect));
        at = end;
    }
    for &(at, len, _) in &ranges {
        let mut old = 0;
        if VirtualProtect(at as *const _, len, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
            return Err(format!("VirtualProtect {at:#x}+{len:#x} failed"));
        }
    }
    let result = f(std::slice::from_raw_parts_mut(base as *mut u8, size));
    for &(at, len, protect) in &ranges {
        let mut old = 0;
        VirtualProtect(at as *const _, len, protect, &mut old);
    }
    windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache(
        windows_sys::Win32::System::Threading::GetCurrentProcess(), base as *const _, size);
    Ok(result)
}

static INSTALLED: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The engine's steps on one mapped image (once per image name). An error is one the title
/// cannot run past (a review that names this image but cannot be applied).
///
/// # Safety
/// `base..base + size` is the mapped image, and no title code runs while this does.
pub unsafe fn install(image: &Image<'_>) -> Result<(), String> {
    if !needed() {
        return Ok(());
    }
    {
        let mut done = INSTALLED.lock().unwrap();
        if done.iter().any(|n| n.eq_ignore_ascii_case(image.name)) { return Ok(()); }
        done.push(image.name.to_string());
    }
    crate::eh::westmere_initialize();
    let file = std::fs::read(image.file).map_err(|e| format!("{}: {e}", image.file.display()))?;
    let pe = Pe::parse(&file, Layout::File).map_err(|e| format!("{}: {e}", image.file.display()))?;
    if pe.size_of_image as usize != image.size {
        return Err(format!("{}: mapped size {:#x} is not the file's {:#x}", image.name, image.size, pe.size_of_image));
    }
    let name = image.name.to_ascii_lowercase();
    let (archive, counts) = writable(image.base, image.size, |mapped| -> Result<_, String> {
        let archive = crate::westmere_dispatch::prepare_module_direct_calls(&pe, image.file, mapped, image.is_main)?;
        let mut counts = (0usize, 0usize, 0usize);
        if image.is_main {
            counts.0 = crate::westmere_dispatch::install_hot_regions(&pe, &name, mapped)?;
            counts.1 = crate::westmere_dispatch::install_bmi_stubs(&pe, &name, mapped)?;
        } else {
            counts.0 = crate::westmere_dispatch::install_module_hot_regions(&pe, &name, mapped);
        }
        counts.2 = crate::westmere_dispatch::install_inplace_stores(&pe, &name, mapped);
        Ok((archive, counts))
    })??;
    let exports = OwnedExports::from_pe(&pe).unwrap_or_default();
    let westmere_exports = {
        let mapped = std::slice::from_raw_parts(image.base as *const u8, image.size);
        crate::westmere_aot::prepare(&pe, &file, mapped, &exports, &name)
    };
    let module = Arc::new(MappedModule {
        name: name.clone(),
        path: PathBuf::from(image.file),
        base: image.base,
        size: image.size,
        entry_rva: pe.entry_rva,
        is_dll: !image.is_main,
        exports,
        westmere_exports,
        westmere_main_archive: archive,
        tls_callbacks: Mutex::new(Vec::new()),
        no_thread_calls: AtomicBool::new(false),
        initialized: AtomicBool::new(true),
        stack_reserve: pe.stack_reserve,
    });
    modules::register_mapped(module.clone());
    if image.is_main {
        modules::set_main(module);
    }
    for s in pe.sections.iter().filter(|s| s.characteristics & 0x2000_0000 != 0) {
        let len = (s.mapped_size() as usize).min(image.size.saturating_sub(s.va as usize));
        let at = image.base + s.va as usize;
        writable(at, len, |_| crate::eh::patch_selective_bitcount(image.base, at, len, &name))?;
    }
    tracing::info!(target: "westmere", image = %name, base = format_args!("{:#x}", image.base),
        hot_regions = counts.0, bmi_stubs = counts.1, inplace_stores = counts.2, "Westmere engine installed");
    Ok(())
}

/// After the images: the illegal-instruction front, before the title's first instruction.
pub fn start() {
    if needed() {
        crate::eh::install_illegal_instruction_first();
        crate::eh::install_illegal_instruction_last();
        // `XCL_WESTMERE_BLOCKS=functions`: the persisted functions translated, their entries
        // jumped to, before the title runs.
        crate::westmere_block::preload();
        // `XCL_THREAD_DUMP_AT=<seconds>[,<seconds>...]` (diagnosis): every thread's place and
        // calls in the log at those times after the engine starts (a hang before the first frame).
        if let Ok(at) = std::env::var("XCL_THREAD_DUMP_AT") {
            let mut times: Vec<u64> = at.split(',').filter_map(|t| t.trim().parse().ok()).collect();
            times.sort_unstable();
            let _ = std::thread::Builder::new().name("westmere-thread-dump".into()).spawn(move || {
                let start = std::time::Instant::now();
                for t in times {
                    if let Some(wait) = std::time::Duration::from_secs(t).checked_sub(start.elapsed()) {
                        std::thread::sleep(wait);
                    }
                    crate::xlog_info!("THREAD_DUMP at {t} s");
                    crate::eh::dump_threads();
                    crate::log::flush();
                }
            });
        }
        // `XCL_CPU_SAMPLE=<interval ms>,<report s>`: where the process spends its CPU time (as in XCL)
        if let Ok(spec) = std::env::var("XCL_CPU_SAMPLE") {
            crate::eh::cpu_sample::start(&spec);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prepared_copy_keeps_its_preferred_base_and_nothing_else_changes() {
        let mut head = vec![0u8; 0x200];
        head[..2].copy_from_slice(b"MZ");
        head[0x3c] = 0x80;
        head[0x80..0x84].copy_from_slice(b"PE\0\0");
        head[0x98..0x9a].copy_from_slice(&[0x0b, 0x02]);
        let at = 0x80 + 24 + 70;
        head[at..at + 2].copy_from_slice(&0x8160u16.to_le_bytes()); // NX, DYNAMIC_BASE, HIGH_ENTROPY, TS-aware
        let before = head.clone();
        assert_eq!(keep_preferred_base(&mut head), needed());
        if needed() {
            assert_eq!(u16::from_le_bytes([head[at], head[at + 1]]), 0x8120);
            assert!(head.iter().zip(&before).enumerate().all(|(i, (a, b))| a == b || i == at));
            // already fixed: no change, reported as such
            assert!(!keep_preferred_base(&mut head));
        }
        // not a PE32+ image: untouched
        let mut other = before.clone();
        other[0x98] = 0x0b; other[0x99] = 0x01;
        let copy = other.clone();
        assert!(!keep_preferred_base(&mut other));
        assert_eq!(other, copy);
    }
}
