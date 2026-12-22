
//! Bit-count compatibility for byte-verified guest instruction sites.
//!
//! Without LZCNT/BMI1, `F3 0F BD` and `F3 0F BC` run silently as BSR and BSF. Measured on the
//! X5675 host (logs/bitcount-census/westmere-bsf-flags.json): BSR returns the bit index instead
//! of the leading-zero count, both preserve the incoming CF and set ZF from the input, and a
//! zero input leaves the destination unchanged. The site table is generated from a read-only
//! census of the title image (tests/block-dispatch/census-bitcount-aliases.py):
//! `XCL_SELECTIVE_BITCOUNT=1` patches every LZCNT and every TZCNT whose CF/ZF are consumed;
//! `XCL_SELECTIVE_BITCOUNT=all` also patches TZCNT sites that differ only for a zero input.
//! Each site is replaced by UD2 (same length, following bytes untouched) and emulated in the VEH.
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, FlushInstructionCache};
use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_EXECUTE_READWRITE};
use windows_sys::Win32::System::Threading::GetCurrentProcess;
struct Site { rva: usize, original: &'static [u8], width: u8, dst: usize, src: usize, trailing: bool }
const MEMORY_SOURCE: usize = 16;
include!("selective_bitcount_sites.rs");
static BASE: AtomicUsize = AtomicUsize::new(0);
static ENTRIES: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode { Off, Critical, All }

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("XCL_SELECTIVE_BITCOUNT").as_deref() {
        Ok("1") => Mode::Critical,
        Ok("all") => Mode::All,
        _ => Mode::Off,
    })
}

/// Sorted active site list for the configured mode.
fn active() -> &'static [&'static Site] {
    static ACTIVE: OnceLock<Vec<&'static Site>> = OnceLock::new();
    ACTIVE.get_or_init(|| select(mode()))
}

fn select(mode: Mode) -> Vec<&'static Site> {
    let mut sites: Vec<&'static Site> = match mode {
        Mode::Off => Vec::new(),
        Mode::Critical => SITES.iter().collect(),
        Mode::All => SITES.iter().chain(ZERO_INPUT_SITES.iter()).collect(),
    };
    sites.sort_unstable_by_key(|s| s.rva);
    sites
}

/// Guest ranges a loader rewrite may change (UD2 is two bytes). Uses the configured mode, or the
/// critical set when the variable is unset so offline placement checks stay conservative.
pub(crate) fn rewrite_ranges() -> impl Iterator<Item = std::ops::Range<usize>> {
    let sites: &[&Site] = active();
    let fallback = if sites.is_empty() { SITES } else { &[] };
    sites.iter().map(|s| s.rva..s.rva + 2).chain(fallback.iter().map(|s| s.rva..s.rva + 2))
}

pub unsafe fn patch_image_section(base: usize, at: usize, len: usize, image: &str) {
    if !image.eq_ignore_ascii_case("game_scarlett_master.exe") || mode() == Mode::Off { return; }
    if std::is_x86_feature_detected!("lzcnt") && std::is_x86_feature_detected!("bmi1") { return; }
    let end_of_section = at.saturating_add(len);
    let sites: Vec<&Site> = active().iter().copied()
        .filter(|s| base.checked_add(s.rva).is_some_and(|a| a >= at && a + s.original.len() <= end_of_section))
        // A hot region's stub computes these sites natively; its guest bytes are a jump and INT3.
        .filter(|s| !crate::westmere_dispatch::hot_region_covers(s.rva, s.original.len()))
        .collect();
    let (Some(first), Some(last)) = (sites.first(), sites.last()) else { return; };
    let first = base + first.rva;
    let end = base + last.rva + last.original.len();
    // All or nothing: a single mismatch means a different image; patch none.
    for s in &sites {
        if std::slice::from_raw_parts((base + s.rva) as *const u8, s.original.len()) != s.original {
            crate::xlog_error!("SELECTIVE_BITCOUNT: byte mismatch at RVA {:#x}; no sites patched (table built for title {TITLE_SHA256})", s.rva);
            return;
        }
    }
    let mut old = 0u32;
    if VirtualProtect(first as *const std::ffi::c_void, end - first, PAGE_EXECUTE_READWRITE, &mut old) == 0 {
        crate::xlog_error!("SELECTIVE_BITCOUNT: VirtualProtect failed; no sites patched"); return;
    }
    for s in &sites {
        // UD2 makes otherwise silently incompatible instructions enter the existing VEH.
        // Keep instruction length and all following bytes unchanged.
        let site = (base + s.rva) as *mut u8;
        crate::westmere_block::record_patched_original(base + s.rva, s.original);
        std::ptr::copy_nonoverlapping([0x0f_u8, 0x0b].as_ptr(), site, 2);
    }
    let mut unused = 0;
    if VirtualProtect(first as *const std::ffi::c_void, end - first, old, &mut unused) == 0 {
        crate::xlog_error!("SELECTIVE_BITCOUNT: could not restore section protection");
    }
    FlushInstructionCache(GetCurrentProcess(), first as *const std::ffi::c_void, end - first);
    BASE.store(base, Ordering::Release);
    crate::xlog_info!("SELECTIVE_BITCOUNT: {} bit-count instructions patched (mode {:?})", sites.len(), mode());
}

fn count(x: u64, w: u8, trailing: bool) -> (u64, bool) {
    let x = match w {16 => x & 0xffff, 32 => x & 0xffff_ffff, _ => x};
    let result = if trailing {x.trailing_zeros().min(w as u32)} else {x.leading_zeros() - (64-w as u32)};
    (result as u64, x == 0)
}

pub fn emulate(ctx: &mut CONTEXT, code: &[u8]) -> bool {
    if !code.starts_with(&[0x0f,0x0b]) { return false; }
    let base = BASE.load(Ordering::Acquire);
    if base == 0 { return false; }
    let Some(rva) = (ctx.Rip as usize).checked_sub(base) else { return false; };
    let sites = active();
    let Ok(index) = sites.binary_search_by_key(&rva, |s| s.rva) else { return false; };
    let s = sites[index];
    if code.get(2..s.original.len()) != Some(&s.original[2..]) { return false; }
    let entries = ENTRIES.fetch_add(1, Ordering::Relaxed) + 1;
    if entries.is_power_of_two() && entries >= 1024 {
        // Hot-site sampling for later native translation of frequently executed sites.
        crate::xlog_info!("SELECTIVE_BITCOUNT_ENTRIES: {entries}, last rva={rva:#x}");
    }
    if s.src == MEMORY_SOURCE {
        let handled = super::westmere_runtime::emulate_memory_bitcount(ctx, s.original);
        static SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if handled && !SEEN.swap(true, Ordering::Relaxed) {
            crate::xlog_info!("SELECTIVE_BITCOUNT_EXEC: rva={rva:#x} memory source");
        }
        return handled;
    }
    let regs = [ctx.Rax,ctx.Rcx,ctx.Rdx,ctx.Rbx,ctx.Rsp,ctx.Rbp,ctx.Rsi,ctx.Rdi,ctx.R8,ctx.R9,ctx.R10,ctx.R11,ctx.R12,ctx.R13,ctx.R14,ctx.R15];
    let (result, zero_input) = count(regs[s.src],s.width,s.trailing);
    static TRACE: AtomicUsize = AtomicUsize::new(0);
    static SLOT_TRACE: AtomicUsize = AtomicUsize::new(0);
    static SITE_TRACE: AtomicUsize = AtomicUsize::new(0);
    let site_bit = match s.rva { 0x1886e => 1, 0x188f8 => 2, 0x1895b => 4, 0x2158600 => 8, 0x2158672 => 16, _ => 0 };
    if TRACE.fetch_add(1, Ordering::Relaxed) < 16
        || (s.rva == 0x7bd6 && SLOT_TRACE.fetch_add(1, Ordering::Relaxed) == 0)
        || (site_bit != 0 && SITE_TRACE.fetch_or(site_bit, Ordering::Relaxed) & site_bit == 0) {
        crate::xlog_info!("SELECTIVE_BITCOUNT_EXEC: rva={:#x} input={:#x} width={} result={}", rva, regs[s.src], s.width, result);
    }
    let value = if s.width == 16 {(regs[s.dst] & !0xffff) | result} else {result};
    match s.dst {
        0=>ctx.Rax=value,1=>ctx.Rcx=value,2=>ctx.Rdx=value,3=>ctx.Rbx=value,
        4=>ctx.Rsp=value,5=>ctx.Rbp=value,6=>ctx.Rsi=value,7=>ctx.Rdi=value,
        8=>ctx.R8=value,9=>ctx.R9=value,10=>ctx.R10=value,11=>ctx.R11=value,
        12=>ctx.R12=value,13=>ctx.R13=value,14=>ctx.R14=value,15=>ctx.R15=value,_=>return false,
    }
    // CF indicates zero input; ZF indicates zero output. Undefined flags are preserved.
    ctx.EFlags = (ctx.EFlags & !0x41) | (zero_input as u32) | ((result == 0) as u32 * 0x40);
    ctx.Rip += s.original.len() as u64;
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Decode each table entry from its bytes without the generator's disassembler.
    fn decode(bytes: &[u8]) -> (u8, usize, usize, bool) {
        let (rex, at) = match bytes[1] { r @ 0x40..=0x4f => (r, 2), _ => (0, 1) };
        assert_eq!(bytes[0], 0xf3);
        assert_eq!(bytes[at], 0x0f);
        let trailing = match bytes[at + 1] { 0xbc => true, 0xbd => false, b => panic!("opcode {b:#x}") };
        let modrm = bytes[at + 2];
        let width = if rex & 8 != 0 { 64 } else { 32 };
        let dst = usize::from((modrm >> 3) & 7 | ((rex & 4) << 1));
        let src = if modrm >> 6 == 3 { usize::from(modrm & 7 | ((rex & 1) << 3)) } else { MEMORY_SOURCE };
        (width, dst, src, trailing)
    }

    #[test]
    fn generated_tables_decode_independently() {
        for s in SITES.iter().chain(ZERO_INPUT_SITES) {
            assert_eq!(decode(s.original), (s.width, s.dst, s.src, s.trailing), "rva {:#x}", s.rva);
            if s.src != MEMORY_SOURCE {
                assert_eq!(s.original.len(), if s.original[1] & 0xf0 == 0x40 { 5 } else { 4 }, "rva {:#x}", s.rva);
            }
        }
    }

    #[test]
    fn tables_are_sorted_disjoint_and_cover_hand_verified_sites() {
        for set in [select(Mode::Critical), select(Mode::All)] {
            for pair in set.windows(2) {
                assert!(pair[0].rva + pair[0].original.len() <= pair[1].rva, "overlap at {:#x}", pair[1].rva);
            }
        }
        // Sites found one by one in native runs before the census; each has an owned fixture.
        for rva in [0x7bd6, 0x1886e, 0x188f8, 0x1895b, 0x69e14, 0x69ea6, 0x69f2e, 0x6a029, 0x1f677b4,
            0x2158600, 0x2158672, 0x21591a4, 0x2477ac8, 0x248f1b1, 0x248f542, 0x5238786, 0x555b257, 0x555b273] {
            assert!(SITES.iter().any(|s| s.rva == rva), "missing {rva:#x}");
        }
        assert!(SITES.iter().all(|s| !ZERO_INPUT_SITES.iter().any(|z| z.rva == s.rva)));
        assert_eq!(select(Mode::Off).len(), 0);
    }

    #[test]
    fn count_matches_architectural_definition() {
        // LZCNT/TZCNT per the Intel SDM, written out independently of count().
        let cases: &[(u64, u8, bool, u64, bool)] = &[
            (0, 32, false, 32, true), (0, 64, false, 64, true), (1, 32, false, 31, false),
            (1, 64, false, 63, false), (0x101, 64, false, 55, false), (0x8000_0000, 32, false, 0, false),
            (0xffff_ffff_0000_0000, 32, false, 32, true), (0, 32, true, 32, true), (0, 64, true, 64, true),
            (1, 32, true, 0, false), (0x100, 32, true, 8, false), (0x1_0000_0000, 32, true, 32, true),
            (0x1_0000_0000, 64, true, 32, false), (0x8000_0000_0000_0000, 64, true, 63, false),
        ];
        for &(x, w, t, r, z) in cases {
            assert_eq!(count(x, w, t), (r, z), "x={x:#x} w={w} trailing={t}");
        }
    }
}
