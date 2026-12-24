//! Guest blocks translated at run time (`XCL_WESTMERE_BLOCKS=1`).
//!
//! The hot regions (`westmere_hot_region`) are stand-ins a census proved safe to patch into the
//! guest image ahead of time; much of the title's vector code cannot be patched (runs shorter
//! than a jump, interior entries, loops with calls, leaves without an unwind entry). A block is
//! the same translation without the patch: at an illegal instruction the emulator would run one
//! instruction for, the run of guest instructions from there is decoded, translated with the
//! hot regions' own emitter (`region::items`, `region::emit`: copies, VEX lowered to SSE with the
//! upper-YMM bank, BMI and LZCNT/TZCNT forms, direct branches re-aimed) into a cache near the
//! image, and the thread continues in the block. Guest code is never changed: anything that
//! enters the guest instructions another way runs them as before, and every block exit is a
//! jump to a guest address. A loop whose body lies in the block runs there without trapping.
//!
//! A block ends before the first instruction it cannot translate exactly, a call, an indirect
//! branch, an instruction that writes RSP, an unconditional jump (the block's exit), at the end
//! of the function, or at a hot region. RSP never moves inside a block, so it unwinds as the
//! guest function does at the block's first instruction: a chained function-table entry for
//! code past the guest prologue (blocks never start in a prologue) gets the guest function's
//! unwind codes, its chained entries' included, as one UNWIND_INFO whose prologue is empty (every
//! code applies, as at any guest instruction past the prologue); a leaf gets no codes. A leaf
//! block may end in the leaf's RET. The infos name no guest RVA, so each chunk's growable
//! function table covers the chunk alone.
//!
//! Exceptions: a fault at one of a block's exact-state points (each instruction's start, a
//! lowered form's guest memory accesses, the #UD a lowered form raises for what it leaves to the
//! emulator) is shown at the guest instruction with the guest's registers, by the hot regions'
//! front-of-line handler (`region::DYNAMIC`). An illegal instruction shown that way is emulated
//! at the guest address once, not sent back into the block.
//!
//! Storage is W^X: each 16 MiB chunk is one pagefile-backed section mapped twice, writable at an
//! address no code runs from and executable (never writable) within rel32 reach of the image.
//! Blocks are appended and never removed; their function-table entries are one growable table
//! per chunk, relative to the chunk.
//!
//! `XCL_WESTMERE_BLOCKS=functions` translates whole functions instead (below).

use crate::westmere_hot_region::{self as region, Kind, Listed};
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, RwLock};

// (1 MiB in tests: each fake image gets chunks of its own, within 2 GiB above it, and a full
// test run with ~60 of 16 MiB found no room near some fakes now and then, which then ran
// untranslated: an intermittent STATUS_ILLEGAL_INSTRUCTION in a late test)
const CHUNK: usize = if cfg!(test) { 1 << 20 } else { 16 << 20 };
const MAX_ITEMS: usize = 128;
const MAX_BYTES: usize = 2048;
/// Function-table entries per chunk (a block takes at least 32 bytes with its unwind info).
const MAX_ENTRIES: usize = CHUNK / 32;

/// A published block: its code at `native..native + len`, exact-state points (native, guest)
/// sorted by native address, scratch registers to restore at points inside lowered forms.
pub struct Block {
    pub native: usize,
    pub len: usize,
    pub guest: usize,
    pub guest_end: usize,
    map: Vec<(usize, usize)>,
    restore: Vec<(usize, Vec<(u8, u8)>)>,
    /// Fault points (sorted) never resumed here: the guest goes on in its own code.
    stay_out: Vec<usize>,
    /// Instruction starts (sorted) reached with RAX holding the TLS block (`fuse_bank`): never
    /// resumed at from outside, entered only through a stub that does the `enter` first.
    entered: Vec<usize>,
}

impl Block {
    fn guest_at(&self, native: usize) -> Option<usize> {
        self.map.binary_search_by_key(&native, |&(n, _)| n).ok().map(|i| self.map[i].1)
    }

    /// The first exact-state point after `native` (an exact-state point) that belongs to another
    /// guest instruction, when that instruction is `next`: where the block continues after the
    /// instruction at `native` fell through to `next`. Points inside one lowered form share its
    /// guest address and are passed over; a jump, call or exit between them gives another guest
    /// address first, so a branch the emulator took never resumes here.
    fn resume_at(&self, native: usize, next: usize) -> Option<usize> {
        if self.stay_out.binary_search(&native).is_ok() {
            return None;
        }
        let i = self.map.binary_search_by_key(&native, |&(n, _)| n).ok()?;
        let here = self.map[i].1;
        let &(point, guest) = self.map[i + 1..].iter().find(|&&(_, g)| g != here)?;
        (guest == next && next > here && self.entered.binary_search(&point).is_err()).then_some(point)
    }
}

struct Chunk {
    image: usize,
    rx: usize,
    rw: usize,
    used: usize,
    table: &'static mut [RuntimeFunction],
    count: u32,
    handle: *mut core::ffi::c_void,
}
unsafe impl Send for Chunk {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RuntimeFunction {
    begin: u32,
    end: u32,
    unwind: u32,
}

/// Guest start -> block entry (None: refused; the emulator runs that instruction).
static CACHE: OnceLock<RwLock<HashMap<usize, Option<usize>>>> = OnceLock::new();
/// Every published block, sorted by native address, never removed.
static BLOCKS: RwLock<Vec<&'static Block>> = RwLock::new(Vec::new());
static CHUNKS: Mutex<Vec<Chunk>> = Mutex::new(Vec::new());
/// Live translation arenas, independent of `CHUNKS`' lock: `link_exits` runs with `CHUNKS`
/// held and must validate a jump target without locking it again.
#[derive(Clone, Copy)]
struct ChunkArena {
    image: usize,
    rx: usize,
    used: usize,
}
static ARENAS: RwLock<Vec<ChunkArena>> = RwLock::new(Vec::new());
/// The title's base and the floor its translation chunks live above (the reserved arena space
/// starts past the image; anything below is an uncommitted/foreign address, not a translation).
const GAME_BASE: usize = 0x1_4000_0000;
const ARENA_FLOOR: usize = 0x1_4d00_0000;
static ENTERED: AtomicUsize = AtomicUsize::new(0);
static TRANSLATED: AtomicUsize = AtomicUsize::new(0);
static REFUSED: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    /// The guest address the front handler last showed a block's own illegal instruction at: the
    /// emulator runs that instruction itself once instead of entering a block again.
    static SHOWN: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
std::thread_local! {
    /// Tests turn blocks on for their own thread only (the #UD handler runs on the faulting
    /// thread), so the emulator's other tests keep single-instruction emulation.
    static TEST_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `XCL_WESTMERE_BLOCKS=1` on a CPU without AVX.
pub fn enabled() -> bool {
    #[cfg(test)]
    if TEST_ON.with(|on| on.get()) {
        static HOOKS: std::sync::Once = std::sync::Once::new();
        HOOKS.call_once(install_hooks);
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("XCL_WESTMERE_BLOCKS").is_ok_and(|v| matches!(v.trim(), "1" | "functions")) && !std::is_x86_feature_detected!("avx2");
        if on {
            install_hooks();
        }
        on
    })
}

fn install_hooks() {
    let _ = region::DYNAMIC.set(region::Dynamic { guest: exact_point, restore, sampled, shown, resume });
    region::register_handlers();
}

/// Counters for profiles: (blocks entered, translated, refused).
pub fn counts() -> (usize, usize, usize) {
    (ENTERED.load(Ordering::Relaxed), TRANSLATED.load(Ordering::Relaxed), REFUSED.load(Ordering::Relaxed))
}

fn find(native: usize) -> Option<&'static Block> {
    #[cfg(test)]
    TEST_FIND_FREE.with(|v| {
        if let Some(v) = v.borrow_mut().as_mut() {
            v.push(BLOCKS.try_write().is_ok());
        }
    });
    let blocks = BLOCKS.read().ok()?;
    let i = blocks.partition_point(|b| b.native <= native).checked_sub(1)?;
    let b = blocks[i];
    (native < b.native + b.len).then_some(b)
}

fn exact_point(native: usize) -> Option<usize> {
    find(native)?.guest_at(native)
}

#[cfg(test)]
static RESUMES: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
thread_local! {
    /// Tests: the guest addresses this thread's traps asked `enter_function` about.
    static TEST_ENTERED_AT: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Tests: while `Some`, each `find` on this thread records whether `BLOCKS` was free then
    /// (false: this thread still held a guard of it).
    static TEST_FIND_FREE: std::cell::RefCell<Option<Vec<bool>>> = const { std::cell::RefCell::new(None) };
}

fn resume(native: usize, next: usize) -> Option<usize> {
    let back = find(native)?.resume_at(native, next);
    #[cfg(test)]
    if back.is_some() {
        RESUMES.fetch_add(1, Ordering::SeqCst);
    }
    back
}

fn restore(native: usize) -> &'static [(u8, u8)] {
    find(native).and_then(|b| b.restore.binary_search_by_key(&native, |(n, _)| *n).ok().map(|i| &b.restore[i].1[..])).unwrap_or(&[])
}

/// For a crash report: the guest instruction a translated address belongs to and the five bytes
/// before it (a return address's call, with the target it held). Takes no lock it would wait for.
pub fn crash_describe(native: usize) -> Option<String> {
    let blocks = BLOCKS.try_read().ok()?;
    let i = blocks.partition_point(|b| b.native <= native).checked_sub(1)?;
    let b = blocks[i];
    if native >= b.native + b.len {
        return None;
    }
    let g = b.map.partition_point(|&(n, _)| n <= native).checked_sub(1).map_or(b.guest, |k| b.map[k].1);
    let before = if native >= b.native + 5 {
        let bytes = unsafe { std::ptr::read_unaligned((native - 5) as *const [u8; 5]) };
        let call = (bytes[0] == 0xe8).then(|| format!(", calls {:#x}", (native as i64 + i32::from_le_bytes(bytes[1..].try_into().unwrap()) as i64) as usize)).unwrap_or_default();
        format!("; before it {}{call}", bytes.iter().map(|x| format!("{x:02x}")).collect::<Vec<_>>().join(" "))
    } else {
        String::new()
    };
    Some(format!("translation of {} in the block of {}{before}", crate::modules::describe_address(g), crate::modules::describe_address(b.guest)))
}

fn sampled(native: usize) -> Option<usize> {
    let b = find(native)?;
    let i = b.map.partition_point(|&(n, _)| n <= native).checked_sub(1)?;
    Some(b.map[i].1)
}

const TRAP_SHOWN: usize = 0;
const TRAP_ENTERED: usize = 1;
const TRAP_NO_FUNCTION: usize = 2;
const TRAP_REFUSED: usize = 3;
const TRAP_KINDS: [&str; 4] = ["shown from a translation", "entered a translation", "no function (no unwind data)", "refused or untranslatable"];

/// Function mode: what became of the illegal instructions `enter` saw, with a sample (every 64th
/// of a kind) of their guest sites, logged at each power of two from 2^20.
fn trap_stats(kind: usize, rip: usize) {
    use std::sync::Mutex;
    static COUNTS: [AtomicUsize; 4] = [const { AtomicUsize::new(0) }; 4];
    static TOTAL: AtomicUsize = AtomicUsize::new(0);
    static SITES: Mutex<Option<[HashMap<usize, u32>; 4]>> = Mutex::new(None);
    let n = COUNTS[kind].fetch_add(1, Ordering::Relaxed);
    if n % 64 == 0 {
        if let Ok(mut sites) = SITES.try_lock() {
            *sites.get_or_insert_with(Default::default)[kind].entry(rip).or_default() += 1;
        }
    }
    let total = TOTAL.fetch_add(1, Ordering::Relaxed) + 1;
    if total.is_power_of_two() && total >= 1 << 20 {
        let counts: Vec<usize> = COUNTS.iter().map(|c| c.load(Ordering::Relaxed)).collect();
        crate::xlog_info!("WESTMERE_FUNCTION_TRAPS {total}: shown {} entered {} no-function {} refused {}", counts[0], counts[1], counts[2], counts[3]);
        if let Ok(sites) = SITES.lock() {
            if let Some(sites) = sites.as_ref() {
                for (k, map) in sites.iter().enumerate() {
                    let mut top: Vec<(&usize, &u32)> = map.iter().collect();
                    top.sort_by(|a, b| b.1.cmp(a.1));
                    let list: Vec<String> = top.iter().take(12).map(|(r, c)| format!("{} x{}", crate::modules::describe_address(**r), **c as usize * 64)).collect();
                    crate::xlog_info!("WESTMERE_FUNCTION_TRAPS {}: {}", TRAP_KINDS[k], list.join(", "));
                    if k == TRAP_ENTERED {
                        for (r, _) in top.iter().take(6) {
                            crate::xlog_info!("WESTMERE_FUNCTION_TRAPS why entered at {}: {}", crate::modules::describe_address(**r), entered_why(**r));
                        }
                    }
                }
            }
        }
    }
}

/// Diagnosis for a trap that entered a translation (native code of a translated function ran):
/// the translations holding `rip` (guest start, whether that start's live bytes are an entry
/// jump), and the engine's other patches between the start and `rip` (hot-region jumps).
fn entered_why(rip: usize) -> String {
    let mut out = Vec::new();
    // The read guard ends before `find` below takes `BLOCKS` again: a second read on a thread
    // that holds one waits behind a writer queued in between (std's RwLock lets no new reader
    // past a waiting writer), and the writer waits for the first read: every thread that then
    // traps stops (the personal install's world-entry hang, Dec 15, a translation's write
    // queued while this ran at the 2^n-th trap).
    {
    let Ok(blocks) = BLOCKS.read() else { return String::new() };
    for b in blocks.iter().filter(|b| b.guest <= rip && rip < b.guest_end).take(4) {
        let start = b.guest;
        let live = unsafe { std::slice::from_raw_parts(start as *const u8, 5) };
        let patched = live[0] == 0xe9 && ENTRY_ORIGINALS.read().ok().and_then(|m| m.as_ref().map(|m| m.contains_key(&start))).unwrap_or(false);
        let regions: Vec<String> = (start..rip).filter(|&g| region::original_run(g).is_some() && (g == start || region::original_run(g - 1).is_none()))
            .take(4).map(|g| format!("+{:#x}", g - start)).collect();
        let entry_cached = translated_at(start).is_some();
        out.push(format!("block from {} ({} bytes): live {:02x?} entry jump {patched} cached {entry_cached} regions at {regions:?}",
            crate::modules::describe_address(start), b.guest_end - start, live));
    }
    }
    let top = ENTERED_FROM.lock().ok().and_then(|m| m.as_ref().and_then(|m| m.get(&rip).copied()));
    if let Some(top) = top {
        let guest = find(top).and_then(|b| { let i = b.map.partition_point(|&(n, _)| n <= top).checked_sub(1)?; Some(b.map[i].1) });
        // the bytes before it, only where code is mapped (a module or a translation)
        let mapped = guest.is_some() || crate::modules::describe_address(top).contains(".exe+");
        let before: &[u8] = if mapped && top > 6 { unsafe { std::slice::from_raw_parts((top - 6) as *const u8, 6) } } else { &[] };
        out.push(format!("[rsp] {} (translation of {}) bytes before {:02x?}", crate::modules::describe_address(top),
            guest.map_or("-".into(), crate::modules::describe_address), before));
    }
    out.join("; ")
}

/// Sampled per entered site: the qword at the guest's RSP (a leaf's return address) when the
/// trap entered, for `entered_why`.
static ENTERED_FROM: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

fn entered_from(rip: usize, rsp: usize) {
    static N: AtomicUsize = AtomicUsize::new(0);
    if N.fetch_add(1, Ordering::Relaxed) % 64 != 0 {
        return;
    }
    let top = unsafe { (rsp as *const usize).read_unaligned() };
    if let Ok(mut map) = ENTERED_FROM.try_lock() {
        map.get_or_insert_with(HashMap::new).insert(rip, top);
    }
}

fn shown(guest: usize) {
    let _ = SHOWN.try_with(|s| s.set(guest));
}

/// Whether `native` is an exact-state point of a block (the front handler shows it as guest).
pub fn claims(native: usize) -> bool {
    enabled() && exact_point(native).is_some()
}

/// The block to continue in for the illegal instruction at guest address `rip`, translating it
/// the first time; None leaves the instruction to the emulator.
pub fn enter(rip: usize, rsp: usize) -> Option<usize> {
    if !enabled() {
        return None;
    }
    let rip = normalize_guest_addr(rip);
    if SHOWN.try_with(|s| s.replace(0)).ok() == Some(rip) {
        if functions_mode() {
            trap_stats(TRAP_SHOWN, rip);
        }
        return None;
    }
    if functions_mode() {
        let hit = enter_function_from(rip, rsp);
        let kind = if hit.is_some() {
            entered_from(rip, rsp);
            TRAP_ENTERED
        } else if function_at(rip).is_some_and(|(_, e)| e.is_none()) {
            TRAP_NO_FUNCTION
        } else {
            TRAP_REFUSED
        };
        trap_stats(kind, rip);
        return hit;
    }
    let cache = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    let cached = cache.read().ok()?.get(&rip).copied();
    if let Some(hit) = cached {
        match hit {
            Some(native) if translation_target_ok(native) => {
                ENTERED.fetch_add(1, Ordering::Relaxed);
                return Some(native);
            }
            Some(_) => { reset_translation(rip); }
            None => return None,
        }
    }
    let mut chunks = CHUNKS.lock().ok()?;
    let cached = cache.read().ok()?.get(&rip).copied();
    if let Some(hit) = cached {
        if hit.is_none_or(translation_target_ok) {
            return hit;
        }
        reset_translation(rip);
    }
    let made = translate(&mut chunks, rip).filter(|&native| translation_target_ok(native));
    match made {
        Some(_) => { TRANSLATED.fetch_add(1, Ordering::Relaxed); }
        None => { REFUSED.fetch_add(1, Ordering::Relaxed); }
    }
    cache.write().ok()?.insert(rip, made);
    let translated = TRANSLATED.load(Ordering::Relaxed);
    if made.is_some() && translated.is_power_of_two() && translated >= 64 {
        let (entered, _, refused) = counts();
        crate::xlog_info!("WESTMERE_BLOCKS: {translated} translated, {refused} refused, {entered} entries from the cache");
    }
    if made.is_some() { ENTERED.fetch_add(1, Ordering::Relaxed); }
    made
}

/// The kind a block lists for the instruction `ins` (bytes `code`), or None where it must end.
/// Copies are the census's plain integer instructions (`census-hot-regions.py` COPY).
fn classify(ins: &iced_x86::Instruction, code: &[u8], leaf: bool, info: &mut iced_x86::InstructionInfoFactory) -> Option<Listed> {
    use iced_x86::{Mnemonic as M, OpAccess, Register};
    if crate::westmere_vex_lower::decode(code).is_some_and(|v| v.len == code.len()) {
        return Some(Listed::Vex);
    }
    if crate::westmere_bmi_stub::decode(code).is_some_and(|b| b.len == code.len()) {
        return Some(Listed::Bmi);
    }
    if region::decode_bitcount(code).is_some_and(|d| d.4 == code.len() && d.2 != 4) {
        return Some(Listed::Bitcount);
    }
    if region::decode_branch(code, ins.ip() as usize).is_some_and(|d| d.2 == code.len()) {
        return Some(Listed::Branch);
    }
    if code == [0xc3] {
        return leaf.then_some(Listed::Ret);
    }
    let plain = matches!(ins.mnemonic(),
        M::Mov | M::Movzx | M::Movsx | M::Movsxd | M::Lea | M::Add | M::Sub | M::Adc | M::Sbb | M::And | M::Or
        | M::Xor | M::Not | M::Neg | M::Inc | M::Dec | M::Cmp | M::Test | M::Shl | M::Shr | M::Sar | M::Sal
        | M::Rol | M::Ror | M::Shld | M::Shrd | M::Bt | M::Bts | M::Btr | M::Btc | M::Bsr | M::Bsf | M::Imul
        | M::Mul | M::Div | M::Idiv | M::Cdq | M::Cdqe | M::Cqo | M::Cwde | M::Cwd | M::Nop | M::Popcnt
        | M::Xchg | M::Xadd | M::Cmpxchg | M::Bswap | M::Sfence | M::Lfence | M::Mfence
        | M::Cmovo | M::Cmovno | M::Cmovb | M::Cmovae | M::Cmove | M::Cmovne | M::Cmovbe | M::Cmova | M::Cmovs
        | M::Cmovns | M::Cmovp | M::Cmovnp | M::Cmovl | M::Cmovge | M::Cmovle | M::Cmovg
        | M::Seto | M::Setno | M::Setb | M::Setae | M::Sete | M::Setne | M::Setbe | M::Seta | M::Sets
        | M::Setns | M::Setp | M::Setnp | M::Setl | M::Setge | M::Setle | M::Setg);
    if !plain || matches!(code.first(), Some(0xc4 | 0xc5 | 0x62)) {
        return None;
    }
    // EIP-relative (address-size prefix) or a stack-pointer write: not copied.
    if ins.memory_base() == Register::EIP {
        return None;
    }
    let used = info.info(ins);
    if used.used_registers().iter().any(|r| matches!(r.register(), Register::RSP | Register::ESP | Register::SP | Register::SPL)
        && matches!(r.access(), OpAccess::Write | OpAccess::ReadWrite | OpAccess::CondWrite | OpAccess::ReadCondWrite)) {
        return None;
    }
    let rip = if ins.is_ip_rel_memory_operand() {
        let mut decoder = iced_x86::Decoder::with_ip(64, code, ins.ip(), iced_x86::DecoderOptions::NONE);
        let decoded = decoder.decode();
        let offsets = decoder.get_constant_offsets(&decoded);
        if !offsets.has_displacement() || offsets.displacement_size() != 4 {
            return None;
        }
        Some(offsets.displacement_offset())
    } else {
        None
    };
    Some(Listed::Copy { rip })
}

/// The guest function `rip` is in: (image base, its entry relative to the image) or a leaf.
fn function_at(rip: usize) -> Option<(usize, Option<[u32; 3]>)> {
    let rip = normalize_guest_addr(rip);
    use windows_sys::Win32::System::Diagnostics::Debug::RtlLookupFunctionEntry;
    let base = crate::modules::image_base_for_addr(rip)?;
    let mut image = 0u64;
    let entry = unsafe { RtlLookupFunctionEntry(rip as u64, &mut image, std::ptr::null_mut()) };
    if entry.is_null() {
        return Some((base, None));
    }
    if image as usize != base {
        return None;
    }
    let e = unsafe { &*entry };
    Some((base, Some([e.BeginAddress, e.EndAddress, unsafe { e.Anonymous.UnwindInfoAddress }])))
}

/// The items of the block starting at `rip` (guest bytes from `code`), its end, its function.
fn plan(rip: usize, code: &[u8], leaf: bool, limit: usize) -> Option<(Vec<(Listed, usize)>, usize)> {
    use iced_x86::{Decoder, DecoderOptions, InstructionInfoFactory};
    let mut decoder = Decoder::with_ip(64, code, rip as u64, DecoderOptions::NONE);
    let mut info = InstructionInfoFactory::new();
    let mut listed = Vec::new();
    let mut at = rip;
    let mut probe = [0u8; 1];
    while decoder.can_decode() && listed.len() < MAX_ITEMS {
        let ins = decoder.decode();
        if ins.is_invalid() || at + ins.len() > limit {
            break;
        }
        let bytes = &code[at - rip..at - rip + ins.len()];
        // Bytes a hot region replaced (its jump and INT3 fill) are not the guest's code.
        if (at..at + ins.len()).any(|b| region::original_code(b, &mut probe)) {
            break;
        }
        // Inside a leaf, another function's entry ends the run.
        if leaf && at != rip && function_at(at).is_some_and(|(_, entry)| entry.is_some()) {
            break;
        }
        let Some(kind) = classify(&ins, bytes, leaf, &mut info) else { break };
        listed.push((kind, ins.len()));
        at += ins.len();
        if matches!(kind, Listed::Ret) || (kind == Listed::Branch && region::decode_branch(bytes, ins.ip() as usize)?.0.is_none()) {
            break;
        }
    }
    // The first instruction is the one that trapped: a form the block translates.
    if !matches!(listed.first(), Some((Listed::Vex | Listed::Bmi | Listed::Bitcount, _))) {
        return None;
    }
    // A branch into the block must land on an instruction start: end the block before it.
    loop {
        let end = rip + listed.iter().map(|(_, len)| len).sum::<usize>();
        let mut starts = Vec::with_capacity(listed.len());
        let mut offset = rip;
        for (_, len) in &listed {
            starts.push(offset);
            offset += len;
        }
        let bad = listed.iter().zip(&starts).position(|((kind, _), &start)| {
            *kind == Listed::Branch && region::decode_branch(&code[start - rip..], start)
                .is_some_and(|(_, target, _)| { let target = normalize_guest_addr(target); rip <= target && target < end && !starts.contains(&target) })
        });
        match bad {
            Some(0) => return None,
            Some(i) => listed.truncate(i),
            None => return Some((listed, end)),
        }
    }
}

fn translate(chunks: &mut Vec<Chunk>, rip: usize) -> Option<usize> {
    let rip = normalize_guest_addr(rip);
    let remaining = crate::modules::image_bytes_remaining(rip)?;
    let (image, entry) = function_at(rip)?;
    let limit = match entry {
        Some([begin, end, unwind]) => {
            let info = (image + unwind as usize) as *const u8;
            // Version 1 only; never inside the prologue.
            let (version, prolog) = unsafe { (*info & 7, *info.add(1) as usize) };
            if version != 1 || rip - (image + begin as usize) < prolog {
                return None;
            }
            image + end as usize
        }
        None => rip + remaining,
    };
    let limit = limit.min(rip + remaining).min(rip + MAX_BYTES);
    let code = unsafe { std::slice::from_raw_parts(rip as *const u8, limit - rip) };
    let (listed, end) = plan(rip, code, entry.is_none(), limit)?;
    let source = &code[..end - rip];
    let items = region::items(source, rip, &listed).ok()?;
    let env = if items.iter().any(|i| matches!(i.kind, Kind::Vex(_))) { Some(crate::westmere_dispatch::hot_region_vex_env().ok()?) } else { None };
    let info = match entry {
        Some([_, _, unwind]) => flat_unwind_info(image, unwind as usize)?,
        None => vec![1, 0, 0, 0],
    };
    let image_len = crate::modules::image_bytes_remaining(image)?;
    for attempt in 0..2 {
        if attempt == 1 || chunks.iter().all(|c| c.image != image) {
            chunks.push(Chunk::new(image, image_len)?);
        }
        let chunk = chunks.iter_mut().rev().find(|c| c.image == image)?;
        let at = chunk.rx + chunk.used.next_multiple_of(16);
        let Some(stub) = region::emit(source, &items, at, end, env.as_ref()) else { return None };
        let info_at = (at + stub.code.len()).next_multiple_of(4);
        if info_at + info.len() > chunk.rx + CHUNK || chunk.count as usize >= MAX_ENTRIES {
            continue;
        }
        unsafe { chunk.write(at, &stub.code, info_at, &info) };
        let row = RuntimeFunction {
            begin: (at - chunk.rx) as u32,
            end: (at + stub.code.len() - chunk.rx) as u32,
            unwind: (info_at - chunk.rx) as u32,
        };
        let block: &'static Block = Box::leak(Box::new(Block {
            native: at, len: stub.code.len(), guest: rip, guest_end: end,
            map: { let mut m: Vec<_> = stub.map.iter().map(|&(o, g)| (at + o, g)).collect(); m.sort_unstable(); m.dedup_by_key(|p| p.0); m },
            restore: { let mut r: Vec<_> = stub.restore.iter().map(|(o, regs)| (at + o, regs.clone())).collect(); r.sort_unstable_by_key(|p| p.0); r },
            stay_out: Vec::new(), // region lowerings keep every check
            entered: Vec::new(),
        }));
        {
            let mut blocks = BLOCKS.write().ok()?;
            let i = blocks.partition_point(|b| b.native < at);
            blocks.insert(i, block);
        }
        chunk.add_function(row)?;
        chunk.set_used(info_at + info.len() - chunk.rx);
        return Some(at);
    }
    None
}

/// The guest function's unwind codes at `unwind` (an RVA of `image`), its chained parents'
/// appended in order, as one version-1 UNWIND_INFO with no handler and an empty prologue (every
/// code applies) and the first info's frame register. None for an info this cannot flatten.
fn flat_unwind_info(image: usize, unwind: usize) -> Option<Vec<u8>> {
    const CHAININFO: u8 = 4;
    let read = |rva: usize, len: usize| unsafe { std::slice::from_raw_parts((image + rva) as *const u8, len) };
    let first = read(unwind, 4);
    let frame = first[3];
    let mut codes: Vec<u8> = Vec::new();
    let mut at = unwind;
    for _ in 0..32 {
        let head = read(at, 4);
        if head[0] & 7 != 1 || head[3] != frame && head[3] != 0 && frame != 0 {
            return None;
        }
        let count = head[2] as usize;
        codes.extend_from_slice(read(at + 4, 2 * count));
        if head[0] >> 3 & CHAININFO == 0 {
            let count = codes.len() / 2;
            if count > 255 {
                return None;
            }
            let mut info = vec![1, 0, count as u8, frame];
            info.extend_from_slice(&codes);
            if count % 2 == 1 {
                info.extend_from_slice(&[0, 0]);
            }
            return Some(info);
        }
        // The chained RUNTIME_FUNCTION follows the (even-padded) code array.
        let parent = read(at + 4 + 2 * count.next_multiple_of(2), 12);
        at = u32::from_le_bytes(parent[8..12].try_into().ok()?) as usize;
    }
    None
}

impl Chunk {
    /// One section mapped writable anywhere and executable within rel32 reach of the image.
    fn new(image: usize, image_len: usize) -> Option<Chunk> {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, MapViewOfFile, MapViewOfFileEx, UnmapViewOfFile,
            FILE_MAP_EXECUTE, FILE_MAP_READ, FILE_MAP_WRITE, PAGE_EXECUTE_READWRITE};
        unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_EXECUTE_READWRITE, 0, CHUNK as u32, std::ptr::null());
            if section.is_null() {
                return None;
            }
            let rw = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, CHUNK).Value as usize;
            if rw == 0 {
                windows_sys::Win32::Foundation::CloseHandle(section);
                return None;
            }
            let mut rx = 0usize;
            for candidate in crate::westmere_dispatch::arena_candidates(image, image_len, CHUNK) {
                let view = MapViewOfFileEx(section, FILE_MAP_READ | FILE_MAP_EXECUTE, 0, 0, CHUNK, candidate as *const _).Value as usize;
                if view != 0 {
                    if view + CHUNK - image < i32::MAX as usize - 64 {
                        rx = view;
                        break;
                    }
                    UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ });
                }
            }
            // The views keep the section alive.
            windows_sys::Win32::Foundation::CloseHandle(section);
            if rx == 0 {
                UnmapViewOfFile(windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: rw as *mut _ });
                crate::xlog_warn!("WESTMERE_BLOCKS: no room for a block chunk within reach of {image:#x}");
                return None;
            }
            let table: &'static mut [RuntimeFunction] = Box::leak(vec![RuntimeFunction::default(); MAX_ENTRIES].into_boxed_slice());
            let mut handle = std::ptr::null_mut();
            let status = RtlAddGrowableFunctionTable(&mut handle, table.as_mut_ptr(), 0, MAX_ENTRIES as u32, rx, rx + CHUNK);
            if status != 0 {
                crate::xlog_warn!("WESTMERE_BLOCKS: RtlAddGrowableFunctionTable failed: {status:#x}");
                return None;
            }
            crate::xlog_info!("WESTMERE_BLOCKS: chunk of {} MiB at {rx:#x} for image {image:#x}", CHUNK >> 20);
            if let Ok(mut arenas) = ARENAS.write() {
                arenas.push(ChunkArena { image, rx, used: 0 });
            }
            Some(Chunk { image, rx, rw, used: 0, table, count: 0, handle })
        }
    }

    fn set_used(&mut self, used: usize) {
        self.used = used;
        if let Ok(mut arenas) = ARENAS.write() {
            if let Some(a) = arenas.iter_mut().find(|a| a.rx == self.rx) {
                a.used = used;
            }
        }
    }

    /// Code at native `at` and its unwind info at `info_at`, through the writable view.
    unsafe fn write(&mut self, at: usize, code: &[u8], info_at: usize, info: &[u8]) {
        use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let rw = |native: usize| (self.rw + (native - self.rx)) as *mut u8;
        std::ptr::copy_nonoverlapping(code.as_ptr(), rw(at), code.len());
        std::ptr::copy_nonoverlapping(info.as_ptr(), rw(info_at), info.len());
        FlushInstructionCache(GetCurrentProcess(), at as *const _, info_at + info.len() - at);
    }

    fn add_function(&mut self, row: RuntimeFunction) -> Option<()> {
        let i = self.count as usize;
        if i >= self.table.len() || (i > 0 && self.table[i - 1].end > row.begin) {
            return None;
        }
        self.table[i] = row;
        self.count += 1;
        unsafe { RtlGrowFunctionTable(self.handle, self.count) };
        Some(())
    }
}

/// Strict check for an address a translation may jump to or patch an entry with: it must fall
/// inside a live chunk's allocated span (`rx..rx + used`) and the title's arenas are all at or
/// above `ARENA_FLOOR` (never below `GAME_BASE`). Every arena is a committed executable view
/// mapped for the whole chunk, so no `VirtualQuery` is needed (this runs on every linked exit
/// and must stay cheap). Tests that map fake images at low addresses keep their arena's own
/// range only.
fn translation_target_ok(native: usize) -> bool {
    let Ok(arenas) = ARENAS.read() else { return false };
    let Some(arena) = arenas.iter().find(|a| a.used > 0 && native >= a.rx && native < a.rx.saturating_add(a.used)) else {
        return false;
    };
    let image = arena.image;
    drop(arenas);
    if native < GAME_BASE && image >= GAME_BASE {
        return false;
    }
    #[cfg(not(test))]
    if native < GAME_BASE || native < ARENA_FLOOR {
        return false;
    }
    #[cfg(test)]
    if image >= GAME_BASE && native < ARENA_FLOOR {
        return false;
    }
    true
}

#[cfg(test)]
fn register_test_arena(image: usize, rx: usize, used: usize) {
    if let Ok(mut arenas) = ARENAS.write() {
        arenas.push(ChunkArena { image, rx, used });
    }
}

#[cfg(test)]
fn unregister_test_arena(rx: usize) {
    if let Ok(mut arenas) = ARENAS.write() {
        arenas.retain(|a| a.rx != rx);
    }
}

/// Drops a cached translation whose native address no longer belongs to a live arena, so the
/// next trap rebuilds it instead of jumping to stale/uncommitted memory.
fn reset_translation(g: usize) {
    let g = normalize_guest_addr(g);
    static DROPPED: AtomicUsize = AtomicUsize::new(0);
    let mut dropped = false;
    if let Some(cache) = CACHE.get() {
        if let Ok(mut cache) = cache.write() {
            if cache.get(&g).is_some_and(|v| v.is_some()) {
                cache.insert(g, None);
                dropped = true;
            }
        }
    }
    if let Some(map) = FUNCTIONS.get() {
        if let Ok(mut map) = map.write() {
            if map.get(&g).is_some_and(|&n| !translation_target_ok(n)) {
                map.remove(&g);
                dropped = true;
            }
        }
    }
    if dropped {
        let n = DROPPED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 16 || n.is_power_of_two() {
            crate::xlog_warn!("WESTMERE_FUNCTIONS: dropped a stale translation target for {} ({n})", crate::modules::describe_address(g));
        }
    }
}

/// Snapshot of `functions()`. Targets are validated where they are used (and every insertion
/// already requires a live arena); scanning the whole map here on every translated function was
/// quadratic and stalled preload for minutes.
fn valid_functions() -> Option<HashMap<usize, usize>> {
    functions().read().ok().map(|f| f.clone())
}

#[link(name = "ntdll")]
extern "system" {
    fn RtlAddGrowableFunctionTable(table: *mut *mut core::ffi::c_void, functions: *mut RuntimeFunction, count: u32,
        maximum: u32, range_base: usize, range_end: usize) -> i32;
    fn RtlGrowFunctionTable(table: *mut core::ffi::c_void, count: u32);
}

// ------------------------------------------------------------------------------------------------
// Whole functions (`XCL_WESTMERE_BLOCKS=functions`)
//
// A block entered by a trap gains nothing when it is short (session 8: every block ended at the
// next call, and 350k entries a second were each still a trap). In this mode the unit is the whole
// guest function: every instruction reachable from its entry (recursive descent; calls do not end
// it), translated with the same emitters, laid out in guest order. Its prologue and epilogues are
// copied, so its unwind info is the guest's with each prologue offset moved to the translated
// instruction (functions with a language handler or chained info are refused: their tables name
// guest addresses). Every instruction start is an entry: a trap anywhere in the guest function
// continues at the same instruction in the translation and stays there until the function
// returns; a direct call to a translated function goes straight to its translation.
//
// Functions in the persisted list (`XCL_WESTMERE_FUNCTION_LIST`, written as functions are
// translated) are translated when the image is installed, before the title runs, and their guest
// entry becomes `jmp translation`: calls reach them without a trap. The entry jump is written only
// when no instruction of the function and no rel8/rel32 branch pattern anywhere in the image's code
// aims into its first five bytes.
// ------------------------------------------------------------------------------------------------

use crate::westmere_bmi_stub as bmi;
use crate::westmere_vex_lower as vex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum F {
    /// Copied; `rip`: a RIP-relative disp32 at that byte, re-aimed. `falls`: execution may go on
    /// to the next instruction.
    Copy { rip: Option<usize>, falls: bool },
    /// `call rel32`.
    Call { target: usize },
    /// Direct jmp/jcc (rel8 or rel32).
    Jump { cond: Option<u8>, target: usize },
    Vex(vex::Vex),
    Bmi(bmi::Bmi),
    Bitcount { trailing: bool, wide: bool, dst: u8, src: u8 },
    /// `movbe r32/r64, m` (none on Westmere): `mov` from the same operand (the opcode `0F 38 F0`
    /// at byte `op` becomes `8B`), then `bswap`. Flags untouched; a fault is the load's, with the
    /// destination unchanged. `rip`: as in Copy, in the guest's bytes.
    MovbeLoad { op: usize, rip: Option<usize>, wide: bool, dst: u8 },
    /// `movbe [rsp+disp], r32/r64` (disp >= 0, no index, r not RSP): `bswap r`, the `mov` to the
    /// same operand (`0F 38 F1` at byte `op` becomes `89`), `bswap r` again. Flags untouched. The
    /// store cannot fault (the stack at or above RSP, as `inert`'s rule has it), so no point
    /// between the swaps is ever seen with `r` swapped.
    MovbeStore { op: usize, wide: bool, src: u8 },
    Wait { pause: bool },
    /// `jmp r/m64` inside a translation: through the indirect-branch cache (`emit_indirect_jump`).
    /// `modrm`: the ModRM byte's index; `rip`: as in Copy.
    IndJmp { modrm: usize, rip: Option<usize> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stack {
    None,
    /// add rsp, imm / lea rsp, [...]
    Adjust,
    Pop,
    /// Any other RSP write (push, sub rsp, mov rsp, ...).
    Other,
}

#[derive(Clone, Copy, Debug)]
struct FItem {
    guest: usize,
    len: usize,
    kind: F,
    stack: Stack,
}

impl FItem {
    fn falls(&self) -> bool {
        match self.kind {
            F::Copy { falls, .. } => falls,
            F::Jump { cond, .. } => cond.is_some(),
            F::IndJmp { .. } => false,
            _ => true,
        }
    }
}

struct FPlan {
    begin: usize,
    items: Vec<FItem>,
    /// The entry may become `jmp translation`: whole instructions cover its first five bytes, no
    /// instruction of the function aims into them and no exit continues in the guest inside them.
    patchable: bool,
    /// Where it is entered from outside: the function's entry (function mode) and the seeds.
    entries: Vec<usize>,
}

const MAX_FUNCTION_ITEMS: usize = 40_000;

/// Whether `ins` needs a CPU feature Westmere lacks (it raises #UD here and the engine emulates
/// it): AVX and later vector sets, FMA, F16C, BMI1/2, MOVBE, ADX, RDRAND/RDSEED, SHA, AES/CLMUL
/// in VEX forms, XSAVEC/XSAVES and the like. VEX- and EVEX-encoded instructions always trap.
fn traps_on_westmere(ins: &iced_x86::Instruction) -> bool {
    use iced_x86::CpuidFeature as C;
    if matches!(ins.encoding(), iced_x86::EncodingKind::VEX | iced_x86::EncodingKind::EVEX | iced_x86::EncodingKind::XOP) {
        return true;
    }
    ins.cpuid_features().iter().any(|f| {
        matches!(f, C::FMA | C::F16C | C::BMI1 | C::BMI2 | C::MOVBE | C::ADX | C::RDRAND | C::RDSEED | C::SHA | C::XSAVEC | C::XSAVES
            | C::CLFLUSHOPT | C::CLWB | C::VAES | C::VPCLMULQDQ | C::GFNI | C::MONITORX | C::RDPID)
            || format!("{f:?}").starts_with("AVX")
    })
}

/// Every instruction reachable from `begin` (and `seeds`) in `source` (the guest bytes of
/// `begin..end`), classified; what cannot be translated becomes an exit to the guest address.
fn plan_function(source: &[u8], begin: usize, end: usize, prolog: usize, seeds: &[usize]) -> Result<FPlan, String> {
    plan_code(source, begin, end, prolog, seeds, Mode::Function)
}

/// What `plan_code` plans: a whole function from its entry; code without unwind data (a leaf)
/// from seeds; or a fragment of a function (code its translations do not reach) from seeds,
/// with the prologue left to the guest.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Function,
    Leaf,
    Fragment,
}

/// `plan_function`, or with `leaf` the code between functions that has no unwind data (Windows
/// unwinds such code as a leaf: return address at [rsp]): planned from `seeds` only (`begin` may
/// be inside an instruction), and every RSP write but `ret` and every call is an exit, so the
/// translation, which is registered without unwind data, is a leaf wherever the guest is.
fn plan_code(source: &[u8], begin: usize, end: usize, prolog: usize, seeds: &[usize], mode: Mode) -> Result<FPlan, String> {
    let (begin, end) = (normalize_guest_addr(begin), normalize_guest_addr(end));
    let leaf = mode == Mode::Leaf;
    use iced_x86::{Decoder, DecoderOptions, FlowControl, InstructionInfoFactory, Mnemonic as M, OpAccess, Register};
    let mut items: std::collections::BTreeMap<usize, FItem> = std::collections::BTreeMap::new();
    let mut work: Vec<usize> = seeds.iter().map(|&s| normalize_guest_addr(s)).filter(|&s| begin <= s && s < end).collect();
    if mode == Mode::Function {
        work.push(begin);
    }
    let mut info = InstructionInfoFactory::new();
    let mut targets: Vec<usize> = Vec::new();
    // Addresses not translated (they do not decode, run past the function, overlap a decoded
    // instruction, or are a form not translated): every path to one jumps to the guest address,
    // where the original code runs.
    let mut exits: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    // Copied instructions this host cannot run (unlowered VEX forms, MOVBE, ...): their #UD is
    // shown at the guest address and emulated from the guest's bytes there.
    let mut host_traps: std::collections::BTreeSet<usize> = std::collections::BTreeSet::new();
    while let Some(at) = work.pop() {
        if !(begin..end).contains(&at) || items.contains_key(&at) || exits.contains(&at) {
            continue;
        }
        if items.len() >= MAX_FUNCTION_ITEMS {
            return Err("too many instructions".into());
        }
        if items.range(..at).next_back().is_some_and(|(&s, it)| s + it.len > at) {
            exits.insert(at);
            continue;
        }
        let code = &source[at - begin..];
        let mut decoder = Decoder::with_ip(64, code, at as u64, DecoderOptions::NONE);
        let ins = decoder.decode();
        let len = ins.len();
        if ins.is_invalid() || at + len > end || items.range(at + 1..at + len).next().is_some() || ins.memory_base() == Register::EIP {
            exits.insert(at);
            continue;
        }
        let bytes = &code[..len];
        let writes_rsp = info.info(&ins).used_registers().iter().any(|r| matches!(r.register(), Register::RSP | Register::ESP | Register::SP | Register::SPL)
            && matches!(r.access(), OpAccess::Write | OpAccess::ReadWrite | OpAccess::CondWrite | OpAccess::ReadCondWrite));
        let flow = ins.flow_control();
        if mode == Mode::Fragment && at < begin + prolog {
            exits.insert(at);
            continue;
        }
        if leaf && ((writes_rsp && flow != FlowControl::Return) || matches!(flow, FlowControl::Call | FlowControl::IndirectCall)) {
            exits.insert(at);
            continue;
        }
        let rip = if ins.is_ip_rel_memory_operand() {
            let offsets = decoder.get_constant_offsets(&ins);
            if !offsets.has_displacement() || offsets.displacement_size() != 4 {
                exits.insert(at);
                continue;
            }
            Some(offsets.displacement_offset())
        } else {
            None
        };
        let kind = if let Some(v) = vex::decode(bytes).filter(|v| v.len == len && !vex::writes_rsp(v)) {
            F::Vex(v)
        } else if let Some(b) = bmi::decode(bytes).filter(|b| b.len == len) {
            F::Bmi(b)
        } else if let Some((trailing, wide, dst, src, _)) = region::decode_bitcount(bytes).filter(|d| d.4 == len && d.2 != 4) {
            F::Bitcount { trailing, wide, dst, src }
        } else if let Some((op, wide, dst)) = movbe_load(&ins, bytes) {
            F::MovbeLoad { op, rip, wide, dst }
        } else if let Some((op, wide, src)) = movbe_store(&ins, bytes) {
            F::MovbeStore { op, wide, src }
        } else if let Some((cond, target, _)) = region::decode_branch(bytes, at).filter(|d| d.2 == len) {
            F::Jump { cond, target: normalize_guest_addr(target) }
        } else if bytes[0] == 0xe8 && len == 5 {
            F::Call { target: normalize_guest_addr(ins.near_branch_target() as usize) }
        } else if bytes == [0x0f, 0x01, 0xfa] || bytes == [0x0f, 0x01, 0xfb] {
            F::Wait { pause: bytes[2] == 0xfb }
        } else if let Some(modrm) = (ins.code() == iced_x86::Code::Jmp_rm64 && indirect_cache()).then(|| jmp_modrm(bytes)).flatten() {
            F::IndJmp { modrm, rip }
        } else {
            // Unlowered VEX/EVEX forms are copied as they are: their #UD is shown at the guest
            // instruction and emulated, and execution continues in the translation.
            if traps_on_westmere(&ins) {
                host_traps.insert(at);
            }
            match flow {
                FlowControl::Next | FlowControl::IndirectCall => F::Copy { rip, falls: true },
                FlowControl::Return | FlowControl::IndirectBranch | FlowControl::Interrupt | FlowControl::Exception => F::Copy { rip, falls: false },
                // loop/jrcxz, xbegin, far branches: not translated.
                _ => {
                    exits.insert(at);
                    continue;
                }
            }
        };
        let stack = if !writes_rsp || matches!(flow, FlowControl::Call | FlowControl::IndirectCall | FlowControl::Return) {
            Stack::None
        } else if ins.op0_register() == Register::RSP && matches!(ins.mnemonic(), M::Add | M::Lea) {
            Stack::Adjust
        } else if ins.mnemonic() == M::Pop && ins.op0_register() != Register::RSP {
            Stack::Pop
        } else {
            Stack::Other
        };
        let item = FItem { guest: at, len, kind, stack };
        if let F::Jump { target, .. } = kind {
            targets.push(target);
            work.push(target);
        }
        if item.falls() {
            work.push(at + len);
        }
        items.insert(at, item);
    }
    let items: Vec<FItem> = items.into_values().collect();
    // RSP writes (prologue, epilogues, `sub rsp`/`add rsp` around a call, `and rsp` frames) are
    // copied byte for byte and the translation keeps the guest's unwind codes: at every
    // translated instruction the stack and the unwinder's view of it are the guest's at the
    // same instruction.
    let _ = (prolog, Stack::Adjust, Stack::Pop, Stack::Other);
    // The entry patched with `jmp translation`: a function's begin; a leaf's first seed (the call
    // target it was translated from). Fragments are never patched.
    let entry = match mode { Mode::Function => Some(begin), Mode::Leaf => seeds.first().copied(), Mode::Fragment => None };
    let patchable = entry.is_some_and(|entry| {
        if entry_jump_forbidden(entry) {
            return false;
        }
        let first = items.partition_point(|it| it.guest < entry);
        let head: Vec<&FItem> = items[first..].iter().take_while(|it| it.guest < entry + 5).collect();
        head.first().is_some_and(|it| it.guest == entry)
            // whole instructions, one after another, through the five bytes
            && head.windows(2).all(|w| w[0].guest + w[0].len == w[1].guest)
            && head.last().is_some_and(|it| it.guest + it.len >= entry + 5)
            && !targets.iter().any(|&t| entry < t && t < entry + 5)
            // an exit continues in the guest at its address: inside the entry's five bytes that
            // would run the bytes of `jmp translation` (session 60: exit at entry+1, `vstmxcsr`
            // after a push)
            && !exits.iter().any(|&t| entry < t && t < entry + 5)
            // a guest instruction the engine runs by trapping (VEX, BMI, bit counts, MWAITX) inside
            // the five bytes: a thread in its exception dispatch while the entry is patched may go
            // on at it again (a fault delivered at the guest instruction, a retry), inside
            // `jmp translation`: only one starting at the entry (then the jump runs) and resuming
            // past the five bytes. (Session 65: `push rax; vstmxcsr` at +0x43a42e0; S87, exp-34
            // allowed one ending past the five bytes: `movsxd; vmovss [rcx+rax*4+…]` at
            // +0x4df8330 crashed by a jump into nothing.)
            // At preload (`AT_LOAD`: before the title's first instruction, so no thread is in
            // the dispatch of one) a VEX instruction of registers only whose lowering has no
            // fault or exit point (nothing can go on at it in the guest) may be in the five
            // bytes too (S93: `vxorps xmm0, xmm0, xmm0` at leaf entries, 33M traps entered).
            && !head.iter().any(|it| {
                (matches!(it.kind, F::Vex(_) | F::Bmi(_) | F::Bitcount { .. } | F::MovbeLoad { .. } | F::MovbeStore { .. } | F::Wait { .. }) || host_traps.contains(&it.guest))
                    && !(it.guest == entry && it.len >= 5)
                    && !(AT_LOAD.with(|l| l.get()) && !host_traps.contains(&it.guest) && matches!(it.kind, F::Vex(v) if inert(&v, it)))
            })
            && !matches!(head.first().map(|i| i.kind), Some(F::Jump { cond: None, .. }))
    });
    let entries = seeds.iter().map(|&s| normalize_guest_addr(s)).chain((mode == Mode::Function).then_some(begin)).collect();
    Ok(FPlan { begin, items, patchable, entries })
}

struct FStub {
    code: Vec<u8>,
    map: Vec<(usize, usize)>,
    restore: Vec<(usize, Vec<(u8, u8)>)>,
    /// Offsets of fault points not to resume at (`Block::stay_out`).
    stay_out: Vec<usize>,
    /// Guest instructions not entered from outside at their own code (a trap in the guest's
    /// code, another translation's exit): their lowering counts on facts of the paths inside
    /// (`masks_set`).
    inner_only: std::collections::HashSet<usize>,
    /// For those that trap on Westmere (a trap in the guest's code may come in there): the
    /// offset of an entry stub that checks the facts first (`entry_stub`).
    entry_stubs: HashMap<usize, usize>,
    /// Guest instruction start -> offset in `code`.
    offsets: HashMap<usize, usize>,
    /// Offsets (sorted) of instruction starts reached with RAX holding the TLS block (`fuse_bank`).
    entered: Vec<usize>,
    /// Jumps out of the translation and calls that went to the guest (no translation of the target yet):
    /// (offset of the rel32 field, guest target, whether a call), for `link_exits`.
    exits: Vec<(usize, usize, bool)>,
}

/// Guest addresses of the title's alias copy (`larp-image-*.dll`) are `+0x30000000` above the
/// main image; every address the translator looks up or encodes is normalized to the main image.
const ALIAS_LO: usize = 0x1_1000_0000;
const ALIAS_HI: usize = 0x1_1b06_d000;
const ALIAS_DELTA: usize = 0x3000_0000;

#[inline]
pub(crate) fn normalize_guest_addr(addr: usize) -> usize {
    if (ALIAS_LO..ALIAS_HI).contains(&addr) { addr + ALIAS_DELTA } else { addr }
}

/// A computed/indirect pointer that lost `ALIAS_DELTA` lands in the translation arena's address
/// window shifted down by `ALIAS_DELTA`: `(ARENA_FLOOR - ALIAS_DELTA)..(0x1_7000_0000 - ALIAS_DELTA)`.
/// Restore it only when the restored address is a live translation target.
#[inline]
fn normalize_translation_pointer(addr: usize) -> usize {
    let addr = normalize_guest_addr(addr);
    if (ARENA_FLOOR - ALIAS_DELTA..0x1_7000_0000 - ALIAS_DELTA).contains(&addr) {
        let restored = addr + ALIAS_DELTA;
        if translation_target_ok(restored) {
            return restored;
        }
    }
    addr
}

/// RVAs that must never be patched at their entry.
const FORBIDDEN_ENTRY_RVAS: [u32; 2] = [0x238c_4e0, 0x3896_e0];
/// Functions whose entry cannot be patched (a branch aims into its first five bytes, or the
/// entry is forbidden) but whose direct call sites may be relinked to the cached translation.
const CALLER_RELINK_RVAS: [u32; 7] = [0x2670_8ea, 0x52f_2762, 0x5017_a89, 0x40ad_9b4, 0x4f42_7de, 0x3896_e0, 0x238c_4e0];

pub(crate) fn entry_jump_forbidden(addr: usize) -> bool {
    let a = normalize_guest_addr(addr);
    a.checked_sub(GAME_BASE).and_then(|rva| u32::try_from(rva).ok()).is_some_and(|rva| FORBIDDEN_ENTRY_RVAS.contains(&rva))
}

pub(crate) fn caller_relink_allowed(addr: usize) -> bool {
    let a = normalize_guest_addr(addr);
    a.checked_sub(GAME_BASE).and_then(|rva| u32::try_from(rva).ok())
        .is_some_and(|rva| CALLER_RELINK_RVAS.contains(&rva))
}

fn frel32(from_end: usize, to: usize) -> Option<[u8; 4]> {
    let (from_end, to) = (normalize_guest_addr(from_end), normalize_guest_addr(to));
    i32::try_from(to as i128 - from_end as i128).ok().map(i32::to_le_bytes)
}

fn dead_uppers_on() -> bool {
    #[cfg(test)]
    if TEST_NO_DEAD_UPPERS.with(|off| off.get()) {
        return false;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("XCL_WESTMERE_DEAD_UPPERS").is_ok_and(|v| v.trim() == "0"))
}

#[cfg(test)]
thread_local! {
    static TEST_NO_DEAD_UPPERS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// For each item, the upper-YMM halves (bank entries) no path reads after it before writing them
/// (backward liveness over the plan). Reads: a VEX.256 instruction reads the uppers of all its
/// register operands; a VEX instruction left as it is (its trap runs the emulator) and every way
/// out of the plan (a jump or fall to code outside it) read all; a call reads YMM0..5 (vectorcall
/// arguments), a return YMM0..3 (vectorcall returns): upper halves are volatile across calls and
/// returns in the Windows x64 ABI. Writes: the entries a lowered VEX instruction zeroes or stores.
fn dead_uppers(source: &[u8], plan: &FPlan, env: Option<&vex::Env>, index: &HashMap<usize, usize>) -> Option<Vec<u16>> {
    const ALL: u16 = 0xffff;
    let items = &plan.items;
    let n = items.len();
    let mut uses = vec![0u16; n];
    let mut kills = vec![0u16; n];
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, it) in items.iter().enumerate() {
        let bytes = &source[it.guest - plan.begin..it.guest - plan.begin + it.len];
        let next = it.guest + it.len;
        let mut to = |g: usize, uses: &mut u16| match index.get(&g) {
            Some(&j) => succ[i].push(j),
            None => *uses = ALL,
        };
        match it.kind {
            F::Vex(v) => {
                // at its own address: a RIP-relative operand stays in reach
                let l = vex::lower_with(&v, env?, it.guest, next, 0)?;
                kills[i] = l.zeroed | l.stored;
                uses[i] = vex::upper_reads(&v);
            }
            F::Copy { falls: false, .. } => {
                let ins = iced_x86::Decoder::with_ip(64, bytes, it.guest as u64, iced_x86::DecoderOptions::NONE).decode();
                uses[i] = if !ins.is_invalid() && ins.flow_control() == iced_x86::FlowControl::Return { 0x000f } else { ALL };
            }
            F::Copy { .. } => {
                // a VEX instruction left as it is (it traps): the emulator reads the bank
                let ins = iced_x86::Decoder::with_ip(64, bytes, it.guest as u64, iced_x86::DecoderOptions::NONE).decode();
                if ins.is_invalid() || matches!(ins.encoding(), iced_x86::EncodingKind::VEX | iced_x86::EncodingKind::EVEX | iced_x86::EncodingKind::XOP) {
                    uses[i] = ALL;
                }
            }
            F::Call { .. } => uses[i] = 0x003f,
            F::IndJmp { .. } => uses[i] = ALL,
            _ => {}
        }
        if let F::Jump { target, .. } = it.kind {
            let mut u = uses[i];
            to(target, &mut u);
            uses[i] = u;
        }
        if it.falls() {
            let mut u = uses[i];
            to(next, &mut u);
            uses[i] = u;
        }
    }
    // live_out[i] = union of live_in over successors; live_in = uses | (live_out & !kills)
    let mut live_in = uses.clone();
    let mut live_out = vec![0u16; n];
    loop {
        let mut changed = false;
        for i in (0..n).rev() {
            let out = succ[i].iter().fold(0u16, |m, &j| m | live_in[j]);
            let inn = uses[i] | (out & !kills[i]);
            if out != live_out[i] || inn != live_in[i] {
                live_out[i] = out;
                live_in[i] = inn;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    Some(live_out.iter().map(|&l| !l).collect())
}

/// An entry from outside to the native code `to` of an instruction whose lowering counts on
/// MXCSR's exception masks being set (`masks_set`): the check first, with the guest's state
/// kept (flags and RCX saved on the stack below RSP and restored); masks clear: #UD with the
/// guest's exact state, emulated at the guest instruction and not resumed here. Returns the
/// code (at `at`) and the #UD's offset in it.
fn entry_stub(at: usize, to: usize) -> Option<(Vec<u8>, usize)> {
    let mut c: Vec<u8> = vec![
        0x9c,                                   // pushfq
        0x51,                                   // push rcx
        0x0f, 0xae, 0x5c, 0x24, 0xf8,           // stmxcsr [rsp-8]
        0x8b, 0x4c, 0x24, 0xf8,                 // mov ecx, [rsp-8]
        0xf7, 0xd1,                             // not ecx
        0xf7, 0xc1, 0x80, 0x1f, 0x00, 0x00,     // test ecx, 0x1f80: a mask clear
        0x59,                                   // pop rcx
        0x75, 0x06,                             // jnz fail
        0x9d,                                   // popfq
        0xe9, 0, 0, 0, 0,                       // jmp to
        0x9d,                                   // fail: popfq
        0x0f, 0x0b,                             // ud2
    ];
    let field = 24;
    c[field..field + 4].copy_from_slice(&frel32(at + field + 4, to)?);
    Some((c, 29))
}

fn stub_stay_out(stub: &FStub, at: usize) -> Vec<usize> {
    stub.stay_out.iter().map(|o| at + o).collect()
}

/// For each item, the XMM registers (low 128 bits) no path reads after it before writing them,
/// and that it does not read: lowered VEX instructions use them as scratch without saving them.
/// Reads and writes are iced's for the guest instruction; a legacy SSE write counts as a write
/// only for forms that replace the whole register (`whole_xmm_write`), else as a read. A call
/// (direct or not) reads XMM0..5 and leaves XMM0..5 undefined; a return reads XMM0..3 and the
/// callee-saved XMM6..15; every other way out of the plan reads all (Windows x64 ABI).
fn dead_xmm(source: &[u8], plan: &FPlan, index: &HashMap<usize, usize>) -> Vec<u16> {
    use iced_x86::{FlowControl, InstructionInfoFactory, OpAccess};
    const ALL: u16 = 0xffff;
    let items = &plan.items;
    let n = items.len();
    let (mut uses, mut kills) = (vec![0u16; n], vec![0u16; n]);
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut factory = InstructionInfoFactory::new();
    for (i, it) in items.iter().enumerate() {
        let bytes = &source[it.guest - plan.begin..it.guest - plan.begin + it.len];
        let ins = iced_x86::Decoder::with_ip(64, bytes, it.guest as u64, iced_x86::DecoderOptions::NONE).decode();
        if ins.is_invalid() || ins.len() != it.len {
            uses[i] = ALL;
        } else if ins.mnemonic() == iced_x86::Mnemonic::Vzeroupper {
            // the low halves pass through
        } else if ins.mnemonic() == iced_x86::Mnemonic::Vzeroall {
            kills[i] = ALL;
        } else {
            let vex = !matches!(ins.encoding(), iced_x86::EncodingKind::Legacy | iced_x86::EncodingKind::D3NOW);
            for r in factory.info(&ins).used_registers() {
                let reg = r.register();
                if !(reg.is_xmm() || reg.is_ymm() || reg.is_zmm()) {
                    continue;
                }
                let bit = 1u16 << (reg.number() & 15);
                match r.access() {
                    OpAccess::Write if vex || whole_xmm_write(&ins) => kills[i] |= bit,
                    OpAccess::None | OpAccess::NoMemAccess | OpAccess::CondWrite => {}
                    _ => uses[i] |= bit,
                }
            }
            kills[i] &= !uses[i];
            // state saves read every register (iced lists none of them)
            if matches!(ins.mnemonic(), iced_x86::Mnemonic::Fxsave | iced_x86::Mnemonic::Fxsave64 | iced_x86::Mnemonic::Xsave | iced_x86::Mnemonic::Xsave64
                | iced_x86::Mnemonic::Xsaveopt | iced_x86::Mnemonic::Xsaveopt64 | iced_x86::Mnemonic::Xsavec | iced_x86::Mnemonic::Xsavec64
                | iced_x86::Mnemonic::Xsaves | iced_x86::Mnemonic::Xsaves64) {
                uses[i] = ALL;
            }
            match ins.flow_control() {
                FlowControl::Call | FlowControl::IndirectCall => {
                    uses[i] |= 0x003f;
                    kills[i] |= 0x003f;
                }
                FlowControl::Return => uses[i] |= 0xffcf,
                _ => {}
            }
        }
        match it.kind {
            F::IndJmp { .. } => uses[i] = ALL,
            F::Copy { falls: false, .. } if ins.flow_control() != FlowControl::Return => uses[i] = ALL,
            _ => {}
        }
        let mut to = |g: usize| match index.get(&g) {
            Some(&j) => succ[i].push(j),
            None => uses[i] = ALL,
        };
        if let F::Jump { target, .. } = it.kind {
            to(target);
        }
        if it.falls() {
            to(it.guest + it.len);
        }
    }
    let mut live_in = uses.clone();
    let mut live_out = vec![0u16; n];
    loop {
        let mut changed = false;
        for i in (0..n).rev() {
            let out = succ[i].iter().fold(0u16, |m, &j| m | live_in[j]);
            let inn = uses[i] | (out & !kills[i]);
            if out != live_out[i] || inn != live_in[i] {
                live_out[i] = out;
                live_in[i] = inn;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    (0..n).map(|i| !live_out[i] & !uses[i]).collect()
}

/// For each item, whether MXCSR's exception masks are known all set before it: forward "must"
/// dataflow from nothing at the entries (`FPlan::entries`). A `vex::checks_masks` lowering sets the fact (it does
/// not run, and is never resumed after, with a mask clear); MXCSR writes end it: a call, an
/// indirect jump, ldmxcsr / fxrstor / xrstor*, a VEX instruction left to trap (the emulator
/// may run vldmxcsr), an undecodable copy. Only the entry is entered from outside the plan (a
/// fault resumes at the next item only after the instruction did what it does).
fn masks_set(source: &[u8], plan: &FPlan, index: &HashMap<usize, usize>) -> Vec<bool> {
    use iced_x86::Mnemonic as M;
    let items = &plan.items;
    let n = items.len();
    let (mut gen, mut kill) = (vec![false; n], vec![false; n]);
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, it) in items.iter().enumerate() {
        match it.kind {
            F::Vex(v) => gen[i] = vex::checks_masks(&v),
            F::Call { .. } | F::IndJmp { .. } => kill[i] = true,
            F::Copy { .. } => {
                let bytes = &source[it.guest - plan.begin..it.guest - plan.begin + it.len];
                let ins = iced_x86::Decoder::with_ip(64, bytes, it.guest as u64, iced_x86::DecoderOptions::NONE).decode();
                kill[i] = ins.is_invalid()
                    || !matches!(ins.encoding(), iced_x86::EncodingKind::Legacy)
                    || matches!(ins.mnemonic(), M::Ldmxcsr | M::Fxrstor | M::Fxrstor64 | M::Xrstor | M::Xrstor64 | M::Xrstors | M::Xrstors64)
                    || matches!(ins.flow_control(), iced_x86::FlowControl::Call | iced_x86::FlowControl::IndirectCall | iced_x86::FlowControl::Interrupt);
            }
            _ => {}
        }
        if let F::Jump { target, .. } = it.kind {
            if let Some(&j) = index.get(&target) {
                preds[j].push(i);
            }
        }
        if it.falls() {
            if let Some(&j) = index.get(&(it.guest + it.len)) {
                preds[j].push(i);
            }
        }
    }
    let entry: std::collections::HashSet<usize> = plan.entries.iter().filter_map(|g| index.get(g).copied()).collect();
    let mut fact_in = vec![true; n];
    let out = |i: usize, fin: &[bool]| gen[i] || (fin[i] && !kill[i]);
    loop {
        let mut changed = false;
        for i in 0..n {
            let v = !entry.contains(&i) && !preds[i].is_empty() && preds[i].iter().all(|&p| out(p, &fact_in));
            if v != fact_in[i] {
                fact_in[i] = v;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    fact_in
}

/// Legacy SSE forms whose destination XMM register is replaced whole (no bit of it kept).
fn whole_xmm_write(ins: &iced_x86::Instruction) -> bool {
    use iced_x86::{Mnemonic as M, OpKind};
    match ins.mnemonic() {
        M::Movaps | M::Movups | M::Movapd | M::Movupd | M::Movdqa | M::Movdqu | M::Lddqu | M::Movntdqa | M::Cvtdq2ps | M::Cvtps2dq
        | M::Cvttps2dq | M::Cvtps2pd | M::Cvtpd2ps | M::Cvtdq2pd | M::Cvtpd2dq | M::Cvttpd2dq | M::Pshufd | M::Pshuflw | M::Pshufhw
        | M::Movq | M::Movd | M::Sqrtps | M::Sqrtpd | M::Rcpps | M::Rsqrtps | M::Roundps | M::Roundpd | M::Movddup | M::Movshdup
        | M::Movsldup | M::Pmovzxbw | M::Pmovzxbd | M::Pmovzxbq | M::Pmovzxwd | M::Pmovzxwq | M::Pmovzxdq | M::Pmovsxbw | M::Pmovsxbd
        | M::Pmovsxbq | M::Pmovsxwd | M::Pmovsxwq | M::Pmovsxdq | M::Pabsb | M::Pabsw | M::Pabsd | M::Phminposuw => ins.op0_kind() == OpKind::Register,
        // the load forms zero the rest; the register forms merge
        M::Movss | M::Movsd => ins.op0_kind() == OpKind::Register && ins.op1_kind() == OpKind::Memory,
        _ => false,
    }
}

/// The translation of `plan` for native address `at`. `call_target` gives the address a direct
/// call to a guest function goes to (its translation, or the guest function itself).
fn emit_function(source: &[u8], plan: &FPlan, at: usize, env: Option<&vex::Env>, call_target: &dyn Fn(usize) -> usize) -> Option<FStub> {
    emit_linked(source, plan, at, env, call_target, &|_| None)
}

/// `emit_function` whose jumps out of the translation go to `exit_target(target)` when it gives
/// one (the target's translation), else to the guest (listed in `exits`).
fn emit_linked(source: &[u8], plan: &FPlan, at: usize, env: Option<&vex::Env>, call_target: &dyn Fn(usize) -> usize,
    exit_target: &dyn Fn(usize) -> Option<usize>) -> Option<FStub> {
    let items = &plan.items;
    let index: HashMap<usize, usize> = items.iter().enumerate().map(|(i, it)| (it.guest, i)).collect();
    let glue_after = |i: usize| -> Option<usize> {
        let it = &items[i];
        let next = it.guest + it.len;
        (it.falls() && items.get(i + 1).map(|n| n.guest) != Some(next)).then_some(next)
    };
    // Upper-YMM bank entries known to be zero before each item (`vex::lower_with`): carried
    // down straight-line runs, from nothing at the first item, a jump target, an item the one
    // before does not fall into, and after a call (direct or not: the callee may leave any
    // upper half) or an indirect jump. Legacy SSE, GPR code and branches leave the bank alone.
    // None in a function with an indirect jump (a jump table may aim anywhere in it).
    let targets: std::collections::HashSet<usize> = items.iter().filter_map(|it| match it.kind { F::Jump { target, .. } => Some(target), _ => None }).collect();
    let elide = !items.iter().any(|it| matches!(it.kind, F::IndJmp { .. })) && known_zero_on();
    let keeps_bank = |it: &FItem| -> bool {
        match it.kind {
            F::Copy { .. } => {
                let bytes = &source[it.guest - plan.begin..it.guest - plan.begin + it.len];
                let ins = iced_x86::Decoder::with_ip(64, bytes, it.guest as u64, iced_x86::DecoderOptions::NONE).decode();
                !ins.is_invalid() && matches!(ins.flow_control(), iced_x86::FlowControl::Next | iced_x86::FlowControl::ConditionalBranch)
            }
            F::Jump { .. } | F::Bmi(_) | F::Bitcount { .. } | F::MovbeLoad { .. } | F::MovbeStore { .. } | F::Wait { .. } | F::Vex(_) => true,
            F::Call { .. } | F::IndJmp { .. } => false,
        }
    };
    // XMM registers free as scratch at each item
    let xdead: Vec<u16> = if elide && dead_uppers_on() { dead_xmm(source, plan, &index) } else { vec![0; items.len()] };
    let xdead_of = |it: &FItem| index.get(&it.guest).map_or(0, |&i| xdead[i]);
    // MXCSR's exception masks known set before each item (a check on every path, no write since)
    let masked: Vec<bool> = if elide && dead_uppers_on() { masks_set(source, plan, &index) } else { vec![false; items.len()] };
    let masked_of = |it: &FItem| index.get(&it.guest).is_some_and(|&i| masked[i]);
    // (size, known-zero mask after the item given `k` before it)
    let size_of = |it: &FItem, native: usize, k: u16| -> Option<(usize, u16)> {
        Some(match it.kind {
            F::Copy { .. } => (it.len, k),
            F::Call { .. } | F::Jump { cond: None, .. } => (5, k),
            F::Jump { cond: Some(_), .. } => (6, k),
            F::Vex(v) => {
                let l = vex::lower_facts(&v, env?, native, it.guest + it.len, k, xdead_of(it), masked_of(it))?;
                (l.code.len(), vex::known_after(k, &l))
            }
            F::Bmi(b) => (bmi::emit_inline(&b, native, it.guest + it.len)?.code.len(), k),
            F::Bitcount { trailing, wide, dst, src } => {
                let (mut c, mut b) = (Vec::new(), Vec::new());
                region::bitcount(&mut c, &mut b, trailing, wide, dst, src);
                (c.len(), k)
            }
            F::MovbeLoad { dst, wide, .. } => (it.len + usize::from(wide || dst >= 8), k),
            F::MovbeStore { src, wide, .. } => (it.len + 2 + 2 * usize::from(wide || src >= 8), k),
            F::Wait { .. } => (3, k),
            F::IndJmp { .. } => (it.len + INDIRECT_TAIL, k),
        })
    };
    // Upper halves no path observes after each item (`dead_uppers`): a VEX.128 write leaves them
    // as they were instead of zeroing them (lowered as if known zero).
    let dead: Vec<u16> = if elide && dead_uppers_on() { dead_uppers(source, plan, env, &index)? } else { vec![0; items.len()] };
    // Pass 1: offsets (no size depends on an address), the known-zero masks and the fused
    // boundaries (`fuse_bank_on`): `fused[i]`: item i's `enter` and item i-1's `leave` left out.
    let mut offsets = HashMap::with_capacity(items.len());
    let mut known: Vec<u16> = vec![0; items.len()];
    let fuse = fuse_bank_on();
    let pauses = slow_pauses(plan.begin);
    let enter = env.map(vex::enter_bytes).unwrap_or_default();
    let mut fused: Vec<bool> = vec![false; items.len()];
    let mut leave_goes = false;
    let mut size = 0usize;
    let mut carried = 0u16;
    for (i, it) in items.iter().enumerate() {
        let fell_in = i > 0 && items[i - 1].falls() && items[i - 1].guest + items[i - 1].len == it.guest && keeps_bank(&items[i - 1]);
        let k = if elide && fell_in && !targets.contains(&it.guest) { carried } else { 0 };
        known[i] = k | dead[i];
        let lowered = match (fuse, it.kind) {
            (true, F::Vex(v)) => vex::lower_facts(&v, env?, at + size, it.guest + it.len, known[i], xdead_of(it), masked_of(it)),
            _ => None,
        };
        fused[i] = leave_goes && fell_in && !targets.contains(&it.guest) && lowered.as_ref().is_some_and(|l| enter_may_go(l, &enter));
        if fused[i] {
            size -= vex::LEAVE.len();
        }
        leave_goes = lowered.as_ref().is_some_and(leave_may_go);
        offsets.insert(it.guest, size);
        if matches!(it.kind, F::Vex(_)) {
            size += 2 * pauses;
        }
        size += exit_pad(it, at + size);
        let (n, after) = size_of(it, at + size, known[i])?;
        // entries left unzeroed because dead are not known zero after
        carried = after & !(dead[i] & !k);
        size += n - if fused[i] { enter.len() } else { 0 };
        if let Some(next) = glue_after(i) {
            size += if index.contains_key(&next) { 5 } else { 12 };
        }
    }
    let native_of = |guest: usize| offsets.get(&guest).map(|o| at + o);
    let mut code: Vec<u8> = Vec::with_capacity(size);
    let mut map = Vec::with_capacity(items.len());
    let mut restore = Vec::new();
    let mut stay_out = Vec::new();
    let mut exits = Vec::new();
    let mut entered = Vec::new();
    let rel = |code: &mut Vec<u8>, bytes: &[u8], target: usize| -> Option<()> {
        code.extend_from_slice(bytes);
        let end = at + code.len();
        let field = code.len() - 4;
        code[field..].copy_from_slice(&frel32(end, target)?);
        Some(())
    };
    for (i, it) in items.iter().enumerate() {
        let offset = code.len();
        if offsets.get(&it.guest) != Some(&offset) {
            return None;
        }
        map.push((offset, it.guest));
        let bytes = &source[it.guest - plan.begin..it.guest - plan.begin + it.len];
        match it.kind {
            F::Copy { rip, .. } => {
                code.extend_from_slice(bytes);
                if let Some(k) = rip {
                    let displacement = i32::from_le_bytes(bytes.get(k..k + 4)?.try_into().ok()?);
                    let target = (it.guest + it.len).checked_add_signed(displacement as isize)?;
                    let value = frel32(at + offset + it.len, target)?;
                    code[offset + k..offset + k + 4].copy_from_slice(&value);
                }
            }
            F::Call { target } => {
                let pad = exit_pad(it, at + code.len());
                code.extend(std::iter::repeat_n(0x90, pad));
                let offset = code.len();
                // a callee with no translation (yet) is linked like an exit jump
                let to = match call_target(target) {
                    to if to != target => to,
                    // until then, a call the loader routes goes to the route's entry
                    _ => exit_target(target).unwrap_or_else(|| {
                        exits.push((offset + 1, target, true));
                        call_fallback(target)
                    }),
                };
                rel(&mut code, &[0xe8, 0, 0, 0, 0], to)?
            }
            F::Jump { cond, target } => {
                let pad = exit_pad(it, at + code.len());
                code.extend(std::iter::repeat_n(0x90, pad));
                let offset = code.len();
                let to = match native_of(target) {
                    Some(to) => to,
                    None => exit_target(target).unwrap_or_else(|| {
                        exits.push((offset + if cond.is_some() { 2 } else { 1 }, target, false));
                        target
                    }),
                };
                match cond {
                    Some(cc) => rel(&mut code, &[0x0f, 0x80 | cc, 0, 0, 0, 0], to)?,
                    // A jump out of the function is the guest's own (a tail call after an
                    // epilogue, or a jump to another fragment): kept a JMP, as the unwinder saw it.
                    None => rel(&mut code, &[0xe9, 0, 0, 0, 0], to)?,
                }
            }
            F::Vex(v) => {
                // the item starts here (with RAX holding the block when fused)
                if fused[i] {
                    entered.push(offset);
                }
                for _ in 0..pauses {
                    code.extend_from_slice(&[0xf3, 0x90]); // pause: `slow_pauses`
                }
                let body_at = code.len();
                // a fused boundary before: lowered where its `enter` would begin, which is left out
                let skip = if fused[i] { enter.len() } else { 0 };
                let body = vex::lower_facts(&v, env?, at + body_at - skip, it.guest + it.len, known[i], xdead[i], masked[i])?;
                let end = body.code.len() - if fused.get(i + 1) == Some(&true) { vex::LEAVE.len() } else { 0 };
                stay_out.extend(body.stay_out.iter().map(|p| body_at + p - skip));
                for (point, registers) in body.faults {
                    map.push((body_at + point - skip, it.guest));
                    if !registers.is_empty() {
                        restore.push((body_at + point - skip, registers));
                    }
                }
                code.extend_from_slice(&body.code[skip..end]);
            }
            F::Bmi(b) => {
                let body = bmi::emit_inline(&b, at + offset, it.guest + it.len)?;
                if let Some(load) = body.load {
                    map.push((offset + load, it.guest));
                }
                code.extend_from_slice(&body.code);
            }
            F::Bitcount { trailing, wide, dst, src } => {
                let mut b = Vec::new();
                region::bitcount(&mut code, &mut b, trailing, wide, dst, src);
            }
            F::MovbeLoad { op, rip, wide, dst } => {
                code.extend_from_slice(&bytes[..op]);
                code.push(0x8b);
                code.extend_from_slice(&bytes[op + 3..]);
                let mov_len = it.len - 2;
                if let Some(k) = rip {
                    let displacement = i32::from_le_bytes(bytes.get(k..k + 4)?.try_into().ok()?);
                    let target = (it.guest + it.len).checked_add_signed(displacement as isize)?;
                    let value = frel32(at + offset + mov_len, target)?;
                    code[offset + k - 2..offset + k + 2].copy_from_slice(&value);
                }
                let rex = 0x40 | if wide { 8 } else { 0 } | (dst >> 3);
                if rex != 0x40 {
                    code.push(rex);
                }
                code.extend_from_slice(&[0x0f, 0xc8 | (dst & 7)]);
            }
            F::MovbeStore { op, wide, src } => {
                let rex = 0x40 | if wide { 8 } else { 0 } | (src >> 3);
                let bswap = |code: &mut Vec<u8>| {
                    if rex != 0x40 {
                        code.push(rex);
                    }
                    code.extend_from_slice(&[0x0f, 0xc8 | (src & 7)]);
                };
                bswap(&mut code);
                code.extend_from_slice(&bytes[..op]);
                code.push(0x89);
                code.extend_from_slice(&bytes[op + 3..]);
                bswap(&mut code);
            }
            F::Wait { pause } => code.extend_from_slice(if pause { &[0xf3, 0x90, 0x90] } else { &[0x90, 0x90, 0x90] }),
            F::IndJmp { modrm, rip } => {
                // push r/m64 (FF /6): the same operand as the jmp (FF /4), read before RSP moves
                code.extend_from_slice(bytes);
                code[offset + modrm] = code[offset + modrm] & 0xc7 | 6 << 3;
                if let Some(k) = rip {
                    let displacement = i32::from_le_bytes(bytes.get(k..k + 4)?.try_into().ok()?);
                    let target = (it.guest + it.len).checked_add_signed(displacement as isize)?;
                    let value = frel32(at + offset + it.len, target)?;
                    code[offset + k..offset + k + 4].copy_from_slice(&value);
                }
                code.extend_from_slice(&indirect_tail());
            }
        }
        let pad = exit_pad(it, at + offset);
        let trim = if fused[i] { enter.len() } else { 0 } + if fused.get(i + 1) == Some(&true) { vex::LEAVE.len() } else { 0 };
        let slowed = if matches!(it.kind, F::Vex(_)) { 2 * pauses } else { 0 };
        if code.len() - offset + trim != slowed + pad + size_of(it, at + offset + pad, known[i])?.0 {
            return None;
        }
        if let Some(next) = glue_after(i) {
            // Fall-through to an instruction laid out elsewhere, or out of the function (jo/jno:
            // an unconditional transfer no unwinder takes for an epilogue's tail jump).
            map.push((code.len(), next));
            match native_of(next) {
                Some(to) => rel(&mut code, &[0xe9, 0, 0, 0, 0], to)?,
                None => {
                    rel(&mut code, &[0x0f, 0x80, 0, 0, 0, 0], next)?;
                    rel(&mut code, &[0x0f, 0x81, 0, 0, 0, 0], next)?;
                }
            }
        }
    }
    if code.len() != size {
        return None;
    }
    map.sort_unstable();
    map.dedup_by_key(|p| p.0);
    let mut inner_only: std::collections::HashSet<usize> = items.iter().zip(&masked).filter(|(_, &m)| m).map(|(it, _)| it.guest).collect();
    // For the fused starts, a stub that does the `enter` the translation left out: what enters
    // there from outside goes through it.
    let mut bank_stubs: HashMap<usize, usize> = HashMap::new();
    for (it, _) in items.iter().zip(&fused).filter(|(_, &f)| f) {
        let start = code.len();
        code.extend_from_slice(&enter);
        rel(&mut code, &[0xe9, 0, 0, 0, 0], at + offsets[&it.guest])?;
        bank_stubs.insert(it.guest, start);
    }
    // entry stubs for the inner-only instructions that trap on Westmere
    let mut entry_stubs = HashMap::new();
    for it in items.iter().filter(|it| inner_only.contains(&it.guest)) {
        let bytes = &source[it.guest - plan.begin..it.guest - plan.begin + it.len];
        let ins = iced_x86::Decoder::with_ip(64, bytes, it.guest as u64, iced_x86::DecoderOptions::NONE).decode();
        if ins.is_invalid() || !traps_on_westmere(&ins) {
            continue;
        }
        let start = code.len();
        let to = bank_stubs.get(&it.guest).map_or(at + offsets[&it.guest], |&b| at + b);
        let (stub, ud) = entry_stub(at + start, to)?;
        code.extend_from_slice(&stub);
        map.push((start + ud, it.guest));
        stay_out.push(start + ud);
        entry_stubs.insert(it.guest, start);
    }
    // the other fused starts: entered from outside through their bank stub only
    for (&g, &b) in &bank_stubs {
        if inner_only.insert(g) {
            entry_stubs.insert(g, b);
        }
    }
    map.sort_unstable();
    map.dedup_by_key(|p| p.0);
    stay_out.sort_unstable();
    Some(FStub { code, map, restore, stay_out, inner_only, entry_stubs, offsets, exits, entered })
}

/// The guest function's UNWIND_INFO (`info`: header and codes) for its translation: each
/// prologue offset moved to the translated instruction at that guest offset. None for version 2,
/// any flag (handler, chain), or an offset past 255.
fn remap_unwind_info(info: &[u8], native_offset: &dyn Fn(usize) -> Option<usize>) -> Option<Vec<u8>> {
    let (version, flags, prolog, count, frame) = (info[0] & 7, info[0] >> 3, info[1] as usize, info[2] as usize, info[3]);
    if version != 1 || flags != 0 {
        return None;
    }
    let mut codes = info.get(4..4 + 2 * count)?.to_vec();
    let at = |o: usize| -> Option<u8> { if o == 0 { Some(0) } else { u8::try_from(native_offset(o)?).ok() } };
    let mut i = 0;
    while i < count {
        let slots = region::unwind_slots(codes[2 * i + 1] & 15, codes[2 * i + 1] >> 4)?;
        codes[2 * i] = at(codes[2 * i] as usize)?;
        i += slots;
    }
    let mut out = vec![1, at(prolog)?, count as u8, frame];
    out.extend_from_slice(&codes);
    if count % 2 == 1 {
        out.extend_from_slice(&[0, 0]);
    }
    Some(out)
}

/// Translated functions: guest begin -> native entry.
static FUNCTIONS: OnceLock<RwLock<HashMap<usize, usize>>> = OnceLock::new();
/// Guest functions tried (translated or refused), by begin.
static TRIED: OnceLock<Mutex<std::collections::HashSet<usize>>> = OnceLock::new();

/// Per guest function: (translations made, the trap addresses its translations must reach).
static SEEDS: OnceLock<Mutex<HashMap<usize, (u32, Vec<usize>)>>> = OnceLock::new();
const RETRANSLATIONS: u32 = 4096;
static FN_TRANSLATED: AtomicUsize = AtomicUsize::new(0);
static FN_REFUSED: AtomicUsize = AtomicUsize::new(0);
static FN_PATCHED: AtomicUsize = AtomicUsize::new(0);
/// Main-image RVAs of functions translated in this run (for the persisted list).
static NEW_RVAS: Mutex<Vec<u32>> = Mutex::new(Vec::new());

fn functions() -> &'static RwLock<HashMap<usize, usize>> {
    FUNCTIONS.get_or_init(|| RwLock::new(HashMap::new()))
}

/// `XCL_WESTMERE_BLOCKS=functions`.
pub fn functions_mode() -> bool {
    #[cfg(test)]
    if TEST_FUNCTIONS.with(|on| on.get()) {
        return true;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("XCL_WESTMERE_BLOCKS").is_ok_and(|v| v.trim() == "functions"))
}

/// Function counters: (translated, refused, entry jumps written).
pub fn function_counts() -> (usize, usize, usize) {
    (FN_TRANSLATED.load(Ordering::Relaxed), FN_REFUSED.load(Ordering::Relaxed), FN_PATCHED.load(Ordering::Relaxed))
}

/// `XCL_WESTMERE_FUNCTION_ONLY=<file>` (bisection): only the main-image functions whose RVAs
/// (hex, one per line) it lists are translated; another image's only with
/// `XCL_WESTMERE_FUNCTION_DLLS=1`.
fn allowed(image: usize, rva: u32) -> bool {
    static ONLY: OnceLock<Option<std::collections::HashSet<u32>>> = OnceLock::new();
    let only = ONLY.get_or_init(|| {
        let path = std::env::var_os("XCL_WESTMERE_FUNCTION_ONLY")?;
        let Ok(text) = std::fs::read_to_string(&path) else {
            // a filter that cannot be read translates nothing (never everything)
            crate::xlog_info!("WESTMERE_FUNCTIONS: filter {path:?} unreadable: no function translated");
            return Some(Default::default());
        };
        let set: std::collections::HashSet<u32> = text.lines().filter_map(|l| u32::from_str_radix(l.trim(), 16).ok()).collect();
        crate::xlog_info!("WESTMERE_FUNCTIONS: filter {path:?} allows {} functions", set.len());
        Some(set)
    });
    let Some(only) = only else { return true };
    if crate::modules::main_module().is_some_and(|m| m.base == image) {
        only.contains(&rva)
    } else {
        std::env::var("XCL_WESTMERE_FUNCTION_DLLS").is_ok_and(|v| v == "1")
    }
}

/// The guest bytes of `begin..end`, as the file has them where a hot region replaced them.
/// Guest bytes the engine replaced in place with a jump to a stub or a UD2 (BMI stubs, bit-count
/// sites), by address: function translations plan from them (S99: a translation that read
/// `jmp stub` left for the stub, which went on in the guest, and the rest of the function ran
/// natively through its traps). Only forms the translations lower themselves are recorded.
static PATCHED_ORIGINALS: RwLock<std::collections::BTreeMap<usize, Box<[u8]>>> = RwLock::new(std::collections::BTreeMap::new());

/// Records `original` as the guest's bytes at `at` before the engine patches them, when the
/// translations lower that instruction themselves (BMI, register-form LZCNT/TZCNT); others stay
/// as patched (their trap or stub runs them).
pub(crate) fn record_patched_original(at: usize, original: &[u8]) {
    let at = normalize_guest_addr(at);
    let lowered = bmi::decode(original).is_some_and(|b| b.len == original.len())
        || region::decode_bitcount(original).is_some_and(|d| d.4 == original.len() && d.2 != 4);
    if lowered {
        if let Ok(mut map) = PATCHED_ORIGINALS.write() {
            map.insert(at, original.into());
        }
    }
}

/// Guest call targets the loader routes direct calls to (`call target` rewritten to `call
/// entry`, an entry that runs the callee's TLS prefix and goes on in the guest): a translated
/// call goes to the callee's translation when there is one, else to the route's entry.
static ROUTED_CALLS: RwLock<Option<HashMap<usize, usize>>> = RwLock::new(None);
/// The routed call sites: (site, guest target, route entry).
static ROUTED_SITES: Mutex<Vec<(usize, usize, usize)>> = Mutex::new(Vec::new());

/// A direct call at `site` (guest bytes `original`, `call target`) the loader rewrote to call
/// `entry`.
pub(crate) fn record_routed_call(site: usize, original: [u8; 5], target: usize, entry: usize) {
    let (site, target) = (normalize_guest_addr(site), normalize_guest_addr(target));
    if let Ok(mut map) = PATCHED_ORIGINALS.write() {
        map.insert(site, Box::new(original));
    }
    if let Ok(mut routes) = ROUTED_CALLS.write() {
        routes.get_or_insert_with(HashMap::new).insert(target, entry);
    }
    if let Ok(mut sites) = ROUTED_SITES.lock() {
        sites.push((site, target, entry));
    }
}

/// Where a translated direct call to guest `target` goes when the callee has no translation.
fn call_fallback(target: usize) -> usize {
    let target = normalize_guest_addr(target);
    if entry_jump_forbidden(target) {
        return target;
    }
    ROUTED_CALLS.read().ok().and_then(|r| r.as_ref().and_then(|r| r.get(&target).copied())).unwrap_or(target)
}

pub(crate) fn guest_source(begin: usize, end: usize) -> Vec<u8> {
    let (begin, end) = (normalize_guest_addr(begin), normalize_guest_addr(end));
    let mut out = unsafe { std::slice::from_raw_parts(begin as *const u8, end - begin) }.to_vec();
    // entries this engine patched with `jmp translation`: the guest's bytes there
    if let Ok(map) = ENTRY_ORIGINALS.read() {
        if let Some(map) = map.as_ref() {
            let mut overlay = |at: usize, original: &[u8; 5], jump: &[u8; 5]| {
                if at + 5 > begin && at < end && unsafe { std::ptr::read_unaligned(at as *const [u8; 5]) } == *jump {
                    for (i, &b) in original.iter().enumerate() {
                        if let Some(o) = (at + i).checked_sub(begin).and_then(|o| out.get_mut(o)) {
                            *o = b;
                        }
                    }
                }
            };
            // the range's own addresses when fewer than the recorded entries
            if end - begin + 4 < map.len() {
                for at in begin.saturating_sub(4)..end {
                    if let Some((original, jump)) = map.get(&at) {
                        overlay(at, original, jump);
                    }
                }
            } else {
                for (&at, (original, jump)) in map {
                    overlay(at, original, jump);
                }
            }
        }
    }
    let mut i = 0;
    while i < out.len() {
        match region::original_run(begin + i) {
            Some(run) if !run.is_empty() => {
                let n = run.len().min(out.len() - i);
                out[i..i + n].copy_from_slice(&run[..n]);
                i += n;
            }
            _ => i += 1,
        }
    }
    // in-place patches (BMI stub jumps, bit-count UD2s) still in place: the guest's bytes
    if let Ok(map) = PATCHED_ORIGINALS.read() {
        for (&at, original) in map.range(begin.saturating_sub(15)..end) {
            let live = unsafe { std::slice::from_raw_parts(at as *const u8, original.len()) };
            if live == &original[..] {
                continue;
            }
            for (k, &b) in original.iter().enumerate() {
                if let Some(o) = (at + k).checked_sub(begin).filter(|&o| o < out.len()) {
                    out[o] = b;
                }
            }
        }
    }
    // a function the host layer detoured (its entry `jmp relay`): the guest's displaced bytes
    if out.len() >= 5 && out[0] == 0xe9 {
        if let Some(original) = detour_original(begin) {
            let n = original.len().min(out.len());
            out[..n].copy_from_slice(&original[..n]);
        }
    }
    out
}

/// Title functions the host layer detoured (`larp_loader::detour`, e.g. the render-state
/// setters VODKA runs again for its added recording threads): begin -> displaced length. Their
/// bodies are translated from the guest's bytes (S122: 48 of them were refused, their bodies ran
/// natively with every VEX instruction trapping, the recording workers' top emulation), but the
/// hook keeps the entry: those first bytes get no translation and no entry jump, and calls to
/// `begin` from translations keep going to the guest address, through the hook. The copy's jump
/// back to `begin + len` lands in the guest, whose first trap enters the translation.
static DETOURED: RwLock<std::collections::BTreeMap<usize, (usize, usize)>> = RwLock::new(std::collections::BTreeMap::new());
static DETOURS_RETARGETED: AtomicUsize = AtomicUsize::new(0);

/// Once the detoured function at `begin` is translated: the copy's jump back (`jmp [rip+0]` to
/// `begin + len`, the 8-byte target at `field` in the host layer's relay page) goes to the
/// translation of `begin + len` instead, so a call no longer comes back into the guest to trap
/// into it (S125: such re-entry traps were a quarter of all traps). The hook still runs first on
/// every call; only where its copy goes on changes, to code that does the same. One 8-byte
/// store inside a cache line (atomic): a thread taking the jump meanwhile goes either way. Only
/// while the target is still `begin + len`.
fn retarget_detour(begin: usize) {
    let begin = normalize_guest_addr(begin);
    let Some((len, field)) = DETOURED.read().ok().and_then(|m| m.get(&begin).copied()) else { return };
    let Some(native) = translated_at(begin + len) else { return };
    if field / 64 != (field + 7) / 64 || unsafe { std::ptr::read_unaligned(field as *const u64) } as usize != begin + len {
        return;
    }
    let done = unsafe {
        crate::larp::writable(field, 8, |b| {
            std::arch::asm!("mov qword ptr [{p}], {v}", p = in(reg) b.as_mut_ptr(), v = in(reg) native as u64, options(nostack, preserves_flags));
        })
    };
    if done.is_ok() {
        let n = DETOURS_RETARGETED.fetch_add(1, Ordering::Relaxed) + 1;
        if n <= 4 || n.is_power_of_two() {
            crate::xlog_info!("WESTMERE_FUNCTIONS: {n} detours go on in their translation (last {})", crate::modules::describe_address(begin));
        }
    }
}

/// Whether guest `g` lies in the displaced bytes of a detoured function (`DETOURED`).
fn detoured(g: usize) -> bool {
    let g = normalize_guest_addr(g);
    DETOURED.read().ok().is_some_and(|m| m.range(..=g).next_back().is_some_and(|(&b, &(n, _))| g < b + n))
}

/// The guest's first bytes of the function at `begin` if the host layer detoured it, read from
/// its relay page (and recorded in `DETOURED`).
fn detour_original(begin: usize) -> Option<Vec<u8>> {
    let begin = normalize_guest_addr(begin);
    let entry = unsafe { std::ptr::read_unaligned(begin as *const [u8; DETOUR_MOST]) };
    if entry[0] != 0xe9 {
        return None;
    }
    let relay = normalize_guest_addr((begin + 5).wrapping_add_signed(i32::from_le_bytes(entry[1..5].try_into().ok()?) as isize));
    if !crate::compat::gpu::shader::readable(relay, DETOUR_SLOT) {
        return None;
    }
    let at_relay = unsafe { std::slice::from_raw_parts(relay as *const u8, DETOUR_SLOT) };
    let original = detour_displaced(begin, &entry, relay, at_relay)?;
    if let Ok(mut map) = DETOURED.write() {
        map.insert(begin, (original.len(), relay + 14 + original.len() + 6));
    }
    Some(original)
}

/// `larp_loader::detour`'s layout: at most 19 bytes displaced; the relay `jmp [rip+0]` (6 bytes)
/// and its 8-byte address, the copy, the same jump back.
const DETOUR_MOST: usize = 19;
const DETOUR_SLOT: usize = 14 + DETOUR_MOST + 14;
const FAR_JUMP: [u8; 6] = [0xff, 0x25, 0, 0, 0, 0];

/// The displaced bytes as the guest had them, given the function's live bytes at `begin`
/// (`jmp relay`, then INT3s over the rest of the displaced instructions) and the bytes at
/// `relay`: `jmp [rip+0]` to the hook, the copy (its RIP-relative and `call rel32` fields re-aimed
/// from the copy's address at the same targets), `jmp [rip+0]` to `begin + len`. Each field is
/// aimed back from `begin`; the result decodes at `begin` to the copy's instructions with the
/// same lengths, memory targets and branch targets, or None.
fn detour_displaced(begin: usize, entry: &[u8], relay: usize, at_relay: &[u8]) -> Option<Vec<u8>> {
    use iced_x86::{Decoder, DecoderOptions, FlowControl};
    let begin = normalize_guest_addr(begin);
    if entry.len() < DETOUR_MOST || at_relay.len() < DETOUR_SLOT || entry[0] != 0xe9 || at_relay[..6] != FAR_JUMP {
        return None;
    }
    if normalize_guest_addr((begin + 5).wrapping_add_signed(i32::from_le_bytes(entry[1..5].try_into().ok()?) as isize)) != relay {
        return None;
    }
    let copy = relay + 14;
    let back = |n: usize| at_relay[14 + n..20 + n] == FAR_JUMP
        && normalize_guest_addr(u64::from_le_bytes(at_relay[20 + n..28 + n].try_into().unwrap()) as usize) == begin + n;
    let len = (5..=DETOUR_MOST).find(|&n| back(n) && entry[5..n].iter().all(|&b| b == 0xcc))?;
    let copied = &at_relay[14..14 + len];
    let mut out = copied.to_vec();
    let mut decoder = Decoder::with_ip(64, copied, copy as u64, DecoderOptions::NONE);
    let mut off = 0;
    while off < len {
        let ins = decoder.decode();
        let n = ins.len();
        if ins.is_invalid() || off + n > len {
            return None;
        }
        let aim = |target: usize, field: usize, next: usize, out: &mut Vec<u8>| -> Option<()> {
            let (target, next) = (normalize_guest_addr(target), normalize_guest_addr(next));
            let rel = i32::try_from(target as i64 - next as i64).ok()?;
            out[field..field + 4].copy_from_slice(&rel.to_le_bytes());
            Some(())
        };
        if copied[off] == 0xe8 && n == 5 {
            aim(ins.near_branch_target() as usize, off + 1, begin + off + 5, &mut out)?;
        } else if ins.flow_control() != FlowControl::Next {
            return None;
        } else if ins.is_ip_rel_memory_operand() {
            let offsets = decoder.get_constant_offsets(&ins);
            if offsets.displacement_size() != 4 {
                return None;
            }
            aim(ins.ip_rel_memory_address() as usize, off + offsets.displacement_offset(), begin + off + n, &mut out)?;
        }
        off += n;
    }
    // the same instructions at `begin`, aimed at the same places
    let mut a = Decoder::with_ip(64, copied, copy as u64, DecoderOptions::NONE);
    let mut b = Decoder::with_ip(64, &out, begin as u64, DecoderOptions::NONE);
    while a.can_decode() {
        let (x, y) = (a.decode(), b.decode());
        if x.len() != y.len() || x.code() != y.code() || x.is_invalid() || y.is_invalid()
            || (x.is_ip_rel_memory_operand() && normalize_guest_addr(x.ip_rel_memory_address() as usize) != normalize_guest_addr(y.ip_rel_memory_address() as usize))
            || (x.flow_control() == FlowControl::Call && normalize_guest_addr(x.near_branch_target() as usize) != normalize_guest_addr(y.near_branch_target() as usize))
        {
            return None;
        }
    }
    Some(out)
}

/// Translate the guest function `entry` (begin, end, unwind RVAs of `image`); `seeds`: more
/// instruction starts (the trapping one). Some(entry patchable), or None when refused.
fn translate_function(chunks: &mut Vec<Chunk>, image: usize, entry: [u32; 3], seeds: &[usize]) -> Option<bool> {
    let image = normalize_guest_addr(image);
    let [b, e, unwind] = entry;
    let (begin, end) = (image + b as usize, image + e as usize);
    let new_seeds = seeds;
    // Once a function is translated, a trap or an indirect jump that lands where its translation
    // does not reach (an interpreter's handlers) gets a fragment: the code reachable from there
    // (at most RETRANSLATIONS per function). Older translations stay: threads may be in them.
    let seeds: Vec<usize> = {
        let mut seen = SEEDS.get_or_init(Default::default).lock().ok()?;
        let entry = seen.entry(begin).or_insert((0, Vec::new()));
        if entry.0 > RETRANSLATIONS {
            return None;
        }
        entry.0 += 1;
        for &s in seeds {
            if !entry.1.contains(&s) {
                entry.1.push(s);
            }
        }
        entry.1.clone()
    };
    let first = SEEDS.get()?.lock().ok()?.get(&begin).is_some_and(|e| e.0 == 1);
    let seeds = &seeds[..];
    if !allowed(image, b) {
        return None;
    }
    let refuse = |why: String| -> Option<bool> {
        let n = FN_REFUSED.fetch_add(1, Ordering::Relaxed);
        if n < 48 {
            crate::xlog_info!("WESTMERE_FUNCTIONS: refused {}: {why}", crate::modules::describe_address(begin));
        }
        None
    };
    let info_at = (image + unwind as usize) as *const u8;
    let header = unsafe { std::slice::from_raw_parts(info_at, 4) };
    if header[0] & 7 != 1 || header[0] >> 3 != 0 {
        return refuse(format!("unwind version {} flags {:#x}", header[0] & 7, header[0] >> 3));
    }
    let guest_info = unsafe { std::slice::from_raw_parts(info_at, 4 + 2 * header[2] as usize) }.to_vec();
    let prolog = header[1] as usize;
    let source = guest_source(begin, end);
    if !first {
        // the body's unwind state everywhere: every code applies, an empty prologue
        let info = remap_unwind_info(&guest_info, &|_| Some(0))?;
        let reach = *new_seeds.first()?;
        return translate_piece(chunks, image, begin, end, &source, prolog, new_seeds, Mode::Fragment, Some(&info), reach);
    }
    let plan = match plan_function(&source, begin, end, prolog, seeds) {
        Ok(p) => p,
        Err(why) => return refuse(why),
    };
    if prolog > 0 && !plan.items.iter().any(|it| it.guest == begin + prolog) {
        let shown: Vec<String> = plan.items.iter().take_while(|it| it.guest < begin + prolog + 8).map(|it| format!("+{:x}:{:02x?}", it.guest - begin, &source[it.guest - begin..it.guest - begin + it.len])).collect();
        return refuse(format!("the prologue's end (+{prolog:#x}) is not an instruction start; planned {}", shown.join(" ")));
    }
    let env = if plan.items.iter().any(|i| matches!(i.kind, F::Vex(_))) { Some(crate::westmere_dispatch::hot_region_vex_env().ok()?) } else { None };
    let image_len = crate::modules::image_bytes_remaining(image)?;
    for attempt in 0..2 {
        if attempt == 1 || chunks.iter().all(|c| c.image != image) {
            chunks.push(Chunk::new(image, image_len)?);
        }
        let chunk = chunks.iter_mut().rev().find(|c| c.image == image)?;
        let at = chunk.rx + chunk.used.next_multiple_of(16);
        let known = valid_functions()?;
        // `XCL_WESTMERE_FUNCTION_NOCHAIN=1` (diagnosis): calls go to the guest function.
        let chain = !std::env::var("XCL_WESTMERE_FUNCTION_NOCHAIN").is_ok_and(|v| v == "1");
        let call_target = |g: usize| {
            let g = normalize_guest_addr(g);
            if chain && (!entry_jump_forbidden(g) || caller_relink_allowed(g)) { known.get(&g).copied().unwrap_or(g) } else { g }
        };
        let exit_target = |g: usize| {
            let g = normalize_guest_addr(g);
            if exit_links() && (!entry_jump_forbidden(g) || caller_relink_allowed(g)) { translated_at(g) } else { None }
        };
        let Some(stub) = emit_linked(&source, &plan, at, env.as_ref(), &call_target, &exit_target) else { return refuse("emit failed".into()) };
        let Some(info) = remap_unwind_info(&guest_info, &|o| stub.offsets.get(&(begin + o)).copied()) else {
            return refuse("prologue offsets past 255".into());
        };
        let info_at = (at + stub.code.len()).next_multiple_of(4);
        if info_at + info.len() > chunk.rx + CHUNK || chunk.count as usize >= MAX_ENTRIES {
            continue;
        }
        unsafe { chunk.write(at, &stub.code, info_at, &info) };
        let row = RuntimeFunction { begin: (at - chunk.rx) as u32, end: (at + stub.code.len() - chunk.rx) as u32, unwind: (info_at - chunk.rx) as u32 };
        let block: &'static Block = Box::leak(Box::new(Block {
            native: at, len: stub.code.len(), guest: begin, guest_end: end,
            map: stub.map.iter().map(|&(o, g)| (at + o, g)).collect(),
            restore: { let mut r: Vec<_> = stub.restore.iter().map(|(o, regs)| (at + o, regs.clone())).collect(); r.sort_unstable_by_key(|p| p.0); r },
            stay_out: stub_stay_out(&stub, at),
            entered: stub.entered.iter().map(|o| at + o).collect(),
        }));
        {
            let mut blocks = BLOCKS.write().ok()?;
            let i = blocks.partition_point(|b| b.native < at);
            blocks.insert(i, block);
        }
        chunk.add_function(row)?;
        chunk.set_used(info_at + info.len() - chunk.rx);
        {
            let mut cache = CACHE.get_or_init(|| RwLock::new(HashMap::new())).write().ok()?;
            for (&g, &o) in &stub.offsets {
                if detoured(g) {
                    cache.insert(g, None);
                } else if !stub.inner_only.contains(&g) {
                    cache.insert(g, Some(at + o));
                } else if let Some(&e) = stub.entry_stubs.get(&g) {
                    cache.insert(g, Some(at + e));
                }
            }
        }
        unsafe { link_exits(chunk, at, &stub.exits, &mut stub.offsets.keys().copied().filter(|&g| !detoured(g))) };
        if detoured(begin) {
            retarget_detour(begin);
        } else {
            functions().write().ok()?.insert(begin, at);
        }
        let n = FN_TRANSLATED.fetch_add(1, Ordering::Relaxed) + 1;
        if first && crate::modules::main_module().is_some_and(|m| m.base == image) {
            if let Ok(mut rvas) = NEW_RVAS.lock() {
                rvas.push(b);
            }
        }
        if n.is_power_of_two() && n >= 16 {
            let (t, r, p) = function_counts();
            crate::xlog_info!("WESTMERE_FUNCTIONS: {t} translated, {r} refused, {p} entry jumps; {} entries from traps, {} leaf entries found from calls", ENTERED.load(Ordering::Relaxed), LEAF_ENTRIES.load(Ordering::Relaxed));
        }
        return Some(plan.patchable && !detoured(begin));
    }
    None
}

/// Whether jumps out of a translation are linked to the target's translation
/// (`XCL_WESTMERE_EXIT_LINKS`, on unless "0").
fn exit_links() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("XCL_WESTMERE_EXIT_LINKS").is_ok_and(|v| v.trim() == "0"))
}

/// The translation entry for guest `g` (an exact-state point), if one is published and its
/// native address still lies in a live executable arena. A stale mapping is dropped.
fn translated_at(g: usize) -> Option<usize> {
    let g = normalize_guest_addr(g);
    let native = CACHE.get()?.read().ok()?.get(&g).copied().flatten()?;
    if translation_target_ok(native) {
        return Some(native);
    }
    reset_translation(g);
    None
}

thread_local! {
    /// Targets without unwind data that linked jumps or calls wait for (`drain_leaf_queue`).
    static LEAF_QUEUE: std::cell::RefCell<Vec<(usize, bool)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Translates the code without unwind data that this thread's new translations jump or call to
/// (at most 64 targets a trap), from each target, when it holds an instruction this host traps
/// on; their translations link the waiting jumps and calls.
fn drain_leaf_queue(chunks: &mut Vec<Chunk>) {
    for _ in 0..64 {
        let Some((target, call)) = LEAF_QUEUE.try_with(|q| q.borrow_mut().pop()).ok().flatten() else { return };
        let target = normalize_guest_addr(target);
        if translated_at(target).is_some() {
            continue;
        }
        if let Some((image, None)) = function_at(target) {
            let _ = translate_leaf_from(chunks, image, target, true);
            // a call target (an entry of the title's, not a place inside code) joins the
            // persisted list: the next start translates it at preload and may patch its entry
            if call && translated_at(target).is_some() {
                if let Some(m) = crate::modules::main_module().filter(|m| m.base == image) {
                    if let Ok(mut rvas) = NEW_RVAS.lock() {
                        rvas.push((target - m.base) as u32);
                    }
                }
            }
        }
    }
    let _ = LEAF_QUEUE.try_with(|q| q.borrow_mut().clear());
}

/// Exit jumps waiting for their target's translation: guest target -> (rel32 field, its RW alias).
static PENDING_LINKS: Mutex<Option<HashMap<usize, Vec<(usize, usize)>>>> = Mutex::new(None);
static EXIT_LINKS: AtomicUsize = AtomicUsize::new(0);

/// Points the exit jump whose rel32 field is at `field` (written through `rw`) at `native`, with
/// one 4-byte store (atomic: the field never crosses a cache line), so a thread running the jump
/// meanwhile takes either the guest target or its translation, which continue alike.
unsafe fn relink(field: usize, rw: usize, native: usize) {
    if !translation_target_ok(native) {
        return;
    }
    let Some(value) = frel32(field + 4, native) else { return };
    let value = u32::from_le_bytes(value);
    std::arch::asm!("mov dword ptr [{p}], {v:e}", p = in(reg) rw, v = in(reg) value, options(nostack, preserves_flags));
    let n = EXIT_LINKS.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() && n >= 1024 {
        crate::xlog_info!("WESTMERE_FUNCTIONS: {n} exit jumps linked to translations");
    }
}

/// After a translation at `at` (in `chunk`) is published with CACHE entries for `entries`: its
/// own exits to guest code that has no translation yet wait for one, and the exits of earlier
/// translations waiting for one of `entries` are linked to it. Called with CHUNKS locked.
/// Whether an exit's rel32 field at `field` may be rewritten while threads run it: one atomic
/// store inside one 16-byte instruction-fetch block (see `link_exits`).
fn relinkable(field: usize) -> bool {
    field / 16 == (field + 3) / 16
}

/// NOPs put before a direct call or jump that `item` emits at native `at` so its rel32 field is
/// `relinkable` (0 to 3; at the item's start, so a branch to the item runs them and its unwind
/// offsets stay where its instruction begins).
fn exit_pad(item: &FItem, at: usize) -> usize {
    let opcode = match item.kind {
        F::Call { .. } | F::Jump { cond: None, .. } => 1,
        F::Jump { cond: Some(_), .. } => 2,
        _ => return 0,
    };
    let field = at + opcode;
    if relinkable(field) { 0 } else { 16 - field % 16 }
}

unsafe fn link_exits(chunk: &Chunk, at: usize, exits: &[(usize, usize, bool)], entries: &mut dyn Iterator<Item = usize>) {
    if !exit_links() {
        return;
    }
    let Ok(mut pending) = PENDING_LINKS.lock() else { return };
    let pending = pending.get_or_insert_with(HashMap::new);
    for &(offset, target, call) in exits {
        let target = normalize_guest_addr(target);
        if entry_jump_forbidden(target) && !caller_relink_allowed(target) {
            continue;
        }
        let field = at + offset;
        // One atomic store, and inside one 16-byte instruction-fetch block: a field across a
        // block boundary can be fetched half before and half after the store by a thread running
        // the jump (a torn target, a jump anywhere). Such a jump stays a jump to the guest.
        if !relinkable(field) {
            continue;
        }
        let rw = chunk.rw + (field - chunk.rx);
        match translated_at(target) {
            Some(native) => relink(field, rw, native),
            None => {
                let waiting = pending.entry(target).or_default();
                // code without unwind data (a leaf function the title calls, a piece of a split
                // function) is translated from there once the current trap's work is done
                if waiting.is_empty() && leaf_code() && function_at(target).is_some_and(|(_, entry)| entry.is_none()) {
                    let _ = LEAF_QUEUE.try_with(|q| q.borrow_mut().push((target, call)));
                }
                waiting.push((field, rw));
            }
        }
    }
    for g in entries {
        let g = normalize_guest_addr(g);
        if entry_jump_forbidden(g) && !caller_relink_allowed(g) {
            continue;
        }
        if let Some(waiting) = pending.remove(&g) {
            match translated_at(g) {
                Some(native) => for (field, rw) in waiting { relink(field, rw, native) },
                None => { pending.insert(g, waiting); }
            }
        }
    }
}

/// Whether `jmp r/m64` in translations goes through the indirect-branch cache
/// (`XCL_WESTMERE_INDIRECT_CACHE`, on unless "0").
fn indirect_cache() -> bool {
    #[cfg(test)]
    if TEST_NO_INDIRECT.with(|off| off.get()) {
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("XCL_WESTMERE_INDIRECT_CACHE").is_ok_and(|v| v.trim() == "0"))
}

#[cfg(test)]
thread_local! {
    static TEST_NO_INDIRECT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The ModRM index of `jmp r/m64` (FF /4) after its prefixes.
fn jmp_modrm(bytes: &[u8]) -> Option<usize> {
    let mut i = 0;
    while matches!(bytes.get(i)?, 0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x66 | 0x67 | 0xf0 | 0xf2 | 0xf3 | 0x40..=0x4f) {
        i += 1;
    }
    (*bytes.get(i)? == 0xff && (bytes.get(i + 1)? >> 3) & 7 == 4).then_some(i + 1)
}

/// Indirect-branch cache: guest target -> native, 2^18 direct-mapped entries (guest, native),
/// indexed by the target's low 18 bits. An entry is written once, native first, under
/// `INDIRECT_INSERT`, and never changed: lock-free readers see a whole entry or an empty one.
/// A target that has no translation maps to itself.
const INDIRECT_ENTRIES: usize = 1 << 18;
fn indirect_table() -> &'static [[AtomicUsize; 2]] {
    static TABLE: OnceLock<Box<[[AtomicUsize; 2]]>> = OnceLock::new();
    TABLE.get_or_init(|| (0..INDIRECT_ENTRIES).map(|_| [AtomicUsize::new(0), AtomicUsize::new(0)]).collect())
}
static INDIRECT_INSERT: Mutex<()> = Mutex::new(());
static INDIRECT_MISSES: AtomicUsize = AtomicUsize::new(0);

/// After `push target` (the jmp's operand): look the target up, continue at its translation or
/// at the guest target, with RAX, RCX, flags and RSP as the jmp left them.
///   push rax; pushfq; push rcx; mov rax,[rsp+24]; mov ecx,eax; and ecx,0x3ffff; shl rcx,4;
///   add rcx,[rip+cell]; cmp rax,[rcx]; jne miss; mov rax,[rcx+8]; mov [rsp+24],rax;
///   done: pop rcx; popfq; pop rax; ret
///   miss: ud2; "WMIB" (indirect_miss resolves [rsp+24] and resumes at done); cell: table
const INDIRECT_MARK: [u8; 6] = [0x0f, 0x0b, 0x57, 0x4d, 0x49, 0x42];
const INDIRECT_TAIL: usize = 3 + 5 + 2 + 6 + 4 + 7 + 3 + 2 + 4 + 5 + 4 + 6 + 8;
fn indirect_tail() -> Vec<u8> {
    let mut c = vec![0x50, 0x9c, 0x51, 0x48, 0x8b, 0x44, 0x24, 0x18, 0x89, 0xc1, 0x81, 0xe1, 0xff, 0xff, 0x03, 0x00, 0x48, 0xc1, 0xe1, 0x04];
    // add rcx, [rip + cell]: the cell is the tail's last 8 bytes
    let cell_from_end_of_add = (3 + 2 + 4 + 5 + 4 + 6) as i32;
    c.extend_from_slice(&[0x48, 0x03, 0x0d]);
    c.extend_from_slice(&cell_from_end_of_add.to_le_bytes());
    c.extend_from_slice(&[0x48, 0x3b, 0x01, 0x75, 4 + 5 + 4]);
    c.extend_from_slice(&[0x48, 0x8b, 0x41, 0x08, 0x48, 0x89, 0x44, 0x24, 0x18]);
    c.extend_from_slice(&[0x59, 0x9d, 0x58, 0xc3]);
    c.extend_from_slice(&INDIRECT_MARK);
    c.extend_from_slice(&(indirect_table().as_ptr() as usize as u64).to_le_bytes());
    debug_assert_eq!(c.len(), INDIRECT_TAIL);
    c
}

/// The #UD of an indirect-branch cache miss (`INDIRECT_MARK` in a translation): the target
/// ([rsp+24]) is resolved (translated if it can be), entered in the cache, and the jump goes on.
/// False for any other illegal instruction.
pub(crate) unsafe fn indirect_miss(ctx: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) -> bool {
    let rip = ctx.Rip as usize;
    if !enabled() || find(rip).is_none() || std::slice::from_raw_parts(rip as *const u8, 6) != INDIRECT_MARK {
        return false;
    }
    let slot = (ctx.Rsp as usize + 24) as *mut usize;
    let target = normalize_translation_pointer(*slot);
    let native = resolve_indirect(target);
    *slot = native;
    {
        let _insert = INDIRECT_INSERT.lock().unwrap_or_else(|e| e.into_inner());
        let entry = &indirect_table()[target & (INDIRECT_ENTRIES - 1)];
        if entry[0].load(Ordering::Acquire) == 0 {
            entry[1].store(native, Ordering::Relaxed);
            entry[0].store(target, Ordering::Release);
        }
    }
    let n = INDIRECT_MISSES.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_power_of_two() && n >= 1024 {
        crate::xlog_info!("WESTMERE_INDIRECT: {n} cache misses (last {} -> {})", crate::modules::describe_address(target),
            if native == target { "the guest" } else { "a translation" });
    }
    ctx.Rip = (rip - 4) as u64;
    true
}

/// The translation to continue in at guest `target` (translating its function the first time),
/// or `target` itself.
fn resolve_indirect(target: usize) -> usize {
    let target = normalize_translation_pointer(target);
    let cached = CACHE.get().and_then(|c| c.read().ok().and_then(|c| c.get(&target).copied()));
    if let Some(Some(native)) = cached {
        // A cached translation must still lie in a live chunk arena. A guest target maps to
        // itself, which is always allowed. Drop a stale/invalid entry before retranslating.
        if native == target || translation_target_ok(native) {
            return native;
        }
        reset_translation(target);
    }
    if functions_mode() {
        if let Some(native) = enter_function(target) {
            return native;
        }
    }
    // diagnosis: indirect jumps that went on in the guest (sampled targets, at powers of two)
    static GUEST: AtomicUsize = AtomicUsize::new(0);
    static TARGETS: Mutex<Option<HashMap<usize, u32>>> = Mutex::new(None);
    let n = GUEST.fetch_add(1, Ordering::Relaxed) + 1;
    if n % 16 == 1 {
        if let Ok(mut t) = TARGETS.try_lock() {
            *t.get_or_insert_with(HashMap::new).entry(target).or_default() += 1;
        }
    }
    if n.is_power_of_two() && n >= 1024 {
        if let Ok(t) = TARGETS.lock() {
            let mut top: Vec<(usize, u32)> = t.as_ref().map(|t| t.iter().map(|(&a, &c)| (a, c)).collect()).unwrap_or_default();
            top.sort_by(|a, b| b.1.cmp(&a.1));
            let list: Vec<String> = top.iter().take(10).map(|(a, c)| format!("{} x{}", crate::modules::describe_address(*a), *c as usize * 16)).collect();
            crate::xlog_info!("WESTMERE_FUNCTIONS: {n} indirect jumps went on in the guest: {}", list.join(", "));
        }
    }
    target
}

/// Whether code without unwind data is translated too (`XCL_WESTMERE_LEAF_CODE`, on unless "0").
fn leaf_code() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("XCL_WESTMERE_LEAF_CODE").is_ok_and(|v| v.trim() == "0"))
}

/// The image's function table (`.pdata`), sorted by begin RVA (empty for a mapping without PE
/// headers: nothing there has unwind data).
fn pdata(image: usize) -> Option<&'static [[u32; 3]]> {
    let header = unsafe { std::slice::from_raw_parts(image as *const u8, 0x40) };
    if header[0..2] != *b"MZ" {
        return Some(&[]);
    }
    let nt = image + u32::from_le_bytes(header[0x3c..0x40].try_into().ok()?) as usize;
    let nt_bytes = unsafe { std::slice::from_raw_parts(nt as *const u8, 0x18 + 0x70 + 8 * 4) };
    if nt_bytes[0..4] != *b"PE\0\0" || u16::from_le_bytes([nt_bytes[0x18], nt_bytes[0x19]]) != 0x20b {
        return None;
    }
    // optional header (PE32+) at 0x18; data directory 3 (exception) at 0x70 + 3 * 8
    let dir = 0x18 + 0x70 + 3 * 8;
    let rva = u32::from_le_bytes(nt_bytes[dir..dir + 4].try_into().ok()?) as usize;
    let size = u32::from_le_bytes(nt_bytes[dir + 4..dir + 8].try_into().ok()?) as usize;
    if rva == 0 || size < 12 {
        return None;
    }
    Some(unsafe { std::slice::from_raw_parts((image + rva) as *const [u32; 3], size / 12) })
}

/// The code without unwind data around `rip` (between the functions of `table`, at most 4 KiB
/// either side): (begin, end) RVAs.
fn leaf_range(table: &[[u32; 3]], rva: u32) -> (u32, u32) {
    let i = table.partition_point(|f| f[0] <= rva);
    let after = table.get(i).map_or(u32::MAX, |f| f[0]);
    let before = if i > 0 { table[i - 1][1] } else { 0 };
    (before.max(rva.saturating_sub(0x1000)), after.min(rva.saturating_add(0x1000)))
}

/// Translate the code without unwind data that the illegal instruction at `rip` is in, from
/// `rip` and the listed function starts in its range (a leaf: see `plan_code`). Not patched in,
/// not listed: entered from traps only.
fn translate_leaf(chunks: &mut Vec<Chunk>, image: usize, rip: usize) -> Option<bool> {
    translate_leaf_from(chunks, image, rip, false)
}

/// `translate_leaf` from `rip`; with `need_trap`, only code with an instruction this host traps on
/// (a call or jump target, not a trap) is translated. Pending jump and call targets in the range
/// are seeds too.
fn translate_leaf_from(chunks: &mut Vec<Chunk>, image: usize, rip: usize, need_trap: bool) -> Option<bool> {
    let (image, rip) = (normalize_guest_addr(image), normalize_guest_addr(rip));
    if !TRIED.get_or_init(Default::default).lock().ok()?.insert(rip) {
        return None;
    }
    let table = pdata(image)?;
    let (b, e) = leaf_range(table, (rip - image) as u32);
    let (begin, end) = (image + b as usize, image + e as usize);
    // the persisted list's starts in the range: whole instructions the title calls
    let mut seeds = vec![rip];
    if let Some((base, listed)) = LISTED.get().filter(|(base, _)| *base == image) {
        seeds.extend(listed.range(b..e).map(|&r| base + r as usize));
    }
    if exit_links() {
        if let Ok(pending) = PENDING_LINKS.lock() {
            seeds.extend(pending.as_ref().into_iter().flat_map(|p| p.keys()).filter(|&&g| begin <= g && g < end && g != rip));
        }
    }
    let source = guest_source(begin, end);
    if need_trap {
        let plan = plan_code(&source, begin, end, 0, &[rip], Mode::Leaf).ok()?;
        let traps = plan.items.iter().any(|it| matches!(it.kind, F::Vex(_) | F::Bmi(_) | F::Bitcount { .. } | F::MovbeLoad { .. } | F::MovbeStore { .. } | F::Wait { .. })
            || (matches!(it.kind, F::Copy { .. }) && matches!(source.get(it.guest - begin), Some(0xc4 | 0xc5 | 0x8f | 0x62))));
        if !traps {
            return None;
        }
    }
    translate_piece(chunks, image, begin, end, &source, 0, &seeds, Mode::Leaf, None, rip)
}

/// Translate the code of `begin..end` (guest bytes `source`) reachable from `seeds` (`mode` Leaf
/// or Fragment): registered with `info` as its unwind data (none for a leaf); entered from the
/// cache (traps, indirect jumps), `reach` always. Some(patchable): translated; a leaf's entry
/// (its first seed, `reach`) may be patched when the plan allows it, a fragment's never.
#[allow(clippy::too_many_arguments)]
fn translate_piece(chunks: &mut Vec<Chunk>, image: usize, begin: usize, end: usize, source: &[u8], prolog: usize, seeds: &[usize],
    mode: Mode, info: Option<&[u8]>, reach: usize) -> Option<bool> {
    let (image, begin, end, reach) = (normalize_guest_addr(image), normalize_guest_addr(begin), normalize_guest_addr(end), normalize_guest_addr(reach));
    let plan = plan_code(source, begin, end, prolog, seeds, mode).ok()?;
    if !plan.items.iter().any(|it| it.guest == reach) {
        return None;
    }
    let env = if plan.items.iter().any(|i| matches!(i.kind, F::Vex(_))) { Some(crate::westmere_dispatch::hot_region_vex_env().ok()?) } else { None };
    let image_len = crate::modules::image_bytes_remaining(image)?;
    for attempt in 0..2 {
        if attempt == 1 || chunks.iter().all(|c| c.image != image) {
            chunks.push(Chunk::new(image, image_len)?);
        }
        let chunk = chunks.iter_mut().rev().find(|c| c.image == image)?;
        let at = chunk.rx + chunk.used.next_multiple_of(16);
        let known = valid_functions()?;
        let call_target = |g: usize| {
            let g = normalize_guest_addr(g);
            if entry_jump_forbidden(g) && !caller_relink_allowed(g) { g } else { known.get(&g).copied().unwrap_or(g) }
        };
        let exit_target = |g: usize| {
            let g = normalize_guest_addr(g);
            if exit_links() && (!entry_jump_forbidden(g) || caller_relink_allowed(g)) { translated_at(g) } else { None }
        };
        let stub = emit_linked(source, &plan, at, env.as_ref(), &call_target, &exit_target)?;
        let info = info.unwrap_or(&[]);
        let info_at = (at + stub.code.len()).next_multiple_of(4);
        if info_at + info.len() > chunk.rx + CHUNK || (!info.is_empty() && chunk.count as usize >= MAX_ENTRIES) {
            continue;
        }
        unsafe { chunk.write(at, &stub.code, info_at, info) };
        if !info.is_empty() {
            let row = RuntimeFunction { begin: (at - chunk.rx) as u32, end: (at + stub.code.len() - chunk.rx) as u32, unwind: (info_at - chunk.rx) as u32 };
            chunk.add_function(row)?;
        }
        let block: &'static Block = Box::leak(Box::new(Block {
            native: at, len: stub.code.len(), guest: begin, guest_end: end,
            map: stub.map.iter().map(|&(o, g)| (at + o, g)).collect(),
            restore: { let mut r: Vec<_> = stub.restore.iter().map(|(o, regs)| (at + o, regs.clone())).collect(); r.sort_unstable_by_key(|p| p.0); r },
            stay_out: stub_stay_out(&stub, at),
            entered: stub.entered.iter().map(|o| at + o).collect(),
        }));
        {
            let mut blocks = BLOCKS.write().ok()?;
            let i = blocks.partition_point(|b| b.native < at);
            blocks.insert(i, block);
        }
        chunk.set_used(info_at + info.len() - chunk.rx);
        {
            let mut cache = CACHE.get_or_init(|| RwLock::new(HashMap::new())).write().ok()?;
            let entries = stub.offsets.iter().filter(|(&g, _)| !detoured(g)).filter_map(|(&g, &o)| if !stub.inner_only.contains(&g) { Some((g, o)) } else { stub.entry_stubs.get(&g).map(|&e| (g, e)) });
            for (g, o) in entries {
                let slot = cache.entry(g).or_insert(None);
                if slot.is_none() {
                    *slot = Some(at + o);
                }
            }
        }
        unsafe { link_exits(chunk, at, &stub.exits, &mut stub.offsets.keys().copied().filter(|&g| !detoured(g))) };
        let patchable = mode == Mode::Leaf && plan.patchable && plan.items.iter().any(|it| it.guest == reach);
        let counter = if mode == Mode::Leaf { &LEAF_TRANSLATED } else { &FRAGMENTS };
        let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
        if n.is_power_of_two() && n >= 16 {
            crate::xlog_info!("WESTMERE_FUNCTIONS: {n} {} translated", if mode == Mode::Leaf { "pieces of code without unwind data" } else { "fragments" });
        }
        return Some(patchable);
    }
    None
}

static FRAGMENTS: AtomicUsize = AtomicUsize::new(0);
static LEAF_TRANSLATED: AtomicUsize = AtomicUsize::new(0);

/// The persisted list's RVAs (main image base, RVAs), read at preload.
static LISTED: OnceLock<(usize, std::collections::BTreeSet<u32>)> = OnceLock::new();

/// `enter_function` for a trap with the guest's RSP. Leaf code (no unwind data) a trap enters
/// joins the persisted list once (per thread) by an entry the next start translates at preload
/// and may patch: the target of the direct call it came in by (`called_entry`), else the trapping
/// instruction itself when it is at least 5 bytes long (the entry jump then lies within that one
/// instruction: no branch aims there and no return address points there).
fn enter_function_from(rip: usize, rsp: usize) -> Option<usize> {
    let rip = normalize_guest_addr(rip);
    let hit = enter_function(rip).filter(|&native| translation_target_ok(native));
    if hit.is_none() && CACHE.get().and_then(|c| c.read().ok()?.get(&rip).copied().flatten()).is_some() {
        // Invalid target that slipped into the cache: reset it; the next trap rebuilds.
        reset_translation(rip);
    }
    let first = hit.is_some() && EXAMINED.try_with(|e| e.borrow_mut().insert(rip)).unwrap_or(false);
    if first && leaf_code() && exit_links() {
        if let Some((image, None)) = function_at(rip) {
            if let Some(table) = pdata(image) {
                let (b, _) = leaf_range(table, (rip - image) as u32);
                let entry = unsafe { called_entry(rip, rsp, image + b as usize) }
                    .or_else(|| padded_entry(rip, image + b as usize))
                    .or_else(|| {
                    let source = guest_source(rip, rip + 15);
                    let ins = iced_x86::Decoder::with_ip(64, &source, rip as u64, iced_x86::DecoderOptions::NONE).decode();
                    (!ins.is_invalid() && ins.len() >= 5).then_some(rip)
                });
                if let Some(entry) = entry {
                    LEAF_ENTRIES.fetch_add(1, Ordering::Relaxed);
                    #[cfg(test)]
                    TEST_LEAF_ENTRY.with(|e| e.set(Some(entry)));
                    let listed = LISTED.get().is_some_and(|(base, l)| *base == image && l.contains(&((entry - base) as u32)));
                    if !listed && crate::modules::main_module().is_some_and(|m| m.base == image) {
                        if let Ok(mut rvas) = NEW_RVAS.lock() {
                            rvas.push((entry - image) as u32);
                        }
                    }
                }
            }
        }
    }
    hit
}

static LEAF_ENTRIES: AtomicUsize = AtomicUsize::new(0);

thread_local! {
    /// Set while `preload` plans and patches (before the title runs).
    static AT_LOAD: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `movbe r32/r64, m` without a 66 prefix (and not CRC32, F2): (index of `0F 38 F0`, 64-bit,
/// destination register number).
fn movbe_load(ins: &iced_x86::Instruction, bytes: &[u8]) -> Option<(usize, bool, u8)> {
    use iced_x86::{Code, OpKind};
    let wide = match ins.code() {
        Code::Movbe_r32_m32 => false,
        Code::Movbe_r64_m64 => true,
        _ => return None,
    };
    if ins.op0_kind() != OpKind::Register || ins.op1_kind() != OpKind::Memory {
        return None;
    }
    let op = bytes.windows(3).position(|w| w == [0x0f, 0x38, 0xf0])?;
    // only segment overrides, 67 and REX before the opcode
    if !bytes[..op].iter().enumerate().all(|(i, &b)| matches!(b, 0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x67) || (i + 1 == op && (0x40..=0x4f).contains(&b))) {
        return None;
    }
    let dst = ins.op0_register().number() as u8 & 15;
    Some((op, wide, dst))
}

/// `movbe [rsp+disp], r32/r64` with disp >= 0, no index, no prefix but REX, the source not RSP:
/// (index of `0F 38 F1`, 64-bit, source register number). Other MOVBE stores stay copied (the
/// emulator takes their #UD): a store that could fault would leave the source swapped.
fn movbe_store(ins: &iced_x86::Instruction, bytes: &[u8]) -> Option<(usize, bool, u8)> {
    use iced_x86::{Code, OpKind, Register};
    let wide = match ins.code() {
        Code::Movbe_m32_r32 => false,
        Code::Movbe_m64_r64 => true,
        _ => return None,
    };
    if ins.op0_kind() != OpKind::Memory || ins.op1_kind() != OpKind::Register {
        return None;
    }
    if ins.memory_base() != Register::RSP || ins.memory_index() != Register::None || ins.segment_prefix() != Register::None {
        return None;
    }
    if ins.memory_displacement64() > i32::MAX as u64 {
        return None;
    }
    let op = bytes.windows(3).position(|w| w == [0x0f, 0x38, 0xf1])?;
    if !bytes[..op].iter().enumerate().all(|(i, &b)| i + 1 == op && (0x40..=0x4f).contains(&b)) {
        return None;
    }
    let src = ins.op1_register().number() as u8 & 15;
    (src != 4).then_some((op, wide, src))
}

/// A VEX instruction that always runs to its end in the translation at load: its register form
/// lowers with no fault point (no MXCSR gate or other hand-off to the emulator), and a memory
/// operand, if any, cannot fault: the stack at or above RSP without an index (a prologue's
/// `vmovaps [rsp+0x20], xmm8` after `sub rsp`: only a stack overflow, the process's end), or a
/// load from a RIP-relative address in a read-only mapped section, aligned where the form
/// requires it (`vmovaps xmm0, [rip+…]`: the image's constants). (S96: such heads kept hot
/// functions' entries unpatched: +0x5202c80, 3.9M traps entered; +0x4e31e90, 1.9M.)
fn inert(v: &vex::Vex, it: &FItem) -> bool {
    const ENV: vex::Env = vex::Env { tls_index_ptr: 0x1_4000_0000, bank: 0x100, scratch: 0x200, teb: None };
    let clean = |v: &vex::Vex| vex::lower(v, &ENV, 0x10_0000, it.guest + it.len).is_some_and(|l| l.faults.is_empty());
    match v.rm {
        vex::Rm::Reg(_) => clean(v),
        vex::Rm::Mem(m) => {
            let safe = if m.rip {
                let target = normalize_guest_addr((it.guest + it.len).wrapping_add_signed(m.disp as isize));
                let width = if v.l { 32 } else { 16 };
                vex::reads_memory_only(v) && (!vex::needs_alignment(v) || target % width == 0) && readonly_mapped(target, width)
            } else {
                m.base == Some(4) && m.index.is_none() && m.disp >= 0
            };
            // the register form: RM = the destination's register number (any register serves)
            safe && clean(&vex::with_register(v, v.reg))
        }
    }
}

/// Whether `len` bytes at `at` are committed, readable and not writable (no guard page).
fn readonly_mapped(at: usize, len: usize) -> bool {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READ, PAGE_READONLY};
    let mut p = at;
    while p < at + len {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        if unsafe { VirtualQuery(p as *const _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) } == 0 {
            return false;
        }
        if info.State != MEM_COMMIT || !matches!(info.Protect, PAGE_READONLY | PAGE_EXECUTE_READ) {
            return false;
        }
        p = info.BaseAddress as usize + info.RegionSize;
    }
    true
}

/// Known-zero upper halves in function translations (`emit_linked`): on unless
/// `XCL_WESTMERE_KNOWN_ZERO=0`; tests turn it off per thread to compare.
fn known_zero_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if TEST_NO_KNOWN_ZERO.with(|off| off.get()) {
        return false;
    }
    *ON.get_or_init(|| std::env::var("XCL_WESTMERE_KNOWN_ZERO").map_or(true, |v| v.trim() != "0"))
}
#[cfg(test)]
thread_local! {
    static TEST_NO_KNOWN_ZERO: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `XCL_WESTMERE_SLOW=<rva>:<n>` (diagnostics, a causality test): in the translation of the main
/// image's function at `rva` (`*`: of every function), `n` PAUSE instructions before each lowered VEX instruction (no state
/// changes): that function alone runs slower, to see whether the frame follows it.
fn slow_pauses(begin: usize) -> usize {
    static SLOW: OnceLock<Option<(usize, usize)>> = OnceLock::new();
    let Some((rva, n)) = *SLOW.get_or_init(|| {
        let v = std::env::var("XCL_WESTMERE_SLOW").ok()?;
        let (rva, n) = v.split_once(':')?;
        // `*`: every function
        let rva = if rva.trim() == "*" { usize::MAX } else { usize::from_str_radix(rva.trim_start_matches("0x"), 16).ok()? };
        Some((rva, n.parse().ok()?))
    }) else { return 0 };
    if rva == usize::MAX {
        return n;
    }
    let base = crate::modules::main_module().map_or(0, |m| m.base);
    if base != 0 && begin == base + rva { n } else { 0 }
}

/// One `enter` for a run of lowered forms (`emit_linked`): where a lowering ends with `leave`
/// and the next one, fallen into, begins with `enter`, both go and RAX keeps the TLS block's
/// address across the boundary. On unless `XCL_WESTMERE_FUSE_BANK=0`; tests turn it off per
/// thread to compare.
fn fuse_bank_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    #[cfg(test)]
    if TEST_NO_FUSE_BANK.with(|off| off.get()) {
        return false;
    }
    *ON.get_or_init(|| std::env::var("XCL_WESTMERE_FUSE_BANK").map_or(true, |v| v.trim() != "0"))
}
#[cfg(test)]
thread_local! {
    static TEST_NO_FUSE_BANK: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The instruction starts of `code` when it runs straight through: every instruction goes on to
/// the next (a `ud2` shown at the guest instruction allowed), no jump anywhere. None otherwise.
fn straight_starts(code: &[u8]) -> Option<Vec<usize>> {
    let mut d = iced_x86::Decoder::with_ip(64, code, 0, iced_x86::DecoderOptions::NONE);
    let mut starts = Vec::new();
    while d.can_decode() {
        let start = d.position();
        let ins = d.decode();
        if ins.is_invalid() {
            return None;
        }
        let ud2 = ins.code() == iced_x86::Code::Ud2;
        if !ud2 && ins.flow_control() != iced_x86::FlowControl::Next {
            return None;
        }
        starts.push(start);
    }
    Some(starts)
}

/// A lowering whose last instruction is `leave` and that runs straight, nothing that may stop
/// in it (fault points, stay-out points) at or after that `leave`: the `leave` may go.
fn leave_may_go(l: &vex::Lowered) -> bool {
    let Some(cut) = l.code.len().checked_sub(vex::LEAVE.len()) else { return false };
    l.code.ends_with(&vex::LEAVE)
        && straight_starts(&l.code).is_some_and(|s| s.last() == Some(&cut))
        && l.faults.iter().all(|(p, _)| *p < cut)
        && l.stay_out.iter().all(|&p| p < cut)
}

/// A lowering that begins with `enter` (the bytes `enter`) and runs straight, nothing that may
/// stop in it before the `enter`'s end: the `enter` may go when RAX already holds the block.
fn enter_may_go(l: &vex::Lowered, enter: &[u8]) -> bool {
    !enter.is_empty()
        && l.code.starts_with(enter)
        && straight_starts(&l.code).is_some_and(|s| s.contains(&enter.len()))
        && l.faults.iter().all(|(p, _)| *p >= enter.len())
        && l.stay_out.iter().all(|&p| p >= enter.len())
}
thread_local! {
    /// Leaf trap sites this thread has looked for an entry at (`enter_function_from`).
    static EXAMINED: std::cell::RefCell<std::collections::HashSet<usize>> = std::cell::RefCell::new(std::collections::HashSet::new());
}
#[cfg(test)]
thread_local! {
    static TEST_LEAF_ENTRY: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// The entry `t` (`begin <= t <= rip`) of the leaf code a trap at `rip` came in by a direct call:
/// one of the first four stack slots from `rsp` is a return address `r` in an image after
/// `call rel32` (e8) aimed at `t`, and whole instructions run from `t` to `rip` without a jump,
/// call or return. A direct call's target is an instruction start that the title enters.
unsafe fn called_entry(rip: usize, rsp: usize, begin: usize) -> Option<usize> {
    use iced_x86::{Decoder, DecoderOptions, FlowControl};
    if rsp & 7 != 0 || crate::modules::image_bytes_remaining(rsp).is_some() {
        return None;
    }
    for k in 0..4 {
        let r = std::ptr::read_volatile((rsp + 8 * k) as *const usize);
        let r = normalize_guest_addr(r);
        let Some(call) = r.checked_sub(5) else { continue };
        let call = normalize_guest_addr(call);
        if crate::modules::image_bytes_remaining(call).is_none_or(|n| n < 5) {
            continue;
        }
        let bytes = std::ptr::read_unaligned(call as *const [u8; 5]);
        if bytes[0] != 0xe8 {
            continue;
        }
        let t = normalize_guest_addr(r.wrapping_add_signed(i32::from_le_bytes(bytes[1..5].try_into().ok()?) as isize));
        if t < begin || t > rip || rip - t > 0x400 {
            continue;
        }
        if straight_to(t, rip) {
            return Some(t);
        }
    }
    None
}

/// Whole instructions run from `t` to `rip` without a jump, call or return.
fn straight_to(t: usize, rip: usize) -> bool {
    use iced_x86::{Decoder, DecoderOptions, FlowControl};
    let source = guest_source(t, rip + 1);
    let mut decoder = Decoder::with_ip(64, &source[..rip - t], t as u64, DecoderOptions::NONE);
    let mut at = t;
    while decoder.can_decode() {
        let ins = decoder.decode();
        if ins.is_invalid() || ins.flow_control() != FlowControl::Next && ins.flow_control() != FlowControl::ConditionalBranch {
            break;
        }
        at = ins.next_ip() as usize;
    }
    at == rip
}

/// The entry of the leaf code a trap at `rip` is in when it is not reached by a direct call (a
/// function pointer, a virtual call): the nearest 16-byte boundary `t` (`begin <= t <= rip`,
/// within 0x400) right after two or more `int3` of padding between functions, with whole
/// instructions running from `t` to `rip` straight. (S89: `vmovaps; mov; vmovups [rcx]; ret`
/// at +0x4e31e90, 23.5M traps entered at its store.) The padding is looked for inside the image
/// only: a range that begins at the image's first byte has none before it (the bytes before an
/// image are another mapping or none; reading them was an access violation whenever nothing was
/// mapped there, which depended on what had been allocated before).
fn padded_entry(rip: usize, begin: usize) -> Option<usize> {
    let low = begin.max(rip.saturating_sub(0x400)).max(2);
    let mut t = rip & !15;
    while t >= low {
        if crate::modules::image_bytes_remaining(t - 2).is_none_or(|n| n < 3) {
            return None;
        }
        let pad = guest_source(t - 2, t + 1);
        if pad[..2] == [0xcc, 0xcc] && pad[2] != 0xcc {
            return straight_to(t, rip).then_some(t);
        }
        t = t.checked_sub(16)?;
    }
    None
}

/// The translation to continue in for the illegal instruction at guest `rip` (functions mode).
fn enter_function(rip: usize) -> Option<usize> {
    let rip = normalize_translation_pointer(rip);
    #[cfg(test)]
    TEST_ENTERED_AT.with(|v| v.borrow_mut().push(rip));
    let cache = CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    let cached = cache.read().ok()?.get(&rip).copied();
    if let Some(hit) = cached {
        match hit {
            Some(native) if translation_target_ok(native) => {
                ENTERED.fetch_add(1, Ordering::Relaxed);
                return Some(native);
            }
            // A mapping outside the live arenas: drop it and translate again below.
            Some(_) => { reset_translation(rip); }
            None => return None,
        }
    }
    let _ = (|| {
        let (image, entry) = function_at(rip)?;
        let mut chunks = CHUNKS.lock().ok()?;
        let r = match entry {
            Some(entry) => translate_function(&mut chunks, image, entry, &[rip]),
            None if leaf_code() => translate_leaf(&mut chunks, image, rip),
            None => None,
        };
        drain_leaf_queue(&mut chunks);
        r
    })();
    let hit = cache.read().ok()?.get(&rip).copied().flatten().filter(|&native| translation_target_ok(native));
    if hit.is_none() {
        if cache.read().ok().is_some_and(|c| c.get(&rip).is_some_and(|v| v.is_some())) {
            reset_translation(rip);
        }
    }
    match hit {
        Some(_) => { ENTERED.fetch_add(1, Ordering::Relaxed); }
        None => {
            cache.write().ok()?.insert(rip, None);
            static MISSED: AtomicUsize = AtomicUsize::new(0);
            if MISSED.fetch_add(1, Ordering::Relaxed) < 48 {
                let at = function_at(rip);
                crate::xlog_info!("WESTMERE_FUNCTIONS: no translation reaches {} ({})", crate::modules::describe_address(rip),
                    match at { Some((_, Some(e))) => format!("function +{:#x}..+{:#x}", e[0], e[1]), Some((_, None)) => "no unwind data".into(), None => "no image".into() });
            }
        }
    }
    hit
}

/// Writes `jmp native` over the guest entry `begin` (while no title code runs).
/// Writes each `jmp translation` of `writes` (entry, bytes) with every other thread of the process
/// suspended, skipping entries in `aimed` (a branch aims into `[entry, entry+5)`), skipping any
/// whose encoded rel32 target is not a live translation in a chunk arena, and skipping an entry
/// where a suspended thread's RIP is inside its five bytes; returns how many were skipped.
/// Nothing is allocated while the threads are stopped (one may hold the heap's lock): the pages
/// are made writable before and restored after.
unsafe fn patch_entries_stopped(writes: &[(usize, [u8; 5])], aimed: &std::collections::HashSet<usize>) -> usize {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Diagnostics::Debug::{FlushInstructionCache, GetThreadContext, CONTEXT, CONTEXT_CONTROL_AMD64};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{CreateToolhelp32Snapshot, Thread32First, Thread32Next, TH32CS_SNAPTHREAD, THREADENTRY32};
    use windows_sys::Win32::System::Memory::{VirtualProtect, PAGE_EXECUTE_READWRITE};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentProcessId, GetCurrentThreadId, OpenThread, ResumeThread, SuspendThread, THREAD_GET_CONTEXT, THREAD_SUSPEND_RESUME};
    if writes.is_empty() {
        return 0;
    }
    // A patch may only carry `jmp`/`call rel32` to a live, committed translation in a chunk
    // arena; anything else is left alone (the guest code stays as it was).
    let mut checked: Vec<(usize, [u8; 5])> = Vec::with_capacity(writes.len());
    let mut aimed_skipped = 0usize;
    let mut invalid = 0usize;
    for &(begin, bytes) in writes {
        if aimed.contains(&begin) {
            aimed_skipped += 1;
        } else if bytes[0] == 0xe9 && entry_jump_forbidden(begin) {
            invalid += 1;
        } else if near_branch_target_ok(begin, &bytes) {
            checked.push((begin, bytes));
        } else {
            invalid += 1;
        }
    }
    if aimed_skipped > 0 {
        crate::xlog_warn!("WESTMERE_FUNCTIONS: {aimed_skipped} entry patches skipped: a branch aims into their five bytes");
    }
    if invalid > 0 {
        crate::xlog_warn!("WESTMERE_FUNCTIONS: {invalid} patches skipped: their target is not a live translation");
    }
    let writes = checked.as_slice();
    if writes.is_empty() {
        return invalid + aimed_skipped;
    }
    let mut pages: Vec<usize> = writes.iter().flat_map(|(b, _)| [b & !0xfff, (b + 4) & !0xfff]).collect();
    pages.sort_unstable();
    pages.dedup();
    let mut old = vec![0u32; pages.len()];
    for (i, &p) in pages.iter().enumerate() {
        if VirtualProtect(p as *const _, 0x1000, PAGE_EXECUTE_READWRITE, &mut old[i]) == 0 {
            old[i] = 0;
        }
    }
    // the bytes each entry held, recorded before any thread stops (no allocation while they
    // are stopped) and before any jump is written: a thread that traps inside a new jump once
    // the threads go on decodes the guest's bytes (a record counts only while its jump is there)
    let originals: Vec<[u8; 5]> = writes.iter().map(|(b, _)| std::ptr::read_unaligned(*b as *const [u8; 5])).collect();
    for (k, (begin, jump)) in writes.iter().enumerate() {
        remember_entry(*begin, originals[k], *jump);
    }
    let (pid, me) = (GetCurrentProcessId(), GetCurrentThreadId());
    let mut stopped: Vec<HANDLE> = Vec::with_capacity(4096);
    let mut rips: Vec<usize> = Vec::with_capacity(4096);
    let snap = CreateToolhelp32Snapshot(TH32CS_SNAPTHREAD, 0);
    if snap != INVALID_HANDLE_VALUE {
        let mut te: THREADENTRY32 = std::mem::zeroed();
        te.dwSize = std::mem::size_of::<THREADENTRY32>() as u32;
        let mut ok = Thread32First(snap, &mut te) != 0;
        while ok && stopped.len() < stopped.capacity() {
            if te.th32OwnerProcessID == pid && te.th32ThreadID != me {
                let h = OpenThread(THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT, 0, te.th32ThreadID);
                if !h.is_null() {
                    if SuspendThread(h) != u32::MAX {
                        #[repr(align(16))]
                        struct Aligned(CONTEXT);
                        let mut c: Aligned = std::mem::zeroed();
                        c.0.ContextFlags = CONTEXT_CONTROL_AMD64;
                        // a thread whose place is unknown blocks every entry (RIP 0 matches none:
                        // count it as inside all of them below)
                        rips.push(if GetThreadContext(h, &mut c.0) != 0 { c.0.Rip as usize } else { usize::MAX });
                        stopped.push(h);
                    } else {
                        CloseHandle(h);
                    }
                }
            }
            ok = Thread32Next(snap, &mut te) != 0;
        }
        CloseHandle(snap);
    }
    let unknown = rips.contains(&usize::MAX);
    let mut skipped = invalid + aimed_skipped;
    for (begin, bytes) in writes.iter() {
        let page_ok = |a: usize| pages.binary_search(&(a & !0xfff)).is_ok_and(|i| old[i] != 0);
        if unknown || rips.iter().any(|&r| *begin < r && r < begin + 5) || !page_ok(*begin) || !page_ok(begin + 4) {
            skipped += 1;
            continue;
        }
        for (i, b) in bytes.iter().enumerate() {
            std::ptr::write_volatile((begin + i) as *mut u8, *b);
        }
        FN_PATCHED.fetch_add(1, Ordering::Relaxed);
    }
    for h in &stopped {
        ResumeThread(*h);
        CloseHandle(*h);
    }
    for (i, &p) in pages.iter().enumerate() {
        if old[i] != 0 {
            let mut was = 0;
            VirtualProtect(p as *const _, 0x1000, old[i], &mut was);
        }
    }
    FlushInstructionCache(GetCurrentProcess(), std::ptr::null(), 0);
    skipped
}

/// The guest bytes under each `jmp translation` written over a function entry, for
/// `guest_source` (a later translation of the function reads the guest's code, not the jump).
/// (original, the jump written): the original counts only while the jump is still there (code
/// unloaded and other code loaded at the same address keeps no stale record).
static ENTRY_ORIGINALS: RwLock<Option<HashMap<usize, ([u8; 5], [u8; 5])>>> = RwLock::new(None);

fn remember_entry(begin: usize, original: [u8; 5], jump: [u8; 5]) {
    let begin = normalize_guest_addr(begin);
    if let Ok(mut map) = ENTRY_ORIGINALS.write() {
        map.get_or_insert_with(HashMap::new).insert(begin, (original, jump));
    }
}


/// The guest's own bytes at `rip` into `out` when an entry jump this engine wrote is there (a
/// #UD reported at a patched entry: an instruction a translation shows at its first point, or a
/// trap taken before the jump landed). False, `out` untouched, otherwise.
pub fn entry_original_code(rip: usize, out: &mut [u8]) -> bool {
    let rip = normalize_guest_addr(rip);
    let recorded = ENTRY_ORIGINALS.read().ok().is_some_and(|m| m.as_ref().is_some_and(|m| (rip.saturating_sub(4)..=rip).any(|at| m.contains_key(&at))));
    if !recorded {
        return false;
    }
    let source = guest_source(rip, rip + out.len());
    if source.as_slice() == unsafe { std::slice::from_raw_parts(rip as *const u8, out.len()) } {
        return false;
    }
    out.copy_from_slice(&source);
    true
}

/// Decodes a `jmp`/`call rel32` at `site` and returns its target.
fn near_branch_target(site: usize, bytes: &[u8; 5]) -> Option<usize> {
    if !matches!(bytes[0], 0xe8 | 0xe9) {
        return None;
    }
    let rel = i32::from_le_bytes(bytes[1..5].try_into().ok()?);
    let target = normalize_guest_addr(site).checked_add(5)?.checked_add_signed(rel as isize)?;
    Some(normalize_guest_addr(target))
}

/// A `jmp`/`call rel32` may only be installed when its encoded target decodes back to a live
/// translation in a chunk arena and re-encodes to the same bytes.
fn near_branch_target_ok(site: usize, bytes: &[u8; 5]) -> bool {
    let Some(target) = near_branch_target(site, bytes) else { return false };
    let Some(next) = site.checked_add(5) else { return false };
    translation_target_ok(target) && frel32(next, target).is_some_and(|d| bytes[1..5] == d)
}

/// Encodes `jmp target` (or `call target`) at `site` only when `target` lies in a live chunk
/// arena and the written displacement decodes back to exactly that target.
fn encode_near_branch(site: usize, opcode: u8, target: usize) -> Option<[u8; 5]> {
    let (site, target) = (normalize_guest_addr(site), normalize_guest_addr(target));
    if !matches!(opcode, 0xe8 | 0xe9) || !translation_target_ok(target) || (opcode == 0xe9 && entry_jump_forbidden(site)) {
        return None;
    }
    let next = site.checked_add(5)?;
    let d = frel32(next, target)?;
    let bytes = [opcode, d[0], d[1], d[2], d[3]];
    near_branch_target_ok(site, &bytes).then_some(bytes)
}

unsafe fn patch_entry(begin: usize, native: usize) -> Option<()> {
    // Validate the target, encode, then decode the written rel32 back and require it to land
    // strictly inside the live chunk arena again.
    if entry_jump_forbidden(begin) {
        return None;
    }
    let bytes = encode_near_branch(begin, 0xe9, native)?;
    let original = std::ptr::read_unaligned(begin as *const [u8; 5]);
    remember_entry(begin, original, bytes);
    crate::larp::writable(begin, 5, |code| code.copy_from_slice(&bytes)).ok()?;
    FN_PATCHED.fetch_add(1, Ordering::Relaxed);
    Some(())
}

/// Entries (`entries` sorted) that some rel8/rel32 branch pattern in `code` (at `base`) aims
/// into: a target in `entry + 1 .. entry + 5`, or `entry` itself for a decoded branch internal
/// to that entry's own function. A call/jump from elsewhere to the entry start is not aimed
/// into: the installed `jmp translation` runs and redirects it. Byte patterns, not decoded
/// code: coincidences count too.
fn entries_aimed_into(code: &[u8], base: usize, entries: &[usize]) -> std::collections::HashSet<usize> {
    entries_aimed_into_with_rows(code, base, entries, &[])
}

/// `entries_aimed_into` with the image's functions (`rows`: absolute begin..end, sorted): inside
/// one, its decoded branches (rel8 and rel32) count; rel8 patterns only outside any (S96: rel8
/// coincidences kept 4,449 entries from their jumps, among them +0x4db5c70, 3.4M traps; the
/// decoded branches aim into 687). Rel32 patterns count everywhere. A function whose bytes do not
/// decode keeps the patterns. Outside rows, a raw rel8 pattern counts only at an instruction
/// start found by decoding from the nearest anchor (a listed entry or a 16-byte boundary after
/// `cc` padding); without an anchor, or when the bytes before it do not decode, it counts
/// conservatively as before.
fn entries_aimed_into_with_rows(code: &[u8], base: usize, entries: &[usize], rows: &[(usize, usize)]) -> std::collections::HashSet<usize> {
    entries_aimed_into_with_anchors(code, base, entries, entries, rows)
}

fn entries_aimed_into_with_anchors(code: &[u8], base: usize, entries: &[usize], listed: &[usize], rows: &[(usize, usize)]) -> std::collections::HashSet<usize> {
    use iced_x86::{Decoder, DecoderOptions, FlowControl, OpKind};
    let mut hit = std::collections::HashSet::new();
    let decoded = |at: usize| {
        let k = rows.partition_point(|r| r.1 <= at);
        rows.get(k).is_some_and(|r| r.0 <= at)
    };
    let mut undecodable: Vec<(usize, usize)> = Vec::new();
    {
        for &(b, e) in rows {
            if b < base || e > base + code.len() || b >= e {
                continue;
            }
            let mut d = Decoder::with_ip(64, &code[b - base..e - base], b as u64, DecoderOptions::NONE);
            let mut ins = iced_x86::Instruction::default();
            while d.can_decode() {
                d.decode_out(&mut ins);
                if ins.is_invalid() {
                    undecodable.push((b, e));
                    break;
                }
                if matches!(ins.flow_control(), FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch | FlowControl::Call)
                    && matches!(ins.op0_kind(), OpKind::NearBranch64)
                {
                    let target = normalize_guest_addr(ins.near_branch_target() as usize);
                    let i = entries.partition_point(|&entry| entry <= target);
                    if let Some(&entry) = i.checked_sub(1).map(|i| &entries[i]) {
                        // an internal branch back to its own entry counts too; a call/jump from
                        // another function to the entry start only runs the installed jump
                        if target - entry < 5 && (target > entry || (b <= entry && entry < e)) {
                            hit.insert(entry);
                        }
                    }
                }
            }
        }
    }
    let n = code.len();
    let end = base + n;
    // Gap instruction starts: listed function entries and 16-byte boundaries right after `int3`
    // padding. A gap leaf's own entry (`padded_entry` in reverse) is usually the latter.
    let mut anchors: Vec<usize> = entries.iter().chain(listed).copied().filter(|&a| a >= base && a < end).collect();
    let mut a = (base + 15) & !15;
    while a < end {
        let p = a - base;
        if p >= 2 && code[p - 1] == 0xcc && code[p - 2] == 0xcc && code[p] != 0xcc {
            anchors.push(a);
        }
        a += 16;
    }
    anchors.sort_unstable();
    anchors.dedup();
    // Whether `at`, outside a decoded row, is an instruction start by linear decode from the
    // nearest anchor at or below it: Some(true) start, Some(false) inside an instruction, None
    // no anchor/no clean decode (caller keeps the raw pattern). Queries arrive in increasing
    // order, so decoding resumes from the last instruction instead of restarting at the anchor
    // for every byte (that quadratic re-decode made preload crawl).
    let mut gap = (usize::MAX, 0usize, false, 0usize);
    let mut gap_decoder = Decoder::with_ip(64, code, base as u64, DecoderOptions::NONE);
    let mut gap_start = |at: usize| -> Option<bool> {
        let i = anchors.partition_point(|&a| a <= at);
        let idx = i.checked_sub(1)?;
        let anchor = anchors[idx];
        if at - anchor > 0x10000 {
            return None;
        }
        if gap.0 != idx || gap.1 > at {
            gap = (idx, anchor, false, 0);
            gap_decoder.set_position(anchor - base).ok()?;
            gap_decoder.set_ip(anchor as u64);
        }
        if gap.2 {
            return if at >= gap.3 { None } else { Some(false) };
        }
        loop {
            if gap.1 == at {
                return Some(true);
            }
            if gap.1 > at {
                return Some(false);
            }
            if !gap_decoder.can_decode() {
                gap.2 = true;
                gap.3 = gap.1;
                return None;
            }
            let ins = gap_decoder.decode();
            if ins.is_invalid() {
                gap.2 = true;
                gap.3 = gap.1;
                return None;
            }
            let next = ins.next_ip() as usize;
            if next <= gap.1 {
                gap.2 = true;
                gap.3 = gap.1;
                return None;
            }
            gap.1 = next;
        }
    };
    let mut raw8 = |at: usize| {
        if undecodable.iter().any(|r| r.0 <= at && at < r.1) {
            return true;
        }
        if decoded(at) {
            return false;
        }
        gap_start(at).unwrap_or(true)
    };
    let mut check = |target: usize| {
        let target = normalize_guest_addr(target);
        let i = entries.partition_point(|&entry| entry < target);
        if i > 0 && target - entries[i - 1] < 5 {
            hit.insert(entries[i - 1]);
        }
    };
    for p in 0..n {
        let at = base + p;
        match code[p] {
            0xe8 | 0xe9 if p + 5 <= n => check((at + 5).wrapping_add_signed(i32::from_le_bytes(code[p + 1..p + 5].try_into().unwrap()) as isize)),
            0xeb | 0x70..=0x7f | 0xe0..=0xe3 if p + 2 <= n && raw8(at) => check((at + 2).wrapping_add_signed(code[p + 1] as i8 as isize)),
            0x0f if p + 6 <= n && (0x80..=0x8f).contains(&code[p + 1]) => check((at + 6).wrapping_add_signed(i32::from_le_bytes(code[p + 2..p + 6].try_into().unwrap()) as isize)),
            _ => {}
        }
    }
    hit
}

/// The persisted list: `image <size> <timestamp>` then one RVA (hex) per line.
fn list_path() -> Option<std::path::PathBuf> {
    std::env::var_os("XCL_WESTMERE_FUNCTION_LIST").map(Into::into)
}

fn image_identity(base: usize) -> (u32, u32) {
    unsafe {
        let pe = base + *((base + 0x3c) as *const u32) as usize;
        (*((pe + 24 + 56) as *const u32), *((pe + 8) as *const u32))
    }
}

fn read_list(base: usize) -> Vec<u32> {
    let Some(path) = list_path() else { return Vec::new() };
    let Ok(text) = std::fs::read_to_string(&path) else { return Vec::new() };
    let mut lines = text.lines();
    let (size, stamp) = image_identity(base);
    if lines.next() != Some(format!("image {size:x} {stamp:x}").as_str()) {
        crate::xlog_warn!("WESTMERE_FUNCTIONS: {} names another image; not used", path.display());
        return Vec::new();
    }
    lines.filter_map(|l| u32::from_str_radix(l.trim(), 16).ok()).collect()
}

/// Whether an entry whose code starts with `code` (the file's bytes) would be patched at
/// preload as far as its first five bytes go (the plan checks the rest: jumps aimed into them,
/// exits): the first instruction is 5 bytes or more, or every instruction in the five bytes
/// runs on in sequence and those the engine traps on are inert VEX (`inert`). A hot region at
/// such an entry gives way (`westmere_dispatch`); one at any other keeps its stand-in.
pub fn entry_patchable_at_load(code: &[u8], entry: usize) -> bool {
    use iced_x86::{Decoder, DecoderOptions, FlowControl};
    let entry = normalize_guest_addr(entry);
    if entry_jump_forbidden(entry) {
        return false;
    }
    let mut decoder = Decoder::with_ip(64, code, entry as u64, DecoderOptions::NONE);
    let mut at = entry;
    while at < entry + 5 {
        if !decoder.can_decode() {
            return false;
        }
        let ins = decoder.decode();
        let len = ins.len();
        if ins.is_invalid() || ins.flow_control() != FlowControl::Next {
            return false;
        }
        if at == entry && len >= 5 {
            return true;
        }
        let bytes = &code[at - entry..at - entry + len];
        if matches!(bytes[0], 0xc4 | 0xc5) {
            let Some(v) = vex::decode(bytes) else { return false };
            let item = FItem { guest: at, len, kind: F::Vex(v), stack: Stack::None };
            if !inert(&v, &item) {
                return false;
            }
        } else if traps_on_westmere(&ins) || region::decode_bitcount(bytes).is_some() || bmi::decode(bytes).is_some() {
            return false;
        }
        at += len;
    }
    true
}

/// The persisted entries (RVAs) for the image mapped at `base`, in functions mode (else none):
/// for the hot-region install, before `preload`.
pub fn listed_entries_of(base: usize) -> std::collections::BTreeSet<u32> {
    if !functions_mode() || !enabled() {
        return Default::default();
    }
    read_list(base).into_iter().collect()
}

/// The list with this run's new functions, written whole (temporary file, then renamed).
pub fn save_list() {
    let (Some(path), Some(main)) = (list_path(), crate::modules::main_module()) else { return };
    let new: Vec<u32> = NEW_RVAS.lock().map(|v| v.clone()).unwrap_or_default();
    let mut all = read_list(main.base);
    let before = all.len();
    all.extend(new);
    all.sort_unstable();
    all.dedup();
    if all.len() == before && path.exists() {
        return;
    }
    let (size, stamp) = image_identity(main.base);
    let mut text = format!("image {size:x} {stamp:x}\n");
    for r in &all {
        text.push_str(&format!("{r:x}\n"));
    }
    let tmp = path.with_extension("tmp");
    if std::fs::write(&tmp, text).is_ok() && std::fs::rename(&tmp, &path).is_ok() {
        crate::xlog_info!("WESTMERE_FUNCTIONS: list {} has {} functions", path.display(), all.len());
    }
}

/// `XCL_WESTMERE_WHY_RVAS=<hex>,…` (diagnosis): RVAs whose preload is logged in full.
fn why_rva(rva: u32) -> bool {
    static SET: OnceLock<Vec<u32>> = OnceLock::new();
    SET.get_or_init(|| std::env::var("XCL_WESTMERE_WHY_RVAS").map(|v| v.split(',').filter_map(|x| u32::from_str_radix(x.trim().trim_start_matches("0x"), 16).ok()).collect()).unwrap_or_default())
        .contains(&rva)
}

/// At install, before the title runs: translate the listed functions of the main image and
/// write their entry jumps where that is safe; then save the list every 20 s.
pub fn preload() {
    if !functions_mode() || !enabled() {
        return;
    }
    let Some(main) = crate::modules::main_module() else { return };
    AT_LOAD.with(|l| l.set(true));
    struct Done;
    impl Drop for Done {
        fn drop(&mut self) {
            AT_LOAD.with(|l| l.set(false));
        }
    }
    let _done = Done;
    let mut rvas = read_list(main.base);
    // Forbidden entries are never patched at their entry, but their bodies still need a
    // translation for relinked callers; make sure their targets are preloaded too.
    for &rva in &CALLER_RELINK_RVAS {
        let at = main.base + rva as usize;
        if caller_relink_allowed(at) && !rvas.contains(&rva) {
            rvas.push(rva);
        }
    }
    let _ = LISTED.set((main.base, rvas.iter().copied().collect()));
    let started = std::time::Instant::now();
    let mut patchable = Vec::new();
    if let Ok(mut chunks) = CHUNKS.lock() {
        for rva in &rvas {
            let at = main.base + *rva as usize;
            match function_at(at) {
                Some((image, Some(entry))) if image == main.base && entry[0] == *rva => {
                    let r = translate_function(&mut chunks, image, entry, &[]);
                    if r == Some(true) {
                        patchable.push(at);
                    }
                    if why_rva(*rva) {
                        crate::xlog_info!("WESTMERE_FUNCTIONS: why {}: function, translated {r:?}", crate::modules::describe_address(at));
                    }
                }
                // a call target without unwind data (listed by `drain_leaf_queue`)
                Some((image, None)) if image == main.base && leaf_code() && exit_links() => {
                    let r = translate_leaf_from(&mut chunks, image, at, true);
                    if r == Some(true) {
                        patchable.push(at);
                    } else {
                        static SHOWN_LEAVES: AtomicUsize = AtomicUsize::new(0);
                        if SHOWN_LEAVES.fetch_add(1, Ordering::Relaxed) < 24 || why_rva(*rva) {
                            crate::xlog_info!("WESTMERE_FUNCTIONS: listed leaf {} not patchable: {}", crate::modules::describe_address(at),
                                match r { None => "not translated (tried before, no trap, or refused)", _ => "its plan keeps the entry" });
                        }
                    }
                }
                other => {
                    if why_rva(*rva) {
                        crate::xlog_info!("WESTMERE_FUNCTIONS: why {}: skipped, function_at {:?}", crate::modules::describe_address(at),
                            other.map(|(i, e)| (i == main.base, e)));
                    }
                }
            }
        }
        drain_leaf_queue(&mut chunks);
    }
    patchable.sort_unstable();
    // Branch patterns anywhere in the image's executable sections aimed into an entry's bytes,
    // in the guest's own bytes: a hot region's branches are in its stub, its guest bytes are
    // `jmp stub` and INT3 (session 60: a branch hidden so reached entry+1 of a patched entry).
    let mut aimed = std::collections::HashSet::new();
    let rows: Vec<(usize, usize)> = pdata(main.base).map_or(Vec::new(), |t| t.iter().map(|r| (main.base + r[0] as usize, main.base + r[1] as usize)).collect());
    let listed_anchors: Vec<usize> = rvas.iter().map(|r| main.base + *r as usize).collect();
    // Direct calls to these functions cannot be redirected at their entries (a branch aims
    // into their first five bytes); their callers are relinked to the cached translation.
    let relink_targets: Vec<usize> = CALLER_RELINK_RVAS.iter()
        .map(|&rva| normalize_guest_addr(main.base + rva as usize))
        .filter(|&target| caller_relink_allowed(target)).collect();
    let mut relink_candidates: Vec<(usize, usize)> = Vec::new();
    unsafe {
        let base = main.base;
        let pe = base + *((base + 0x3c) as *const u32) as usize;
        let sections = *((pe + 6) as *const u16) as usize;
        let first = pe + 24 + *((pe + 20) as *const u16) as usize;
        for s in 0..sections {
            let h = first + 40 * s;
            let (size, va, flags) = (*((h + 8) as *const u32) as usize, *((h + 12) as *const u32) as usize, *((h + 36) as *const u32));
            if flags & 0x2000_0000 != 0 && va + size <= main.size {
                let code = guest_source(base + va, base + va + size);
                aimed.extend(entries_aimed_into_with_anchors(&code, base + va, &patchable, &listed_anchors, &rows));
                if !relink_targets.is_empty() {
                    let mut at = 0usize;
                    while at + 5 <= code.len() {
                        if code[at] == 0xe8 {
                            let site = base + va + at;
                            let bytes: [u8; 5] = code[at..at + 5].try_into().unwrap();
                            if let Some(target) = near_branch_target(site, &bytes) {
                                if relink_targets.contains(&target) {
                                    relink_candidates.push((site, target));
                                }
                            }
                        }
                        at += 1;
                    }
                }
            }
        }
    }
    let known = valid_functions().unwrap_or_default();
    let mut writes: Vec<(usize, [u8; 5])> = Vec::new();
    let mut unpatched = 0usize;
    for begin in &patchable {
        // Another patch of the engine's (a hot region's jmp, a route's call) in the first five
        // bytes: its stub or route continues somewhere in them.
        let live = unsafe { std::slice::from_raw_parts(*begin as *const u8, 5) };
        let source = guest_source(*begin, *begin + 5);
        if why_rva((*begin - main.base) as u32) {
            crate::xlog_info!("WESTMERE_FUNCTIONS: why {}: patchable plan, aimed {}, live {live:02x?}, the guest's {source:02x?}",
                crate::modules::describe_address(*begin), aimed.contains(begin));
        }
        if (aimed.contains(begin) || live != source.as_slice()) && unpatched < 24 {
            unpatched += 1;
            crate::xlog_info!("WESTMERE_FUNCTIONS: entry {} not patched: {}", crate::modules::describe_address(*begin),
                if aimed.contains(begin) { "a branch aims into its five bytes".to_string() } else { format!("live {live:02x?}, the guest's {source:02x?}") });
        }
        if !aimed.contains(begin) && live == source.as_slice() && !entry_jump_forbidden(*begin) {
            let target = known.get(begin).copied().or_else(|| translated_at(*begin)).filter(|&native| translation_target_ok(native));
            if let Some(jump) = target.and_then(|native| encode_near_branch(*begin, 0xe9, native)) {
                writes.push((*begin, jump));
            }
        }
    }
    // Routed direct calls in code that runs natively: to the callee's translation instead of the
    // route (S102: +0x4e31e2d called the leaf +0x4e31e90 through its route, which went on in the
    // guest body: 3M native traps). Only where the live bytes are still that routed call.
    let mut rerouted = 0usize;
    if let Ok(sites) = ROUTED_SITES.lock() {
        for &(site, target, entry) in sites.iter() {
            if entry_jump_forbidden(site) || (entry_jump_forbidden(target) && !caller_relink_allowed(target)) {
                continue;
            }
            let Some(native) = known.get(&target).copied().or_else(|| translated_at(target)).filter(|&native| translation_target_ok(native)) else { continue };
            let live = unsafe { std::ptr::read_unaligned(site as *const [u8; 5]) };
            let Some(now) = frel32(site + 5, entry) else { continue };
            if live != [0xe8, now[0], now[1], now[2], now[3]] || writes.iter().any(|(w, _)| w + 5 > site && site + 5 > *w) {
                continue;
            }
            if let Some(jump) = encode_near_branch(site, 0xe8, native) {
                writes.push((site, jump));
                rerouted += 1;
            }
        }
    }
    crate::xlog_info!("WESTMERE_FUNCTIONS: {rerouted} routed direct calls go to their callee's translation");
    // Direct calls to functions whose entries must not be patched: their callers go to the
    // cached translation of the target (only where the live bytes still hold that call).
    let mut relinked = 0usize;
    for &(site, target) in relink_candidates.iter() {
        if entry_jump_forbidden(site) || !caller_relink_allowed(target) {
            continue;
        }
        let Some(native) = known.get(&target).copied().or_else(|| translated_at(target)).filter(|&native| translation_target_ok(native)) else { continue };
        let live = unsafe { std::ptr::read_unaligned(site as *const [u8; 5]) };
        let Some(orig) = frel32(site + 5, target) else { continue };
        if live != [0xe8, orig[0], orig[1], orig[2], orig[3]]
            || writes.iter().any(|(w, _)| w + 5 > site && site + 5 > *w) {
            continue;
        }
        if let Some(call) = encode_near_branch(site, 0xe8, native) {
            writes.push((site, call));
            relinked += 1;
        }
    }
    crate::xlog_info!("WESTMERE_FUNCTIONS: {relinked} direct calls relinked to cached translations");
    let skipped = unsafe { patch_entries_stopped(&writes, &aimed) };
    if skipped > 0 {
        crate::xlog_info!("WESTMERE_FUNCTIONS: {skipped} entries not patched: a thread was inside their first five bytes");
    }
    let (t, r, p) = function_counts();
    crate::xlog_info!("WESTMERE_FUNCTIONS: preloaded {} listed: {t} translated, {r} refused, {p} entry jumps ({} aimed into) in {:.1} s",
        rvas.len(), aimed.len(), started.elapsed().as_secs_f64());
    if list_path().is_some() {
        let _ = std::thread::Builder::new().name("westmere-function-list".into()).spawn(|| loop {
            std::thread::sleep(std::time::Duration::from_secs(20));
            save_list();
        });
    }
}

#[cfg(test)]
std::thread_local! {
    static TEST_FUNCTIONS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex as StdMutex};

    /// One test at a time: they share the process's handlers and block cache.
    static SERIAL: StdMutex<()> = StdMutex::new(());

    struct Fake {
        base: usize,
    }

    impl Fake {
        /// An executable "image" of 64 KiB registered as a module, with `code` at offset 0x100
        /// (no function table: its code unwinds as a leaf).
        fn new(name: &str, code: &[u8]) -> Fake {
            use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE};
            let base = unsafe { VirtualAlloc(std::ptr::null(), 0x10000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) } as usize;
            assert_ne!(base, 0);
            unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), (base + 0x100) as *mut u8, code.len()) };
            crate::modules::register_mapped(Arc::new(crate::modules::MappedModule {
                name: name.into(), path: name.into(), base, size: 0x10000, entry_rva: 0, is_dll: false,
                exports: Default::default(), tls_callbacks: StdMutex::new(Vec::new()), no_thread_calls: AtomicBool::new(false),
                westmere_exports: Default::default(), westmere_main_archive: None,
                initialized: AtomicBool::new(true), stack_reserve: 0,
            }));
            Fake { base }
        }
        fn entry(&self) -> usize {
            self.base + 0x100
        }
    }

    impl Drop for Fake {
        fn drop(&mut self) {
            crate::modules::unregister_mapped(self.base);
        }
    }

    fn ready() -> bool {
        if std::is_x86_feature_detected!("avx") {
            eprintln!("SKIPPED westmere_block tests: this CPU has AVX (no #UD to translate)");
            return false;
        }
        if crate::westmere_dispatch::hot_region_vex_env().is_err() {
            eprintln!("SKIPPED westmere_block tests: no upper-YMM bank in this test binary's TLS");
            return false;
        }
        TEST_ON.with(|on| on.set(true));
        assert!(enabled());
        crate::eh::install_illegal_instruction_last();
        true
    }

    /// A detour as `larp_loader::detour` lays it out (`jmp relay` and INT3s at `begin`; at the
    /// relay `jmp [rip+0]` to the hook, the copy, `jmp [rip+0]` back): the guest's bytes come back
    /// with the copy's RIP-relative and `call rel32` fields aimed from `begin` again.
    fn fake_detour(begin: usize, relay: usize, original: &[u8], fields: &[(usize, usize, bool)], fill: u8, back: usize) -> (Vec<u8>, Vec<u8>) {
        let len = original.len();
        let copy = relay + 14;
        let mut copied = original.to_vec();
        // (field offset, end of its instruction, call): the target stays, the origin moves
        for &(field, next, _) in fields {
            let old = i32::from_le_bytes(original[field..field + 4].try_into().unwrap());
            let target = (begin + next).wrapping_add_signed(old as isize);
            let new = i32::try_from(target as i64 - (copy + next) as i64).unwrap();
            copied[field..field + 4].copy_from_slice(&new.to_le_bytes());
        }
        let mut entry = vec![0xe9];
        entry.extend_from_slice(&i32::try_from(relay as i64 - (begin + 5) as i64).unwrap().to_le_bytes());
        entry.resize(len, fill);
        entry.resize(DETOUR_MOST, 0x90);
        let mut at_relay = FAR_JUMP.to_vec();
        at_relay.extend_from_slice(&0x7ff6_1234_5678u64.to_le_bytes());
        at_relay.extend_from_slice(&copied);
        at_relay.extend_from_slice(&FAR_JUMP);
        at_relay.extend_from_slice(&(back as u64).to_le_bytes());
        at_relay.resize(DETOUR_SLOT, 0xcc);
        (entry, at_relay)
    }

    #[test]
    fn a_detoured_functions_first_bytes_come_back_aimed_from_its_entry() {
        let (begin, relay) = (0x1_4000_1000usize, 0x1_3ffd_0060usize);
        // mov rax, [rip+0x1234]; call +0x500; then a third: sub rsp, 0x28
        let original = [0x48, 0x8b, 0x05, 0x34, 0x12, 0, 0, 0xe8, 0x00, 0x05, 0, 0, 0x48, 0x83, 0xec, 0x28];
        let fields = [(3, 7, false), (8, 12, true)];
        let (entry, at_relay) = fake_detour(begin, relay, &original, &fields, 0xcc, begin + original.len());
        assert_ne!(at_relay[14..14 + original.len()], original, "the copy's fields moved");
        assert_eq!(detour_displaced(begin, &entry, relay, &at_relay).as_deref(), Some(&original[..]));
        // not this layout: a jump back elsewhere, the rest not INT3s, another relay, a branch
        let (entry, at_relay) = fake_detour(begin, relay, &original, &fields, 0xcc, begin + 12);
        assert_eq!(detour_displaced(begin, &entry, relay, &at_relay), None, "jump back inside");
        let (entry, at_relay) = fake_detour(begin, relay, &original, &fields, 0x90, begin + original.len());
        assert_eq!(detour_displaced(begin, &entry, relay, &at_relay), None, "fill");
        let (entry, mut at_relay) = fake_detour(begin, relay, &original, &fields, 0xcc, begin + original.len());
        at_relay[1] = 0x15;
        assert_eq!(detour_displaced(begin, &entry, relay, &at_relay), None, "relay");
        let jumps = [0x48, 0x89, 0xc8, 0xeb, 0x10];
        let (entry, at_relay) = fake_detour(begin, relay, &jumps, &[], 0xcc, begin + jumps.len());
        assert_eq!(detour_displaced(begin, &entry, relay, &at_relay), None, "a branch displaced");
    }

    /// A translated detoured function's copy goes on in the translation: the jump back's target
    /// becomes the translation of `begin + len`, only from `begin + len` itself and only as one
    /// store inside a cache line.
    #[test]
    fn a_detours_jump_back_goes_on_in_the_translation() {
        let (begin, len, native) = (0x7_7100_0000usize, 12usize, retarget_detour as *const () as usize);
        let arena = native & !0xfff;
        register_test_arena(0x1000, arena, 0x1000);
        let mut page = vec![0u64; 64];
        let base = (page.as_mut_ptr() as usize).next_multiple_of(64);
        let run = |field: usize, value: usize| -> usize {
            unsafe { std::ptr::write_unaligned(field as *mut u64, value as u64) };
            DETOURED.write().unwrap().insert(begin, (len, field));
            CACHE.get_or_init(|| RwLock::new(HashMap::new())).write().unwrap().insert(begin + len, Some(native));
            retarget_detour(begin);
            DETOURED.write().unwrap().remove(&begin);
            CACHE.get().unwrap().write().unwrap().remove(&(begin + len));
            unsafe { std::ptr::read_unaligned(field as *const u64) as usize }
        };
        assert_eq!(run(base + 8, begin + len), native, "retargeted");
        assert_eq!(run(base + 16, begin + len + 1), begin + len + 1, "another target: left");
        assert_eq!(run(base + 60, begin + len), begin + len, "across a cache line: left");
        drop(page);
        unregister_test_arena(arena);
    }

    /// Displaced bytes of a detoured function are no translation's entry (`DETOURED`): the hook
    /// keeps the function's entry.
    #[test]
    fn a_detoured_functions_displaced_bytes_are_no_entry() {
        let begin = 0x7_7000_0000usize;
        DETOURED.write().unwrap().insert(begin, (12, 0));
        let inside = (detoured(begin), detoured(begin + 11), detoured(begin + 12), detoured(begin - 1));
        DETOURED.write().unwrap().remove(&begin);
        assert_eq!(inside, (true, true, false, false));
    }

    /// `entered_why` (the 2^n-th trap's diagnosis) looks up the return address with `find`
    /// holding no guard of `BLOCKS`: a second read on the same thread deadlocks behind a writer
    /// queued between the two (the Dec 15 world-entry hang).
    #[test]
    fn entered_why_looks_up_the_return_address_with_blocks_free() {
        let (rip, top) = (0x7777_0000usize, 0x7777_1000usize);
        ENTERED_FROM.lock().unwrap().get_or_insert_with(Default::default).insert(rip, top);
        TEST_FIND_FREE.with(|v| *v.borrow_mut() = Some(Vec::new()));
        let why = entered_why(rip);
        let free = TEST_FIND_FREE.with(|v| v.borrow_mut().take().unwrap());
        ENTERED_FROM.lock().unwrap().as_mut().unwrap().remove(&rip);
        assert!(why.contains("[rsp]"), "{why}");
        assert_eq!(free, vec![true], "{why}");
    }
    #[test]
    fn a_straight_vex_run_becomes_one_block_with_the_sdm_result() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        // vaddss xmm0, xmm1, xmm2; vmulss xmm0, xmm0, xmm3; ret  -> (b + c) * d
        let fake = Fake::new("block_straight.exe", &[0xc5, 0xf2, 0x58, 0xc2, 0xc5, 0xfa, 0x59, 0xc3, 0xc3]);
        let f: extern "win64" fn(f32, f32, f32, f32) -> f32 = unsafe { std::mem::transmute(fake.entry()) };
        let before = counts();
        assert_eq!(f(0.0, 1.5, 2.5, 3.0), 12.0);
        assert_eq!(f(9.0, -1.0, 0.25, 4.0), -3.0);
        let after = counts();
        assert_eq!(after.1 - before.1, 1, "one translation");
        assert_eq!(after.0 - before.0, 2, "two entries, one per call");
        // the block's first exact-state point is its guest start
        let native = CACHE.get().unwrap().read().unwrap()[&fake.entry()].unwrap();
        assert_eq!(exact_point(native), Some(fake.entry()));
        assert!(claims(native));
    }

    #[test]
    fn a_loop_runs_inside_its_block_without_trapping_again() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        // mov eax, 100; loop: vaddss xmm0, xmm0, xmm1; dec eax; jnz loop; ret  -> a + 100 * b
        let code = [0xb8, 100, 0, 0, 0, 0xc5, 0xfa, 0x58, 0xc1, 0xff, 0xc8, 0x75, 0xf8, 0xc3];
        let fake = Fake::new("block_loop.exe", &code);
        let f: extern "win64" fn(f32, f32) -> f32 = unsafe { std::mem::transmute(fake.entry()) };
        let before = counts();
        assert_eq!(f(1.0, 0.5), 51.0);
        let after = counts();
        assert_eq!((after.0 - before.0, after.1 - before.1), (1, 1), "one trap for the whole loop");
    }

    #[test]
    fn a_block_unwinds_as_the_leaf_it_stands_for() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        use windows_sys::Win32::System::Diagnostics::Debug::{RtlLookupFunctionEntry, RtlVirtualUnwind, CONTEXT, UNW_FLAG_NHANDLER};
        let fake = Fake::new("block_unwind.exe", &[0xc5, 0xf2, 0x58, 0xc2, 0xc3]);
        let f: extern "win64" fn(f32, f32, f32) -> f32 = unsafe { std::mem::transmute(fake.entry()) };
        assert_eq!(f(0.0, 1.0, 2.0), 3.0);
        let native = CACHE.get().unwrap().read().unwrap()[&fake.entry()].unwrap();
        let mut image = 0u64;
        let entry = unsafe { RtlLookupFunctionEntry(native as u64, &mut image, std::ptr::null_mut()) };
        assert!(!entry.is_null(), "the block has a function-table entry");
        assert!(image as usize <= native && native < image as usize + CHUNK, "the chunk's own table");
        // A frame in the block with the return address at [rsp] unwinds to that address.
        let stack = [0x1234_5678usize, 0];
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Rip = native as u64;
        ctx.Rsp = stack.as_ptr() as u64;
        let (mut data, mut frame) = (std::ptr::null_mut(), 0u64);
        unsafe { RtlVirtualUnwind(UNW_FLAG_NHANDLER, image, native as u64, entry, &mut ctx, &mut data, &mut frame, std::ptr::null_mut()) };
        assert_eq!(ctx.Rip, 0x1234_5678);
        assert_eq!(ctx.Rsp, stack.as_ptr() as u64 + 8);
    }

    #[test]
    fn calls_stack_writes_and_branches_into_an_instruction_end_a_block() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        // vaddss; push rax  -> the block is the vaddss alone
        let code = [0xc5, 0xf2, 0x58, 0xc2, 0x50, 0xc3];
        let (listed, end) = plan(0x1000, &code, true, 0x1000 + code.len()).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(end, 0x1004);
        // vaddss; call rel32  -> ends before the call
        let code = [0xc5, 0xf2, 0x58, 0xc2, 0xe8, 0, 0, 0, 0, 0xc3];
        assert_eq!(plan(0x1000, &code, true, 0x1000 + code.len()).unwrap().0.len(), 1);
        // vaddss; jz +1 (into the middle of the mov after it); mov eax, 1; ret  -> the vaddss alone
        let code = [0xc5, 0xf2, 0x58, 0xc2, 0x74, 0x01, 0xb8, 1, 0, 0, 0, 0xc3];
        let (listed, end) = plan(0x1000, &code, true, 0x1000 + code.len()).unwrap();
        assert_eq!((listed.len(), end), (1, 0x1004));
        // vaddss; jmp +5; mov eax, 1  -> the jmp is the block's exit
        let code = [0xc5, 0xf2, 0x58, 0xc2, 0xeb, 0x05, 0xb8, 1, 0, 0, 0];
        let (listed, end) = plan(0x1000, &code, true, 0x1000 + code.len()).unwrap();
        assert_eq!((listed.len(), end), (2, 0x1006));
        // a block must start at a form it translates
        assert!(plan(0x1000, &[0x50, 0xc3], true, 0x1002).is_none());
        // RET only in a leaf
        let code = [0xc5, 0xf2, 0x58, 0xc2, 0xc3];
        assert_eq!(plan(0x1000, &code, false, 0x1005).unwrap().0.len(), 1);
        assert_eq!(plan(0x1000, &code, true, 0x1005).unwrap().0.len(), 2);
    }

    #[test]
    fn chained_unwind_codes_are_flattened_with_an_empty_prologue() {
        // A fragment (2 codes, chained) to its parent (3 codes: push rbx, push rsi, sub rsp 0x28)
        // laid out in a buffer standing for the image.
        let mut image = vec![0u8; 0x200];
        // parent at 0x100: version 1, prolog 8, 3 codes, no frame
        image[0x100..0x104].copy_from_slice(&[1, 8, 3, 0]);
        image[0x104..0x10a].copy_from_slice(&[0x08, 0x42, 0x02, 0x60, 0x01, 0x30]);
        // fragment at 0x40: version 1 | CHAININFO, prolog 4, 1 code, chained to (0, 0, 0x100)
        image[0x40..0x44].copy_from_slice(&[1 | 4 << 3, 4, 1, 0]);
        image[0x44..0x46].copy_from_slice(&[0x04, 0x72]);
        image[0x48..0x54].copy_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0]);
        let info = flat_unwind_info(image.as_ptr() as usize, 0x40).unwrap();
        assert_eq!(info, vec![1, 0, 4, 0, 0x04, 0x72, 0x08, 0x42, 0x02, 0x60, 0x01, 0x30]);
        // an odd count is padded to an even code array
        let info = flat_unwind_info(image.as_ptr() as usize, 0x100).unwrap();
        assert_eq!(info, vec![1, 0, 3, 0, 0x08, 0x42, 0x02, 0x60, 0x01, 0x30, 0, 0]);
        // version 2 (epilogue codes): refused
        image[0x100] = 2;
        assert!(flat_unwind_info(image.as_ptr() as usize, 0x40).is_none());
    }

    #[test]
    fn a_fault_in_a_block_is_the_guest_instructions_and_resumes_there() {
        use std::sync::atomic::AtomicU64;
        use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, RemoveVectoredExceptionHandler, EXCEPTION_POINTERS};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        static EXPECT: AtomicUsize = AtomicUsize::new(0);
        static SEEN: AtomicUsize = AtomicUsize::new(0);
        static GOOD: AtomicU64 = AtomicU64::new(0);
        unsafe extern "system" fn fix(info: *mut EXCEPTION_POINTERS) -> i32 {
            let rec = &*(*info).ExceptionRecord;
            let ctx = &mut *(*info).ContextRecord;
            if rec.ExceptionCode as u32 != 0xc000_0005 || ctx.Rip as usize != EXPECT.load(Ordering::SeqCst) {
                return 0;
            }
            SEEN.store(rec.ExceptionAddress as usize, Ordering::SeqCst);
            ctx.Rcx = GOOD.load(Ordering::SeqCst);
            -1
        }
        // vaddss xmm1, xmm1, xmm1; vmovss xmm0, [rcx]; vaddss xmm0, xmm0, xmm1; ret  -> *p + 2b
        let fake = Fake::new("block_fault.exe", &[0xc5, 0xf2, 0x58, 0xc9, 0xc5, 0xfa, 0x10, 0x01, 0xc5, 0xfa, 0x58, 0xc1, 0xc3]);
        let value = 1.25f32;
        GOOD.store(&value as *const f32 as u64, Ordering::SeqCst);
        EXPECT.store(fake.entry() + 4, Ordering::SeqCst);
        let handler = unsafe { AddVectoredExceptionHandler(0, Some(fix)) };
        let f: extern "win64" fn(*const f32, f32) -> f32 = unsafe { std::mem::transmute(fake.entry()) };
        let result = f(0x10 as *const f32, 3.0);
        unsafe { RemoveVectoredExceptionHandler(handler) };
        assert_eq!(SEEN.load(Ordering::SeqCst), fake.entry() + 4, "shown at the guest load");
        assert_eq!(result, 7.25, "resumed at the guest load with xmm1 already doubled");
        // Resumed after a memory fault, the guest load started a block of its own.
        assert!(CACHE.get().unwrap().read().unwrap().get(&(fake.entry() + 4)).is_some_and(|b| b.is_some()));
    }

    /// A fake image with one function at 0x100 that has a function-table entry: `code`, its
    /// UNWIND_INFO `unwind` at 0x9000, registered with RtlAddFunctionTable.
    fn with_function(name: &str, code: &[u8], unwind: &[u8]) -> Fake {
        use windows_sys::Win32::System::Diagnostics::Debug::{RtlAddFunctionTable, IMAGE_RUNTIME_FUNCTION_ENTRY};
        let fake = Fake::new(name, code);
        unsafe {
            std::ptr::copy_nonoverlapping(unwind.as_ptr(), (fake.base + 0x9000) as *mut u8, unwind.len());
            let row = (fake.base + 0x8000) as *mut RuntimeFunction;
            *row = RuntimeFunction { begin: 0x100, end: 0x100 + code.len() as u32, unwind: 0x9000 };
            assert!(RtlAddFunctionTable(row as *const IMAGE_RUNTIME_FUNCTION_ENTRY, 1, fake.base as u64));
        }
        fake
    }

    static FRAMES: StdMutex<Vec<usize>> = StdMutex::new(Vec::new());
    static WALKED: StdMutex<Vec<(usize, usize)>> = StdMutex::new(Vec::new());

    extern "win64" fn doubled_with_a_backtrace(x: f32) -> f32 {
        use windows_sys::Win32::System::Diagnostics::Debug::RtlCaptureStackBackTrace;
        let mut frames = [std::ptr::null_mut(); 8];
        let n = unsafe { RtlCaptureStackBackTrace(0, 8, frames.as_mut_ptr(), std::ptr::null_mut()) } as usize;
        *FRAMES.lock().unwrap() = frames[..n].iter().map(|p| *p as usize).collect();
        // The exception dispatcher's walk: RtlLookupFunctionEntry + RtlVirtualUnwind per frame.
        unsafe {
            use windows_sys::Win32::System::Diagnostics::Debug::{RtlCaptureContext, RtlLookupFunctionEntry, RtlVirtualUnwind, CONTEXT, UNW_FLAG_NHANDLER};
            let mut ctx: CONTEXT = std::mem::zeroed();
            RtlCaptureContext(&mut ctx);
            let mut walked = Vec::new();
            for k in 0..3 {
                walked.push((ctx.Rip as usize, ctx.Rsp as usize));
                if k == 2 {
                    break;
                }
                let mut base = 0u64;
                let e = RtlLookupFunctionEntry(ctx.Rip, &mut base, std::ptr::null_mut());
                if e.is_null() {
                    ctx.Rip = *(ctx.Rsp as *const u64);
                    ctx.Rsp += 8;
                } else {
                    let (mut data, mut frame) = (std::ptr::null_mut(), 0u64);
                    RtlVirtualUnwind(UNW_FLAG_NHANDLER, base, ctx.Rip, e, &mut ctx, &mut data, &mut frame, std::ptr::null_mut());
                }
            }
            *WALKED.lock().unwrap() = walked;
        }
        x * 2.0
    }

    #[test]
    fn a_whole_function_with_a_frame_and_a_call_runs_translated_and_unwinds_through_its_caller() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        TEST_FUNCTIONS.with(|on| on.set(true));
        // push rbx; sub rsp, 0x20; mov rbx, r8; vaddss xmm0, xmm0, xmm1; call rbx;
        // vaddss xmm0, xmm0, xmm0; add rsp, 0x20; pop rbx; ret        -> ((a + b) * 2) * 2
        let code = [0x53, 0x48, 0x83, 0xec, 0x20, 0x4c, 0x89, 0xc3, 0xc5, 0xfa, 0x58, 0xc1, 0xff, 0xd3,
            0xc5, 0xfa, 0x58, 0xc0, 0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3];
        // version 1, prologue 5 bytes, 2 codes: at 5 ALLOC_SMALL 0x20, at 1 PUSH_NONVOL rbx
        let fake = with_function("function_frame.exe", &code, &[0x01, 0x05, 0x02, 0x00, 0x05, 0x32, 0x01, 0x30]);
        let f: extern "win64" fn(f32, f32, extern "win64" fn(f32) -> f32) -> f32 = unsafe { std::mem::transmute(fake.entry()) };
        let before = (counts(), function_counts());
        assert_eq!(f(1.5, 2.0, doubled_with_a_backtrace), 14.0);
        let mid = (counts(), function_counts());
        assert_eq!(mid.1 .0 - before.1 .0, 1, "the function was translated once");
        assert_eq!(mid.0 .0 - before.0 .0, 1, "one trap entered the translation; the rest ran there");
        // The exception dispatcher's walk from the callee: the helper, the translation (its
        // return address), then the test, with RSP past the translation's frame (0x20 + rbx + the
        // return address). (RtlCaptureStackBackTrace's walk stops at a frame in a growable
        // table: a diagnostic walk, not the one exceptions take.)
        let native = functions().read().unwrap()[&fake.entry()];
        let block = find(native).unwrap();
        let walked = WALKED.lock().unwrap().clone();
        let inside = |a: usize| block.native <= a && a < block.native + block.len;
        let i = walked.iter().position(|&(rip, _)| inside(rip)).expect("a frame in the translation");
        let (caller, caller_rsp) = *walked.get(i + 1).expect("unwound past the translation");
        assert!(!(fake.base..fake.base + 0x10000).contains(&caller) && !inside(caller), "{caller:#x}");
        assert_eq!(caller_rsp, walked[i].1 + 0x30, "the translation's frame: 0x20, rbx, return address");
        assert!(FRAMES.lock().unwrap().iter().any(|&a| inside(a)));
        // Again: one more trap at the guest entry. Then with the entry jump: none.
        assert_eq!(f(-1.0, 0.25, doubled_with_a_backtrace), -3.0);
        assert_eq!(counts().0 - mid.0 .0, 1);
        unsafe { patch_entry(fake.entry(), native).unwrap() };
        let patched = counts().0;
        assert_eq!(f(0.5, 0.5, doubled_with_a_backtrace), 4.0);
        assert_eq!(counts().0, patched, "entered through the entry jump, no trap");
        // A #UD reported at the patched entry decodes the guest's own bytes; an address
        // without a recorded jump keeps its live bytes.
        let mut seen = [0u8; 8];
        assert!(entry_original_code(fake.entry(), &mut seen));
        assert_eq!(seen.to_vec(), code[..8].to_vec());
        let mut other = [0u8; 4];
        assert!(!entry_original_code(fake.entry() + 0x20, &mut other));
        assert_eq!(other, [0; 4]);
        // A later translation reads the guest's own bytes under the entry jump (S81: functions
        // patched at preload were refused, their entry read back as `jmp translation`).
        assert_eq!(unsafe { std::slice::from_raw_parts(fake.entry() as *const u8, 1) }[0], 0xe9);
        assert_eq!(guest_source(fake.entry(), fake.entry() + code.len()), code.to_vec());
        assert_eq!(guest_source(fake.entry() + 2, fake.entry() + 8), code[2..8].to_vec(), "a range starting inside the entry");
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    #[test]
    fn movbe_loads_run_translated_as_a_load_and_a_byte_swap() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        TEST_FUNCTIONS.with(|on| on.set(true));
        // vxorps xmm0, xmm0, xmm0 (its trap enters the translation); movbe eax, [rcx]; movbe r9,
        // [rdx]; movbe r10, [rip+14]; add rax, r9; add rax, r10; ret; then at +36 the RIP-relative
        // operand's 8 bytes
        let mut code = vec![0xc5, 0xf8, 0x57, 0xc0, 0x0f, 0x38, 0xf0, 0x01, 0x4c, 0x0f, 0x38, 0xf0, 0x0a, 0x4c, 0x0f, 0x38, 0xf0, 0x15, 14, 0, 0, 0,
            0x4c, 0x01, 0xc8, 0x4c, 0x01, 0xd0, 0xc3];
        code.resize(36, 0xcc);
        code.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        let plan = plan_function(&code, 0x1000, 0x1000 + 29, 0, &[]).unwrap();
        assert_eq!(plan.items.iter().filter(|it| matches!(it.kind, F::MovbeLoad { .. })).count(), 3);
        let fake = with_function("movbe_loads.exe", &code[..29], &[0x01, 0x00, 0x00, 0x00]);
        unsafe { std::ptr::copy_nonoverlapping(code[29..].as_ptr(), (fake.entry() + 29) as *mut u8, code.len() - 29) };
        let f: extern "win64" fn(*const u32, *const u64) -> u64 = unsafe { std::mem::transmute(fake.entry()) };
        let (a, b) = (0x1122_3344u32 | 0x8000_0000, 0x0102_0304_0506_0708u64);
        let rip = u64::from_le_bytes([1, 2, 3, 4, 5, 6, 7, 8]);
        let expected = (a.swap_bytes() as u64).wrapping_add(b.swap_bytes()).wrapping_add(rip.swap_bytes());
        let before = (counts(), function_counts());
        assert_eq!(f(&a, &b), expected, "first call: a trap enters the translation");
        assert_eq!(function_counts().0 - before.1 .0, 1, "translated");
        let native = functions().read().unwrap()[&fake.entry()];
        unsafe { patch_entry(fake.entry(), native).unwrap() };
        let patched = counts().0;
        let (a, b) = (0xdead_beefu32, 0xfedc_ba98_7654_3210u64);
        assert_eq!(f(&a, &b), (a.swap_bytes() as u64).wrapping_add(b.swap_bytes()).wrapping_add(rip.swap_bytes()));
        assert_eq!(counts().0, patched, "no trap: the loads ran translated");
        // the translation holds no MOVBE
        let block = find(native).unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(block.native as *const u8, block.len) };
        assert!(!bytes.windows(3).any(|w| w == [0x0f, 0x38, 0xf0]));
        TEST_FUNCTIONS.with(|on| on.set(false));
        // a 16-bit movbe (66) and a store stay copied
        assert!(plan_function(&[0x66, 0x0f, 0x38, 0xf0, 0x01, 0xc3], 0x1000, 0x1006, 0, &[]).unwrap().items.iter().all(|it| !matches!(it.kind, F::MovbeLoad { .. })));
        assert!(plan_function(&[0x0f, 0x38, 0xf1, 0x01, 0xc3], 0x1000, 0x1005, 0, &[]).unwrap().items.iter().all(|it| !matches!(it.kind, F::MovbeLoad { .. })));
    }

    /// S120: `movbe [rsp+0x2c], ecx` in a hash helper on the title's main thread (+0x5059f25, the
    /// run's most frequent #UD). Stores to the stack run translated as bswap, mov, bswap: the
    /// stored bytes swapped, the source register and the flags as they were.
    #[test]
    fn movbe_stores_to_the_stack_run_translated_with_the_source_and_flags_kept() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        TEST_FUNCTIONS.with(|on| on.set(true));
        let code: Vec<u8> = [
            &[0xc5, 0xf8, 0x57, 0xc0][..],               // vxorps xmm0, xmm0, xmm0 (its trap enters)
            &[0x48, 0x83, 0xec, 0x18],                   // sub rsp, 0x18
            &[0xf9],                                     // stc
            &[0x0f, 0x38, 0xf1, 0x4c, 0x24, 0x08],       // movbe [rsp+8], ecx
            &[0x4c, 0x0f, 0x38, 0xf1, 0x4c, 0x24, 0x10], // movbe [rsp+0x10], r9
            &[0x8b, 0x44, 0x24, 0x08],                   // mov eax, [rsp+8]
            &[0x48, 0x83, 0xd0, 0x00],                   // adc rax, 0: the carry kept
            &[0x48, 0x03, 0x44, 0x24, 0x10],             // add rax, [rsp+0x10]
            &[0x48, 0x29, 0xc8],                         // sub rax, rcx: rcx as it was
            &[0x4c, 0x29, 0xc8],                         // sub rax, r9: r9 as it was (not swapped: sub tells)
            &[0x48, 0x83, 0xc4, 0x18],                   // add rsp, 0x18
            &[0xc3],
        ].concat();
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 0, &[]).unwrap();
        assert_eq!(plan.items.iter().filter(|it| matches!(it.kind, F::MovbeStore { .. })).count(), 2);
        let fake = with_function("movbe_stores.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let f: extern "win64" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(fake.entry()) };
        let expect = |a: u32, b: u64| (a.swap_bytes() as u64 + 1).wrapping_add(b.swap_bytes()).wrapping_sub(a as u64).wrapping_sub(b);
        let before = function_counts();
        assert_eq!(f(0x1122_3344, 0, 0, 0x0102_0304_0506_0708), expect(0x1122_3344, 0x0102_0304_0506_0708), "first call: a trap enters");
        assert_eq!(function_counts().0 - before.0, 1, "translated");
        let native = functions().read().unwrap()[&fake.entry()];
        unsafe { patch_entry(fake.entry(), native).unwrap() };
        let patched = counts().0;
        for (a, b) in [(0xdead_beefu32, 0xfedc_ba98_7654_3210u64), (0x8000_0001, 0x8000_0000_0000_00ff), (0, u64::MAX)] {
            assert_eq!(f(a as u64, 0, 0, b), expect(a, b), "{a:#x} {b:#x}");
        }
        assert_eq!(counts().0, patched, "no trap: the stores ran translated");
        let block = find(native).unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(block.native as *const u8, block.len) };
        assert!(!bytes.windows(3).any(|w| w == [0x0f, 0x38, 0xf1]), "no MOVBE left");
        TEST_FUNCTIONS.with(|on| on.set(false));
        // stays copied: a store not to the stack, with an index, from RSP, or 16-bit
        for other in [&[0x0f, 0x38, 0xf1, 0x01, 0xc3][..], &[0x0f, 0x38, 0xf1, 0x0c, 0x04, 0xc3], &[0x0f, 0x38, 0xf1, 0x64, 0x24, 0x08, 0xc3],
            &[0x66, 0x0f, 0x38, 0xf1, 0x4c, 0x24, 0x08, 0xc3]] {
            let plan = plan_function(other, 0x1000, 0x1000 + other.len(), 0, &[]).unwrap();
            assert!(plan.items.iter().all(|it| !matches!(it.kind, F::MovbeStore { .. })), "{other:02x?}");
        }
    }

    #[test]
    fn masked_moves_and_lane_permutes_run_translated_without_touching_masked_out_elements() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        // f(rcx: 16 bytes before a no-access page, rdx: out, r8: mask, r9: 32 readable bytes)
        let code: Vec<u8> = [
            &[0xc4, 0xc1, 0x7e, 0x6f, 0x08][..],             // vmovdqu ymm1, [r8]
            &[0xc4, 0xe2, 0x75, 0x2c, 0x11],                 // vmaskmovps ymm2, ymm1, [rcx]
            &[0xc5, 0xfe, 0x7f, 0x12],                       // vmovdqu [rdx], ymm2
            &[0xc4, 0xe2, 0xf5, 0x8c, 0x19],                 // vpmaskmovq ymm3, ymm1, [rcx]
            &[0xc5, 0xfe, 0x7f, 0x5a, 0x20],                 // vmovdqu [rdx+32], ymm3
            &[0xc4, 0xe2, 0x75, 0x2f, 0x52, 0x40],           // vmaskmovpd [rdx+64], ymm1, ymm2
            &[0xc4, 0xe2, 0x71, 0x8c, 0x21],                 // vpmaskmovd xmm4, xmm1, [rcx]
            &[0xc5, 0xfe, 0x7f, 0x62, 0x60],                 // vmovdqu [rdx+96], ymm4 (upper zero)
            &[0xc4, 0xe3, 0x6d, 0x06, 0xeb, 0x21],           // vperm2f128 ymm5, ymm2, ymm3, 0x21
            &[0xc5, 0xfe, 0x7f, 0xaa, 0x80, 0, 0, 0],        // vmovdqu [rdx+128], ymm5
            &[0xc4, 0xc3, 0x75, 0x46, 0x31, 0x83],           // vperm2i128 ymm6, ymm1, [r9], 0x83
            &[0xc5, 0xfe, 0x7f, 0xb2, 0xa0, 0, 0, 0],        // vmovdqu [rdx+160], ymm6
            &[0xc4, 0xe2, 0x75, 0x8e, 0x31],                 // vpmaskmovd [rcx], ymm1, ymm6
            &[0xc5, 0xf8, 0x77, 0xc3],                       // vzeroupper; ret
        ].concat();
        for bytes in [&[0xc4, 0xe2, 0x75, 0x2c, 0x11][..], &[0xc4, 0xe2, 0xf5, 0x8c, 0x19], &[0xc4, 0xe2, 0x75, 0x2f, 0x52, 0x40],
            &[0xc4, 0xe2, 0x71, 0x8c, 0x21], &[0xc4, 0xe3, 0x6d, 0x06, 0xeb, 0x21], &[0xc4, 0xc3, 0x75, 0x46, 0x31, 0x83], &[0xc4, 0xe2, 0x75, 0x8e, 0x31]] {
            let v = vex::decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?} not admitted"));
            assert!(vex::lower(&v, &crate::westmere_dispatch::hot_region_vex_env().unwrap(), 0x10_0000, 0x10_0010).is_some(), "{bytes:02x?} lowers");
        }
        // register forms (#UD), W1 vmaskmovps, VEX.128 vperm2f128: refused
        assert!(vex::decode(&[0xc4, 0xe2, 0x75, 0x2c, 0xd1]).is_none());
        assert!(vex::decode(&[0xc4, 0xe2, 0xf5, 0x2c, 0x11]).is_none());
        assert!(vex::decode(&[0xc4, 0xe3, 0x69, 0x06, 0xeb, 0x21]).is_none());
        let page = unsafe { VirtualAlloc(std::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) } as usize;
        assert_ne!(page, 0);
        let mut old = 0;
        assert_ne!(unsafe { VirtualProtect((page + 0x1000) as *const _, 0x1000, PAGE_NOACCESS, &mut old) }, 0);
        let data = (page + 0x1000 - 16) as *mut u32;
        TEST_FUNCTIONS.with(|on| on.set(true));
        let fake = with_function("masked_moves.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let f: extern "win64" fn(*mut u32, *mut u32, *const u32, *const u32) = unsafe { std::mem::transmute(fake.entry()) };
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut patched = None;
        for case in 0..48 {
            if case == 1 {
                let native = functions().read().unwrap()[&fake.entry()];
                unsafe { patch_entry(fake.entry(), native).unwrap() };
                patched = Some(counts().0);
            }
            // the mask: dwords 4..7 (the no-access page's elements) clear, 0..3 random signs
            let mut mask = [0u32; 8];
            for (i, m) in mask.iter_mut().enumerate() {
                *m = next() as u32;
                if i >= 4 { *m &= 0x7fff_ffff; }
            }
            let input: [u32; 4] = std::array::from_fn(|_| next() as u32);
            unsafe { std::ptr::copy_nonoverlapping(input.as_ptr(), data, 4) };
            let other: [u32; 8] = std::array::from_fn(|_| next() as u32);
            let mut out = [0x5a5a_5a5au32; 48];
            f(data, out.as_mut_ptr(), mask.as_ptr(), other.as_ptr());
            let on = |i: usize| mask[i] >> 31 != 0;
            let elem = |i: usize| if i < 4 { input[i] } else { 0xdead } ;
            // vmaskmovps ymm2
            let ymm2: [u32; 8] = std::array::from_fn(|i| if on(i) { elem(i) } else { 0 });
            assert_eq!(out[..8], ymm2, "case {case}: vmaskmovps load, mask {mask:08x?}");
            // vpmaskmovq ymm3: qword q from dwords 2q, 2q+1 when dword 2q+1's sign is set
            let ymm3: [u32; 8] = std::array::from_fn(|i| if on(i | 1) { elem(i) } else { 0 });
            assert_eq!(out[8..16], ymm3, "case {case}: vpmaskmovq load");
            // vmaskmovpd store: enabled qwords of ymm2, others untouched
            let stored: [u32; 8] = std::array::from_fn(|i| if on(i | 1) { ymm2[i] } else { 0x5a5a_5a5a });
            assert_eq!(out[16..24], stored, "case {case}: vmaskmovpd store");
            // vpmaskmovd xmm4: low four, upper half zero
            let xmm4: [u32; 8] = std::array::from_fn(|i| if i < 4 && on(i) { input[i] } else { 0 });
            assert_eq!(out[24..32], xmm4, "case {case}: vpmaskmovd xmm load");
            // vperm2f128 0x21: ymm2's high lane, then ymm3's low lane
            let ymm5: [u32; 8] = std::array::from_fn(|i| if i < 4 { ymm2[4 + i] } else { ymm3[i - 4] });
            assert_eq!(out[32..40], ymm5, "case {case}: vperm2f128");
            // vperm2i128 [r9], 0x83: the memory high lane, then zero
            let ymm6: [u32; 8] = std::array::from_fn(|i| if i < 4 { other[4 + i] } else { 0 });
            assert_eq!(out[40..48], ymm6, "case {case}: vperm2i128");
            // vpmaskmovd store to [rcx]: enabled dwords (0..3 only) from ymm6
            let after = unsafe { std::slice::from_raw_parts(data, 4) };
            let expect: [u32; 4] = std::array::from_fn(|i| if on(i) { ymm6[i] } else { input[i] });
            assert_eq!(after, expect, "case {case}: vpmaskmovd store");
        }
        assert_eq!(counts().0, patched.unwrap(), "no trap after the entry jump: the masked moves ran translated");
        TEST_FUNCTIONS.with(|on| on.set(false));
        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn mulx_runs_translated_with_both_halves_and_flags_kept() {
        use crate::westmere_bmi_stub as stub;
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        assert_eq!(stub::decode(&[0xc4, 0x62, 0xfb, 0xf6, 0xc9]).unwrap(), stub::Bmi { op: stub::Op::Mulx, wide: true, dst: 9, a: 1, b: 0, len: 5, mem: None });
        TEST_FUNCTIONS.with(|on| on.set(true));
        // f(rcx, rdx, r8: *mut [u64; 4]) -> u64: stc; mulx r9, rax, rcx; adc rax, 0 (CF kept: +1);
        // mov [r8], r9; mulx r10d, r11d, [r8] (32-bit, memory: r9's low dword); mov [r8+8], r10;
        // mov [r8+16], r11; mulx rcx, rcx, rcx (one register: the high half); mov [r8+24], rcx;
        // vxorps first: its trap enters the translation
        let code: Vec<u8> = [
            &[0xc5, 0xf8, 0x57, 0xc0][..],
            &[0xf9], &[0xc4, 0x62, 0xfb, 0xf6, 0xc9], &[0x48, 0x83, 0xd0, 0x00], &[0x4d, 0x89, 0x08],
            &[0xc4, 0x42, 0x23, 0xf6, 0x10], &[0x4d, 0x89, 0x50, 0x08], &[0x4d, 0x89, 0x58, 0x10],
            &[0xc4, 0xe2, 0xf3, 0xf6, 0xc9], &[0x49, 0x89, 0x48, 0x18], &[0xc3],
        ].concat();
        let m32 = stub::decode(&[0xc4, 0x42, 0x23, 0xf6, 0x10]).unwrap();
        assert_eq!((m32.op, m32.wide, m32.dst, m32.a, m32.b), (stub::Op::Mulx, false, 10, stub::MEMORY, 11));
        let fake = with_function("mulx.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let f: extern "win64" fn(u64, u64, *mut [u64; 4]) -> u64 = unsafe { std::mem::transmute(fake.entry()) };
        let mut patched = None;
        for (case, (a, b)) in [(3u64, 5u64), (u64::MAX, u64::MAX), (0x1234_5678_9abc_def0, 0x0fed_cba9_8765_4321), (7, 0), (1 << 63, 2)].into_iter().enumerate() {
            if case == 1 {
                let native = functions().read().unwrap()[&fake.entry()];
                unsafe { patch_entry(fake.entry(), native).unwrap() };
                patched = Some(counts().0);
            }
            let mut out = [0u64; 4];
            let lo = f(a, b, &mut out);
            let p = a as u128 * b as u128;
            assert_eq!(lo, (p as u64).wrapping_add(1), "case {case}: low half, CF kept");
            assert_eq!(out[0], (p >> 64) as u64, "case {case}: high half");
            let p32 = (out[0] as u32 as u64) * (b as u32 as u64);
            assert_eq!([out[1], out[2]], [p32 >> 32, p32 & 0xffff_ffff], "case {case}: 32-bit memory form");
            assert_eq!(out[3], (p >> 64) as u64, "case {case}: one register for both halves: the high half");
        }
        assert_eq!(counts().0, patched.unwrap(), "no trap after the entry jump: MULX ran translated");
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    /// vfmadd231ps ymm, vfmsub213ps xmm, vfnmadd231ss translated: every lane and MXCSR's flags as
    /// the soft reference (`westmere_soft_fma`) has them, on crafted cases (double-rounding
    /// midpoints, sums that are floats with a tiny addend, zeros, infinities, NaNs, subnormals)
    /// and random ones (cancellation).
    /// FMA operand triples (a, b, c as float bits) for the single-precision reference tests:
    /// rounding at and near midpoints, exact results, zeros, NaNs, infinities, tiny and huge
    /// values, a midpoint lane in each position of a chunk of eight, random sums with cancellation.
    fn fma_single_cases() -> Vec<[u32; 3]> {
        let one12 = (1.0f32 + 2f32.powi(-12)).to_bits();
        let mut cases: Vec<[u32; 3]> = vec![
            [one12, one12, 2f32.powi(-80).to_bits()],          // midpoint + tiny: up
            [one12, one12, (-2f32.powi(-80)).to_bits()],       // midpoint - tiny: down
            [one12, one12, (-2f32.powi(-11)).to_bits()],       // exactly a midpoint: even
            [1.5f32.to_bits(), 2.0f32.to_bits(), 2f32.powi(-80).to_bits()], // a float + tiny: PE
            [3.0f32.to_bits(), 5.0f32.to_bits(), 1.0f32.to_bits()],         // exact
            [0, 0x8000_0000, 0x8000_0000], [0x7f80_0000, 0, 1.0f32.to_bits()], [0x7f80_0000, 1.0f32.to_bits(), 0xff80_0000],
            [0x7fc0_1234, 1.0f32.to_bits(), 0xffc0_0042], [1.0f32.to_bits(), 0xffc0_0042, 2.0f32.to_bits()],
            [0x0000_0003, 0x3f00_0000, 0x0000_0001], [0x0080_0000, 0x3f00_0001, 0x8000_0001], [0x7f7f_ffff, 0x4000_0000, 0xff7f_ffff],
            // s a float (its low 29 bits zero): exact zeros of either sign, a float plus a tail
            // below its double's ulp, overflow, results at and below 2^-126, a midpoint tail
            [0, 0, 0], [0x8000_0000, 0, 0], [0x8000_0000, 0, 0x8000_0000], [1.0f32.to_bits(), 1.0f32.to_bits(), (-1.0f32).to_bits()],
            [1.0f32.to_bits(), 1.0f32.to_bits(), 2f32.powi(-60).to_bits()], [1.0f32.to_bits(), (-1.0f32).to_bits(), 2f32.powi(-60).to_bits()],
            [2f32.powi(127).to_bits(), 4.0f32.to_bits(), 0], [2f32.powi(127).to_bits(), 2.0f32.to_bits(), (-2f32.powi(-100)).to_bits()],
            [2f32.powi(-63).to_bits(), 2f32.powi(-63).to_bits(), 0], [2f32.powi(-64).to_bits(), 2f32.powi(-63).to_bits(), 0],
            [2f32.powi(-70).to_bits(), 2f32.powi(-60).to_bits(), 0], [2f32.powi(-70).to_bits(), 2f32.powi(-60).to_bits(), 2f32.powi(-140).to_bits()],
            [0x0080_0000, 1.0f32.to_bits(), 2f32.powi(-160).to_bits()], [0x0080_0000, (-1.0f32).to_bits(), 2f32.powi(-160).to_bits()],
            [2.0f32.to_bits(), 1.0f32.to_bits(), 2f32.powi(-23).to_bits()], [(1.0f32 + 2f32.powi(-23)).to_bits(), 1.0f32.to_bits(), 2f32.powi(-24).to_bits()],
            [0, 1.0f32.to_bits(), 0x0000_0001], [0x0000_0001, 1.0f32.to_bits(), 0],
        ];
        // zeros and small integers through the packed lanes alike (silence, unit weights)
        for k in 0..16u32 {
            cases.push([(k as f32).to_bits(), if k % 3 == 0 { 0 } else { 1.0f32.to_bits() }, ((k / 2) as f32).to_bits() ^ (k & 1) << 31]);
        }
        // one midpoint lane (the one rounding up, not to even) in each position of a chunk whose
        // other lanes are inexact sums (low bits set): the lane test sees every lane
        while cases.len() % 8 != 0 {
            cases.push([(1.0f32 + 2f32.powi(-20)).to_bits(), (1.0f32 + 2f32.powi(-21)).to_bits(), 2f32.powi(-40).to_bits()]);
        }
        for i in 0..8 {
            for j in 0..8 {
                cases.push(if i == j {
                    [one12, one12, 2f32.powi(-80).to_bits()]
                } else {
                    [(1.0f32 + 2f32.powi(-20)).to_bits(), (1.0f32 + (j + 1) as f32 * 2f32.powi(-21)).to_bits(), 2f32.powi(-40).to_bits()]
                });
            }
        }
        let mut seed = 0x6a09_e667_f3bc_c909u64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        for _ in 0..400 {
            let (x, y) = (next(), next());
            let a = (x as u32 & 0x807f_ffff) | ((100 + (x >> 40) as u32 % 56) << 23);
            let b = (y as u32 & 0x807f_ffff) | ((100 + (y >> 40) as u32 % 56) << 23);
            // c near -a*b (cancellation), or random
            let p = f32::from_bits(a) * f32::from_bits(b);
            let c = if x & 1 == 0 { (-p).to_bits() ^ (y >> 50) as u32 % 64 } else { (next() as u32 & 0x807f_ffff) | ((80 + (next() >> 40) as u32 % 90) << 23) };
            cases.push([a, b, c]);
        }
        cases
    }

    #[test]
    #[allow(deprecated)]
    fn packed_and_scalar_fma_round_once_with_the_references_flags() {
        use crate::westmere_soft_fma::{fma, SINGLE};
        use std::arch::x86_64::{_mm_getcsr, _mm_setcsr};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        // f(rcx: [a; 8], [b; 8], [c; 8], rdx: out [3 x 8])
        let code: Vec<u8> = [
            &[0xc5, 0xfc, 0x10, 0x01][..],             // vmovups ymm0, [rcx]      (a)
            &[0xc5, 0xfc, 0x10, 0x49, 0x20],           // vmovups ymm1, [rcx+32]   (b)
            &[0xc5, 0xfc, 0x10, 0x51, 0x40],           // vmovups ymm2, [rcx+64]   (c)
            &[0xc5, 0xfc, 0x28, 0xda],                 // vmovaps ymm3, ymm2
            &[0xc4, 0xe2, 0x7d, 0xb8, 0xd1],           // vfmadd231ps ymm2, ymm0, ymm1: c + a*b
            &[0xc5, 0xfc, 0x11, 0x12],                 // vmovups [rdx], ymm2
            &[0xc5, 0xf8, 0x28, 0xe0],                 // vmovaps xmm4, xmm0
            &[0xc4, 0xe2, 0x71, 0xaa, 0xe3],           // vfmsub213ps xmm4, xmm1, xmm3: b*a - c
            &[0xc5, 0xf8, 0x11, 0x62, 0x20],           // vmovups [rdx+32], xmm4
            &[0xc5, 0xf8, 0x28, 0xeb],                 // vmovaps xmm5, xmm3
            &[0xc4, 0xe2, 0x79, 0xbd, 0xe9],           // vfnmadd231ss xmm5, xmm0, xmm1: -(a*b) + c
            &[0xc5, 0xf8, 0x11, 0x6a, 0x40],           // vmovups [rdx+64], xmm5
            &[0xc5, 0xf8, 0x77, 0xc3],
        ].concat();
        TEST_FUNCTIONS.with(|on| on.set(true));
        let fake = with_function("fma_lanes.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let f: extern "win64" fn(*const u32, *mut u32) = unsafe { std::mem::transmute(fake.entry()) };
        let quiet = |x: u32| x | 0x0040_0000;
        let nan = |x: u32| x & 0x7fff_ffff > 0x7f80_0000;
        // one lane: (result, flags) with the instruction's NaN choice (op1, op2, op3 order)
        let lane = |csr: u32, ops: [u32; 3], a: u32, b: u32, c: u32| -> (u32, u32) {
            if let Some(&n) = ops.iter().find(|&&x| nan(x)) {
                // an SNaN source raises IE; a denormal non-NaN source DE (without DAZ)
                let ie = if ops.iter().any(|&x| nan(x) && x & 0x0040_0000 == 0) { 1 } else { 0 };
                let de = if csr & 0x40 == 0 && ops.iter().any(|&x| x & 0x7f80_0000 == 0 && x & 0x007f_ffff != 0) { 2 } else { 0 };
                return (quiet(n), ie | de);
            }
            let (r, fl) = fma(SINGLE, a as u64, b as u64, c as u64, csr);
            (r as u32, fl)
        };
        let cases = fma_single_cases();
        let mut patched = None;
        let chunks: Vec<(u32, &[[u32; 3]])> = [0x1f80u32, 0x3f80, 0x5f80, 0x7f80, 0x9fc0].iter()
            .flat_map(|&csr| cases.chunks(8).map(move |c| (csr, c))).collect();
        for (k, &(csr, chunk)) in chunks.iter().enumerate() {
            if k == 1 {
                let native = functions().read().unwrap()[&fake.entry()];
                unsafe { patch_entry(fake.entry(), native).unwrap() };
                patched = Some(counts().0);
            }
            let mut input = [0u32; 24];
            for (i, c) in chunk.iter().enumerate() {
                input[i] = c[0];
                input[8 + i] = c[1];
                input[16 + i] = c[2];
            }
            let mut out = [0u32; 24];
            let saved = unsafe { _mm_getcsr() };
            unsafe { _mm_setcsr(csr) };
            f(input.as_ptr(), out.as_mut_ptr());
            let flags = unsafe { _mm_getcsr() } & 0x3f;
            unsafe { _mm_setcsr(saved) };
            let mut expect_flags = 0;
            for i in 0..8 {
                let (a, b, c) = (input[i], input[8 + i], input[16 + i]);
                // vfmadd231ps ymm2(c), ymm0(a), ymm1(b): op1 c, op2 a, op3 b
                let (r, fl) = lane(csr, [c, a, b], a, b, c);
                expect_flags |= fl;
                assert_eq!(out[i], r, "MXCSR {csr:#x} 231ps lane {i}: {a:08x} * {b:08x} + {c:08x}");
                if i < 4 {
                    // vfmsub213ps xmm4(a), xmm1(b), xmm3(c): b * a - c; op1 a, op2 b, op3 c
                    let (r, fl) = lane(csr, [a, b, c], b, a, c ^ 0x8000_0000);
                    expect_flags |= fl;
                    assert_eq!(out[8 + i], r, "213ps lane {i}: {b:08x} * {a:08x} - {c:08x}");
                }
            }
            // vfnmadd231ss xmm5(c), xmm0(a), xmm1(b): -(a*b) + c, lanes 1..3 from op1 (c)
            let (r, fl) = lane(csr, [input[16], input[0], input[8]], input[0] ^ 0x8000_0000, input[8], input[16]);
            expect_flags |= fl;
            assert_eq!(out[16..20], [r, input[17], input[18], input[19]], "231ss: {:08x?}", [input[0], input[8], input[16]]);
            assert_eq!(flags, expect_flags, "MXCSR {csr:#x} flags, chunk {k}");
        }
        assert_eq!(counts().0, patched.unwrap(), "no trap after the entry jump: the FMAs ran translated");
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    /// VEX.256 FMAs with a memory operand (231: the multiplier, 213: the addend), as the title's
    /// hot loops have them: the memory-direct fast path and both halves' exact paths.
    #[test]
    #[allow(deprecated)]
    fn packed_fma_with_a_memory_operand_rounds_once_with_the_references_flags() {
        use crate::westmere_soft_fma::{fma, SINGLE};
        use std::arch::x86_64::{_mm_getcsr, _mm_setcsr};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        // f(rcx: [a; 8], [b; 8], [c; 8], rdx: out [2 x 8])
        let code: Vec<u8> = [
            &[0xc5, 0xfc, 0x10, 0x01][..],             // vmovups ymm0, [rcx]      (a)
            &[0xc5, 0xfc, 0x10, 0x51, 0x40],           // vmovups ymm2, [rcx+64]   (c)
            &[0xc4, 0xe2, 0x7d, 0xb8, 0x51, 0x20],     // vfmadd231ps ymm2, ymm0, [rcx+32]: c + a*b
            &[0xc5, 0xfc, 0x11, 0x12],                 // vmovups [rdx], ymm2
            &[0xc5, 0xfc, 0x10, 0x61, 0x20],           // vmovups ymm4, [rcx+32]   (b)
            &[0xc4, 0xe2, 0x7d, 0xa8, 0x61, 0x40],     // vfmadd213ps ymm4, ymm0, [rcx+64]: a*b + c
            &[0xc5, 0xfc, 0x11, 0x62, 0x20],           // vmovups [rdx+32], ymm4
            &[0xc5, 0xf8, 0x77, 0xc3],
        ].concat();
        TEST_FUNCTIONS.with(|on| on.set(true));
        let fake = with_function("fma_memory.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let f: extern "win64" fn(*const u32, *mut u32) = unsafe { std::mem::transmute(fake.entry()) };
        let quiet = |x: u32| x | 0x0040_0000;
        let nan = |x: u32| x & 0x7fff_ffff > 0x7f80_0000;
        let lane = |csr: u32, ops: [u32; 3], a: u32, b: u32, c: u32| -> (u32, u32) {
            if let Some(&n) = ops.iter().find(|&&x| nan(x)) {
                let ie = if ops.iter().any(|&x| nan(x) && x & 0x0040_0000 == 0) { 1 } else { 0 };
                let de = if csr & 0x40 == 0 && ops.iter().any(|&x| x & 0x7f80_0000 == 0 && x & 0x007f_ffff != 0) { 2 } else { 0 };
                return (quiet(n), ie | de);
            }
            let (r, fl) = fma(SINGLE, a as u64, b as u64, c as u64, csr);
            (r as u32, fl)
        };
        let cases = fma_single_cases();
        let mut patched = None;
        let chunks: Vec<(u32, &[[u32; 3]])> = [0x1f80u32, 0x3f80, 0x5f80, 0x7f80, 0x9fc0].iter()
            .flat_map(|&csr| cases.chunks(8).map(move |c| (csr, c))).collect();
        for (k, &(csr, chunk)) in chunks.iter().enumerate() {
            if k == 1 {
                let native = functions().read().unwrap()[&fake.entry()];
                unsafe { patch_entry(fake.entry(), native).unwrap() };
                patched = Some(counts().0);
            }
            let mut input = [0u32; 24];
            for (i, c) in chunk.iter().enumerate() {
                input[i] = c[0];
                input[8 + i] = c[1];
                input[16 + i] = c[2];
            }
            let mut out = [0u32; 16];
            let saved = unsafe { _mm_getcsr() };
            unsafe { _mm_setcsr(csr) };
            f(input.as_ptr(), out.as_mut_ptr());
            let flags = unsafe { _mm_getcsr() } & 0x3f;
            unsafe { _mm_setcsr(saved) };
            let mut expect_flags = 0;
            for i in 0..8 {
                let (a, b, c) = (input[i], input[8 + i], input[16 + i]);
                // 231: op1 c, op2 a, op3 b (memory)
                let (r, fl) = lane(csr, [c, a, b], a, b, c);
                expect_flags |= fl;
                assert_eq!(out[i], r, "MXCSR {csr:#x} 231ps [m] lane {i}: {a:08x} * {b:08x} + {c:08x}");
                // 213: op1 b, op2 a, op3 c (memory)
                let (r, fl) = lane(csr, [b, a, c], a, b, c);
                expect_flags |= fl;
                assert_eq!(out[8 + i], r, "MXCSR {csr:#x} 213ps [m] lane {i}: {a:08x} * {b:08x} + {c:08x}");
            }
            assert_eq!(flags, expect_flags, "MXCSR {csr:#x} flags, chunk {k}");
        }
        assert_eq!(counts().0, patched.unwrap(), "no trap after the entry jump: the FMAs ran translated");
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    #[test]
    fn packed_double_fma_rounds_once_with_the_references_flags() {
        use crate::westmere_soft_fma::{fma, DOUBLE};
        use std::arch::x86_64::{_mm_getcsr, _mm_setcsr};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        // f(rcx: [a; 4], [b; 4], [c; 4] doubles, rdx: out [10 x f64])
        let code: Vec<u8> = [
            &[0xc5, 0xfd, 0x10, 0x01][..],             // vmovupd ymm0, [rcx]      (a)
            &[0xc5, 0xfd, 0x10, 0x49, 0x20],           // vmovupd ymm1, [rcx+32]   (b)
            &[0xc5, 0xfd, 0x10, 0x51, 0x40],           // vmovupd ymm2, [rcx+64]   (c)
            &[0xc5, 0xfd, 0x28, 0xda],                 // vmovapd ymm3, ymm2
            &[0xc4, 0xe2, 0xfd, 0xb8, 0xd1],           // vfmadd231pd ymm2, ymm0, ymm1: c + a*b
            &[0xc5, 0xfd, 0x11, 0x12],                 // vmovupd [rdx], ymm2
            &[0xc5, 0xf9, 0x28, 0xe0],                 // vmovapd xmm4, xmm0
            &[0xc4, 0xe2, 0xf1, 0xaa, 0xe3],           // vfmsub213pd xmm4, xmm1, xmm3: b*a - c
            &[0xc5, 0xf9, 0x11, 0x62, 0x20],           // vmovupd [rdx+32], xmm4
            &[0xc5, 0xfd, 0x28, 0xf1],                 // vmovapd ymm6, ymm1
            &[0xc4, 0xe2, 0xfd, 0xac, 0x71, 0x40],     // vfnmadd213pd ymm6, ymm0, [rcx+64]: -(a*b) + c
            &[0xc5, 0xfd, 0x11, 0x72, 0x30],           // vmovupd [rdx+48], ymm6
            &[0xc5, 0xf8, 0x77, 0xc3],
        ].concat();
        TEST_FUNCTIONS.with(|on| on.set(true));
        // a lane the stub refuses is emulated by the handler (`emulate_fma`), as in the title
        crate::eh::TEST_SELECTIVE_AVX.with(|on| on.set(true));
        let fake = with_function("fma_pd.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let f: extern "win64" fn(*const u64, *mut u64) = unsafe { std::mem::transmute(fake.entry()) };
        let denormal = |x: u64| x & 0x7ff0_0000_0000_0000 == 0 && x & 0x000f_ffff_ffff_ffff != 0;
        // one lane: (result, flags) with the instruction's NaN choice (op1, op2, op3 order)
        let lane = |csr: u32, ops: [u64; 3], a: u64, b: u64, c: u64| -> (u64, u32) {
            if let Some(&n) = ops.iter().find(|&&x| DOUBLE.is_nan(x)) {
                let ie = u32::from(ops.iter().any(|&x| DOUBLE.is_snan(x)));
                let de = if csr & 0x40 == 0 && ops.iter().any(|&x| denormal(x)) { 2 } else { 0 };
                return (DOUBLE.quiet(n), ie | de);
            }
            fma(DOUBLE, a, b, c, csr)
        };
        let d = |x: f64| x.to_bits();
        let one27 = 1.0f64 + 2f64.powi(-27);
        let mut seed = 0xbb67_ae85_84ca_a73bu64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        // inputs inside the stub's ranges (the title's: small integers times a scale plus an offset)
        let mut normal: Vec<[u64; 3]> = Vec::new();
        for k in 0..64u64 {
            let (x, y) = (next(), next());
            let a = (x & 0x800f_ffff_ffff_ffff) | (1023 - 40 + (x >> 52) % 80) << 52;
            let b = (y & 0x800f_ffff_ffff_ffff) | (1023 - 40 + (y >> 54) % 80) << 52;
            let c = if k % 3 == 0 {
                d(-(f64::from_bits(a) * f64::from_bits(b)) * (0.75 - (y >> 60) as f64 / 64.0)) // cancellation within 8x
            } else {
                // at least 2^4 from the product's magnitude: no cancellation past 8x by chance in
                // any of the three forms (two of them negate)
                let k = 4 + (x >> 40) as i32 % 27;
                let p = f64::from_bits(a) * f64::from_bits(b);
                let u = 1.0 + (next() >> 12) as f64 / (1u64 << 52) as f64;
                d(p * u * 2f64.powi(if y & 1 == 0 { k } else { -k }))
            };
            normal.push([a, b, c]);
        }
        // the edges: midpoints and a tail, exact results, zeros, NaN and infinity, operands out of
        // the stub's ranges, cancellation past 8x, tiny and huge results (the trap's emulation)
        let edges: Vec<[u64; 3]> = vec![
            [d(one27), d(one27), d(2f64.powi(-200))], [d(one27), d(one27), d(-2f64.powi(-200))], [d(one27), d(one27), d(-2f64.powi(-54))],
            [d(3.0), d(5.0), d(1.0)], [d(1.5), d(2.0), d(2f64.powi(-80))], [0, 0x8000_0000_0000_0000, 0x8000_0000_0000_0000], [0, 0, 0],
            [d(1.0), d(1.0), d(-1.0)], [0x7ff0_0000_0000_0000, 0, d(1.0)], [0x7ff8_0000_0000_1234, d(1.0), 0xfff8_0000_0000_0042],
            [d(1.0), 0x7ff4_0000_0000_0001, d(2.0)], [1, d(0.5), 3], [d(2f64.powi(500)), d(2f64.powi(500)), d(1.0)],
            [d(2f64.powi(-500)), d(2f64.powi(-600)), 0], [d(1.0 + f64::EPSILON), d(1.0 - f64::EPSILON), d(-1.0)],
            [d(2f64.powi(400)), d(2f64.powi(400)), d(-2f64.powi(800))], [d(f64::MAX), d(2.0), d(-f64::MAX)], [d(1e-300), d(1e-10), d(1e-308)],
            // cancellation past 8x: the low bits of -(a*b) flipped
            [d(1.1), d(1.3), d(-(1.1f64 * 1.3)) ^ 3], [d(-7.25), d(0.1), d(7.25 * 0.1) ^ 1],
        ];
        // PE from single lanes: `l` is inexact in c + a*b only (a*b - c and -(a*b) + c exact),
        // `e` exact in all three; a chunk of four each: the low half, the high half, lane 1
        let (l, e) = ([d(1.0 + 2f64.powi(-30)), d(1.0 + 2f64.powi(-30)), d(2f64.powi(-60))], [d(3.0), d(5.0), d(1.0)]);
        let mut edges = edges;
        edges.extend([l, l, e, e, e, e, l, l, e, l, e, e]);
        let run = |csr: u32, chunk: &[[u64; 3]]| -> ([u64; 10], u32, [u64; 10], u32) {
            let mut input = [0u64; 12];
            for (i, c) in chunk.iter().enumerate() {
                input[i] = c[0];
                input[4 + i] = c[1];
                input[8 + i] = c[2];
            }
            let mut out = [0u64; 10];
            let saved = unsafe { _mm_getcsr() };
            unsafe { _mm_setcsr(csr) };
            f(input.as_ptr(), out.as_mut_ptr());
            let flags = unsafe { _mm_getcsr() } & 0x3f;
            unsafe { _mm_setcsr(saved) };
            let mut expect = [0u64; 10];
            let mut expect_flags = 0;
            for i in 0..4 {
                let (a, b, c) = (input[i], input[4 + i], input[8 + i]);
                // vfmadd231pd ymm2(c), ymm0(a), ymm1(b): op1 c, op2 a, op3 b; out[0..4]
                let (r, fl) = lane(csr, [c, a, b], a, b, c);
                expect[i] = r;
                expect_flags |= fl;
                // vfnmadd213pd ymm6(b), ymm0(a), m(c): -(a*b) + c, op1 b, op2 a, op3 c; out[6..10]
                let (r, fl) = lane(csr, [b, a, c], a ^ 1 << 63, b, c);
                expect[6 + i] = r;
                expect_flags |= fl;
                if i < 2 {
                    // vfmsub213pd xmm4(a), xmm1(b), xmm3(c): b*a - c, op1 a, op2 b, op3 c; out[4..6]
                    let (r, fl) = lane(csr, [a, b, c], b, a, c ^ 1 << 63);
                    expect[4 + i] = r;
                    expect_flags |= fl;
                }
            }
            (out, flags, expect, expect_flags)
        };
        // once by the traps, then after the entry jump
        let (out, flags, expect, expect_flags) = run(0x1f80, &normal[..4]);
        assert_eq!((out, flags), (expect, expect_flags), "through the traps");
        let native = functions().read().unwrap()[&fake.entry()];
        unsafe { patch_entry(fake.entry(), native).unwrap() };
        let entered = counts().0;
        for chunk in normal.chunks(4) {
            let (out, flags, expect, expect_flags) = run(0x1f80, chunk);
            assert_eq!(out, expect, "{chunk:016x?}");
            assert_eq!(flags, expect_flags, "flags of {chunk:016x?}");
        }
        assert_eq!(counts().0, entered, "inputs in the stub's ranges ran translated with no trap");
        for csr in [0x1f80u32, 0x3f80, 0x5f80, 0x7f80, 0x9fc0] {
            for chunk in edges.chunks(4).chain(normal.chunks(4).take(4)) {
                let (out, flags, expect, expect_flags) = run(csr, chunk);
                // A NaN lane: which NaN operand comes out is the emulator's (the stub refuses NaN
                // lanes); the native registry and `emulate_fma` differ there (operand roles vs
                // encoding order, unverified on hardware here), so any of the lane's NaNs, quieted.
                for i in 0..10 {
                    let lane = match i { 0..=3 => i, 4 | 5 => i - 4, _ => i - 6 };
                    if chunk[lane].iter().any(|&x| DOUBLE.is_nan(x)) {
                        assert!(chunk[lane].iter().any(|&x| DOUBLE.is_nan(x) && DOUBLE.quiet(x) == out[i]),
                            "MXCSR {csr:#x} out[{i}] {:016x}: a NaN of {:016x?}", out[i], chunk[lane]);
                    } else {
                        assert_eq!(out[i], expect[i], "MXCSR {csr:#x} out[{i}]: {chunk:016x?}");
                    }
                }
                assert_eq!(flags, expect_flags, "MXCSR {csr:#x} flags of {chunk:016x?}");
            }
        }
        crate::eh::TEST_SELECTIVE_AVX.with(|on| on.set(false));
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    #[test]
    fn vpermilpd_imm_and_vbroadcastf128_select_as_the_sdm_has_it() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        let input = [1.5f64, -2.25, 3.0e10, -4.0e-10];
        for imm in 0..16u8 {
            // f(rcx: [f64; 4], rdx: out [f64; 16])
            let code: Vec<u8> = [
                &[0xc5, 0xfd, 0x10, 0x09][..],            // vmovupd ymm1, [rcx]
                &[0xc4, 0xe3, 0x7d, 0x05, 0xc1, imm],     // vpermilpd ymm0, ymm1, imm
                &[0xc5, 0xfd, 0x11, 0x02],                // vmovupd [rdx], ymm0
                &[0xc4, 0xe3, 0x79, 0x05, 0x11, imm],     // vpermilpd xmm2, [rcx], imm
                &[0xc5, 0xfd, 0x11, 0x52, 0x20],          // vmovupd [rdx+32], ymm2
                &[0xc4, 0xe3, 0x7d, 0x05, 0x19, imm],     // vpermilpd ymm3, [rcx], imm
                &[0xc5, 0xfd, 0x11, 0x5a, 0x40],          // vmovupd [rdx+64], ymm3
                &[0xc4, 0xe2, 0x7d, 0x1a, 0x61, 0x10],    // vbroadcastf128 ymm4, [rcx+16]
                &[0xc5, 0xfd, 0x11, 0x62, 0x60],          // vmovupd [rdx+96], ymm4
                &[0xc5, 0xf8, 0x77, 0xc3],
            ].concat();
            for bytes in [&code[4..10], &code[14..20], &code[25..31], &code[36..42]] {
                assert!(vex::decode(bytes).is_some(), "{bytes:02x?} is lowered");
            }
            TEST_FUNCTIONS.with(|on| on.set(true));
            let fake = with_function(&format!("permilpd_{imm}.exe"), &code, &[0x01, 0x00, 0x00, 0x00]);
            let f: extern "win64" fn(*const f64, *mut f64) = unsafe { std::mem::transmute(fake.entry()) };
            let pick = |i: usize| { let half = i & 2; input[half + (imm as usize >> i & 1)] };
            let expect: Vec<u64> = [pick(0), pick(1), pick(2), pick(3), pick(0), pick(1), 0.0, 0.0, pick(0), pick(1), pick(2), pick(3),
                input[2], input[3], input[2], input[3]].iter().map(|x| x.to_bits()).collect();
            for call in 0..2 {
                if call == 1 {
                    let native = functions().read().unwrap()[&fake.entry()];
                    unsafe { patch_entry(fake.entry(), native).unwrap() };
                }
                let entered = counts().0;
                let mut out = [7.0f64; 16];
                f(input.as_ptr(), out.as_mut_ptr());
                let got: Vec<u64> = out.iter().map(|x| x.to_bits()).collect();
                assert_eq!(got, expect, "imm {imm:#x} call {call}");
                if call == 1 {
                    assert_eq!(counts().0, entered, "imm {imm:#x}: ran translated");
                }
            }
            TEST_FUNCTIONS.with(|on| on.set(false));
        }
    }

    #[test]
    fn two_and_four_element_conversions_match_the_isa() {
        use std::arch::x86_64::{_mm_getcsr, _mm_setcsr};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        // f(rcx: [d; 4] doubles, [i32; 4], [f32; 2], rdx: out [33 x u64])
        let code: Vec<u8> = [
            &[0xc5, 0xfd, 0x10, 0x11][..],             // vmovupd ymm2, [rcx]
            &[0xc5, 0xfd, 0x5a, 0xfa],                 // vcvtpd2ps xmm7, ymm2
            &[0xc5, 0xfc, 0x11, 0x7a, 0x50],           // vmovups [rdx+80], ymm7      out[10..14]
            &[0xc5, 0x7c, 0x5a, 0xc7],                 // vcvtps2pd ymm8, xmm7
            &[0xc5, 0x7d, 0x11, 0x42, 0x70],           // vmovupd [rdx+112], ymm8     out[14..18]
            &[0xc5, 0x7d, 0x5a, 0x09],                 // vcvtpd2ps xmm9, ymmword [rcx]
            &[0xc5, 0x7c, 0x11, 0x8a, 0x90, 0, 0, 0],  // vmovups [rdx+144], ymm9     out[18..22]
            &[0xc5, 0x7e, 0xe6, 0x51, 0x20],           // vcvtdq2pd ymm10, xmmword [rcx+32]
            &[0xc5, 0x7d, 0x11, 0x92, 0xb0, 0, 0, 0],  // vmovupd [rdx+176], ymm10    out[22..26]
            &[0xc5, 0x7d, 0xe6, 0xda],                 // vcvttpd2dq xmm11, ymm2
            &[0xc5, 0x7a, 0x7f, 0x9a, 0xd0, 0, 0, 0],  // vmovdqu [rdx+208], xmm11    out[26..28]
            &[0xc5, 0x7b, 0xe6, 0xe2],                 // vcvtpd2dq xmm12, xmm2
            &[0xc5, 0x79, 0xd6, 0xa2, 0xe0, 0, 0, 0],  // vmovq [rdx+224], xmm12      out[28]
            &[0xc5, 0x78, 0x5a, 0x69, 0x30],           // vcvtps2pd xmm13, qword [rcx+48]
            &[0xc5, 0x7d, 0x11, 0xaa, 0xe8, 0, 0, 0],  // vmovupd [rdx+232], ymm13    out[29..33]
            &[0xc5, 0xf8, 0x77, 0xc3],
        ].concat();
        TEST_FUNCTIONS.with(|on| on.set(true));
        let fake = with_function("cvt_pd.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let f: extern "win64" fn(*const u8, *mut u64) = unsafe { std::mem::transmute(fake.entry()) };
        // f64 to f32 rounded to nearest or toward zero (inputs normal in f32's range, no NaN)
        let to_f32 = |x: f64, zero: bool| -> (u32, bool) {
            let mut r = x as f32;
            if zero && (r as f64).abs() > x.abs() {
                r = f32::from_bits(r.to_bits() - 1);
            }
            (r.to_bits(), r as f64 != x)
        };
        // f64 to i32: rounded (nearest even or toward zero), the indefinite 0x80000000 out of range
        let to_i32 = |x: f64, zero: bool| -> (u32, bool, bool) {
            let r = if zero { x.trunc() } else { x.round_ties_even() };
            if !(-2147483648.0..2147483648.0).contains(&r) {
                return (0x8000_0000, false, true);
            }
            (r as i32 as u32, r != x, false)
        };
        let sets: [[f64; 4]; 4] = [[1.5, -2.25, 1e6 + 0.1, -3.0e-3], [2.5, 3.5, -2.5, 0.1], [1.0 / 3.0, -7.75, 3e9, 123456.789], [1e30, -1e-30, 65535.5, -0.5]];
        let ints = [7i32, -1, i32::MAX, i32::MIN];
        let floats = [1.5f32, -1e20];
        let mut input = [0u8; 56];
        input[32..48].copy_from_slice(&ints.iter().flat_map(|i| i.to_le_bytes()).collect::<Vec<u8>>());
        input[48..56].copy_from_slice(&floats.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>());
        for call in 0..2 {
            if call == 1 {
                let native = functions().read().unwrap()[&fake.entry()];
                unsafe { patch_entry(fake.entry(), native).unwrap() };
            }
            let entered = counts().0;
            for csr in [0x1f80u32, 0x7f80] {
                let zero = csr == 0x7f80;
                for set in &sets {
                    for (i, x) in set.iter().enumerate() {
                        input[8 * i..8 * i + 8].copy_from_slice(&x.to_le_bytes());
                    }
                    let mut out = [0u64; 33];
                    let saved = unsafe { _mm_getcsr() };
                    unsafe { _mm_setcsr(csr) };
                    f(input.as_ptr(), out.as_mut_ptr());
                    let flags = unsafe { _mm_getcsr() } & 0x3f;
                    unsafe { _mm_setcsr(saved) };
                    let (mut pe, mut ie) = (false, false);
                    let narrowed: Vec<u32> = set.iter().map(|&x| { let (r, inexact) = to_f32(x, zero); pe |= inexact; r }).collect();
                    let pack = |l: u32, h: u32| u64::from(l) | u64::from(h) << 32;
                    let n = [pack(narrowed[0], narrowed[1]), pack(narrowed[2], narrowed[3])];
                    let what = format!("call {call} MXCSR {csr:#x} {set:?}");
                    assert_eq!(out[10..14], [n[0], n[1], 0, 0], "vcvtpd2ps xmm, ymm: {what}");
                    let widened: Vec<u64> = narrowed.iter().map(|&b| (f32::from_bits(b) as f64).to_bits()).collect();
                    assert_eq!(out[14..18], widened[..], "vcvtps2pd ymm, xmm: {what}");
                    assert_eq!(out[18..22], [n[0], n[1], 0, 0], "vcvtpd2ps xmm, m256: {what}");
                    let from_ints: Vec<u64> = ints.iter().map(|&i| (i as f64).to_bits()).collect();
                    assert_eq!(out[22..26], from_ints[..], "vcvtdq2pd ymm, m128: {what}");
                    let truncated: Vec<u32> = set.iter().map(|&x| { let (r, inexact, invalid) = to_i32(x, true); pe |= inexact; ie |= invalid; r }).collect();
                    assert_eq!(out[26..28], [pack(truncated[0], truncated[1]), pack(truncated[2], truncated[3])], "vcvttpd2dq xmm, ymm: {what}");
                    let rounded: Vec<u32> = set[..2].iter().map(|&x| { let (r, inexact, invalid) = to_i32(x, zero); pe |= inexact; ie |= invalid; r }).collect();
                    assert_eq!(out[28], pack(rounded[0], rounded[1]), "vcvtpd2dq xmm, xmm: {what}");
                    assert_eq!(out[29..33], [(1.5f64).to_bits(), (-1e20f32 as f64).to_bits(), 0, 0], "vcvtps2pd xmm, m64: {what}");
                    assert_eq!(flags, u32::from(ie) | if pe { 0x20 } else { 0 }, "flags: {what}");
                }
            }
            if call == 1 {
                assert_eq!(counts().0, entered, "the conversions ran translated");
            }
        }
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    /// XCL_FUSE_PROBE=<file>: a title function's bytes (at 0x1000); prints how many boundaries the
    /// bank fusion takes in its translation and the body sizes with and without it.
    #[test]
    #[ignore]
    fn bank_alignment_probe() {
        let env = crate::westmere_dispatch::hot_region_vex_env().unwrap();
        let bank = crate::eh::selective_avx::bank_address_for_probe();
        let scratch = crate::westmere_hot_region::SCRATCH.with(|s| s.as_ptr() as usize);
        eprintln!("BANKPROBE bank offset {:#x} scratch offset {:#x} bank addr % 16 = {} scratch addr % 16 = {}", env.bank, env.scratch, bank % 16, scratch % 16);
    }

    #[test]
    #[ignore]
    fn fuse_probe() {
        let Ok(path) = std::env::var("XCL_FUSE_PROBE") else { return };
        let code = std::fs::read(path).unwrap();
        // XCL_FUSE_PROBE_AT=<hex>: the function's address (its calls in reach of the translation)
        let g = std::env::var("XCL_FUSE_PROBE_AT").ok().and_then(|v| usize::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0x1000);
        let plan = plan_function(&code, g, g + code.len(), 0, &[]).unwrap();
        let env = crate::westmere_dispatch::hot_region_vex_env().unwrap();
        let vex = plan.items.iter().filter(|it| matches!(it.kind, F::Vex(_))).count();
        for it in &plan.items {
            if let F::Vex(v) = it.kind {
                if vex::lower_facts(&v, &env, 0x7000_0000, it.guest + it.len, 0, 0, false).is_none() {
                    eprintln!("FUSE_PROBE refused lowering at +{:#x}", it.guest - g);
                }
            }
        }
        for off in [false, true] {
            TEST_NO_FUSE_BANK.with(|o| o.set(off));
            match emit_function(&code, &plan, g + 0x0800_0000, Some(&env), &|g| g) {
                Some(stub) => eprintln!("FUSE_PROBE fuse {}: items {} vex {} fused {} code {} bytes", !off, plan.items.len(), vex, stub.entered.len(), stub.code.len()),
                None => eprintln!("FUSE_PROBE fuse {}: emit refused", !off),
            }
        }
        TEST_NO_FUSE_BANK.with(|o| o.set(false));
    }

    #[test]
    fn a_run_of_lowered_forms_enters_the_bank_once_and_computes_the_same() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        // f(rcx: 64 bytes in, rdx: 64 bytes out)
        let code: Vec<u8> = [
            &[0xc5, 0xfc, 0x10, 0x09][..],         // vmovups ymm1, [rcx]
            &[0xc5, 0xfc, 0x10, 0x51, 0x20],       // vmovups ymm2, [rcx+32]
            &[0xc5, 0xf4, 0x58, 0xda],             // vaddps ymm3, ymm1, ymm2
            &[0xc5, 0xe4, 0x59, 0xe1],             // vmulps ymm4, ymm3, ymm1
            &[0xc5, 0xdc, 0x5c, 0xea],             // vsubps ymm5, ymm4, ymm2
            &[0xc5, 0xd4, 0x54, 0xf3],             // vandps ymm6, ymm5, ymm3
            &[0xc5, 0xfc, 0x11, 0x2a],             // vmovups [rdx], ymm5
            &[0xc5, 0xfc, 0x11, 0x72, 0x20],       // vmovups [rdx+32], ymm6
            &[0xc5, 0xf8, 0x77],                   // vzeroupper
            &[0xc3],
        ].concat();
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 0, &[]).unwrap();
        let env = crate::westmere_dispatch::hot_region_vex_env().unwrap();
        let emit = |off: bool| {
            TEST_NO_FUSE_BANK.with(|o| o.set(off));
            let stub = emit_function(&code, &plan, 0x7000_0000, Some(&env), &|g| g).unwrap();
            TEST_NO_FUSE_BANK.with(|o| o.set(false));
            stub
        };
        let (on, off) = (emit(false), emit(true));
        assert!(off.entered.is_empty());
        assert!(!on.entered.is_empty(), "the run's boundaries are fused");
        let enter = vex::enter_bytes(&env);
        // each fused boundary drops a leave and an enter; each fused start gets a bank stub
        let fused = on.entered.len();
        let ret = 0x1000 + code.len() - 1;
        assert_eq!(on.offsets[&ret] + fused * (vex::LEAVE.len() + enter.len()), off.offsets[&ret], "the body is shorter by one leave and one enter per fused boundary");
        for &o in &on.entered {
            let g = on.offsets.iter().find(|(_, &v)| v == o).map(|(&g, _)| g).unwrap();
            assert!(on.inner_only.contains(&g), "a fused start is not entered at its own code");
            let b = on.entry_stubs[&g];
            assert_eq!(&on.code[b..b + enter.len()], &enter[..], "its entry stub does the enter first");
        }
        let input: [f32; 16] = std::array::from_fn(|i| (i as f32 - 5.5) * 0.75);
        let expect: Vec<f32> = (0..8).map(|i| {
            let (a, b) = (input[i], input[8 + i]);
            ((a + b) * a) - b
        }).collect();
        let and: Vec<f32> = (0..8).map(|i| {
            let (a, b) = (input[i], input[8 + i]);
            f32::from_bits(expect[i].to_bits() & (a + b).to_bits())
        }).collect();
        for fuse in [true, false] {
            TEST_FUNCTIONS.with(|on| on.set(true));
            TEST_NO_FUSE_BANK.with(|o| o.set(!fuse));
            let fake = with_function(if fuse { "fused_bank.exe" } else { "unfused_bank.exe" }, &code, &[0x01, 0x00, 0x00, 0x00]);
            let f: extern "win64" fn(*const f32, *mut f32) = unsafe { std::mem::transmute(fake.entry()) };
            for call in 0..3 {
                if call == 1 {
                    let native = functions().read().unwrap()[&fake.entry()];
                    unsafe { patch_entry(fake.entry(), native).unwrap() };
                }
                let mut out = [7.0f32; 16];
                f(input.as_ptr(), out.as_mut_ptr());
                assert_eq!(out[..8], expect[..], "fuse {fuse} call {call}");
                assert_eq!(out[8..], and[..], "fuse {fuse} call {call}");
            }
            TEST_NO_FUSE_BANK.with(|o| o.set(false));
            TEST_FUNCTIONS.with(|on| on.set(false));
        }
    }

    #[test]
    fn dead_upper_halves_are_not_zeroed_and_observed_ones_are() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        // f(rcx: 64 bytes in, rdx: 64 bytes out)
        let code: Vec<u8> = [
            &[0xc5, 0xfc, 0x10, 0x09][..],         // vmovups ymm1, [rcx]       (upper set)
            &[0xc5, 0xfc, 0x10, 0x51, 0x20],       // vmovups ymm2, [rcx+32]
            &[0xc5, 0xe8, 0x58, 0xca],             // vaddps xmm1, xmm2, xmm2   (upper read next: zeroed)
            &[0xc5, 0xfc, 0x11, 0x0a],             // vmovups [rdx], ymm1
            &[0xc5, 0xfc, 0x10, 0x19],             // vmovups ymm3, [rcx]
            &[0xc5, 0xe8, 0x58, 0xda],             // vaddps xmm3, xmm2, xmm2   (dead: overwritten next)
            &[0xc5, 0xfc, 0x10, 0x59, 0x20],       // vmovups ymm3, [rcx+32]
            &[0xc5, 0xfc, 0x11, 0x5a, 0x20],       // vmovups [rdx+32], ymm3
            &[0xc5, 0xe8, 0x58, 0xe2],             // vaddps xmm4, xmm2, xmm2   (dead at the return)
            &[0xc5, 0xe8, 0x58, 0xc2],             // vaddps xmm0, xmm2, xmm2   (read by a return)
            &[0xc3],
        ].concat();
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 0, &[]).unwrap();
        let env = crate::westmere_dispatch::hot_region_vex_env().unwrap();
        let index: HashMap<usize, usize> = plan.items.iter().enumerate().map(|(i, it)| (it.guest, i)).collect();
        let dead = dead_uppers(&code, &plan, Some(&env), &index).unwrap();
        let at = |g: usize| plan.items.iter().position(|it| it.guest == 0x1000 + g).unwrap();
        assert_eq!(dead[at(9)] & 2, 0, "ymm1's upper is read by the store");
        assert_ne!(dead[at(21)] & 8, 0, "ymm3's upper is written before it is read");
        assert_ne!(dead[at(35)] & 16, 0, "ymm4 at a return");
        assert_eq!(dead[at(39)] & 1, 0, "ymm0 at a return");
        let len = |off: bool| {
            TEST_NO_DEAD_UPPERS.with(|o| o.set(off));
            let n = emit_function(&code, &plan, 0x7000_0000, Some(&env), &|g| g).unwrap().code.len();
            TEST_NO_DEAD_UPPERS.with(|o| o.set(false));
            n
        };
        assert!(len(false) < len(true), "elided: {} < {}", len(false), len(true));
        TEST_FUNCTIONS.with(|on| on.set(true));
        let fake = with_function("dead_uppers.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let f: extern "win64" fn(*const f32, *mut f32) = unsafe { std::mem::transmute(fake.entry()) };
        let input: [f32; 16] = std::array::from_fn(|i| i as f32 + 0.5);
        for call in 0..3 {
            if call == 1 {
                let native = functions().read().unwrap()[&fake.entry()];
                unsafe { patch_entry(fake.entry(), native).unwrap() };
            }
            let mut out = [7.0f32; 16];
            f(input.as_ptr(), out.as_mut_ptr());
            let doubled: Vec<f32> = input[8..12].iter().map(|x| x + x).collect();
            assert_eq!(out[..4], doubled[..], "call {call}");
            assert_eq!(out[4..8], [0.0; 4], "call {call}: the VEX.128 write zeroed ymm1's upper half");
            assert_eq!(out[8..16], input[8..16], "call {call}");
        }
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    #[test]
    #[ignore]
    fn listing_of_a_ymm_fma() {
        let env = crate::westmere_dispatch::hot_region_vex_env().unwrap();
        let bytes: Vec<u8> = std::env::var("XCL_LIST_BYTES").ok().map(|h| (0..h.len() / 2).map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap()).collect())
            .unwrap_or_else(|| vec![0xc4, 0xe2, 0x7d, 0xb8, 0xd1]);
        let v = vex::decode(&bytes).unwrap();
        let l = vex::lower_dead(&v, &env, 0x7000_0000, 0x7000_0000 + bytes.len(), 0, 0x0030).unwrap();
        let mut d = iced_x86::Decoder::with_ip(64, &l.code, 0x7000_0000, iced_x86::DecoderOptions::NONE);
        let mut line = String::new();
        let mut n = 0;
        while d.can_decode() {
            let ins = d.decode();
            n += 1;
            line += &format!("{:x}:{:?}{} ", ins.ip() - 0x7000_0000, ins.mnemonic(), if ins.is_jcc_short_or_near() || ins.is_jmp_short_or_near() { format!("->{:x}", ins.near_branch_target() - 0x7000_0000) } else { String::new() });
        }
        eprintln!("LISTING {n} instructions: {line}");
    }

    /// Benchmarks: the thread pinned to one CPU for the call; the best of 15 timings of `f`.
    fn bench_best(mut f: impl FnMut()) -> std::time::Duration {
        use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadAffinityMask};
        let old = unsafe { SetThreadAffinityMask(GetCurrentThread(), 1 << 4) };
        f();
        let best = (0..15).map(|_| { let t = std::time::Instant::now(); f(); t.elapsed() }).min().unwrap();
        unsafe { SetThreadAffinityMask(GetCurrentThread(), old) };
        best
    }

    /// Cost per lowered instruction: each form repeated 8 times in a 2000-iteration loop of
    /// a translated function (ymm0..6 loaded first), ns per instruction.
    #[test]
    #[ignore]
    fn bench_lowered_instruction_costs() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        let forms: Vec<(&str, Vec<u8>)> = vec![
            ("nop (loop only)", vec![0x90]),
            ("vfmadd231ps ymm1, ymm0, ymm2", vec![0xc4, 0xe2, 0x7d, 0xb8, 0xca]),
            ("vfmadd231ps xmm1, xmm0, xmm2", vec![0xc4, 0xe2, 0x79, 0xb8, 0xca]),
            ("vfmadd231ss xmm1, xmm0, xmm2", vec![0xc4, 0xe2, 0x79, 0xb9, 0xca]),
            ("vmulps ymm1, ymm3, ymm6", vec![0xc5, 0xe4, 0x59, 0xce]),
            ("vmulps xmm1, xmm3, xmm6", vec![0xc5, 0xe0, 0x59, 0xce]),
            ("vaddps xmm1, xmm3, xmm6", vec![0xc5, 0xe0, 0x58, 0xce]),
            ("vmulps xmm1, xmm3, xmm3", vec![0xc5, 0xe0, 0x59, 0xcb]),
            ("mulps xmm1, xmm6 (legacy)", vec![0x0f, 0x59, 0xce]),
            ("movaps xmm1,xmm3; mulps xmm1,xmm6", vec![0x0f, 0x28, 0xcb, 0x0f, 0x59, 0xce]),
            ("vpermpd ymm3, ymm3, 0x50", vec![0xc4, 0xe3, 0xfd, 0x01, 0xdb, 0x50]),
            ("vmovaps ymm1, ymm4", vec![0xc5, 0xfc, 0x28, 0xcc]),
            ("vmovaps xmm1, xmm4", vec![0xc5, 0xf8, 0x28, 0xcc]),
            ("vaddps xmm1, xmm2, xmm1", vec![0xc5, 0xe8, 0x58, 0xc9]),
            ("vshufps xmm3, xmm2, xmm2, 0xaf", vec![0xc5, 0xe8, 0xc6, 0xda, 0xaf]),
            ("vextractf128 xmm2, ymm1, 1", vec![0xc4, 0xe3, 0x7d, 0x19, 0xca, 0x01]),
            ("vmovups ymm4, [rdx+0x40]", vec![0xc5, 0xfc, 0x10, 0x62, 0x40]),
            ("vmovups [rdx+0xa0], ymm4", vec![0xc5, 0xfc, 0x11, 0xa2, 0xa0, 0, 0, 0]),
            ("vcmpltps ymm1, ymm3, ymm6", vec![0xc5, 0xe4, 0xc2, 0xce, 0x01]),
            ("vandps ymm1, ymm3, ymm6", vec![0xc5, 0xe4, 0x54, 0xce]),
            ("vshufps ymm1, ymm3, ymm3, 0", vec![0xc5, 0xe4, 0xc6, 0xcb, 0x00]),
            ("vaddps ymm1, ymm1, ymm3 (chain)", vec![0xc5, 0xf4, 0x58, 0xcb]),
            ("vaddps xmm1, xmm1, xmm3 (chain)", vec![0xc5, 0xf0, 0x58, 0xcb]),
        ];
        TEST_FUNCTIONS.with(|on| on.set(true));
        #[repr(align(32))]
        struct Regs([f32; 56]);
        let mut regs = Regs([0.0; 56]);
        // full mantissas (as data in the title: products and sums rarely exact)
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for x in regs.0.iter_mut() {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            *x = f32::from_bits(0x3e80_0000 | (seed as u32 & 0x807f_ffff)) * 0.999; // ±[0.25, 0.5)
        }
        for fuse in [true, false] {
        TEST_NO_FUSE_BANK.with(|o| o.set(!fuse));
        for (k, (name, ins)) in forms.iter().enumerate() {
            let k = k + if fuse { 0 } else { 100 };
            let mut code: Vec<u8> = Vec::new();
            for r in 0..7u8 {
                code.extend_from_slice(&[&[0xc5, 0xfc, 0x10, 0x82 | r << 3][..], &(32 * r as u32).to_le_bytes()].concat()); // vmovups ymmR, [rdx+32R] (disp32)
            }
            code.extend_from_slice(&[0x41, 0xb8, 0xd0, 0x07, 0, 0]); // mov r8d, 2000
            let top = code.len();
            for _ in 0..8 {
                code.extend_from_slice(ins);
            }
            code.extend_from_slice(&[0x41, 0xff, 0xc8]); // dec r8d
            let back = top as isize - (code.len() as isize + 6);
            code.extend_from_slice(&[0x0f, 0x85]);
            code.extend_from_slice(&(back as i32).to_le_bytes()); // jnz top
            code.extend_from_slice(&[0xc5, 0xf8, 0x77, 0xc3]);
            let fake = with_function(&format!("bench_form{k}.exe"), &code, &[0x01, 0x00, 0x00, 0x00]);
            let entry = fake.entry();
            let f: extern "win64" fn(usize, *const f32) = unsafe { std::mem::transmute(entry) };
            f(0, regs.0.as_ptr()); // translated on its trap
            let native = functions().read().unwrap()[&entry];
            unsafe { patch_entry(entry, native).unwrap() };
            let (c0, r0) = (counts().0, RESUMES.load(Ordering::SeqCst));
            let best = bench_best(|| f(0, regs.0.as_ptr()));
            let ns = best.as_nanos() as f64 / (2000.0 * 8.0);
            eprintln!("BENCHFORM fuse {fuse:<5} {name:<34} {ns:7.2} ns each (traps {} {})", counts().0 - c0, RESUMES.load(Ordering::SeqCst) - r0);
        }
        }
        TEST_NO_FUSE_BANK.with(|o| o.set(false));
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    /// Deterministic yardstick for the frame thread's hottest loop (0x4dcdf00..0x4dcdf54 of the
    /// title: vmulps, 3 vfmadd231ps ymm, 3 vpermpd, vshufps, vextractf128, 64 iterations over
    /// 1 KiB): its bytes read from the title's file, run as a translated function on synthetic
    /// data (nonzero, and silence); the output checked bit for bit against the emulator's (the
    /// guest code trapping), then ns per loop iteration. XCL_BENCH_TAG labels the line.
    #[test]
    #[ignore]
    fn bench_hot_fma_loop_from_the_title() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        let exe = std::fs::read(r"E:\Scarlett Title\Game\game_scarlett_master.exe").expect("the title's file");
        let u32_at = |o: usize| u32::from_le_bytes(exe[o..o + 4].try_into().unwrap()) as usize;
        let pe = u32_at(0x3c);
        let sections = u16::from_le_bytes(exe[pe + 6..pe + 8].try_into().unwrap()) as usize;
        let first = pe + 24 + u16::from_le_bytes(exe[pe + 20..pe + 22].try_into().unwrap()) as usize;
        let file_of = |rva: usize| -> usize {
            (0..sections).map(|k| first + 40 * k).find_map(|h| {
                let (va, raw, size) = (u32_at(h + 12), u32_at(h + 20), u32_at(h + 16));
                (va <= rva && rva < va + size).then(|| raw + rva - va)
            }).expect("rva in a section")
        };
        let body = exe[file_of(0x4dcdf00)..file_of(0x4dcdf54)].to_vec();
        assert_eq!(&body[body.len() - 2..], &[0x75, 0xac], "the loop's jne back to its start");
        // f(rcx: 1 KiB buffer, rdx: ymm0..6 initial values [7 x 32 bytes])
        let mut code: Vec<u8> = vec![
            0x48, 0x89, 0xce,                       // mov rsi, rcx
            0x31, 0xdb,                             // xor ebx, ebx
        ];
        for r in 0..7u8 {
            code.extend_from_slice(&[&[0xc5, 0xfc, 0x10, 0x82 | r << 3][..], &(32 * r as u32).to_le_bytes()].concat()); // vmovups ymmR, [rdx+32R] (disp32)
        }
        code.extend_from_slice(&body);
        code.extend_from_slice(&[0xc5, 0xf8, 0x77, 0xc3]); // vzeroupper; ret
        TEST_FUNCTIONS.with(|on| on.set(true));
        let fake = with_function("bench_loop.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let entry = fake.entry();
        #[repr(align(32))]
        struct Buf([f32; 256]);
        #[repr(align(32))]
        struct Regs([f32; 56]);
        let run = |buf: &mut Buf, regs: &Regs| unsafe {
            core::arch::asm!(
                "push rbx", "push rsi", "sub rsp, 32", "call {f}", "add rsp, 32", "pop rsi", "pop rbx",
                f = in(reg) entry, in("rcx") buf.0.as_mut_ptr(), in("rdx") regs.0.as_ptr(), clobber_abi("win64"),
            );
        };
        let tag = std::env::var("XCL_BENCH_TAG").unwrap_or_default();
        for (name, silent) in [("data", false), ("silence", true)] {
            let rnd = |i: usize| { let mut x = (i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15); x ^= x >> 29; f32::from_bits(0x3e80_0000 | (x as u32 & 0x807f_ffff)) };
            let fill = |b: &mut Buf| for (i, x) in b.0.iter_mut().enumerate() { *x = if silent { 0.0 } else { rnd(i) } };
            let mut regs = Regs([0.0; 56]);
            for (i, x) in regs.0.iter_mut().enumerate() { *x = if silent && i < 8 { 0.0 } else { rnd(1000 + i) * 0.5 }; }
            // reference: the guest code emulated instruction by instruction (entry not patched)
            let mut reference = Buf([0.0; 256]);
            fill(&mut reference);
            if name == "data" {
                run(&mut reference, &regs);
                let native = functions().read().unwrap()[&entry];
                unsafe { patch_entry(entry, native).unwrap() };
            }
            let mut out = Buf([0.0; 256]);
            fill(&mut out);
            run(&mut out, &regs);
            if name == "data" {
                assert!(out.0.iter().zip(reference.0.iter()).all(|(a, b)| a.to_bits() == b.to_bits()), "translated == emulated");
            }
            let mut template = Buf([0.0; 256]);
            fill(&mut template);
            let n = 200;
            let (c0, r0) = (counts().0, RESUMES.load(Ordering::SeqCst));
            let best = bench_best(|| for _ in 0..n {
                out.0.copy_from_slice(&template.0);
                run(&mut out, &regs);
            });
            let ns = best.as_nanos() as f64 / (n * 64) as f64;
            eprintln!("BENCH {tag} hot FMA loop ({name}): {ns:.1} ns per iteration; during it {} entries, {} resumes", counts().0 - c0, RESUMES.load(Ordering::SeqCst) - r0);
        }
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    /// Two FMAs in a row: the second runs without its own "masks set" check (the first's covers
    /// it), is not an entry from outside, and with a mask clear the first check's #UD is
    /// emulated and not resumed: the guest goes on in its own code (each FMA emulated there).
    #[test]
    fn mxcsr_mask_checks_are_hoisted_and_a_failed_check_leaves_the_translation() {
        use std::arch::x86_64::{_mm_getcsr, _mm_setcsr};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        let code: Vec<u8> = [
            &[0xc5, 0xf8, 0x10, 0x01][..],             // vmovups xmm0, [rcx]
            &[0xc5, 0xf8, 0x10, 0x49, 0x10],           // vmovups xmm1, [rcx+16]
            &[0xc5, 0xf8, 0x10, 0x51, 0x20],           // vmovups xmm2, [rcx+32]
            &[0xc4, 0xe2, 0x79, 0xb8, 0xd1],           // vfmadd231ps xmm2, xmm0, xmm1
            &[0xc4, 0xe2, 0x79, 0xb8, 0xd1],           // vfmadd231ps xmm2, xmm0, xmm1
            &[0xc5, 0xf8, 0x11, 0x12],                 // vmovups [rdx], xmm2
            &[0xc3],
        ].concat();
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 0, &[]).unwrap();
        let index: HashMap<usize, usize> = plan.items.iter().enumerate().map(|(i, it)| (it.guest, i)).collect();
        let m = masks_set(&code, &plan, &index);
        let at = |g: usize| index[&(0x1000 + g)];
        assert!(!m[at(14)] && m[at(19)] && m[at(24)], "known set after the first check only: {m:?}");
        let env = crate::westmere_dispatch::hot_region_vex_env().unwrap();
        let stub = emit_function(&code, &plan, 0x7000_0000, Some(&env), &|g| g).unwrap();
        let mut stubbed: Vec<usize> = stub.entry_stubs.keys().map(|g| g - 0x1000).collect();
        stubbed.sort_unstable();
        assert_eq!(stubbed, [19, 24], "entry stubs at the inner-only instructions that trap (the second FMA, the store)");
        assert_eq!(stub.stay_out.len(), 1 + 2, "one check left in the code, one in each entry stub");
        assert!(stub.inner_only.contains(&(0x1000 + 19)) && !stub.inner_only.contains(&(0x1000 + 14)) && !stub.inner_only.contains(&0x1000));
        TEST_FUNCTIONS.with(|on| on.set(true));
        let fake = with_function("hoisted_gate.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let entry = fake.entry();
        let f: extern "win64" fn(*const f32, *mut f32) = unsafe { std::mem::transmute(entry) };
        let input: [f32; 12] = [1.0, 2.0, 3.0, -4.0, 5.0, 0.0, 0.5, 2.0, 1.0, 1.0, -1.0, 0.0];
        let expect: Vec<f32> = (0..4).map(|i| { let p = input[i] * input[4 + i]; p + (p + input[8 + i]) }).collect();
        let native = { f(input.as_ptr(), [0f32; 4].as_mut_ptr()); functions().read().unwrap()[&entry] };
        unsafe { patch_entry(entry, native).unwrap() };
        // exact data: no flag but the masks' own; OM cleared (0x1780) and all set
        for csr in [0x1f80u32, 0x1780, 0x1f80] {
            let (entered, resumes) = (counts().0, RESUMES.load(Ordering::SeqCst));
            let mut out = [0f32; 4];
            let saved = unsafe { _mm_getcsr() };
            unsafe { _mm_setcsr(csr) };
            f(input.as_ptr(), out.as_mut_ptr());
            let after = unsafe { _mm_getcsr() };
            unsafe { _mm_setcsr(saved) };
            assert_eq!(out.to_vec(), expect, "MXCSR {csr:#x}");
            assert_eq!(after, csr, "no flag raised");
            assert_eq!(RESUMES.load(Ordering::SeqCst), resumes, "MXCSR {csr:#x}: nothing resumed in the translation");
            if csr == 0x1f80 {
                assert_eq!(counts().0, entered, "all set: no trap");
            }
        }
        // the second FMA is entered from outside only through its entry stub (the check first)
        let stub_at = translated_at(entry + 19).expect("an entry for the second FMA");
        assert_eq!(unsafe { *(stub_at as *const u8) }, 0x9c, "the entry stub (pushfq), not the FMA's code");
        // entered there as a trap in the guest's code would: xmm0..2 as at the second FMA, rdx out
        for csr in [0x1f80u32, 0x1780] {
            let (a4, b4, c4) = ([1.5f32, -2.0, 3.25, 0.0], [2.0f32, 0.5, -1.0, 7.0], [0.25f32, 1.0, 1.0, -3.0]);
            let mut out = [0f32; 4];
            let resumes = RESUMES.load(Ordering::SeqCst);
            let saved = unsafe { _mm_getcsr() };
            unsafe {
                _mm_setcsr(csr);
                core::arch::asm!(
                    "movups xmm0, [{a}]", "movups xmm1, [{b}]", "movups xmm2, [{c}]",
                    "sub rsp, 40", "call {f}", "add rsp, 40",
                    f = in(reg) stub_at, a = in(reg) a4.as_ptr(), b = in(reg) b4.as_ptr(), c = in(reg) c4.as_ptr(),
                    in("rdx") out.as_mut_ptr(), clobber_abi("win64"),
                );
                _mm_setcsr(saved);
            }
            let expect: Vec<f32> = (0..4).map(|i| a4[i].mul_add(b4[i], c4[i])).collect();
            assert_eq!(out.to_vec(), expect, "MXCSR {csr:#x}: through the entry stub");
            assert_eq!(RESUMES.load(Ordering::SeqCst), resumes, "MXCSR {csr:#x}: a failed check is not resumed");
        }
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    /// A ymm FMA lowered with dead XMM registers as unsaved scratch: the result as before, the
    /// registers a return reads (XMM0..3, XMM6..15) as the caller left or the function set them.
    #[test]
    fn dead_xmm_registers_serve_as_scratch_and_live_ones_survive() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        let code: Vec<u8> = [
            &[0xc5, 0xfc, 0x10, 0x01][..],         // vmovups ymm0, [rcx]
            &[0xc5, 0xfc, 0x10, 0x49, 0x20],       // vmovups ymm1, [rcx+32]
            &[0xc5, 0xfc, 0x10, 0x51, 0x40],       // vmovups ymm2, [rcx+64]
            &[0xc4, 0xe2, 0x7d, 0xb8, 0xd1],       // vfmadd231ps ymm2, ymm0, ymm1
            &[0xc5, 0xfc, 0x11, 0x12],             // vmovups [rdx], ymm2
            &[0xc5, 0xf8, 0x77, 0xc3],             // vzeroupper; ret
        ].concat();
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 0, &[]).unwrap();
        let index: HashMap<usize, usize> = plan.items.iter().enumerate().map(|(i, it)| (it.guest, i)).collect();
        let xd = dead_xmm(&code, &plan, &index);
        let fma = plan.items.iter().position(|it| it.guest == 0x1000 + 14).unwrap();
        assert_eq!(xd[fma], 0x0030, "after the FMA only XMM4 and XMM5 are dead (the return reads 0..3 and 6..15)");
        // legacy partial writes keep a register live; whole writes end it
        let legacy: Vec<u8> = [&[0xf3, 0x0f, 0x10, 0xe5][..] /* movss xmm4, xmm5 */, &[0x0f, 0x28, 0xec] /* movaps xmm5, xmm4 */, &[0xc3]].concat();
        let lp = plan_function(&legacy, 0x1000, 0x1000 + legacy.len(), 0, &[]).unwrap();
        let li: HashMap<usize, usize> = lp.items.iter().enumerate().map(|(i, it)| (it.guest, i)).collect();
        let ld = dead_xmm(&legacy, &lp, &li);
        assert_eq!(ld[0] & 0x0010, 0, "movss xmm4, xmm5 merges: XMM4 read after it by movaps");
        let env = crate::westmere_dispatch::hot_region_vex_env().unwrap();
        let len = |off: bool| {
            TEST_NO_DEAD_UPPERS.with(|o| o.set(off));
            let n = emit_function(&code, &plan, 0x7000_0000, Some(&env), &|g| g).unwrap().code.len();
            TEST_NO_DEAD_UPPERS.with(|o| o.set(false));
            n
        };
        assert!(len(false) < len(true), "fewer saves: {} < {}", len(false), len(true));
        TEST_FUNCTIONS.with(|on| on.set(true));
        let fake = with_function("dead_xmm.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let entry = fake.entry();
        let input: [f32; 24] = std::array::from_fn(|i| (i as f32) * 0.25 - 1.0);
        for call in 0..3 {
            if call == 1 {
                let native = functions().read().unwrap()[&entry];
                unsafe { patch_entry(entry, native).unwrap() };
            }
            let mut out = [0f32; 8];
            // XMM3 and XMM6..15 hold markers around the call
            let mut regs = [[0u64; 2]; 11];
            for (k, r) in regs.iter_mut().enumerate() {
                *r = [0x1111_0000 + k as u64, 0x2222_0000 + k as u64];
            }
            unsafe {
                core::arch::asm!(
                    "movdqu xmm3, [r12]", "movdqu xmm6, [r12+16]", "movdqu xmm7, [r12+32]", "movdqu xmm8, [r12+48]", "movdqu xmm9, [r12+64]",
                    "movdqu xmm10, [r12+80]", "movdqu xmm11, [r12+96]", "movdqu xmm12, [r12+112]", "movdqu xmm13, [r12+128]",
                    "movdqu xmm14, [r12+144]", "movdqu xmm15, [r12+160]",
                    "sub rsp, 40", "call {f}", "add rsp, 40",
                    "movdqu [r12], xmm3", "movdqu [r12+16], xmm6", "movdqu [r12+32], xmm7", "movdqu [r12+48], xmm8", "movdqu [r12+64], xmm9",
                    "movdqu [r12+80], xmm10", "movdqu [r12+96], xmm11", "movdqu [r12+112], xmm12", "movdqu [r12+128], xmm13",
                    "movdqu [r12+144], xmm14", "movdqu [r12+160], xmm15",
                    f = in(reg) entry, in("rcx") input.as_ptr(), in("rdx") out.as_mut_ptr(), in("r12") regs.as_mut_ptr(),
                    clobber_abi("win64"),
                );
            }
            let expect: Vec<f32> = (0..8).map(|i| input[i].mul_add(input[8 + i], input[16 + i])).collect();
            assert_eq!(out.to_vec(), expect, "call {call}");
            for (k, r) in regs.iter().enumerate() {
                assert_eq!(*r, [0x1111_0000 + k as u64, 0x2222_0000 + k as u64], "call {call}: register {k} of XMM3, XMM6..15 kept");
            }
        }
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    #[test]
    fn dword_variable_shifts_match_plain_arithmetic() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        let code: Vec<u8> = [
            &[0xc5, 0xfe, 0x6f, 0x09][..],          // vmovdqu ymm1, [rcx]
            &[0xc5, 0xfe, 0x6f, 0x51, 0x20],        // vmovdqu ymm2, [rcx+32] (counts)
            &[0xc4, 0xe2, 0x75, 0x45, 0xda],        // vpsrlvd ymm3, ymm1, ymm2
            &[0xc4, 0xe2, 0x71, 0x47, 0xe2],        // vpsllvd xmm4, xmm1, xmm2
            &[0xc4, 0xe2, 0x75, 0x46, 0x69, 0x40],  // vpsravd ymm5, ymm1, [rcx+64]
            &[0xc4, 0xe2, 0x75, 0x47, 0x41, 0x40],  // vpsllvd ymm0, ymm1, [rcx+64]
            &[0xc5, 0xfe, 0x7f, 0x1a],              // vmovdqu [rdx], ymm3
            &[0xc5, 0xfe, 0x7f, 0x62, 0x20],        // vmovdqu [rdx+32], ymm4
            &[0xc5, 0xfe, 0x7f, 0x6a, 0x40],        // vmovdqu [rdx+64], ymm5
            &[0xc5, 0xfe, 0x7f, 0x42, 0x60],        // vmovdqu [rdx+96], ymm0
            &[0xc5, 0xf8, 0x77, 0xc3],              // vzeroupper; ret
        ].concat();
        for bytes in [&[0xc4, 0xe2, 0x75, 0x45, 0xda][..], &[0xc4, 0xe2, 0x71, 0x47, 0xe2], &[0xc4, 0xe2, 0x75, 0x46, 0x69, 0x40]] {
            let v = vex::decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?} not admitted"));
            assert!(vex::lower(&v, &crate::westmere_dispatch::hot_region_vex_env().unwrap(), 0x10_0000, 0x10_0010).is_some(), "{bytes:02x?} lowers");
        }
        // vpsravq (W1) is AVX-512: refused
        assert!(vex::decode(&[0xc4, 0xe2, 0xf5, 0x46, 0xda]).is_none());
        TEST_FUNCTIONS.with(|on| on.set(true));
        let fake = with_function("dword_shifts.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let f: extern "win64" fn(*const u32, *mut u32) = unsafe { std::mem::transmute(fake.entry()) };
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let mut patched = None;
        for case in 0..64 {
            if case == 1 {
                // after the first call (a trap entered the translation): the entry jump
                let native = functions().read().unwrap()[&fake.entry()];
                unsafe { patch_entry(fake.entry(), native).unwrap() };
                patched = Some(counts().0);
            }
            let mut input = [0u32; 24];
            for (i, x) in input.iter_mut().enumerate() {
                *x = next() as u32;
                if i >= 8 {
                    // counts: in range, 31, 32, huge
                    *x = match (case + i) % 5 { 0 => *x % 32, 1 => 31, 2 => 32, 3 => *x, _ => *x % 40 };
                }
            }
            let mut out = [0u32; 32];
            f(input.as_ptr(), out.as_mut_ptr());
            let (x, c1, c2) = (&input[..8], &input[8..16], &input[16..24]);
            for i in 0..8 {
                let srl = if c1[i] > 31 { 0 } else { x[i] >> c1[i] };
                let sll4 = if i >= 4 { 0 } else if c1[i] > 31 { 0 } else { x[i] << c1[i] };
                let sra = (x[i] as i32 >> c2[i].min(31)) as u32;
                let sll = if c2[i] > 31 { 0 } else { x[i] << c2[i] };
                assert_eq!([out[i], out[8 + i], out[16 + i], out[24 + i]], [srl, sll4, sra, sll], "case {case} lane {i}: {x:x?} {c1:x?} {c2:x?}");
            }
        }
        assert_eq!(counts().0, patched.unwrap(), "no trap after the entry jump: the shifts ran translated");
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    #[test]
    fn a_fragment_of_a_translated_function_runs_with_the_bodys_unwind_data() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        TEST_FUNCTIONS.with(|on| on.set(true));
        // push rbx; sub rsp, 0x20; mov rbx, r8; test r9d, r9d; jz L; lea rax, [rip + B]; jmp rax;
        // L: vaddss xmm0, xmm0, xmm1; add rsp, 0x20; pop rbx; ret
        // B: vaddss xmm0, xmm0, xmm1; call rbx; vaddss xmm0, xmm0, xmm0; add rsp, 0x20; pop rbx; ret
        let code = [0x53, 0x48, 0x83, 0xec, 0x20, 0x4c, 0x89, 0xc3, 0x45, 0x85, 0xc9, 0x74, 0x09, 0x48, 0x8d, 0x05, 0x0c, 0, 0, 0,
            0xff, 0xe0, 0xc5, 0xfa, 0x58, 0xc1, 0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3,
            0xc5, 0xfa, 0x58, 0xc1, 0xff, 0xd3, 0xc5, 0xfa, 0x58, 0xc0, 0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3];
        let fake = with_function("function_fragment.exe", &code, &[0x01, 0x05, 0x02, 0x00, 0x05, 0x32, 0x01, 0x30]);
        let f: extern "win64" fn(f32, f32, extern "win64" fn(f32) -> f32, u32) -> f32 = unsafe { std::mem::transmute(fake.entry()) };
        // the trap at L translates the function (B is not reachable from its entry)
        assert_eq!(f(1.5, 2.0, doubled_with_a_backtrace, 0), 3.5);
        let fragments = FRAGMENTS.load(Ordering::Relaxed);
        // the trap at B (the guest's jmp rax) gets a fragment from B
        assert_eq!(f(1.5, 2.0, doubled_with_a_backtrace, 1), 14.0);
        assert_eq!(FRAGMENTS.load(Ordering::Relaxed), fragments + 1);
        let native = CACHE.get().unwrap().read().unwrap().get(&(fake.entry() + 32)).copied().flatten().unwrap();
        let block = find(native).unwrap();
        // the dispatcher's walk from the callee: the fragment's frame (0x20, rbx, return address)
        let walked = WALKED.lock().unwrap().clone();
        let inside = |a: usize| block.native <= a && a < block.native + block.len;
        let i = walked.iter().position(|&(rip, _)| inside(rip)).expect("a frame in the fragment");
        let (caller, caller_rsp) = *walked.get(i + 1).expect("unwound past the fragment");
        assert!(!(fake.base..fake.base + 0x10000).contains(&caller) && !inside(caller), "{caller:#x}");
        assert_eq!(caller_rsp, walked[i].1 + 0x30);
        // both paths again: the fragment from the cache, no new fragment
        assert_eq!(f(0.5, 0.5, doubled_with_a_backtrace, 1), 4.0);
        assert_eq!(f(0.5, 0.5, doubled_with_a_backtrace, 0), 1.0);
        assert_eq!(FRAGMENTS.load(Ordering::Relaxed), fragments + 1);
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    #[test]
    fn a_function_leaves_its_translation_at_an_untranslated_instruction_and_comes_back() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        TEST_FUNCTIONS.with(|on| on.set(true));
        // mov ecx, 3; L: vaddss xmm0, xmm0, xmm1; loop L; ret   -> a + 3b (LOOP runs in the guest)
        let code = [0xb9, 3, 0, 0, 0, 0xc5, 0xfa, 0x58, 0xc1, 0xe2, 0xfa, 0xc3];
        let fake = with_function("function_exit.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let f: extern "win64" fn(f32, f32) -> f32 = unsafe { std::mem::transmute(fake.entry()) };
        assert_eq!(f(1.0, 0.5), 2.5);
        assert_eq!(f(-1.0, 2.0), 5.0);
        assert!(functions().read().unwrap().contains_key(&fake.entry()));
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    /// Leaf code whose range begins at the image's first byte, with nothing mapped before the
    /// image: looking for padding before an entry does not read outside the image.
    #[test]
    fn a_padded_entry_is_not_looked_for_before_the_image() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        // a reserved, never committed page right before the image
        let reserved = unsafe { VirtualAlloc(std::ptr::null(), 0x20000, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(reserved, 0);
        let base = reserved + 0x10000;
        assert_eq!(unsafe { VirtualAlloc(base as *const _, 0x10000, MEM_COMMIT, PAGE_EXECUTE_READWRITE) } as usize, base);
        assert!(!crate::gpu::shader::readable(base - 2, 2), "nothing readable before the image");
        let code = [0xc5, 0xfa, 0x58, 0xc1, 0xc3];
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), base as *mut u8, code.len()) };
        crate::modules::register_mapped(Arc::new(crate::modules::MappedModule {
            name: "padded_at_base.exe".into(), path: "padded_at_base.exe".into(), base, size: 0x10000, entry_rva: 0, is_dll: false,
            exports: Default::default(), tls_callbacks: StdMutex::new(Vec::new()), no_thread_calls: AtomicBool::new(false),
            westmere_exports: Default::default(), westmere_main_archive: None,
            initialized: AtomicBool::new(true), stack_reserve: 0,
        }));
        assert_eq!(padded_entry(base + 4, base), None, "no padding inside the image before its first byte");
        crate::modules::unregister_mapped(base);
    }

    #[test]
    fn code_without_unwind_data_is_translated_as_a_leaf_from_its_trap() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        TEST_FUNCTIONS.with(|on| on.set(true));
        // vaddss xmm0, xmm0, xmm1; vaddss xmm0, xmm0, xmm1; ret   -> a + 2b
        let code = [0xc5, 0xfa, 0x58, 0xc1, 0xc5, 0xfa, 0x58, 0xc1, 0xc3];
        let fake = Fake::new("leaf_code.exe", &code);
        let f: extern "win64" fn(f32, f32) -> f32 = unsafe { std::mem::transmute(fake.entry()) };
        let before = LEAF_TRANSLATED.load(Ordering::Relaxed);
        assert_eq!(f(1.0, 0.5), 2.0);
        assert_eq!(f(-1.0, 2.0), 3.0);
        assert_eq!(LEAF_TRANSLATED.load(Ordering::Relaxed), before + 1);
        assert!(CACHE.get().unwrap().read().unwrap().get(&fake.entry()).copied().flatten().is_some());
        // push rbx; vaddss; pop rbx; ret: the push and pop run in the guest, the vaddss translated
        let code = [0x53, 0xc5, 0xfa, 0x58, 0xc1, 0x5b, 0xc3];
        let fake = Fake::new("leaf_code_stack.exe", &code);
        let f: extern "win64" fn(f32, f32) -> f32 = unsafe { std::mem::transmute(fake.entry()) };
        assert_eq!(f(1.0, 0.5), 1.5);
        assert_eq!(f(2.0, 0.25), 2.25);
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    /// Calls and jumps get NOPs before them so their rel32 field is relinkable wherever the item
    /// lands; other items get none.
    #[test]
    fn calls_and_jumps_are_padded_to_relinkable_fields() {
        let call = FItem { guest: 0x1000, len: 5, kind: F::Call { target: 0x2000 }, stack: Stack::None };
        let jcc = FItem { guest: 0x1000, len: 6, kind: F::Jump { cond: Some(4), target: 0x2000 }, stack: Stack::None };
        for at in 0x4000..0x4040usize {
            let p = exit_pad(&call, at);
            assert!(p <= 3 && relinkable(at + p + 1), "call at {at:#x}");
            let p = exit_pad(&jcc, at);
            assert!(p <= 3 && relinkable(at + p + 2), "jcc at {at:#x}");
        }
        assert_eq!(exit_pad(&call, 0x400c), 3, "field at 13 moves to the next block");
        assert_eq!(exit_pad(&call, 0x4000), 0);
    }

    /// A rel32 field is rewritten in place only inside one 16-byte fetch block: fields starting
    /// at 13, 14 or 15 of a block (also those across a cache line) stay jumps to the guest.
    #[test]
    fn an_exit_field_across_a_fetch_block_is_not_relinked() {
        for at in 0..64usize {
            assert_eq!(relinkable(0x1000 + at), at % 16 <= 12, "field at {at}");
        }
    }

    /// A function's jump to code past its unwind range (a piece without unwind data, as the
    /// title's split functions have) is linked to that code's translation once it exists: later
    /// calls reach it without a trap.
    #[test]
    fn a_jump_out_of_a_translation_is_linked_to_the_targets_translation() {
        use windows_sys::Win32::System::Diagnostics::Debug::{RtlAddFunctionTable, IMAGE_RUNTIME_FUNCTION_ENTRY};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        TEST_FUNCTIONS.with(|on| on.set(true));
        // F (unwind range 9 bytes): vaddss xmm0, xmm0, xmm1; jmp L     (L at +16, past F's range)
        // L: vmulss xmm0, xmm0, xmm1; ret                              -> (a + b) * b
        let code = [0xc5, 0xfa, 0x58, 0xc1, 0xe9, 0x07, 0, 0, 0, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc, 0xcc,
            0xc5, 0xfa, 0x59, 0xc1, 0xc3];
        let fake = Fake::new("exit_link.exe", &code);
        unsafe {
            std::ptr::copy_nonoverlapping([0x01u8, 0, 0, 0].as_ptr(), (fake.base + 0x9000) as *mut u8, 4);
            let row = (fake.base + 0x8000) as *mut RuntimeFunction;
            *row = RuntimeFunction { begin: 0x100, end: 0x109, unwind: 0x9000 };
            assert!(RtlAddFunctionTable(row as *const IMAGE_RUNTIME_FUNCTION_ENTRY, 1, fake.base as u64));
        }
        let l = fake.entry() + 16;
        let f: extern "win64" fn(f32, f32) -> f32 = unsafe { std::mem::transmute(fake.entry()) };
        let links = EXIT_LINKS.load(Ordering::Relaxed);
        for call in 0..4 {
            TEST_ENTERED_AT.with(|v| v.borrow_mut().clear());
            assert_eq!(f(1.0 + call as f32, 0.5), (1.5 + call as f32) * 0.5, "call {call}");
            let entered_l = TEST_ENTERED_AT.with(|v| v.borrow().contains(&l));
            // since exp-28 L is translated from the jump target as soon as the jump waits for it,
            // so even the first call need not trap there
            assert!(!entered_l || call == 0, "call {call}: L entered by a trap after the jump was linked");
        }
        assert!(EXIT_LINKS.load(Ordering::Relaxed) > links);
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    /// A translated function's call to a leaf function without unwind data whose first
    /// instruction does not trap: the leaf is translated from the call target (it holds a VEX
    /// instruction) and the call linked to it, so no call traps at the leaf after the first.
    #[test]
    fn a_call_from_a_translation_is_linked_to_a_leaf_translated_from_the_call_target() {
        use windows_sys::Win32::System::Diagnostics::Debug::{RtlAddFunctionTable, IMAGE_RUNTIME_FUNCTION_ENTRY};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        TEST_FUNCTIONS.with(|on| on.set(true));
        // F (unwind range 0x10, prologue 4: sub rsp, 0x28):
        //   sub rsp, 0x28; vaddss xmm0, xmm0, xmm1; call L; add rsp, 0x28; ret
        // L at +0x20 (no unwind data): mov eax, 1; vmulss xmm0, xmm0, xmm1; ret  -> (a + b) * b
        let mut code = vec![0x48, 0x83, 0xec, 0x28, 0xc5, 0xfa, 0x58, 0xc1, 0xe8, 0x13, 0, 0, 0, 0x48, 0x83, 0xc4, 0x28, 0xc3];
        code.resize(0x20, 0xcc);
        code.extend_from_slice(&[0xb8, 1, 0, 0, 0, 0xc5, 0xfa, 0x59, 0xc1, 0xc3]);
        let fake = Fake::new("call_link.exe", &code);
        unsafe {
            // version 1, prologue 4, 1 code: at 4 ALLOC_SMALL 0x28 ((0x28 - 8) / 8 = 4)
            std::ptr::copy_nonoverlapping([0x01u8, 0x04, 0x01, 0x00, 0x04, 0x42].as_ptr(), (fake.base + 0x9000) as *mut u8, 6);
            let row = (fake.base + 0x8000) as *mut RuntimeFunction;
            *row = RuntimeFunction { begin: 0x100, end: 0x112, unwind: 0x9000 };
            assert!(RtlAddFunctionTable(row as *const IMAGE_RUNTIME_FUNCTION_ENTRY, 1, fake.base as u64));
        }
        let vmul = fake.entry() + 0x25;
        let f: extern "win64" fn(f32, f32) -> f32 = unsafe { std::mem::transmute(fake.entry()) };
        for call in 0..4 {
            TEST_ENTERED_AT.with(|v| v.borrow_mut().clear());
            assert_eq!(f(1.0 + call as f32, 0.5), (1.5 + call as f32) * 0.5, "call {call}");
            let trapped = TEST_ENTERED_AT.with(|v| v.borrow().contains(&vmul));
            assert!(!trapped || call == 0, "call {call}: the leaf trapped after the call was linked");
        }
        assert!(translated_at(fake.entry() + 0x20).is_some(), "the leaf translated from the call target");
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    /// Leaf code (no unwind data) that traps, called by an untranslated function: its entry is
    /// found from the return address (in the first stack slot, or the second after a push); leaf
    /// code reached otherwise has its trapping instruction as the entry when it is 5 bytes or
    /// longer (andn), none when shorter (a 4-byte vmulss reached by a jump); once per thread.
    #[test]
    fn a_leaf_entered_by_a_trap_after_a_direct_call_has_its_entry_found() {
        use windows_sys::Win32::System::Diagnostics::Debug::{RtlAddFunctionTable, IMAGE_RUNTIME_FUNCTION_ENTRY};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        TEST_FUNCTIONS.with(|on| on.set(true));
        crate::eh::TEST_FRONT.with(|on| on.set(true));
        // F (unwind 0x00-0x1b, prologue 4: sub rsp, 0x28), no instruction that traps:
        //   sub rsp, 0x28; test r8d, r8d; jz +7; call L1; jmp +5; call L2; add rsp, 0x28; ret
        // then at 0x1b: jmp L3 (outside F's unwind range: reached as a tail jump)
        // L1 at +0x40: mov eax, 1; vmulss xmm0, xmm0, xmm1; ret
        // L2 at +0x60: push rbx; mov eax, 1; vmulss xmm0, xmm0, xmm1; pop rbx; ret
        // L3 at +0x80: mov eax, 1; vmulss xmm0, xmm0, xmm1; ret
        let mut code = vec![0x48, 0x83, 0xec, 0x28, 0x45, 0x85, 0xc0, 0x74, 0x07, 0xe8, 0x32, 0, 0, 0, 0xeb, 0x05,
            0xe8, 0x4b, 0, 0, 0, 0x48, 0x83, 0xc4, 0x28, 0xc3];
        code.resize(0x30, 0xcc);
        code.extend_from_slice(&[0xe9, 0x4b, 0, 0, 0]); // G at +0x30: jmp L3
        code.resize(0x40, 0xcc);
        code.extend_from_slice(&[0xb8, 1, 0, 0, 0, 0xc5, 0xfa, 0x59, 0xc1, 0xc3]);
        code.resize(0x60, 0xcc);
        code.extend_from_slice(&[0x53, 0xb8, 1, 0, 0, 0, 0xc5, 0xfa, 0x59, 0xc1, 0x5b, 0xc3]);
        code.resize(0x80, 0xcc);
        code.extend_from_slice(&[0xb8, 1, 0, 0, 0, 0xc5, 0xfa, 0x59, 0xc1, 0xc3]);
        // L4 at +0xa0 (reached by an indirect call): mov eax, 1; andn eax, ecx, edx; ret
        code.resize(0xa0, 0xcc);
        code.extend_from_slice(&[0xb8, 1, 0, 0, 0, 0xc4, 0xe2, 0x70, 0xf2, 0xc2, 0xc3]);
        // L5 at +0xab: mov eax, 1; vmulss xmm0, xmm0, xmm1; ret
        code.extend_from_slice(&[0xb8, 1, 0, 0, 0, 0xc5, 0xfa, 0x59, 0xc1, 0xc3]);
        // L6 at +0xc0 after a nop run ending in one int3: mov eax, 1; andn eax, ecx, edx; ret
        code.resize(0xbf, 0x90);
        code.push(0xcc);
        code.extend_from_slice(&[0xb8, 1, 0, 0, 0, 0xc4, 0xe2, 0x70, 0xf2, 0xc2, 0xc3]);
        let fake = Fake::new("leaf_entry.exe", &code);
        unsafe {
            std::ptr::copy_nonoverlapping([0x01u8, 0x04, 0x01, 0x00, 0x04, 0x42].as_ptr(), (fake.base + 0x9000) as *mut u8, 6);
            let row = (fake.base + 0x8000) as *mut RuntimeFunction;
            *row = RuntimeFunction { begin: 0x100, end: 0x11a, unwind: 0x9000 };
            assert!(RtlAddFunctionTable(row as *const IMAGE_RUNTIME_FUNCTION_ENTRY, 1, fake.base as u64));
        }
        let f: extern "win64" fn(f32, f32, u32) -> f32 = unsafe { std::mem::transmute(fake.entry()) };
        let g: extern "win64" fn(f32, f32) -> f32 = unsafe { std::mem::transmute(fake.entry() + 0x30) };
        TEST_LEAF_ENTRY.with(|e| e.set(None));
        assert_eq!(f(3.0, 0.5, 1), 1.5);
        assert_eq!(TEST_LEAF_ENTRY.with(|e| e.get()), Some(fake.entry() + 0x40), "L1 from the return address at [rsp]");
        TEST_LEAF_ENTRY.with(|e| e.set(None));
        assert_eq!(f(3.0, 0.5, 0), 1.5);
        assert_eq!(TEST_LEAF_ENTRY.with(|e| e.get()), Some(fake.entry() + 0x60), "L2 from the return address at [rsp+8]");
        TEST_LEAF_ENTRY.with(|e| e.set(None));
        // reached by a jump: the return address is the test's, after a call that is not aimed at L3
        assert_eq!(g(3.0, 0.5), 1.5);
        assert_eq!(TEST_LEAF_ENTRY.with(|e| e.get()), Some(fake.entry() + 0x80), "L3 (reached by a jump) after its int3 padding");
        assert!(translated_at(fake.entry() + 0x85).is_some(), "L3 still runs translated");
        // L4 by a function pointer: no direct call aims at it; its int3 padding marks it
        let l4: extern "win64" fn(u32, u32) -> u32 = unsafe { std::mem::transmute(fake.entry() + 0xa0) };
        TEST_LEAF_ENTRY.with(|e| e.set(None));
        assert_eq!(std::hint::black_box(l4)(0xf0f0, 0xffff), 0x0f0f);
        assert_eq!(TEST_LEAF_ENTRY.with(|e| e.get()), Some(fake.entry() + 0xa0), "L4 after its int3 padding");
        TEST_LEAF_ENTRY.with(|e| e.set(None));
        assert_eq!(std::hint::black_box(l4)(0xf0f0, 0xffff), 0x0f0f);
        assert_eq!(TEST_LEAF_ENTRY.with(|e| e.get()), None, "looked at once a thread");
        // L5 right after L4's ret (no padding), by a function pointer, trapping at a 4-byte
        // vmulss: no entry; L6 after one int3 only (not padding enough): its 5-byte andn site
        let l5: extern "win64" fn(f32, f32) -> f32 = unsafe { std::mem::transmute(fake.entry() + 0xab) };
        TEST_LEAF_ENTRY.with(|e| e.set(None));
        assert_eq!(std::hint::black_box(l5)(3.0, 0.5), 1.5);
        assert_eq!(TEST_LEAF_ENTRY.with(|e| e.get()), None, "L5 has no padding before it");
        let l6: extern "win64" fn(u32, u32) -> u32 = unsafe { std::mem::transmute(fake.entry() + 0xc0) };
        TEST_LEAF_ENTRY.with(|e| e.set(None));
        assert_eq!(std::hint::black_box(l6)(0xf0f0, 0xffff), 0x0f0f);
        assert_eq!(TEST_LEAF_ENTRY.with(|e| e.get()), Some(fake.entry() + 0xc5), "L6's andn site");
        crate::eh::TEST_FRONT.with(|on| on.set(false));
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    #[test]
    fn a_trap_where_the_translation_does_not_reach_translates_the_function_again() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        TEST_FUNCTIONS.with(|on| on.set(true));
        // test r8d, r8d; jz L1; lea rax, [rip + B]; jmp rax; L1: vaddss xmm0, xmm0, xmm1; ret;
        // B: vmulss xmm0, xmm0, xmm1; ret      (B is reached only through `jmp rax`)
        let code = [0x45, 0x85, 0xc0, 0x74, 0x09, 0x48, 0x8d, 0x05, 0x07, 0, 0, 0, 0xff, 0xe0,
            0xc5, 0xfa, 0x58, 0xc1, 0xc3, 0xc5, 0xfa, 0x59, 0xc1, 0xc3];
        TEST_NO_INDIRECT.with(|off| off.set(true));
        let fake = with_function("function_reseed.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let f: extern "win64" fn(f32, f32, u32) -> f32 = unsafe { std::mem::transmute(fake.entry()) };
        let b = fake.entry() + 19;
        assert_eq!(f(1.0, 0.5, 0), 1.5);
        assert!(CACHE.get().unwrap().read().unwrap().get(&b).is_none());
        assert_eq!(f(3.0, 0.5, 1), 1.5);
        assert!(CACHE.get().unwrap().read().unwrap().get(&b).copied().flatten().is_some());
        assert_eq!(f(4.0, 0.5, 1), 2.0);
        assert_eq!(f(4.0, 0.5, 0), 4.5);
        TEST_NO_INDIRECT.with(|off| off.set(false));
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    extern "win64" fn host_tripled(x: f32) -> f32 {
        x * 3.0
    }

    #[test]
    fn indirect_jumps_in_translations_go_through_the_cache_to_translations_or_the_guest() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        TEST_FUNCTIONS.with(|on| on.set(true));
        // vaddss xmm0, xmm0, xmm1; test r8d, r8d; jz L1; lea rax, [rip + B]; jmp rax;
        // L1: ret; B: vmulss xmm0, xmm0, xmm1; ret
        let code = [0xc5, 0xfa, 0x58, 0xc1, 0x45, 0x85, 0xc0, 0x74, 0x09, 0x48, 0x8d, 0x05, 0x03, 0, 0, 0, 0xff, 0xe0,
            0xc3, 0xc5, 0xfa, 0x59, 0xc1, 0xc3];
        let fake = with_function("function_indirect.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let f: extern "win64" fn(f32, f32, u32) -> f32 = unsafe { std::mem::transmute(fake.entry()) };
        let b = fake.entry() + 19;
        // the vaddss at the entry traps once: from then on the translation runs, and its `jmp rax`
        // goes through the cache: one miss translates B, later jumps find it
        assert_eq!(f(1.0, 0.5, 0), 1.5);
        let misses = INDIRECT_MISSES.load(Ordering::Relaxed);
        assert_eq!(f(1.0, 0.5, 1), 0.75);
        assert_eq!(INDIRECT_MISSES.load(Ordering::Relaxed), misses + 1);
        let native = CACHE.get().unwrap().read().unwrap().get(&b).copied().flatten().unwrap();
        let entry = &indirect_table()[b & (INDIRECT_ENTRIES - 1)];
        assert_eq!((entry[0].load(Ordering::Relaxed), entry[1].load(Ordering::Relaxed)), (b, native));
        for _ in 0..3 {
            assert_eq!(f(2.0, 0.5, 1), 1.25);
            assert_eq!(f(2.0, 0.5, 0), 2.5);
        }
        assert_eq!(INDIRECT_MISSES.load(Ordering::Relaxed), misses + 1);

        // jmp qword [rsp-8] (push [rsp-8] reads its operand before RSP moves) to a host function
        // that no translation has: the cache maps it to itself. The vaddss (the trap that enters
        // the translation) comes before the slot below RSP is written.
        // vaddss xmm0, xmm0, xmm1; lea rcx, [rsp-8]; mov [rcx], r8; jmp qword [rsp-8]
        let code = [0xc5, 0xfa, 0x58, 0xc1, 0x48, 0x8d, 0x4c, 0x24, 0xf8, 0x4c, 0x89, 0x01, 0xff, 0x64, 0x24, 0xf8];
        let fake2 = with_function("function_indirect_host.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let g: extern "win64" fn(f32, f32, usize) -> f32 = unsafe { std::mem::transmute(fake2.entry()) };
        let host = host_tripled as usize;
        assert_eq!(g(1.0, 1.0, host), 6.0);
        assert_eq!(g(1.0, 1.0, host), 6.0);
        let entry = &indirect_table()[host & (INDIRECT_ENTRIES - 1)];
        assert_eq!(entry[0].load(Ordering::Relaxed), host);
        assert_eq!(entry[1].load(Ordering::Relaxed), host);
        assert_eq!(g(0.5, 0.25, host), 2.25);
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    #[test]
    fn the_indirect_jump_tail_is_laid_out_as_documented() {
        let t = indirect_tail();
        assert_eq!(t.len(), INDIRECT_TAIL);
        // the miss mark, then the table's address
        assert_eq!(t[INDIRECT_TAIL - 14..INDIRECT_TAIL - 8], INDIRECT_MARK);
        assert_eq!(u64::from_le_bytes(t[INDIRECT_TAIL - 8..].try_into().unwrap()) as usize, indirect_table().as_ptr() as usize);
        // done (pop rcx; popfq; pop rax; ret) just before the mark
        assert_eq!(t[INDIRECT_TAIL - 18..INDIRECT_TAIL - 14], [0x59, 0x9d, 0x58, 0xc3]);
        // jmp r/m64 forms: register, memory with REX, RIP-relative
        assert_eq!(jmp_modrm(&[0xff, 0xe0]), Some(1));
        assert_eq!(jmp_modrm(&[0x41, 0xff, 0x24, 0xdc]), Some(2));
        assert_eq!(jmp_modrm(&[0xff, 0x25, 0, 0, 0, 0]), Some(1));
        assert_eq!(jmp_modrm(&[0xff, 0xd0]), None);
    }

    /// The title's script interpreter decodes each operand with this sequence (+0x3de263c ..
    /// +0x3de2665): checked against plain arithmetic, by the trap emulator and translated.
    #[test]
    fn the_script_interpreters_operand_decoding_matches_plain_arithmetic() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if std::is_x86_feature_detected!("avx") { return; }
        crate::eh::install_illegal_instruction_last();
        // the emulator as the title has it: with the workspace's registry (per-process variable)
        unsafe { std::env::set_var("XCL_WESTMERE_REGISTRY_DIR", "C:/IntelSDE/Codex-Westmere/registry-v7c") };
        crate::eh::westmere_initialize();
        if crate::eh::westmere_review_registry().is_none() {
            eprintln!("SKIPPED: no registry at C:/IntelSDE/Codex-Westmere/registry-v7c");
            return;
        }
        // vpbroadcastw xmm6, [rdx+16]; vmovsd xmm0, [rcx+3]; vpxor xmm0, xmm0, [rdx];
        // vpmovzxbw xmm0, xmm0; vpmullw xmm0, xmm0, xmm6; vpshufb xmm0, xmm0, [r8];
        // vmovq [r9], xmm0; ret
        let code = [0xc4, 0xe2, 0x79, 0x79, 0x72, 0x10, 0xc5, 0xfb, 0x10, 0x41, 0x03, 0xc5, 0xf9, 0xef, 0x02,
            0xc4, 0xe2, 0x79, 0x30, 0xc0, 0xc5, 0xf9, 0xd5, 0xc6, 0xc4, 0xc2, 0x79, 0x00, 0x00, 0xc4, 0xc1, 0x79, 0xd6, 0x01, 0xc3];
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        for translated in [false, true] {
            if translated && !ready() { return; }
            TEST_FUNCTIONS.with(|on| on.set(translated));
            let fake = with_function(if translated { "decode_translated.exe" } else { "decode_emulated.exe" }, &code, &[0x01, 0x00, 0x00, 0x00]);
            let f: extern "win64" fn(*const u8, *const u8, *const u8, *mut u8) = unsafe { std::mem::transmute(fake.entry()) };
            for case in 0..64 {
                let src: Vec<u8> = (0..16).map(|_| next() as u8).collect();
                let mut key: Vec<u8> = (0..18).map(|_| next() as u8).collect();
                if case % 4 == 0 { key[16] = 0xff; key[17] = 0xff; }
                let shuffle: Vec<u8> = (0..16).map(|_| { let v = next() as u8; if v & 0x40 != 0 { v | 0x80 } else { v & 0x8f } }).collect();
                let mut out = [0u8; 8];
                f(src.as_ptr(), key.as_ptr(), shuffle.as_ptr(), out.as_mut_ptr());
                let w = u16::from_le_bytes([key[16], key[17]]);
                let words: Vec<u8> = (0..8).flat_map(|i| (u16::from(src[3 + i] ^ key[i]).wrapping_mul(w)).to_le_bytes()).collect();
                let expect: Vec<u8> = (0..8).map(|j| if shuffle[j] & 0x80 != 0 { 0 } else { words[(shuffle[j] & 15) as usize] }).collect();
                assert_eq!(out.to_vec(), expect, "translated {translated} case {case}");
            }
            TEST_FUNCTIONS.with(|on| on.set(false));
        }
    }

    /// The title's ymm shifts by an XMM count (+0x4f3cad5: the count register is the
    /// destination), its ymm vblendvps (+0x52df418: the mask register is the destination) and
    /// vrsqrtss (+0x4e3bed3), emulated (with the workspace registry) and translated, against plain
    /// arithmetic (vrsqrtss: the host's rsqrtss, which the emulator also uses).
    #[test]
    fn ymm_count_shifts_ymm_blends_and_vrsqrtss_match_plain_arithmetic() {
        use std::arch::x86_64::{_mm_cvtss_f32, _mm_rsqrt_ss, _mm_set_ss};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if std::is_x86_feature_detected!("avx") { return; }
        crate::eh::install_illegal_instruction_last();
        unsafe { std::env::set_var("XCL_WESTMERE_REGISTRY_DIR", "C:/IntelSDE/Codex-Westmere/registry-v7c") };
        crate::eh::westmere_initialize();
        if crate::eh::westmere_review_registry().is_none() {
            eprintln!("SKIPPED: no registry at C:/IntelSDE/Codex-Westmere/registry-v7c");
            return;
        }
        let code: Vec<u8> = [
            // save xmm7, xmm9, xmm10, xmm15 (callee-saved) at [rdx+128..192)
            &[0xf3, 0x0f, 0x7f, 0xba, 0x80, 0, 0, 0][..], &[0xf3, 0x44, 0x0f, 0x7f, 0x8a, 0x90, 0, 0, 0],
            &[0xf3, 0x44, 0x0f, 0x7f, 0x92, 0xa0, 0, 0, 0], &[0xf3, 0x44, 0x0f, 0x7f, 0xba, 0xb0, 0, 0, 0],
            &[0xc5, 0xfe, 0x6f, 0x09],             // vmovdqu ymm1, [rcx]
            &[0xc5, 0x7a, 0x6f, 0x49, 0x40],       // vmovdqu xmm9, [rcx+64]
            &[0xc4, 0x41, 0x75, 0xd2, 0xc9],       // vpsrld ymm9, ymm1, xmm9
            &[0xc5, 0x7e, 0x7f, 0x0a],             // vmovdqu [rdx], ymm9
            &[0xc5, 0x7e, 0x6f, 0x51, 0x20],       // vmovdqu ymm10, [rcx+32]
            &[0xc5, 0x7a, 0x6f, 0x49, 0x50],       // vmovdqu xmm9, [rcx+80]
            &[0xc4, 0x41, 0x2d, 0xf2, 0xc9],       // vpslld ymm9, ymm10, xmm9
            &[0xc5, 0x7e, 0x7f, 0x4a, 0x20],       // vmovdqu [rdx+32], ymm9
            &[0xc5, 0x7e, 0x6f, 0x79, 0x60],       // vmovdqu ymm15, [rcx+96]
            &[0xc5, 0xfe, 0x6f, 0xb9, 0x80, 0, 0, 0], // vmovdqu ymm7, [rcx+128]
            &[0xc4, 0xe3, 0x05, 0x4a, 0xf9, 0x70], // vblendvps ymm7, ymm15, ymm1, ymm7
            &[0xc5, 0xfe, 0x7f, 0x7a, 0x40],       // vmovdqu [rdx+64], ymm7
            &[0xc5, 0xfa, 0x10, 0x81, 0xa0, 0, 0, 0], // vmovss xmm0, [rcx+160]
            &[0xc5, 0xfa, 0x52, 0xc8],             // vrsqrtss xmm1, xmm0, xmm0
            &[0xc5, 0xfa, 0x7f, 0x4a, 0x60],       // vmovdqu [rdx+96], xmm1
            &[0xc5, 0xf8, 0x77],                   // vzeroupper
            // restore xmm7, xmm9, xmm10, xmm15
            &[0xf3, 0x0f, 0x6f, 0xba, 0x80, 0, 0, 0], &[0xf3, 0x44, 0x0f, 0x6f, 0x8a, 0x90, 0, 0, 0],
            &[0xf3, 0x44, 0x0f, 0x6f, 0x92, 0xa0, 0, 0, 0], &[0xf3, 0x44, 0x0f, 0x6f, 0xba, 0xb0, 0, 0, 0],
            &[0xc3],
        ].concat();
        // lowered in translations (not copied and left to trap)
        for bytes in [&[0xc4, 0x41, 0x75, 0xd2, 0xc9][..], &[0xc4, 0x41, 0x2d, 0xf2, 0xc9], &[0xc4, 0xe3, 0x05, 0x4a, 0xf9, 0x70], &[0xc5, 0xfa, 0x52, 0xc8]] {
            let v = vex::decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?} not admitted"));
            assert_eq!(v.len, bytes.len());
        }
        let mut seed = 0x2545f4914f6cdd1du64;
        let mut next = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        let dwords = |b: &[u8]| -> Vec<u32> { b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
        for translated in [false, true] {
            if translated && !ready() { return; }
            TEST_FUNCTIONS.with(|on| on.set(translated));
            let fake = with_function(if translated { "ymm_ops_translated.exe" } else { "ymm_ops_emulated.exe" }, &code, &[0x01, 0x00, 0x00, 0x00]);
            let f: extern "win64" fn(*const u8, *mut u8) = unsafe { std::mem::transmute(fake.entry()) };
            for case in 0..48 {
                let mut input: Vec<u8> = (0..176).map(|_| next() as u8).collect();
                // counts: small, 31, 32 and huge; the upper qword of the count operand ignored
                for (at, c) in [(64usize, [3u64, 31, 32, 7, 0, 40][case % 6]), (80, [1u64, 0, 33, 31, 1 << 40, 16][case % 6])] {
                    input[at..at + 8].copy_from_slice(&c.to_le_bytes());
                }
                let x = [4.0f32, 0.25, 1e-30, 3.0e38, 1.0, 1e-40, f32::INFINITY, 0.0, -2.0, f32::NAN][case % 10];
                input[160..164].copy_from_slice(&x.to_le_bytes());
                let mut out = vec![0u8; 192];
                f(input.as_ptr(), out.as_mut_ptr());
                let a = dwords(&input[0..32]);
                let b = dwords(&input[32..64]);
                let c1 = u64::from_le_bytes(input[64..72].try_into().unwrap());
                let c2 = u64::from_le_bytes(input[80..88].try_into().unwrap());
                let srl: Vec<u32> = a.iter().map(|&v| if c1 > 31 { 0 } else { v >> c1 }).collect();
                let sll: Vec<u32> = b.iter().map(|&v| if c2 > 31 { 0 } else { v << c2 }).collect();
                let src1 = dwords(&input[96..128]);
                let mask = dwords(&input[128..160]);
                let blend: Vec<u32> = (0..8).map(|i| if mask[i] >> 31 == 1 { a[i] } else { src1[i] }).collect();
                let rsqrt = unsafe { _mm_cvtss_f32(_mm_rsqrt_ss(_mm_set_ss(x))) };
                assert_eq!(dwords(&out[0..32]), srl, "vpsrld translated {translated} case {case}");
                assert_eq!(dwords(&out[32..64]), sll, "vpslld translated {translated} case {case}");
                assert_eq!(dwords(&out[64..96]), blend, "vblendvps translated {translated} case {case}");
                let r = dwords(&out[96..112]);
                assert_eq!(r[0], rsqrt.to_bits(), "vrsqrtss({x}) translated {translated} case {case}");
                assert_eq!(&r[1..], &[0, 0, 0]);
            }
            TEST_FUNCTIONS.with(|on| on.set(false));
        }
    }

    #[test]
    fn resuming_after_a_shown_instruction_takes_the_next_instructions_point_only() {
        let b = Block { native: 0x1000, len: 0x100, guest: 0x500, guest_end: 0x600,
            // 0x500 copied at 0x1000; 0x506 lowered at 0x1006 with an inner point at 0x1010;
            // 0x50c at 0x1020; glue for 0x520 at 0x1030
            map: vec![(0x1000, 0x500), (0x1006, 0x506), (0x1010, 0x506), (0x1020, 0x50c), (0x1030, 0x520)], restore: vec![], stay_out: vec![0x1010], entered: vec![] };
        assert_eq!(b.resume_at(0x1000, 0x506), Some(0x1006));
        assert_eq!(b.resume_at(0x1010, 0x50c), None, "a stay-out point");
        assert_eq!(b.resume_at(0x1006, 0x50c), Some(0x1020));
        let fused = Block { entered: vec![0x1020], ..Block { native: 0x1000, len: 0x100, guest: 0x500, guest_end: 0x600, map: b.map.clone(), restore: vec![], stay_out: vec![0x1010], entered: vec![] } };
        assert_eq!(fused.resume_at(0x1006, 0x50c), None, "a fused start: RAX would have to hold the TLS block");
        assert_eq!(b.resume_at(0x1020, 0x520), Some(0x1030));
        assert_eq!(b.resume_at(0x1000, 0x50c), None, "not the successor: the guest goes on");
        assert_eq!(b.resume_at(0x1000, 0x400), None);
        assert_eq!(b.resume_at(0x1030, 0x530), None, "the last point has no successor");
        assert_eq!(b.resume_at(0x1001, 0x506), None, "not an exact-state point");
    }

    /// vcvtps2ph stays copied in translations (the emulator converts it); after each one the
    /// translation goes on at the next instruction instead of the guest. Expected halves are
    /// IEEE binary16 values worked out by hand: 1.0 = 0x3c00, -0.5 = 0xb800; 65520 rounds to
    /// 0x7bff toward zero (imm 3) and to infinity 0x7c00 to nearest even (imm 0); 1e6 to 0x7bff
    /// toward zero and 0x7c00 to nearest.
    #[test]
    fn a_translation_goes_on_after_an_emulated_vcvtps2ph() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if std::is_x86_feature_detected!("f16c") { return; }
        crate::eh::install_illegal_instruction_last();
        unsafe { std::env::set_var("XCL_WESTMERE_REGISTRY_DIR", "C:/IntelSDE/Codex-Westmere/registry-v7c") };
        crate::eh::westmere_initialize();
        if crate::eh::westmere_review_registry().is_none() {
            eprintln!("SKIPPED: no registry at C:/IntelSDE/Codex-Westmere/registry-v7c");
            return;
        }
        let code: Vec<u8> = [
            // (every form is lowered since exp-36; imm 4 under MXCSR.RC toward zero is refused by
            // the lowering's gate: #UD shown at the guest instruction, emulated)
            &[0xc5, 0xf8, 0x10, 0x01][..],          // vmovups xmm0, [rcx]
            &[0xc4, 0xe3, 0x79, 0x1d, 0x02, 0x04],  // vcvtps2ph [rdx], xmm0, 4
            &[0xc4, 0xe3, 0x79, 0x1d, 0x42, 0x08, 0x04], // vcvtps2ph [rdx+8], xmm0, 4
            &[0xc3],
        ].concat();
        let input = [1.0f32, -0.5, 65520.0, 1e6];
        for translated in [false, true] {
            if translated && !ready() { return; }
            TEST_FUNCTIONS.with(|on| on.set(translated));
            crate::eh::TEST_FRONT.with(|on| on.set(translated));
            let fake = with_function(if translated { "cvtps2ph_translated.exe" } else { "cvtps2ph_emulated.exe" }, &code, &[0x01, 0x00, 0x00, 0x00]);
            let f: extern "win64" fn(*const f32, *mut u16) = unsafe { std::mem::transmute(fake.entry()) };
            for call in 0..3 {
                let before = RESUMES.load(Ordering::SeqCst);
                let mut out = [0u16; 8];
                let saved = unsafe { std::arch::x86_64::_mm_getcsr() };
                unsafe { std::arch::x86_64::_mm_setcsr(0x7f80) };
                f(input.as_ptr(), out.as_mut_ptr());
                unsafe { std::arch::x86_64::_mm_setcsr(saved) };
                // toward zero: 65520 and 1e6 to 0x7bff (the largest finite)
                assert_eq!(out, [0x3c00, 0xb800, 0x7bff, 0x7bff, 0x3c00, 0xb800, 0x7bff, 0x7bff], "translated {translated} call {call}");
                if translated && call > 0 {
                    assert_eq!(RESUMES.load(Ordering::SeqCst) - before, 2, "both conversions went back into the translation");
                }
            }
            TEST_FUNCTIONS.with(|on| on.set(false));
            crate::eh::TEST_FRONT.with(|on| on.set(false));
        }
    }

    /// S85: a patched entry whose first instruction the translation shows (vbroadcastf128 ymm0,
    /// as at the title's +0x4f62160): the #UD is reported at the entry, where the live bytes are
    /// the entry jump; the emulator decodes the guest's own bytes, runs the instruction and goes
    /// on (it looped through the entry jump, or crashed, before).
    #[test]
    fn a_shown_instruction_at_a_patched_entry_is_emulated_from_the_guests_bytes() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        crate::eh::install_illegal_instruction_last();
        unsafe { std::env::set_var("XCL_WESTMERE_REGISTRY_DIR", "C:/IntelSDE/Codex-Westmere/registry-v7c") };
        crate::eh::westmere_initialize();
        if crate::eh::westmere_review_registry().is_none() {
            eprintln!("SKIPPED: no registry at C:/IntelSDE/Codex-Westmere/registry-v7c");
            return;
        }
        if !ready() { return; }
        let broadcast = [0xc4u8, 0xe2, 0x7d, 0x1a, 0x01]; // vbroadcastf128 ymm0, [rcx]
        assert!(vex::decode(&broadcast).is_some());
        vex::TEST_UNLOWERED.with(|t| t.set(Some((2, 0x1a))));
        assert!(vex::decode(&broadcast).is_none(), "not lowered here: shown by the translation");
        // vbroadcastf128 ymm0, [rcx]; vmovups [rdx], ymm0; vzeroupper; ret
        let code: Vec<u8> = [&broadcast[..], &[0xc5, 0xfc, 0x11, 0x02], &[0xc5, 0xf8, 0x77], &[0xc3]].concat();
        TEST_FUNCTIONS.with(|on| on.set(true));
        crate::eh::TEST_FRONT.with(|on| on.set(true));
        let fake = with_function("patched_shown.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let f: extern "win64" fn(*const f32, *mut f32) = unsafe { std::mem::transmute(fake.entry()) };
        let input = [1.0f32, 2.0, 3.0, 4.0];
        let mut out = [0f32; 8];
        f(input.as_ptr(), out.as_mut_ptr());
        assert_eq!(out, [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]);
        let native = translated_at(fake.entry()).expect("translated from its entry");
        unsafe { patch_entry(fake.entry(), native).unwrap() };
        for call in 0..3 {
            let input = [5.0f32 + call as f32, 6.0, 7.0, 8.0];
            let mut out = [0f32; 8];
            f(input.as_ptr(), out.as_mut_ptr());
            assert_eq!(out, [input[0], 6.0, 7.0, 8.0, input[0], 6.0, 7.0, 8.0], "call {call} through the entry jump");
        }
        vex::TEST_UNLOWERED.with(|t| t.set(None));
        crate::eh::TEST_FRONT.with(|on| on.set(false));
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    /// The overlay for an instruction starting inside an entry jump's five bytes: such an entry
    /// is not planned patchable (a fault or retry at +1 would run the jump's bytes), but a #UD
    /// reported there (a thread already in dispatch) decodes the guest's bytes from the record
    /// (the jump's e9 one byte before); here patched by hand, the translation shows the
    /// vbroadcastf128 at +1 and the emulated instruction goes on at +6, past the jump.
    #[test]
    fn a_shown_instruction_inside_a_patched_entrys_five_bytes_is_emulated_from_the_guests_bytes() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        crate::eh::install_illegal_instruction_last();
        unsafe { std::env::set_var("XCL_WESTMERE_REGISTRY_DIR", "C:/IntelSDE/Codex-Westmere/registry-v7c") };
        crate::eh::westmere_initialize();
        if crate::eh::westmere_review_registry().is_none() {
            eprintln!("SKIPPED: no registry at C:/IntelSDE/Codex-Westmere/registry-v7c");
            return;
        }
        if !ready() { return; }
        // nop; vbroadcastf128 ymm0, [rcx]; vmovups [rdx], ymm0; vzeroupper; ret
        let code: Vec<u8> = [&[0x90][..], &[0xc4, 0xe2, 0x7d, 0x1a, 0x01], &[0xc5, 0xfc, 0x11, 0x02], &[0xc5, 0xf8, 0x77], &[0xc3]].concat();
        TEST_FUNCTIONS.with(|on| on.set(true));
        crate::eh::TEST_FRONT.with(|on| on.set(true));
        vex::TEST_UNLOWERED.with(|t| t.set(Some((2, 0x1a))));
        let fake = with_function("patched_inside.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let plan = plan_function(&code, fake.entry(), fake.entry() + code.len(), 0, &[]).unwrap();
        assert!(!plan.patchable, "a trapping instruction at +1");
        let f: extern "win64" fn(*const f32, *mut f32) = unsafe { std::mem::transmute(fake.entry()) };
        let mut out = [0f32; 8];
        f([1.0f32, 2.0, 3.0, 4.0].as_ptr(), out.as_mut_ptr());
        assert_eq!(out, [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]);
        let native = translated_at(fake.entry()).expect("translated");
        unsafe { patch_entry(fake.entry(), native).unwrap() };
        let mut seen = [0u8; 5];
        assert!(entry_original_code(fake.entry() + 1, &mut seen), "a start inside the jump");
        assert_eq!(seen.to_vec(), code[1..6].to_vec());
        for call in 0..3 {
            let input = [9.0f32 + call as f32, 8.0, 7.0, 6.0];
            let mut out = [0f32; 8];
            f(input.as_ptr(), out.as_mut_ptr());
            assert_eq!(out, [input[0], 8.0, 7.0, 6.0, input[0], 8.0, 7.0, 6.0], "call {call}");
        }
        vex::TEST_UNLOWERED.with(|t| t.set(None));
        crate::eh::TEST_FRONT.with(|on| on.set(false));
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    /// Diagnosis (ignored; reads the title's file, read-only): how much native code the
    /// translations of the frame thread's hottest functions (S91 CPU_RUNNING) take per guest
    /// instruction, by mnemonic, with and without known-zero upper halves.
    #[test]
    #[ignore]
    fn expansion_of_hot_title_functions() {
        use iced_x86::{Decoder, DecoderOptions};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        let exe = std::fs::read(r"E:\Scarlett Title\Game\game_scarlett_master.exe").expect("the title's file");
        let u32_at = |o: usize| u32::from_le_bytes(exe[o..o + 4].try_into().unwrap()) as usize;
        let pe = u32_at(0x3c);
        let sections = u16::from_le_bytes(exe[pe + 6..pe + 8].try_into().unwrap()) as usize;
        let first = pe + 24 + u16::from_le_bytes(exe[pe + 20..pe + 22].try_into().unwrap()) as usize;
        let file_of = |rva: usize| -> usize {
            (0..sections).map(|k| first + 40 * k).find_map(|h| {
                let (va, raw, size) = (u32_at(h + 12), u32_at(h + 20), u32_at(h + 16));
                (va <= rva && rva < va + size).then(|| raw + rva - va)
            }).expect("rva in a section")
        };
        let pdata = { let d = pe + 24 + 112 + 3 * 8; (u32_at(d), u32_at(d + 4)) };
        let rows: Vec<(usize, usize, usize)> = (0..pdata.1 / 12).map(|k| { let o = file_of(pdata.0) + 12 * k; (u32_at(o), u32_at(o + 4), u32_at(o + 8)) }).collect();
        let env = crate::westmere_dispatch::hot_region_vex_env().unwrap();
        let base = 0x1_4000_0000usize;
        for (known_zero, dead) in [(false, false), (true, false), (true, true)] {
            TEST_NO_KNOWN_ZERO.with(|off| off.set(!known_zero));
            TEST_NO_DEAD_UPPERS.with(|off| off.set(!dead));
            let mut by: std::collections::BTreeMap<String, (usize, usize, usize)> = Default::default();
            let (mut guest_n, mut native_n) = (0usize, 0usize);
            for rva in [0x4dccdd0usize, 0x4dcd7d0, 0x4da09d0] {
                let &(b, e, unwind) = rows.iter().find(|r| r.0 == rva).expect("an unwind row");
                let prolog = exe[file_of(unwind) + 1] as usize;
                let source = exe[file_of(b)..file_of(b) + (e - b)].to_vec();
                let plan = plan_function(&source, base + b, base + e, prolog, &[]).expect("planned");
                let at = base + 0xb00_0000;
                let stub = emit_function(&source, &plan, at, Some(&env), &|t| t).expect("emitted");
                let mut starts: Vec<(usize, usize)> = stub.offsets.iter().map(|(&g, &o)| (o, g)).collect();
                starts.sort_unstable();
                for (k, &(o, g)) in starts.iter().enumerate() {
                    let end = starts.get(k + 1).map_or(stub.code.len(), |n| n.0);
                    let gi = Decoder::with_ip(64, &source[g - base - b..], g as u64, DecoderOptions::NONE).decode();
                    let mut name = format!("{:?}", gi.mnemonic()).to_lowercase();
                    let wide = (0..gi.op_count()).any(|i| gi.op_register(i).is_ymm());
                    if wide { name.push_str(" (ymm)"); }
                    let mut d = Decoder::with_ip(64, &stub.code[o..end], (at + o) as u64, DecoderOptions::NONE);
                    let mut n = 0;
                    while d.can_decode() { d.decode(); n += 1; }
                    // the frame thread's hottest loop (S118), each guest instruction's native code
                    if known_zero && dead && (0x1_44dc_df00..0x1_44dc_df54).contains(&g) {
                        let mut d2 = Decoder::with_ip(64, &stub.code[o..end], (at + o) as u64, DecoderOptions::NONE);
                        let mut ms = Vec::new();
                        while d2.can_decode() { ms.push(format!("{:?}", d2.decode().mnemonic())); }
                        eprintln!("LOOPINS {g:#x} {:?}: {n} native: {}", gi.mnemonic(), ms.join(" "));
                    }
                    let entry = by.entry(name).or_default();
                    entry.0 += 1;
                    entry.1 += n;
                    entry.2 += end - o;
                    guest_n += 1;
                    native_n += n;
                }
            }
            eprintln!("EXPANSION known_zero={known_zero} dead={dead}: {guest_n} guest instructions -> {native_n} native ({:.2}x)", native_n as f64 / guest_n as f64);
            let mut rows: Vec<_> = by.into_iter().collect();
            rows.sort_by(|a, b| b.1 .1.cmp(&a.1 .1));
            for (name, (g, n, bytes)) in rows.iter().take(25) {
                eprintln!("EXPANSION   {name:24} x{g:4}: {n:5} native ({:5.1} each, {bytes} bytes)", *n as f64 / *g as f64);
            }
        }
        TEST_NO_KNOWN_ZERO.with(|off| off.set(false));
    }

    /// Diagnosis (ignored; reads the title's file): what the function plans make of S96's hottest
    /// emulated sites: entry patchable, the item at the site.
    #[test]
    #[ignore]
    fn plans_at_hot_emulated_sites() {
        let exe = std::fs::read(r"E:\Scarlett Title\Game\game_scarlett_master.exe").expect("the title's file");
        let u32_at = |o: usize| u32::from_le_bytes(exe[o..o + 4].try_into().unwrap()) as usize;
        let pe = u32_at(0x3c);
        let sections = u16::from_le_bytes(exe[pe + 6..pe + 8].try_into().unwrap()) as usize;
        let first = pe + 24 + u16::from_le_bytes(exe[pe + 20..pe + 22].try_into().unwrap()) as usize;
        let file_of = |rva: usize| -> usize {
            (0..sections).map(|k| first + 40 * k).find_map(|h| {
                let (va, raw, size) = (u32_at(h + 12), u32_at(h + 20), u32_at(h + 16));
                (va <= rva && rva < va + size).then(|| raw + rva - va)
            }).expect("rva in a section")
        };
        let pdata = { let d = pe + 24 + 112 + 3 * 8; (u32_at(d), u32_at(d + 4)) };
        let rows: Vec<(usize, usize, usize)> = (0..pdata.1 / 12).map(|k| { let o = file_of(pdata.0) + 12 * k; (u32_at(o), u32_at(o + 4), u32_at(o + 8)) }).collect();
        let base = 0x1_4000_0000usize;
        for (f, site) in [(0x5171f20usize, 0x5172102usize), (0x4da1210, 0x4da122f), (0x4d9fcb0, 0x4d9fdae), (0x4e49690, 0x4e49731), (0x33cc0, 0x33f1a),
            (0x4e89380, 0x4e8939f), (0x139bb0, 0x139dc6), (0x4ec2f60, 0x4ec2ff3), (0x4e565a0, 0x4e565b0), (0x50a8040, 0x50a8221), (0x5096530, 0x5096540), (0x4e55600, 0x4e5567a), (0x43c5570, 0x43c5b22)] {
            let Some(&(b, e, unwind)) = rows.iter().find(|r| r.0 == f) else { eprintln!("PLAN {f:#x}: no row"); continue };
            let prolog = exe[file_of(unwind) + 1] as usize;
            let source = exe[file_of(b)..file_of(b) + (e - b)].to_vec();
            match plan_function(&source, base + b, base + e, prolog, &[]) {
                Err(why) => eprintln!("PLAN {f:#x}: refused: {why}"),
                Ok(plan) => {
                    let at = plan.items.iter().position(|it| it.guest == base + site);
                    let item = at.map(|k| format!("{:?}", plan.items[k].kind));
                    let before = at.and_then(|k| k.checked_sub(1)).map(|k| format!("{:?} falls={}", plan.items[k].kind, plan.items[k].falls()));
                    eprintln!("PLAN {f:#x}: patchable {} items {} site {site:#x}: {item:?} after {before:?}", plan.patchable, plan.items.len());
                }
            }
        }
        // where function plans leave for the guest (S98: native code ran past region jumps
        // inside patched functions): items that fall into an instruction that is not an item,
        // and jumps to targets inside the function that are not items
        for f in [0x53bf950usize, 0x3de2550, 0x4d9fcb0, 0x4f89200] {
            let Some(&(b, e, unwind)) = rows.iter().find(|r| r.0 == f) else { continue };
            let prolog = exe[file_of(unwind) + 1] as usize;
            let source = exe[file_of(b)..file_of(b) + (e - b)].to_vec();
            let Ok(plan) = plan_function(&source, base + b, base + e, prolog, &[]) else { eprintln!("EXITS {f:#x}: refused"); continue };
            let at: std::collections::HashSet<usize> = plan.items.iter().map(|it| it.guest).collect();
            let mut exits = Vec::new();
            for it in &plan.items {
                if it.falls() && !at.contains(&(it.guest + it.len)) && it.guest + it.len < base + e {
                    exits.push(it.guest + it.len - base - b);
                }
                if let F::Jump { target, .. } = it.kind {
                    if (base + b..base + e).contains(&target) && !at.contains(&target) {
                        exits.push(target - base - b);
                    }
                }
            }
            exits.sort_unstable();
            exits.dedup();
            let shown: Vec<String> = exits.iter().take(12).map(|&o| {
                let ins = iced_x86::Decoder::with_ip(64, &source[o..], (base + b + o) as u64, iced_x86::DecoderOptions::NONE).decode();
                format!("+{o:#x} {:?} {:02x?}", ins.mnemonic(), &source[o..o + ins.len()])
            }).collect();
            eprintln!("EXITS {f:#x} ({} items): {} exits: {}", plan.items.len(), exits.len(), shown.join("; "));
            let ind: Vec<String> = plan.items.iter().filter(|it| matches!(it.kind, F::IndJmp { .. }) || matches!(it.kind, F::Copy { falls: false, .. }))
                .map(|it| format!("+{:#x} {:?} {:02x?}", it.guest - base - b, it.kind, &source[it.guest - base - b..it.guest - base - b + it.len])).collect();
            eprintln!("EXITS {f:#x} ends: {}", ind.join("; "));
            for off in [0x241usize, 0x252, 0x25d, 0x2d, 0x3d, 0x108] {
                if off >= e - b { continue; }
                match plan_code(&source, base + b, base + e, prolog, &[base + b + off], Mode::Fragment) {
                    Ok(p) => {
                        let at: std::collections::HashSet<usize> = p.items.iter().map(|it| it.guest).collect();
                        let ex: Vec<String> = p.items.iter().filter(|it| it.falls() && !at.contains(&(it.guest + it.len))).map(|it| {
                            let o = it.guest + it.len - base - b;
                            let ins = iced_x86::Decoder::with_ip(64, &source[o..], (base + b + o) as u64, iced_x86::DecoderOptions::NONE).decode();
                            format!("+{o:#x} {:?}", ins.mnemonic())
                        }).take(8).collect();
                        eprintln!("FRAGMENT {f:#x}+{off:#x}: {} items, reach {}, falls out at {ex:?}", p.items.len(), p.items.iter().any(|it| it.guest == base + b + off))
                    }
                    Err(why) => eprintln!("FRAGMENT {f:#x}+{off:#x}: refused {why}"),
                }
            }
        }
        // leaves without unwind data (S97 entered traps): their leaf plans from the listed entry
        let table: Vec<[u32; 3]> = rows.iter().map(|r| [r.0 as u32, r.1 as u32, r.2 as u32]).collect();
        let listed: Vec<u32> = std::fs::read_to_string(r"C:\IntelSDE\Codex-Westmere\build\vodka-run\westmere-functions.txt").unwrap()
            .lines().filter_map(|l| u32::from_str_radix(l.split_whitespace().next()?, 16).ok()).collect();
        for entry in [0x4e31e90usize, 0x5387f50, 0x554d830, 0x4e70920, 0x4fb1110, 0x4dab000] {
            let (lb, le) = leaf_range(&table, entry as u32);
            let source = exe[file_of(lb as usize)..file_of(lb as usize) + (le - lb) as usize].to_vec();
            let mut seeds = vec![base + entry];
            seeds.extend(listed.iter().filter(|&&r| lb <= r && r < le).map(|&r| base + r as usize));
            AT_LOAD.with(|l| l.set(true));
            let plan = plan_code(&source, base + lb as usize, base + le as usize, 0, &seeds, Mode::Leaf);
            AT_LOAD.with(|l| l.set(false));
            match plan {
                Err(why) => eprintln!("LEAF {entry:#x} range {lb:#x}..{le:#x} listed {}: refused {why}", listed.contains(&(entry as u32))),
                Ok(plan) => {
                    let head: Vec<String> = plan.items.iter().filter(|it| it.guest >= base + entry && it.guest < base + entry + 8).map(|it| format!("+{:x} {:?}", it.guest - base - entry, it.kind)).collect();
                    eprintln!("LEAF {entry:#x} range {lb:#x}..{le:#x} listed {} seeds {}: patchable {} items {} head {head:?}", listed.contains(&(entry as u32)), seeds.len(), plan.patchable, plan.items.len());
                    for it in plan.items.iter().take(12) {
                        eprintln!("LEAF   +{:#x} {:?} falls {}", it.guest as isize - (base + entry) as isize, it.kind, it.falls());
                    }
                }
            }
        }
    }

    /// Known-zero upper halves (`emit_linked`, `vex::lower_with`): a VEX.128 write after one
    /// that zeroed the same upper half stores no zeros, but not at a jump target another path
    /// reaches with the upper half set, nor after a call whose callee sets it.
    #[test]
    fn known_zero_upper_halves_are_not_carried_past_a_jump_target_or_a_call() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        TEST_FUNCTIONS.with(|on| on.set(true));
        let mut code = vec![
            0xc5, 0xfc, 0x10, 0x09, //       vmovups ymm1, [rcx]       (upper half set)
            0x85, 0xd2, //                   test edx, edx
            0x74, 0x04, //                   jz L
            0xc5, 0xf0, 0x58, 0xc9, //       vaddps xmm1, xmm1, xmm1   (upper half zeroed)
            0xc5, 0xf0, 0x59, 0xc9, //    L: vmulps xmm1, xmm1, xmm1   (must zero: jz came with it set)
            0xc5, 0xfc, 0x11, 0x49, 0x20, // vmovups [rcx+32], ymm1
            0xc5, 0xf0, 0x58, 0xc9, //       vaddps xmm1, xmm1, xmm1   (already zero: no store)
            0xe8, 0x12, 0, 0, 0, //          call H
            0xc5, 0xf0, 0x59, 0xc9, //       vmulps xmm1, xmm1, xmm1   (must zero: H set it)
            0xc5, 0xfc, 0x11, 0x49, 0x40, // vmovups [rcx+64], ymm1
            0xc5, 0xf8, 0x77, //             vzeroupper
            0xc3,
        ];
        code.resize(0x30, 0xcc);
        code.extend_from_slice(&[0xc5, 0xfc, 0x10, 0x09, 0xc3]); // H: vmovups ymm1, [rcx]; ret
        let fake = with_function("known_zero.exe", &code[..0x2b], &[0x01, 0x00, 0x00, 0x00]);
        unsafe { std::ptr::copy_nonoverlapping(code[0x30..].as_ptr(), (fake.entry() + 0x30) as *mut u8, 5) };
        let f: extern "win64" fn(*mut f32, u32) = unsafe { std::mem::transmute(fake.entry()) };
        for taken in [true, false, true, false] {
            let mut buf = [0f32; 24];
            for (k, x) in buf[..8].iter_mut().enumerate() {
                *x = (k + 1) as f32;
            }
            f(buf.as_mut_ptr(), if taken { 0 } else { 1 });
            let scale = if taken { 1.0 } else { 4.0 };
            let want: Vec<f32> = (1..=4).map(|x| scale * (x * x) as f32).chain([0.0; 4]).collect();
            assert_eq!(&buf[8..16], &want[..], "after L (jz taken: {taken})");
            let want: Vec<f32> = (1..=4).map(|x| (x * x) as f32).chain([0.0; 4]).collect();
            assert_eq!(&buf[16..24], &want[..], "after the call (jz taken: {taken})");
        }
        assert!(translated_at(fake.entry()).is_some());
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    /// vpblendd (pblendw with doubled immediate bits) translated, xmm and ymm, register and
    /// memory sources, the destination as either source: against plain dword selection. Every
    /// case of one width runs in one function (one fake image, one code chunk).
    #[test]
    fn vpblendd_matches_plain_dword_selection() {
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        let a: [u32; 8] = [0x1111_1111, 0x2222_2222, 0x3333_3333, 0x4444_4444, 0x5555_5555, 0x6666_6666, 0x7777_7777, 0x8888_8888];
        let b: [u32; 8] = [0xa1a1_a1a1, 0xb2b2_b2b2, 0xc3c3_c3c3, 0xd4d4_d4d4, 0xe5e5_e5e5, 0xf6f6_f6f6, 0x0707_0707, 0x1818_1818];
        let pick = |imm: u8, n: usize| -> [u32; 8] {
            let mut r = [0u32; 8];
            for i in 0..n {
                r[i] = if imm >> i & 1 != 0 { b[i] } else { a[i] };
            }
            r
        };
        for l in [false, true] {
            let (n, vl) = if l { (8, 0x04u8) } else { (4, 0) };
            // c5 fa|fe 6f /r: vmovdqu xmm/ymm, m; c4 c1 7a|7e 7f 80+r disp32: vmovdqu [r8+disp32], xmm/ymm
            let load = |reg: u8, base_rdx: bool| vec![0xc5, 0xfa | vl, 0x6f, reg << 3 | if base_rdx { 2 } else { 1 }];
            let store = |reg: u8, slot: usize| [&[0xc4, 0xc1, 0x7a | vl, 0x7f, 0x80 | reg << 3][..], &((slot * 32) as u32).to_le_bytes()].concat();
            let mut code = [load(0, false), load(1, true)].concat();
            let mut expected = Vec::new();
            for imm in [0x0au8, 0x02, 0x04, 0x08, 0x00, 0xff, 0xa5, 0x5a, 0x3c] {
                let imm = if l { imm } else { imm & 0xf };
                // vpblendd xmm2, xmm0, xmm1; xmm2, xmm0, [rdx]; xmm0, xmm0, xmm1 (dst = src1);
                // xmm1, xmm0, xmm1 (dst = src2): each stored, the clobbered source loaded again
                for (modrm, out) in [(0xd1u8, 2u8), (0x12, 2), (0xc1, 0), (0xc9, 1)] {
                    code.extend_from_slice(&[0xc4, 0xe3, 0x79 | vl, 0x02, modrm, imm]);
                    code.extend_from_slice(&store(out, expected.len()));
                    match out {
                        0 => code.extend_from_slice(&load(0, false)),
                        1 => code.extend_from_slice(&load(1, true)),
                        _ => {}
                    }
                    expected.push((imm, modrm, pick(imm, n)));
                }
            }
            code.extend_from_slice(&[0xc5, 0xf8, 0x77, 0xc3]); // vzeroupper; ret
            for (_, modrm, _) in &expected {
                assert!(vex::decode(&[0xc4, 0xe3, 0x79 | vl, 0x02, *modrm, 0x0a]).is_some(), "lowered");
            }
            TEST_FUNCTIONS.with(|on| on.set(true));
            let fake = with_function(&format!("vpblendd_{l}.exe"), &code, &[0x01, 0x00, 0x00, 0x00]);
            let f: extern "win64" fn(*const u32, *const u32, *mut u32) = unsafe { std::mem::transmute(fake.entry()) };
            for call in 0..2 {
                let mut out = vec![0u32; 8 * expected.len()];
                f(a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
                for (i, (imm, modrm, want)) in expected.iter().enumerate() {
                    assert_eq!(&out[8 * i..8 * i + n], &want[..n], "l {l} imm {imm:#x} modrm {modrm:#x} call {call}");
                }
            }
            assert!(translated_at(fake.entry()).is_some(), "ran translated");
            TEST_FUNCTIONS.with(|on| on.set(false));
        }
    }

    /// vcmpps/vcmppd with the quiet ordered predicates (the title's vcmplt_oqps at +0xf77b) and
    /// vphaddd (+0x4f3cb5d), emulated (registry) and translated, against plain comparisons and
    /// sums: an element is all ones when both are ordered and the relation holds; IE stays clear
    /// for quiet NaNs and is set by a signalling NaN.
    #[test]
    fn quiet_ordered_compares_and_vphaddd_match_plain_arithmetic() {
        use std::arch::x86_64::{_mm_getcsr, _mm_setcsr};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if std::is_x86_feature_detected!("avx") { return; }
        crate::eh::install_illegal_instruction_last();
        unsafe { std::env::set_var("XCL_WESTMERE_REGISTRY_DIR", "C:/IntelSDE/Codex-Westmere/registry-v7c") };
        crate::eh::westmere_initialize();
        if crate::eh::westmere_review_registry().is_none() {
            eprintln!("SKIPPED: no registry at C:/IntelSDE/Codex-Westmere/registry-v7c");
            return;
        }
        // The emulator's registry has the compare form the title uses (lt_oq ps); the other
        // predicates and vcmppd are checked translated only (the emulated run leaves them out).
        let all = |emulated: bool| -> Vec<u8> {
            let parts: Vec<(&[u8], bool)> = vec![
                (&[0xc5, 0xf8, 0x10, 0x01], true),                                    // vmovups xmm0, [rcx]
                (&[0xc5, 0xf8, 0x10, 0x49, 0x10], true),                              // vmovups xmm1, [rcx+16]
                (&[0xc5, 0xf8, 0xc2, 0xd1, 0x11, 0xc5, 0xf8, 0x11, 0x12], true),          // lt_oq -> [rdx]
                (&[0xc5, 0xf8, 0xc2, 0xd1, 0x12, 0xc5, 0xf8, 0x11, 0x52, 0x10], false),   // le_oq -> +16
                (&[0xc5, 0xf8, 0xc2, 0xd1, 0x1d, 0xc5, 0xf8, 0x11, 0x52, 0x20], false),   // ge_oq -> +32
                (&[0xc5, 0xf8, 0xc2, 0xd1, 0x1e, 0xc5, 0xf8, 0x11, 0x52, 0x30], false),   // gt_oq -> +48
                (&[0xc5, 0xf8, 0xc2, 0x59, 0x10, 0x11, 0xc5, 0xf8, 0x11, 0x5a, 0x40], true), // lt_oq xmm3, xmm0, [rcx+16] -> +64
                (&[0xc5, 0xf9, 0xc2, 0xe1, 0x11, 0xc5, 0xf9, 0x11, 0x62, 0x50], false),   // vcmppd lt_oq -> +80
                // vphaddd xmm5, xmm0, xmm1 -> +96 (the test process's emulator has no path for it:
                // translated only)
                (&[0xc4, 0xe2, 0x79, 0x02, 0xe9, 0xc5, 0xf8, 0x11, 0x6a, 0x60], false),
                (&[0xc3], true),
            ];
            parts.into_iter().filter(|p| p.1 || !emulated).flat_map(|p| p.0.to_vec()).collect()
        };
        for bytes in [&[0xc5, 0xf8, 0xc2, 0xd1, 0x11][..], &[0xc4, 0xe2, 0x79, 0x02, 0xe9], &[0xc4, 0x41, 0x70, 0xc2, 0xce, 0x11]] {
            assert!(vex::decode(bytes).is_some_and(|v| v.len == bytes.len()), "{bytes:02x?} admitted");
        }
        let f32s = |b: &[u8]| -> Vec<f32> { b.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect() };
        let u32s = |b: &[u8]| -> Vec<u32> { b.chunks(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect() };
        let u64s = |b: &[u8]| -> Vec<u64> { b.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect() };
        let qnan = f32::NAN;
        let snan = f32::from_bits(0x7fa0_0000);
        let cases: [([f32; 4], [f32; 4], bool); 4] = [
            ([1.0, 2.0, 3.0, -0.0], [2.0, 2.0, 1.0, 0.0], false),
            ([qnan, 1.0, f32::INFINITY, -5.0], [1.0, qnan, f32::INFINITY, f32::NEG_INFINITY], false),
            ([1e-40, -1e-40, f32::MIN_POSITIVE, 7.0], [0.0, 1e-40, f32::MIN_POSITIVE, qnan], false),
            ([snan, 1.0, 2.0, 3.0], [1.0, 2.0, 2.0, 1.0], true),
        ];
        for translated in [false, true] {
            if translated && !ready() { return; }
            TEST_FUNCTIONS.with(|on| on.set(translated));
            let code = all(!translated);
            let fake = with_function(if translated { "cmpq_translated.exe" } else { "cmpq_emulated.exe" }, &code, &[0x01, 0x00, 0x00, 0x00]);
            let f: extern "win64" fn(*const u8, *mut u8) = unsafe { std::mem::transmute(fake.entry()) };
            for _round in 0..2 {
                for (case, (x, y, signalling)) in cases.iter().enumerate() {
                    let mut input = Vec::new();
                    for v in x.iter().chain(y) { input.extend_from_slice(&v.to_le_bytes()); }
                    let mut out = vec![0u8; 112];
                    let saved = unsafe { _mm_getcsr() };
                    unsafe { _mm_setcsr(0x1f80) };
                    f(input.as_ptr(), out.as_mut_ptr());
                    let csr = unsafe { _mm_getcsr() };
                    unsafe { _mm_setcsr(saved) };
                    let (a, b) = (f32s(&input[..16]), f32s(&input[16..32]));
                    let mask = |r: &dyn Fn(f32, f32) -> bool| -> Vec<u32> { (0..4).map(|i| if r(a[i], b[i]) { u32::MAX } else { 0 }).collect() };
                    // Rust's comparisons are false for unordered operands, as the _OQ predicates
                    assert_eq!(u32s(&out[0..16]), mask(&|p, q| p < q), "lt_oq translated {translated} case {case}");
                    if translated {
                        assert_eq!(u32s(&out[16..32]), mask(&|p, q| p <= q), "le_oq case {case}");
                        assert_eq!(u32s(&out[32..48]), mask(&|p, q| p >= q), "ge_oq case {case}");
                        assert_eq!(u32s(&out[48..64]), mask(&|p, q| p > q), "gt_oq case {case}");
                    }
                    assert_eq!(u32s(&out[64..80]), mask(&|p, q| p < q), "lt_oq memory translated {translated} case {case}");
                    let (da, db) = (u64s(&input[..16]), u64s(&input[16..32]));
                    let lt_pd: Vec<u64> = (0..2).map(|i| if f64::from_bits(da[i]) < f64::from_bits(db[i]) { u64::MAX } else { 0 }).collect();
                    if translated {
                        assert_eq!(u64s(&out[80..96]), lt_pd, "vcmppd lt_oq case {case}");
                    }
                    let (ia, ib) = (u32s(&input[..16]), u32s(&input[16..32]));
                    let hadd = vec![ia[0].wrapping_add(ia[1]), ia[2].wrapping_add(ia[3]), ib[0].wrapping_add(ib[1]), ib[2].wrapping_add(ib[3])];
                    if translated {
                        assert_eq!(u32s(&out[96..112]), hadd, "vphaddd case {case}");
                    }
                    // vcmppd reads the same bits as doubles: an SNaN float's bits are not an SNaN
                    // double here (case 3's high dword 0x3f800000 / low 0x7fa00000 make an
                    // ordinary double), so IE comes from the float compares alone
                    assert_eq!(csr & 1 != 0, *signalling, "IE translated {translated} case {case}: mxcsr {csr:#x}");
                }
            }
            TEST_FUNCTIONS.with(|on| on.set(false));
        }
    }

    /// The quiet ordered compares on VEX.256 (the title's vcmplt_oqps ymm1, ymm1, ymm2 at
    /// +0x429babe): each half as the VEX.128 form, against plain comparisons; IE only for an SNaN.
    #[test]
    fn quiet_ordered_compares_on_ymm_match_plain_comparisons() {
        use std::arch::x86_64::{_mm_getcsr, _mm_setcsr};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if !ready() { return; }
        let code: Vec<u8> = [
            &[0xc5, 0xfc, 0x10, 0x01][..],                  // vmovups ymm0, [rcx]      (a)
            &[0xc5, 0xfc, 0x10, 0x49, 0x20],                // vmovups ymm1, [rcx+32]   (b)
            &[0xc5, 0xfc, 0xc2, 0xd1, 0x11],                // vcmplt_oqps ymm2, ymm0, ymm1
            &[0xc5, 0xfc, 0x11, 0x12],                      //   -> [rdx]
            &[0xc5, 0xfc, 0xc2, 0xd9, 0x1d],                // vcmpge_oqps ymm3, ymm0, ymm1
            &[0xc5, 0xfc, 0x11, 0x5a, 0x20],                //   -> +32
            &[0xc5, 0xfc, 0xc2, 0x61, 0x20, 0x1e],          // vcmpgt_oqps ymm4, ymm0, [rcx+32]
            &[0xc5, 0xfc, 0x11, 0x62, 0x40],                //   -> +64
            &[0xc5, 0xfd, 0xc2, 0xe9, 0x12],                // vcmple_oqpd ymm5, ymm0, ymm1
            &[0xc5, 0xfc, 0x11, 0x6a, 0x60],                //   -> +96
            &[0xc5, 0xf4, 0xc2, 0xc8, 0x11],                // vcmplt_oqps ymm1, ymm1, ymm0 (dst = src1)
            &[0xc5, 0xfc, 0x11, 0x8a, 0x80, 0, 0, 0],       //   -> +128
            &[0xc5, 0xf8, 0x77, 0xc3],
        ].concat();
        for bytes in [&[0xc5u8, 0xfc, 0xc2, 0xd1, 0x11][..], &[0xc5, 0xfc, 0xc2, 0xd9, 0x1d], &[0xc5, 0xfc, 0xc2, 0x61, 0x20, 0x1e],
                      &[0xc5, 0xfd, 0xc2, 0xe9, 0x12], &[0xc5, 0xf4, 0xc2, 0xc8, 0x11]] {
            assert!(vex::decode(bytes).is_some_and(|v| v.l && v.len == bytes.len()), "{bytes:02x?} is lowered");
        }
        TEST_FUNCTIONS.with(|on| on.set(true));
        let fake = with_function("cmpq_ymm.exe", &code, &[0x01, 0x00, 0x00, 0x00]);
        let f: extern "win64" fn(*const f32, *mut u32) = unsafe { std::mem::transmute(fake.entry()) };
        let (qnan, snan) = (f32::NAN, f32::from_bits(0x7fa0_0000));
        let cases: [([f32; 8], [f32; 8], bool); 3] = [
            ([1.0, 2.0, 3.0, -0.0, 5.0, -6.0, 7.0, 0.0], [2.0, 2.0, 1.0, 0.0, 5.0, -7.0, 8.0, -0.0], false),
            ([qnan, 1.0, f32::INFINITY, -5.0, 1e-40, 3.0, qnan, -1.0], [1.0, qnan, f32::INFINITY, f32::NEG_INFINITY, 0.0, qnan, qnan, -2.0], false),
            ([1.0, 2.0, 3.0, 4.0, snan, 1.0, 2.0, 3.0], [1.0, 2.0, 2.0, 1.0, 1.0, 1.0, 3.0, 2.0], true),
        ];
        for call in 0..2 {
            if call == 1 {
                let native = functions().read().unwrap()[&fake.entry()];
                unsafe { patch_entry(fake.entry(), native).unwrap() };
            }
            for (case, (x, y, signalling)) in cases.iter().enumerate() {
                let input: Vec<f32> = x.iter().chain(y).copied().collect();
                let mut out = [0u32; 40];
                let entered = counts().0;
                let saved = unsafe { _mm_getcsr() };
                unsafe { _mm_setcsr(0x1f80) };
                f(input.as_ptr(), out.as_mut_ptr());
                let csr = unsafe { _mm_getcsr() };
                unsafe { _mm_setcsr(saved) };
                if call == 1 {
                    assert_eq!(counts().0, entered, "case {case}: ran translated");
                }
                let mask = |r: &dyn Fn(f32, f32) -> bool| -> Vec<u32> { (0..8).map(|i| if r(x[i], y[i]) { u32::MAX } else { 0 }).collect() };
                assert_eq!(out[0..8], mask(&|p, q| p < q)[..], "lt_oq call {call} case {case}");
                assert_eq!(out[8..16], mask(&|p, q| p >= q)[..], "ge_oq call {call} case {case}");
                assert_eq!(out[16..24], mask(&|p, q| p > q)[..], "gt_oq memory call {call} case {case}");
                let d = |v: &[f32; 8], i: usize| f64::from_bits(u64::from(v[2 * i].to_bits()) | u64::from(v[2 * i + 1].to_bits()) << 32);
                let le_pd: Vec<u32> = (0..4).flat_map(|i| { let m = if d(x, i) <= d(y, i) { u32::MAX } else { 0 }; [m, m] }).collect();
                assert_eq!(out[24..32], le_pd[..], "le_oq pd call {call} case {case}");
                assert_eq!(out[32..40], mask(&|p, q| q < p)[..], "lt_oq ymm1, ymm1, ymm0 call {call} case {case}");
                // the doubles made of these floats hold no SNaN: IE from the float compares alone
                assert_eq!(csr & 1 != 0, *signalling, "IE call {call} case {case}: {csr:#x}");
            }
        }
        TEST_FUNCTIONS.with(|on| on.set(false));
    }

    /// A leaf's entry (its first seed, a call target) is patchable under a function entry's
    /// rules; a seed whose five bytes hold a branch target, or a trapping instruction shorter than
    /// five bytes, is not.
    #[test]
    fn a_leafs_first_seed_is_patchable_under_the_entry_rules() {
        let begin = 0x1_4000_0000usize;
        // movzx eax, word [r8+2] (5 bytes); vpcmpeqd xmm3, xmm3, xmm3; ret
        let code = [0x41, 0x0f, 0xb7, 0x40, 0x02, 0xc5, 0xe1, 0x76, 0xdb, 0xc3];
        let plan = plan_code(&code, begin, begin + code.len(), 0, &[begin], Mode::Leaf).unwrap();
        assert!(plan.patchable);
        // the same, seeded at the vpcmpeqd (4 bytes, trapping): not patchable
        let plan = plan_code(&code, begin, begin + code.len(), 0, &[begin + 5], Mode::Leaf).unwrap();
        assert!(!plan.patchable);
        // xor eax, eax; test ecx, ecx; jz +0 (to +6); vaddss; ret: +4 and +6 are inside / a target
        let code = [0x31, 0xc0, 0x85, 0xc9, 0x74, 0x00, 0xc5, 0xfa, 0x58, 0xc1, 0xc3];
        let plan = plan_code(&code, begin, begin + code.len(), 0, &[begin], Mode::Leaf).unwrap();
        assert!(plan.items.iter().any(|it| it.guest == begin + 6));
        // the jz at +4 targets +6: outside the first five bytes, so this entry is patchable
        assert!(plan.patchable);
        // a jump back to +2 (inside the five bytes): not patchable
        let code = [0x31, 0xc0, 0x85, 0xc9, 0x75, 0xfc, 0xc5, 0xfa, 0x58, 0xc1, 0xc3];
        let plan = plan_code(&code, begin, begin + code.len(), 0, &[begin], Mode::Leaf).unwrap();
        assert!(!plan.patchable);
        // fragments: never
        let plan = plan_code(&code, begin, begin + code.len(), 0, &[begin], Mode::Fragment).unwrap();
        assert!(!plan.patchable);
        // a trap site inside leaf code (the title's +0x4d9d9c3 shape): sub rdx, rax;
        // andn rax, r8, rdx (5 bytes); add rax, r11; ret, seeded at the andn: patchable
        let code = [0x48, 0x29, 0xc2, 0xc4, 0xe2, 0xb8, 0xf2, 0xc2, 0x4c, 0x01, 0xd8, 0xc3];
        let plan = plan_code(&code, begin, begin + code.len(), 0, &[begin + 3], Mode::Leaf).unwrap();
        assert!(plan.patchable, "a 5-byte trap site is an entry");
        // ... unless the code after it loops back into its five bytes' successor (+8 is past
        // them: still patchable) or into them (+4: not)
        let code = [0x48, 0x29, 0xc2, 0xc4, 0xe2, 0xb8, 0xf2, 0xc2, 0x4c, 0x01, 0xd8, 0x75, 0xfb, 0xc3];
        let plan = plan_code(&code, begin, begin + code.len(), 0, &[begin + 3], Mode::Leaf).unwrap();
        assert!(plan.patchable, "a loop back to +8");
        let code = [0x48, 0x29, 0xc2, 0xc4, 0xe2, 0xb8, 0xf2, 0xc2, 0x4c, 0x01, 0xd8, 0x75, 0xf7, 0xc3];
        assert!(plan_code(&code, begin, begin + code.len(), 0, &[begin + 3], Mode::Leaf).map_or(true, |p| !p.patchable), "a jump into the andn");
    }

    /// vcvtps2ph lowered in translations against the emulator (the registry's separately
    /// compiled code) on edge and random floats, for the title's imm 3 and 4 and imm 0, under
    /// MXCSR 0x1f80, with DAZ, with FTZ, and RC toward zero (imm 4 then shows #UD and the
    /// emulator runs it): every result and MXCSR alike. Plus hand-computed binary16 values.
    #[test]
    fn vcvtps2ph_lowered_matches_the_emulator_in_value_and_flags() {
        use std::arch::x86_64::{_mm_getcsr, _mm_setcsr};
        let _serial = SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        if std::is_x86_feature_detected!("f16c") { return; }
        crate::eh::install_illegal_instruction_last();
        unsafe { std::env::set_var("XCL_WESTMERE_REGISTRY_DIR", "C:/IntelSDE/Codex-Westmere/registry-v7c") };
        crate::eh::westmere_initialize();
        if crate::eh::westmere_review_registry().is_none() {
            eprintln!("SKIPPED: no registry at C:/IntelSDE/Codex-Westmere/registry-v7c");
            return;
        }
        for bytes in [&[0xc4, 0xe3, 0x79, 0x1d, 0xc1, 0x03][..], &[0xc4, 0xc3, 0x79, 0x1d, 0xc1, 0x03], &[0xc4, 0xe3, 0x79, 0x1d, 0xc9, 0x04]] {
            assert!(vex::decode(bytes).is_some_and(|v| v.len == bytes.len()), "{bytes:02x?} admitted");
        }
        // vcvtps2ph xmm1, xmm0, imm: vmovups xmm0, [rcx]; vcvtps2ph; vmovups [rdx], xmm1; ret
        let program = |imm: u8| -> Vec<u8> {
            [&[0xc5, 0xf8, 0x10, 0x01][..], &[0xc4, 0xe3, 0x79, 0x1d, 0xc1, imm], &[0xc5, 0xf8, 0x11, 0x0a], &[0xc3]].concat()
        };
        let mut inputs: Vec<u32> = [0.0f32, -0.0, 1.0, -1.0, 65504.0, 65505.0, 65519.0, 65520.0, -65520.0, 65535.0, 65536.0, 1e10, -1e10,
            f32::INFINITY, f32::NEG_INFINITY, 6.1035156e-5, 6.1035152e-5, -6.1035152e-5, 5.9604645e-8, 2.9802322e-8, 4.4703484e-8,
            8.940697e-8, -8.940697e-8, 1e-8, 1e-40, -1e-40, f32::MIN_POSITIVE, 1.0009766, 1.0004883, 1.0014648, 0.1, -0.1, 3.14159,
            -2.71828, 1.5e-5, -1.5e-5, 2048.5, 4097.0, f32::MAX, f32::MIN]
            .iter().map(|v| v.to_bits()).collect();
        inputs.extend([0x7fc0_0000, 0xffc1_2345, 0x7f80_0001, 0x7fa0_1234, 0xff81_0000, 0x0000_0001, 0x807f_ffff, 0x3880_0000, 0x387f_ffff, 0x3380_0000, 0x3300_0000, 0x3300_0001]);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..400 {
            seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
            // bias exponents toward the half range now and then
            let r = seed as u32;
            inputs.push(if seed & 0x100_0000_0000 != 0 { (r & 0x807f_ffff) | ((100 + (seed >> 40) as u32 % 50) << 23) } else { r });
        }
        while inputs.len() % 4 != 0 { inputs.push(0); }
        let run = |inputs: &[u32], translated: bool, imm: u8, csr: u32| -> Vec<(u64, u32)> {
            TEST_FUNCTIONS.with(|on| on.set(translated));
            crate::eh::TEST_FRONT.with(|on| on.set(translated));
            let fake = with_function(&format!("cvtps2ph_{imm}_{csr:x}_{}.exe", if translated { "t" } else { "e" }), &program(imm), &[0x01, 0x00, 0x00, 0x00]);
            let f: extern "win64" fn(*const u32, *mut u64) = unsafe { std::mem::transmute(fake.entry()) };
            let mut out = Vec::new();
            for chunk in inputs.chunks(4) {
                let mut r = [0u64; 2];
                let saved = unsafe { _mm_getcsr() };
                unsafe { _mm_setcsr(csr) };
                f(chunk.as_ptr(), r.as_mut_ptr());
                let after = unsafe { _mm_getcsr() };
                unsafe { _mm_setcsr(saved) };
                assert_eq!(r[1], 0, "upper qword zero");
                out.push((r[0], after));
            }
            TEST_FUNCTIONS.with(|on| on.set(false));
            crate::eh::TEST_FRONT.with(|on| on.set(false));
            out
        };
        if !ready() { return; }
        for imm in [3u8, 4, 0] {
            for csr in [0x1f80u32, 0x1fc0, 0x9f80, 0x7f80] {
                let emulated = run(&inputs, false, imm, csr);
                let before = RESUMES.load(Ordering::SeqCst);
                let translated = run(&inputs, true, imm, csr);
                // lowered: no #UD shown and emulated in the translation (each would resume it);
                // imm 4 under RC toward zero: every call goes to the emulator
                let shown = RESUMES.load(Ordering::SeqCst) - before;
                if imm == 4 && csr == 0x7f80 {
                    assert!(shown >= inputs.len() / 4 - 1, "imm 4, RC toward zero: shown {shown}");
                } else {
                    assert_eq!(shown, 0, "imm {imm} mxcsr {csr:#x}: lowered, not shown");
                }
                for (i, (e, t)) in emulated.iter().zip(&translated).enumerate() {
                    assert_eq!(t, e, "imm {imm} mxcsr {csr:#x} inputs {:08x?} (translated, emulated)", &inputs[4 * i..4 * i + 4]);
                }
            }
        }
        // The title's VEX.256 forms, eight floats a call: vcvtps2ph xmm4, ymm4, 3 (+0x16f0352; the
        // destination is the source, its upper half zeroed) and vcvtps2ph [rcx+rsi], ymm0, 3
        // (+0x55c8799; RSI kept in R10), emulated and translated alike, results and MXCSR.
        let ymm_reg: Vec<u8> = [&[0xc5, 0xfc, 0x10, 0x21][..], &[0xc4, 0xe3, 0x7d, 0x1d, 0xe4, 0x03], &[0xc5, 0xfc, 0x11, 0x22], &[0xc5, 0xf8, 0x77], &[0xc3]].concat();
        let ymm_mem: Vec<u8> = [&[0xc5, 0xfc, 0x10, 0x01][..], &[0x49, 0x89, 0xf2], &[0x31, 0xf6], &[0x48, 0x89, 0xd1],
            &[0xc4, 0xe3, 0x7d, 0x1d, 0x04, 0x31, 0x03], &[0x4c, 0x89, 0xd6], &[0xc5, 0xf8, 0x77], &[0xc3]].concat();
        for (name, code, words) in [("ymm_reg", &ymm_reg, 16usize), ("ymm_mem", &ymm_mem, 8)] {
            let go = |translated: bool, csr: u32| -> Vec<([u16; 16], u32)> {
                TEST_FUNCTIONS.with(|on| on.set(translated));
                crate::eh::TEST_FRONT.with(|on| on.set(translated));
                let fake = with_function(&format!("cvtps2ph_{name}_{csr:x}_{translated}.exe"), code, &[0x01, 0x00, 0x00, 0x00]);
                let f: extern "win64" fn(*const u32, *mut u16) = unsafe { std::mem::transmute(fake.entry()) };
                let mut out = Vec::new();
                for chunk in inputs.chunks(8).filter(|c| c.len() == 8) {
                    let mut r = [0x5a5au16; 16];
                    let saved = unsafe { _mm_getcsr() };
                    unsafe { _mm_setcsr(csr) };
                    f(chunk.as_ptr(), r.as_mut_ptr());
                    let after = unsafe { _mm_getcsr() };
                    unsafe { _mm_setcsr(saved) };
                    if words == 8 {
                        assert!(r[8..].iter().all(|&w| w == 0x5a5a), "{name}: 16 bytes stored, no more");
                    } else {
                        assert!(r[8..].iter().all(|&w| w == 0), "{name}: the destination's upper half zero");
                    }
                    out.push((r, after));
                }
                TEST_FUNCTIONS.with(|on| on.set(false));
                crate::eh::TEST_FRONT.with(|on| on.set(false));
                out
            };
            for csr in [0x1f80u32, 0x1fc0, 0x9f80] {
                let e = go(false, csr);
                let before = RESUMES.load(Ordering::SeqCst);
                let t = go(true, csr);
                assert_eq!(RESUMES.load(Ordering::SeqCst) - before, 0, "{name}: lowered, not shown");
                for (i, (e, t)) in e.iter().zip(&t).enumerate() {
                    assert_eq!(t, e, "{name} mxcsr {csr:#x} inputs {:08x?}", &inputs[8 * i..8 * i + 8]);
                }
            }
        }
        // Hand-computed (IEEE 754 binary16): 1.0 = 0x3c00, 65504 = 0x7bff, 65520 -> 0x7c00 to
        // nearest even and 0x7bff toward zero, 2^-14 = 0x0400, 2^-24 = 0x0001, 2^-25 -> 0 (tie to
        // even) or 0 toward zero, 3 * 2^-26 -> 0x0001 to nearest, quiet NaN 0x7fc00000 -> 0x7e00.
        let words = |q: u64| -> [u16; 4] { [q as u16, (q >> 16) as u16, (q >> 32) as u16, (q >> 48) as u16] };
        let known: Vec<u32> = [1.0f32, 65504.0, 65520.0, 6.1035156e-5, 5.9604645e-8, 2.9802322e-8, 4.4703484e-8, f32::NAN].iter().map(|v| v.to_bits()).collect();
        let near = run(&known, true, 0, 0x1f80);
        let zero = run(&known, true, 3, 0x1f80);
        assert_eq!(words(near[0].0), [0x3c00, 0x7bff, 0x7c00, 0x0400]);
        assert_eq!(words(zero[0].0), [0x3c00, 0x7bff, 0x7bff, 0x0400]);
        assert_eq!(words(near[1].0), [0x0001, 0x0000, 0x0001, 0x7e00]);
        assert_eq!(near[0].1 & 0x3f, 0x28, "65520 to nearest: overflow and precision only");
        assert_eq!(zero[1].1 & 0x3f, 0x30, "2^-25 and 3 * 2^-26 toward zero: underflow and precision");
    }

    #[test]
    fn leaf_plans_start_at_their_seeds_and_leave_stack_writes_and_calls_to_the_guest() {
        // [junk byte] push rbx; vaddss xmm0, xmm0, xmm1; call +0; pop rbx; ret
        let code = [0x0f, 0x53, 0xc5, 0xfa, 0x58, 0xc1, 0xe8, 0, 0, 0, 0, 0x5b, 0xc3];
        let plan = plan_code(&code, 0x1000, 0x1000 + code.len(), 0, &[0x1002], Mode::Leaf).unwrap();
        let kinds: Vec<(usize, bool)> = plan.items.iter().map(|i| (i.guest, matches!(i.kind, F::Vex(_)))).collect();
        // the vaddss only: the call at +6 is an exit, and nothing before the seed is decoded
        assert_eq!(kinds, vec![(0x1002, true)]);
        assert!(!plan.patchable);
        // a ret is kept
        let code = [0xc5, 0xfa, 0x58, 0xc1, 0xc3];
        let plan = plan_code(&code, 0x1000, 0x1000 + code.len(), 0, &[0x1000], Mode::Leaf).unwrap();
        assert_eq!(plan.items.len(), 2);
        // the range: between the neighbouring functions, at most 4 KiB from the trap
        let table = [[0x1000, 0x1100, 0], [0x1200, 0x1300, 0], [0x9000, 0x9100, 0]];
        assert_eq!(leaf_range(&table, 0x1150), (0x1100, 0x1200));
        assert_eq!(leaf_range(&table, 0x5000), (0x4000, 0x6000));
        assert_eq!(leaf_range(&[], 0x800), (0, 0x1800));
    }

    #[test]
    fn entries_are_not_patched_while_a_thread_is_inside_their_first_five_bytes() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE};
        use windows_sys::Win32::System::Threading::{CreateThread, WaitForSingleObject};
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(page, 0);
            register_test_arena(0x1000, page, 0x1000);
            // entry A at +0: nop; nop; jmp $ (a thread spins at A+2); entry B at +0x100: ret
            std::ptr::copy_nonoverlapping([0x90u8, 0x90, 0xeb, 0xfe].as_ptr(), page as *mut u8, 4);
            *((page + 0x100) as *mut u8) = 0xc3;
            let start: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32 = std::mem::transmute(page + 2);
            let t = CreateThread(std::ptr::null(), 0, Some(start), std::ptr::null(), 0, std::ptr::null_mut());
            assert!(!t.is_null());
            std::thread::sleep(std::time::Duration::from_millis(50));
            let jmp = [0xe9, 0x10, 0, 0, 0];
            let skipped = patch_entries_stopped(&[(page, jmp), (page + 0x100, jmp)], &std::collections::HashSet::new());
            assert_eq!(skipped, 1);
            assert_eq!(std::slice::from_raw_parts(page as *const u8, 4), &[0x90, 0x90, 0xeb, 0xfe]);
            assert_eq!(std::slice::from_raw_parts((page + 0x100) as *const u8, 5), &jmp);
            // let the spinning thread return
            std::ptr::write_volatile((page + 2) as *mut u8, 0xc3);
            assert_eq!(WaitForSingleObject(t, 5000), 0);
            windows_sys::Win32::Foundation::CloseHandle(t);
            unregister_test_arena(page);
            VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn translation_targets_must_lie_in_a_live_executable_arena() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE};
        let page = unsafe { VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize };
        assert_ne!(page, 0);
        assert!(!translation_target_ok(page + 0x10), "not in any arena");
        assert!(!translation_target_ok(0x129_4537b7), "below the title's image");
        register_test_arena(0x1000, page, 0x1000);
        assert!(translation_target_ok(page + 0x10), "inside the live arena");
        assert!(!translation_target_ok(page + 0x1000), "past what is allocated");
        assert!(encode_near_branch(page, 0xe9, 0x129_4537b7).is_none(), "encoding refuses a target outside every arena");
        let jump = encode_near_branch(page, 0xe9, page + 0x10).unwrap();
        assert!(near_branch_target_ok(page, &jump), "the encoded rel32 decodes back into the live arena");
        assert_eq!(near_branch_target(page, &jump), Some(page + 0x10));
        unsafe {
            assert!(patch_entry(page, 0x129_4537b7).is_none(), "an entry patch refuses an invalid target");
            assert!(patch_entry(page, page + 0x10).is_some());
        }
        // the write is only after the check: the earlier refused calls left the entry untouched
        assert_eq!(unsafe { std::slice::from_raw_parts(page as *const u8, 5) }, &jump);
        unregister_test_arena(page);
        assert!(!translation_target_ok(page + 0x10), "the arena is gone");
        assert!(!near_branch_target_ok(page, &jump), "an encoded rel32 is re-validated when installed");
        unsafe { VirtualFree(page as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn entry_patches_skip_aimed_entries_and_non_arena_targets() {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE};
        unsafe {
            let page = VirtualAlloc(std::ptr::null(), 0x1000, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
            assert_ne!(page, 0);
            register_test_arena(0x1000, page, 0x1000);
            let good = encode_near_branch(page + 0x200, 0xe9, page + 0x10).unwrap();
            let bad = [0xe9, 0x50, 0x46, 0xf2, 0xf1]; // decodes far below every arena
            let mut aimed = std::collections::HashSet::new();
            aimed.insert(page);
            let skipped = patch_entries_stopped(&[(page, good), (page + 0x200, good), (page + 0x300, bad)], &aimed);
            assert_eq!(skipped, 2);
            assert_eq!(std::slice::from_raw_parts(page as *const u8, 5), &[0; 5], "an aimed entry is left alone");
            assert_eq!(std::slice::from_raw_parts((page + 0x200) as *const u8, 5), &good, "a valid entry is patched");
            assert_eq!(std::slice::from_raw_parts((page + 0x300) as *const u8, 5), &[0; 5], "a bad target is left alone");
            unregister_test_arena(page);
            VirtualFree(page as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn function_plans_copy_stack_moves_exit_at_what_they_cannot_translate_and_keep_entries_others_aim_into() {
        // push rbx; vaddss; push rax (RSP moved in the body); pop rax; pop rbx; ret: all copied
        let code = [0x53, 0xc5, 0xfa, 0x58, 0xc1, 0x50, 0x58, 0x5b, 0xc3];
        assert_eq!(plan_function(&code, 0x1000, 0x1000 + code.len(), 1, &[]).unwrap().items.len(), 6);
        // the same with the epilogue only: accepted; the entry is not patchable: the vaddss at +1
        // traps in the guest, and a thread in its dispatch may go on at it, inside the jmp
        let code = [0x53, 0xc5, 0xfa, 0x58, 0xc1, 0x5b, 0xc3];
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 1, &[]).unwrap();
        assert_eq!(plan.items.len(), 4);
        assert!(!plan.patchable);
        // title +0x43a42e0 (sessions 65, 66): push rax; vstmxcsr [rsp+4] (copied: emulated from the
        // guest's bytes at +1, which a jmp would overwrite); ...; vldmxcsr [rsp]; pop rax; ret
        let code = [0x50, 0xc5, 0xf8, 0xae, 0x5c, 0x24, 0x04, 0xb8, 0x00, 0x89, 0x00, 0x00, 0x0b, 0x44, 0x24, 0x04,
            0x89, 0x04, 0x24, 0xc5, 0xf8, 0xae, 0x14, 0x24, 0x58, 0xc3];
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 1, &[]).unwrap();
        assert!(!plan.patchable);
        // push rax; movbe eax, [rcx] (MOVBE: none on Westmere); pop rcx; ret: not patchable
        let code = [0x50, 0x0f, 0x38, 0xf0, 0x01, 0x59, 0xc3];
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 1, &[]).unwrap();
        assert!(!plan.patchable);
        // title +0x4df8330 (S87): movsxd rax, edx; vmovss xmm0, [rcx+rax*4+0x62e0] (+3, ends at
        // +12); …: not patchable
        let code = [0x48, 0x63, 0xc2, 0xc5, 0xfa, 0x10, 0x84, 0x81, 0xe0, 0x62, 0x00, 0x00, 0xc3];
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 0, &[]).unwrap();
        assert!(!plan.patchable);
        // vaddss at the entry (4 bytes) would go on at +4, inside the jmp: not patchable
        let code = [0xc5, 0xfa, 0x58, 0xc1, 0x53, 0x5b, 0xc3];
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 0, &[]).unwrap();
        assert!(!plan.patchable, "a 4-byte trap at the entry");
        // at preload (no thread in a dispatch): registers-only VEX with no fault point in the
        // five bytes is patchable; one with a memory operand or an MXCSR gate (FMA) is not
        AT_LOAD.with(|l| l.set(true));
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 0, &[]).unwrap();
        assert!(plan.patchable, "vaddss xmm0, xmm0, xmm1 at the entry, at load");
        // vxorps xmm0, xmm0, xmm0; vmovaps xmm1, xmm2; ret
        let code = [0xc5, 0xf8, 0x57, 0xc0, 0xc5, 0xf8, 0x28, 0xca, 0xc3];
        assert!(plan_function(&code, 0x1000, 0x1000 + code.len(), 0, &[]).unwrap().patchable, "two at load");
        // mov eax, ecx; vmovss xmm0, [rcx] (memory): not even at load
        let code = [0x89, 0xc8, 0xc5, 0xfa, 0x10, 0x01, 0xc3];
        assert!(!plan_function(&code, 0x1000, 0x1000 + code.len(), 0, &[]).unwrap().patchable, "a memory operand");
        // push rbx; vfmadd231ss xmm0, xmm1, xmm2 (MXCSR gate: #UD at the guest instruction, at +1):
        // not at load
        let code = [0x53, 0xc4, 0xe2, 0x71, 0xb9, 0xc2, 0x5b, 0xc3];
        let fma = plan_function(&code, 0x1000, 0x1000 + code.len(), 1, &[]).unwrap();
        assert!(fma.items.iter().any(|it| matches!(it.kind, F::Vex(_))) && !fma.patchable, "an FMA's gate");
        // sub rsp, 0x38; vmovaps [rsp+0x20], xmm8 (prologue store, at +4); add rsp, 0x38; ret:
        // the stack at or above RSP, patchable at load
        let code = [0x48, 0x83, 0xec, 0x38, 0xc5, 0x78, 0x29, 0x44, 0x24, 0x20, 0x48, 0x83, 0xc4, 0x38, 0xc3];
        assert!(plan_function(&code, 0x1000, 0x1000 + code.len(), 10, &[]).unwrap().patchable, "a prologue's stack store");
        // RIP-relative loads at the entry: from a read-only static, aligned (patchable); misaligned
        // for vmovaps, from writable memory, or a store (not)
        #[repr(C, align(32))]
        struct Constants([u8; 96]);
        static READ_ONLY: Constants = Constants([7; 96]);
        static WRITABLE: std::sync::Mutex<[u8; 96]> = std::sync::Mutex::new([0; 96]);
        let rip_plan = |op: &[u8], target: usize| {
            // mov eax, ecx; <op> [rip+0x100] (8 bytes, at +2: inside the five); mov rax, rcx; ret
            let code: Vec<u8> = [&[0x89, 0xc8][..], op, &[0x05, 0x00, 0x01, 0x00, 0x00][..], &[0x48, 0x89, 0xc8, 0xc3]].concat();
            let begin = target - 0x10a;
            plan_function(&code, begin, begin + code.len(), 0, &[]).unwrap().patchable
        };
        let constants = READ_ONLY.0.as_ptr() as usize;
        assert!(readonly_mapped(constants, 32));
        assert!(rip_plan(&[0xc5, 0xf8, 0x28], constants), "vmovaps xmm0, [rip+…]: the image's constants");
        assert!(!rip_plan(&[0xc5, 0xf8, 0x28], constants + 4), "vmovaps misaligned");
        assert!(rip_plan(&[0xc5, 0xf8, 0x10], constants + 4), "vmovups: no alignment needed");
        assert!(!rip_plan(&[0xc5, 0xf8, 0x11], constants), "a store");
        let writable = WRITABLE.lock().unwrap().as_ptr() as usize & !31;
        assert!(!rip_plan(&[0xc5, 0xf8, 0x10], writable + 32), "writable memory");
        AT_LOAD.with(|l| l.set(false));
        assert!(!rip_plan(&[0xc5, 0xf8, 0x28], constants), "not after load");
        assert!(!plan_function(&code, 0x1000, 0x1000 + code.len(), 10, &[]).unwrap().patchable, "a prologue's stack store after load");
        assert!(!plan_function(&[0xc5, 0xf8, 0x57, 0xc0, 0x53, 0x5b, 0xc3], 0x1000, 0x1007, 0, &[]).unwrap().patchable, "not after load");
        // a 5-byte VEX instruction at the entry resumes past the jmp: patchable
        // vaddss xmm0, xmm0, [rsp+8] (c5 fa 58 44 24 08); ret
        let code = [0xc5, 0xfa, 0x58, 0x44, 0x24, 0x08, 0xc3];
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 0, &[]).unwrap();
        assert!(plan.patchable);
        // mov eax, 1 (5 bytes); push rbx: no trapping instruction in the five bytes: patchable
        let code = [0xb8, 1, 0, 0, 0, 0x53, 0xc5, 0xfa, 0x58, 0xc1, 0x5b, 0xc3];
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 6, &[]).unwrap();
        assert!(plan.patchable);
        // a loop back to the second instruction (inside the first five bytes): not patchable
        // push rbx; vaddss; dec ecx; jnz -6 (to 0x1001); pop rbx; ret
        let code = [0x53, 0xc5, 0xfa, 0x58, 0xc1, 0xff, 0xc9, 0x75, 0xf8, 0x5b, 0xc3];
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 1, &[]).unwrap();
        assert!(!plan.patchable);
        // push rbx; LOOP (an exit at entry+1, inside the five bytes a jmp would cover); ret:
        // the entry must not be patched
        let code = [0x53, 0xe2, 0xfe, 0x5b, 0xc5, 0xfa, 0x58, 0xc1, 0xc3];
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 1, &[]).unwrap();
        assert!(!plan.patchable);
        // LOOP is not translated: an exit (the instruction before it falls through to the guest)
        let code = [0xc5, 0xfa, 0x58, 0xc1, 0xe2, 0xfa, 0xc3];
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 0, &[]).unwrap();
        assert_eq!(plan.items.iter().map(|i| i.guest).collect::<Vec<_>>(), vec![0x1000]);
        // a jump into the middle of an instruction: that target is an exit, the rest translated
        // vaddss; jz +1 (into the mov's immediate); mov eax, 0x90c3c300 (bytes c3 at +1); ret
        let code = [0xc5, 0xfa, 0x58, 0xc1, 0x74, 0x01, 0xb8, 0xc3, 0xc3, 0x90, 0x90, 0xc3];
        let plan = plan_function(&code, 0x1000, 0x1000 + code.len(), 0, &[]).unwrap();
        assert!(plan.items.iter().any(|i| i.guest == 0x1006) && !plan.items.iter().any(|i| i.guest == 0x1007));
        // unreachable bytes (data after a RET) are not decoded
        let code = [0xc5, 0xfa, 0x58, 0xc1, 0xc3, 0xff, 0xff, 0xff];
        assert_eq!(plan_function(&code, 0x1000, 0x1000 + code.len(), 0, &[]).unwrap().items.len(), 2);
        // a pattern elsewhere aimed at entry + 2 marks it
        let entries = [0x2000usize, 0x3000];
        let mut other = vec![0x90u8; 16];
        other[0] = 0xe9;
        other[1..5].copy_from_slice(&((0x2002i64 - (0x5000 + 5)) as i32).to_le_bytes());
        let hit = entries_aimed_into(&other, 0x5000, &entries);
        assert!(hit.contains(&0x2000) && !hit.contains(&0x3000));
    }

    #[test]
    fn translations_plan_from_the_guests_bytes_under_in_place_patches() {
        // andn eax, ecx, edx (c4 e2 70 f2 c2); tzcnt eax, ecx (f3 0f bc c1); tzcnt eax, [rcx]
        // (f3 0f bc 01: a memory form, not lowered); ret
        let code = [0xc4, 0xe2, 0x70, 0xf2, 0xc2, 0xf3, 0x0f, 0xbc, 0xc1, 0xf3, 0x0f, 0xbc, 0x01, 0xc3];
        let mut live = code.to_vec();
        let at = live.as_ptr() as usize;
        record_patched_original(at, &code[0..5]);
        record_patched_original(at + 5, &code[5..9]);
        record_patched_original(at + 9, &code[9..13]);
        // patched: a jmp over the andn, UD2 over both tzcnt
        live[0..5].copy_from_slice(&[0xe9, 0x11, 0x22, 0x33, 0x44]);
        live[5..7].copy_from_slice(&[0x0f, 0x0b]);
        live[9..11].copy_from_slice(&[0x0f, 0x0b]);
        let seen = guest_source(at, at + live.len());
        assert_eq!(seen[..9], code[..9], "the BMI and the register tzcnt as the guest wrote them");
        assert_eq!(seen[9..11], [0x0f, 0x0b], "the memory-form tzcnt stays UD2 (copied, it would run as BSF)");
        let plan = plan_function(&seen, 0x1000, 0x1000 + seen.len(), 0, &[]).unwrap();
        assert!(matches!(plan.items[0].kind, F::Bmi(_)) && matches!(plan.items[1].kind, F::Bitcount { .. }));
        // a range starting inside a patched site
        assert_eq!(guest_source(at + 2, at + 7), code[2..7].to_vec());
        // patches taken back: the live bytes
        live.copy_from_slice(&code);
        assert_eq!(guest_source(at, at + live.len()), code.to_vec());
        if let Ok(mut map) = PATCHED_ORIGINALS.write() {
            map.retain(|&k, _| !(at..at + 14).contains(&k));
        }
    }

    #[test]
    fn a_routed_call_plans_as_the_guests_call_and_falls_back_to_the_route() {
        // call +0x20 (to 0x25 from the start); ret
        let mut live = vec![0xe8, 0x20, 0, 0, 0, 0xc3];
        let at = live.as_ptr() as usize;
        let original: [u8; 5] = live[..5].try_into().unwrap();
        let (target, entry) = (at + 0x25, 0x7777_0000usize);
        record_routed_call(at, original, target, entry);
        live[1..5].copy_from_slice(&0x1234_5678u32.to_le_bytes()); // rewritten to the route
        assert_eq!(guest_source(at, at + 6), [0xe8, 0x20, 0, 0, 0, 0xc3]);
        let plan = plan_function(&guest_source(at, at + 6), at, at + 6, 0, &[]).unwrap();
        assert!(matches!(plan.items[0].kind, F::Call { target: t } if t == target));
        assert_eq!(call_fallback(target), entry);
        assert_eq!(call_fallback(target + 1), target + 1, "a call the loader does not route");
        if let Ok(mut map) = PATCHED_ORIGINALS.write() { map.remove(&at); }
        if let Ok(mut r) = ROUTED_CALLS.write() { if let Some(r) = r.as_mut() { r.remove(&target); } }
    }

    #[test]
    fn inside_a_function_only_its_decoded_branches_aim() {
        let entries = [0x1010usize];
        // a function at 0x1000..0x1008: mov eax, 0x0e75 (the bytes `75 0e`: jne +0x10 from
        // 0x1002 -> 0x1012, a coincidence) ; nop ; ret
        let mut code = vec![0xccu8; 0x40];
        code[..8].copy_from_slice(&[0xb8, 0x75, 0x0e, 0, 0, 0x90, 0x90, 0xc3]);
        assert!(entries_aimed_into(&code, 0x1000, &entries).contains(&0x1010), "the pattern alone");
        assert!(entries_aimed_into_with_rows(&code, 0x1000, &entries, &[(0x1000, 0x1008)]).is_empty(), "decoded: no branch");
        // a real jne 0x1012 in the function: aims, decoded
        code[..8].copy_from_slice(&[0x90, 0x90, 0x75, 0x0e, 0x90, 0x90, 0x90, 0xc3]);
        assert!(entries_aimed_into_with_rows(&code, 0x1000, &entries, &[(0x1000, 0x1008)]).contains(&0x1010));
        // the same bytes outside any function: the pattern counts
        assert!(entries_aimed_into_with_rows(&code, 0x1000, &entries, &[(0x1020, 0x1030)]).contains(&0x1010));
        // a rel32 pattern inside a function's immediate still counts (mov eax, imm32 holding e9 ..)
        let mut code = vec![0xccu8; 0x40];
        code[..7].copy_from_slice(&[0x48, 0xb8, 0xe9, 0x00, 0x00, 0x00, 0x00]);
        code[7..15].copy_from_slice(&[0x00, 0x00, 0x00, 0x90, 0x90, 0x90, 0x90, 0xc3]);
        let hit = entries_aimed_into_with_rows(&code, 0x1000, &[0x1005], &[(0x1000, 0x100f)]);
        assert!(hit.contains(&0x1005), "rel32 e9 at 0x1002 -> 0x1007: kept");
        // a function that does not decode: its rel8 patterns count
        let mut code = vec![0xccu8; 0x40];
        code[..4].copy_from_slice(&[0x06, 0x90, 0x75, 0x0d]); // 06: invalid in 64-bit mode; jne -> 0x1011
        assert!(entries_aimed_into_with_rows(&code, 0x1000, &[0x1010], &[(0x1000, 0x1008)]).contains(&0x1010));
        // outside any row, a `74 0a` byte pair inside a VEX instruction (`c5 f1 74 0a` at
        // 0x2004, byte 0x74 at 0x2006 aims at 0x2012) is not a branch: decoding from the listed
        // entry 0x2000 puts 0x2006 inside the VEX. Without an anchor the raw pattern still counts.
        let mut code = vec![0xccu8; 0x40];
        code[..9].copy_from_slice(&[0x90, 0x90, 0x90, 0x90, 0xc5, 0xf1, 0x74, 0x0a, 0xc3]);
        let entries = [0x2010usize];
        assert!(entries_aimed_into(&code, 0x2000, &entries).contains(&0x2010), "the pattern alone");
        assert!(entries_aimed_into_with_anchors(&code, 0x2000, &entries, &[0x2000, 0x2010], &[]).is_empty(), "inside a VEX instruction");
        // the same at a gap leaf starting on a 16-byte boundary after `cc` padding (0x2010), its
        // entry not listed: the padding itself is the anchor
        let mut code = vec![0xccu8; 0x40];
        code[0x10..0x19].copy_from_slice(&[0x90, 0x90, 0x90, 0x90, 0xc5, 0xf1, 0x74, 0x0a, 0xc3]);
        assert!(entries_aimed_into_with_anchors(&code, 0x2000, &[0x2020], &[], &[]).is_empty(), "inside a gap leaf's VEX");
        assert!(entries_aimed_into(&code, 0x2000, &[0x2020]).is_empty(), "the cc padding anchors the gap leaf");
        // LOOP/JRCXZ rel8 branches aimed into the five bytes count too (entry + 2 here)
        let mut code = vec![0xccu8; 0x40];
        code[..3].copy_from_slice(&[0xe2, 0x10, 0xc3]); // loop 0x1012; ret
        assert!(entries_aimed_into_with_rows(&code, 0x1000, &[0x1010], &[(0x1000, 0x1003)]).contains(&0x1010), "loop into the five bytes");
        code[..3].copy_from_slice(&[0xe3, 0x10, 0xc3]); // jrcxz 0x1012; ret
        assert!(entries_aimed_into_with_rows(&code, 0x1000, &[0x1010], &[(0x1000, 0x1003)]).contains(&0x1010), "jrcxz into the five bytes");
        assert!(entries_aimed_into(&code, 0x1000, &[0x1010]).contains(&0x1010), "jrcxz pattern in a gap");
        // an internal branch back to its own entry start counts ...
        let mut code = vec![0xccu8; 0x40];
        code[..3].copy_from_slice(&[0xe2, 0xfe, 0xc3]); // loop 0x1000; ret
        assert!(entries_aimed_into_with_rows(&code, 0x1000, &[0x1000], &[(0x1000, 0x1003)]).contains(&0x1000), "internal loop to the entry");
        code[..3].copy_from_slice(&[0xe3, 0xfe, 0xc3]); // jrcxz 0x1000; ret
        assert!(entries_aimed_into_with_rows(&code, 0x1000, &[0x1000], &[(0x1000, 0x1003)]).contains(&0x1000), "internal jrcxz to the entry");
        // ... but a direct call into another function's entry start does not: the installed jump runs
        let mut code = vec![0xccu8; 0x40];
        code[0x10..0x15].copy_from_slice(&[0xe8, 0x0b, 0x00, 0x00, 0x00]); // call 0x1020
        assert!(entries_aimed_into_with_rows(&code, 0x1010, &[0x1020], &[(0x1010, 0x1015)]).is_empty(), "call to another entry");
        assert!(entries_aimed_into(&code[0x10..0x15], 0x1010, &[0x1020]).is_empty(), "raw call to an entry start");
    }

    #[test]
    fn prologue_offsets_move_with_the_translated_instructions() {
        // version 1, prologue 5, codes at 5 and 1; translated offsets: guest 1 -> 1, 5 -> 9
        let info = [0x01, 0x05, 0x02, 0x00, 0x05, 0x32, 0x01, 0x30];
        let out = remap_unwind_info(&info, &|o| match o { 1 => Some(1), 5 => Some(9), _ => None }).unwrap();
        assert_eq!(out, vec![0x01, 0x09, 0x02, 0x00, 0x09, 0x32, 0x01, 0x30]);
        // a language handler: refused
        assert!(remap_unwind_info(&[0x01 | 0x08, 0x05, 0x02, 0x00, 0x05, 0x32, 0x01, 0x30], &|o| Some(o)).is_none());
        // ALLOC_LARGE (two slots) keeps its size slot
        let info = [0x01, 0x08, 0x02, 0x00, 0x08, 0x01, 0x40, 0x00];
        assert_eq!(remap_unwind_info(&info, &|o| Some(o + 3)).unwrap(), vec![0x01, 0x0b, 0x02, 0x00, 0x0b, 0x01, 0x40, 0x00]);
    }
}
