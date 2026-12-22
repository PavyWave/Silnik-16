//! A pointer to XCL's static TLS block (the upper-YMM bank and the VEX scratch area) in one of
//! the TEB's 64 TLS slots on every thread, for translated code: `mov rax, gs:[0x1480 + 8 * slot]`
//! instead of the walk through `_tls_index` and `ThreadLocalStoragePointer` (save RCX, two loads,
//! the block's load, RCX back), which a lowered VEX instruction did once or twice (S96 probe:
//! `vmovaps ymm` 31.7 native instructions, of 548 guest instructions 10,520 native).
//!
//! The slot is a `TlsAlloc` index below 64 (its storage is in the TEB, at a fixed offset on every
//! thread). It is filled on every thread that exists when it is taken (each stopped while its TEB
//! is written, as `tls::take_slot_zero` does) and, for threads made afterwards, by a TLS callback
//! that sorts ahead of the loader's (`.CRT$XLAU` < `.CRT$XLAV`), so before any title code runs
//! on the thread (the title's thread-attach notices may enter translations). The callback reads
//! and writes TEB memory only (no Rust thread-local state: std aborts a thread whose state was
//! touched before it set it up). The block's address does not change when XCL's TLS moves to
//! another index (`take_slot_zero` moves pointers, not blocks).
//!
//! No slot below 64 free (or `XCL_WESTMERE_TEB_SLOT=0`): None, and the walk stays.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

const NONE: u32 = u32::MAX;
static SLOT: AtomicU32 = AtomicU32::new(NONE);
/// A TLS index below 64 taken at process start (S97: by the time the engine ran, TlsAlloc gave
/// 88: the title and its DLLs hold the low slots).
static RESERVED: AtomicU32 = AtomicU32::new(NONE);
/// Address of XCL's `_tls_index` (read at each fill: XCL's index may move).
static INDEX_PTR: AtomicUsize = AtomicUsize::new(0);

/// TEB offset of TlsSlots[0] (x64).
const TLS_SLOTS: usize = 0x1480;

/// The GS-relative offset translated code reads the block pointer at, once `init` took a slot.
pub fn offset() -> Option<i32> {
    let s = SLOT.load(Ordering::Acquire);
    (s < 64).then(|| (TLS_SLOTS + 8 * s as usize) as i32)
}

fn current_teb() -> usize {
    let teb: usize;
    unsafe { core::arch::asm!("mov {}, gs:[0x30]", out(reg) teb, options(nostack, readonly, preserves_flags)) };
    teb
}

/// XCL's TLS block of the thread whose TEB is at `teb` (0 while its blocks are not made yet).
unsafe fn block_of(teb: usize) -> usize {
    let index_ptr = INDEX_PTR.load(Ordering::Acquire);
    if index_ptr == 0 {
        return 0;
    }
    let array = std::ptr::read_volatile((teb + 0x58) as *const usize);
    if array == 0 {
        return 0;
    }
    let index = std::ptr::read_volatile(index_ptr as *const u32) as usize;
    std::ptr::read_volatile((array + 8 * index) as *const usize)
}

/// Put the thread's block pointer in its slot (nothing while the thread has no block yet: its
/// attach callback comes later).
unsafe fn fill(teb: usize) {
    let s = SLOT.load(Ordering::Acquire);
    if s >= 64 {
        return;
    }
    let block = block_of(teb);
    if block != 0 {
        std::ptr::write_volatile((teb + TLS_SLOTS + 8 * s as usize) as *mut usize, block);
    }
}

/// Take a slot and fill it on every thread (once). `tls_index_ptr`: XCL's `_tls_index`.
pub fn init(tls_index_ptr: usize) -> Option<i32> {
    static DONE: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *DONE.get_or_init(|| unsafe {
        use windows_sys::Win32::System::Threading::{TlsAlloc, TlsFree, TLS_OUT_OF_INDEXES};
        if std::env::var("XCL_WESTMERE_TEB_SLOT").is_ok_and(|v| v.trim() == "0") {
            return None;
        }
        std::hint::black_box(&ON_THREAD);
        let reserved = RESERVED.swap(NONE, Ordering::AcqRel);
        let index = if reserved < 64 { reserved } else { TlsAlloc() };
        if index == TLS_OUT_OF_INDEXES {
            return None;
        }
        if index >= 64 {
            TlsFree(index);
            crate::xlog_info!("WESTMERE_TEB: TLS index {index} is past the TEB's 64 slots; the TLS walk stays");
            return None;
        }
        INDEX_PTR.store(tls_index_ptr, Ordering::Release);
        // published before the threads are looked at: one made meanwhile fills its own
        SLOT.store(index, Ordering::SeqCst);
        fill(current_teb());
        let others = crate::tls::with_other_tebs(|teb| fill(teb));
        crate::xlog_info!("WESTMERE_TEB: slot {index} (gs:[{:#x}]) holds XCL's TLS block on this thread and {others} others", TLS_SLOTS + 8 * index as usize);
        offset()
    })
}

/// This thread's slot value and block (tests).
#[cfg(test)]
pub fn this_thread() -> (usize, usize) {
    let teb = current_teb();
    let s = SLOT.load(Ordering::Acquire);
    let value = if s < 64 { unsafe { std::ptr::read_volatile((teb + TLS_SLOTS + 8 * s as usize) as *const usize) } } else { 0 };
    (value, unsafe { block_of(teb) })
}

#[cfg(test)]
mod tests {
    #[test]
    fn every_thread_has_the_block_in_its_slot() {
        let Some((index_ptr, _)) = crate::eh::selective_avx::tls_bank_location() else { return };
        let Some(offset) = super::init(index_ptr) else { eprintln!("TEB_TEST: no slot below 64"); return };
        eprintln!("TEB_TEST: offset {offset:#x}");
        assert_eq!(super::offset(), Some(offset));
        let here = super::this_thread();
        assert!(here.1 != 0 && here.0 == here.1, "{here:x?}");
        // threads made after the slot was taken: filled by the attach callback
        let threads: Vec<_> = (0..8).map(|_| std::thread::spawn(super::this_thread)).collect();
        for t in threads {
            let (value, block) = t.join().unwrap();
            assert!(block != 0 && value == block && block != here.1, "{value:x} {block:x}");
        }
        // what translated code reads
        let read: usize;
        unsafe { core::arch::asm!("mov {}, gs:[{o}]", out(reg) read, o = in(reg) offset as usize, options(nostack, readonly)) };
        assert_eq!(read, here.1);
    }
}

const DLL_THREAD_ATTACH: u32 = 2;

#[used]
#[unsafe(link_section = ".CRT$XLAU")]
static ON_THREAD: unsafe extern "system" fn(*mut core::ffi::c_void, u32, *mut core::ffi::c_void) = on_thread;

const DLL_PROCESS_ATTACH: u32 = 1;

/// `XCL_WESTMERE_TEB_SLOT=0`, read without std (from the loader's callback, before main).
unsafe fn slot_turned_off() -> bool {
    const NAME: &[u8; 22] = b"XCL_WESTMERE_TEB_SLOT\0";
    let mut name = [0u16; 22];
    for (w, &b) in name.iter_mut().zip(NAME) {
        *w = b as u16;
    }
    let mut value = [0u16; 4];
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetEnvironmentVariableW(name: *const u16, buffer: *mut u16, size: u32) -> u32;
    }
    let n = GetEnvironmentVariableW(name.as_ptr(), value.as_mut_ptr(), value.len() as u32);
    n == 1 && value[0] == b'0' as u16
}

unsafe extern "system" fn on_thread(_: *mut core::ffi::c_void, reason: u32, _: *mut core::ffi::c_void) {
    if reason == DLL_THREAD_ATTACH {
        fill(current_teb());
    } else if reason == DLL_PROCESS_ATTACH && !slot_turned_off() {
        // before any other code of the process asks for one (TlsFree'd if past 64)
        use windows_sys::Win32::System::Threading::{TlsAlloc, TlsFree};
        let index = TlsAlloc();
        if index < 64 {
            RESERVED.store(index, Ordering::Release);
        } else {
            TlsFree(index);
        }
    }
}
