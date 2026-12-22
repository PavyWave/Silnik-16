//! What the engine's files took from XCL's runtime, given for VODKA. The crash-report and GPU
//! memory questions XCL's handlers ask have no XCL runtime behind them here: the answers are
//! the plain ones (no unified-memory window, no sparse or lazily committed title memory known
//! to the engine), so those paths fall back to asking Windows.

pub mod gpu {
    pub mod shader {
        pub fn readable(p: usize, len: usize) -> bool {
            use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS};
            if p == 0 || len == 0 || len > 256 << 20 {
                return false;
            }
            let end = match p.checked_add(len) {
                Some(e) => e,
                None => return false,
            };
            if false {
                return true;
            }
            if let Some(answer) = pages_readable(p, end) {
                return answer;
            }
            let mut cur = p;
            while cur < end {
                let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
                let n = unsafe { VirtualQuery(cur as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) };
                if n == 0 || mbi.State != MEM_COMMIT || mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD) != 0 || mbi.Protect == 0 {
                    return false;
                }
                cur = mbi.BaseAddress as usize + mbi.RegionSize;
            }
            true
        }
        
        /// Whether each page of `[p, end)` is readable, asked of the working set – the kernel answers for
        /// up to 512 pages in one call that touches none of them. `readable` asks this first because
        /// `VirtualQuery` sizes the whole region around an address by walking it: in a title's 2 GB block
        /// of committed memory that took 20–30 ms a call. A retail game's streaming thread, which has
        /// the page arrays of its DirectStorage requests checked, spent most of the world load there;
        /// so did the submits, which check each texture of more than 64 KiB that was written (30–50 ms
        /// of a frame).
        ///
        /// None: ask `VirtualQuery` – the working set cannot be asked, or a range of up to 16 pages (a
        /// title's pointer that may be garbage) has a page that is not resident (never touched, paged
        /// out, guard, reserved, no access). In a longer range such a page is read by the kernel (a
        /// byte of it): a committed one is then resident, as the caller's reads would make it, any other
        /// is not readable.
        fn pages_readable(p: usize, end: usize) -> Option<bool> {
            use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
            use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_NOACCESS};
            use windows_sys::Win32::System::ProcessStatus::{K32QueryWorkingSetEx, PSAPI_WORKING_SET_EX_INFORMATION};
            use windows_sys::Win32::System::Threading::GetCurrentProcess;
            const SMALL: usize = 16;
            const BATCH: usize = 512;
            let (first, last) = (p >> 12, (end - 1) >> 12);
            let small = last - first < SMALL;
            let mut ws: [PSAPI_WORKING_SET_EX_INFORMATION; BATCH] = unsafe { std::mem::zeroed() };
            let mut at = first;
            while at <= last {
                let n = (last - at + 1).min(BATCH);
                for (k, e) in ws[..n].iter_mut().enumerate() {
                    e.VirtualAddress = ((at + k) << 12) as *mut std::ffi::c_void;
                    e.VirtualAttributes.Flags = 0;
                }
                let size = (n * std::mem::size_of::<PSAPI_WORKING_SET_EX_INFORMATION>()) as u32;
                if unsafe { K32QueryWorkingSetEx(GetCurrentProcess(), ws.as_mut_ptr() as *mut std::ffi::c_void, size) } == 0 {
                    return None;
                }
                for e in &ws[..n] {
                    // PSAPI_WORKING_SET_EX_BLOCK: bit 0 Valid, bits 4-14 Win32Protection
                    let flags = unsafe { e.VirtualAttributes.Flags };
                    let protect = ((flags >> 4) & 0x7FF) as u32;
                    if flags & 1 != 0 && protect != 0 && protect & (PAGE_NOACCESS | PAGE_GUARD) == 0 {
                        continue;
                    }
                    if small {
                        return None;
                    }
                    let (mut byte, mut got) = (0u8, 0usize);
                    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), e.VirtualAddress as *const std::ffi::c_void, &mut byte as *mut u8 as *mut std::ffi::c_void, 1, &mut got) };
                    if ok == 0 || got != 1 {
                        return Some(false);
                    }
                }
                at += n;
            }
            Some(true)
        }
    }
    pub mod uma {
        /// No unified-memory window of XCL's here.
        pub struct Uma;
        impl Uma {
            pub fn in_committed_window(&self, _va: usize, _len: usize) -> bool { false }
        }
        pub fn get() -> Option<&'static Uma> { None }
    }
}

pub mod hle {
    pub mod kernelx {
        pub mod pagelog {
            pub fn describe(_p: usize) -> String { String::new() }
            pub fn counts() -> String { String::new() }
        }
        pub mod lazy {
            /// Pages of `addr..addr + len` that are reserved and not committed, each touched as
            /// the native access would have touched it, so that VODKA's own access-violation
            /// handler (`larp-hle` `xmem`: its alias pool, sections committed page by page)
            /// commits it; true when every page is committed afterwards. A page nobody commits
            /// faults here as the title's instruction would have.
            pub fn commit_touched(addr: usize, len: usize) -> bool {
                use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, MEM_RESERVE};
                const PAGE: usize = 0x1000;
                if len == 0 { return false; }
                let Some(last) = addr.checked_add(len - 1) else { return false };
                let state = |page: usize| unsafe {
                    let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                    (VirtualQuery(page as *const _, &mut info, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) != 0).then_some(info.State)
                };
                let mut touched = false;
                let mut page = addr & !(PAGE - 1);
                while page <= last {
                    match state(page) {
                        Some(MEM_COMMIT) => {}
                        Some(MEM_RESERVE) => {
                            unsafe { std::ptr::read_volatile(page as *const u8) };
                            touched = true;
                            if state(page) != Some(MEM_COMMIT) { return false; }
                        }
                        _ => return false,
                    }
                    page += PAGE;
                }
                touched
            }
        }
    }
    pub mod d3d12x {
        pub mod real {
            pub fn log_device_removed() {}
            pub fn flush_indirect_split_records(_wait: std::time::Duration) {}
        }
        pub mod pso_async {
            pub fn flush_used_bounded(_wait: std::time::Duration) {}
        }
        pub mod sparse {
            pub fn known_writable(_va: usize, _bytes: usize) -> bool { false }
        }
    }
}

pub mod report {
    pub fn write_final(_crash: Option<String>) {}
}

pub mod hooks {
    use std::sync::atomic::AtomicUsize;
    /// XCL's own API hooks (its crash reporter, `RtlPcToFileHeader`) are not placed under VODKA,
    /// which has its own crash handling.
    pub unsafe fn hook(module: &str, func: &str, _detour: usize, _orig: &AtomicUsize) -> Result<(), String> {
        Err(format!("{module}!{func}: XCL's hooks are not placed under VODKA"))
    }
}

pub mod util {
    pub type HRESULT = i32;
    pub const E_NOTIMPL: HRESULT = 0x8000_4001u32 as i32;
    pub const E_NOINTERFACE: HRESULT = 0x8000_4002u32 as i32;
    pub const E_ABORT: HRESULT = 0x8000_4004u32 as i32;
    pub const E_FAIL: HRESULT = 0x8000_4005u32 as i32;
    pub const E_INVALIDARG: HRESULT = 0x8007_0057u32 as i32;
    pub const E_NOT_SUPPORTED: HRESULT = 0x8007_0032u32 as i32;
pub fn parse_ret(s: &str) -> Option<u64> {
    let t = s.trim();
    let named = match t.to_ascii_uppercase().as_str() {
        "S_OK" | "0" | "FALSE" | "NULL" => Some(0u64),
        "S_FALSE" | "TRUE" => Some(1),
        "E_NOTIMPL" => Some(E_NOTIMPL as u32 as u64),
        "E_NOINTERFACE" => Some(E_NOINTERFACE as u32 as u64),
        "E_FAIL" => Some(E_FAIL as u32 as u64),
        "E_ABORT" => Some(E_ABORT as u32 as u64),
        "E_INVALIDARG" => Some(E_INVALIDARG as u32 as u64),
        "E_NOT_SUPPORTED" => Some(E_NOT_SUPPORTED as u32 as u64),
        _ => None,
    };
    if named.is_some() {
        return named;
    }
    if let Some(h) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        return u64::from_str_radix(h, 16).ok();
    }
    if let Some(n) = t.strip_prefix('-') {
        return n.parse::<u64>().ok().map(|v| (v as i64).wrapping_neg() as u64);
    }
    t.parse::<u64>().ok()
}
pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}
pub fn dll_key(name: &str) -> String {
    let base = name.rsplit(['\\', '/']).next().unwrap_or(name);
    let mut s = base.trim().to_ascii_lowercase();
    if !s.contains('.') {
        s.push_str(".dll");
    }
    s
}
}

pub mod vfs_write_scope {
    use std::io;
    use std::path::Path;
    pub(crate) fn create_managed_dirs(path: &Path) -> io::Result<()> { std::fs::create_dir_all(path) }
    pub(crate) fn remove_managed_output(path: &Path) -> io::Result<()> { std::fs::remove_file(path) }
    pub(crate) fn write_new_managed_output(path: &Path, bytes: impl AsRef<[u8]>) -> io::Result<()> {
        use std::io::Write;
        std::fs::OpenOptions::new().write(true).create_new(true).open(path)?.write_all(bytes.as_ref())
    }
}
