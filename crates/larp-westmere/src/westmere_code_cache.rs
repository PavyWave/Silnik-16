//! Windows executable storage for validated Westmere translations.
use std::{io, ptr::NonNull};

#[link(name = "kernel32")]
extern "system" {
    fn VirtualAlloc(address: *mut u8, length: usize, kind: u32, protection: u32) -> *mut u8;
    fn VirtualProtect(address: *mut u8, length: usize, protection: u32, old: *mut u32) -> i32;
    fn VirtualFree(address: *mut u8, length: usize, kind: u32) -> i32;
    fn FlushInstructionCache(process: isize, address: *const u8, length: usize) -> i32;
    fn GetCurrentProcess() -> isize;
}

const MEM_COMMIT_RESERVE: u32 = 0x3000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_READWRITE: u32 = 0x04;
const PAGE_EXECUTE_READ: u32 = 0x20;

/// An immutable executable allocation. Keep the owner alive across each call.
pub struct ExecutableBlock {
    address: NonNull<u8>,
    bytes: usize,
}

// The allocation is immutable after publication. Synchronization of any data
// the translated code accesses is the responsibility of its caller.
unsafe impl Send for ExecutableBlock {}
unsafe impl Sync for ExecutableBlock {}

impl ExecutableBlock {
    /// Copy position-independent code into private storage and seal it RX.
    ///
    /// # Safety
    /// The caller must validate the code, entry points, ABI, reachable targets,
    /// and its memory and unwind contract. This function validates allocation
    /// properties and never interprets guest instructions.
    pub unsafe fn publish(code: &[u8]) -> io::Result<Self> {
        unsafe { Self::publish_at(code, 0, |_, _| Ok(())) }
    }

    /// Reserve at an optional preferred base, relocate while RW, then seal RX.
    ///
    /// # Safety
    /// The caller is responsible for the code and its relocation contract.
    pub unsafe fn publish_at(
        code: &[u8],
        preferred: usize,
        relocate: impl FnOnce(usize, &mut [u8]) -> io::Result<()>,
    ) -> io::Result<Self> {
        unsafe { Self::publish_bounded(code, preferred, 64 * 1024, relocate) }
    }

    /// Same safety contract as `publish_at`, with a separate arena size limit.
    /// The largest arena (hot-region and BMI stub blocks; a title review of ~24,000 regions
    /// needs ~21 MiB). Their callers keep every stub within rel32 reach of the image.
    pub(crate) const ARENA_LIMIT: usize = 64 * 1024 * 1024;

    pub(crate) unsafe fn publish_arena_at(
        code: &[u8], preferred: usize, relocate: impl FnOnce(usize, &mut [u8]) -> io::Result<()>,
    ) -> io::Result<Self> {
        unsafe { Self::publish_bounded(code, preferred, Self::ARENA_LIMIT, relocate) }
    }

    unsafe fn publish_bounded(
        code: &[u8], preferred: usize, maximum: usize, relocate: impl FnOnce(usize, &mut [u8]) -> io::Result<()>,
    ) -> io::Result<Self> {
        if code.is_empty() || code.len() > maximum {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid translated block size"));
        }
        let allocation = unsafe {
            VirtualAlloc(preferred as *mut u8, code.len(), MEM_COMMIT_RESERVE, PAGE_READWRITE)
        };
        let address = NonNull::new(allocation).ok_or_else(io::Error::last_os_error)?;
        let block = Self { address, bytes: code.len() };
        unsafe {
            let target = std::slice::from_raw_parts_mut(address.as_ptr(), code.len());
            target.copy_from_slice(code);
            relocate(address.as_ptr() as usize, target)?;
            let mut previous = 0;
            if VirtualProtect(address.as_ptr(), code.len(), PAGE_EXECUTE_READ, &mut previous) == 0 {
                return Err(io::Error::last_os_error());
            }
            if FlushInstructionCache(GetCurrentProcess(), address.as_ptr(), code.len()) == 0 {
                return Err(io::Error::last_os_error());
            }
        }
        Ok(block)
    }

    pub fn code_size(&self) -> usize {
        self.bytes
    }

    pub fn entry(&self) -> *const u8 {
        self.address.as_ptr()
    }
}

impl Drop for ExecutableBlock {
    fn drop(&mut self) {
        unsafe { VirtualFree(self.address.as_ptr(), 0, MEM_RELEASE); }
    }
}

/// Exercise the executable cache with a trusted Win64 leaf from the XCL CLI.
pub fn self_test() -> io::Result<()> {
    // lea rax, [rcx+rdx]; ret. The function accesses no memory or stack data.
    let code = [0x48, 0x8d, 0x04, 0x11, 0xc3];
    let block = unsafe { ExecutableBlock::publish(&code)? };
    let entry: unsafe extern "system" fn(u64, u64) -> u64 =
        unsafe { std::mem::transmute(block.entry()) };
    if unsafe { entry(u64::MAX, 8) } != 7 || block.code_size() != code.len() {
        return Err(io::Error::other("translated block cache returned an unexpected result"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn publish_and_execute() {
        self_test().unwrap();
    }

    #[test]
    fn an_arena_holds_more_than_16_mib_and_refuses_past_its_limit() {
        let code = vec![0xc3u8; 21 * 1024 * 1024];
        let block = unsafe { ExecutableBlock::publish_arena_at(&code, 0, |_, _| Ok(())) }.unwrap();
        assert_eq!(block.code_size(), code.len());
        let too_big = vec![0xc3u8; ExecutableBlock::ARENA_LIMIT + 1];
        assert!(unsafe { ExecutableBlock::publish_arena_at(&too_big, 0, |_, _| Ok(())) }.is_err());
    }

    #[test]
    fn reject_empty_code() {
        assert!(unsafe { ExecutableBlock::publish(&[]) }.is_err());
    }
}
