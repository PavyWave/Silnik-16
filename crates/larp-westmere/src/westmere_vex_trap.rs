//! Decoder-driven fallback for VEX instructions that no other #UD path handles, in any module.
//!
//! An instruction `westmere_vex_lower::decode` admits is lowered once to SSE (the same lowering the
//! hot regions use, with the upper-YMM bank and scratch area in XCL's TLS) into a stub of its own
//! near the instruction, followed by `jmp [rip]` back to the next guest instruction. The #UD
//! handler then continues at the stub: every later execution still traps, but runs the stub
//! instead of failing. Guest code is never changed.
//!
//! A guest memory access in a stub that faults is shown at the guest instruction, with the
//! scratch XMM registers the stub had borrowed put back (a vectored handler first in line, as
//! for the hot regions), so the access is the guest instruction's own exception.

use crate::westmere_vex_lower as vex;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock, RwLock};

/// Guest address -> (instruction bytes, stub address or None when refused).
static STUBS: Mutex<Option<HashMap<usize, (Vec<u8>, Option<usize>)>>> = Mutex::new(None);
/// Exact-state points of every stub: (native address, guest address, scratch registers to put
/// back), sorted by native address.
static POINTS: RwLock<Vec<(usize, usize, Vec<(u8, u8)>)>> = RwLock::new(Vec::new());
static HANDLER: OnceLock<bool> = OnceLock::new();

/// The stub for the VEX instruction at `rip` (`code`: its bytes and what follows; `gpr`: the
/// thread's registers now), made on first use, or None when the lowering does not admit it or
/// this execution's operand lies just below RSP, where the stub keeps RAX and RCX.
pub(crate) fn stub_for(rip: usize, code: &[u8], gpr: &[u64; 16]) -> Option<usize> {
    let v = vex::decode_checked_at_run(code)?;
    // FMA runs in the handler (`emulate_fma`), the quiet ordered compares in the emulator; their
    // stubs' #UD (an unmasked exception) would come back here.
    if vex::below_rsp(&v, gpr) || vex::refuses_unmasked(&v) {
        return None;
    }
    let bytes = &code[..v.len];
    let mut stubs = STUBS.lock().ok()?;
    let stubs = stubs.get_or_insert_with(HashMap::new);
    if let Some((known, stub)) = stubs.get(&rip) {
        if known == bytes {
            return *stub;
        }
    }
    let stub = make(rip, &v);
    stubs.insert(rip, (bytes.to_vec(), stub));
    if let Some(at) = stub {
        static LOGGED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if LOGGED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
            crate::xlog_info!("Westmere VEX trap stub for {} at {at:#x}: {}", crate::modules::describe_address(rip), crate::insn::hex(bytes));
        }
    }
    stub
}

/// The bytes of a stub at `at`: the lowered instruction, then `jmp [rip+0]` to `next`.
fn stub_code(v: &vex::Vex, env: &vex::Env, at: usize, next: usize) -> Option<vex::Lowered> {
    let mut low = vex::lower(v, env, at, next)?;
    low.boundaries.push(low.code.len());
    low.code.extend_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
    low.code.extend_from_slice(&(next as u64).to_le_bytes());
    Some(low)
}

fn make(rip: usize, v: &vex::Vex) -> Option<usize> {
    if vex::writes_rsp(v) {
        return None;
    }
    let env = crate::westmere_dispatch::hot_region_vex_env().ok()?;
    let next = rip.checked_add(v.len)?;
    if !*HANDLER.get_or_init(|| crate::eh::add_front_handler(show_guest)) {
        return None;
    }
    // Within rel32 reach of the instruction (RIP-relative operands keep their targets), then
    // anywhere (0: where Windows puts it): everything else in a stub is absolute (the TLS index,
    // GS, the `jmp [rip]` back), and the stub is lowered again at the address it gets, which
    // refuses a RIP-relative operand out of reach.
    let size = stub_code(v, &env, rip, next)?.code.len();
    let places = candidates(rip, REACH, 64, |at| unsafe { query(at) });
    let mut errors: Vec<(usize, String)> = Vec::new();
    for preferred in places.iter().copied().chain([0]) {
        let mut faults = Vec::new();
        let published = unsafe {
            crate::westmere_code_cache::ExecutableBlock::publish_at(&vec![0xcc; size], preferred, |base, target| {
                let invalid = |m: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, m.to_string());
                let low = stub_code(v, &env, base, next).ok_or_else(|| invalid("VEX trap stub out of reach"))?;
                if low.code.len() != size {
                    return Err(invalid("VEX trap stub size changed"));
                }
                target.copy_from_slice(&low.code);
                faults = low.faults.iter().map(|(offset, restore)| (base + offset, rip, restore.clone())).collect();
                Ok(())
            })
        };
        let block = match published {
            Ok(block) => block,
            Err(e) => {
                errors.push((preferred, e.to_string()));
                continue;
            }
        };
        let at = block.entry() as usize;
        // Stubs live as long as the process (code may run them until it exits).
        std::mem::forget(block);
        let mut points = POINTS.write().ok()?;
        points.extend(faults);
        points.sort_unstable_by_key(|point| point.0);
        return Some(at);
    }
    crate::xlog_error!("Westmere VEX trap: no stub for {}: {} free places within {:#x} of it and none elsewhere usable ({}; commit available: {})",
        crate::modules::describe_address(rip), places.len(), REACH, placement_errors(&errors), available_commit());
    None
}

/// Each distinct reason a stub could not be published, with how many places gave it and the
/// first of them (0: anywhere).
fn placement_errors(errors: &[(usize, String)]) -> String {
    let mut reasons: Vec<(&str, usize, usize)> = Vec::new();
    for (at, reason) in errors {
        match reasons.iter_mut().find(|r| r.0 == reason.as_str()) {
            Some(r) => r.1 += 1,
            None => reasons.push((reason.as_str(), 1, *at)),
        }
    }
    if reasons.is_empty() {
        return "no attempt made".into();
    }
    reasons.iter().map(|(reason, n, at)| format!("{n}× {reason} (first at {at:#x})")).collect::<Vec<_>>().join("; ")
}

/// Commit the system can still give (page file and memory), for a failed allocation's log.
fn available_commit() -> String {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    if unsafe { GlobalMemoryStatusEx(&mut m) } == 0 {
        return "unknown".into();
    }
    format!("{} MiB of {} MiB", m.ullAvailPageFile >> 20, m.ullTotalPageFile >> 20)
}

/// How far from its instruction a stub may be: rel32 reach with room for the operand's own
/// displacement from the instruction.
const REACH: usize = 0x6000_0000;
const GRANULE: usize = 0x1_0000;

/// `(base, size, free)` of the region holding `at`.
unsafe fn query(at: usize) -> Option<(usize, usize, bool)> {
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_FREE};
    let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
    if VirtualQuery(at as *const _, &mut m, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) == 0 {
        return None;
    }
    Some((m.BaseAddress as usize, m.RegionSize, m.State == MEM_FREE))
}

/// Allocation-granule addresses in free regions within `reach` of `rip`, nearest first, at most
/// `most`: walking the regions up from `rip` and down from it in turn.
fn candidates(rip: usize, reach: usize, most: usize, query: impl Fn(usize) -> Option<(usize, usize, bool)>) -> Vec<usize> {
    let (low, high) = (rip.saturating_sub(reach).max(GRANULE), rip.saturating_add(reach));
    let mut found = Vec::new();
    // Upward: each free region's first granule at or past where the walk is.
    let mut up = (rip + GRANULE) & !(GRANULE - 1);
    let mut ups = Vec::new();
    while up < high && ups.len() < most {
        let Some((base, size, free)) = query(up) else { break };
        let end = base.saturating_add(size.max(1));
        if free && end.saturating_sub(up) >= GRANULE {
            ups.push(up);
            up += GRANULE;
            continue;
        }
        let next = end.saturating_add(GRANULE - 1) & !(GRANULE - 1);
        if next <= up {
            break;
        }
        up = next;
    }
    // Downward: each free region's last granule at or below where the walk is.
    let mut down = (rip & !(GRANULE - 1)).saturating_sub(GRANULE);
    let mut downs = Vec::new();
    while down >= low && downs.len() < most {
        let Some((base, _, free)) = query(down) else { break };
        if free && down >= base {
            downs.push(down);
            down -= GRANULE;
            continue;
        }
        let Some(next) = base.checked_sub(GRANULE) else { break };
        let next = next & !(GRANULE - 1);
        if next >= down {
            break;
        }
        down = next;
    }
    let (mut u, mut d) = (ups.into_iter(), downs.into_iter());
    while found.len() < most {
        match (u.next(), d.next()) {
            (None, None) => break,
            (a, b) => found.extend(a.into_iter().chain(b)),
        }
    }
    found.truncate(most);
    found
}

/// VFMADD/VFMSUB/VFNMADD/VFNMSUB 132/213/231 ps and pd (VEX.128 and VEX.256), ss and sd (VEX.128),
/// executed in the handler: each element rounded once under the guest's MXCSR (rounding
/// control, FTZ, DAZ; `westmere_soft_fma`), the sticky flags it raises added to MXCSR. NaN
/// operands: the first in operand order (ModRM.reg, VEX.vvvv, r/m), quieted (an SNaN raises
/// IE). Refused (None) when the instruction raises an exception MXCSR does not mask (the CPU
/// would deliver #XM and write nothing) or the memory operand cannot be read. `read` reads guest
/// memory without faulting (false: not readable). Returns the instruction length.
pub(crate) fn emulate_fma(ctx: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, code: &[u8], rip: usize, gpr: &[u64; 16],
    read: impl Fn(u64, &mut [u8]) -> bool) -> Option<usize> {
    let &[0xc4, p1, p2, op, modrm, ..] = code else { return None };
    let n = op & 0x0f;
    if p1 & 0x1f != 2 || p2 & 3 != 1 || !matches!(op >> 4, 9 | 0xa | 0xb) || n < 8 {
        return None;
    }
    let (double, wide, scalar) = (p2 & 0x80 != 0, p2 & 4 != 0, n & 1 != 0);
    if scalar && wide {
        return None;
    }
    // SAFETY: on x64 the CONTEXT union is always the FXSAVE area.
    let xmm: [u128; 16] = unsafe { ctx.Anonymous.FltSave.XmmRegisters }.map(|x| (x.Low as u128) | (x.High as u64 as u128) << 64);
    let upper = crate::eh::selective_avx::westmere_with_upper(|bank| bank.map(|[lo, hi]| lo as u128 | (hi as u128) << 64))?;
    let reg = usize::from((!p1 >> 7 & 1) << 3 | modrm >> 3 & 7);
    let vvvv = usize::from(!p2 >> 3 & 15);
    let element = if double { 8 } else { 4 };
    let bytes = if scalar { element } else if wide { 32 } else { 16 };
    let (third, len) = if modrm >> 6 == 3 {
        let rm = usize::from((!p1 >> 5 & 1) << 3 | modrm & 7);
        ([xmm[rm], upper[rm]], 5)
    } else {
        let (m, mlen) = vex::decode_mem(&code[4..], !p1 >> 6 & 1, !p1 >> 5 & 1)?;
        let len = 4 + mlen;
        let address = if m.rip {
            (rip as u64 + len as u64).wrapping_add(m.disp as i64 as u64)
        } else {
            m.base.map_or(0, |b| gpr[b as usize]).wrapping_add(m.index.map_or(0, |i| gpr[i as usize] << m.scale)).wrapping_add(m.disp as i64 as u64)
        };
        let mut buf = [0u8; 32];
        if !read(address, &mut buf[..bytes]) {
            return None;
        }
        ([u128::from_le_bytes(buf[..16].try_into().ok()?), u128::from_le_bytes(buf[16..].try_into().ok()?)], len)
    };
    let mxcsr = ctx.MxCsr;
    let lanes = if scalar { 1 } else { 16 / element };
    let (low, mut flags) = fma_lanes(op, double, xmm[reg], xmm[vvvv], third[0], lanes, mxcsr);
    let high = if wide {
        let (high, raised) = fma_lanes(op, double, upper[reg], upper[vvvv], third[1], lanes, mxcsr);
        flags |= raised;
        high
    } else {
        0
    };
    if flags & !(mxcsr >> 7) & 0x3f != 0 {
        return None;
    }
    crate::eh::selective_avx::westmere_with_upper(|bank| bank[reg] = [high as u64, (high >> 64) as u64])?;
    // SAFETY: as above.
    let x = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters[reg] };
    x.Low = low as u64;
    x.High = (low >> 64) as u64 as i64;
    ctx.MxCsr |= flags;
    ctx.Anonymous.FltSave.MxCsr = ctx.MxCsr;
    Some(len)
}

/// The first `lanes` elements of one 128-bit part of an FMA under `mxcsr`: `op` the opcode
/// (form in the high nibble, operation in the low), operands in instruction order; the other
/// elements are op1's. Returns the part and the flags raised.
fn fma_lanes(op: u8, double: bool, op1: u128, op2: u128, op3: u128, lanes: usize, mxcsr: u32) -> (u128, u32) {
    use crate::westmere_soft_fma as soft;
    let (f, width) = if double { (soft::DOUBLE, 64) } else { (soft::SINGLE, 32) };
    let mask = if double { u64::MAX as u128 } else { u32::MAX as u128 };
    let lane = |v: u128, i: usize| ((v >> (width * i)) & mask) as u64;
    let sign = 1u64 << (width - 1);
    let (mut out, mut flags) = (op1, 0);
    for i in 0..lanes {
        let (o1, o2, o3) = (lane(op1, i), lane(op2, i), lane(op3, i));
        let r = if let Some(&first) = [o1, o2, o3].iter().find(|&&x| f.is_nan(x)) {
            if [o1, o2, o3].iter().any(|&x| f.is_snan(x)) {
                flags |= soft::IE;
            }
            f.quiet(first)
        } else {
            let (a, b, c) = match op >> 4 { 9 => (o1, o3, o2), 0xa => (o2, o1, o3), _ => (o2, o3, o1) };
            let (negate_product, negate_addend) = match op & 0x0e { 8 => (false, false), 0xa => (false, true), 0xc => (true, false), _ => (true, true) };
            let a = if negate_product { a ^ sign } else { a };
            let c = if negate_addend { c ^ sign } else { c };
            let (r, raised) = soft::fma(f, a, b, c, mxcsr);
            flags |= raised;
            r
        };
        out = out & !(mask << (width * i)) | (r as u128) << (width * i);
    }
    (out, flags)
}

/// Single precision under the default MXCSR (round to nearest, every exception masked).
#[cfg(test)]
fn fma_ps(op: u8, op1: u128, op2: u128, op3: u128, scalar: bool) -> u128 {
    fma_lanes(op, false, op1, op2, op3, if scalar { 1 } else { 4 }, 0x1f80).0
}

#[cfg(test)]
fn fma32(a: f32, b: f32, c: f32) -> u32 {
    crate::westmere_soft_fma::fma(crate::westmere_soft_fma::SINGLE, a.to_bits() as u64, b.to_bits() as u64, c.to_bits() as u64, 0x1f80).0 as u32
}

/// Whether `show_guest` may rewrite an exception at `pc` (a stub's guest access point). When
/// the points are being written, it answers yes: the caller leaves the exception to the
/// handlers in their usual order.
pub fn claims(pc: usize) -> bool {
    match POINTS.try_read() {
        Ok(points) => points.binary_search_by_key(&pc, |point| point.0).is_ok(),
        Err(_) => true,
    }
}

/// An exception at a stub's guest access is the guest instruction's: shown there, with the
/// borrowed scratch registers put back (this handler runs on the faulting thread).
unsafe extern "system" fn show_guest(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    let context = &mut *(*info).ContextRecord;
    let pc = context.Rip as usize;
    let Ok(points) = POINTS.try_read() else { return 0 };
    let Ok(i) = points.binary_search_by_key(&pc, |point| point.0) else { return 0 };
    let (_, guest, restore) = &points[i];
    if !restore.is_empty() {
        let Ok(saved) = crate::westmere_hot_region::SCRATCH.try_with(|s| s.get().0) else { return 0 };
        let xmm = &mut context.Anonymous.FltSave.XmmRegisters;
        for &(register, slot) in restore {
            let [low, high] = saved[slot as usize];
            xmm[register as usize].Low = low;
            xmm[register as usize].High = high as i64;
        }
    }
    context.Rip = *guest as u64;
    (*(*info).ExceptionRecord).ExceptionAddress = *guest as *mut core::ffi::c_void;
    0 // EXCEPTION_CONTINUE_SEARCH
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_published_trap_point_is_claimed_and_others_are_not() {
        // Addresses no stub can have (below the first page): the test adds its own point.
        let (point, other) = (0x0000_0f10usize, 0x0000_0f18usize);
        assert!(!claims(point) && !claims(other));
        {
            let mut points = POINTS.write().unwrap();
            points.push((point, 0x1_4000_1000, Vec::new()));
            points.sort_unstable_by_key(|p| p.0);
        }
        assert!(claims(point));
        assert!(!claims(other));
        assert!(!crate::eh::first_in_line_takes_for_tests(0xC000_001D, point));
        assert!(crate::eh::first_in_line_takes_for_tests(0xC000_001D, other));
        POINTS.write().unwrap().retain(|p| p.0 != point);
    }

    #[test]
    fn only_a_rip_relative_operand_ties_a_stub_to_its_instruction() {
        let env = vex::Env { tls_index_ptr: 0x1_4000_8000, bank: 0x40, scratch: 0x240, teb: None };
        let (rip, far) = (0x1196_0000usize, 0x7ff0_0000_0000usize);
        // vpunpcklbw xmm0, xmm1, xmm4 (Bink 0x1ca4c) and vmulss xmm0, xmm0, [rcx+8]: anywhere.
        for bytes in [&[0xc5, 0xf1, 0x60, 0xc4][..], &[0xc5, 0xfa, 0x59, 0x41, 0x08]] {
            let v = vex::decode(bytes).unwrap();
            let near = stub_code(&v, &env, rip + 0x1_0000, rip + v.len).unwrap();
            let away = stub_code(&v, &env, far, rip + v.len).unwrap();
            assert_eq!(near.code.len(), away.code.len());
            assert_eq!(near.code, away.code, "no address-dependent bytes: {bytes:02x?}");
        }
        // vmovups xmm0, [rip+0x100]: only within rel32 reach.
        let v = vex::decode(&[0xc5, 0xf8, 0x10, 0x05, 0x00, 0x01, 0x00, 0x00]).unwrap();
        assert!(stub_code(&v, &env, rip + 0x1_0000, rip + v.len).is_some());
        assert!(stub_code(&v, &env, far, rip + v.len).is_none());
    }

    #[test]
    fn placement_errors_group_reasons_with_their_first_place() {
        assert_eq!(placement_errors(&[]), "no attempt made");
        let errors = [(0x1_0000, "commit".to_string()), (0x2_0000, "commit".to_string()), (0, "reach".to_string())];
        assert_eq!(placement_errors(&errors), "2× commit (first at 0x10000); 1× reach (first at 0x0)");
    }

    #[test]
    fn fma_rounds_once() {
        let f = |x: f32| x.to_bits();
        // (1+2^-23)(1-2^-23) - 1 = -2^-46: a multiply then an add gives 0.
        let u = f32::EPSILON;
        assert_eq!(fma32(1.0 + u, 1.0 - u, -1.0), f(-(2f32.powi(-46))));
        // Exact sum 1 + 2^-23 + 2^-24 - 2^-70: just below the midpoint, so 1 + 2^-23. Rounding
        // to f64 first lands on the midpoint and then to even gives 1 + 2^-22.
        let (a, b, c) = (1.0 + u, 2f32.powi(-24) * (1.0 - u), 1.0 + u);
        assert_eq!(((a as f64 * b as f64 + c as f64) as f32).to_bits(), f(1.0 + 2.0 * u));
        assert_eq!(fma32(a, b, c), f(1.0 + u));
        assert_eq!(fma32(f32::INFINITY, 0.0, 1.0), 0xffc0_0000);
        assert_eq!(fma32(2.0, 3.0, 4.0), f(10.0));
        assert_eq!(fma32(-0.0, 1.0, -0.0), f(-0.0));
        assert_eq!(fma32(f32::MAX, 2.0, -f32::MAX), f(f32::MAX));
    }

    #[test]
    fn fma_forms_take_their_operands_in_order() {
        let v = |x: [f32; 4]| x.iter().enumerate().fold(0u128, |a, (i, e)| a | (e.to_bits() as u128) << (32 * i));
        let (o1, o2, o3) = (v([1.0, 2.0, 3.0, 4.0]), v([10.0; 4]), v([100.0; 4]));
        // 231: op2*op3 + op1; 213: op2*op1 + op3; 132: op1*op3 + op2.
        assert_eq!(fma_ps(0xb8, o1, o2, o3, false), v([1001.0, 1002.0, 1003.0, 1004.0]));
        assert_eq!(fma_ps(0xa8, o1, o2, o3, false), v([110.0, 120.0, 130.0, 140.0]));
        assert_eq!(fma_ps(0x98, o1, o2, o3, false), v([110.0, 210.0, 310.0, 410.0]));
        // vfmsub231ps, vfnmadd231ps, vfnmsub231ps.
        assert_eq!(fma_ps(0xba, o1, o2, o3, false), v([999.0, 998.0, 997.0, 996.0]));
        assert_eq!(fma_ps(0xbc, o1, o2, o3, false), v([-999.0, -998.0, -997.0, -996.0]));
        assert_eq!(fma_ps(0xbe, o1, o2, o3, false), v([-1001.0, -1002.0, -1003.0, -1004.0]));
        // Scalar: element 0 only, the rest of op1 kept.
        assert_eq!(fma_ps(0xb9, o1, o2, o3, true), v([1001.0, 2.0, 3.0, 4.0]));
        // NaNs: the first in operand order, quieted; a negated form leaves it as it was.
        let nan = |bits: u32| (bits as u128) | o1 & !0xffff_ffff;
        assert_eq!(fma_ps(0xbe, nan(0x7f80_0001), (0x7fc0_0002u32 as u128) | o2, o3, true) as u32, 0x7fc0_0001);
        assert_eq!(fma_ps(0xb9, o1, (0xff80_0002u32 as u128) | o2 & !0xffff_ffff, o3, true) as u32, 0xffc0_0002);
    }

    #[test]
    fn stubs_are_placed_in_free_regions_on_either_side_within_reach() {
        // Memory: reserved from 0x2_c000_0000 to 0x3_0000_0000 (the module at 0x2_ee82_0000
        // with it); free below 0x2_c000_0000 and above 0x3_0000_0000.
        let q = |at: usize| -> Option<(usize, usize, bool)> {
            Some(if at < 0x2_c000_0000 { (0x1_0000_0000, 0x1_c000_0000, true) }
                 else if at < 0x3_0000_0000 { (0x2_c000_0000, 0x4000_0000, false) }
                 else { (0x3_0000_0000, 0x1_0000_0000, true) })
        };
        let rip = 0x2_ee82_c20e;
        let c = candidates(rip, REACH, 4, q);
        // Up: the first free granule is 0x3_0000_0000; down: the last below 0x2_c000_0000.
        assert_eq!(c, [0x3_0000_0000, 0x2_bfff_0000, 0x3_0001_0000, 0x2_bffe_0000]);
        // Free space only beyond reach below (0x1_0000_0000 region ends 3.7 GB down): up only.
        let far = |at: usize| Some(if at < 0x2_0000_0000 { (0, 0x2_0000_0000, true) } else if at < 0x3_0000_0000 { (0x2_0000_0000, 0x1_0000_0000, false) } else { (0x3_0000_0000, 0x1_0000_0000, true) });
        assert_eq!(candidates(rip, REACH, 2, far), [0x3_0000_0000, 0x3_0001_0000]);
        assert!(c.iter().all(|&a| a.abs_diff(rip) < REACH && a % GRANULE == 0));
        // Nothing free within reach: no candidates.
        let none = |_: usize| Some((0, usize::MAX, false));
        assert!(candidates(rip, REACH, 4, none).is_empty());
        // Out of reach on both sides: none either.
        assert!(candidates(rip, 0x1000_0000, 4, q).is_empty());
    }

    #[test]
    fn a_stub_returns_to_the_next_instruction_and_maps_its_access_to_the_guest() {
        // vmovhpd [rdi+0x60], xmm2 (upscaler DLL +0xc082) at a guest address, stub elsewhere.
        let v = vex::decode(&[0xc5, 0xf9, 0x17, 0x57, 0x60]).unwrap();
        let env = vex::Env { tls_index_ptr: 0x1000, bank: 0x100, scratch: 0x300, teb: None };
        let low = stub_code(&v, &env, 0x2_0000_0000, 0x1_8000_0005).unwrap();
        assert!(low.code.starts_with(&[0x66, 0x0f, 0x17, 0x57, 0x60]));
        assert!(low.code.ends_with(&[0xff, 0x25, 0, 0, 0, 0, 5, 0, 0, 0x80, 1, 0, 0, 0]));
        assert_eq!(low.faults.len(), 1);
        assert_eq!(low.faults[0].0, 0);
    }
}
