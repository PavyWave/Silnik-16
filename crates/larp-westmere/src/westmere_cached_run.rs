//! A bounded register-only run entered at a guest illegal instruction.
//! The only generated memory accesses are to XCL-owned register banks.
use super::{decode, decode_lane_scalar, decode_scalar_move, emit_bound_register, Bank, Op};
use crate::westmere_code_cache::ExecutableBlock;
use std::{cell::RefCell, collections::{HashMap, HashSet}};
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, M128A};

pub(crate) const MAX_WINDOW: usize = 96;
type CodeKey = ([u8; MAX_WINDOW], u8);
const MAX_NATIVE_RUNS: usize = 64;
const MAX_REJECTED_WINDOWS: usize = 256;

struct Run {
    native: ExecutableBlock,
    guest_len: usize,
    instructions: usize,
    zero_remaining_low: bool,
    registers: Vec<usize>,
}

#[derive(Default)]
struct RunCache {
    compiled: HashMap<CodeKey, Run>,
    rejected: HashSet<CodeKey>,
}

impl RunCache {
    fn get_or_build(&mut self, key: CodeKey, code: &[u8]) -> Option<&Run> {
        if self.compiled.contains_key(&key) { return self.compiled.get(&key); }
        if self.rejected.contains(&key) { return None; }
        if let Some(run) = build(code) {
            if self.compiled.len() == MAX_NATIVE_RUNS { self.compiled.clear(); }
            self.compiled.insert(key, run);
            self.compiled.get(&key)
        } else {
            if self.rejected.len() == MAX_REJECTED_WINDOWS { self.rejected.clear(); }
            self.rejected.insert(key);
            None
        }
    }
}

thread_local! {
    static CACHE: RefCell<RunCache> = RefCell::new(RunCache::default());
}

use std::mem::offset_of;
const GPR: [usize; 16] = [
        offset_of!(CONTEXT, Rax), offset_of!(CONTEXT, Rcx), offset_of!(CONTEXT, Rdx), offset_of!(CONTEXT, Rbx),
        offset_of!(CONTEXT, Rsp), offset_of!(CONTEXT, Rbp), offset_of!(CONTEXT, Rsi), offset_of!(CONTEXT, Rdi),
        offset_of!(CONTEXT, R8), offset_of!(CONTEXT, R9), offset_of!(CONTEXT, R10), offset_of!(CONTEXT, R11),
        offset_of!(CONTEXT, R12), offset_of!(CONTEXT, R13), offset_of!(CONTEXT, R14), offset_of!(CONTEXT, R15),
];

fn load_gpr(body: &mut Vec<u8>, src: usize, wide: bool, second: bool) {
    body.extend_from_slice(&[0x41 | (u8::from(wide) << 3) | (u8::from(second) << 2),
        0x8b, if second { 0x98 } else { 0x80 }]);
    body.extend_from_slice(&(GPR[src] as u32).to_le_bytes());
}

fn store_gpr(body: &mut Vec<u8>, dst: usize) {
    body.extend_from_slice(&[0x49, 0x89, 0x80]);
    body.extend_from_slice(&(GPR[dst] as u32).to_le_bytes());
}

fn save_flags(body: &mut Vec<u8>, mask: u32) {
    // Capture OF and LAHF bits after the result has been written. Neither
    // RDX (the upper-YMM bank) nor R8 (the context pointer) is clobbered.
    body.extend_from_slice(&[0x41, 0x0f, 0x90, 0xc1, 0x9f, 0x0f, 0xb6, 0xc4]);
    body.extend_from_slice(&[0x45, 0x0f, 0xb6, 0xc9, 0x41, 0xc1, 0xe1, 0x0b, 0x44, 0x09, 0xc8]);
    body.push(0x25);
    body.extend_from_slice(&mask.to_le_bytes());
    let flags_offset = (offset_of!(CONTEXT, EFlags) as u32).to_le_bytes();
    body.extend_from_slice(&[0x41, 0x81, 0xa0]);
    body.extend_from_slice(&flags_offset);
    body.extend_from_slice(&(!mask).to_le_bytes());
    body.extend_from_slice(&[0x41, 0x09, 0x80]);
    body.extend_from_slice(&flags_offset);
}

fn emit_bmi(code: &[u8], body: &mut Vec<u8>) -> Option<usize> {
    use super::super::westmere_runtime::bmi::{decode, Op};
    let instruction = decode(code)?;
    let dst = usize::from(instruction.dst);
    let src = usize::from(instruction.rm_register?);
    if dst == 4 { return None; }
    let wide = instruction.wide;
    match instruction.op {
        Op::Rorx => {
            let immediate = *code.get(5)?;
            load_gpr(body, src, wide, false);
            if wide { body.push(0x48); }
            body.extend_from_slice(&[0xc1, 0xc8, immediate]); // ROR EAX/RAX, imm8
            store_gpr(body, dst);
            Some(6)
        }
        Op::Andn => {
            let lhs = usize::from(instruction.vex_src);
            load_gpr(body, lhs, wide, false);
            load_gpr(body, src, wide, true);
            if wide { body.push(0x48); }
            body.extend_from_slice(&[0xf7, 0xd0]); // NOT EAX/RAX
            body.extend_from_slice(&[if wide { 0x4c } else { 0x44 }, 0x21, 0xd8]); // AND with R11
            store_gpr(body, dst);
            save_flags(body, 0x8c1);
            Some(5)
        }
        _ => None,
    }
}

fn project_register(registers: &mut Vec<usize>, guest: usize) -> Option<u8> {
    let slot = registers.iter().position(|&reg| reg == guest).unwrap_or(registers.len());
    if slot >= 4 { return None; }
    if slot == registers.len() { registers.push(guest); }
    Some(slot as u8)
}

fn emit_lane_extract(code: &[u8], registers: &mut Vec<usize>, body: &mut Vec<u8>) -> Option<usize> {
    let lane = decode_lane_scalar(code)?;
    if lane.insert || lane.memory { return None; }
    let (source, destination) = if lane.reverse { (lane.rm, lane.reg) } else { (lane.reg, lane.rm) };
    if destination == 4 { return None; }
    let immediate = *code.get(lane.pos)?;
    if !lane.reverse && !std::is_x86_feature_detected!("sse4.1") { return None; }
    let slot = project_register(registers, source)?;
    body.push(0x66);
    if lane.reverse {
        body.extend_from_slice(&[0x0f, 0xc5, 0xc0 | slot, immediate]); // PEXTRW EAX,XMM,imm8
    } else {
        if lane.size == 8 { body.push(0x48); }
        let opcode = match lane.size { 1 => 0x14, 2 => 0x15, _ => 0x16 };
        // PEXTRD also implements the bitwise extraction performed by EXTRACTPS.
        body.extend_from_slice(&[0x0f, 0x3a, opcode, 0xc0 | slot << 3, immediate]);
    }
    store_gpr(body, destination);
    Some(lane.pos + 1)
}

fn emit_scalar_move(code: &[u8], registers: &mut Vec<usize>, body: &mut Vec<u8>) -> Option<usize> {
    let mov = decode_scalar_move(code)?;
    if mov.memory || mov.op > 1 || (mov.op == 1 && mov.rm == 4) { return None; }
    let slot = project_register(registers, mov.reg)?;
    if mov.op == 0 {
        // Load the guest GPR from CONTEXT. MOVD/Q clears the rest of the low
        // lane; clear the architectural upper lane using the guest register index.
        body.extend_from_slice(&[0x66, if mov.size == 8 { 0x49 } else { 0x41 }, 0x0f, 0x6e, 0x80 | slot << 3]);
        body.extend_from_slice(&(GPR[mov.rm] as u32).to_le_bytes());
        body.extend_from_slice(&[0x66, 0x0f, 0xef, 0xe4, 0xf3, 0x0f, 0x7f, 0xa2]);
        body.extend_from_slice(&((mov.reg as u32) * 16).to_le_bytes());
    } else {
        // MOVD to EAX zero-extends before committing the full guest GPR.
        body.push(0x66);
        if mov.size == 8 { body.push(0x48); }
        body.extend_from_slice(&[0x0f, 0x7e, 0xc0 | slot << 3]);
        store_gpr(body, mov.rm);
    }
    Some(mov.len)
}

fn emit_integer(code: &[u8], guest_offset: usize, body: &mut Vec<u8>) -> Option<usize> {
    let (rex, opcode_at) = match *code.first()? {
        prefix @ 0x40..=0x4f => (prefix, 1),
        _ => (0, 0),
    };
    let opcode = *code.get(opcode_at)?;
    let wide = rex & 8 != 0;
    let store = |body: &mut Vec<u8>, dst: usize| {
        body.extend_from_slice(&[0x49, 0x89, 0x80]); // CONTEXT[dst] <- RAX
        body.extend_from_slice(&(GPR[dst] as u32).to_le_bytes());
    };
    if (0xb8..=0xbf).contains(&opcode) {
        let dst = ((opcode & 7) | ((rex & 1) << 3)) as usize;
        if dst == 4 { return None; }
        let end = opcode_at + if wide { 9 } else { 5 };
        let imm = code.get(opcode_at + 1..end)?;
        if wide { body.push(0x48); }
        body.push(0xb8); // MOV EAX/RAX, imm
        body.extend_from_slice(imm);
        store(body, dst);
        return Some(end);
    }
    let modrm = *code.get(opcode_at + 1)?;
    let mode = modrm >> 6;
    let reg = (((modrm >> 3) & 7) | ((rex & 4) << 1)) as usize;
    let base = ((modrm & 7) | ((rex & 1) << 3)) as usize;
    let mut used = opcode_at + 2;
    if mode == 3 && matches!(opcode, 0x01 | 0x03 | 0x09 | 0x0b | 0x21 | 0x23 | 0x31 | 0x33) {
        let (dst, src) = if opcode & 2 != 0 { (reg, base) } else { (base, reg) };
        if dst == 4 { return None; }
        load_gpr(body, dst, wide, false);
        load_gpr(body, src, wide, true);
        body.extend_from_slice(&[if wide { 0x4c } else { 0x44 }, opcode & !2, 0xd8]);
        store_gpr(body, dst);
        save_flags(body, if opcode & !2 == 1 { 0x8d5 } else { 0x8c5 });
        return Some(used);
    }
    if opcode == 0xc7 && mode == 3 && modrm & 0x38 == 0 && base != 4 {
        let imm = code.get(used..used + 4)?;
        if wide { body.push(0x48); }
        body.extend_from_slice(&[0xc7, 0xc0]); // MOV EAX/RAX, imm32
        body.extend_from_slice(imm);
        store(body, base);
        return Some(used + 4);
    }
    let (dst, src, displacement) = match opcode {
        0x89 if mode == 3 => (base, reg, None),
        0x8b if mode == 3 => (reg, base, None),
        0x8d if modrm & 7 != 4 => {
            let (disp, size) = match mode {
                0 if modrm & 7 != 5 => (0, 0),
                1 => (*code.get(used)? as i8 as i32, 1),
                0 | 2 => (i32::from_le_bytes(code.get(used..used + 4)?.try_into().ok()?), 4),
                _ => return None,
            };
            used += size;
            let src = if mode == 0 && modrm & 7 == 5 { 16 } else { base };
            (reg, src, Some(disp))
        }
        _ => return None,
    };
    if dst == 4 { return None; } // do not change guest RSP in a cached run
    body.extend_from_slice(&[if wide || displacement.is_some() { 0x49 } else { 0x41 }, 0x8b, 0x80]);
    let source_offset = if src == 16 { offset_of!(CONTEXT, Rip) } else { GPR[src] };
    body.extend_from_slice(&(source_offset as u32).to_le_bytes());
    if src == 16 {
        // Advance the runtime guest RIP to the end of this LEA, not the RX cache RIP.
        body.extend_from_slice(&[0x48, 0x8d, 0x40, (guest_offset + used) as u8]);
    }
    if let Some(disp) = displacement {
        if wide { body.push(0x48); }
        body.extend_from_slice(&[0x8d, 0x80]); // LEA EAX/RAX, [RAX + disp32]
        body.extend_from_slice(&disp.to_le_bytes());
    }
    store(body, dst);
    Some(used)
}

fn build(mut guest: &[u8]) -> Option<Run> {
    let mut body = Vec::new();
    let mut registers = Vec::new();
    let mut guest_len = 0;
    let mut instructions = 0;
    let mut translated_instructions = 0;
    let mut admitted = None;
    let mut zero_remaining_low = false;
    loop {
        let Some(mut decoded) = decode(guest) else {
            if let Some(len) = emit_bmi(guest, &mut body)
                .or_else(|| emit_scalar_move(guest, &mut registers, &mut body))
                .or_else(|| emit_lane_extract(guest, &mut registers, &mut body))
            {
                guest = &guest[len..];
                guest_len += len;
                instructions += 1;
                translated_instructions += 1;
                if translated_instructions >= 2 { admitted = Some((body.len(), guest_len, instructions)); }
                continue;
            }
            if translated_instructions == 0 { break; }
            let Some(len) = emit_integer(guest, guest_len, &mut body) else { break; };
            guest = &guest[len..];
            guest_len += len;
            instructions += 1;
            continue;
        };
        let mut slots = [0; 3];
        if decoded.op == Op::ZeroAll {
            // Do not clobber physical nonvolatile XMMs in a Win64 callee.
            zero_remaining_low = true;
            for slot in 0..4u8 { body.extend_from_slice(&[0x66, 0x0f, 0xef, 0xc0 | (slot << 3) | slot]); }
            decoded.op = Op::ZeroUpper;
        } else if decoded.op != Op::ZeroUpper {
            let mut assigned = registers.clone();
            let used = if decoded.op == Op::Move { 2 } else { 3 };
            for (slot, reg) in slots.iter_mut().zip([decoded.dst, decoded.a, decoded.b]).take(used) {
                *slot = assigned.iter().position(|&item| item == reg).unwrap_or_else(|| {
                    assigned.push(reg);
                    assigned.len() - 1
                });
            }
            if assigned.len() > 4 { break; }
            registers = assigned;
        }
        body.extend_from_slice(&emit_bound_register(decoded, slots, 2, [4, 5])?);
        guest = &guest[decoded.len..];
        guest_len += decoded.len;
        instructions += 1;
        translated_instructions += 1;
        if translated_instructions >= 2 { admitted = Some((body.len(), guest_len, instructions)); }
    }
    let (native_len, guest_len, instructions) = admitted?;
    body.truncate(native_len); // let trailing ordinary instructions resume natively
    const _: () = assert!(std::mem::size_of::<M128A>() == 16);
    let mut native = Vec::new();
    for opcode in [0x6f, 0x7f] {
        if opcode == 0x7f { native.extend_from_slice(&body); }
        for (slot, &reg) in registers.iter().enumerate() {
            native.extend_from_slice(&[0xf3, 0x0f, opcode, 0x81 | ((slot as u8) << 3)]);
            native.extend_from_slice(&((reg as u32) * 16).to_le_bytes());
        }
    }
    native.push(0xc3);
    let native = unsafe { ExecutableBlock::publish(&native) }.ok()?;
    Some(Run { native, guest_len, instructions, zero_remaining_low, registers })
}

pub(super) fn execute(code: &[u8], ctx: &mut CONTEXT, upper: &mut Bank) -> Option<(usize, usize)> {
    if !(6..=MAX_WINDOW).contains(&code.len()) { return None; }
    let mut window = [0; MAX_WINDOW];
    window[..code.len()].copy_from_slice(code);
    let key = (window, code.len() as u8);
    CACHE.try_with(|cache| {
        let mut cache = cache.try_borrow_mut().ok()?;
        let run = cache.get_or_build(key, code)?;
        let entry: unsafe extern "system" fn(*mut M128A, *mut Bank, *mut CONTEXT) =
            unsafe { std::mem::transmute(run.native.entry()) };
        let ptr = std::ptr::from_mut(ctx);
        unsafe { entry(std::ptr::addr_of_mut!((*ptr).Anonymous.FltSave.XmmRegisters).cast(), upper, ptr) };
        if run.zero_remaining_low {
            let lo = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters };
            for (reg, value) in lo.iter_mut().enumerate() {
                if !run.registers.contains(&reg) { *value = M128A { Low: 0, High: 0 }; }
            }
        }
        Some((run.guest_len, run.instructions))
    }).ok().flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejected_windows_do_not_evict_a_compiled_run() {
        let mut cache = RunCache::default();
        let code = [0xc5, 0xf9, 0xef, 0xc0, 0xc5, 0xf9, 0xef, 0xc0];
        let mut key = ([0; MAX_WINDOW], code.len() as u8);
        key.0[..code.len()].copy_from_slice(&code);
        let entry = cache.get_or_build(key, &code).unwrap().native.entry();
        for value in 0..=MAX_REJECTED_WINDOWS {
            let mut code = [0x90; MAX_WINDOW];
            code[1..3].copy_from_slice(&(value as u16).to_le_bytes());
            assert!(cache.get_or_build((code, MAX_WINDOW as u8), &code).is_none());
        }
        assert_eq!(cache.rejected.len(), 1);
        assert_eq!(cache.compiled.get(&key).unwrap().native.entry(), entry);
        assert_eq!(cache.get_or_build(key, &code).unwrap().native.entry(), entry);
    }
}
