//! Exception-free stand-ins for register-form BMI1/BMI2 instructions on CPUs without BMI.
//!
//! A patched site holds `jmp rel32` to a stub (the rest of the instruction becomes INT3) and
//! the stub computes the instruction with Westmere-era integer instructions, then continues at
//! the instruction that followed. The stub keeps RAX, RCX and RDX (and, for the shift and rotate
//! forms, which leave flags unchanged, LAHF/SETO flags) in the 32 bytes below RSP without moving
//! RSP: no instruction of a stub can fault, so nothing else writes there while it runs, and every
//! stub instruction unwinds exactly as the patched guest site does. Defined flags follow the SDM; flags the SDM calls undefined (AF and PF, and SF
//! for BEXTR) are whatever the stub's last flag-writing instruction leaves.
//!
//! This file is self-contained: the bridge harness includes it by path, the loader installs it.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Andn,
    Bextr,
    Bzhi,
    Shlx,
    Shrx,
    Sarx,
    Rorx(u8),
    Blsr,
    Blsmsk,
    Blsi,
    /// MULX: `dst` the high half and `b` (vvvv) the low half of RDX * `a`, flags unchanged; with
    /// `dst == b` the high half.
    Mulx,
}

/// Operand number of the memory operand in `Bmi::a` / `Bmi::b`.
pub const MEMORY: u8 = 16;

/// A memory operand: ModRM (reg field zero), optional SIB and displacement, as encoded, plus
/// the VEX X/B extensions. A RIP-relative operand is re-encoded for the stub's position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mem {
    pub bytes: [u8; 6],
    pub len: u8,
    pub rex_xb: u8,
    pub rip_relative: bool,
}

/// A decoded instruction. Operand roles by `op`:
/// ANDN `dst = !a & b`; BEXTR/BZHI/SHLX/SHRX/SARX `a` source, `b` control/index/count;
/// RORX and BLS* use `a` only. The ModRM r/m operand is `MEMORY` for memory forms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bmi {
    pub op: Op,
    pub wide: bool,
    pub dst: u8,
    pub a: u8,
    pub b: u8,
    pub len: usize,
    pub mem: Option<Mem>,
}

/// Decode a ModRM memory operand at `code[0]` (mod != 3): its bytes and whether it may be
/// read by the stub. RSP-based operands that could reach below RSP (an index or a negative
/// displacement) are refused, because the stub keeps scratch data there.
fn decode_mem(code: &[u8], x: u8, b: u8) -> Option<Mem> {
    let modrm = *code.first()?;
    let (mode, rm) = (modrm >> 6, modrm & 7);
    let mut len = 1;
    let mut base = Some(b << 3 | rm);
    let mut index = None;
    let mut rip_relative = false;
    if rm == 4 {
        let sib = *code.get(1)?;
        len = 2;
        let i = x << 3 | (sib >> 3) & 7;
        index = (i != 4).then_some(i);
        base = Some(b << 3 | sib & 7);
        if mode == 0 && sib & 7 == 5 {
            base = None;
        }
    } else if mode == 0 && rm == 5 {
        base = None;
        rip_relative = true;
    }
    let disp_len = match mode { 1 => 1, 2 => 4, _ if rip_relative || (rm == 4 && base.is_none()) => 4, _ => 0 };
    let disp: i32 = match disp_len {
        1 => *code.get(len)? as i8 as i32,
        4 => i32::from_le_bytes(code.get(len..len + 4)?.try_into().ok()?),
        _ => 0,
    };
    len += disp_len;
    if base == Some(4) && (index.is_some() || disp < 0) {
        return None;
    }
    let mut bytes = [0u8; 6];
    bytes[..len].copy_from_slice(&code[..len]);
    bytes[0] &= !0x38;
    Some(Mem { bytes, len: len as u8, rex_xb: x << 1 | b, rip_relative })
}

/// Decode one three-byte-VEX BMI instruction at the start of `code`. VEX.L=1, RSP register
/// operands and every other encoding are refused.
pub fn decode(code: &[u8]) -> Option<Bmi> {
    let &[0xc4, p1, p2, opcode, modrm, ..] = code else { return None };
    if p2 & 4 != 0 {
        return None;
    }
    let reg = ((!p1 >> 4) & 8) | ((modrm >> 3) & 7);
    let mem = if modrm >> 6 == 3 { None } else { Some(decode_mem(&code[4..], (!p1 >> 6) & 1, (!p1 >> 5) & 1)?) };
    let rm = if mem.is_some() { MEMORY } else { ((!p1 >> 2) & 8) | (modrm & 7) };
    let vvvv = (!p2 >> 3) & 15;
    let wide = p2 & 0x80 != 0;
    let (map, pp) = (p1 & 0x1f, p2 & 3);
    let len = 4 + mem.map_or(1, |mem| mem.len as usize);
    let mut bmi = Bmi { op: Op::Andn, wide, dst: reg, a: rm, b: vvvv, len, mem };
    match (map, pp, opcode) {
        (2, 0, 0xf2) => bmi = Bmi { a: vvvv, b: rm, ..bmi },
        (2, 0, 0xf3) => {
            bmi.op = match (modrm >> 3) & 7 { 1 => Op::Blsr, 2 => Op::Blsmsk, 3 => Op::Blsi, _ => return None };
            bmi = Bmi { dst: vvvv, b: rm, ..bmi };
        }
        (2, 0, 0xf5) => bmi.op = Op::Bzhi,
        (2, 0, 0xf7) => bmi.op = Op::Bextr,
        (2, 1, 0xf7) => bmi.op = Op::Shlx,
        (2, 2, 0xf7) => bmi.op = Op::Sarx,
        (2, 3, 0xf7) => bmi.op = Op::Shrx,
        (2, 3, 0xf6) => bmi.op = Op::Mulx,
        (3, 3, 0xf0) => {
            if vvvv != 0 {
                return None;
            }
            bmi = Bmi { op: Op::Rorx(*code.get(len)?), b: rm, len: len + 1, ..bmi };
        }
        _ => return None,
    }
    if [bmi.dst, bmi.a, bmi.b].contains(&4) {
        return None;
    }
    Some(bmi)
}

/// Architectural result and flags (`(value, rflags)`) from the SDM definitions, for tests.
/// Undefined flags are returned unchanged from `flags`; compare them through `defined_flags`.
pub fn reference(bmi: &Bmi, gpr: &[u64; 16], memory: u64, flags: u64) -> (u64, u64) {
    const CF: u64 = 1;
    const ZF: u64 = 0x40;
    const SF: u64 = 0x80;
    const OF: u64 = 0x800;
    let bits = if bmi.wide { 64 } else { 32 };
    let mask = if bmi.wide { u64::MAX } else { u32::MAX as u64 };
    let operand = |n: u8| if n == MEMORY { memory } else { gpr[n as usize] } & mask;
    let (a, b) = (operand(bmi.a), operand(bmi.b));
    let low = |n: u32| if n >= 64 { u64::MAX } else { (1u64 << n) - 1 };
    let (value, cf) = match bmi.op {
        Op::Andn => (!a & b & mask, false),
        Op::Bextr => {
            let (start, len) = ((b & 0xff) as u32, ((b >> 8) & 0xff) as u32);
            let shifted = if start >= bits { 0 } else { a >> start };
            (shifted & low(len.min(bits)), false)
        }
        Op::Bzhi => {
            let n = (b & 0xff) as u32;
            if n < bits { (a & low(n), false) } else { (a, true) }
        }
        Op::Shlx => ((a << (b & (bits as u64 - 1))) & mask, false),
        Op::Shrx => (a >> (b & (bits as u64 - 1)), false),
        Op::Sarx => {
            let n = b & (bits as u64 - 1);
            let value = if bmi.wide { ((a as i64) >> n) as u64 } else { (((a as u32 as i32) >> n) as u32) as u64 };
            (value, false)
        }
        Op::Rorx(imm) => {
            let value = if bmi.wide { a.rotate_right(imm as u32 & 63) } else { (a as u32).rotate_right(imm as u32 & 31) as u64 };
            (value, false)
        }
        Op::Blsr => (a & a.wrapping_sub(1) & mask, a == 0),
        Op::Blsmsk => ((a ^ a.wrapping_sub(1)) & mask, a == 0),
        Op::Blsi => (a & a.wrapping_neg() & mask, a != 0),
        // the high half (the low half: `mulx_low`)
        Op::Mulx => (((a as u128 * (gpr[2] & mask) as u128) >> bits) as u64, false),
    };
    if matches!(bmi.op, Op::Shlx | Op::Shrx | Op::Sarx | Op::Rorx(_) | Op::Mulx) {
        return (value, flags);
    }
    let sign = value >> (bits - 1) & 1 != 0;
    let mut out = flags & !(CF | ZF | SF | OF);
    out |= if cf { CF } else { 0 } | if value == 0 { ZF } else { 0 } | if sign { SF } else { 0 };
    (value, out)
}

/// Status flags the instruction defines (all six for the flag-preserving forms).
pub fn defined_flags(op: Op) -> u64 {
    match op {
        Op::Shlx | Op::Shrx | Op::Sarx | Op::Rorx(_) | Op::Mulx => 0x8d5,
        Op::Bextr => 0x841,
        _ => 0x8c1,
    }
}

fn preserves_flags(op: Op) -> bool {
    matches!(op, Op::Shlx | Op::Shrx | Op::Sarx | Op::Rorx(_) | Op::Mulx)
}

/// MULX's low half (written to `b` before the high half to `dst`), for tests.
pub fn mulx_low(bmi: &Bmi, gpr: &[u64; 16], memory: u64) -> u64 {
    let mask = if bmi.wide { u64::MAX } else { u32::MAX as u64 };
    let a = if bmi.a == MEMORY { memory } else { gpr[bmi.a as usize] } & mask;
    (a as u128 * (gpr[2] & mask) as u128) as u64 & mask
}

/// A generated stub, the offset of each of its instructions and, for a memory form, the
/// offset of its only memory read: the one instruction that can fault, executed while every
/// register, RFLAGS and RSP still hold the guest's values.
pub struct Stub {
    pub code: Vec<u8>,
    pub boundaries: Vec<usize>,
    pub load: Option<usize>,
}

/// Scratch slots below RSP: RAX, RCX, RDX and the saved flags. RSP itself never moves, so at
/// every stub instruction the frame is exactly the guest's at the patched site.
fn slot(register: u8) -> u8 {
    (-8i8 * (register as i8 + 1)) as u8
}
const FLAGS_SLOT: u8 = 0xe0; // [rsp-32]

struct Asm {
    code: Vec<u8>,
    boundaries: Vec<usize>,
}

impl Asm {
    fn put(&mut self, bytes: &[u8]) {
        self.boundaries.push(self.code.len());
        self.code.extend_from_slice(bytes);
    }
    /// One instruction with an optional REX.W prefix for 64-bit operations.
    fn op(&mut self, wide: bool, bytes: &[u8]) {
        self.boundaries.push(self.code.len());
        if wide {
            self.code.push(0x48);
        }
        self.code.extend_from_slice(bytes);
    }
    fn load(&mut self, target: u8, source: u8) {
        if source == MEMORY {
            if target != 2 {
                self.put(&[0x48, 0x8b, 0xc2 | target << 3]); // mov target, rdx (the loaded operand)
            }
        } else if source <= 2 {
            self.put(&[0x48, 0x8b, 0x44 | target << 3, 0x24, slot(source)]);
        } else {
            self.put(&[0x48 | (source >> 3), 0x8b, 0xc0 | target << 3 | (source & 7)]);
        }
    }
    /// A rel8 jump to `label`, patched by `finish`.
    fn jump(&mut self, jumps: &mut Vec<(usize, usize)>, opcode: u8, label: usize) {
        self.put(&[opcode, 0]);
        jumps.push((self.code.len() - 1, label));
    }
}

/// Emit a stub at native address `at` that resumes at `resume`. Fails only on rel32 overflow.
pub fn emit(bmi: &Bmi, at: usize, resume: usize) -> Option<Stub> {
    emit_with(bmi, at, resume, true)
}

/// The same computation without the closing jump: execution falls through past the code.
/// `guest_next` is the guest address after the instruction (the base of a RIP-relative operand).
pub fn emit_inline(bmi: &Bmi, at: usize, guest_next: usize) -> Option<Stub> {
    emit_with(bmi, at, guest_next, false)
}

fn emit_with(bmi: &Bmi, at: usize, resume: usize, tail: bool) -> Option<Stub> {
    let w = bmi.wide;
    let bits = if w { 64 } else { 32 };
    let mut asm = Asm { code: Vec::with_capacity(96), boundaries: Vec::with_capacity(32) };
    for register in 0..3u8 {
        asm.put(&[0x48, 0x89, 0x44 | register << 3, 0x24, slot(register)]); // mov [rsp-8n], reg
    }
    let mut load = None;
    if let Some(mem) = bmi.mem {
        // mov edx/rdx, [mem]: the operand width the instruction itself reads.
        load = Some(asm.code.len());
        let mut bytes = mem.bytes[..mem.len as usize].to_vec();
        bytes[0] |= 2 << 3;
        let mut instruction = vec![0x40 | (u8::from(w) << 3) | mem.rex_xb, 0x8b];
        instruction.extend_from_slice(&bytes);
        if mem.rip_relative {
            let target = (resume as i128).checked_add(i32::from_le_bytes(bytes[1..5].try_into().ok()?) as i128)?;
            let next = at as i128 + asm.code.len() as i128 + instruction.len() as i128;
            let displacement = i32::try_from(target - next).ok()?;
            let field = instruction.len() - 4;
            instruction[field..].copy_from_slice(&displacement.to_le_bytes());
        }
        asm.put(&instruction);
    }
    if preserves_flags(bmi.op) {
        asm.put(&[0x9f]); // lahf: SF ZF AF PF CF into AH
        asm.put(&[0x0f, 0x90, 0xc0]); // seto al
        asm.put(&[0x48, 0x89, 0x44, 0x24, FLAGS_SLOT]);
    }
    let mut jumps: Vec<(usize, usize)> = Vec::new();
    let mut labels = [0usize; 2];
    match bmi.op {
        Op::Shlx | Op::Shrx | Op::Sarx => {
            asm.load(0, bmi.a);
            asm.load(1, bmi.b);
            let ext = match bmi.op { Op::Shlx => 4, Op::Shrx => 5, _ => 7 };
            asm.op(w, &[0xd3, 0xc0 | ext << 3]); // shift eax/rax, cl
        }
        Op::Rorx(imm) => {
            asm.load(0, bmi.a);
            asm.op(w, &[0xc1, 0xc8, imm]); // ror eax/rax, imm8
        }
        Op::Mulx => {
            asm.load(1, bmi.a); // the source (a memory operand: from RDX, where it was loaded)
            asm.put(&[0x48, 0x8b, 0x44, 0x24, slot(2)]); // mov rax, the guest's RDX
            asm.op(w, &[0xf7, 0xe1]); // mul ecx/rcx: EDX:EAX / RDX:RAX (32-bit halves zero-extended)
            // the low half to vvvv first: with the same register for both, the high half stays
            if bmi.b <= 2 {
                asm.put(&[0x48, 0x89, 0x44, 0x24, slot(bmi.b)]);
            } else {
                asm.put(&[0x48 | (bmi.b >> 3), 0x89, 0xc0 | (bmi.b & 7)]);
            }
            asm.put(&[0x48, 0x89, 0xd0]); // mov rax, rdx: the high half, written to dst below
        }
        Op::Andn => {
            asm.load(0, bmi.a);
            asm.load(1, bmi.b);
            asm.put(&[0x48, 0xf7, 0xd0]); // not rax
            asm.op(w, &[0x21, 0xc8]); // and eax/rax, ecx/rcx
        }
        Op::Blsr | Op::Blsmsk | Op::Blsi => {
            asm.load(0, bmi.a);
            asm.load(1, bmi.a);
            if bmi.op == Op::Blsi {
                asm.put(&[0x48, 0x89, 0xc2]); // mov rdx, rax
                asm.put(&[0x48, 0xf7, 0xda]); // neg rdx
            } else {
                asm.put(&[0x48, 0x8d, 0x50, 0xff]); // lea rdx, [rax-1]
            }
            asm.op(w, &[if bmi.op == Op::Blsmsk { 0x31 } else { 0x21 }, 0xd0]); // xor/and eax, edx
            // CF from the source (RCX) without disturbing ZF/SF/OF: jrcxz/jecxz and STC.
            let jrcxz: &[u8] = if w { &[0xe3] } else { &[0x67, 0xe3] };
            if bmi.op == Op::Blsi {
                asm.put(&[jrcxz, &[0x01]].concat()); // source zero: CF stays clear
                asm.put(&[0xf9]);
            } else {
                asm.put(&[jrcxz, &[0x02]].concat()); // source zero: stc
                asm.put(&[0xeb, 0x01]);
                asm.put(&[0xf9]);
            }
        }
        Op::Bzhi => {
            asm.load(0, bmi.a);
            asm.load(1, bmi.b);
            asm.put(&[0x0f, 0xb6, 0xc9]); // movzx ecx, cl
            asm.put(&[0x83, 0xf9, bits]); // cmp ecx, bits
            asm.jump(&mut jumps, 0x73, 0); // jae whole
            asm.put(&[0xba, 1, 0, 0, 0]); // mov edx, 1
            asm.put(&[0x48, 0xd3, 0xe2]); // shl rdx, cl
            asm.put(&[0x48, 0xff, 0xca]); // dec rdx
            asm.op(w, &[0x21, 0xd0]); // and eax/rax, edx/rdx
            asm.jump(&mut jumps, 0xeb, 1);
            labels[0] = asm.code.len();
            if !w {
                asm.put(&[0x89, 0xc0]); // mov eax, eax
            }
            asm.op(w, &[0x85, 0xc0]); // test
            asm.put(&[0xf9]); // stc
            labels[1] = asm.code.len();
        }
        Op::Bextr => {
            asm.load(0, bmi.a);
            asm.load(2, bmi.b);
            if !w {
                asm.put(&[0x89, 0xc0]); // mov eax, eax
            }
            asm.put(&[0x0f, 0xb6, 0xca]); // movzx ecx, dl (start)
            asm.put(&[0x83, 0xf9, bits]);
            asm.jump(&mut jumps, 0x72, 0); // jb shift
            asm.put(&[0x31, 0xc0]); // xor eax, eax
            asm.jump(&mut jumps, 0xeb, 1);
            labels[0] = asm.code.len();
            asm.put(&[0x48, 0xd3, 0xe8]); // shr rax, cl
            asm.put(&[0x0f, 0xb6, 0xce]); // movzx ecx, dh (length)
            asm.put(&[0x83, 0xf9, bits]);
            asm.jump(&mut jumps, 0x73, 1); // jae done
            asm.put(&[0xba, 1, 0, 0, 0]);
            asm.put(&[0x48, 0xd3, 0xe2]);
            asm.put(&[0x48, 0xff, 0xca]);
            asm.put(&[0x48, 0x21, 0xd0]); // and rax, rdx
            labels[1] = asm.code.len();
            asm.put(&[0x48, 0x85, 0xc0]); // test rax, rax: ZF, CF=OF=0
        }
    }
    for (field, label) in jumps {
        asm.code[field] = i8::try_from(labels[label] as isize - (field as isize + 1)).ok()? as u8;
    }
    // Write the destination (its slot for RAX/RCX/RDX), restore flags and scratch registers.
    if bmi.dst <= 2 {
        asm.put(&[0x48, 0x89, 0x44, 0x24, slot(bmi.dst)]);
    } else {
        asm.put(&[0x48 | (bmi.dst >> 3), 0x89, 0xc0 | (bmi.dst & 7)]);
    }
    if preserves_flags(bmi.op) {
        asm.put(&[0x48, 0x8b, 0x44, 0x24, FLAGS_SLOT]);
        asm.put(&[0x04, 0x7f]); // add al, 0x7f: OF = saved OF
        asm.put(&[0x9e]); // sahf: SF ZF AF PF CF
    }
    for register in [2u8, 1, 0] {
        asm.put(&[0x48, 0x8b, 0x44 | register << 3, 0x24, slot(register)]);
    }
    // jo/jno: an unconditional transfer that no unwinder takes for an epilogue's tail jump.
    for opcode in [0x80, 0x81].into_iter().filter(|_| tail) {
        asm.put(&[0x0f, opcode, 0, 0, 0, 0]);
        let next = at.checked_add(asm.code.len())?;
        let displacement = i32::try_from(resume as i128 - next as i128).ok()?;
        let field = asm.code.len() - 4;
        asm.code[field..].copy_from_slice(&displacement.to_le_bytes());
    }
    Some(Stub { code: asm.code, boundaries: asm.boundaries, load })
}

/// Win64 UNWIND_INFO for a stub: no unwind codes (RSP never moves), chained to the guest
/// function entry `chain` (begin, end, unwind data, relative to the stub table's base).
pub fn unwind_info(chain: [u32; 3]) -> [u8; 16] {
    let mut info = [0u8; 16];
    info[0] = 0x21; // version 1, UNW_FLAG_CHAININFO
    for (index, value) in chain.into_iter().enumerate() {
        info[4 + index * 4..8 + index * 4].copy_from_slice(&value.to_le_bytes());
    }
    info
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decodes_reference_encodings() {
        // shrx eax, ecx, edx ; shlx r9, r10, r11 ; bextr ebx, esi, edi ; blsi r8d, ecx
        let d = |bytes: &[u8]| decode(bytes).unwrap();
        assert_eq!(d(&[0xc4, 0xe2, 0x6b, 0xf7, 0xc1]), Bmi { op: Op::Shrx, wide: false, dst: 0, a: 1, b: 2, len: 5, mem: None });
        assert_eq!(d(&[0xc4, 0x42, 0xa1, 0xf7, 0xca]), Bmi { op: Op::Shlx, wide: true, dst: 9, a: 10, b: 11, len: 5, mem: None });
        assert_eq!(d(&[0xc4, 0xe2, 0x40, 0xf7, 0xde]), Bmi { op: Op::Bextr, wide: false, dst: 3, a: 6, b: 7, len: 5, mem: None });
        assert_eq!(d(&[0xc4, 0xe2, 0x38, 0xf3, 0xd9]), Bmi { op: Op::Blsi, wide: false, dst: 8, a: 1, b: 1, len: 5, mem: None });
        assert_eq!(d(&[0xc4, 0xe3, 0xfb, 0xf0, 0xc1, 0x0d]), Bmi { op: Op::Rorx(13), wide: true, dst: 0, a: 1, b: 1, len: 6, mem: None });
        // shlx r10, [r12], r13 (title 0x2157ffe): SIB with base r12
        let m = d(&[0xc4, 0x42, 0x91, 0xf7, 0x14, 0x24]);
        assert_eq!((m.op, m.wide, m.dst, m.a, m.b, m.len), (Op::Shlx, true, 10, MEMORY, 13, 6));
        assert_eq!(m.mem.unwrap(), Mem { bytes: [0x04, 0x24, 0, 0, 0, 0], len: 2, rex_xb: 1, rip_relative: false });
        // rorx eax, [rip+0x10], 3: the immediate follows the displacement
        let r = d(&[0xc4, 0xe3, 0x7b, 0xf0, 0x05, 0x10, 0, 0, 0, 3]);
        assert_eq!((r.op, r.len, r.mem.unwrap().rip_relative), (Op::Rorx(3), 10, true));
        // [rsp+8] accepted; [rsp-8] and [rsp+rax] refused
        assert!(decode(&[0xc4, 0xe2, 0x6b, 0xf7, 0x44, 0x24, 0x08]).is_some());
        assert!(decode(&[0xc4, 0xe2, 0x6b, 0xf7, 0x44, 0x24, 0xf8]).is_none());
        assert!(decode(&[0xc4, 0xe2, 0x6b, 0xf7, 0x04, 0x04]).is_none());
        // VEX.L=1, RSP operand, PDEP: refused
        assert!(decode(&[0xc4, 0xe2, 0x6f, 0xf7, 0xc1]).is_none());
        assert!(decode(&[0xc4, 0xe2, 0x6b, 0xf7, 0xc4]).is_none());
        assert!(decode(&[0xc4, 0xe2, 0x6b, 0xf5, 0xc1]).is_none());
    }

    #[test]
    fn stubs_keep_rsp_and_mark_boundaries() {
        let bmi = decode(&[0xc4, 0xe2, 0x6b, 0xf7, 0xc1]).unwrap();
        let stub = emit(&bmi, 0x1000, 0x2000).unwrap();
        assert_eq!(stub.boundaries[0], 0);
        assert!(stub.boundaries.windows(2).all(|pair| pair[0] < pair[1]));
        // Ends with jo/jno to the resume address.
        let tail = &stub.code[stub.code.len() - 12..];
        assert_eq!((tail[0], tail[1], tail[6], tail[7]), (0x0f, 0x80, 0x0f, 0x81));
        assert_eq!(0x1000 + stub.code.len() as i64 + i32::from_le_bytes(tail[8..].try_into().unwrap()) as i64, 0x2000);
        // No push, pop, call or RSP arithmetic: the frame stays the guest's.
        assert!(stub.boundaries.iter().all(|&at| !matches!(stub.code[at], 0x50..=0x5f | 0x9c | 0x9d | 0xe8 | 0xc3)));
        assert_eq!(unwind_info([1, 2, 3]), [0x21, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0]);
    }
}
