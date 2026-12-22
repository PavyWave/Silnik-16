//! Experimental register-only AVX/AVX2 emulation for non-AVX x86-64 hosts.
//! Not a complete CPU emulator; unknown instructions must fault normally.

type Half = [u64; 2];
pub(crate) type Bank = [Half; 16];

/// The upper-half bank as the thread holds it: 16-byte aligned, so no entry straddles a cache
/// line (a line-split load or store is slow on Westmere, and a split store does not forward to
/// the load after it) and lowered code may use an entry as an aligned SSE memory operand.
/// (Unaligned, the `RefCell`'s borrow flag put the bank at 8 mod 16: four of its sixteen entries
/// crossed a line.)
#[repr(C, align(16))]
pub(crate) struct AlignedBank(pub(crate) Bank);

impl std::ops::Deref for AlignedBank {
    type Target = Bank;
    fn deref(&self) -> &Bank {
        &self.0
    }
}

impl std::ops::DerefMut for AlignedBank {
    fn deref_mut(&mut self) -> &mut Bank {
        &mut self.0
    }
}

#[path = "westmere_cached_run.rs"]
mod cached_run;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op { ZeroUpper, ZeroAll, Move, And, AndNot, Or, Xor, Packed(u8), PermuteQwords(u8), ShuffleWords { high: bool, control: u8 }, TransferHalf { insert: bool, high: bool }, Broadcast { dword: bool } }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Decoded { op: Op, dst: usize, a: usize, b: usize, wide: bool, len: usize }

fn decode(c: &[u8]) -> Option<Decoded> {
    if let Some((broadcast, len)) = tls_broadcast(c) {
        if !broadcast.memory && matches!(broadcast.size, 4 | 8) {
            return Some(Decoded { op: Op::Broadcast { dword: broadcast.size == 4 },
                dst: broadcast.dst, a: broadcast.src, b: broadcast.src, wide: broadcast.wide, len });
        }
    }
    if let Some((insert, high, [dst, lhs, rhs])) = tls_half_transfer(c) {
        return Some(Decoded { op: Op::TransferHalf { insert, high }, dst: dst.into(),
            a: lhs.into(), b: rhs.into(), wide: insert, len: 6 });
    }
    if let [0xc4, extension, 0xfd, 0x00 | 0x01, modrm @ 0xc0..=0xff, control, ..] = *c {
        if extension & 31 == 3 {
            let dst = usize::from(((modrm >> 3) & 7) | ((!extension & 0x80) >> 4));
            let src = usize::from((modrm & 7) | ((!extension & 0x20) >> 2));
            return Some(Decoded { op: Op::PermuteQwords(control), dst, a: src, b: src, wide: true, len: 6 });
        }
    }
    let (p, r, b_ext, i, map) = match *c.first()? {
        0xc5 => { let p = *c.get(1)?; (p, if p & 0x80 == 0 { 8 } else { 0 }, 0, 2, 1) }
        0xc4 => { let q = *c.get(1)?; if !matches!(q & 31, 1 | 2) { return None; }
            (*c.get(2)?, if q & 0x80 == 0 { 8 } else { 0 }, if q & 0x20 == 0 { 8 } else { 0 }, 3, q & 31) }
        _ => return None,
    };
    let pp = p & 3;
    let wide = p & 4 != 0;
    let a = ((!p >> 3) & 15) as usize;
    let opcode = *c.get(i)?;
    if opcode == 0x77 {
        // Only canonical two-byte VEX forms, no operands.
        if i != 2 || !matches!(p, 0xf8 | 0xfc) { return None; }
        return Some(Decoded { op: if wide { Op::ZeroAll } else { Op::ZeroUpper }, dst: 0, a: 0, b: 0, wide, len: i + 1 });
    }
    let m = *c.get(i+1)?;
    if m >> 6 != 3 { return None; } // memory operands deliberately unsupported
    let reg = ((m >> 3) & 7) as usize + r;
    let rm = (m & 7) as usize + b_ext;
    if map == 1 && opcode == 0x70 && a == 0 && matches!(pp, 2 | 3) {
        let control = *c.get(i + 2)?;
        return Some(Decoded { op: Op::ShuffleWords { high: pp == 2, control },
            dst: reg, a: rm, b: rm, wide, len: i + 3 });
    }
    if map == 2 {
        return (pp == 1 && p & 0x80 == 0 && matches!(opcode, 0x29 | 0x37)).then_some(Decoded {
            op: Op::Packed(opcode), dst: reg, a, b: rm, wide, len: i + 2,
        });
    }
    let (op, dst, lhs, rhs) = match (pp, opcode) {
        (0 | 1, 0x10 | 0x28) | (1 | 2, 0x6f) if a == 0 => (Op::Move, reg, rm, 0),
        (0 | 1, 0x11 | 0x29) | (1 | 2, 0x7f) if a == 0 => (Op::Move, rm, reg, 0),
        (0 | 1, 0x54) | (1, 0xdb) => (Op::And, reg, a, rm),
        (0 | 1, 0x55) | (1, 0xdf) => (Op::AndNot, reg, a, rm),
        (0 | 1, 0x56) | (1, 0xeb) => (Op::Or, reg, a, rm),
        (0 | 1, 0x57) | (1, 0xef) => (Op::Xor, reg, a, rm),
        (1, op) if packed_opcode(op) => (Op::Packed(op), reg, a, rm),
        _ => return None,
    };
    Some(Decoded { op, dst, a: lhs, b: rhs, wide, len: i+2 })
}

fn apply(d: Decoded, lo: &mut Bank, hi: &mut Bank) {
    if d.op == Op::ZeroUpper || d.op == Op::ZeroAll {
        *hi = [[0; 2]; 16];
        if d.op == Op::ZeroAll { *lo = [[0; 2]; 16]; }
        return;
    }
    if let Op::PermuteQwords(control) = d.op {
        let source = [lo[d.a][0], lo[d.a][1], hi[d.a][0], hi[d.a][1]];
        let result: [u64; 4] = std::array::from_fn(|i| source[usize::from((control >> (i * 2)) & 3)]);
        lo[d.dst] = [result[0], result[1]];
        hi[d.dst] = [result[2], result[3]];
        return;
    }
    if let Op::ShuffleWords { high, control } = d.op {
        let shuffle = |mut lane: Half| {
            let word = &mut lane[usize::from(high)];
            let original = *word;
            *word = (0..4).map(|i| ((original >> (((control >> (2 * i)) & 3) * 16)) & 0xffff) << (i * 16)).sum();
            lane
        };
        lo[d.dst] = shuffle(lo[d.a]);
        hi[d.dst] = if d.wide { shuffle(hi[d.a]) } else { [0; 2] };
        return;
    }
    if let Op::TransferHalf { insert, high } = d.op {
        let (low, upper) = match (insert, high) {
            (true, true) => (lo[d.a], lo[d.b]),
            (true, false) => (lo[d.b], hi[d.a]),
            (false, true) => (hi[d.a], [0; 2]),
            (false, false) => (lo[d.a], [0; 2]),
        };
        lo[d.dst] = low;
        hi[d.dst] = upper;
        return;
    }
    if let Op::Broadcast { dword } = d.op {
        let mut word = lo[d.a][0];
        if dword { word = u64::from(word as u32) * 0x1_0000_0001; }
        lo[d.dst] = [word; 2];
        hi[d.dst] = if d.wide { [word; 2] } else { [0; 2] };
        return;
    }
    fn calc(op: Op, a: Half, b: Half) -> Half {
        if let Op::Packed(opcode) = op { return packed_half(opcode, a, b); }
        let f = |x: u64, y: u64| match op {
            Op::Move => x, Op::And => x & y, Op::AndNot => !x & y,
            Op::Or => x | y, Op::Xor => x ^ y, _ => unreachable!(),
        };
        [f(a[0], b[0]), f(a[1], b[1])]
    }
    let low = calc(d.op, lo[d.a], lo[d.b]);
    let high = if d.wide { calc(d.op, hi[d.a], hi[d.b]) } else { [0;2] };
    lo[d.dst] = low;
    hi[d.dst] = high;
}

/// Lower register-only AVX with RDX bound to the thread's shadow bank.
/// XMM4 and XMM5 are available only in regions which have proved them dead.
/// VZEROALL is handled by the caller to preserve the Win64 host ABI.
pub(crate) fn lower_bound_register(code: &[u8]) -> Option<(usize, Vec<u8>)> {
    let d = decode(code)?;
    Some((d.len, emit_bound_register(d, [d.dst, d.a, d.b], 2, [4, 5])?))
}

pub(crate) fn tls_register_operands(code: &[u8]) -> Option<(usize, [usize; 3])> {
    if let Some((len, _, _, _, _, _)) = direct_bmi(code) { return Some((len, [16; 3])); }
    if let Some(instruction) = tls_integer_register(code) { return Some((instruction.bytes.len(), [16; 3])); }
    if let Some(memory) = tls_integer_memory(code) { return Some((memory.len, [16; 3])); }
    if let Some(load) = tls_wide_load(code) {
        let lhs = load.packed.map_or(load.dst, |(_, lhs)| lhs);
        return Some((load.len, [load.dst, lhs, lhs].map(usize::from)));
    }
    if let Some((_, _, regs)) = tls_half_transfer(code) { return Some((6, regs.map(usize::from))); }
    if let Some(store) = tls_scalar_store(code) {
        return Some((store.len, [usize::from(store.reg), 16, 16]));
    }
    if let Some(mov) = tls_scalar_register_move(code) {
        return Some((mov.len, [mov.reg, if mov.op >= 2 { mov.rm } else { mov.reg }, mov.reg]));
    }
    if let Some(lane) = tls_lane_register(code) {
        let vector = if lane.reverse { lane.rm } else { lane.reg };
        return Some((lane.pos + 1, [vector, if lane.insert { lane.lhs } else { vector }, vector]));
    }
    if let Some((len, _, registers)) = tls_scalar_merge(code) {
        return Some((len, registers.map(usize::from)));
    }
    if let Some(vector) = tls_shuffle_dwords(code) {
        return Some((vector.0, [vector.1 as usize, vector.2 as usize, 16]));
    }
    if let Some(vector) = tls_widen_signed_bytes(code) {
        return Some((vector.len, [vector.dst.into(), if vector.memory { 16 } else { vector.src.into() }, 16]));
    }
    if let Some((d, len)) = tls_broadcast(code) {
        return Some((len, [d.dst, if d.memory { d.dst } else { d.src }, d.dst]));
    }
    if let Some(instruction) = tls_vector_operand(code) {
        let lhs = instruction.reg as usize;
        let rhs = if code[instruction.operand] >> 6 == 3 {
            ((code[instruction.operand] & 7) | ((!instruction.extension & 0x20) >> 2)) as usize
        } else { lhs };
        return Some((instruction.len, [lhs, rhs, lhs]));
    }
    let d = decode(code)?;
    if d.op == Op::ZeroAll { return None; }
    Some((d.len, [d.dst, d.a, d.b]))
}

fn direct_bmi(code: &[u8]) -> Option<(usize, bool, u8, Option<u8>, u8, super::westmere_runtime::bmi::Op)> {
    use super::westmere_runtime::bmi::{decode, Op};
    let instruction = decode(code)?;
    let dst = instruction.dst;
    let src = instruction.rm_register;
    let lhs = match instruction.op {
        Op::Rorx => instruction.dst,
        Op::Andn | Op::Shlx | Op::Shrx | Op::Sarx => instruction.vex_src,
        _ => return None,
    };
    let operand_len = if src.is_some() { 1 } else { tls_memory_len(code[1], &code[4..])? };
    let len = 4 + operand_len + usize::from(instruction.op == Op::Rorx);
    code.get(..len)?;
    // Guest RBX/RSI/RDI are saved in the direct frame. RSP needs a separate
    // representation because it determines the stack and unwind state.
    if [Some(dst), src, Some(lhs)].into_iter().flatten().any(|r| r == 4) { return None; }
    Some((len, instruction.wide, dst, src, lhs, instruction.op))
}

fn tls_saved_gpr(register: u8) -> Option<u8> {
    // RDI points to the saved RDI, RSI and RBX from the entry prologue.
    match register { 7 => Some(0), 6 => Some(8), 3 => Some(16), _ => None }
}

fn lower_direct_bmi(code: &[u8], [low, high]: [u8; 2], frame_bias: i32) -> Option<(usize, Vec<u8>, Option<(i32, usize)>)> {
    use super::westmere_runtime::bmi::Op;
    let (len, wide, dst, src, lhs, op) = direct_bmi(code)?;
    let mut body = Vec::new();
    let mut rip_fixup = None;
    let mov_gpr_xmm = |body: &mut Vec<u8>, opcode, xmm: u8, gpr: u8| {
        if let Some(offset) = tls_saved_gpr(gpr) {
            let (prefix, opcode) = if opcode == 0x7e {
                // Store a full qword, including the zero-extended 32-bit result.
                (0x66, 0xd6)
            } else if wide { (0xf3, 0x7e) } else { (0x66, 0x6e) };
            body.extend_from_slice(&[prefix, 0x0f, opcode, 0x47 | (xmm << 3), offset]);
            return;
        }
        body.extend_from_slice(&[0x66, 0x40 | (u8::from(wide) << 3) | (gpr >> 3), 0x0f, opcode,
            0xc0 | (xmm << 3) | (gpr & 7)]);
    };
    let mut load_rm = |body: &mut Vec<u8>, xmm| -> Option<()> {
        if let Some(src) = src {
            mov_gpr_xmm(body, 0x6e, xmm, src);
        } else {
            let (prefix, opcode) = if wide { (0xf3, 0x7e) } else { (0x66, 0x6e) };
            let operand_end = len - usize::from(op == Op::Rorx);
            let operand = &code[4..operand_end];
            emit_tls_operand(body, operand, code[1], xmm, prefix, opcode, frame_bias)?;
            if operand[0] & 0xc7 == 5 {
                rip_fixup = Some((i32::from_le_bytes(operand[1..5].try_into().ok()?), body.len()));
            }
        }
        Some(())
    };
    if op == Op::Rorx {
        let immediate = code[len - 1];
        load_rm(&mut body, low)?;
        let width = if wide { 64 } else { 32 };
        let count = immediate & (width - 1);
        if count != 0 {
            body.extend_from_slice(&[0x66, 0x0f, 0x6f, 0xc0 | (high << 3) | low]); // MOVDQA
            let shift = if wide { 0x73 } else { 0x72 };
            body.extend_from_slice(&[0x66, 0x0f, shift, 0xd0 | low, count]); // PSRL
            body.extend_from_slice(&[0x66, 0x0f, shift, 0xf0 | high, width - count]); // PSLL
            body.extend_from_slice(&[0x66, 0x0f, 0xeb, 0xc0 | (low << 3) | high]); // POR
        }
    } else if op == Op::Andn {
        mov_gpr_xmm(&mut body, 0x6e, low, lhs);
        load_rm(&mut body, high)?;
        body.extend_from_slice(&[0x66, 0x0f, 0xdf, 0xc0 | (low << 3) | high]); // PANDN
    } else {
        let opcode = match op {
            Op::Shlx => if wide { 0xf3 } else { 0xf2 },
            Op::Shrx => if wide { 0xd3 } else { 0xd2 },
            Op::Sarx => if wide { 0xd3 } else { 0xe2 },
            _ => return None,
        };
        load_rm(&mut body, low)?;
        if wide && op == Op::Sarx {
            // Arithmetic shift = logical shift of the biased value minus the shifted bias.
            // Pack both qwords together so they share the same variable shift.
            body.extend_from_slice(&[0x66, 0x0f, 0x76, 0xc0 | (high << 3) | high]); // PCMPEQD
            body.extend_from_slice(&[0x66, 0x0f, 0x73, 0xf0 | high, 63]); // PSLLQ
            body.extend_from_slice(&[0x66, 0x0f, 0xef, 0xc0 | (low << 3) | high]); // PXOR
            body.extend_from_slice(&[0x66, 0x0f, 0x6c, 0xc0 | (low << 3) | high]); // PUNPCKLQDQ
        }
        mov_gpr_xmm(&mut body, 0x6e, high, lhs);
        // BMI masks counts to the operand width. SSE2 saturates oversized counts.
        let trim = if wide { 58 } else { 59 };
        body.extend_from_slice(&[0x66, 0x0f, 0x73, 0xf0 | high, trim]); // PSLLQ
        body.extend_from_slice(&[0x66, 0x0f, 0x73, 0xd0 | high, trim]); // PSRLQ
        body.extend_from_slice(&[0x66, 0x0f, opcode, 0xc0 | (low << 3) | high]);
        if wide && op == Op::Sarx {
            body.extend_from_slice(&[0x66, 0x0f, 0x70, 0xc0 | (high << 3) | low, 0xee]); // PSHUFD
            body.extend_from_slice(&[0x66, 0x0f, 0xfb, 0xc0 | (low << 3) | high]); // PSUBQ
        }
    }
    mov_gpr_xmm(&mut body, 0x7e, low, dst);
    if op == Op::Andn {
        // ANDN defines CF=OF=0 and ZF/SF from the result. AF/PF are undefined.
        if let Some(offset) = tls_saved_gpr(dst) {
            body.extend_from_slice(&[0x40 | (u8::from(wide) << 3), 0xf7, 0x47, offset, 0xff, 0xff, 0xff, 0xff]);
        } else {
            body.extend_from_slice(&[0x40 | (u8::from(wide) << 3) | ((dst >> 3) * 5), 0x85,
                0xc0 | ((dst & 7) << 3) | (dst & 7)]);
        }
    }
    Some((len, body, rip_fixup))
}

pub(crate) fn lower_tls_register(code: &[u8], scratch: [u8; 2], frame_bias: i32) -> Option<(usize, Vec<u8>, Option<(i32, usize)>)> {
    lower_tls_register_checked(code, scratch, frame_bias, None)
}

fn tls_rip_lea(code: &[u8]) -> Option<(u8, i32)> {
    let [rex @ (0x48 | 0x4c), 0x8d, modrm, a, b, c, d, ..] = code else { return None; };
    let dst = (modrm >> 3 & 7) | ((rex & 4) << 1);
    (modrm & 0xc7 == 5 && dst != 4 && tls_saved_gpr(dst).is_none())
        .then_some((dst, i32::from_le_bytes([*a, *b, *c, *d])))
}

pub(crate) fn lower_tls_register_checked(code: &[u8], scratch: [u8; 2], frame_bias: i32,
    bounds: Option<StackIndexBounds>) -> Option<(usize, Vec<u8>, Option<(i32, usize)>)> {
    if let Some((_, disp)) = tls_rip_lea(code) {
        return Some((7, code[..7].to_vec(), Some((disp, 7))));
    }
    if let Some((native, _)) = tls_native_address_instruction(code) {
        return Some((native.len(), native.to_vec(), None));
    }
    if let Some(native) = tls_byte_passthrough(code) {
        return Some((native.len(), native.to_vec(), None));
    }
    if let Some(lowered) = lower_direct_bmi(code, scratch, frame_bias) { return Some(lowered); }
    if let Some(instruction) = tls_integer_register(code) {
        return Some((instruction.bytes.len(), instruction.lower(scratch), None));
    }
    if let Some(address) = tls_saved_address_instruction(code) {
        let mut output = vec![0x48, 0x8b, 0x77, address.slot]; // Guest address component into host RSI.
        let (opcode, rex) = (address.opcode, address.rex);
        let modrm = address.modrm;
        let saved = tls_saved_gpr(address.reg);
        let host = if saved.is_some() { 6 } else { address.reg };
        let encoded_reg = if opcode == 0xc7 {
            output.extend_from_slice(&[rex, opcode]);
            0
        } else if let Some(slot) = saved.filter(|_| opcode == 0x89) {
            let temp = scratch[0];
            output.extend_from_slice(&[0x66, 0x40 | (rex & 8), 0x0f, 0x6e,
                0x47 | (temp << 3), slot]);
            output.extend_from_slice(&[0x66, rex, 0x0f, 0x7e]);
            temp
        } else {
            output.extend_from_slice(&[rex | ((host >> 3) << 2), opcode]);
            host
        };
        output.push(modrm | ((encoded_reg & 7) << 3));
        output.extend(address.sib);
        output.extend_from_slice(&code[address.tail..address.len]);
        if let Some(slot) = saved.filter(|_| matches!(opcode, 0x8b | 0x8d)) {
            output.extend_from_slice(&[0x48, 0x89, 0x77, slot]);
        }
        return Some((address.len, output, None));
    }
    if let Some(read) = tls_integer_memory_checked(code, bounds) {
        let operand = &code[read.operand..read.len];
        let opcode = code[read.operand - 1];
        let rex = 0x40 | (read.rex & 8);
        let saved = tls_saved_gpr(read.reg);
        let mut output = Vec::new();
        let emit = |output: &mut Vec<u8>, reg: u8, opcode: u8| {
            if let Some(disp) = read.indexed_stack {
                let displacement = disp.checked_add(frame_bias)?;
                let sib = operand[1] & 0xf8 | 7;
                let rex = rex | ((reg >> 3) << 2) | (read.rex & 2);
                output.extend_from_slice(&[rex, opcode, 0x84 | ((reg & 7) << 3), sib]);
                output.extend_from_slice(&displacement.to_le_bytes());
                Some(())
            } else {
                emit_tls_addressed(output, operand, read.extension, reg, rex, &[opcode], frame_bias)
            }
        };
        if opcode == 0x89 {
            let source = if let Some(offset) = saved {
                output.extend_from_slice(&[rex, 0x8b, 0x77, offset]); // (R)SI from the saved guest register.
                6
            } else { read.reg };
            emit(&mut output, source, opcode)?;
            return Some((read.len, output, None));
        }
        if saved.is_some() {
            // RSI is translator-owned. Read guest memory before touching the
            // saved guest destination or flags.
            emit(&mut output, 6, 0x8b)?;
        } else {
            emit(&mut output, read.reg, opcode)?;
        }
        let fixup = if operand[0] & 0xc7 == 5 {
            Some((i32::from_le_bytes(operand[1..5].try_into().ok()?), output.len()))
        } else { None };
        if let Some(offset) = saved {
            let opcode = match opcode {
                0x03 | 0x0b | 0x23 | 0x33 | 0x3b | 0x8b => opcode - 2,
                0x85 => opcode,
                _ => return None,
            };
            output.extend_from_slice(&[if opcode == 0x89 { 0x48 } else { rex }, opcode, 0x77, offset]);
            if rex == 0x40 && matches!(opcode, 0x01 | 0x09 | 0x21 | 0x31) {
                output.extend_from_slice(&[0xc7, 0x47, offset + 4, 0, 0, 0, 0]);
            }
        }
        return Some((read.len, output, fixup));
    }
    if let Some(TlsWideLoad { len, dst, extension, operand, displacement, aligned, packed }) = tls_wide_load(code) {
        let [low, high] = scratch;
        if scratch.contains(&dst) || packed.is_some_and(|(_, lhs)| scratch.contains(&lhs)) { return None; }
        // RSI is dead after TLS setup. Read both halves before either guest
        // destination changes, so a load fault leaves the destination intact.
        let mut output = Vec::new();
        emit_tls_addressed(&mut output, &code[operand..len], extension, 6, 0x48, &[0x8d], frame_bias)?;
        let fixup = displacement.map(|disp| (disp, output.len()));
        let prefix = if aligned { 0x66 } else { 0xf3 };
        output.extend_from_slice(&[prefix, 0x0f, 0x6f, 0x06 | (low << 3),
                                   prefix, 0x0f, 0x6f, 0x46 | (high << 3), 16]);
        let mut register_op = |opcode, destination: u8, source: u8| {
            output.extend_from_slice(&[0x66, 0x40 | ((destination >> 3) << 2) | (source >> 3),
                0x0f, opcode, 0xc0 | ((destination & 7) << 3) | (source & 7)]);
        };
        if let Some((opcode, lhs)) = packed {
            if dst != lhs { register_op(0x6f, dst, lhs); }
            register_op(opcode, dst, low);
            load_tls_upper(&mut output, lhs, low);
            output.extend_from_slice(&[0x66, 0x0f, opcode, 0xc0 | (low << 3) | high]);
            store_tls_upper(&mut output, dst, low);
        } else {
            register_op(0x6f, dst, low);
            store_tls_upper(&mut output, dst, high);
        }
        return Some((len, output, fixup));
    }
    if let Some((insert, upper, [dst, lhs, rhs])) = tls_half_transfer(code) {
        let temp = scratch[0];
        if [dst, lhs, rhs].contains(&temp) { return None; }
        let mut output = Vec::new();
        let copy = |output: &mut Vec<u8>, to: u8, from: u8| {
            if to != from {
                output.extend_from_slice(&[0x66, 0x40 | ((to >> 3) << 2) | (from >> 3),
                    0x0f, 0x6f, 0xc0 | ((to & 7) << 3) | (from & 7)]);
            }
        };
        if insert {
            if upper {
                store_tls_upper(&mut output, dst, rhs);
                copy(&mut output, dst, lhs);
            } else {
                load_tls_upper(&mut output, lhs, temp);
                store_tls_upper(&mut output, dst, temp);
                copy(&mut output, dst, rhs);
            }
        } else {
            if upper { load_tls_upper(&mut output, lhs, dst); }
            else { copy(&mut output, dst, lhs); }
            append_tls_upper(&mut output, dst, false, temp);
        }
        return Some((6, output, None));
    }
    if let Some(store) = tls_scalar_store(code) {
        let mut output = vec![0x66];
        emit_tls_addressed(&mut output, &code[store.operand..store.address_end],
            store.extension, store.reg, store.rex, &store.opcode[..store.opcode_len], frame_bias)?;
        output.extend_from_slice(&code[store.address_end..store.len]);
        return Some((store.len, output, None));
    }
    if let Some(mov) = tls_scalar_register_move(code) {
        let (reg, rm) = (mov.reg as u8, mov.rm as u8);
        let opcode = code[mov.opcode_at];
        let mut output = Vec::new();
        if let Some(offset) = (mov.op < 2).then(|| tls_saved_gpr(rm)).flatten() {
            let (prefix, opcode) = match (mov.op, mov.size) {
                (0, 8) => (0xf3, 0x7e),
                (1, 8) => (0x66, 0xd6),
                _ => (0x66, opcode),
            };
            output.extend_from_slice(&[prefix, 0x40 | ((reg >> 3) << 2),
                0x0f, opcode, 0x47 | ((reg & 7) << 3), offset]);
            if mov.op == 1 && mov.size == 4 {
                output.extend_from_slice(&[0xc7, 0x47, offset + 4, 0, 0, 0, 0]);
            }
        } else {
            let prefix = if mov.op == 2 { 0xf3 } else { 0x66 };
            let wide = u8::from(mov.op < 2 && mov.size == 8) << 3;
            output.extend_from_slice(&[prefix, 0x40 | wide | ((reg >> 3) << 2) | (rm >> 3),
                0x0f, opcode, 0xc0 | ((reg & 7) << 3) | (rm & 7)]);
        }
        if mov.op != 1 {
            let dst = if mov.op == 3 { rm } else { reg };
            if scratch.contains(&dst) { return None; }
            append_tls_upper(&mut output, dst, false, scratch[0]);
        }
        return Some((mov.len, output, None));
    }
    if let Some(lane) = tls_lane_register(code) {
        let reg = lane.reg as u8;
        let rm = lane.rm as u8;
        let lhs = lane.lhs as u8;
        let mut output = Vec::new();
        if lane.insert && reg != lhs {
            output.extend_from_slice(&[0x66, 0x40 | ((reg >> 3) << 2) | (lhs >> 3),
                0x0f, 0x6f, 0xc0 | ((reg & 7) << 3) | (lhs & 7)]);
        }
        let saved = tls_saved_gpr(rm);
        if let Some(offset) = saved.filter(|_| !lane.insert && lane.size != 8) {
            // Legacy extraction to memory writes only the lane width. Clear
            // the saved register first to reproduce the guest zero extension.
            output.extend_from_slice(&[0x48, 0xc7, 0x47, offset, 0, 0, 0, 0]);
        }
        let rex_b = if saved.is_some() { 0 } else { rm >> 3 };
        output.extend_from_slice(&[0x66, 0x40 | (u8::from(lane.size == 8) << 3)
            | ((reg >> 3) << 2) | rex_b, 0x0f]);
        if code[0] == 0xc4 && code[1] & 31 == 3 { output.push(0x3a); }
        if let Some(offset) = saved {
            output.extend_from_slice(&[code[lane.pos - 2], 0x47 | ((reg & 7) << 3), offset, code[lane.pos]]);
        } else {
            output.extend_from_slice(&code[lane.pos - 2..=lane.pos]);
        }
        if lane.insert {
            if scratch.contains(&reg) { return None; }
            append_tls_upper(&mut output, reg, false, scratch[0]);
        }
        return Some((lane.pos + 1, output, None));
    }
    if let Some((len, prefix, [dst, lhs, rhs])) = tls_scalar_merge(code) {
        let temp = scratch[0];
        if [dst, lhs, rhs].contains(&temp) { return None; }
        let mut output = Vec::new();
        for (prefix, opcode, to, from) in [(0, 0x28, temp, lhs), (prefix, 0x10, temp, rhs), (0, 0x28, dst, temp)] {
            if prefix != 0 { output.push(prefix); }
            output.extend_from_slice(&[0x40 | ((to >> 3) << 2) | (from >> 3), 0x0f, opcode,
                0xc0 | ((to & 7) << 3) | (from & 7)]);
        }
        append_tls_upper(&mut output, dst, false, temp);
        return Some((len, output, None));
    }
    if let Some((len, dst, src, wide, control)) = tls_shuffle_dwords(code) {
        if scratch.contains(&dst) || scratch.contains(&src) { return None; }
        let temp = scratch[0];
        let shuffle = |output: &mut Vec<u8>, dst: u8, src: u8| {
            output.extend_from_slice(&[0x66, 0x40 | ((dst >> 3) << 2) | (src >> 3),
                0x0f, 0x70, 0xc0 | ((dst & 7) << 3) | (src & 7), control]);
        };
        let mut output = Vec::new();
        if wide {
            load_tls_upper(&mut output, src, temp);
            shuffle(&mut output, temp, temp);
            store_tls_upper(&mut output, dst, temp);
        }
        shuffle(&mut output, dst, src);
        if !wide { append_tls_upper(&mut output, dst, false, temp); }
        return Some((len, output, None));
    }
    if let Some(vector) = tls_widen_signed_bytes(code) {
        if scratch.contains(&vector.dst) || (!vector.memory && scratch.contains(&vector.src)) {
            return None;
        }
        let [lo, hi] = scratch;
        let mut output = Vec::new();
        let mut relocation = None;
        if vector.memory {
            let operand = &code[4..vector.len];
            // Read the complete 2- or 4-byte operand before modifying any guest
            // destination. SSE4.1 PMOVSXBQ itself uses a two-byte memory input.

            if vector.wide {
                emit_tls_operand(&mut output, operand, vector.extension, lo, 0x66, 0x6e, frame_bias)?;
            } else {
                output.push(0x66);
                emit_tls_addressed(&mut output, operand, vector.extension, lo, 0x40, &[0x0f, 0x38, 0x22], frame_bias)?;
            }
            if operand[0] & 0xc7 == 5 {
                relocation = Some((i32::from_le_bytes(operand[1..5].try_into().ok()?), output.len()));
            }
        } else {
            output.extend_from_slice(&[0x66, 0x40 | (vector.src >> 3), 0x0f, 0x6f,
                0xc0 | (lo << 3) | (vector.src & 7)]);
        }
        let widen = |output: &mut Vec<u8>, reg: u8| {
            output.extend_from_slice(&[0x66, 0x0f, 0x38, 0x22, 0xc0 | (reg << 3) | reg]);
        };
        if vector.wide {
            output.extend_from_slice(&[0x66, 0x0f, 0x6f, 0xc0 | (hi << 3) | lo]);
            output.extend_from_slice(&[0x66, 0x0f, 0x73, 0xd8 | hi, 2]); // PSRLDQ
            widen(&mut output, hi);
            store_tls_upper(&mut output, vector.dst, hi);
        }
        if vector.wide || !vector.memory { widen(&mut output, lo); }
        output.extend_from_slice(&[0x66, 0x40 | ((vector.dst >> 3) << 2), 0x0f, 0x6f,
            0xc0 | ((vector.dst & 7) << 3) | lo]);
        if !vector.wide { append_tls_upper(&mut output, vector.dst, false, hi); }
        return Some((vector.len, output, relocation));
    }
    if let Some((d, len)) = tls_broadcast(code) {
        let rip_disp = if d.memory && code[4] & 0xc7 == 5 {
            Some((i32::from_le_bytes(code[5..9].try_into().ok()?), 9))
        } else { None };
        return Some((len, emit_tls_broadcast(code, d, len, scratch[0], frame_bias)?, rip_disp));
    }
    if let Some(instruction) = tls_vector_operand(code) {
        let operand = &code[instruction.operand..instruction.len];
        let mut output = Vec::new();
        emit_tls_operand(&mut output, operand, instruction.extension, instruction.reg,
            instruction.prefix, instruction.opcode, frame_bias)?;
        let rip_disp = if operand[0] & 0xc7 == 5 {
            Some((i32::from_le_bytes(operand[1..5].try_into().ok()?), output.len()))
        } else { None };
        if !instruction.compare {
            if scratch.contains(&instruction.reg) { return None; }
            append_tls_upper(&mut output, instruction.reg, false, scratch[0]);
        }
        return Some((instruction.len, output, rip_disp));
    }
    let d = decode(code)?;
    Some((d.len, emit_bound_register(d, [d.dst, d.a, d.b], 3, scratch)?, None))
}

struct TlsScalarStore {
    operand: usize,
    address_end: usize,
    len: usize,
    extension: u8,
    reg: u8,
    rex: u8,
    opcode: [u8; 3],
    opcode_len: usize,
}

fn tls_scalar_store(code: &[u8]) -> Option<TlsScalarStore> {
    let extension = match code {
        [0xc5, vex, ..] => *vex | 0x60,
        [0xc4, extension, ..] => *extension,
        _ => return None,
    };
    let (operand, reg, rex, opcode, opcode_len, immediate) =
        if let Some(mov) = decode_scalar_move(code).filter(|mov| mov.memory && matches!(mov.op, 1 | 3)) {
            let wide = mov.op == 1 && mov.size == 8;
            (mov.opcode_at + 1, mov.reg as u8, 0x40 | (u8::from(wide) << 3),
                [0x0f, code[mov.opcode_at], 0], 2, 0)
        } else {
            let lane = decode_lane_scalar(code).filter(|lane| lane.memory && !lane.insert)?;
            if !std::is_x86_feature_detected!("sse4.1") { return None; }
            (lane.pos - 1, lane.reg as u8, 0x40 | (u8::from(lane.size == 8) << 3),
                [0x0f, 0x3a, code[lane.pos - 2]], 3, 1)
        };
    let addressed = code.get(operand..)?;
    // No translated write to a RIP-relative target is currently admitted.
    if addressed.first()? & 0xc7 == 5 { return None; }
    let address_end = operand + tls_memory_len(extension, addressed)?;
    let len = address_end + immediate;
    code.get(..len)?;
    Some(TlsScalarStore { operand, address_end, len, extension, reg, rex, opcode, opcode_len })
}

fn tls_shuffle_dwords(code: &[u8]) -> Option<(usize, u8, u8, bool, u8)> {
    let (extension, control, at) = match code {
        [0xc5, vex, ..] => (*vex | 0x60, *vex, 2),
        [0xc4, extension, vex, ..] if extension & 31 == 1 => (*extension, *vex, 3),
        _ => return None,
    };
    let [0x70, modrm, immediate, ..] = code.get(at..)? else { return None; };
    if control & 0x7b != 0x79 || modrm >> 6 != 3 { return None; }
    let dst = ((modrm >> 3) & 7) | ((!extension & 0x80) >> 4);
    let src = (modrm & 7) | ((!extension & 0x20) >> 2);
    Some((at + 3, dst, src, control & 4 != 0, *immediate))
}

struct TlsWiden {
    extension: u8,
    len: usize,
    dst: u8,
    src: u8,
    wide: bool,
    memory: bool,
}

fn tls_widen_signed_bytes(code: &[u8]) -> Option<TlsWiden> {
    let [0xc4, extension, control, 0x22, modrm, ..] = code else { return None; };
    if extension & 31 != 2 || control & 0x7b != 0x79 || !std::is_x86_feature_detected!("sse4.1") {
        return None;
    }
    let memory = modrm >> 6 != 3;
    let len = if memory { 4 + tls_memory_len(*extension, &code[4..])? } else { 5 };
    Some(TlsWiden {
        extension: *extension, len, memory, wide: control & 4 != 0,
        dst: ((modrm >> 3) & 7) | ((!extension & 0x80) >> 4),
        src: (modrm & 7) | ((!extension & 0x20) >> 2),
    })
}

fn tls_lane_register(code: &[u8]) -> Option<LaneScalar> {
    let lane = decode_lane_scalar(code)?;
    code.get(lane.pos)?;
    let integer = if lane.reverse { lane.reg } else { lane.rm };
    (!lane.memory && integer != 4 && !(lane.reverse && tls_saved_gpr(integer as u8).is_some())).then_some(lane)
}

fn tls_scalar_register_move(code: &[u8]) -> Option<ScalarMove> {
    let mov = decode_scalar_move(code)?;
    (!mov.memory && (mov.op >= 2 || mov.rm != 4)).then_some(mov)
}

fn tls_half_transfer(code: &[u8]) -> Option<(bool, bool, [u8; 3])> {
    let [0xc4, extension, control, opcode, modrm, lane, ..] = code else { return None; };
    if extension & 31 != 3 || control & 0x87 != 5 || modrm >> 6 != 3 { return None; }
    let reg = ((modrm >> 3) & 7) | ((!extension & 0x80) >> 4);
    let rm = (modrm & 7) | ((!extension & 0x20) >> 2);
    let lhs = (!control >> 3) & 15;
    let (insert, regs) = match opcode {
        0x18 | 0x38 => (true, [reg, lhs, rm]),
        0x19 | 0x39 if lhs == 0 => (false, [rm, reg, reg]),
        _ => return None,
    };
    Some((insert, lane & 1 != 0, regs))
}

struct TlsWideLoad {
    len: usize,
    dst: u8,
    extension: u8,
    operand: usize,
    displacement: Option<i32>,
    aligned: bool,
    packed: Option<(u8, u8)>,
}

fn tls_wide_load(code: &[u8]) -> Option<TlsWideLoad> {
    let (extension, vex, i) = match code {
        [0xc5, vex, ..] => (*vex | 0x60, *vex, 2),
        [0xc4, extension, vex, ..] if extension & 31 == 1 => (*extension, *vex, 3),
        _ => return None,
    };
    let opcode = *code.get(i)?;
    let packed = (vex & 7 == 5 && packed_opcode(opcode))
        .then_some((opcode, (!vex >> 3) & 15));
    let aligned = match (vex & 0x7f, opcode) {
        (0x7c | 0x7d, 0x10) | (0x7e, 0x6f) => false,
        (0x7c | 0x7d, 0x28) | (0x7d, 0x6f) => true,
        _ if packed.is_some() => false,
        _ => return None,
    };
    let modrm = *code.get(i + 1)?;
    let operand = i + 1;
    let len = operand + tls_memory_len(extension, &code[operand..])?;
    let displacement = if modrm & 0xc7 == 5 {
        Some(i32::from_le_bytes(code.get(operand + 1..len)?.try_into().ok()?))
    } else {
        if aligned { return None; }
        None
    };
    let dst = ((modrm >> 3) & 7) | ((!extension & 0x80) >> 4);
    Some(TlsWideLoad { len, dst, extension, operand, displacement, aligned, packed })
}

/// Same-length lowering for reviewed 128-bit memory stores. Stores preserve
/// both halves of their source. Keeping instruction length preserves RIP-relative addressing.
pub(crate) fn lower_reviewed_store_instruction(code: &[u8]) -> Option<(usize, Vec<u8>)> {
    let (control, rex, at) = match code {
        [0xc5, control @ 0xf8..=0xfb, ..] => (*control, None, 2),
        [0xc4, extension, control, ..] if extension & 31 == 1 && control & 0x7c == 0x78 =>
            (*control & 0x7f | 0x80, Some(0x40 | ((!extension >> 5) & 7)), 3),
        _ => return None,
    };
    let opcode = *code.get(at)?;
    let prefix = match (control, opcode) {
        (0xf8, 0x11 | 0x29) if rex.is_none() => 0x40,
        (0xf9, 0x11 | 0x29 | 0x7f) => 0x66,
        (0xfa, 0x11 | 0x7f) => 0xf3,
        (0xfb, 0x11) => 0xf2,
        _ => return None,
    };
    let operand = at + 1;
    let modrm = *code.get(operand)?;
    let (mode, rm) = (modrm >> 6, modrm & 7);
    if mode == 3 { return None; }
    let sib = if rm == 4 { Some(*code.get(operand + 1)?) } else { None };
    let displacement = match mode {
        0 if rm == 5 || sib.is_some_and(|byte| byte & 7 == 5) => 4,
        1 => 1,
        2 => 4,
        _ => 0,
    };
    let len = operand + 1 + usize::from(sib.is_some()) + displacement;
    let mut native = vec![prefix];
    native.extend(rex);
    native.extend_from_slice(&[0x0f, opcode]);
    native.extend_from_slice(code.get(operand..len)?);
    Some((len, native))
}

fn tls_wide_store(code: &[u8]) -> Option<(usize, usize, u8, u8)> {
    let (extension, control, at) = match code {
        [0xc5, vex, ..] => (*vex | 0x60, *vex, 2),
        [0xc4, extension, vex, ..] if extension & 31 == 1 => (*extension, *vex, 3),
        _ => return None,
    };
    if !matches!((control & 0x7f, *code.get(at)?), (0x7c | 0x7d, 0x11) | (0x7e, 0x7f)) {
        return None;
    }
    let operand = code.get(at + 1..)?;
    let len = tls_memory_len(extension, operand)?;
    if operand[0] & 0xc7 == 5 { return None; }
    let src = ((operand[0] >> 3) & 7) | ((!extension & 0x80) >> 4);
    Some((at + 1 + len, at + 1, extension, src))
}

pub(crate) fn tls_wide_store_operands(code: &[u8]) -> Option<(usize, [usize; 3])> {
    let (len, _, _, src) = tls_wide_store(code)?;
    Some((len, [usize::from(src); 3]))
}

/// The guard preserves flags and restores RCX on both paths. The caller
/// supplies a terminal slow exit that restores the rest of the helper frame.
pub(crate) fn lower_tls_wide_store(
    code: &[u8], [saved, work]: [u8; 2], frame_bias: i32, slow_exit: &[u8],
) -> Option<(usize, Vec<u8>, usize)> {
    let (len, operand, extension, src) = tls_wide_store(code)?;
    if saved >= 8 || work >= 8 || src == saved || src == work || saved == work { return None; }
    let mut output = Vec::new();
    emit_tls_addressed(&mut output, &code[operand..len], extension, 6, 0x48, &[0x8d], frame_bias)?;
    output.extend_from_slice(&[
        0x66, 0x48, 0x0f, 0x6e, 0xc1 | (saved << 3), // MOVQ saved,RCX
        0x48, 0x8d, 0x4e, 31,                       // LEA RCX,[RSI+31]
        0x66, 0x48, 0x0f, 0x6e, 0xc1 | (work << 3),  // MOVQ work,RCX
        0x66, 0x0f, 0x73, 0xf8 | work, 8,            // PSLLDQ work,8
        0x66, 0x48, 0x0f, 0x3a, 0x22, 0xc6 | (saved << 3), 1, // PINSRQ saved,RSI,1
        0x66, 0x0f, 0xef, 0xc0 | (work << 3) | saved, // PXOR work,saved
        0x66, 0x0f, 0x73, 0xd8 | work, 8,            // PSRLDQ work,8
        0x66, 0x0f, 0x73, 0xd0 | work, 12,           // PSRLQ work,12
        0x66, 0x48, 0x0f, 0x7e, 0xc1 | (work << 3),  // MOVQ RCX,work
        0xe3, u8::try_from(slow_exit.len() + 5).ok().filter(|&size| size < 128)?, // JRCXZ fast
    ]);
    let restore = [0x66, 0x48, 0x0f, 0x7e, 0xc1 | (saved << 3)];
    output.extend_from_slice(&restore);
    let slow_start = output.len();
    output.extend_from_slice(slow_exit);
    output.extend_from_slice(&restore);
    load_tls_upper(&mut output, src, work);
    output.extend_from_slice(&[0xf3, 0x40 | ((src >> 3) << 2), 0x0f, 0x7f, 0x06 | ((src & 7) << 3),
        0xf3, 0x0f, 0x7f, 0x46 | (work << 3), 16]);
    Some((len, output, slow_start))
}

pub(crate) fn tls_wide_rip_alignment(code: &[u8]) -> usize {
    if tls_wide_load(code).is_some_and(|load| load.aligned) { 32 } else { 1 }
}

struct TlsInteger<'a> {
    bytes: &'a [u8],
    at: usize,
    rex: u8,
    rm: u8,
    reg: Option<u8>,
    destination: Option<u8>,
}

impl TlsInteger<'_> {
    fn lower(&self, scratch: [u8; 2]) -> Vec<u8> {
        let mut residents = [self.rm; 2];
        residents[1] = self.reg.unwrap_or(self.rm);
        if residents.iter().all(|&r| tls_saved_gpr(r).is_none()) { return self.bytes.to_vec(); }
        let mut output = Vec::new();
        let mut borrowed = [None; 2];
        let mut available = (8..=11).filter(|r| !residents.contains(r));
        for (index, guest) in residents.into_iter().enumerate() {
            if index == 1 && guest == residents[0] { continue; }
            if let Some(offset) = tls_saved_gpr(guest) {
                let host = available.next().unwrap();
                let xmm = scratch[index];
                output.extend_from_slice(&[0x66, 0x49, 0x0f, 0x6e, 0xc0 | (xmm << 3) | (host & 7)]);
                output.extend_from_slice(&[0x4c, 0x8b, 0x47 | ((host & 7) << 3), offset]);
                borrowed[index] = Some((host, offset, guest, xmm));
            }
        }
        let rm = borrowed[0].map_or(self.rm, |slot| slot.0);
        let reg = self.reg.map(|reg| {
            if reg == self.rm { rm } else { borrowed[1].map_or(reg, |slot| slot.0) }
        });
        let opcode = self.bytes[self.at];
        let rex = 0x40 | (self.rex & 8) | (rm >> 3) | (reg.unwrap_or(0) >> 3) << 2;
        if (0xb8..=0xbf).contains(&opcode) {
            output.extend_from_slice(&[rex, 0xb8 | (rm & 7)]);
            output.extend_from_slice(&self.bytes[self.at + 1..]);
        } else {
            let modrm_at = self.at + if opcode == 0x0f { 2 } else { 1 };
            let modrm = self.bytes[modrm_at];
            let field = reg.map_or(modrm & 0x38, |r| (r & 7) << 3);
            output.push(rex);
            output.extend_from_slice(&self.bytes[self.at..modrm_at]);
            output.push(0xc0 | field | (rm & 7));
            output.extend_from_slice(&self.bytes[modrm_at + 1..]);
        }
        for (host, offset, guest, xmm) in borrowed.into_iter().flatten() {
            if self.destination == Some(guest) {
                output.extend_from_slice(&[0x4c, 0x89, 0x47 | ((host & 7) << 3), offset]);
            }
            output.extend_from_slice(&[0x66, 0x49, 0x0f, 0x7e, 0xc0 | (xmm << 3) | (host & 7)]);
        }
        output
    }
}

fn tls_integer_register(code: &[u8]) -> Option<TlsInteger<'_>> {
    let (rex, at) = match *code.first()? { prefix @ 0x40..=0x4f => (prefix, 1), _ => (0, 0) };
    let opcode = *code.get(at)?;
    if (0xb8..=0xbf).contains(&opcode) {
        let dst = (opcode & 7) | ((rex & 1) << 3);
        let bytes = code.get(..at + if rex & 8 != 0 { 9 } else { 5 })?;
        return (dst != 4).then_some(TlsInteger { bytes, at, rex, rm: dst, reg: None, destination: Some(dst) });
    }
    let two_byte = opcode == 0x0f && matches!(code.get(at + 1), Some(0x40..=0x4f | 0xaf));
    let modrm = *code.get(at + if two_byte { 2 } else { 1 })?;
    if modrm >> 6 != 3 { return None; }
    let rm = (modrm & 7) | ((rex & 1) << 3);
    let reg = ((modrm >> 3) & 7) | ((rex & 4) << 1);
    let (len, source, destination) = match opcode {
        0x0f if two_byte => (3, Some(reg), Some(reg)),
        0x01 | 0x09 | 0x21 | 0x31 | 0x89 => (2, Some(reg), Some(rm)),
        0x03 | 0x0b | 0x23 | 0x33 | 0x8b => (2, Some(reg), Some(reg)),
        0x39 | 0x3b | 0x85 => (2, Some(reg), None),
        0x81 | 0x83 => (if opcode == 0x81 { 6 } else { 3 }, None, (modrm & 0x38 != 0x38).then_some(rm)),
        0xff if modrm & 0x38 <= 8 => (2, None, Some(rm)),
        0xf7 if modrm & 0x38 == 0x18 => (2, None, Some(rm)),
        0xc1 | 0xd1 | 0xd3 if matches!(modrm & 0x38, 0x20 | 0x28 | 0x38) =>
            (if opcode == 0xc1 { 3 } else { 2 }, None, Some(rm)),
        0xc7 if modrm & 0x38 == 0 => (6, None, Some(rm)),
        _ => return None,
    };
    if rm == 4 || source == Some(4) { return None; }
    Some(TlsInteger { bytes: code.get(..at + len)?, at, rex, rm, reg: source, destination })
}

struct TlsIntegerMemory {
    len: usize,
    operand: usize,
    rex: u8,
    extension: u8,
    reg: u8,
    indexed_stack: Option<i32>,
}

fn tls_integer_memory(code: &[u8]) -> Option<TlsIntegerMemory> {
    tls_integer_memory_checked(code, None)
}

#[derive(Clone, Copy)]
pub(crate) struct StackIndexBounds {
    pub(crate) register: u8,
    pub(crate) first: i64,
    pub(crate) last: i64,
    pub(crate) locals: usize,
}

fn tls_integer_memory_checked(code: &[u8], bounds: Option<StackIndexBounds>) -> Option<TlsIntegerMemory> {
    let (rex, at) = match *code.first()? { prefix @ 0x40..=0x4f => (prefix, 1), _ => (0, 0) };
    let opcode = *code.get(at)?;
    if !matches!(opcode, 0x03 | 0x0b | 0x23 | 0x33 | 0x3b | 0x85 | 0x89 | 0x8b) { return None; }
    let operand = at + 1;
    let modrm = *code.get(operand)?;
    if opcode == 0x89 && modrm & 0xc7 == 5 { return None; }
    let reg = ((modrm >> 3) & 7) | ((rex & 4) << 1);
    if reg == 4 { return None; }
    let extension = (!rex & 7) << 5;
    if let Some(size) = tls_memory_len(extension, &code[operand..]) {
        return Some(TlsIntegerMemory { len: operand + size, operand, rex, extension, reg, indexed_stack: None });
    }
    let bounds = bounds?;
    let mode = modrm >> 6;
    if modrm & 7 != 4 || rex & 1 != 0 || mode == 3 { return None; }
    let sib = *code.get(operand + 1)?;
    let index = ((sib >> 3) & 7) | ((rex & 2) << 2);
    if sib & 7 != 4 || index != bounds.register || matches!(index, 3 | 4 | 6 | 7) { return None; }
    let len = operand + 2 + [0, 1, 4][usize::from(mode)];
    let disp = tls_stack_displacement(code.get(operand..len)?)?;
    let scale = 1i64 << (sib >> 6);
    let first = bounds.first * scale + i64::from(disp);
    let end = bounds.last * scale + i64::from(disp)
        + if rex & 8 == 0 { 4 } else { 8 };
    if first < 0 || end <= first || end > bounds.locals as i64 { return None; }
    Some(TlsIntegerMemory { len, operand, rex, extension, reg, indexed_stack: Some(disp) })
}

/// Preserve the real locked operation so the CPU performs ordering, the
/// atomic update and any memory fault at the original operand width.
fn tls_byte_passthrough(code: &[u8]) -> Option<&[u8]> {
    match code {
        [rex @ 0x40..=0x4f, 0xf6, modrm @ 0xd0..=0xd7, ..] => {
            let destination = (modrm & 7) | ((rex & 1) << 3);
            (destination != 4 && tls_saved_gpr(destination).is_none()).then(|| &code[..3])
        }
        [0xf0, rex @ 0x40..=0x4f, 0x20, modrm, ..] => {
            let source = ((modrm >> 3) & 7) | ((rex & 4) << 1);
            if source == 4 || tls_saved_gpr(source).is_some() || modrm & 0xc7 == 5 {
                return None;
            }
            let operand = &code[3..];
            let len = tls_memory_len((!rex & 7) << 5, operand)?;
            // RSP is displaced by the helper frame.
            if modrm & 7 == 4 && operand[1] & 7 == 4 && rex & 1 == 0 {
                return None;
            }
            Some(&code[..3 + len])
        }
        _ => None,
    }
}
struct TlsSavedAddress {
    len: usize,
    tail: usize,
    opcode: u8,
    reg: u8,
    rex: u8,
    modrm: u8,
    sib: Option<u8>,
    slot: u8,
}

/// Lower addresses with one frame-owned guest base or index. Other
/// address components must remain directly available in host registers.
fn tls_saved_address_instruction(code: &[u8]) -> Option<TlsSavedAddress> {
    let (rex, at) = match *code.first()? { rex @ 0x40..=0x4f => (rex, 1), _ => (0, 0) };
    let opcode = *code.get(at)?;
    if !matches!(opcode, 0x89 | 0x8b | 0x8d | 0xc7) { return None; }
    let operand = at + 1;
    let modrm = *code.get(operand)?;
    let mode = modrm >> 6;
    let rm = modrm & 7;
    if mode == 3 || (mode == 0 && rm == 5) { return None; }
    let reg = ((modrm >> 3) & 7) | ((rex & 4) << 1);
    if reg == 4 || (opcode == 0xc7 && modrm & 0x38 != 0) { return None; }
    let mut native_rex = 0x40 | (rex & 0x0b);
    let (slot, native_rm, sib) = if rm == 4 {
        let sib = *code.get(operand + 1)?;
        let base = (sib & 7) | ((rex & 1) << 3);
        let index = ((sib >> 3) & 7) | ((rex & 2) << 2);
        if base == 4 || (mode == 0 && sib & 7 == 5) { return None; }
        match (tls_saved_gpr(base), tls_saved_gpr(index)) {
            (Some(slot), None) => {
                native_rex &= !1;
                (slot, 4, Some((sib & 0xf8) | 6))
            }
            (None, Some(slot)) => {
                native_rex &= !2;
                (slot, 4, Some((sib & 0xc7) | (6 << 3)))
            }
            _ => return None,
        }
    } else {
        let slot = tls_saved_gpr(rm | ((rex & 1) << 3))?;
        native_rex &= !1;
        (slot, 6, None)
    };
    let tail = operand + 1 + usize::from(sib.is_some());
    let len = tail + [0, 1, 4][usize::from(mode)] + if opcode == 0xc7 { 4 } else { 0 };
    code.get(..len)?;
    Some(TlsSavedAddress { len, tail, opcode, reg, rex: native_rex, modrm: (modrm & 0xc0) | native_rm, sib, slot })
}
fn tls_native_address_instruction(code: &[u8]) -> Option<(&[u8], Option<u8>)> {
    if let [opcode @ 0xb0..=0xb2, _, ..] = code {
        return Some((&code[..2], Some(opcode - 0xb0)));
    }
    // Windows x64 guest and generated helpers use the same TEB TLS vector.
    if let [0x65, rex @ (0x48 | 0x4c), 0x8b, modrm, 0x25, 0x58, 0, 0, 0, ..] = code {
        let destination = ((modrm >> 3) & 7) | ((rex & 4) << 1);
        return (modrm & 0xc7 == 4 && destination != 4 && tls_saved_gpr(destination).is_none())
            .then(|| (&code[..9], Some(destination)));
    }
    let (rex, at) = match *code.first()? { rex @ 0x40..=0x4f => (rex, 1), _ => (0, 0) };
    match code.get(at..)? {
        [0xf7, modrm @ 0xd0..=0xd7, ..] => {
            let destination = (modrm & 7) | ((rex & 1) << 3);
            return (destination != 4 && tls_saved_gpr(destination).is_none())
                .then(|| (&code[..at + 2], Some(destination)));
        }
        [0x80, modrm @ 0xe0..=0xe7, _, ..] => {
            let destination = (modrm & 7) | ((rex & 1) << 3);
            let safe = (rex != 0 || destination <= 3) && destination != 4
                && tls_saved_gpr(destination).is_none();
            return safe.then(|| (&code[..at + 3], Some(destination)));
        }
        [0x80, modrm, ..] if modrm & 0x38 == 0x38 && modrm >> 6 != 3 => {
            let operand = code.get(at + 1..)?;
            if modrm & 0xc7 == 5 { return None; }
            let len = tls_memory_len((!rex & 7) << 5, operand)?;
            if modrm & 7 == 4 && operand[1] & 7 == 4 && rex & 1 == 0 { return None; }
            return Some((code.get(..at + 2 + len)?, None));
        }
        [0xf6, modrm @ 0xc0..=0xc7, _, ..] => {
            let source = (modrm & 7) | ((rex & 1) << 3);
            // With no REX, allow only the low-byte forms.
            let safe = (rex != 0 || source <= 3) && source != 4 && tls_saved_gpr(source).is_none();
            return safe.then(|| (&code[..at + 3], None));
        }
        _ => {}
    }
    if *code.get(at)? != 0x8d { return None; }
    let operand = code.get(at + 1..)?;
    let modrm = *operand.first()?;
    let destination = ((modrm >> 3) & 7) | ((rex & 4) << 1);
    if destination == 4 || tls_saved_gpr(destination).is_some() || modrm & 0xc7 == 5 {
        return None;
    }
    let len = tls_memory_len((!rex & 7) << 5, operand)?;
    if modrm & 7 == 4 && operand[1] & 7 == 4 && rex & 1 == 0 {
        return None;
    }
    Some((&code[..at + 1 + len], Some(destination)))
}
/// Length and architectural GPR destination for a form the lowerer admits.
pub(crate) fn counted_stack_instruction(code: &[u8], bounds: Option<StackIndexBounds>)
    -> Option<(usize, [usize; 3], Option<u8>)> {
    if let Some((native, destination)) = tls_native_address_instruction(code) {
        return Some((native.len(), [16; 3], destination));
    }
    if let Some(native) = tls_byte_passthrough(code) {
        let destination = (native[0] != 0xf0)
            .then(|| (native[2] & 7) | ((native[0] & 1) << 3));
        return Some((native.len(), [16; 3], destination));
    }
    if let Some((dst, _)) = tls_rip_lea(code) {
        return Some((7, [16; 3], Some(dst)));
    }
    let sentinel = [16; 3];
    if let Some(instruction) = tls_integer_register(code) {
        return Some((instruction.bytes.len(), sentinel, instruction.destination));
    }
    if let Some(address) = tls_saved_address_instruction(code) {
        let destination = matches!(address.opcode, 0x8b | 0x8d).then_some(address.reg);
        return Some((address.len, sentinel, destination));
    }
    if let Some(memory) = tls_integer_memory_checked(code, bounds) {
        let writes = !matches!(code[memory.operand - 1], 0x3b | 0x85 | 0x89);
        return Some((memory.len, sentinel, writes.then_some(memory.reg)));
    }
    let (len, vectors) = tls_register_operands(code)?;
    let gpr = if let Some((_, _, dst, ..)) = direct_bmi(code) { Some(dst) }
        else if let Some(mov) = tls_scalar_register_move(code) { (mov.op == 1).then_some(mov.rm as u8) }
        else if let Some(lane) = tls_lane_register(code) {
            (!lane.insert).then_some(if lane.reverse { lane.reg } else { lane.rm } as u8)
        } else { None };
    Some((len, vectors, gpr))
}

fn tls_scalar_merge(code: &[u8]) -> Option<(usize, u8, [u8; 3])> {
    let (extension, vex, i) = match code {
        [0xc5, vex, ..] => (*vex | 0x60, *vex, 2),
        [0xc4, extension, vex, ..] if extension & 31 == 1 => (*extension, *vex, 3),
        _ => return None,
    };
    let prefix = match vex & 7 { 2 => 0xf3, 3 => 0xf2, _ => return None };
    let modrm = *code.get(i + 1)?;
    if modrm >> 6 != 3 { return None; }
    let reg = ((modrm >> 3) & 7) | ((!extension & 0x80) >> 4);
    let rm = (modrm & 7) | ((!extension & 0x20) >> 2);
    let (dst, rhs) = match code[i] { 0x10 => (reg, rm), 0x11 => (rm, reg), _ => return None };
    Some((i + 2, prefix, [dst, (!vex >> 3) & 15, rhs]))
}

fn tls_broadcast(code: &[u8]) -> Option<(BroadcastPermute, usize)> {
    let d = decode_broadcast_permute(code)?;
    if d.permute || d.size < 4 { return None; }
    if !d.memory { return Some((d, 5)); }
    Some((d, 4 + tls_memory_len(code[1], &code[4..])?))
}

struct TlsVectorOperand {
    reg: u8,
    prefix: u8,
    opcode: u8,
    extension: u8,
    operand: usize,
    len: usize,
    compare: bool,
}

fn tls_vector_operand(code: &[u8]) -> Option<TlsVectorOperand> {
    let (extension, vex, i) = match code {
        [0xc5, vex, ..] => (*vex | 0x60, *vex, 2),
        [0xc4, extension, vex, ..] if extension & 31 == 1 => (*extension, *vex, 3),
        _ => return None,
    };
    if vex & 0x7c != 0x78 { return None; }
    let (prefix, opcode) = match (vex & 3, *code.get(i)?) {
        (0 | 1, 0x28) | (1, 0x6f) => (0x66, 0x6f), // Aligned MOVDQA.
        (0 | 1, 0x10) | (2, 0x6f) => (0xf3, 0x6f), // Unaligned MOVDQU.
        (2, 0x10) => (0xf3, 0x10), // MOVSS from memory clears XMM[127:32].
        (3, 0x10) => (0xf2, 0x10), // MOVSD from memory clears XMM[127:64].
        (pp @ (0 | 1), op @ (0x2e | 0x2f)) => (if pp == 0 { 0 } else { 0x66 }, op),
        _ => return None,
    };
    let bytes = code.get(i + 1..)?;
    let modrm = *bytes.first()?;
    let reg = ((modrm >> 3) & 7) | ((!extension & 0x80) >> 4);
    let compare = matches!(opcode, 0x2e | 0x2f);
    let len = if compare && modrm >> 6 == 3 { 1 } else { tls_memory_len(extension, bytes)? };
    Some(TlsVectorOperand { reg, prefix, opcode, extension, operand: i + 1, len: i + 1 + len, compare })
}

fn tls_memory_len(extension: u8, operand: &[u8]) -> Option<usize> {
    // RDI anchors the original stack. RBX/RSI/RDI are occupied by the frame.
    let mode = *operand.first()? >> 6;
    if mode == 3 { return None; }
    let rm = operand[0] & 7;
    let base = rm + ((!extension & 0x20) >> 2);
    if rm == 4 {
        let sib = *operand.get(1)?;
        let index = ((sib >> 3) & 7) | ((!extension & 0x40) >> 3);
        let base = (sib & 7) | ((!extension & 0x20) >> 2);
        let no_base = mode == 0 && sib & 7 == 5;
        let len = if no_base { 6 } else { 2 + [0, 1, 4][usize::from(mode)] };
        let operand = operand.get(..len)?;
        if matches!(index, 3 | 6 | 7) || (!no_base && matches!(base, 3 | 6 | 7)) {
            return None;
        }
        if !no_base && base == 4 {
            // Keep dynamic offsets from accessing the translator's spill slots.
            return (index == 4 && tls_stack_displacement(operand)? >= 0).then_some(len);
        }
        return Some(len);
    }
    if mode == 0 && rm == 5 { return operand.get(..5).map(|_| 5); }
    if matches!(base, 3 | 6 | 7) { return None; }
    let len = 1 + [0, 1, 4][usize::from(mode)];
    operand.get(..len)?;
    Some(len)
}

fn tls_stack_displacement(operand: &[u8]) -> Option<i32> {
    match operand.get(2..)? {
        [] => Some(0),
        [displacement] => Some(i32::from(*displacement as i8)),
        displacement => Some(i32::from_le_bytes(displacement.try_into().ok()?)),
    }
}

fn emit_tls_operand(output: &mut Vec<u8>, operand: &[u8], extension: u8, dst: u8,
    prefix: u8, opcode: u8, frame_bias: i32) -> Option<()> {
    if prefix != 0 { output.push(prefix); }
    emit_tls_addressed(output, operand, extension, dst, 0x40, &[0x0f, opcode], frame_bias)
}

fn emit_tls_addressed(output: &mut Vec<u8>, operand: &[u8], extension: u8, dst: u8,
    rex_base: u8, opcode: &[u8], frame_bias: i32) -> Option<()> {
    let rm = (operand[0] & 7) | ((!extension & 0x20) >> 2);
    let rex = rex_base | ((dst >> 3) << 2);
    let sib = operand[0] & 7 == 4 && operand[0] >> 6 != 3;
    if sib && operand[1] & 7 == 4 && extension & 0x20 != 0 {
        let displacement = tls_stack_displacement(operand)?.checked_add(frame_bias)?;
        output.push(rex);
        output.extend_from_slice(opcode);
        output.push(0x87 | ((dst & 7) << 3));
        output.extend_from_slice(&displacement.to_le_bytes());
    } else {
        let rex_x = if sib { (!extension & 0x40) >> 5 } else { 0 };
        output.push(rex | rex_x | (rm >> 3));
        output.extend_from_slice(opcode);
        output.push((operand[0] & 0xc7) | ((dst & 7) << 3));
        output.extend_from_slice(&operand[1..]);
    }
    Some(())
}

fn append_tls_upper(output: &mut Vec<u8>, dst: u8, wide: bool, scratch: u8) {
    let high = if wide { dst } else {
        output.extend_from_slice(&[0x66, 0x0f, 0xef, 0xc0 | (scratch << 3) | scratch]);
        scratch
    };
    store_tls_upper(output, dst, high);
}

fn store_tls_upper(output: &mut Vec<u8>, dst: u8, high: u8) {
    output.extend_from_slice(&[0xf3, 0x40 | ((high >> 3) << 2), 0x0f, 0x7f, 0x83 | ((high & 7) << 3)]);
    output.extend_from_slice(&(u32::from(dst) * 16).to_le_bytes());
}

fn load_tls_upper(output: &mut Vec<u8>, src: u8, xmm: u8) {
    output.extend_from_slice(&[0xf3, 0x40 | ((xmm >> 3) << 2), 0x0f, 0x6f, 0x83 | ((xmm & 7) << 3)]);
    output.extend_from_slice(&(u32::from(src) * 16).to_le_bytes());
}

fn emit_tls_broadcast(code: &[u8], d: BroadcastPermute, len: usize, scratch: u8, frame_bias: i32) -> Option<Vec<u8>> {
    let dst = d.dst as u8;
    if dst == scratch || (!d.memory && d.src == usize::from(scratch)) { return None; }
    let mut result = Vec::new();
    let rex = |reg: u8, rm: u8| 0x40 | ((reg >> 3) << 2) | (rm >> 3);
    if d.memory {
        let (prefix, opcode) = match d.size {
            4 => (0x66, 0x6e), // MOVD
            8 => (0xf3, 0x7e), // MOVQ
            16 => (0xf3, 0x6f), // MOVDQU
            _ => return None,
        };
        emit_tls_operand(&mut result, &code[4..len], code[1], dst, prefix, opcode, frame_bias)?;
    }
    if d.size != 16 {
        let src = if d.memory { dst } else { d.src as u8 };
        result.extend_from_slice(&[0x66, rex(dst, src), 0x0f, 0x70,
            0xc0 | ((dst & 7) << 3) | (src & 7), if d.size == 4 { 0 } else { 0x44 }]);
    }
    append_tls_upper(&mut result, dst, d.wide, scratch);
    Some(result)
}

#[cfg(test)]
pub(crate) fn bank_address_for_probe() -> usize {
    UPPER.with(|upper| upper.as_ptr() as usize)
}

pub(crate) fn tls_bank_location() -> Option<(usize, i32)> {
    UPPER.try_with(|upper| crate::tls::own_tls_location(
        upper.as_ptr() as usize, std::mem::size_of::<Bank>())).ok().flatten()
}

fn emit_bound_register(d: Decoded, [dst, lhs, rhs]: [usize; 3], bank_base: u8, [first, second]: [u8; 2]) -> Option<Vec<u8>> {
    if d.op == Op::Packed(0x29) && !std::is_x86_feature_detected!("sse4.1") { return None; }
    if d.op == Op::Packed(0x37) && !std::is_x86_feature_detected!("sse4.2") { return None; }
    fn xmm(output: &mut Vec<u8>, opcode: u8, dst: usize, src: usize) {
        output.push(0x66);
        let rex = 0x40 | ((dst >> 3) << 2) | (src >> 3);
        if rex != 0x40 { output.push(rex as u8); }
        output.push(0x0f);
        if matches!(opcode, 0x29 | 0x37) { output.push(0x38); }
        output.extend_from_slice(&[opcode, 0xc0 | ((dst as u8 & 7) << 3) | (src as u8 & 7)]);
    }
    let upper = |output: &mut Vec<u8>, slot: usize, temp: u8, opcode: u8| {
        output.push(0xf3);
        if temp >= 8 { output.push(0x44); }
        output.extend_from_slice(&[0x0f, opcode, 0x80 | bank_base | ((temp & 7) << 3)]);
        output.extend_from_slice(&((slot as u32) * 16).to_le_bytes());
    };
    let low_scratch = first as usize;
    let high_scratch = second as usize;
    let mut result = Vec::new();
    if d.op == Op::ZeroUpper {
        xmm(&mut result, 0xef, high_scratch, high_scratch);
        for slot in 0..16 { upper(&mut result, slot, second, 0x7f); }
        return Some(result);
    }
    let registers = [dst, lhs, rhs];
    if registers.contains(&low_scratch) || registers.contains(&high_scratch) { return None; }
    if let Op::PermuteQwords(control) = d.op {
        // Read the original high lane once. Split output pairs may cross the
        // lane boundary and the guest destination may alias the source.
        upper(&mut result, d.a, first, 0x6f);
        let shuffle = |output: &mut Vec<u8>, opcode, destination, source, imm| {
            xmm(output, opcode, destination, source);
            output.push(imm);
        };
        let select_pair = |output: &mut Vec<u8>, pair: u8, target: usize, final_pair: bool| {
            let a = pair & 3;
            let b = pair >> 2;
            let source_a = if a < 2 { lhs } else { low_scratch };
            let source_b = if b < 2 { lhs } else { low_scratch };
            if source_a == source_b {
                let pattern = (if a & 1 == 0 { 0x04 } else { 0x0e })
                    | (if b & 1 == 0 { 0x40 } else { 0xe0 });
                shuffle(output, 0x70, target, source_a, pattern);
                target
            } else {
                let accum = if final_pair && target == source_b { source_a } else { target };
                if accum != source_a { xmm(output, 0x6f, accum, source_a); }
                shuffle(output, 0xc6, accum, source_b, (a & 1) | ((b & 1) << 1));
                accum
            }
        };
        select_pair(&mut result, control & 15, high_scratch, false);
        let high = select_pair(&mut result, control >> 4, dst, true);
        upper(&mut result, d.dst, high as u8, 0x7f);
        xmm(&mut result, 0x6f, dst, high_scratch);
        return Some(result);
    }
    if let Op::ShuffleWords { high, control } = d.op {
        let shuffle = |output: &mut Vec<u8>, destination: usize, source: usize| {
            output.push(if high { 0xf3 } else { 0xf2 });
            let rex = 0x40 | ((destination >> 3) << 2) | (source >> 3);
            if rex != 0x40 { output.push(rex as u8); }
            output.extend_from_slice(&[0x0f, 0x70, 0xc0 | ((destination as u8 & 7) << 3) | (source as u8 & 7), control]);
        };
        shuffle(&mut result, dst, lhs);
        if d.wide {
            upper(&mut result, d.a, second, 0x6f);
            shuffle(&mut result, high_scratch, high_scratch);
        } else {
            xmm(&mut result, 0xef, high_scratch, high_scratch);
        }
        upper(&mut result, d.dst, second, 0x7f);
        return Some(result);
    }
    if let Op::TransferHalf { insert, high } = d.op {
        if insert {
            if high {
                upper(&mut result, d.dst, rhs as u8, 0x7f);
                if dst != lhs { xmm(&mut result, 0x6f, dst, lhs); }
            } else {
                upper(&mut result, d.a, second, 0x6f);
                if dst != rhs { xmm(&mut result, 0x6f, dst, rhs); }
                upper(&mut result, d.dst, second, 0x7f);
            }
        } else {
            if high {
                upper(&mut result, d.a, dst as u8, 0x6f);
            } else if dst != lhs {
                xmm(&mut result, 0x6f, dst, lhs);
            }
            xmm(&mut result, 0xef, high_scratch, high_scratch);
            upper(&mut result, d.dst, second, 0x7f);
        }
        return Some(result);
    }
    if let Op::Broadcast { dword } = d.op {
        xmm(&mut result, 0x70, dst, lhs);
        result.push(if dword { 0 } else { 0x44 });
        if d.wide {
            upper(&mut result, d.dst, dst as u8, 0x7f);
        } else {
            xmm(&mut result, 0xef, high_scratch, high_scratch);
            upper(&mut result, d.dst, second, 0x7f);
        }
        return Some(result);
    }
    let opcode = match d.op {
        Op::Move => None,
        Op::And => Some(0xdb), Op::AndNot => Some(0xdf), Op::Or => Some(0xeb), Op::Xor => Some(0xef),
        Op::Packed(opcode) => Some(opcode),
        _ => return None,
    };
    if let Some(opcode) = opcode {
        // The scratch handles all three-operand alias patterns, including
        // a destination that is also the right operand of a subtraction.
        let accum = if dst == rhs && dst != lhs { high_scratch } else { dst };
        if accum != lhs { xmm(&mut result, 0x6f, accum, lhs); }
        xmm(&mut result, opcode, accum, rhs);
        if accum != dst { xmm(&mut result, 0x6f, dst, accum); }
    } else if dst != lhs {
        xmm(&mut result, 0x6f, dst, lhs);
    }
    if d.wide {
        upper(&mut result, d.a, second, 0x6f);
        if let Some(opcode) = opcode {
            upper(&mut result, d.b, first, 0x6f);
            xmm(&mut result, opcode, high_scratch, low_scratch);
        }
    } else {
        xmm(&mut result, 0xef, high_scratch, high_scratch);
    }
    upper(&mut result, d.dst, second, 0x7f);
    Some(result)
}

// Windows cannot save a nonexistent YMM upper half on this host. This shadow is
// per OS thread; explicit guest context save/restore is not implemented.
std::thread_local! {
    static UPPER: std::cell::RefCell<AlignedBank> = const { std::cell::RefCell::new(AlignedBank([[0;2];16])) };
}

pub(crate) fn emulate(code: &[u8], lo: &mut Bank) -> Option<usize> {
    if let Some(d)=decode_broadcast_permute(code) {return emulate_broadcast_permute_reg(code,d,lo);}
    let d = decode(code)?;
    UPPER.try_with(|hi| {
        let mut hi = hi.try_borrow_mut().ok()?;
        apply(d, lo, &mut hi);
        Some(d.len)
    }).ok().flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test] fn wide_xor() {
        let mut lo = [[0;2];16]; let mut hi = lo;
        lo[0]=[0xff,0xf0]; lo[1]=[0x0f,0x55]; hi[0]=[3,8]; hi[1]=[1,4];
        apply(decode(&[0xc5,0xfd,0xef,0xc1]).unwrap(), &mut lo, &mut hi);
        assert_eq!(lo[0],[0xf0,0xa5]); assert_eq!(hi[0],[2,12]);
    }
    #[test] fn narrow_xor_zeros_upper() {
        let mut lo = [[0;2];16]; let mut hi = [[7;2];16];
        lo[2]=[1,2]; lo[3]=[4,8];
        apply(decode(&[0xc5,0xe9,0xef,0xcb]).unwrap(), &mut lo, &mut hi);
        assert_eq!(lo[1],[5,10]); assert_eq!(hi[1],[0,0]); assert_eq!(hi[2],[7,7]);
    }
    #[test] fn high_register_move() {
        let mut lo = [[0;2];16]; let mut hi = lo; lo[9]=[11,22]; hi[9]=[33,44];
        apply(decode(&[0xc4,0x41,0x7d,0x6f,0xc1]).unwrap(), &mut lo, &mut hi);
        assert_eq!(lo[8],[11,22]); assert_eq!(hi[8],[33,44]);
    }
    #[test] fn zero_operations() {
        let mut lo = [[1;2];16]; let mut hi = [[2;2];16];
        apply(decode(&[0xc5,0xf8,0x77]).unwrap(), &mut lo, &mut hi);
        assert_eq!(lo,[[1;2];16]); assert_eq!(hi,[[0;2];16]);
        apply(decode(&[0xc5,0xfc,0x77]).unwrap(), &mut lo, &mut hi);
        assert_eq!(lo,[[0;2];16]); assert_eq!(hi,[[0;2];16]);
    }
    #[test] fn reject_unknown_memory_and_truncated() {
        for bytes in [&[0xc5,0xf8,0x10,0x00][..], &[0xc5,0xf8,0x58,0xc0], &[0xc5,0xe8,0x10,0xc1], &[0xc4,0x41], &[0x0f,0x0b]] {
            assert!(decode(bytes).is_none(), "{bytes:02x?}");
        }
    }
    #[test] fn register_store_direction() {
        let mut lo = [[0;2];16]; let mut hi = [[3;2];16]; lo[0]=[8,9];
        apply(decode(&[0xc5,0xf9,0x7f,0xc1]).unwrap(), &mut lo, &mut hi);
        assert_eq!(lo[1],[8,9]); assert_eq!(hi[1],[0,0]);
    }
}


// Stage 2: ordinary 64-bit effective addresses and full-width vector memory operands.
// Segment/address-size overrides and masked/scalar operations are deliberately excluded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MemDecoded {
    op: Op, reg: usize, lhs: usize, wide: bool, aligned: bool,
    store: bool, address: u64, len: usize,
}

fn decode_memory(c: &[u8], gpr: &[u64; 16], rip: u64) -> Option<MemDecoded> {
    let (p, r, x, b, i) = match *c.first()? {
        0xc5 => { let p = *c.get(1)?; (p, if p & 0x80 == 0 {8} else {0}, 0, 0, 2) }
        0xc4 => { let q = *c.get(1)?; if q & 31 != 1 {return None;}
            (*c.get(2)?, if q & 0x80 == 0 {8} else {0}, if q & 0x40 == 0 {8} else {0}, if q & 0x20 == 0 {8} else {0}, 3) }
        _ => return None,
    };
    let pp = p & 3;
    let wide = p & 4 != 0;
    let lhs = ((!p >> 3) & 15) as usize;
    let opcode = *c.get(i)?;
    let (op, store, aligned) = match (pp, opcode) {
        (0 | 1, 0x10) | (2, 0x6f) if lhs == 0 => (Op::Move, false, false),
        (0 | 1, 0x11) | (2, 0x7f) if lhs == 0 => (Op::Move, true, false),
        (0 | 1, 0x28) | (1, 0x6f) if lhs == 0 => (Op::Move, false, true),
        (0 | 1, 0x29) | (1, 0x7f) if lhs == 0 => (Op::Move, true, true),
        (0 | 1, 0x54) | (1, 0xdb) => (Op::And, false, false),
        (0 | 1, 0x55) | (1, 0xdf) => (Op::AndNot, false, false),
        (0 | 1, 0x56) | (1, 0xeb) => (Op::Or, false, false),
        (0 | 1, 0x57) | (1, 0xef) => (Op::Xor, false, false),
        (1, op) if packed_opcode(op) => (Op::Packed(op), false, false),
        _ => return None,
    };
    let m = *c.get(i+1)?;
    let md = m >> 6;
    if md == 3 {return None;}
    let reg = ((m >> 3) & 7) as usize + r;
    let rm = (m & 7) as usize;
    let mut pos = i+2;
    let mut address = 0u64;
    let mut rip_relative = false;
    let mut disp32 = md == 2;
    if rm == 4 {
        let sib = *c.get(pos)?; pos += 1;
        let index = ((sib >> 3) & 7) as usize;
        let base = (sib & 7) as usize;
        if index != 4 || x != 0 {
            address = address.wrapping_add(gpr[index+x].wrapping_shl((sib >> 6) as u32));
        }
        if md == 0 && base == 5 {disp32 = true;} else {
            address = address.wrapping_add(gpr[base+b]);
        }
    } else if md == 0 && rm == 5 {
        disp32 = true; rip_relative = true;
    } else {address = gpr[rm+b];}
    let disp = if disp32 {
        let d = i32::from_le_bytes(c.get(pos..pos+4)?.try_into().ok()?) as i64;
        pos += 4; d
    } else if md == 1 {
        let d = *c.get(pos)? as i8 as i64; pos += 1; d
    } else {0};
    if rip_relative {address = rip.wrapping_add(pos as u64);}
    address = address.wrapping_add(disp as u64);
    Some(MemDecoded {op, reg, lhs, wide, aligned, store, address, len:pos})
}

fn apply_memory(d: MemDecoded, lo: &mut Bank, hi: &mut Bank,
    read: impl FnOnce(usize, usize) -> Option<[u8;32]>,
    write: impl FnOnce(usize, &[u8]) -> bool) -> Option<usize> {
    let size = if d.wide {32} else {16};
    let addr = usize::try_from(d.address).ok()?;
    addr.checked_add(size)?;
    if d.aligned && addr % size != 0 {return None;}
    if d.store {
        let mut bytes = [0u8;32];
        for (out, word) in bytes.chunks_exact_mut(8).zip(lo[d.reg].into_iter().chain(hi[d.reg])) {
            out.copy_from_slice(&word.to_le_bytes());
        }
        return write(addr, &bytes[..size]).then_some(d.len);
    }
    let bytes = read(addr,size)?;
    let mut words = [0u64;4];
    for (dst, src) in words.iter_mut().zip(bytes.chunks_exact(8)) {
        *dst = u64::from_le_bytes(src.try_into().ok()?);
    }
    if let Op::Packed(opcode) = d.op {
        let low = packed_half(opcode,lo[d.lhs],[words[0],words[1]]);
        let high = if d.wide { packed_half(opcode,hi[d.lhs],[words[2],words[3]]) } else { [0;2] };
        lo[d.reg]=low; hi[d.reg]=high;
        return Some(d.len);
    }
    let f = |a:u64,b:u64| match d.op {
        Op::Move => b, Op::And => a & b, Op::AndNot => !a & b,
        Op::Or => a | b, Op::Xor => a ^ b, _ => unreachable!(),
    };
    let low = [f(lo[d.lhs][0],words[0]), f(lo[d.lhs][1],words[1])];
    let high = if d.wide {[f(hi[d.lhs][0],words[2]),f(hi[d.lhs][1],words[3])]} else {[0;2]};
    lo[d.reg] = low; hi[d.reg] = high;
    Some(d.len)
}

pub(crate) fn emulate_memory(code: &[u8], lo: &mut Bank, gpr: &[u64;16], rip: u64,
    read: impl FnOnce(usize,usize)->Option<[u8;32]>,
    write: impl FnOnce(usize,&[u8])->bool) -> Option<usize> {
    if let Some(d)=decode_lane_scalar(code) {return emulate_lane_memory(code,d,lo,gpr,rip,read,write);}
    if let Some(d)=decode_scalar_move(code) {
        if !d.memory {return None;}
        return emulate_scalar_memory(code,d,lo,gpr,rip,read,write);
    }
    if let Some(d)=decode_broadcast_permute(code) {return emulate_broadcast_permute_mem(code,d,lo,gpr,rip,read);}
    let d = decode_memory(code,gpr,rip)?;
    UPPER.try_with(|hi| {
        let mut hi=hi.try_borrow_mut().ok()?;
        apply_memory(d,lo,&mut hi,read,write)
    }).ok().flatten()
}

#[cfg(test)]
mod memory_tests {
    use super::*;
    fn read_words(a:u64,b:u64,c:u64,d:u64)->[u8;32] {
        let mut bytes=[0u8;32];
        for (out,w) in bytes.chunks_exact_mut(8).zip([a,b,c,d]) {out.copy_from_slice(&w.to_le_bytes());}
        bytes
    }
    #[test] fn simple_and_negative_displacement() {
        let mut g=[0;16]; g[0]=0x2000;
        let d=decode_memory(&[0xc5,0xfc,0x10,0x40,0xe0],&g,0).unwrap();
        assert_eq!((d.address,d.len,d.wide),(0x1fe0,5,true));
    }
    #[test] fn rip_relative() {
        let d=decode_memory(&[0xc5,0xf8,0x10,0x05,0x20,0,0,0],&[0;16],0x1000).unwrap();
        assert_eq!((d.address,d.len),(0x1028,8));
    }
    #[test] fn extended_sib() {
        let mut g=[0;16];g[12]=0x3000;g[9]=4;
        let d=decode_memory(&[0xc4,0x01,0x7c,0x10,0x44,0x8c,0x20],&g,0).unwrap();
        assert_eq!((d.reg,d.address,d.len),(8,0x3030,7));
    }
    #[test] fn sib_no_base() {
        let mut g=[0;16];g[1]=4;
        let d=decode_memory(&[0xc5,0xfc,0x10,0x04,0x8d,0x00,0x20,0,0],&g,0).unwrap();
        assert_eq!((d.address,d.len),(0x2010,9));
    }
    #[test] fn load_and_store_256() {
        let mut g=[0;16];g[0]=0x2000;
        let mut lo=[[0;2];16];let mut hi=lo;
        let d=decode_memory(&[0xc5,0xfe,0x6f,0x00],&g,0).unwrap();
        assert_eq!(apply_memory(d,&mut lo,&mut hi,|a,n|{assert_eq!((a,n),(0x2000,32));Some(read_words(1,2,3,4))},|_,_|false),Some(4));
        assert_eq!(lo[0],[1,2]);assert_eq!(hi[0],[3,4]);
        let d=decode_memory(&[0xc5,0xfe,0x7f,0x00],&g,0).unwrap();
        assert_eq!(apply_memory(d,&mut lo,&mut hi,|_,_|None,|a,b|{assert_eq!(a,0x2000);assert_eq!(b,&read_words(1,2,3,4));true}),Some(4));
    }
    #[test] fn narrow_memory_xor_clears_upper() {
        let mut lo=[[0;2];16];let mut hi=[[7;2];16];lo[2]=[0x11,0x22];
        let d=decode_memory(&[0xc5,0xe9,0xef,0x08],&[0;16],0).unwrap();
        assert_eq!(apply_memory(d,&mut lo,&mut hi,|_,n|{assert_eq!(n,16);Some(read_words(1,2,3,4))},|_,_|false),Some(4));
        assert_eq!(lo[1],[0x10,0x20]);assert_eq!(hi[1],[0,0]);assert_eq!(hi[2],[7,7]);
    }
    #[test] fn alignment_and_failed_read_preserve_registers() {
        let mut g=[0;16];g[0]=0x2001;
        let mut lo=[[1;2];16];let mut hi=[[2;2];16];
        let d=decode_memory(&[0xc5,0xfc,0x28,0x00],&g,0).unwrap();
        assert_eq!(apply_memory(d,&mut lo,&mut hi,|_,_|panic!("unaligned read"),|_,_|false),None);
        let d=decode_memory(&[0xc5,0xfc,0x10,0x00],&g,0).unwrap();
        assert_eq!(apply_memory(d,&mut lo,&mut hi,|_,_|None,|_,_|false),None);
        assert_eq!(lo,[[1;2];16]);assert_eq!(hi,[[2;2];16]);
    }
    #[test] fn rejects_register_scalar_truncated() {
        for c in [&[0xc5,0xfc,0x10,0xc0][..],&[0xc5,0xfa,0x10,0x00],&[0xc5,0xfc,0x10,0x05,0],&[0x67,0xc5,0xfc,0x10,0x00]] {assert!(decode_memory(c,&[0;16],0).is_none());}
    }
}


// Stage 3: lane-local integer operations via baseline x86-64 SSE2.
// These instructions do not change EFLAGS or MXCSR. Each YMM half can be
// calculated independently; this is not valid for cross-lane instructions.
fn packed_opcode(op: u8) -> bool {
    matches!(op, 0xfc|0xfd|0xfe|0xd4|0xf8|0xf9|0xfa|0xfb|0x74|0x75|0x76|0x64|0x65|0x66|0xd5|0x63|0x67|0x6b|0x6c|0x6d)
}
fn packed_half(op: u8, a: Half, b: Half) -> Half {
    if op == 0x29 {
        return std::array::from_fn(|i| if a[i] == b[i] { u64::MAX } else { 0 });
    }
    if op == 0x37 {
        return std::array::from_fn(|i| if a[i] as i64 > b[i] as i64 { u64::MAX } else { 0 });
    }
    use std::arch::x86_64::*;
    // SSE2 is baseline on x86-64, including Westmere. No AVX is needed.
    unsafe {
        let x: __m128i = std::mem::transmute(a);
        let y: __m128i = std::mem::transmute(b);
        let z = match op {
            0xfc => _mm_add_epi8(x,y), 0xfd => _mm_add_epi16(x,y),
            0xfe => _mm_add_epi32(x,y), 0xd4 => _mm_add_epi64(x,y),
            0xf8 => _mm_sub_epi8(x,y), 0xf9 => _mm_sub_epi16(x,y),
            0xfa => _mm_sub_epi32(x,y), 0xfb => _mm_sub_epi64(x,y),
            0x74 => _mm_cmpeq_epi8(x,y), 0x75 => _mm_cmpeq_epi16(x,y),
            0x76 => _mm_cmpeq_epi32(x,y),
            0x64 => _mm_cmpgt_epi8(x,y), 0x65 => _mm_cmpgt_epi16(x,y),
            0x66 => _mm_cmpgt_epi32(x,y), 0xd5 => _mm_mullo_epi16(x,y),
            0x63 => _mm_packs_epi16(x,y), 0x67 => _mm_packus_epi16(x,y),
            0x6b => _mm_packs_epi32(x,y),
            0x6c => _mm_unpacklo_epi64(x,y), 0x6d => _mm_unpackhi_epi64(x,y),
            _ => unreachable!(),
        };
        std::mem::transmute(z)
    }
}

#[cfg(test)]
mod packed_tests {
    use super::*;
    // Independent scalar reference, including overflow and signed comparisons.
    fn reference(op:u8,a:Half,b:Half)->Half {
        let width = match op {
            0xfc|0xf8|0x74|0x64 => 8,
            0xfd|0xf9|0x75|0x65|0xd5 => 16,
            0xfe|0xfa|0x76|0x66 => 32,
            0xd4|0xfb => 64,
            _=>panic!(),
        };
        let mask = u64::MAX >> (64-width);
        let mut out=[0;2];
        for word in 0..2 {
            for shift in (0..64).step_by(width) {
                let x=(a[word]>>shift)&mask;
                let y=(b[word]>>shift)&mask;
                let signed=|v:u64| ((v<<(64-width)) as i64)>>(64-width);
                let z=match op {
                    0xfc|0xfd|0xfe|0xd4 => x.wrapping_add(y),
                    0xf8|0xf9|0xfa|0xfb => x.wrapping_sub(y),
                    0xd5 => x.wrapping_mul(y),
                    0x74|0x75|0x76 => if x==y {mask} else {0},
                    0x64|0x65|0x66 => if signed(x)>signed(y) {mask} else {0},
                    _ => panic!(),
                };
                out[word]|=(z&mask)<<shift;
            }
        }
        out
    }
    #[test] fn native_sse2_matches_reference() {
        let mut seed=0xdead_beef_1234_5678u64;
        let mut next=|| {seed^=seed<<13;seed^=seed>>7;seed^=seed<<17;seed};
        for op in [0xfc,0xfd,0xfe,0xd4,0xf8,0xf9,0xfa,0xfb,0x74,0x75,0x76,0x64,0x65,0x66,0xd5] {
            for _ in 0..1024 {
                let a=[next(),next()];let b=[next(),next()];
                assert_eq!(packed_half(op,a,b),reference(op,a,b),"opcode {op:02x}");
            }
            for (a,b) in [([u64::MAX;2],[1;2]),([0;2],[u64::MAX;2]),([u64::MAX;2],[u64::MAX;2]),([0x8080_8080_8080_8080;2],[0x7f7f_7f7f_7f7f_7f7f;2])] {
                assert_eq!(packed_half(op,a,b),reference(op,a,b));
            }
        }
    }
    #[test] fn all_packed_encodings_register_and_memory() {
        for op in [0xfc,0xfd,0xfe,0xd4,0xf8,0xf9,0xfa,0xfb,0x74,0x75,0x76,0x64,0x65,0x66,0xd5] {
            let d=decode(&[0xc5,0xed,op,0xc1]).unwrap();
            assert_eq!((d.op,d.dst,d.a,d.b,d.wide,d.len),(Op::Packed(op),0,2,1,true,4));
            let m=decode_memory(&[0xc5,0xed,op,0x00],&[0x2000;16],0).unwrap();
            assert_eq!((m.op,m.reg,m.lhs,m.address,m.wide,m.len),(Op::Packed(op),0,2,0x2000,true,4));
        }
    }
    #[test] fn wide_register_add_and_alias() {
        let mut lo=[[0;2];16];let mut hi=lo;
        lo[2]=[u64::MAX,3];lo[1]=[1,4];hi[2]=[8,9];hi[1]=[10,11];
        apply(decode(&[0xc5,0xed,0xd4,0xc1]).unwrap(),&mut lo,&mut hi);
        assert_eq!(lo[0],[0,7]);assert_eq!(hi[0],[18,20]);
        apply(decode(&[0xc5,0xfd,0xd4,0xc0]).unwrap(),&mut lo,&mut hi);
        assert_eq!(lo[0],[0,14]);assert_eq!(hi[0],[36,40]);
    }
    #[test]
    fn cached_qword_unpacks_preserve_lane_order_and_aliases() {
        use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        context.Rip = 0x1000;
        context.EFlags = 0x8d7;
        unsafe {
            context.Anonymous.FltSave.XmmRegisters[1].Low = 10;
            context.Anonymous.FltSave.XmmRegisters[1].High = 11;
            context.Anonymous.FltSave.XmmRegisters[2].Low = 20;
            context.Anonymous.FltSave.XmmRegisters[2].High = 21;
        }
        UPPER.with(|bank| {
            let mut bank = bank.borrow_mut();
            bank[1] = [12, 13];
            bank[2] = [22, 23];
        });
        // VPUNPCKLQDQ YMM1,YMM2,YMM1; VPUNPCKHQDQ XMM2,XMM2,XMM1.
        let code = [0xc5, 0xed, 0x6c, 0xc9, 0xc5, 0xe9, 0x6d, 0xd1];
        assert_eq!(run_cached_registers(&mut context, &code), Some(2));
        let registers = unsafe { &context.Anonymous.FltSave.XmmRegisters };
        assert_eq!((registers[1].Low, registers[1].High), (20, 10));
        assert_eq!((registers[2].Low, registers[2].High), (21, 10));
        assert_eq!((context.Rip, context.EFlags), (0x1008, 0x8d7));
        UPPER.with(|bank| {
            let bank = bank.borrow();
            assert_eq!(bank[1], [22, 12]);
            assert_eq!(bank[2], [0, 0]);
        });
    }
    #[test]
    fn cached_wide_qword_equality_checks_entire_lanes() {
        if !std::is_x86_feature_detected!("sse4.1") { return; }
        use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
        let mut context: CONTEXT = unsafe { std::mem::zeroed() };
        context.Rip = 0x1000;
        context.EFlags = 0x8d7;
        unsafe {
            let registers = &mut context.Anonymous.FltSave.XmmRegisters;
            registers[1].Low = 1;
            registers[1].High = 2;
            registers[2].Low = 0x100000001;
            registers[2].High = 2;
        }
        UPPER.with(|bank| {
            let mut bank = bank.borrow_mut();
            bank[1] = [3, 4];
            bank[2] = [3, 5];
        });
        // VPCMPEQQ YMM1,YMM2,YMM1; VPOR YMM1,YMM1,YMM1.
        let code = [0xc4, 0xe2, 0x6d, 0x29, 0xc9, 0xc5, 0xf5, 0xeb, 0xc9];
        assert_eq!(run_cached_registers(&mut context, &code), Some(2));
        let register = unsafe { &context.Anonymous.FltSave.XmmRegisters[1] };
        assert_eq!((register.Low, register.High), (0, -1));
        assert_eq!((context.Rip, context.EFlags), (0x1009, 0x8d7));
        UPPER.with(|bank| assert_eq!(bank.borrow()[1], [u64::MAX, 0]));
    }
    #[test] fn narrow_packed_clears_upper() {
        let mut lo=[[0;2];16];let mut hi=[[7;2];16];
        lo[2]=[1,2];lo[1]=[3,4];
        apply(decode(&[0xc5,0xe9,0xd4,0xc1]).unwrap(),&mut lo,&mut hi);
        assert_eq!(lo[0],[4,6]);assert_eq!(hi[0],[0,0]);assert_eq!(hi[1],[7,7]);
    }
    #[test] fn memory_operand_packed_and_failed_read() {
        let mut lo=[[0;2];16];let mut hi=lo;
        lo[2]=[1,2];hi[2]=[3,4];
        let d=decode_memory(&[0xc5,0xed,0xd4,0x00],&[0x2000;16],0).unwrap();
        let mut bytes=[0u8;32];
        for (o,v) in bytes.chunks_exact_mut(8).zip([10u64,20,30,40]) {o.copy_from_slice(&v.to_le_bytes());}
        assert_eq!(apply_memory(d,&mut lo,&mut hi,|a,n| {assert_eq!((a,n),(0x2000,32));Some(bytes)},|_,_|false),Some(4));
        assert_eq!(lo[0],[11,22]);assert_eq!(hi[0],[33,44]);
        assert_eq!(apply_memory(d,&mut lo,&mut hi,|_,_|None,|_,_|false),None);
        assert_eq!(lo[0],[11,22]);assert_eq!(hi[0],[33,44]);
    }
    #[test] fn unsupported_prefix_and_opcode_rejected() {
        for c in [&[0xc5,0xec,0xfc,0xc1][..],&[0xc5,0xef,0xfc,0xc1],&[0xc4,0xe2,0x6d,0x40,0xc1],&[0xc5,0xed,0xfc]] {
            assert!(decode(c).is_none());
        }
        assert!(decode_memory(&[0xc5,0xec,0xfc,0x00],&[0;16],0).is_none());
    }
}


// Stage 5: scalar VEX MOVD/MOVQ transfers, with exact VEX prefix validation.
// A GPR destination does not change vector state; an XMM destination clears
// bits above the transferred value, including its shadow YMM upper half.
#[derive(Clone, Copy)]
struct ScalarMove { op: u8, reg: usize, rm: usize, size: usize, len: usize, memory: bool, opcode_at: usize }
fn decode_scalar_move(c: &[u8]) -> Option<ScalarMove> {
    let (p,r,b,i,w) = match *c.first()? {
        0xc5 => { let p=*c.get(1)?; (p, if p&0x80==0 {8} else {0}, 0, 2, false) },
        0xc4 => { let q=*c.get(1)?; if q&31!=1 {return None;}
            let p=*c.get(2)?; (p, if q&0x80==0 {8} else {0}, if q&0x20==0 {8} else {0}, 3, p&0x80!=0) },
        _ => return None,
    };
    if p&0x7c!=0x78 {return None;} // reserved vvvv=1111, L=0
    let op = match (p&3,*c.get(i)?) {
        (1,0x6e) => 0, // GPR/mem -> XMM
        (1,0x7e) => 1, // XMM -> GPR/mem
        (2,0x7e) => 2, // XMM/mem -> XMM, 64 bits
        (1,0xd6) => 3, // XMM -> XMM/mem, 64 bits
        _ => return None,
    };
    let m=*c.get(i+1)?;
    Some(ScalarMove {op, reg:((m>>3)&7) as usize+r, rm:(m&7) as usize+b,
        size:if op>=2 || w {8} else {4}, len:i+2, memory:m>>6!=3, opcode_at:i})
}
fn scalar_value(v:u64,size:usize)->u64 { if size==4 {v as u32 as u64} else {v} }
fn scalar_set_xmm(lo:&mut Bank, reg:usize, v:u64)->Option<()> {
    UPPER.try_with(|hi| {
        let mut hi=hi.try_borrow_mut().ok()?;
        lo[reg]=[v,0]; hi[reg]=[0,0]; Some(())
    }).ok().flatten()
}
pub(crate) fn emulate_scalar_register(c:&[u8],lo:&mut Bank,gpr:&mut [u64;16])->Option<usize> {
    if let Some(d)=decode_lane_scalar(c) {return emulate_lane_register(c,d,lo,gpr);}
    let d=decode_scalar_move(c)?;
    if d.memory {return None;}
    match d.op {
        0 => scalar_set_xmm(lo,d.reg,scalar_value(gpr[d.rm],d.size))?,
        1 => gpr[d.rm]=scalar_value(lo[d.reg][0],d.size),
        2 => {let v=lo[d.rm][0]; scalar_set_xmm(lo,d.reg,v)?;},
        3 => {let v=lo[d.reg][0]; scalar_set_xmm(lo,d.rm,v)?;},
        _ => return None,
    }
    Some(d.len)
}
fn scalar_memory_address(c:&[u8],d:ScalarMove,gpr:&[u64;16],rip:u64)->Option<(usize,usize)> {
    // Reuse the existing tested ModRM/SIB/RIP-relative address decoder.
    // Substituting a same-length full-vector move affects only decoding, never
    // executable memory or the width of the actual scalar read/write.
    let mut copy=[0u8;16]; let n=c.len().min(copy.len()); copy[..n].copy_from_slice(&c[..n]);
    copy[d.opcode_at-1]=(copy[d.opcode_at-1]&!3)|1;
    copy[d.opcode_at]=0x10;
    let m=decode_memory(&copy[..n],gpr,rip)?;
    let address=usize::try_from(m.address).ok()?;
    address.checked_add(d.size)?;
    Some((address,m.len))
}
fn emulate_scalar_memory(c:&[u8],d:ScalarMove,lo:&mut Bank,gpr:&[u64;16],rip:u64,
    read:impl FnOnce(usize,usize)->Option<[u8;32]>,
    write:impl FnOnce(usize,&[u8])->bool)->Option<usize> {
    let (address,len)=scalar_memory_address(c,d,gpr,rip)?;
    if d.op==1 || d.op==3 {
        return write(address,&lo[d.reg][0].to_le_bytes()[..d.size]).then_some(len);
    }
    let bytes=read(address,d.size)?;
    let mut v=[0u8;8]; v[..d.size].copy_from_slice(&bytes[..d.size]);
    scalar_set_xmm(lo,d.reg,u64::from_le_bytes(v))?;
    Some(len)
}
#[cfg(test)]
mod scalar_move_tests {
    use super::*;
    #[test] fn crash_instruction() {
        let mut l=[[0;2];16]; let mut g=[0;16]; l[0]=[0xfedcba9876543210,99];
        assert_eq!(emulate_scalar_register(&[0xc4,0xe1,0xf9,0x7e,0xc1],&mut l,&mut g),Some(5));
        assert_eq!(g[1],0xfedcba9876543210); assert_eq!(l[0][1],99);
    }
    #[test]
    fn cached_byte_extraction_keeps_vector_lanes() {
        if !std::is_x86_feature_detected!("sse4.1") { return; }
        use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Rip = 0x1000;
        ctx.EFlags = 0x8d7;
        ctx.R10 = u64::MAX;
        ctx.R9 = u64::MAX;
        let low = 0x0706_0504_0302_0100;
        let high = 0x0f0e_0d0c_0b0a_0908;
        unsafe {
            let x = &mut ctx.Anonymous.FltSave.XmmRegisters[12];
            x.Low = low;
            x.High = high;
        }
        UPPER.with(|bank| bank.borrow_mut()[12] = [0xaaaa, 0xbbbb]);
        let code = [0xc4, 0x43, 0x79, 0x14, 0xe2, 1, 0xc4, 0x43, 0x79, 0x14, 0xe1, 15];
        assert_eq!(run_cached_registers(&mut ctx, &code), Some(2));
        assert_eq!((ctx.R10, ctx.R9, ctx.Rip, ctx.EFlags), (1, 15, 0x100c, 0x8d7));
        let x = unsafe { &ctx.Anonymous.FltSave.XmmRegisters[12] };
        assert_eq!((x.Low, x.High), (low, high));
        UPPER.with(|bank| assert_eq!(bank.borrow()[12], [0xaaaa, 0xbbbb]));
    }
    #[test]
    fn cached_gpr_moves_clear_upper_and_preserve_context() {
        use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Rip = 0x1000;
        ctx.EFlags = 0x8d7;
        ctx.R10 = 0x1234_5678_9abc_def0;
        ctx.R11 = u64::MAX;
        unsafe { ctx.Anonymous.FltSave.XmmRegisters[1].High = -1; }
        UPPER.with(|bank| bank.borrow_mut()[1] = [u64::MAX; 2]);
        // VMOVQ XMM1,R10; VMOVD R11D,XMM1.
        let code = [0xc4, 0xc1, 0xf9, 0x6e, 0xca, 0xc4, 0xc1, 0x79, 0x7e, 0xcb];
        assert_eq!(run_cached_registers(&mut ctx, &code), Some(2));
        let lo = unsafe { &ctx.Anonymous.FltSave.XmmRegisters[1] };
        assert_eq!((lo.Low, lo.High), (0x1234_5678_9abc_def0, 0));
        UPPER.with(|bank| assert_eq!(bank.borrow()[1], [0, 0]));
        assert_eq!((ctx.R10, ctx.R11, ctx.Rip, ctx.EFlags), (0x1234_5678_9abc_def0, 0x9abc_def0, 0x100a, 0x8d7));
    }
    #[test] fn gpr_to_xmm_and_upper_clear() {
        let mut l=[[99;2];16]; let mut g=[0;16]; g[1]=0xfedcba9876543210;
        UPPER.with(|h|**h.borrow_mut()=[[77;2];16]);
        assert_eq!(emulate_scalar_register(&[0xc4,0xe1,0xf9,0x6e,0xc1],&mut l,&mut g),Some(5));
        assert_eq!(l[0],[g[1],0]); UPPER.with(|h| {assert_eq!(h.borrow()[0],[0,0]); assert_eq!(h.borrow()[1],[77,77]);});
    }
    #[test] fn movd_zero_extend_and_extended_registers() {
        let mut l=[[0;2];16]; let mut g=[u64::MAX;16]; l[8]=[0xfedcba9876543210,0];
        assert_eq!(emulate_scalar_register(&[0xc4,0x41,0x79,0x7e,0xc1],&mut l,&mut g),Some(5));
        assert_eq!(g[9],0x76543210);
    }
    #[test] fn xmm_to_xmm_and_invalid_prefix() {
        let mut l=[[3;2];16]; let mut g=[0;16]; l[1]=[123,456];
        assert_eq!(emulate_scalar_register(&[0xc5,0xfa,0x7e,0xc1],&mut l,&mut g),Some(4));
        assert_eq!(l[0],[123,0]);
        assert_eq!(emulate_scalar_register(&[0xc5,0xf9,0xd6,0xc2],&mut l,&mut g),Some(4));
        assert_eq!(l[2],[123,0]);
        assert!(decode_scalar_move(&[0xc5,0xfd,0x7e,0xc1]).is_none());
        assert!(decode_scalar_move(&[0xc5,0xe9,0x7e,0xc1]).is_none());
    }
    #[test] fn scalar_mem_store_load() {
        let mut l=[[0;2];16]; let mut g=[0;16]; g[0]=0x1000; l[0]=[123,456];
        let c=[0xc4,0xe1,0xf9,0x7e,0x40,0x08];
        assert_eq!(emulate_scalar_memory(&c,decode_scalar_move(&c).unwrap(),&mut l,&g,0,|_,_|None,|a,b|{assert_eq!(a,0x1008);assert_eq!(b,&123u64.to_le_bytes());true}),Some(6));
        let c=[0xc5,0xf9,0x6e,0x05,0x10,0,0,0];
        assert_eq!(emulate_scalar_memory(&c,decode_scalar_move(&c).unwrap(),&mut l,&g,0x2000,|a,n|{assert_eq!((a,n),(0x2018,4));Some([0x12;32])},|_,_|false),Some(8));
        assert_eq!(l[0],[0x12121212,0]);
    }
}


// Stage 6: scalar lane extraction and insertion. No guest flags change.
#[derive(Clone, Copy)]
struct LaneScalar { insert: bool, reg: usize, rm: usize, lhs: usize, size: usize, pos: usize, memory: bool, reverse: bool }
fn decode_lane_scalar(c:&[u8])->Option<LaneScalar> {
    let (map,p,r,b,i)=match *c.first()? {
        0xc5=>{let p=*c.get(1)?; (1,p,if p&0x80==0 {8}else{0},0,2)},
        0xc4=>{let q=*c.get(1)?; (q&31,*c.get(2)?,if q&0x80==0 {8}else{0},if q&0x20==0 {8}else{0},3)},
        _=>return None,
    };
    if p&7!=1 {return None;} // 66, L=0
    let w=p&0x80!=0 && i==3;
    let (insert,size,reverse)=match (map,*c.get(i)?) {
        (3,0x14)=>(false,1,false),
        (3,0x15)=>(false,2,false),
        (3,0x16)=>(false,if w {8}else{4},false),
        (3,0x17)=>(false,4,false), // VEXTRACTPS
        (1,0xc5)=>(false,2,true), // VPEXTRW: reg field is GPR
        (1,0xc4)=>(true,2,false), // VPINSRW
        (3,0x20)=>(true,1,false),
        (3,0x22)=>(true,if w {8}else{4},false),
        _=>return None,
    };
    let lhs=(!p>>3 & 15) as usize;
    if !insert && lhs!=0 {return None;}
    let m=*c.get(i+1)?; let memory=m>>6!=3;
    if reverse && memory {return None;}
    Some(LaneScalar{insert,reg:((m>>3)&7) as usize+r,rm:(m&7) as usize+b,lhs,size,pos:i+2,memory,reverse})
}
fn lane_shift(size:usize,imm:u8)->(usize,u32,u64) {
    let byte=(imm as usize % (16/size))*size;
    let mask=if size==8 {u64::MAX}else{(1u64<<(size*8))-1};
    (byte/8,((byte%8)*8) as u32,mask)
}
fn lane_read(v:[u64;2],size:usize,imm:u8)->u64 {
    let (i,s,m)=lane_shift(size,imm); (v[i]>>s)&m
}
fn lane_insert(lo:&mut Bank,d:LaneScalar,imm:u8,value:u64)->Option<()> {
    let (i,s,m)=lane_shift(d.size,imm); let mut v=lo[d.lhs];
    v[i]=(v[i]&!(m<<s))|((value&m)<<s);
    UPPER.try_with(|hi| {let mut hi=hi.try_borrow_mut().ok()?;lo[d.reg]=v;hi[d.reg]=[0;2];Some(())}).ok().flatten()
}
fn emulate_lane_register(c:&[u8],d:LaneScalar,lo:&mut Bank,gpr:&mut [u64;16])->Option<usize> {
    if d.memory {return None;}
    let imm=*c.get(d.pos)?;
    if d.insert {lane_insert(lo,d,imm,gpr[d.rm])?;}
    else {let (src,dst)=if d.reverse {(d.rm,d.reg)}else{(d.reg,d.rm)};gpr[dst]=lane_read(lo[src],d.size,imm);}
    Some(d.pos+1)
}
fn emulate_lane_memory(c:&[u8],d:LaneScalar,lo:&mut Bank,gpr:&[u64;16],rip:u64,
    read:impl FnOnce(usize,usize)->Option<[u8;32]>,write:impl FnOnce(usize,&[u8])->bool)->Option<usize> {
    if !d.memory {return None;}
    // Normalize only the decoder's temporary copy to a same-length VMOVUPD.
    let mut copy=[0u8;16]; let n=c.len().min(16);copy[..n].copy_from_slice(&c[..n]);
    if copy[0]==0xc4 {copy[1]=(copy[1]&0xe0)|1;}
    copy[d.pos-3]=0x79;copy[d.pos-2]=0x10;
    // RIP-relative address includes the lane immediate byte.
    let m=decode_memory(&copy[..n],gpr,rip.wrapping_add(1))?;
    let imm=*c.get(m.len)?; let address=usize::try_from(m.address).ok()?;
    address.checked_add(d.size)?;
    if d.insert {let data=read(address,d.size)?; let mut v=[0;8];v[..d.size].copy_from_slice(&data[..d.size]);lane_insert(lo,d,imm,u64::from_le_bytes(v))?;}
    else if !write(address,&lane_read(lo[d.reg],d.size,imm).to_le_bytes()[..d.size]) {return None;}
    Some(m.len+1)
}
#[cfg(test)]
mod lane_scalar_tests {
    use super::*;
    #[test] fn actual_crash() {let mut l=[[0;2];16];let mut g=[0;16];l[0]=[0x20,0x489fffe0];let c=[0xc4,0xe3,0xf9,0x16,0xc1,1];assert_eq!(emulate_scalar_register(&c,&mut l,&mut g),Some(6));assert_eq!(g[1],0x489fffe0);assert_eq!(l[0],[0x20,0x489fffe0]);}
    #[test] fn extract_all_widths() {let mut l=[[0;2];16];let mut g=[u64::MAX;16];l[0]=[0x0706050403020100,0xff0e0d0c0b0a0908];for (c,v) in [([0xc4,0xe3,0x79,0x14,0xc1,15],255),([0xc4,0xe3,0x79,0x15,0xc1,7],0xff0e),([0xc4,0xe3,0x79,0x16,0xc1,3],0xff0e0d0c),([0xc4,0xe3,0x79,0x17,0xc1,3],0xff0e0d0c)] {assert_eq!(emulate_scalar_register(&c,&mut l,&mut g),Some(6));assert_eq!(g[1],v);}let c=[0xc5,0xf9,0xc5,0xc8,7];assert_eq!(emulate_scalar_register(&c,&mut l,&mut g),Some(5));assert_eq!(g[1],0xff0e);}
    #[test] fn insert_and_clear() {let mut l=[[0;2];16];let mut g=[0;16];l[2]=[123,456];g[1]=999;UPPER.with(|h|**h.borrow_mut()=[[77;2];16]);let c=[0xc4,0xe3,0xe9,0x22,0xc1,1];assert_eq!(emulate_scalar_register(&c,&mut l,&mut g),Some(6));assert_eq!(l[0],[123,999]);assert_eq!(l[2],[123,456]);UPPER.with(|h|assert_eq!(h.borrow()[0],[0;2]));}
    #[test] fn rip_relative_extract() {let mut l=[[0;2];16];let g=[0;16];l[0]=[5,0x123456789abcdef0];let c=[0xc4,0xe3,0xf9,0x16,0x05,0x10,0,0,0,1];assert_eq!(emulate_lane_memory(&c,decode_lane_scalar(&c).unwrap(),&mut l,&g,0x1000,|_,_|None,|a,b|{assert_eq!(a,0x101a);assert_eq!(b,&0x123456789abcdef0u64.to_le_bytes());true}),Some(10));}
    #[test] fn memory_insert_and_invalid() {let mut l=[[0;2];16];let mut g=[0;16];g[1]=0x2000;l[2]=[123,456];let c=[0xc4,0xe3,0xe9,0x22,0x41,8,1];assert_eq!(emulate_lane_memory(&c,decode_lane_scalar(&c).unwrap(),&mut l,&g,0,|a,n|{assert_eq!((a,n),(0x2008,8));Some([0x12;32])},|_,_|false),Some(7));assert_eq!(l[0],[123,0x1212121212121212]);assert!(decode_lane_scalar(&[0xc4,0xe3,0xfd,0x16,0xc1,1]).is_none());assert!(decode_lane_scalar(&[0xc4,0xe3,0xe9,0x16,0xc1,1]).is_none());}
}


// Stage 7: BMI1 uses VEX encoding, but operates on GPRs, not vector state.
// Defined flags are reproduced; undefined flags are left unchanged.
pub(crate) fn emulate_bmi1(c: &[u8], g: &mut [u64;16], flags: &mut u32, rip: u64,
    read: impl FnOnce(usize,usize)->Option<[u8;32]>) -> Option<usize> {
    if matches!(c, [0xc4, map, control, 0xf0, ..] if map & 31 == 3 && control & 0x7f == 0x7b) {
        return super::westmere_runtime::emulate_rorx(c, g, rip, read);
    }
    if c.len()<5 || c[0]!=0xc4 || c[1]&31!=2 || c[2]&7!=0 {return None;}
    let q=c[1]; let p=c[2]; let m=c[4];
    let ext=((m>>3)&7) as usize;
    let reg=ext+if q&0x80==0 {8}else{0};
    let v=(!p>>3 & 15) as usize;
    let rm=(m&7) as usize+if q&0x20==0 {8}else{0};
    let op=c[3];
    if !matches!(op,0xf2|0xf3|0xf7) || (op==0xf3 && !(1..=3).contains(&ext)) {return None;}
    let width=if p&0x80!=0 {64u32}else{32u32};
    let mask=if width==64 {u64::MAX}else{0xffff_ffff};
    let (src,len)=if m>>6==3 {(g[rm]&mask,5)}else{
        // Reuse the existing verified ModRM/SIB/disp decoder with a temporary
        // same-length VMOVUPS encoding. Only read the actual integer width.
        let mut buf=[0u8;16]; let n=c.len().min(16); buf[..n].copy_from_slice(&c[..n]);
        buf[1]=(q&0xe0)|1;buf[2]=0x78;buf[3]=0x10;
        let d=decode_memory(&buf[..n],g,rip)?;
        let address=usize::try_from(d.address).ok()?;let size=(width/8) as usize;
        address.checked_add(size)?;
        let data=read(address,size)?;let mut x=[0u8;8];x[..size].copy_from_slice(&data[..size]);
        (u64::from_le_bytes(x),d.len)
    };
    let (dst,result,carry)=match op {
        0xf2=>(reg,(!g[v]&src)&mask,false), // ANDN
        0xf3=>match ext {
            1=>(v,src&src.wrapping_sub(1),src==0), // BLSR
            2=>(v,(src^src.wrapping_sub(1))&mask,src==0), // BLSMSK
            3=>(v,src&src.wrapping_neg(),src!=0), // BLSI
            _=>return None,
        },
        0xf7=>{ // BEXTR: control low byte is start, next byte length.
            let start=(g[v]&255) as u32;let count=((g[v]>>8)&255) as u32;
            let result=if start>=width || count==0 {0}else{
                let bits=count.min(width-start);
                let field=if bits==64 {u64::MAX}else{(1u64<<bits)-1};
                (src>>start)&field
            };(reg,result,false)
        },
        _=>return None,
    };
    // All defined BMI1 arithmetic flags except SF for BEXTR (undefined).
    let mut changed=0x841u32; // OF, ZF, CF
    let mut set=(carry as u32)|(((result==0) as u32)<<6);
    if op!=0xf7 {changed|=0x80;set|=(((result>>(width-1))&1) as u32)<<7;}
    *flags=(*flags&!changed)|set;
    g[dst]=result&mask;
    Some(len)
}

#[cfg(test)]
#[test]
fn rorx_live_encodings_preserve_flags() {
    let mut g = [0u64; 16];
    let mut flags = 0x8d7;
    g[2] = 1;
    g[8] = u64::MAX;
    assert_eq!(emulate_bmi1(&[0xc4,0x63,0x7b,0xf0,0xc2,0x10], &mut g, &mut flags, 0, |_,_| None), Some(6));
    assert_eq!((g[8], flags), (0x10000, 0x8d7));
    assert_eq!(emulate_bmi1(&[0xc4,0xe3,0xfb,0xf0,0x05,0,0,0,0,65], &mut g, &mut flags, 0x1000, |addr,size| {
        assert_eq!((addr,size), (0x100a,8));
        let mut bytes = [0u8; 32];
        bytes[0] = 1;
        Some(bytes)
    }), Some(10));
    assert_eq!((g[0], flags), (1 << 63, 0x8d7));
}
#[cfg(test)]
mod bmi1_stage7_tests {
    use super::*;
    fn run(c:&[u8],g:&mut [u64;16],f:&mut u32)->Option<usize>{emulate_bmi1(c,g,f,0,|_,_|None)}
    #[test] fn crash_blsi() {let mut g=[0u64;16];g[7]=8;g[0]=0x71c;let mut f=0x8c2;assert_eq!(run(&[0xc4,0xe2,0x78,0xf3,0xdf],&mut g,&mut f),Some(5));assert_eq!(g[0],8);assert_eq!(g[7],8);assert_eq!(f&0x8c3,3);}
    #[test] fn zero_and_width() {let mut g=[0u64;16];g[7]=0xffff_ffff_0000_0000;g[0]=u64::MAX;let mut f=0;assert_eq!(run(&[0xc4,0xe2,0x78,0xf3,0xdf],&mut g,&mut f),Some(5));assert_eq!(g[0],0);assert_eq!(f&0xc1,0x40);assert_eq!(run(&[0xc4,0xe2,0xf8,0xf3,0xdf],&mut g,&mut f),Some(5));assert_eq!(g[0],1u64<<32);assert_eq!(f&0xc1,1);}
    #[test] fn blsr_blsmsk() {let mut g=[0u64;16];g[7]=0x28;let mut f=0;assert_eq!(run(&[0xc4,0xe2,0x78,0xf3,0xcf],&mut g,&mut f),Some(5));assert_eq!(g[0],0x20);assert_eq!(run(&[0xc4,0xe2,0x78,0xf3,0xd7],&mut g,&mut f),Some(5));assert_eq!(g[0],15);g[7]=0;run(&[0xc4,0xe2,0x78,0xf3,0xd7],&mut g,&mut f);assert_eq!(g[0],0xffff_ffff);assert_eq!(f&0xc1,0x81);}
    #[test] fn andn_bextr() {let mut g=[0u64;16];let mut f=0x801;g[1]=0x0f;g[2]=0xff;assert_eq!(run(&[0xc4,0xe2,0x70,0xf2,0xc2],&mut g,&mut f),Some(5));assert_eq!(g[0],0xf0);assert_eq!(f&0x841,0);g[1]=0x0404;g[2]=0xab;assert_eq!(run(&[0xc4,0xe2,0x70,0xf7,0xc2],&mut g,&mut f),Some(5));assert_eq!(g[0],0xa);g[1]=0xff40;run(&[0xc4,0xe2,0xf0,0xf7,0xc2],&mut g,&mut f);assert_eq!(g[0],0);assert_eq!(f&0x841,0x40);}
    #[test] fn extended_and_memory() {let mut g=[0u64;16];let mut f=0;g[9]=0x2000;let c=[0xc4,0xc2,0xb8,0xf3,0x59,8];assert_eq!(emulate_bmi1(&c,&mut g,&mut f,0,|a,n|{assert_eq!((a,n),(0x2008,8));let mut b=[0;32];b[..8].copy_from_slice(&0x8000_0000_0000_0000u64.to_le_bytes());Some(b)}),Some(6));assert_eq!(g[8],0x8000_0000_0000_0000);assert_eq!(f&0xc1,0x81);}
    #[test] fn rip_relative_and_reject() {let mut g=[0u64;16];let mut f=0;let c=[0xc4,0xe2,0x78,0xf3,0x1d,0x10,0,0,0];assert_eq!(emulate_bmi1(&c,&mut g,&mut f,0x1000,|a,n|{assert_eq!((a,n),(0x1019,4));Some([0x24;32])}),Some(9));assert_eq!(g[0],4);let before=(g,f);assert_eq!(run(&[0xc4,0xe2,0x7c,0xf3,0xdf],&mut g,&mut f),None);assert_eq!(run(&[0xc4,0xe2,0x78,0xf3,0xc7],&mut g,&mut f),None);assert_eq!((g,f),before);}
}


// Stage 8: bit-exact broadcast and cross-lane permutations, no FP arithmetic.
#[derive(Clone, Copy)]
struct BroadcastPermute { dst:usize, src:usize, wide:bool, memory:bool, size:usize, permute:bool }
fn decode_broadcast_permute(c:&[u8])->Option<BroadcastPermute> {
    if c.len()<5 || c[0]!=0xc4 {return None;}
    let q=c[1]; let p=c[2]; let m=c[4];
    if p&0x7b!=0x79 {return None;} // 66, reserved vvvv=1111; W and L checked below
    let wide=p&4!=0; let w=p&0x80!=0;
    let memory = m >> 6 != 3;
    let (size,permute)=match (q&31,c[3],w,wide) {
        (2,0x18,false,_)=>(4,false), // VBROADCASTSS
        (2,0x19,false,true)=>(8,false), // VBROADCASTSD
        (2,0x1a|0x5a,false,true) if memory => (16,false), // VBROADCASTF128/I128
        (2,0x78,false,_)=>(1,false),
        (2,0x79,false,_)=>(2,false),
        (2,0x58,false,_)=>(4,false),
        (2,0x59,false,_)=>(8,false),
        (3,0x00|0x01,true,true)=>(32,true),
        _=>return None,
    };
    Some(BroadcastPermute{dst:((m>>3)&7) as usize+if q&0x80==0{8}else{0},src:(m&7) as usize+if q&0x20==0{8}else{0},wide,memory,size,permute})
}
fn broadcast_permute_words(d:BroadcastPermute,src:[u64;4],imm:u8)->[u64;4] {
    if d.permute {
        std::array::from_fn(|i|src[((imm>>(2*i))&3) as usize])
    } else if d.size == 16 {
        [src[0], src[1], src[0], src[1]]
    } else {
        let mask=u64::MAX>>(64-8*d.size);
        let mut word=0u64;
        for shift in (0..64).step_by(d.size*8) {word|=(src[0]&mask)<<shift;}
        [word,word,if d.wide{word}else{0},if d.wide{word}else{0}]
    }
}
fn broadcast_permute_commit(d:BroadcastPermute,lo:&mut Bank,hi:&mut Bank,src:[u64;4],imm:u8) {
    let r=broadcast_permute_words(d,src,imm);
    lo[d.dst]=[r[0],r[1]];hi[d.dst]=[r[2],r[3]];
}
fn emulate_broadcast_permute_reg(c:&[u8],d:BroadcastPermute,lo:&mut Bank)->Option<usize> {
    if d.memory{return None;}
    let imm=if d.permute{*c.get(5)?}else{0};
    UPPER.try_with(|hi| {
        let mut hi=hi.try_borrow_mut().ok()?;
        let src=[lo[d.src][0],lo[d.src][1],hi[d.src][0],hi[d.src][1]];
        broadcast_permute_commit(d,lo,&mut hi,src,imm);
        Some(if d.permute{6}else{5})
    }).ok().flatten()
}
fn emulate_broadcast_permute_mem(c:&[u8],d:BroadcastPermute,lo:&mut Bank,gpr:&[u64;16],rip:u64,
    read:impl FnOnce(usize,usize)->Option<[u8;32]>)->Option<usize> {
    if !d.memory{return None;}
    // Reuse address decoding with a temporary VMOVUPS of identical prefix length.
    let mut buf=[0u8;16];let n=c.len().min(16);buf[..n].copy_from_slice(&c[..n]);
    buf[1]=(buf[1]&0xe0)|1;buf[2]=0x78;buf[3]=0x10;
    let m=decode_memory(&buf[..n],gpr,rip.wrapping_add(d.permute as u64))?;
    let imm=if d.permute{*c.get(m.len)?}else{0};
    let addr=usize::try_from(m.address).ok()?;addr.checked_add(d.size)?;
    let data=read(addr,d.size)?;
    let mut bytes=[0u8;32];bytes[..d.size].copy_from_slice(&data[..d.size]);
    let src=std::array::from_fn(|i|u64::from_le_bytes(bytes[i*8..i*8+8].try_into().unwrap()));
    UPPER.try_with(|hi| {
        let mut hi=hi.try_borrow_mut().ok()?;
        broadcast_permute_commit(d,lo,&mut hi,src,imm);
        Some(m.len+d.permute as usize)
    }).ok().flatten()
}
#[cfg(test)]
mod broadcast_permute_tests {
    use super::*;
    #[test] fn actual_broadcast_and_permute() {
        let mut l=[[0;2];16];l[0]=[0x1300002480,123];
        UPPER.with(|h|**h.borrow_mut()=[[77;2];16]);
        assert_eq!(emulate(&[0xc4,0xe2,0x79,0x59,0xc0],&mut l),Some(5));
        assert_eq!(l[0],[0x1300002480;2]);UPPER.with(|h|assert_eq!(h.borrow()[0],[0;2]));
        // 0x50 selects source qwords 0,0,1,1, including an in-place destination.
        let add=[0xc5,0xf9,0xd4,0x05,0x2a,0x91,0x46,0x04];
        assert_eq!(emulate_memory(&add,&mut l,&[0;16],0x141cf0cfe,|a,n|{
            assert_eq!((a,n),(0x146159e30,16));
            let mut data=[0u8;32];data[..8].copy_from_slice(&16u64.to_le_bytes());data[8..16].copy_from_slice(&32u64.to_le_bytes());Some(data)
        },|_,_|false),Some(8));
        assert_eq!(emulate(&[0xc4,0xe3,0xfd,0x00,0xc0,0x50],&mut l),Some(6));
        assert_eq!(l[0],[0x1300002490;2]);UPPER.with(|h|assert_eq!(h.borrow()[0],[0x13000024a0;2]));
    }
    #[test] fn broadcast_all_widths_and_lengths() {
        let mut l=[[0;2];16];l[1]=[0x0123456789abcdef,0];
        for (op,v) in [(0x78,0xefefefefefefefef),(0x79,0xcdefcdefcdefcdef),(0x58,0x89abcdef89abcdef),(0x59,0x0123456789abcdef)] {
            for p in [0x79,0x7d] {
                assert_eq!(emulate(&[0xc4,0xe2,p,op,0xc1],&mut l),Some(5));
                assert_eq!(l[0],[v;2]);UPPER.with(|h|assert_eq!(h.borrow()[0],if p==0x7d{[v;2]}else{[0;2]}));
            }
        }
    }
    #[test] fn extended_registers_and_all_controls() {
        let mut l=[[0;2];16];l[9]=[10,20];UPPER.with(|h|h.borrow_mut()[9]=[30,40]);
        for imm in 0u8..=255 {
            let expected:[u64;4]=std::array::from_fn(|i|[10,20,30,40][((imm>>(i*2))&3) as usize]);
            assert_eq!(emulate(&[0xc4,0x43,0xfd,0x01,0xc1,imm],&mut l),Some(6));
            assert_eq!(l[8],[expected[0],expected[1]]);UPPER.with(|h|assert_eq!(h.borrow()[8],[expected[2],expected[3]]));
        }
    }
    #[test]
    fn cached_qword_permute_checks_all_controls() {
        use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
        let input = [0x1111u64, 0x2222, 0x3333, 0x4444];
        for (dst, vex, modrm) in [(8, 0x43, 0xc0), (9, 0x43, 0xc8)] {
            for imm in 0u8..=255 {
                let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
                ctx.Rip = 0x1000;
                ctx.EFlags = 0x8d7;
                unsafe {
                    let src = &mut ctx.Anonymous.FltSave.XmmRegisters[8];
                    src.Low = input[0];
                    src.High = input[1] as i64;
                }
                UPPER.with(|bank| bank.borrow_mut()[8] = [input[2], input[3]]);
                // Two permutations in one cache entry. The second is identity.
                let identity = if dst == 8 { 0xc0 } else { 0xc9 };
                let code = [0xc4, vex, 0xfd, 0, modrm, imm, 0xc4, 0x43, 0xfd, 1, identity, 0xe4];
                assert_eq!(run_cached_registers(&mut ctx, &code), Some(2));
                let expected: [u64; 4] = std::array::from_fn(|i| input[usize::from((imm >> (i * 2)) & 3)]);
                let low = unsafe { &ctx.Anonymous.FltSave.XmmRegisters[dst] };
                assert_eq!([low.Low, low.High as u64], expected[..2]);
                UPPER.with(|bank| assert_eq!(bank.borrow()[dst], expected[2..]));
                assert_eq!((ctx.Rip, ctx.EFlags), (0x100c, 0x8d7));
            }
        }
    }
    #[test]
    fn cached_word_shuffles_preserve_other_halves() {
        use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
        let input = [0x4444_3333_2222_1111u64, 0x8888_7777_6666_5555,
            0xcccc_bbbb_aaaa_9999, 0xffff_eeee_dddd_1234];
        for high in [false, true] {
            for control in 0u8..=255 {
                let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
                ctx.Rip = 0x1000;
                ctx.EFlags = 0x8d7;
                let src = unsafe { &mut ctx.Anonymous.FltSave.XmmRegisters[13] };
                src.Low = input[0]; src.High = input[1] as i64;
                UPPER.with(|bank| bank.borrow_mut()[13] = [input[2], input[3]]);
                let prefix = if high { 0x7e } else { 0x7f };
                let guest = [0xc4, 0x41, prefix, 0x70, 0xf5, control,
                    0xc4, 0x41, prefix, 0x70, 0xf6, 0xe4];
                assert_eq!(run_cached_registers(&mut ctx, &guest), Some(2));
                let mut expected = input;
                for qword in [usize::from(high), 2 + usize::from(high)] {
                    let bytes = input[qword].to_le_bytes();
                    expected[qword] = u64::from_le_bytes(std::array::from_fn(|i| {
                        let word = usize::from((control >> (i / 2 * 2)) & 3);
                        bytes[word * 2 + i % 2]
                    }));
                }
                let lo = unsafe { &ctx.Anonymous.FltSave.XmmRegisters[14] };
                assert_eq!([lo.Low, lo.High as u64], expected[..2]);
                UPPER.with(|bank| {
                    assert_eq!(bank.borrow()[14], expected[2..]);
                    assert_eq!(bank.borrow()[13], input[2..]);
                });
                assert_eq!((ctx.Rip, ctx.EFlags), (0x100c, 0x8d7));
            }
        }
    }
    #[test]
    fn cached_lane_transfer_preserves_aliased_sources() {
        use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
        for high in [0, 1] {
            let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
            ctx.Rip = 0x1000;
            ctx.EFlags = 0x8d7;
            unsafe {
                let registers = &mut ctx.Anonymous.FltSave.XmmRegisters;
                registers[12].Low = 10; registers[12].High = 11;
                registers[13].Low = 20; registers[13].High = 21;
            }
            UPPER.with(|bank| bank.borrow_mut()[12] = [12, 13]);
            // Insert XMM13 into YMM12, then extract that lane into XMM12.
            let guest = [0xc4, 0x43, 0x1d, 0x38, 0xe5, high,
                0xc4, 0x43, 0x7d, 0x39, 0xe4, high];
            assert_eq!(run_cached_registers(&mut ctx, &guest), Some(2));
            let lo = unsafe { &ctx.Anonymous.FltSave.XmmRegisters[12] };
            assert_eq!((lo.Low, lo.High), (20, 21));
            UPPER.with(|bank| assert_eq!(bank.borrow()[12], [0, 0]));
            assert_eq!((ctx.Rip, ctx.EFlags), (0x100c, 0x8d7));
        }
    }
    #[test]
    fn cached_broadcast_copies_dword_and_qword() {
        use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
        let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
        ctx.Rip = 0x1000;
        ctx.EFlags = 0x8d7;
        UPPER.with(|bank| bank.borrow_mut()[14] = [1, 2]);
        unsafe {
            let registers = &mut ctx.Anonymous.FltSave.XmmRegisters;
            registers[13].Low = 0x5566_7788_1122_3344;
        }
        // VPBROADCASTQ YMM15,XMM13; VPBROADCASTD XMM14,XMM15.
        let bytes = [0xc4, 0x42, 0x7d, 0x59, 0xfd, 0xc4, 0x42, 0x79, 0x58, 0xf7];
        assert_eq!(run_cached_registers(&mut ctx, &bytes), Some(2));
        let registers = unsafe { &ctx.Anonymous.FltSave.XmmRegisters };
        assert_eq!([registers[15].Low, registers[15].High as u64], [0x5566_7788_1122_3344; 2]);
        assert_eq!([registers[14].Low, registers[14].High as u64], [0x1122_3344_1122_3344; 2]);
        UPPER.with(|bank| {
            assert_eq!(bank.borrow()[15], [0x5566_7788_1122_3344; 2]);
            assert_eq!(bank.borrow()[14], [0, 0]);
        });
        assert_eq!((ctx.Rip, ctx.EFlags), (0x100a, 0x8d7));
    }
    #[test] fn exact_memory_width() {
        let mut l=[[0;2];16];let mut g=[0;16];g[1]=0x2000;
        let c=[0xc4,0xe2,0x7d,0x79,0x41,8];
        assert_eq!(emulate_memory(&c,&mut l,&g,0,|a,n|{assert_eq!((a,n),(0x2008,2));Some([0x12;32])},|_,_|false),Some(6));
        assert_eq!(l[0],[0x1212121212121212;2]);UPPER.with(|h|assert_eq!(h.borrow()[0],[0x1212121212121212;2]));
    }
    #[test] fn floating_and_lane_broadcasts() {
        let mut low = [[0; 2]; 16];
        let source = [0x7f80_0001_8000_0000u64, 0x0123_4567_89ab_cdef];
        let mut data = [0; 32];
        data[..8].copy_from_slice(&source[0].to_le_bytes());
        data[8..16].copy_from_slice(&source[1].to_le_bytes());
        for (vex, opcode, size, expected_low, expected_high) in [
            (0x79, 0x18, 4, [0x8000_0000_8000_0000; 2], [0; 2]),
            (0x7d, 0x18, 4, [0x8000_0000_8000_0000; 2], [0x8000_0000_8000_0000; 2]),
            (0x7d, 0x19, 8, [source[0]; 2], [source[0]; 2]),
            (0x7d, 0x1a, 16, source, source),
            (0x7d, 0x5a, 16, source, source),
        ] {
            let instruction = [0xc4, 0x62, vex, opcode, 0x05, 4, 0, 0, 0];
            UPPER.with(|bank| bank.borrow_mut()[8] = [77; 2]);
            assert_eq!(emulate_memory(&instruction, &mut low, &[0; 16], 0x1000, |address, width| {
                assert_eq!((address, width), (0x100d, size));
                Some(data)
            }, |_, _| false), Some(9));
            assert_eq!(low[8], expected_low);
            UPPER.with(|bank| assert_eq!(bank.borrow()[8], expected_high));
        }
        assert_eq!(emulate(&[0xc4, 0xe2, 0x7d, 0x1a, 0xc0], &mut low), None);
        assert_eq!(emulate(&[0xc4, 0xe2, 0x79, 0x19, 0xc0], &mut low), None);
    }
    #[test] fn rip_relative_permute() {
        let mut l=[[0;2];16];let c=[0xc4,0xe3,0xfd,0x00,0x05,0x10,0,0,0,0x1b];
        assert_eq!(emulate_memory(&c,&mut l,&[0;16],0x1000,|a,n|{assert_eq!((a,n),(0x101a,32));let mut b=[0;32];for (w,v) in b.chunks_exact_mut(8).zip([1u64,2,3,4]){w.copy_from_slice(&v.to_le_bytes());}Some(b)},|_,_|false),Some(10));
        assert_eq!(l[0],[4,3]);UPPER.with(|h|assert_eq!(h.borrow()[0],[2,1]));
    }
    #[test] fn reject_invalid_and_unreadable() {
        let mut l=[[7;2];16];let orig=l;
        for c in [[0xc4,0xe2,0xf9,0x59,0xc0,0],[0xc4,0xe3,0xf9,0x00,0xc0,0],[0xc4,0xe2,0x69,0x59,0xc0,0]]{assert_eq!(emulate(&c,&mut l),None);}
        assert_eq!(emulate(&[0xc4,0xe3,0xfd,0x00,0xc0],&mut l),None);
        assert_eq!(emulate_memory(&[0xc4,0xe2,0x79,0x59,0x00],&mut l,&[0;16],0,|_,_|None,|_,_|false),None);
        assert_eq!(l,orig);
    }
}

/// Shared upper-YMM bank for the opt-in native register-only bridge.
pub(crate) fn westmere_with_upper<T>(f: impl FnOnce(&mut [[u64;2];16])->T)->Option<T> {
    UPPER.try_with(|hi| {let mut hi=hi.try_borrow_mut().ok()?;Some(f(&mut *hi))}).ok().flatten()
}

/// Execute adjacent register-only guest operations using one context crossing.
pub(crate) fn run_cached_registers(
    ctx: &mut windows_sys::Win32::System::Diagnostics::Debug::CONTEXT,
    code: &[u8],
) -> Option<usize> {
    // A debugger may want to regain control at an intermediate instruction.
    if super::westmere_runtime::batch_blocked(ctx, code.len()) { return None; }
    let (bytes, count) = westmere_with_upper(|hi| cached_run::execute(code, ctx, hi))??;
    ctx.Rip += bytes as u64;
    Some(count)
}

pub(crate) fn cached_register_window(rip: usize) -> usize {
    cached_run::MAX_WINDOW.min(0x1000 - (rip & 0xfff))
}

/// Exercise a private native entry ABI using the same bank as the fallback.
/// No Rust reference to the bank spans entry into the generated code.
pub(crate) unsafe fn run_upper_fixture(run: impl FnOnce(*mut Bank) -> u32) -> Option<u32> {
    const SENTINEL: [u64; 2] = [0x1357, 0x2468];
    UPPER.try_with(|upper| {
        let mut seed = upper.try_borrow_mut().ok()?;
        if **seed != [[0; 2]; 16] { return None; }
        **seed = [SENTINEL; 16];
        drop(seed);
        let result = run(upper.as_ptr().cast());
        // Read the native writes through the exact fallback accessor.
        westmere_with_upper(|bank| bank[0] == [0; 2] && bank[1..] == [SENTINEL; 15])?
            .then_some(result)
    }).ok().flatten()
}

/// Check native-to-fallback transitions against the existing semantic decoder.
pub(crate) fn bound_register_probe() -> Result<(), String> {
    use crate::westmere_code_cache::ExecutableBlock;

    for instruction in [
        &[0xc5, 0xf5, 0xef, 0xc2][..], // VPXOR YMM0, YMM1, YMM2
        &[0xc5, 0xf5, 0xfb, 0xc0][..], // VPSUBQ YMM0, YMM1, YMM0
        &[0xc5, 0xf8, 0x28, 0xc1][..], // VMOVAPS XMM0, XMM1
        &[0xc5, 0xf8, 0x77][..],       // VZEROUPPER
    ] {
        let initial_lo = core::array::from_fn(|i| [i as u64 * 2 + 1, 0x89 ^ i as u64]);
        let initial_hi = core::array::from_fn(|i| [i as u64 * 7 + 1, 0x87 ^ i as u64]);
        let mut expected_lo = initial_lo;
        let mut expected_hi = initial_hi;
        apply(decode(instruction).ok_or("invalid bound register test")?, &mut expected_lo, &mut expected_hi);
        let (_, translated) = lower_bound_register(instruction).ok_or("register probe lowering failed")?;
        let mut code = Vec::new();
        for slot in 0..3u8 {
            code.extend_from_slice(&[0xf3, 0x0f, 0x6f, 0x41 | (slot << 3), slot * 16]);
        }
        code.extend_from_slice(&translated);
        for slot in 0..3u8 {
            code.extend_from_slice(&[0xf3, 0x0f, 0x7f, 0x41 | (slot << 3), slot * 16]);
        }
        code.push(0xc3);
        let block = unsafe { ExecutableBlock::publish(&code) }.map_err(|e| e.to_string())?;
        let run: unsafe extern "system" fn(*mut Bank, *mut Bank) = unsafe { core::mem::transmute(block.entry()) };
        let mut lo = initial_lo;
        UPPER.try_with(|hi| {
            *hi.try_borrow_mut().map_err(|e| e.to_string())? = AlignedBank(initial_hi);
            unsafe { run(&mut lo, hi.as_ptr().cast()) };
            if lo != expected_lo || westmere_with_upper(|bank| *bank) != Some(expected_hi) {
                return Err(format!("native register state mismatch for {instruction:02x?}"));
            }
            // A real fallback reads the just-published upper register, then
            // the next native invocation can read the fallback's result.
            let move_upper = [0xc5, 0xfd, 0x6f, 0xd8]; // VMOVDQA YMM3, YMM0
            if emulate(&move_upper, &mut lo) != Some(move_upper.len())
                || westmere_with_upper(|bank| bank[3]) != Some(expected_hi[0]) {
                return Err("fallback did not observe native upper state".into());
            }
            *hi.try_borrow_mut().map_err(|e| e.to_string())? = AlignedBank([[0; 2]; 16]);
            Ok(())
        }).map_err(|e| e.to_string())??;
    }
    use windows_sys::Win32::System::Diagnostics::Debug::CONTEXT;
    let mut ctx: CONTEXT = unsafe { core::mem::zeroed() };
    let sequence = [0xc5, 0xfc, 0x77, 0xc5, 0xf5, 0xef, 0xc2, 0x90];
    for _ in 0..2 {
        ctx.Rip = 0x1000;
        ctx.EFlags = 0x202;
        unsafe { for reg in &mut ctx.Anonymous.FltSave.XmmRegisters { reg.Low = 512; reg.High = -1; } }
        westmere_with_upper(|bank| *bank = [[1, 2]; 16]).ok_or("upper bank unavailable")?;
        if run_cached_registers(&mut ctx, &sequence) != Some(2) || ctx.Rip != 0x1007 || ctx.EFlags != 0x202
            || unsafe { ctx.Anonymous.FltSave.XmmRegisters.iter().any(|r| r.Low != 0 || r.High != 0) }
            || westmere_with_upper(|bank| *bank) != Some([[0; 2]; 16]) {
            return Err("cached register run did not preserve the native boundary".into());
        }
    }
    ctx.EFlags |= 0x100;
    if run_cached_registers(&mut ctx, &sequence).is_some() { return Err("cached run ignored the trap flag".into()); }
    let high_registers = [0xc4, 0x41, 0x7d, 0x6f, 0xc1, 0xc4, 0x41, 0x79, 0x6f, 0xd0];
    ctx.EFlags = 0x202;
    ctx.Rip = 0x2000;
    unsafe { ctx.Anonymous.FltSave.XmmRegisters[9].Low = 5; }
    westmere_with_upper(|bank| bank[9] = [7, 11]).ok_or("upper bank unavailable")?;
    if run_cached_registers(&mut ctx, &high_registers) != Some(2) || ctx.Rip != 0x200a
        || unsafe { ctx.Anonymous.FltSave.XmmRegisters[10].Low } != 5
        || westmere_with_upper(|bank| (bank[8], bank[10])) != Some(([7, 11], [0; 2])) {
        return Err("cached high-register projection failed".into());
    }
    let mixed = [0xc5, 0xf9, 0xef, 0xc0, 0x4c, 0x8b, 0xe8, 0x4d, 0x8d, 0x75, 0xe8,
        0xc5, 0xf9, 0xef, 0xc0, 0x90]; // VPXOR; MOV R13,RAX; LEA R14,[R13-24]; VPXOR; NOP
    ctx.Rip = 0x3000;
    ctx.Rax = 7;
    if run_cached_registers(&mut ctx, &mixed) != Some(4)
        || (ctx.Rip, ctx.R13, ctx.R14, ctx.EFlags) != (0x300f, 7, 7u64.wrapping_sub(24), 0x202) {
        return Err("cached mixed integer/vector run failed".into());
    }
    let trailing = [0xc5, 0xf9, 0xef, 0xc0, 0xc5, 0xf9, 0xef, 0xc0, 0x4c, 0x8b, 0xe8];
    ctx.Rip = 0x4000;
    ctx.Rax = 12;
    if run_cached_registers(&mut ctx, &trailing) != Some(2) || (ctx.Rip, ctx.R13) != (0x4008, 7) {
        return Err("cached run consumed a trailing native instruction".into());
    }
    let rip_lea = [0xc5, 0xf9, 0xef, 0xc0, 0x4c, 0x8d, 0x2d, 0xf0, 0xff, 0xff, 0xff,
                   0xc5, 0xf9, 0xef, 0xc0];
    for entry in [0x5000, 0x140000000] {
        ctx.Rip = entry;
        if run_cached_registers(&mut ctx, &rip_lea) != Some(3)
            || (ctx.Rip, ctx.R13, ctx.EFlags) != (entry + 15, entry - 5, 0x202) {
            return Err("cached LEA did not use the current guest RIP".into());
        }
    }
    for (code, expected) in [
        (&[0xc5, 0xf8, 0x77, 0x49, 0xbd, 1, 2, 3, 4, 5, 6, 7, 8, 0xc5, 0xf8, 0x77][..], 0x0807060504030201),
        (&[0xc5, 0xf8, 0x77, 0x49, 0xc7, 0xc5, 0xff, 0xff, 0xff, 0xff, 0xc5, 0xf8, 0x77], u64::MAX),
        (&[0xc5, 0xf8, 0x77, 0x41, 0xbd, 0xff, 0xff, 0xff, 0xff, 0xc5, 0xf8, 0x77], u32::MAX.into()),
    ] {
        ctx.Rip = 0x6000;
        if run_cached_registers(&mut ctx, code) != Some(3) || (ctx.R13, ctx.EFlags) != (expected, 0x202) {
            return Err("cached immediate MOV failed to preserve operand width or flags".into());
        }
    }
    let mut long = [0x90; 32];
    for instruction in long[..28].chunks_exact_mut(4) {
        instruction.copy_from_slice(&[0xc5, 0xf9, 0xef, 0xc0]);
    }
    ctx.Rip = 0x7000;
    if run_cached_registers(&mut ctx, &long) != Some(7) || ctx.Rip != 0x701c || ctx.EFlags != 0x202 {
        return Err("cached run failed to combine seven vector operations".into());
    }
    if cached_register_window(0x7ff0) != 16 || cached_register_window(0x7fff) != 1 {
        return Err("cached register window crossed a page".into());
    }
    Ok(())
}
