//! Native stand-ins for hot guest regions on CPUs without LZCNT/BMI (`XCL_WESTMERE_HOT_REGIONS`).
//!
//! A region is a run of whole guest instructions (often a whole loop) that a reviewed census
//! (tests/block-dispatch/census-hot-regions.py) proved no code or data can enter except at its
//! first byte. The loader replaces the region with `jmp stub` (the rest INT3); the stub holds the
//! same instructions, so a loop that used to raise #UD on every iteration runs without leaving it:
//!
//! * plain instructions are copied; a RIP-relative displacement is re-aimed at the same target;
//! * LZCNT/TZCNT register forms (which run silently as BSR/BSF here) are computed with BSR/BSF
//!   and give the SDM result and CF/ZF;
//! * BMI1/BMI2 forms are `westmere_bmi_stub` bodies, inline;
//! * admitted VEX forms are lowered to SSE4.2 (`westmere_vex_lower`), upper YMM halves in the
//!   per-thread bank the #UD emulator keeps;
//! * MONITORX / MWAITX (AMD waits; the emulator rewrites them to NOPs / PAUSE, `eh.rs`) are the
//!   same NOPs / PAUSE here, also where that rewrite can not be atomic (an 8-byte word crossed);
//! * direct branches are re-aimed: into the stub when the target is a region instruction,
//!   otherwise to the guest target. Unconditional exits are jo/jno pairs, which no unwinder
//!   takes for an epilogue's tail jump.
//!
//! RSP never moves inside a stub (instructions that write RSP are refused), so the stub unwinds
//! as the guest function does through a chained function-table entry. A region in a leaf
//! function (no function-table entry; Win64 leaves never move RSP) has an entry with no codes
//! instead, and may end in the leaf's RET: at the RET, RSP is still the entry RSP. At the start of every item
//! the registers, flags and memory are exactly the guest's before that instruction; `map` lists
//! these points (and a BMI memory form's load, a lowered VEX form's guest memory accesses, with
//! the scratch XMM registers to put back from `SCRATCH`), so an exception raised in the stub can be shown
//! to every later handler at the guest instruction, and execution continued at a guest
//! instruction of the region re-enters the stub at the same point.
//!
//! This file is self-contained apart from `westmere_bmi_stub` and `westmere_vex_lower`:
//! harnesses include all three by path.

use super::westmere_bmi_stub as bmi;
use super::westmere_vex_lower as vex;

/// The scratch slots lowered code spills XMM registers to, 16-byte aligned: no slot straddles a
/// cache line (a line-split store does not forward to the reload after it on Westmere).
#[repr(C, align(16))]
#[derive(Clone, Copy)]
pub struct AlignedScratch(pub [[u64; 2]; vex::SCRATCH_SLOTS]);

std::thread_local! {
    /// Guest values of the XMM registers a lowered VEX form borrows (`vex::Env::scratch`).
    pub static SCRATCH: std::cell::Cell<AlignedScratch> = const { std::cell::Cell::new(AlignedScratch([[0; 2]; vex::SCRATCH_SLOTS])) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Copied unchanged; `Some(k)`: a RIP-relative disp32 at byte `k`.
    Copy { rip: Option<usize> },
    /// LZCNT (`trailing == false`) or TZCNT, register form.
    Bitcount { trailing: bool, wide: bool, dst: u8, src: u8 },
    Bmi(bmi::Bmi),
    /// `cond`: the condition code of a Jcc; `None` for JMP. `target` is a guest address.
    Branch { cond: Option<u8>, target: usize },
    Vex(vex::Vex),
    /// A leaf region's final RET (the installer admits it only in leaf regions).
    Ret,
    /// `0F 01 FA` MONITORX (`pause == false`) or `0F 01 FB` MWAITX.
    Wait { pause: bool },
    /// A function's epilogue `add rsp, imm; pop r64…; vzeroupper; ret` (the installer admits it
    /// only in a function with an unwind entry and no frame register). The stub runs the
    /// lowered VZEROUPPER first – the pops and the RET do not touch YMM state – and then the
    /// copied `add rsp`/pops/RET, a canonical epilogue that Windows' unwinder recognizes at every
    /// instruction. `zeroupper` is the VZEROUPPER's offset in the item.
    Epilogue { zeroupper: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Item {
    /// Guest address of the instruction.
    pub guest: usize,
    pub len: usize,
    pub kind: Kind,
}

/// Item kinds a review may name for one instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Listed {
    Copy { rip: Option<usize> },
    Bitcount,
    Bmi,
    Branch,
    Vex,
    Ret,
    Wait,
    Epilogue,
}

/// `add rsp, imm8|imm32; pop r64 (not RSP)…; vzeroupper; ret`, exactly: the VZEROUPPER's offset.
pub fn decode_epilogue(code: &[u8]) -> Option<usize> {
    let mut at = match code {
        [0x48, 0x83, 0xc4, ..] => 4,
        [0x48, 0x81, 0xc4, ..] => 7,
        _ => return None,
    };
    loop {
        match code.get(at..)? {
            [0x58..=0x5b | 0x5d..=0x5f, ..] => at += 1,
            [0x41, 0x58..=0x5f, ..] => at += 2,
            [0xc5, 0xf8, 0x77, 0xc3] => return Some(at),
            _ => return None,
        }
    }
}

/// `F3 [REX] 0F BD/BC /r`, register form, 32 or 64 bits: `(trailing, wide, dst, src, len)`.
pub fn decode_bitcount(code: &[u8]) -> Option<(bool, bool, u8, u8, usize)> {
    let (rex, rest) = match code {
        [0xf3, rex @ 0x40..=0x4f, rest @ ..] => (*rex, rest),
        [0xf3, rest @ ..] => (0x40, rest),
        _ => return None,
    };
    let &[0x0f, opcode @ (0xbc | 0xbd), modrm, ..] = rest else { return None };
    if modrm >> 6 != 3 {
        return None;
    }
    let len = if rex == 0x40 && code[1] != 0x40 { 4 } else { 5 };
    let dst = ((rex >> 2) & 1) << 3 | (modrm >> 3) & 7;
    let src = (rex & 1) << 3 | modrm & 7;
    Some((opcode == 0xbc, rex & 8 != 0, dst, src, len))
}

/// Direct JMP/Jcc (rel8 or rel32) at guest address `at`: `(cond, target, len)`.
pub fn decode_branch(code: &[u8], at: usize) -> Option<(Option<u8>, usize, usize)> {
    let (cond, displacement, len) = match code {
        [0xeb, d, ..] => (None, *d as i8 as i64, 2),
        [op @ 0x70..=0x7f, d, ..] => (Some(op & 15), *d as i8 as i64, 2),
        [0xe9, d @ ..] if d.len() >= 4 => (None, i32::from_le_bytes(d[..4].try_into().ok()?) as i64, 5),
        [0x0f, op @ 0x80..=0x8f, d @ ..] if d.len() >= 4 => (Some(op & 15), i32::from_le_bytes(d[..4].try_into().ok()?) as i64, 6),
        _ => return None,
    };
    Some((cond, (at as i64).checked_add(len as i64)?.checked_add(displacement)? as usize, len))
}

/// Check a review's list against the guest bytes `code` at guest address `start` and decode the
/// special items. Copies may not be anything this module decodes itself.
pub fn items(code: &[u8], start: usize, listed: &[(Listed, usize)]) -> Result<Vec<Item>, String> {
    let mut out = Vec::with_capacity(listed.len());
    let mut offset = 0usize;
    for (position, &(kind, len)) in listed.iter().enumerate() {
        let bytes = code.get(offset..offset + len).ok_or("item past the region")?;
        let guest = start + offset;
        let kind = match kind {
            Listed::Copy { rip } => {
                if decode_branch(bytes, guest).is_some() || decode_bitcount(bytes).is_some() || bmi::decode(bytes).is_some()
                    || matches!(bytes.first(), Some(0xc4 | 0xc5 | 0x62 | 0xe8 | 0xe9 | 0xeb | 0xc2 | 0xc3 | 0xcc | 0xcd | 0xe3))
                    || bytes.starts_with(&[0x0f, 0x01])
                    || rip.is_some_and(|k| k == 0 || k + 4 > len) {
                    return Err(format!("copy at {guest:#x} is not a plain instruction"));
                }
                Kind::Copy { rip }
            }
            Listed::Bitcount => {
                let (trailing, wide, dst, src, size) = decode_bitcount(bytes).filter(|d| d.4 == len)
                    .ok_or_else(|| format!("{guest:#x} is not a register LZCNT/TZCNT"))?;
                if dst == 4 {
                    return Err(format!("{guest:#x} writes RSP"));
                }
                debug_assert_eq!(size, len);
                Kind::Bitcount { trailing, wide, dst, src }
            }
            Listed::Bmi => Kind::Bmi(bmi::decode(bytes).filter(|b| b.len == len).ok_or_else(|| format!("{guest:#x} is not an admitted BMI form"))?),
            Listed::Branch => {
                let (cond, target, size) = decode_branch(bytes, guest).filter(|d| d.2 == len)
                    .ok_or_else(|| format!("{guest:#x} is not a direct branch"))?;
                debug_assert_eq!(size, len);
                Kind::Branch { cond, target }
            }
            Listed::Vex => {
                let v = vex::decode(bytes).filter(|v| v.len == len).ok_or_else(|| format!("{guest:#x} is not an admitted VEX form"))?;
                if vex::writes_rsp(&v) {
                    return Err(format!("{guest:#x} writes RSP"));
                }
                Kind::Vex(v)
            }
            Listed::Wait => match bytes {
                [0x0f, 0x01, 0xfa] => Kind::Wait { pause: false },
                [0x0f, 0x01, 0xfb] => Kind::Wait { pause: true },
                _ => return Err(format!("{guest:#x} is not MONITORX / MWAITX")),
            },
            Listed::Ret => {
                if bytes != [0xc3] || position + 1 != listed.len() {
                    return Err(format!("{guest:#x}: RET only as a region's last item"));
                }
                Kind::Ret
            }
            Listed::Epilogue => {
                let zeroupper = decode_epilogue(bytes).ok_or_else(|| format!("{guest:#x} is not an admitted epilogue"))?;
                if position + 1 != listed.len() {
                    return Err(format!("{guest:#x}: an epilogue only as a region's last item"));
                }
                Kind::Epilogue { zeroupper }
            }
        };
        out.push(Item { guest, len, kind });
        offset += len;
    }
    if offset != code.len() || out.is_empty() {
        return Err("items do not cover the region".into());
    }
    Ok(out)
}

/// A generated stub: code for native address `at`, instruction boundaries (for unwind checks)
/// and `(stub offset, guest address)` points where the state is exactly the guest's once the
/// XMM registers in `restore` (stub offset, `(xmm, scratch slot)`) are put back.
pub struct Stub {
    pub code: Vec<u8>,
    pub boundaries: Vec<usize>,
    pub map: Vec<(usize, usize)>,
    pub restore: Vec<(usize, Vec<(u8, u8)>)>,
}

fn rel32(from_end: usize, to: usize) -> Option<[u8; 4]> {
    i32::try_from(to as i128 - from_end as i128).ok().map(i32::to_le_bytes)
}

pub(crate) fn bitcount(code: &mut Vec<u8>, boundaries: &mut Vec<usize>, trailing: bool, wide: bool, dst: u8, src: u8) {
    let mut put = |bytes: &[u8]| {
        boundaries.push(code.len());
        code.extend_from_slice(bytes);
    };
    let rex = 0x40 | u8::from(wide) << 3 | (dst >> 3) << 2 | (src >> 3);
    let rex_dd = 0x40 | u8::from(wide) << 3 | (dst >> 3) << 2 | (dst >> 3);
    let rex_d = 0x40 | (dst >> 3);
    let with = |rex: u8, bytes: &[u8]| -> Vec<u8> { if rex == 0x40 { bytes.to_vec() } else { [&[rex], bytes].concat() } };
    let (d, s) = (dst & 7, src & 7);
    let bits = if wide { 64u8 } else { 32 };
    // bsr/bsf dst, src: ZF from the source; a zero source leaves dst for the zero path.
    let scan = with(rex, &[0x0f, if trailing { 0xbc } else { 0xbd }, 0xc0 | d << 3 | s]);
    // nonzero: LZCNT = (bits-1) ^ index; TZCNT = index. Either way CF=0, ZF = (result == 0).
    let fix = if trailing { with(rex_dd, &[0x85, 0xc0 | d << 3 | d]) } else { with(0x40 | u8::from(wide) << 3 | (dst >> 3), &[0x83, 0xf0 | d, bits - 1]) };
    // zero: result = bits, CF=1, ZF=0 (cmp bits, bits+1).
    let mov = with(rex_d, &[&[0xb8 | d][..], &(bits as u32).to_le_bytes()].concat());
    let cmp = with(rex_d, &[0x83, 0xf8 | d, bits + 1]);
    put(&scan);
    put(&[0x74, (fix.len() + 2) as u8]);
    put(&fix);
    put(&[0xeb, (mov.len() + cmp.len()) as u8]);
    put(&mov);
    put(&cmp);
}

/// Emit the stub for `items` (decoded from the guest bytes `source`, which start at the first
/// item) at native address `at`; `end` is the guest address after the region, where execution
/// continues when the last item falls through. VEX items need `env`.
pub fn emit(source: &[u8], items: &[Item], at: usize, end: usize, env: Option<&vex::Env>) -> Option<Stub> {
    let first = items.first()?.guest;
    if end.checked_sub(first)? != source.len() {
        return None;
    }
    let inside = |target: usize| first <= target && target < end;
    let index = |target: usize| items.iter().position(|item| item.guest == target);
    // Pass 1: offsets (no size depends on a displacement).
    let mut offsets = Vec::with_capacity(items.len());
    let mut size = 0usize;
    for item in items {
        offsets.push(size);
        size += match item.kind {
            Kind::Copy { .. } => item.len,
            Kind::Bitcount { trailing, wide, dst, src } => {
                let (mut code, mut b) = (Vec::new(), Vec::new());
                bitcount(&mut code, &mut b, trailing, wide, dst, src);
                code.len()
            }
            Kind::Bmi(b) => bmi::emit_inline(&b, item.guest, item.guest + item.len)?.code.len(),
            Kind::Branch { cond: Some(_), .. } => 6,
            Kind::Branch { cond: None, target } => if inside(target) { 5 } else { 12 },
            // Sizes do not depend on the address (RIP-relative fields are always disp32).
            Kind::Vex(v) => vex::lower(&v, env?, at + size, item.guest + item.len)?.code.len(),
            Kind::Ret => 1,
            Kind::Wait { .. } => 3,
            Kind::Epilogue { zeroupper } => vex::lower(&vex::decode(&[0xc5, 0xf8, 0x77])?, env?, at + size, item.guest + item.len)?.code.len() + zeroupper + 1,
        };
    }
    let mut code = Vec::with_capacity(size + 12);
    let mut boundaries = Vec::new();
    let mut map = Vec::with_capacity(items.len() + 2);
    let mut restore = Vec::new();
    // One instruction whose last four bytes are a rel32 aimed at `target`.
    let branch = |code: &mut Vec<u8>, boundaries: &mut Vec<usize>, bytes: &[u8], target: usize| -> Option<()> {
        boundaries.push(code.len());
        code.extend_from_slice(bytes);
        let field = code.len() - 4;
        let displacement = rel32(at + code.len(), target)?;
        code[field..].copy_from_slice(&displacement);
        Some(())
    };
    // jo/jno: an unconditional transfer that no unwinder takes for an epilogue's tail jump.
    let exit = |code: &mut Vec<u8>, boundaries: &mut Vec<usize>, target: usize| -> Option<()> {
        branch(code, boundaries, &[0x0f, 0x80, 0, 0, 0, 0], target)?;
        branch(code, boundaries, &[0x0f, 0x81, 0, 0, 0, 0], target)
    };
    for (item, &offset) in items.iter().zip(&offsets) {
        if code.len() != offset {
            return None;
        }
        map.push((offset, item.guest));
        let bytes = &source[item.guest - first..item.guest - first + item.len];
        match item.kind {
            Kind::Copy { rip } => {
                boundaries.push(code.len());
                code.extend_from_slice(bytes);
                if let Some(k) = rip {
                    let displacement = i32::from_le_bytes(bytes.get(k..k + 4)?.try_into().ok()?);
                    let target = (item.guest + item.len).checked_add_signed(displacement as isize)?;
                    let field = offset + k;
                    let value = rel32(at + offset + item.len, target)?;
                    code[field..field + 4].copy_from_slice(&value);
                }
            }
            Kind::Bitcount { trailing, wide, dst, src } => bitcount(&mut code, &mut boundaries, trailing, wide, dst, src),
            Kind::Bmi(b) => {
                let body = bmi::emit_inline(&b, at + offset, item.guest + item.len)?;
                if let Some(load) = body.load {
                    map.push((offset + load, item.guest));
                }
                boundaries.extend(body.boundaries.iter().map(|&b| offset + b));
                code.extend_from_slice(&body.code);
            }
            Kind::Branch { cond, target } => {
                // Inside or not by the guest target, as pass 1 sized it: a guest exit may lie in
                // the stub's native range when the stub is emitted at the guest address.
                let internal = inside(target);
                let target = if internal { at + offsets[index(target)?] } else { target };
                match cond {
                    Some(cc) => branch(&mut code, &mut boundaries, &[0x0f, 0x80 | cc, 0, 0, 0, 0], target)?,
                    None if internal => branch(&mut code, &mut boundaries, &[0xe9, 0, 0, 0, 0], target)?,
                    None => exit(&mut code, &mut boundaries, target)?,
                }
            }
            Kind::Vex(v) => {
                let body = vex::lower(&v, env?, at + offset, item.guest + item.len)?;
                for (point, registers) in body.faults {
                    map.push((offset + point, item.guest));
                    if !registers.is_empty() {
                        restore.push((offset + point, registers));
                    }
                }
                boundaries.extend(body.boundaries.iter().map(|&b| offset + b));
                code.extend_from_slice(&body.code);
            }
            Kind::Ret => {
                boundaries.push(code.len());
                code.push(0xc3);
            }
            Kind::Wait { pause } => {
                boundaries.push(code.len());
                code.extend_from_slice(if pause { &[0xf3, 0x90, 0x90] } else { &[0x90, 0x90, 0x90] });
            }
            Kind::Epilogue { zeroupper } => {
                // VZEROUPPER first, at the guest's state before `add rsp` (the item's point);
                // it touches no guest memory, so it has no fault point of its own.
                let body = vex::lower(&vex::decode(&[0xc5, 0xf8, 0x77])?, env?, at + offset, item.guest + item.len)?;
                if !body.faults.is_empty() {
                    return None;
                }
                boundaries.extend(body.boundaries.iter().map(|&b| offset + b));
                code.extend_from_slice(&body.code);
                // add rsp, then each pop, then RET: copied, one boundary each.
                let mut at_byte = 0usize;
                while at_byte < zeroupper {
                    let len = match bytes[at_byte] { 0x48 if bytes[at_byte + 1] == 0x83 => 4, 0x48 => 7, 0x41 => 2, _ => 1 };
                    boundaries.push(code.len());
                    code.extend_from_slice(&bytes[at_byte..at_byte + len]);
                    at_byte += len;
                }
                boundaries.push(code.len());
                code.push(0xc3);
            }
        }
    }
    if code.len() != size {
        return None;
    }
    if !matches!(items.last()?.kind, Kind::Branch { cond: None, .. } | Kind::Ret | Kind::Epilogue { .. }) {
        map.push((code.len(), end));
        exit(&mut code, &mut boundaries, end)?;
    }
    Some(Stub { code, boundaries, map, restore })
}

/// Win64 UNWIND_INFO for a stub: no unwind codes (RSP never moves), chained to the guest
/// function entry `chain` (begin, end, unwind data, relative to the stub table's base). A
/// region in a leaf function (no entry of its own) gets no chain: version 1, no codes, so the
/// stub unwinds as Windows unwinds the leaf itself (return address at [rsp]).
///
/// `frame` is the guest UNWIND_INFO's frame register and offset byte. Windows takes the frame
/// base for the whole chain (where UWOP_SAVE_NONVOL/SAVE_XMM128 slots are) from the first
/// UNWIND_INFO's frame register, so the stub's names the guest's: past the guest prologue the
/// frame register holds its frame value, and a stub never writes it. (A prologue region is only
/// admitted in a function without a frame register.)
pub fn unwind_info(chain: Option<[u32; 3]>, frame: u8) -> [u8; 16] {
    match chain {
        Some(chain) => {
            let mut info = bmi::unwind_info(chain);
            info[3] = frame;
            info
        }
        None => {
            let mut info = [0u8; 16];
            info[0] = 0x01;
            info
        }
    }
}

/// Unwind slots of one UNWIND_CODE by operation (`info`: its high nibble), or None for codes a
/// version-1 prologue cannot hold.
pub(crate) fn unwind_slots(op: u8, info: u8) -> Option<usize> {
    Some(match op {
        0 | 2 | 3 | 10 => 1,
        1 => if info == 0 { 2 } else { 3 },
        4 | 8 => 2,
        5 | 9 => 3,
        _ => return None,
    })
}

/// Whether a region starting `done` bytes into a guest function with UNWIND_INFO `guest` (header
/// and codes), inside its prologue, may still chain to it: version 1, no flags, no frame register,
/// and every code not yet executed at `done` an XMM save (UWOP_SAVE_XMM128[_FAR]). Every stub
/// point then has the whole prologue's GPR frame, as the chain says; only the chain's XMM
/// restores run ahead of the stub's stores, at points no fault is reported from (a fault in the
/// stub is reported at its guest instruction, which unwinds with the guest's prologue codes).
///
/// The stub cannot carry UNWIND_INFO of its own instead: Windows reads the guest's `jmp` to a
/// stub as a tail-call epilogue unless the stub's entry chains to the guest function.
pub fn prolog_leaves_only_xmm_saves(guest: &[u8], done: usize) -> bool {
    let Some((&[header, size, count, frame], codes)) = guest.split_first_chunk::<4>() else { return false };
    if header != 0x01 || frame & 0x0f != 0 || done >= size as usize {
        return false;
    }
    let Some(codes) = codes.get(..2 * count as usize) else { return false };
    let mut k = 0usize;
    while k < count as usize {
        let (offset, op, info) = (codes[2 * k] as usize, codes[2 * k + 1] & 0x0f, codes[2 * k + 1] >> 4);
        let Some(slots) = unwind_slots(op, info) else { return false };
        if k + slots > count as usize || (offset > done && !matches!(op, 8 | 9)) {
            return false;
        }
        k += slots;
    }
    true
}

/// Exact-state points of published stubs, both ways.
#[derive(Default)]
pub struct FaultMap {
    /// (native address, guest address), sorted by native address.
    to_guest: Vec<(usize, usize)>,
    /// (guest address, native address) for region instructions after the first (whose guest
    /// bytes are INT3), sorted by guest address.
    to_stub: Vec<(usize, usize)>,
    /// (native address, `(xmm, scratch slot)`) for points inside a lowered VEX form, sorted.
    restore: Vec<(usize, Vec<(u8, u8)>)>,
    /// (guest start, original bytes) of each region, sorted: the guest bytes there are now a
    /// jump and INT3, and an exception shown at a region instruction is decoded from these.
    originals: Vec<(usize, Vec<u8>)>,
}

impl FaultMap {
    /// Record a stub published at `at` for the region starting at guest address `start`.
    pub fn add(&mut self, at: usize, stub: &Stub, start: usize, end: usize) {
        for &(offset, guest) in &stub.map {
            self.to_guest.push((at + offset, guest));
            if start < guest && guest < end && !self.to_stub.iter().any(|&(g, _)| g == guest) {
                self.to_stub.push((guest, at + offset));
            }
        }
        self.restore.extend(stub.restore.iter().map(|(offset, registers)| (at + offset, registers.clone())));
    }

    /// Keep the original bytes of the region at guest address `start`.
    pub fn keep_original(&mut self, start: usize, bytes: &[u8]) {
        self.originals.push((start, bytes.to_vec()));
    }

    /// The original bytes from guest address `at` to its region's end, if `at` is in a region.
    fn original(&self, at: usize) -> Option<&[u8]> {
        let i = self.originals.partition_point(|(start, _)| *start <= at).checked_sub(1)?;
        let (start, bytes) = &self.originals[i];
        bytes.get(at - start..).filter(|rest| !rest.is_empty())
    }

    pub fn finish(&mut self) {
        self.originals.sort_unstable_by_key(|(start, _)| *start);
        self.to_guest.sort_unstable();
        self.to_stub.sort_unstable();
        self.restore.sort_unstable();
    }

    /// Scratch registers to put back at an exact-state point.
    pub fn restore(&self, native: usize) -> &[(u8, u8)] {
        self.restore.binary_search_by_key(&native, |(n, _)| *n).map_or(&[], |i| &self.restore[i].1)
    }

    pub fn guest(&self, native: usize) -> Option<usize> {
        self.to_guest.binary_search_by_key(&native, |&(n, _)| n).ok().map(|i| self.to_guest[i].1)
    }

    pub fn native(&self, guest: usize) -> Option<usize> {
        self.to_stub.binary_search_by_key(&guest, |&(g, _)| g).ok().map(|i| self.to_stub[i].1)
    }

    pub fn len(&self) -> usize {
        self.to_guest.len()
    }
}

/// One fault map per image with hot regions (the title, then game DLLs as they load); filled
/// once each and never removed, so the handlers read them without a lock.
const IMAGES: usize = 8;
static FAULTS: [std::sync::OnceLock<FaultMap>; IMAGES] = [const { std::sync::OnceLock::new() }; IMAGES];
static HANDLERS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// For profiles: of the installed regions (put-back ones included), how many hold their original
/// bytes again, and the first few of those. A region's patch is a jmp and INT3 fill; original
/// bytes there mean the region was put back at install or something rewrote the code since.
pub fn regions_with_original_bytes() -> (usize, usize, Vec<usize>) {
    let (mut total, mut original, mut first) = (0, 0, Vec::new());
    for map in fault_maps() {
        for (start, bytes) in &map.originals {
            total += 1;
            let now = unsafe { std::slice::from_raw_parts(*start as *const u8, bytes.len()) };
            if now == &bytes[..] {
                original += 1;
                if first.len() < 12 {
                    first.push(*start);
                }
            }
        }
    }
    (total, original, first)
}

fn fault_maps() -> impl Iterator<Item = &'static FaultMap> {
    FAULTS.iter().map_while(|slot| slot.get())
}

impl FaultMap {
    /// For profiles: the guest instruction a sampled stub address belongs to (the nearest
    /// exact-state point at or before it, within one item's code).
    fn sampled(&self, native: usize) -> Option<usize> {
        let i = self.to_guest.partition_point(|&(n, _)| n <= native).checked_sub(1)?;
        let (n, guest) = self.to_guest[i];
        (native - n < 256).then_some(guest)
    }
}

/// For profiles: the guest instruction a sampled stub address belongs to, in any image's map.
/// Fill `out` with the guest's original code at `at` when `at` lies in a hot region: the
/// region's own bytes, then (past its end) the bytes in memory, which a region never changes.
/// False (and `out` untouched) outside every region.
/// The guest's original bytes from `at` to the end of the patched run holding it, if a hot
/// region (or another fault map) replaced `at`.
pub fn original_run(at: usize) -> Option<&'static [u8]> {
    fault_maps().find_map(|map| map.original(at))
}

pub fn original_code(at: usize, out: &mut [u8]) -> bool {
    let Some(rest) = fault_maps().find_map(|map| map.original(at)) else { return false };
    let n = rest.len().min(out.len());
    out[..n].copy_from_slice(&rest[..n]);
    if n < out.len() {
        // The caller has checked that `out.len()` bytes from `at` are readable.
        let after = unsafe { std::slice::from_raw_parts((at + n) as *const u8, out.len() - n) };
        out[n..].copy_from_slice(after);
    }
    true
}

/// Whether `show_guest` rewrites an exception at `native` (an exact-state point of a stub).
pub fn claims(native: usize) -> bool {
    fault_maps().any(|map| map.guest(native).is_some())
}

pub fn sampled_guest(native: usize) -> Option<usize> {
    fault_maps().find_map(|map| map.sampled(native)).or_else(|| DYNAMIC.get().and_then(|d| (d.sampled)(native)))
}

/// Exact-state points of code translated at run time (`westmere_block`), which this module's
/// front-of-line handler shows at their guest instruction as it does the stubs' own.
pub struct Dynamic {
    pub guest: fn(usize) -> Option<usize>,
    pub restore: fn(usize) -> &'static [(u8, u8)],
    pub sampled: fn(usize) -> Option<usize>,
    /// Told the guest address an illegal-instruction exception was shown at.
    pub shown: fn(usize),
    /// After the emulator ran the instruction a block showed at `native` and continued at guest
    /// `next`: the block's own exact-state point for `next` when it is that instruction's
    /// successor in the block, so execution stays in the block (else None: the guest goes on).
    pub resume: fn(usize, usize) -> Option<usize>,
}

pub static DYNAMIC: std::sync::OnceLock<Dynamic> = std::sync::OnceLock::new();

/// An exception raised at an exact-state point of a stub is the guest instruction's exception:
/// every later handler, and the frame-based ones (which find the guest function and its scope
/// tables), see it at the guest instruction with the guest's registers.
unsafe extern "system" fn show_guest(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    let context = &mut *(*info).ContextRecord;
    if let Some((map, guest)) = fault_maps().find_map(|map| Some((map, map.guest(context.Rip as usize)?))) {
        let restore = map.restore(context.Rip as usize);
        if !restore.is_empty() {
            // The faulting thread's own scratch area: this handler runs on it.
            let Ok(saved) = SCRATCH.try_with(|s| s.get().0) else { return 0 };
            let xmm = &mut context.Anonymous.FltSave.XmmRegisters;
            for &(register, slot) in restore {
                let [low, high] = saved[slot as usize];
                xmm[register as usize].Low = low;
                xmm[register as usize].High = high as i64;
            }
        }
        context.Rip = guest as u64;
        (*(*info).ExceptionRecord).ExceptionAddress = guest as *mut core::ffi::c_void;
        if (*(*info).ExceptionRecord).ExceptionCode as u32 == 0xC000_001D {
            return crate::eh::shown_illegal_instruction(info);
        }
    } else if let Some(dynamic) = DYNAMIC.get() {
        let native = context.Rip as usize;
        if let Some(guest) = (dynamic.guest)(native) {
            let restore = (dynamic.restore)(native);
            if !restore.is_empty() {
                let Ok(saved) = SCRATCH.try_with(|s| s.get().0) else { return 0 };
                let xmm = &mut context.Anonymous.FltSave.XmmRegisters;
                for &(register, slot) in restore {
                    let [low, high] = saved[slot as usize];
                    xmm[register as usize].Low = low;
                    xmm[register as usize].High = high as i64;
                }
            }
            context.Rip = guest as u64;
            (*(*info).ExceptionRecord).ExceptionAddress = guest as *mut core::ffi::c_void;
            // A block's own #UD (what a lowered form leaves to the emulator): the emulator runs
            // that instruction once instead of entering a block again.
            if (*(*info).ExceptionRecord).ExceptionCode as u32 == 0xC000_001D {
                (dynamic.shown)(guest);
                let result = crate::eh::shown_illegal_instruction(info);
                if result == -1 {
                    if let Some(back) = (dynamic.resume)(native, context.Rip as usize) {
                        context.Rip = back as u64;
                    }
                }
                return result;
            }
        }
    }
    0 // EXCEPTION_CONTINUE_SEARCH
}

/// Execution continued at a guest instruction inside a region (whose bytes are INT3) goes on at
/// the same instruction in the stub, with the same state.
unsafe extern "system" fn resume_native(info: *mut windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_POINTERS) -> i32 {
    let context = &mut *(*info).ContextRecord;
    context.Rip = resume_at(context.Rip as usize) as u64;
    0 // EXCEPTION_CONTINUE_SEARCH
}

/// Where execution continued at `rip` goes on: the same instruction in its stub when `rip` is a
/// guest instruction inside a region (`resume_native`), else `rip`.
pub fn resume_at(rip: usize) -> usize {
    fault_maps().find_map(|map| map.native(rip)).unwrap_or(rip)
}

/// Publish one image's fault map (images load one at a time, under the loader) and, the first
/// time, register the two handlers first in line.
/// Register the two handlers first in line (once).
pub fn register_handlers() -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::AddVectoredContinueHandler;
    *HANDLERS.get_or_init(|| unsafe {
        crate::eh::add_front_handler(show_guest) && !AddVectoredContinueHandler(1, Some(resume_native)).is_null()
    })
}

pub fn install_fault_map(map: FaultMap) -> Result<(), &'static str> {
    let registered = register_handlers();
    if !registered {
        return Err("could not register the hot region exception handlers");
    }
    let mut map = Some(map);
    for slot in &FAULTS {
        if slot.get().is_none() && slot.set(map.take().unwrap()).is_err() {
            return Err("hot region fault maps installed concurrently");
        }
        if map.is_none() {
            return Ok(());
        }
    }
    Err("too many images with hot regions")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_bytes_are_found_from_any_region_instruction() {
        let mut map = FaultMap::default();
        map.keep_original(0x2000, &[1, 2, 3, 4, 5, 6]);
        map.keep_original(0x1000, &[9, 8, 7]);
        map.finish();
        assert_eq!(map.original(0x1000), Some(&[9u8, 8, 7][..]));
        assert_eq!(map.original(0x2004), Some(&[5u8, 6][..]));
        assert_eq!(map.original(0x1003), None); // the first region's end
        assert_eq!(map.original(0xfff), None);
        assert_eq!(map.original(0x2006), None);
    }

    #[test]
    fn an_exit_just_past_the_region_is_an_exit_wherever_the_stub_is_emitted() {
        // Title 0x6a047: ... ; jmp end+8. The installer sizes stubs by emitting them at the guest
        // address, where that guest target lies inside the stub's own native range.
        let code = [0x48, 0x89, 0xc8, 0x48, 0x01, 0xd0, 0x48, 0x01, 0xd0, 0x48, 0x01, 0xd0, 0xeb, 0x08];
        let c = |len| (Listed::Copy { rip: None }, len);
        let listed = [c(3), c(3), c(3), c(3), (Listed::Branch, 2)];
        let items = items(&code, 0x6000, &listed).unwrap();
        let here = emit(&code, &items, 0x6000, 0x600e, None).unwrap();
        let far = emit(&code, &items, 0x40_0000, 0x600e, None).unwrap();
        assert_eq!(here.code.len(), far.code.len());
        // The exit is the jo/jno pair to 0x6016 in both.
        for (stub, at) in [(&here, 0x6000usize), (&far, 0x40_0000)] {
            let tail = &stub.code[12..];
            assert_eq!(&tail[..2], &[0x0f, 0x80]);
            assert_eq!(&tail[6..8], &[0x0f, 0x81]);
            let d = i32::from_le_bytes(tail[8..12].try_into().unwrap()) as i64;
            assert_eq!(at as i64 + 24 + d, 0x6016);
        }
    }

    #[test]
    fn each_images_fault_map_answers_for_its_own_stubs() {
        let map = |native: usize, guest: usize| FaultMap { to_guest: vec![(native, guest)], to_stub: vec![(guest + 4, native + 8)], restore: vec![], originals: vec![] };
        let (title, dll) = (map(0x7000_0000, 0x1_4000_1000), map(0x7100_0000, 0x7ff8_0000_2000));
        assert_eq!(title.guest(0x7000_0000), Some(0x1_4000_1000));
        assert_eq!(title.guest(0x7100_0000), None);
        assert_eq!(dll.native(0x7ff8_0000_2004), Some(0x7100_0008));
        assert_eq!(dll.sampled(0x7100_0010), Some(0x7ff8_0000_2000));
        assert_eq!(title.sampled(0x7100_0010), None);
        // sampled: only within one item's code after the point
        assert_eq!(dll.sampled(0x7100_0000 + 256), None);
    }

    #[test]
    fn monitorx_and_mwaitx_become_the_emulators_nops_and_pause() {
        // mov rax, rdi ; monitorx ; mwaitx ; mov rdx, [rdi]
        let code = [0x48, 0x89, 0xf8, 0x0f, 0x01, 0xfa, 0x0f, 0x01, 0xfb, 0x48, 0x8b, 0x17];
        let c = |len| (Listed::Copy { rip: None }, len);
        let items = items(&code, 0x2000, &[c(3), (Listed::Wait, 3), (Listed::Wait, 3), c(3)]).unwrap();
        assert_eq!(items[1].kind, Kind::Wait { pause: false });
        assert_eq!(items[2].kind, Kind::Wait { pause: true });
        let stub = emit(&code, &items, 0x20_0000, 0x200c, None).unwrap();
        assert_eq!(&stub.code[..12], &[0x48, 0x89, 0xf8, 0x90, 0x90, 0x90, 0xf3, 0x90, 0x90, 0x48, 0x8b, 0x17]);
        // Only the exact encodings; never as copies.
        assert!(super::items(&[0x0f, 0x01, 0xf9], 0x2000, &[(Listed::Wait, 3)]).is_err());
        assert!(super::items(&[0x0f, 0x01, 0xfa], 0x2000, &[c(3)]).is_err());
        assert!(super::items(&[0x0f, 0x01, 0xfb], 0x2000, &[c(3)]).is_err());
    }

    #[test]
    fn a_ret_ends_a_leaf_region_and_nothing_else() {
        // mov rax, rcx ; mov qword ptr [rax], rdx ; ret  (a leaf, guest 0x1000)
        let code = [0x48, 0x89, 0xc8, 0x48, 0x89, 0x10, 0xc3];
        let c = |len| (Listed::Copy { rip: None }, len);
        let items = items(&code, 0x1000, &[c(3), c(3), (Listed::Ret, 1)]).unwrap();
        assert_eq!(items[2].kind, Kind::Ret);
        let stub = emit(&code, &items, 0x10_0000, 0x1007, None).unwrap();
        // The copies, then RET, and no exit jump after it.
        assert_eq!(stub.code, code);
        assert_eq!(stub.boundaries, vec![0, 3, 6]);
        assert_eq!(stub.map, vec![(0, 0x1000), (3, 0x1003), (6, 0x1006)]);
        // RET only as the last item, and only a bare C3.
        let mid = [0xc3, 0x48, 0x89, 0xc8, 0x90];
        assert!(super::items(&mid, 0x1000, &[(Listed::Ret, 1), c(3), c(1)]).is_err());
        assert!(super::items(&[0xc2, 0x08, 0x00], 0x1000, &[(Listed::Ret, 3)]).is_err());
        // A RET can not be smuggled in as a copy either.
        assert!(super::items(&code, 0x1000, &[c(3), c(3), c(1)]).is_err());
    }

    #[test]
    fn an_epilogue_runs_vzeroupper_first_then_a_canonical_epilogue() {
        // title 0x500b0d4: mov [rax+0x100], edx ; add rsp, 0x20 ; pop rbx ; pop rdi ; pop rsi ;
        // vzeroupper ; ret
        let code = [0x89, 0x90, 0x00, 0x01, 0x00, 0x00, 0x48, 0x83, 0xc4, 0x20, 0x5b, 0x5f, 0x5e, 0xc5, 0xf8, 0x77, 0xc3];
        let env = vex::Env { tls_index_ptr: 0x1_4000_1234, bank: 0x100, scratch: 0x200, teb: None };
        let c = |len| (Listed::Copy { rip: None }, len);
        let items = items(&code, 0x1000, &[c(6), (Listed::Epilogue, 11)]).unwrap();
        assert_eq!(items[1].kind, Kind::Epilogue { zeroupper: 7 });
        let stub = emit(&code, &items, 0x10_0000, 0x1000 + code.len(), Some(&env)).unwrap();
        let zeroupper = vex::lower(&vex::decode(&[0xc5, 0xf8, 0x77]).unwrap(), &env, 0x10_0006, 0x1011).unwrap();
        // copy, lowered VZEROUPPER, then add rsp / pops / ret byte for byte, and no exit after it
        let tail = [0x48, 0x83, 0xc4, 0x20, 0x5b, 0x5f, 0x5e, 0xc3];
        assert_eq!(stub.code, [&code[..6], &zeroupper.code[..], &tail[..]].concat());
        let e = 6 + zeroupper.code.len();
        assert_eq!(&stub.boundaries[stub.boundaries.len() - 5..], &[e, e + 4, e + 5, e + 6, e + 7]);
        // One point for the epilogue: before the lowered VZEROUPPER, the guest's `add rsp`.
        assert_eq!(stub.map, vec![(0, 0x1000), (6, 0x1006)]);
        // imm32 and REX pops decode; anything else does not.
        assert_eq!(decode_epilogue(&[0x48, 0x81, 0xc4, 0xa8, 0, 0, 0, 0x5b, 0x5f, 0x5e, 0x41, 0x5e, 0xc5, 0xf8, 0x77, 0xc3]), Some(12));
        assert_eq!(decode_epilogue(&[0x48, 0x83, 0xc4, 0x20, 0xc5, 0xf8, 0x77, 0xc3]), Some(4));
        assert_eq!(decode_epilogue(&[0x48, 0x83, 0xc4, 0x20, 0x5c, 0xc5, 0xf8, 0x77, 0xc3]), None); // pop rsp
        assert_eq!(decode_epilogue(&[0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc3]), None); // no vzeroupper
        assert_eq!(decode_epilogue(&[0x48, 0x83, 0xc4, 0x20, 0x5b, 0xc5, 0xf8, 0x77, 0xc3, 0x90]), None);
        assert_eq!(decode_epilogue(&[0x48, 0x83, 0xec, 0x20, 0xc5, 0xf8, 0x77, 0xc3]), None); // sub rsp
        // Only as the last item, never as copies.
        assert!(super::items(&[&code[6..], &[0x90][..]].concat(), 0x1000, &[(Listed::Epilogue, 11), c(1)]).is_err());
        assert!(super::items(&code, 0x1000, &[c(6), c(4), c(1), c(1), c(1), c(3), c(1)]).is_err());
    }

    #[test]
    fn a_prolog_region_may_chain_only_when_xmm_saves_remain() {
        // Title 0x5e0540: 8 pushes, sub rsp 0x78, vmovdqa [rsp+0x60], xmm7 (ends at 22),
        // vmovdqa [rsp+0x50], xmm6 (ends at 28).
        let codes: [(u8, u8); 13] = [(28, 0x68), (5, 0), (22, 0x78), (6, 0), (16, 0xe2), (12, 0x30), (11, 0x50),
            (10, 0x70), (9, 0x60), (8, 0xc0), (6, 0xd0), (4, 0xe0), (2, 0xf0)];
        let mut guest = vec![0x01, 28, 13, 0];
        for (offset, op) in codes {
            guest.extend_from_slice(&[offset, op]);
        }
        // From the first save or the second: only saves remain.
        assert!(prolog_leaves_only_xmm_saves(&guest, 16));
        assert!(prolog_leaves_only_xmm_saves(&guest, 22));
        // Past the prologue (not a prologue region), before `sub rsp`, a chained or framed
        // function, or truncated codes: no.
        assert!(!prolog_leaves_only_xmm_saves(&guest, 28));
        assert!(!prolog_leaves_only_xmm_saves(&guest, 12));
        let mut flagged = guest.clone();
        flagged[0] = 0x21;
        assert!(!prolog_leaves_only_xmm_saves(&flagged, 16));
        let mut framed = guest.clone();
        framed[3] = 0x05;
        assert!(!prolog_leaves_only_xmm_saves(&framed, 16));
        assert!(!prolog_leaves_only_xmm_saves(&guest[..20], 16));
    }

    #[test]
    fn leaf_regions_unwind_as_a_leaf_and_others_chain() {
        // A leaf (no guest entry): version 1, no flags, no prologue, no codes, no chain.
        assert_eq!(unwind_info(None, 0), [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        // Otherwise chained to the guest entry.
        let chained = unwind_info(Some([0x10, 0x20, 0x30]), 0);
        assert_eq!(chained[0], 0x21);
        assert_eq!(chained[3], 0);
        assert_eq!(&chained[4..16], &[0x10, 0, 0, 0, 0x20, 0, 0, 0, 0x30, 0, 0, 0]);
        // A guest with a frame register (RBP, offset 0xa0): the stub's first UNWIND_INFO names
        // it too, so the chain's save slots are found from the same frame base.
        let framed = unwind_info(Some([0x10, 0x20, 0x30]), 0xa5);
        assert_eq!((framed[0], framed[1], framed[2], framed[3]), (0x21, 0, 0, 0xa5));
    }
    #[test]
    fn decodes_bitcount_and_branches() {
        assert_eq!(decode_bitcount(&[0xf3, 0x0f, 0xbd, 0xc0]), Some((false, false, 0, 0, 4)));
        assert_eq!(decode_bitcount(&[0xf3, 0x48, 0x0f, 0xbd, 0xca]), Some((false, true, 1, 2, 5)));
        assert_eq!(decode_bitcount(&[0xf3, 0x4d, 0x0f, 0xbc, 0xc1]), Some((true, true, 8, 9, 5)));
        assert_eq!(decode_bitcount(&[0xf3, 0x0f, 0xbd, 0x00]), None); // memory form
        assert_eq!(decode_bitcount(&[0x66, 0xf3, 0x0f, 0xbd, 0xc0]), None);
        assert_eq!(decode_branch(&[0x75, 0xcb], 0x2158683), Some((Some(5), 0x2158650, 2)));
        assert_eq!(decode_branch(&[0x0f, 0x84, 0x10, 0, 0, 0], 0x1000), Some((Some(4), 0x1016, 6)));
        assert_eq!(decode_branch(&[0xe9, 0xfb, 0xff, 0xff, 0xff], 0x1000), Some((None, 0x1000, 5)));
        assert_eq!(decode_branch(&[0xe8, 0, 0, 0, 0], 0x1000), None);
    }

    /// The title loop at 0x2158650 (instruction encodings only; no title data).
    const LOOP: &[u8] = &[
        0x41, 0x0f, 0xb7, 0x07, // movzx eax, word ptr [r15]
        0x4c, 0x8b, 0x44, 0x24, 0x28, // mov r8, [rsp+0x28]
        0x41, 0x8b, 0x04, 0x80, // mov eax, [r8+rax*4]
        0x44, 0x8b, 0xc3, // mov r8d, ebx
        0x03, 0xc1, // add eax, ecx
        0x42, 0x89, 0x04, 0x86, // mov [rsi+r8*4], eax
        0x3b, 0xda, // cmp ebx, edx
        0x74, 0x1b, // je out (+0x1b)
        0x8b, 0xc2, // mov eax, edx
        0x49, 0x83, 0xc7, 0x02, // add r15, 2
        0x33, 0xc3, // xor eax, ebx
        0xf3, 0x0f, 0xbd, 0xc0, // lzcnt eax, eax
        0x34, 0x1f, // xor al, 0x1f
        0xc4, 0xe2, 0x78, 0xf5, 0xdb, // bzhi ebx, ebx, eax
        0x0f, 0xab, 0xc3, // bts ebx, eax
        0x41, 0xff, 0xcb, // dec r11d
        0x75, 0xcb, // jne start
    ];

    fn listed() -> Vec<(Listed, usize)> {
        let c = |len| (Listed::Copy { rip: None }, len);
        vec![c(4), c(5), c(4), c(3), c(2), c(4), c(2), (Listed::Branch, 2), c(2), c(4), c(2), (Listed::Bitcount, 4), c(2),
            (Listed::Bmi, 5), c(3), c(3), (Listed::Branch, 2)]
    }

    #[test]
    fn loop_region_stays_in_the_stub() {
        let start = 0x1_4000_0000usize;
        let items = items(LOOP, start, &listed()).unwrap();
        assert_eq!(items[7].kind, Kind::Branch { cond: Some(4), target: start + LOOP.len() });
        assert!(matches!(items[11].kind, Kind::Bitcount { trailing: false, wide: false, dst: 0, src: 0 }));
        let at = start + 0x10_0000;
        let stub = emit(LOOP, &items, at, start + LOOP.len(), None).unwrap();
        // The back edge lands on the stub's first instruction; the exit `je` on the guest.
        let back = stub.map.iter().find(|&&(_, guest)| guest == start + LOOP.len() - 2).unwrap().0;
        assert_eq!(&stub.code[back..back + 2], &[0x0f, 0x85]);
        let field = i32::from_le_bytes(stub.code[back + 2..back + 6].try_into().unwrap());
        assert_eq!(at as i64 + back as i64 + 6 + field as i64, at as i64);
        let je = stub.map.iter().find(|&&(_, guest)| guest == start + 24).unwrap().0;
        let field = i32::from_le_bytes(stub.code[je + 2..je + 6].try_into().unwrap());
        assert_eq!(at as i64 + je as i64 + 6 + field as i64, (start + LOOP.len()) as i64);
        // Falls through to the guest after the region with jo/jno.
        let tail = &stub.code[stub.code.len() - 12..];
        assert_eq!((tail[0], tail[1], tail[6], tail[7]), (0x0f, 0x80, 0x0f, 0x81));
        assert_eq!(stub.map.last(), Some(&(stub.code.len() - 12, start + LOOP.len())));
        // No push, pop, call, ret or RSP arithmetic at any boundary.
        assert!(stub.boundaries.iter().all(|&at| !matches!(stub.code[at], 0x50..=0x5f | 0x9c | 0x9d | 0xe8 | 0xc3)));
        assert!(stub.boundaries.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn fault_map_maps_item_starts_both_ways() {
        let start = 0x1_4000_0000usize;
        let list = items(LOOP, start, &listed()).unwrap();
        let at = start + 0x10_0000;
        let end = start + LOOP.len();
        let stub = emit(LOOP, &list, at, end, None).unwrap();
        let mut map = FaultMap::default();
        map.add(at, &stub, start, end);
        map.finish();
        // The store `mov [rsi+r8*4], eax` (item 5).
        let store = list[5].guest;
        let native = map.native(store).unwrap();
        assert_eq!(map.guest(native), Some(store));
        assert_eq!(&stub.code[native - at..native - at + 4], &LOOP[store - start..store - start + 4]);
        // The region's first instruction is the patched jump: not redirected; the end is real code.
        assert_eq!(map.native(start), None);
        assert_eq!(map.native(end), None);
        assert_eq!(map.guest(at), Some(start));
        // Inside the LZCNT sequence nothing maps.
        let lzcnt = map.native(list[11].guest).unwrap();
        assert_eq!(map.guest(lzcnt + 1), None);
    }

    #[test]
    fn reviews_that_disagree_with_the_bytes_are_refused() {
        let start = 0x1000;
        let mut wrong = listed();
        wrong[11] = (Listed::Copy { rip: None }, 4); // the LZCNT listed as a copy
        assert!(items(LOOP, start, &wrong).is_err());
        let mut wrong = listed();
        wrong[0] = (Listed::Bitcount, 3);
        assert!(items(LOOP, start, &wrong).is_err());
        let mut short = listed();
        short.pop();
        assert!(items(LOOP, start, &short).is_err());
        // A branch into the middle of an item cannot be emitted.
        let mut bytes = LOOP.to_vec();
        let n = bytes.len();
        bytes[n - 1] = 0xcc; // jne start+1
        let list = items(&bytes, start, &listed()).unwrap();
        assert!(emit(&bytes, &list, 0x10_0000, start + n, None).is_none());
    }
}
