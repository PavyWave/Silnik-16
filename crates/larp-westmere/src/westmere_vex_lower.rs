//! Lowering of VEX (AVX/AVX2) instructions to SSE4.2 code for hot-region stubs.
//!
//! The low 128 bits of a YMM register live in the XMM register; the upper halves live in XCL's
//! per-thread bank (the one the #UD emulator uses), reached through the thread's static TLS
//! block. Lowered code needs RAX to address that block and scratch XMM registers for upper
//! halves and memory operands. The guest's RAX is kept at [rsp-8] (RSP never moves) only while
//! RAX addresses the block, and RCX at [rsp-16] while the block's address is computed from
//! `ThreadLocalStoragePointer` and `_tls_index`: those windows touch nothing but XCL's
//! `_tls_index` and its static TLS block, so no
//! exception frame is pushed over it there (the same rule as `westmere_bmi_stub`'s slots; a TEB
//! TLS slot was tried first, but the host's `TlsAlloc` hands out expansion slots that `gs:`
//! cannot address). Scratch XMM registers live across guest memory accesses, which can fault,
//! so their guest values go to a per-thread scratch area next to the bank.
//!
//! The lowered sequence of one instruction:
//! 1. scratch registers saved (RAX borrowed and given back);
//! 2. every guest memory read, into scratch registers or the destination, while all guest
//!    registers but the saved scratch registers hold their values: an exception there is the
//!    guest instruction's exception once those registers are put back (`Lowered::faults`);
//! 3. the low 128 bits, with SSE on the XMM registers;
//! 4. the upper 128 bits on the bank (VEX.256) or the bank entry cleared (VEX.128), then the
//!    scratch registers restored.
//! Stores write the upper half first, then the lower half: a store split across two pages whose
//! lower page alone faults leaves the upper half written (retried after a handler resolves the
//! fault, the result is exact).
//!
//! Only lane-local 256-bit operations are admitted. Flags are untouched except by the compare
//! and test forms, which define them as the SDM does. Unmasked SIMD floating-point exceptions
//! raised by a lowered operation surface at the stub, not at the guest instruction.
//!
//! This file is self-contained: harnesses include it by path.

/// Where the lowered code finds its per-thread state.
#[derive(Clone, Copy, Debug)]
pub struct Env {
    /// Address of the `_tls_index` variable of the module whose static TLS block holds the bank
    /// and the scratch area. Read on every entry, never baked in: XCL moves its own TLS to
    /// another slot when the title takes slot 0 (`tls::take_slot_zero`), after the stubs exist.
    pub tls_index_ptr: usize,
    /// Offset of the bank (16 entries of 16 bytes, upper halves of YMM0..15) in that block.
    pub bank: i32,
    /// Offset of the scratch area (`SCRATCH_SLOTS` entries of 16 bytes) in that block.
    pub scratch: i32,
    /// A GS-relative offset holding the block's address on every thread (`westmere_teb`): the
    /// block in one load, `_tls_index` unused. None: the walk through `_tls_index`.
    pub teb: Option<i32>,
}

pub const SCRATCH_SLOTS: usize = 13;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mem {
    pub base: Option<u8>,
    pub index: Option<u8>,
    pub scale: u8,
    pub disp: i32,
    pub rip: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rm {
    Reg(u8),
    Mem(Mem),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum K {
    /// dst = src1 op src2 (lane-local when `lane`); `mem` bytes read for a memory src2.
    Bin { comm: bool, lane: bool, mem: u8, imm: bool },
    /// dst = op(src) (VEX.vvvv unused).
    Un { lane: bool, mem: u8, imm: bool },
    /// Low element from src2, the rest from src1 (VEX.128 only).
    Scalar { mem: u8 },
    /// Aligned/unaligned vector load or register move.
    Mov { aligned: bool },
    /// vmovss/vmovsd: load (zero-extended) or register merge.
    MovScalar { mem: u8 },
    /// vmovq xmm, xmm/m64 (F3 0F 7E): zero-extended.
    MovQ,
    /// Vector or scalar store (register forms are moves).
    Store { aligned: bool, mem: u8 },
    /// ucomis/comis: flags only.
    Cmp { mem: u8 },
    /// vptest.
    Test,
    /// pmovmskb, cvt(t)ss2si/cvt(t)sd2si: a GPR destination.
    GprDst { mem: u8, wide: bool, reg_only: bool },
    /// vmovd/vmovq xmm, r/m.
    MovToX,
    /// vmovd/vmovq r/m, xmm.
    MovFromX,
    /// vcvtsi2ss/sd: merge with src1, integer source.
    CvtSi,
    Broadcast { size: u8 },
    ZeroUpper,
    /// vpmovsx*/vpmovzx*: `mem` bytes widened (VEX.128; twice that for VEX.256, whose upper half
    /// widens the source's upper half); SSE4.1 reads exactly those bytes.
    Widen { mem: u8 },
    /// Conversions between two-element and four-element widths: vcvtps2pd, vcvtdq2pd (`narrow`
    /// false: the destination twice the source's width), vcvtpd2ps, vcvtpd2dq, vcvttpd2dq.
    CvtPd { narrow: bool },
    /// vpinsrb/w/d/q: src1 with one element from a GPR or memory (`mem` bytes).
    Insert { mem: u8 },
    /// vpextrb/w/d/q: one element to a GPR (zero-extended) or memory (`mem` bytes).
    Extract { mem: u8 },
    /// vtestps/vtestpd (VEX.128): vptest of the sign bits only.
    TestFp { double: bool },
    /// Shift by an immediate (66 0F 71/72/73 /ext ib): the destination is VEX.vvvv, the source
    /// ModRM.rm (a register), ModRM.reg the operation.
    ShiftImm,
    /// vextractf128/vextracti128 (VEX.256): one 128-bit lane to an XMM register or memory.
    ExtractLane,
    /// vpermq / vpermpd ymm, ymm/m256, imm8 (VEX.256, W1): qwords selected across lanes.
    PermQ,
    /// vinsertf128/vinserti128 (VEX.256): src1 with one lane from an XMM register or memory.
    InsertLane,
    /// vblendvps/vblendvpd/vpblendvb (VEX.128): src2's element where the mask register's
    /// (imm[7:4]) element has its sign bit set, else src1's.
    BlendV,
    /// vfmadd/vfmsub/vfnmadd/vfnmsub 132/213/231 ps/ss (VEX.128, W0) and sd (VEX.128, W1):
    /// one rounding.
    Fma,
    /// vpsllvq / vpsrlvq (W1): each qword shifted by the count in the same qword of r/m.
    ShiftVarQ,
    /// vpermps / vpermd ymm, ymm(indices), ymm/m256 (VEX.256, W0): dwords selected across lanes
    /// by the low three bits of each index.
    PermD,
    /// vcvtph2ps xmm, xmm/m64 and ymm, xmm/m128 (W0): half to single precision, exactly.
    CvtPh,
    /// vcmpps/vcmppd (VEX.128) with the quiet ordered predicates LT_OQ, LE_OQ, GE_OQ, GT_OQ
    /// (imm 0x11, 0x12, 0x1d, 0x1e), which SSE has only in their signalling forms.
    CmpQ,
    /// vcvtps2ph xmm/m64, xmm, imm8 and xmm/m128, ymm, imm8: four or eight floats to binary16,
    /// rounded by imm[1:0] (imm[2] clear) or MXCSR.RC (imm[2] set; nearest only).
    CvtPs2Ph,
    /// vmaskmovps/pd, vpmaskmovd/q loads: the elements whose mask sign is set, the others zero;
    /// a masked-out element is never read (it cannot fault).
    MaskLoad,
    /// vmaskmovps/pd, vpmaskmovd/q stores: only the elements whose mask sign is set are written.
    MaskStore,
    /// vperm2f128 / vperm2i128: each destination lane one of the four source lanes or zero.
    Perm2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vex {
    pub len: usize,
    pub pp: u8,
    pub map: u8,
    pub op: u8,
    pub w: bool,
    pub l: bool,
    pub reg: u8,
    pub vvvv: u8,
    pub rm: Rm,
    pub imm: Option<u8>,
    k: K,
}

fn kind(pp: u8, map: u8, op: u8) -> Option<K> {
    use K::*;
    let bin = |comm, lane| Bin { comm, lane, mem: 16, imm: false };
    Some(match (pp, map, op) {
        (0 | 1, 1, 0x10) => Mov { aligned: false },
        (0 | 1, 1, 0x28) => Mov { aligned: true },
        (0 | 1, 1, 0x11) => Store { aligned: false, mem: 16 },
        (0 | 1, 1, 0x29) => Store { aligned: true, mem: 16 },
        // vmovntps / vmovntpd / vmovntdq: memory only; stored as an aligned store (ordinary
        // stores are at least as strongly ordered as the non-temporal ones).
        (0 | 1, 1, 0x2b) | (1, 1, 0xe7) => Store { aligned: true, mem: 16 },
        (0 | 1, 1, 0x54 | 0x56 | 0x57) => bin(true, true),
        (0 | 1, 1, 0x55 | 0x58 | 0x59 | 0x5c | 0x5d | 0x5e | 0x5f | 0x14 | 0x15) => bin(false, true),
        (0 | 1, 1, 0xc6) => Bin { comm: false, lane: true, mem: 16, imm: true },
        (0, 1, 0x2e | 0x2f) => Cmp { mem: 4 },
        (1, 1, 0x2e | 0x2f) => Cmp { mem: 8 },
        (0, 1, 0x77) => ZeroUpper,
        (0, 1, 0x5b) | (1, 1, 0x5b) | (2, 1, 0x5b) => Un { lane: true, mem: 16, imm: false },
        // vsqrtps / vsqrtpd, vrsqrtps, vrcpps: per lane. The approximations are the host's own
        // rsqrtps / rcpps, as in the handler's paths (the registry runs rcpps; the native
        // templates call llvm.x86.sse.rcp.ps per four lanes).
        (0 | 1, 1, 0x51) | (0, 1, 0x52 | 0x53) => Un { lane: true, mem: 16, imm: false },
        (1, 1, 0x74 | 0x75 | 0x76 | 0xd4 | 0xfc | 0xfd | 0xfe | 0xdb | 0xeb | 0xef | 0xda | 0xde | 0xea | 0xee | 0xe0 | 0xe3
            | 0xdc | 0xdd | 0xec | 0xed | 0xd5 | 0xe5 | 0xe4 | 0xf4 | 0xf5) => bin(true, true),
        (1, 1, 0x60..=0x6d | 0xf8..=0xfb | 0xdf | 0xd8 | 0xd9 | 0xe8 | 0xe9 | 0xf6) => bin(false, true),
        (1, 1, 0x6f) => Mov { aligned: true },
        (2, 1, 0x6f) => Mov { aligned: false },
        (1, 1, 0x7f) => Store { aligned: true, mem: 16 },
        (2, 1, 0x7f) => Store { aligned: false, mem: 16 },
        (1, 1, 0x70) | (2, 1, 0x70) | (3, 1, 0x70) => Un { lane: true, mem: 16, imm: true },
        (1, 1, 0xd7) => GprDst { mem: 0, wide: false, reg_only: true },
        // vpextrw r32, xmm, imm8 (VEX.128 0F C5, register form): SSE2 pextrw, zero-extended.
        (1, 1, 0xc5) => GprDst { mem: 0, wide: false, reg_only: true },
        (0 | 1, 1, 0x50) => GprDst { mem: 0, wide: false, reg_only: true }, // vmovmskps/pd
        (1, 1, 0x6e) => MovToX,
        (1, 1, 0x7e) => MovFromX,
        (1, 1, 0xd6) => Store { aligned: false, mem: 8 },
        // vmovlps / vmovlpd m64, xmm (the register form, 0F 13 with ModRM.mod 3, is reserved),
        // vmovhps / vmovhpd m64, xmm (0F 17, the high qword).
        (0 | 1, 1, 0x13 | 0x17) => Store { aligned: false, mem: 8 },
        (2, 1, 0x7e) => MovQ,
        (2, 1, 0x10) => MovScalar { mem: 4 },
        (3, 1, 0x10) => MovScalar { mem: 8 },
        (2, 1, 0x11) => Store { aligned: false, mem: 4 },
        (3, 1, 0x11) => Store { aligned: false, mem: 8 },
        // vrsqrtss / vrcpss: the host's rsqrtss / rcpss, as vrsqrtps / vrcpps use rsqrtps / rcpps.
        (2, 1, 0x51 | 0x52 | 0x53 | 0x58 | 0x59 | 0x5a | 0x5c | 0x5d | 0x5e | 0x5f) => Scalar { mem: 4 },
        (3, 1, 0x51 | 0x58 | 0x59 | 0x5a | 0x5c | 0x5d | 0x5e | 0x5f) => Scalar { mem: 8 },
        (2 | 3, 1, 0x2a) => CvtSi,
        (2, 1, 0x2c | 0x2d) => GprDst { mem: 4, wide: true, reg_only: false },
        (3, 1, 0x2c | 0x2d) => GprDst { mem: 8, wide: true, reg_only: false },
        (3, 1, 0x7c | 0x7d) | (1, 1, 0x7c | 0x7d) => bin(false, true),
        // vphaddw/d/sw, vphsubw/d/sw: SSSE3 phadd*/phsub* (lane-local)
        (1, 2, 0x00 | 0x01 | 0x02 | 0x03 | 0x04 | 0x05 | 0x06 | 0x07 | 0x08 | 0x09 | 0x0a | 0x0b | 0x2b) => bin(false, true),
        (1, 2, 0x29 | 0x38..=0x3f | 0x40) => bin(true, true),
        (1, 2, 0x37) => bin(false, true),
        (1, 2, 0x1c | 0x1d | 0x1e) => Un { lane: true, mem: 16, imm: false },
        (1, 2, 0x17) => Test,
        (1, 2, 0x0e) => TestFp { double: false },
        (1, 2, 0x0f) => TestFp { double: true },
        (1, 2, 0x18) => Broadcast { size: 4 },
        (1, 2, 0x19) => Broadcast { size: 8 },
        (1, 2, 0x58) => Broadcast { size: 4 | 0x40 },
        (1, 2, 0x59) => Broadcast { size: 8 | 0x40 },
        (1, 2, 0x78) => Broadcast { size: 1 },
        (1, 2, 0x79) => Broadcast { size: 2 },
        // vbroadcasti128 / vbroadcastf128 m128 (the same 16 bytes in both halves)
        (1, 2, 0x5a | 0x1a) => Broadcast { size: 16 },
        // vmovlhps / vmovhps xmm, xmm, m64 (VEX.128): the high half from src2's low half.
        (0, 1, 0x16) => Bin { comm: false, lane: false, mem: 8, imm: false },
        // vblendps / vblendpd / vpblendw (SSE4.1 per lane; see the high lane's immediate).
        (1, 3, 0x0c | 0x0d | 0x0e) => Bin { comm: false, lane: true, mem: 16, imm: true },
        // vpblendd (W0; W1 is refused with the other map 2/3 W1 forms): pblendw, each dword's
        // immediate bit doubled for its two words
        (1, 3, 0x02) => Bin { comm: false, lane: true, mem: 16, imm: true },
        // vmovsldup / vmovshdup / vmovddup (SSE3 per lane; vmovddup xmm reads 8 bytes).
        (2, 1, 0x12 | 0x16) => Un { lane: true, mem: 16, imm: false },
        (3, 1, 0x12) => Un { lane: true, mem: 8, imm: false },
        // vinsertps (VEX.128); a memory source is one dword (the count_s field is ignored).
        (1, 3, 0x21) => Bin { comm: false, lane: false, mem: 4, imm: true },
        (1, 2, 0x20 | 0x23 | 0x25 | 0x30 | 0x33 | 0x35) => Widen { mem: 8 },
        (1, 2, 0x21 | 0x24 | 0x31 | 0x34) => Widen { mem: 4 },
        (1, 2, 0x22 | 0x32) => Widen { mem: 2 },
        // vroundss / vroundsd (SSE4.1 merge into src1), vroundps / vroundpd (per lane).
        (1, 3, 0x0a) => Bin { comm: false, lane: false, mem: 4, imm: true },
        (1, 3, 0x0b) => Bin { comm: false, lane: false, mem: 8, imm: true },
        (1, 3, 0x08 | 0x09) => Un { lane: true, mem: 16, imm: true },
        (1, 1, 0x71..=0x73) => ShiftImm,
        (1, 3, 0x19 | 0x39) => ExtractLane,
        (1, 3, 0x00 | 0x01) => PermQ,
        (1, 3, 0x18 | 0x38) => InsertLane,
        (1, 3, 0x20) => Insert { mem: 1 },
        (1, 1, 0xc4) => Insert { mem: 2 },
        (1, 3, 0x22) => Insert { mem: 4 },
        (1, 3, 0x14) => Extract { mem: 1 },
        (1, 3, 0x15) => Extract { mem: 2 },
        (1, 3, 0x16) => Extract { mem: 4 },
        // vextractps r/m32, xmm, imm8 (WIG): SSE4.1 extractps.
        (1, 3, 0x17) => Extract { mem: 4 },
        // vpermilps with an immediate: pshufd's dword selection in each lane.
        (1, 3, 0x04) => Un { lane: true, mem: 16, imm: true },
        // vpermilpd imm: each half's two qwords chosen by two immediate bits (`Un` as pshufd)
        (1, 3, 0x05) => Un { lane: true, mem: 16, imm: true },
        // vaddsubpd / vaddsubps (SSE3).
        (1 | 3, 1, 0xd0) => bin(false, true),
        // vcmpps/pd (per lane) and vcmpss/sd with the eight SSE predicates.
        (0 | 1, 1, 0xc2) => Bin { comm: false, lane: true, mem: 16, imm: true },
        (2, 1, 0xc2) => Bin { comm: false, lane: false, mem: 4, imm: true },
        (3, 1, 0xc2) => Bin { comm: false, lane: false, mem: 8, imm: true },
        (1, 3, 0x4a | 0x4b | 0x4c) => BlendV,
        (1, 2, 0x98..=0x9f | 0xa8..=0xaf | 0xb8..=0xbf) => Fma,
        (1, 2, 0x45..=0x47) => ShiftVarQ,
        (1, 2, 0x16 | 0x36) => PermD,
        (1, 2, 0x13) => CvtPh,
        (1, 3, 0x1d) => CvtPs2Ph,
        (1, 2, 0x2c | 0x2d | 0x8c) => MaskLoad,
        (1, 2, 0x2e | 0x2f | 0x8e) => MaskStore,
        (1, 3, 0x06 | 0x46) => Perm2,
        // vmovhlps (register) / vmovlps, vmovlpd xmm, xmm, m64: the low qword replaced.
        (0 | 1, 1, 0x12) => Bin { comm: false, lane: false, mem: 8, imm: false },
        // Shifts by the count in an XMM register's low qword (one count for both lanes).
        (1, 1, 0xd1 | 0xd2 | 0xd3 | 0xe1 | 0xe2 | 0xf1 | 0xf2 | 0xf3) => bin(false, false),
        // vcvtdq2pd xmm, xmm/m64.
        (2, 1, 0xe6) | (0, 1, 0x5a) => CvtPd { narrow: false },
        (1 | 3, 1, 0xe6) | (1, 1, 0x5a) => CvtPd { narrow: true },
        _ => return None,
    })
}

pub(crate) fn decode_mem(code: &[u8], x: u8, b: u8) -> Option<(Mem, usize)> {
    let modrm = *code.first()?;
    let (mode, rm) = (modrm >> 6, modrm & 7);
    let mut len = 1;
    let mut base = Some(b << 3 | rm);
    let mut index = None;
    let mut scale = 0;
    let mut rip = false;
    if rm == 4 {
        let sib = *code.get(1)?;
        len = 2;
        let i = x << 3 | (sib >> 3) & 7;
        index = (i != 4).then_some(i);
        scale = sib >> 6;
        base = Some(b << 3 | sib & 7);
        if mode == 0 && sib & 7 == 5 {
            base = None;
        }
    } else if mode == 0 && rm == 5 {
        base = None;
        rip = true;
    }
    let disp_len = match mode { 1 => 1, 2 => 4, _ if rip || (rm == 4 && base.is_none()) => 4, _ => 0 };
    let disp: i32 = match disp_len {
        1 => *code.get(len)? as i8 as i32,
        4 => i32::from_le_bytes(code.get(len..len + 4)?.try_into().ok()?),
        _ => 0,
    };
    Some((Mem { base, index, scale, disp, rip }, len + disp_len))
}

/// Decode one admitted VEX instruction at the start of `code`.
/// Whether a memory operand of `v` is only read (never written).
pub fn reads_memory_only(v: &Vex) -> bool {
    !matches!(v.k, K::Store { .. } | K::MovFromX | K::Extract { .. } | K::ExtractLane | K::CvtPs2Ph | K::ZeroUpper | K::ShiftImm | K::MaskStore)
}

/// `v` with its memory operand replaced by register `r` (same operation).
pub fn with_register(v: &Vex, r: u8) -> Vex {
    Vex { rm: Rm::Reg(r), ..*v }
}

/// Whether `v`'s memory form requires its operand aligned to its width (else #GP).
pub fn needs_alignment(v: &Vex) -> bool {
    matches!(v.k, K::Mov { aligned: true } | K::Store { aligned: true, .. })
}

pub fn decode(code: &[u8]) -> Option<Vex> {
    decode_with(code, false)
}

/// `decode` that also admits RSP-based operands with an index or a negative displacement: for
/// a caller that checks every execution's address (`below_rsp`) before it runs the lowering.
pub fn decode_checked_at_run(code: &[u8]) -> Option<Vex> {
    decode_with(code, true)
}

/// Whether the memory operand of `v`, with the registers `gpr`, starts within 64 bytes below
/// RSP, where an access of up to 32 bytes could meet the area the lowering keeps RAX and RCX in
/// ([rsp-16, rsp)).
pub fn below_rsp(v: &Vex, gpr: &[u64; 16]) -> bool {
    let Rm::Mem(m) = v.rm else { return false };
    if m.rip {
        return false;
    }
    let base = m.base.map_or(0, |b| gpr[b as usize]);
    let index = m.index.map_or(0, |i| gpr[i as usize] << m.scale);
    let address = base.wrapping_add(index).wrapping_add(m.disp as i64 as u64);
    (address.wrapping_sub(gpr[4]) as i64) < 0 && gpr[4].wrapping_sub(address) <= 64
}

#[cfg(test)]
thread_local! {
    /// A test's (map, opcode) left unlowered on its thread: an instruction the translation shows
    /// (for the tests of that path, now that their instruction is lowered).
    pub(crate) static TEST_UNLOWERED: std::cell::Cell<Option<(u8, u8)>> = const { std::cell::Cell::new(None) };
}

/// The forms added after exp-54, each behind `XCL_WESTMERE_NEW_FORMS` (a comma list of fma, cvt,
/// cmp, perm; unset: all; "none": none), for bisecting a run.
fn new_form_on(v: &Vex) -> bool {
    static ON: std::sync::OnceLock<[bool; 4]> = std::sync::OnceLock::new();
    let on = ON.get_or_init(|| match std::env::var("XCL_WESTMERE_NEW_FORMS") {
        Err(_) => [true; 4],
        Ok(list) => ["fma", "cvt", "cmp", "perm"].map(|f| list.split(',').any(|x| x.trim() == f)),
    });
    let which = match v.k {
        K::Fma if v.w && v.op & 1 == 0 => 0,
        K::CvtPd { .. } if !(v.pp == 2 && v.op == 0xe6 && !v.l) => 1, // VEX.128 vcvtdq2pd was lowered before
        K::CmpQ if v.l => 2,
        K::Broadcast { size: 16 } if v.op == 0x1a => 3,
        K::Un { .. } if v.map == 3 && v.op == 0x05 => 3,
        _ => return true,
    };
    on[which]
}

fn decode_with(code: &[u8], rsp_checked_at_run: bool) -> Option<Vex> {
    if let Some(v) = decode_with_tested(code, rsp_checked_at_run) {
        return new_form_on(&v).then_some(v);
    }
    None
}

fn decode_with_tested(code: &[u8], rsp_checked_at_run: bool) -> Option<Vex> {
    #[cfg(test)]
    if let Some((map, op)) = TEST_UNLOWERED.with(|t| t.get()) {
        if let Some(v) = decode_with_all(code, rsp_checked_at_run) {
            if (v.map, v.op) == (map, op) {
                return None;
            }
        }
    }
    decode_with_all(code, rsp_checked_at_run)
}

fn decode_with_all(code: &[u8], rsp_checked_at_run: bool) -> Option<Vex> {
    let (r, x, b, map, w, vvvv, l, pp, at) = match code {
        [0xc5, p, ..] => ((!p >> 7) & 1, 0, 0, 1, false, (!p >> 3) & 15, p & 4 != 0, p & 3, 2),
        [0xc4, p1, p2, ..] => ((!p1 >> 7) & 1, (!p1 >> 6) & 1, (!p1 >> 5) & 1, p1 & 0x1f, p2 & 0x80 != 0, (!p2 >> 3) & 15, p2 & 4 != 0, p2 & 3, 3),
        _ => return None,
    };
    let op = *code.get(at)?;
    let k = kind(pp, map, op)?;
    if k == K::ZeroUpper {
        // No ModRM; VEX.L set is VZEROALL.
        let v = Vex { len: at + 1, pp, map, op, w, l, reg: 0, vvvv, rm: Rm::Reg(0), imm: None, k };
        return admitted(&v).then_some(v);
    }
    let modrm = *code.get(at + 1)?;
    let reg = r << 3 | (modrm >> 3) & 7;
    let (rm, rm_len) = if modrm >> 6 == 3 {
        (Rm::Reg(b << 3 | modrm & 7), 1)
    } else {
        let (mem, len) = decode_mem(&code[at + 1..], x, b)?;
        // The scratch area is not on the stack, but RSP-relative operands below RSP are still
        // refused: nothing in the stub may depend on memory an exception frame overwrites.
        // [rsp+index*scale+disp] is admitted: the lowering checks index*scale+disp >= 0 first
        // (`check_rsp_index`) and otherwise shows #UD at the guest instruction for the handler.
        if mem.base == Some(4) && mem.index.is_none() && mem.disp < 0 && !rsp_checked_at_run {
            return None;
        }
        (Rm::Mem(mem), len)
    };
    let has_imm = matches!(k, K::Bin { imm: true, .. } | K::CmpQ | K::Un { imm: true, .. } | K::Insert { .. } | K::Extract { .. }
        | K::ShiftImm | K::ExtractLane | K::InsertLane | K::BlendV | K::PermQ | K::CvtPs2Ph | K::Perm2)
        || (map == 1 && op == 0xc5);
    let len = at + 1 + rm_len + usize::from(has_imm);
    let imm = if has_imm { Some(*code.get(len - 1)?) } else { None };
    code.get(..len)?;
    let k = if map == 1 && op == 0xc2 && pp <= 1 && matches!(imm, Some(0x11 | 0x12 | 0x1d | 0x1e)) { K::CmpQ } else { k };
    let v = Vex { len, pp, map, op, w, l, reg, vvvv, rm, imm, k };
    admitted(&v).then_some(v)
}

/// Whether `v` is an FMA form (its stub raises #UD at the guest instruction when MXCSR
/// unmasks an exception).
pub fn is_fma(v: &Vex) -> bool {
    v.k == K::Fma
}

/// Whether `v`'s lowering raises #UD at the guest instruction when MXCSR unmasks an exception
/// (FMA, the quiet ordered compares): a trap stub of it would come back to itself.
pub fn refuses_unmasked(v: &Vex) -> bool {
    matches!(v.k, K::Fma | K::CmpQ | K::CvtPs2Ph) || cvt_gated(v)
}

/// The VEX.256 conversions that run as two SSE2 conversions (`cvt_pd`), except the exact
/// vcvtdq2pd: their stub checks MXCSR's masks first (`masks_gate`).
fn cvt_gated(v: &Vex) -> bool {
    matches!(v.k, K::CvtPd { .. }) && v.l && !(v.pp == 2 && v.op == 0xe6)
}

/// The upper halves (bank entries) a VEX.256 `v` may read: its vvvv and register r/m operands,
/// the ModRM.reg register unless the kind only writes it, and vblendv's fourth register (imm[7:4]).
/// VEX.128 forms read none. Conservative: an operand field a kind does not use counts too.
pub fn upper_reads(v: &Vex) -> u16 {
    if !v.l {
        return 0;
    }
    let mut r = 1u16 << v.vvvv;
    if let Rm::Reg(m) = v.rm {
        r |= 1 << m;
    }
    let writes_reg_only = matches!(v.k, K::Mov { .. } | K::Bin { .. } | K::Un { .. } | K::Broadcast { .. } | K::PermQ | K::PermD | K::Perm2
        | K::MaskLoad | K::InsertLane | K::Widen { .. } | K::ShiftVarQ | K::CvtPh | K::BlendV | K::CvtPd { .. });
    if !writes_reg_only {
        r |= 1 << v.reg;
    }
    if v.k == K::BlendV {
        r |= 1 << (v.imm.unwrap_or(0) >> 4);
    }
    r
}

/// Whether `v` writes RSP (a GPR destination), which a hot-region stub may not do.
pub fn writes_rsp(v: &Vex) -> bool {
    match v.k {
        K::GprDst { .. } => v.reg == 4,
        K::MovFromX | K::Extract { .. } => v.rm == Rm::Reg(4),
        _ => false,
    }
}

/// Encodings the lowering covers exactly (others raise #UD or need more than SSE4.2 here).
fn admitted(v: &Vex) -> bool {
    let memory = matches!(v.rm, Rm::Mem(_));
    let unary = matches!(v.k, K::Un { .. } | K::Mov { .. } | K::MovQ | K::Store { .. } | K::Cmp { .. } | K::Test
        | K::GprDst { .. } | K::MovToX | K::MovFromX | K::Broadcast { .. } | K::ZeroUpper | K::Widen { .. } | K::Extract { .. } | K::TestFp { .. } | K::ExtractLane | K::PermQ | K::CvtPh | K::CvtPs2Ph | K::CvtPd { .. });
    let store_merge = matches!(v.k, K::Store { mem: 4 | 8, .. }) && !memory;
    if unary && !store_merge && v.vvvv != 0 && !matches!(v.k, K::MovScalar { .. }) {
        return false;
    }
    // VEX.W selects the quadword vpinsrq/vpextrq; it is refused for the other forms of maps 2
    // and 3, and for the byte and word forms (W1 there is not the form the lowering emits).
    let quad = v.map == 3 && matches!(v.op, 0x16 | 0x22);
    // W1 FMA: the double forms (`fma_sd`, `fma_double`).
    let fma_sd = v.k == K::Fma;
    // vpmaskmovq: W1 (vmaskmovps/pd are W0 only)
    let mask_q = matches!(v.k, K::MaskLoad | K::MaskStore) && v.op >= 0x8c;
    if v.map != 1 && v.w && !quad && v.k != K::PermQ && !fma_sd && v.k != K::ShiftVarQ && !mask_q {
        return false;
    }
    if v.w && matches!(v.k, K::Insert { mem: 2 }) {
        return false;
    }
    // SSE has the first eight compare predicates only; 0F 12 with pp 66 has no register form.
    if v.map == 1 && v.op == 0xc2 && v.k != K::CmpQ && v.imm.map_or(true, |i| i >= 8) {
        return false;
    }
    if v.map == 1 && v.op == 0x12 && v.pp == 1 && !memory {
        return false;
    }
    match v.k {
        K::Bin { lane, .. } | K::Un { lane, .. } => !v.l || lane || count_shift(v),
        // vmovss/vmovsd loads have no vvvv operand (reserved 1111).
        K::MovScalar { .. } => !v.l && (!memory || v.vvvv == 0),
        K::Scalar { .. } | K::MovQ | K::Cmp { .. } | K::CvtSi | K::MovToX | K::MovFromX => !v.l,
        // VEX.256 aligned memory forms check 32-byte alignment (check_32_aligned).
        K::Mov { .. } => true,
        K::Store { mem, .. } if v.map == 1 && matches!(v.op, 0x2b | 0xe7) => mem == 16 && memory,
        K::Store { mem, .. } => if mem == 16 { true } else { !v.l && (memory || mem != 8) },
        // vmovmskps / vmovmskpd also as VEX.256 (`movmsk256`).
        K::GprDst { reg_only, .. } => (!v.l || (v.map == 1 && v.op == 0x50)) && (!reg_only || !memory),
        K::Test => true,
        K::ZeroUpper => !v.l && v.vvvv == 0,
        K::Widen { .. } => true,
        K::Insert { .. } | K::Extract { .. } => !v.l,
        K::TestFp { .. } => true,
        // Register form only; the operations SSE2 defines for each opcode; lane-local.
        K::ShiftImm => !memory && match v.op { 0x71 | 0x72 => matches!(v.reg, 2 | 4 | 6), _ => matches!(v.reg, 2 | 3 | 6 | 7) },
        K::ExtractLane | K::InsertLane => v.l,
        // Defined for VEX.256 with W1 only.
        K::PermQ => v.l && v.w,
        K::BlendV => true,
        // VEX.256 packed forms run each 128-bit half alike; the scalar forms are VEX.128 here.
        // W1: the scalar double forms VEX.128, the packed ones either (`fma_double`).
        K::Fma => if v.w { !v.l || v.op & 1 == 0 } else { !v.l || v.op & 1 == 0 },
        // W1: vpsrlvq / vpsllvq (vpsravq is AVX-512 only); W0: vpsrlvd / vpsravd / vpsllvd.
        K::ShiftVarQ => !v.w || v.op != 0x46,
        // Defined for VEX.256 only (W1 is refused above).
        K::PermD => v.l,
        K::CvtPh => true,
        K::CvtPd { .. } => true,
        K::CmpQ => true,
        // imm[7:3] reserved (refused)
        K::CvtPs2Ph => v.imm.is_some_and(|i| i < 8),
        // memory forms only (the register forms are #UD)
        K::MaskLoad | K::MaskStore => memory,
        // VEX.256 only
        K::Perm2 => v.l,
        K::Broadcast { size } => match size {
            16 => v.l && memory,
            8 => v.l,
            _ => true,
        },
    }
}

/// vpsrlw/d/q, vpsraw/d, vpsllw/d/q ymm, ymm, xmm/m128 (VEX.256): both halves shifted by the
/// count in the low qword of the XMM operand (16 bytes read from memory, not 32).
fn count_shift(v: &Vex) -> bool {
    v.l && v.map == 1 && v.pp == 1 && matches!(v.op, 0xd1 | 0xd2 | 0xd3 | 0xe1 | 0xe2 | 0xf1 | 0xf2 | 0xf3)
}

/// vcvtps2ph xmm/m64, xmm, imm (VEX.128) or xmm/m128, ymm, imm (VEX.256, the upper floats from
/// the bank): each float to binary16 exactly as the SDM has it, with MXCSR's flags. A memory
/// destination is stored last, with the guest's RCX and MXCSR (a fault there is shown with the
/// guest's state; the flags are set after it). Per element (a = |x| bits):
/// - NaN: quieted, the top ten mantissa bits kept (0x7e00 | m>>13), IE for an SNaN;
/// - infinity, zero: 0x7c00, 0; a float denormal: zero under DAZ, else DE, UE, PE and the
///   smallest subnormal or zero by direction;
/// - |x| >= 2^16 (e > 15): OE, PE and infinity or 0x7bff by mode and sign;
/// - 2^-14 <= |x| < 2^16: (a - (112 << 23) + r) >> 13 with r = 0xfff + lsb (nearest), 0
///   (toward zero) or 0x1fff (away: up for +, down for -); a carry into 0x7c00 is OE; PE when
///   the low 13 bits are not zero;
/// - |x| < 2^-14: |x| * 2^24 (exact) to an integer by the mode (cvtps2dq under a temporary
///   RC, cvttps2dq toward zero), UE and PE when not exact (tininess before rounding);
/// then the sign, the words packed (a register destination's upper qword zero for VEX.128, all
/// of its upper 128 bits zero). FTZ does not apply. MXCSR
/// gets the guest's value OR the flags. With an exception unmasked, or imm[2] set and RC not
/// nearest, it does not run: #UD at the guest instruction (the emulator).
fn cvtps2ph(a: &mut Asm, v: &Vex, free: &[u8]) -> Option<()> {
    let imm = v.imm?;
    let src = v.reg;
    // 0 nearest, 1 down, 2 up, 3 toward zero
    let mode = if imm & 4 != 0 { 0 } else { imm & 3 };
    let r: [u8; 10] = free.get(..10)?.try_into().ok()?;
    let [x, _, _, h, f, _, t, u, _, k] = r;
    let op = |a: &mut Asm, o: u8, d: u8, s: u8| a.sse(Some(0x66), false, 1, o, d, Op::X(s), None);
    let (pand, pandn, por, pxor, paddd, psubd, pcmpeqd, pcmpgtd) = (0xdb, 0xdf, 0xeb, 0xef, 0xfe, 0xfa, 0x76, 0x66);
    let shift = |a: &mut Asm, ext: u8, x: u8, n: u8| a.sse(Some(0x66), false, 1, 0x72, ext, Op::X(x), Some(n));
    // x := [v, v, v, v] through RCX (its guest value at [rsp-16]; flags kept)
    let bconst = |a: &mut Asm, x: u8, value: u32| -> Option<()> {
        let q = u64::from(value) | u64::from(value) << 32;
        a.raw(&[&[0x48, 0xb9][..], &q.to_le_bytes()].concat()); // mov rcx, imm64
        a.sse(Some(0x66), true, 1, 0x6e, x, Op::G(1), None)?; // movq x, rcx
        a.sse(Some(0x66), false, 1, 0x70, x, Op::X(x), Some(0x44)) // pshufd: both qwords
    };
    let slot = |a: &mut Asm, x: u8, store: bool, disp: u8| {
        let mut bytes = vec![0x66];
        if x >= 8 {
            bytes.push(0x44);
        }
        bytes.extend_from_slice(&[0x0f, if store { 0x7e } else { 0x6e }, 0x44 | (x & 7) << 3, 0x24, disp]);
        a.raw(&bytes); // movd x, [rsp+disp8] / movd [rsp+disp8], x
    };
    a.spill(&r);
    a.raw(&[0x48, 0x89, 0x4c, 0x24, 0xf0]); // mov [rsp-16], rcx
    a.raw(&[0x0f, 0xae, 0x5c, 0x24, 0xe8]); // stmxcsr [rsp-24]
    // Gate: every exception masked (and RC nearest when imm[2] picks MXCSR's rounding).
    slot(a, t, false, 0xe8);
    bconst(a, k, if imm & 4 != 0 { 0x7f80 } else { 0x1f80 })?;
    op(a, pand, t, k)?;
    bconst(a, k, 0x1f80)?;
    op(a, pcmpeqd, t, k)?;
    // lanes 1-3 of t are zero against 0x1f80: ECX is 0 or 1
    a.sse(None, false, 1, 0x50, 1, Op::X(t), None)?; // movmskps ecx, t
    a.raw(&[0x8d, 0x49, 0xff]); // lea ecx, [rcx-1]: 0 when it goes on (flags kept)
    a.raw(&[0xe3, 0x07]); // jrcxz past the #UD
    a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
    let ud = a.code.len();
    a.raw(&[0x0f, 0x0b]); // ud2: shown at the guest instruction
    a.faults.push((ud, a.spilled.clone()));
    let pack = |a: &mut Asm| -> Option<()> {
        op(a, pxor, k, k)?;
        a.sse(Some(0x66), false, 2, 0x2b, h, Op::X(k), None) // packusdw h, k: four words, the upper qword zero
    };
    // movq [rsp-40], x / movq x, [rsp-40]
    let stash = |a: &mut Asm, x: u8, store: bool| {
        let mut bytes = vec![if store { 0x66 } else { 0xf3 }];
        if x >= 8 {
            bytes.push(0x44);
        }
        bytes.extend_from_slice(&[0x0f, if store { 0xd6 } else { 0x7e }, 0x44 | (x & 7) << 3, 0x24, 0xd8]);
        a.raw(&bytes);
    };
    op(a, pxor, f, f)?;
    a.movaps(x, src)?;
    cvtps2ph_half(a, r, mode)?;
    pack(a)?;
    if v.l {
        // the low four words aside (the destination register: the upper floats come from the
        // bank, so `src` is not read again), then the upper four floats
        match v.rm {
            Rm::Reg(d) => a.movaps(d, h)?,
            Rm::Mem(_) => stash(a, h, true),
        }
        a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
        a.enter();
        a.bank_load(x, src);
        a.leave();
        cvtps2ph_half(a, r, mode)?;
        pack(a)?;
        match v.rm {
            Rm::Reg(d) => {
                a.sse(None, false, 1, 0x16, d, Op::X(h), None)?; // movlhps d, h
                a.movaps(h, d)?;
            }
            Rm::Mem(_) => {
                stash(a, x, false);
                a.sse(None, false, 1, 0x16, x, Op::X(h), None)?; // movlhps x, h
                a.movaps(h, x)?;
            }
        }
    }
    // [rsp-32] := the guest's MXCSR | the flags of every element
    a.sse(Some(0x66), false, 1, 0x70, u, Op::X(f), Some(0x4e))?;
    op(a, por, f, u)?;
    a.sse(Some(0x66), false, 1, 0x70, u, Op::X(f), Some(0xb1))?;
    op(a, por, f, u)?;
    slot(a, u, false, 0xe8);
    op(a, por, u, f)?;
    slot(a, u, true, 0xe0);
    // the guest's MXCSR and RCX back while the result is stored (a fault there is shown at the
    // guest instruction with its state), then the flags
    a.raw(&[0x0f, 0xae, 0x54, 0x24, 0xe8]); // ldmxcsr [rsp-24]
    a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
    match v.rm {
        Rm::Reg(d) => a.movaps(d, h)?,
        Rm::Mem(_) if v.l => a.sse(Some(0xf3), false, 1, 0x7f, h, Op::M(0), None)?, // movdqu m128, h
        Rm::Mem(_) => a.sse(Some(0x66), false, 1, 0xd6, h, Op::M(0), None)?, // movq m64, h
    }
    a.raw(&[0x0f, 0xae, 0x54, 0x24, 0xe0]); // ldmxcsr [rsp-32]
    a.enter();
    if let Rm::Reg(d) = v.rm {
        a.bank_zero(d);
    }
    a.unspill();
    a.leave();
    Some(())
}

/// One half of `cvtps2ph`: the four floats in `x` (r[0]) to binary16 dwords (sign included) in
/// h (r[3]), their flags ORed into f (r[4]); RCX holds constants after it (the guest's at
/// [rsp-16]), MXCSR may hold a temporary rounding mode (the guest's at [rsp-24]).
fn cvtps2ph_half(a: &mut Asm, r: [u8; 10], mode: u8) -> Option<()> {
    let [x, av, w, h, f, c, t, u, vv, k] = r;
    let op = |a: &mut Asm, o: u8, d: u8, s: u8| a.sse(Some(0x66), false, 1, o, d, Op::X(s), None);
    let (pand, pandn, por, pxor, paddd, psubd, pcmpeqd, pcmpgtd) = (0xdb, 0xdf, 0xeb, 0xef, 0xfe, 0xfa, 0x76, 0x66);
    let shift = |a: &mut Asm, ext: u8, x: u8, n: u8| a.sse(Some(0x66), false, 1, 0x72, ext, Op::X(x), Some(n));
    // x := [v, v, v, v] through RCX (its guest value at [rsp-16]; flags kept)
    let bconst = |a: &mut Asm, x: u8, value: u32| -> Option<()> {
        let q = u64::from(value) | u64::from(value) << 32;
        a.raw(&[&[0x48, 0xb9][..], &q.to_le_bytes()].concat()); // mov rcx, imm64
        a.sse(Some(0x66), true, 1, 0x6e, x, Op::G(1), None)?; // movq x, rcx
        a.sse(Some(0x66), false, 1, 0x70, x, Op::X(x), Some(0x44)) // pshufd: both qwords
    };
    let slot = |a: &mut Asm, x: u8, store: bool, disp: u8| {
        let mut bytes = vec![0x66];
        if x >= 8 {
            bytes.push(0x44);
        }
        bytes.extend_from_slice(&[0x0f, if store { 0x7e } else { 0x6e }, 0x44 | (x & 7) << 3, 0x24, disp]);
        a.raw(&bytes); // movd x, [rsp+disp8] / movd [rsp+disp8], x
    };
    let away_by_sign = matches!(mode, 1 | 2);
    // av := |x| bits
    a.movaps(av, x)?;
    bconst(a, k, 0x7fff_ffff)?;
    op(a, pand, av, k)?;
    // w := elements rounded away from zero (up for +, down for -); none for nearest/zero
    op(a, pxor, w, w)?;
    if away_by_sign {
        a.movaps(w, x)?;
        shift(a, 4, w, 31)?; // psrad 31: all ones for -
        if mode == 2 {
            op(a, pcmpeqd, t, t)?;
            op(a, pxor, w, t)?; // up: the + elements
        }
    }
    // vv := DAZ (MXCSR bit 6) in every element
    slot(a, vv, false, 0xe8);
    bconst(a, k, 0x40)?;
    op(a, pand, vv, k)?;
    op(a, pcmpeqd, vv, k)?;
    a.sse(Some(0x66), false, 1, 0x70, vv, Op::X(vv), Some(0))?; // pshufd: lane 0 everywhere
    // c := zero; t := den (0 < a < 2^-126); vv := den and not DAZ
    op(a, pxor, c, c)?;
    op(a, pcmpeqd, c, av)?;
    bconst(a, t, 0x0080_0000)?;
    op(a, pcmpgtd, t, av)?;
    op(a, pandn, c, t)?; // c := den
    op(a, pandn, vv, c)?; // vv := den & !daz
    // h := den's value (1 when rounded away, else 0); f := its flags PE | UE | DE
    a.movaps(h, w)?;
    bconst(a, k, 1)?;
    op(a, pand, h, k)?;
    op(a, pand, h, vv)?;
    a.movaps(t, vv)?;
    bconst(a, k, 0x32)?;
    op(a, pand, t, k)?;
    op(a, por, f, t)?;
    // NaN (a > 0x7f800000): 0x7e00 | (a >> 13 & 0x3ff); IE when the quiet bit is clear
    bconst(a, c, 0x7f80_0000)?;
    a.movaps(t, av)?;
    op(a, pcmpgtd, t, c)?;
    a.movaps(u, av)?;
    shift(a, 2, u, 13)?;
    bconst(a, k, 0x3ff)?;
    op(a, pand, u, k)?;
    bconst(a, k, 0x7e00)?;
    op(a, por, u, k)?;
    op(a, pand, u, t)?;
    op(a, por, h, u)?;
    a.movaps(u, av)?;
    bconst(a, k, 0x0040_0000)?;
    op(a, pand, u, k)?;
    op(a, pxor, k, k)?;
    op(a, pcmpeqd, u, k)?;
    op(a, pand, u, t)?;
    bconst(a, k, 1)?;
    op(a, pand, u, k)?;
    op(a, por, f, u)?;
    // infinity (a == 0x7f800000): 0x7c00
    a.movaps(t, av)?;
    op(a, pcmpeqd, t, c)?;
    bconst(a, k, 0x7c00)?;
    op(a, pand, t, k)?;
    op(a, por, h, t)?;
    // overflow (0x47800000 <= a < 0x7f800000): infinity when rounded up in magnitude (nearest,
    // away) else 0x7bff; OE | PE
    a.movaps(t, av)?;
    bconst(a, k, 0x477f_ffff)?;
    op(a, pcmpgtd, t, k)?;
    a.movaps(u, c)?;
    op(a, pcmpgtd, u, av)?;
    op(a, pand, t, u)?;
    match mode {
        0 => bconst(a, u, 0x7c00)?,
        3 => bconst(a, u, 0x7bff)?,
        _ => {
            a.movaps(u, w)?;
            bconst(a, k, 1)?;
            op(a, pand, u, k)?;
            bconst(a, k, 0x7bff)?;
            op(a, paddd, u, k)?;
        }
    }
    op(a, pand, u, t)?;
    op(a, por, h, u)?;
    bconst(a, u, 0x28)?;
    op(a, pand, u, t)?;
    op(a, por, f, u)?;
    // normal half (0x38800000 <= a < 0x47800000)
    a.movaps(t, av)?;
    bconst(a, k, 0x387f_ffff)?;
    op(a, pcmpgtd, t, k)?;
    bconst(a, u, 0x4780_0000)?;
    op(a, pcmpgtd, u, av)?;
    op(a, pand, t, u)?;
    a.movaps(u, av)?;
    bconst(a, k, 0x3800_0000)?;
    op(a, psubd, u, k)?;
    match mode {
        0 => {
            a.movaps(c, av)?;
            shift(a, 2, c, 13)?;
            bconst(a, k, 1)?;
            op(a, pand, c, k)?;
            bconst(a, k, 0xfff)?;
            op(a, paddd, c, k)?;
            op(a, paddd, u, c)?;
        }
        3 => {}
        _ => {
            a.movaps(c, w)?;
            bconst(a, k, 0x1fff)?;
            op(a, pand, c, k)?;
            op(a, paddd, u, c)?;
        }
    }
    shift(a, 2, u, 13)?;
    // rounded into 0x7c00: OE | PE
    a.movaps(c, u)?;
    bconst(a, k, 0x7c00)?;
    op(a, pcmpeqd, c, k)?;
    op(a, pand, c, t)?;
    bconst(a, k, 0x28)?;
    op(a, pand, c, k)?;
    op(a, por, f, c)?;
    op(a, pand, u, t)?;
    op(a, por, h, u)?;
    // inexact: PE
    a.movaps(c, av)?;
    bconst(a, k, 0x1fff)?;
    op(a, pand, c, k)?;
    op(a, pxor, k, k)?;
    op(a, pcmpeqd, c, k)?;
    op(a, pandn, c, t)?;
    bconst(a, k, 0x20)?;
    op(a, pand, c, k)?;
    op(a, por, f, c)?;
    // half subnormal (2^-126 <= |x| < 2^-14): |x| * 2^24 to an integer by the mode
    a.movaps(t, av)?;
    bconst(a, k, 0x007f_ffff)?;
    op(a, pcmpgtd, t, k)?;
    bconst(a, u, 0x3880_0000)?;
    op(a, pcmpgtd, u, av)?;
    op(a, pand, t, u)?;
    a.movaps(u, av)?;
    bconst(a, k, 0x4b80_0000)?; // 2^24
    a.sse(None, false, 1, 0x59, u, Op::X(k), None)?; // mulps
    if mode != 3 {
        // [rsp-32] := the guest's MXCSR with RC nearest (mode 0) or up (away), for cvtps2dq
        slot(a, av, false, 0xe8);
        bconst(a, k, !0x6000)?;
        op(a, pand, av, k)?;
        if mode != 0 {
            bconst(a, k, 0x4000)?;
            op(a, por, av, k)?;
        }
        slot(a, av, true, 0xe0);
        a.raw(&[0x0f, 0xae, 0x54, 0x24, 0xe0]); // ldmxcsr [rsp-32]
        a.sse(Some(0x66), false, 1, 0x5b, av, Op::X(u), None)?; // cvtps2dq av, u
    }
    a.sse(Some(0xf3), false, 1, 0x5b, c, Op::X(u), None)?; // cvttps2dq c, u
    match mode {
        0 => {}
        3 => a.movaps(av, c)?,
        _ => {
            op(a, pand, av, w)?;
            a.movaps(k, w)?;
            op(a, pandn, k, c)?;
            op(a, por, av, k)?;
        }
    }
    op(a, pand, av, t)?;
    op(a, por, h, av)?;
    // not exact: PE | UE
    a.sse(None, false, 1, 0x5b, vv, Op::X(c), None)?; // cvtdq2ps vv, c
    a.sse(None, false, 1, 0xc2, vv, Op::X(u), Some(4))?; // cmpneqps vv, u
    op(a, pand, vv, t)?;
    bconst(a, k, 0x30)?;
    op(a, pand, vv, k)?;
    op(a, por, f, vv)?;
    // the sign
    a.movaps(u, x)?;
    shift(a, 2, u, 16)?;
    bconst(a, k, 0x8000)?;
    op(a, pand, u, k)?;
    op(a, por, h, u)?;
    Some(())
}

/// Lowered code for one instruction: bytes, instruction boundaries, and the offsets of its
/// guest memory accesses with the scratch registers to put back there (`(xmm, slot)`).
pub struct Lowered {
    pub code: Vec<u8>,
    pub boundaries: Vec<usize>,
    pub faults: Vec<(usize, Vec<(u8, u8)>)>,
    /// Upper-YMM bank entries the instruction leaves zero (VEX.128 writes, vzeroupper).
    pub zeroed: u16,
    /// Bank entries it writes with a value (VEX.256 writes).
    pub stored: u16,
    /// Points (offsets in `code`) where a fault must not resume in the translation.
    pub stay_out: Vec<usize>,
}

/// The known-zero mask after an instruction: what it zeroed added, what it stored taken out.
pub fn known_after(known: u16, l: &Lowered) -> u16 {
    (known | l.zeroed) & !l.stored
}

#[derive(Clone, Copy)]
enum Op {
    X(u8),
    /// The instruction's memory operand, displaced by the given bytes.
    M(i32),
    G(u8),
    /// [rax + disp32]: the TLS block while `enter`ed (the bank, the scratch area).
    R(i32),
}

struct Asm<'a> {
    code: Vec<u8>,
    boundaries: Vec<usize>,
    faults: Vec<(usize, Vec<(u8, u8)>)>,
    /// (field offset, absolute target) of RIP-relative operands, resolved per instruction.
    at: usize,
    guest_next: usize,
    mem: Option<Mem>,
    env: &'a Env,
    spilled: Vec<(u8, u8)>,
    /// Bank entries whose upper halves are zero before this instruction on every path the
    /// translation reaches it by (`lower_with`): a VEX.128 write of one stores no zeros.
    known: u16,
    zeroed: u16,
    stored: u16,
    /// (start, end) of the last `enter`: one followed by `leave` with nothing between is taken out.
    entered: Option<(usize, usize)>,
    /// Where the last `leave` put the guest's RAX back: an `enter` right after takes it out.
    left: Option<usize>,
    /// XMM registers whose values no path reads after this instruction (`lower_dead`): scratch
    /// use needs no save.
    dead: u16,
    /// MXCSR's exception masks are known all set before this instruction (`lower_facts`): its
    /// "masks set" check can go.
    masked: bool,
    /// The #UD points of "masks set" checks: emulated there, the guest does not come back into
    /// the translation (what follows may count on the masks).
    stay_out: Vec<usize>,
}

impl Asm<'_> {
    /// One SSE instruction: `[prefix] [REX] 0F [38|3A] op modrm ... [imm]`.
    fn sse(&mut self, prefix: Option<u8>, w: bool, map: u8, op: u8, reg: u8, rm: Op, imm: Option<u8>) -> Option<()> {
        let start = self.code.len();
        self.boundaries.push(start);
        if let Some(p) = prefix {
            self.code.push(p);
        }
        let (mut tail, xb, rip) = match rm {
            Op::X(r) | Op::G(r) => (vec![0xc0 | (reg & 7) << 3 | (r & 7)], r >> 3, None),
            Op::M(add) => self.memory_operand(reg, add)?,
            Op::R(disp) => ([&[0x80 | (reg & 7) << 3][..], &disp.to_le_bytes()].concat(), 0, None),
        };
        let rex = 0x40 | u8::from(w) << 3 | (reg >> 3) << 2 | xb;
        if rex != 0x40 {
            self.code.push(rex);
        }
        self.code.push(0x0f);
        match map {
            2 => self.code.push(0x38),
            3 => self.code.push(0x3a),
            _ => {}
        }
        self.code.push(op);
        let field = self.code.len() + 1;
        self.code.append(&mut tail);
        if let Some(i) = imm {
            self.code.push(i);
        }
        if let Some(target) = rip {
            let end = self.at as i64 + self.code.len() as i64;
            let d = i32::try_from(target - end).ok()?;
            self.code[field..field + 4].copy_from_slice(&d.to_le_bytes());
        }
        if matches!(rm, Op::M(_)) {
            self.faults.push((start, self.spilled.clone()));
        }
        Some(())
    }

    /// ModRM (and SIB, displacement) for the guest's memory operand displaced by `add`, with the
    /// REX.X/REX.B bits and, for a RIP-relative operand, its target (the displacement field is
    /// the first four bytes after ModRM, fixed up once the instruction's end is known).
    fn memory_operand(&self, reg: u8, add: i32) -> Option<(Vec<u8>, u8, Option<i64>)> {
        let m = self.mem?;
        let disp = m.disp.checked_add(add)?;
        if m.rip {
            let target = (self.guest_next as i64).checked_add(disp as i64)?;
            return Some((vec![0x05 | (reg & 7) << 3, 0, 0, 0, 0], 0, Some(target)));
        }
        let mut t = Vec::with_capacity(7);
        let (x, b);
        match m.base {
            None => {
                let index = m.index.unwrap_or(4);
                x = index >> 3;
                b = 0;
                t.push(0x04 | (reg & 7) << 3);
                t.push(m.scale << 6 | (index & 7) << 3 | 5);
                t.extend_from_slice(&disp.to_le_bytes());
            }
            Some(base) => {
                let mode = if disp == 0 && base & 7 != 5 { 0 } else if i8::try_from(disp).is_ok() { 1 } else { 2 };
                b = base >> 3;
                if m.index.is_some() || base & 7 == 4 {
                    let index = m.index.unwrap_or(4);
                    x = index >> 3;
                    t.push(mode << 6 | (reg & 7) << 3 | 4);
                    t.push(m.scale << 6 | (index & 7) << 3 | base & 7);
                } else {
                    x = 0;
                    t.push(mode << 6 | (reg & 7) << 3 | base & 7);
                }
                match mode {
                    1 => t.push(disp as i8 as u8),
                    2 => t.extend_from_slice(&disp.to_le_bytes()),
                    _ => {}
                }
            }
        }
        Some((t, x << 1 | b, None))
    }

    /// lea rcx, [guest operand] (no memory access, flags kept).
    fn lea_rcx(&mut self) -> Option<()> {
        let (mut tail, xb, rip) = self.memory_operand(1, 0)?;
        self.boundaries.push(self.code.len());
        self.code.extend_from_slice(&[0x48 | xb, 0x8d]);
        let field = self.code.len() + 1;
        self.code.append(&mut tail);
        if let Some(target) = rip {
            let end = self.at as i64 + self.code.len() as i64;
            let d = i32::try_from(target - end).ok()?;
            self.code[field..field + 4].copy_from_slice(&d.to_le_bytes());
        }
        Some(())
    }

    /// For a VEX.256 aligned access: #GP, as the instruction raises it, when the guest operand
    /// is not 32-byte aligned. The 16-byte halves check bit 3..0 themselves (movaps/movntps);
    /// bit 4 here, without touching flags: RCX borrowed at [rsp-16], `s` (spilled) gets the
    /// address's bit 4 as a sign for movmskpd; when set, RCX is restored and movaps from the
    /// operand + 8 (misaligned) faults at an exact-state point before anything is written.
    fn check_32_aligned(&mut self, s: u8) -> Option<()> {
        self.raw(&[0x48, 0x89, 0x4c, 0x24, 0xf0]); // mov [rsp-16], rcx
        self.lea_rcx()?;
        self.sse(Some(0x66), true, 1, 0x6e, s, Op::G(1), None)?; // movq s, rcx
        self.sse(Some(0x66), false, 1, 0x73, 6, Op::X(s), Some(59))?; // psllq s, 59: bit 4 to the sign
        self.sse(Some(0x66), false, 1, 0x50, 1, Op::X(s), None)?; // movmskpd ecx, s
        let jump = self.code.len();
        self.raw(&[0xe3, 0x00]); // jrcxz past the fault
        self.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
        self.sse(None, false, 1, 0x28, s, Op::M(8), None)?; // movaps s, [operand + 8]: #GP
        let skip = u8::try_from(self.code.len() - (jump + 2)).ok()?;
        self.code[jump + 1] = skip;
        self.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
        Some(())
    }

    /// For [rsp + index*scale + disp]: the operand lies at or above RSP exactly when
    /// index*scale + disp >= 0. Otherwise ud2 at an exact-state point: the handler emulates the
    /// guest instruction from its original bytes. Flags are kept (lea, movq, movmskpd, jrcxz);
    /// `s` is spilled and put back here.
    fn check_rsp_index(&mut self, s: u8) -> Option<()> {
        let m = self.mem?;
        let index = m.index?;
        self.spill(&[s]);
        self.raw(&[0x48, 0x89, 0x4c, 0x24, 0xf0]); // mov [rsp-16], rcx
        let mut lea = vec![0x48 | (index >> 3) << 1, 0x8d, 0x0c, m.scale << 6 | (index & 7) << 3 | 5];
        lea.extend_from_slice(&m.disp.to_le_bytes());
        self.raw(&lea); // lea rcx, [index*scale + disp]
        self.sse(Some(0x66), true, 1, 0x6e, s, Op::G(1), None)?; // movq s, rcx
        self.sse(Some(0x66), false, 1, 0x50, 1, Op::X(s), None)?; // movmskpd ecx, s: the sign
        self.raw(&[0xe3, 0x07]); // jrcxz past the #UD
        self.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
        let ud = self.code.len();
        self.raw(&[0x0f, 0x0b]); // ud2: shown at the guest instruction
        self.faults.push((ud, self.spilled.clone()));
        self.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
        self.enter();
        self.unspill();
        self.leave();
        Some(())
    }

    /// `body` only when dword `dword` of XMM `mask` has its sign set (scratch `t` gets that dword
    /// in every lane); flags untouched (pshufd, movmskps, jrcxz, mov), and every guest register,
    /// RCX included, holds its value while `body` runs: its memory access may fault.
    fn if_sign(&mut self, mask: u8, dword: u8, t: u8, body: impl FnOnce(&mut Self) -> Option<()>) -> Option<()> {
        self.sse(Some(0x66), false, 1, 0x70, t, Op::X(mask), Some(dword * 0x55))?; // pshufd t, mask
        self.raw(&[0x48, 0x89, 0x4c, 0x24, 0xf0]); // mov [rsp-16], rcx
        self.sse(None, false, 1, 0x50, 1, Op::X(t), None)?; // movmskps ecx, t: 0 or 15
        let skip = self.code.len();
        self.raw(&[0xe3, 0x00]); // jrcxz skip
        self.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
        body(self)?;
        let done = self.code.len();
        self.raw(&[0xeb, 0x00]); // jmp done
        self.code[skip + 1] = u8::try_from(self.code.len() - (skip + 2)).ok()?;
        self.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // skip: mov rcx, [rsp-16]
        self.code[done + 1] = u8::try_from(self.code.len() - (done + 2)).ok()?;
        Some(())
    }

    fn raw(&mut self, bytes: &[u8]) {
        self.boundaries.push(self.code.len());
        self.code.extend_from_slice(bytes);
    }

    /// RAX := this thread's TLS block (the guest's RAX kept at [rsp-8]).
    fn enter(&mut self) {
        // right after a `leave` (nothing between): RAX still addresses the block and the guest's
        // RAX is still at [rsp-8]; the leave goes instead
        if let Some(left) = self.left.take() {
            if self.code.len() == left + 5 && self.faults.iter().all(|(p, _)| *p < left) {
                self.code.truncate(left);
                self.boundaries.retain(|&b| b < left);
                return;
            }
        }
        let start = self.code.len();
        self.raw(&[0x48, 0x89, 0x44, 0x24, 0xf8]); // mov [rsp-8], rax
        self.block_address();
        self.entered = Some((start, self.code.len()));
    }

    /// RAX := ThreadLocalStoragePointer[_tls_index] (flags kept; RCX borrowed at [rsp-16]).
    fn block_address(&mut self) {
        if let Some(offset) = self.env.teb {
            self.raw(&[&[0x65, 0x48, 0x8b, 0x04, 0x25][..], &offset.to_le_bytes()].concat()); // mov rax, gs:[offset]
            return;
        }
        self.raw(&[0x48, 0x89, 0x4c, 0x24, 0xf0]); // mov [rsp-16], rcx
        self.raw(&[&[0xa1][..], &(self.env.tls_index_ptr as u64).to_le_bytes()].concat()); // mov eax, [moffs64]
        self.raw(&[0x65, 0x48, 0x8b, 0x0c, 0x25, 0x58, 0, 0, 0]); // mov rcx, gs:[0x58]
        self.raw(&[0x48, 0x8b, 0x04, 0xc1]); // mov rax, [rcx+rax*8]
        self.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
    }

    fn leave(&mut self) {
        // `enter` and `leave` with nothing between (a bank zero the known mask spared): neither
        if let Some((start, end)) = self.entered.take() {
            if self.code.len() == end && self.faults.iter().all(|(p, _)| *p < start) {
                self.code.truncate(start);
                self.boundaries.retain(|&b| b < start);
                return;
            }
        }
        self.left = Some(self.code.len());
        self.raw(&[0x48, 0x8b, 0x44, 0x24, 0xf8]); // mov rax, [rsp-8]
    }

    /// movdqu between XMM `x` and [rax + offset] (`store`: to memory).
    fn block(&mut self, x: u8, offset: i32, store: bool) {
        let mut bytes = vec![0xf3];
        if x >= 8 {
            bytes.push(0x44);
        }
        bytes.extend_from_slice(&[0x0f, if store { 0x7f } else { 0x6f }, 0x80 | (x & 7) << 3]);
        bytes.extend_from_slice(&offset.to_le_bytes());
        self.raw(&bytes);
    }

    fn bank_load(&mut self, x: u8, entry: u8) {
        self.block(x, self.env.bank + 16 * entry as i32, false);
    }

    fn bank_store(&mut self, entry: u8, x: u8) {
        self.stored |= 1 << entry;
        self.zeroed &= !(1 << entry);
        self.block(x, self.env.bank + 16 * entry as i32, true);
    }

    fn bank_zero(&mut self, entry: u8) {
        self.zeroed |= 1 << entry;
        self.stored &= !(1 << entry);
        if self.known & 1 << entry != 0 {
            return;
        }
        for half in 0..2 {
            let offset = self.env.bank + 16 * entry as i32 + 8 * half;
            self.raw(&[&[0x48, 0xc7, 0x80][..], &offset.to_le_bytes(), &[0, 0, 0, 0]].concat()); // mov qword [rax+o], 0
        }
    }

    /// Save scratch registers (RAX borrowed and given back).
    fn spill(&mut self, scratch: &[u8]) {
        if scratch.is_empty() {
            return;
        }
        if scratch.iter().all(|&x| self.dead & 1 << x != 0) {
            return;
        }
        self.enter();
        for (slot, &x) in scratch.iter().enumerate() {
            if self.dead & 1 << x != 0 {
                continue;
            }
            self.block(x, self.env.scratch + 16 * slot as i32, true);
            self.spilled.push((x, slot as u8));
        }
        self.leave();
    }

    /// With RAX at the block: save more scratch registers, in slots from `first` on.
    fn spill_more(&mut self, scratch: &[u8], first: usize) {
        for (k, &x) in scratch.iter().enumerate() {
            if self.dead & 1 << x != 0 {
                continue;
            }
            let slot = first + k;
            self.block(x, self.env.scratch + 16 * slot as i32, true);
            self.spilled.push((x, slot as u8));
        }
    }

    /// With RAX at the block: put the scratch registers back.
    fn unspill(&mut self) {
        for (x, slot) in std::mem::take(&mut self.spilled) {
            self.block(x, self.env.scratch + 16 * slot as i32, false);
        }
    }

    fn movaps(&mut self, dst: u8, src: u8) -> Option<()> {
        if dst != src {
            self.sse(None, false, 1, 0x28, dst, Op::X(src), None)?;
        }
        Some(())
    }

    /// Load `bytes` from the memory operand (+add) into XMM `x`, zero-extended.
    fn load(&mut self, x: u8, bytes: u8, add: i32) -> Option<()> {
        match bytes {
            4 => self.sse(Some(0xf3), false, 1, 0x10, x, Op::M(add), None),
            8 => self.sse(Some(0xf3), false, 1, 0x7e, x, Op::M(add), None),
            16 => self.sse(Some(0xf3), false, 1, 0x6f, x, Op::M(add), None),
            _ => None,
        }
    }
}

fn prefix(pp: u8) -> Option<u8> {
    [None, Some(0x66), Some(0xf3), Some(0xf2)][pp as usize]
}

/// vptest (`sign: None`) or vtestps/vtestpd (`Some(double)`: the sign bits only) of dst against
/// r/m over 256 bits: ZF = (a & b) == 0, CF = (!a & b) == 0; AF OF PF SF = 0.
fn test256(a: &mut Asm, dst: u8, rm: Option<u8>, free: &[u8], sign: Option<bool>) -> Option<()> {
    let [s0, s1, s2, s3, s4] = [free[0], free[1], free[2], free[3], free[4]];
    let scratch = [s0, s1, s2, s3, s4];
    a.spill(&scratch[..if sign.is_some() { 5 } else { 4 }]);
    let memory = a.mem.is_some();
    let mut b_lo = if memory {
        a.load(s1, 16, 16)?;
        a.load(s3, 16, 0)?;
        s3
    } else {
        rm?
    };
    a.enter();
    a.bank_load(s0, dst);
    if !memory {
        a.bank_load(s1, rm?);
    }
    a.leave();
    if let Some(double) = sign {
        a.sse(Some(0x66), false, 1, 0x76, s4, Op::X(s4), None)?; // pcmpeqd: all ones
        if double {
            a.sse(Some(0x66), false, 1, 0x73, 6, Op::X(s4), Some(63))?; // psllq 63
        } else {
            a.sse(Some(0x66), false, 1, 0x72, 6, Op::X(s4), Some(31))?; // pslld 31
        }
        a.movaps(s3, b_lo)?;
        b_lo = s3;
        a.sse(Some(0x66), false, 1, 0xdb, s3, Op::X(s4), None)?; // pand: b_lo's sign bits
        a.sse(Some(0x66), false, 1, 0xdb, s1, Op::X(s4), None)?; // pand: b_hi's sign bits
    }
    a.movaps(s2, s0)?;
    a.sse(Some(0x66), false, 1, 0xdb, s2, Op::X(s1), None)?; // pand: a_hi & b_hi
    a.sse(Some(0x66), false, 1, 0xdf, s0, Op::X(s1), None)?; // pandn: !a_hi & b_hi
    a.movaps(s1, dst)?;
    a.sse(Some(0x66), false, 1, 0xdf, s1, Op::X(b_lo), None)?; // !a_lo & b_lo
    a.sse(Some(0x66), false, 1, 0xeb, s0, Op::X(s1), None)?; // CF part
    a.movaps(s1, dst)?;
    a.sse(Some(0x66), false, 1, 0xdb, s1, Op::X(b_lo), None)?; // a_lo & b_lo
    a.sse(Some(0x66), false, 1, 0xeb, s2, Op::X(s1), None)?; // ZF part
    a.raw(&[0x48, 0x89, 0x44, 0x24, 0xf8]); // mov [rsp-8], rax
    a.sse(Some(0x66), false, 2, 0x17, s0, Op::X(s0), None)?; // ZF = CF part zero
    a.raw(&[0x0f, 0x94, 0xc0]); // setz al
    a.sse(Some(0x66), false, 2, 0x17, s2, Op::X(s2), None)?;
    a.raw(&[0x0f, 0x94, 0xc4]); // setz ah
    a.raw(&[0xc0, 0xe4, 0x06]); // shl ah, 6
    a.raw(&[0x08, 0xc4]); // or ah, al
    a.raw(&[0x84, 0xc0]); // test al, al: OF = 0
    a.raw(&[0x9e]); // sahf: SF=0 ZF AF=0 PF=0 CF
    a.block_address();
    a.unspill();
    a.leave();
    Some(())
}

/// The memory-direct packed FMA fast path (`fma_half_fast`); `XCL_WESTMERE_FMA_MEM=0` turns it
/// off (the earlier lowering).
fn env_fma_mem_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("XCL_WESTMERE_FMA_MEM").is_ok_and(|v| v == "0"))
}

/// Where a packed FMA half reads an operand's four floats: a register, the instruction's memory
/// operand at an offset, or a bank entry (an upper half, with RAX at the block).
#[derive(Clone, Copy)]
enum Src {
    X(u8),
    M(i32),
    Bank(u8),
}

/// `x` := the two floats of `src` (`high`: elements 2 and 3) as doubles: from memory directly.
fn cvt_pair(a: &mut Asm, x: u8, src: Src, high: bool) -> Option<()> {
    let k = if high { 8 } else { 0 };
    match src {
        Src::X(r) if high => {
            a.sse(Some(0x66), false, 1, 0x70, x, Op::X(r), Some(0xee))?; // pshufd
            a.sse(None, false, 1, 0x5a, x, Op::X(x), None) // cvtps2pd
        }
        Src::X(r) => a.sse(None, false, 1, 0x5a, x, Op::X(r), None),
        Src::M(add) => a.sse(None, false, 1, 0x5a, x, Op::M(add + k), None),
        Src::Bank(e) => {
            let disp = a.env.bank + 16 * i32::from(e) + k;
            a.sse(None, false, 1, 0x5a, x, Op::R(disp), None)
        }
    }
}

/// The packed fast path of `fma_half` with its operands read where they are (`Src`): rt := the
/// result when every element's s = RN53(p + c) has low bits set or is zero (see `fma_half`).
/// Otherwise it jumps out: the returned offset is that jump's rel32 field, to be aimed at code
/// that does the half with `fma_half`. The same steps as `fma_half`'s fast path, so the same
/// results and flags.
fn fma_half_fast(a: &mut Asm, scratch: [u8; 6], fa: Src, fb: Src, fc: Src, negate_product: bool, negate_addend: bool) -> Option<usize> {
    let [ra, rb, rc, rs, rt, rh] = scratch;
    let pd = |a: &mut Asm, op: u8, d: u8, s: u8| a.sse(Some(0x66), false, 1, op, d, Op::X(s), None);
    let ps = |a: &mut Asm, op: u8, d: u8, s: u8| a.sse(None, false, 1, op, d, Op::X(s), None);
    let (al, bl, cl, ah, bh, ch) = (ra, rb, rc, rs, rt, rh);
    // the order of fma_half's fast path: a, c, then b (bl is the sign mask meanwhile)
    cvt_pair(a, al, fa, false)?;
    cvt_pair(a, ah, fa, true)?;
    cvt_pair(a, cl, fc, false)?;
    cvt_pair(a, ch, fc, true)?;
    if negate_product || negate_addend {
        pd(a, 0x76, bl, bl)?;
        a.sse(Some(0x66), false, 1, 0x73, 6, Op::X(bl), Some(63))?; // psllq 63: the sign
        for (on, x) in [(negate_product, al), (negate_product, ah), (negate_addend, cl), (negate_addend, ch)] {
            if on {
                pd(a, 0x57, x, bl)?; // xorpd
            }
        }
    }
    cvt_pair(a, bl, fb, false)?;
    cvt_pair(a, bh, fb, true)?;
    pd(a, 0x59, al, bl)?; // mulpd: p (exact)
    pd(a, 0x59, ah, bh)?;
    pd(a, 0x58, cl, al)?; // addpd: s = c + p
    pd(a, 0x58, ch, ah)?;
    pd(a, 0xef, al, al)?; // zero
    a.movaps(bl, cl)?;
    a.sse(None, false, 1, 0xc6, bl, Op::X(ch), Some(0x88))?; // shufps: the four low dwords
    a.sse(Some(0x66), false, 1, 0x72, 6, Op::X(bl), Some(4))?; // pslld 4: their low 28 bits
    pd(a, 0x76, bl, al)?; // pcmpeqd: low 28 bits zero
    a.movaps(bh, cl)?;
    a.sse(None, false, 1, 0xc6, bh, Op::X(ch), Some(0xdd))?; // shufps: the four high dwords
    a.sse(Some(0x66), false, 1, 0x72, 6, Op::X(bh), Some(1))?; // pslld 1: no sign
    pd(a, 0x76, bh, al)?; // pcmpeqd: s = ±0
    pd(a, 0xdf, bh, bl)?; // pandn: low bits zero, s not zero
    a.raw(&[0x48, 0x89, 0x4c, 0x24, 0xf0]); // mov [rsp-16], rcx
    ps(a, 0x50, 1, bh)?; // movmskps ecx
    a.raw(&[0xe3, 0x0a]); // jrcxz fast
    a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
    let slow = a.code.len() + 1;
    a.raw(&[0xe9, 0, 0, 0, 0]); // jmp slow
    a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // fast: mov rcx, [rsp-16]
    pd(a, 0x5a, cl, cl)?; // cvtpd2ps
    pd(a, 0x5a, ch, ch)?;
    ps(a, 0x16, cl, ch)?; // movlhps
    a.movaps(rt, cl)?;
    Some(slow)
}

/// Aims the rel32 jump field at `field` at the current end of the code.
fn aim_here(a: &mut Asm, field: usize) -> Option<()> {
    let d = i32::try_from(a.code.len() as isize - (field as isize + 4)).ok()?;
    a.code[field..field + 4].copy_from_slice(&d.to_le_bytes());
    Some(())
}

/// One 128-bit half of an FMA (`Fma`): rt := the result of op1, op2, op3 by form `op`, rounded
/// once, with NaN operands as the instruction selects them; `scratch` = ra, rb, rc, rs, rt, rh.
/// The guest's MXCSR is in [rsp-24] and back in MXCSR at the end (the flags of this half added).
#[allow(clippy::too_many_arguments)]
fn fma_half(a: &mut Asm, scratch: [u8; 6], o1: u8, o2: u8, o3: u8, op: u8, negate_product: bool, negate_addend: bool) -> Option<()> {
    let [ra, rb, rc, rs, rt, rh] = scratch;
    let scalar = op & 1 != 0;
    // a * b + c by form: 132 op1*op3 + op2, 213 op2*op1 + op3, 231 op2*op3 + op1.
    let (fa, fb, fc) = match op >> 4 { 9 => (o1, o3, o2), 0xa => (o2, o1, o3), _ => (o2, o3, o1) };
    let pd = |a: &mut Asm, op: u8, d: u8, s: u8| a.sse(Some(0x66), false, 1, op, d, Op::X(s), None);
    let ps = |a: &mut Asm, op: u8, d: u8, s: u8| a.sse(None, false, 1, op, d, Op::X(s), None);
    let negate = |a: &mut Asm, x: u8, t: u8| -> Option<()> {
        pd(a, 0x76, t, t)?; // pcmpeqd: all ones
        a.sse(Some(0x66), false, 1, 0x73, 6, Op::X(t), Some(63))?; // psllq 63: the sign
        pd(a, 0x57, x, t) // xorpd
    };
    // Packed: all four elements at once first. Each s = RN53(p + c) whose low 28 bits are not
    // zero rounds to the float the instruction gives, with its flags (the fast path below);
    // when all four are such, their conversions are the result. A NaN or infinite s has its
    // low 29 bits zero (a NaN from a float or the default NaN, as an infinity), so a NaN
    // operand never takes this path: the fix-up below is not needed on it. Otherwise
    // everything again, element pair by pair (the same steps raise the same flags again).
    let mut to_end = None;
    if !scalar {
        let (al, bl, cl, ah, bh, ch) = (ra, rb, rc, rs, rt, rh);
        for (x, from, high) in [(al, fa, false), (ah, fa, true), (cl, fc, false), (ch, fc, true)] {
            if high {
                a.sse(Some(0x66), false, 1, 0x70, x, Op::X(from), Some(0xee))?; // pshufd
                a.sse(None, false, 1, 0x5a, x, Op::X(x), None)?; // cvtps2pd
            } else {
                a.sse(None, false, 1, 0x5a, x, Op::X(from), None)?;
            }
        }
        if negate_product || negate_addend {
            pd(a, 0x76, bl, bl)?;
            a.sse(Some(0x66), false, 1, 0x73, 6, Op::X(bl), Some(63))?; // psllq 63: the sign
            for (on, x) in [(negate_product, al), (negate_product, ah), (negate_addend, cl), (negate_addend, ch)] {
                if on {
                    pd(a, 0x57, x, bl)?; // xorpd
                }
            }
        }
        a.sse(None, false, 1, 0x5a, bl, Op::X(fb), None)?;
        a.sse(Some(0x66), false, 1, 0x70, bh, Op::X(fb), Some(0xee))?;
        a.sse(None, false, 1, 0x5a, bh, Op::X(bh), None)?;
        pd(a, 0x59, al, bl)?; // mulpd: p (exact)
        pd(a, 0x59, ah, bh)?;
        pd(a, 0x58, cl, al)?; // addpd: s = c + p
        pd(a, 0x58, ch, ah)?;
        // s = ±0 is the exact result (x = 0: a nonzero x has |x| >= 2^-298), its sign the sum's
        // as the instruction's in every mode, no flag; the conversion keeps it. All four lanes
        // at once in dwords: a lane's low dword holds its low 32 bits (the low 28 zero: pslld 4,
        // pcmpeqd), its high dword sign, exponent and top mantissa bits: below the sign zero
        // exactly when s = ±0 (a nonzero s is a normal double, |s| >= 2^-298).
        pd(a, 0xef, al, al)?; // zero
        a.movaps(bl, cl)?;
        a.sse(None, false, 1, 0xc6, bl, Op::X(ch), Some(0x88))?; // shufps: the four low dwords
        a.sse(Some(0x66), false, 1, 0x72, 6, Op::X(bl), Some(4))?; // pslld 4: their low 28 bits
        pd(a, 0x76, bl, al)?; // pcmpeqd: low 28 bits zero
        a.movaps(bh, cl)?;
        a.sse(None, false, 1, 0xc6, bh, Op::X(ch), Some(0xdd))?; // shufps: the four high dwords
        a.sse(Some(0x66), false, 1, 0x72, 6, Op::X(bh), Some(1))?; // pslld 1: no sign
        pd(a, 0x76, bh, al)?; // pcmpeqd: s = ±0
        pd(a, 0xdf, bh, bl)?; // pandn: low bits zero, s not zero
        a.raw(&[0x48, 0x89, 0x4c, 0x24, 0xf0]); // mov [rsp-16], rcx
        ps(a, 0x50, 1, bh)?; // movmskps ecx
        a.raw(&[0xe3, 0x0a]); // jrcxz fast
        a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
        let to_pairs = a.code.len() + 1;
        a.raw(&[0xe9, 0, 0, 0, 0]); // jmp pairs
        a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // fast: mov rcx, [rsp-16]
        pd(a, 0x5a, cl, cl)?; // cvtpd2ps
        pd(a, 0x5a, ch, ch)?;
        ps(a, 0x16, cl, ch)?; // movlhps
        a.movaps(rt, cl)?;
        to_end = Some(a.code.len() + 1);
        a.raw(&[0xe9, 0, 0, 0, 0]); // jmp end
        let pairs = a.code.len();
        let d = i32::try_from(pairs as isize - (to_pairs as isize + 4)).ok()?;
        a.code[to_pairs..to_pairs + 4].copy_from_slice(&d.to_le_bytes());
    }
    let halves: &[bool] = if scalar { &[false] } else { &[true, false] };
    for &high in halves {
        // ra := a, rb := b, rc := c, as doubles.
        for (x, from) in [(ra, fa), (rb, fb), (rc, fc)] {
            if high {
                a.sse(Some(0x66), false, 1, 0x70, x, Op::X(from), Some(0xee))?; // pshufd
                a.sse(None, false, 1, 0x5a, x, Op::X(x), None)?; // cvtps2pd
            } else {
                a.sse(None, false, 1, 0x5a, x, Op::X(from), None)?;
            }
        }
        if negate_product {
            negate(a, ra, rt)?;
        }
        if negate_addend {
            negate(a, rc, rt)?;
        }
        pd(a, 0x59, ra, rb)?; // mulpd: p (exact)
        a.movaps(rt, rc)?;
        pd(a, 0x58, rt, ra)?; // addpd: s = RN53(p + c) under the guest's MXCSR (its invalid operation)
        // Fast path: rounding s to a float rounds the exact sum x the same way (and raises the
        // same flags) unless s is a float (x may be inexact though s is not: PE) or a float
        // midpoint (the direction is x's, not s's): exactly when s's low 28 bits are zero. A
        // midpoint m between x and s would be a double nearer x than s. The product, the sum
        // and the conversions raise what the instruction raises: the product is exact, the sum
        // cannot over- or underflow (|p|, |c| < 2^256, nonzero x a multiple of 2^-298),
        // cvtps2pd raises DE / IE for denormal / SNaN sources (DAZ alike), and cvtpd2ps
        // rounds, flushes (FTZ) and raises PE UE OE as the instruction does. NaN lanes are
        // replaced below either way.
        a.movaps(rs, rt)?;
        pd(a, 0x76, rb, rb)?; // pcmpeqd: all ones
        a.sse(Some(0x66), false, 1, 0x73, 2, Op::X(rb), Some(36))?; // psrlq 36: the low 28 bits
        pd(a, 0xdb, rs, rb)?; // pand
        pd(a, 0xef, rb, rb)?;
        a.sse(Some(0x66), false, 2, 0x29, rs, Op::X(rb), None)?; // pcmpeqq: lanes for the exact path
        if scalar {
            a.sse(Some(0x66), false, 1, 0x70, rs, Op::X(rs), Some(0x44))?; // pshufd: the low lane only
        }
        a.raw(&[0x48, 0x89, 0x4c, 0x24, 0xf0]); // mov [rsp-16], rcx
        pd(a, 0x50, 1, rs)?; // movmskpd ecx, rs
        a.raw(&[0xe3, 0x05]); // jrcxz fast
        let to_exact = a.code.len() + 1;
        a.raw(&[0xe9, 0, 0, 0, 0]); // jmp exact
        a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // fast: mov rcx, [rsp-16]
        // Scalar: the low lane's s has low bits set, so it is finite: no operand of that lane is
        // a NaN (a NaN or infinite s has its low 29 bits zero), and the NaN fix-up below is
        // passed by (the packed fast path's argument, for the one lane that counts).
        let to_join = if scalar {
            pd(a, 0x5a, rt, rt)?; // cvtpd2ps: the one rounding, the result in rt
            to_end = Some(a.code.len() + 1);
            None
        } else {
            pd(a, 0x5a, rs, rt)?; // cvtpd2ps: the one rounding
            Some(a.code.len() + 1)
        };
        a.raw(&[0xe9, 0, 0, 0, 0]); // jmp join (scalar: jmp done)
        // Some lane's low 28 bits are zero: its low 29 bits t are 0 or 2^28. With t = 0 and s zero
        // or of a normal float's magnitude (|s| >= 2^-126), s is a float, and x rounds to s in
        // every mode (|x - s| is below an ulp of s's double; RN, RZ, RU, RD of x all give s, a
        // float on the right side or equal), inexact (PE) exactly when x != s, which the sum
        // raised; s zero means x zero (a nonzero x has |x| >= 2^-298), its sign the sum's; and
        // an s beyond the float range overflows as x does. The exact path only for a midpoint
        // (t = 2^28) or 0 < |s| < 2^-126 (tininess, UE) in a lane that counts.
        let refine = a.code.len();
        let low_lane = |a: &mut Asm, x: u8| if scalar { a.sse(Some(0x66), false, 1, 0x70, x, Op::X(x), Some(0x44)) } else { Some(()) };
        let mut to_exact_from = Vec::new();
        a.movaps(rb, rt)?;
        a.sse(Some(0x66), false, 1, 0x73, 6, Op::X(rb), Some(35))?; // psllq 35: t << 35
        pd(a, 0x76, rs, rs)?;
        a.sse(Some(0x66), false, 1, 0x73, 6, Op::X(rs), Some(63))?; // psllq 63: 2^63
        a.sse(Some(0x66), false, 2, 0x29, rs, Op::X(rb), None)?; // pcmpeqq: midpoints
        low_lane(a, rs)?;
        pd(a, 0x50, 1, rs)?; // movmskpd ecx
        a.raw(&[0xe3, 0x05]); // jrcxz past
        to_exact_from.push(a.code.len() + 1);
        a.raw(&[0xe9, 0, 0, 0, 0]); // jmp exact
        pd(a, 0xef, rs, rs)?;
        a.sse(Some(0x66), false, 2, 0x29, rs, Op::X(rb), None)?; // pcmpeqq: t = 0
        a.movaps(rb, rt)?;
        a.sse(Some(0x66), false, 1, 0x73, 6, Op::X(rb), Some(1))?; // psllq 1
        a.sse(Some(0x66), false, 1, 0x73, 2, Op::X(rb), Some(1))?; // psrlq 1: |s|
        a.raw(&[0x48, 0xb9]); // mov rcx, 2^-126 as a double
        a.raw(&0x3810_0000_0000_0000u64.to_le_bytes());
        a.sse(Some(0x66), true, 1, 0x6e, rt, Op::G(1), None)?; // movq rt, rcx
        pd(a, 0x6c, rt, rt)?; // punpcklqdq
        a.sse(Some(0x66), false, 2, 0x37, rt, Op::X(rb), None)?; // pcmpgtq: |s| < 2^-126
        pd(a, 0xdb, rs, rt)?; // pand
        pd(a, 0xef, rt, rt)?;
        a.sse(Some(0x66), false, 2, 0x37, rb, Op::X(rt), None)?; // pcmpgtq: s != 0
        pd(a, 0xdb, rs, rb)?; // pand: tiny
        low_lane(a, rs)?;
        pd(a, 0x50, 1, rs)?; // movmskpd ecx
        a.raw(&[0xe3, 0x05]); // jrcxz past
        to_exact_from.push(a.code.len() + 1);
        a.raw(&[0xe9, 0, 0, 0, 0]); // jmp exact
        a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
        a.movaps(rt, rc)?;
        pd(a, 0x58, rt, ra)?; // s again (the same flags, already raised)
        pd(a, 0x5a, rs, rt)?; // cvtpd2ps
        let to_join_refined = a.code.len() + 1;
        a.raw(&[0xe9, 0, 0, 0, 0]); // jmp join
        let exact = a.code.len();
        a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // exact: mov rcx, [rsp-16]
        a.raw(&[0x0f, 0xae, 0x5c, 0x24, 0xe8]); // stmxcsr [rsp-24]: the flags so far
        a.raw(&[0xc7, 0x44, 0x24, 0xe4, 0x80, 0x1f, 0, 0]); // mov dword [rsp-28], 0x1f80
        a.raw(&[0x0f, 0xae, 0x54, 0x24, 0xe4]); // ldmxcsr [rsp-28]
        a.movaps(rs, rc)?;
        pd(a, 0x58, rs, ra)?; // s = c + p
        a.movaps(rb, rs)?;
        pd(a, 0x5c, rb, ra)?; // v = s - p
        a.movaps(rt, rs)?;
        pd(a, 0x5c, rt, rb)?; // s - v
        pd(a, 0x5c, ra, rt)?; // p - (s - v)
        pd(a, 0x5c, rc, rb)?; // c - v
        pd(a, 0x58, ra, rc)?; // e
        // t := +1 where s and e have the same sign, -1 where not (one ulp toward e).
        a.movaps(rt, rs)?;
        pd(a, 0xef, rt, ra)?; // pxor
        a.sse(Some(0x66), false, 1, 0x72, 4, Op::X(rt), Some(31))?; // psrad 31
        a.sse(Some(0x66), false, 1, 0x70, rt, Op::X(rt), Some(0xf5))?; // pshufd: high dwords' signs
        pd(a, 0x76, rb, rb)?; // pcmpeqd: all ones
        a.sse(Some(0x66), false, 1, 0x73, 2, Op::X(rb), Some(63))?; // psrlq 63: qword 1
        pd(a, 0xeb, rt, rb)?; // por
        // a := e != 0, and s's last bit clear, and s finite.
        pd(a, 0xef, rc, rc)?;
        a.sse(Some(0x66), false, 1, 0xc2, ra, Op::X(rc), Some(4))?; // cmpneqpd
        a.movaps(rc, rs)?;
        pd(a, 0xdb, rc, rb)?; // pand 1
        pd(a, 0xef, rb, rb)?;
        a.sse(Some(0x66), false, 2, 0x29, rc, Op::X(rb), None)?; // pcmpeqq: last bit clear
        pd(a, 0xdb, ra, rc)?;
        pd(a, 0x76, rb, rb)?;
        a.movaps(rc, rb)?;
        a.sse(Some(0x66), false, 1, 0x73, 2, Op::X(rc), Some(1))?; // psrlq 1: abs mask
        a.sse(Some(0x66), false, 1, 0x73, 6, Op::X(rb), Some(53))?; // psllq 53
        a.sse(Some(0x66), false, 1, 0x73, 2, Op::X(rb), Some(1))?; // psrlq 1: +inf
        pd(a, 0x54, rc, rs)?; // andpd: |s|
        a.sse(Some(0x66), false, 1, 0xc2, rc, Op::X(rb), Some(1))?; // cmpltpd: finite
        pd(a, 0xdb, ra, rc)?;
        pd(a, 0xdb, rt, ra)?;
        pd(a, 0xd4, rs, rt)?; // paddq: s rounded to odd
        a.raw(&[0x0f, 0xae, 0x54, 0x24, 0xe8]); // ldmxcsr [rsp-24]
        pd(a, 0x5a, rs, rs)?; // cvtpd2ps: the one rounding
        let join = a.code.len();
        let mut fields = vec![(to_exact, refine), (to_join_refined, join)];
        fields.extend(to_join.map(|f| (f, join)));
        fields.extend(to_exact_from.iter().map(|&f| (f, exact)));
        for (field, target) in fields {
            let d = i32::try_from(target as isize - (field as isize + 4)).ok()?;
            a.code[field..field + 4].copy_from_slice(&d.to_le_bytes());
        }
        if high {
            a.movaps(rh, rs)?;
        }
    }
    if !scalar {
        ps(a, 0x16, rs, rh)?; // movlhps
    }
    // No NaN operand in the lanes that count: the arithmetic as it is.
    a.movaps(rb, o1)?;
    a.sse(None, false, 1, 0xc2, rb, Op::X(o2), Some(3))?; // cmpunordps: op1 or op2 NaN
    a.movaps(rc, o3)?;
    a.sse(None, false, 1, 0xc2, rc, Op::X(rc), Some(3))?;
    ps(a, 0x56, rb, rc)?; // orps
    if scalar {
        a.sse(Some(0x66), false, 1, 0x70, rb, Op::X(rb), Some(0))?; // pshufd: the low lane only
    }
    a.raw(&[0x48, 0x89, 0x4c, 0x24, 0xf0]); // mov [rsp-16], rcx
    ps(a, 0x50, 1, rb)?; // movmskps ecx, rb
    a.raw(&[0xe3, 0x02]); // jrcxz none
    a.raw(&[0xeb, 0x05]); // jmp some
    let to_none = a.code.len() + 1;
    a.raw(&[0xe9, 0, 0, 0, 0]); // none: jmp plain
    a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // some: mov rcx, [rsp-16]
    // NaN operands: ra := the first NaN of op1, op2, op3 (else op3), quieted; rt := where any is.
    a.movaps(ra, o3)?;
    for x in [o2, o1] {
        a.movaps(rb, x)?;
        a.sse(None, false, 1, 0xc2, rb, Op::X(rb), Some(3))?; // cmpunordps: x is NaN
        a.movaps(rc, rb)?;
        ps(a, 0x54, rc, x)?; // andps
        ps(a, 0x55, rb, ra)?; // andnps
        ps(a, 0x56, rb, rc)?; // orps
        a.movaps(ra, rb)?;
    }
    a.movaps(rt, o1)?;
    a.sse(None, false, 1, 0xc2, rt, Op::X(rt), Some(3))?;
    for x in [o2, o3] {
        a.movaps(rc, x)?;
        a.sse(None, false, 1, 0xc2, rc, Op::X(rc), Some(3))?;
        ps(a, 0x56, rt, rc)?;
    }
    pd(a, 0x76, rc, rc)?;
    a.sse(Some(0x66), false, 1, 0x72, 2, Op::X(rc), Some(31))?; // psrld 31
    a.sse(Some(0x66), false, 1, 0x72, 6, Op::X(rc), Some(22))?; // pslld 22: the quiet bit
    ps(a, 0x56, ra, rc)?;
    ps(a, 0x54, ra, rt)?;
    ps(a, 0x55, rt, rs)?; // andnps: the arithmetic where no NaN
    ps(a, 0x56, rt, ra)?;
    let to_done = a.code.len() + 1;
    a.raw(&[0xe9, 0, 0, 0, 0]); // jmp done
    let plain = a.code.len();
    a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // plain: mov rcx, [rsp-16]
    a.movaps(rt, rs)?;
    let done = a.code.len();
    for (field, target) in [(to_none, plain), (to_done, done)].into_iter().chain(to_end.map(|f| (f, done))) {
        let d = i32::try_from(target as isize - (field as isize + 4)).ok()?;
        a.code[field..field + 4].copy_from_slice(&d.to_le_bytes());
    }
    Some(())
}

/// vfmadd/vfmsub/vfnmadd/vfnmsub 132/213/231 sd (VEX.128, W1): `a * b + c` (signs by `op`)
/// rounded once to the nearest double, in SSE2 arithmetic only. The product is split exactly
/// (Dekker: Veltkamp halves, 2^27 + 1), added to c without error (TwoSum), the two low parts
/// summed and rounded to odd, and the high sum and that rounded once (Boldo and Melquiond,
/// "Emulation of FMA and correctly rounded sums: proved algorithms using rounding to odd",
/// IEEE TC 2008). Its proof holds without overflow and underflow in the steps and here,
/// besides, only where the sum's high part is within a factor 8 of the product (no cancellation
/// beyond that), which also makes the result's inexactness exactly "a low-part sum or the final
/// sum was inexact". So the stub runs only when:
/// * MXCSR rounds to nearest with every exception masked (DAZ, FTZ: no effect on what follows);
/// * a and b are zero or normal with exponents within ±450, c zero or normal within -900..+1000
///   (no NaN, infinity or subnormal operand; no overflow; the low parts stay normal);
/// * the high sum th is normal and |a·b| <= 8·|th| (rounded values).
///
/// Otherwise #UD at the guest instruction with the guest's state, before anything is written:
/// the handler emulates the instruction from its bytes. All steps run under MXCSR 0x1f80; the
/// guest's MXCSR is then restored with PE added when the result is inexact (the only flag these
/// inputs can raise). Op1's upper qword is kept, the upper YMM half zeroed.
fn fma_sd(a: &mut Asm, op: u8, dst: u8, src1: u8, rm: Option<u8>, spare: &[u8]) -> Option<()> {
    fma_double(a, op, dst, src1, rm, spare, false, false)
}

/// vfmadd/vfmsub/vfnmadd/vfnmsub 132/213/231 pd (W1; VEX.128 `packed`, VEX.256 `wide` as
/// well): `fma_sd`'s steps on both qwords at once (every step is a packed SSE2 operation,
/// lane by lane), its conditions required of every element (a lane that does not meet them:
/// #UD at the guest instruction, nothing written); VEX.256 the low halves, then the high ones
/// (from the bank and the memory operand's second 16 bytes, read with the first before
/// anything else), the low result kept aside until both have passed. The upper YMM half
/// zeroed (VEX.128) or the high result.
fn fma_double(a: &mut Asm, op: u8, dst: u8, src1: u8, rm: Option<u8>, spare: &[u8], packed: bool, wide: bool) -> Option<()> {
    let r: [u8; 10] = spare.get(..10)?.try_into().ok()?;
    let [r0, r1, r2, r3, r4, r5, r6, r7, r8, r9] = r;
    // VEX.256: the low result, its inexact lanes, the memory operand's high half
    let (keep, keep_pe, high_mem) = if wide { (*spare.get(10)?, *spare.get(11)?, *spare.get(12)?) } else { (0, 0, 0) };
    // every element must pass a check: movmskpd 1 (the low qword) or 3 (both)
    let need: u8 = if packed { 3 } else { 1 };
    let pd = |a: &mut Asm, op: u8, d: u8, s: u8| a.sse(Some(0x66), false, 1, op, d, Op::X(s), None);
    let (mulpd, addpd, subpd, andpd, xorpd, pand, por, pxor, pcmpeqd, paddq) = (0x59, 0x58, 0x5c, 0x54, 0x57, 0xdb, 0xeb, 0xef, 0x76, 0xd4);
    let pcmpgtq = |a: &mut Asm, d: u8, s: u8| a.sse(Some(0x66), false, 2, 0x37, d, Op::X(s), None);
    let pcmpeqq = |a: &mut Asm, d: u8, s: u8| a.sse(Some(0x66), false, 2, 0x29, d, Op::X(s), None);
    let cmpneqpd = |a: &mut Asm, d: u8, s: u8| a.sse(Some(0x66), false, 1, 0xc2, d, Op::X(s), Some(4));
    let low_only = |a: &mut Asm, x: u8| a.sse(Some(0xf3), false, 1, 0x7e, x, Op::X(x), None); // movq x, x
    // x := imm64 (upper qword zero), through RCX (its guest value at [rsp-16]; flags kept).
    // Packed: in both qwords.
    let constant = |a: &mut Asm, x: u8, value: u64| -> Option<()> {
        a.raw(&[&[0x48, 0xb9][..], &value.to_le_bytes()].concat()); // mov rcx, imm64
        a.sse(Some(0x66), true, 1, 0x6e, x, Op::G(1), None)?; // movq x, rcx
        if packed {
            a.sse(Some(0x66), false, 1, 0x6c, x, Op::X(x), None)?; // punpcklqdq x, x
        }
        Some(())
    };
    // movd x, [rsp-24] / movd [rsp-24], x
    let mxcsr_slot = |a: &mut Asm, x: u8, store: bool| {
        let mut bytes = vec![0x66];
        if x >= 8 {
            bytes.push(0x44);
        }
        bytes.extend_from_slice(&[0x0f, if store { 0x7e } else { 0x6e }, 0x44 | (x & 7) << 3, 0x24, 0xe8]);
        a.raw(&bytes);
    };
    // ECX = `need` (x's qword signs) goes on; else #UD at the guest instruction with RCX and
    // MXCSR (`restore_mxcsr`) given back. Flags kept (movmskpd, lea, jrcxz).
    let fail_unless = |a: &mut Asm, x: u8, restore_mxcsr: bool, need: u8| -> Option<()> {
        a.sse(Some(0x66), false, 1, 0x50, 1, Op::X(x), None)?; // movmskpd ecx, x
        a.raw(&[0x8d, 0x49, (need as i8).wrapping_neg() as u8]); // lea ecx, [rcx-need]: 0 when it goes on
        a.raw(&[0xe3, if restore_mxcsr { 0x0c } else { 0x07 }]); // jrcxz past the #UD
        a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
        if restore_mxcsr {
            a.raw(&[0x0f, 0xae, 0x54, 0x24, 0xe8]); // ldmxcsr [rsp-24]: the guest's
        }
        let ud = a.code.len();
        a.raw(&[0x0f, 0x0b]); // ud2: shown at the guest instruction
        a.faults.push((ud, a.spilled.clone()));
        a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
        Some(())
    };

    let mut saved = r.to_vec();
    if wide {
        saved.extend([keep, keep_pe, high_mem]);
    }
    a.spill(&saved);
    a.raw(&[0x48, 0x89, 0x4c, 0x24, 0xf0]); // mov [rsp-16], rcx
    a.raw(&[0x0f, 0xae, 0x5c, 0x24, 0xe8]); // stmxcsr [rsp-24]
    // MXCSR & 0x7f80 == 0x1f80: masks set, round to nearest.
    mxcsr_slot(a, r0, false);
    constant(a, r1, 0x7f80)?;
    pd(a, pand, r0, r1)?;
    constant(a, r1, 0x1f80)?;
    pcmpeqq(a, r0, r1)?;
    low_only(a, r0)?;
    fail_unless(a, r0, false, 1)?;
    // The operands in instruction order, then a, b, c by form: 132 op1·op3 + op2, 213 op2·op1 +
    // op3, 231 op2·op3 + op1. The memory operand is read first (a fault there is exact).
    let o3 = match rm {
        Some(x) => x,
        None => {
            if wide {
                a.load(high_mem, 16, 16)?;
            }
            a.load(r9, if packed { 16 } else { 8 }, 0)?;
            r9
        }
    };
    let order = |x: u8, y: u8, z: u8| match op >> 4 { 9 => (x, z, y), 0xa => (y, x, z), _ => (y, z, x) }; // (op1, op2, op3) as (a, b, c)
    for pass in 0..1 + usize::from(wide) {
    let (fa, fb, fc) = if pass == 0 {
        order(dst, src1, o3)
    } else {
        // the high halves into r0..r2 in the same order
        let (ha, hb, hc) = order(dst, src1, o3);
        for (to, from) in [(r0, ha), (r1, hb), (r2, hc)] {
            if rm.is_none() && from == o3 {
                a.movaps(to, high_mem)?;
            } else {
                a.enter();
                a.bank_load(to, from);
                a.leave();
            }
        }
        (r0, r1, r2)
    };
    a.movaps(r0, fa)?;
    a.movaps(r1, fb)?;
    a.movaps(r2, fc)?;
    let (negate_product, negate_addend) = match op & 0x0e { 8 => (false, false), 0xa => (false, true), 0xc => (true, false), _ => (true, true) };
    if negate_product || negate_addend {
        constant(a, r3, 1 << 63)?;
        if negate_product {
            pd(a, xorpd, r0, r3)?;
        }
        if negate_addend {
            pd(a, xorpd, r2, r3)?;
        }
    }
    // Operand ranges, on |x| as integers: zero, or lo <= |x| < hi.
    constant(a, r8, (1 << 63) - 1)?;
    for (i, (x, lo, hi)) in [(r0, 1023 - 450u64, 1023 + 451u64), (r1, 1023 - 450, 1023 + 451), (r2, 1023 - 900, 1023 + 1001)].into_iter().enumerate() {
        a.movaps(r3, x)?;
        pd(a, andpd, r3, r8)?; // |x|
        a.movaps(r4, r3)?;
        constant(a, r5, (lo << 52) - 1)?;
        pcmpgtq(a, r4, r5)?; // |x| > lo - 1
        constant(a, r5, hi << 52)?;
        pcmpgtq(a, r5, r3)?; // hi > |x|
        pd(a, pand, r4, r5)?;
        pd(a, pxor, r5, r5)?;
        pcmpeqq(a, r5, r3)?; // |x| == 0
        pd(a, por, r4, r5)?;
        if i == 0 {
            a.movaps(r6, r4)?;
        } else {
            pd(a, pand, r6, r4)?;
        }
    }
    if !packed {
        low_only(a, r6)?;
    }
    fail_unless(a, r6, pass > 0, need)?;
    a.raw(&[0xc7, 0x44, 0x24, 0xe4, 0x80, 0x1f, 0, 0]); // mov dword [rsp-28], 0x1f80
    a.raw(&[0x0f, 0xae, 0x54, 0x24, 0xe4]); // ldmxcsr [rsp-28]
    // Veltkamp halves: ah + al = a, bh + bl = b (r4 r5, r6 r7).
    constant(a, r3, 0x41a0_0000_0200_0000)?; // 2^27 + 1
    for (x, h, l) in [(r0, r4, r5), (r1, r6, r7)] {
        a.movaps(h, x)?;
        pd(a, mulpd, h, r3)?;
        a.movaps(l, h)?;
        pd(a, subpd, l, x)?;
        pd(a, subpd, h, l)?; // high half
        a.movaps(l, x)?;
        pd(a, subpd, l, h)?; // low half
    }
    // uh = a·b rounded (r3); ul = a·b - uh exactly (r8).
    a.movaps(r3, r0)?;
    pd(a, mulpd, r3, r1)?;
    a.movaps(r8, r4)?;
    pd(a, mulpd, r8, r6)?;
    pd(a, subpd, r8, r3)?;
    pd(a, mulpd, r4, r7)?;
    pd(a, addpd, r8, r4)?;
    pd(a, mulpd, r6, r5)?;
    pd(a, addpd, r8, r6)?;
    pd(a, mulpd, r5, r7)?;
    pd(a, addpd, r8, r5)?;
    // TwoSum: s + e = x + y exactly; s := x + y in `s`, e in `x` (x and y's registers given; `t1`,
    // `t2` scratch; y is consumed).
    let two_sum = |a: &mut Asm, s: u8, x: u8, y: u8, t1: u8, t2: u8| -> Option<()> {
        a.movaps(s, x)?;
        pd(a, addpd, s, y)?;
        a.movaps(t1, s)?;
        pd(a, subpd, t1, x)?; // bv = s - x
        a.movaps(t2, s)?;
        pd(a, subpd, t2, t1)?; // av = s - bv
        pd(a, subpd, y, t1)?; // br = y - bv
        pd(a, subpd, x, t2)?; // ar = x - av
        pd(a, addpd, x, y) // e = ar + br
    };
    // th + tl = c + uh (r4, r2); uh kept in r3 for the cancellation check.
    a.movaps(r9, r3)?;
    two_sum(a, r4, r2, r9, r5, r6)?;
    // w + e1 = tl + ul (r5, r2); v = w rounded to odd (r5): one step toward e1 when e1 != 0 and
    // w's last bit is clear.
    two_sum(a, r5, r2, r8, r6, r7)?;
    a.movaps(r6, r5)?;
    pd(a, pxor, r6, r2)?;
    a.sse(Some(0x66), false, 1, 0x72, 4, Op::X(r6), Some(31))?; // psrad 31
    a.sse(Some(0x66), false, 1, 0x70, r6, Op::X(r6), Some(0xf5))?; // pshufd: each qword's sign
    pd(a, pcmpeqd, r7, r7)?;
    a.sse(Some(0x66), false, 1, 0x73, 2, Op::X(r7), Some(63))?; // psrlq 63: qword 1
    pd(a, por, r6, r7)?; // +1 where w and e1 have the same sign, -1 where not
    pd(a, pxor, r0, r0)?;
    a.movaps(r1, r2)?;
    cmpneqpd(a, r1, r0)?; // e1 != 0: the low sum was inexact (kept)
    a.movaps(r8, r5)?;
    pd(a, pand, r8, r7)?;
    pcmpeqq(a, r8, r0)?; // last bit clear
    pd(a, pand, r8, r1)?;
    pd(a, pand, r6, r8)?;
    pd(a, paddq, r5, r6)?;
    // z + e2 = th + v (r6, r9); z is the result. Inexact: e1 != 0 or e2 != 0 (r1).
    a.movaps(r9, r4)?;
    two_sum(a, r6, r9, r5, r7, r8)?;
    pd(a, pxor, r0, r0)?;
    cmpneqpd(a, r9, r0)?;
    pd(a, por, r1, r9)?;
    // Goes on when |th| is normal and |uh| <= 8·|th|, i.e. |uh| <= |th| + 3·2^52 as integers.
    constant(a, r0, (1 << 63) - 1)?;
    pd(a, andpd, r3, r0)?;
    pd(a, andpd, r4, r0)?;
    constant(a, r7, 3 << 52)?;
    pd(a, paddq, r7, r4)?;
    pcmpgtq(a, r3, r7)?; // |uh| > |th| + 3·2^52: refused
    constant(a, r7, 1 << 52)?;
    pcmpgtq(a, r7, r4)?; // |th| below the smallest normal: refused
    pd(a, por, r3, r7)?;
    pd(a, pcmpeqd, r0, r0)?;
    pd(a, pxor, r3, r0)?; // goes on
    if !packed {
        low_only(a, r3)?;
    }
    fail_unless(a, r3, true, need)?;
    if wide && pass == 0 {
        a.movaps(keep, r6)?;
        a.movaps(keep_pe, r1)?;
    }
    }
    if wide {
        pd(a, por, r1, keep_pe)?;
    }
    if packed {
        // either qword inexact
        a.sse(Some(0x66), false, 1, 0x70, r7, Op::X(r1), Some(0x4e))?; // pshufd r7, r1: qwords swapped
        pd(a, por, r1, r7)?;
    }
    // MXCSR := the guest's, with PE when inexact.
    mxcsr_slot(a, r0, false);
    constant(a, r7, 0x20)?;
    a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
    pd(a, pand, r7, r1)?;
    pd(a, por, r0, r7)?;
    mxcsr_slot(a, r0, true);
    a.raw(&[0x0f, 0xae, 0x54, 0x24, 0xe8]); // ldmxcsr [rsp-24]
    if !packed {
        a.sse(Some(0xf2), false, 1, 0x10, dst, Op::X(r6), None)?; // movsd: op1's upper qword kept
    } else {
        a.movaps(dst, if wide { keep } else { r6 })?;
    }
    a.enter();
    if wide {
        a.bank_store(dst, r6);
    } else {
        a.bank_zero(dst);
    }
    a.unspill();
    a.leave();
    Some(())
}

/// Unless the translation has shown them set already (`Asm::masked`): MXCSR's exception masks
/// all set, else #UD at the guest instruction (a stay-out point, the guest's state as it was).
/// `t` and `u` are scratch registers (spilled by the caller); RCX at [rsp-16], MXCSR at
/// [rsp-24]; flags kept.
fn masks_gate(a: &mut Asm, t: u8, u: u8) -> Option<()> {
    if a.masked {
        return Some(());
    }
    a.raw(&[0x48, 0x89, 0x4c, 0x24, 0xf0]); // mov [rsp-16], rcx
    a.raw(&[0x0f, 0xae, 0x5c, 0x24, 0xe8]); // stmxcsr [rsp-24]
    let mut movd = vec![0x66];
    if t >= 8 {
        movd.push(0x44);
    }
    movd.extend_from_slice(&[0x0f, 0x6e, 0x44 | (t & 7) << 3, 0x24, 0xe8]);
    a.raw(&movd); // movd t, [rsp-24]
    a.raw(&[0xb9, 0x80, 0x1f, 0, 0]); // mov ecx, 0x1f80
    a.sse(Some(0x66), false, 1, 0x6e, u, Op::G(1), None)?; // movd u, ecx
    a.sse(Some(0x66), false, 1, 0xdb, t, Op::X(u), None)?; // pand
    a.sse(Some(0x66), false, 1, 0x76, t, Op::X(u), None)?; // pcmpeqd: all masks set
    a.sse(Some(0x66), false, 1, 0xd7, 1, Op::X(t), None)?; // pmovmskb ecx, t
    a.raw(&[0x8d, 0x89, 0x01, 0x00, 0xff, 0xff]); // lea ecx, [rcx-0xffff]
    a.raw(&[0xe3, 0x07]); // jrcxz past the #UD
    a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
    let ud = a.code.len();
    a.raw(&[0x0f, 0x0b]); // ud2: shown at the guest instruction
    a.faults.push((ud, a.spilled.clone()));
    a.stay_out.push(ud);
    a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
    Some(())
}

/// vcvtps2pd, vcvtdq2pd (widening), vcvtpd2ps, vcvtpd2dq, vcvttpd2dq (narrowing) with their
/// SSE2 forms under the guest's MXCSR (its rounding, DAZ, FTZ and flags). VEX.128: the one SSE2
/// instruction (a memory operand read first with movq / movdqu: the SSE2 m128 form would need
/// 16-byte alignment), the upper YMM half zeroed. VEX.256: the two halves converted apart (the
/// flags are those of the elements together, as the instruction's), the widening one's from the
/// source's two qwords, the narrowing one's results joined (movlhps), the destination written
/// last; behind `masks_gate` unless exact (vcvtdq2pd), so an unmasked exception never meets a
/// half-written state.
fn cvt_pd(a: &mut Asm, v: &Vex, narrow: bool, free: &[u8]) -> Option<()> {
    let (p, op) = match (v.pp, v.op) {
        (0, 0x5a) => (None, 0x5a),       // cvtps2pd
        (2, 0xe6) => (Some(0xf3), 0xe6), // cvtdq2pd
        (1, 0x5a) => (Some(0x66), 0x5a), // cvtpd2ps
        (3, 0xe6) => (Some(0xf2), 0xe6), // cvtpd2dq
        (1, 0xe6) => (Some(0x66), 0xe6), // cvttpd2dq
        _ => return None,
    };
    let cvt = |a: &mut Asm, d: u8, s: u8| a.sse(p, false, 1, op, d, Op::X(s), None);
    let rm = match v.rm { Rm::Reg(r) => Some(r), Rm::Mem(_) => None };
    let memory = rm.is_none();
    let dst = v.reg;
    let (s0, s1, t, u) = (*free.first()?, *free.get(1)?, *free.get(2)?, *free.get(3)?);
    if !v.l {
        let src = if memory {
            a.spill(&[s0]);
            a.load(s0, if narrow { 16 } else { 8 }, 0)?;
            s0
        } else {
            rm?
        };
        cvt(a, dst, src)?;
    } else if !narrow {
        let gated = cvt_gated(v);
        let scratch = if gated { vec![s0, s1, t, u] } else { vec![s0, s1] };
        a.spill(&scratch);
        if gated {
            masks_gate(a, t, u)?;
        }
        let src = if memory {
            a.load(s0, 16, 0)?;
            s0
        } else {
            rm?
        };
        a.sse(Some(0x66), false, 1, 0x70, s1, Op::X(src), Some(0x4e))?; // pshufd s1: the high qword low
        cvt(a, s1, s1)?; // the upper half's elements
        cvt(a, dst, src)?;
        a.enter();
        a.bank_store(dst, s1);
        a.unspill();
        a.leave();
        return Some(());
    } else {
        a.spill(&[s0, s1, t, u]);
        masks_gate(a, t, u)?;
        if memory {
            a.load(s0, 16, 0)?;
            a.load(s1, 16, 16)?;
        } else {
            a.movaps(s0, rm?)?;
            a.enter();
            a.bank_load(s1, rm?);
            a.leave();
        }
        cvt(a, s0, s0)?;
        cvt(a, s1, s1)?;
        a.sse(None, false, 1, 0x16, s0, Op::X(s1), None)?; // movlhps s0, s1
        a.movaps(dst, s0)?;
    }
    a.enter();
    a.bank_zero(dst);
    a.unspill();
    a.leave();
    Some(())
}

/// vmovmskps / vmovmskpd r32, ymm: the sign bits of all eight (four) elements. ps: the halves'
/// dwords packed to words, then to bytes with zeros above (signed saturation keeps every sign
/// bit), pmovmskb. pd: the high dword of each qword gathered (shufps 0xdd), movmskps.
fn movmsk256(a: &mut Asm, double: bool, dst: u8, src: u8, free: &[u8]) -> Option<()> {
    let (s0, s1) = (free[0], free[1]);
    a.spill(&[s0, s1]);
    a.enter();
    a.bank_load(s1, src);
    a.leave();
    a.movaps(s0, src)?;
    if double {
        a.sse(None, false, 1, 0xc6, s0, Op::X(s1), Some(0xdd))?; // shufps: d1 d3 of each half
        a.sse(None, false, 1, 0x50, dst, Op::X(s0), None)?; // movmskps
    } else {
        a.sse(Some(0x66), false, 1, 0x6b, s0, Op::X(s1), None)?; // packssdw
        a.sse(Some(0x66), false, 1, 0xef, s1, Op::X(s1), None)?; // pxor
        a.sse(Some(0x66), false, 1, 0x63, s0, Op::X(s1), None)?; // packsswb
        a.sse(Some(0x66), false, 1, 0xd7, dst, Op::X(s0), None)?; // pmovmskb
    }
    a.enter();
    a.unspill();
    a.leave();
    Some(())
}

/// Lower `v` (the guest instruction ending at `guest_next`) for native address `at`.
/// x = the four halves zero-extended in x's dwords, converted to single precision exactly as
/// vcvtph2ps does: normal and denormal halves exactly, infinities, signed zero, NaN payloads
/// kept and a signaling NaN quieted with the invalid flag raised (an addps of the NaN lanes
/// only); no other lane takes part in a floating-point operation, so no other flag is raised.
/// The constants are made in registers; s, e, m1, m2, c and t are clobbered.
fn cvtph_dwords(a: &mut Asm, x: u8, s: u8, e: u8, m1: u8, m2: u8, c: u8, t: u8) -> Option<()> {
    let i = |a: &mut Asm, op: u8, d: u8, r: u8| a.sse(Some(0x66), false, 1, op, d, Op::X(r), None);
    let ones = |a: &mut Asm, r: u8| a.sse(Some(0x66), false, 1, 0x76, r, Op::X(r), None); // pcmpeqd
    let shr = |a: &mut Asm, r: u8, n: u8| a.sse(Some(0x66), false, 1, 0x72, 2, Op::X(r), Some(n)); // psrld
    let shl = |a: &mut Asm, r: u8, n: u8| a.sse(Some(0x66), false, 1, 0x72, 6, Op::X(r), Some(n)); // pslld
    let (pand, pandn, por, pxor, paddd, pcmpeqd) = (0xdb, 0xdf, 0xeb, 0xef, 0xfe, 0x76);
    // s = sign (bit 15 to bit 31)
    a.movaps(s, x)?;
    shl(a, s, 16)?;
    ones(a, c)?;
    shl(a, c, 31)?;
    i(a, pand, s, c)?;
    // x = (h & 0x7fff) << 13
    ones(a, c)?;
    shr(a, c, 17)?;
    i(a, pand, x, c)?;
    shl(a, x, 13)?;
    // e = exponent field; m1 = all ones (infinity or NaN)
    ones(a, c)?;
    shr(a, c, 27)?;
    shl(a, c, 23)?; // 0x0f800000
    a.movaps(e, x)?;
    i(a, pand, e, c)?;
    a.movaps(m1, e)?;
    i(a, pcmpeqd, m1, c)?;
    // rebias 15 -> 127; infinity/NaN once more to 255
    ones(a, c)?;
    shr(a, c, 29)?;
    shl(a, c, 27)?; // 0x38000000
    i(a, paddd, x, c)?;
    i(a, pand, c, m1)?;
    i(a, paddd, x, c)?;
    // m2 = exponent zero (zero or denormal): x = asfloat(x + 2^23) - 2^-14, exact
    i(a, pxor, m2, m2)?;
    i(a, pcmpeqd, m2, e)?;
    ones(a, c)?;
    shr(a, c, 31)?;
    shl(a, c, 23)?; // 0x00800000
    a.movaps(t, x)?;
    i(a, paddd, t, c)?;
    i(a, pand, t, m2)?;
    ones(a, e)?;
    shr(a, e, 29)?;
    shl(a, e, 27)?;
    i(a, paddd, e, c)?; // 0x38800000
    i(a, pand, e, m2)?;
    a.sse(None, false, 1, 0x5c, t, Op::X(e), None)?; // subps: 0 - 0 in the other lanes
    i(a, pandn, m2, x)?;
    i(a, por, m2, t)?;
    a.movaps(x, m2)?;
    // NaN lanes (m1 and a mantissa): quieted by addps, which raises invalid for a signaling one
    ones(a, c)?;
    shr(a, c, 9)?; // 0x007fffff
    i(a, pand, c, x)?;
    i(a, pxor, t, t)?;
    i(a, pcmpeqd, c, t)?;
    i(a, pandn, c, m1)?;
    a.movaps(t, x)?;
    i(a, pand, t, c)?;
    a.sse(None, false, 1, 0x58, t, Op::X(t), None)?; // addps: 0 + 0 in the other lanes
    i(a, pandn, c, x)?;
    i(a, por, c, t)?;
    a.movaps(x, c)?;
    i(a, por, x, s)
}

/// Candidate scratch registers with the dead ones first (each group in its order).
fn dead_first(candidates: impl Iterator<Item = u8>, dead: u16) -> std::vec::IntoIter<u8> {
    let mut v: Vec<u8> = candidates.collect();
    v.sort_by_key(|&x| dead & 1 << x == 0);
    v.into_iter()
}

pub fn lower(v: &Vex, env: &Env, at: usize, guest_next: usize) -> Option<Lowered> {
    lower_with(v, env, at, guest_next, 0)
}

/// `lower` with `known`: the bank entries whose upper halves are zero before the instruction on
/// every path to it (a function translation's straight-line runs). Zeroing one of them again is
/// left out, with the TLS walk it needed; the result is the same bank.
pub fn lower_with(v: &Vex, env: &Env, at: usize, guest_next: usize, known: u16) -> Option<Lowered> {
    lower_dead(v, env, at, guest_next, known, 0)
}

/// `lower_with` with `dead`: XMM registers no path reads after the instruction (it does not read
/// them either: they are not its operands). Scratch registers are taken from them first and not
/// saved; at a fault inside the instruction they hold what the lowering left (no path reads it).
pub fn lower_dead(v: &Vex, env: &Env, at: usize, guest_next: usize, known: u16, dead: u16) -> Option<Lowered> {
    lower_facts(v, env, at, guest_next, known, dead, false)
}

/// Whether the lowering of `v` checks MXCSR's exception masks are all set (#UD at the guest
/// instruction when not, never resumed): after it they are, whatever was known before.
pub fn checks_masks(v: &Vex) -> bool {
    if cvt_gated(v) {
        return true;
    }
    matches!(v.k, K::Fma | K::CmpQ)
}

/// `mov rax, [rsp-8]`: the guest's RAX back after a lowered form used the TLS block (`leave`).
pub const LEAVE: [u8; 5] = [0x48, 0x8b, 0x44, 0x24, 0xf8];

/// The bytes of `enter` for `env`: the guest's RAX to [rsp-8], RAX := the TLS block's address
/// (flags kept; RCX borrowed and restored in the `_tls_index` walk).
pub fn enter_bytes(env: &Env) -> Vec<u8> {
    let mut a = Asm { code: Vec::with_capacity(48), boundaries: Vec::new(), faults: Vec::new(), at: 0, guest_next: 0, mem: None, env, spilled: Vec::new(),
        known: 0, zeroed: 0, stored: 0, entered: None, left: None, dead: 0, masked: false, stay_out: Vec::new() };
    a.enter();
    a.code
}

/// `lower_dead` with `masked`: MXCSR's exception masks known all set before the instruction
/// (no MXCSR write since a check on every path to it), so `checks_masks` forms skip theirs.
pub fn lower_facts(v: &Vex, env: &Env, at: usize, guest_next: usize, known: u16, dead: u16, masked: bool) -> Option<Lowered> {
    let mem = match v.rm { Rm::Mem(m) => Some(m), Rm::Reg(_) => None };
    let mut a = Asm { code: Vec::with_capacity(96), boundaries: Vec::new(), faults: Vec::new(), at, guest_next, mem, env, spilled: Vec::new(),
        known, zeroed: 0, stored: 0, entered: None, left: None, dead, masked, stay_out: Vec::new() };
    let rm = match v.rm { Rm::Reg(r) => Some(r), Rm::Mem(_) => None };
    let used = [Some(v.reg), Some(v.vvvv), rm];
    let free: Vec<u8> = dead_first((0..16u8).filter(|x| !used.contains(&Some(*x))), dead).take(SCRATCH_SLOTS).collect();
    let p = prefix(v.pp);
    let (map, op, dst, src1) = (v.map, v.op, v.reg, v.vvvv);
    if matches!(mem, Some(m) if m.base == Some(4) && m.index.is_some()) {
        a.check_rsp_index(free[0])?;
    }
    match v.k {
        K::Bin { .. } | K::Scalar { .. } => {
            let (comm, bytes) = match v.k { K::Bin { comm, mem, .. } => (comm, mem), K::Scalar { mem } => (false, mem), _ => return None };
            let (s0, s1, s2) = (free[0], free[1], free[2]);
            let count = count_shift(v);
            let alias = rm == Some(dst) && dst != src1 && !comm && !count;
            let mut scratch = Vec::new();
            if mem.is_some() || v.l {
                scratch.push(s0);
            }
            if v.l {
                scratch.push(s1);
            }
            if alias {
                scratch.push(s2);
            }
            scratch.sort_unstable();
            scratch.dedup();
            a.spill(&scratch);
            let b_lo = if count {
                // the count, kept apart from dst (which it may be) for both halves
                if mem.is_some() { a.load(s1, 16, 0)?; } else { a.movaps(s1, rm?)?; }
                s1
            } else if mem.is_some() {
                if v.l {
                    a.load(s1, 16, 16)?;
                }
                a.load(s0, bytes, 0)?;
                s0
            } else {
                rm?
            };
            // insertps from a register selects the source dword with imm[7:6]; the memory form
            // ignores them, and the dword loaded into the scratch register is its element 0.
            let imm = if map == 3 && op == 0x21 && mem.is_some() { v.imm.map(|i| i & 0x3f) } else { v.imm };
            // vmovlps/vmovlpd m64: the loaded qword goes in with movsd's register form (0F 12's
            // register form is movhlps).
            let (p, op) = if map == 1 && op == 0x12 && mem.is_some() { (Some(0xf2), 0x10) } else { (p, op) };
            // vpblendd: pblendw with dword bit k as word bits 2k and 2k+1 (the low lane imm[3:0])
            let words = |i: u8| (0..4).fold(0u8, |m, k| if i >> k & 1 != 0 { m | 3 << (2 * k) } else { m });
            let (op, imm) = if map == 3 && op == 0x02 { (0x0e, imm.map(|i| words(i & 0xf))) } else { (op, imm) };
            let operation = |a: &mut Asm, d: u8, s: u8| a.sse(p, false, map, op, d, Op::X(s), imm);
            if dst == src1 {
                operation(&mut a, dst, b_lo)?;
            } else if b_lo != dst {
                a.movaps(dst, src1)?;
                operation(&mut a, dst, b_lo)?;
            } else if comm {
                operation(&mut a, dst, src1)?;
            } else {
                a.movaps(s2, src1)?;
                operation(&mut a, s2, b_lo)?;
                a.movaps(dst, s2)?;
            }
            a.enter();
            if v.l {
                a.bank_load(s0, src1);
                if mem.is_none() && !count {
                    a.bank_load(s1, rm?);
                }
                // VSHUFPD and VBLENDPD take two immediate bits per 128-bit lane, VBLENDPS four;
                // every other form one immediate for both lanes.
                let high_imm = match (v.map, v.pp, v.op) {
                    (1, 1, 0xc6) | (3, 1, 0x0d) => v.imm.map(|i| i >> 2),
                    (3, 1, 0x0c) => v.imm.map(|i| i >> 4),
                    (3, 1, 0x02) => v.imm.map(|i| words(i >> 4)),
                    _ => v.imm,
                };
                a.sse(p, false, map, op, s0, Op::X(s1), high_imm)?;
                a.bank_store(dst, s0);
            } else {
                a.bank_zero(dst);
            }
            a.unspill();
            a.leave();
        }
        K::Un { mem: bytes, .. } => {
            // vpermilps imm is pshufd (the same dword selection, bit for bit).
            let (p, map, op) = if (map, op) == (3, 0x04) { (Some(0x66), 1, 0x70) } else { (p, map, op) };
            // vpermilpd imm is pshufd with each qword's two dwords: imm[0], imm[1] select the low
            // half's qwords, imm[2], imm[3] the high half's.
            let qwords = |i: u8| { let (q0, q1) = (i & 1, i >> 1 & 1); 2 * q0 | (2 * q0 + 1) << 2 | (2 * q1) << 4 | (2 * q1 + 1) << 6 };
            let (p, map, op, imm, high_imm) = if (map, op) == (3, 0x05) {
                (Some(0x66), 1, 0x70, v.imm.map(qwords), v.imm.map(|i| qwords(i >> 2)))
            } else {
                (p, map, op, v.imm, v.imm)
            };
            let (s0, s1) = (free[0], free[1]);
            let mut scratch = Vec::new();
            if mem.is_some() || v.l {
                scratch.push(s0);
            }
            if mem.is_some() && v.l {
                scratch.push(s1);
            }
            a.spill(&scratch);
            let src = if mem.is_some() {
                if v.l {
                    a.load(s1, 16, 16)?;
                }
                a.load(s0, bytes, 0)?;
                s0
            } else {
                rm?
            };
            a.sse(p, false, map, op, dst, Op::X(src), imm)?;
            a.enter();
            if v.l {
                let high = if mem.is_some() { s1 } else { a.bank_load(s0, rm?); s0 };
                a.sse(p, false, map, op, s0, Op::X(high), high_imm)?;
                a.bank_store(dst, s0);
            } else {
                a.bank_zero(dst);
            }
            a.unspill();
            a.leave();
        }
        K::Mov { aligned } => {
            let s0 = free[0];
            let mov = if aligned { 0x28 } else { 0x10 };
            let mov_prefix = if v.pp == 1 { Some(0x66) } else { None };
            if let Some(_) = mem {
                if v.l {
                    a.spill(&[s0]);
                    if aligned {
                        a.check_32_aligned(s0)?;
                    }
                    a.load(s0, 16, 16)?;
                }
                a.sse(mov_prefix, false, 1, mov, dst, Op::M(0), None)?;
            } else {
                a.movaps(dst, rm?)?;
            }
            if v.l && mem.is_none() {
                a.spill(&[s0]);
            }
            a.enter();
            if v.l {
                if mem.is_none() {
                    a.bank_load(s0, rm?);
                }
                a.bank_store(dst, s0);
            } else {
                a.bank_zero(dst);
            }
            a.unspill();
            a.leave();
        }
        K::MovScalar { mem: bytes } => {
            if mem.is_some() {
                if v.vvvv != 0 {
                    return None;
                }
                a.load(dst, bytes, 0)?;
                a.enter();
                a.bank_zero(dst);
                a.leave();
            } else {
                // dst = src1 with its low element from rm.
                let s0 = free[0];
                let r = rm?;
                let alias = r == dst && dst != src1;
                if alias {
                    a.spill(&[s0]);
                    a.movaps(s0, src1)?;
                    a.sse(p, false, 1, 0x10, s0, Op::X(r), None)?;
                    a.movaps(dst, s0)?;
                } else {
                    a.movaps(dst, src1)?;
                    a.sse(p, false, 1, 0x10, dst, Op::X(r), None)?;
                }
                a.enter();
                a.bank_zero(dst);
                a.unspill();
                a.leave();
            }
        }
        K::MovQ => {
            match v.rm {
                Rm::Mem(_) => a.load(dst, 8, 0)?,
                Rm::Reg(r) => a.sse(Some(0xf3), false, 1, 0x7e, dst, Op::X(r), None)?,
            }
            a.enter();
            a.bank_zero(dst);
            a.leave();
        }
        K::Store { aligned, mem: bytes } => {
            let src = dst;
            match v.rm {
                Rm::Mem(_) if bytes == 16 => {
                    let mov = if aligned { 0x29 } else { 0x11 };
                    let mov_prefix = if v.pp == 1 { Some(0x66) } else { None };
                    if v.l {
                        let s0 = free[0];
                        a.spill(&[s0]);
                        if aligned {
                            a.check_32_aligned(s0)?;
                        }
                        a.enter();
                        a.bank_load(s0, src);
                        a.leave();
                        a.sse(None, false, 1, 0x11, s0, Op::M(16), None)?;
                    }
                    a.sse(mov_prefix, false, 1, mov, src, Op::M(0), None)?;
                    if v.l {
                        a.enter();
                        a.unspill();
                        a.leave();
                    }
                }
                Rm::Mem(_) => {
                    let (pre, opcode) = match (bytes, v.pp) {
                        _ if v.op == 0x17 => (if v.pp == 1 { Some(0x66) } else { None }, 0x17),
                        (4, _) => (Some(0xf3), 0x11),
                        (8, 1) => (Some(0x66), 0xd6),
                        (8, _) => (Some(0xf2), 0x11),
                        _ => return None,
                    };
                    a.sse(pre, false, 1, opcode, src, Op::M(0), None)?;
                }
                Rm::Reg(r) if bytes == 16 => {
                    // Register form: a move to `r`.
                    a.movaps(r, src)?;
                    let s0 = free[0];
                    if v.l {
                        a.spill(&[s0]);
                    }
                    a.enter();
                    if v.l {
                        a.bank_load(s0, src);
                        a.bank_store(r, s0);
                    } else {
                        a.bank_zero(r);
                    }
                    a.unspill();
                    a.leave();
                }
                Rm::Reg(r) => {
                    // vmovss/vmovsd xmm1(rm), xmm2(vvvv), xmm3(reg): merge.
                    let s0 = free[0];
                    let pre = if bytes == 4 { 0xf3 } else { 0xf2 };
                    if src == r && r != src1 {
                        a.spill(&[s0]);
                        a.movaps(s0, src1)?;
                        a.sse(Some(pre), false, 1, 0x10, s0, Op::X(src), None)?;
                        a.movaps(r, s0)?;
                    } else {
                        a.movaps(r, src1)?;
                        a.sse(Some(pre), false, 1, 0x10, r, Op::X(src), None)?;
                    }
                    a.enter();
                    a.bank_zero(r);
                    a.unspill();
                    a.leave();
                }
            }
        }
        K::Cmp { mem: bytes } => {
            let b = if mem.is_some() {
                a.spill(&[free[0]]);
                a.load(free[0], bytes, 0)?;
                free[0]
            } else {
                rm?
            };
            a.sse(p, false, 1, op, dst, Op::X(b), None)?;
            if mem.is_some() {
                a.enter();
                a.unspill();
                a.leave();
            }
        }
        K::Test => {
            if !v.l {
                let b = if mem.is_some() {
                    a.spill(&[free[0]]);
                    a.load(free[0], 16, 0)?;
                    free[0]
                } else {
                    rm?
                };
                a.sse(Some(0x66), false, 2, 0x17, dst, Op::X(b), None)?;
                if mem.is_some() {
                    a.enter();
                    a.unspill();
                    a.leave();
                }
            } else {
                test256(&mut a, dst, rm, &free, None)?;
            }
        }
        K::GprDst { .. } if v.l => movmsk256(&mut a, v.pp == 1, dst, rm?, &free)?,
        K::GprDst { wide, .. } => {
            let w = wide && v.w;
            match v.rm {
                Rm::Reg(r) => a.sse(p, w, 1, op, dst, Op::X(r), v.imm)?,
                Rm::Mem(_) => a.sse(p, w, 1, op, dst, Op::M(0), v.imm)?,
            }
        }
        K::MovToX => {
            match v.rm {
                Rm::Reg(r) => a.sse(Some(0x66), v.w, 1, 0x6e, dst, Op::G(r), None)?,
                Rm::Mem(_) => a.sse(Some(0x66), v.w, 1, 0x6e, dst, Op::M(0), None)?,
            }
            a.enter();
            a.bank_zero(dst);
            a.leave();
        }
        K::BlendV => {
            // t := all ones in each element whose sign bit is set in the mask (0 > mask, signed;
            // for qwords the high dword's answer in both halves), then
            // dst := (src2 & t) | (src1 & !t), every bit as the blend picks it.
            let mask = v.imm? >> 4;
            let spare: Vec<u8> = dead_first((0..16u8).filter(|x| ![Some(v.reg), Some(v.vvvv), rm, Some(mask)].contains(&Some(*x))), dead).take(4).collect();
            let (t, u, s, h) = (spare[0], spare[1], spare[2], spare[3]);
            let borrowed = [t, u, s, h];
            // VEX.256: the upper halves come from the bank; a memory source's upper 16 bytes are
            // read first, before any register changes.
            a.spill(&borrowed[..match (mem.is_some(), v.l) { (true, true) => 4, (true, false) | (false, true) => 3, _ => 2 }]);
            if mem.is_some() && v.l {
                a.load(h, 16, 16)?;
            }
            let b = if mem.is_some() { a.load(s, 16, 0)?; s } else { rm? };
            a.sse(Some(0x66), false, 1, 0xef, t, Op::X(t), None)?; // pxor t, t
            a.sse(Some(0x66), false, 1, if op == 0x4c { 0x64 } else { 0x66 }, t, Op::X(mask), None)?; // pcmpgtb/d
            if op == 0x4b {
                a.sse(Some(0x66), false, 1, 0x70, t, Op::X(t), Some(0xf5))?; // pshufd t, t, [1,1,3,3]
            }
            a.movaps(u, t)?;
            a.sse(Some(0x66), false, 1, 0xdb, t, Op::X(b), None)?; // pand t, src2
            a.sse(Some(0x66), false, 1, 0xdf, u, Op::X(src1), None)?; // pandn u, src1
            a.sse(Some(0x66), false, 1, 0xeb, t, Op::X(u), None)?; // por t, u
            a.movaps(dst, t)?;
            a.enter();
            if v.l {
                // the same on the upper halves: t := mask, u := its sign elements, s := src2, t := src1
                a.bank_load(t, mask);
                a.sse(Some(0x66), false, 1, 0xef, u, Op::X(u), None)?; // pxor u, u
                a.sse(Some(0x66), false, 1, if op == 0x4c { 0x64 } else { 0x66 }, u, Op::X(t), None)?; // pcmpgt u, t
                if op == 0x4b {
                    a.sse(Some(0x66), false, 1, 0x70, u, Op::X(u), Some(0xf5))?;
                }
                if mem.is_some() {
                    a.movaps(s, h)?;
                } else {
                    a.bank_load(s, rm?);
                }
                a.bank_load(t, src1);
                a.sse(Some(0x66), false, 1, 0xdb, s, Op::X(u), None)?; // pand s, u
                a.sse(Some(0x66), false, 1, 0xdf, u, Op::X(t), None)?; // pandn u, src1
                a.sse(Some(0x66), false, 1, 0xeb, s, Op::X(u), None)?; // por s, u
                a.bank_store(dst, s);
            } else {
                a.bank_zero(dst);
            }
            a.unspill();
            a.leave();
        }
        K::CmpQ => {
            // ge(a, b) = le(b, a), gt(a, b) = lt(b, a).
            // o := ordered(src1, src2) (cmpordps: invalid on SNaN only, as the quiet predicates);
            // the NaN elements of both cleared (and with o), so the signalling lt/le (swapped
            // for ge/gt) sees no NaN and raises nothing more; the result and with o. With an
            // exception unmasked it does not run: #UD at the guest instruction.
            let imm = v.imm?;
            let (swap, pred) = (matches!(imm, 0x1d | 0x1e), if matches!(imm, 0x12 | 0x1d) { 2 } else { 1 });
            // VEX.256: the high halves the same way (h1: src1's, hb: the second operand's, keep:
            // the low result until both are done)
            let spare: Vec<u8> = dead_first((0..16u8).filter(|x| ![Some(v.reg), Some(v.vvvv), rm].contains(&Some(*x))), dead).take(6).collect();
            let (o, t, u, h1, hb, keep) = (spare[0], spare[1], spare[2], spare[3], spare[4], spare[5]);
            a.spill(if v.l { &spare[..6] } else { &spare[..3] });
            if !a.masked {
            a.raw(&[0x48, 0x89, 0x4c, 0x24, 0xf0]); // mov [rsp-16], rcx
            a.raw(&[0x0f, 0xae, 0x5c, 0x24, 0xe8]); // stmxcsr [rsp-24]
            let mut movd = vec![0x66];
            if t >= 8 {
                movd.push(0x44);
            }
            movd.extend_from_slice(&[0x0f, 0x6e, 0x44 | (t & 7) << 3, 0x24, 0xe8]);
            a.raw(&movd); // movd t, [rsp-24]
            a.raw(&[0xb9, 0x80, 0x1f, 0, 0]); // mov ecx, 0x1f80
            a.sse(Some(0x66), false, 1, 0x6e, u, Op::G(1), None)?; // movd u, ecx
            a.sse(Some(0x66), false, 1, 0xdb, t, Op::X(u), None)?; // pand
            a.sse(Some(0x66), false, 1, 0x76, t, Op::X(u), None)?; // pcmpeqd: all masks set
            a.sse(Some(0x66), false, 1, 0xd7, 1, Op::X(t), None)?; // pmovmskb ecx, t
            a.raw(&[0x8d, 0x89, 0x01, 0x00, 0xff, 0xff]); // lea ecx, [rcx-0xffff]
            a.raw(&[0xe3, 0x07]); // jrcxz past the #UD
            a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
            let ud = a.code.len();
            a.raw(&[0x0f, 0x0b]); // ud2: shown at the guest instruction
            a.faults.push((ud, a.spilled.clone()));
            a.stay_out.push(ud);
            a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
            }
            if mem.is_some() && v.l {
                a.load(hb, 16, 16)?; // both reads before anything is written
            }
            let b = if mem.is_some() { a.load(u, 16, 0)?; u } else { rm? };
            // one 128-bit half: src1 `s`, second operand `b`; the result's register
            let half = |a: &mut Asm, s: u8, b: u8| -> Option<u8> {
                a.movaps(o, s)?;
                a.sse(p, false, 1, 0xc2, o, Op::X(b), Some(7))?; // cmpord o, b
                a.movaps(t, s)?;
                a.sse(None, false, 1, 0x54, t, Op::X(o), None)?; // andps t, o
                if b != u {
                    a.movaps(u, b)?;
                }
                a.sse(None, false, 1, 0x54, u, Op::X(o), None)?; // andps u, o
                let r = if swap {
                    a.sse(p, false, 1, 0xc2, u, Op::X(t), Some(pred))?;
                    u
                } else {
                    a.sse(p, false, 1, 0xc2, t, Op::X(u), Some(pred))?;
                    t
                };
                a.sse(None, false, 1, 0x54, r, Op::X(o), None)?; // andps r, o
                Some(r)
            };
            let r = half(&mut a, src1, b)?;
            if v.l {
                a.movaps(keep, r)?;
                a.enter();
                a.bank_load(h1, src1);
                if mem.is_none() {
                    a.bank_load(hb, rm?);
                }
                a.leave();
                let high = half(&mut a, h1, hb)?;
                a.movaps(dst, keep)?;
                a.enter();
                a.bank_store(dst, high);
            } else {
                a.movaps(dst, r)?;
                a.enter();
                a.bank_zero(dst);
            }
            a.unspill();
            a.leave();
        }
        K::CvtPs2Ph => cvtps2ph(&mut a, v, &free)?,
        K::CvtPd { narrow } => cvt_pd(&mut a, v, narrow, &free)?,
        K::ShiftVarQ if !v.w => {
            // vpsrlvd / vpsravd / vpsllvd: each dword shifted by the count in the same dword.
            // Per dword i: the source shifted by its count (pshufd moves count i to dword 0,
            // pmovzxdq zero-extends it to the low qword: psrld/psrad/pslld take a 64-bit count, so
            // a count above 31 gives zero, or the sign for psrad, as the VEX forms define), and
            // dword i of that kept (pblendw). Registers t (source), c (counts), u (result), w, k.
            let shift = match op { 0x45 => 0xd2, 0x46 => 0xe2, _ => 0xf2 };
            let (t, c, u, w, k) = (free[0], free[1], free[2], free[3], free[4]);
            a.spill(&[t, c, u, w, k]);
            let half = |a: &mut Asm| -> Option<()> {
                for i in 0..4u8 {
                    a.movaps(w, t)?;
                    a.sse(Some(0x66), false, 1, 0x70, k, Op::X(c), Some(i))?; // pshufd k, c: count i in dword 0
                    a.sse(Some(0x66), false, 2, 0x35, k, Op::X(k), None)?; // pmovzxdq k, k
                    a.sse(Some(0x66), false, 1, shift, w, Op::X(k), None)?;
                    if i == 0 {
                        a.movaps(u, w)?;
                    } else {
                        a.sse(Some(0x66), false, 3, 0x0e, u, Op::X(w), Some(3 << (2 * i)))?; // pblendw u, w
                    }
                }
                Some(())
            };
            if v.l {
                a.enter();
                a.bank_load(t, src1);
                if mem.is_none() {
                    a.bank_load(c, rm?);
                }
                a.leave();
                if mem.is_some() {
                    a.load(c, 16, 16)?;
                }
                half(&mut a)?;
                a.enter();
                a.bank_store(dst, u);
                a.leave();
            }
            a.movaps(t, src1)?;
            match rm {
                Some(r) => a.movaps(c, r)?,
                None => a.load(c, 16, 0)?,
            }
            half(&mut a)?;
            a.movaps(dst, u)?;
            a.enter();
            if !v.l {
                a.bank_zero(dst);
            }
            a.unspill();
            a.leave();
        }
        K::ShiftVarQ => {
            // psllq/psrlq shift both qwords by the low qword of the count: once by each count
            // (the high one moved down by pshufd), the low result's qword kept by movsd. A count
            // above 63 gives zero, as in vpsllvq/vpsrlvq.
            let shift = if op == 0x47 { 0xf3 } else { 0xd3 };
            let (t, u, c) = (free[0], free[1], free[2]);
            a.spill(&[t, u, c]);
            let half = |a: &mut Asm| -> Option<()> {
                a.movaps(u, t)?;
                a.sse(Some(0x66), false, 1, shift, t, Op::X(c), None)?;
                a.sse(Some(0x66), false, 1, 0x70, c, Op::X(c), Some(0xee))?; // pshufd: high count down
                a.sse(Some(0x66), false, 1, shift, u, Op::X(c), None)?;
                a.sse(Some(0xf2), false, 1, 0x10, u, Op::X(t), None) // movsd: the low qword from t
            };
            if v.l {
                a.enter();
                a.bank_load(t, src1);
                if mem.is_none() {
                    a.bank_load(c, rm?);
                }
                a.leave();
                if mem.is_some() {
                    a.load(c, 16, 16)?;
                }
                half(&mut a)?;
                a.enter();
                a.bank_store(dst, u);
                a.leave();
            }
            a.movaps(t, src1)?;
            match rm {
                Some(r) => a.movaps(c, r)?,
                None => a.load(c, 16, 0)?,
            }
            half(&mut a)?;
            a.movaps(dst, u)?;
            a.enter();
            if !v.l {
                a.bank_zero(dst);
            }
            a.unspill();
            a.leave();
        }
        K::Fma if v.w => {
            let spare: Vec<u8> = dead_first((0..16u8).filter(|x| ![Some(v.reg), Some(v.vvvv), rm].contains(&Some(*x))), dead).take(SCRATCH_SLOTS).collect();
            if v.op & 1 == 1 {
                fma_sd(&mut a, v.op, dst, src1, rm, &spare)?;
            } else {
                fma_double(&mut a, v.op, dst, src1, rm, &spare, true, v.l)?;
            }
        }
        K::Fma => {
            // Exactly one rounding, two lanes at a time in double precision: the product of two
            // floats is exact in a double; the sum and its error (TwoSum) are rounded to odd (the
            // last bit set when the sum was inexact), and that rounds to a float as the exact
            // value does, in every rounding mode. Conversions, the product and a first sum run
            // under the guest's MXCSR (DAZ, SNaN and invalid-operation flags as the instruction
            // has them); the TwoSum steps under round-to-nearest (their flags dropped); the final
            // conversion under the guest's MXCSR again (its rounding, FTZ, inexact, under- and
            // overflow). NaN operands: the first of op1, op2, op3 (instruction order), quieted,
            // selected after the arithmetic. With an exception unmasked it does not run: #UD at
            // the guest instruction.
            let scalar = op & 1 != 0;
            let (negate_product, negate_addend) = match op & 0x0e { 8 => (false, false), 0xa => (false, true), 0xc => (true, false), _ => (true, true) };
            // VEX.256: the upper halves the same way afterwards, from the bank (h1 reuses rm3) and
            // the memory operand's second 16 bytes (h3, read before anything is written).
            let spare: Vec<u8> = dead_first((0..16u8).filter(|x| ![Some(v.reg), Some(v.vvvv), rm].contains(&Some(*x))), dead).take(9).collect();
            let (ra, rb, rc, rs, rt, rh, rm3) = (spare[0], spare[1], spare[2], spare[3], spare[4], spare[5], spare[6]);
            let (h2, h3) = (spare[7], spare[8]);
            // Packed, its memory operand (if any) not addressed through RAX (the block's address
            // while `enter`ed): the fast path reads every operand where it is (no loads into
            // registers, six scratch registers), the other three saved and loaded only when a
            // half needs the exact path, out of line after the end.
            let rax_free = mem.is_none_or(|m| m.rip || (m.base != Some(0) && m.index != Some(0)));
            let direct = !scalar && rax_free && env_fma_mem_on();
            let mut saved = vec![ra, rb, rc, rs, rt, rh];
            if !direct && (mem.is_some() || v.l) {
                saved.push(rm3);
            }
            if !direct && v.l {
                saved.extend([h2, h3]);
            }
            a.spill(&saved);
            let movd_from_stack = |a: &mut Asm, x: u8| {
                let mut bytes = vec![0x66];
                if x >= 8 {
                    bytes.push(0x44);
                }
                bytes.extend_from_slice(&[0x0f, 0x6e, 0x44 | (x & 7) << 3, 0x24, 0xe8]);
                a.raw(&bytes); // movd x, [rsp-24]
            };
            if !a.masked {
            a.raw(&[0x48, 0x89, 0x4c, 0x24, 0xf0]); // mov [rsp-16], rcx
            a.raw(&[0x0f, 0xae, 0x5c, 0x24, 0xe8]); // stmxcsr [rsp-24]
            movd_from_stack(&mut a, rt);
            a.raw(&[0xb9, 0x80, 0x1f, 0, 0]); // mov ecx, 0x1f80
            a.sse(Some(0x66), false, 1, 0x6e, ra, Op::G(1), None)?; // movd ra, ecx
            a.sse(Some(0x66), false, 1, 0xdb, rt, Op::X(ra), None)?; // pand
            a.sse(Some(0x66), false, 1, 0x76, rt, Op::X(ra), None)?; // pcmpeqd: all masks set
            a.sse(Some(0x66), false, 1, 0xd7, 1, Op::X(rt), None)?; // pmovmskb ecx, rt
            a.raw(&[0x8d, 0x89, 0x01, 0x00, 0xff, 0xff]); // lea ecx, [rcx-0xffff] (flags kept)
            a.raw(&[0xe3, 0x07]); // jrcxz past the #UD
            a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
            let ud = a.code.len();
            a.raw(&[0x0f, 0x0b]); // ud2: shown at the guest instruction
            a.faults.push((ud, a.spilled.clone()));
            a.stay_out.push(ud);
            a.raw(&[0x48, 0x8b, 0x4c, 0x24, 0xf0]); // mov rcx, [rsp-16]
            }
            let (o1, o2) = (dst, src1);
            if direct {
                let src3 = |high: bool| if mem.is_some() { Src::M(if high { 16 } else { 0 }) } else { rm.map_or(Src::X(0), |r| if high { Src::Bank(r) } else { Src::X(r) }) };
                let (s1, s2) = (Src::X(o1), Src::X(o2));
                let (u1, u2) = (Src::Bank(o1), Src::Bank(o2));
                let order = |x1: Src, x2: Src, x3: Src| match op >> 4 { 9 => (x1, x3, x2), 0xa => (x2, x1, x3), _ => (x2, x3, x1) };
                // the memory operand's last eight bytes read first: no fault after dst is written
                if v.l && mem.is_some() {
                    a.load(ra, 8, 24)?;
                }
                let (fa, fb, fc) = order(s1, s2, src3(false));
                let slow_lo = fma_half_fast(&mut a, [ra, rb, rc, rs, rt, rh], fa, fb, fc, negate_product, negate_addend)?;
                a.movaps(dst, rt)?;
                a.enter();
                let mut slow_hi = None;
                if v.l {
                    let (fa, fb, fc) = order(u1, u2, src3(true));
                    slow_hi = Some(fma_half_fast(&mut a, [ra, rb, rc, rs, rt, rh], fa, fb, fc, negate_product, negate_addend)?);
                    a.bank_store(dst, rt);
                } else {
                    a.bank_zero(dst);
                }
                let saved_spill = a.spilled.clone();
                a.unspill();
                a.leave();
                let to_done = a.code.len() + 1;
                a.raw(&[0xe9, 0, 0, 0, 0]); // jmp done
                let mut to_done_more = Vec::new();
                // the lower half's exact path: the whole instruction as before
                aim_here(&mut a, slow_lo)?;
                (a.left, a.entered) = (None, None);
                a.spilled = saved_spill.clone();
                a.enter();
                let mut extra = Vec::new();
                if mem.is_some() || v.l {
                    extra.push(rm3);
                }
                if v.l {
                    extra.extend([h2, h3]);
                }
                a.spill_more(&extra, 6);
                a.leave();
                if v.l && mem.is_some() {
                    a.load(h3, 16, 16)?;
                }
                let o3 = if mem.is_some() { a.load(rm3, 16, 0)?; rm3 } else { rm? };
                fma_half(&mut a, [ra, rb, rc, rs, rt, rh], o1, o2, o3, op, negate_product, negate_addend)?;
                a.movaps(dst, rt)?;
                a.enter();
                if v.l {
                    a.bank_load(rm3, o1);
                    a.bank_load(h2, o2);
                    if mem.is_none() {
                        a.bank_load(h3, rm?);
                    }
                    fma_half(&mut a, [ra, rb, rc, rs, rt, rh], rm3, h2, h3, op, negate_product, negate_addend)?;
                    a.bank_store(dst, rt);
                } else {
                    a.bank_zero(dst);
                }
                a.unspill();
                a.leave();
                to_done_more.push(a.code.len() + 1);
                a.raw(&[0xe9, 0, 0, 0, 0]); // jmp done
                // the upper half's exact path (the lower half is done, RAX at the block)
                if let Some(slow_hi) = slow_hi {
                    aim_here(&mut a, slow_hi)?;
                    (a.left, a.entered) = (None, None);
                    a.spilled = saved_spill;
                    a.spill_more(&[rm3, h2, h3], 6);
                    a.bank_load(rm3, o1);
                    a.bank_load(h2, o2);
                    match (mem.is_some(), rm) {
                        (true, _) => a.load(h3, 16, 16)?,
                        (false, Some(r)) => a.bank_load(h3, r),
                        (false, None) => return None,
                    }
                    fma_half(&mut a, [ra, rb, rc, rs, rt, rh], rm3, h2, h3, op, negate_product, negate_addend)?;
                    a.bank_store(dst, rt);
                    a.unspill();
                    a.leave();
                    to_done_more.push(a.code.len() + 1);
                    a.raw(&[0xe9, 0, 0, 0, 0]); // jmp done
                }
                (a.left, a.entered) = (None, None);
                aim_here(&mut a, to_done)?;
                for f in to_done_more {
                    aim_here(&mut a, f)?;
                }
                return Some(Lowered { code: a.code, boundaries: a.boundaries, faults: a.faults, zeroed: a.zeroed, stored: a.stored, stay_out: a.stay_out });
            }
            if v.l && mem.is_some() {
                a.load(h3, 16, 16)?;
            }
            let o3 = if mem.is_some() { a.load(rm3, if scalar { 4 } else { 16 }, 0)?; rm3 } else { rm? };
            fma_half(&mut a, [ra, rb, rc, rs, rt, rh], o1, o2, o3, op, negate_product, negate_addend)?;
            if scalar {
                a.sse(Some(0xf3), false, 1, 0x10, dst, Op::X(rt), None)?; // movss: op1's upper elements kept
            } else {
                a.movaps(dst, rt)?;
            }
            a.enter();
            if v.l {
                // The bank still holds every operand's upper half (only dst's low half is written).
                a.bank_load(rm3, o1);
                a.bank_load(h2, o2);
                if mem.is_none() {
                    a.bank_load(h3, rm?);
                }
                fma_half(&mut a, [ra, rb, rc, rs, rt, rh], rm3, h2, h3, op, negate_product, negate_addend)?;
                a.bank_store(dst, rt);
            } else {
                a.bank_zero(dst);
            }
            a.unspill();
            a.leave();
        }
        K::ShiftImm => {
            // dst (vvvv) = src (rm) shifted, each lane alike; the upper lane through the bank.
            let (d, src, s0) = (v.vvvv, rm?, free[0]);
            if v.l {
                a.spill(&[s0]);
            }
            a.movaps(d, src)?;
            a.sse(Some(0x66), false, 1, op, v.reg, Op::X(d), v.imm)?;
            a.enter();
            if v.l {
                a.bank_load(s0, src);
                a.sse(Some(0x66), false, 1, op, v.reg, Op::X(s0), v.imm)?;
                a.bank_store(d, s0);
            } else {
                a.bank_zero(d);
            }
            a.unspill();
            a.leave();
        }
        K::ExtractLane => {
            let high = v.imm? & 1 != 0;
            match v.rm {
                Rm::Reg(r) => {
                    if high {
                        a.enter();
                        a.bank_load(r, dst);
                        a.bank_zero(r);
                        a.leave();
                    } else {
                        a.movaps(r, dst)?;
                        a.enter();
                        a.bank_zero(r);
                        a.leave();
                    }
                }
                Rm::Mem(_) if high => {
                    let s0 = free[0];
                    a.spill(&[s0]);
                    a.enter();
                    a.bank_load(s0, dst);
                    a.leave();
                    a.sse(None, false, 1, 0x11, s0, Op::M(0), None)?;
                    a.enter();
                    a.unspill();
                    a.leave();
                }
                Rm::Mem(_) => a.sse(None, false, 1, 0x11, dst, Op::M(0), None)?,
            }
        }
        K::PermQ => {
            // Both source halves into scratch registers first (a memory source faults before
            // any write), then each destination half is two qwords chosen by the immediate.
            let imm = v.imm?;
            let (lo, hi, t0, t1) = (free[0], free[1], free[2], free[3]);
            a.spill(&[lo, hi, t0, t1]);
            match v.rm {
                Rm::Mem(_) => {
                    a.load(lo, 16, 0)?;
                    a.load(hi, 16, 16)?;
                }
                Rm::Reg(r) => {
                    a.movaps(lo, r)?;
                    a.enter();
                    a.bank_load(hi, r);
                    a.leave();
                }
            }
            let pick = |q: u8| if q < 2 { (lo, q) } else { (hi, q - 2) };
            for (t, shift) in [(t0, 0), (t1, 4)] {
                let ((ra, ia), (rb, ib)) = (pick(imm >> shift & 3), pick(imm >> (shift + 2) & 3));
                a.movaps(t, ra)?;
                a.sse(Some(0x66), false, 1, 0xc6, t, Op::X(rb), Some(ia | ib << 1))?; // shufpd
            }
            a.movaps(dst, t0)?;
            a.enter();
            a.bank_store(dst, t1);
            a.unspill();
            a.leave();
        }
        K::PermD => {
            // Table (r/m) and indices (vvvv) into scratch registers first (a memory table
            // faults before any write). Each result dword is the table dword its index's low
            // three bits name: for k = 0..7, the lanes whose index equals k take table dword k
            // (broadcast with pshufd), selected by pcmpeqd masks. Integer operations only.
            let (tlo, thi, ilo, ihi, k, ones, ahi, t, m) = (free[0], free[1], free[2], free[3], free[4], free[5], free[6], free[7], free[8]);
            a.spill(&[tlo, thi, ilo, ihi, k, ones, ahi, t, m]);
            match v.rm {
                Rm::Mem(_) => {
                    a.load(tlo, 16, 0)?;
                    a.load(thi, 16, 16)?;
                }
                Rm::Reg(r) => a.movaps(tlo, r)?,
            }
            a.movaps(ilo, src1)?;
            a.enter();
            if let Rm::Reg(r) = v.rm {
                a.bank_load(thi, r);
            }
            a.bank_load(ihi, src1);
            a.leave();
            let i = |a: &mut Asm, op: u8, d: u8, r: u8| a.sse(Some(0x66), false, 1, op, d, Op::X(r), None);
            i(&mut a, 0x76, ones, ones)?; // pcmpeqd: all ones
            a.movaps(t, ones)?;
            a.sse(Some(0x66), false, 1, 0x72, 2, Op::X(t), Some(29))?; // psrld 29: 7
            i(&mut a, 0xdb, ilo, t)?;
            i(&mut a, 0xdb, ihi, t)?;
            i(&mut a, 0xef, k, k)?;
            i(&mut a, 0xef, dst, dst)?;
            i(&mut a, 0xef, ahi, ahi)?;
            for j in 0..8u8 {
                let table = if j < 4 { tlo } else { thi };
                a.sse(Some(0x66), false, 1, 0x70, t, Op::X(table), Some((j & 3) * 0x55))?; // pshufd
                for (idx, acc) in [(ilo, dst), (ihi, ahi)] {
                    a.movaps(m, idx)?;
                    i(&mut a, 0x76, m, k)?; // pcmpeqd
                    i(&mut a, 0xdb, m, t)?; // pand
                    i(&mut a, 0xeb, acc, m)?; // por
                }
                if j < 7 {
                    i(&mut a, 0xfa, k, ones)?; // psubd: k + 1
                }
            }
            a.enter();
            a.bank_store(dst, ahi);
            a.unspill();
            a.leave();
        }
        K::CvtPh => {
            // The source halves into a scratch register first (a memory source faults before
            // any write); the upper result (VEX.256: halves 4..7) is made first and held.
            let (sc, x, s, e, m1, m2, c, t, h) = (free[0], free[1], free[2], free[3], free[4], free[5], free[6], free[7], free[8]);
            a.spill(&[sc, x, s, e, m1, m2, c, t, h]);
            let src = match v.rm {
                Rm::Mem(_) => {
                    a.load(sc, if v.l { 16 } else { 8 }, 0)?;
                    sc
                }
                Rm::Reg(r) => r,
            };
            let widen = |a: &mut Asm, op: u8| -> Option<()> {
                a.movaps(x, src)?;
                a.sse(Some(0x66), false, 1, 0xef, t, Op::X(t), None)?; // pxor
                a.sse(Some(0x66), false, 1, op, x, Op::X(t), None) // punpck[lh]wd x, 0
            };
            if v.l {
                widen(&mut a, 0x69)?;
                cvtph_dwords(&mut a, x, s, e, m1, m2, c, t)?;
                a.movaps(h, x)?;
            }
            widen(&mut a, 0x61)?;
            cvtph_dwords(&mut a, x, s, e, m1, m2, c, t)?;
            a.movaps(dst, x)?;
            a.enter();
            if v.l {
                a.bank_store(dst, h);
            } else {
                a.bank_zero(dst);
            }
            a.unspill();
            a.leave();
        }
        K::InsertLane => {
            // The new lane first into a scratch register (a memory source faults before any
            // write), then dst = src1 with that lane replaced.
            let high = v.imm? & 1 != 0;
            let s0 = free[0];
            a.spill(&[s0]);
            match v.rm {
                Rm::Mem(_) => a.load(s0, 16, 0)?,
                Rm::Reg(r) => a.movaps(s0, r)?,
            }
            if high {
                a.movaps(dst, src1)?;
                a.enter();
                a.bank_store(dst, s0);
            } else {
                a.movaps(dst, s0)?;
                a.enter();
                a.bank_load(s0, src1);
                a.bank_store(dst, s0);
            }
            a.unspill();
            a.leave();
        }
        K::MaskLoad | K::MaskStore => {
            // element size: vmaskmovps / vpmaskmovd dwords, vmaskmovpd / vpmaskmovq qwords
            let quad = v.op == 0x2d || v.op == 0x2f || (v.op >= 0x8c && v.w);
            let (size, n) = if quad { (8i32, 2u8) } else { (4, 4) };
            let load = v.k == K::MaskLoad;
            // mask high half, data high half (store) or the result halves (load), the test lane
            let (mhi, hi, lo, t) = (free[0], free[1], free[2], free[3]);
            let scratch: Vec<u8> = if load { vec![mhi, hi, lo, t] } else { vec![mhi, hi, t] };
            a.spill(&scratch);
            if v.l {
                a.enter();
                a.bank_load(mhi, src1);
                if !load {
                    a.bank_load(hi, dst);
                }
                a.leave();
            }
            if load {
                a.sse(Some(0x66), false, 1, 0xef, lo, Op::X(lo), None)?; // pxor
                a.sse(Some(0x66), false, 1, 0xef, hi, Op::X(hi), None)?;
            }
            for half in 0..if v.l { 2u8 } else { 1 } {
                let mask = if half == 0 { src1 } else { mhi };
                for i in 0..n {
                    let offset = (half as i32 * n as i32 + i as i32) * size;
                    // the element's sign: dword i, or a qword's high dword
                    let sign = if quad { 2 * i + 1 } else { i };
                    if load {
                        let acc = if half == 0 { lo } else { hi };
                        // pinsrd / pinsrq acc, [element], i
                        a.if_sign(mask, sign, t, |a| a.sse(Some(0x66), quad, 3, 0x22, acc, Op::M(offset), Some(i)))?;
                    } else {
                        let data = if half == 0 { dst } else { hi };
                        // extractps / pextrq [element], data, i
                        a.if_sign(mask, sign, t, |a| a.sse(Some(0x66), quad, 3, if quad { 0x16 } else { 0x17 }, data, Op::M(offset), Some(i)))?;
                    }
                }
            }
            if load {
                a.movaps(dst, lo)?;
                a.enter();
                if v.l {
                    a.bank_store(dst, hi);
                } else {
                    a.bank_zero(dst);
                }
            } else {
                a.enter();
            }
            a.unspill();
            a.leave();
        }
        K::Perm2 => {
            // The four source lanes in registers first (a memory source is read whole, before
            // any write), then each destination lane: imm[1:0] / imm[5:4] pick, imm[3] / imm[7]
            // zero.
            let imm = v.imm?;
            let (ahi, blo, bhi, rlo, rhi) = (free[0], free[1], free[2], free[3], free[4]);
            a.spill(&[ahi, blo, bhi, rlo, rhi]);
            if let Rm::Mem(_) = v.rm {
                a.load(blo, 16, 0)?;
                a.load(bhi, 16, 16)?;
            }
            a.enter();
            a.bank_load(ahi, src1);
            if let Rm::Reg(r) = v.rm {
                a.bank_load(bhi, r);
            }
            a.leave();
            if let Rm::Reg(r) = v.rm {
                a.movaps(blo, r)?;
            }
            let pick = |q: u8| [src1, ahi, blo, bhi][q as usize & 3];
            for (r, shift) in [(rlo, 0), (rhi, 4)] {
                if imm >> shift & 8 != 0 {
                    a.sse(Some(0x66), false, 1, 0xef, r, Op::X(r), None)?; // pxor
                } else {
                    a.movaps(r, pick(imm >> shift))?;
                }
            }
            a.movaps(dst, rlo)?;
            a.enter();
            a.bank_store(dst, rhi);
            a.unspill();
            a.leave();
        }
        K::TestFp { double } if v.l => {
            test256(&mut a, dst, rm, &free, Some(double))?;
        }
        K::TestFp { double } => {
            // ZF = no element has the sign bit in both, CF = none in src2 but not in src1; AF OF
            // PF SF = 0: ptest of src1 against src2 with all but the sign bits cleared.
            let (s0, s1) = (free[0], free[1]);
            let scratch = [s0, s1];
            a.spill(&scratch[..if mem.is_some() { 2 } else { 1 }]);
            a.sse(Some(0x66), false, 1, 0x76, s0, Op::X(s0), None)?; // pcmpeqd: all ones
            if double {
                a.sse(Some(0x66), false, 1, 0x73, 6, Op::X(s0), Some(63))?; // psllq 63
            } else {
                a.sse(Some(0x66), false, 1, 0x72, 6, Op::X(s0), Some(31))?; // pslld 31
            }
            let b = if mem.is_some() { a.load(s1, 16, 0)?; s1 } else { rm? };
            a.sse(Some(0x66), false, 1, 0xdb, s0, Op::X(b), None)?; // pand
            a.sse(Some(0x66), false, 2, 0x17, dst, Op::X(s0), None)?; // ptest
            a.enter();
            a.unspill();
            a.leave();
        }
        K::Widen { mem: bytes } if v.l => {
            // VEX.256: the whole source (2 × `bytes`, one read that faults before anything is
            // written) into a scratch register; the upper half of the result widens its upper
            // `bytes`, moved down with psrldq.
            let (s0, s1) = (free[0], free[1]);
            a.spill(&[s0, s1]);
            match v.rm {
                Rm::Reg(r) => a.movaps(s0, r)?,
                Rm::Mem(_) => a.load(s0, 2 * bytes, 0)?,
            }
            a.movaps(s1, s0)?;
            a.sse(Some(0x66), false, 1, 0x73, 3, Op::X(s1), Some(bytes))?; // psrldq
            a.sse(p, false, 2, op, s1, Op::X(s1), None)?;
            a.sse(p, false, 2, op, dst, Op::X(s0), None)?;
            a.enter();
            a.bank_store(dst, s1);
            a.unspill();
            a.leave();
        }
        K::Widen { .. } => {
            // SSE4.1 pmovsx/pmovzx: the memory form reads exactly the bytes the VEX form reads,
            // and faults before writing its destination.
            let source = match v.rm { Rm::Reg(r) => Op::X(r), Rm::Mem(_) => Op::M(0) };
            a.sse(p, false, 2, op, dst, source, None)?;
            a.enter();
            a.bank_zero(dst);
            a.leave();
        }
        K::Insert { .. } => {
            let s0 = free[0];
            let (source, sse_map) = match v.rm { Rm::Reg(r) => (Op::G(r), map), Rm::Mem(_) => (Op::M(0), map) };
            // A memory source may fault: with dst != src1 the element goes in through a scratch
            // register, so the destination is untouched at the fault.
            if dst == src1 || mem.is_none() {
                a.movaps(dst, src1)?;
                a.sse(p, v.w, sse_map, op, dst, source, v.imm)?;
            } else {
                a.spill(&[s0]);
                a.movaps(s0, src1)?;
                a.sse(p, v.w, sse_map, op, s0, source, v.imm)?;
                a.movaps(dst, s0)?;
            }
            a.enter();
            a.unspill();
            a.bank_zero(dst);
            a.leave();
        }
        // extractps: VEX.W is ignored (the result is 32 bits, zero-extended in a register).
        K::Extract { .. } => match v.rm {
            Rm::Reg(r) if op == 0x17 => a.sse(p, false, 3, op, dst, Op::G(r), v.imm)?,
            Rm::Reg(r) => a.sse(p, v.w, 3, op, dst, Op::G(r), v.imm)?,
            Rm::Mem(_) => a.sse(p, v.w, 3, op, dst, Op::M(0), v.imm)?,
        },
        K::MovFromX => match v.rm {
            Rm::Reg(r) => a.sse(Some(0x66), v.w, 1, 0x7e, dst, Op::G(r), None)?,
            Rm::Mem(_) => a.sse(Some(0x66), v.w, 1, 0x7e, dst, Op::M(0), None)?,
        },
        K::CvtSi => {
            let s0 = free[0];
            let source = match v.rm { Rm::Reg(r) => Op::G(r), Rm::Mem(_) => Op::M(0) };
            // A register source cannot fault; a memory source faults before `cvtsi2s*` writes.
            let direct = dst == src1 || mem.is_none();
            if direct {
                a.movaps(dst, src1)?;
                a.sse(p, v.w, 1, 0x2a, dst, source, None)?;
            } else {
                a.spill(&[s0]);
                a.movaps(s0, src1)?;
                a.sse(p, v.w, 1, 0x2a, s0, source, None)?;
                a.movaps(dst, s0)?;
            }
            a.enter();
            a.bank_zero(dst);
            a.unspill();
            a.leave();
        }
        K::Broadcast { size } => {
            let s0 = free[0];
            let element = size & 0x3f;
            let integer = size & 0x40 != 0;
            match (element, v.rm) {
                (16, Rm::Mem(_)) => a.sse(Some(0xf3), false, 1, 0x6f, dst, Op::M(0), None)?,
                (16, _) => return None,
                (4 | 8, Rm::Mem(_)) => a.load(dst, element, 0)?,
                (1, Rm::Mem(_)) => a.sse(Some(0x66), false, 3, 0x20, dst, Op::M(0), Some(0))?, // pinsrb dst, m8, 0
                (2, Rm::Mem(_)) => a.sse(Some(0x66), false, 1, 0xc4, dst, Op::M(0), Some(0))?, // pinsrw dst, m16, 0
                (_, Rm::Reg(r)) => a.movaps(dst, r)?,
                _ => return None,
            }
            match element {
                4 if !integer => a.sse(None, false, 1, 0xc6, dst, Op::X(dst), Some(0))?, // shufps
                4 => a.sse(Some(0x66), false, 1, 0x70, dst, Op::X(dst), Some(0))?, // pshufd
                8 => a.sse(Some(0x66), false, 1, 0x6c, dst, Op::X(dst), None)?, // punpcklqdq
                2 => {
                    a.sse(Some(0xf2), false, 1, 0x70, dst, Op::X(dst), Some(0))?; // pshuflw
                    a.sse(Some(0x66), false, 1, 0x6c, dst, Op::X(dst), None)?;
                }
                1 => {
                    a.spill(&[s0]);
                    a.sse(Some(0x66), false, 1, 0xef, s0, Op::X(s0), None)?; // pxor: zero mask
                    a.sse(Some(0x66), false, 2, 0x00, dst, Op::X(s0), None)?; // pshufb
                }
                _ => {}
            }
            a.enter();
            if v.l {
                a.bank_store(dst, dst);
            } else {
                a.bank_zero(dst);
            }
            a.unspill();
            a.leave();
        }
        K::ZeroUpper if a.known == 0xffff => a.zeroed = 0xffff,
        // a few entries left (the others known zero or dead after it): plain qword stores
        K::ZeroUpper if (!a.known).count_ones() <= 6 => {
            a.enter();
            for entry in 0..16 {
                a.bank_zero(entry);
            }
            a.leave();
            (a.zeroed, a.stored) = (0xffff, 0);
        }
        K::ZeroUpper => {
            let s0 = 0u8;
            a.spill(&[s0]);
            a.sse(Some(0x66), false, 1, 0xef, s0, Op::X(s0), None)?;
            a.enter();
            for entry in 0..16 {
                a.bank_store(entry, s0);
            }
            a.unspill();
            a.leave();
            (a.zeroed, a.stored) = (0xffff, 0);
        }
    }
    Some(Lowered { code: a.code, boundaries: a.boundaries, faults: a.faults, zeroed: a.zeroed, stored: a.stored, stay_out: a.stay_out })
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENV: Env = Env { tls_index_ptr: 0x1_4000_1234, bank: 0x100, scratch: 0x200, teb: None };

    #[test]
    fn a_known_zero_upper_half_is_not_zeroed_again() {
        let l = |bytes: &[u8], known: u16| lower_with(&decode(bytes).unwrap(), &ENV, 0x10_0000, 0x10_0000 + bytes.len(), known).unwrap();
        // vmovaps xmm1, xmm2: movaps alone when xmm1's upper half is known zero
        let unknown = l(&[0xc5, 0xf8, 0x28, 0xca], 0);
        let known = l(&[0xc5, 0xf8, 0x28, 0xca], 1 << 1);
        assert_eq!(known.code, [0x0f, 0x28, 0xca]);
        assert!(unknown.code.len() > known.code.len() + 30);
        assert_eq!((unknown.zeroed, unknown.stored, known.zeroed, known.stored), (1 << 1, 0, 1 << 1, 0));
        assert_eq!(known_after(0, &unknown), 1 << 1);
        // another register's known bit does not spare xmm1's zeros
        assert_eq!(l(&[0xc5, 0xf8, 0x28, 0xca], 1 << 2).code, unknown.code);
        // vaddps xmm1, xmm1, xmm2 (one SSE instruction)
        assert_eq!(l(&[0xc5, 0xf0, 0x58, 0xca], 1 << 1).code, [0x0f, 0x58, 0xca]);
        // vmovups ymm1, ymm2: stores xmm1's upper half
        let wide = l(&[0xc5, 0xfc, 0x10, 0xca], 0xffff);
        assert_eq!((wide.zeroed, wide.stored), (0, 1 << 1));
        assert_eq!(known_after(0xffff, &wide), 0xffff & !(1 << 1));
        // vzeroupper: nothing when every upper half is known zero; else all 16 stored as zero
        let all = l(&[0xc5, 0xf8, 0x77], 0xffff);
        assert!(all.code.is_empty());
        assert_eq!(known_after(0, &l(&[0xc5, 0xf8, 0x77], 0)), 0xffff);
        assert_eq!(known_after(0, &l(&[0xc5, 0xf8, 0x77], 0x7fff)), 0xffff);
        assert!(!l(&[0xc5, 0xf8, 0x77], 0x7fff).code.is_empty());
    }

    #[test]
    fn decodes_the_hot_title_forms() {
        let d = |bytes: &[u8]| decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?}"));
        // vmovdqu ymm0, [r14+rax*4] ; vpshufb ymm0, ymm0, ymm2 ; vpor ymm1, ymm1, [rcx+0xe0]
        let v = d(&[0xc4, 0xc1, 0x7e, 0x6f, 0x04, 0x86]);
        assert_eq!((v.len, v.l, v.reg), (6, true, 0));
        assert_eq!(v.rm, Rm::Mem(Mem { base: Some(14), index: Some(0), scale: 2, disp: 0, rip: false }));
        assert_eq!(d(&[0xc4, 0xe2, 0x7d, 0x00, 0xc2]).len, 5);
        assert_eq!(d(&[0xc5, 0xf5, 0xeb, 0x89, 0xe0, 0, 0, 0]).len, 8);
        // vbroadcastss xmm1, [rip+X] ; vcvtsd2ss xmm0, xmm0, xmm0 ; vucomiss xmm0, [rip+X]
        assert!(d(&[0xc4, 0xe2, 0x79, 0x18, 0x0d, 1, 2, 3, 4]).rm != Rm::Reg(0));
        assert_eq!(d(&[0xc5, 0xfb, 0x5a, 0xc0]).len, 4);
        assert_eq!(d(&[0xc5, 0xf8, 0x2e, 0x05, 1, 2, 3, 4]).len, 8);
        // vcvttsd2si rax, [rcx] (W1) ; vzeroupper ; vptest ymm0, ymm1
        assert!(d(&[0xc4, 0xe1, 0xfb, 0x2c, 0x01]).w);
        assert_eq!(d(&[0xc5, 0xf8, 0x77]).len, 3);
        assert_eq!(d(&[0xc4, 0xe2, 0x7d, 0x17, 0xc1]).len, 5);
        // Refused: vzeroall, vmovntps with a register operand (reserved), VEX.256 scalar FMA, vpunpcklbw with
        // a used vvvv in a unary form (vpabsb ymm0, ymm1 with vvvv != 1111).
        assert!(decode(&[0xc5, 0xfc, 0x77]).is_none());
        assert!(decode(&[0xc5, 0xfc, 0x2b, 0xc1]).is_none());
        // vpermq ymm0, ymm1, 0x4e is lowered (vpermq_selects_qwords_across_lanes); VEX.128 and
        // W0 forms are reserved.
        assert!(decode(&[0xc4, 0xe3, 0xfd, 0x00, 0xc1, 0x4e]).is_some());
        assert!(decode(&[0xc4, 0xe3, 0xf9, 0x00, 0xc1, 0x4e]).is_none());
        assert!(decode(&[0xc4, 0xe3, 0x7d, 0x00, 0xc1, 0x4e]).is_none());
        assert!(decode(&[0xc4, 0xe2, 0x7d, 0xa9, 0xc1]).is_none()); // vfmadd213ss with VEX.L = 1
        assert!(decode(&[0xc4, 0xe2, 0x75, 0x1c, 0xc1]).is_none());
        // [rsp-8] refused, [rsp+8] admitted.
        assert!(decode(&[0xc5, 0xfa, 0x10, 0x44, 0x24, 0xf8]).is_none());
        assert!(decode(&[0xc5, 0xfa, 0x10, 0x44, 0x24, 0x08]).is_some());
    }

    #[test]
    fn vex256_aligned_memory_forms_check_32_byte_alignment_first() {
        // vmovntps [rcx+0x80], ymm0 (title 0x4d9f6d7), vmovaps ymm1, [rdx], vmovdqa [r8+rax*2], ymm3,
        // vmovntdq [rcx], xmm2: admitted; the VEX.256 ones begin (after the spill) with
        // mov [rsp-16], rcx; lea rcx, [operand], and fault at an exact-state point first.
        let forms: [&[u8]; 4] = [&[0xc5, 0xfc, 0x2b, 0x81, 0x80, 0, 0, 0], &[0xc5, 0xfc, 0x28, 0x0a],
            &[0xc4, 0xc1, 0x7d, 0x7f, 0x1c, 0x40], &[0xc5, 0xf9, 0xe7, 0x11]];
        for (i, bytes) in forms.iter().enumerate() {
            let v = decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?}"));
            let low = lower(&v, &ENV, 0x1000, 0x2000).unwrap();
            let lea = low.code.windows(2).position(|w| w[1] == 0x8d && w[0] & 0xf8 == 0x48);
            if v.l {
                let lea = lea.unwrap_or_else(|| panic!("no lea in {bytes:02x?}"));
                assert!(low.code[..lea].ends_with(&[0x48, 0x89, 0x4c, 0x24, 0xf0]), "{bytes:02x?}");
                // movaps from operand + 8 (the #GP) is the first recorded memory access.
                let first = low.faults.first().unwrap().0;
                assert!(first > lea && low.code[first..first + 6].contains(&0x28), "{bytes:02x?}");
            } else {
                assert_eq!(i, 3);
                assert!(lea.is_none());
            }
        }
        // The 66 0F E7 register form and VEX.256 vmovntdq register forms are reserved.
        assert!(decode(&[0xc5, 0xfd, 0xe7, 0xc1]).is_none());
    }

    #[test]
    fn rsp_index_operands_are_checked_at_or_above_rsp_first() {
        // Bink 0xf3b8: vpaddw xmm2, xmm1, [rsp+rax+0x170]; 0xf37d: vmovdqu xmm0, [rsp+rax].
        for bytes in [&[0xc5u8, 0xf1, 0xfd, 0x94, 0x04, 0x70, 0x01, 0, 0][..], &[0xc5, 0xfa, 0x6f, 0x04, 0x04]] {
            let v = decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?}"));
            let low = lower(&v, &ENV, 0x1000, 0x2000).unwrap();
            // lea rcx, [rax*1 + disp32], then the ud2 recorded as the first fault point.
            let lea = low.code.windows(3).position(|w| w == [0x48, 0x8d, 0x0c]).unwrap();
            let ud = low.faults[0].0;
            assert!(ud > lea && low.code[ud..ud + 2] == [0x0f, 0x0b], "{bytes:02x?}");
            assert_eq!(low.faults[0].1.len(), 1); // the spilled register is put back there
        }
        // [rsp-8] stays refused; [rsp+8] needs no check.
        assert!(decode(&[0xc5, 0xfa, 0x6f, 0x44, 0x24, 0xf8]).is_none());
        let v = decode(&[0xc5, 0xfa, 0x6f, 0x44, 0x24, 0x08]).unwrap();
        assert!(!lower(&v, &ENV, 0x1000, 0x2000).unwrap().code.windows(2).any(|w| w == [0x0f, 0x0b]));
    }

    #[test]
    fn vpermq_selects_qwords_across_lanes() {
        // vpermq ymm1, ymm2, 0xd8 (title 0x248ea21): dst = q0 q2 | q1 q3, from xmm2 and its bank
        // entry; the low half by shufpd, the high half to dst's bank entry.
        let v = decode(&[0xc4, 0xe3, 0xfd, 0x00, 0xca, 0xd8]).unwrap();
        let low = lower(&v, &ENV, 0x1000, 0x2000).unwrap();
        assert_eq!(low.code.windows(2).filter(|w| *w == [0x0f, 0xc6]).count(), 2, "{:02x?}", low.code);
        // A memory source: both halves are loaded before anything is written.
        let v = decode(&[0xc4, 0xe3, 0xfd, 0x00, 0x0e, 0x1b]).unwrap();
        let low = lower(&v, &ENV, 0x1000, 0x2000).unwrap();
        assert_eq!(low.faults.len(), 2);
    }

    #[test]
    fn lowered_code_keeps_rsp_and_marks_memory_accesses() {
        for bytes in [&[0xc4u8, 0xc1, 0x7e, 0x6f, 0x04, 0x86][..], &[0xc5, 0xf5, 0xeb, 0x89, 0xe0, 0, 0, 0], &[0xc5, 0xfc, 0x11, 0x41, 0x20],
            &[0xc4, 0xe2, 0x7d, 0x17, 0x01], &[0xc5, 0xf8, 0x77], &[0xc4, 0xe2, 0x7d, 0x00, 0xc2]] {
            let v = decode(bytes).unwrap();
            let l = lower(&v, &ENV, 0x1000, 0x2000).unwrap();
            assert!(l.boundaries.windows(2).all(|p| p[0] < p[1]));
            for &at in &l.boundaries {
                let c = &l.code[at..];
                assert!(!matches!(c[0], 0x50..=0x5f | 0x9c | 0x9d | 0xe8 | 0xc3), "{bytes:02x?}: {:02x?}", &c[..4.min(c.len())]);
            }
            // Every guest memory access is a recorded fault point; nothing else is.
            let memory = matches!(v.rm, Rm::Mem(_));
            assert_eq!(!l.faults.is_empty(), memory, "{bytes:02x?}");
        }
        // vmovups [rcx+0x20], ymm0: the upper half is stored first, with its scratch register
        // listed for restoration at both stores.
        let v = decode(&[0xc5, 0xfc, 0x11, 0x41, 0x20]).unwrap();
        let l = lower(&v, &ENV, 0x1000, 0x2000).unwrap();
        assert_eq!(l.faults.len(), 2);
        assert!(l.faults.iter().all(|(_, restore)| restore.len() == 1));
    }

    #[test]
    fn fma_231ps_xmm_lowers_with_an_mxcsr_check_and_the_rest_refused() {
        // vfmadd231ps xmm2, xmm3, [rcx+0x10] (as at title 0x4e5f6xx) and a register form.
        for bytes in [&[0xc4, 0xe2, 0x61, 0xb8, 0x51, 0x10][..], &[0xc4, 0x42, 0x39, 0xb8, 0xcf][..]] {
            let v = decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?} does not decode"));
            assert!(is_fma(&v));
            let low = lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0000 + bytes.len()).unwrap();
            // The #UD for an unmasked MXCSR exception is an exact-state point, and so is every
            // memory read: the fast path's two 8-byte conversions and the exact path's load.
            assert!(low.code.windows(2).any(|w| w == [0x0f, 0x0b]));
            assert_eq!(low.faults.len(), 1 + 3 * usize::from(bytes[4] != 0xcf));
        }
        // VEX.256 (title 0x4dce125 vfmadd213ps ymm, ymm, [m256]; 0x4dcdff0's vfmadd231ps ymm): the
        // #UD, the memory operand's last 8 bytes read first, each half's two 8-byte conversions;
        // the exact paths' 16-byte loads out of line. Six scratch registers to put back on the
        // fast path, nine on the exact paths; the fast path's reads all come before dst is
        // written (its first write is the lower half's movaps into dst).
        for bytes in [&[0xc4, 0xe2, 0x65, 0xb8, 0x51, 0x10][..], &[0xc4, 0xe2, 0x7d, 0xa8, 0xc1][..]] {
            let v = decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?} does not decode"));
            assert!(is_fma(&v) && v.l);
            let low = lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0000 + bytes.len()).unwrap();
            assert_eq!(low.faults.len(), if bytes.len() == 6 { 9 } else { 1 });
            assert!(low.faults.iter().all(|(_, spilled)| spilled.len() == 6 || spilled.len() == 9));
            let fast: Vec<usize> = low.faults.iter().filter(|(_, s)| s.len() == 6).map(|f| f.0).collect();
            let exact: Vec<usize> = low.faults.iter().filter(|(_, s)| s.len() == 9).map(|f| f.0).collect();
            assert_eq!((fast.len(), exact.len()), if bytes.len() == 6 { (6, 3) } else { (1, 0) });
            assert!(fast.iter().all(|f| exact.iter().all(|e| f < e)), "exact paths out of line, after the fast path");
            // The upper half is read from and written to the bank.
            let bank_dst = 0x100 + 16 * i32::from(v.reg);
            assert!(low.code.windows(4).any(|w| w == bank_dst.to_le_bytes()));
        }
        // W1 vfmadd231pd: the double forms' own lowering (`fma_double`)
        assert!(decode(&[0xc4, 0xe2, 0xe1, 0xb8, 0x51, 0x10]).is_some_and(|v| v.w && is_fma(&v)));
        // The other forms (title 0x70d879 vfmadd213ps, 0x283dcf vfmadd231ss m32, 0x7ea368
        // vfnmadd231ps) decode; the scalar memory form reads four bytes (movss).
        for bytes in [&[0xc4, 0xe2, 0x71, 0xa8, 0xe0][..], &[0xc4, 0xe2, 0x69, 0xb9, 0x42, 0x1c][..], &[0xc4, 0xe2, 0x79, 0xbc, 0xcc][..]] {
            let v = decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?} does not decode"));
            assert!(is_fma(&v) && v.len == bytes.len());
            let low = lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0000 + bytes.len()).unwrap();
            if bytes[4] == 0x42 {
                assert!(low.code.windows(3).any(|w| w == [0xf3, 0x0f, 0x10] || w == [0xf3, 0x44, 0x0f]));
            }
        }
        assert!(decode(&[0xc4, 0xe2, 0x61, 0x96, 0x51, 0x10]).is_none()); // vfmaddsub132ps
    }

    #[test]
    fn fma_sd_lowers_with_its_refusal_points_and_the_other_w1_forms_stay_refused() {
        // vfmadd213sd xmm0, xmm1, [rip+disp] and vfmadd213sd xmm0, xmm1, xmm2 (title 0x4da43f7's
        // form), vfnmsub231sd xmm9, xmm10, [rcx+0x10].
        for bytes in [&[0xc4, 0xe2, 0xf1, 0xa9, 0x05, 0x10, 0, 0, 0][..], &[0xc4, 0xe2, 0xf1, 0xa9, 0xc2][..],
                      &[0xc4, 0x62, 0xa9, 0xbf, 0x49, 0x10][..]] {
            let v = decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?} does not decode"));
            assert!(is_fma(&v) && v.w && !v.l && v.len == bytes.len());
            let low = lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0000 + bytes.len()).unwrap();
            // MXCSR, operand ranges and the result's checks: three #UD points (plus the read),
            // ten scratch registers to put back at each.
            let reads = usize::from(bytes[4] >> 6 != 3);
            assert_eq!(low.faults.len(), 3 + reads);
            assert!(low.faults.iter().all(|(_, spilled)| spilled.len() == 10));
            assert_eq!(low.code.windows(2).filter(|w| *w == [0x0f, 0x0b]).count(), 3);
            // The memory operand is read as eight bytes (movq).
            if reads == 1 {
                assert!(low.code.windows(3).any(|w| w == [0xf3, 0x0f, 0x7e] || w == [0xf3, 0x44, 0x0f]));
            }
        }
        assert!(decode(&[0xc4, 0xe2, 0xf5, 0xa9, 0xc2]).is_none()); // VEX.256 vfmadd213sd
        // the packed double forms (`fma_double`): the same three #UD points; VEX.256 the range
        // and result checks again for the high halves, thirteen scratch registers
        for (bytes, wide) in [(&[0xc4, 0xe2, 0xf1, 0xa8, 0xc2][..], false), (&[0xc4, 0xe2, 0xf5, 0xa8, 0xc2][..], true),
                              (&[0xc4, 0xe2, 0xfd, 0xac, 0x71, 0x40][..], true)] {
            let v = decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?} does not decode"));
            assert!(is_fma(&v) && v.w && v.l == wide);
            let low = lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0000 + bytes.len()).unwrap();
            assert_eq!(low.code.windows(2).filter(|w| *w == [0x0f, 0x0b]).count(), if wide { 5 } else { 3 }, "{bytes:02x?}");
            assert!(low.faults.iter().all(|(_, spilled)| spilled.len() == if wide { 13 } else { 10 }));
            assert!(low.stay_out.is_empty(), "data-dependent refusals: emulated and resumed after");
        }
    }

    #[test]
    fn conversions_between_widths_lower_with_a_gate_only_where_two_halves_run() {
        // (bytes, gated): vcvtpd2ps xmm, xmm / ymm / m256; vcvtps2pd xmm / ymm; vcvtdq2pd ymm
        // (exact: no gate); vcvttpd2dq ymm; vcvtpd2dq xmm
        for (bytes, gated) in [(&[0xc5, 0xf9, 0x5a, 0xfa][..], false), (&[0xc5, 0xfd, 0x5a, 0xfa][..], true), (&[0xc5, 0x7d, 0x5a, 0x09][..], true),
                               (&[0xc5, 0x78, 0x5a, 0xc7][..], false), (&[0xc5, 0x7c, 0x5a, 0xc7][..], true), (&[0xc5, 0x7e, 0xe6, 0x51, 0x20][..], false),
                               (&[0xc5, 0x7d, 0xe6, 0xda][..], true), (&[0xc5, 0x7b, 0xe6, 0xe2][..], false)] {
            let v = decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?} does not decode"));
            assert_eq!(refuses_unmasked(&v), gated, "{bytes:02x?}");
            assert_eq!(checks_masks(&v), gated, "{bytes:02x?}");
            let low = lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0000 + bytes.len()).unwrap();
            assert_eq!(low.stay_out.len(), usize::from(gated), "{bytes:02x?}");
            let hoisted = lower_facts(&v, &ENV, 0x1_4000_0000, 0x1_4000_0000 + bytes.len(), 0, 0, true).unwrap();
            assert!(hoisted.stay_out.is_empty() && hoisted.code.len() <= low.code.len(), "{bytes:02x?}");
        }
        // vvvv must be 1111
        assert!(decode(&[0xc5, 0xf5, 0x5a, 0xfa]).is_none());
    }

    #[test]
    fn vpextrw_is_sse2_pextrw_with_its_immediate() {
        // vpextrw eax, xmm1, 3 (the title's 0x516886d form) and vpextrw r10d, xmm9, 6.
        let v = decode(&[0xc5, 0xf9, 0xc5, 0xc1, 0x03]).unwrap();
        assert_eq!(v.len, 5);
        assert_eq!(lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0005).unwrap().code, [0x66, 0x0f, 0xc5, 0xc1, 0x03]);
        let v = decode(&[0xc4, 0x41, 0x79, 0xc5, 0xd1, 0x06]).unwrap();
        assert_eq!(lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0006).unwrap().code, [0x66, 0x45, 0x0f, 0xc5, 0xd1, 0x06]);
        // Writing RSP is refused for the stub; VEX.256 and vvvv != 1111 are invalid encodings.
        assert!(writes_rsp(&decode(&[0xc5, 0xf9, 0xc5, 0xe1, 0x03]).unwrap()));
        assert!(decode(&[0xc5, 0xfd, 0xc5, 0xc1, 0x03]).is_none());
        assert!(decode(&[0xc5, 0xf1, 0xc5, 0xc1, 0x03]).is_none());
    }

    #[test]
    fn vex256_widening_runs_each_half_of_the_source_through_sse41() {
        let has = |code: &[u8], seq: &[u8]| code.windows(seq.len()).any(|w| w == seq);
        // vpmovsxdq ymm1, xmm1 (scratch xmm2, xmm3): the source copied, its upper 8 bytes moved
        // down and widened into bank entry 1, the lower 8 widened into xmm1.
        let v = decode(&[0xc4, 0xe2, 0x7d, 0x25, 0xc9]).unwrap();
        let low = lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0005).unwrap();
        assert!(low.faults.is_empty());
        for seq in [
            &[0x0f, 0x28, 0xd1][..], // movaps xmm2, xmm1
            &[0x0f, 0x28, 0xda],     // movaps xmm3, xmm2
            &[0x66, 0x0f, 0x73, 0xdb, 0x08], // psrldq xmm3, 8
            &[0x66, 0x0f, 0x38, 0x25, 0xdb], // pmovsxdq xmm3, xmm3
            &[0x66, 0x0f, 0x38, 0x25, 0xca], // pmovsxdq xmm1, xmm2
            &[&[0xf3, 0x0f, 0x7f, 0x98][..], &(ENV.bank + 16).to_le_bytes()].concat(), // movdqu [rax+bank+16], xmm3
        ] {
            assert!(has(&low.code, &seq), "{seq:02x?} missing from {:02x?}", low.code);
        }
        // vpmovsxbq ymm3, dword [rax] (scratch xmm1, xmm2): the 4 bytes read once, before
        // anything is written (one fault point), the upper half from bytes 2..3.
        let v = decode(&[0xc4, 0xe2, 0x7d, 0x22, 0x18]).unwrap();
        let low = lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0005).unwrap();
        assert_eq!(low.faults.len(), 1);
        for seq in [
            &[0xf3, 0x0f, 0x10, 0x08][..],   // movss xmm1, [rax]
            &[0x66, 0x0f, 0x73, 0xda, 0x02], // psrldq xmm2, 2
            &[0x66, 0x0f, 0x38, 0x22, 0xd2], // pmovsxbq xmm2, xmm2
            &[0x66, 0x0f, 0x38, 0x22, 0xd9], // pmovsxbq xmm3, xmm1
        ] {
            assert!(has(&low.code, seq), "{seq:02x?} missing from {:02x?}", low.code);
        }
        // vpmovzxwd ymm0, xmm2 (the title's most sampled widening form) lowers too.
        let v = decode(&[0xc4, 0xe2, 0x7d, 0x33, 0xc2]).unwrap();
        assert!(lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0005).is_some());
    }

    #[test]
    fn title_sse41_equivalent_forms_decode_and_lower() {
        // Encodings at title 0x53bf290, 0x4d9e0b0, 0x54ff7c6, 0x4d9dfdd, 0x4d9e0bf, 0x6a077, 0x4e5f68c.
        let forms: [&[u8]; 7] = [
            &[0xc4, 0xc3, 0x21, 0x21, 0xdd, 0x10], // vinsertps xmm3, xmm11, xmm13, 0x10
            &[0xc4, 0xe2, 0x79, 0x22, 0x05, 0xb3, 0xae, 0x3b, 0x01], // vpmovsxbq xmm0, word [rip+…]
            &[0xc4, 0xe2, 0x79, 0x25, 0xc9], // vpmovsxdq xmm1, xmm1
            &[0xc4, 0xe3, 0xf9, 0x22, 0xf3, 0x01], // vpinsrq xmm6, xmm0, rbx, 1
            &[0xc4, 0xc3, 0xf9, 0x22, 0xc0, 0x01], // vpinsrq xmm0, xmm0, r8, 1
            &[0xc4, 0xe3, 0xf9, 0x16, 0xc1, 0x01], // vpextrq rcx, xmm0, 1
            &[0xc5, 0xf8, 0x16, 0xd3], // vmovlhps xmm2, xmm0, xmm3
        ];
        for bytes in forms {
            let v = decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?} does not decode"));
            assert_eq!(v.len, bytes.len());
            assert!(lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0100).is_some(), "{bytes:02x?} does not lower");
        }
        // vpmovsxbq from memory reads two bytes through SSE4.1 pmovsxbq on the guest operand.
        let v = decode(forms[1]).unwrap();
        let low = lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0009).unwrap();
        assert_eq!(&low.code[..5], &[0x66, 0x0f, 0x38, 0x22, 0x05]);
        assert_eq!(low.faults.len(), 1);
        // vpextrq rcx, xmm0, 1 is pextrq rcx, xmm0, 1 (66 REX.W 0F 3A 16 /r ib).
        let v = decode(forms[5]).unwrap();
        assert_eq!(lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0006).unwrap().code, [0x66, 0x48, 0x0f, 0x3a, 0x16, 0xc1, 0x01]);
        // vmovmskpd eax, xmm1 (title 0x55b32c6 form) is movmskpd; the VEX.256 forms take the
        // upper half from the bank (`movmsk256`, run in westmere_dispatch's tests).
        let v = decode(&[0xc5, 0xf9, 0x50, 0xc1]).unwrap();
        assert_eq!(lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0004).unwrap().code, [0x66, 0x0f, 0x50, 0xc1]);
        let v = decode(&[0xc5, 0xfc, 0x50, 0xc1]).unwrap();
        let code = lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0004).unwrap().code;
        assert!(code.windows(4).any(|w| w == [0x66, 0x0f, 0xd7, 0xc2]), "pmovmskb eax, xmm2 (the first free scratch): {code:02x?}");
        // Refused: VEX.256 forms of these, W1 byte/word inserts and an extract to RSP.
        assert!(decode(&[0xc4, 0xc3, 0x25, 0x21, 0xdd, 0x10]).is_none()); // VEX.256 insertps
        assert!(decode(&[0xc5, 0xfc, 0x16, 0xd3]).is_none()); // VEX.256 0F 16
        assert!(decode(&[0xc4, 0xe3, 0xf9, 0x20, 0xf3, 0x01]).is_none()); // vpinsrb W1
        let v = decode(&[0xc4, 0xe3, 0xf9, 0x16, 0xc4, 0x01]).unwrap(); // vpextrq rsp, xmm0, 1
        assert!(writes_rsp(&v));
        // vblendps ymm0, ymm0, ymm1, 0x80 (title 0x559506f): the high lane blends with imm >> 4;
        // vmovshdup xmm4, xmm10 (title 0x53bf296) is movshdup.
        let v = decode(&[0xc4, 0xe3, 0x7d, 0x0c, 0xc1, 0x80]).unwrap();
        let low = lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0006).unwrap();
        assert!(low.code.windows(6).any(|w| w == [0x66, 0x0f, 0x3a, 0x0c, 0xc1, 0x80]));
        assert!(low.code.windows(6).any(|w| w[..4] == [0x66, 0x0f, 0x3a, 0x0c] && w[4] >> 6 == 3 && w[5] == 0x08));
        let v = decode(&[0xc4, 0xc1, 0x7a, 0x16, 0xe2]).unwrap();
        assert!(lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0005).unwrap().code.windows(5).any(|w| w == [0xf3, 0x41, 0x0f, 0x16, 0xe2]));
        // Upscaler DLL forms: vmovhpd [rdi+0x60], xmm2 (movhpd store); vroundss xmm0, xmm0,
        // xmm1, 9; vpsrldq xmm0, xmm1, 4 (dst in vvvv); vextractf128 xmm1, ymm0, 1;
        // vinsertf128 ymm0, ymm0, xmm1, 1.
        let v = decode(&[0xc5, 0xf9, 0x17, 0x57, 0x60]).unwrap();
        assert_eq!(lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0005).unwrap().code, [0x66, 0x0f, 0x17, 0x57, 0x60]);
        for bytes in [&[0xc4, 0xe3, 0x79, 0x0a, 0xc1, 0x09][..], &[0xc5, 0xf9, 0x73, 0xd9, 0x04], &[0xc4, 0xe3, 0x7d, 0x19, 0xc1, 0x01],
            &[0xc4, 0xe3, 0x7d, 0x18, 0xc1, 0x01]] {
            let v = decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?}"));
            assert_eq!(v.len, bytes.len());
            assert!(lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0010).is_some());
        }
        // vpsrldq writes xmm0 (vvvv = 0) from xmm1: movaps xmm0, xmm1 ; psrldq xmm0, 4.
        let v = decode(&[0xc5, 0xf9, 0x73, 0xd9, 0x04]).unwrap();
        assert!(lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0005).unwrap().code.starts_with(&[0x0f, 0x28, 0xc1, 0x66, 0x0f, 0x73, 0xd8, 0x04]));
        // Refused: a shift's memory form, an undefined extension (/0), VEX.128 lane forms, the
        // reserved register form of 0F 17.
        assert!(decode(&[0xc5, 0xf9, 0x73, 0x19, 0x04]).is_none());
        assert!(decode(&[0xc5, 0xf9, 0x73, 0xc1, 0x04]).is_none());
        assert!(decode(&[0xc4, 0xe3, 0x79, 0x19, 0xc1, 0x01]).is_none());
        assert!(decode(&[0xc5, 0xf9, 0x17, 0xd7]).is_none());
        // Bink decoder forms: vpermilps xmm0, [rcx], 0xb1 (pshufd); vaddsubps; vcmpless;
        // vblendvps xmm0, xmm1, xmm2, xmm3; vmovhlps; vmovlps xmm0, xmm0, [rsi+8]; vpsraw by xmm;
        // vcvtdq2pd.
        for bytes in [&[0xc4, 0xe3, 0x79, 0x04, 0x01, 0xb1][..], &[0xc5, 0xeb, 0xd0, 0xe9], &[0xc5, 0xda, 0xc2, 0xc1, 0x02],
            &[0xc4, 0xe3, 0x71, 0x4a, 0xc2, 0x30], &[0xc5, 0xe0, 0x12, 0xc5], &[0xc5, 0xf8, 0x12, 0x46, 0x08], &[0xc5, 0xe1, 0xe1, 0xc9],
            &[0xc5, 0xfa, 0xe6, 0xc9], &[0xc4, 0xe3, 0x71, 0x4b, 0xc2, 0x30], &[0xc4, 0xe3, 0x71, 0x4c, 0xc2, 0x30]] {
            let v = decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?}"));
            assert_eq!(v.len, bytes.len());
            assert!(lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0010).is_some(), "{bytes:02x?}");
        }
        // vpermilps from a register: pshufd xmm0, xmm3, 0xb1.
        let v = decode(&[0xc4, 0xe3, 0x79, 0x04, 0xc3, 0xb1]).unwrap();
        assert_eq!(&lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0006).unwrap().code[..5], &[0x66, 0x0f, 0x70, 0xc3, 0xb1]);
        // vmovlps from memory: loaded, then movsd's register form, never movhlps.
        let v = decode(&[0xc5, 0xf8, 0x12, 0x46, 0x08]).unwrap();
        let code = lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0005).unwrap().code;
        assert!(code.windows(3).any(|w| w == [0xf2, 0x0f, 0x10]) && !code.windows(2).any(|w| w == [0x0f, 0x12]));
        // Refused: predicates past 7, vmovlpd's reserved register form, vblendvps with W1.
        assert!(decode(&[0xc5, 0xda, 0xc2, 0xc1, 0x08]).is_none());
        assert!(decode(&[0xc5, 0xf9, 0x12, 0xc5]).is_none());
        assert!(decode(&[0xc4, 0xe3, 0xf1, 0x4a, 0xc2, 0x30]).is_none());
        // Lowered since exp-25 (semantics: westmere_block's
        // ymm_count_shifts_ymm_blends_and_vrsqrtss_match_plain_arithmetic): the VEX.256 blends
        // and shifts by an XMM count; each reaches the bank for its upper half.
        for bytes in [&[0xc4, 0xe3, 0x75, 0x4a, 0xc2, 0x30][..], &[0xc5, 0xe5, 0xe1, 0xc9]] {
            let v = decode(bytes).unwrap();
            assert!(lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0000 + bytes.len()).is_some());
        }
        // RSP with an index: admitted, the lowered code checks rax*4+8 >= 0 first (ud2 when not);
        // the trap path also checks each run's address.
        let bytes = [0xc5, 0xfa, 0x59, 0x44, 0x84, 0x08]; // vmulss xmm0, xmm0, [rsp+rax*4+8]
        let low = lower(&decode(&bytes).unwrap(), &ENV, 0x1000, 0x2000).unwrap();
        assert!(low.code.windows(4).any(|w| w == [0x48, 0x8d, 0x0c, 0x85]) && low.code.windows(2).any(|w| w == [0x0f, 0x0b]));
        let v = decode_checked_at_run(&bytes).unwrap();
        let mut gpr = [0u64; 16];
        gpr[4] = 0x10_0000;
        assert!(!below_rsp(&v, &gpr));
        gpr[0] = (-4i64) as u64; // [rsp - 8]
        assert!(below_rsp(&v, &gpr));
        // vmovlps [r15], xmm2 (title 0x53bf1b7) stores the low qword (movsd); no register form.
        let v = decode(&[0xc4, 0xc1, 0x78, 0x13, 0x17]).unwrap();
        assert_eq!(lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0005).unwrap().code, [0xf2, 0x41, 0x0f, 0x11, 0x17]);
        assert!(decode(&[0xc4, 0xc1, 0x78, 0x13, 0xd7]).is_none());
        // vtestpd xmm1, xmm6 (title 0x54ff7cb) and vtestps ymm (title 0x4dce0d4) lower; the VEX.256
        // form reads the upper halves from the bank and keeps its scratch to put back at a fault.
        let v = decode(&[0xc4, 0xe2, 0x79, 0x0f, 0xce]).unwrap();
        assert!(lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0005).is_some());
        for bytes in [&[0xc4, 0xe2, 0x7d, 0x0f, 0xce][..], &[0xc4, 0xe2, 0x7d, 0x0e, 0x4e, 0x20]] {
            let v = decode(bytes).unwrap_or_else(|| panic!("{bytes:02x?} does not decode"));
            let low = lower(&v, &ENV, 0x1_4000_0000, 0x1_4000_0000 + bytes.len()).unwrap();
            assert_eq!(low.faults.len(), if bytes.len() == 6 { 2 } else { 0 });
            assert!(low.faults.iter().all(|(_, spilled)| spilled.len() == 5));
        }
    }

    #[test]
    fn with_a_teb_slot_the_block_is_one_load_and_a_leave_then_enter_is_taken_out() {
        let env = Env { teb: Some(0x1490), ..ENV };
        let load = [0x65u8, 0x48, 0x8b, 0x04, 0x25, 0x90, 0x14, 0, 0];
        let save = [0x48u8, 0x89, 0x44, 0x24, 0xf8];
        let back = [0x48u8, 0x8b, 0x44, 0x24, 0xf8];
        // vpor ymm1, ymm1, [rcx+0xe0]; vzeroupper; vpbroadcastd ymm2, [rcx]; vaddps ymm0, ymm1, ymm2
        for bytes in [&[0xc5u8, 0xf5, 0xeb, 0x89, 0xe0, 0, 0, 0][..], &[0xc5, 0xf8, 0x77], &[0xc4, 0xe2, 0x7d, 0x58, 0x11], &[0xc5, 0xf4, 0x58, 0xc2]] {
            let v = decode(bytes).unwrap();
            let with = lower(&v, &env, 0x1000, 0x2000).unwrap();
            let without = lower(&v, &ENV, 0x1000, 0x2000).unwrap();
            let count = |code: &[u8], w: &[u8]| code.windows(w.len()).filter(|x| *x == w).count();
            assert!(count(&with.code, &load) > 0, "{bytes:02x?}");
            assert_eq!(count(&with.code, &[0x65, 0x48, 0x8b, 0x0c, 0x25, 0x58]), 0, "{bytes:02x?}: no walk");
            assert!(!with.code.windows(9).any(|w| w[0] == 0xa1 && w[1..] == (ENV.tls_index_ptr as u64).to_le_bytes()), "{bytes:02x?}: no index read");
            // every block address follows a save of the guest's RAX or a merged leave; saves and
            // puts-back pair up, and no put-back is followed right away by a save
            assert_eq!(count(&with.code, &save), count(&with.code, &back), "{bytes:02x?}");
            assert_eq!(count(&with.code, &[&back[..], &save[..]].concat()), 0, "{bytes:02x?}");
            assert_eq!(count(&without.code, &[&back[..], &save[..]].concat()), 0, "{bytes:02x?}: the walk too");
            assert!(with.code.len() < without.code.len(), "{bytes:02x?}");
            assert!(with.boundaries.iter().all(|&b| b < with.code.len()) && with.boundaries.windows(2).all(|p| p[0] < p[1]));
            assert!(with.faults.iter().all(|(p, _)| with.boundaries.contains(p)), "{bytes:02x?}: fault points stay instruction starts");
        }
    }

    #[test]
    fn the_tls_index_is_read_at_every_entry() {
        // XCL's own TLS index changes after the stubs are made (tls::take_slot_zero): every
        // entry must load `_tls_index` from its address, never a baked index.
        let read = [&[0xa1u8][..], &(ENV.tls_index_ptr as u64).to_le_bytes()].concat();
        for bytes in [&[0xc5u8, 0xf5, 0xeb, 0x89, 0xe0, 0, 0, 0][..], &[0xc5, 0xf8, 0x77], &[0xc4, 0xe2, 0x7d, 0x17, 0x01]] {
            let v = decode(bytes).unwrap();
            let l = lower(&v, &ENV, 0x1000, 0x2000).unwrap();
            let gs_reads = l.code.windows(9).filter(|w| w[0] == 0x65 && w[5..] == [0x58, 0, 0, 0]).count();
            let index_reads = l.code.windows(9).filter(|w| *w == &read[..]).count();
            assert!(gs_reads > 0 && gs_reads == index_reads, "{bytes:02x?}: {gs_reads} block lookups, {index_reads} index reads");
            // No `mov rax, [rax+disp32]` (the old baked-index form).
            assert!(!l.code.windows(3).any(|w| w == [0x48, 0x8b, 0x80]), "{bytes:02x?}");
        }
    }

    #[test]
    fn title_region_0x6a047_forms_lower() {
        // vmovdqu xmm0, [rdi+0x1238] ; vpaddq xmm0, xmm0, [rip+0x60efdf2] (title 0x6a056)
        for (bytes, guest) in [(&[0xc5, 0xfa, 0x6f, 0x87, 0x38, 0x12, 0, 0][..], 0x6a047usize), (&[0xc5, 0xf9, 0xd4, 0x05, 0xf2, 0xfd, 0x0e, 0x06], 0x6a056)] {
            let v = decode(bytes).unwrap_or_else(|| panic!("decode {bytes:02x?}"));
            assert!(lower(&v, &ENV, 0x1_4000_0000 + guest, 0x1_4000_0000 + guest + bytes.len()).is_some(), "lower {bytes:02x?} {v:?}");
        }
    }

    #[test]
    fn rip_relative_operands_reach_the_same_target() {
        // vbroadcastss xmm1, [rip+0x100] at guest 0x5000 (len 9): target 0x5109.
        let v = decode(&[0xc4, 0xe2, 0x79, 0x18, 0x0d, 0x00, 0x01, 0, 0]).unwrap();
        let l = lower(&v, &ENV, 0x9000, 0x5009).unwrap();
        let (at, _) = l.faults[0];
        // movss xmm1, [rip+d]: F3 0F 10 0D d32
        assert_eq!(&l.code[at..at + 4], &[0xf3, 0x0f, 0x10, 0x0d]);
        let d = i32::from_le_bytes(l.code[at + 4..at + 8].try_into().unwrap());
        assert_eq!(0x9000 + at as i64 + 8 + d as i64, 0x5109);
    }
}

#[cfg(test)]
mod dump_probe {
    #[test]
    #[ignore]
    fn dump_lowerings() {
        let env = super::Env { tls_index_ptr: 0x1_4000_1234, bank: 0x100, scratch: 0x200, teb: Some(0x1488) };
        for bytes in [&[0xc5u8, 0xfc, 0x28, 0x01][..], &[0xc5, 0xfc, 0x29, 0x01], &[0xc5, 0xfc, 0x28, 0xca], &[0xc5, 0xf8, 0x77], &[0xc5, 0xfc, 0x59, 0xc1]] {
            let v = super::decode(bytes).unwrap();
            let l = super::lower(&v, &env, 0x1000, 0x2000).unwrap();
            eprintln!("DUMP {} {}", bytes.iter().map(|b| format!("{b:02x}")).collect::<String>(), l.code.iter().map(|b| format!("{b:02x}")).collect::<String>());
        }
    }

    /// The hot loop's instructions (title +0x4dcdf00) lowered with that loop's facts: xmm7..15
    /// dead, the exception masks known set. XCL_DUMP_DEAD overrides the dead mask.
    #[test]
    #[ignore]
    fn dump_hot_loop_lowerings() {
        let env = super::Env { tls_index_ptr: 0x1_4000_1234, bank: 0x100, scratch: 0x200, teb: Some(0x1488) };
        let dead = std::env::var("XCL_DUMP_DEAD").ok().and_then(|v| u16::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(0xff80);
        let hot: [&[u8]; 8] = [
            &[0xc5, 0xe4, 0x59, 0xce], &[0xc4, 0xe2, 0x7d, 0xb8, 0xca], &[0xc5, 0xe8, 0xc6, 0xda, 0xaf],
            &[0xc4, 0xe3, 0xfd, 0x01, 0xdb, 0x50], &[0xc4, 0xe2, 0x65, 0xb8, 0xcc], &[0xc4, 0xe3, 0x7d, 0x19, 0xca, 0x01],
            &[0xc4, 0xe2, 0x59, 0xb8, 0xc1], &[0xc4, 0xc2, 0x61, 0xbb, 0xf9],
        ];
        // XCL_DUMP_HEX=<hex>,<hex>...: these instructions instead.
        let given: Vec<Vec<u8>> = std::env::var("XCL_DUMP_HEX").ok().map_or_else(Vec::new, |v| {
            v.split(',').map(|h| (0..h.len() / 2).map(|i| u8::from_str_radix(&h[2 * i..2 * i + 2], 16).unwrap()).collect()).collect()
        });
        let hot: Vec<&[u8]> = if given.is_empty() { hot.to_vec() } else { given.iter().map(|v| v.as_slice()).collect() };
        for bytes in hot {
            let Some(v) = super::decode(bytes) else {
                eprintln!("DUMP {} undecoded", bytes.iter().map(|b| format!("{b:02x}")).collect::<String>());
                continue;
            };
            let Some(l) = super::lower_facts(&v, &env, 0x1000, 0x2000, 0, dead, true) else {
                eprintln!("DUMP {} refused", bytes.iter().map(|b| format!("{b:02x}")).collect::<String>());
                continue;
            };
            eprintln!("DUMP {} {}", bytes.iter().map(|b| format!("{b:02x}")).collect::<String>(), l.code.iter().map(|b| format!("{b:02x}")).collect::<String>());
        }
    }
}
