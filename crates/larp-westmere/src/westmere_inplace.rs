//! In-place rewrites of VEX.128 stores to their legacy SSE encodings.
//!
//! A VEX.128 store from an XMM register to memory (vmovaps/vmovapd, vmovups/vmovupd,
//! vmovss/vmovsd, vmovdqa/vmovdqu, vmovq, vmovd, vmovlps/vmovlpd, vmovhps/vmovhpd and the
//! non-temporal stores) writes no register, so the VEX rule that clears bits 255:128 of the
//! destination does not apply: the legacy SSE form with the same ModRM, SIB and displacement
//! stores the same bytes and raises the same faults (alignment included). The legacy form is
//! as long or shorter; it is placed so that it ends where the VEX instruction ended, after NOPs.
//! A RIP-relative displacement (relative to the end) is therefore unchanged, and so are the
//! instruction ends that unwind codes name (a prologue's XMM saves keep their offsets).
//!
//! Only these forms are rewritten: VEX.L = 0, VEX.W = 0, VEX.vvvv = 1111b, opcode map 0F, a
//! memory operand. Everything else (and every byte sequence that is not exactly such an
//! instruction) is refused.

/// (pp, opcode) of the admitted store forms. pp: 0 none, 1 66, 2 F3, 3 F2.
const STORES: &[(u8, u8)] = &[
    (0, 0x29), (1, 0x29), // movaps, movapd m128, xmm
    (0, 0x11), (1, 0x11), (2, 0x11), (3, 0x11), // movups, movupd, movss m32, movsd m64
    (1, 0x7f), (2, 0x7f), // movdqa, movdqu m128, xmm
    (1, 0xd6), // movq m64, xmm
    (1, 0x7e), // movd m32, xmm (W0)
    (0, 0x13), (1, 0x13), (0, 0x17), (1, 0x17), // movlps, movlpd, movhps, movhpd m64, xmm
    (0, 0x2b), (1, 0x2b), (1, 0xe7), // movntps, movntpd, movntdq
];

/// Length of a ModRM memory operand (ModRM, SIB, displacement) at `code[0]`; None for a
/// register operand.
fn memory_operand_len(code: &[u8]) -> Option<usize> {
    let modrm = *code.first()?;
    let (mode, rm) = (modrm >> 6, modrm & 7);
    if mode == 3 {
        return None;
    }
    let mut len = 1;
    let mut base5 = false;
    if rm == 4 {
        base5 = code.get(1)? & 7 == 5;
        len += 1;
    }
    len += match mode {
        1 => 1,
        2 => 4,
        _ if rm == 5 || (rm == 4 && base5) => 4,
        _ => 0,
    };
    code.get(..len)?;
    Some(len)
}

/// The rewrite of the VEX.128 store at the start of `code`: its length and the bytes to put
/// there (NOPs, then the legacy instruction, ending where the VEX one ends). None when `code`
/// does not start with an admitted form or the legacy encoding would be longer.
pub fn legacy_store(code: &[u8]) -> Option<(usize, Vec<u8>)> {
    // (R, X, B, map, W, vvvv, L, pp, offset of the opcode)
    let (r, x, b, map, w, vvvv, l, pp, at) = match *code.first()? {
        0xc5 => {
            let p = *code.get(1)?;
            ((!p >> 7) & 1, 0, 0, 1, 0, (!p >> 3) & 15, (p >> 2) & 1, p & 3, 2)
        }
        0xc4 => {
            let (p1, p2) = (*code.get(1)?, *code.get(2)?);
            ((!p1 >> 7) & 1, (!p1 >> 6) & 1, (!p1 >> 5) & 1, p1 & 0x1f, p2 >> 7, (!p2 >> 3) & 15, (p2 >> 2) & 1, p2 & 3, 3)
        }
        _ => return None,
    };
    if map != 1 || w != 0 || vvvv != 0 || l != 0 {
        return None;
    }
    let op = *code.get(at)?;
    if !STORES.contains(&(pp, op)) {
        return None;
    }
    let operand = &code[at + 1..];
    let len = memory_operand_len(operand)?;
    let total = at + 1 + len;
    let mut legacy = Vec::with_capacity(total);
    match pp {
        1 => legacy.push(0x66),
        2 => legacy.push(0xf3),
        3 => legacy.push(0xf2),
        _ => {}
    }
    if r | x | b != 0 {
        legacy.push(0x40 | r << 2 | x << 1 | b);
    }
    legacy.extend_from_slice(&[0x0f, op]);
    legacy.extend_from_slice(&operand[..len]);
    if legacy.len() > total {
        return None;
    }
    let mut out = vec![0x90; total - legacy.len()];
    out.extend_from_slice(&legacy);
    Some((total, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rewrite(code: &[u8]) -> Option<Vec<u8>> {
        legacy_store(code).map(|(len, bytes)| {
            assert_eq!(len, bytes.len());
            bytes
        })
    }

    #[test]
    fn bink_prologue_saves_become_movaps_ending_at_the_same_byte() {
        // vmovaps [rax-0x18], xmm6
        assert_eq!(rewrite(&[0xc5, 0xf8, 0x29, 0x70, 0xe8]).unwrap(), [0x90, 0x0f, 0x29, 0x70, 0xe8]);
        // vmovaps [r11-0x28], xmm7 (VEX.B)
        assert_eq!(rewrite(&[0xc4, 0xc1, 0x78, 0x29, 0x7b, 0xd8]).unwrap(), [0x90, 0x41, 0x0f, 0x29, 0x7b, 0xd8]);
        // vmovaps [r11-0x38], xmm8 (VEX.R and VEX.B)
        assert_eq!(rewrite(&[0xc4, 0x41, 0x78, 0x29, 0x43, 0xc8]).unwrap(), [0x90, 0x45, 0x0f, 0x29, 0x43, 0xc8]);
        // vmovaps [rsp+0x30], xmm13: as long as the VEX form, no NOP
        assert_eq!(rewrite(&[0xc5, 0x78, 0x29, 0x6c, 0x24, 0x30]).unwrap(), [0x44, 0x0f, 0x29, 0x6c, 0x24, 0x30]);
    }

    #[test]
    fn prefixed_stores_keep_their_prefix_and_operand() {
        // vmovdqu [rsp], xmm0
        assert_eq!(rewrite(&[0xc5, 0xfa, 0x7f, 0x04, 0x24]).unwrap(), [0xf3, 0x0f, 0x7f, 0x04, 0x24]);
        // vmovdqa [rcx+0x10], xmm1
        assert_eq!(rewrite(&[0xc5, 0xf9, 0x7f, 0x49, 0x10]).unwrap(), [0x66, 0x0f, 0x7f, 0x49, 0x10]);
        // vmovss [rip+0x12345678], xmm2: the displacement is relative to the same end
        assert_eq!(rewrite(&[0xc5, 0xfa, 0x11, 0x15, 0x78, 0x56, 0x34, 0x12]).unwrap(), [0xf3, 0x0f, 0x11, 0x15, 0x78, 0x56, 0x34, 0x12]);
        // vmovq [rdx+rax*8], xmm3 (SIB)
        assert_eq!(rewrite(&[0xc5, 0xf9, 0xd6, 0x1c, 0xc2]).unwrap(), [0x66, 0x0f, 0xd6, 0x1c, 0xc2]);
        // vmovd [rbp+0], xmm4 (mod 1, disp8)
        assert_eq!(rewrite(&[0xc5, 0xf9, 0x7e, 0x65, 0x00]).unwrap(), [0x66, 0x0f, 0x7e, 0x65, 0x00]);
        // vmovups [r13+rax*1+0], xmm5 with SIB base 5 under mod 1 (3-byte VEX, B)
        assert_eq!(rewrite(&[0xc4, 0xc1, 0x78, 0x11, 0x6c, 0x05, 0x00]).unwrap(), [0x90, 0x41, 0x0f, 0x11, 0x6c, 0x05, 0x00]);
    }

    #[test]
    fn everything_else_is_refused() {
        // A register destination (vmovaps xmm1, xmm0 store form)
        assert!(rewrite(&[0xc5, 0xf8, 0x29, 0xc1]).is_none());
        // VEX.256
        assert!(rewrite(&[0xc5, 0xfc, 0x29, 0x70, 0xe8]).is_none());
        // vvvv not 1111b (reserved for these forms)
        assert!(rewrite(&[0xc5, 0xf0, 0x29, 0x70, 0xe8]).is_none());
        // W1
        assert!(rewrite(&[0xc4, 0xe1, 0xf8, 0x29, 0x70, 0xe8]).is_none());
        // map 0F38
        assert!(rewrite(&[0xc4, 0xe2, 0x78, 0x29, 0x70, 0xe8]).is_none());
        // loads (vmovaps xmm6, [rax-0x18]) zero the upper lanes: not here
        assert!(rewrite(&[0xc5, 0xf8, 0x28, 0x70, 0xe8]).is_none());
        // vmovdqa [rcx], xmm9: 66 REX 0F 7F would be one byte longer
        assert!(rewrite(&[0xc5, 0x79, 0x7f, 0x09]).is_none());
        // truncated
        assert!(rewrite(&[0xc5, 0xf8, 0x29, 0x84, 0x24, 0x10]).is_none());
        assert!(rewrite(&[0x0f, 0x29, 0x70, 0xe8]).is_none());
    }
}
