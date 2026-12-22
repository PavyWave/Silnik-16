//! Exact finite FP32/FP64 FMA value reference for the Westmere translator.
//! NaN/Inf handling and architectural MXCSR status are outside this module.
use std::cmp::Ordering;

fn unpack(bits: u64, fraction_bits: usize, bias: i32) -> Option<(bool, u64, i32)> {
    let exponent_mask = (2 * bias + 1) as u64;
    let implicit = 1u64 << fraction_bits;
    let sign = bits > ((exponent_mask << fraction_bits) | (implicit - 1));
    let exponent = (bits >> fraction_bits) & exponent_mask;
    let fraction = bits & (implicit - 1);
    match exponent {
        n if n == exponent_mask => None,
        0 => Some((sign, fraction, 1 - bias - fraction_bits as i32)),
        n => Some((sign, fraction | implicit, n as i32 - bias - fraction_bits as i32)),
    }
}

fn wide<const LIMBS: usize>(significand: u128, shift: usize) -> [u64; LIMBS] {
    let mut value = [0; LIMBS];
    let index = shift / 64;
    let offset = shift % 64;
    let lo = significand as u64;
    let hi = (significand >> 64) as u64;
    value[index] = lo << offset;
    if index + 1 < LIMBS {
        value[index + 1] = (hi << offset) | if offset == 0 { 0 } else { lo >> (64 - offset) };
    }
    if offset != 0 && index + 2 < LIMBS {
        value[index + 2] = hi >> (64 - offset);
    }
    value
}

fn combine<const LIMBS: usize>(a: [u64; LIMBS], b: [u64; LIMBS], subtract: bool) -> [u64; LIMBS] {
    let mut out = [0; LIMBS];
    let mut carry = false;
    for (i, dest) in out.iter_mut().enumerate() {
        let (value, overflow) = if subtract { a[i].overflowing_sub(b[i]) } else { a[i].overflowing_add(b[i]) };
        let (value, overflow2) = if subtract { value.overflowing_sub(u64::from(carry)) } else { value.overflowing_add(u64::from(carry)) };
        *dest = value;
        carry = overflow || overflow2;
    }
    debug_assert!(!carry);
    out
}

fn bit(value: &[u64], index: usize) -> bool {
    (value[index / 64] >> (index % 64)) & 1 != 0
}

fn any_below(value: &[u64], limit: usize) -> bool {
    let words = limit / 64;
    let bits = limit % 64;
    value[..words].iter().any(|&v| v != 0) || value[words] & ((1u64 << bits) - 1) != 0
}

/// Round once to binary32 under the MXCSR rounding mode (0 nearest, 1 down,
/// 2 up, 3 truncate). Finite operands only, with gradual underflow.
pub fn finite_fma(a: u32, b: u32, c: u32, rounding: u8) -> Option<u32> {
    finite_fma_with_exactness(a, b, c, rounding).map(|(value, _)| value)
}

pub fn finite_fma_with_exactness(a: u32, b: u32, c: u32, rounding: u8) -> Option<(u32, bool)> {
    round_fused::<9>([a.into(), b.into(), c.into()], rounding, 23, 127)
        .map(|(bits, exact)| (bits as u32, exact))
}

pub fn finite_fma64_with_exactness(a: u64, b: u64, c: u64, rounding: u8) -> Option<(u64, bool)> {
    round_fused::<66>([a, b, c], rounding, 52, 1023)
}

fn round_fused<const LIMBS: usize>([a, b, c]: [u64; 3], rounding: u8,
                                   fraction_bits: usize, bias: i32) -> Option<(u64, bool)> {
    if rounding > 3 { return None; }
    let (sa, ma, ea) = unpack(a, fraction_bits, bias)?;
    let (sb, mb, eb) = unpack(b, fraction_bits, bias)?;
    let (sc, mc, ec) = unpack(c, fraction_bits, bias)?;
    let product_sign = sa ^ sb;
    let subnormal_exponent = 1 - bias - fraction_bits as i32;
    let scale = -2 * subnormal_exponent;
    let infinity = ((2 * bias + 1) as u64) << fraction_bits;
    let sign_bit = 1 + (infinity | ((1 << fraction_bits) - 1));
    // Both exact terms are integer multiples of the square of the smallest subnormal.
    let product = wide::<LIMBS>(u128::from(ma) * u128::from(mb), (ea + eb + scale) as usize);
    let addend = wide::<LIMBS>(u128::from(mc), (ec + scale) as usize);
    let (negative, sum) = if product_sign == sc {
        (sc, combine(product, addend, false))
    } else {
        match product.iter().rev().cmp(addend.iter().rev()) {
            Ordering::Greater => (product_sign, combine(product, addend, true)),
            Ordering::Less => (sc, combine(addend, product, true)),
            Ordering::Equal => return Some((if rounding == 1 { sign_bit } else { 0 }, true)),
        }
    };
    let sign = if negative { sign_bit } else { 0 };
    let Some(word) = sum.iter().rposition(|&w| w != 0) else { return Some((sign, true)); };
    let high = word * 64 + 63 - sum[word].leading_zeros() as usize;
    let normal = high >= (scale + 1 - bias) as usize;
    let cut = if normal { high - fraction_bits } else { (-subnormal_exponent) as usize };
    let mut mantissa = 0u64;
    if high >= cut {
        for i in (cut..=high).rev() {
            mantissa = (mantissa << 1) | u64::from(bit(&sum, i));
        }
    }
    let inexact = any_below(&sum, cut);
    let increment = match rounding {
        0 => bit(&sum, cut - 1) && (mantissa & 1 != 0 || any_below(&sum, cut - 1)),
        1 => negative && inexact,
        2 => !negative && inexact,
        _ => false,
    };
    mantissa += u64::from(increment);
    if !normal {
        // A carry into the implicit bit is exactly the smallest normal value.
        return Some((sign | mantissa, !inexact));
    }
    let mut exponent = high as i32 - scale;
    if mantissa >= 1 << (fraction_bits + 1) {
        exponent += 1;
        mantissa >>= 1;
    }
    if exponent > bias {
        let infinite = rounding == 0 || (rounding == 1 && negative) || (rounding == 2 && !negative);
        return Some((sign | if infinite { infinity } else { infinity - 1 }, false));
    }
    Some((sign | ((exponent + bias) as u64) << fraction_bits
          | (mantissa & ((1 << fraction_bits) - 1)), !inexact))
}

