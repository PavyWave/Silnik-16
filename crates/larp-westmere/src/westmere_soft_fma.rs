//! `a * b + c` with one rounding, as VFMADD/VFMSUB/VFNMADD/VFNMSUB compute one element, for
//! binary32 and binary64, under any MXCSR the handler may meet: the rounding control, FTZ, DAZ,
//! and the sticky flags it raises (IE DE OE UE PE). Integer arithmetic only, so the host's own
//! floating-point state plays no part.
//!
//! Conventions (Intel SDM vol. 1 §4.8, §10.2.3; vol. 2 VFMADD*):
//! * DAZ: a denormal source counts as zero of its sign (and DE is not raised); without DAZ a
//!   denormal source raises DE.
//! * NaN sources: chosen by the caller (operand order); this module sees none. An SNaN, 0 · ∞,
//!   or ∞ - ∞ raises IE and gives the default NaN (the caller handles NaN sources first).
//! * Tininess after rounding (to the destination precision with an unbounded exponent). A tiny
//!   result with FTZ is a zero of its sign with UE and PE; without FTZ it is rounded to the
//!   subnormal grid, raising UE only when that is inexact.
//! * Overflow raises OE and PE; the result is ∞ or the largest finite number by rounding mode.
//! * An exact zero sum of nonzero terms is +0, or -0 when rounding toward -∞.
//!
//! This file is self-contained: harnesses include it by path.

/// One IEEE binary format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    /// stored fraction bits
    pub fraction: u32,
    /// exponent bits
    pub exponent: u32,
}

pub const SINGLE: Format = Format { fraction: 23, exponent: 8 };
pub const DOUBLE: Format = Format { fraction: 52, exponent: 11 };

pub const IE: u32 = 0x01;
pub const DE: u32 = 0x02;
pub const OE: u32 = 0x08;
pub const UE: u32 = 0x10;
pub const PE: u32 = 0x20;

impl Format {
    fn bias(self) -> i32 {
        (1 << (self.exponent - 1)) - 1
    }
    fn sign_bit(self) -> u64 {
        1 << (self.fraction + self.exponent)
    }
    fn exponent_mask(self) -> u64 {
        ((1u64 << self.exponent) - 1) << self.fraction
    }
    fn fraction_mask(self) -> u64 {
        (1u64 << self.fraction) - 1
    }
    pub fn is_nan(self, x: u64) -> bool {
        x & self.exponent_mask() == self.exponent_mask() && x & self.fraction_mask() != 0
    }
    pub fn is_snan(self, x: u64) -> bool {
        self.is_nan(x) && x & (1 << (self.fraction - 1)) == 0
    }
    /// The quiet NaN of `x` (a NaN).
    pub fn quiet(self, x: u64) -> u64 {
        x | 1 << (self.fraction - 1)
    }
    /// The default NaN (negative, quiet).
    pub fn default_nan(self) -> u64 {
        self.sign_bit() | self.exponent_mask() | 1 << (self.fraction - 1)
    }
    fn infinity(self, negative: bool) -> u64 {
        (if negative { self.sign_bit() } else { 0 }) | self.exponent_mask()
    }
    fn largest(self, negative: bool) -> u64 {
        (if negative { self.sign_bit() } else { 0 }) | (self.exponent_mask() - (1 << self.fraction)) | self.fraction_mask()
    }
    fn zero(self, negative: bool) -> u64 {
        if negative { self.sign_bit() } else { 0 }
    }
}

/// A finite source: sign, integer significand and the exponent of its unit (value = m · 2^e).
#[derive(Clone, Copy)]
struct Finite {
    negative: bool,
    m: u128,
    e: i32,
}

enum Source {
    Finite(Finite),
    Infinite(bool),
}

/// Unpack a non-NaN source; `daz`: denormals count as zero. Returns the value and whether it was
/// a denormal that DAZ did not flush.
fn unpack(f: Format, x: u64, daz: bool) -> (Source, bool) {
    let negative = x & f.sign_bit() != 0;
    let biased = ((x & f.exponent_mask()) >> f.fraction) as i32;
    let fraction = x & f.fraction_mask();
    if biased == (1 << f.exponent) - 1 {
        return (Source::Infinite(negative), false);
    }
    let unit = 1 - f.bias() - f.fraction as i32;
    if biased == 0 {
        if fraction != 0 && daz {
            return (Source::Finite(Finite { negative, m: 0, e: unit }), false);
        }
        return (Source::Finite(Finite { negative, m: fraction as u128, e: unit }), fraction != 0);
    }
    (Source::Finite(Finite { negative, m: (fraction | 1 << f.fraction) as u128, e: unit + biased - 1 }), false)
}

fn bits(m: u128) -> i32 {
    128 - m.leading_zeros() as i32
}

/// Rounding control: 0 nearest, 1 toward -∞, 2 toward +∞, 3 toward zero.
fn round_shift(m: u128, shift: i32, negative: bool, rc: u32) -> (u128, bool) {
    if shift <= 0 {
        return (m << -shift, false);
    }
    let (q, rem, half) = if shift >= 128 {
        (0, m, None)
    } else {
        (m >> shift, m & ((1u128 << shift) - 1), Some(1u128 << (shift - 1)))
    };
    if rem == 0 {
        return (q, false);
    }
    let up = match rc {
        0 => match half {
            Some(h) => rem > h || (rem == h && q & 1 == 1),
            // m < 2^127 < half: below the midpoint
            None => false,
        },
        1 => negative,
        2 => !negative,
        _ => false,
    };
    (q + u128::from(up), true)
}

/// `value` = (-1)^negative · m · 2^e, exact and nonzero, rounded to `f` under `mxcsr`: the
/// encoding and the flags raised (OE UE PE).
fn round(f: Format, negative: bool, m: u128, e: i32, mxcsr: u32) -> (u64, u32) {
    let rc = (mxcsr >> 13) & 3;
    let ftz = mxcsr & 0x8000 != 0;
    let p = f.fraction as i32 + 1;
    let emin = 1 - f.bias(); // exponent of the smallest normal's leading bit
    let emax = f.bias();
    let top = e + bits(m) - 1; // exponent of the leading bit
    // Rounded with an unbounded exponent: p bits.
    let (q, inexact) = round_shift(m, bits(m) - p, negative, rc);
    let lead = top + i32::from(bits(q) > p); // a carry out of the top bit
    if lead > emax {
        let r = match rc {
            0 => f.infinity(negative),
            1 => if negative { f.infinity(true) } else { f.largest(false) },
            2 => if negative { f.largest(true) } else { f.infinity(false) },
            _ => f.largest(negative),
        };
        return (r, OE | PE);
    }
    if lead < emin {
        if ftz {
            return (f.zero(negative), UE | PE);
        }
        // The subnormal grid: unit 2^(emin - (p - 1)).
        let unit = emin - (p - 1);
        let (q, inexact) = round_shift(m, unit - e, negative, rc);
        // (q may reach 2^(p-1): the smallest normal, which the encoding below gives as is)
        let r = f.zero(negative) | q as u64;
        return (r, if inexact { UE | PE } else { 0 });
    }
    let q = if bits(q) > p { q >> 1 } else { q };
    let biased = (lead + f.bias()) as u64;
    let r = f.zero(negative) | biased << f.fraction | (q as u64 & f.fraction_mask());
    (r, if inexact { PE } else { 0 })
}

/// a · b + c (non-NaN sources) rounded once under `mxcsr`: the encoding and the flags raised.
/// The caller negates a for the "n" forms and c for the "sub" forms first, and picks NaN
/// sources itself (see the module's conventions).
pub fn fma(f: Format, a: u64, b: u64, c: u64, mxcsr: u32) -> (u64, u32) {
    let daz = mxcsr & 0x40 != 0;
    let rc = (mxcsr >> 13) & 3;
    let (sa, da) = unpack(f, a, daz);
    let (sb, db) = unpack(f, b, daz);
    let (sc, dc) = unpack(f, c, daz);
    let mut flags = if da || db || dc { DE } else { 0 };
    let product_negative = (a ^ b) & f.sign_bit() != 0;
    let product = match (sa, sb) {
        (Source::Infinite(_), Source::Finite(x)) | (Source::Finite(x), Source::Infinite(_)) if x.m == 0 => {
            return (f.default_nan(), flags | IE);
        }
        (Source::Infinite(_), _) | (_, Source::Infinite(_)) => Source::Infinite(product_negative),
        (Source::Finite(x), Source::Finite(y)) => Source::Finite(Finite { negative: product_negative, m: x.m * y.m, e: x.e + y.e }),
    };
    let (p, c) = match (product, sc) {
        (Source::Infinite(pn), Source::Infinite(cn)) if pn != cn => return (f.default_nan(), flags | IE),
        (Source::Infinite(n), _) | (_, Source::Infinite(n)) => return (f.infinity(n), flags),
        (Source::Finite(p), Source::Finite(c)) => (p, c),
    };
    if p.m == 0 && c.m == 0 {
        let negative = if p.negative == c.negative { p.negative } else { rc == 1 };
        return (f.zero(negative), flags);
    }
    // Align: the operand with the higher leading bit at bit 124 of a common frame; the other
    // shifted to it, its bits below the frame (if any) kept as one sticky unit. Rounding
    // happens at bit 124 - 52 or above, so the sticky unit stands for them exactly.
    let top = |x: &Finite| if x.m == 0 { i32::MIN } else { x.e + bits(x.m) };
    let (big, small) = if top(&p) >= top(&c) { (p, c) } else { (c, p) };
    let frame = top(&big) - 125;
    let place = |x: &Finite| -> u128 {
        if x.m == 0 {
            return 0;
        }
        let shift = frame - x.e;
        if shift <= 0 {
            x.m << -shift
        } else if shift >= 128 {
            1
        } else {
            (x.m >> shift) | u128::from(x.m & ((1u128 << shift) - 1) != 0)
        }
    };
    let (mb, ms) = (place(&big), place(&small));
    let (negative, m) = if big.negative == small.negative {
        (big.negative, mb + ms)
    } else if mb >= ms {
        (big.negative, mb - ms)
    } else {
        (small.negative, ms - mb)
    };
    if m == 0 {
        return (f.zero(rc == 1), flags);
    }
    let (r, raised) = round(f, negative, m, frame, mxcsr);
    flags |= raised;
    (r, flags)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RN: u32 = 0x1f80;

    fn s(x: f32) -> u64 {
        x.to_bits() as u64
    }
    fn d(x: f64) -> u64 {
        x.to_bits()
    }

    #[test]
    fn rounds_once_where_two_roundings_would_differ() {
        let u = 2f32.powi(-23);
        // (1 + u)(1 - u) - 1 = -u^2 exactly.
        assert_eq!(fma(SINGLE, s(1.0 + u), s(1.0 - u), s(-1.0), RN), (s(-(u * u)), 0));
        // f64: (1 + 2^-52)^2 - (1 + 2^-51) = 2^-104.
        let e = 2f64.powi(-52);
        assert_eq!(fma(DOUBLE, d(1.0 + e), d(1.0 + e), d(-(1.0 + 2.0 * e)), RN), (d(2f64.powi(-104)), 0));
        // A tie: 1 · (1 + 2^-52) + 2^-53 lies halfway; to even: 1 + 2^-51.
        assert_eq!(fma(DOUBLE, d(1.0), d(1.0 + e), d(2f64.powi(-53)), RN), (d(1.0 + 2.0 * e), PE));
        // Toward zero / up / down from the same tie.
        assert_eq!(fma(DOUBLE, d(1.0), d(1.0 + e), d(2f64.powi(-53)), RN | 0x6000), (d(1.0 + e), PE));
        assert_eq!(fma(DOUBLE, d(1.0), d(1.0 + e), d(2f64.powi(-53)), RN | 0x4000), (d(1.0 + 2.0 * e), PE));
        assert_eq!(fma(DOUBLE, d(1.0), d(1.0 + e), d(2f64.powi(-53)), RN | 0x2000), (d(1.0 + e), PE));
    }

    #[test]
    fn special_values_and_zero_signs() {
        let inf = f32::INFINITY;
        assert_eq!(fma(SINGLE, s(inf), s(0.0), s(1.0), RN), (0xffc0_0000, IE));
        assert_eq!(fma(SINGLE, s(inf), s(1.0), s(-inf), RN), (0xffc0_0000, IE));
        assert_eq!(fma(SINGLE, s(inf), s(-2.0), s(5.0), RN), (s(-inf), 0));
        assert_eq!(fma(SINGLE, s(3.0), s(2.0), s(-inf), RN), (s(-inf), 0));
        // Exact zero sums: +0, or -0 toward -∞; equal-signed zeros keep their sign.
        assert_eq!(fma(SINGLE, s(2.0), s(3.0), s(-6.0), RN), (s(0.0), 0));
        assert_eq!(fma(SINGLE, s(2.0), s(3.0), s(-6.0), RN | 0x2000), (s(-0.0), 0));
        assert_eq!(fma(SINGLE, s(-0.0), s(1.0), s(-0.0), RN), (s(-0.0), 0));
        assert_eq!(fma(SINGLE, s(0.0), s(-1.0), s(0.0), RN), (s(0.0), 0));
        assert_eq!(fma(SINGLE, s(0.0), s(-1.0), s(0.0), RN | 0x2000), (s(-0.0), 0));
        // A zero product leaves c as it is (and a denormal c raises DE, or with DAZ is zero).
        let tiny = f32::from_bits(1);
        assert_eq!(fma(SINGLE, s(0.0), s(5.0), s(tiny), RN), (1, DE));
        assert_eq!(fma(SINGLE, s(0.0), s(5.0), s(tiny), RN | 0x40), (0, 0));
        // DAZ: 0 · ∞ for a denormal times infinity.
        assert_eq!(fma(SINGLE, 1, s(inf), s(1.0), RN | 0x40), (0xffc0_0000, IE));
    }

    #[test]
    fn overflow_by_rounding_mode() {
        let m = f32::MAX;
        assert_eq!(fma(SINGLE, s(m), s(2.0), s(0.0), RN), (s(f32::INFINITY), OE | PE));
        assert_eq!(fma(SINGLE, s(m), s(2.0), s(0.0), RN | 0x6000), (s(m), OE | PE));
        assert_eq!(fma(SINGLE, s(m), s(-2.0), s(0.0), RN | 0x4000), (s(-m), OE | PE));
        assert_eq!(fma(SINGLE, s(m), s(-2.0), s(0.0), RN | 0x2000), (s(-f32::INFINITY), OE | PE));
        // The title's FTZ run (session 34): FLT_MAX · 1 + (-FLT_MAX · ~1) with MXCSR 0x9fbf.
        let (r, flags) = fma(SINGLE, s(m), s(1.0), s(-m), 0x9f80);
        assert_eq!((r, flags), (s(0.0), 0));
    }

    /// Against this CPU's SSE arithmetic under the same MXCSR: for binary64, a and b with 26-bit
    /// significands (a · b exact) make addsd(a · b, c) the FMA; for binary32, where the binary64
    /// sum a · b + c is exact, cvtsd2ss of it is the FMA. Rounding modes, FTZ, DAZ (inputs
    /// flushed here first), the flags; DE from the sources.
    #[test]
    fn matches_the_cpus_own_rounding() {
        fn hw(op: &str, x: f64, y: f64, mxcsr: u32) -> (u64, u32) {
            let mut status = [mxcsr, 0u32];
            let r: u64;
            unsafe {
                match op {
                    "addsd" => core::arch::asm!("stmxcsr [{s}+4]", "ldmxcsr [{s}]", "addsd {x}, {y}", "stmxcsr [{s}]", "ldmxcsr [{s}+4]",
                        "movq {r}, {x}", s = in(reg) status.as_mut_ptr(), x = inout(xmm_reg) x => _, y = in(xmm_reg) y, r = out(reg) r),
                    _ => { let _ = y; core::arch::asm!("stmxcsr [{s}+4]", "ldmxcsr [{s}]", "cvtsd2ss {x}, {x}", "stmxcsr [{s}]", "ldmxcsr [{s}+4]",
                        "movd {r:e}, {x}", s = in(reg) status.as_mut_ptr(), x = inout(xmm_reg) x => _, r = out(reg) r) },
                }
            }
            (r, status[0] & 0x3f)
        }
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut compared = [0usize; 2];
        for i in 0..400_000 {
            let mxcsr = 0x1f80 | ((i as u32 % 4) << 13) | if i % 5 == 0 { 0x8000 } else { 0 } | if i % 7 == 0 { 0x40 } else { 0 };
            if i % 2 == 0 {
                // binary64: 26-bit significands for a and b, exponents that reach overflow and
                // the subnormal range.
                let pick = |r: u64, lo: i32, hi: i32| {
                    let e = lo + (r % (hi - lo + 1) as u64) as i32;
                    let m = (r >> 20) & ((1 << 25) - 1) | 1 << 25;
                    let v = m as f64 * 2f64.powi(e - 25);
                    if r >> 63 == 1 { -v } else { v }
                };
                let (a, b) = (pick(next(), -540, 520), pick(next(), -540, 520));
                let product = a * b;
                if product == 0.0 || !product.is_finite() || product.abs() < f64::MIN_POSITIVE {
                    continue; // the product itself would be rounded
                }
                let c = match next() % 4 {
                    0 => -product * (1.0 + (next() % 1000) as f64 * 2f64.powi(-60)),
                    1 => f64::from_bits(next() & 0x800f_ffff_ffff_ffff), // subnormal or zero
                    _ => f64::from_bits(next() & 0xbfff_ffff_ffff_ffff ^ (next() & 0x4000_0000_0000_0000)),
                };
                if !c.is_finite() {
                    continue;
                }
                let flushed = if mxcsr & 0x40 != 0 && c.is_subnormal() { 0f64.copysign(c) } else { c };
                let (want, raised) = hw("addsd", product, flushed, mxcsr & !0x40);
                let de = if mxcsr & 0x40 == 0 && c.is_subnormal() { DE } else { 0 };
                let got = fma(DOUBLE, d(a), d(b), d(c), mxcsr);
                assert_eq!(got, (want, (raised & !DE) | de), "binary64 {a:e} {b:e} {c:e} mxcsr {mxcsr:#x}");
                compared[0] += 1;
            } else {
                let pick = |r: u64| f32::from_bits((r as u32) & 0xbfff_ffff ^ ((r >> 32) as u32 & 0x4000_0000));
                let (a, b, c) = (pick(next()), pick(next()), pick(next()));
                if !(a.is_finite() && b.is_finite() && c.is_finite()) {
                    continue;
                }
                let flush = |x: f32| if mxcsr & 0x40 != 0 && x.is_subnormal() { 0f32.copysign(x) } else { x };
                let (fa, fb, fc) = (flush(a) as f64, flush(b) as f64, flush(c) as f64);
                let product = fa * fb;
                let sum = product + fc;
                // exact only: TwoSum's error is zero
                let v = sum - product;
                if (product - (sum - v)) + (fc - v) != 0.0 || !sum.is_finite() || (sum == 0.0 && (product != 0.0 || fc != 0.0)) {
                    continue;
                }
                if sum == 0.0 {
                    continue; // zero signs are covered above
                }
                let (want, raised) = hw("cvtsd2ss", sum, 0.0, mxcsr & !0x40);
                let de = if mxcsr & 0x40 == 0 && (a.is_subnormal() || b.is_subnormal() || c.is_subnormal()) { DE } else { 0 };
                let got = fma(SINGLE, s(a), s(b), s(c), mxcsr);
                assert_eq!(got, (want, (raised & !DE) | de), "binary32 {a:e} {b:e} {c:e} mxcsr {mxcsr:#x}");
                compared[1] += 1;
            }
        }
        assert!(compared[0] > 100_000 && compared[1] > 20_000, "{compared:?}");
    }
}
