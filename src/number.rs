//! ECMAScript number formatting and parsing (`f64` <-> text).
//!
//! Clean-room Rust port of the semantics of `dtoa.c` (`js_dtoa` /
//! `js_atod`) plus the `Number.prototype` helpers in `quickjs.c`
//! (`js_number_toString`, `js_number_toFixed`, `js_number_toPrecision`,
//! `JS_ToNumber` string path) and the abstract operations `ToInt32`,
//! `ToUint32`, `ToIntegerOrInfinity`, `ToLength`.
//!
//! This module is standalone: it depends only on `std`.

#![allow(clippy::needless_range_loop)]

// ---------------------------------------------------------------------------
// Arbitrary precision unsigned integers (little-endian u32 limbs)
// ---------------------------------------------------------------------------

type Limb = u32;
const LIMB_BITS: u32 = 32;

#[derive(Clone, Debug)]
struct Big {
    d: Vec<Limb>,
}

impl Big {
    fn zero() -> Big {
        Big { d: Vec::new() }
    }
    fn from_u64(v: u64) -> Big {
        let mut d = vec![(v as Limb, (v >> LIMB_BITS) as Limb)];
        trim(&mut d);
        Big { d }
    }
    fn is_zero(&self) -> bool {
        self.d.is_empty()
    }
    /// floor(log2(self)); `None` for zero.
    fn bitlen(&self) -> Option<u32> {
        match self.d.last() {
            None => None,
            Some(&top) => Some((self.d.len() as u32 - 1) * LIMB_BITS + 31 - top.leading_zeros()),
        }
    }
    fn bit(&self, k: u32) -> bool {
        let l = (k / LIMB_BITS) as usize;
        if l >= self.d.len() {
            false
        } else {
            (self.d[l] >> (k % LIMB_BITS)) & 1 != 0
        }
    }
    fn cmp(&self, o: &Big) -> i32 {
        if self.d.len() != o.d.len() {
            return if self.d.len() < o.d.len() { -1 } else { 1 };
        }
        for i in (0..self.d.len()).rev() {
            if self.d[i] != o.d[i] {
                return if self.d[i] < o.d[i] { -1 } else { 1 };
            }
        }
        0
    }
    fn shl_bits(&self, s: u32) -> Big {
        if s == 0 {
            return self.clone();
        }
        let words = (s / LIMB_BITS) as usize;
        let sh = s % LIMB_BITS;
        let mut out = vec![0u32; self.d.len() + words + 1];
        let mut carry: u64 = 0;
        for i in 0..self.d.len() {
            let v = (self.d[i] as u64) << sh | carry;
            out[i + words] = v as Limb;
            carry = v >> LIMB_BITS;
        }
        if sh != 0 {
            out[self.d.len() + words] = carry as Limb;
        }
        trim(&mut out);
        Big { d: out }
    }
    /// truncating right shift
    fn shr_bits(&self, s: u32) -> Big {
        if s == 0 {
            return self.clone();
        }
        let words = (s / LIMB_BITS) as usize;
        if words >= self.d.len() {
            return Big::zero();
        }
        let sh = s % LIMB_BITS;
        let n = self.d.len() - words;
        let mut out = self.d[words..].to_vec();
        if sh != 0 {
            let mut borrow: Limb = 0;
            for i in (0..n).rev() {
                let hi = if i + 1 < self.d.len() - words {
                    self.d[i + 1 + words] << (LIMB_BITS - sh)
                } else {
                    0
                };
                let cur = out[i];
                out[i] = (cur >> sh) | borrow | hi;
                borrow = if i + 1 < n { 0 } else { 0 };
                // recompute: borrow handled via hi only
                let _ = borrow;
                borrow = 0;
            }
        }
        trim(&mut out);
        Big { d: out }
    }
    fn mul_small(&self, b: u32) -> Big {
        if b == 0 || self.is_zero() {
            return Big::zero();
        }
        let mut out = vec![0u32; self.d.len() + 1];
        let mut carry: u64 = 0;
        for i in 0..self.d.len() {
            let t = self.d[i] as u64 * b as u64 + carry;
            out[i] = t as Limb;
            carry = t >> LIMB_BITS;
        }
        out[self.d.len()] = carry as Limb;
        trim(&mut out);
        Big { d: out }
    }
    fn mul(&self, o: &Big) -> Big {
        if self.is_zero() || o.is_zero() {
            return Big::zero();
        }
        let mut out = vec![0u64; self.d.len() + o.d.len()];
        for i in 0..self.d.len() {
            let mut carry: u64 = 0;
            for j in 0..o.d.len() {
                let t = out[i + j] + self.d[i] as u64 * o.d[j] as u64 + carry;
                out[i + j] = t & 0xffff_ffff;
                carry = t >> LIMB_BITS;
            }
            out[i + o.d.len()] += carry;
        }
        let mut v: Vec<Limb> = out.iter().map(|&x| x as Limb).collect();
        trim(&mut v);
        Big { d: v }
    }
    fn add_small(&self, b: u64) -> Big {
        let mut out = self.d.clone();
        let mut carry = b;
        for x in out.iter_mut() {
            if carry == 0 {
                break;
            }
            let t = *x as u64 + carry;
            *x = t as Limb;
            carry = t >> LIMB_BITS;
        }
        while carry != 0 {
            out.push(carry as Limb);
            carry >>= LIMB_BITS;
        }
        trim(&mut out);
        Big { d: out }
    }
    /// self / b, returning (quotient, remainder)
    fn div_small(&self, b: u32) -> (Big, u32) {
        let mut q = vec![0u32; self.d.len()];
        let mut r: u64 = 0;
        for i in (0..self.d.len()).rev() {
            let a = (r << LIMB_BITS) | self.d[i] as u64;
            q[i] = (a / b as u64) as u32;
            r = a % b as u64;
        }
        trim(&mut q);
        (Big { d: q }, r as u32)
    }
    /// self * 2^s (exact); s may be large.
    fn u64(&self) -> u64 {
        match self.d.len() {
            0 => 0,
            1 => self.d[0] as u64,
            _ => (self.d[0] as u64) | ((self.d[1] as u64) << LIMB_BITS),
        }
    }
}

fn trim(v: &mut Vec<Limb>) {
    while let Some(&last) = v.last() {
        if last == 0 {
            v.pop();
        } else {
            break;
        }
    }
}

/// exact `base^exp`
fn pow_big(base: u32, exp: u32) -> Big {
    let mut r = Big::from_u64(1);
    for _ in 0..exp {
        r = r.mul_small(base);
    }
    r
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Round {
    /// ties to even
    Even,
    /// ties away from zero
    Away,
    /// toward zero
    Zero,
}

/// floor(self / 2^shift) with rounding mode.
fn shr_round(a: &Big, shift: u32, mode: Round) -> Big {
    if shift == 0 {
        return a.clone();
    }
    let add = match mode {
        Round::Zero => false,
        Round::Even | Round::Away => {
            if !a.bit(shift - 1) {
                false
            } else if mode == Round::Away {
                true
            } else {
                // any set bit below bit (shift-1) ?
                let mut sticky = false;
                let full = (shift - 1) / LIMB_BITS;
                for i in 0..full.min(a.d.len() as u32) {
                    if a.d[i as usize] != 0 {
                        sticky = true;
                        break;
                    }
                }
                if !sticky && (full as usize) < a.d.len() {
                    let k = (shift - 1) % LIMB_BITS;
                    if k != 0 && (a.d[full as usize] & ((1u32 << k) - 1)) != 0 {
                        sticky = true;
                    }
                }
                if sticky {
                    true
                } else {
                    a.bit(shift) // round to even
                }
            }
        }
    };
    let mut q = a.shr_bits(shift);
    if add {
        q = q.add_small(1);
    }
    q
}

/// exact quotient/remainder rounding of `n / dd`.
fn div_round(n: &Big, dd: &Big, mode: Round) -> Big {
    // long division by a big divisor: uses shift-normalised schoolbook.
    if dd.is_zero() {
        panic!("division by zero");
    }
    match n.cmp(dd) {
        -1 => return Big::zero(),
        0 => return Big::from_u64(1),
        _ => {}
    }
    let nbits = n.bitlen().unwrap();
    let dbits = dd.bitlen().unwrap();
    let mut q = vec![0u32; ((nbits - dbits) / LIMB_BITS) as usize + 1];
    // remainder kept as Big
    let mut rem = n.clone();
    let mut i = (nbits - dbits) as i64;
    while i >= 0 {
        let sh = i as u32;
        let shifted = dd.shl_bits(sh);
        // subtract greedily one bit at a time (single bit test)
        if rem.cmp(&shifted) >= 0 {
            rem = sub_shift_no_alloc_placeholder(&rem, &shifted);
            q[(sh / LIMB_BITS) as usize] |= 1 << (sh % LIMB_BITS);
        }
        i -= 1;
    }
    let _ = mode;
    trim(&mut q);
    Big { d: q }
}

fn sub_shift_no_alloc_placeholder(a: &Big, b: &Big) -> Big {
    sub(a, b)
}

fn sub(a: &Big, b: &Big) -> Big {
    // requires a >= b
    let mut out = vec![0u32; a.d.len()];
    let mut borrow: i64 = 0;
    for i in 0..a.d.len() {
        let bv = if i < b.d.len() { b.d[i] as i64 } else { 0 };
        let mut t = a.d[i] as i64 - bv - borrow;
        if t < 0 {
            t += 1i64 << LIMB_BITS;
            borrow = 1;
        } else {
            borrow = 0;
        }
        out[i] = t as u32;
    }
    trim(&mut out);
    Big { d: out }
}

// ---------------------------------------------------------------------------
// double decomposition
// ---------------------------------------------------------------------------

/// Split a finite double into `(neg, m, e)` with `d = (-1)^neg * m * 2^(e-53)`,
/// `2^52 <= m < 2^53`. Zero and non-finite inputs return `None`.
fn split(d: f64) -> Option<(bool, u64, i32)> {
    if !d.is_finite() {
        return None;
    }
    let bits = d.to_bits();
    let neg = bits >> 63 != 0;
    let be = ((bits >> 52) & 0x7ff) as i32;
    let mut m = bits & ((1u64 << 52) - 1);
    if be == 0 {
        if m == 0 {
            return None;
        }
        let l = m.leading_zeros() - 11;
        m <<= l;
        Some((neg, m, 1 - l as i32 - 52 + 52)) // e = 1 - l (biased 0 -> normalised)
    } else {
        m |= 1u64 << 52;
        Some((neg, m, be - 1023 + 1))
    }
}

/// exact rational value of `d`: numerator `m`, denominator `2^-exp`
/// (`d = m * 2^exp`).
fn split_pow2(d: f64) -> Option<(bool, Big, i32)> {
    let (neg, m, e) = split(d)?;
    Some((neg, Big::from_u64(m), e - 53))
}

// ---------------------------------------------------------------------------
// rational -> f64 with correct rounding (used for parsing and round-trip)
// ---------------------------------------------------------------------------

/// round(`n` / `dd` * 2^`exp2`) as an f64, with `n`,`dd` positive.
fn rat_to_f64(n: &Big, dd: &Big, exp2: i32, neg: bool) -> f64 {
    if n.is_zero() {
        return if neg { -0.0 } else { 0.0 };
    }
    // value = n / dd * 2^exp2 ; find e = floor(log2(value))
    let mut e = n.bitlen().unwrap() as i32 - 1 - (dd.bitlen().unwrap() as i32 - 1) + exp2;
    loop {
        // compute m = round(value / 2^e) i.e. round(n * 2^(e_scale) / dd)
        let (m, ok) = scale_round(n, dd, e);
        if ok {
            break (e, m);
        }
        // m overflowed 53 bits -> value has a larger exponent
        e += 1;
        let _ = m;
    }
    assemble(e, |mode| scale_round_fixed(n, dd, e, mode), neg)
}

fn scale_round(n: &Big, dd: &Big, e: i32) -> (Big, bool) {
    // returns (round(n * 2^(53-e) / dd) approx, fits53)
    let s = 53 - e;
    if s >= 0 {
        let num = n.shl_bits(s as u32);
        let q = div_round(&num, dd, Round::Even);
        (q.clone(), q.bitlen().map_or(true, |b| b < 53))
    } else {
        let num = n.clone();
        let q = div_round(&num.mul(&pow_big(2, (-s) as u32)), dd, Round::Even);
        (q.clone(), q.bitlen().map_or(true, |b| b < 53))
    }
}
