//! ECMAScript number formatting/parsing (`f64` <-> text) + abstract ops.
//!
//! ToString(10): shortest-roundtrip digits (Rust float printing) + the ES
//! exponent-switch rule (ECMA-262 §6.1.6.1.20). Radix strings, ToFixed,
//! ToPrecision, Number(s) parsing, and ToIntN/ToUintN per spec.

/// Shortest roundtrip digits of |a| (no separators) and decimal exponent e,
/// value = 0.d1d2... x 10^e (d1 != '0' unless digits == "0").
fn shortest(a: f64) -> (String, i32) {
    let s = format!("{a:e}");
    let (mant, exp) = s.split_once('e').unwrap();
    let e: i32 = exp.parse().unwrap();
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    (digits, e)
}

/// ECMA ToString(10).
pub fn to_js_string(n: f64) -> String {
    if n.is_nan() {
        return "NaN".into();
    }
    if n == f64::INFINITY {
        return "Infinity".into();
    }
    if n == f64::NEG_INFINITY {
        return "-Infinity".into();
    }
    if n == 0.0 {
        return "0".into(); // covers -0
    }
    let neg = n < 0.0 || n.is_sign_negative();
    let (digits, e) = shortest(n.abs());
    let n_digits = digits.len() as i32;
    let k = e + 1; // decimal point position
    let body = if n_digits <= k && k <= 21 {
        format!("{}{}", digits, "0".repeat((k - n_digits) as usize))
    } else if 0 < k && k <= 21 {
        format!("{}.{}", &digits[..k as usize], &digits[k as usize..])
    } else if -6 < k && k <= 0 {
        format!("0.{}{}", "0".repeat((-k) as usize), digits)
    } else if n_digits == 1 {
        format!("{}e{}{}", digits, if k - 1 >= 0 { '+' } else { '-' }, (k - 1).abs())
    } else {
        format!("{}.{}e{}{}", &digits[..1], &digits[1..], if k - 1 >= 0 { '+' } else { '-' }, (k - 1).abs())
    };
    if neg {
        format!("-{body}")
    } else {
        body
    }
}

/// Number.prototype.toFixed: half-up on the exact binary value. Err on digits>100.
pub fn to_fixed(n: f64, digits: u32) -> Result<String, String> {
    if digits > 100 {
        return Err("toFixed() digits argument must be between 0 and 100".into());
    }
    if n.is_nan() {
        return Ok("NaN".into());
    }
    if n.is_infinite() {
        return Ok(if n > 0.0 { "Infinity".into() } else { "-Infinity".into() });
    }
    let neg = n < 0.0 || n.is_sign_negative();
    let a = n.abs();
    if a >= 1e21 {
        return Ok(to_js_string(n));
    }
    // half-up of exact value scaled by 10^d: for a>=2^52 scaled overflows to
    // inf? no: a<1e21, d<=100 can overflow -> then value is integer already.
    let scale = 10f64.powi(digits as i32);
    let scaled = a * scale;
    if !scaled.is_finite() {
        // huge fractional requested: emit exact integer + zeros via radix path
        let int_s = int_as_decimal(a.floor());
        let out = if digits == 0 { int_s } else { format!("{int_s}.{}", "0".repeat(digits as usize)) };
        return Ok(sign(out, neg));
    }
    // half-up exactly: floor(x+0.5). Float error can straddle halves; guard
    // by testing distance to nearest half-integer.
    let fl = scaled.floor();
    let diff = scaled - fl;
    let mut rounded = fl + if diff > 0.5 { 1.0 } else { 0.0 };
    if (diff - 0.5).abs() < f64::EPSILON * scaled.max(1.0) {
        // tie: compare exact via mantissa*10^d split (scaled = s.m * 2^e; the
        // .5 tie means scaled == k + 1/2 exactly — check by doubling).
        let twice = scaled * 2.0;
        if twice % 2.0 == 1.0 {
            rounded = fl + 1.0;
        }
    }
    let s = int_as_decimal(rounded);
    let out = if digits == 0 {
        s
    } else {
        let d = digits as usize;
        let pad = "0".repeat(d.saturating_sub(s.len()));
        if s.len() > d {
            let split = s.len() - d;
            format!("{}.{}", &s[..split], &s[split..])
        } else {
            format!("0.{pad}{s}")
        }
    };
    Ok(sign(out, neg))
}

fn int_as_decimal(x: f64) -> String {
    if x < 9007199254740992.0 && x >= 0.0 {
        (x as u64).to_string()
    } else {
        // digit extraction for f64-integers beyond 2^53
        let mut digs: Vec<u8> = Vec::new();
        let mut v = x;
        while v >= 1.0 {
            let d = (v % 10.0).round().abs() as u8;
            digs.push(b'0' + d.min(9));
            v = (v / 10.0).floor();
        }
        if digs.is_empty() {
            digs.push(b'0');
        }
        digs.reverse();
        String::from_utf8(digs).unwrap()
    }
}

/// Number.prototype.toPrecision. Exponent form iff scientific e < -6 or e >= p;
/// rounding on the shortest-roundtrip decimal (matches V8/QuickJS behavior).
pub fn to_precision(n: f64, p: u32) -> Result<String, String> {
    if !(1..=100).contains(&p) {
        return Err("toPrecision() argument must be between 1 and 100".into());
    }
    if n.is_nan() {
        return Ok("NaN".into());
    }
    if n.is_infinite() {
        return Ok(if n > 0.0 { "Infinity".into() } else { "-Infinity".into() });
    }
    let neg = n < 0.0 || n.is_sign_negative();
    let (digits, mut e) = shortest(n.abs()); // n = digits * 10^e, digits like "12345"
    let p = p as usize;
    let mut digits = round_digits(&digits, p);
    if digits.len() > p {
        // 9.99 -> 10.0 carry: keep p digits of "1000...", bump exponent
        digits = digits.chars().take(p).collect();
        e += 1;
    } else {
        digits = pad_zeros(digits, p);
    }
    let k = e + 1; // integer digit count
    let out = if e <= -6 || e >= p as i32 {
        let mantissa = if p == 1 { digits } else { format!("{}.{}", &digits[..1], &digits[1..]) };
        format!("{mantissa}e{}{}", if e >= 0 { '+' } else { '-' }, e.abs())
    } else if k <= 0 {
        format!("0.{}{}", "0".repeat((-k) as usize), digits)
    } else if (k as usize) >= p {
        digits
    } else {
        let k = k as usize;
        format!("{}.{}", &digits[..k], &digits[k..])
    };
    Ok(sign(out, neg))
}

/// Number.prototype.toExponential (spec 21.1.3.22): mantissa with a leading
/// digit + `digits` fraction digits (shortest roundtrip when omitted) times
/// 10^e. Err on digits>100.
pub fn to_exponential(n: f64, digits: Option<u32>) -> Result<String, String> {
    if let Some(d) = digits {
        if d > 100 {
            return Err("toExponential() argument must be between 0 and 100".into());
        }
    }
    if n.is_nan() {
        return Ok("NaN".into());
    }
    if n.is_infinite() {
        return Ok(if n > 0.0 { "Infinity".into() } else { "-Infinity".into() });
    }
    let neg = n < 0.0 || n.is_sign_negative();
    let a = n.abs();
    if a == 0.0 {
        // ±0 ⇒ unsigned zero form (§21.1.3.22 step 7)
        let d = digits.unwrap_or(0) as usize;
        let mant = if d == 0 { "0".to_string() } else { format!("0.{}", "0".repeat(d)) };
        return Ok(format!("{mant}e+0"));
    }
    let (d0, mut e) = shortest(a); // a = digits * 10^e
    let mut s = match digits {
        None => {
            let t = d0.trim_end_matches('0').to_string();
            if t.is_empty() { "0".to_string() } else { t }
        }
        Some(p) => {
            let sig = p as usize + 1;
            let mut r = round_digits(&d0, sig);
            if r.len() > sig {
                // 9.99 → 10.0 carry: keep sig digits, bump exponent
                r = r.chars().take(sig).collect();
                e += 1;
            }
            pad_zeros(r, sig)
        }
    };
    if s.is_empty() {
        s = "0".into();
    }
    let frac = &s[1..];
    let mantissa = if frac.is_empty() { s[..1].to_string() } else { format!("{}.{}", &s[..1], frac) };
    Ok(sign(format!("{mantissa}e{}{}", if e >= 0 { '+' } else { '-' }, e.abs()), neg))
}

/// Round decimal digits (no exponent, no leading zeros) to `p` significant
/// digits, half-up on the extra digit. May return p+1 digits ("1000").
fn round_digits(d: &str, p: usize) -> String {
    if d.len() <= p {
        return d.to_string();
    }
    let mut v: Vec<u8> = d.as_bytes()[..p].to_vec();
    let up = d.as_bytes()[p] >= b'5';
    if up {
        let mut i = v.len();
        loop {
            if i == 0 {
                v.insert(0, b'1');
                break;
            }
            i -= 1;
            if v[i] == b'9' {
                v[i] = b'0';
            } else {
                v[i] += 1;
                break;
            }
        }
    }
    String::from_utf8(v).unwrap()
}

fn pad_zeros(mut s: String, p: usize) -> String {
    while s.len() < p {
        s.push('0');
    }
    s
}

fn sign(s: String, neg: bool) -> String {
    if neg && !s.chars().all(|c| c == '0' || c == '.') {
        format!("-{s}")
    } else {
        s
    }
}

/// Number.prototype.toString(radix) for 2..=36 (radix 10 delegates).
pub fn to_radix(n: f64, radix: u32) -> Result<String, String> {
    if !(2..=36).contains(&radix) {
        return Err("toString() radix must be between 2 and 36".into());
    }
    if radix == 10 {
        return Ok(to_js_string(n));
    }
    if n.is_nan() {
        return Ok("NaN".into());
    }
    if n.is_infinite() {
        return Ok(if n > 0.0 { "Infinity".into() } else { "-Infinity".into() });
    }
    let neg = n < 0.0 || n.is_sign_negative();
    let a = n.abs();
    let mut int_part = a.floor();
    let mut frac = a - int_part;
    let mut int_s = String::new();
    if int_part == 0.0 {
        int_s.push('0');
    } else {
        let mut buf: Vec<char> = Vec::new();
        // integer part: exact while < 2^53, then f64-long division
        if int_part < 9007199254740992.0 {
            let mut v = int_part as u64;
            while v > 0 {
                buf.push(digit(v % radix as u64));
                v /= radix as u64;
            }
        } else {
            let mut v = int_part;
            while v >= 1.0 {
                let mut q = v / radix as f64;
                let qi = q.floor();
                q = qi;
                let rem = (v - q * radix as f64).round().abs();
                buf.push(digit(rem.min(radix as f64 - 1.0) as u64));
                v = q;
            }
        }
        buf.reverse();
        int_s.extend(buf);
    }
    if frac <= 0.0 {
        return Ok(sign(int_s, neg));
    }
    // exact expansion: value = mant * 2^-shift (mant < 2^53)
    let (mant, shift) = fixed_point(a);
    let mut frac_s = String::new();
    if shift <= 60 {
        let mask = (1u128 << shift) - 1;
        let mut f = mant as u128 & mask; // pure fraction part
        let r = radix as u128;
        let mut guard = 0usize;
        while f != 0 && guard < 1100 {
            f *= r;
            let d = (f >> shift) as u32;
            frac_s.push(digit(d as u64));
            f &= mask;
            guard += 1;
        }
    } else {
        let mut f = frac;
        let mut guard = 0usize;
        while f > 0.0 && guard < 1100 {
            f *= radix as f64;
            let d = f.floor();
            frac_s.push(digit(d as u64));
            f -= d;
            guard += 1;
        }
    }
    if frac_s.is_empty() {
        frac_s.push('0');
    }
    Ok(sign(format!("{int_s}.{frac_s}"), neg))
}

/// Decompose positive f64 < 2^53 fraction part into mantissa * 2^-shift (exact).
fn fixed_point(x: f64) -> (u64, u32) {
    let bits = x.to_bits();
    let exp_raw = ((bits >> 52) & 0x7FF) as i32;
    let mant = bits & ((1u64 << 52) - 1);
    if exp_raw == 0 {
        // subnormal: value = mant * 2^-1074
        (mant, 1074)
    } else {
        let m = mant | (1u64 << 52);
        let shift = 1075 - exp_raw; // value = m * 2^-shift
        (m, shift as u32)
    }
}

fn digit(v: u64) -> char {
    let d = (v % 36) as u32;
    if d < 10 {
        (b'0' + d as u8) as char
    } else {
        (b'a' + (d - 10) as u8) as char
    }
}

/// StringNumericLiteral → f64. None means NaN.
pub fn parse(s: &str) -> Option<f64> {
    let t = trim_js(s);
    if t.is_empty() {
        return Some(0.0);
    }
    match t {
        "Infinity" | "+Infinity" => return Some(f64::INFINITY),
        "-Infinity" => return Some(f64::NEG_INFINITY),
        "NaN" | "+NaN" | "-NaN" => return Some(f64::NAN),
        _ => {}
    }
    let bytes = t.as_bytes();
    let mut i = 0usize;
    let sign = match bytes[0] {
        b'+' => {
            i = 1;
            1.0
        }
        b'-' => {
            i = 1;
            -1.0
        }
        _ => 1.0,
    };
    let rest = &t[i..];
    if rest.is_empty() {
        return None;
    }
    // prefixes
    let lower = rest.to_ascii_lowercase();
    if let Some(hex) = lower.strip_prefix("0x") {
        if hex.contains('_') || hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return None;
        }
        let hex_clean = hex.replace('_', "");
        if hex_clean.is_empty() {
            return None;
        }
        let mut v: f64 = 0.0;
        for c in hex_clean.bytes() {
            v = v * 16.0 + (c as char).to_digit(16)? as f64;
        }
        return Some(sign * v);
    }
    if let Some(bin) = lower.strip_prefix("0b") {
        if bin.contains('_') || bin.is_empty() || !bin.bytes().all(|b| b == b'0' || b == b'1') {
            return None;
        }
        let b2 = bin.replace('_', "");
        if b2.is_empty() {
            return None;
        }
        let mut v: f64 = 0.0;
        for c in b2.bytes() {
            v = v * 2.0 + (c - b'0') as f64;
        }
        return Some(sign * v);
    }
    if let Some(oct) = lower.strip_prefix("0o") {
        if oct.contains('_') || oct.is_empty() || !oct.bytes().all(|b| (b'0'..=b'7').contains(&b)) {
            return None;
        }
        let o2 = oct.replace('_', "");
        if o2.is_empty() {
            return None;
        }
        let mut v: f64 = 0.0;
        for c in o2.bytes() {
            v = v * 8.0 + (c - b'0') as f64;
        }
        return Some(sign * v);
    }
    // decimal literal: OptionalDigits . OptionalDigits ExponentPart?
    if !rest.bytes().all(|b| b.is_ascii_digit() || b == b'.' || b == b'_' || b == b'e' || b == b'E' || b == b'+' || b == b'-') {
        return None;
    }
    // StringNumericLiteral has no numeric separators (lexer strips those itself).
    if rest.contains('_') {
        return None;
    }
    let clean = rest;
    if clean.is_empty() || !clean.bytes().any(|b| b.is_ascii_digit()) {
        return None;
    }
    // structurally validate decimal
    let mut seen_digit = false;
    let mut seen_dot = false;
    let mut seen_e = false;
    let mut e_first = true;
    let mut prev_exp_sign_ok = false;
    let chars: Vec<char> = clean.chars().collect();
    let mut idx = 0usize;
    let mut ok = true;
    while idx < chars.len() {
        let c = chars[idx];
        if c.is_ascii_digit() {
            seen_digit = true;
            prev_exp_sign_ok = if seen_e { false } else { true };
            if seen_e && e_first {
                e_first = false;
            }
        } else if c == '.' {
            if seen_dot || seen_e {
                ok = false;
                break;
            }
            seen_dot = true;
            prev_exp_sign_ok = false;
        } else if c == 'e' || c == 'E' {
            if seen_e || !seen_digit {
                ok = false;
                break;
            }
            seen_e = true;
            e_first = true;
            prev_exp_sign_ok = true;
        } else if (c == '+' || c == '-') && seen_e && e_first && prev_exp_sign_ok {
            e_first = false;
            prev_exp_sign_ok = false;
            // exponent may be empty until digits checked at end
            if idx + 1 >= chars.len() {
                ok = false;
            }
        } else {
            ok = false;
            break;
        }
        idx += 1;
    }
    if !ok || !seen_digit || (seen_e && e_first) {
        return None;
    }
    Some(sign * clean.parse::<f64>().ok()?)
}


/// ECMAScript WhiteSpace + LineTerminator trim.
pub fn trim_js(s: &str) -> &str {
    let ws = |c: char| {
        matches!(
            c,
            '\t' | '\u{000B}' | '\u{000C}' | '\u{FEFF}' | '\u{00A0}' | '\n' | '\r' | '\u{2028}' | '\u{2029}' | ' '
        ) || ('\u{1680}'..='\u{1680}').contains(&c)
            || ('\u{2000}'..='\u{200A}').contains(&c)
            || c == '\u{202F}'
            || c == '\u{205F}'
            || c == '\u{3000}'
    };
    let t = s.trim_start_matches(ws);
    t.trim_end_matches(ws)
}

/// ToIntegerOrInfinity.
pub fn to_integer(n: f64) -> f64 {
    if n.is_nan() {
        0.0
    } else if n.is_infinite() {
        n
    } else if n < 0.0 {
        n.ceil()
    } else {
        n.floor()
    }
}

/// ToLength, spec-capped at 2^53-1 (never errors here).
pub fn to_length(n: f64) -> u64 {
    let t = to_integer(n);
    if t <= 0.0 {
        0
    } else if t > 9007199254740991.0 {
        9007199254740991
    } else {
        t as u64
    }
}

/// ToInt32 per ECMA §7.1.4.
pub fn to_int32(n: f64) -> i32 {
    to_int_n(n, 32)
}

pub fn to_uint32(n: f64) -> u32 {
    to_int32(n) as u32
}

pub fn to_int16(n: f64) -> i16 {
    to_int_n(n, 16) as i16
}

pub fn to_uint16(n: f64) -> u16 {
    to_int_n(n, 16) as u16
}

pub fn to_uint8_clamp(n: f64) -> u8 {
    if n.is_nan() || n <= 0.0 {
        0
    } else if n >= 255.0 {
        255
    } else {
        round_ties_even(n) as u8
    }
}

fn to_int_n(n: f64, bits: u32) -> i32 {
    if n.is_nan() || n.is_infinite() {
        return 0;
    }
    let int = if n < 0.0 { n.ceil() } else { n.floor() };
    let two_bits = (1u64 << bits) as f64;
    let mut w = int % two_bits;
    if w < 0.0 {
        w += two_bits;
    }
    let half = (1i64 << (bits - 1)) as f64;
    if w >= half {
        w -= two_bits;
    }
    w as i32
}

fn round_ties_even(n: f64) -> f64 {
    let f = n.floor();
    let d = n - f;
    if d > 0.5 {
        f + 1.0
    } else if d < 0.5 {
        f
    } else if (f as i64) % 2 == 0 {
        f
    } else {
        f + 1.0
    }
}

/// CanonicalNumericIndexString (7.1.19).
pub fn canonical_numeric_index(s: &str) -> Option<u32> {
    if s == "-0" {
        return None;
    }
    let n = parse(s)?;
    if to_js_string(n) == s && n >= 0.0 && n < 4294967295.0 && n.fract() == 0.0 {
        Some(n as u32)
    } else {
        None
    }
}

pub fn is_same_zero(a: f64, b: f64) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn to_string_core() {
        assert_eq!(to_js_string(0.1 + 0.2), "0.30000000000000004");
        assert_eq!(to_js_string(1.0), "1");
        assert_eq!(to_js_string(-0.0), "0");
        assert_eq!(to_js_string(f64::MAX), "1.7976931348623157e+308");
        assert_eq!(to_js_string(f64::MIN_POSITIVE), "2.2250738585072014e-308");
        assert_eq!(to_js_string(f64::from_bits(1)), "5e-324");
        assert_eq!(to_js_string(1e21), "1e+21");
        assert_eq!(to_js_string(1e20), "100000000000000000000");
        assert_eq!(to_js_string(1e-7), "1e-7");
        assert_eq!(to_js_string(1e-6), "0.000001");
        assert_eq!(to_js_string(0.000123), "0.000123");
        assert_eq!(to_js_string(1.5), "1.5");
        assert_eq!(to_js_string(f64::INFINITY), "Infinity");
        assert_eq!(to_js_string(-f64::INFINITY), "-Infinity");
        assert_eq!(to_js_string(f64::NAN), "NaN");
        assert_eq!(to_js_string(123456.789), "123456.789");
        assert_eq!(to_js_string(100.0), "100");
        assert_eq!(to_js_string(3.0 / 7.0), "0.42857142857142855");
    }

    #[test]
    fn fixed_core() {
        assert_eq!(to_fixed(1.234, 2).unwrap(), "1.23");
        assert_eq!(to_fixed(1.005, 2).unwrap(), "1.00");
        assert_eq!(to_fixed(2.5, 0).unwrap(), "3");
        assert_eq!(to_fixed(1.0, 5).unwrap(), "1.00000");
        assert_eq!(to_fixed(-1.5, 1).unwrap(), "-1.5");
        assert_eq!(to_fixed(0.5, 1).unwrap(), "0.5");
        assert_eq!(to_fixed(0.0, 2).unwrap(), "0.00");
        assert_eq!(to_fixed(-0.0, 2).unwrap(), "0.00");
        assert!(to_fixed(1.0, 101).is_err());
        assert_eq!(to_fixed(1e21, 2).unwrap(), "1e+21");
        assert_eq!(to_fixed(1234.5, 1).unwrap(), "1234.5");
    }

    #[test]
    fn precision_core() {
        assert_eq!(to_precision(123.456, 5).unwrap(), "123.46");
        assert_eq!(to_precision(1.005, 4).unwrap(), "1.005");
        assert_eq!(to_precision(1234.56, 3).unwrap(), "1.23e+3");
        assert_eq!(to_precision(0.000123, 3).unwrap(), "0.000123");
        assert_eq!(to_precision(0.0000123, 3).unwrap(), "0.0000123");
        assert_eq!(to_precision(1000.0, 5).unwrap(), "1000.0");
        assert_eq!(to_precision(1000.0, 1).unwrap(), "1e+3");
        assert_eq!(to_precision(9.9, 1).unwrap(), "1e+1");
        assert_eq!(to_precision(0.00042, 1).unwrap(), "0.0004");
    }

    #[test]
    fn radix_core() {
        assert_eq!(to_radix(255.0, 16).unwrap(), "ff");
        assert_eq!(to_radix(0.5, 2).unwrap(), "0.1");
        assert_eq!(to_radix(8.0, 8).unwrap(), "10");
        assert_eq!(to_radix(-5.0, 2).unwrap(), "-101");
        assert_eq!(to_radix(0.0, 16).unwrap(), "0");
        assert_eq!(to_radix(1.0 / 3.0, 16).unwrap(), "0.55555555555554");
        assert!(to_radix(1.0, 1).is_err());
    }

    #[test]
    fn parse_core() {
        assert_eq!(parse(""), Some(0.0));
        assert_eq!(parse(" 12\t"), Some(12.0));
        assert_eq!(parse("0x10"), Some(16.0));
        assert_eq!(parse("0b11"), Some(3.0));
        assert_eq!(parse("0o10"), Some(8.0));
        assert_eq!(parse(".5"), Some(0.5));
        assert_eq!(parse("5."), Some(5.0));
        assert_eq!(parse("1e5"), Some(100000.0));
        assert_eq!(parse("1E+5"), Some(100000.0));
        assert_eq!(parse("1e-5"), Some(0.00001));
        assert_eq!(parse("+"), None);
        assert_eq!(parse("0777"), Some(777.0));
        assert_eq!(parse("Infinity"), Some(f64::INFINITY));
        assert_eq!(parse("infinity"), None);
        assert_eq!(parse("nan"), None);
        assert_eq!(parse("1_000"), None);
        assert_eq!(parse("0x1p4"), None);
        assert_eq!(parse("1e"), None);
        assert_eq!(parse("0x"), None);
        assert_eq!(parse("1e+5"), Some(100000.0));
    }

    #[test]
    fn integer_ops() {
        assert_eq!(to_int32(4294967296.0), 0);
        assert_eq!(to_int32(-1.0), -1);
        assert_eq!(to_int32(2147483648.0), -2147483648);
        assert_eq!(to_int32(f64::NAN), 0);
        assert_eq!(to_uint32(-1.0), 4294967295);
        assert_eq!(to_uint16(65537.0), 1);
        assert_eq!(to_uint8_clamp(-2.0), 0);
        assert_eq!(to_uint8_clamp(255.9), 255);
        assert_eq!(to_uint8_clamp(2.5), 2);
        assert_eq!(to_uint8_clamp(3.5), 4);
        assert_eq!(to_length(-1.0), 0);
        assert_eq!(to_integer(-1.5), -1.0);
        assert!(is_same_zero(0.0, -0.0));
        assert_eq!(canonical_numeric_index("4294967294"), Some(4294967294));
        assert_eq!(canonical_numeric_index("-0"), None);
    }
}
