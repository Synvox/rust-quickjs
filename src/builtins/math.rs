//! `Math` intrinsic (ECMA-262 §21.5), mirroring quickjs-ng
//! `js_math_funcs` (`quickjs.c:49567`): every one-arg transcendental is a
//! direct f64 libm call after `ToNumber`; `pow` carries quickjs-ng's
//! IEEE-incompatible corner (`|a| == 1 && !isfinite(b)` ⇒ NaN); `round`
//! is the spec's half-up (`floor(x + 0.5)`, so `Math.round(-0.5)` is
//! `-0`); `min`/`max` stick at NaN and preserve ±0 (min(-0, +0) = -0,
//! max = +0); `fround` narrows via the exact f64→f32 double-rounding
//! correction (upstream `js_math_fround`).

use crate::context::{Context, NativeFn, Realm};
use crate::error::{JsError, JsResult};
use crate::number::{to_int32, to_uint32};
use crate::object::{PropFlags, PropKey};
use crate::value::JSValue;

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let ns = cx.new_plain();
    let ns_o = ns.as_object().unwrap();
    let g = realm.global;
    let k = PropKey::from_atom(cx.intern("Math"));
    cx.define_value(g, k, ns.clone(), PropFlags::READ_ONLY);
    realm.ctors.insert("Math", ns_o);
    // @@toStringTag = "Math" (configurable)
    let ttk = PropKey::symbol(realm.wks.to_string_tag.as_symbol().unwrap());
    cx.define_value(ns_o, ttk, JSValue::from("Math"), PropFlags { writable: false, enumerable: false, configurable: true });

    let methods: &[(&str, usize, NativeFn)] = &[
        ("abs", 1, m_abs),
        ("acos", 1, m_acos),
        ("acosh", 1, m_acosh),
        ("asin", 1, m_asin),
        ("asinh", 1, m_asinh),
        ("atan", 1, m_atan),
        ("atan2", 2, m_atan2),
        ("atanh", 1, m_atanh),
        ("cbrt", 1, m_cbrt),
        ("ceil", 1, m_ceil),
        ("clz32", 1, m_clz32),
        ("cos", 1, m_cos),
        ("cosh", 1, m_cosh),
        ("exp", 1, m_exp),
        ("expm1", 1, m_expm1),
        ("floor", 1, m_floor),
        ("fround", 1, m_fround),
        ("hypot", 2, m_hypot),
        ("imul", 2, m_imul),
        ("log", 1, m_log),
        ("log1p", 1, m_log1p),
        ("log10", 1, m_log10),
        ("log2", 1, m_log2),
        ("max", 2, m_max),
        ("min", 2, m_min),
        ("pow", 2, m_pow),
        ("random", 0, m_random),
        ("round", 1, m_round),
        ("sign", 1, m_sign),
        ("sin", 1, m_sin),
        ("sinh", 1, m_sinh),
        ("sqrt", 1, m_sqrt),
        ("tan", 1, m_tan),
        ("tanh", 1, m_tanh),
        ("trunc", 1, m_trunc),
    ];
    for (name, len, f) in methods {
        let nf = cx.new_native_fn(name, *len, *f, JSValue::Undefined);
        let k = PropKey::from_atom(cx.intern(name));
        cx.define_value(ns_o, k, nf, PropFlags::HIDDEN);
    }
    // constants: writable:false, enumerable:true, configurable:false
    let consts: &[(&str, f64)] = &[
        ("E", std::f64::consts::E),
        ("LN10", 2.302585092994046),
        ("LN2", std::f64::consts::LN_2),
        ("LOG2E", 1.4426950408889634),
        ("LOG10E", 0.4342944819032518),
        ("PI", std::f64::consts::PI),
        ("SQRT1_2", std::f64::consts::FRAC_1_SQRT_2),
        ("SQRT2", std::f64::consts::SQRT_2),
    ];
    for (name, v) in consts {
        let k = PropKey::from_atom(cx.intern(name));
        cx.define_value(ns_o, k, JSValue::Number(*v), PropFlags { writable: false, enumerable: true, configurable: false });
    }
}

/// `ToNumber(arg0)`
fn num(cx: &mut Context, a: &[JSValue]) -> JsResult<f64> {
    cx.to_number(a.first().cloned().unwrap_or(JSValue::Undefined))
}

/// quickjs-ng `js_math_pow`: `|a| == 1 && b` not finite ⇒ NaN
fn math_pow(a: f64, b: f64) -> f64 {
    if !b.is_finite() && a.abs() == 1.0 {
        f64::NAN
    } else {
        a.powf(b)
    }
}

/// spec/quickjs round (`js_math_round`, bit-faithful): |x| < 1 with
/// |x| ≤ 0.5 ⇒ ±0 (sign retained: round(-0.5) is -0); other |x| < 1 and
/// fractional ⇒ ±1 / half-up integer; integers and ±∞ unchanged
fn math_round(x: f64) -> f64 {
    let mut u = x.to_bits();
    let e = (u >> 52) & 0x7ff;
    if e < 1023 {
        if e == 1023 - 1 && u != 0xbfe0000000000000 {
            // |x| > 0.5 (but NOT -0.5) or x == +0.5: ±1
            u = (u & (1u64 << 63)) | (1023u64 << 52);
        } else {
            // |x| < 0.5 ⇒ ±0, and exactly -0.5 ⇒ -0 (ES2015 sign
            // retention; node v25 + quickjs js_math_round agree)
            u &= 1u64 << 63;
        }
    } else if e < 1023 + 52 {
        let s = u >> 63;
        let one = 1u64 << (52 - (e - 1023));
        u = u.wrapping_add((one >> 1) - s);
        u &= !(one - 1);
    }
    f64::from_bits(u)
}

/// upstream `js_fmax`: zeros AND the sign bit (−0 only when both −0)
fn fmax(a: f64, b: f64) -> f64 {
    if a == 0.0 && b == 0.0 {
        f64::from_bits(a.to_bits() & b.to_bits())
    } else if a > b {
        a
    } else {
        b
    }
}

/// upstream `js_fmin`: zeros OR the sign bit (−0 when either −0)
fn fmin(a: f64, b: f64) -> f64 {
    if a == 0.0 && b == 0.0 {
        f64::from_bits(a.to_bits() | b.to_bits())
    } else if a < b {
        a
    } else {
        b
    }
}

/// upstream js_math_min_max: NaN sticks once seen
fn min_max(cx: &mut Context, a: &[JSValue], is_max: bool) -> JsResult<JSValue> {
    if a.is_empty() {
        return Ok(JSValue::Number(if is_max { f64::NEG_INFINITY } else { f64::INFINITY }));
    }
    let mut r = num(cx, a)?;
    for v in &a[1..] {
        let x = cx.to_number(v.clone())?;
        if !r.is_nan() {
            if x.is_nan() {
                r = x;
            } else {
                r = if is_max { fmax(r, x) } else { fmin(r, x) };
            }
        }
    }
    Ok(JSValue::Number(r))
}

/// exact f64→f32→f64 (fround): double-rounding correction, upstream
/// `js_math_fround` (`quickjs.c`): f32 cast is exact per IEEE 754.
fn fround(x: f64) -> f64 {
    if x.is_nan() || x == 0.0 || !x.is_finite() {
        return x;
    }
    x as f32 as f64
}

// ——— f64 unary/trivial ———

fn m_abs(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.abs()))
}
fn m_acos(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.acos()))
}
fn m_acosh(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.acosh()))
}
fn m_asin(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.asin()))
}
fn m_asinh(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.asinh()))
}
fn m_atan(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.atan()))
}
fn m_atanh(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.atanh()))
}
fn m_cbrt(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.cbrt()))
}
fn m_ceil(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.ceil()))
}
fn m_cos(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.cos()))
}
fn m_cosh(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.cosh()))
}
fn m_exp(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.exp()))
}
fn m_expm1(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.exp_m1()))
}
fn m_floor(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.floor()))
}
fn m_fround(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(fround(num(cx, a)?)))
}
fn m_log(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.ln()))
}
fn m_log1p(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.ln_1p()))
}
fn m_log10(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.log10()))
}
fn m_log2(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.log2()))
}
fn m_sin(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.sin()))
}
fn m_sinh(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.sinh()))
}
fn m_sqrt(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.sqrt()))
}
fn m_tan(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.tan()))
}
fn m_tanh(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.tanh()))
}
fn m_trunc(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(num(cx, a)?.trunc()))
}
fn m_round(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Number(math_round(num(cx, a)?)))
}
fn m_sign(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    let x = num(cx, a)?;
    Ok(JSValue::Number(if x.is_nan() || x == 0.0 { x } else if x < 0.0 { -1.0 } else { 1.0 }))
}
fn m_pow(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    let x = num(cx, a)?;
    let y = cx.to_number(a.get(1).cloned().unwrap_or(JSValue::Undefined))?;
    Ok(JSValue::Number(math_pow(x, y)))
}
fn m_min(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    min_max(cx, a, false)
}
fn m_max(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    min_max(cx, a, true)
}
fn m_atan2(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    let y = num(cx, a)?;
    let x = cx.to_number(a.get(1).cloned().unwrap_or(JSValue::Undefined))?;
    Ok(JSValue::Number(y.atan2(x)))
}
fn m_hypot(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    // spec Number::hypot: ±∞ arg ⇒ +∞ checked BEFORE NaN; NaN ⇒ NaN;
    // single arg ⇒ |x|; chained libm hypot (Annex F) otherwise
    if a.is_empty() {
        return Ok(JSValue::Number(0.0));
    }
    let mut vals = Vec::with_capacity(a.len());
    let mut has_inf = false;
    let mut has_nan = false;
    for v in a {
        let x = cx.to_number(v.clone())?;
        if x.is_infinite() {
            has_inf = true;
        } else if x.is_nan() {
            has_nan = true;
        }
        vals.push(x);
    }
    if has_inf {
        return Ok(JSValue::Number(f64::INFINITY));
    }
    if has_nan {
        return Ok(JSValue::Number(f64::NAN));
    }
    if vals.len() == 1 {
        return Ok(JSValue::Number(vals[0].abs()));
    }
    let mut r = vals[0];
    for x in &vals[1..] {
        r = r.hypot(*x);
    }
    Ok(JSValue::Number(r))
}
fn m_imul(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    let x = to_uint32(num(cx, a)?);
    let y = to_uint32(cx.to_number(a.get(1).cloned().unwrap_or(JSValue::Undefined))?);
    Ok(JSValue::Number(((x.wrapping_mul(y) as u32) as i32) as f64))
}
fn m_clz32(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    let x = to_uint32(num(cx, a)?);
    Ok(JSValue::Number(x.leading_zeros() as f64))
}
fn m_random(cx: &mut Context, _t: JSValue, _a: &[JSValue], _f: crate::object::JSObject) -> JsResult<JSValue> {
    let bits = splitmix_next(cx);
    Ok(JSValue::Number((bits >> 11) as f64 * (1.0 / 9007199254740992.0)))
}

// ——— xorshift-style PRNG state on the Context (splitmix64) ———

thread_local! {
    static RNG: std::cell::Cell<u64> = std::cell::Cell::new(0);
}

fn splitmix_next(_cx: &mut Context) -> u64 {
    RNG.with(|c| {
        let mut x = c.get();
        if x == 0 {
            // seed: nanoseconds clock
            x = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0x243f6a8885a308d3);
            if x == 0 {
                x = 0x9e3779b97f4a7c15;
            }
        }
        x = x.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = x;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        c.set(x);
        z
    })
}

// `JsError` kept referenced for signatures elsewhere
const _: Option<JsError> = None;

#[cfg(test)]
mod tests {
    use super::*;

    /// evaluate, expect a number, return the f64
    fn n(cx: &mut Context, src: &str) -> f64 {
        match crate::runtime::eval_script(cx, src, "<test>") {
            Ok(JSValue::Number(x)) => x,
            Ok(v) => panic!("{}: expected number, got {:?}", src, v),
            Err(e) => panic!("{}: {:?}", src, e),
        }
    }
    fn s(cx: &mut Context, src: &str) -> String {
        match crate::runtime::eval_script(cx, src, "<test>") {
            Ok(JSValue::Str(x)) => x.to_string(),
            Ok(v) => panic!("{}: expected string, got {:?}", src, v),
            Err(e) => panic!("{}: {:?}", src, e),
        }
    }

    #[test]
    fn math_constants_and_rounding() {
        let mut cx = Context::new();
        assert_eq!(n(&mut cx, "Math.PI"), std::f64::consts::PI);
        assert_eq!(n(&mut cx, "Math.round(0.5)"), 1.0);
        assert!(n(&mut cx, "Math.round(-0.5)").is_sign_negative(), "round(-0.5) is -0");
        assert_eq!(n(&mut cx, "Math.floor(-1.5)"), -2.0);
        assert!(n(&mut cx, "Math.sign(-0)").is_sign_negative());
        assert!(n(&mut cx, "Math.sign(NaN)").is_nan());
        assert_eq!(n(&mut cx, "Math.sign(-3)"), -1.0);
        assert_eq!(n(&mut cx, "Math.sign(0.5)"), 1.0);
        assert_eq!(n(&mut cx, "Math.ceil(-0.2)"), -0.0_f64);
    }

    #[test]
    fn math_pow_corners() {
        // quickjs-ng js_math_pow: |base|==1 with infinite/NaN exponent ⇒ NaN
        let mut cx = Context::new();
        assert!(n(&mut cx, "Math.pow(-1, Infinity)").is_nan());
        assert!(n(&mut cx, "Math.pow(1, NaN)").is_nan());
        assert_eq!(n(&mut cx, "Math.pow(2, 10)"), 1024.0);
        assert_eq!(n(&mut cx, "Math.pow(-2, 3)"), -8.0);
        assert!(n(&mut cx, "Math.pow(-8, 1/3)").is_nan());
        assert_eq!(n(&mut cx, "Math.pow(2, -2)"), 0.25);
    }

    #[test]
    fn math_min_max_zero_and_nan() {
        let mut cx = Context::new();
        assert!(n(&mut cx, "Math.min(NaN, 1)").is_nan());
        assert!(n(&mut cx, "Math.max(NaN, -1)").is_nan());
        assert!(n(&mut cx, "Math.min(-0, 0)").is_sign_negative(), "min(-0,+0) === -0");
        assert!(!n(&mut cx, "Math.max(-0, 0)").is_sign_negative(), "max(-0,+0) === +0");
        assert!(n(&mut cx, "Math.min()").is_infinite());
        assert!(n(&mut cx, "Math.min()").is_sign_positive());
        assert!(n(&mut cx, "Math.max()").is_sign_negative());
        assert_eq!(n(&mut cx, "Math.min(3, 1, 2)"), 1.0);
        assert_eq!(n(&mut cx, "Math.max(3, 1, 2)"), 3.0);
    }

    #[test]
    fn math_bitwise_and_random_range() {
        let mut cx = Context::new();
        assert_eq!(n(&mut cx, "Math.imul(0xffffffff, 5)"), -5.0);
        assert_eq!(n(&mut cx, "Math.clz32(0)"), 32.0);
        assert_eq!(n(&mut cx, "Math.clz32(1)"), 31.0);
        let x = n(&mut cx, "Math.random()");
        assert!((0.0..1.0).contains(&x), "random in [0,1): {}", x);
        assert_eq!(n(&mut cx, "Math.hypot(3, 4)"), 5.0);
        assert_eq!(n(&mut cx, "Math.hypot(-3)"), 3.0);
        assert!(n(&mut cx, "Math.hypot(Infinity, NaN)").is_infinite(), "hypot: ±∞ wins over NaN (node v25 + IEEE 754-2008)");
        assert_eq!(n(&mut cx, "Math.trunc(-1.9)"), -1.0);
        assert_eq!(n(&mut cx, "Math.fround(0.1)"), 0.1f32 as f64);
        assert_eq!(n(&mut cx, "Math.atan2(0, -1)"), std::f64::consts::PI);
    }

    #[test]
    fn math_namespace_shape() {
        let mut cx = Context::new();
        let keys = s(&mut cx, "Object.keys(Math).join(',')");
        // constants enumerable, methods hidden (upstream JS_PROP config)
        assert!(keys.contains("PI") && !keys.contains("floor"), "keys: {}", keys);
        assert_eq!(s(&mut cx, "String(Math)"), "[object Math]");
        // constants not writable even in sloppy mode
        assert_eq!(n(&mut cx, "Math.PI = 1; Math.PI"), std::f64::consts::PI);
        // methods ARE writable+configurable
        assert_eq!(s(&mut cx, "Math.floor = 1; typeof Math.floor"), "number");
    }
}
