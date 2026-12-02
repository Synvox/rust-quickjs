//! `Number` constructor, statics and prototype.
//!
//! Formatting/parsing algorithms live in `crate::number`; this module wires them
//! to the realm. `Number` installs as a *callable* native (`Number("42")`
//! converts) that also honours `new Number(x)`: the construct path is detected
//! by `this` being the freshly-allocated ordinary instance whose prototype is
//! `Number.prototype`, and answers with a boxed wrapper.
//!
//! `Number.prototype.toSource` is intentionally absent — non-standard, optional
//! in this engine's contract.

use crate::builtins::{attach_ctor, error::throw};
use crate::context::{Context, Realm};
use crate::error::{JsError, JsResult};
use crate::number as num;
use crate::object::*;
use crate::value::{Atom, JSValue};
use std::rc::Rc;

/// hidden + writable + configurable (method slots).
const METHOD: PropFlags = PropFlags { writable: true, enumerable: false, configurable: true };

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let proto = realm.number_proto;
    let fproto = realm.function_proto;

    let ctor = native(cx, "Number", 1, number_call, fproto);
    let co0 = ctor.as_object().unwrap();
    let pk = PropKey::Atom(cx.intern("prototype"));
    cx.define_value(co0, pk, JSValue::Object(proto), PropFlags { writable: true, enumerable: false, configurable: false });
    def(cx, proto, "constructor", ctor.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    for (name, len, f) in [
        ("valueOf", 0, value_of as crate::context::NativeFn),
        ("toString", 1, to_string),
        ("toFixed", 1, to_fixed),
        ("toPrecision", 1, to_precision),
        ("toExponential", 1, to_exponential),
    ] {
        let m = native(cx, name, len, f, fproto);
        def(cx, proto, name, m, METHOD);
    }
    let tp_key = match realm.wks.to_primitive {
        JSValue::Symbol(o) => PropKey::Symbol(o),
        _ => unreachable!("Symbol.toPrimitive is pre-created"),
    };
    let tp = native(cx, "[Symbol.toPrimitive]", 1, number_to_primitive, fproto);
    cx.define_value(proto, tp_key, tp, METHOD);

    // statics: non-writable, non-enumerable, non-configurable
    let co = ctor.as_object().unwrap();
    for (name, v) in [
        ("EPSILON", f64::EPSILON),
        ("MAX_SAFE_INTEGER", 9007199254740991.0),
        ("MIN_SAFE_INTEGER", -9007199254740991.0),
        ("MAX_VALUE", f64::MAX),
        ("MIN_VALUE", f64::MIN_POSITIVE),
        ("NaN", f64::NAN),
        ("POSITIVE_INFINITY", f64::INFINITY),
        ("NEGATIVE_INFINITY", f64::NEG_INFINITY),
    ] {
        let k = PropKey::Atom(cx.intern(name));
        cx.define_value(co, k, JSValue::number(v), PropFlags::READ_ONLY);
    }
    for (name, len, f) in [
        ("isInteger", 1, is_integer as crate::context::NativeFn),
        ("isSafeInteger", 1, is_safe_integer),
        ("isNaN", 1, is_nan),
        ("isFinite", 1, is_finite),
        ("parseFloat", 1, parse_float),
        ("parseInt", 2, parse_int),
    ] {
        let m = native(cx, name, len, f, fproto);
        def(cx, co, name, m, METHOD);
    }

    attach_ctor(cx, realm, "Number", ctor);
}

fn def(cx: &mut Context, o: JSObject, key: &str, val: JSValue, flags: PropFlags) {
    let k = PropKey::Atom(cx.intern(key));
    cx.define_value(o, k, val, flags);
}

fn native(cx: &mut Context, name: &str, length: usize, call: crate::context::NativeFn, fproto: JSObject) -> JSValue {
    let f = cx.new_native_fn(name, length, call, JSValue::Undefined);
    if let Some(ObjectData::Function { proto, .. }) = cx.heap.get_mut(f.as_object().unwrap()) {
        *proto = Some(fproto);
    }
    f
}

fn str_val(s: &str) -> JSValue {
    JSValue::from(Rc::<str>::from(s))
}

/// Number.prototype[Symbol.toPrimitive] (§21.1.3.7).
fn number_to_primitive(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let n = number_this(cx, this)?;
    if matches!(args.first().and_then(|v| v.as_str()), Some("string")) {
        return Ok(str_val(&num::to_js_string(n)));
    }
    Ok(JSValue::number(n))
}

/// The numeric value of a `Number.prototype` receiver: primitive or wrapper.
pub fn number_this(cx: &mut Context, this: JSValue) -> JsResult<f64> {
    match this {
        JSValue::Number(n) => Ok(n),
        JSValue::Object(o) => match cx.heap.get(o) {
            Some(ObjectData::Wrapper { prim: JSValue::Number(n), .. }) => Ok(*n),
            _ => Err(throw(cx, "TypeError", "Number.prototype method called on incompatible receiver")),
        },
        _ => Err(throw(cx, "TypeError", "Number.prototype method called on incompatible receiver")),
    }
}

/// Allocate a primitive-wrapper object (same shape rules as `Context::to_object`).
pub fn heap_wrapper(cx: &mut Context, proto: JSObject, kind: ObjKind, class: &str, prim: JSValue) -> JSValue {
    JSValue::Object(cx.heap.alloc(ObjectData::Wrapper {
        shape: Shape::new(kind, Atom::from(class)),
        proto: Some(proto),
        props: PropMap::new(),
        prim,
    }))
}

/// `Number(x)` → primitive; `new Number(x)` → boxed wrapper.
fn number_call(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let constructing = is_constructing(cx, this);
    let v = args.first().cloned().unwrap_or(JSValue::number(0.0));
    let n = cx.to_number(v)?;
    if constructing {
        let proto = cx.realm().number_proto;
        return Ok(heap_wrapper(cx, proto, ObjKind::Number, "Number", JSValue::number(n)));
    }
    Ok(JSValue::number(n))
}

/// `new Number(x)` reaches a callable native as a call whose `this` is the
/// not-yet-initialised instance — identified by its (empty) ordinary payload.
fn is_constructing(cx: &Context, this: JSValue) -> bool {
    match this {
        JSValue::Object(o) => matches!(cx.heap.get(o), Some(ObjectData::Ordinary { proto: Some(p), props, .. }) if *p == cx.realm().number_proto && props.is_empty()),
        _ => false,
    }
}

fn value_of(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::number(number_this(cx, this)?))
}

/// `toString(radix)`: omitted/undefined radix is 10; fractional truncates.
fn to_string(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let n = number_this(cx, this)?;
    let r = match args.first() {
        None | Some(JSValue::Undefined) => 10,
        Some(v) => {
            let t = num::to_integer(cx.to_number(v.clone())?);
            if !(2.0..=36.0).contains(&t) {
                return Err(throw(cx, "RangeError", "toString() radix must be between 2 and 36"));
            }
            t as u32
        }
    };
    let s = num::to_radix(n, r).map_err(|m| JsError::range_err(m))?;
    Ok(str_val(&s))
}

fn to_fixed(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let n = number_this(cx, this)?;
    let digits = match args.first() {
        None | Some(JSValue::Undefined) => 0.0,
        Some(v) => num::to_integer(cx.to_number(v.clone())?),
    };
    if !(0.0..=100.0).contains(&digits) {
        return Err(throw(cx, "RangeError", "toFixed() digits argument must be between 0 and 100"));
    }
    let s = num::to_fixed(n, digits as u32).map_err(|m| JsError::range_err(m))?;
    Ok(str_val(&s))
}

/// Omitted precision delegates to ToString(10) (§21.1.3.5 step 1).
fn to_precision(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let n = number_this(cx, this)?;
    let p = match args.first() {
        None | Some(JSValue::Undefined) => return Ok(str_val(&num::to_js_string(n))),
        Some(v) => num::to_integer(cx.to_number(v.clone())?),
    };
    if !(1.0..=100.0).contains(&p) {
        return Err(throw(cx, "RangeError", "toPrecision() argument must be between 1 and 100"));
    }
    let s = num::to_precision(n, p as u32).map_err(|m| JsError::range_err(m))?;
    Ok(str_val(&s))
}

/// Omitted digits ⇒ shortest roundtrip form (§21.1.3.22 step 5).
fn to_exponential(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let n = number_this(cx, this)?;
    let digits = match args.first() {
        None | Some(JSValue::Undefined) => None,
        Some(v) => {
            let d = num::to_integer(cx.to_number(v.clone())?);
            // spec 21.1.3.22 step 2: RangeError for anything outside 0..100
            // BEFORE the cast (saturating casts would hide -1)
            if !(0.0..=100.0).contains(&d) {
                return Err(throw(cx, "RangeError", "toExponential() argument must be between 0 and 100"));
            }
            Some(d as u32)
        }
    };
    let s = num::to_exponential(n, digits).map_err(|m| JsError::range_err(m))?;
    Ok(str_val(&s))
}

// ——— statics ———

fn is_integer(_cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Bool(matches!(args.first(), Some(JSValue::Number(n)) if n.is_finite() && n.fract() == 0.0)))
}

fn is_safe_integer(_cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Bool(matches!(args.first(), Some(JSValue::Number(n)) if n.is_finite() && n.fract() == 0.0 && n.abs() <= 9007199254740991.0)))
}

fn is_nan(_cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Bool(matches!(args.first(), Some(JSValue::Number(n)) if n.is_nan())))
}

fn is_finite(_cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Bool(matches!(args.first(), Some(JSValue::Number(n)) if n.is_finite())))
}

fn first_as_string(cx: &mut Context, args: &[JSValue]) -> JsResult<Rc<str>> {
    match args.first() {
        Some(v) => cx.to_string(v.clone()),
        None => Ok(Rc::from("undefined")),
    }
}

fn parse_float(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let s = first_as_string(cx, args)?;
    Ok(JSValue::number(crate::builtins::global::parse_float_str(&s)))
}

fn parse_int(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let s = first_as_string(cx, args)?;
    let radix = match args.get(1) {
        None | Some(JSValue::Undefined) => None,
        Some(v) => Some(cx.to_number(v.clone())?),
    };
    Ok(JSValue::number(crate::builtins::global::parse_int_str(&s, radix)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    fn same(a: &JSValue, b: &JSValue) -> bool {
        match (a, b) {
            (JSValue::Object(x), JSValue::Object(y)) => x == y,
            _ => a.same_value(b),
        }
    }

    fn g(cx: &mut Context, n: &str) -> JSValue {
        cx.get(cx.global_value(), JSValue::from(n)).unwrap()
    }

    fn p(cx: &mut Context, v: JSValue, k: &str) -> JSValue {
        cx.get(v, JSValue::from(k)).unwrap()
    }

    fn num(v: JSValue) -> f64 {
        v.as_number().unwrap_or(f64::NAN)
    }

    fn sv(v: JSValue) -> String {
        match v {
            JSValue::Str(r) => r.to_string(),
            other => format!("{other:?}"),
        }
    }

    fn on(cx: &mut Context, this: JSValue, meth: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let f = p(cx, this.clone(), meth);
        cx.call(f, this, args)
    }

    #[test]
    fn wiring() {
        let mut cx = Context::new();
        let n = g(&mut cx, "Number");
        assert_eq!(cx.typeof_value(n.clone()), "function", "Number is callable");
        assert!(same(&p(&mut cx, n.clone(), "length"), &JSValue::int(1)));
        assert_eq!(sv(p(&mut cx, n.clone(), "name")), "Number");
        let want_proto = JSValue::Object(cx.realm().number_proto);
        assert!(same(&p(&mut cx, n.clone(), "prototype"), &want_proto));
        let n2 = g(&mut cx, "Number");
        let proto_v = JSValue::Object(cx.realm().number_proto);
        assert!(same(&p(&mut cx, proto_v, "constructor"), &n2), "proto.constructor");
        assert_eq!(cx.heap.proto_of(cx.realm().number_proto).flatten(), Some(cx.realm().object_proto), "proto chain");
        assert_eq!(cx.heap.proto_of(n.as_object().unwrap()).flatten(), Some(cx.realm().function_proto), "ctor -> Function.prototype");
        assert!(cx.realm().ctors.contains_key("Number"));
        let k_ts = PropKey::Atom(cx.intern("toSource"));
        let no_ts = cx.heap.own_prop(cx.realm().number_proto, &k_ts).is_none();
        assert!(no_ts, "toSource skipped");
    }

    #[test]
    fn statics() {
        let mut cx = Context::new();
        let n = g(&mut cx, "Number");
        let co = n.as_object().unwrap();
        let cases: &[(&str, f64)] = &[
            ("EPSILON", f64::EPSILON),
            ("MAX_SAFE_INTEGER", 9007199254740991.0),
            ("MIN_SAFE_INTEGER", -9007199254740991.0),
            ("MAX_VALUE", f64::MAX),
            ("MIN_VALUE", f64::MIN_POSITIVE),
            ("POSITIVE_INFINITY", f64::INFINITY),
            ("NEGATIVE_INFINITY", f64::NEG_INFINITY),
        ];
        for (name, want) in cases {
            assert_eq!(num(p(&mut cx, n.clone(), name)), *want, "{name}");
        }
        assert!(num(p(&mut cx, n.clone(), "NaN")).is_nan(), "Number.NaN");
        let k_eps = PropKey::Atom(cx.intern("EPSILON"));
        let eps = cx.heap.own_prop(co, &k_eps).expect("EPSILON own");
        assert!(!eps.flags().writable && !eps.flags().enumerable && !eps.flags().configurable, "statics READ_ONLY");
    }

    #[test]
    fn classifiers() {
        let mut cx = Context::new();
        let n = g(&mut cx, "Number");
        let cases: &[(&str, JSValue, bool)] = &[
            ("isInteger", JSValue::int(5), true),
            ("isInteger", JSValue::number(5.5), false),
            ("isInteger", JSValue::NAN, false),
            ("isInteger", JSValue::number(f64::INFINITY), false),
            ("isInteger", JSValue::from("5"), false),
            ("isInteger", JSValue::Undefined, false),
            ("isInteger", JSValue::number(-0.0), true),
            ("isSafeInteger", JSValue::number(9007199254740991.0), true),
            ("isSafeInteger", JSValue::number(9007199254740992.0), false),
            ("isSafeInteger", JSValue::number(-9007199254740991.0), true),
            ("isSafeInteger", JSValue::number(-9007199254740992.0), false),
            ("isSafeInteger", JSValue::number(1.5), false),
            ("isSafeInteger", JSValue::from("1"), false),
            ("isSafeInteger", JSValue::NAN, false),
            ("isNaN", JSValue::NAN, true),
            ("isNaN", JSValue::number(0.0 / 0.0), true),
            ("isNaN", JSValue::from("NaN"), false),
            ("isNaN", JSValue::number(f64::INFINITY), false),
            ("isNaN", JSValue::Undefined, false),
            ("isFinite", JSValue::int(7), true),
            ("isFinite", JSValue::number(f64::NEG_INFINITY), false),
            ("isFinite", JSValue::NAN, false),
            ("isFinite", JSValue::from("1"), false),
            ("isFinite", JSValue::Null, false),
        ];
        for (meth, arg, want) in cases {
            let f = p(&mut cx, n.clone(), meth);
            let got = cx.call(f, n.clone(), &[arg.clone()]).unwrap_or_else(|e| panic!("{meth}: {e}"));
            assert_eq!(got.as_bool(), Some(*want), "{meth}({arg:?})");
        }
        let ii = p(&mut cx, n.clone(), "isInteger");
        assert!(same(&cx.call(ii, n.clone(), &[]).unwrap(), &JSValue::FALSE), "isInteger() no arg");
        let fin = p(&mut cx, n.clone(), "isFinite");
        let got_fin = cx.call(fin, n.clone(), &[]).unwrap();
        assert!(same(&got_fin, &JSValue::FALSE), "isFinite() no arg");
    }

    #[test]
    fn conversion() {
        let mut cx = Context::new();
        let n = g(&mut cx, "Number");
        let cases: &[(&str, JSValue, Option<f64>)] = &[
            ("dec", JSValue::from("42"), Some(42.0)),
            ("hex", JSValue::from("0x10"), Some(16.0)),
            ("bin", JSValue::from("0b101"), Some(5.0)),
            ("oct", JSValue::from("0o17"), Some(15.0)),
            ("ws", JSValue::from("  7\t\n"), Some(7.0)),
            ("empty", JSValue::from(""), Some(0.0)),
            ("true", JSValue::TRUE, Some(1.0)),
            ("false", JSValue::FALSE, Some(0.0)),
            ("null", JSValue::Null, Some(0.0)),
            ("inf", JSValue::from("Infinity"), Some(f64::INFINITY)),
            ("-inf", JSValue::from("-Infinity"), Some(f64::NEG_INFINITY)),
            ("exp", JSValue::from("1e3"), Some(1000.0)),
            ("undef", JSValue::Undefined, None),
            ("junk", JSValue::from("abc"), None),
            ("half", JSValue::from("1.5x"), None),
        ];
        for (label, arg, want) in cases {
            let got = cx.call(n.clone(), JSValue::Undefined, &[arg.clone()]).unwrap_or_else(|e| panic!("{label}: {e}"));
            assert!(got.is_number(), "{label} yields primitive");
            match want {
                Some(w) => assert_eq!(num(got), *w, "{label}"),
                None => assert!(num(got).is_nan(), "{label}"),
            }
        }
        let z = cx.call(n.clone(), JSValue::Undefined, &[]).unwrap();
        assert_eq!(num(z), 0.0, "no args -> +0");
        let two = cx.call(n, JSValue::Undefined, &[JSValue::from("3"), JSValue::from("4")]).unwrap();
        assert_eq!(num(two), 3.0, "first arg only");
    }

    #[test]
    fn boxed() {
        let mut cx = Context::new();
        let n = g(&mut cx, "Number");
        let w = cx.construct(n.clone(), &[JSValue::from("12")], None).unwrap();
        assert!(w.is_object() && !w.is_number(), "new Number -> object");
        assert_eq!(cx.typeof_value(w.clone()), "object");
        assert_eq!(cx.to_string(w.clone()).unwrap().to_string(), "12", "ToString(wrapper)");
        assert_eq!(num(on(&mut cx, w.clone(), "valueOf", &[]).unwrap()), 12.0);
        assert!(cx.instance_of(w.clone(), n.clone()).unwrap(), "instanceof Number");
        assert_eq!(num(cx.call(n.clone(), JSValue::Undefined, &[w]).unwrap()), 12.0, "Number(wrapper) unwraps");
        let z = cx.construct(n.clone(), &[], None).unwrap();
        assert_eq!(num(on(&mut cx, z, "valueOf", &[]).unwrap()), 0.0, "new Number() -> 0");
        let nan = cx.construct(n.clone(), &[JSValue::NAN], None).unwrap();
        assert!(num(on(&mut cx, nan.clone(), "valueOf", &[]).unwrap()).is_nan());
        let isnan = p(&mut cx, n.clone(), "isNaN");
        assert!(same(&cx.call(isnan, n.clone(), &[nan]).unwrap(), &JSValue::FALSE), "boxed NaN is not NaN");
    }

    #[test]
    fn to_string_radix_matrix() {
        let mut cx = Context::new();
        let cases: &[(f64, Option<u32>, &str)] = &[
            (255.0, None, "255"),
            (255.0, Some(16), "ff"),
            (255.0, Some(2), "11111111"),
            (255.0, Some(8), "377"),
            (255.0, Some(36), "73"),
            (0.5, Some(2), "0.1"),
            (35.0, Some(36), "z"),
            (10.0, Some(2), "1010"),
            (-42.0, Some(16), "-2a"),
            (0.0, Some(8), "0"),
            (-0.0, Some(16), "0"),
            (1.0 / 3.0, Some(10), "0.3333333333333333"),
            (1e21, Some(10), "1e+21"),
            (1234.5, Some(16), "4d2.8"),
            (1.0, Some(3), "1"),
            (8.0, Some(8), "10"),
            (0.0, None, "0"),
            (-1.0, Some(2), "-1"),
            (1e-7, Some(10), "1e-7"),
            (0.000123, Some(10), "0.000123"),
        ];
        for (v, radix, want) in cases {
            let arg = radix.map(|r| JSValue::uint(r)).unwrap_or(JSValue::Undefined);
            let got = on(&mut cx, JSValue::number(*v), "toString", &[arg]).unwrap_or_else(|e| panic!("{v} radix {radix:?}: {e}"));
            assert_eq!(sv(got), *want, "({v}).toString({radix:?})");
        }
        for bad in [1u32, 37, 0] {
            let r = on(&mut cx, JSValue::number(1.0), "toString", &[JSValue::uint(bad)]);
            assert!(matches!(r, Err(JsError::Throw(_))), "radix {bad} RangeError");
        }
        let inf = on(&mut cx, JSValue::number(1.0), "toString", &[JSValue::number(f64::INFINITY)]);
        assert!(matches!(inf, Err(JsError::Throw(_))), "radix Infinity RangeError");
        assert_eq!(sv(on(&mut cx, JSValue::number(255.0), "toString", &[JSValue::from("16")]).unwrap()), "ff", "string radix");
        assert_eq!(sv(on(&mut cx, JSValue::number(255.0), "toString", &[JSValue::number(16.9)]).unwrap()), "ff", "fractional radix truncates");
        assert_eq!(sv(on(&mut cx, JSValue::NAN, "toString", &[JSValue::uint(16)]).unwrap()), "NaN");
        assert_eq!(sv(on(&mut cx, JSValue::number(f64::NEG_INFINITY), "toString", &[JSValue::uint(2)]).unwrap()), "-Infinity");
        // explicit Number.prototype receiver on an incompatible value throws
        let np_v = JSValue::Object(cx.realm().number_proto);
        let num_ts = p(&mut cx, np_v, "toString");
        let badrecv = cx.call(num_ts, JSValue::from("1"), &[]);
        assert!(matches!(badrecv, Err(JsError::Throw(_))), "Number.prototype.toString on string throws");
    }

    #[test]
    fn to_fixed_and_precision() {
        let mut cx = Context::new();
        assert_eq!(sv(on(&mut cx, JSValue::number(1.234), "toFixed", &[JSValue::uint(2)]).unwrap()), "1.23");
        assert_eq!(sv(on(&mut cx, JSValue::number(2.5), "toFixed", &[JSValue::uint(0)]).unwrap()), "3");
        assert_eq!(sv(on(&mut cx, JSValue::number(1.0), "toFixed", &[]).unwrap()), "1", "omitted digits -> 0");
        assert_eq!(sv(on(&mut cx, JSValue::number(-0.0), "toFixed", &[JSValue::uint(2)]).unwrap()), "0.00");
        assert_eq!(sv(on(&mut cx, JSValue::number(1e21), "toFixed", &[JSValue::uint(2)]).unwrap()), "1e+21");
        assert_eq!(sv(on(&mut cx, JSValue::NAN, "toFixed", &[JSValue::uint(2)]).unwrap()), "NaN");
        assert_eq!(sv(on(&mut cx, JSValue::number(1234.5), "toFixed", &[JSValue::uint(1)]).unwrap()), "1234.5");
        assert_eq!(sv(on(&mut cx, JSValue::number(0.000123), "toFixed", &[JSValue::uint(4)]).unwrap()), "0.0001");
        assert!(matches!(on(&mut cx, JSValue::number(1.0), "toFixed", &[JSValue::uint(101)]), Err(JsError::Throw(_))), "digits>100");
        assert!(matches!(on(&mut cx, JSValue::number(1.0), "toFixed", &[JSValue::int(-1)]), Err(JsError::Throw(_))), "digits<0");
        assert_eq!(sv(on(&mut cx, JSValue::number(123.456), "toExponential", &[JSValue::uint(2)]).unwrap()), "1.23e+2");
        assert_eq!(sv(on(&mut cx, JSValue::number(123.456), "toExponential", &[]).unwrap()), "1.23456e+2", "omitted -> shortest");
        assert_eq!(sv(on(&mut cx, JSValue::number(1e21), "toExponential", &[JSValue::uint(2)]).unwrap()), "1.00e+21");
        assert_eq!(sv(on(&mut cx, JSValue::number(0.0), "toExponential", &[JSValue::uint(3)]).unwrap()), "0.000e+0");
        assert_eq!(sv(on(&mut cx, JSValue::number(-0.0), "toExponential", &[]).unwrap()), "0e+0", "-0 unsigned");
        assert_eq!(sv(on(&mut cx, JSValue::number(9.99), "toExponential", &[JSValue::uint(1)]).unwrap()), "1.0e+1", "carry bumps exp");
        assert!(matches!(on(&mut cx, JSValue::number(1.0), "toExponential", &[JSValue::int(-1)]), Err(JsError::Throw(_))), "digits<0 RangeError");
        assert!(matches!(on(&mut cx, JSValue::number(1.0), "toExponential", &[JSValue::uint(101)]), Err(JsError::Throw(_))), "digits>100 RangeError");
        assert_eq!(sv(on(&mut cx, JSValue::number(123.456), "toPrecision", &[JSValue::uint(5)]).unwrap()), "123.46");
        assert_eq!(sv(on(&mut cx, JSValue::number(1000.0), "toPrecision", &[JSValue::uint(1)]).unwrap()), "1e+3");
        assert_eq!(sv(on(&mut cx, JSValue::number(0.000123), "toPrecision", &[JSValue::uint(3)]).unwrap()), "0.000123");
        assert_eq!(sv(on(&mut cx, JSValue::number(1.0), "toPrecision", &[]).unwrap()), "1", "omitted precision");
        assert_eq!(sv(on(&mut cx, JSValue::number(0.0), "toPrecision", &[JSValue::uint(3)]).unwrap()), "0.00");
        assert_eq!(sv(on(&mut cx, JSValue::number(1.0), "toPrecision", &[JSValue::from("3")]).unwrap()), "1.00", "string precision");
        assert!(matches!(on(&mut cx, JSValue::number(1.0), "toPrecision", &[JSValue::uint(0)]), Err(JsError::Throw(_))), "p=0");
        assert!(matches!(on(&mut cx, JSValue::number(1.0), "toPrecision", &[JSValue::uint(101)]), Err(JsError::Throw(_))), "p>100");
    }

    #[test]
    fn value_of_and_primitive_hook() {
        let mut cx = Context::new();
        assert_eq!(num(on(&mut cx, JSValue::number(9.5), "valueOf", &[]).unwrap()), 9.5);
        let proto_v = JSValue::Object(cx.realm().number_proto);
        let vo = p(&mut cx, proto_v.clone(), "valueOf");
        assert_eq!(num(cx.call(vo, JSValue::number(3.0), &[]).unwrap()), 3.0, "valueOf.call(primitive)");
        let vo2 = p(&mut cx, proto_v, "valueOf");
        let bad = cx.call(vo2, JSValue::from("x"), &[]);
        assert!(matches!(bad, Err(JsError::Throw(_))), "bad receiver throws");
        let tp = cx.realm().wks.to_primitive.clone();
        let n = g(&mut cx, "Number");
        let w = cx.construct(n, &[JSValue::number(2.5)], None).unwrap();
        let f = cx.get(w.clone(), tp.clone()).unwrap();
        assert_eq!(num(cx.call(f.clone(), w.clone(), &[JSValue::from("number")]).unwrap()), 2.5);
        assert_eq!(sv(cx.call(f, w, &[JSValue::from("string")]).unwrap()), "2.5");
    }

    #[test]
    fn parse_aliases() {
        let mut cx = Context::new();
        let n = g(&mut cx, "Number");
        let pi = p(&mut cx, n.clone(), "parseInt");
        assert_eq!(num(cx.call(pi, n.clone(), &[JSValue::from("42px")]).unwrap()), 42.0);
        let pi2 = p(&mut cx, n.clone(), "parseInt");
        assert_eq!(num(cx.call(pi2, n.clone(), &[JSValue::from("ff"), JSValue::uint(16)]).unwrap()), 255.0);
        let pf = p(&mut cx, n.clone(), "parseFloat");
        let got_pf = cx.call(pf, n.clone(), &[JSValue::from("3.14abc")]).unwrap();
        assert_eq!(num(got_pf), 3.14);
    }
}
