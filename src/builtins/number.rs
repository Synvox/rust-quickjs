//! `Number` constructor, statics and prototype.
//!
//! The formatting/parsing algorithms live in `crate::number`; this module wires
//! them to the realm. `Number` is installed as a *callable* native (so
//! `Number("42")` converts) that also honours `new Number(x)`: the constructor
//! path is detected by `this` being the freshly allocated ordinary object whose
//! prototype is `Number.prototype`, and answers with a `Number` wrapper object.
//!
//! `Number.prototype.toSource` is intentionally not installed — non-standard and
//! optional in this engine's contract.

use crate::builtins::{attach_ctor, error::throw};
use crate::context::{Context, Realm};
use crate::error::{JsError, JsResult};
use crate::number as num;
use crate::object::*;
use crate::value::{Atom, JSValue};
use std::rc::Rc;

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let proto = realm.number_proto;
    let ctor = native(cx, realm, "Number", 1, number_call);
    cx.define_value(proto, PropKey::Atom(cx.intern("constructor")), ctor, PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    m(cx, realm, proto, "valueOf", 0, value_of);
    m(cx, realm, proto, "toString", 1, to_string);
    m(cx, realm, proto, "toFixed", 1, to_fixed);
    m(cx, realm, proto, "toPrecision", 1, to_precision);
    let tp_key = match realm.wks.to_primitive {
        JSValue::Object(o) => PropKey::Symbol(o),
        _ => unreachable!("Symbol.toPrimitive is pre-created"),
    };
    cx.define_value(proto, tp_key, native(cx, realm, "[Symbol.toPrimitive]", 1, number_to_primitive), PropFlags::HIDDEN);

    let co = ctor.as_object().unwrap();
    // statics: non-writable, non-enumerable, non-configurable (§19.1.1)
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
        cx.define_value(co, PropKey::Atom(cx.intern(name)), JSValue::number(v), PropFlags::READ_ONLY);
    }
    m(cx, realm, co, "isInteger", 1, is_integer);
    m(cx, realm, co, "isSafeInteger", 1, is_safe_integer);
    m(cx, realm, co, "isNaN", 1, is_nan);
    m(cx, realm, co, "isFinite", 1, is_finite);
    m(cx, realm, co, "parseFloat", 1, parse_float);
    m(cx, realm, co, "parseInt", 2, parse_int);

    attach_ctor(cx, realm, "Number", ctor);
}

/// Native fn relinked onto the *passed* realm's `Function.prototype` (during
/// installation `cx.realm()` is still the unpatched skeleton).
fn native(cx: &mut Context, realm: &Realm, name: &str, length: usize, call: crate::context::NativeFn) -> JSValue {
    let f = cx.new_native_fn(name, length, call, JSValue::Undefined);
    if let Some(ObjectData::Function { proto, .. }) = cx.heap.get_mut(f.as_object().unwrap()) {
        *proto = Some(realm.function_proto);
    }
    f
}

/// Install `name` as a hidden method (the realm-linked flavour of `def_method`).
fn m(cx: &mut Context, realm: &Realm, obj: JSObject, name: &str, length: usize, call: crate::context::NativeFn) {
    let f = native(cx, realm, name, length, call);
    cx.define_value(obj, PropKey::Atom(cx.intern(name)), f, PropFlags { writable: true, enumerable: false, configurable: true });
}

/// Number.prototype[Symbol.toPrimitive] (§21.1.3.7).
fn number_to_primitive(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let n = number_this(cx, this)?;
    if matches!(args.first().and_then(|v| v.as_str()), Some("string")) {
        return str_val(&num::to_js_string(n));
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

fn str_val(s: &str) -> JSValue {
    JSValue::from(Rc::<str>::from(s))
}

/// `Number(x)` → primitive number; `new Number(x)` → boxed wrapper.
fn number_call(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let v = args.first().cloned().unwrap_or(JSValue::number(0.0));
    let n = cx.to_number(v)?;
    if is_constructing(cx, this) {
        let proto = cx.realm().number_proto;
        return Ok(heap_wrapper(cx, proto, ObjKind::Number, "Number", JSValue::number(n)));
    }
    Ok(JSValue::number(n))
}

/// `new Number(x)` reaches a callable native as a plain call whose `this` is the
/// not-yet-initialised instance — identified by its prototype.
fn is_constructing(cx: &Context, this: JSValue) -> bool {
    match this {
        JSValue::Object(o) => matches!(cx.heap.get(o), Some(ObjectData::Ordinary { proto: Some(p), props, .. }) if *p == cx.realm().number_proto && props.is_empty()),
        _ => false,
    }
}

fn value_of(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::number(number_this(cx, this)?))
}

/// `toString(radix)`; omitted/undefined radix is 10, fractional radix truncates.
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

// ——— statics ———

fn is_integer(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Bool(matches!(args.first(), Some(JSValue::Number(n)) if n.is_finite())))
}

fn is_safe_integer(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Bool(matches!(args.first(), Some(JSValue::Number(n)) if n.is_finite() && n.fract() == 0.0 && n.abs() <= 9007199254740991.0)))
}

fn is_nan(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Bool(matches!(args.first(), Some(JSValue::Number(n)) if n.is_nan())))
}

fn is_finite(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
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

    fn g(cx: &mut Context, n: &str) -> JSValue {
        cx.get(cx.global_value(), JSValue::from(n)).unwrap()
    }

    fn p(cx: &mut Context, v: JSValue, k: &str) -> JSValue {
        cx.get(v, JSValue::from(k)).unwrap()
    }

    fn num(v: JSValue) -> f64 {
        v.as_number().unwrap_or(f64::NAN)
    }

    fn s(v: JSValue) -> String {
        match v {
            JSValue::Str(r) => r.to_string(),
            other => format!("{other:?}"),
        }
    }

    fn on(cx: &mut Context, this: JSValue, meth: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let f = p(cx, this, meth);
        cx.call(f, this, args)
    }

    #[test]
    fn wiring() {
        let mut cx = Context::new();
        let n = g(&mut cx, "Number");
        assert_eq!(cx.typeof_value(n.clone()), "function", "Number is callable");
        assert_eq!(p(&mut cx, n.clone(), "length"), JSValue::int(1));
        assert_eq!(s(p(&mut cx, n.clone(), "name")), "Number");
        assert_eq!(p(&mut cx, n.clone(), "prototype"), JSValue::Object(cx.realm().number_proto));
        assert_eq!(p(&mut cx, cx.realm().number_proto, "constructor"), n, "proto.constructor");
        assert_eq!(cx.heap.proto_of(cx.realm().number_proto).flatten(), Some(cx.realm().object_proto), "proto chain");
        assert_eq!(cx.heap.proto_of(n.as_object().unwrap()).flatten(), Some(cx.realm().function_proto), "ctor linked to Function.prototype");
        assert!(cx.realm().ctors.contains_key("Number"), "registered in realm.ctors");
        assert!(cx.heap.own_prop(cx.realm().number_proto, &PropKey::Atom(cx.intern("toSource"))).is_none(), "toSource skipped");
    }

    #[test]
    fn statics() {
        let mut cx = Context::new();
        let n = g(&mut cx, "Number");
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
        let eps = cx.heap.own_prop(n.as_object().unwrap(), &PropKey::Atom(cx.intern("EPSILON"))).expect("EPSILON own");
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
            let got = cx.call(p(&mut cx, n.clone(), meth), n.clone(), &[arg.clone()]).unwrap_or_else(|e| panic!("{meth}({arg:?}): {e}"));
            assert_eq!(got.as_bool(), Some(*want), "{meth}({arg:?})");
        }
        assert_eq!(cx.call(p(&mut cx, n.clone(), "isInteger"), n.clone(), &[]).unwrap(), JSValue::FALSE, "no arg");
        assert_eq!(cx.call(p(&mut cx, n, "isFinite"), n, &[]).unwrap(), JSValue::FALSE, "no arg");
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
        assert_eq!(num(cx.call(n.clone(), JSValue::Undefined, &[]).unwrap()), 0.0, "no args -> +0");
        assert_eq!(num(cx.call(n, JSValue::Undefined, &[JSValue::from("3"), JSValue::from("4")]).unwrap()), 3.0, "first arg only");
    }

    #[test]
    fn boxed() {
        let mut cx = Context::new();
        let n = g(&mut cx, "Number");
        let w = cx.construct(n.clone(), &[JSValue::from("12")], None).unwrap();
        assert!(w.is_object() && !w.is_number(), "new Number -> object");
        assert_eq!(cx.typeof_value(w.clone()), "object");
        assert_eq!(s(cx.to_string(w.clone()).unwrap()), "12", "ToString(wrapper)");
        assert_eq!(num(on(&mut cx, w.clone(), "valueOf", &[]).unwrap()), 12.0);
        assert!(cx.instance_of(w.clone(), n.clone()).unwrap(), "instanceof Number");
        assert_eq!(num(cx.call(n.clone(), JSValue::Undefined, &[w.clone()]).unwrap()), 12.0, "Number(wrapper) unwraps");
        assert_eq!(num(on(&mut cx, cx.construct(n.clone(), &[], None).unwrap(), "valueOf", &[]).unwrap()), 0.0, "new Number() -> 0");
        let nan = cx.construct(n.clone(), &[JSValue::NAN], None).unwrap();
        assert!(num(on(&mut cx, nan.clone(), "valueOf", &[]).unwrap()).is_nan());
        assert_eq!(cx.call(p(&mut cx, n, "isNaN"), n, &[nan]).unwrap(), JSValue::FALSE, "boxed NaN is not NaN");
    }

    #[test]
    fn to_string_radix_matrix() {
        let mut cx = Context::new();
        let cases: &[(f64, Option<JSValue>, &str)] = &[
            (255.0, None, "255"),
            (255.0, Some(JSValue::uint(16)), "ff"),
            (255.0, Some(JSValue::uint(2)), "11111111"),
            (255.0, Some(JSValue::uint(8)), "377"),
            (255.0, Some(JSValue::uint(36)), "73"),
            (0.5, Some(JSValue::uint(2)), "0.1"),
            (35.0, Some(JSValue::uint(36)), "z"),
            (10.0, Some(JSValue::uint(2)), "1010"),
            (-42.0, Some(JSValue::uint(16)), "-2a"),
            (0.0, Some(JSValue::uint(8)), "0"),
            (-0.0, Some(JSValue::uint(16)), "0"),
            (1.0 / 3.0, Some(JSValue::uint(10)), "0.3333333333333333"),
            (1e21, Some(JSValue::uint(10)), "1e+21"),
            (1234.5, Some(JSValue::uint(16)), "4d2.8"),
            (1.0, Some(JSValue::uint(3)), "1"),
            (8.0, Some(JSValue::uint(8)), "10"),
            (0.0, None, "0"),
            (-1.0, Some(JSValue::uint(2)), "-1"),
            (1e-7, Some(JSValue::uint(10)), "1e-7"),
            (0.000123, Some(JSValue::uint(10)), "0.000123"),
        ];
        for (n, radix, want) in cases {
            let arg = radix.clone().unwrap_or(JSValue::Undefined);
            let got = on(&mut cx, JSValue::number(*n), "toString", &[arg]).unwrap_or_else(|e| panic!("{n} radix {radix:?}: {e}"));
            assert_eq!(s(got), *want, "({n}).toString({radix:?})");
        }
        for bad in [JSValue::uint(1), JSValue::uint(37), JSValue::uint(0), JSValue::number(f64::INFINITY)] {
            assert!(matches!(on(&mut cx, JSValue::number(1.0), "toString", &[bad.clone()]), Err(JsError::Throw(_))), "radix {bad:?} RangeError");
        }
        assert_eq!(s(on(&mut cx, JSValue::number(255.0), "toString", &[JSValue::from("16")]).unwrap()), "ff", "string radix");
        assert_eq!(s(on(&mut cx, JSValue::number(255.0), "toString", &[JSValue::number(16.9)]).unwrap()), "ff", "fractional radix truncates");
        assert_eq!(s(on(&mut cx, JSValue::NAN, "toString", &[JSValue::uint(16)]).unwrap()), "NaN");
        assert_eq!(s(on(&mut cx, JSValue::number(f64::NEG_INFINITY), "toString", &[JSValue::uint(2)]).unwrap()), "-Infinity");
        assert!(matches!(on(&mut cx, JSValue::from("1"), "toString", &[]), Err(JsError::Throw(_))), "string receiver throws");
    }

    #[test]
    fn to_fixed_and_precision() {
        let mut cx = Context::new();
        assert_eq!(s(on(&mut cx, JSValue::number(1.234), "toFixed", &[JSValue::uint(2)]).unwrap()), "1.23");
        assert_eq!(s(on(&mut cx, JSValue::number(2.5), "toFixed", &[JSValue::uint(0)]).unwrap()), "3");
        assert_eq!(s(on(&mut cx, JSValue::number(1.0), "toFixed", &[]).unwrap()), "1", "omitted digits -> 0");
        assert_eq!(s(on(&mut cx, JSValue::number(-0.0), "toFixed", &[JSValue::uint(2)]).unwrap()), "0.00");
        assert_eq!(s(on(&mut cx, JSValue::number(1e21), "toFixed", &[JSValue::uint(2)]).unwrap()), "1e+21");
        assert_eq!(s(on(&mut cx, JSValue::NAN, "toFixed", &[JSValue::uint(2)]).unwrap()), "NaN");
        assert_eq!(s(on(&mut cx, JSValue::number(1234.5), "toFixed", &[JSValue::uint(1)]).unwrap()), "1234.5");
        assert_eq!(s(on(&mut cx, JSValue::number(0.000123), "toFixed", &[JSValue::uint(4)]).unwrap()), "0.0001");
        assert!(matches!(on(&mut cx, JSValue::number(1.0), "toFixed", &[JSValue::uint(101)]), Err(JsError::Throw(_))), "digits>100");
        assert!(matches!(on(&mut cx, JSValue::number(1.0), "toFixed", &[JSValue::int(-1)]), Err(JsError::Throw(_))), "digits<0");
        assert_eq!(s(on(&mut cx, JSValue::number(123.456), "toPrecision", &[JSValue::uint(5)]).unwrap()), "123.46");
        assert_eq!(s(on(&mut cx, JSValue::number(1000.0), "toPrecision", &[JSValue::uint(1)]).unwrap()), "1e+3");
        assert_eq!(s(on(&mut cx, JSValue::number(0.000123), "toPrecision", &[JSValue::uint(3)]).unwrap()), "0.000123");
        assert_eq!(s(on(&mut cx, JSValue::number(1.0), "toPrecision", &[]).unwrap()), "1", "omitted precision");
        assert_eq!(s(on(&mut cx, JSValue::number(0.0), "toPrecision", &[JSValue::uint(3)]).unwrap()), "0.00");
        assert_eq!(s(on(&mut cx, JSValue::number(1.0), "toPrecision", &[JSValue::from("3")]).unwrap()), "1.00", "string precision");
        assert!(matches!(on(&mut cx, JSValue::number(1.0), "toPrecision", &[JSValue::uint(0)]), Err(JsError::Throw(_))), "p=0");
        assert!(matches!(on(&mut cx, JSValue::number(1.0), "toPrecision", &[JSValue::uint(101)]), Err(JsError::Throw(_))), "p>100");
    }

    #[test]
    fn value_of_and_primitive_hook() {
        let mut cx = Context::new();
        assert_eq!(num(on(&mut cx, JSValue::number(9.5), "valueOf", &[]).unwrap()), 9.5);
        let proto = JSValue::Object(cx.realm().number_proto);
        let vo = p(&mut cx, proto, "valueOf");
        assert_eq!(num(cx.call(vo, JSValue::number(3.0), &[]).unwrap()), 3.0, "valueOf.call(primitive)");
        assert!(matches!(cx.call(p(&mut cx, JSValue::Object(cx.realm().number_proto), "valueOf"), JSValue::from("x"), &[]), Err(JsError::Throw(_))), "bad receiver");
        let tp = cx.realm().wks.to_primitive.clone();
        let w = cx.construct(g(&mut cx, "Number"), &[JSValue::number(2.5)], None).unwrap();
        let f = cx.get(w.clone(), tp.clone()).unwrap();
        assert_eq!(num(cx.call(f.clone(), w.clone(), &[JSValue::from("number")]).unwrap()), 2.5);
        assert_eq!(s(cx.call(f, w, &[JSValue::from("string")]).unwrap()), "2.5");
    }

    #[test]
    fn parse_aliases() {
        let mut cx = Context::new();
        let n = g(&mut cx, "Number");
        assert_eq!(num(cx.call(p(&mut cx, n.clone(), "parseInt"), n.clone(), &[JSValue::from("42px")]).unwrap()), 42.0);
        assert_eq!(num(cx.call(p(&mut cx, n.clone(), "parseInt"), n.clone(), &[JSValue::from("ff"), JSValue::uint(16)]).unwrap()), 255.0);
        assert_eq!(num(cx.call(p(&mut cx, n, "parseFloat"), n, &[JSValue::from("3.14abc")]).unwrap()), 3.14);
    }
}
