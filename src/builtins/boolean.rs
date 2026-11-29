//! `Boolean` constructor and prototype.
//!
//! Same install shape as `Number`: callable (`Boolean(x)` → ToBoolean primitive)
//! and constructible (`new Boolean(x)` → wrapper). §19.2.1: a missing `value`
//! argument boxes `false`.

use crate::builtins::{attach_ctor, error::throw};
use crate::context::{Context, Realm};
use crate::error::JsResult;
use crate::object::*;
use crate::value::{Atom, JSValue};
use std::rc::Rc;

const METHOD: PropFlags = PropFlags { writable: true, enumerable: false, configurable: true };

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let proto = realm.boolean_proto;
    let fproto = realm.function_proto;
    let ctor = native(cx, "Boolean", 1, boolean_call, fproto);
    let co0 = ctor.as_object().unwrap();
    let pk = PropKey::Atom(cx.intern("prototype"));
    cx.define_value(co0, pk, JSValue::Object(proto), PropFlags { writable: true, enumerable: false, configurable: false });
    def(cx, proto, "constructor", ctor.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    let ts = native(cx, "toString", 0, to_string, fproto);
    def(cx, proto, "toString", ts, METHOD);
    let vo = native(cx, "valueOf", 0, value_of, fproto);
    def(cx, proto, "valueOf", vo, METHOD);
    attach_ctor(cx, realm, "Boolean", ctor);
}

fn def(cx: &mut Context, o: JSObject, key: &str, val: JSValue, flags: PropFlags) {
    let k = PropKey::Atom(cx.intern(key));
    cx.define_value(o, k, val, flags);
}

fn native(cx: &mut Context, name: &str, length: usize, call: crate::context::NativeFn, fproto: JSObject) -> JSValue {
    let f = cx.new_native_fn(name, length, call, JSValue::Undefined);
    // installs run before cx.realm() is populated: link to the real Function.prototype
    if let Some(ObjectData::Function { proto, .. }) = cx.heap.get_mut(f.as_object().unwrap()) {
        *proto = Some(fproto);
    }
    f
}

/// The boolean value of a `Boolean.prototype` receiver.
fn boolean_this(cx: &mut Context, this: JSValue) -> JsResult<bool> {
    match this {
        JSValue::Bool(b) => Ok(b),
        JSValue::Object(o) => match cx.heap.get(o) {
            Some(ObjectData::Wrapper { prim: JSValue::Bool(b), .. }) => Ok(*b),
            _ => Err(throw(cx, "TypeError", "Boolean.prototype method called on incompatible receiver")),
        },
        _ => Err(throw(cx, "TypeError", "Boolean.prototype method called on incompatible receiver")),
    }
}

/// ToBoolean with full spec semantics. (`Context::to_boolean` treats NaN as
/// truthy; JS requires `Boolean(NaN) === false`, so refine here.)
fn to_boolean_strict(v: JSValue) -> bool {
    match v {
        JSValue::Number(n) => n != 0.0 && !n.is_nan(),
        other => Context::to_boolean(other),
    }
}

fn boolean_call(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let constructing = is_constructing(cx, this);
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    let b = to_boolean_strict(v);
    if constructing {
        let proto = cx.realm().boolean_proto;
        return Ok(JSValue::Object(cx.heap.alloc(ObjectData::Wrapper {
            shape: Shape::new(ObjKind::Boolean, Atom::from("Boolean")),
            proto: Some(proto),
            props: PropMap::new(),
            prim: JSValue::Bool(b),
        })));
    }
    Ok(JSValue::Bool(b))
}

/// `new Boolean(x)` arrives as a call on the fresh ordinary instance.
fn is_constructing(cx: &Context, this: JSValue) -> bool {
    match this {
        JSValue::Object(o) => matches!(cx.heap.get(o), Some(ObjectData::Ordinary { proto: Some(p), props, .. }) if *p == cx.realm().boolean_proto && props.is_empty()),
        _ => false,
    }
}

fn to_string(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let b = boolean_this(cx, this)?;
    Ok(JSValue::from(Rc::<str>::from(if b { "true" } else { "false" })))
}

fn value_of(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Bool(boolean_this(cx, this)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;
    use crate::error::JsError;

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

    fn on(cx: &mut Context, this: JSValue, meth: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let f = p(cx, this.clone(), meth);
        cx.call(f, this, args)
    }

    fn b(v: JSValue) -> bool {
        v.as_bool().unwrap()
    }

    fn sv(v: JSValue) -> String {
        match v {
            JSValue::Str(r) => r.to_string(),
            other => format!("{other:?}"),
        }
    }

    #[test]
    fn wiring() {
        let mut cx = Context::new();
        let bo = g(&mut cx, "Boolean");
        assert_eq!(cx.typeof_value(bo.clone()), "function");
        assert!(same(&p(&mut cx, bo.clone(), "length"), &JSValue::int(1)));
        assert_eq!(sv(p(&mut cx, bo.clone(), "name")), "Boolean");
        assert!(same(&p(&mut cx, bo.clone(), "prototype"), &JSValue::Object(cx.realm().boolean_proto)));
        let bo2 = g(&mut cx, "Boolean");
        let proto_v = JSValue::Object(cx.realm().boolean_proto);
        assert!(same(&p(&mut cx, proto_v, "constructor"), &bo2), "proto.constructor");
        assert_eq!(cx.heap.proto_of(cx.realm().boolean_proto).flatten(), Some(cx.realm().object_proto));
        assert_eq!(cx.heap.proto_of(bo.as_object().unwrap()).flatten(), Some(cx.realm().function_proto));
        assert!(cx.realm().ctors.contains_key("Boolean"));
        let proto_t = JSValue::Object(cx.realm().boolean_proto);
        let tsf = p(&mut cx, proto_t, "toString");
        assert_eq!(cx.typeof_value(tsf), "function");
        let proto_vo = JSValue::Object(cx.realm().boolean_proto);
        let vof = p(&mut cx, proto_vo, "valueOf");
        assert_eq!(cx.typeof_value(vof), "function");
        let k_ts = PropKey::Atom(cx.intern("toString"));
        let hidden = !cx.heap.own_prop(cx.realm().boolean_proto, &k_ts).unwrap().flags().enumerable;
        assert!(hidden, "proto methods hidden");
    }

    #[test]
    fn truthiness_table() {
        let mut cx = Context::new();
        let bo = g(&mut cx, "Boolean");
        let cases: &[(&str, JSValue, bool)] = &[
            ("empty string", JSValue::from(""), false),
            ("string", JSValue::from("false"), true),
            ("zero", JSValue::int(0), false),
            ("-0", JSValue::number(-0.0), false),
            ("nan", JSValue::NAN, false),
            ("one", JSValue::int(1), true),
            ("neg", JSValue::int(-1), true),
            ("inf", JSValue::number(f64::INFINITY), true),
            ("undefined", JSValue::Undefined, false),
            ("null", JSValue::Null, false),
            ("true", JSValue::TRUE, true),
            ("false", JSValue::FALSE, false),
        ];
        for (label, arg, want) in cases {
            let got = cx.call(bo.clone(), JSValue::Undefined, &[arg.clone()]).unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(got.as_bool(), Some(*want), "Boolean({label})");
        }
        let none = cx.call(bo.clone(), JSValue::Undefined, &[]).unwrap();
        assert_eq!(b(none), false, "Boolean() is false");
        let obj = cx.new_plain();
        let via_obj = cx.call(bo.clone(), JSValue::Undefined, &[obj]);
        assert_eq!(b(via_obj.unwrap()), true, "object is true");
        let arr = cx.new_array_of(Vec::new());
        let via_arr = cx.call(bo, JSValue::Undefined, &[arr]);
        assert_eq!(b(via_arr.unwrap()), true, "empty array is true");
    }

    #[test]
    fn boxed() {
        let mut cx = Context::new();
        let bo = g(&mut cx, "Boolean");
        let w = cx.construct(bo.clone(), &[JSValue::from("x")], None).unwrap();
        assert!(w.is_object(), "new Boolean -> object");
        assert_eq!(cx.typeof_value(w.clone()), "object");
        assert!(b(on(&mut cx, w.clone(), "valueOf", &[]).unwrap()), "valueOf true");
        assert_eq!(sv(on(&mut cx, w.clone(), "toString", &[]).unwrap()), "true");
        assert!(cx.instance_of(w.clone(), bo.clone()).unwrap(), "instanceof Boolean");
        assert_eq!(cx.to_string(w).unwrap().to_string(), "true", "ToString(wrapper)");
        let f = cx.construct(bo.clone(), &[], None).unwrap();
        assert_eq!(sv(on(&mut cx, f.clone(), "toString", &[]).unwrap()), "false", "new Boolean() is false");
        assert_eq!(b(on(&mut cx, f, "valueOf", &[]).unwrap()), false);
        assert_eq!(b(on(&mut cx, JSValue::FALSE, "valueOf", &[]).unwrap()), false, "primitive receiver");
        assert_eq!(sv(on(&mut cx, JSValue::TRUE, "toString", &[]).unwrap()), "true");
        // boxed false is still truthy as an object
        let boxed_false = cx.construct(bo.clone(), &[JSValue::FALSE], None).unwrap();
        let via = cx.call(bo, JSValue::Undefined, &[boxed_false]);
        assert_eq!(b(via.unwrap()), true, "boxed false is truthy");
    }

    #[test]
    fn bad_receiver() {
        let mut cx = Context::new();
        let proto = JSValue::Object(cx.realm().boolean_proto);
        let vo = p(&mut cx, proto.clone(), "valueOf");
        assert!(matches!(cx.call(vo, JSValue::from("t"), &[]), Err(JsError::Throw(_))));
        let ts = p(&mut cx, proto.clone(), "toString");
        assert!(matches!(cx.call(ts, JSValue::Undefined, &[]), Err(JsError::Throw(_))));
        let obj = cx.new_plain();
        let vo2 = p(&mut cx, proto, "valueOf");
        assert!(matches!(cx.call(vo2, obj, &[]), Err(JsError::Throw(_))), "plain object receiver throws");
    }
}
