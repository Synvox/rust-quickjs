//! `Boolean` constructor and prototype.
//!
//! Same install shape as `Number`: callable (`Boolean(x)` → primitive via ToBoolean)
//! and constructible (`new Boolean(x)` → wrapper). §19.2.1.1: the `value` argument
//! selects the un-boxed value, otherwise the wrapper holds `false`.

use crate::builtins::{attach_ctor, error::throw};
use crate::context::{Context, Realm};
use crate::error::JsResult;
use crate::object::*;
use crate::value::{Atom, JSValue};
use std::rc::Rc;

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let proto = realm.boolean_proto;
    let ctor = native(cx, realm, "Boolean", 1, boolean_call);
    let hidden = PropFlags { writable: true, enumerable: false, configurable: true };
    cx.define_value(proto, PropKey::Atom(cx.intern("constructor")), ctor, PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    cx.define_value(proto, PropKey::Atom(cx.intern("toString")), native(cx, realm, "toString", 0, to_string), hidden);
    cx.define_value(proto, PropKey::Atom(cx.intern("valueOf")), native(cx, realm, "valueOf", 0, value_of), hidden);
    attach_ctor(cx, realm, "Boolean", ctor);
}

fn native(cx: &mut Context, realm: &Realm, name: &str, length: usize, call: crate::context::NativeFn) -> JSValue {
    let f = cx.new_native_fn(name, length, call, JSValue::Undefined);
    // installs run before cx.realm() is populated: link onto the real Function.prototype
    if let Some(ObjectData::Function { proto, .. }) = cx.heap.get_mut(f.as_object().unwrap()) {
        *proto = Some(realm.function_proto);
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

fn boolean_call(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    let b = Context::to_boolean(v.clone());
    if is_constructing(cx, this) {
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
    Ok(JSValue::from(Rc::<str>::from(if boolean_this(cx, this)? { "true" } else { "false" })))
}

fn value_of(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Bool(boolean_this(cx, this)?))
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

    fn on(cx: &mut Context, this: JSValue, meth: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let f = p(cx, this, meth);
        cx.call(f, this, args)
    }

    fn b(v: JSValue) -> bool {
        v.as_bool().unwrap()
    }

    fn s(v: JSValue) -> String {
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
        assert_eq!(p(&mut cx, bo.clone(), "length"), JSValue::int(1));
        assert_eq!(s(p(&mut cx, bo.clone(), "name")), "Boolean");
        assert_eq!(p(&mut cx, bo.clone(), "prototype"), JSValue::Object(cx.realm().boolean_proto));
        assert_eq!(p(&mut cx, cx.realm().boolean_proto, "constructor"), bo, "proto.constructor");
        assert_eq!(cx.heap.proto_of(cx.realm().boolean_proto).flatten(), Some(cx.realm().object_proto));
        assert_eq!(cx.heap.proto_of(bo.as_object().unwrap()).flatten(), Some(cx.realm().function_proto));
        assert!(cx.realm().ctors.contains_key("Boolean"));
        assert_eq!(cx.typeof_value(p(&mut cx, cx.realm().boolean_proto, "toString")), "function");
        assert_eq!(cx.typeof_value(p(&mut cx, cx.realm().boolean_proto, "valueOf")), "function");
        assert!(!cx.heap.own_prop(cx.realm().boolean_proto, &PropKey::Atom(cx.intern("toString"))).unwrap().flags().enumerable, "proto methods hidden");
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
            assert_eq!(b(cx.call(bo.clone(), JSValue::Undefined, &[arg.clone()]).unwrap_or_else(|e| panic!("{label}: {e}"))), *want, "Boolean({label})");
        }
        assert_eq!(b(cx.call(bo.clone(), JSValue::Undefined, &[]).unwrap()), false, "Boolean() is false");
        assert_eq!(b(cx.call(bo.clone(), JSValue::Undefined, &[cx.new_plain()]).unwrap()), true, "object is true");
        let empty_arr = cx.new_array_of(vec![]);
        assert_eq!(b(cx.call(bo, JSValue::Undefined, &[empty_arr]).unwrap()), true, "empty array is true");
    }

    #[test]
    fn boxed() {
        let mut cx = Context::new();
        let bo = g(&mut cx, "Boolean");
        let w = cx.construct(bo.clone(), &[JSValue::from("x")], None).unwrap();
        assert!(w.is_object(), "new Boolean -> object");
        assert_eq!(cx.typeof_value(w.clone()), "object");
        assert!(b(on(&mut cx, w.clone(), "valueOf", &[]).unwrap()), "valueOf true");
        assert_eq!(s(on(&mut cx, w.clone(), "toString", &[]).unwrap()), "true");
        assert!(cx.instance_of(w.clone(), bo.clone()).unwrap(), "instanceof Boolean");
        assert_eq!(s(cx.to_string(w).unwrap()), "true", "ToString(wrapper)");
        let f = cx.construct(bo.clone(), &[], None).unwrap();
        assert_eq!(s(on(&mut cx, f.clone(), "toString", &[]).unwrap()), "false", "new Boolean() is false");
        assert_eq!(b(on(&mut cx, f, "valueOf", &[]).unwrap()), false);
        assert_eq!(b(on(&mut cx, JSValue::FALSE, "valueOf", &[]).unwrap()), false, "primitive receiver");
        assert_eq!(s(on(&mut cx, JSValue::TRUE, "toString", &[]).unwrap()), "true");
        // boxed false is truthy as an object
        assert_eq!(b(cx.call(bo, JSValue::Undefined, &[cx.construct(bo, &[JSValue::FALSE], None).unwrap()]).unwrap()), true, "boxed false is truthy");
    }

    #[test]
    fn bad_receiver() {
        let mut cx = Context::new();
        let proto = JSValue::Object(cx.realm().boolean_proto);
        assert!(matches!(cx.call(p(&mut cx, proto.clone(), "valueOf"), JSValue::from("t"), &[]), Err(crate::error::JsError::Throw(_))));
        assert!(matches!(cx.call(p(&mut cx, proto.clone(), "toString"), JSValue::Undefined, &[]), Err(crate::error::JsError::Throw(_))));
        let obj = cx.new_plain();
        assert!(matches!(cx.call(p(&mut cx, proto, "valueOf"), obj, &[]), Err(crate::error::JsError::Throw(_))), "plain object receiver throws");
    }
}
