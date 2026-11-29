//! Error builtins: the `Error` kind hierarchy and its constructors.
//!
//! `install` owns the error prototype graph: `%Error.prototype` (chained to
//! `Object.prototype`) plus one proto per subclass chained onto it. Every proto
//! goes *into* `realm.error_protos` so `Context::new_error`/`err_proto` can route
//! engine-generated throws to the right class, and each constructor lands on the
//! global via `attach_ctor`.
//!
//! Instances carry three own, hidden properties: `name`, `stack` (minimal
//! `"Kind: message"`), and `message` (only when the constructor was given one).

use crate::builtins::{attach_ctor, def_method};
use crate::context::{Context, Realm};
use crate::error::{JsError, JsResult};
use crate::object::*;
use crate::value::{Atom, JSValue};
use std::rc::Rc;

/// `(ctor name, length)`; the ctor name *is* the error kind. All subclasses
/// inherit `%Error.prototype` directly (ECMAScript 2022 layout).
const CLASSES: &[(&str, usize)] = &[
    ("EvalError", 1),
    ("RangeError", 1),
    ("ReferenceError", 1),
    ("SyntaxError", 1),
    ("TypeError", 1),
    ("URIError", 1),
    ("AggregateError", 2),
];

/// Promote a class name to the `ErrorData::kind` storage type without leaking.
pub fn kind_static(name: &str) -> &'static str {
    match name {
        "TypeError" => "TypeError",
        "RangeError" => "RangeError",
        "ReferenceError" => "ReferenceError",
        "SyntaxError" => "SyntaxError",
        "EvalError" => "EvalError",
        "URIError" => "URIError",
        "AggregateError" => "AggregateError",
        _ => "Error",
    }
}

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let base = cx.alloc_proto(ObjKind::Error, "Error", Some(realm.object_proto));
    let error_ctor = make_ctor(cx, "Error", 1, base, realm.object_proto);
    realm.error_protos.insert("Error", base);
    attach_ctor(cx, realm, "Error", error_ctor);

    for &(name, len) in CLASSES {
        let proto = cx.alloc_proto(ObjKind::Error, name, Some(base));
        let ctor = make_ctor(cx, name, len, proto, realm.function_proto);
        realm.error_protos.insert(name, proto);
        attach_ctor(cx, realm, name, ctor);
    }
}

/// Constructor: native ctor whose auto-allocated prototype is replaced by the
/// realm-owned `proto` (the auto object is freed so the slot is reused).
fn make_ctor(cx: &mut Context, name: &'static str, length: usize, proto: JSObject, fn_proto: JSObject) -> JSValue {
    let ctor = cx.new_native_ctor(name, length, error_construct, JSValue::Undefined, Some((ObjKind::Error, name)));
    // new_native_ctor links the ctor to the skeleton function_proto; fix it to
    // the real one (installs run before cx.realm is populated).
    if let Some(ObjectData::Function { proto: cp, .. }) = cx.heap.get_mut(ctor) {
        *cp = Some(fn_proto);
    }
    let proto_key = PropKey::Atom(Atom::from("prototype"));
    if let Some(Prop::Data { value, .. }) = cx.heap.own_prop(ctor, &proto_key) {
        if let JSValue::Object(auto) = value {
            let auto = *auto;
            cx.heap.free(auto);
        }
    }
    cx.define_value(ctor, proto_key, JSValue::Object(proto), PropFlags { writable: true, enumerable: false, configurable: false });
    cx.define_value(proto, PropKey::Atom(cx.intern("constructor")), ctor, PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    let hidden = PropFlags { writable: true, enumerable: false, configurable: true };
    cx.define_value(proto, PropKey::Atom(cx.intern("name")), JSValue::from(name), hidden);
    cx.define_value(proto, PropKey::Atom(cx.intern("message")), JSValue::from(""), hidden);
    def_method(cx, proto, "toString", 0, error_to_string);
    ctor
}

/// `new E(msg)`; `new AggregateError(iterable, msg)` reads msg from arg 1.
/// The fresh ordinary `this` is retyped to an `Error` payload in place.
fn error_construct(cx: &mut Context, inst: JSObject, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let kind = kind_static(cx.fn_native_name(f).unwrap_or("Error"));
    let msg_idx = usize::from(kind == "AggregateError");
    let msg = match args.get(msg_idx) {
        Some(v) if !v.is_undefined() => Some(cx.to_string(v.clone())?),
        _ => None,
    };
    let (proto, props) = match cx.heap.get_mut(inst) {
        Some(ObjectData::Ordinary { proto, props, .. }) => (*proto, std::mem::take(props)),
        _ => (None, PropMap::new()),
    };
    let proto = proto.unwrap_or_else(|| cx.realm().err_proto(kind));
    if let Some(od) = cx.heap.get_mut(inst) {
        *od = ObjectData::Error {
            shape: Shape::new(ObjKind::Error, Atom::from(kind)),
            proto: Some(proto),
            props,
            err: ErrorData { kind },
        };
    }
    init_instance(cx, inst, kind, msg.as_deref());
    if kind == "AggregateError" {
        let errs = iterable_to_array(cx, args.first().cloned().unwrap_or(JSValue::Undefined))?;
        cx.define_value(inst, PropKey::Atom(cx.intern("errors")), errs, PropFlags { writable: true, enumerable: false, configurable: true });
    }
    Ok(JSValue::Object(inst))
}

/// Own hidden `name` / `stack`, plus `message` when one was supplied.
fn init_instance(cx: &mut Context, o: JSObject, kind: &'static str, msg: Option<&str>) {
    let hidden = PropFlags { writable: true, enumerable: false, configurable: true };
    if let Some(m) = msg {
        cx.define_value(o, PropKey::Atom(cx.intern("message")), JSValue::from(Rc::<str>::from(m)), hidden);
    }
    cx.define_value(o, PropKey::Atom(cx.intern("name")), JSValue::from(kind), hidden);
    let stack = match msg {
        Some(m) if !m.is_empty() => format!("{kind}: {m}"),
        _ => kind.to_string(),
    };
    cx.define_value(o, PropKey::Atom(cx.intern("stack")), JSValue::from(Rc::<str>::from(stack.as_str())), hidden);
}

/// Dense-array fast path, then the generic iterator protocol.
fn iterable_to_array(cx: &mut Context, v: JSValue) -> JsResult<JSValue> {
    if let Some(o) = v.as_object() {
        if matches!(cx.heap.get(o), Some(ObjectData::Array { .. })) {
            return Ok(cx.new_array_of(cx.array_elems(o)));
        }
    }
    if v.is_nullish() {
        return Ok(cx.new_array_of(Vec::new()));
    }
    let mut out = Vec::new();
    let it = cx.get_iterator(v)?;
    while let Some(step) = cx.iter_step(it)? {
        out.push(step);
    }
    Ok(cx.new_array_of(out))
}

/// A live error object of `kind` (same shape as `new E(msg)`), for builtins
/// that must throw real objects so `catch`/`instanceof` observe them.
pub fn new_instance(cx: &mut Context, kind: &str, msg: &str) -> JSValue {
    let kind = kind_static(kind);
    let proto = cx.realm().err_proto(kind);
    let o = cx.heap.alloc(ObjectData::Error {
        shape: Shape::new(ObjKind::Error, Atom::from(kind)),
        proto: Some(proto),
        props: PropMap::new(),
        err: ErrorData { kind },
    });
    init_instance(cx, o, kind, if msg.is_empty() { None } else { Some(msg) });
    JSValue::Object(o)
}

/// Throw a real error object (keeps `instanceof` working, unlike typed `JsError`).
pub fn throw(cx: &mut Context, kind: &str, msg: impl Into<String>) -> JsError {
    let m = msg.into();
    JsError::Throw(crate::error::Thrown(new_instance(cx, kind, &m)))
}

/// `Error.prototype.toString` (ECMA-262 §20.5.3.4): `"Name: message"`, with the
/// prefix dropped when `name` is `"Object"` and the message dropped when empty.
fn error_to_string(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("Error.prototype.toString requires that 'this' be an Object"))?;
    let name = match cx.get(JSValue::Object(o), JSValue::from("name"))? {
        JSValue::Undefined => "Error".to_string(),
        v => cx.to_string(v)?
            .as_ref()
            .to_string(),
    };
    let msg = cx.to_string(cx.get(JSValue::Object(o), JSValue::from("message"))?)?;
    let out = if name == "Object" {
        if msg.is_empty() {
            String::new()
        } else {
            msg.to_string()
        }
    } else if msg.is_empty() {
        name
    } else {
        format!("{name}: {msg}")
    };
    Ok(JSValue::from(Rc::<str>::from(out.as_str())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    fn ctor(cx: &mut Context, name: &str) -> JSObject {
        cx.get(cx.global_value(), JSValue::from(name))
            .unwrap()
            .as_object()
            .expect("ctor on global")
    }

    fn build(cx: &mut Context, name: &str, args: &[JSValue]) -> JSValue {
        let c = ctor(cx, name);
        cx.construct(JSValue::Object(c), args, None).unwrap()
    }

    fn prop(cx: &mut Context, v: JSValue, k: &str) -> JSValue {
        cx.get(v, JSValue::from(k)).unwrap()
    }

    fn s(v: JSValue) -> String {
        match v {
            JSValue::Str(r) => r.to_string(),
            other => format!("{other:?}"),
        }
    }

    const KINDS: &[&str] = &["Error", "TypeError", "RangeError", "ReferenceError", "SyntaxError", "EvalError", "URIError", "AggregateError"];

    #[test]
    fn registers_every_kind() {
        let mut cx = Context::new();
        for k in KINDS {
            assert!(cx.realm().error_protos.contains_key(k), "{k} proto registered");
            assert!(cx.realm().ctors.contains_key(k), "{k} ctor registered");
            assert_eq!(cx.typeof_value(cx.get(cx.global_value(), JSValue::from(*k)).unwrap()), "function", "{k} on global");
        }
        assert_eq!(cx.realm().error_protos.len(), KINDS.len());
    }

    #[test]
    fn instanceof_chain() {
        let mut cx = Context::new();
        let base = JSValue::Object(ctor(&mut cx, "Error"));
        let te = JSValue::Object(ctor(&mut cx, "TypeError"));
        let re = JSValue::Object(ctor(&mut cx, "RangeError"));
        let terr = build(&mut cx, "TypeError", &[JSValue::from("bad")]);
        let rerr = build(&mut cx, "RangeError", &[JSValue::from("big")]);
        assert!(cx.instance_of(terr.clone(), base).unwrap(), "TypeError err instanceof Error");
        assert!(cx.instance_of(terr.clone(), te).unwrap(), "err instanceof TypeError");
        assert!(cx.instance_of(rerr.clone(), base).unwrap(), "RangeError err instanceof Error");
        assert!(!cx.instance_of(rerr.clone(), te).unwrap(), "RangeError !instanceof TypeError");
        assert!(!cx.instance_of(terr.clone(), re).unwrap(), "TypeError !instanceof RangeError");
        let ae = build(&mut cx, "AggregateError", &[cx.new_array_of(vec![])]);
        assert!(cx.instance_of(ae, base).unwrap(), "AggregateError instanceof Error");
        assert!(!cx.instance_of(JSValue::int(1), base).unwrap(), "primitive never instanceof");
        assert!(!cx.instance_of(JSValue::from("x"), base).unwrap(), "string never instanceof");
        // subclass prototypes chain through Error.prototype onto Object.prototype
        assert!(cx.instance_of(te, base).unwrap(), "TypeError.prototype instanceof Error");
        assert!(cx.instance_of(te, JSValue::Object(cx.realm().object_proto)).unwrap(), "TypeError.prototype instanceof Object");
    }

    #[test]
    fn instance_props_and_stack() {
        let mut cx = Context::new();
        let e = build(&mut cx, "SyntaxError", &[JSValue::from("boom")]);
        let eo = e.as_object().unwrap();
        assert_eq!(s(prop(&mut cx, e.clone(), "message")), "boom");
        assert_eq!(s(prop(&mut cx, e.clone(), "name")), "SyntaxError");
        assert_eq!(s(prop(&mut cx, e.clone(), "stack")), "SyntaxError: boom");
        assert_eq!(s(cx.to_string(e.clone()).unwrap()), "SyntaxError: boom");
        for k in ["message", "name", "stack"] {
            let p = cx.heap.own_prop(eo, &PropKey::Atom(cx.intern(k))).expect("own prop");
            assert!(!p.flags().enumerable, "{k} hidden");
            assert!(p.flags().writable && p.flags().configurable, "{k} writable+configurable");
        }
        let bare = build(&mut cx, "TypeError", &[]);
        assert!(cx.heap.own_prop(bare.as_object().unwrap(), &PropKey::Atom(cx.intern("message"))).is_none(), "no message arg -> no own message");
        assert_eq!(s(prop(&mut cx, bare.clone(), "name")), "TypeError");
        assert_eq!(s(prop(&mut cx, bare.clone(), "stack")), "TypeError");
        assert_eq!(s(cx.to_string(bare).unwrap()), "TypeError");
        assert_eq!(s(prop(&mut cx, build(&mut cx, "RangeError", &[JSValue::number(4.5)]), "message")), "4.5", "ToPrimitive message");
        assert_eq!(s(prop(&mut cx, build(&mut cx, "RangeError", &[JSValue::Null]), "message")), "null");
        assert_eq!(s(prop(&mut cx, build(&mut cx, "Error", &[JSValue::from("")]), "message")), "", "empty message kept");
        assert_eq!(s(cx.to_string(build(&mut cx, "Error", &[JSValue::Undefined])).unwrap()), "Error");
        // subclass toString resolves the inherited name
        assert_eq!(s(cx.call(prop(&mut cx, build(&mut cx, "URIError", &[JSValue::from("u")]), "toString"), build(&mut cx, "URIError", &[JSValue::from("u")]), &[]).unwrap()), "URIError: u");
    }

    #[test]
    fn aggregate_error() {
        let mut cx = Context::new();
        let a = cx.new_array_of(vec![JSValue::int(1), JSValue::from("x")]);
        let ae = build(&mut cx, "AggregateError", &[a, JSValue::from("many")]);
        assert_eq!(s(prop(&mut cx, ae.clone(), "message")), "many", "message is arg 1");
        assert_eq!(s(prop(&mut cx, ae.clone(), "name")), "AggregateError");
        let errs = prop(&mut cx, ae.clone(), "errors");
        assert_eq!(cx.array_len(errs.as_object().unwrap()), 2);
        assert_eq!(cx.array_elems(errs.as_object().unwrap())[1], JSValue::from("x"));
        assert_eq!(s(cx.to_string(ae).unwrap()), "AggregateError: many");
        assert_eq!(cx.array_len(prop(&mut cx, build(&mut cx, "AggregateError", &[JSValue::Undefined]), "errors").as_object().unwrap()), 0);
        assert_eq!(cx.array_len(prop(&mut cx, build(&mut cx, "AggregateError", &[]), "errors").as_object().unwrap()), 0);
        assert!(matches!(cx.construct(JSValue::Object(ctor(&mut cx, "AggregateError")), &[JSValue::int(7)], None), Err(JsError::Type(_))), "non-iterable -> TypeError");
    }

    #[test]
    fn ctor_shape() {
        let mut cx = Context::new();
        assert_eq!(s(prop(&mut cx, JSValue::Object(ctor(&mut cx, "TypeError")), "name")), "TypeError");
        assert_eq!(prop(&mut cx, JSValue::Object(ctor(&mut cx, "AggregateError")), "length"), JSValue::int(2));
        assert_eq!(prop(&mut cx, JSValue::Object(ctor(&mut cx, "Error")), "length"), JSValue::int(1));
        assert_eq!(prop(&mut cx, JSValue::Object(ctor(&mut cx, "RangeError")), "prototype"), JSValue::Object(cx.realm().error_protos["RangeError"]), "ctor.prototype is the realm proto");
        assert_eq!(prop(&mut cx, JSValue::Object(cx.realm().error_protos["EvalError"]), "constructor"), JSValue::Object(ctor(&mut cx, "EvalError")), "proto.constructor");
        assert_eq!(s(prop(&mut cx, JSValue::Object(cx.realm().error_protos["ReferenceError"]), "message")), "");
        // subclass proto toString is its own hidden method
        assert_eq!(cx.typeof_value(prop(&mut cx, JSValue::Object(cx.realm().error_protos["SyntaxError"]), "toString")), "function");
        // native ctors are not callable without new
        assert!(matches!(cx.call(JSValue::Object(ctor(&mut cx, "Error")), JSValue::Undefined, &[JSValue::from("x")]), Err(JsError::Type(_))));
    }

    #[test]
    fn engine_throws_route_to_protos() {
        let mut cx = Context::new();
        let e = cx.new_error("RangeError", "nope");
        assert_eq!(cx.heap.proto_of(e.as_object().unwrap()).flatten(), Some(cx.realm().error_protos["RangeError"]));
        assert_eq!(s(prop(&mut cx, e.clone(), "name")), "RangeError");
        assert_eq!(s(prop(&mut cx, e.clone(), "stack")), "RangeError: nope");
        let t = throw(&mut cx, "TypeError", "t");
        let v = t.thrown_value();
        assert!(v.is_object(), "throw carries an object");
        assert_eq!(s(prop(&mut cx, v.clone(), "name")), "TypeError");
        assert!(cx.instance_of(v, JSValue::Object(ctor(&mut cx, "TypeError"))).unwrap());
        assert_eq!(s(cx.to_string(v).unwrap()), "TypeError: t");
        // unknown kind falls back to Error
        let x = new_instance(&mut cx, "NopeError", "z");
        assert_eq!(s(prop(&mut cx, x.clone(), "name")), "Error");
        assert!(cx.instance_of(x, JSValue::Object(ctor(&mut cx, "Error"))).unwrap());
    }

    #[test]
    fn error_to_string_on_plain_object() {
        let mut cx = Context::new();
        let o = cx.new_plain();
        let ts = prop(&mut cx, cx.realm().error_protos["Error"].into_val(), "toString");
        assert_eq!(s(cx.call(ts, o.clone(), &[]).unwrap()), "", "no name/message -> empty");
        cx.set(o.clone(), JSValue::from("name"), JSValue::from("E"), false).unwrap();
        cx.set(o.clone(), JSValue::from("message"), JSValue::from("m"), false).unwrap();
        assert_eq!(s(cx.call(ts, o.clone(), &[]).unwrap()), "E: m");
        cx.set(o.clone(), JSValue::from("name"), JSValue::from("Object"), false).unwrap();
        assert_eq!(s(cx.call(ts, o, &[]).unwrap()), "m", "name==Object drops prefix");
    }
}
