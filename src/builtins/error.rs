//! Error builtins: the `Error` kind hierarchy and its constructors.
//!
//! `install` owns the error prototype graph: `%Error.prototype` (chained to
//! `Object.prototype`) plus one proto per subclass chained onto it. Every proto
//! lands in `realm.error_protos` so `Context::new_error`/`err_proto` route
//! engine-generated throws to the right class, and each constructor is registered
//! on the global by `attach_ctor`.
//!
//! Instances carry own hidden `name`, `stack` (minimal `"Kind: message"`) and
//! `message` (only when the constructor was given one).
//!
//! All property writes go through `def`, which hoists `cx.intern` into its own
//! statement — `cx.define_value(o, PropKey::Atom(cx.intern(k)), v, ..)` inline
//! would take `&mut cx` twice in one expression.

use crate::builtins::attach_ctor;
use crate::context::{Context, Realm};
use crate::error::{JsError, JsResult};
use crate::object::*;
use crate::value::{Atom, JSValue};
use std::rc::Rc;

/// `(ctor name, length)`; the ctor name *is* the error kind. Every subclass
/// inherits `%Error.prototype` directly (ECMAScript 2022 layout).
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
        "DOMException" => "DOMException",
        _ => "Error",
    }
}

/// writable + hidden + configurable: the shape of `message`/`name`/`stack`.
const INSTANCE: PropFlags = PropFlags { writable: true, enumerable: false, configurable: true };

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let obj_proto = realm.object_proto;
    let fn_proto = realm.function_proto;

    let base = cx.alloc_proto(ObjKind::Error, "Error", Some(obj_proto));
    let error_ctor = make_ctor(cx, "Error", 1, base, fn_proto, fn_proto);
    realm.error_protos.insert("Error", base);
    attach_ctor(cx, realm, "Error", error_ctor.clone());
    install_callsite(cx, realm, error_ctor.clone());

    // subclass ctors inherit the Error *constructor* (native engines:
    // Object.getPrototypeOf(TypeError) === Error), so `TypeError instanceof
    // Error` holds and subclass ctors stay callable/constructible
    let parent = error_ctor.as_object().unwrap();
    for &(name, len) in CLASSES {
        let proto = cx.alloc_proto(ObjKind::Error, name, Some(base));
        let ctor = make_ctor(cx, name, len, proto, parent, fn_proto);
        realm.error_protos.insert(name, proto);
        attach_ctor(cx, realm, name, ctor);
    }
}

fn def(cx: &mut Context, o: JSObject, key: &str, val: JSValue, flags: PropFlags) {
    let k = PropKey::Atom(cx.intern(key));
    cx.define_value(o, k, val, flags);
}

/// Native ctor whose auto-allocated prototype is swapped for the realm-owned
/// `proto` (the auto object's slot is recycled), plus the proto's own
/// `name`/`message`/`toString`.
/// `parent` is `Function.prototype` for `%Error` itself, the `Error` ctor for
/// subclasses (native-engine inheritance shape).
fn make_ctor(cx: &mut Context, name: &'static str, length: usize, proto: JSObject, parent: JSObject, fn_proto: JSObject) -> JSValue {
    let ctor_v = cx.new_native_ctor(name, length, error_construct, JSValue::Undefined, Some((ObjKind::Error, name)));
    let ctor = ctor_v.as_object().unwrap();
    // the Error family is callable without `new` (`Error("x")` constructs)
    cx.mark_callable(ctor);
    // relink off the skeleton: %Error -> Function.prototype, subclasses -> Error ctor
    if let Some(ObjectData::Function { proto: cp, .. }) = cx.heap.get_mut(ctor) {
        *cp = Some(parent);
    }
    let proto_key = PropKey::Atom(Atom::from("prototype"));
    if let Some(Prop::Data { value: JSValue::Object(auto), .. }) = cx.heap.own_prop(ctor, &proto_key) {
        let auto = *auto;
        cx.heap.free(auto);
    }
    cx.define_value(ctor, proto_key, JSValue::Object(proto), PropFlags { writable: true, enumerable: false, configurable: false });
    def(cx, proto, "constructor", ctor_v.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    def(cx, proto, "name", JSValue::from(name), INSTANCE);
    def(cx, proto, "message", JSValue::from(""), INSTANCE);
    let ts = native(cx, "toString", 0, error_to_string, fn_proto);
    def(cx, proto, "toString", ts, INSTANCE);
    ctor_v
}

// ——— CallSite + Error.prepareStackTrace ———

/// Install the CallSite prototype (the objects `Error.prepareStackTrace`
/// receives) and the `prepareStackTrace` accessor on the `Error` ctor (the
/// storage lives on the `Context`, mirroring quickjs-ng's ctx slot).
pub fn install_callsite(cx: &mut Context, realm: &mut Realm, error_ctor: JSValue) {
    let proto = cx.alloc_proto(ObjKind::Ordinary, "CallSite", Some(realm.object_proto));
    let def = |cx: &mut Context, proto: JSObject, name: &str, f: crate::context::NativeFn| {
        let g = cx.new_native_fn(name, 0, f, JSValue::Undefined);
        let k = PropKey::Atom(cx.intern(name));
        cx.define_value(proto, k, g, INSTANCE);
    };
    let proto_o = proto;
    def(cx, proto_o, "getFileName", cs_get_file);
    def(cx, proto_o, "getLineNumber", cs_get_line);
    def(cx, proto_o, "getColumnNumber", cs_get_col);
    def(cx, proto_o, "getFunctionName", cs_get_fname);
    def(cx, proto_o, "isNative", cs_is_native);
    def(cx, proto_o, "isConstructor", cs_is_ctor);
    let tt = PropKey::Symbol(cx.realm().wks.to_string_tag.as_symbol().unwrap());
    cx.define_value(proto, tt, JSValue::from("CallSite"), PropFlags { writable: false, enumerable: false, configurable: true });
    cx.callsite_proto = Some(proto);

    // Error.prepareStackTrace: get/set over the Context slot
    let g = cx.new_native_fn("get prepareStackTrace", 0, cs_get_prepare, JSValue::Undefined);
    let st = cx.new_native_fn("set prepareStackTrace", 1, cs_set_prepare, JSValue::Undefined);
    let k = PropKey::Atom(cx.intern("prepareStackTrace"));
    cx.define_accessor(error_ctor.as_object().unwrap(), k, g, st, PropFlags { writable: false, enumerable: false, configurable: true });

    // Error.stackTraceLimit: get/set over the Context slot (quickjs
    // js_error_get/set_stackTraceLimit): the raw value is stored verbatim —
    // `Infinity`, `NaN`, `-0` and objects read back identically; the
    // coercion to a row count happens when a stack is built.
    let g = cx.new_native_fn("get stackTraceLimit", 0, cs_get_limit, JSValue::Undefined);
    let st = cx.new_native_fn("set stackTraceLimit", 1, cs_set_limit, JSValue::Undefined);
    let k = PropKey::Atom(cx.intern("stackTraceLimit"));
    cx.define_accessor(error_ctor.as_object().unwrap(), k, g, st, PropFlags { writable: false, enumerable: false, configurable: true });
}

fn cs_get_limit(cx: &mut Context, _this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(cx.error_stack_trace_limit.clone())
}
fn cs_set_limit(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    cx.error_stack_trace_limit = args.first().cloned().unwrap_or(JSValue::Undefined);
    Ok(JSValue::Undefined)
}

fn cs_slots(cx: &Context, this: JSValue) -> Option<(JSObject,)> {
    let o = this.as_object()?;
    match cx.heap.get(o) {
        Some(ObjectData::Ordinary { .. }) => Some((o,)),
        _ => None,
    }
}

fn cs_slot(cx: &mut Context, o: JSObject, key: &str) -> JSValue {
    let k = PropKey::Atom(cx.intern(key));
    cx.heap.own_prop(o, &k).map(|p| match p {
        Prop::Data { value, .. } => value.clone(),
        _ => JSValue::Undefined,
    }).unwrap_or(JSValue::Undefined)
}

fn cs_get_file(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not a CallSite"))?;
    let v = cs_slot(cx, o, "$file");
    Ok(if v.is_undefined() { JSValue::Null } else { v })
}
fn cs_get_line(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not a CallSite"))?;
    let v = cs_slot(cx, o, "$line");
    Ok(if v.is_undefined() { JSValue::Null } else { v })
}
fn cs_get_col(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not a CallSite"))?;
    let v = cs_slot(cx, o, "$col");
    Ok(if v.is_undefined() { JSValue::Null } else { v })
}
fn cs_get_fname(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not a CallSite"))?;
    Ok(cs_slot(cx, o, "$fname"))
}
fn cs_is_native(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not a CallSite"))?;
    Ok(bool_slot(cx, o, "$native"))
}
fn cs_is_ctor(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not a CallSite"))?;
    Ok(bool_slot(cx, o, "$ctor"))
}
/// Boolean hidden slot of a CallSite (absent ⇒ false).
fn bool_slot(cx: &mut Context, o: JSObject, key: &str) -> JSValue {
    match cs_slot(cx, o, key) {
        JSValue::Bool(b) => JSValue::Bool(b),
        _ => JSValue::Bool(false),
    }
}
fn cs_get_prepare(cx: &mut Context, _this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(cx.error_prepare_stack.clone())
}
fn cs_set_prepare(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    cx.error_prepare_stack = args.first().cloned().unwrap_or(JSValue::Undefined);
    Ok(JSValue::Undefined)
}

fn native(cx: &mut Context, name: &str, length: usize, call: crate::context::NativeFn, fn_proto: JSObject) -> JSValue {
    let f = cx.new_native_fn(name, length, call, JSValue::Undefined);
    if let Some(ObjectData::Function { proto, .. }) = cx.heap.get_mut(f.as_object().unwrap()) {
        *proto = Some(fn_proto);
    }
    f
}

/// `new E(msg)`; `new AggregateError(iterable, msg)` reads the message from
/// arg 1. The fresh ordinary `this` is retyped to an `Error` payload in place.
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
    let realm_proto = cx.realm().err_proto(kind);
    let proto = proto.unwrap_or(realm_proto);
    if let Some(od) = cx.heap.get_mut(inst) {
        *od = ObjectData::Error {
            shape: Shape::new(ObjKind::Error, Atom::from(kind)),
            proto: Some(proto),
            props,
            err: ErrorData { kind, dom: None },
        };
    }
    init_instance(cx, inst, kind, msg.as_deref());
    if kind == "AggregateError" {
        let first = args.first().cloned().unwrap_or(JSValue::Undefined);
        let errs = iterable_to_array(cx, first)?;
        def(cx, inst, "errors", errs, INSTANCE);
    }
    Ok(JSValue::Object(inst))
}

fn init_instance(cx: &mut Context, o: JSObject, kind: &'static str, msg: Option<&str>) {
    if let Some(m) = msg {
        let v = JSValue::from(Rc::<str>::from(m));
        def(cx, o, "message", v, INSTANCE);
    }
    def(cx, o, "name", JSValue::from(kind), INSTANCE);
    // header + `    at …` rows of the live JS frames (header alone when no
    // frames are live); honors Error.prepareStackTrace like quickjs-ng.
    cx.apply_stack(JSValue::Object(o), kind, msg.unwrap_or(""), None);
}

/// Dense-array fast path, then the generic iterator protocol.
fn iterable_to_array(cx: &mut Context, v: JSValue) -> JsResult<JSValue> {
    if let Some(o) = v.as_object() {
        if matches!(cx.heap.get(o), Some(ObjectData::Array { .. })) {
            let elems = cx.array_elems(o);
            return Ok(cx.new_array_of(elems));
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

/// A live error object of `kind`, same shape as `new E(msg)` — for builtins
/// that must throw real objects so `catch`/`instanceof` observe them.
pub fn new_instance(cx: &mut Context, kind: &str, msg: &str) -> JSValue {
    let kind = kind_static(kind);
    let proto = cx.realm().err_proto(kind);
    let o = cx.heap.alloc(ObjectData::Error {
        shape: Shape::new(ObjKind::Error, Atom::from(kind)),
        proto: Some(proto),
        props: PropMap::new(),
        err: ErrorData { kind, dom: None },
    });
    init_instance(cx, o, kind, if msg.is_empty() { None } else { Some(msg) });
    JSValue::Object(o)
}

/// Throw a real error object (keeps `instanceof` working, unlike typed `JsError`).
pub fn throw(cx: &mut Context, kind: &str, msg: impl Into<String>) -> JsError {
    let m = msg.into();
    JsError::Throw(crate::error::Thrown(new_instance(cx, kind, &m)))
}

/// `Error.prototype.toString` (§20.5.3.4): `undefined` name is `"Error"`,
/// `undefined` message is the empty string, and either half drops when empty.
fn error_to_string(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = match this.as_object() {
        Some(o) => o,
        None => return Err(JsError::type_err("Error.prototype.toString requires that 'this' be an Object")),
    };
    let name_v = cx.get(JSValue::Object(o), JSValue::from("name"))?;
    let name = if name_v.is_undefined() { "Error".to_string() } else { cx.to_string(name_v)?.to_string() };
    let msg_v = cx.get(JSValue::Object(o), JSValue::from("message"))?;
    let msg = if msg_v.is_undefined() { String::new() } else { cx.to_string(msg_v)?.to_string() };
    let out = if name.is_empty() {
        msg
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

    fn co(cx: &mut Context, n: &str) -> JSObject {
        g(cx, n).as_object().expect("ctor on global")
    }

    fn build(cx: &mut Context, name: &str, args: &[JSValue]) -> JSValue {
        let c = co(cx, name);
        cx.construct(JSValue::Object(c), args, None).unwrap()
    }

    fn sv(v: JSValue) -> String {
        match v {
            JSValue::Str(r) => r.to_string(),
            other => format!("{other:?}"),
        }
    }

    fn ts(cx: &mut Context, v: JSValue) -> String {
        cx.to_string(v).unwrap().to_string()
    }

    const KINDS: &[&str] = &["Error", "TypeError", "RangeError", "ReferenceError", "SyntaxError", "EvalError", "URIError", "AggregateError", "DOMException", "SuppressedError"];

    #[test]
    fn registers_every_kind() {
        let mut cx = Context::new();
        for k in KINDS {
            assert!(cx.realm().error_protos.contains_key(k), "{k} proto registered");
            assert!(cx.realm().ctors.contains_key(k), "{k} ctor registered");
            let gv = g(&mut cx, k);
            assert_eq!(cx.typeof_value(gv), "function", "{k} callable on global");
        }
        assert_eq!(cx.realm().error_protos.len(), KINDS.len());
    }

    #[test]
    fn instanceof_chain() {
        let mut cx = Context::new();
        let base_v = g(&mut cx, "Error");
        let te_v = g(&mut cx, "TypeError");
        let re_v = g(&mut cx, "RangeError");
        let terr = build(&mut cx, "TypeError", &[JSValue::from("bad")]);
        let rerr = build(&mut cx, "RangeError", &[JSValue::from("big")]);
        assert!(cx.instance_of(terr.clone(), base_v.clone()).unwrap(), "TypeError err instanceof Error");
        assert!(cx.instance_of(terr.clone(), te_v.clone()).unwrap(), "err instanceof TypeError");
        assert!(cx.instance_of(rerr.clone(), base_v.clone()).unwrap(), "RangeError err instanceof Error");
        assert!(!cx.instance_of(rerr.clone(), te_v.clone()).unwrap(), "RangeError !instanceof TypeError");
        assert!(!cx.instance_of(terr.clone(), re_v.clone()).unwrap(), "TypeError !instanceof RangeError");
        let empty = cx.new_array_of(Vec::new());
        let ae = build(&mut cx, "AggregateError", &[empty]);
        assert!(cx.instance_of(ae, base_v.clone()).unwrap(), "AggregateError instanceof Error");
        assert!(!cx.instance_of(JSValue::int(1), base_v.clone()).unwrap(), "number never instanceof");
        assert!(!cx.instance_of(JSValue::from("x"), base_v.clone()).unwrap(), "string never instanceof");
        // Constructor inheritance shape (native engines): Object.getPrototypeOf
        // (TypeError) === Error, so subclass ctors chain onto the Error ctor.
        // A ctor is NOT `instanceof Error` (its chain is Error->Function.prototype,
        // which never contains Error.prototype); its *instances* are.
        let te_proto_o = cx.realm().error_protos["TypeError"];
        assert_eq!(cx.heap.proto_of(te_proto_o).flatten(), Some(cx.realm().error_protos["Error"]), "TypeError.prototype -> Error.prototype");
        let te_ctor = g(&mut cx, "TypeError");
        let te_ctor_o = te_ctor.as_object().unwrap();
        let base_o = base_v.as_object().unwrap();
        assert_eq!(cx.heap.proto_of(te_ctor_o).flatten(), Some(base_o), "Object.getPrototypeOf(TypeError) === Error");
        assert!(!cx.instance_of(te_ctor.clone(), base_v.clone()).unwrap(), "ctor TypeError !instanceof Error (JS)");
        let terr2 = build(&mut cx, "TypeError", &[JSValue::from("z")]);
        assert!(cx.instance_of(terr2, te_ctor).unwrap(), "instance instanceof TypeError");
    }

    #[test]
    fn instance_props_and_stack() {
        let mut cx = Context::new();
        let e = build(&mut cx, "SyntaxError", &[JSValue::from("boom")]);
        let eo = e.as_object().unwrap();
        assert_eq!(sv(p(&mut cx, e.clone(), "message")), "boom");
        assert_eq!(sv(p(&mut cx, e.clone(), "name")), "SyntaxError");
        assert_eq!(sv(p(&mut cx, e.clone(), "stack")), "SyntaxError: boom");
        assert_eq!(ts(&mut cx, e.clone()), "SyntaxError: boom");
        for k in ["message", "name", "stack"] {
            let kown = PropKey::Atom(cx.intern(k));
            let prop = cx.heap.own_prop(eo, &kown).expect("own prop");
            assert!(!prop.flags().enumerable, "{k} hidden");
            assert!(prop.flags().writable && prop.flags().configurable, "{k} writable+configurable");
        }
        let bare = build(&mut cx, "TypeError", &[]);
        let kmsg = PropKey::Atom(cx.intern("message"));
        let has_msg = cx.heap.own_prop(bare.as_object().unwrap(), &kmsg).is_some();
        assert!(!has_msg, "no message arg -> no own message");
        assert_eq!(sv(p(&mut cx, bare.clone(), "name")), "TypeError");
        assert_eq!(sv(p(&mut cx, bare.clone(), "stack")), "TypeError");
        assert_eq!(ts(&mut cx, bare), "TypeError");
        let nummsg = build(&mut cx, "RangeError", &[JSValue::number(4.5)]);
        assert_eq!(sv(p(&mut cx, nummsg, "message")), "4.5", "ToPrimitive message");
        let nullmsg = build(&mut cx, "RangeError", &[JSValue::Null]);
        assert_eq!(sv(p(&mut cx, nullmsg, "message")), "null");
        let emptymsg = build(&mut cx, "Error", &[JSValue::from("")]);
        assert_eq!(sv(p(&mut cx, emptymsg.clone(), "message")), "", "empty message kept");
        assert_eq!(ts(&mut cx, emptymsg), "Error");
        let uri = build(&mut cx, "URIError", &[JSValue::from("u")]);
        assert_eq!(ts(&mut cx, uri), "URIError: u", "inherited name through toString");
    }

    #[test]
    fn aggregate_error() {
        let mut cx = Context::new();
        let a = cx.new_array_of(vec![JSValue::int(1), JSValue::from("x")]);
        let ae = build(&mut cx, "AggregateError", &[a, JSValue::from("many")]);
        assert_eq!(sv(p(&mut cx, ae.clone(), "message")), "many", "message is arg 1");
        assert_eq!(sv(p(&mut cx, ae.clone(), "name")), "AggregateError");
        let errs = p(&mut cx, ae.clone(), "errors");
        let eo = errs.as_object().unwrap();
        assert_eq!(cx.array_len(eo), 2);
        assert_eq!(sv(cx.array_elems(eo)[1].clone()), "x");
        assert_eq!(ts(&mut cx, ae), "AggregateError: many");
        let undef = build(&mut cx, "AggregateError", &[JSValue::Undefined]);
        let ue = p(&mut cx, undef, "errors");
        assert_eq!(cx.array_len(ue.as_object().unwrap()), 0);
        let bare = build(&mut cx, "AggregateError", &[]);
        let be = p(&mut cx, bare, "errors");
        assert_eq!(cx.array_len(be.as_object().unwrap()), 0);
        let agg = JSValue::Object(co(&mut cx, "AggregateError"));
        let bad = cx.construct(agg, &[JSValue::int(7)], None);
        assert!(matches!(bad, Err(_)), "non-iterable -> TypeError");
    }

    #[test]
    fn ctor_shape() {
        let mut cx = Context::new();
        let te_v = g(&mut cx, "TypeError");
        assert_eq!(sv(p(&mut cx, te_v, "name")), "TypeError");
        let agg_v = g(&mut cx, "AggregateError");
        assert!(same(&p(&mut cx, agg_v, "length"), &JSValue::int(2)));
        let err_v = g(&mut cx, "Error");
        assert!(same(&p(&mut cx, err_v, "length"), &JSValue::int(1)));
        let re_proto = cx.realm().error_protos["RangeError"];
        let re_v = g(&mut cx, "RangeError");
        assert!(same(&p(&mut cx, re_v, "prototype"), &JSValue::Object(re_proto)), "ctor.prototype is realm proto");
        let eval_proto = cx.realm().error_protos["EvalError"];
        let eval_ctor = g(&mut cx, "EvalError");
        assert!(same(&p(&mut cx, JSValue::Object(eval_proto), "constructor"), &eval_ctor), "proto.constructor");
        let ref_p = JSValue::Object(cx.realm().error_protos["ReferenceError"]);
        assert_eq!(sv(p(&mut cx, ref_p, "message")), "");
        let syn_proto = cx.realm().error_protos["SyntaxError"];
        let syn_v = JSValue::Object(syn_proto);
        let stf = p(&mut cx, syn_v, "toString");
        assert_eq!(cx.typeof_value(stf), "function");
        let err_ctor = g(&mut cx, "Error");
        let err = cx.call(err_ctor.clone(), JSValue::Undefined, &[JSValue::from("x")]);
        // Spec/quickjs-ng `JS_CFUNC_constructor_or_func`: the error ctors are
        // callable without `new` and construct an error object.
        let err = err.expect("Error callable without new");
        assert!(err.is_object(), "Error() without new yields an object");
        assert_eq!(sv(p(&mut cx, err.clone(), "message")), "x", "Error() without new takes the message");
        assert_eq!(sv(p(&mut cx, err.clone(), "name")), "Error");
        assert!(cx.instance_of(err, err_ctor).unwrap(), "Error() result instanceof Error");
    }

    #[test]
    fn engine_throws_route_to_protos() {
        let mut cx = Context::new();
        let e = cx.new_error("RangeError", "nope");
        let re_proto = cx.realm().error_protos["RangeError"];
        assert_eq!(cx.heap.proto_of(e.as_object().unwrap()).flatten(), Some(re_proto));
        assert_eq!(sv(p(&mut cx, e, "name")), "RangeError");
        let t = throw(&mut cx, "TypeError", "t");
        let v = t.thrown_value();
        assert!(v.is_object(), "throw carries an object");
        assert_eq!(sv(p(&mut cx, v.clone(), "name")), "TypeError");
        assert_eq!(sv(p(&mut cx, v.clone(), "stack")), "TypeError: t");
        let te_v = g(&mut cx, "TypeError");
        assert!(cx.instance_of(v.clone(), te_v).unwrap());
        assert_eq!(ts(&mut cx, v), "TypeError: t");
        let x = new_instance(&mut cx, "NopeError", "z");
        assert_eq!(sv(p(&mut cx, x.clone(), "name")), "Error");
        let base = g(&mut cx, "Error");
        assert!(cx.instance_of(x, base).unwrap(), "unknown kind falls back to Error");
    }

    #[test]
    fn to_string_on_plain_object() {
        let mut cx = Context::new();
        let proto = cx.realm().error_protos["Error"];
        let ts_fn = p(&mut cx, JSValue::Object(proto), "toString");
        // plain object has no name/message -> defaults name to "Error"
        let o = cx.new_plain();
        assert_eq!(sv(cx.call(ts_fn.clone(), o.clone(), &[]).unwrap()), "Error", "no name/message -> Error");
        cx.set(o.clone(), JSValue::from("name"), JSValue::from("E"), false).unwrap();
        cx.set(o.clone(), JSValue::from("message"), JSValue::from("m"), false).unwrap();
        assert_eq!(sv(cx.call(ts_fn.clone(), o.clone(), &[]).unwrap()), "E: m");
        cx.set(o.clone(), JSValue::from("message"), JSValue::Undefined, false).unwrap();
        assert_eq!(sv(cx.call(ts_fn, o, &[]).unwrap()), "E", "undefined message drops");
    }

    #[test]
    fn subclass_protos_chain() {
        let cx = Context::new();
        let base = cx.realm().error_protos["Error"];
        for k in ["TypeError", "RangeError", "ReferenceError", "SyntaxError", "EvalError", "URIError", "AggregateError"] {
            let proto = cx.realm().error_protos[k];
            assert_eq!(cx.heap.proto_of(proto).flatten(), Some(base), "{k}.proto -> Error.prototype");
        }
        assert_eq!(cx.heap.proto_of(base).flatten(), Some(cx.realm().object_proto), "Error.prototype -> Object.prototype");
    }
}
