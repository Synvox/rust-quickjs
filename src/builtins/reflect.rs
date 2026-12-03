//! `Reflect` intrinsic (delegates to the object-model ops on Context).
use crate::context::{Context, NativeFn};
use crate::error::{JsError, JsResult};
use crate::object::{JSObject, PropFlags, PropKey};
use crate::value::JSValue;

pub fn install(cx: &mut Context, realm: &mut crate::context::Realm) {
    let ns = cx.new_plain();
    let ns_o = ns.as_object().unwrap();
    let g = realm.global;
    let rk = PropKey::from_atom(cx.intern("Reflect"));
    cx.define_value(g, rk, ns.clone(), PropFlags::READ_ONLY);
    realm.ctors.insert("Reflect", ns_o);

    let methods: [(&'static str, usize, NativeFn); 13] = [
        ("get", 2, r_get),
        ("set", 3, r_set),
        ("has", 2, r_has),
        ("deleteProperty", 2, r_delete),
        ("ownKeys", 1, r_own_keys),
        ("getOwnPropertyDescriptor", 2, r_gopd),
        ("defineProperty", 3, r_define),
        ("getPrototypeOf", 1, r_get_proto),
        ("setPrototypeOf", 2, r_set_proto),
        ("isExtensible", 1, r_is_ext),
        ("preventExtensions", 1, r_prevent),
        ("apply", 3, r_apply),
        ("construct", 2, r_construct),
    ];
    for (name, len, f) in methods {
        let nf = cx.new_native_fn(name, len, f, JSValue::Undefined);
        let k = PropKey::from_atom(cx.intern(name));
        cx.define_value(ns_o, k, nf, PropFlags::HIDDEN);
    }
}

fn obj(cx: &mut Context, v: &JSValue) -> JsResult<JSObject> {
    v.as_object().ok_or_else(|| JsError::type_err("not an object"))
}

fn r_get(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = obj(cx, a.first().unwrap_or(&JSValue::Undefined))?;
    let k = a.get(1).cloned().unwrap_or(JSValue::Undefined);
    let receiver = a.get(2).cloned().unwrap_or(JSValue::Object(o));
    cx.get_with_receiver(JSValue::Object(o), k, receiver)
}

fn r_set(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = obj(cx, a.first().unwrap_or(&JSValue::Undefined))?;
    let k = a.get(1).cloned().unwrap_or(JSValue::Undefined);
    let v = a.get(2).cloned().unwrap_or(JSValue::Undefined);
    let receiver = a.get(3).cloned().unwrap_or(JSValue::Object(o));
    let ok = cx.set_with_receiver(JSValue::Object(o), k, v, receiver, true)?;
    Ok(JSValue::Bool(ok))
}

fn r_has(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = obj(cx, a.first().unwrap_or(&JSValue::Undefined))?;
    let k = a.get(1).cloned().unwrap_or(JSValue::Undefined);
    Ok(JSValue::Bool(cx.has(JSValue::Object(o), k)?))
}

fn r_delete(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = obj(cx, a.first().unwrap_or(&JSValue::Undefined))?;
    let k = a.get(1).cloned().unwrap_or(JSValue::Undefined);
    Ok(JSValue::Bool(cx.delete(o, k, false)?))
}

fn r_own_keys(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = obj(cx, a.first().unwrap_or(&JSValue::Undefined))?;
    cx.own_keys_full(o)
}

fn r_gopd(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = obj(cx, a.first().unwrap_or(&JSValue::Undefined))?;
    let k = a.get(1).cloned().unwrap_or(JSValue::Undefined);
    cx.get_own_descriptor(o, k)
}

fn r_define(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = obj(cx, a.first().unwrap_or(&JSValue::Undefined))?;
    let k = a.get(1).cloned().unwrap_or(JSValue::Undefined);
    let desc = a.get(2).cloned().unwrap_or(JSValue::Undefined);
    let dobj = cx.to_object(desc)?;
    // [[DefineOwnProperty]]: on a proxy the trap owns the write and the
    // invariants run against the trap-aware target (dispatch lives in
    // Context::define_property_js); Reflect reports the internal method's
    // success verbatim (a falsish trap answers false, spec 10.5.12).
    if crate::builtins::proxy::is_proxy(cx, o) {
        crate::builtins::proxy::check_live(cx, o)?;
        let pk = cx.to_property_key(k)?;
        let ok = crate::builtins::proxy::trapped_define(cx, o, &pk, JSValue::Object(dobj))?;
        return Ok(JSValue::Bool(ok));
    }
    let pk = cx.to_property_key(k)?;
    let ok = crate::builtins::object::define_own_prop_bool(cx, o, &pk, JSValue::Object(dobj))?;
    Ok(JSValue::Bool(ok))
}

fn r_get_proto(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = obj(cx, a.first().unwrap_or(&JSValue::Undefined))?;
    // Reflect.getPrototypeOf dispatches the trap too (spec 10.5.4)
    let p = crate::builtins::proxy::trapped_get_proto(cx, o)?;
    Ok(match p {
        Some(p) => JSValue::Object(p),
        None => JSValue::Null,
    })
}

fn r_set_proto(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = obj(cx, a.first().unwrap_or(&JSValue::Undefined))?;
    let p = match a.get(1).cloned().unwrap_or(JSValue::Null) {
        JSValue::Null => None,
        JSValue::Object(p) => Some(p),
        _ => return Err(JsError::type_err("Reflect.setPrototypeOf: proto must be object or null")),
    };
    let _ = &p;
    // spec 10.5.10: the proxy's `setPrototypeOf` trap owns the write
    let ok = crate::builtins::proxy::trapped_set_proto(cx, o, p)?;
    Ok(JSValue::Bool(ok))
}

fn r_is_ext(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = obj(cx, a.first().unwrap_or(&JSValue::Undefined))?;
    Ok(JSValue::Bool(cx.is_extensible(o)?))
}

fn r_prevent(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = obj(cx, a.first().unwrap_or(&JSValue::Undefined))?;
    // spec 10.4.4: Reflect.preventExtensions answers with a boolean
    // (the proxy's `preventExtensions` trap owns the verdict)
    let ok = crate::builtins::proxy::trapped_prevent_ext(cx, o)?;
    Ok(JSValue::Bool(ok))
}

fn r_apply(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let f = a.first().cloned().unwrap_or(JSValue::Undefined);
    let this = a.get(1).cloned().unwrap_or(JSValue::Undefined);
    let args = match a.get(2) {
        None | Some(JSValue::Undefined) | Some(JSValue::Null) => Vec::new(),
        Some(v) => {
            let ao = cx.to_object(v.clone())?;
            cx.array_elems(ao)
        }
    };
    cx.call(f, this, &args)
}

fn r_construct(cx: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let f = a.first().cloned().unwrap_or(JSValue::Undefined);
    let args = match a.get(1) {
        None | Some(JSValue::Undefined) | Some(JSValue::Null) => Vec::new(),
        Some(v) => {
            let ao = cx.to_object(v.clone())?;
            cx.array_elems(ao)
        }
    };
    let nt = a.get(2).cloned();
    cx.construct(f, &args, nt)
}
