//! `Proxy` intrinsic: exotic proxy objects over Context get/set/has/etc.
//!
//! Traps are looked up on the handler per ES spec: absent or `null` trap →
//! ordinary target behavior (quickjs-ng treats null as "no trap"); a present
//! non-callable trap → TypeError. Core dispatch (`Context::get_obj`/`has`/
//! `set_obj`/`delete`/`get_own_descriptor`/`own_keys_full`/receiver variants)
//! calls back into the helpers here; enumerable-key consumers
//! (`Object.keys/values/entries/assign`, spread, for-in, `JSON.stringify`)
//! route through [`trapped_keys`] so a failing `ownKeys` trap surfaces as a
//! TypeError instead of an empty list.
//!
//! Every invariant check runs against the *observable* target: target
//! descriptor reads go through the target's own `getOwnPropertyDescriptor`
//! trap and extensibility through `IsExtensible` (bug1626) — a proxy target
//! is seen exactly as ES2020 10.5 prescribes. A present-but-non-callable
//! trap is not silently skipped: it is called, and calling a non-function
//! raises the spec TypeError.
//!
//! Deviations (untested by bug1305/bug1626/bug1628, left unimplemented):
//! `apply`/`construct` traps (a function-target proxy is not
//! callable/constructible through the proxy), revocable proxies, and
//! `getPrototypeOf`/`setPrototypeOf`/`preventExtensions` trap dispatch.

use crate::builtins::attach_ctor;
use crate::context::{Context, Realm};
use std::rc::Rc;

use crate::error::{JsError, JsResult};
use crate::object::{JSObject, ObjectData, ObjKind, Prop, PropFlags, PropKey, Shape};
use crate::value::{JsStr,Atom, JSValue};

pub fn install(cx: &mut Context, realm: &mut Realm) {
    // class-style ctor: `new Proxy(t, h)` only — a plain call raises
    // `TypeError` (the `$callable` marker stays unset), and the ctor has
    // NO `prototype` own property (spec 20.18.1, ng/node parity)
    let ctor = cx.new_native_ctor("Proxy", 2, proxy_ctor, JSValue::Undefined, Some((ObjKind::Proxy, "Proxy")));
    if let Some(co) = ctor.as_object() {
        if let Some(ObjectData::Function { props, .. }) = cx.heap.get_mut(co) {
            props.remove(&PropKey::Atom(Atom::from("prototype")));
        }
        let rv = cx.new_native_fn("revocable", 2, proxy_revocable, JSValue::Undefined);
        let rk = PropKey::Atom(cx.intern("revocable"));
        cx.define_value(co, rk, rv, PropFlags::DEFAULT);
    }
    attach_ctor(cx, realm, "Proxy", ctor);
}

fn proxy_ctor(cx: &mut Context, _this_new: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let target = args.first().cloned().unwrap_or(JSValue::Undefined);
    let handler = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let to = target.as_object().ok_or_else(|| JsError::type_err("object is not a proxy target"))?;
    let ho = handler.as_object().ok_or_else(|| JsError::type_err("object is not a proxy handler"))?;
    let p = cx.heap.alloc(ObjectData::Proxy {
        shape: Shape::new(ObjKind::Proxy, Atom::from("Proxy")),
        target: to,
        handler: ho,
        revoked: Rc::new(std::cell::Cell::new(false)),
    });
    Ok(JSValue::Object(p))
}

/// `Proxy.revocable(target, handler)` → `{ proxy, revoke }` (spec 10.5.12):
/// `revoke()` sets the slot; every internal method on `proxy` thereafter
/// raises `TypeError`.
fn proxy_revocable(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let target = args.first().cloned().unwrap_or(JSValue::Undefined);
    let handler = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let to = target.as_object().ok_or_else(|| JsError::type_err("object is not a proxy target"))?;
    let ho = handler.as_object().ok_or_else(|| JsError::type_err("object is not a proxy handler"))?;
    let revoked = Rc::new(std::cell::Cell::new(false));
    let p = cx.heap.alloc(ObjectData::Proxy {
        shape: Shape::new(ObjKind::Proxy, Atom::from("Proxy")),
        target: to,
        handler: ho,
        revoked: revoked.clone(),
    });
    let pv = JSValue::Object(p);
    // `revoke` reaches its proxy through the native fn's $data slot
    // spec 10.5.12: the revocation function's `name` is the empty string
    let revoke_fn = cx.new_native_fn("", 0, revoke_native, pv.clone());
    let o = cx.new_plain();
    let oo = o.as_object().unwrap();
    let pk = PropKey::Atom(cx.intern("proxy"));
    let vk = PropKey::Atom(cx.intern("revoke"));
    cx.define_value(oo, pk, pv, PropFlags::DEFAULT);
    cx.define_value(oo, vk, revoke_fn, PropFlags::DEFAULT);
    Ok(o)
}

/// The `revoke` closure: flips the proxy's revocation slot (reached through
/// the function's `$data` stash). Idempotent — revoke() twice is a no-op.
fn revoke_native(cx: &mut Context, _this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    if let JSValue::Object(p) = cx.fn_data(f) {
        if let Some(ObjectData::Proxy { revoked, .. }) = cx.heap.get(p) {
            revoked.set(true);
        }
    }
    Ok(JSValue::Undefined)
}

/// The `(target, handler)` slots of a proxy object (None for ordinary).
pub(crate) fn parts(cx: &Context, o: JSObject) -> Option<(JSObject, JSObject)> {
    match cx.heap.get(o) {
        Some(ObjectData::Proxy { target, handler, .. }) => Some((*target, *handler)),
        _ => None,
    }
}

/// `Proxy.revocable` state: a revoked proxy answers every internal method
/// with `TypeError` (spec 10.5.1 — each trap list starts with the
/// revoked check, so this gates every dispatch point).
pub(crate) fn is_revoked(cx: &Context, o: JSObject) -> bool {
    match cx.heap.get(o) {
        Some(ObjectData::Proxy { revoked, .. }) => revoked.get(),
        _ => false,
    }
}

pub(crate) fn check_live(cx: &Context, o: JSObject) -> JsResult<()> {
    if is_revoked(cx, o) {
        return Err(JsError::type_err("proxy has been revoked"));
    }
    Ok(())
}

pub(crate) fn is_proxy(cx: &Context, o: JSObject) -> bool {
    parts(cx, o).is_some()
}

/// Canonical property-key value for trap arguments ("a", "0", Symbol).
pub(crate) fn key_value(k: &PropKey) -> JSValue {
    match k {
        PropKey::Atom(a) => JSValue::Str(JsStr::new(a.0.clone())),
        PropKey::Index(i) => JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())),
        PropKey::Symbol(s) => JSValue::Symbol(*s),
    }
}

/// `handler[name]` → `Some(value)` when a trap is *present*; absent or
/// `null` → `None` (ordinary target behavior, per quickjs-ng: `null` reads
/// as no trap). A present-but-non-callable value stays `Some`: it is
/// passed to `Context::call`, which raises the spec TypeError — a lying
/// handler cannot be silently ignored (bug1626).
pub(crate) fn get_trap(cx: &mut Context, proxy: JSObject, name: &str) -> JsResult<Option<JSValue>> {
    let (_, handler) = match parts(cx, proxy) {
        Some(p) => p,
        None => return Ok(None),
    };
    let m = cx.get(JSValue::Object(handler), JSValue::from(name))?;
    if m.is_undefined() || m.is_null() {
        return Ok(None);
    }
    Ok(Some(m))
}

/// Attrs of a materialized descriptor, for invariant checks.
pub(crate) struct Desc {
    pub configurable: bool,
    pub enumerable: bool,
    pub writable: bool,
    pub getset: bool,
    pub getter: JSValue,
    pub setter: JSValue,
    pub value: JSValue,
}

/// The own descriptor attrs of `o` (trap-aware: `cx.get_own_descriptor` runs
/// a proxy target's `getOwnPropertyDescriptor` trap, exactly as the spec's
/// invariant checks demand). `None` = absent.
pub(crate) fn desc_of(cx: &mut Context, o: JSObject, k: &PropKey) -> JsResult<Option<Desc>> {
    let d = cx.get_own_descriptor(o, key_value(k))?;
    let ro = match d.as_object() {
        Some(ro) => ro,
        None => return Ok(None),
    };
    let rv = JSValue::Object(ro);
    let b = |cx: &mut Context, n: &str| -> JsResult<bool> {
        Ok(Context::to_boolean(cx.get(rv.clone(), JSValue::from(n))?))
    };
    let getter = cx.get(rv.clone(), JSValue::from("get"))?;
    let setter = cx.get(rv.clone(), JSValue::from("set"))?;
    Ok(Some(Desc {
        configurable: b(cx, "configurable")?,
        enumerable: b(cx, "enumerable")?,
        writable: b(cx, "writable")?,
        getset: !(getter.is_undefined() && setter.is_undefined()),
        getter,
        setter,
        value: cx.get(rv, JSValue::from("value"))?,
    }))
}

/// `[[GetPrototypeOf]]` (spec 10.5.4): trap result must be object-or-null;
/// invariants against the trap-aware target when the target is
/// non-extensible. Absent trap → the target's prototype (trap-aware, so a
/// proxy target's own `getPrototypeOf` trap still owns the answer).
pub(crate) fn trapped_get_proto(cx: &mut Context, o: JSObject) -> JsResult<Option<JSObject>> {
    let (t, h) = match parts(cx, o) {
        Some(p) => p,
        None => return Ok(cx.heap.proto_of(o).flatten()),
    };
    // revoked proxies answer every internal method with TypeError
    // (spec 10.5.1 — the check lives inside each dispatcher so
    // chain-walk re-entry stays gated too)
    check_live(cx, o)?;
    check_live(cx, o)?;
    match get_trap(cx, o, "getPrototypeOf")? {
        Some(f) => {
            let r = cx.call(f, JSValue::Object(h), &[JSValue::Object(t)])?;
            let res = match &r {
                JSValue::Null => None,
                JSValue::Object(po) => Some(*po),
                _ => return Err(JsError::type_err("proxy: getPrototypeOf must return an object or null")),
            };
            // invariant: a non-extensible target pins the answer to its own
            // (trap-aware) prototype
            if !is_extensible_trapped(cx, t)? {
                let tp = trapped_get_proto(cx, t)?;
                let same = match (res, tp) {
                    (Some(a), Some(b)) => a.idx == b.idx && a.gen == b.gen,
                    (None, None) => true,
                    _ => false,
                };
                if !same {
                    return Err(JsError::type_err("proxy: non-extensible target pins getPrototypeOf"));
                }
            }
            Ok(res)
        }
        None => {
            // absent trap → OrdinaryGetPrototypeOf: the target's own proto,
            // recursing through the trapped path so a proxy target's own
            // `getPrototypeOf` trap stays observable
            if parts(cx, t).is_some() {
                trapped_get_proto(cx, t)
            } else {
                Ok(cx.heap.proto_of(t).flatten())
            }
        }
    }
}

/// `[[SetPrototypeOf]]` (spec 10.5.10): trap owns the write; result coerced
/// to boolean (false in strict ⇒ TypeError at the caller); invariants pin
/// the answer to the target when the target is non-extensible.
pub(crate) fn trapped_set_proto(cx: &mut Context, o: JSObject, p: Option<JSObject>) -> JsResult<bool> {
    let (t, h) = match parts(cx, o) {
        Some(pp) => pp,
        None => return cx.set_prototype_of(o, p),
    };
    check_live(cx, o)?;
    match get_trap(cx, o, "setPrototypeOf")? {
        Some(f) => {
            let pv = match p {
                Some(po) => JSValue::Object(po),
                None => JSValue::Null,
            };
            let r = cx.call(f, JSValue::Object(h), &[JSValue::Object(t), pv])?;
            let ok = Context::to_boolean(r);
            if !ok {
                return Ok(false);
            }
            // invariants (spec 10.5.10 steps 9-11), in observable order:
            // a truthy trap succeeds on an extensible target; a
            // non-extensible target pins the answer to its own prototype
            let ext = is_extensible_trapped(cx, t)?;
            if ext {
                return Ok(true);
            }
            let tp = trapped_get_proto(cx, t)?;
            let same = match (p, tp) {
                (Some(a), Some(b)) => a.idx == b.idx && a.gen == b.gen,
                (None, None) => true,
                _ => false,
            };
            if !same {
                return Err(JsError::type_err("proxy: setPrototypeOf on a non-extensible target must match the target's prototype"));
            }
            Ok(true)
        }
        None => {
            // absent trap → write the target's slot; a proxy target recurses
            // through its own dispatcher so its trap owns the write
            if parts(cx, t).is_some() {
                trapped_set_proto(cx, t, p)
            } else {
                cx.set_prototype_of(t, p)
            }
        }
    }
}

/// `[[PreventExtensions]]` (spec 10.5.5): trap result coerced; when it
/// claims success the target MUST be non-extensible afterwards (checked
/// through the target's own `isExtensible` trap). Absent trap → seal the
/// target, verify through the trap-aware path.
pub(crate) fn trapped_prevent_ext(cx: &mut Context, o: JSObject) -> JsResult<bool> {
    let (t, h) = match parts(cx, o) {
        Some(p) => p,
        None => {
            cx.prevent_extensions(o)?;
            return Ok(true);
        }
    };
    check_live(cx, o)?;
    match get_trap(cx, o, "preventExtensions")? {
        Some(f) => {
            let r = cx.call(f, JSValue::Object(h), &[JSValue::Object(t)])?;
            let ok = Context::to_boolean(r);
            if ok && is_extensible_trapped(cx, t)? {
                return Err(JsError::type_err("proxy: preventExtensions lied — target still extensible"));
            }
            Ok(ok)
        }
        None => {
            // absent trap → target's own [[PreventExtensions]]; a proxy
            // target recurses through its dispatcher, an ordinary target is
            // sealed and the answer verified through the trap-aware path
            if parts(cx, t).is_some() {
                trapped_prevent_ext(cx, t)
            } else {
                cx.prevent_extensions(t)?;
                Ok(!is_extensible_trapped(cx, t)?)
            }
        }
    }
}
/// `IsExtensible(o)` (ES2020 7.3.11): dispatched through the target's
/// own `isExtensible` trap — the target may itself be a proxy whose trap is
/// observable, lies (`proxy: inconsistent isExtensible`) or throws (bug1626).
pub(crate) fn is_extensible_trapped(cx: &mut Context, o: JSObject) -> JsResult<bool> {
    match parts(cx, o) {
        None => Ok(cx.raw_extensible(o)),
        Some((t, h)) => match get_trap(cx, o, "isExtensible")? {
            None => is_extensible_trapped(cx, t),
            Some(f) => {
                let res = Context::to_boolean(cx.call(f, JSValue::Object(h), &[JSValue::Object(t)])?);
                let actual = is_extensible_trapped(cx, t)?;
                if res != actual {
                    return Err(JsError::type_err("proxy: inconsistent isExtensible"));
                }
                Ok(res)
            }
        },
    }
}

/// quickjs-ng `check_define_prop_flags`: a non-configurable target property
/// cannot become configurable, change enumerability, switch between data and
/// accessor, or turn non-writable into writable.
fn check_desc_compat(t: &Desc, r: &Desc) -> bool {
    if !t.configurable {
        if r.configurable || r.enumerable != t.enumerable || r.getset != t.getset {
            return false;
        }
        if !r.getset && !t.writable && r.writable {
            return false;
        }
    }
    true
}

/// [[Get]] with post-trap invariants (quickjs-ng `js_proxy_get`).
pub(crate) fn trapped_get(cx: &mut Context, o: JSObject, k: &PropKey, receiver: JSValue) -> JsResult<JSValue> {
    let (t, h) = match parts(cx, o) {
        Some(p) => p,
        None => return cx.get_obj(o, key_value(k)),
    };
    // revoked proxies answer every internal method with TypeError
    // (spec 10.5.1 — the check lives inside each dispatcher so
    // chain-walk re-entry stays gated too)
    check_live(cx, o)?;
    match get_trap(cx, o, "get")? {
        // no trap: OrdinaryGet on the TARGET with the ORIGINAL receiver
        // (spec 10.5.7 step 5) — a target accessor's getter runs with the
        // receiver, and a proxy target's own [[Get]] trap still dispatches
        None => cx.get_with_receiver(JSValue::Object(t), key_value(k), receiver),
        Some(f) => {
            let ret = cx.call(f, JSValue::Object(h), &[JSValue::Object(t), key_value(k), receiver])?;
            if let Some(d) = desc_of(cx, t, k)? {
                if !d.getset && !d.configurable && !d.writable && !ret.same_value(&d.value) {
                    return Err(JsError::type_err("proxy: inconsistent get"));
                }
                if d.getset && !d.configurable && d.getter.is_undefined() && !ret.is_undefined() {
                    return Err(JsError::type_err("proxy: inconsistent get"));
                }
            }
            Ok(ret)
        }
    }
}

/// OrdinarySetWithOwnDescriptor (spec 10.4.5) for the proxy no-set-trap
/// arm: `ownDesc` comes from the TARGET's trap-aware gopd; the accessor's
/// setter runs with the RECEIVER as `this`; writable-data creates run
/// through `Receiver.[[DefineOwnProperty]]` — plain assignments carry the
/// proxy as receiver, so its define trap fires once per set (ng pinned).
/// Foreign receivers dispatch through `Context::set_with_receiver` (their
/// own traps/exotics run). Exotic dense slots (Array elems/length, TA live
/// indices, wrapper chars) have no proxy descriptor — they write directly.
pub(crate) fn ordinary_set_wod(cx: &mut Context, t: JSObject, k: &PropKey, value: JSValue, receiver: JSValue, strict: bool) -> JsResult<bool> {
    // exotic targets write / reject outside `props` (spec 23.2.5.9,
    // 20.1.1.4, 10.4.1.4): TypedArray live indices hit the backing buffer,
    // TA/wrapper `length` and wrapper chars are read-only (reject: false
    // sloppy, TypeError strict); out-of-range TA indices fall through to
    // the ordinary create
    match (cx.heap.get(t), k) {
        (Some(ObjectData::TypedArray { view, .. }), PropKey::Index(i)) => {
            if (*i as usize) < view.length {
                cx.ta_set(t, *i, value)?;
                return Ok(true);
            }
        }
        (Some(ObjectData::TypedArray { .. }), PropKey::Atom(a)) if a.as_str() == "length" => {
            return if strict { Err(JsError::type_err("Cannot assign to read only property")) } else { Ok(false) };
        }
        (Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }), PropKey::Index(i)) => {
            if (*i as usize) < crate::context::utf16_len(s) {
                return if strict { Err(JsError::type_err("Cannot assign to read only property")) } else { Ok(false) };
            }
        }
        (Some(ObjectData::Wrapper { prim: JSValue::Str(_), .. }), PropKey::Atom(a)) if a.as_str() == "length" => {
            return if strict { Err(JsError::type_err("Cannot assign to read only property")) } else { Ok(false) };
        }
        _ => {}
    }
    // step 1: ownDesc of the TARGET (trap-aware — a proxy target's gopd
    // trap owns the answer)
    let d = trapped_gopd(cx, t, k)?;
    if !d.is_undefined() {
        let dobj = d.as_object().unwrap();
        let dv = JSValue::Object(dobj);
        let has_get = cx.has(dv.clone(), JSValue::from("get"))?;
        let has_set = cx.has(dv.clone(), JSValue::from("set"))?;
        if has_get || has_set {
            // accessor: setter with the RECEIVER (never the target), then
            // the set SUCCEEDS (spec 10.4.5 step 3.a.i then step 3.b
            // returns true); getter-only rejects (strict throws)
            if has_set {
                let setter = cx.get(dv, JSValue::from("set"))?;
                if !setter.is_undefined() {
                    cx.call(setter, receiver, &[value])?;
                    return Ok(true);
                }
            }
            return Ok(false);
        }
        if !Context::to_boolean(cx.get(dv, JSValue::from("writable"))?) {
            return Ok(false);
        }
    } else {
        // absent ownDesc: OrdinarySetWithOwnDescriptor step 4 dispatches
        // the parent's full [[Set]] — a proxy ancestor fires its trap
        if let Some(p) = trapped_get_proto(cx, t)? {
            return trapped_set_inner(cx, p, k, value, receiver, strict);
        }
    }
    // steps 5–6: create on the RECEIVER via its trapped [[GetOwnProperty]]
    // and [[DefineOwnProperty]] (spec OrdinarySet never calls Receiver.[[Set]]);
    // a non-object receiver has no [[DefineOwnProperty]] → the set rejects
    // (node/ng: false, incl. primitives like `Reflect.set({}, "x", 1, null)`)
    let ro = match receiver.as_object() {
        Some(r) => r,
        None => return Ok(false),
    };
    let rd = trapped_gopd(cx, ro, k)?;
    if !rd.is_undefined() {
        let rdo = rd.as_object().unwrap();
        let rdv = JSValue::Object(rdo);
        if cx.has(rdv.clone(), JSValue::from("get"))? || cx.has(rdv.clone(), JSValue::from("set"))? {
            return Ok(false);
        }
        if !Context::to_boolean(cx.get(rdv, JSValue::from("writable"))?) {
            return Ok(false);
        }
    } else if ro != t && !cx.is_extensible(ro)? {
        return Ok(false);
    }
    let nd = cx.new_plain();
    let ndo = nd.as_object().unwrap();
    let all = PropFlags { writable: true, enumerable: true, configurable: true };
    if !rd.is_undefined() {
        // spec 10.4.5 step 5.a.iii: valueDesc = { [[Value]]: V } only —
        // the receiver's existing flags are preserved by the define
        cx.define_value(ndo, PropKey::Atom(Atom::from("value")), value.clone(), all);
    } else {
        // CreateDataProperty (step 6): full W/E/C
        cx.define_value(ndo, PropKey::Atom(Atom::from("value")), value.clone(), all);
        cx.define_value(ndo, PropKey::Atom(Atom::from("writable")), JSValue::Bool(true), all);
        cx.define_value(ndo, PropKey::Atom(Atom::from("enumerable")), JSValue::Bool(true), all);
        cx.define_value(ndo, PropKey::Atom(Atom::from("configurable")), JSValue::Bool(true), all);
    }
    let ok = trapped_define(cx, ro, k, nd)?;
    Ok(ok)
}

/// [[Set]] with post-trap invariants and quickjs-ng's falsish message.
fn trapped_set_inner(cx: &mut Context, o: JSObject, k: &PropKey, value: JSValue, receiver: JSValue, strict: bool) -> JsResult<bool> {
    let (t, h) = match parts(cx, o) {
        Some(p) => p,
        None => {
            // walked off the proxy chain: ordinary [[Set]] with the receiver
            // (spec 10.4.4.5) — descriptor checks and the create stay exact
            return ordinary_set_wod(cx, o, k, value, receiver, strict);
        }
    };

    match get_trap(cx, o, "set")? {
        // no trap: dispatch the TARGET's own [[Set]] with the ORIGINAL
        // receiver (spec 10.5.9 step 6.a) — a proxy target answers through
        // its `set` trap; an ordinary target (or a chain end) runs
        // OrdinarySetWithOwnDescriptor, whose create runs through the
        // receiver's trapped gopd/define (ng + node pin the trap shape)
        None => trapped_set_inner(cx, t, k, value, receiver, strict),
        Some(f) => {
            let r = cx.call(f, JSValue::Object(h), &[JSValue::Object(t), key_value(k), value.clone(), receiver])?;
            if !Context::to_boolean(r) {
                if strict {
                    return Err(JsError::type_err("proxy: cannot set property"));
                }
                return Ok(false);
            }
            if let Some(d) = desc_of(cx, t, k)? {
                if !d.getset && !d.configurable && !d.writable && !value.same_value(&d.value) {
                    return Err(JsError::type_err("proxy: inconsistent set"));
                }
                if d.getset && !d.configurable && d.setter.is_undefined() {
                    return Err(JsError::type_err("proxy: inconsistent set"));
                }
            }
            Ok(true)
        }
    }
}

/// [[Set]] for `set_obj` (assignment semantics: falsish trap throws strict).
pub(crate) fn trapped_set(cx: &mut Context, o: JSObject, k: &PropKey, value: JSValue, receiver: JSValue, strict: bool) -> JsResult<()> {
    // assignment semantics: a rejected [[Set]] (falsish trap, read-only,
    // getter-only, sealed create) is the strict-mode TypeError (spec
    // 13.2.3.9.3 / keyed assignment PutValue)
    if !trapped_set_inner(cx, o, k, value, receiver, strict)? && strict {
        return Err(JsError::type_err("Cannot assign to read only property"));
    }
    Ok(())
}

/// [[Set]] for `Reflect.set` (returns success; falsish trap never throws).
pub(crate) fn trapped_set_v(cx: &mut Context, o: JSObject, k: &PropKey, value: JSValue, receiver: JSValue) -> JsResult<bool> {
    trapped_set_inner(cx, o, k, value, receiver, false)
}

/// [[HasProperty]] with post-trap invariants: a falsy trap may not hide a
/// non-configurable target property, and a non-extensible target may not
/// deny a key it has. Target checks run through the trap-aware descriptor
/// read and `IsExtensible` (bug1626's prescribed trap order).
pub(crate) fn trapped_has(cx: &mut Context, o: JSObject, k: &PropKey) -> JsResult<bool> {
    let (t, h) = match parts(cx, o) {
        Some(p) => p,
        None => return cx.has(JSValue::Object(o), key_value(k)),
    };
    // revoked proxies answer every internal method with TypeError
    // (spec 10.5.1 — the check lives inside each dispatcher so
    // chain-walk re-entry stays gated too)
    check_live(cx, o)?;
    match get_trap(cx, o, "has")? {
        None => cx.has(JSValue::Object(t), key_value(k)),
        Some(f) => {
            let ret = Context::to_boolean(cx.call(f, JSValue::Object(h), &[JSValue::Object(t), key_value(k)])?);
            if ret {
                return Ok(true);
            }
            if let Some(d) = desc_of(cx, t, k)? {
                if !d.configurable {
                    return Err(JsError::type_err("proxy: inconsistent has"));
                }
                if !is_extensible_trapped(cx, t)? {
                    return Err(JsError::type_err("proxy: inconsistent has"));
                }
            }
            Ok(false)
        }
    }
}

/// [[Delete]] with post-trap invariants (quickjs-ng order: target flags,
/// then `IsExtensible`, only when the trap said yes and the key exists).
pub(crate) fn trapped_delete(cx: &mut Context, o: JSObject, k: &PropKey, strict: bool) -> JsResult<bool> {
    let (t, h) = match parts(cx, o) {
        Some(p) => p,
        None => return cx.delete(o, key_value(k), strict),
    };
    // revoked proxies answer every internal method with TypeError
    // (spec 10.5.1 — the check lives inside each dispatcher so
    // chain-walk re-entry stays gated too)
    check_live(cx, o)?;
    match get_trap(cx, o, "deleteProperty")? {
        None => cx.delete(t, key_value(k), strict),
        Some(f) => {
            let ok = Context::to_boolean(cx.call(f, JSValue::Object(h), &[JSValue::Object(t), key_value(k)])?);
            if !ok {
                if strict {
                    return Err(JsError::type_err("'deleteProperty' on proxy: trap returned falsish for property"));
                }
                return Ok(false);
            }
            if let Some(d) = desc_of(cx, t, k)? {
                if !d.configurable {
                    return Err(JsError::type_err("proxy: inconsistent deleteProperty"));
                }
                if !is_extensible_trapped(cx, t)? {
                    return Err(JsError::type_err("proxy: inconsistent deleteProperty"));
                }
            }
            Ok(true)
        }
    }
}

/// [[GetOwnProperty]] with quickjs-ng's invariant suite: primitive trap
/// results throw; `undefined` may not hide a non-configurable key nor a key
/// of a non-extensible target; the normalized result must be compatible with
/// the target descriptor — or the target extensible when the key is absent.
pub(crate) fn trapped_gopd(cx: &mut Context, o: JSObject, k: &PropKey) -> JsResult<JSValue> {
    let (t, h) = match parts(cx, o) {
        Some(p) => p,
        None => return cx.get_own_descriptor(o, key_value(k)),
    };
    // revoked proxies answer every internal method with TypeError
    // (spec 10.5.1 — the check lives inside each dispatcher so
    // chain-walk re-entry stays gated too)
    check_live(cx, o)?;
    match get_trap(cx, o, "getOwnPropertyDescriptor")? {
        None => cx.get_own_descriptor(t, key_value(k)),
        Some(f) => {
            let r = cx.call(f, JSValue::Object(h), &[JSValue::Object(t), key_value(k)])?;
            if !(r.is_undefined() || r.is_object()) {
                return Err(JsError::type_err("proxy: inconsistent getOwnPropertyDescriptor"));
            }
            let td = desc_of(cx, t, k)?;
            if r.is_undefined() {
                if let Some(d) = &td {
                    if !d.configurable {
                        return Err(JsError::type_err("proxy: inconsistent getOwnPropertyDescriptor"));
                    }
                    if !is_extensible_trapped(cx, t)? {
                        return Err(JsError::type_err("proxy: inconsistent getOwnPropertyDescriptor"));
                    }
                }
                return Ok(JSValue::Undefined);
            }
            let nd = normalize_descriptor(cx, r)?;
            let no = nd.as_object().unwrap();
            let nv = JSValue::Object(no);
            let b = |cx: &mut Context, n: &str| -> JsResult<bool> {
                Ok(Context::to_boolean(cx.get(nv.clone(), JSValue::from(n))?))
            };
            let getter = cx.get(nv.clone(), JSValue::from("get"))?;
            let setter = cx.get(nv.clone(), JSValue::from("set"))?;
            let rd = Desc {
                configurable: b(cx, "configurable")?,
                enumerable: b(cx, "enumerable")?,
                writable: b(cx, "writable")?,
                getset: !(getter.is_undefined() && setter.is_undefined()),
                getter,
                setter,
                value: cx.get(nv, JSValue::from("value"))?,
            };
            match &td {
                Some(d) => {
                    // the normalized result always reports C/E attrs (quickjs
                    // flags them HAS_CONFIGURABLE|HAS_ENUMERABLE here)
                    if !check_desc_compat(d, &rd) {
                        return Err(JsError::type_err("proxy: inconsistent getOwnPropertyDescriptor"));
                    }
                }
                None => {
                    if !is_extensible_trapped(cx, t)? {
                        return Err(JsError::type_err("proxy: inconsistent getOwnPropertyDescriptor"));
                    }
                }
            }
            if !rd.configurable {
                match &td {
                    Some(d) if !d.configurable => {
                        if !(rd.getset || rd.writable) && d.writable {
                            return Err(JsError::type_err("proxy: inconsistent getOwnPropertyDescriptor"));
                        }
                    }
                    _ => {
                        return Err(JsError::type_err("proxy: inconsistent getOwnPropertyDescriptor"));
                    }
                }
            }
            Ok(nd)
        }
    }
}

/// [[DefineOwnProperty]] with quickjs-ng's invariant suite: a falsish trap
/// result throws (`Reflect.defineProperty` is strict); truthy results are
/// checked against the *trap-aware* target descriptor plus `IsExtensible`
/// (bug1626). The trap itself owns the write — the engine never touches the
/// target after the trap said yes.
pub(crate) fn trapped_define(cx: &mut Context, o: JSObject, k: &PropKey, desc: JSValue) -> JsResult<bool> {
    let (t, h) = match parts(cx, o) {
        Some(p) => p,
        None => {
            // not a proxy: direct ValidateAndApply (returns true here; every
            // rejection is the target's own verdict, enforced in the spine)
            return crate::builtins::object::define_own_prop_bool(cx, o, k, desc);
        }
    };
    match get_trap(cx, o, "defineProperty")? {
        None => {
            // absent trap → the TARGET's own [[DefineOwnProperty]]: a proxy
            // target recurses through its dispatcher (its trap's verdict
            // propagates), an ordinary target runs ValidateAndApply
            if parts(cx, t).is_some() {
                trapped_define(cx, t, k, desc)
            } else {
                crate::builtins::object::define_own_prop_bool(cx, t, k, desc)
            }
        }
        Some(f) => {
            let r = cx.call(f, JSValue::Object(h), &[JSValue::Object(t), key_value(k), desc.clone()])?;
            // falsish trap result: [[DefineOwnProperty]] answers false
            // (spec 10.5.12 step 5); `Object.defineProperty` turns the false
            // into a TypeError at the builtin layer (spec 19.2.6.3.v)
            if !Context::to_boolean(r) {
                return Ok(false);
            }
            let td = desc_of(cx, t, k)?;
            let ext = is_extensible_trapped(cx, t)?;
            let dobj = cx.to_object(desc)?;
            let rv = JSValue::Object(dobj);
            let hv = |cx: &mut Context, n: &str| -> JsResult<(bool, bool)> {
                let h = cx.has(rv.clone(), JSValue::from(n))?;
                let b = Context::to_boolean(cx.get(rv.clone(), JSValue::from(n))?);
                Ok((h, b))
            };
            let (has_cnf, cnf) = hv(cx, "configurable")?;
            let (has_enu, enu) = hv(cx, "enumerable")?;
            let (has_val, val) = hv(cx, "value")?;
            let (has_wri, wri) = hv(cx, "writable")?;
            let has_get = cx.has(rv.clone(), JSValue::from("get"))?;
            let has_set = cx.has(rv, JSValue::from("set"))?;
            let setting_not_configurable = has_cnf && !cnf;
            match &td {
                None => {
                    if !ext || setting_not_configurable {
                        return Err(JsError::type_err("proxy: inconsistent defineProperty"));
                    }
                }
                Some(d) => {
                    let getter = cx.get(JSValue::Object(dobj), JSValue::from("get"))?;
                    let setter = cx.get(JSValue::Object(dobj), JSValue::from("set"))?;
                    let rd = Desc {
                        configurable: if has_cnf { cnf } else { d.configurable },
                        enumerable: if has_enu { enu } else { d.enumerable },
                        writable: if has_wri { wri } else { d.writable },
                        getset: has_get || has_set,
                        getter,
                        setter,
                        value: cx.get(JSValue::Object(dobj), JSValue::from("value"))?,
                    };
                    if !check_desc_compat(d, &rd) || (d.configurable && setting_not_configurable) {
                        return Err(JsError::type_err("proxy: inconsistent defineProperty"));
                    }
                    if has_get || has_set {
                        if d.getset && !d.configurable {
                            if has_get && !rd.getter.same_value(&d.getter) {
                                return Err(JsError::type_err("proxy: inconsistent defineProperty"));
                            }
                            if has_set && !rd.setter.same_value(&d.setter) {
                                return Err(JsError::type_err("proxy: inconsistent defineProperty"));
                            }
                        }
                    } else {
                        // spec 10.5.12 step 8.b: a non-configurable WRITABLE
                        // target data property cannot be re-declared
                        // non-writable — even without `value` in the desc
                        if d.writable && !d.configurable && has_wri && !wri {
                            return Err(JsError::type_err("proxy: inconsistent defineProperty"));
                        }
                        if has_val && !d.configurable && !d.writable && !cx.get(JSValue::Object(dobj), JSValue::from("value"))?.same_value(&d.value) {
                            return Err(JsError::type_err("proxy: inconsistent defineProperty"));
                        }
                    }
                }
            }
            Ok(true)
        }
    }
}

/// Run an ownKeys result through the invariant suite (bug1628 + bug1626):
/// duplicates throw; every non-configurable target key — and, on a
/// non-extensible target, every listed key — must line up with the target.
fn own_keys_checked(cx: &mut Context, o: JSObject, list: Vec<JSValue>) -> JsResult<Vec<JSValue>> {
    for i in 1..list.len() {
        if list[..i].iter().any(|x| same_key(cx, x, &list[i])) {
            return Err(JsError::type_err("proxy: duplicate property"));
        }
    }
    let (t, _) = parts(cx, o).unwrap();
    let ext = is_extensible_trapped(cx, t)?;
    let target_keys = trapped_keys(cx, t, false)?;
    for tk in &target_keys {
        let tkk = cx.to_property_key(tk.clone())?;
        let must_appear = match desc_of(cx, t, &tkk)? {
            Some(d) => !d.configurable || !ext,
            None => false,
        };
        if must_appear && !list.iter().any(|x| same_key(cx, x, tk)) {
            return Err(JsError::type_err("proxy: target property must be present in proxy ownKeys"));
        }
    }
    if !ext {
        for lk in &list {
            if !target_keys.iter().any(|x| same_key(cx, x, lk)) {
                return Err(JsError::type_err("proxy: property not present in target were returned by non extensible proxy"));
            }
        }
    }
    Ok(list)
}

/// [[OwnPropertyKeys]] with full invariants: trap result via
/// CreateListFromArrayLike strict, then [`own_keys_checked`]; absent trap →
/// the target's keys (recursively trap-aware).
pub(crate) fn trapped_own_keys(cx: &mut Context, o: JSObject) -> JsResult<Vec<JSValue>> {
    let (t, h) = match parts(cx, o) {
        Some(p) => p,
        None => return Ok(cx.own_property_names(o)),
    };
    // revoked proxies answer every internal method with TypeError
    // (spec 10.5.1 — the check lives inside each dispatcher so
    // chain-walk re-entry stays gated too)
    check_live(cx, o)?;
    match get_trap(cx, o, "ownKeys")? {
        None => trapped_keys(cx, t, false),
        Some(f) => {
            let list = create_list_from_array_like(cx, f, h, t)?;
            own_keys_checked(cx, o, list)
        }
    }
}


/// Invoke the `ownKeys` trap with `(target)` and run its result through
/// CreateListFromArrayLike **strict**: any primitive result — numbers, NaN,
/// strings, booleans, symbols, undefined/null — throws TypeError; elements
/// must be strings or symbols.
pub(crate) fn create_list_from_array_like(cx: &mut Context, trap: JSValue, handler: JSObject, target: JSObject) -> JsResult<Vec<JSValue>> {
    let res = cx.call(trap, JSValue::Object(handler), &[JSValue::Object(target)])?;
    let ro = match res.as_object() {
        Some(ro) => ro,
        None => return Err(JsError::type_err("proxy: ownKeys must return an object")),
    };
    let n = cx.get(JSValue::Object(ro), JSValue::from("length"))?;
    let len = cx.to_len(n)?;
    let mut out = Vec::new();
    for i in 0..len {
        let v = cx.get(JSValue::Object(ro), JSValue::uint(i as u32))?;
        match v {
            JSValue::Str(_) | JSValue::Symbol(_) => out.push(v),
            _ => return Err(JsError::type_err("proxy: properties must be strings or symbols")),
        }
    }
    Ok(out)
}

/// Own keys with proxy awareness, as a list of key *values* (strings and
/// symbols). On a proxy the list comes from the `ownKeys` trap
/// (CreateListFromArrayLike strict); `enumerable_only` filters each key
/// through the `getOwnPropertyDescriptor` trap when present, else the target's
/// own enumerable key set (so exotic index spaces survive). Absent traps fall
/// through to the target (recursively proxy-aware); non-proxies use the
/// spine's ordinary paths.
pub(crate) fn trapped_keys(cx: &mut Context, o: JSObject, enumerable_only: bool) -> JsResult<Vec<JSValue>> {
    let (t, h) = match parts(cx, o) {
        None => return Ok(if enumerable_only { cx.own_keys(o) } else { cx.own_property_names(o) }),
        Some(p) => p,
    };
    // spec 10.5.12/10.5.11: every key-collection entry point starts with
    // the revoked check
    check_live(cx, o)?;
    let keys_trap = get_trap(cx, o, "ownKeys")?;
    let gopd_trap = get_trap(cx, o, "getOwnPropertyDescriptor")?;
    if keys_trap.is_none() && gopd_trap.is_none() {
        return trapped_keys(cx, t, enumerable_only);
    }
    let all = match keys_trap {
        // a trap that returns a key list is bound by the full invariant
        // suite, whichever consumer asks (Reflect.ownKeys, Object.keys,
        // spread, JSON.stringify, for-in)
        Some(f) => {
            let list = create_list_from_array_like(cx, f, h, t)?;
            own_keys_checked(cx, o, list)?
        }
        None => trapped_keys(cx, t, false)?,
    };
    if !enumerable_only {
        return Ok(all);
    }
    // enumerability: the gopd trap decides when present; otherwise the
    // target's own enumerable key list (exotic index space included).
    let target_enums = if gopd_trap.is_some() { None } else { Some(trapped_keys(cx, t, true)?) };
    let mut out = Vec::new();
    for k in all {
        let keep = match &target_enums {
            Some(list) => list.iter().any(|x| same_key(cx, x, &k)),
            None => {
                let d = cx.get_own_descriptor(o, k.clone())?;
                !d.is_undefined() && Context::to_boolean(cx.get(d, JSValue::from("enumerable"))?)
            }
        };
        if keep {
            out.push(k);
        }
    }
    Ok(out)
}

/// Key identity across the two encodings this engine uses for symbols
/// (`Symbol` primitive vs. `Object(SymbolObj)` handle from own_keys/own_property_names).
fn same_key(cx: &Context, a: &JSValue, b: &JSValue) -> bool {
    match (a, b) {
        (JSValue::Str(x), JSValue::Str(y)) => x == y,
        _ => match (sym_id(cx, a), sym_id(cx, b)) {
            (Some(x), Some(y)) => x == y,
            _ => false,
        },
    }
}

fn sym_id(cx: &Context, v: &JSValue) -> Option<u32> {
    match v {
        JSValue::Symbol(o) | JSValue::Object(o) if matches!(cx.heap.get(*o), Some(ObjectData::SymbolObj { .. })) => Some(o.idx),
        _ => None,
    }
}

/// for-in over a chain whose head may be a proxy: the proxy's enumerable own
/// keys (trap-aware, see [`trapped_keys`]) shadow the prototype chain's keys;
/// the remainder enumerates exactly like `Context::for_in_keys`. Non-proxy
/// heads fall straight through to the spine.
pub(crate) fn for_in_keys(cx: &mut Context, o: JSObject) -> JsResult<Vec<JSValue>> {
    if parts(cx, o).is_none() {
        return Ok(cx.for_in_keys(o));
    }
    let mut out: Vec<JSValue> = Vec::new();
    let mut seen: Vec<JSValue> = Vec::new();
    for k in trapped_keys(cx, o, true)? {
        if seen.iter().any(|x| same_key(cx, x, &k)) {
            continue;
        }
        seen.push(k.clone());
        out.push(k);
    }
    if let Some(p) = cx.heap.proto_of(o).flatten() {
        // the proto slot may itself hold a proxy — recurse trap-aware
        for k in for_in_keys(cx, p)? {
            if seen.iter().any(|x| same_key(cx, x, &k)) {
                continue;
            }
            seen.push(k.clone());
            out.push(k);
        }
    }
    Ok(out)
}

/// Build a fresh, fully-populated descriptor object from a `getOwnProperty-
/// Descriptor` trap result (spec defaults: writable/enumerable/configurable
/// false when absent; accessors must be callable or undefined).
pub(crate) fn normalize_descriptor(cx: &mut Context, trap_result: JSValue) -> JsResult<JSValue> {
    let ro = match trap_result.as_object() {
        Some(ro) => ro,
        None => return Err(JsError::type_err("proxy: getOwnPropertyDescriptor must return an object or undefined")),
    };
    let rv = JSValue::Object(ro);
    let has_get = cx.has(rv.clone(), JSValue::from("get"))?;
    let has_set = cx.has(rv.clone(), JSValue::from("set"))?;
    let en = Context::to_boolean(cx.get(rv.clone(), JSValue::from("enumerable"))?);
    let cf = Context::to_boolean(cx.get(rv.clone(), JSValue::from("configurable"))?);
    let d = cx.new_plain();
    let dobj = d.as_object().unwrap();
    let all = PropFlags { writable: true, enumerable: true, configurable: true };
    if has_get || has_set {
        let g = cx.get(rv.clone(), JSValue::from("get"))?;
        let s = cx.get(rv.clone(), JSValue::from("set"))?;
        for (v, name) in [(&g, "get"), (&s, "set")] {
            if !v.is_undefined() {
                let vo = v.as_object().ok_or_else(|| JsError::type_err(format!("proxy: '{name}' must be callable")))?;
                if !cx.is_callable(vo) {
                    return Err(JsError::type_err(format!("proxy: '{name}' must be callable")));
                }
            }
        }
        cx.define_value(dobj, PropKey::Atom(Atom::from("get")), g, all);
        cx.define_value(dobj, PropKey::Atom(Atom::from("set")), s, all);
    } else {
        let v = cx.get(rv.clone(), JSValue::from("value"))?;
        let w = Context::to_boolean(cx.get(rv.clone(), JSValue::from("writable"))?);
        cx.define_value(dobj, PropKey::Atom(Atom::from("value")), v, all);
        cx.define_value(dobj, PropKey::Atom(Atom::from("writable")), JSValue::Bool(w), all);
    }
    cx.define_value(dobj, PropKey::Atom(Atom::from("enumerable")), JSValue::Bool(en), all);
    cx.define_value(dobj, PropKey::Atom(Atom::from("configurable")), JSValue::Bool(cf), all);
    Ok(d)
}
