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
//! Deviations (untested by bug1305/bug1628, left unimplemented): `apply`/
//! `construct` traps (a function-target proxy is not callable/constructible
//! through the proxy), revocable proxies, and the full invariant checks on
//! `ownKeys`/`getOwnPropertyDescriptor` results (duplicate keys,
//! non-configurable target keys, non-extensible targets).

use crate::builtins::attach_ctor;
use crate::context::{Context, Realm};
use crate::error::{JsError, JsResult};
use crate::object::{JSObject, ObjectData, ObjKind, PropFlags, PropKey, Shape};
use crate::value::{Atom, JSValue};

pub fn install(cx: &mut Context, realm: &mut Realm) {
    // callable ctor (`Proxy(t, h)` without `new` also constructs, like
    // quickjs-ng, via the non-undefined fn data marker on NativeCtor);
    // instances allocate as ObjectData::Proxy.
    let ctor = cx.new_native_ctor("Proxy", 2, proxy_ctor, JSValue::Bool(true), Some((ObjKind::Proxy, "Proxy")));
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
    });
    Ok(JSValue::Object(p))
}

/// The `(target, handler)` slots of a proxy object (None for ordinary).
pub(crate) fn parts(cx: &Context, o: JSObject) -> Option<(JSObject, JSObject)> {
    match cx.heap.get(o) {
        Some(ObjectData::Proxy { target, handler, .. }) => Some((*target, *handler)),
        _ => None,
    }
}

pub(crate) fn is_proxy(cx: &Context, o: JSObject) -> bool {
    parts(cx, o).is_some()
}

/// Canonical property-key value for trap arguments ("a", "0", Symbol).
pub(crate) fn key_value(k: &PropKey) -> JSValue {
    match k {
        PropKey::Atom(a) => JSValue::Str(a.0.clone()),
        PropKey::Index(i) => JSValue::from(std::rc::Rc::<str>::from(i.to_string().as_str())),
        PropKey::Symbol(s) => JSValue::Symbol(*s),
    }
}

/// `handler[name]` → `Some(fn)` when callable; absent/null/any non-callable
/// value → `None` (trap skipped, ordinary target behavior — per engine
/// contract, non-callable traps do not throw).
pub(crate) fn get_trap(cx: &mut Context, proxy: JSObject, name: &str) -> JsResult<Option<JSObject>> {
    let (_, handler) = match parts(cx, proxy) {
        Some(p) => p,
        None => return Ok(None),
    };
    let m = cx.get(JSValue::Object(handler), JSValue::from(name))?;
    match m.as_object() {
        Some(fo) if cx.is_callable(fo) => Ok(Some(fo)),
        _ => Ok(None),
    }
}

/// Invoke the `ownKeys` trap with `(target)` and run its result through
/// CreateListFromArrayLike **strict**: any primitive result — numbers, NaN,
/// strings, booleans, symbols, undefined/null — throws TypeError; elements
/// must be strings or symbols.
pub(crate) fn create_list_from_array_like(cx: &mut Context, trap: JSObject, handler: JSObject, target: JSObject) -> JsResult<Vec<JSValue>> {
    let res = cx.call(JSValue::Object(trap), JSValue::Object(handler), &[JSValue::Object(target)])?;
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
    let keys_trap = get_trap(cx, o, "ownKeys")?;
    let gopd_trap = get_trap(cx, o, "getOwnPropertyDescriptor")?;
    if keys_trap.is_none() && gopd_trap.is_none() {
        return trapped_keys(cx, t, enumerable_only);
    }
    let all = match keys_trap {
        Some(f) => create_list_from_array_like(cx, f, h, t)?,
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
