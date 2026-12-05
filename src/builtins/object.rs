//! `Object`: constructor (callable + constructible), statics, `Object.prototype`,
//! and the `__proto__` accessor pair.
//!
//! Descriptor redefinition enforces the ES non-configurable invariants
//! (no configurable→true flips, no value change on non-writable data
//! properties, no accessor kind change) and rejects adds on sealed/frozen
//! receivers; application always goes through `Context::define`.

use crate::builtins::{attach_ctor, def_getter, def_method};
use crate::context::{shape_of, Context, Realm};
use crate::error::{JsError, JsResult};
use crate::object::*;
use crate::value::{Atom, JSValue};
use std::rc::Rc;

/// Install `Object` on the global + realm registry and fill `Object.prototype`.
pub fn install(cx: &mut Context, realm: &mut Realm) {
    let proto = realm.object_proto;
    let ctor = make_ctor(cx, realm);
    let ctor_obj = ctor.as_object().unwrap();

    cx.define_value(proto, pk("constructor"), ctor.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    def_method(cx, proto, "hasOwnProperty", 1, has_own_property);
    def_method(cx, proto, "isPrototypeOf", 1, is_prototype_of);
    def_method(cx, proto, "propertyIsEnumerable", 1, property_is_enumerable);
    def_method(cx, proto, "toString", 0, to_string);
    // spec B.2.1: %Object.prototype%.toLocaleString dispatches dynamically —
    // ToObject(this).toString() (`[1,2].toLocaleString()` ⇒ "1,2";
    // call(undefined/null) ⇒ TypeError)
    def_method(cx, proto, "toLocaleString", 0, to_locale_string);
    def_method(cx, proto, "valueOf", 0, value_of);
    // spec 20.1.3.5: __proto__ is non-enumerable
    def_getter(cx, proto, "__proto__", proto_getter, Some(proto_setter));

    def_method(cx, ctor_obj, "getPrototypeOf", 1, get_prototype_of);
    def_method(cx, ctor_obj, "setPrototypeOf", 2, set_prototype_of);
    def_method(cx, ctor_obj, "keys", 1, keys);
    def_method(cx, ctor_obj, "values", 1, values);
    def_method(cx, ctor_obj, "entries", 1, entries);
    def_method(cx, ctor_obj, "getOwnPropertyNames", 1, get_own_property_names);
    def_method(cx, ctor_obj, "getOwnPropertyDescriptors", 1, get_own_property_descriptors);
    def_method(cx, ctor_obj, "getOwnPropertySymbols", 1, get_own_property_symbols);
    def_method(cx, ctor_obj, "getOwnPropertyDescriptor", 2, get_own_property_descriptor);
    def_method(cx, ctor_obj, "defineProperty", 3, define_property);
    def_method(cx, ctor_obj, "defineProperties", 2, define_properties);
    def_method(cx, ctor_obj, "create", 2, create);
    def_method(cx, ctor_obj, "freeze", 1, freeze);
    def_method(cx, ctor_obj, "seal", 1, seal);
    def_method(cx, ctor_obj, "preventExtensions", 1, prevent_extensions);
    def_method(cx, ctor_obj, "isFrozen", 1, is_frozen);
    def_method(cx, ctor_obj, "isSealed", 1, is_sealed);
    def_method(cx, ctor_obj, "isExtensible", 1, is_extensible);
    def_method(cx, ctor_obj, "fromEntries", 1, from_entries);
    def_method(cx, ctor_obj, "hasOwn", 2, has_own);
    def_method(cx, ctor_obj, "is", 2, is_);
    def_method(cx, ctor_obj, "assign", 2, assign);

    attach_ctor(cx, realm, "Object", ctor);
}

// ——— constructor ———

/// `Object` is a plain (non-class) function: callable *and* constructible, so
/// it uses `FnFlavor::Native` — `Context::construct` routes non-ctor flavors
/// through the generic path and keeps our return value.
fn make_ctor(cx: &mut Context, realm: &Realm) -> JSValue {
    let name_a = cx.intern("Object");
    let f = cx.heap.alloc(ObjectData::Function {
        shape: Shape::new(ObjKind::Function, Atom::from("Function")),
        proto: Some(realm.function_proto),
        props: PropMap::new(),
        func: FnData {
            flavor: FnFlavor::Native { call: object_call, name: name_a.clone(), length: 1 },
            env: None,
            proto_obj: Some(realm.object_proto),
            home: None,
            length: 1,
            name: Some(name_a.clone()),
            class_ctor: false,
            fields: Rc::new(Vec::new()),
            arrow_this: None,
            arrow_nt: None,
            src: None,
        },
    });
    cx.define_value(f, pk("prototype"), JSValue::Object(realm.object_proto), PropFlags { writable: true, enumerable: false, configurable: false });
    cx.define_value(f, pk("name"), JSValue::from("Object"), PropFlags { writable: false, enumerable: false, configurable: true });
    cx.define_value(f, pk("length"), JSValue::int(1), PropFlags { writable: false, enumerable: false, configurable: true });
    JSValue::Object(f)
}

/// `Object(v)`: identity for objects, fresh object for `undefined`/`null`, else ToObject.
fn object_call(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    match args.first() {
        None | Some(JSValue::Undefined) | Some(JSValue::Null) => Ok(cx.new_plain()),
        Some(v @ JSValue::Object(_)) => Ok(v.clone()),
        Some(v) => Ok(JSValue::Object(cx.to_object(v.clone())?)),
    }
}

// ——— small helpers ———

fn pk(s: &str) -> PropKey {
    PropKey::Atom(Atom::from(s))
}

fn arg<'a>(args: &'a [JSValue], i: usize) -> JSValue {
    args.get(i).cloned().unwrap_or(JSValue::Undefined)
}

fn receiver_obj(cx: &mut Context, this: JSValue) -> JsResult<JSObject> {
    if this.is_nullish() {
        return Err(JsError::type_err("Cannot convert undefined or null to object"));
    }
    cx.to_object(this)
}

fn arg_obj(cx: &mut Context, v: JSValue) -> JsResult<JSObject> {
    if v.is_nullish() {
        return Err(JsError::type_err("Cannot convert undefined or null to object"));
    }
    cx.to_object(v)
}

/// Own *string* keys in ES order (integer indices ascending, then the rest in
/// insertion order), as string values. `keys`/`values`/`entries`/
/// `getOwnPropertyNames` all exclude symbols, which travel separately via
/// `own_props`. Proxy-aware: trap results propagate errors (and the trap
/// list itself); ordinary objects keep the spine's exact behavior.
fn own_key_values(cx: &mut Context, o: JSObject, enumerable_only: bool) -> JsResult<Vec<JSValue>> {
    if crate::builtins::proxy::is_proxy(cx, o) {
        let raw = cx.own_keys_trap(o, enumerable_only)?;
        let mut ints: Vec<(u32, JSValue)> = Vec::new();
        let mut strs: Vec<JSValue> = Vec::new();
        for k in raw {
            match k {
                JSValue::Str(s) => match canonical_index(&s) {
                    Some(i) => ints.push((i, JSValue::Str(s))),
                    None => strs.push(JSValue::Str(s)),
                },
                // symbols are excluded here (getOwnPropertySymbols covers them)
                _ => {}
            }
        }
        ints.sort_unstable_by_key(|(i, _)| *i);
        let mut out = Vec::with_capacity(ints.len() + strs.len());
        out.extend(ints.into_iter().map(|(_, v)| v));
        out.extend(strs);
        return Ok(out);
    }
    let raw = if enumerable_only { cx.own_keys(o) } else { cx.own_property_names(o) };
    let mut ints: Vec<(u32, JSValue)> = Vec::new();
    let mut strs: Vec<JSValue> = Vec::new();
    for k in raw {
        match k {
            JSValue::Str(s) => match canonical_index(&s) {
                Some(i) => ints.push((i, JSValue::Str(s))),
                None => strs.push(JSValue::Str(s)),
            },
            _ => {}
        }
    }
    ints.sort_unstable_by_key(|(i, _)| *i);
    let mut out = Vec::with_capacity(ints.len() + strs.len());
    out.extend(ints.into_iter().map(|(_, v)| v));
    out.extend(strs);
    Ok(out)
}

/// `hasOwnProperty` / `Object.hasOwn`: spec routes through
/// `[[GetOwnProperty]]` (10.4.6 / 20.1.2.7) — the gopd spine owns the
/// answer, so proxies consult their trap (and invariant suite) and a hole
/// reports absent.
fn has_own_spine(cx: &mut Context, o: JSObject, k: &PropKey) -> JsResult<bool> {
    if crate::builtins::proxy::is_proxy(cx, o) {
        return Ok(!cx.get_own_descriptor(o, crate::builtins::proxy::key_value(k))?.is_undefined());
    }
    Ok(has_own_key(cx, o, k))
}

/// Own-slot existence incl. exotic index spaces (dense arrays, string and
/// typed-array wrappers) which live outside `props`. Ordinary objects only —
/// proxies must go through `has_own_spine`.
fn has_own_key(cx: &Context, o: JSObject, k: &PropKey) -> bool {
    if cx.heap.own_prop(o, k).is_some() {
        return true;
    }
    match (cx.heap.get(o), k) {
        (Some(ObjectData::Array { data, .. }), PropKey::Index(i)) => {
            let i = *i as usize;
            i < data.length as usize && !data.is_hole(i)
        }
        (Some(ObjectData::Array { data, .. }), PropKey::Atom(a)) if a.as_str() == "length" => true,
        (Some(ObjectData::TypedArray { view, .. }), PropKey::Index(i)) => (*i as usize) < view.length,
        (Some(ObjectData::TypedArray { view, .. }), PropKey::Atom(a)) if a.as_str() == "length" => true,
        (Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }), PropKey::Index(i)) => (*i as usize) < crate::context::utf16_len(s),
        (Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }), PropKey::Atom(a)) if a.as_str() == "length" => true,
        _ => false,
    }
}

fn bool_v(b: bool) -> JSValue {
    JSValue::from(b)
}

/// Snapshot of own slots (keys + cloned props) so callers can mutate the heap.
fn own_props(cx: &Context, o: JSObject) -> Vec<(PropKey, Prop)> {
    let props = match cx.heap.get(o) {
        Some(ObjectData::Ordinary { props, .. })
        | Some(ObjectData::Array { props, .. })
        | Some(ObjectData::Function { props, .. })
        | Some(ObjectData::Error { props, .. })
        | Some(ObjectData::Wrapper { props, .. })
        | Some(ObjectData::Date { props, .. })
        | Some(ObjectData::RegExp { props, .. })
        | Some(ObjectData::Map { props, .. })
        | Some(ObjectData::Set { props, .. })
        | Some(ObjectData::Weak { props, .. })
        | Some(ObjectData::ArrayBuffer { props, .. })
        | Some(ObjectData::TypedArray { props, .. })
        | Some(ObjectData::DataView { props, .. })
        | Some(ObjectData::Promise { props, .. }) => props,
        _ => return Vec::new(),
    };
    props.iter().map(|(k, p)| (k, p.clone())).collect()
}

fn set_proto_raw(cx: &mut Context, o: JSObject, p: Option<JSObject>) -> JsResult<()> {
    match cx.heap.get_mut(o) {
        Some(ObjectData::Ordinary { proto, .. })
        | Some(ObjectData::Array { proto, .. })
        | Some(ObjectData::Function { proto, .. })
        | Some(ObjectData::Error { proto, .. })
        | Some(ObjectData::Wrapper { proto, .. })
        | Some(ObjectData::Date { proto, .. })
        | Some(ObjectData::RegExp { proto, .. })
        | Some(ObjectData::Map { proto, .. })
        | Some(ObjectData::Set { proto, .. })
        | Some(ObjectData::Weak { proto, .. })
        | Some(ObjectData::ArrayBuffer { proto, .. })
        | Some(ObjectData::TypedArray { proto, .. })
        | Some(ObjectData::DataView { proto, .. })
        | Some(ObjectData::Promise { proto, .. }) => {
            *proto = p;
            Ok(())
        }
        Some(ObjectData::Proxy { .. }) => Err(JsError::type_err("Cannot set prototype of a proxy")),
        Some(ObjectData::SymbolObj { .. }) => Err(JsError::type_err("Cannot set prototype of a symbol")),
        Some(ObjectData::Dead) | None => Err(JsError::type_err("dead object")),
    }
}

/// OrdinarySetPrototypeOf: primitives are a silent no-op, non-extensible
/// receivers and cycles throw, `null`/`undefined` clear the link.
fn set_proto_checked(cx: &mut Context, o: JSObject, p: JSValue) -> JsResult<JSValue> {
    let po = match p {
        JSValue::Object(o) => Some(o),
        JSValue::Null | JSValue::Undefined => None,
        _ => return Ok(JSValue::Object(o)),
    };
    // a Proxy's `setPrototypeOf` trap owns the write (spec 10.5.10); strict
    // context: a falsy trap result is a TypeError
    if crate::builtins::proxy::is_proxy(cx, o) {
        let ok = crate::builtins::proxy::trapped_set_proto(cx, o, po)?;
        if !ok {
            return Err(JsError::type_err("#<Object>.setPrototypeOf on proxy refused"));
        }
        return Ok(JSValue::Object(o));
    }
    let non_ext = shape_of(cx.heap.get(o).ok_or_else(|| JsError::type_err("Cannot convert undefined or null to object"))?).map_or(false, |s| s.sealed || s.frozen);
    if non_ext {
        return Err(JsError::type_err("#<Object>.setPrototypeOf: object non-extensible"));
    }
    // spec 9.4.7 Immutable Prototype Exotic Object (%Object.prototype%):
    // [[SetPrototypeOf]] accepts ONLY SameValue(V, current) — everything
    // else throws through Object.setPrototypeOf / returns false through
    // Reflect.setPrototypeOf
    if o.idx == cx.realm().object_proto.idx && o.gen == cx.realm().object_proto.gen {
        let same = match (po, cx.heap.proto_of(o).flatten()) {
            (None, None) => true,
            (Some(a), Some(b)) => a.idx == b.idx && a.gen == b.gen,
            _ => false,
        };
        if !same {
            return Err(JsError::type_err("#<Object>.setPrototypeOf: immutable prototype"));
        }
        return Ok(JSValue::Object(o));
    }
    if let Some(start) = po {
        let mut cur = Some(start);
        while let Some(c) = cur {
            if c == o {
                return Err(JsError::type_err("#<Object>.setPrototypeOf: cyclic prototype"));
            }
            cur = cx.heap.proto_of(c).flatten();
        }
    }
    set_proto_raw(cx, o, po)?;
    Ok(JSValue::Object(o))
}

/// Shared body of `Object.defineProperty`; also used by `defineProperties`,
/// `create`, `freeze`-style rewrites and `Function.prototype.bind`. Descriptor
/// objects come from `Context::get_own_descriptor` (one spine for ordinary,
/// exotic and proxy slots).
fn define_from_descriptor(cx: &mut Context, o: JSObject, key: PropKey, desc: JSValue) -> JsResult<JSValue> {
    if !define_own_prop_bool(cx, o, &key, desc)? {
        let sealed = shape_of(cx.heap.get(o).ok_or_else(|| JsError::type_err("Cannot convert undefined or null to object"))?).map_or(false, |s| s.sealed || s.frozen);
        if sealed {
            return Err(JsError::type_err(format!("Cannot define property {}, object is not extensible", key.display())));
        }
        return Err(JsError::type_err(format!("Cannot redefine property: {}", key.display())));
    }
    Ok(JSValue::Object(o))
}

/// `[[DefineOwnProperty]]` / ValidateAndApplyPropertyDescriptor (spec
/// 10.1.6.3): spec `throw` cases (bad descriptor kinds, non-callable
/// accessors, invalid array length) are `Err`; every other rejection
/// (non-configurable conflicts, sealed create, exotic read-only slots)
/// answers `Ok(false)` so `Reflect` can report it without a TypeError and
/// proxy chains propagate the verdict.
pub(crate) fn define_own_prop_bool(cx: &mut Context, o: JSObject, key: &PropKey, desc: JSValue) -> JsResult<bool> {
    if !desc.is_object() {
        return Err(JsError::type_err("Property description must be an object"));
    }
    let dobj = desc.as_object().unwrap();
    let has = |cx: &mut Context, n: &str| -> JsResult<bool> { cx.has(JSValue::Object(dobj), JSValue::from(n)) };

    let has_value = has(cx, "value")?;
    let has_writable = has(cx, "writable")?;
    let has_get = has(cx, "get")?;
    let has_set = has(cx, "set")?;
    let has_enum = has(cx, "enumerable")?;
    let has_config = has(cx, "configurable")?;

    let enumerable = has_enum && Context::to_boolean(cx.get(JSValue::Object(dobj), JSValue::from("enumerable"))?);
    let configurable = has_config && Context::to_boolean(cx.get(JSValue::Object(dobj), JSValue::from("configurable"))?);

    // exotic `length` of dense arrays / typed arrays / string wrappers
    let array_len = match cx.heap.get(o) {
        Some(ObjectData::Array { data, .. }) => Some((key.clone(), data.length, data.elems.len())),
        _ => None,
    };
    let ta_len = match cx.heap.get(o) {
        Some(ObjectData::TypedArray { .. }) | Some(ObjectData::Wrapper { prim: JSValue::Str(_), .. }) => Some(key.clone()),
        _ => None,
    };

    let _ = ta_len;

    // exotic writes / read-only refusals (spec 23.2.5.9, 21.1.5.2,
    // 10.4.1.4): TypedArray live indices write the backing buffer; TA
    // out-of-range indices answer true without storing (the exotic object
    // never gains a "can't" expando, node/ng pinned); other TA keys and
    // string-wrapper out-of-range keys are ordinary defines. String-wrapper
    // chars/`length` are read-only ⇒ reject (ng: TypeError)
    match cx.heap.get(o) {
        Some(ObjectData::TypedArray { view, .. }) => match key {
            PropKey::Index(i) if (*i as usize) < view.length => {
                let v = if has_value { cx.get(JSValue::Object(dobj), JSValue::from("value"))? } else { JSValue::Undefined };
                cx.ta_set(o, *i, v)?;
                return Ok(true);
            }
            PropKey::Index(_) => return Ok(true),
            PropKey::Atom(a) if a.as_str() == "length" => return Ok(true),
            _ => {}
        },
        Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }) => match key {
            PropKey::Index(i) if (*i as usize) < crate::context::utf16_len(s) => return Ok(false),
            PropKey::Atom(a) if a.as_str() == "length" => return Ok(false),
            _ => {}
        },
        _ => {}
    }

    // `existing` comes from `props`, else the exotic index/length spaces
    // (spec 10.4.1.4 / 10.4.5.2 / 20.1.1.4): a present dense index is a
    // writable-enumerable-configurable data slot, the array `length` is
    // writable non-enumerable non-configurable (ng pinned)
    let existing = match cx.heap.own_prop(o, key).cloned() {
        Some(p) => Some(p),
        None => match (cx.heap.get(o), key) {
            (Some(ObjectData::Array { data, .. }), PropKey::Index(i)) => {
                let i = *i as usize;
                if i < data.length as usize && !data.is_hole(i) {
                    Some(Prop::data(data.elems.get(i).cloned().unwrap_or(JSValue::Undefined), PropFlags { writable: true, enumerable: true, configurable: true }))
                } else {
                    None
                }
            }
            (Some(ObjectData::Array { data, .. }), PropKey::Atom(a)) if a.as_str() == "length" => {
                Some(Prop::data(JSValue::uint(data.length), PropFlags { writable: true, enumerable: false, configurable: false }))
            }
            _ => None,
        },
    };
    let is_new = existing.is_none();
    if is_new {
        let sealed = shape_of(cx.heap.get(o).ok_or_else(|| JsError::type_err("Cannot convert undefined or null to object"))?).map_or(false, |s| s.sealed || s.frozen);
        if sealed {
            return Ok(false);
        }
    }

    // spec 10.1.6.3: attributes ABSENT from the descriptor keep the current
    // slot's flags (validate step 5/6); they default false only for a NEW
    // property (step 4)
    let cur_flags = existing.as_ref().map(|p| p.flags());
    let desc_wri = has_writable && Context::to_boolean(cx.get(JSValue::Object(dobj), JSValue::from("writable"))?);
    let new_flags = PropFlags {
        writable: match cur_flags {
            Some(f) if !has_writable => f.writable,
            _ => desc_wri,
        },
        enumerable: match cur_flags {
            Some(f) if !has_enum => f.enumerable,
            _ => enumerable,
        },
        configurable: match cur_flags {
            Some(f) if !has_config => f.configurable,
            _ => configurable,
        },
    };

    let new_prop = if has_get || has_set {
        if has_value || has_writable {
            return Err(JsError::type_err("Invalid property descriptor. Cannot both specify accessors and a value or writable attribute"));
        }
        let mut g = cx.get(JSValue::Object(dobj), JSValue::from("get"))?;
        let mut s = cx.get(JSValue::Object(dobj), JSValue::from("set"))?;
        if !g.is_undefined() && !g.is_null() {
            let go = g.as_object().ok_or_else(|| JsError::type_err("Getter must be a function"))?;
            if !cx.is_callable(go) {
                return Err(JsError::type_err("Getter must be a function"));
            }
        } else {
            g = JSValue::Undefined;
        }
        if !s.is_undefined() && !s.is_null() {
            let so = s.as_object().ok_or_else(|| JsError::type_err("Setter must be a function"))?;
            if !cx.is_callable(so) {
                return Err(JsError::type_err("Setter must be a function"));
            }
        } else {
            s = JSValue::Undefined;
        }
        // data → accessor switch is legal iff the existing slot is
        // configurable (bug1296's bound-function `prototype`); a
        // non-configurable slot may only keep the same getter/setter
        match &existing {
            Some(Prop::Accessor { get: eg, set: es, flags }) => {
                if !flags.configurable {
                    if configurable {
                        return Ok(false);
                    }
                    if !same_fn(cx, eg, &g) || !same_fn(cx, es, &s) {
                        return Ok(false);
                    }
                }
            }
            Some(Prop::Data { flags, .. }) => {
                if !flags.configurable {
                    return Ok(false);
                }
            }
            None => {}
        }
        Prop::accessor(g, s, PropFlags { writable: false, enumerable: new_flags.enumerable, configurable: new_flags.configurable })
    } else {
        let value = if has_value { cx.get(JSValue::Object(dobj), JSValue::from("value"))? } else { existing.as_ref().and_then(|p| match p { Prop::Data { value, .. } => Some(value.clone()), _ => None }).unwrap_or(JSValue::Undefined) };
        // dense `length` keeps its numeric domain (spec 10.4.1.7): the
        // stored value is the canonical index number (ToNumber + range check)
        let mut value = value;
        if let PropKey::Atom(a) = key {
            if a.as_str() == "length" && array_len.is_some() {
                let n = cx.to_number(value.clone())?;
                let t = crate::number::to_integer(n);
                if !n.is_finite() || t < 0.0 || t > 4294967295.0 {
                    return Err(JsError::range_err("Invalid array length"));
                }
                value = JSValue::uint(t as u32);
            }
        }
        if let Some(Prop::Data { value: ev, flags }) = &existing {
            if !flags.configurable {
                if configurable {
                    return Ok(false);
                }
                if new_flags.enumerable != flags.enumerable {
                    return Ok(false);
                }
                if !flags.writable {
                    if new_flags.writable {
                        return Ok(false);
                    }
                    if has_value && !cx.get(JSValue::Object(dobj), JSValue::from("value"))?.same_value(ev) {
                        return Ok(false);
                    }
                }
            }
        } else if let Some(Prop::Accessor { get, set, flags }) = &existing {
            // descriptor with ONLY flags (no value/writable/get/set): spec
            // step 4.c preserves the slot KIND — the accessor survives with
            // updated attributes (enumerable may flip; configurable may not
            // be raised from false).
            if !has_value && !has_writable {
                // non-configurable accessor (spec step 5.b.iii): configurable
                // may not be raised, enumerable may not change
                if !flags.configurable {
                    if new_flags.configurable {
                        return Ok(false);
                    }
                    if has_enum && new_flags.enumerable != flags.enumerable {
                        return Ok(false);
                    }
                }
                let g = get.clone();
                let st = set.clone();
                cx.define(o, key.clone(), Prop::accessor(g, st, new_flags));
                return Ok(true);
            }
            if !flags.configurable {
                return Ok(false);
            }
        }
        Prop::data(value, new_flags)
    };

    cx.define(o, key.clone(), new_prop);
    Ok(true)
}

fn same_fn(_cx: &Context, a: &JSValue, b: &JSValue) -> bool {
    match (a, b) {
        (JSValue::Object(x), JSValue::Object(y)) => x == y,
        (x, y) => x.same_value(y),
    }
}

// ——— Object.prototype ———

fn has_own_property(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = receiver_obj(cx, this)?;
    let k = cx.to_property_key(arg(args, 0))?;
    Ok(bool_v(has_own_spine(cx, o, &k)?))
}

fn is_prototype_of(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let v = arg(args, 0);
    let Some(mut target) = v.as_object() else { return Ok(bool_v(false)) };
    let this_o = match this.as_object() {
        Some(o) => o,
        None => return Ok(bool_v(false)),
    };
    while let Some(p) = cx.heap.proto_of(target).flatten() {
        if p == this_o {
            return Ok(bool_v(true));
        }
        target = p;
    }
    Ok(bool_v(false))
}

fn property_is_enumerable(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = receiver_obj(cx, this)?;
    let k = cx.to_property_key(arg(args, 0))?;
    // a proxy's enumerability is owned by its [[GetOwnProperty]] trap (and
    // its target's exotic spaces) — route through the trap-aware gopd
    if crate::builtins::proxy::is_proxy(cx, o) {
        let d = cx.get_own_descriptor(o, crate::builtins::proxy::key_value(&k))?;
        return Ok(bool_v(!d.is_undefined() && Context::to_boolean(cx.get(d, JSValue::from("enumerable"))?)));
    }
    if let Some(p) = cx.heap.own_prop(o, &k) {
        return Ok(bool_v(p.flags().enumerable));
    }
    // exotic index/length spaces
    match (cx.heap.get(o), &k) {
        (Some(ObjectData::Array { data, props, .. }), PropKey::Index(i)) => {
            let i = *i as usize;
            // a props-held index (custom flags) decides; else dense W/E/C
            if let Some(p) = props.get(&k) {
                return Ok(bool_v(p.flags().enumerable));
            }
            Ok(bool_v(i < data.length as usize && !data.is_hole(i)))
        }
        (Some(ObjectData::Array { .. }), PropKey::Atom(a)) if a.as_str() == "length" => Ok(bool_v(false)),
        (Some(ObjectData::TypedArray { view, .. }), PropKey::Index(i)) => Ok(bool_v((*i as usize) < view.length)),
        (Some(ObjectData::TypedArray { .. }), PropKey::Atom(a)) if a.as_str() == "length" => Ok(bool_v(false)),
        (Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }), PropKey::Index(i)) => Ok(bool_v((*i as usize) < crate::context::utf16_len(s))),
        (Some(ObjectData::Wrapper { prim: JSValue::Str(_), .. }), PropKey::Atom(a)) if a.as_str() == "length" => Ok(bool_v(false)),
        _ => Ok(bool_v(false)),
    }
}

fn to_string(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let tag = match &this {
        JSValue::Undefined => "Undefined".to_string(),
        JSValue::Null => "Null".to_string(),
        JSValue::Str(_) => "String".to_string(),
        JSValue::Number(_) => "Number".to_string(),
        JSValue::Bool(_) => "Boolean".to_string(),
        JSValue::Symbol(_) => "Symbol".to_string(),
        JSValue::Object(o) => {
            let wk = cx.realm().wks.to_string_tag.clone();
            let t = cx.get(JSValue::Object(*o), wk)?;
            match t {
                JSValue::Str(s) => s.as_ref().to_string(),
                _ => internal_class(cx, *o),
            }
        }
    };
    Ok(JSValue::from(format!("[object {tag}]").as_str()))
}

/// spec B.2.1 `Object.prototype.toLocaleString`: undefined/null TypeError,
/// then `Invoke(this, "toString")` — the dispatch is *dynamic* (a
/// `Boolean.prototype.toString` override must see the receiver; node and
/// quickjs-ng pass primitive receivers **unboxed**).
fn to_locale_string(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // the ToObject coercion is observable only as the undefined/null gate
    arg_obj(cx, this.clone())?;
    let f = cx.get(this.clone(), JSValue::from("toString"))?;
    cx.call(f, this, &[])
}

/// Internal class slot: `ObjKind` wins over the mutable `shape.class`
/// (all error kinds are `[[ErrorData]]`, typed arrays report their element type).
fn internal_class(cx: &Context, o: JSObject) -> String {
    match cx.heap.get(o) {
        Some(ObjectData::Function { .. }) => "Function".into(),
        Some(ObjectData::Array { .. }) => "Array".into(),
        Some(ObjectData::Error { .. }) => "Error".into(),
        Some(ObjectData::Wrapper { prim, .. }) => match prim {
            JSValue::Str(_) => "String".into(),
            JSValue::Number(_) => "Number".into(),
            JSValue::Bool(_) => "Boolean".into(),
            JSValue::Symbol(_) => "Symbol".into(),
            _ => "Object".into(),
        },
        Some(ObjectData::SymbolObj { .. }) => "Symbol".into(),
        Some(ObjectData::Date { .. }) => "Date".into(),
        Some(ObjectData::RegExp { .. }) => "RegExp".into(),
        Some(ObjectData::Map { .. }) => "Map".into(),
        Some(ObjectData::Set { .. }) => "Set".into(),
        Some(ObjectData::Weak { shape, .. }) => shape.class.as_str().to_string(),
        Some(ObjectData::ArrayBuffer { .. }) => "ArrayBuffer".into(),
        Some(ObjectData::DataView { .. }) => "DataView".into(),
        Some(ObjectData::TypedArray { view, .. }) => view.elem.name().to_string(),
        Some(ObjectData::Promise { .. }) => "Promise".into(),
        Some(ObjectData::Proxy { target, .. }) => internal_class(cx, *target),
        Some(ObjectData::Ordinary { shape, .. }) => match shape.kind {
            ObjKind::Global => "Object".into(),
            ObjKind::Arguments => "Arguments".into(),
            ObjKind::Namespace => "Module".into(),
            _ => shape.class.as_str().to_string(),
        },
        Some(ObjectData::Dead) | None => "Object".into(),
    }
}

fn value_of(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = receiver_obj(cx, this)?;
    Ok(match cx.heap.get(o) {
        Some(ObjectData::Wrapper { prim, .. }) => prim.clone(),
        Some(ObjectData::SymbolObj { .. }) => return Err(JsError::type_err("Cannot convert a Symbol value to an object")),
        _ => JSValue::Object(o),
    })
}

fn proto_getter(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = receiver_obj(cx, this)?;
    Ok(match cx.heap.proto_of(o).flatten() {
        Some(p) => JSValue::Object(p),
        None => JSValue::Null,
    })
}

fn proto_setter(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // assignment through a boxed primitive receiver is a no-op
    let JSValue::Object(o) = this else {
        if this.is_nullish() {
            return Err(JsError::type_err("__proto__ assignment of null or undefined"));
        }
        return Ok(JSValue::Undefined);
    };
    set_proto_checked(cx, o, arg(args, 0))
}

// ——— Object statics ———

fn get_prototype_of(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = arg_obj(cx, arg(args, 0))?;
    // a Proxy's `getPrototypeOf` trap owns the answer (spec 10.5.4)
    let p = crate::builtins::proxy::trapped_get_proto(cx, o)?;
    Ok(match p {
        Some(p) => JSValue::Object(p),
        None => JSValue::Null,
    })
}

fn set_prototype_of(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let v = arg(args, 0);
    if !v.is_object() {
        return Ok(v);
    }
    let o = v.as_object().unwrap();
    set_proto_checked(cx, o, arg(args, 1))
}

fn keys(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = arg_obj(cx, arg(args, 0))?;
    let ks = own_key_values(cx, o, true)?;
    Ok(cx.new_array_of(ks))
}

fn values(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = arg_obj(cx, arg(args, 0))?;
    let ks = own_key_values(cx, o, true)?;
    let mut out = Vec::with_capacity(ks.len());
    for k in ks {
        out.push(own_value(cx, o, &k)?);
    }
    Ok(cx.new_array_of(out))
}

fn entries(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = arg_obj(cx, arg(args, 0))?;
    let ks = own_key_values(cx, o, true)?;
    let mut out = Vec::with_capacity(ks.len());
    for k in ks {
        let v = own_value(cx, o, &k)?;
        out.push(cx.new_array_of(vec![k, v]));
    }
    Ok(cx.new_array_of(out))
}

fn get_own_property_names(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = arg_obj(cx, arg(args, 0))?;
    let mut ks = own_key_values(cx, o, false)?;
    // exotic `length` lives outside `props`; expose it per ES ordering: after
    // the integer indices, before the remaining string keys. A proxy's exotic
    // space lives behind the target.
    let eo = crate::builtins::proxy::parts(cx, o).map_or(o, |(t, _)| t);
    let exotic_len = matches!(
        cx.heap.get(eo),
        Some(ObjectData::Array { .. })
            | Some(ObjectData::TypedArray { .. })
            | Some(ObjectData::Wrapper { prim: JSValue::Str(_), .. })
    );
    if exotic_len && !ks.iter().any(|k| matches!(k, JSValue::Str(s) if &**s == "length")) {
        let at = ks.iter().position(|k| !matches!(k, JSValue::Str(s) if crate::object::canonical_index(&**s).is_some()));
        match at {
            Some(i) => ks.insert(i, JSValue::from("length")),
            None => ks.push(JSValue::from("length")),
        }
    }
    Ok(cx.new_array_of(ks))
}

fn get_own_property_symbols(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = arg_obj(cx, arg(args, 0))?;
    // Proxy: the ownKeys trap fires even for symbol queries (CLFAL strict).
    // Symbol keys travel as either JSValue::Symbol or Object(SymbolObj)
    // depending on the producing path; normalize to the Symbol variant.
    let out = cx
        .own_keys_trap(o, false)?
        .into_iter()
        .filter_map(|k| match k {
            JSValue::Symbol(s) => Some(JSValue::Symbol(s)),
            JSValue::Object(so) if matches!(cx.heap.get(so), Some(ObjectData::SymbolObj { .. })) => Some(JSValue::Symbol(so)),
            _ => None,
        })
        .collect();
    Ok(cx.new_array_of(out))
}

fn get_own_property_descriptor(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = arg_obj(cx, arg(args, 0))?;
    // one spine: `Context::get_own_descriptor` handles proxies (trap +
    // invariants), heap slots, exotic index/length (Array, String wrapper,
    // TypedArray) in one place
    cx.get_own_descriptor(o, arg(args, 1))
}

/// `Object.getOwnPropertyDescriptors(o)`: one plain object carrying every
/// own key's descriptor (spec 20.1.2.9) — string and symbol keys, exotic
/// index/`length` spaces included, in [[OwnPropertyKeys]] order.
fn get_own_property_descriptors(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = arg_obj(cx, arg(args, 0))?;
    // ONE [[OwnPropertyKeys]] observation (spec 20.1.2.9 step 4 is observable
    // exactly once — test262 counts proxy trap invocations)
    let mut ks = cx.own_keys_trap(o, false)?;
    // exotic `length` lives outside `props` on Array-like exotics; surface
    // it after the integer indices, before the named keys
    let eo = crate::builtins::proxy::parts(cx, o).map_or(o, |(t, _)| t);
    let exotic_len = matches!(
        cx.heap.get(eo),
        Some(ObjectData::Array { .. })
            | Some(ObjectData::TypedArray { .. })
            | Some(ObjectData::Wrapper { prim: JSValue::Str(_), .. })
    );
    if exotic_len && !ks.iter().any(|k| matches!(k, JSValue::Str(s) if &**s == "length")) {
        let at = ks.iter().position(|k| match k {
            JSValue::Str(s) => crate::object::canonical_index(&**s).is_none(),
            _ => true,
        });
        match at {
            Some(i) => ks.insert(i, JSValue::from("length")),
            None => ks.push(JSValue::from("length")),
        }
    }
    let out = cx.new_plain();
    let oo = out.as_object().unwrap();
    for k in ks {
        let d = cx.get_own_descriptor(o, k.clone())?;
        if d.is_undefined() {
            continue;
        }
        let hk = cx.to_property_key(k)?;
        cx.define(oo, hk, Prop::data(d, PropFlags::DEFAULT));
    }
    Ok(out)
}

fn define_property(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = arg_obj(cx, arg(args, 0))?;
    let key = cx.to_property_key(arg(args, 1))?;
    // proxy: [[DefineOwnProperty]] — the trap owns the write (bug1626); a
    // false internal-method result is the spec's TypeError (19.2.6.3 step 5)
    if crate::builtins::proxy::is_proxy(cx, o) {
        crate::builtins::proxy::check_live(cx, o)?;
        if !crate::builtins::proxy::trapped_define(cx, o, &key, arg(args, 2))? {
            return Err(JsError::type_err("proxy: defineProperty exception"));
        }
        return Ok(JSValue::Object(o));
    }
    define_from_descriptor(cx, o, key, arg(args, 2))
}

fn define_properties(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = arg_obj(cx, arg(args, 0))?;
    let desc = arg(args, 1);
    if !desc.is_object() {
        return Err(JsError::type_err("Object.defineProperties: properties argument must be an object"));
    }
    let dobj = desc.as_object().unwrap();
    for k in own_key_values(cx, dobj, true)? {
        let d = cx.get(JSValue::Object(dobj), k.clone())?;
        let key = cx.to_property_key(k)?;
        define_from_descriptor(cx, o, key, d)?;
    }
    Ok(JSValue::Object(o))
}

fn create(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let p = arg(args, 0);
    let proto = match p {
        JSValue::Object(o) => Some(o),
        JSValue::Null | JSValue::Undefined => None,
        _ => return Err(JsError::type_err("Object prototype may only be an Object or null")),
    };
    let o = cx.new_object(proto);
    if !args.len().lt(&2) {
        let mut a = vec![o.clone(), arg(args, 1)];
        define_properties(cx, JSValue::Undefined, &mut a, cx.realm().object_proto)?;
    }
    Ok(o)
}

/// TypedArrays and DataViews reject extensibility changes outright (their
/// shape — index space + length — changes as the backing buffer resizes).
fn check_ta_extensible(cx: &Context, o: JSObject) -> JsResult<()> {
    match cx.heap.get(o) {
        Some(ObjectData::TypedArray { .. }) | Some(ObjectData::DataView { .. }) => {
            Err(JsError::type_err("cannot prevent extensions on a typed array"))
        }
        _ => Ok(()),
    }
}

fn freeze(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = arg_obj(cx, arg(args, 0))?;
    check_ta_extensible(cx, o)?;
    let props = own_props(cx, o);
    for (k, p) in props {
        let e = p.flags().enumerable;
        match p {
            Prop::Data { value, .. } => cx.define_value(o, k, value, PropFlags { writable: false, enumerable: e, configurable: false }),
            // accessors stay live under freeze: only configurability drops.
            Prop::Accessor { get, set, .. } => cx.define_accessor(o, k, get, set, PropFlags { writable: false, enumerable: e, configurable: false }),
        }
    }
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(o) {
        // freeze only acts on own properties: holes are absent, so the
        // buffer is trimmed to `length` and hole marks are kept
        data.elems.truncate(data.length as usize);
        data.holes.retain(|h| (*h as usize) < data.length as usize);
    }
    seal_shape(cx, o, true);
    Ok(JSValue::Object(o))
}

fn seal(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = arg_obj(cx, arg(args, 0))?;
    check_ta_extensible(cx, o)?;
    let props = own_props(cx, o);
    for (k, p) in props {
        let f = p.flags();
        match p {
            Prop::Data { value, .. } => cx.define_value(o, k, value, PropFlags { writable: f.writable, enumerable: f.enumerable, configurable: false }),
            Prop::Accessor { get, set, .. } => cx.define_accessor(o, k, get, set, PropFlags { writable: false, enumerable: f.enumerable, configurable: false }),
        }
    }
    seal_shape(cx, o, false);
    Ok(JSValue::Object(o))
}

fn prevent_extensions(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = arg_obj(cx, arg(args, 0))?;
    // a Proxy's `preventExtensions` trap owns the answer (spec 10.5.5);
    // absent trap seals the target, verified through the trap-aware
    // isExtensible path
    if crate::builtins::proxy::is_proxy(cx, o) {
        // spec 10.5.5 / Object.preventExtensions step 1: a falsish
        // [[PreventExtensions]] (outer trap, or the target's via the no-trap
        // arm) is a TypeError — Reflect keeps the false, Object throws
        if !crate::builtins::proxy::trapped_prevent_ext(cx, o)? {
            return Err(JsError::type_err("proxy: preventExtensions returned false"));
        }
        return Ok(JSValue::Object(o));
    }
    check_ta_extensible(cx, o)?;
    seal_shape(cx, o, false);
    Ok(JSValue::Object(o))
}

fn seal_shape(cx: &mut Context, o: JSObject, frozen: bool) {
    // `shape_of` hands back a shared borrow; sealing needs the shape behind
    // `get_mut`, so bind the `shape` field mutably across the variants.
    if let Some(od) = cx.heap.get_mut(o) {
        let sh = match od {
            ObjectData::Ordinary { shape, .. }
            | ObjectData::Array { shape, .. }
            | ObjectData::Function { shape, .. }
            | ObjectData::Error { shape, .. }
            | ObjectData::Wrapper { shape, .. }
            | ObjectData::Date { shape, .. }
            | ObjectData::RegExp { shape, .. }
            | ObjectData::Map { shape, .. }
            | ObjectData::Set { shape, .. }
            | ObjectData::Weak { shape, .. }
            | ObjectData::ArrayBuffer { shape, .. }
            | ObjectData::TypedArray { shape, .. }
            | ObjectData::DataView { shape, .. }
            | ObjectData::Promise { shape, .. } => shape,
            ObjectData::Proxy { .. } | ObjectData::SymbolObj { .. } | ObjectData::Dead => return,
        };
        sh.sealed = true;
        if frozen {
            sh.frozen = true;
        }
    }
}

fn extensible_of(cx: &Context, v: JSValue) -> Option<bool> {
    let o = v.as_object()?;
    let od = cx.heap.get(o)?;
    Some(!matches!(shape_of(od), Some(s) if s.sealed || s.frozen))
}

fn is_frozen(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let v = arg(args, 0);
    let o = match v.as_object() {
        Some(o) => o,
        None => return Ok(bool_v(false)),
    };
    Ok(bool_v(cx.heap.get(o).map_or(false, |od| matches!(shape_of(od), Some(s) if s.frozen))))
}

fn is_sealed(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let v = arg(args, 0);
    let o = match v.as_object() {
        Some(o) => o,
        None => return Ok(bool_v(false)),
    };
    Ok(bool_v(cx.heap.get(o).map_or(false, |od| matches!(shape_of(od), Some(s) if s.sealed || s.frozen))))
}

fn is_extensible(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let v = arg(args, 0);
    // a proxy answers through its `isExtensible` trap (bug1626 parity with
    // Reflect.isExtensible); ordinary objects answer from their shape.
    if let Some(o) = v.as_object() {
        if crate::builtins::proxy::is_proxy(cx, o) {
        crate::builtins::proxy::check_live(cx, o)?;
            return Ok(bool_v(cx.is_extensible(o)?));
        }
    }
    Ok(bool_v(extensible_of(cx, v).unwrap_or(false)))
}

fn from_entries(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let out = cx.new_plain();
    let obj = out.as_object().unwrap();
    let it = cx.get_iterator(arg(args, 0))?;
    // abrupt exits close the iterator too (spec 23.1.2.9 steps 5–7)
    let r = collect_entries(cx, obj, it);
    let close = cx.iterator_close(it, r.is_err(), crate::ast::Loc::UNKNOWN);
    r?;
    close?;
    Ok(out)
}

fn collect_entries(cx: &mut Context, obj: JSObject, it: JSObject) -> JsResult<()> {
    while let Some(item) = cx.iter_step(it)? {
        // spec 23.1.2.9 step 5.c.ii: entries must be Objects — primitives
        // (even strings with indexable chars) throw, no ToObject promotion
        let eo = match item.as_object() {
            Some(o) => o,
            None => return Err(JsError::type_err("Iterator value is not an entry object")),
        };
        let k = cx.get(JSValue::Object(eo), JSValue::from("0"))?;
        let v = cx.get(JSValue::Object(eo), JSValue::from("1"))?;
        let key = cx.to_property_key(k)?;
        cx.define_value(obj, key, v, PropFlags::DEFAULT);
    }
    Ok(())
}

fn has_own(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = arg_obj(cx, arg(args, 0))?;
    let k = cx.to_property_key(arg(args, 1))?;
    Ok(bool_v(has_own_spine(cx, o, &k)?))
}

fn is_(_cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(bool_v(arg(args, 0).same_value(&arg(args, 1))))
}

fn assign(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let t = arg(args, 0);
    let to = arg_obj(cx, t.clone())?;
    for src in args.iter().skip(1) {
        if src.is_nullish() {
            continue;
        }
        // spec: ToObject, so primitive sources contribute their own
        // enumerable keys ("ab" → indices 0/1)
        let so = cx.to_object(src.clone())?;
        for k in own_key_values(cx, so, true)? {
            let v = own_value(cx, so, &k)?;
            cx.set(JSValue::Object(to), k, v, true)?;
        }
    }
    Ok(JSValue::Object(to))
}

/// Own value read that also covers the exotic index space of string wrappers,
/// whose characters live outside `props` (spine `get` misses them there).
fn own_value(cx: &mut Context, o: JSObject, k: &JSValue) -> JsResult<JSValue> {
    if let JSValue::Str(s) = k {
        if let Some(i) = canonical_index(s) {
            match cx.heap.get(o) {
                Some(ObjectData::Wrapper { prim: JSValue::Str(p), .. }) => {
                    if let Some(c) = crate::context::utf16_char_at(p, i as usize) {
                        return Ok(JSValue::from(Rc::<str>::from(c.to_string().as_str())));
                    }
                }
                Some(ObjectData::Array { data, .. }) => return Ok(data.elems.get(i as usize).cloned().unwrap_or(JSValue::Undefined)),
                _ => {}
            }
        }
    }
    cx.get(JSValue::Object(o), k.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cx() -> Context {
        Context::new()
    }

    fn plain(cx: &mut Context) -> JSValue {
        cx.new_plain()
    }

    fn set_v(cx: &mut Context, o: &JSValue, k: &str, v: &JSValue) {
        cx.set_obj(o.as_object().unwrap(), JSValue::from(k), v.clone(), true).unwrap();
    }

    fn get_v(cx: &mut Context, o: &JSValue, k: &str) -> JSValue {
        cx.get(o.clone(), JSValue::from(k)).unwrap()
    }

    fn call_static(cx: &mut Context, name: &str, args: &[&JSValue]) -> JsResult<JSValue> {
        let ctor = cx.get(cx.global_value(), JSValue::from("Object")).unwrap();
        let f = cx.get(ctor.clone(), JSValue::from(name)).unwrap();
        let args: Vec<JSValue> = args.iter().map(|v| (*v).clone()).collect();
        cx.call(f, ctor, &args)
    }

    fn same(a: &JSValue, b: &JSValue) -> bool {
        a.same_value(b)
    }

    /// Object identity (same heap slot).
    fn ident(a: &JSValue, b: &JSValue) -> bool {
        match (a, b) {
            (JSValue::Object(x), JSValue::Object(y)) => x == y,
            _ => false,
        }
    }

    fn strs(cx: &mut Context, arr: JSValue) -> Vec<String> {
        cx.array_elems(arr.as_object().unwrap())
            .iter()
            .map(|e| e.as_str().unwrap().to_string())
            .collect()
    }

    fn elem(cx: &mut Context, arr: JSValue, i: usize) -> JSValue {
        cx.array_elems(arr.as_object().unwrap())[i].clone()
    }

    fn obj_proto_method(cx: &mut Context, m: &str) -> JSValue {
        cx.get(JSValue::Object(cx.realm().object_proto), JSValue::from(m)).unwrap()
    }

    #[test]
    fn keys_ordering_integer_then_string_then_symbol() {
        let mut cx = cx();
        let o = plain(&mut cx);
        let oo = o.as_object().unwrap();
        set_v(&mut cx, &o, "b", &JSValue::from("B"));
        set_v(&mut cx, &o, "10", &JSValue::from(10.0));
        set_v(&mut cx, &o, "a", &JSValue::from("A"));
        set_v(&mut cx, &o, "2", &JSValue::from(2.0));
        let s = cx.new_symbol(Some("sym"));
        let so = match &s {
            JSValue::Symbol(x) => *x,
            _ => unreachable!(),
        };
        cx.define_value(oo, PropKey::Symbol(so), JSValue::from("S"), PropFlags::DEFAULT);
        let k = call_static(&mut cx, "keys", &[&o]).unwrap();
        assert_eq!(strs(&mut cx, k), vec!["2", "10", "b", "a"]);
        let syms = call_static(&mut cx, "getOwnPropertySymbols", &[&o]).unwrap();
        assert!(same(&elem(&mut cx, syms, 0), &s));
    }

    #[test]
    fn descriptor_roundtrip() {
        let mut cx = cx();
        let o = plain(&mut cx);
        set_v(&mut cx, &o, "x", &JSValue::from(7.0));
        let d = call_static(&mut cx, "getOwnPropertyDescriptor", &[&o, &JSValue::from("x")]).unwrap();
        assert!(same(&get_v(&mut cx, &d, "value"), &JSValue::from(7.0)));
        assert!(same(&get_v(&mut cx, &d, "writable"), &JSValue::TRUE));
        assert!(same(&get_v(&mut cx, &d, "enumerable"), &JSValue::TRUE));
        assert!(same(&get_v(&mut cx, &d, "configurable"), &JSValue::TRUE));
        // accessor descriptor roundtrip
        let g = cx.new_native_fn("g", 0, |_cx, _this, _a, _f| Ok(JSValue::from(1.0)), JSValue::Undefined);
        cx.define_accessor(o.as_object().unwrap(), pk("acc"), g.clone(), JSValue::Undefined, PropFlags::ACCESSOR);
        let d2 = call_static(&mut cx, "getOwnPropertyDescriptor", &[&o, &JSValue::from("acc")]).unwrap();
        assert!(ident(&get_v(&mut cx, &d2, "get"), &g));
        assert!(matches!(get_v(&mut cx, &d2, "set"), JSValue::Undefined));
        assert!(same(&get_v(&mut cx, &d2, "enumerable"), &JSValue::TRUE));
        // defineProperty + re-read
        let d3 = plain(&mut cx);
        set_v(&mut cx, &d3, "value", &JSValue::from("v"));
        set_v(&mut cx, &d3, "writable", &JSValue::FALSE);
        set_v(&mut cx, &d3, "enumerable", &JSValue::FALSE);
        call_static(&mut cx, "defineProperty", &[&o, &JSValue::from("y"), &d3]).unwrap();
        let rd = call_static(&mut cx, "getOwnPropertyDescriptor", &[&o, &JSValue::from("y")]).unwrap();
        assert!(same(&get_v(&mut cx, &rd, "value"), &JSValue::from("v")));
        assert!(same(&get_v(&mut cx, &rd, "writable"), &JSValue::FALSE));
        assert!(same(&get_v(&mut cx, &rd, "enumerable"), &JSValue::FALSE));
        assert!(same(&get_v(&mut cx, &rd, "configurable"), &JSValue::FALSE));
        assert!(matches!(
            call_static(&mut cx, "getOwnPropertyDescriptor", &[&o, &JSValue::from("nope")]).unwrap(),
            JSValue::Undefined
        ));
    }

    #[test]
    fn create_null_and_with_proto() {
        let mut cx = cx();
        let o = call_static(&mut cx, "create", &[&JSValue::Null]).unwrap();
        assert!(matches!(cx.heap.proto_of(o.as_object().unwrap()), Some(None)));
        set_v(&mut cx, &o, "a", &JSValue::from(1.0));
        assert!(same(&get_v(&mut cx, &o, "a"), &JSValue::from(1.0)));
        // no prototype chain at all: Object.prototype methods are absent
        assert!(matches!(get_v(&mut cx, &o, "toString"), JSValue::Undefined));
        // create(proto, { key: descriptor })
        let p = plain(&mut cx);
        set_v(&mut cx, &p, "shared", &JSValue::from("P"));
        let d = plain(&mut cx);
        set_v(&mut cx, &d, "value", &JSValue::from(2.0));
        set_v(&mut cx, &d, "enumerable", &JSValue::TRUE);
        let props = plain(&mut cx);
        cx.set_obj(props.as_object().unwrap(), JSValue::from("value"), d, true).unwrap();
        let o2 = call_static(&mut cx, "create", &[&p, &props]).unwrap();
        assert!(same(&get_v(&mut cx, &o2, "shared"), &JSValue::from("P")));
        let eo = call_static(&mut cx, "keys", &[&o2]).unwrap();
        assert_eq!(strs(&mut cx, eo), vec!["value"]);
        assert!(matches!(
            call_static(&mut cx, "create", &[&JSValue::from(3.0)]),
            Err(JsError::Type(_))
        ));
    }

    #[test]
    fn freeze_seal_prevent_block_writes() {
        let mut cx = cx();
        let o = plain(&mut cx);
        set_v(&mut cx, &o, "a", &JSValue::from(1.0));
        let f = call_static(&mut cx, "freeze", &[&o]).unwrap();
        assert!(ident(&f, &o));
        assert!(same(&get_v(&mut cx, &o, "a"), &JSValue::from(1.0)));
        assert!(matches!(cx.set(o.clone(), JSValue::from("a"), JSValue::from(2.0), true), Err(JsError::Type(_))));
        assert!(matches!(cx.set(o.clone(), JSValue::from("b"), JSValue::from(3.0), true), Err(JsError::Type(_))));
        assert!(same(&call_static(&mut cx, "isFrozen", &[&o]).unwrap(), &JSValue::TRUE));
        assert!(same(&call_static(&mut cx, "isSealed", &[&o]).unwrap(), &JSValue::TRUE));
        assert!(same(&call_static(&mut cx, "isExtensible", &[&o]).unwrap(), &JSValue::FALSE));
        assert!(same(&call_static(&mut cx, "isFrozen", &[&JSValue::from(1.0)]).unwrap(), &JSValue::FALSE));

        let s = plain(&mut cx);
        set_v(&mut cx, &s, "a", &JSValue::from(1.0));
        call_static(&mut cx, "seal", &[&s]).unwrap();
        cx.set(s.clone(), JSValue::from("a"), JSValue::from(2.0), true).unwrap();
        assert!(same(&get_v(&mut cx, &s, "a"), &JSValue::from(2.0)));
        assert!(matches!(cx.set(s.clone(), JSValue::from("b"), JSValue::from(3.0), true), Err(JsError::Type(_))));
        assert!(same(&call_static(&mut cx, "isSealed", &[&s]).unwrap(), &JSValue::TRUE));
        assert!(same(&call_static(&mut cx, "isFrozen", &[&s]).unwrap(), &JSValue::FALSE));

        // preventExtensions: existing keys stay writable, adds blocked
        let e = plain(&mut cx);
        set_v(&mut cx, &e, "a", &JSValue::from(1.0));
        call_static(&mut cx, "preventExtensions", &[&e]).unwrap();
        assert!(same(&call_static(&mut cx, "isExtensible", &[&e]).unwrap(), &JSValue::FALSE));
        cx.set(e.clone(), JSValue::from("a"), JSValue::from(2.0), true).unwrap();
        assert!(same(&get_v(&mut cx, &e, "a"), &JSValue::from(2.0)));
        assert!(matches!(cx.set(e.clone(), JSValue::from("b"), JSValue::from(3.0), true), Err(JsError::Type(_))));
        // non-configurable redefine violations on a plain extensible object
        let g = plain(&mut cx);
        let d = plain(&mut cx);
        set_v(&mut cx, &d, "value", &JSValue::from(1.0));
        set_v(&mut cx, &d, "configurable", &JSValue::FALSE);
        call_static(&mut cx, "defineProperty", &[&g, &JSValue::from("k"), &d]).unwrap();
        let d2 = plain(&mut cx);
        set_v(&mut cx, &d2, "configurable", &JSValue::TRUE);
        assert!(matches!(
            call_static(&mut cx, "defineProperty", &[&g, &JSValue::from("k"), &d2]),
            Err(JsError::Type(_))
        ));
        // k was defined value + configurable:false ⇒ writable defaults false
        assert!(matches!(cx.set(g.clone(), JSValue::from("k"), JSValue::from(9.0), true), Err(JsError::Type(_))));
        assert!(same(&get_v(&mut cx, &g, "k"), &JSValue::from(1.0)));
    }

    #[test]
    fn assign_copies_own_enumerable() {
        let mut cx = cx();
        let t = plain(&mut cx);
        let src = plain(&mut cx);
        set_v(&mut cx, &src, "b", &JSValue::from(2.0));
        cx.define_value(src.as_object().unwrap(), pk("hidden"), JSValue::from(0.0), PropFlags::HIDDEN);
        let src2 = plain(&mut cx);
        set_v(&mut cx, &src2, "c", &JSValue::from(3.0));
        let r = call_static(&mut cx, "assign", &[&t, &JSValue::Null, &src, &JSValue::Undefined, &src2]).unwrap();
        assert!(ident(&r, &t));
        assert!(same(&get_v(&mut cx, &t, "b"), &JSValue::from(2.0)));
        assert!(same(&get_v(&mut cx, &t, "c"), &JSValue::from(3.0)));
        assert!(matches!(get_v(&mut cx, &t, "hidden"), JSValue::Undefined));
        // string source: indices copy
        let t0 = plain(&mut cx);
        let t2 = call_static(&mut cx, "assign", &[&t0, &JSValue::from("ab")]).unwrap();
        assert!(same(&get_v(&mut cx, &t2, "0"), &JSValue::from("a")));
        assert!(same(&get_v(&mut cx, &t2, "1"), &JSValue::from("b")));
    }

    #[test]
    fn has_own_and_proto() {
        let mut cx = cx();
        let proto = plain(&mut cx);
        set_v(&mut cx, &proto, "inherited", &JSValue::from(1.0));
        let o = call_static(&mut cx, "create", &[&proto]).unwrap();
        set_v(&mut cx, &o, "own", &JSValue::from(2.0));
        let hop = obj_proto_method(&mut cx, "hasOwnProperty");
        assert!(same(&cx.call(hop.clone(), o.clone(), &[JSValue::from("own")]).unwrap(), &JSValue::TRUE));
        assert!(same(&cx.call(hop.clone(), o.clone(), &[JSValue::from("inherited")]).unwrap(), &JSValue::FALSE));
        assert!(same(&cx.call(hop, proto.clone(), &[JSValue::from("inherited")]).unwrap(), &JSValue::TRUE));
        assert!(same(&get_v(&mut cx, &o, "inherited"), &JSValue::from(1.0)));
        assert!(same(&call_static(&mut cx, "hasOwn", &[&o, &JSValue::from("own")]).unwrap(), &JSValue::TRUE));
        assert!(same(&call_static(&mut cx, "hasOwn", &[&o, &JSValue::from("inherited")]).unwrap(), &JSValue::FALSE));
        // isPrototypeOf + __proto__ accessor
        let ipo = obj_proto_method(&mut cx, "isPrototypeOf");
        assert!(same(&cx.call(ipo.clone(), proto.clone(), &[JSValue::Undefined]).unwrap(), &JSValue::FALSE));
        assert!(same(&cx.call(ipo, proto.clone(), &[o.clone()]).unwrap(), &JSValue::TRUE));
        assert!(ident(&get_v(&mut cx, &o, "__proto__"), &proto));
        let p2 = plain(&mut cx);
        cx.set(o.clone(), JSValue::from("__proto__"), p2.clone(), true).unwrap();
        assert!(ident(&get_v(&mut cx, &o, "__proto__"), &p2));
        assert!(ident(&call_static(&mut cx, "getPrototypeOf", &[&o]).unwrap(), &p2));
        call_static(&mut cx, "setPrototypeOf", &[&o, &JSValue::Null]).unwrap();
        assert!(matches!(call_static(&mut cx, "getPrototypeOf", &[&o]).unwrap(), JSValue::Null));
        // cycle rejected
        let a = plain(&mut cx);
        assert!(matches!(
            call_static(&mut cx, "setPrototypeOf", &[&a, &a]),
            Err(JsError::Type(_))
        ));
    }

    #[test]
    fn proto_to_string_value_of() {
        let mut cx = cx();
        let ts = obj_proto_method(&mut cx, "toString");
        let po = plain(&mut cx);
        assert!(same(&cx.call(ts.clone(), po, &[]).unwrap(), &JSValue::from("[object Object]")));
        let arr = cx.new_array_of(vec![JSValue::from(1.0)]);
        assert!(same(&cx.call(ts.clone(), arr, &[]).unwrap(), &JSValue::from("[object Array]")));
        assert!(same(&cx.call(ts.clone(), JSValue::Null, &[]).unwrap(), &JSValue::from("[object Null]")));
        assert!(same(&cx.call(ts.clone(), JSValue::Undefined, &[]).unwrap(), &JSValue::from("[object Undefined]")));
        assert!(same(&cx.call(ts.clone(), JSValue::from("s"), &[]).unwrap(), &JSValue::from("[object String]")));
        assert!(same(&cx.call(ts.clone(), JSValue::from(1.0), &[]).unwrap(), &JSValue::from("[object Number]")));
        let vo = obj_proto_method(&mut cx, "valueOf");
        // plain receiver: identity
        let p = plain(&mut cx);
        assert!(ident(&cx.call(vo.clone(), p.clone(), &[]).unwrap(), &p));
        // primitive receivers pass through (RequireObjectCoercible); wrapper unboxes
        assert!(same(&cx.call(vo.clone(), JSValue::from("abc"), &[]).unwrap(), &JSValue::from("abc")));
        assert!(matches!(cx.call(vo.clone(), JSValue::Null, &[]), Err(JsError::Type(_))));
        assert!(matches!(cx.call(vo.clone(), JSValue::Undefined, &[]), Err(JsError::Type(_))));
        // Object.prototype.valueOf only requires non-nullish; symbols pass through
        let sym = cx.new_symbol(Some("x"));
        assert!(same(&cx.call(vo, sym.clone(), &[]).unwrap(), &sym));
    }

    #[test]
    fn statics_misc() {
        let mut cx = cx();
        // getOwnPropertyNames includes hidden keys
        let o = plain(&mut cx);
        set_v(&mut cx, &o, "a", &JSValue::from(1.0));
        cx.define_value(o.as_object().unwrap(), pk("hidden"), JSValue::from(0.0), PropFlags::HIDDEN);
        let n = call_static(&mut cx, "getOwnPropertyNames", &[&o]).unwrap();
        assert_eq!(strs(&mut cx, n), vec!["a", "hidden"]);
        let vs = call_static(&mut cx, "values", &[&o]).unwrap();
        assert!(same(&elem(&mut cx, vs, 0), &JSValue::from(1.0)));
        let es = call_static(&mut cx, "entries", &[&o]).unwrap();
        let pair = elem(&mut cx, es, 0);
        assert!(same(&elem(&mut cx, pair.clone(), 0), &JSValue::from("a")));
        assert!(same(&elem(&mut cx, pair, 1), &JSValue::from(1.0)));
        // is
        assert!(same(&call_static(&mut cx, "is", &[&JSValue::from(0.0), &JSValue::from(-0.0)]).unwrap(), &JSValue::FALSE));
        assert!(same(&call_static(&mut cx, "is", &[&JSValue::NAN, &JSValue::NAN]).unwrap(), &JSValue::TRUE));
        // constructor identity + proto backlink
        let ctor = cx.get(cx.global_value(), JSValue::from("Object")).unwrap();
        assert!(ident(&get_v(&mut cx, &ctor, "prototype"), &JSValue::Object(cx.realm().object_proto)));
        assert!(ident(&get_v(&mut cx, &o, "constructor"), &ctor));
        // Object(v) semantics
        assert!(ident(&cx.call(ctor.clone(), ctor.clone(), &[o.clone()]).unwrap(), &o));
        let fresh = cx.call(ctor.clone(), ctor, &[JSValue::Null]).unwrap();
        assert!(matches!(fresh, JSValue::Object(_)));
        // toStringTag via Symbol.toStringTag on plain receiver
        let tagged = plain(&mut cx);
        let tag = cx.realm().wks.to_string_tag.clone();
        let sym_o = match &tag { JSValue::Symbol(s) => *s, _ => unreachable!() };
        cx.define_value(tagged.as_object().unwrap(), PropKey::Symbol(sym_o), JSValue::from("Tagged"), PropFlags::DEFAULT);
        let ts = obj_proto_method(&mut cx, "toString");
        assert!(same(&cx.call(ts, tagged, &[]).unwrap(), &JSValue::from("[object Tagged]")));
    }
}
