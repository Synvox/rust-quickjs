//! `Map` / `Set` / `WeakMap` / `WeakSet`.
//!
//! Keys match by SameValueZero (`JSValue::same_value_zero`), so `NaN` is a
//! valid key and `-0`/`0` are one key. Insertion order is preserved by the
//! payload vectors (`ObjectData::Map { entries }`, `ObjectData::Set`);
//! re-setting an existing key keeps its original position.
//!
//! `WeakMap`/`WeakSet` use `ObjectData::Weak`, whose pairs live in a hidden
//! `$entries` array object in `props` (`[[key, value], ...]`; `WeakSet`
//! stores `[[key, true]]`). Without real weak references the pairs are held
//! strongly, but keys must still be objects and the entries stay invisible to
//! ordinary property enumeration.

use crate::context::{Context, NativeFn, Realm};
use crate::error::{JsError, JsResult};
use crate::object::{ObjKind, ObjectData, Prop, PropFlags, PropMap, PropKey, Shape, JSObject};
use crate::value::JSValue;

// ——————————————————————————————————————————————————————————— helpers ———

#[inline]
fn atom_key(cx: &mut Context, name: &str) -> PropKey {
    PropKey::from_atom(cx.intern(name))
}

/// Interned `$entries` hidden storage key.
#[inline]
fn entries_key(cx: &mut Context) -> PropKey {
    atom_key(cx, "$entries")
}

/// TypeError carried as a real JS error object.
#[inline]
fn type_err(cx: &mut Context, msg: &str) -> JsError {
    cx.throw_err("TypeError", msg)
}

fn callback_arg(cx: &mut Context, args: &[JSValue]) -> JsResult<JSValue> {
    match args.first().cloned().unwrap_or(JSValue::Undefined).as_object() {
        Some(o) if cx.is_callable(o) => Ok(args[0].clone()),
        _ => Err(type_err(cx, "callback must be a function")),
    }
}

fn hidden(cx: &mut Context) -> PropFlags {
    PropFlags { writable: true, enumerable: false, configurable: true }
}

/// Accessor flags for `size`: getter only, non-enumerable.
#[inline]
fn accessor_hidden() -> PropFlags {
    PropFlags { writable: false, enumerable: false, configurable: true }
}

fn new_plain(cx: &mut Context) -> JSObject {
    let proto = cx.realm().object_proto;
    cx.heap.alloc(ObjectData::Ordinary {
        shape: Shape::new(ObjKind::Ordinary, cx.intern("Object")),
        proto: Some(proto),
        props: PropMap::new(),
    })
}

fn new_arr(cx: &mut Context, elems: Vec<JSValue>) -> JSValue {
    cx.new_array_of(elems)
}

fn step(cx: &mut Context, done: bool, value: JSValue) -> JSValue {
    let o = new_plain(cx);
    let dk = atom_key(cx, "done");
    cx.define_value(o, dk, JSValue::Bool(done), PropFlags::DEFAULT);
    let vk = atom_key(cx, "value");
    cx.define_value(o, vk, value, PropFlags::DEFAULT);
    JSValue::Object(o)
}

fn iter_self(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(this)
}

// ——————————————————————————————— Map payload access ———

/// `this` as a live `ObjectData::Map` receiver.
fn map_recv(cx: &mut Context, this: JSValue) -> JsResult<JSObject> {
    match this.as_object() {
        Some(o) if matches!(cx.heap.get(o), Some(ObjectData::Map { .. })) => Ok(o),
        _ => Err(type_err(cx, "Map method called on incompatible receiver")),
    }
}

fn map_entries(cx: &mut Context, o: JSObject) -> Vec<(JSValue, JSValue)> {
    match cx.heap.get(o) {
        Some(ObjectData::Map { entries, .. }) => entries.clone(),
        _ => Vec::new(),
    }
}

fn map_find(entries: &[(JSValue, JSValue)], k: &JSValue) -> Option<usize> {
    entries.iter().position(|(ek, _)| ek.same_value_zero(k))
}

fn map_new(cx: &mut Context) -> JSValue {
    let proto = cx.realm().map_proto;
    JSValue::Object(cx.heap.alloc(ObjectData::Map {
        shape: Shape::new(ObjKind::Map, cx.intern("Map")),
        proto: Some(proto),
        props: PropMap::new(),
        entries: Vec::new(),
    }))
}

/// Consume `iterable` of pairs into a fresh Map (`new Map(iterable)`).
fn map_from_iterable(cx: &mut Context, iterable: JSValue) -> JsResult<JSValue> {
    let m = map_new(cx);
    let mo = m.as_object().unwrap();
    let it = cx.get_iterator(iterable)?;
    loop {
        let item = match cx.iter_step(it)? {
            Some(v) => v,
            None => break,
        };
        let io = match item.as_object() {
            Some(o) => o,
            None => return Err(type_err(cx, "expected an entry as [key, value]")),
        };
        let k = cx.get(JSValue::Object(io), JSValue::from("0"))?;
        let v = cx.get(JSValue::Object(io), JSValue::from("1"))?;
        if map_find(&map_entries(cx, mo), &k).is_none() {
            if let Some(ObjectData::Map { entries, .. }) = cx.heap.get_mut(mo) {
                entries.push((k, v));
            }
        } else if let Some(ObjectData::Map { entries, .. }) = cx.heap.get_mut(mo) {
            let i = map_find(entries, &k).unwrap();
            entries[i].1 = v;
        }
    }
    Ok(m)
}

// ——————————————————————————————— Set payload access ———

fn set_recv(cx: &mut Context, this: JSValue) -> JsResult<JSObject> {
    match this.as_object() {
        Some(o) if matches!(cx.heap.get(o), Some(ObjectData::Set { .. })) => Ok(o),
        _ => Err(type_err(cx, "Set method called on incompatible receiver")),
    }
}

fn set_entries(cx: &mut Context, o: JSObject) -> Vec<JSValue> {
    match cx.heap.get(o) {
        Some(ObjectData::Set { entries, .. }) => entries.clone(),
        _ => Vec::new(),
    }
}

fn set_find(entries: &[JSValue], k: &JSValue) -> Option<usize> {
    entries.iter().position(|e| e.same_value_zero(k))
}

fn set_new(cx: &mut Context) -> JSValue {
    let proto = cx.realm().set_proto;
    JSValue::Object(cx.heap.alloc(ObjectData::Set {
        shape: Shape::new(ObjKind::Set, cx.intern("Set")),
        proto: Some(proto),
        props: PropMap::new(),
        entries: Vec::new(),
    }))
}

// ——————————————————————————————— Weak payload access ———

fn weak_recv(cx: &mut Context, this: JSValue) -> JsResult<JSObject> {
    match this.as_object() {
        Some(o) if matches!(cx.heap.get(o), Some(ObjectData::Weak { .. })) => Ok(o),
        _ => Err(type_err(cx, "Weak collection method called on incompatible receiver")),
    }
}

/// Object-or-TypeError: Weak keys must be objects.
fn weak_key(cx: &mut Context, k: &JSValue) -> JsResult<JSObject> {
    match k.as_object() {
        Some(o) => Ok(o),
        None => Err(type_err(cx, "Invalid value used as weak collection key")),
    }
}

/// The hidden `$entries` array of a Weak receiver, creating it on demand.
fn weak_store(cx: &mut Context, o: JSObject) -> JsResult<JSObject> {
    let ek = entries_key(cx);
    if let Some(Prop::Data { value: JSValue::Object(a), .. }) = cx.heap.own_prop(o, &ek) {
        return Ok(*a);
    }
    let a = cx.new_array().as_object().unwrap();
    let ek = entries_key(cx);
    cx.define_value(o, ek, JSValue::Object(a), hidden(cx));
    Ok(a)
}

/// Snapshot of a Weak receiver's `[key, value]` pairs (empty when uninstalled).
fn weak_pairs(cx: &mut Context, o: JSObject) -> Vec<(JSValue, JSValue)> {
    let a = match cx.heap.own_prop(o, &PropKey::from_atom(cx.intern("$entries"))) {
        Some(Prop::Data { value: JSValue::Object(a), .. }) => *a,
        _ => return Vec::new(),
    };
    let mut out = Vec::new();
    for p in cx.array_elems(a) {
        match p.as_object().map(|po| cx.array_elems(po)) {
            Some(pair) if pair.len() >= 2 => out.push((pair[0].clone(), pair[1].clone())),
            _ => {}
        }
    }
    out
}

// ——————————————————————————————————————————————————————————— iterators ———

/// Collection iterator over a live `Map` receiver. State (`$o` receiver,
/// `$i` cursor, `$kind`) lives on the iterator object; the map payload is
/// re-read at every `next`, so mutation during iteration follows the live
/// vector (entries past the cursor are still visited; deleted ones shift in).
fn make_coll_iter(cx: &mut Context, target: JSObject, kind: &'static str) -> JSValue {
    let it = new_plain(cx);
    cx.define_value(it, atom_key(cx, "$o"), JSValue::Object(target), PropFlags::DEFAULT);
    cx.define_value(it, atom_key(cx, "$i"), JSValue::from(0.0), PropFlags::DEFAULT);
    let next = cx.new_native_fn("next", 0, coll_iter_next, JSValue::from(kind));
    cx.define_value(it, atom_key(cx, "next"), next, PropFlags::DEFAULT);
    let selff = cx.new_native_fn("[Symbol.iterator]", 0, iter_self, JSValue::Undefined);
    let sik = PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap());
    cx.define_value(it, sik, selff, PropFlags::DEFAULT);
    JSValue::Object(it)
}

/// Weak-collection iterator: snapshots the `$entries` array once (a weak
/// collection has no live length to re-read cheaply).
fn make_weak_iter(cx: &mut Context, pairs: Vec<(JSValue, JSValue)>, kind: &'static str) -> JSValue {
    let arr = new_arr(cx, pairs.into_iter().map(|(k, v)| new_arr(cx, vec![k, v])).collect());
    let it = new_plain(cx);
    cx.define_value(it, atom_key(cx, "$arr"), arr, PropFlags::DEFAULT);
    cx.define_value(it, atom_key(cx, "$i"), JSValue::from(0.0), PropFlags::DEFAULT);
    let next = cx.new_native_fn("next", 0, weak_iter_next, JSValue::from(kind));
    cx.define_value(it, atom_key(cx, "next"), next, PropFlags::DEFAULT);
    let selff = cx.new_native_fn("[Symbol.iterator]", 0, iter_self, JSValue::Undefined);
    let sik = PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap());
    cx.define_value(it, sik, selff, PropFlags::DEFAULT);
    JSValue::Object(it)
}

fn coll_iter_next(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let it = cx.to_object(this)?;
    let tv = match cx.heap.own_prop(it, &atom_key(cx, "$o")) {
        Some(Prop::Data { value, .. }) => value.clone(),
        None => return Ok(step(cx, true, JSValue::Undefined)),
    };
    let to = match tv.as_object() {
        Some(o) => o,
        None => return Ok(step(cx, true, JSValue::Undefined)),
    };
    let mut i = match cx.heap.own_prop(it, &atom_key(cx, "$i")) {
        Some(Prop::Data { value, .. }) => cx.to_number(value.clone())? as i64,
        None => 0,
    };
    let kind = match cx.fn_data(f) {
        JSValue::Str(s) => match &*s {
            "keys" => "keys",
            "entries" => "entries",
            _ => "values",
        },
        _ => "values",
    };
    // Weak receivers route here too when their proto shares the iterator.
    if matches!(cx.heap.get(to), Some(ObjectData::Weak { .. })) {
        return weak_iter_next(cx, this, _args, f);
    }
    let entries: Vec<JSValue> = match cx.heap.get(to) {
        Some(ObjectData::Map { entries, .. }) => entries
            .iter()
            .map(|(k, v)| match kind {
                "keys" => k.clone(),
                "values" => v.clone(),
                _ => new_arr(cx, vec![k.clone(), v.clone()]),
            })
            .collect(),
        Some(ObjectData::Set { entries, .. }) => entries
            .iter()
            .map(|e| match kind {
                "entries" => new_arr(cx, vec![e.clone(), e.clone()]),
                _ => e.clone(),
            })
            .collect(),
        _ => return Ok(step(cx, true, JSValue::Undefined)),
    };
    if i >= entries.len() as i64 {
        return Ok(step(cx, true, JSValue::Undefined));
    }
    if i < 0 {
        i = 0;
    }
    let v = entries[i as usize].clone();
    i += 1;
    cx.define_value(it, atom_key(cx, "$i"), JSValue::from(i as f64), PropFlags::DEFAULT);
    Ok(step(cx, false, v))
}

fn weak_iter_next(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let it = cx.to_object(this)?;
    let av = match cx.heap.own_prop(it, &atom_key(cx, "$arr")) {
        Some(Prop::Data { value, .. }) => value.clone(),
        None => return Ok(step(cx, true, JSValue::Undefined)),
    };
    let ao = match av.as_object() {
        Some(o) => o,
        None => return Ok(step(cx, true, JSValue::Undefined)),
    };
    let elems = cx.array_elems(ao);
    let mut i = match cx.heap.own_prop(it, &atom_key(cx, "$i")) {
        Some(Prop::Data { value, .. }) => cx.to_number(value.clone())? as i64,
        None => 0,
    };
    let kind = match cx.fn_data(f) {
        JSValue::Str(s) => match &*s {
            "keys" => "keys",
            "entries" => "entries",
            _ => "values",
        },
        _ => "values",
    };
    if i >= elems.len() as i64 {
        return Ok(step(cx, true, JSValue::Undefined));
    }
    if i < 0 {
        i = 0;
    }
    let pair = elems[i as usize].clone();
    let po = pair.as_object().map(|o| cx.array_elems(o));
    let k = po.as_ref().and_then(|p| p.first().cloned()).unwrap_or(JSValue::Undefined);
    let v = po.as_ref().and_then(|p| p.get(1).cloned()).unwrap_or(JSValue::Undefined);
    i += 1;
    cx.define_value(it, atom_key(cx, "$i"), JSValue::from(i as f64), PropFlags::DEFAULT);
    let out = match kind {
        "keys" => k,
        "entries" => pair,
        _ => v,
    };
    Ok(step(cx, false, out))
}

// ——————————————————————————————————————————————————————————— Map ———

fn map_ctor(cx: &mut Context, new_target_obj: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // `new Map()` on a subclassed prototype: build on the inherited proto when
    // it isn't Map.prototype.
    let arg = args.first().cloned().unwrap_or(JSValue::Undefined);
    if arg.is_nullish() {
        let proto = cx.heap.proto_of(new_target_obj).flatten();
        let m = cx.heap.alloc(ObjectData::Map {
            shape: Shape::new(ObjKind::Map, cx.intern("Map")),
            proto,
            props: PropMap::new(),
            entries: Vec::new(),
        });
        return Ok(JSValue::Object(m));
    }
    map_from_iterable(cx, arg)
}

fn map_get(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let entries = map_entries(cx, o);
    match map_find(&entries, &k) {
        Some(i) => Ok(entries[i].1.clone()),
        None => Ok(JSValue::Undefined),
    }
}

fn map_set(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let v = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let entries = map_entries(cx, o);
    match map_find(&entries, &k) {
        Some(i) => {
            if let Some(ObjectData::Map { entries, .. }) = cx.heap.get_mut(o) {
                entries[i].1 = v;
            }
        }
        None => {
            if let Some(ObjectData::Map { entries, .. }) = cx.heap.get_mut(o) {
                entries.push((k, v));
            }
        }
    }
    Ok(this)
}

fn map_delete(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let found = map_find(&map_entries(cx, o), &k);
    match found {
        Some(i) => {
            if let Some(ObjectData::Map { entries, .. }) = cx.heap.get_mut(o) {
                entries.remove(i);
            }
            Ok(JSValue::TRUE)
        }
        None => Ok(JSValue::FALSE),
    }
}

fn map_clear(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, this)?;
    if let Some(ObjectData::Map { entries, .. }) = cx.heap.get_mut(o) {
        entries.clear();
    }
    Ok(JSValue::Undefined)
}

fn map_has(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    Ok(JSValue::Bool(map_find(&map_entries(cx, o), &k).is_some()))
}

fn map_size(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, this)?;
    Ok(JSValue::from(map_entries(cx, o).len() as f64))
}

fn map_for_each(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, this)?;
    let cb = callback_arg(cx, args)?;
    let ta = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    // Snapshot the pairs, then visit index-wise against the live vector so an
    // entry deleted mid-iteration is skipped instead of duplicating its neighbour.
    let n = map_entries(cx, o).len();
    for i in 0..n {
        if let Some((k, v)) = map_entries(cx, o).get(i) {
            cx.call(cb.clone(), ta.clone(), &[v.clone(), k.clone(), this.clone()])?;
        }
    }
    Ok(JSValue::Undefined)
}

fn map_keys_m(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, this)?;
    Ok(make_coll_iter(cx, o, "keys"))
}

fn map_values_m(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, this)?;
    Ok(make_coll_iter(cx, o, "values"))
}

fn map_entries_m(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, this)?;
    Ok(make_coll_iter(cx, o, "entries"))
}

// ——————————————————————————————————————————————————————————— Set ———

fn set_ctor(cx: &mut Context, new_target_obj: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let arg = args.first().cloned().unwrap_or(JSValue::Undefined);
    if arg.is_nullish() {
        let proto = cx.heap.proto_of(new_target_obj).flatten();
        let s = cx.heap.alloc(ObjectData::Set {
            shape: Shape::new(ObjKind::Set, cx.intern("Set")),
            proto,
            props: PropMap::new(),
            entries: Vec::new(),
        });
        return Ok(JSValue::Object(s));
    }
    let s = set_new(cx);
    let so = s.as_object().unwrap();
    let it = cx.get_iterator(arg)?;
    loop {
        match cx.iter_step(it)? {
            Some(v) => {
                if set_find(&set_entries(cx, so), &v).is_none() {
                    if let Some(ObjectData::Set { entries, .. }) = cx.heap.get_mut(so) {
                        entries.push(v);
                    }
                }
            }
            None => break,
        }
    }
    Ok(s)
}

fn set_add(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, this)?;
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    if set_find(&set_entries(cx, o), &v).is_none() {
        if let Some(ObjectData::Set { entries, .. }) = cx.heap.get_mut(o) {
            entries.push(v);
        }
    }
    Ok(this)
}

fn set_delete(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, this)?;
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    match set_find(&set_entries(cx, o), &v) {
        Some(i) => {
            if let Some(ObjectData::Set { entries, .. }) = cx.heap.get_mut(o) {
                entries.remove(i);
            }
            Ok(JSValue::TRUE)
        }
        None => Ok(JSValue::FALSE),
    }
}

fn set_clear(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, this)?;
    if let Some(ObjectData::Set { entries, .. }) = cx.heap.get_mut(o) {
        entries.clear();
    }
    Ok(JSValue::Undefined)
}

fn set_has(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, this)?;
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    Ok(JSValue::Bool(set_find(&set_entries(cx, o), &v).is_some()))
}

fn set_size(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, this)?;
    Ok(JSValue::from(set_entries(cx, o).len() as f64))
}

fn set_for_each(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, this)?;
    let cb = callback_arg(cx, args)?;
    let ta = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let n = set_entries(cx, o).len();
    for i in 0..n {
        if let Some(v) = set_entries(cx, o).get(i).cloned() {
            // Set#forEach passes (value, value, set).
            cx.call(cb.clone(), ta.clone(), &[v.clone(), v.clone(), this.clone()])?;
        }
    }
    Ok(JSValue::Undefined)
}

fn set_values_m(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, this)?;
    Ok(make_coll_iter(cx, o, "values"))
}

fn set_entries_m(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, this)?;
    Ok(make_coll_iter(cx, o, "entries"))
}

// ——————————————————————————————————————————————————————————— Weak ———

/// Hidden flavor marker (`"map"|"set"`) written by each weak ctor; the
/// installed methods validate it so `WeakSet.prototype.add` on a `WeakMap`
/// receiver throws.
fn weak_kind(cx: &mut Context, this: JSValue) -> JsResult<(JSObject, &'static str)> {
    let o = weak_recv(cx, this)?;
    let k = match cx.heap.own_prop(o, &atom_key(cx, "$weak")) {
        Some(Prop::Data { value: JSValue::Str(s), .. }) => match &*s {
            "map" => "map",
            _ => "set",
        },
        _ => return Err(type_err(cx, "Weak collection method called on incompatible receiver")),
    };
    Ok((o, k))
}

fn mark_weak(cx: &mut Context, o: JSObject, kind: &'static str) {
    let mk = atom_key(cx, "$weak");
    cx.define_value(o, mk, JSValue::from(kind), hidden(cx));
    let a = cx.new_array().as_object().unwrap();
    let ek = entries_key(cx);
    cx.define_value(o, ek, JSValue::Object(a), hidden(cx));
}

/// Allocate a Weak receiver with its own `$entries` array.
fn weak_new(cx: &mut Context, kind: &'static str) -> JsResult<JSValue> {
    let proto = match kind {
        "map" => cx.realm().weak_map_proto,
        _ => cx.realm().weak_set_proto,
    };
    let o = cx.heap.alloc(ObjectData::Weak {
        shape: Shape::new(
            match kind {
                "map" => ObjKind::WeakMap,
                _ => ObjKind::WeakSet,
            },
            cx.intern(match kind {
                "map" => "WeakMap",
                _ => "WeakSet",
            }),
        ),
        proto: Some(proto),
        props: PropMap::new(),
    });
    mark_weak(cx, o, kind);
    Ok(JSValue::Object(o))
}

fn weak_ctor_impl(cx: &mut Context, kind: &'static str, args: &[JSValue]) -> JsResult<JSValue> {
    let arg = args.first().cloned().unwrap_or(JSValue::Undefined);
    let w = weak_new(cx, kind)?;
    let wo = w.as_object().unwrap();
    if arg.is_nullish() {
        return Ok(w);
    }
    let it = cx.get_iterator(arg)?;
    loop {
        let item = match cx.iter_step(it)? {
            Some(v) => v,
            None => break,
        };
        if kind == "map" {
            let io = match item.as_object() {
                Some(o) => o,
                None => return Err(type_err(cx, "expected an entry as [key, value]")),
            };
            let k = cx.get(JSValue::Object(io), JSValue::from("0"))?;
            let v = cx.get(JSValue::Object(io), JSValue::from("1"))?;
            weak_map_set_pair(cx, wo, k, v)?;
        } else {
            weak_set_add_pair(cx, wo, item)?;
        }
    }
    Ok(w)
}

fn weak_map_ctor(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    weak_ctor_impl(cx, "map", args)
}

fn weak_set_ctor(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    weak_ctor_impl(cx, "set", args)
}

/// Locate `k` in the `$entries` array; returns its index.
fn weak_index_of(cx: &mut Context, arr: JSObject, k: JSObject) -> JsResult<Option<usize>> {
    for (i, p) in cx.array_elems(arr).iter().enumerate() {
        if let Some(po) = p.as_object() {
            if let Some(pair) = cx.array_elems(po).first() {
                if matches!(pair.as_object(), Some(ko) if ko == k) {
                    return Ok(Some(i));
                }
            }
        }
    }
    Ok(None)
}

fn weak_map_set_pair(cx: &mut Context, o: JSObject, k: JSValue, v: JSValue) -> JsResult<()> {
    let ko = weak_key(cx, &k)?;
    let arr = weak_store(cx, o)?;
    match weak_index_of(cx, arr, ko)? {
        Some(i) => cx.set_at_index(arr, i, new_arr(cx, vec![k, v]))?,
        None => cx.push_elem(arr, new_arr(cx, vec![k, v]))?,
    }
    Ok(())
}

fn weak_set_add_pair(cx: &mut Context, o: JSObject, k: JSValue) -> JsResult<()> {
    let ko = weak_key(cx, &k)?;
    let arr = weak_store(cx, o)?;
    if weak_index_of(cx, arr, ko)?.is_none() {
        cx.push_elem(arr, new_arr(cx, vec![k, JSValue::TRUE]))?;
    }
    Ok(())
}

fn weak_get(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, kind) = weak_kind(cx, this)?;
    if kind != "map" {
        return Err(type_err(cx, "WeakSet has no get"));
    }
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let ko = match k.as_object() {
        Some(o) => o,
        None => return Ok(JSValue::Undefined),
    };
    let arr = weak_store(cx, o)?;
    match weak_index_of(cx, arr, ko)? {
        Some(i) => Ok(cx.array_elems(arr)[i]
            .as_object()
            .map(|po| cx.array_elems(po))
            .and_then(|p| p.get(1).cloned())
            .unwrap_or(JSValue::Undefined)),
        None => Ok(JSValue::Undefined),
    }
}

fn weak_set_m(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, kind) = weak_kind(cx, this)?;
    if kind != "map" {
        return Err(type_err(cx, "WeakSet has no set"));
    }
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let v = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    weak_map_set_pair(cx, o, k, v)?;
    Ok(this)
}

fn weak_add(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, kind) = weak_kind(cx, this)?;
    if kind != "set" {
        return Err(type_err(cx, "WeakMap has no add"));
    }
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    weak_set_add_pair(cx, o, k)?;
    Ok(this)
}

fn weak_delete(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, _kind) = weak_kind(cx, this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let ko = match k.as_object() {
        Some(o) => o,
        None => return Ok(JSValue::FALSE),
    };
    let arr = weak_store(cx, o)?;
    match weak_index_of(cx, arr, ko)? {
        Some(i) => {
            cx.delete_at_index(arr, i);
            Ok(JSValue::TRUE)
        }
        None => Ok(JSValue::FALSE),
    }
}

fn weak_has(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, _kind) = weak_kind(cx, this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let ko = match k.as_object() {
        Some(o) => o,
        None => return Ok(JSValue::FALSE),
    };
    Ok(JSValue::Bool(weak_index_of(cx, weak_store(cx, o)?, ko)?.is_some()))
}

fn weak_for_each(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, kind) = weak_kind(cx, this)?;
    let cb = callback_arg(cx, args)?;
    let ta = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    for (k, v) in weak_pairs(cx, o) {
        // WeakSet#forEach passes (value, value, set), like Set.
        let second = if kind == "set" { k.clone() } else { k.clone() };
        cx.call(cb.clone(), ta.clone(), &[v, second, this.clone()])?;
    }
    Ok(JSValue::Undefined)
}

fn weak_keys(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, kind) = weak_kind(cx, this)?;
    if kind != "map" {
        return Err(type_err(cx, "WeakSet has no keys"));
    }
    Ok(make_weak_iter(cx, weak_pairs(cx, o), "keys"))
}

fn weak_values(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, kind) = weak_kind(cx, this)?;
    if kind != "map" {
        return Err(type_err(cx, "WeakSet has no values"));
    }
    Ok(make_weak_iter(cx, weak_pairs(cx, o), "values"))
}

fn weak_entries(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, kind) = weak_kind(cx, this)?;
    if kind != "map" {
        return Err(type_err(cx, "WeakSet has no entries"));
    }
    Ok(make_weak_iter(cx, weak_pairs(cx, o), "entries"))
}
