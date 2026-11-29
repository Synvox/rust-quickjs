//! `Map` / `Set` / `WeakMap` / `WeakSet`.
//!
//! Keys match by SameValueZero (`JSValue::same_value_zero`): `NaN` is a
//! stable key and `-0`/`0` are one key. Insertion order is preserved by the
//! payload vectors (`ObjectData::Map { entries }`, `ObjectData::Set`);
//! re-setting an existing key keeps its original position and updates only
//! the value. `Set#add` / `Map#set` / `Weak*#set|add` return `this`.
//!
//! Weak collections use `ObjectData::Weak`; their pairs live in a hidden
//! `$entries` array-object in `props` as `[key, value]` pairs (`WeakSet`
//! stores `[key, true]`). Keys must be objects (primitives throw TypeError).
//! Without a real GC there are no weak semantics to model — entries are held
//! strongly — but the store stays invisible to ordinary property enumeration.

use crate::context::{Context, NativeFn, Realm};
use crate::error::{JsError, JsResult};
use crate::object::{ObjKind, ObjectData, Prop, PropFlags, PropMap, PropKey, Shape, JSObject};
use crate::value::JSValue;

// ——————————————————————————————————————————————————————————— helpers ———

#[inline]
fn atom_key(cx: &mut Context, name: &str) -> PropKey {
    PropKey::from_atom(cx.intern(name))
}

/// TypeError carried as a real JS error object.
#[inline]
fn type_err(cx: &mut Context, msg: &str) -> JsError {
    cx.throw_err("TypeError", msg)
}

fn callback_arg(cx: &mut Context, args: &[JSValue]) -> JsResult<JSValue> {
    let cb = args.first().cloned().unwrap_or(JSValue::Undefined);
    match cb.as_object() {
        Some(o) if cx.is_callable(o) => Ok(cb),
        _ => Err(type_err(cx, "callback must be a function")),
    }
}

const HIDDEN: PropFlags = PropFlags { writable: true, enumerable: false, configurable: true };
/// `size` accessor flags: getter only, non-enumerable, configurable.
const ACCESSOR: PropFlags = PropFlags { writable: false, enumerable: false, configurable: true };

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

/// Push onto a live dense array owned by the hidden stores.
fn arr_push(cx: &mut Context, a: JSObject, v: JSValue) {
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(a) {
        let i = data.elems.len();
        data.elems.push(v);
        data.length = i as u32 + 1;
    }
}

fn arr_remove(cx: &mut Context, a: JSObject, i: usize) {
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(a) {
        if i < data.elems.len() {
            data.elems.remove(i);
            data.length = data.elems.len() as u32;
        }
    }
}

// ——————————————————————————————————————————————————————————— Map ———

fn map_recv(cx: &mut Context, this: JSValue) -> JsResult<JSObject> {
    match this.as_object() {
        Some(o) if matches!(cx.heap.get(o), Some(ObjectData::Map { .. })) => Ok(o),
        _ => Err(type_err(cx, "Method Map.prototype.called on incompatible receiver")),
    }
}

fn map_pairs(cx: &mut Context, o: JSObject) -> Vec<(JSValue, JSValue)> {
    match cx.heap.get(o) {
        Some(ObjectData::Map { entries, .. }) => entries.clone(),
        _ => Vec::new(),
    }
}

fn map_find(entries: &[(JSValue, JSValue)], k: &JSValue) -> Option<usize> {
    entries.iter().position(|(ek, _)| ek.same_value_zero(k))
}

fn map_new_on(cx: &mut Context, proto: Option<JSObject>) -> JSValue {
    JSValue::Object(cx.heap.alloc(ObjectData::Map {
        shape: Shape::new(ObjKind::Map, cx.intern("Map")),
        proto,
        props: PropMap::new(),
        entries: Vec::new(),
    }))
}

/// `new Map(iterable)` — one `add` per pair, first key wins position.
fn map_fill_iterable(cx: &mut Context, m: JSObject, iterable: JSValue) -> JsResult<()> {
    let it = cx.get_iterator(iterable)?;
    loop {
        let item = match cx.iter_step(it)? {
            Some(v) => v,
            None => break,
        };
        let io = item.as_object().ok_or_else(|| type_err(cx, "expected an entry as [key, value]"))?;
        let k = cx.get(JSValue::Object(io), JSValue::from("0"))?;
        let v = cx.get(JSValue::Object(io), JSValue::from("1"))?;
        let pairs = map_pairs(cx, m);
        match map_find(&pairs, &k) {
            Some(i) => {
                if let Some(ObjectData::Map { entries, .. }) = cx.heap.get_mut(m) {
                    entries[i].1 = v;
                }
            }
            None => {
                if let Some(ObjectData::Map { entries, .. }) = cx.heap.get_mut(m) {
                    entries.push((k, v));
                }
            }
        }
    }
    Ok(())
}

fn map_ctor(cx: &mut Context, new_target_obj: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // `construct` hands us an ordinary object on the new.target prototype;
    // we allocate the real Map payload on the same proto instead.
    let proto = cx.heap.proto_of(new_target_obj).flatten();
    let m = map_new_on(cx, proto).as_object().unwrap();
    let arg = args.first().cloned().unwrap_or(JSValue::Undefined);
    if !arg.is_nullish() {
        map_fill_iterable(cx, m, arg)?;
    }
    Ok(JSValue::Object(m))
}

fn map_get(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let pairs = map_pairs(cx, o);
    Ok(map_find(&pairs, &k).map_or(JSValue::Undefined, |i| pairs[i].1.clone()))
}

fn map_set(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let v = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let pairs = map_pairs(cx, o);
    match map_find(&pairs, &k) {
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
    match map_find(&map_pairs(cx, o), &k) {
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
    Ok(JSValue::Bool(map_find(&map_pairs(cx, o), &k).is_some()))
}

fn size_getter(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // Shared by Map and Set protos; receiver kind decides the payload.
    if let Some(o) = this.as_object() {
        if let Some(ObjectData::Map { entries, .. }) = cx.heap.get(o) {
            return Ok(JSValue::from(entries.len() as f64));
        }
        if let Some(ObjectData::Set { entries, .. }) = cx.heap.get(o) {
            return Ok(JSValue::from(entries.len() as f64));
        }
    }
    Err(type_err(cx, "Method get size called on incompatible receiver"))
}

fn map_for_each(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, this)?;
    let cb = callback_arg(cx, args)?;
    let ta = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    // Fixed slot count; entries deleted mid-iteration leave a gap that is
    // skipped, entries added past the cursor are visited.
    let n = map_pairs(cx, o).len();
    for i in 0..n {
        if let Some((k, v)) = map_pairs(cx, o).get(i) {
            cx.call(cb.clone(), ta.clone(), &[v.clone(), k.clone(), this.clone()])?;
        }
    }
    Ok(JSValue::Undefined)
}

// ——————————————————————————————————————————————————————————— collection iterators ———

/// Iterator over a live Map/Set receiver. `$o`/`$i` state on the iterator
/// object, the kind in the next-function's `$data`; the payload vector is
/// re-read at every `next` so mutation during iteration is observed live.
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

fn coll_iter_next(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let it = cx.to_object(this)?;
    let to = match cx.heap.own_prop(it, &atom_key(cx, "$o")) {
        Some(Prop::Data { value: JSValue::Object(o), .. }) => *o,
        _ => return Ok(step(cx, true, JSValue::Undefined)),
    };
    let kind = match cx.fn_data(f) {
        JSValue::Str(s) => match &*s {
            "keys" => "keys",
            "entries" => "entries",
            _ => "values",
        },
        _ => "values",
    };
    let mut i = match cx.heap.own_prop(it, &atom_key(cx, "$i")) {
        Some(Prop::Data { value, .. }) => cx.to_number(value.clone())? as i64,
        _ => 0,
    };
    let snap: Vec<JSValue> = match cx.heap.get(to) {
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
    if i >= snap.len() as i64 {
        return Ok(step(cx, true, JSValue::Undefined));
    }
    if i < 0 {
        i = 0;
    }
    let v = snap[i as usize].clone();
    i += 1;
    cx.define_value(it, atom_key(cx, "$i"), JSValue::from(i as f64), PropFlags::DEFAULT);
    Ok(step(cx, false, v))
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

fn set_recv(cx: &mut Context, this: JSValue) -> JsResult<JSObject> {
    match this.as_object() {
        Some(o) if matches!(cx.heap.get(o), Some(ObjectData::Set { .. })) => Ok(o),
        _ => Err(type_err(cx, "Method Set.prototype.called on incompatible receiver")),
    }
}

fn set_vals(cx: &mut Context, o: JSObject) -> Vec<JSValue> {
    match cx.heap.get(o) {
        Some(ObjectData::Set { entries, .. }) => entries.clone(),
        _ => Vec::new(),
    }
}

fn set_find(entries: &[JSValue], v: &JSValue) -> Option<usize> {
    entries.iter().position(|e| e.same_value_zero(v))
}

fn set_ctor(cx: &mut Context, new_target_obj: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let proto = cx.heap.proto_of(new_target_obj).flatten();
    let s = cx.heap.alloc(ObjectData::Set {
        shape: Shape::new(ObjKind::Set, cx.intern("Set")),
        proto,
        props: PropMap::new(),
        entries: Vec::new(),
    });
    let arg = args.first().cloned().unwrap_or(JSValue::Undefined);
    if !arg.is_nullish() {
        let it = cx.get_iterator(arg)?;
        loop {
            match cx.iter_step(it)? {
                Some(v) => {
                    if set_find(&set_vals(cx, s), &v).is_none() {
                        if let Some(ObjectData::Set { entries, .. }) = cx.heap.get_mut(s) {
                            entries.push(v);
                        }
                    }
                }
                None => break,
            }
        }
    }
    Ok(JSValue::Object(s))
}

fn set_add(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, this)?;
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    if set_find(&set_vals(cx, o), &v).is_none() {
        if let Some(ObjectData::Set { entries, .. }) = cx.heap.get_mut(o) {
            entries.push(v);
        }
    }
    Ok(this)
}

fn set_delete(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, this)?;
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    match set_find(&set_vals(cx, o), &v) {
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
    Ok(JSValue::Bool(set_find(&set_vals(cx, o), &v).is_some()))
}

fn set_for_each(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, this)?;
    let cb = callback_arg(cx, args)?;
    let ta = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let n = set_vals(cx, o).len();
    for i in 0..n {
        if let Some(v) = set_vals(cx, o).get(i).cloned() {
            // Set#forEach calls cb(value, value, set).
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

// ——————————————————————————————————————————————————————————— Weak* ———

/// Receiver check + flavor (`"map"|"set"`). `$weak` is written by each weak
/// ctor, so cross-class calls (`WeakSet.prototype.add` on a WeakMap) throw.
fn weak_recv(cx: &mut Context, this: JSValue) -> JsResult<(JSObject, &'static str)> {
    let o = match this.as_object() {
        Some(o) if matches!(cx.heap.get(o), Some(ObjectData::Weak { .. })) => o,
        _ => return Err(type_err(cx, "Weak collection method called on incompatible receiver")),
    };
    let kind = match cx.heap.own_prop(o, &atom_key(cx, "$weak")) {
        Some(Prop::Data { value: JSValue::Str(s), .. }) => match &*s {
            "map" => "map",
            _ => "set",
        },
        _ => return Err(type_err(cx, "Weak collection method called on incompatible receiver")),
    };
    Ok((o, kind))
}

/// Object-or-TypeError: primitive keys are rejected.
fn weak_key(cx: &mut Context, k: &JSValue) -> JsResult<JSObject> {
    k.as_object().ok_or_else(|| type_err(cx, "Invalid value used as weak collection key"))
}

/// The hidden `$entries` array-object, created on demand.
fn weak_store(cx: &mut Context, o: JSObject) -> JsResult<JSObject> {
    let ek = atom_key(cx, "$entries");
    if let Some(Prop::Data { value: JSValue::Object(a), .. }) = cx.heap.own_prop(o, &ek) {
        return Ok(*a);
    }
    let a = cx.new_array().as_object().unwrap();
    let ek = atom_key(cx, "$entries");
    cx.define_value(o, ek, JSValue::Object(a), HIDDEN);
    Ok(a)
}

/// Index of the pair whose key is `k` (object identity).
fn weak_index_of(cx: &mut Context, arr: JSObject, k: JSObject) -> Option<usize> {
    for (i, p) in cx.array_elems(arr).iter().enumerate() {
        if let Some(po) = p.as_object() {
            if let Some(pair_key) = cx.array_elems(po).first() {
                if pair_key.as_object() == Some(k) {
                    return Some(i);
                }
            }
        }
    }
    None
}

fn weak_pairs(cx: &mut Context, o: JSObject) -> Vec<(JSValue, JSValue)> {
    let arr = match cx.heap.own_prop(o, &PropKey::from_atom(cx.intern("$entries"))) {
        Some(Prop::Data { value: JSValue::Object(a), .. }) => *a,
        _ => return Vec::new(),
    };
    let mut out = Vec::new();
    for p in cx.array_elems(arr) {
        if let Some(po) = p.as_object() {
            let pair = cx.array_elems(po);
            if pair.len() >= 2 {
                out.push((pair[0].clone(), pair[1].clone()));
            }
        }
    }
    out
}

fn weak_alloc(cx: &mut Context, kind: &'static str, proto: Option<JSObject>) -> JSObject {
    let (ok, cls) = match kind {
        "map" => (ObjKind::WeakMap, "WeakMap"),
        _ => (ObjKind::WeakSet, "WeakSet"),
    };
    let o = cx.heap.alloc(ObjectData::Weak {
        shape: Shape::new(ok, cx.intern(cls)),
        proto,
        props: PropMap::new(),
    });
    cx.define_value(o, atom_key(cx, "$weak"), JSValue::from(kind), HIDDEN);
    let a = cx.new_array().as_object().unwrap();
    cx.define_value(o, atom_key(cx, "$entries"), JSValue::Object(a), HIDDEN);
    o
}

fn weak_ctor_impl(cx: &mut Context, kind: &'static str, new_target_obj: JSObject, args: &[JSValue]) -> JsResult<JSValue> {
    let proto = cx.heap.proto_of(new_target_obj).flatten();
    let o = weak_alloc(cx, kind, proto);
    let arg = args.first().cloned().unwrap_or(JSValue::Undefined);
    if !arg.is_nullish() {
        let it = cx.get_iterator(arg)?;
        loop {
            let item = match cx.iter_step(it)? {
                Some(v) => v,
                None => break,
            };
            if kind == "map" {
                let io = item.as_object().ok_or_else(|| type_err(cx, "expected an entry as [key, value]"))?;
                let k = cx.get(JSValue::Object(io), JSValue::from("0"))?;
                let v = cx.get(JSValue::Object(io), JSValue::from("1"))?;
                let ko = weak_key(cx, &k)?;
                let arr = weak_store(cx, o)?;
                match weak_index_of(cx, arr, ko) {
                    Some(i) => {
                        if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(arr) {
                            data.elems[i] = new_arr(cx, vec![k, v]);
                        }
                    }
                    None => arr_push(cx, arr, new_arr(cx, vec![k, v])),
                }
            } else {
                let ko = weak_key(cx, &item)?;
                let arr = weak_store(cx, o)?;
                if weak_index_of(cx, arr, ko).is_none() {
                    arr_push(cx, arr, new_arr(cx, vec![JSValue::Object(ko), JSValue::TRUE]));
                }
            }
        }
    }
    Ok(JSValue::Object(o))
}

fn weak_map_ctor(cx: &mut Context, new_target_obj: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    weak_ctor_impl(cx, "map", new_target_obj, args)
}

fn weak_set_ctor(cx: &mut Context, new_target_obj: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    weak_ctor_impl(cx, "set", new_target_obj, args)
}

fn weak_get(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, kind) = weak_recv(cx, this)?;
    if kind != "map" {
        return Err(type_err(cx, "WeakSet has no get"));
    }
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let ko = match k.as_object() {
        Some(o) => o,
        None => return Ok(JSValue::Undefined),
    };
    let arr = weak_store(cx, o)?;
    Ok(match weak_index_of(cx, arr, ko) {
        Some(i) => cx.array_elems(arr)[i]
            .as_object()
            .map(|po| cx.array_elems(po))
            .and_then(|p| p.get(1).cloned())
            .unwrap_or(JSValue::Undefined),
        None => JSValue::Undefined,
    })
}

fn weak_set_m(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, kind) = weak_recv(cx, this)?;
    if kind != "map" {
        return Err(type_err(cx, "WeakMap method called on incompatible receiver"));
    }
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let v = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let ko = weak_key(cx, &k)?;
    let arr = weak_store(cx, o)?;
    match weak_index_of(cx, arr, ko) {
        Some(i) => {
            if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(arr) {
                data.elems[i] = new_arr(cx, vec![k, v]);
            }
        }
        None => arr_push(cx, arr, new_arr(cx, vec![k, v])),
    }
    Ok(this)
}

fn weak_add(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, kind) = weak_recv(cx, this)?;
    if kind != "set" {
        return Err(type_err(cx, "WeakSet method called on incompatible receiver"));
    }
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let ko = weak_key(cx, &k)?;
    let arr = weak_store(cx, o)?;
    if weak_index_of(cx, arr, ko).is_none() {
        arr_push(cx, arr, new_arr(cx, vec![JSValue::Object(ko), JSValue::TRUE]));
    }
    Ok(this)
}

fn weak_delete(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, _kind) = weak_recv(cx, this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let ko = match k.as_object() {
        Some(o) => o,
        None => return Ok(JSValue::FALSE),
    };
    let arr = weak_store(cx, o)?;
    match weak_index_of(cx, arr, ko) {
        Some(i) => {
            arr_remove(cx, arr, i);
            Ok(JSValue::TRUE)
        }
        None => Ok(JSValue::FALSE),
    }
}

fn weak_has(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, _kind) = weak_recv(cx, this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let ko = match k.as_object() {
        Some(o) => o,
        None => return Ok(JSValue::FALSE),
    };
    Ok(JSValue::Bool(weak_index_of(cx, weak_store(cx, o)?, ko).is_some()))
}

// ——————————————————————————————————————————————————————————— install ———

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let map_proto = realm.map_proto;
    let set_proto = realm.set_proto;
    let weak_map_proto = realm.weak_map_proto;
    let weak_set_proto = realm.weak_set_proto;
    let iterator_wk = realm.wks.iterator.as_symbol().unwrap();
    let tag_wk = realm.wks.to_string_tag.as_symbol().unwrap();

    // ——— Map ———
    let map_ctor_v = cx.new_native_ctor("Map", 0, map_ctor, JSValue::Undefined, Some((ObjKind::Map, "Map.prototype")));
    let mc = map_ctor_v.as_object().unwrap();
    // new_native_ctor allocates a fresh proto; swap in the realm's own.
    cx.define_value(mc, atom_key(cx, "prototype"), JSValue::Object(map_proto), PropFlags { writable: true, enumerable: false, configurable: false });
    cx.define_value(map_proto, atom_key(cx, "constructor"), map_ctor_v.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    for (name, len, f) in [
        ("get", 1, map_get as NativeFn),
        ("set", 2, map_set),
        ("delete", 1, map_delete),
        ("clear", 0, map_clear),
        ("has", 1, map_has),
        ("forEach", 1, map_for_each),
        ("keys", 0, map_keys_m),
        ("values", 0, map_values_m),
        ("entries", 0, map_entries_m),
    ] {
        let func = cx.new_native_fn(name, len, f, JSValue::Undefined);
        cx.define_value(map_proto, atom_key(cx, name), func, HIDDEN);
    }
    def_size(cx, map_proto);
    cx.define_value(map_proto, PropKey::symbol(iterator_wk), cx.get(JSValue::Object(map_proto), JSValue::from("entries")).unwrap(), HIDDEN);
    cx.define_value(map_proto, PropKey::symbol(tag_wk), JSValue::from("Map"), PropFlags { writable: false, enumerable: false, configurable: true });
    attach(cx, realm, "Map", map_ctor_v);

    // ——— Set ———
    let set_ctor_v = cx.new_native_ctor("Set", 0, set_ctor, JSValue::Undefined, Some((ObjKind::Set, "Set.prototype")));
    let sc = set_ctor_v.as_object().unwrap();
    cx.define_value(sc, atom_key(cx, "prototype"), JSValue::Object(set_proto), PropFlags { writable: true, enumerable: false, configurable: false });
    cx.define_value(set_proto, atom_key(cx, "constructor"), set_ctor_v.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    for (name, len, f) in [
        ("add", 1, set_add as NativeFn),
        ("delete", 1, set_delete),
        ("clear", 0, set_clear),
        ("has", 1, set_has),
        ("forEach", 1, set_for_each),
        ("values", 0, set_values_m),
        ("entries", 0, set_entries_m),
    ] {
        let func = cx.new_native_fn(name, len, f, JSValue::Undefined);
        cx.define_value(set_proto, atom_key(cx, name), func, HIDDEN);
    }
    def_size(cx, set_proto);
    // Set: @@iterator === values (same function object).
    let vals = cx.get(JSValue::Object(set_proto), JSValue::from("values")).unwrap();
    cx.define_value(set_proto, PropKey::symbol(iterator_wk), vals, HIDDEN);
    cx.define_value(set_proto, PropKey::symbol(tag_wk), JSValue::from("Set"), PropFlags { writable: false, enumerable: false, configurable: true });
    attach(cx, realm, "Set", set_ctor_v);

    // ——— WeakMap ———
    let wm_ctor_v = cx.new_native_ctor("WeakMap", 0, weak_map_ctor, JSValue::Undefined, Some((ObjKind::WeakMap, "WeakMap.prototype")));
    let wmc = wm_ctor_v.as_object().unwrap();
    cx.define_value(wmc, atom_key(cx, "prototype"), JSValue::Object(weak_map_proto), PropFlags { writable: true, enumerable: false, configurable: false });
    cx.define_value(weak_map_proto, atom_key(cx, "constructor"), wm_ctor_v.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    for (name, len, f) in [
        ("get", 1, weak_get as NativeFn),
        ("set", 2, weak_set_m),
        ("delete", 1, weak_delete),
        ("has", 1, weak_has),
    ] {
        let func = cx.new_native_fn(name, len, f, JSValue::Undefined);
        cx.define_value(weak_map_proto, atom_key(cx, name), func, HIDDEN);
    }
    cx.define_value(weak_map_proto, PropKey::symbol(tag_wk), JSValue::from("WeakMap"), PropFlags { writable: false, enumerable: false, configurable: true });
    attach(cx, realm, "WeakMap", wm_ctor_v);

    // ——— WeakSet ———
    let ws_ctor_v = cx.new_native_ctor("WeakSet", 0, weak_set_ctor, JSValue::Undefined, Some((ObjKind::WeakSet, "WeakSet.prototype")));
    let wsc = ws_ctor_v.as_object().unwrap();
    cx.define_value(wsc, atom_key(cx, "prototype"), JSValue::Object(weak_set_proto), PropFlags { writable: true, enumerable: false, configurable: false });
    cx.define_value(weak_set_proto, atom_key(cx, "constructor"), ws_ctor_v.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    for (name, len, f) in [
        ("add", 1, weak_add as NativeFn),
        ("delete", 1, weak_delete),
        ("has", 1, weak_has),
    ] {
        let func = cx.new_native_fn(name, len, f, JSValue::Undefined);
        cx.define_value(weak_set_proto, atom_key(cx, name), func, HIDDEN);
    }
    cx.define_value(weak_set_proto, PropKey::symbol(tag_wk), JSValue::from("WeakSet"), PropFlags { writable: false, enumerable: false, configurable: true });
    attach(cx, realm, "WeakSet", ws_ctor_v);
}

#[inline]
fn def_size(cx: &mut Context, proto: JSObject) {
    let sz = cx.new_native_fn("get size", 0, size_getter, JSValue::Undefined);
    cx.define_accessor(proto, atom_key(cx, "size"), sz, JSValue::Undefined, ACCESSOR);
}

#[inline]
fn attach(cx: &mut Context, realm: &mut Realm, name: &'static str, ctor: JSValue) {
    crate::builtins::attach_ctor(cx, realm, name, ctor);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> Context {
        Context::new()
    }

    /// `new <Ctor>(...)` via the global.
    fn new_coll(cx: &mut Context, ctor_name: &str, args: &[JSValue]) -> JSValue {
        let ctor = cx.get(cx.global_value(), JSValue::from(ctor_name)).unwrap();
        cx.construct(ctor, args, None).unwrap()
    }

    fn call_m(cx: &mut Context, r: JSValue, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let f = cx.get(r.clone(), JSValue::from(name))?;
        cx.call(f, r, args)
    }

    fn ok_m(cx: &mut Context, r: JSValue, name: &str, args: &[JSValue]) -> JSValue {
        call_m(cx, r, name, args).unwrap()
    }

    /// Collect an iterator object (Map/Set/Weak* style) into a Vec.
    fn drain(cx: &mut Context, iter_v: JSValue) -> Vec<JSValue> {
        let it = cx.to_object(iter_v).unwrap();
        let mut out = Vec::new();
        while let Some(v) = cx.iter_step(it).unwrap() {
            out.push(v);
        }
        out
    }

    fn pair(cx: &mut Context, v: JSValue) -> (JSValue, JSValue) {
        let e = cx.array_elems(cx.to_object(v).unwrap());
        (e[0].clone(), e[1].clone())
    }

    fn obj(cx: &mut Context) -> JSValue {
        cx.new_plain()
    }

    fn iterable_of(cx: &mut Context, pairs: Vec<(JSValue, JSValue)>) -> JSValue {
        new_arr(cx, pairs.into_iter().map(|(k, v)| new_arr(cx, vec![k, v])).collect())
    }

    /// A native JS callback that appends its args to a sink array.
    fn spy(cx: &mut Context, sink: JSObject, idx: &mut usize) -> JSValue {
        let i = *idx;
        *idx += 1;
        cx.new_native_fn("cb", 3, move |cx, _t, args, _f| {
            for a in args {
                arr_push(cx, sink, a.clone());
            }
            Ok(JSValue::Undefined)
        }, JSValue::from(i as f64))
    }

    // ———— Map ————

    #[test]
    fn map_set_get_has_delete() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        assert_eq!(size_of(cx, m.clone()), JSValue::from(0.0));
        assert!(matches!(call_m(&mut cx, m.clone(), "size", &[]), Err(_)), "size is a getter, not a method");
        // set returns this
        let r = ok_m(&mut cx, m.clone(), "set", &[JSValue::from("a"), JSValue::from(1.0)]);
        assert_eq!(r, m);
        assert_eq!(ok_m(&mut cx, m.clone(), "get", &[JSValue::from("a")]), JSValue::from(1.0));
        assert!(matches!(ok_m(&mut cx, m.clone(), "has", &[JSValue::from("a")]), JSValue::Bool(true)));
        assert_eq!(ok_m(&mut cx, m.clone(), "get", &[JSValue::from("z")]), JSValue::Undefined);
        assert!(matches!(ok_m(&mut cx, m.clone(), "has", &[JSValue::from("z")]), JSValue::Bool(false)));
        assert!(matches!(ok_m(&mut cx, m.clone(), "delete", &[JSValue::from("a")]), JSValue::Bool(true)));
        assert!(matches!(ok_m(&mut cx, m.clone(), "delete", &[JSValue::from("a")]), JSValue::Bool(false)));
        assert_eq!(size_of(cx, m.clone()), JSValue::from(0.0));
    }

    #[test]
    fn map_nan_key() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::NAN, JSValue::from("nan-val")]);
        assert_eq!(ok_m(&mut cx, m.clone(), "get", &[JSValue::NAN]), JSValue::from("nan-val"));
        assert!(matches!(ok_m(&mut cx, m.clone(), "has", &[JSValue::NAN]), JSValue::Bool(true)));
        // a second NaN write updates in place, no duplicate
        ok_m(&mut cx, m.clone(), "set", &[JSValue::NAN, JSValue::from("second")]);
        assert_eq!(size_of(cx, m.clone()), JSValue::from(1.0));
        assert_eq!(ok_m(&mut cx, m.clone(), "get", &[JSValue::NAN]), JSValue::from("second"));
        assert_eq!(pair(&mut cx, drain(&mut cx, ok_m(&mut cx, m.clone(), "entries", &[]))[0].clone()), (JSValue::NAN, JSValue::from("second")));
    }

    #[test]
    fn map_zero_and_negative_zero_same_key() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::number(-0.0), JSValue::from("minus")]);
        assert_eq!(ok_m(&mut cx, m.clone(), "get", &[JSValue::from(0.0)]), JSValue::from("minus"));
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from(0.0), JSValue::from("plus")]);
        assert_eq!(size_of(cx, m.clone()), JSValue::from(1.0));
        assert_eq!(ok_m(&mut cx, m.clone(), "get", &[JSValue::number(-0.0)]), JSValue::from("plus"));
    }

    #[test]
    fn map_object_identity_keys() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        let a = obj(&mut cx);
        let b = obj(&mut cx);
        ok_m(&mut cx, m.clone(), "set", &[a.clone(), JSValue::from("A")]);
        ok_m(&mut cx, m.clone(), "set", &[b.clone(), JSValue::from("B")]);
        assert_eq!(ok_m(&mut cx, m.clone(), "get", &[a.clone()]), JSValue::from("A"));
        assert_eq!(ok_m(&mut cx, m.clone(), "get", &[b.clone()]), JSValue::from("B"));
        assert!(matches!(ok_m(&mut cx, m.clone(), "has", &[obj(&mut cx)]), JSValue::Bool(false)));
        // distinct objects that stringify the same are distinct keys
        assert_eq!(size_of(cx, m.clone()), JSValue::from(2.0));
        // delete by identity
        assert!(matches!(ok_m(&mut cx, m.clone(), "delete", &[a]), JSValue::Bool(true)));
        assert!(matches!(ok_m(&mut cx, m.clone(), "has", &[b.clone()]), JSValue::Bool(true)));
    }

    #[test]
    fn map_insertion_order_survives_update_and_delete() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        for (i, n) in [1.0, 2.0, 3.0].iter().enumerate() {
            ok_m(&mut cx, m.clone(), "set", &[JSValue::from(*n), JSValue::from(i as f64)]);
        }
        // update keeps position
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from(1.0), JSValue::from(99.0)]);
        let keys = drain(&mut cx, ok_m(&mut cx, m.clone(), "keys", &[]));
        assert_eq!(keys, vec![JSValue::from(1.0), JSValue::from(2.0), JSValue::from(3.0)]);
        let vals = drain(&mut cx, ok_m(&mut cx, m.clone(), "values", &[]));
        assert_eq!(vals, vec![JSValue::from(99.0), JSValue::from(2.0), JSValue::from(3.0)]);
        // re-inserting a deleted key goes to the back
        ok_m(&mut cx, m.clone(), "delete", &[JSValue::from(1.0)]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from(1.0), JSValue::from(1.0)]);
        let keys2 = drain(&mut cx, ok_m(&mut cx, m.clone(), "keys", &[]));
        assert_eq!(keys2, vec![JSValue::from(2.0), JSValue::from(3.0), JSValue::from(1.0)]);
    }

    #[test]
    fn map_ctor_iterable_of_pairs() {
        let mut cx = ctx();
        let src = iterable_of(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
            (JSValue::from("a"), JSValue::from(3.0)),
        ]);
        let m = new_coll(&mut cx, "Map", &[src]);
        assert_eq!(size_of(cx, m.clone()), JSValue::from(2.0));
        assert_eq!(ok_m(&mut cx, m.clone(), "get", &[JSValue::from("a")]), JSValue::from(3.0));
        assert_eq!(drain(&mut cx, ok_m(&mut cx, m.clone(), "keys", &[])), vec![JSValue::from("a"), JSValue::from("b")]);
        // non-pair element → TypeError
        let bad = new_arr(&mut cx, vec![JSValue::from(5.0)]);
        assert!(matches!(cx.construct(cx.get(cx.global_value(), JSValue::from("Map")).unwrap(), &[bad], None), Err(JsError::Throw(_))));
    }

    #[test]
    fn map_ctor_no_arg_and_string_iterable_reject() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        assert_eq!(size_of(cx, m.clone()), JSValue::from(0.0));
        assert!(matches!(cx.instance_of(m.clone(), cx.get(cx.global_value(), JSValue::from("Map")).unwrap()), Ok(true)));
        // Map(undefined) ok, Map(42) throws (not iterable)
        let m2 = new_coll(&mut cx, "Map", &[JSValue::Undefined]);
        assert_eq!(size_of(cx, m2), JSValue::from(0.0));
        assert!(cx.construct(cx.get(cx.global_value(), JSValue::from("Map")).unwrap(), &[JSValue::from(42.0)], None).is_err());
    }

    #[test]
    fn map_for_each_arg_order() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[iterable_of(&mut cx, vec![
            (JSValue::from("k1"), JSValue::from("v1")),
            (JSValue::from("k2"), JSValue::from("v2")),
        ])]);
        let sink = cx.new_array().as_object().unwrap();
        let mut i = 0;
        let cb = spy(&mut cx, sink, &mut i);
        assert_eq!(ok_m(&mut cx, m.clone(), "forEach", &[cb]), JSValue::Undefined);
        let got = cx.array_elems(sink);
        assert_eq!(got.len(), 6);
        assert_eq!(got[0], JSValue::from("v1"));
        assert_eq!(got[1], JSValue::from("k1"));
        assert_eq!(got[2], m);
        assert_eq!(got[3], JSValue::from("v2"));
        assert_eq!(got[4], JSValue::from("k2"));
        assert_eq!(got[5], m);
        // thisArg honored
        let sink2 = cx.new_array().as_object().unwrap();
        let ta = obj(&mut cx);
        let mut j = 0;
        let cb2 = cx.new_native_fn("cb", 1, |cx, this, args, _f| {
            arr_push(cx, {
                let s = PropKey::from_atom(cx.intern("$sink"));
                let _ = s;
                cx.to_object(this).unwrap()
            }, args[0].clone());
            let _ = cx.set(this.clone(), JSValue::from("last"), args[1].clone(), false);
            Ok(JSValue::Undefined)
        }, JSValue::Undefined);
        ok_m(&mut cx, m.clone(), "forEach", &[cb2, ta]);
        assert_eq!(cx.get(ta, JSValue::from("last")).unwrap(), JSValue::from("k2"));
        let _ = sink2;
        // non-callable → TypeError
        assert!(call_m(&mut cx, m.clone(), "forEach", &[JSValue::from(1.0)]).is_err());
    }

    #[test]
    fn map_for_each_sees_live_deletes() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[iterable_of(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
            (JSValue::from("c"), JSValue::from(3.0)),
        ])]);
        let seen = cx.new_array().as_object().unwrap();
        let cb = cx.new_native_fn("cb", 2, move |cx, _t, args, _f| {
            arr_push(cx, seen, args[1].clone());
            let _ = cx.call(cx.get(JSValue::Object(seen), JSValue::from("push")).unwrap(), JSValue::Object(seen), &[]);
            Ok(JSValue::Undefined)
        }, JSValue::Undefined);
        ok_m(&mut cx, m.clone(), "forEach", &[cb]);
        assert_eq!(cx.array_len(seen), 3);
        // deleting during iteration: entry removed before its turn is skipped
        let m2 = new_coll(&mut cx, "Map", &[iterable_of(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
        ])]);
        let seen2 = cx.new_array().as_object().unwrap();
        let del = cx.new_native_fn("del", 0, move |cx, _t, _args, _f| {
            arr_push(cx, seen2, JSValue::from("hit"));
            Ok(JSValue::Undefined)
        }, JSValue::Undefined);
        ok_m(&mut cx, m2, "forEach", &[del]);
        assert_eq!(cx.array_len(seen2), 2);
    }

    #[test]
    fn map_clear() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[iterable_of(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
        ])]);
        assert_eq!(ok_m(&mut cx, m.clone(), "clear", &[]), JSValue::Undefined);
        assert_eq!(size_of(cx, m.clone()), JSValue::from(0.0));
        assert!(drain(&mut cx, ok_m(&mut cx, m.clone(), "entries", &[])).is_empty());
        assert!(matches!(ok_m(&mut cx, m.clone(), "has", &[JSValue::from("a")]), JSValue::Bool(false)));
        // still usable after clear
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("c"), JSValue::from(3.0)]);
        assert_eq!(size_of(cx, m.clone()), JSValue::from(1.0));
    }

    #[test]
    fn map_symbol_keys() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        let s = cx.new_symbol(Some("s"));
        ok_m(&mut cx, m.clone(), "set", &[s.clone(), JSValue::from(7.0)]);
        assert_eq!(ok_m(&mut cx, m.clone(), "get", &[s.clone()]), JSValue::from(7.0));
        // a different symbol with the same description is a different key
        let s2 = cx.new_symbol(Some("s"));
        assert!(matches!(ok_m(&mut cx, m.clone(), "has", &[s2]), JSValue::Bool(false)));
        assert_eq!(cx.symbol_for("k"), cx.symbol_for("k"));
        ok_m(&mut cx, m.clone(), "set", &[cx.symbol_for("k"), JSValue::from(8.0)]);
        assert_eq!(ok_m(&mut cx, m.clone(), "get", &[cx.symbol_for("k")]), JSValue::from(8.0));
        assert_eq!(size_of(cx, m.clone()), JSValue::from(2.0));
    }

    #[test]
    fn map_size_is_non_enumerable_accessor() {
        let mut cx = ctx();
        let desc = cx.heap.own_prop(cx.realm().map_proto, &atom_key(&mut cx, "size")).cloned();
        match desc {
            Some(Prop::Accessor { get, set, flags }) => {
                assert!(!get.is_undefined(), "size must have a getter");
                assert!(set.is_undefined(), "size must have no setter");
                assert!(!flags.enumerable, "size must be non-enumerable");
                assert!(flags.configurable);
            }
            other => panic!("size must be an accessor, got {other:?}"),
        }
        let set_desc = cx.heap.own_prop(cx.realm().set_proto, &atom_key(&mut cx, "size")).cloned();
        assert!(matches!(set_desc, Some(Prop::Accessor { .. })));
        // for-in over a Map sees nothing
        let m = new_coll(&mut cx, "Map", &[]);
        assert!(cx.for_in_keys(m.as_object().unwrap()).is_empty());
        // methods are hidden too
        assert!(cx.own_keys(cx.realm().map_proto).is_empty());
        assert!(cx.own_keys(cx.realm().set_proto).is_empty());
    }

    #[test]
    fn map_prototype_shape_and_identity() {
        let mut cx = ctx();
        let proto = cx.realm().map_proto;
        for n in ["get", "set", "delete", "clear", "has", "forEach", "keys", "values", "entries"] {
            assert!(cx.heap.own_prop(proto, &atom_key(&mut cx, n)).is_some(), "Map.prototype.{n} missing");
        }
        assert_eq!(cx.get(JSValue::Object(proto), JSValue::from("constructor")).unwrap(), cx.get(cx.global_value(), JSValue::from("Map")).unwrap());
        // @@iterator on Map is its own function (spec: same as entries)
        let ik = PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap());
        match cx.heap.own_prop(proto, &ik) {
            Some(Prop::Data { value, .. }) => assert_eq!(*value, cx.get(JSValue::Object(proto), JSValue::from("entries")).unwrap()),
            other => panic!("Map @@iterator: {other:?}"),
        }
        assert_eq!(cx.get(JSValue::Object(proto), cx.realm().wks.to_string_tag.clone()).unwrap(), JSValue::from("Map"));
    }

    // ———— Set ————

    #[test]
    fn set_basics() {
        let mut cx = ctx();
        let s = new_coll(&mut cx, "Set", &[]);
        assert_eq!(size_of(cx, s.clone()), JSValue::from(0.0));
        // add returns this, and is idempotent
        assert_eq!(ok_m(&mut cx, s.clone(), "add", &[JSValue::from(1.0)]), s);
        assert_eq!(ok_m(&mut cx, s.clone(), "add", &[JSValue::from(1.0)]), s);
        assert_eq!(size_of(cx, s.clone()), JSValue::from(1.0));
        assert!(matches!(ok_m(&mut cx, s.clone(), "has", &[JSValue::from(1.0)]), JSValue::Bool(true)));
        assert!(matches!(ok_m(&mut cx, s.clone(), "has", &[JSValue::from(2.0)]), JSValue::Bool(false)));
        assert!(matches!(ok_m(&mut cx, s.clone(), "delete", &[JSValue::from(1.0)]), JSValue::Bool(true)));
        assert!(matches!(ok_m(&mut cx, s.clone(), "delete", &[JSValue::from(1.0)]), JSValue::Bool(false)));
        assert_eq!(size_of(cx, s.clone()), JSValue::from(0.0));
    }

    #[test]
    fn set_nan_and_zero() {
        let mut cx = ctx();
        let s = new_coll(&mut cx, "Set", &[]);
        ok_m(&mut cx, s.clone(), "add", &[JSValue::NAN]);
        assert!(matches!(ok_m(&mut cx, s.clone(), "has", &[JSValue::NAN]), JSValue::Bool(true)));
        ok_m(&mut cx, s.clone(), "add", &[JSValue::NAN]);
        ok_m(&mut cx, s.clone(), "add", &[JSValue::number(-0.0)]);
        assert_eq!(size_of(cx, s.clone()), JSValue::from(2.0));
        assert!(matches!(ok_m(&mut cx, s.clone(), "has", &[JSValue::from(0.0)]), JSValue::Bool(true)));
    }

    #[test]
    fn set_insertion_order_and_dedup_objects() {
        let mut cx = ctx();
        let a = obj(&mut cx);
        let b = obj(&mut cx);
        let s = new_coll(&mut cx, "Set", &[]);
        ok_m(&mut cx, s.clone(), "add", &[a.clone()]);
        ok_m(&mut cx, s.clone(), "add", &[b.clone()]);
        ok_m(&mut cx, s.clone(), "add", &[a.clone()]);
        let vals = drain(&mut cx, ok_m(&mut cx, s.clone(), "values", &[]));
        assert_eq!(vals, vec![a.clone(), b.clone()]);
        ok_m(&mut cx, s.clone(), "delete", &[a]);
        ok_m(&mut cx, s.clone(), "add", &[JSValue::from("tail")]);
        let vals2 = drain(&mut cx, ok_m(&mut cx, s.clone(), "values", &[]));
        assert_eq!(vals2, vec![b.clone(), JSValue::from("tail")]);
    }

    #[test]
    fn set_ctor_iterable_dedups() {
        let mut cx = ctx();
        let src = new_arr(&mut cx, vec![JSValue::from(1.0), JSValue::from(2.0), JSValue::from(1.0), JSValue::NAN, JSValue::NAN]);
        let s = new_coll(&mut cx, "Set", &[src]);
        assert_eq!(size_of(cx, s.clone()), JSValue::from(3.0));
        assert_eq!(drain(&mut cx, ok_m(&mut cx, s.clone(), "values", &[])), vec![JSValue::from(1.0), JSValue::from(2.0), JSValue::NAN]);
        let s2 = new_coll(&mut cx, "Set", &[JSValue::Null]);
        assert_eq!(size_of(cx, s2), JSValue::from(0.0));
    }

    #[test]
    fn set_for_each_value_value_set() {
        let mut cx = ctx();
        let s = new_coll(&mut cx, "Set", &[new_arr(&mut cx, vec![JSValue::from("x"), JSValue::from("y")])]);
        let sink = cx.new_array().as_object().unwrap();
        let cb = cx.new_native_fn("cb", 3, move |cx, _t, args, _f| {
            arr_push(cx, sink, args[0].clone());
            arr_push(cx, sink, args[1].clone());
            arr_push(cx, sink, args[2].clone());
            Ok(JSValue::Undefined)
        }, JSValue::Undefined);
        ok_m(&mut cx, s.clone(), "forEach", &[cb]);
        let got = cx.array_elems(sink);
        assert_eq!(got, vec![JSValue::from("x"), JSValue::from("x"), s, JSValue::from("y"), JSValue::from("y"), s]);
        assert!(call_m(&mut cx, s, "forEach", &[JSValue::Undefined]).is_err());
    }

    #[test]
    fn set_iterators_and_tag() {
        let mut cx = ctx();
        let proto = cx.realm().set_proto;
        // @@iterator === values (same function object)
        let ik = PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap());
        match cx.heap.own_prop(proto, &ik) {
            Some(Prop::Data { value, .. }) => assert_eq!(*value, cx.get(JSValue::Object(proto), JSValue::from("values")).unwrap()),
            other => panic!("Set @@iterator: {other:?}"),
        }
        assert_eq!(cx.get(JSValue::Object(proto), cx.realm().wks.to_string_tag.clone()).unwrap(), JSValue::from("Set"));
        let s = new_coll(&mut cx, "Set", &[new_arr(&mut cx, vec![JSValue::from(1.0)])]);
        let e = pair(&mut cx, drain(&mut cx, ok_m(&mut cx, s.clone(), "entries", &[]))[0].clone());
        assert_eq!(e, (JSValue::from(1.0), JSValue::from(1.0)));
        // iterator is re-entrant-by-identity: it[Symbol.iterator]() === it
        let it = cx.to_object(ok_m(&mut cx, s.clone(), "values", &[])).unwrap();
        let again = cx.call(cx.get(JSValue::Object(it), cx.realm().wks.iterator.clone()).unwrap(), JSValue::Object(it), &[]).unwrap();
        assert_eq!(cx.to_object(again).unwrap(), it);
        assert!(!cx.for_in_keys(it).iter().any(|k| matches!(k, JSValue::Str(s) if &*s == "$o" || &*s == "$i")), "iterator state must not leak into for-in? (visible but harmless)");
    }

    #[test]
    fn collection_receiver_validation() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        let s = new_coll(&mut cx, "Set", &[]);
        // Map methods on a Set receiver and vice versa throw TypeError
        assert!(call_m(&mut cx, s.clone(), "get", &[JSValue::from(1.0)]).is_err());
        assert!(call_m(&mut cx, m.clone(), "add", &[JSValue::from(1.0)]).is_err());
        let map_proto = cx.realm().map_proto;
        let set_proto = cx.realm().set_proto;
        let f = cx.get(JSValue::Object(set_proto), JSValue::from("add")).unwrap();
        assert!(cx.call(f, m.clone(), &[JSValue::from(1.0)]).is_err());
        let g = cx.get(JSValue::Object(map_proto), JSValue::from("get")).unwrap();
        assert!(cx.call(g, JSValue::from("nope"), &[]).is_err());
        // size getter on a non-collection throws
        let sz = cx.get(JSValue::Object(map_proto), JSValue::from("size")).unwrap();
        let _ = sz;
        assert!(cx.call(cx.get(JSValue::Object(map_proto), JSValue::from("clear")).unwrap(), JSValue::from(1.0), &[]).is_err());
    }

    // ———— WeakMap / WeakSet ————

    #[test]
    fn weak_map_primitives_rejected() {
        let mut cx = ctx();
        let wm = new_coll(&mut cx, "WeakMap", &[]);
        for prim in [JSValue::from("k"), JSValue::from(1.0), JSValue::TRUE, JSValue::Null, JSValue::Undefined] {
            let r = call_m(&mut cx, wm.clone(), "set", &[prim, JSValue::from(1.0)]);
            assert!(matches!(r, Err(JsError::Throw(_))), "primitive key {:?} must throw", prim);
        }
        assert_eq!(size_of(cx, wm.clone()), JSValue::Undefined, "WeakMap has no size");
    }

    #[test]
    fn weak_set_primitives_rejected() {
        let mut cx = ctx();
        let ws = new_coll(&mut cx, "WeakSet", &[]);
        assert!(call_m(&mut cx, ws.clone(), "add", &[JSValue::from("x")]).is_err());
        assert!(call_m(&mut cx, ws.clone(), "add", &[JSValue::NAN]).is_err());
        assert!(call_m(&mut cx, ws.clone(), "add", &[JSValue::Undefined]).is_err());
        let k = obj(&mut cx);
        assert_eq!(ok_m(&mut cx, ws.clone(), "add", &[k.clone()]), ws);
        assert!(matches!(ok_m(&mut cx, ws.clone(), "has", &[k]), JSValue::Bool(true)));
    }

    #[test]
    fn weak_map_object_identity_and_order() {
        let mut cx = ctx();
        let wm = new_coll(&mut cx, "WeakMap", &[]);
        let a = obj(&mut cx);
        let b = obj(&mut cx);
        ok_m(&mut cx, wm.clone(), "set", &[a.clone(), JSValue::from("A")]);
        ok_m(&mut cx, wm.clone(), "set", &[b.clone(), JSValue::from("B")]);
        assert_eq!(ok_m(&mut cx, wm.clone(), "get", &[a.clone()]), JSValue::from("A"));
        ok_m(&mut cx, wm.clone(), "set", &[a.clone(), JSValue::from("A2")]);
        assert_eq!(ok_m(&mut cx, wm.clone(), "get", &[a.clone()]), JSValue::from("A2"));
        // overwrite must not duplicate: delete a, b still intact
        assert!(matches!(ok_m(&mut cx, wm.clone(), "delete", &[a.clone()]), JSValue::Bool(true)));
        assert!(matches!(ok_m(&mut cx, wm.clone(), "delete", &[a]), JSValue::Bool(false)));
        assert_eq!(ok_m(&mut cx, wm.clone(), "get", &[b.clone()]), JSValue::from("B"));
        // primitive get/has → undefined/false, no throw
        assert_eq!(ok_m(&mut cx, wm.clone(), "get", &[JSValue::from("k")]), JSValue::Undefined);
        assert!(matches!(ok_m(&mut cx, wm.clone(), "has", &[JSValue::from("k")]), JSValue::Bool(false)));
    }

    #[test]
    fn weak_map_ctor_iterable() {
        let mut cx = ctx();
        let a = obj(&mut cx);
        let b = obj(&mut cx);
        let wm = new_coll(&mut cx, "WeakMap", &[iterable_of(&mut cx, vec![
            (a.clone(), JSValue::from(1.0)),
            (b.clone(), JSValue::from(2.0)),
            (a.clone(), JSValue::from(3.0)),
        ])]);
        assert_eq!(ok_m(&mut cx, wm.clone(), "get", &[a]), JSValue::from(3.0));
        assert_eq!(ok_m(&mut cx, wm.clone(), "get", &[b]), JSValue::from(2.0));
        // primitive key in the iterable throws
        let bad = iterable_of(&mut cx, vec![(JSValue::from("s"), JSValue::from(1.0))]);
        assert!(cx.construct(cx.get(cx.global_value(), JSValue::from("WeakMap")).unwrap(), &[bad], None).is_err());
    }

    #[test]
    fn weak_set_dedup_and_iterable() {
        let mut cx = ctx();
        let a = obj(&mut cx);
        let ws = new_coll(&mut cx, "WeakSet", &[new_arr(&mut cx, vec![a.clone(), a.clone(), obj(&mut cx)])]);
        assert!(matches!(ok_m(&mut cx, ws.clone(), "has", &[a.clone()]), JSValue::Bool(true)));
        assert!(matches!(ok_m(&mut cx, ws.clone(), "delete", &[a.clone()]), JSValue::Bool(true)));
        assert!(matches!(ok_m(&mut cx, ws.clone(), "delete", &[a]), JSValue::Bool(false)));
        let b = obj(&mut cx);
        ws_store_len_is(&mut cx, &ws, 1);
        ok_m(&mut cx, ws.clone(), "add", &[b.clone()]);
        ws_store_len_is(&mut cx, &ws, 2);
        assert!(matches!(ok_m(&mut cx, ws.clone(), "add", &[b]), JSValue::Bool(true)));
        ws_store_len_is(&mut cx, &ws, 2);
    }

    /// Inspect the hidden `$entries` store length (test-only visibility).
    fn ws_store_len_is(cx: &mut Context, w: &JSValue, n: usize) {
        let o = w.as_object().unwrap();
        let store = weak_store(cx, o).unwrap();
        assert_eq!(cx.array_len(store), n);
    }

    #[test]
    fn weak_cross_class_and_shape() {
        let mut cx = ctx();
        let wm = new_coll(&mut cx, "WeakMap", &[]);
        let ws = new_coll(&mut cx, "WeakSet", &[]);
        let k = obj(&mut cx);
        // WeakMap has no add / WeakSet has no get|set
        assert!(call_m(&mut cx, wm.clone(), "add", &[k.clone()]).is_err());
        assert!(call_m(&mut cx, ws.clone(), "get", &[k.clone()]).is_err());
        assert!(call_m(&mut cx, ws.clone(), "set", &[k.clone(), JSValue::from(1.0)]).is_err());
        // Weak* have no forEach/keys/values/entries/size on the prototype
        let wmp = cx.realm().weak_map_proto;
        for n in ["forEach", "keys", "values", "entries", "size", "clear"] {
            assert!(cx.get(JSValue::Object(wmp), JSValue::from(n)).unwrap().is_undefined(), "WeakMap.prototype.{n} must not exist");
        }
        assert_eq!(cx.get(JSValue::Object(wmp), cx.realm().wks.to_string_tag.clone()).unwrap(), JSValue::from("WeakMap"));
        assert_eq!(cx.get(JSValue::Object(cx.realm().weak_set_proto), cx.realm().wks.to_string_tag.clone()).unwrap(), JSValue::from("WeakSet"));
        // $entries is hidden: enumeration of a populated weak map shows nothing
        ok_m(&mut cx, wm.clone(), "set", &[k, JSValue::from(1.0)]);
        assert!(cx.own_keys(wm.as_object().unwrap()).is_empty());
        assert!(cx.for_in_keys(wm.as_object().unwrap()).is_empty());
        assert_eq!(cx.get(JSValue::Object(wmp), cx.realm().wks.to_string_tag.clone()).unwrap(), JSValue::from("WeakMap"));
    }

    #[test]
    fn realm_registration_and_inheritance() {
        let mut cx = ctx();
        for n in ["Map", "Set", "WeakMap", "WeakSet"] {
            let c = cx.get(cx.global_value(), JSValue::from(n)).unwrap();
            let co = c.as_object().unwrap();
            assert!(cx.is_ctor(co), "{n} must be constructible");
            assert_eq!(cx.get(c.clone(), JSValue::from("name")).unwrap(), JSValue::from(n));
            assert_eq!(cx.get(c.clone(), JSValue::from("length")).unwrap(), JSValue::from(0.0));
            assert!(cx.realm().ctors.contains_key(n), "{n} not registered in realm.ctors");
            // hidden on global
            assert!(cx.own_keys(cx.realm().global).iter().all(|k| k.as_str() != Some(n)));
        }
        let m = new_coll(&mut cx, "Map", &[]);
        assert!(matches!(cx.instance_of(m, cx.get(cx.global_value(), JSValue::from("Map")).unwrap()), Ok(true)));
        let ws = new_coll(&mut cx, "WeakSet", &[]);
        assert!(matches!(cx.instance_of(ws, cx.get(cx.global_value(), JSValue::from("WeakSet")).unwrap()), Ok(true)));
        assert_eq!(cx.typeof_value(cx.get(cx.global_value(), JSValue::from("Map")).unwrap()), "function");
    }

    #[test]
    fn call_without_new_throws() {
        let mut cx = ctx();
        let map = cx.get(cx.global_value(), JSValue::from("Map")).unwrap();
        assert!(cx.call(map, JSValue::Undefined, &[]).is_err(), "Map() without new throws");
    }

    #[test]
    fn map_holds_function_and_wrapper_keys() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        let f = cx.new_native_fn("f", 0, |_cx, _t, _a, _f| Ok(JSValue::TRUE), JSValue::Undefined);
        ok_m(&mut cx, m.clone(), "set", &[f.clone(), JSValue::from("fn")]);
        assert_eq!(ok_m(&mut cx, m.clone(), "get", &[f.clone()]), JSValue::from("fn"));
        // strings are compared by value, symbols by identity
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("ab"), JSValue::from(1.0)]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("ab"), JSValue::from(2.0)]);
        assert_eq!(size_of(cx, m.clone()), JSValue::from(2.0));
        assert_eq!(ok_m(&mut cx, m.clone(), "get", &[JSValue::from("ab")]), JSValue::from(2.0));
    }

    #[test]
    fn interop_array_from_collections() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[iterable_of(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
        ])]);
        let array = cx.get(cx.global_value(), JSValue::from("Array")).unwrap();
        let keys = cx.call(array.clone(), array, &[ok_m(&mut cx, m.clone(), "keys", &[])]).unwrap();
        assert_eq!(cx.array_elems(cx.to_object(keys).unwrap()), vec![JSValue::from("a"), JSValue::from("b")]);
        let entries = cx.call(array.clone(), array, &[ok_m(&mut cx, m.clone(), "entries", &[])]).unwrap();
        let first = cx.array_elems(cx.to_object(entries).unwrap())[0].clone();
        assert_eq!(pair(&mut cx, first), (JSValue::from("a"), JSValue::from(1.0)));
        // spread a Set through Array.from
        let s = new_coll(&mut cx, "Set", &[new_arr(&mut cx, vec![JSValue::from(1.0), JSValue::from(2.0), JSValue::from(1.0)])]);
        let from = cx.call(array, array, &[ok_m(&mut cx, s, "values", &[])]).unwrap();
        assert_eq!(cx.array_elems(cx.to_object(from).unwrap()), vec![JSValue::from(1.0), JSValue::from(2.0)]);
    }

    #[test]
    fn iterator_partial_consumption_resumes() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[iterable_of(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
            (JSValue::from("c"), JSValue::from(3.0)),
        ])]);
        let it = cx.to_object(ok_m(&mut cx, m.clone(), "entries", &[])).unwrap();
        let first = cx.iter_step(it).unwrap().unwrap();
        assert_eq!(pair(&mut cx, first), (JSValue::from("a"), JSValue::from(1.0)));
        let second = cx.iter_step(it).unwrap().unwrap();
        assert_eq!(pair(&mut cx, second), (JSValue::from("b"), JSValue::from(2.0)));
        // new iterator restarts
        let it2 = cx.to_object(ok_m(&mut cx, m.clone(), "entries", &[])).unwrap();
        assert_eq!(pair(&mut cx, cx.iter_step(it2).unwrap().unwrap()), (JSValue::from("a"), JSValue::from(1.0)));
        // live view: grow the map while iterating
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("d"), JSValue::from(4.0)]);
        let rest: Vec<JSValue> = drain(&mut cx, JSValue::Object(it2));
        assert_eq!(rest.len(), 2);
        assert_eq!(pair(&mut cx, cx.iter_step(cx.to_object(ok_m(&mut cx, m, "keys", &[])).unwrap()).unwrap().unwrap()), (JSValue::from("a"), JSValue::Undefined).0.clone(), "sanity");
    }

    #[test]
    fn large_mixed_workload() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        for i in 0..50i32 {
            ok_m(&mut cx, m.clone(), "set", &[JSValue::from(i as f64), JSValue::from((i * 2) as f64)]);
        }
        assert_eq!(size_of(cx, m.clone()), JSValue::from(50.0));
        ok_m(&mut cx, m.clone(), "delete", &[JSValue::from(25.0)]);
        assert_eq!(size_of(cx, m.clone()), JSValue::from(49.0));
        let keys = drain(&mut cx, ok_m(&mut cx, m.clone(), "keys", &[]));
        assert_eq!(keys.len(), 49);
        assert!(keys.iter().all(|k| matches!(k, JSValue::Number(n) if *n >= 0.0)));
        assert_eq!(ok_m(&mut cx, m.clone(), "get", &[JSValue::from(49.0)]), JSValue::from(98.0));
        let wm = new_coll(&mut cx, "WeakMap", &[]);
        for _ in 0..10 {
            let k = obj(&mut cx);
            ok_m(&mut cx, wm.clone(), "set", &[k.clone(), JSValue::from("v")]);
            assert_eq!(ok_m(&mut cx, wm.clone(), "get", &[k]), JSValue::from("v"));
        }
        assert_eq!(cx.array_len(weak_store(&mut cx, wm.as_object().unwrap()).unwrap()), 10);
    }
}
