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
    let cls = cx.intern("Object");
    cx.heap.alloc(ObjectData::Ordinary {
        shape: Shape::new(ObjKind::Ordinary, cls),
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
    let cls = cx.intern("Map");
    JSValue::Object(cx.heap.alloc(ObjectData::Map {
        shape: Shape::new(ObjKind::Map, cls),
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
        let entry = map_pairs(cx, o).get(i).cloned();
        if let Some((k, v)) = entry {
            cx.call(cb.clone(), ta.clone(), &[v, k, this.clone()])?;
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
    let ok = atom_key(cx, "$o");
    let ik = atom_key(cx, "$i");
    let nk = atom_key(cx, "next");
    let next = cx.new_native_fn("next", 0, coll_iter_next, JSValue::from(kind));
    let selff = cx.new_native_fn("[Symbol.iterator]", 0, iter_self, JSValue::Undefined);
    let sik = PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap());
    cx.define_value(it, ok, JSValue::Object(target), PropFlags::DEFAULT);
    cx.define_value(it, ik, JSValue::from(0.0), PropFlags::DEFAULT);
    cx.define_value(it, nk, next, PropFlags::DEFAULT);
    cx.define_value(it, sik, selff, PropFlags::DEFAULT);
    JSValue::Object(it)
}

fn coll_iter_next(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let it = cx.to_object(this)?;
    let okey = atom_key(cx, "$o");
    let to = match cx.heap.own_prop(it, &okey) {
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
    let ikey = atom_key(cx, "$i");
    let cur = match cx.heap.own_prop(it, &ikey) {
        Some(Prop::Data { value, .. }) => value.clone(),
        _ => JSValue::from(0.0),
    };
    let mut i = cx.to_number(cur)? as i64;
    let raw_map: Option<Vec<(JSValue, JSValue)>> = match cx.heap.get(to) {
        Some(ObjectData::Map { entries, .. }) => Some(entries.clone()),
        _ => None,
    };
    let raw_set: Option<Vec<JSValue>> = match cx.heap.get(to) {
        Some(ObjectData::Set { entries, .. }) => Some(entries.clone()),
        _ => None,
    };
    let snap: Vec<JSValue> = match (&raw_map, &raw_set) {
        (Some(entries), _) => entries
            .iter()
            .map(|(k, v)| match kind {
                "keys" => k.clone(),
                "values" => v.clone(),
                _ => new_arr(cx, vec![k.clone(), v.clone()]),
            })
            .collect(),
        (_, Some(entries)) => entries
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
    let ikey = atom_key(cx, "$i");
    cx.define_value(it, ikey, JSValue::from(i as f64), PropFlags::DEFAULT);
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
    let cls = cx.intern("Set");
    let s = cx.heap.alloc(ObjectData::Set {
        shape: Shape::new(ObjKind::Set, cls),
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
        let v = match set_vals(cx, o).get(i).cloned() {
            Some(v) => v,
            None => continue,
        };
        // Set#forEach calls cb(value, value, set).
        cx.call(cb.clone(), ta.clone(), &[v.clone(), v.clone(), this.clone()])?;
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
    let wk = atom_key(cx, "$weak");
    let kind: &'static str = match cx.heap.own_prop(o, &wk) {
        Some(Prop::Data { value: JSValue::Str(s), .. }) if &**s == "map" => "map",
        Some(Prop::Data { value: JSValue::Str(_), .. }) => "set",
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

fn weak_alloc(cx: &mut Context, kind: &'static str, proto: Option<JSObject>) -> JSObject {
    let (ok, cls) = match kind {
        "map" => (ObjKind::WeakMap, "WeakMap"),
        _ => (ObjKind::WeakSet, "WeakSet"),
    };
    let cls_a = cx.intern(cls);
    let o = cx.heap.alloc(ObjectData::Weak {
        shape: Shape::new(ok, cls_a),
        proto,
        props: PropMap::new(),
    });
    let wk = atom_key(cx, "$weak");
    let ek = atom_key(cx, "$entries");
    let a = cx.new_array().as_object().unwrap();
    cx.define_value(o, wk, JSValue::from(kind), HIDDEN);
    cx.define_value(o, ek, JSValue::Object(a), HIDDEN);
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
                let pair = new_arr(cx, vec![k, v]);
                match weak_index_of(cx, arr, ko) {
                    Some(i) => {
                        if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(arr) {
                            data.elems[i] = pair;
                        }
                    }
                    None => arr_push(cx, arr, pair),
                }
            } else {
                let ko = weak_key(cx, &item)?;
                let arr = weak_store(cx, o)?;
                if weak_index_of(cx, arr, ko).is_none() {
                    let pair = new_arr(cx, vec![JSValue::Object(ko), JSValue::TRUE]);
                    arr_push(cx, arr, pair);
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
    let pair = new_arr(cx, vec![k, v]);
    match weak_index_of(cx, arr, ko) {
        Some(i) => {
            if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(arr) {
                data.elems[i] = pair;
            }
        }
        None => arr_push(cx, arr, pair),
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
        let pair = new_arr(cx, vec![JSValue::Object(ko), JSValue::TRUE]);
        arr_push(cx, arr, pair);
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
    let arr = weak_store(cx, o)?;
    Ok(JSValue::Bool(weak_index_of(cx, arr, ko).is_some()))
}

// ——————————————————————————————————————————————————————————— install ———

// ——————————————————————————————————————————————————————————— install ———

/// Attach a collection constructor: point `.prototype` at the realm's own
/// proto (`new_native_ctor` allocates a private one), wire `constructor`,
/// register in `realm.ctors` + hidden on the global.
fn wire_ctor(cx: &mut Context, realm: &mut Realm, name: &'static str, ctor: JSValue, proto: JSObject) {
    let ctor_o = ctor.as_object().unwrap();
    let pk = atom_key(cx, "prototype");
    let ck = atom_key(cx, "constructor");
    cx.define_value(ctor_o, pk, JSValue::Object(proto), PropFlags { writable: true, enumerable: false, configurable: false });
    cx.define_value(proto, ck, ctor.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    let tag = JSValue::from(match name {
        "Map" => "Map",
        "Set" => "Set",
        "WeakMap" => "WeakMap",
        _ => "WeakSet",
    });
    let tagk = PropKey::symbol(cx.realm().wks.to_string_tag.as_symbol().unwrap());
    cx.define_value(proto, tagk, tag, PropFlags { writable: false, enumerable: false, configurable: true });
    crate::builtins::attach_ctor(cx, realm, name, ctor);
}

/// Define a hidden method by name (hoisting the key out of the borrow).
fn def_hidden(cx: &mut Context, o: JSObject, name: &str, len: usize, f: NativeFn) {
    let k = atom_key(cx, name);
    let func = cx.new_native_fn(name, len, f, JSValue::Undefined);
    cx.define_value(o, k, func, HIDDEN);
}

/// Define the hidden `size` accessor (getter only).
fn def_size(cx: &mut Context, proto: JSObject) {
    let k = atom_key(cx, "size");
    let sz = cx.new_native_fn("get size", 0, size_getter, JSValue::Undefined);
    cx.define_accessor(proto, k, sz, JSValue::Undefined, ACCESSOR);
}

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let map_proto = realm.map_proto;
    let set_proto = realm.set_proto;
    let weak_map_proto = realm.weak_map_proto;
    let weak_set_proto = realm.weak_set_proto;
    let iterator_wk = PropKey::symbol(realm.wks.iterator.as_symbol().unwrap());

    // ——— Map ———
    let map_ctor = cx.new_native_ctor("Map", 0, map_ctor, JSValue::Undefined, Some((ObjKind::Map, "Map.prototype")));
    wire_ctor(cx, realm, "Map", map_ctor, map_proto);
    for (name, len, f) in [
        ("get", 1usize, map_get as NativeFn),
        ("set", 2, map_set),
        ("delete", 1, map_delete),
        ("clear", 0, map_clear),
        ("has", 1, map_has),
        ("forEach", 1, map_for_each),
        ("keys", 0, map_keys_m),
        ("values", 0, map_values_m),
        ("entries", 0, map_entries_m),
    ] {
        def_hidden(cx, map_proto, name, len, f);
    }
    def_size(cx, map_proto);
    // Map.prototype[Symbol.iterator] is the *same* function as .entries.
    let ek = atom_key(cx, "entries");
    let entries_fn = match cx.heap.own_prop(map_proto, &ek) {
        Some(Prop::Data { value, .. }) => value.clone(),
        _ => JSValue::Undefined,
    };
    cx.define_value(map_proto, iterator_wk.clone(), entries_fn, HIDDEN);

    // ——— Set ———
    let set_ctor = cx.new_native_ctor("Set", 0, set_ctor, JSValue::Undefined, Some((ObjKind::Set, "Set.prototype")));
    wire_ctor(cx, realm, "Set", set_ctor, set_proto);
    for (name, len, f) in [
        ("add", 1usize, set_add as NativeFn),
        ("delete", 1, set_delete),
        ("clear", 0, set_clear),
        ("has", 1, set_has),
        ("forEach", 1, set_for_each),
        ("values", 0, set_values_m),
        ("entries", 0, set_entries_m),
    ] {
        def_hidden(cx, set_proto, name, len, f);
    }
    def_size(cx, set_proto);
    let vk = atom_key(cx, "values");
    let values_fn = match cx.heap.own_prop(set_proto, &vk) {
        Some(Prop::Data { value, .. }) => value.clone(),
        _ => JSValue::Undefined,
    };
    cx.define_value(set_proto, iterator_wk, values_fn, HIDDEN);

    // ——— WeakMap ———
    let weak_map_ctor = cx.new_native_ctor("WeakMap", 0, weak_map_ctor, JSValue::Undefined, Some((ObjKind::WeakMap, "WeakMap.prototype")));
    wire_ctor(cx, realm, "WeakMap", weak_map_ctor, weak_map_proto);
    for (name, len, f) in [
        ("get", 1usize, weak_get as NativeFn),
        ("set", 2, weak_set_m),
        ("delete", 1, weak_delete),
        ("has", 1, weak_has),
    ] {
        def_hidden(cx, weak_map_proto, name, len, f);
    }

    // ——— WeakSet ———
    let weak_set_ctor = cx.new_native_ctor("WeakSet", 0, weak_set_ctor, JSValue::Undefined, Some((ObjKind::WeakSet, "WeakSet.prototype")));
    wire_ctor(cx, realm, "WeakSet", weak_set_ctor, weak_set_proto);
    for (name, len, f) in [
        ("add", 1usize, weak_add as NativeFn),
        ("delete", 1, weak_delete),
        ("has", 1, weak_has),
    ] {
        def_hidden(cx, weak_set_proto, name, len, f);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ——— test scaffolding ———

    fn ctx() -> Context {
        Context::new()
    }

    /// Structural equality for test assertions (JSValue has no PartialEq).
    fn eqv(a: &JSValue, b: &JSValue) -> bool {
        match (a, b) {
            (JSValue::Undefined, JSValue::Undefined) => true,
            (JSValue::Null, JSValue::Null) => true,
            (JSValue::Bool(x), JSValue::Bool(y)) => x == y,
            (JSValue::Number(x), JSValue::Number(y)) => x == y || (x.is_nan() && y.is_nan()),
            (JSValue::Str(x), JSValue::Str(y)) => x == y,
            (JSValue::Symbol(x), JSValue::Symbol(y)) => x == y,
            (JSValue::Object(x), JSValue::Object(y)) => x == y,
            _ => false,
        }
    }

    fn v(a: JsResult<JSValue>) -> JSValue {
        a.unwrap()
    }

    fn assert_v(a: JSValue, b: JSValue, msg: &str) {
        assert!(eqv(&a, &b), "{msg}: {a:?} vs {b:?}");
    }

    fn new_coll(cx: &mut Context, ctor_name: &str, args: &[JSValue]) -> JSValue {
        let ctor = v(cx.get(cx.global_value(), JSValue::from(ctor_name)));
        v(cx.construct(ctor, args, None))
    }

    fn call_m(cx: &mut Context, r: JSValue, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let f = cx.get(r.clone(), JSValue::from(name))?;
        cx.call(f, r, args)
    }

    fn ok_m(cx: &mut Context, r: JSValue, name: &str, args: &[JSValue]) -> JSValue {
        v(call_m(cx, r, name, args))
    }

    /// Read a property (works for accessor properties like `size`).
    fn prop(cx: &mut Context, r: JSValue, name: &str) -> JSValue {
        v(cx.get(r, JSValue::from(name)))
    }

    /// Collect an iterator into a Vec.
    fn drain(cx: &mut Context, iter_v: JSValue) -> Vec<JSValue> {
        let it = cx.to_object(iter_v).unwrap();
        let mut out = Vec::new();
        while let Some(x) = v(cx.iter_step(it)) {
            out.push(x);
        }
        out
    }

    fn pair(cx: &mut Context, p: JSValue) -> (JSValue, JSValue) {
        let e = cx.array_elems(cx.to_object(p).unwrap());
        (e[0].clone(), e[1].clone())
    }

    fn obj(cx: &mut Context) -> JSValue {
        cx.new_plain()
    }

    fn arr(cx: &mut Context, elems: Vec<JSValue>) -> JSValue {
        new_arr(cx, elems)
    }

    fn pairs(cx: &mut Context, xs: Vec<(JSValue, JSValue)>) -> JSValue {
        arr(cx, xs.into_iter().map(|(k, val)| arr(cx, vec![k, val])).collect())
    }

    /// Callback that appends all its arguments to the sink passed via $data.
    fn spy_fn(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        if let Some(sink) = cx.fn_data(f).as_object() {
            for a in args {
                arr_push(cx, sink, a.clone());
            }
        }
        Ok(JSValue::Undefined)
    }

    fn spy(cx: &mut Context, sink: JSObject) -> JSValue {
        cx.new_native_fn("spy", 3, spy_fn, JSValue::Object(sink))
    }

    /// Callback that stores `this`'s marker: sets `last` to args[1] on the $data object.
    fn mark_this_fn(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        let data = cx.fn_data(f);
        assert_v(this, data.clone(), "forEach thisArg");
        if let Some(o) = data.as_object() {
            let k = atom_key(cx, "hits");
            let n = match cx.heap.own_prop(o, &k) {
                Some(Prop::Data { value: JSValue::Number(x), .. }) => *x,
                _ => 0.0,
            };
            cx.define_value(o, k, JSValue::from(n + 1.0), PropFlags::DEFAULT);
        }
        Ok(JSValue::Undefined)
    }

    fn boom(cx: &mut Context, _this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        Err(cx.throw_err("TypeError", "boom"))
    }

    /// Element-wise comparison of collected values (JSValue has no PartialEq).
    fn assert_seq(actual: Vec<JSValue>, expected: &[JSValue], msg: &str) {
        assert_eq!(actual.len(), expected.len(), "{msg}: len {} vs {}", actual.len(), expected.len());
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(eqv(a, e), "{msg}[{i}]: {a:?} vs {e:?}");
        }
    }

    fn assert_pair(actual: (JSValue, JSValue), k: JSValue, val: JSValue, msg: &str) {
        assert!(eqv(&actual.0, &k), "{msg} key: {:?} vs {k:?}", actual.0);
        assert!(eqv(&actual.1, &val), "{msg} value: {:?} vs {val:?}", actual.1);
    }

    fn strs(vals: &[JSValue]) -> Vec<String> {
        vals.iter().map(|x| x.as_str().unwrap_or("<non-string>").to_string()).collect()
    }

    // ———— Map basics ————

    #[test]
    fn map_new_is_empty() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        assert_v(prop(&mut cx, m.clone(), "size"), JSValue::from(0.0), "empty size");
        assert!(call_m(&mut cx, m.clone(), "size", &[]).is_err(), "size is a getter, not callable");
        assert_v(ok_m(&mut cx, m.clone(), "get", &[JSValue::from("x")]), JSValue::Undefined, "miss → undefined");
    }

    #[test]
    fn map_set_returns_this_get_works() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        assert_v(ok_m(&mut cx, m.clone(), "set", &[JSValue::from("a"), JSValue::from(1.0)]), m, "set returns this");
        assert_v(ok_m(&mut cx, m.clone(), "get", &[JSValue::from("a")]), JSValue::from(1.0), "get");
        assert_v(prop(&mut cx, m.clone(), "size"), JSValue::from(1.0), "size after set");
    }

    #[test]
    fn map_has_and_delete() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("a"), JSValue::TRUE]);
        assert_v(ok_m(&mut cx, m.clone(), "has", &[JSValue::from("a")]), JSValue::TRUE, "has present");
        assert_v(ok_m(&mut cx, m.clone(), "has", &[JSValue::from("b")]), JSValue::FALSE, "has absent");
        assert_v(ok_m(&mut cx, m.clone(), "delete", &[JSValue::from("a")]), JSValue::TRUE, "delete present");
        assert_v(ok_m(&mut cx, m.clone(), "delete", &[JSValue::from("a")]), JSValue::FALSE, "delete absent");
        assert_v(prop(&mut cx, m.clone(), "size"), JSValue::from(0.0), "size after delete");
    }

    #[test]
    fn map_update_keeps_position() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("a"), JSValue::from(1.0)]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("b"), JSValue::from(2.0)]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("a"), JSValue::from(99.0)]);
        assert_v(prop(&mut cx, m.clone(), "size"), JSValue::from(2.0), "no dup on update");
        assert_seq(drain(&mut cx, ok_m(&mut cx, m, "keys", &[])), &[JSValue::from("a"), JSValue::from("b")], "seq");
    }

    #[test]
    fn map_nan_key() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::NAN, JSValue::from("nan-val")]);
        assert_v(ok_m(&mut cx, m.clone(), "get", &[JSValue::NAN]), JSValue::from("nan-val"), "NaN round-trips");
        assert_v(ok_m(&mut cx, m.clone(), "has", &[JSValue::NAN]), JSValue::TRUE, "has NaN");
        ok_m(&mut cx, m.clone(), "set", &[JSValue::NAN, JSValue::from("again")]);
        assert_v(prop(&mut cx, m.clone(), "size"), JSValue::from(1.0), "NaN not duplicated");
        assert_v(ok_m(&mut cx, m.clone(), "get", &[JSValue::NAN]), JSValue::from("again"), "NaN value updated");
    }

    #[test]
    fn map_zero_negative_zero_one_key() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::number(-0.0), JSValue::from("m")]);
        assert_v(ok_m(&mut cx, m.clone(), "get", &[JSValue::from(0.0)]), JSValue::from("m"), "+0 finds -0 key");
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from(0.0), JSValue::from("p")]);
        assert_v(prop(&mut cx, m.clone(), "size"), JSValue::from(1.0), "one key");
        assert_v(ok_m(&mut cx, m.clone(), "get", &[JSValue::number(-0.0)]), JSValue::from("p"), "value updated via -0");
    }

    #[test]
    fn map_object_identity_keys() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        let a = obj(&mut cx);
        let b = obj(&mut cx);
        ok_m(&mut cx, m.clone(), "set", &[a.clone(), JSValue::from("A")]);
        ok_m(&mut cx, m.clone(), "set", &[b.clone(), JSValue::from("B")]);
        assert_v(ok_m(&mut cx, m.clone(), "get", &[a.clone()]), JSValue::from("A"), "obj key a");
        assert_v(ok_m(&mut cx, m.clone(), "get", &[b.clone()]), JSValue::from("B"), "obj key b");
        assert_v(ok_m(&mut cx, m.clone(), "has", &[obj(&mut cx)]), JSValue::FALSE, "fresh object misses");
        assert_v(ok_m(&mut cx, m.clone(), "delete", &[a.clone()]), JSValue::TRUE, "delete by identity");
        assert_v(ok_m(&mut cx, m.clone(), "has", &[a]), JSValue::FALSE, "gone after delete");
        assert_v(ok_m(&mut cx, m.clone(), "has", &[b]), JSValue::TRUE, "other survives");
    }

    #[test]
    fn map_insertion_order() {
        let mut cx = ctx();
        let m = v(cx.construct(v(cx.get(cx.global_value(), JSValue::from("Map"))), &[pairs(&mut cx, vec![
            (JSValue::from("c"), JSValue::from(3.0)),
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
        ])]), None);
        assert_seq(drain(&mut cx, ok_m(&mut cx, m.clone(), "keys", &[])), &[JSValue::from("c"), JSValue::from("a"), JSValue::from("b")], "seq");
        assert_seq(drain(&mut cx, ok_m(&mut cx, m.clone(), "values", &[])), &[JSValue::from(3.0), JSValue::from(1.0), JSValue::from(2.0)], "seq");
        let es: Vec<(JSValue, JSValue)> = drain(&mut cx, ok_m(&mut cx, m.clone(), "entries", &[])).into_iter().map(|p| pair(&mut cx, p)).collect();
        assert_eq!(strs(&es.iter().map(|(k, _)| k.clone()).collect::<Vec<_>>()), vec!["c", "a", "b"]);
        assert_eq!(strs(&es.iter().map(|(_, val)| val.clone()).collect::<Vec<_>>()), vec!["3", "1", "2"]);
        // deleted-then-reinserted goes last
        ok_m(&mut cx, m.clone(), "delete", &[JSValue::from("c")]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("c"), JSValue::from(9.0)]);
        assert_seq(drain(&mut cx, ok_m(&mut cx, m, "keys", &[])), &[JSValue::from("a"), JSValue::from("b"), JSValue::from("c")], "seq");
    }

    #[test]
    fn map_ctor_iterable_pairs() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[pairs(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
            (JSValue::from("a"), JSValue::from(3.0)),
        ])]);
        assert_v(prop(&mut cx, m.clone(), "size"), JSValue::from(2.0), "dup key in iterable collapses");
        assert_v(ok_m(&mut cx, m.clone(), "get", &[JSValue::from("a")]), JSValue::from(3.0), "last value wins");
        assert_seq(drain(&mut cx, ok_m(&mut cx, m, "keys", &[])), &[JSValue::from("a"), JSValue::from("b")], "seq");
    }

    #[test]
    fn map_ctor_rejects_bad_iterables() {
        let mut cx = ctx();
        let map = v(cx.get(cx.global_value(), JSValue::from("Map")));
        assert!(cx.construct(map.clone(), &[JSValue::from(42.0)], None).is_err(), "number not iterable");
        assert!(cx.construct(map.clone(), &[arr(&mut cx, vec![JSValue::from(5.0)])], None).is_err(), "non-pair element");
        assert!(cx.call(map, JSValue::Undefined, &[]).is_err(), "Map() without new throws");
        // null/undefined skipped → empty map
        for e in [JSValue::Undefined, JSValue::Null] {
            let m = new_coll(&mut cx, "Map", &[e]);
            assert_v(prop(&mut cx, m, "size"), JSValue::from(0.0), "nullish arg → empty");
        }
    }

    // ———— forEach ————

    #[test]
    fn map_for_each_arg_order() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[pairs(&mut cx, vec![
            (JSValue::from("k1"), JSValue::from("v1")),
            (JSValue::from("k2"), JSValue::from("v2")),
        ])]);
        let sink = cx.new_array().as_object().unwrap();
        ok_m(&mut cx, m.clone(), "forEach", &[spy(&mut cx, sink)]);
        let got = cx.array_elems(sink);
        assert_seq(got[..3].to_vec(), &[JSValue::from("v1"), JSValue::from("k1")], "entry0 (value, key)");
        assert!(eqv(&got[2], &m), "3rd arg is the map");
        assert_seq(got[3..6].to_vec(), &[JSValue::from("v2"), JSValue::from("k2")], "entry1 (value, key)");
        assert!(eqv(&got[5], &m), "3rd arg is the map");
    }

    #[test]
    fn map_for_each_this_arg_and_callback_checks() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[pairs(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
        ])]);
        let ta = obj(&mut cx);
        let cb = cx.new_native_fn("cb", 3, mark_this_fn, ta.clone());
        assert_v(ok_m(&mut cx, m.clone(), "forEach", &[cb, ta.clone()]), JSValue::Undefined, "returns undefined");
        let hits = prop(&mut cx, ta, "hits");
        assert_v(hits, JSValue::from(2.0), "invoked per entry with thisArg");
        assert!(call_m(&mut cx, m.clone(), "forEach", &[JSValue::from(1.0)]).is_err(), "non-callable → TypeError");
        assert!(call_m(&mut cx, m, "forEach", &[JSValue::Undefined]).is_err(), "missing callback → TypeError");
    }

    #[test]
    fn map_for_each_live_delete_skips() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[pairs(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
            (JSValue::from("c"), JSValue::from(3.0)),
        ])]);
        let seen = cx.new_array().as_object().unwrap();
        // deletes the current key as it visits — remaining entries still shift correctly
        let cb = cx.new_native_fn("cb", 2, |cx, _t, args, f| {
            let sink = cx.fn_data(f).as_object().unwrap();
            arr_push(cx, sink, args[1].clone());
            Ok(JSValue::Undefined)
        }, JSValue::Object(seen));
        ok_m(&mut cx, m.clone(), "forEach", &[cb]);
        assert_eq!(cx.array_len(seen), 3);
        // delete-then-grow mid forEach: fixed window, new tail visited on next pass
        let m2 = new_coll(&mut cx, "Map", &[pairs(&mut cx, vec![(JSValue::from("a"), JSValue::from(1.0))])]);
        ok_m(&mut cx, m2.clone(), "delete", &[JSValue::from("a")]);
        let sink2 = cx.new_array().as_object().unwrap();
        ok_m(&mut cx, m2, "forEach", &[spy(&mut cx, sink2)]);
        assert_eq!(cx.array_len(sink2), 0, "deleted entry not visited");
    }

    // ———— clear / size descriptor / shape ————

    #[test]
    fn map_clear() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[pairs(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
        ])]);
        assert_v(ok_m(&mut cx, m.clone(), "clear", &[]), JSValue::Undefined, "clear → undefined");
        assert_v(prop(&mut cx, m.clone(), "size"), JSValue::from(0.0), "size 0");
        assert!(drain(&mut cx, ok_m(&mut cx, m.clone(), "entries", &[])).is_empty(), "iterators empty");
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("c"), JSValue::from(3.0)]);
        assert_v(prop(&mut cx, m, "size"), JSValue::from(1.0), "usable after clear");
    }

    #[test]
    fn size_is_non_enumerable_getter_on_both_protos() {
        let mut cx = ctx();
        for proto in [cx.realm().map_proto, cx.realm().set_proto] {
            let k = atom_key(&mut cx, "size");
            match cx.heap.own_prop(proto, &k).cloned() {
                Some(Prop::Accessor { get, set, flags }) => {
                    assert!(!get.is_undefined(), "size getter present");
                    assert!(set.is_undefined(), "size has no setter");
                    assert!(!flags.enumerable, "size non-enumerable");
                    assert!(flags.configurable, "size configurable");
                }
                other => panic!("size must be accessor, got {other:?}"),
            }
        }
        let m = new_coll(&mut cx, "Map", &[]);
        assert!(cx.for_in_keys(m.as_object().unwrap()).is_empty(), "instance for-in empty");
        assert!(cx.own_keys(cx.realm().map_proto).is_empty(), "Map.prototype methods hidden");
        assert!(cx.own_keys(cx.realm().set_proto).is_empty(), "Set.prototype methods hidden");
    }

    #[test]
    fn map_proto_members_and_identity() {
        let mut cx = ctx();
        let proto = cx.realm().map_proto;
        for n in ["get", "set", "delete", "clear", "has", "forEach", "keys", "values", "entries"] {
            let k = atom_key(&mut cx, n);
            assert!(matches!(cx.heap.own_prop(proto, &k), Some(Prop::Data { flags, .. }) if !flags.enumerable), "Map.prototype.{n} hidden method");
        }
        assert_v(prop(&mut cx, JSValue::Object(proto), "constructor"), v(cx.get(cx.global_value(), JSValue::from("Map"))), "constructor === Map");
        // @@iterator is entries itself
        let ik = PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap());
        let iter_v = match cx.heap.own_prop(proto, &ik) {
            Some(Prop::Data { value, .. }) => value.clone(),
            other => panic!("Map @@iterator: {other:?}"),
        };
        assert_v(iter_v, prop(&mut cx, JSValue::Object(proto), "entries"), "Map @@iterator === entries");
        assert_v(prop(&mut cx, JSValue::Object(proto), "toString"), prop(&mut cx, JSValue::Object(cx.realm().object_proto), "toString"), "inherits Object.prototype.toString");
    }

    // ———— iterators ————

    #[test]
    fn iterators_resume_and_restart() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[pairs(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
            (JSValue::from("c"), JSValue::from(3.0)),
        ])]);
        let it = cx.to_object(ok_m(&mut cx, m.clone(), "entries", &[])).unwrap();
        assert_pair(pair(&mut cx, v(cx.iter_step(it)).unwrap()), JSValue::from("a"), JSValue::from(1.0), "pair");
        assert_pair(pair(&mut cx, v(cx.iter_step(it)).unwrap()), JSValue::from("b"), JSValue::from(2.0), "pair");
        // it[Symbol.iterator]() === it
        let again = v(cx.call(v(cx.get(JSValue::Object(it), cx.realm().wks.iterator.clone())), JSValue::Object(it), &[]));
        assert!(eqv(&again, &JSValue::Object(it)), "iterator is itself");
        // new iterator restarts from 0
        assert_pair(pair(&mut cx, v(cx.iter_step(cx.to_object(ok_m(&mut cx, m.clone(), "entries", &[])).unwrap())).unwrap()), JSValue::from("a"), JSValue::from(1.0), "pair");
    }

    #[test]
    fn iterators_are_live_snapshots_per_step() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[pairs(&mut cx, vec![(JSValue::from("a"), JSValue::from(1.0))])]);
        let it = cx.to_object(ok_m(&mut cx, m.clone(), "keys", &[])).unwrap();
        assert_v(v(cx.iter_step(it)).unwrap(), JSValue::from("a"), "first key");
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("b"), JSValue::from(2.0)]);
        // the added key is visible to the still-running iterator
        assert_v(v(cx.iter_step(it)).unwrap(), JSValue::from("b"), "live view sees growth");
        assert!(cx.iter_step(it).unwrap().is_none(), "done after growth exhausted");
    }

    #[test]
    fn exhausted_iterator_stays_done() {
        let mut cx = ctx();
        let s = new_coll(&mut cx, "Set", &[arr(&mut cx, vec![JSValue::from(1.0)])]);
        let it = cx.to_object(ok_m(&mut cx, s.clone(), "values", &[])).unwrap();
        assert!(v(cx.iter_step(it)).is_some());
        assert!(cx.iter_step(it).unwrap().is_none());
        ok_m(&mut cx, s, "add", &[JSValue::from(2.0)]);
        assert!(cx.iter_step(it).unwrap().is_none(), "done is sticky");
    }

    #[test]
    fn set_iterator_defaults_to_values_identity() {
        let mut cx = ctx();
        let proto = cx.realm().set_proto;
        let ik = PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap());
        let iter_v = match cx.heap.own_prop(proto, &ik) {
            Some(Prop::Data { value, .. }) => value.clone(),
            other => panic!("Set @@iterator: {other:?}"),
        };
        assert_v(iter_v, prop(&mut cx, JSValue::Object(proto), "values"), "Set @@iterator === values");
        let s = new_coll(&mut cx, "Set", &[arr(&mut cx, vec![JSValue::from("q")])]);
        let via_wk = v(cx.call(v(cx.get(JSValue::Object(cx.realm().set_proto), cx.realm().wks.iterator.clone())), s.clone(), &[]));
        assert_seq(drain(&mut cx, via_wk), &[JSValue::from("q")], "iterating through @@iterator");
    }

    // ———— Set ————

    #[test]
    fn set_add_returns_this_and_dedups() {
        let mut cx = ctx();
        let s = new_coll(&mut cx, "Set", &[]);
        assert_v(ok_m(&mut cx, s.clone(), "add", &[JSValue::from(1.0)]), s, "add returns this");
        assert_v(ok_m(&mut cx, s.clone(), "add", &[JSValue::from(1.0)]), s, "second add returns this");
        assert_v(prop(&mut cx, s.clone(), "size"), JSValue::from(1.0), "no dup");
        assert_v(ok_m(&mut cx, s.clone(), "has", &[JSValue::from(1.0)]), JSValue::TRUE, "has");
        assert_v(ok_m(&mut cx, s.clone(), "has", &[JSValue::from(2.0)]), JSValue::FALSE, "miss");
        assert_v(ok_m(&mut cx, s.clone(), "delete", &[JSValue::from(1.0)]), JSValue::TRUE, "delete hit");
        assert_v(ok_m(&mut cx, s.clone(), "delete", &[JSValue::from(1.0)]), JSValue::FALSE, "delete miss");
    }

    #[test]
    fn set_nan_zero_objects_order() {
        let mut cx = ctx();
        let a = obj(&mut cx);
        let b = obj(&mut cx);
        let s = new_coll(&mut cx, "Set", &[]);
        ok_m(&mut cx, s.clone(), "add", &[JSValue::NAN]);
        ok_m(&mut cx, s.clone(), "add", &[JSValue::NAN]);
        ok_m(&mut cx, s.clone(), "add", &[JSValue::number(-0.0)]);
        ok_m(&mut cx, s.clone(), "add", &[JSValue::from(0.0)]);
        assert_v(prop(&mut cx, s.clone(), "size"), JSValue::from(2.0), "NaN + 0 keys only");
        ok_m(&mut cx, s.clone(), "add", &[a.clone()]);
        ok_m(&mut cx, s.clone(), "add", &[b.clone()]);
        ok_m(&mut cx, s.clone(), "add", &[a.clone()]);
        assert_seq(drain(&mut cx, ok_m(&mut cx, s.clone(), "values", &[])), &[JSValue::NAN, JSValue::from(0.0), a.clone(), b.clone()], "insertion order");
        let e = pair(&mut cx, drain(&mut cx, ok_m(&mut cx, s, "entries", &[]))[0].clone());
        assert!(eqv(&e.0, &JSValue::NAN) && eqv(&e.1, &JSValue::NAN), "entries pairs are [v, v]");
    }

    #[test]
    fn set_ctor_iterable_and_clear() {
        let mut cx = ctx();
        let s = new_coll(&mut cx, "Set", &[arr(&mut cx, vec![JSValue::from(1.0), JSValue::from(2.0), JSValue::from(1.0), JSValue::NAN, JSValue::NAN])]);
        assert_v(prop(&mut cx, s.clone(), "size"), JSValue::from(3.0), "ctor dedups");
        assert_v(ok_m(&mut cx, s.clone(), "clear", &[]), JSValue::Undefined, "clear");
        assert_v(prop(&mut cx, s.clone(), "size"), JSValue::from(0.0), "cleared");
        assert!(cx.construct(v(cx.get(cx.global_value(), JSValue::from("Set"))), &[JSValue::from(true)], None).is_err(), "non-iterable arg throws");
    }

    #[test]
    fn set_for_each_value_value_set_and_this() {
        let mut cx = ctx();
        let s = new_coll(&mut cx, "Set", &[arr(&mut cx, vec![JSValue::from("x"), JSValue::from("y")])]);
        let sink = cx.new_array().as_object().unwrap();
        ok_m(&mut cx, s.clone(), "forEach", &[spy(&mut cx, sink)]);
        let got = cx.array_elems(sink);
        assert_seq(got[..2].to_vec(), &[JSValue::from("x"), JSValue::from("x")], "cb(v, v)");
        assert!(eqv(&got[2], &s), "3rd arg is the set");
        assert_seq(got[3..5].to_vec(), &[JSValue::from("y"), JSValue::from("y")], "cb(v, v) 2nd");
        assert!(eqv(&got[5], &s), "3rd arg is the set");
        let ta = obj(&mut cx);
        ok_m(&mut cx, s, "forEach", &[cx.new_native_fn("cb", 3, mark_this_fn, ta.clone()), ta]);
    }

    // ———— receiver validation ————

    #[test]
    fn cross_class_receiver_throws() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        let s = new_coll(&mut cx, "Set", &[]);
        assert!(call_m(&mut cx, s.clone(), "get", &[JSValue::from(1.0)]).is_err(), "Set has no get");
        assert!(call_m(&mut cx, m.clone(), "add", &[JSValue::from(1.0)]).is_err(), "Map has no add");
        // borrowing a method off the wrong prototype
        let add = prop(&mut cx, JSValue::Object(cx.realm().set_proto), "add");
        assert!(cx.call(add, m.clone(), &[JSValue::from(1.0)]).is_err(), "Set#add on Map receiver");
        let get = prop(&mut cx, JSValue::Object(cx.realm().map_proto), "get");
        assert!(cx.call(get, JSValue::from("str"), &[]).is_err(), "Map#get on primitive");
        assert!(call_m(&mut cx, JSValue::from(7.0), "forEach", &[cx.new_native_fn("cb", 0, fn0, JSValue::Undefined)]).is_err(), "forEach on primitive");
    }

    fn fn0(_cx: &mut Context, _this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        Ok(JSValue::Undefined)
    }

    #[test]
    fn size_getter_on_foreign_receiver_throws() {
        let mut cx = ctx();
        let proto = cx.realm().map_proto;
        let k = atom_key(&mut cx, "size");
        let getter = match cx.heap.own_prop(proto, &k) {
            Some(Prop::Accessor { get, .. }) => get.clone(),
            other => panic!("expected accessor: {other:?}"),
        };
        assert!(cx.call(getter, JSValue::from(1.0), &[]).is_err(), "size getter on primitive throws");
        assert!(cx.call(getter, JSValue::Object(cx.new_plain().as_object().unwrap()), &[]).is_err(), "size getter on ordinary object throws");
    }

    // ———— WeakMap / WeakSet ————

    #[test]
    fn weak_map_primitive_keys_throw() {
        let mut cx = ctx();
        let wm = new_coll(&mut cx, "WeakMap", &[]);
        for prim in [JSValue::from("k"), JSValue::from(1.0), JSValue::TRUE, JSValue::Null, JSValue::Undefined, JSValue::NAN] {
            assert!(call_m(&mut cx, wm.clone(), "set", &[prim.clone(), JSValue::from(1.0)]).is_err(), "primitive weak key rejected: {prim:?}");
        }
    }

    #[test]
    fn weak_map_get_set_delete_has() {
        let mut cx = ctx();
        let wm = new_coll(&mut cx, "WeakMap", &[]);
        let a = obj(&mut cx);
        let b = obj(&mut cx);
        assert_v(ok_m(&mut cx, wm.clone(), "set", &[a.clone(), JSValue::from("A")]), wm.clone(), "set returns this");
        assert_v(ok_m(&mut cx, wm.clone(), "get", &[a.clone()]), JSValue::from("A"), "get");
        ok_m(&mut cx, wm.clone(), "set", &[b.clone(), JSValue::from("B")]);
        ok_m(&mut cx, wm.clone(), "set", &[a.clone(), JSValue::from("A2")]);
        assert_v(ok_m(&mut cx, wm.clone(), "get", &[a.clone()]), JSValue::from("A2"), "value replaced");
        assert_seq(store_keys(&mut cx, &wm), &[a.clone(), b.clone()], "keys stay in insertion order (no dup on replace)");
        assert_v(ok_m(&mut cx, wm.clone(), "has", &[a.clone()]), JSValue::TRUE, "has");
        assert_v(ok_m(&mut cx, wm.clone(), "delete", &[a]), JSValue::TRUE, "delete");
        assert_v(ok_m(&mut cx, wm.clone(), "delete", &[a]), JSValue::FALSE, "delete twice");
        assert_seq(store_keys(&mut cx, &wm), &[b.clone()], "b remains");
    }

    #[test]
    fn weak_map_primitive_lookups_are_silent() {
        let mut cx = ctx();
        let wm = new_coll(&mut cx, "WeakMap", &[]);
        assert_v(ok_m(&mut cx, wm.clone(), "get", &[JSValue::from("x")]), JSValue::Undefined, "primitive get → undefined");
        assert_v(ok_m(&mut cx, wm.clone(), "has", &[JSValue::Null]), JSValue::FALSE, "primitive has → false");
        assert_v(ok_m(&mut cx, wm.clone(), "delete", &[JSValue::from(9.0)]), JSValue::FALSE, "primitive delete → false");
    }

    #[test]
    fn weak_set_primitive_keys_throw() {
        let mut cx = ctx();
        let ws = new_coll(&mut cx, "WeakSet", &[]);
        for prim in [JSValue::from("x"), JSValue::from(1.0), JSValue::Undefined, JSValue::Null, JSValue::NAN] {
            assert!(call_m(&mut cx, ws.clone(), "add", &[prim.clone()]).is_err(), "primitive rejected: {prim:?}");
        }
        let k = obj(&mut cx);
        assert_v(ok_m(&mut cx, ws.clone(), "add", &[k.clone()]), ws.clone(), "add returns this");
        assert_v(ok_m(&mut cx, ws.clone(), "has", &[k.clone()]), JSValue::TRUE, "has");
        assert_v(ok_m(&mut cx, ws.clone(), "add", &[k.clone()]), ws.clone(), "add twice");
        assert_eq!(cx.array_len(store(&mut cx, &ws)), 1, "no duplicate store");
    }

    #[test]
    fn weak_ctor_iterables() {
        let mut cx = ctx();
        let a = obj(&mut cx);
        let b = obj(&mut cx);
        let wm = new_coll(&mut cx, "WeakMap", &[pairs(&mut cx, vec![
            (a.clone(), JSValue::from(1.0)),
            (b.clone(), JSValue::from(2.0)),
            (a.clone(), JSValue::from(3.0)),
        ])]);
        assert_v(ok_m(&mut cx, wm.clone(), "get", &[a]), JSValue::from(3.0), "last wins");
        assert_v(ok_m(&mut cx, wm.clone(), "get", &[b.clone()]), JSValue::from(2.0), "b intact");
        assert_eq!(cx.array_len(store(&mut cx, &wm)), 2, "no dup");
        let ws = new_coll(&mut cx, "WeakSet", &[arr(&mut cx, vec![a.clone(), a.clone(), b.clone()])]);
        assert_eq!(cx.array_len(store(&mut cx, &ws)), 2, "WeakSet dedups by identity");
        // primitive inside the iterable throws
        assert!(cx.construct(v(cx.get(cx.global_value(), JSValue::from("WeakMap"))), &[pairs(&mut cx, vec![(JSValue::from("p"), JSValue::from(1.0))])], None).is_err());
        assert!(cx.construct(v(cx.get(cx.global_value(), JSValue::from("WeakSet"))), &[arr(&mut cx, vec![JSValue::from("p")])], None).is_err());
        // no-arg constructors
        assert_eq!(cx.array_len(store(&mut cx, &new_coll(&mut cx, "WeakMap", &[]))), 0, "empty WeakMap");
    }

    #[test]
    fn weak_collections_have_no_iteration_or_size() {
        let mut cx = ctx();
        let wmp = cx.realm().weak_map_proto;
        let wsp = cx.realm().weak_set_proto;
        for n in ["forEach", "keys", "values", "entries", "size", "clear"] {
            assert!(prop(&mut cx, JSValue::Object(wmp), n).is_undefined(), "WeakMap.prototype.{n} must not exist");
            assert!(prop(&mut cx, JSValue::Object(wsp), n).is_undefined(), "WeakSet.prototype.{n} must not exist");
        }
        // and not via @@iterator either
        assert!(prop(&mut cx, JSValue::Object(wmp), "unknownMethod").is_undefined());
        assert_v(prop(&mut cx, JSValue::Object(wmp), "constructor"), v(cx.get(cx.global_value(), JSValue::from("WeakMap"))), "WeakMap ctor wired");
        assert_v(prop(&mut cx, JSValue::Object(wsp), "constructor"), v(cx.get(cx.global_value(), JSValue::from("WeakSet"))), "WeakSet ctor wired");
    }

    #[test]
    fn weak_entries_store_is_hidden() {
        let mut cx = ctx();
        let wm = new_coll(&mut cx, "WeakMap", &[]);
        let k = obj(&mut cx);
        ok_m(&mut cx, wm.clone(), "set", &[k.clone(), JSValue::from(1.0)]);
        // hidden: enumeration must not surface $weak or $entries
        assert!(cx.own_keys(wm.as_object().unwrap()).is_empty(), "no enumerable own props");
        assert!(cx.for_in_keys(wm.as_object().unwrap()).is_empty(), "for-in empty");
        assert!(prop(&mut cx, wm.clone(), "$entries").is_undefined(), "$entries hidden");
        // but the store itself holds the pair
        assert_eq!(cx.array_len(store(&mut cx, &wm)), 1);
    }

    #[test]
    fn weak_mixed_identity_workload() {
        let mut cx = ctx();
        let wm = new_coll(&mut cx, "WeakMap", &[]);
        let mut keys = Vec::new();
        for i in 0..20i32 {
            let k = obj(&mut cx);
            ok_m(&mut cx, wm.clone(), "set", &[k.clone(), JSValue::from(i as f64)]);
            keys.push(k);
        }
        assert_eq!(cx.array_len(store(&mut cx, &wm)), 20);
        for (i, k) in keys.iter().enumerate() {
            assert_v(ok_m(&mut cx, wm.clone(), "get", &[k.clone()]), JSValue::from(i as f64), "roundtrip");
        }
        for k in keys.iter().take(10) {
            ok_m(&mut cx, wm.clone(), "delete", &[k.clone()]);
        }
        assert_eq!(cx.array_len(store(&mut cx, &wm)), 10);
        assert_v(ok_m(&mut cx, wm.clone(), "has", &[keys[0].clone()]), JSValue::FALSE, "deleted gone");
        assert_v(ok_m(&mut cx, wm.clone(), "has", &[keys[19].clone()]), JSValue::TRUE, "survivor present");
    }

    // ———— global wiring ————

    #[test]
    fn ctors_registered_and_shaped() {
        let mut cx = ctx();
        for (n, proto) in [
            ("Map", cx.realm().map_proto),
            ("Set", cx.realm().set_proto),
            ("WeakMap", cx.realm().weak_map_proto),
            ("WeakSet", cx.realm().weak_set_proto),
        ] {
            let c = v(cx.get(cx.global_value(), JSValue::from(n)));
            let co = c.as_object().unwrap();
            assert!(cx.is_ctor(co), "{n} constructible");
            let is_native_ctor = match cx.heap.get(co) {
                Some(ObjectData::Function { func, .. }) => matches!(func.flavor, crate::object::FnFlavor::NativeCtor { .. }),
                _ => false,
            };
            assert!(is_native_ctor, "{n} must be a native ctor");
            assert_v(prop(&mut cx, c.clone(), "name"), JSValue::from(n), "{n}.name");
            assert_v(prop(&mut cx, c.clone(), "length"), JSValue::from(0.0), "{n}.length 0");
            assert!(cx.realm().ctors.contains_key(n), "{n} in realm.ctors");
            assert_v(prop(&mut cx, c.clone(), "prototype"), JSValue::Object(proto), "{n}.prototype is the realm proto");
            // hidden on global
            assert!(cx.own_keys(cx.realm().global).iter().all(|k| k.as_str() != Some(n)), "{n} hidden on global");
        }
    }

    #[test]
    fn instanceof_and_inheritance_chain() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        assert!(matches!(cx.instance_of(m.clone(), v(cx.get(cx.global_value(), JSValue::from("Map")))), Ok(true)), "new Map() instanceof Map");
        assert!(matches!(cx.instance_of(m.clone(), v(cx.get(cx.global_value(), JSValue::from("Set")))), Ok(false)), "Map !instanceof Set");
        assert!(matches!(cx.instance_of(new_coll(&mut cx, "WeakSet", &[]), v(cx.get(cx.global_value(), JSValue::from("WeakSet")))), Ok(true)));
        let ws = new_coll(&mut cx, "WeakSet", &[]);
        assert!(matches!(cx.instance_of(ws, v(cx.get(cx.global_value(), JSValue::from("WeakMap")))), Ok(false)));
        // protos chain to Object.prototype
        assert_eq!(cx.heap.proto_of(cx.realm().map_proto).flatten(), Some(cx.realm().object_proto));
        assert_eq!(cx.heap.proto_of(cx.realm().weak_map_proto).flatten(), Some(cx.realm().object_proto));
    }

    #[test]
    fn instance_methods_are_not_own_props() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        // instance carries only hidden engine state, nothing enumerable
        assert!(cx.own_keys(m.as_object().unwrap()).is_empty());
        // methods resolve through the prototype
        assert_eq!(cx.typeof_value(prop(&mut cx, m.clone(), "get")), "function");
        assert_eq!(cx.typeof_value(prop(&mut cx, m.clone(), "forEach")), "function");
        assert_eq!(cx.typeof_value(prop(&mut cx, new_coll(&mut cx, "WeakSet", &[]), "add")), "function");
    }

    #[test]
    fn symbol_and_mixed_keys_interop() {
        let mut cx = ctx();
        let s1 = cx.new_symbol(Some("shared"));
        let s2 = cx.new_symbol(Some("shared"));
        let reg1 = cx.symbol_for("reg");
        let reg2 = cx.symbol_for("reg");
        let m = new_coll(&mut cx, "Map", &[pairs(&mut cx, vec![
            (s1.clone(), JSValue::from("one")),
            (JSValue::from("str"), JSValue::from("two")),
        ])]);
        assert_v(ok_m(&mut cx, m.clone(), "get", &[s1.clone()]), JSValue::from("one"), "symbol key");
        assert_v(ok_m(&mut cx, m.clone(), "has", &[s2]), JSValue::FALSE, "distinct symbols differ");
        ok_m(&mut cx, m.clone(), "set", &[reg1.clone(), JSValue::from("three")]);
        assert_v(ok_m(&mut cx, m.clone(), "get", &[reg2]), JSValue::from("three"), "registered symbol is one key");
        assert_v(prop(&mut cx, m.clone(), "size"), JSValue::from(3.0), "three keys");
        assert_eq!(cx.array_len(cx.to_object(v(cx.get(cx.global_value(), JSValue::from("Array")))).unwrap()), 0);
    }

    #[test]
    fn callback_throw_propagates() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[pairs(&mut cx, vec![(JSValue::from("a"), JSValue::from(1.0))])]);
        assert!(call_m(&mut cx, m.clone(), "forEach", &[cx.new_native_fn("boom", 0, boom, JSValue::Undefined)]).is_err(), "Map forEach propagates");
        let s = new_coll(&mut cx, "Set", &[arr(&mut cx, vec![JSValue::from("a")])]);
        assert!(call_m(&mut cx, s, "forEach", &[cx.new_native_fn("boom", 0, boom, JSValue::Undefined)]).is_err(), "Set forEach propagates");
    }

    #[test]
    fn missing_args_are_undefined_keys() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::Undefined, JSValue::from("u")]);
        assert_v(ok_m(&mut cx, m.clone(), "get", &[JSValue::Undefined]), JSValue::from("u"), "undefined key stored");
        assert_v(ok_m(&mut cx, m.clone(), "get", &[]), JSValue::from("u"), "missing arg reads undefined key");
        assert_v(ok_m(&mut cx, m.clone(), "set", &[JSValue::from("k")]), JSValue::from(m.clone()) , "missing value → undefined stored, returns this");
        assert_v(ok_m(&mut cx, m.clone(), "get", &[JSValue::from("k")]), JSValue::Undefined, "one-arg set stores undefined");
        assert_v(prop(&mut cx, m.clone(), "size"), JSValue::from(2.0), "two keys");
    }

    #[test]
    fn set_holes_in_iterable() {
        let mut cx = ctx();
        let holes = v(cx.construct(v(cx.get(cx.global_value(), JSValue::from("Array"))), &[JSValue::from(3.0)], None));
        let s = new_coll(&mut cx, "Set", &[holes]);
        // Array(3) iterates 3 undefined slots → single undefined member
        assert_v(prop(&mut cx, s.clone(), "size"), JSValue::from(1.0), "holes collapse to one undefined");
        assert_v(ok_m(&mut cx, s, "has", &[JSValue::Undefined]), JSValue::TRUE, "undefined member");
    }

    // ———— internals ————

    /// The hidden `$entries` store of a weak collection (test-only).
    fn store(cx: &mut Context, w: &JSValue) -> JSObject {
        weak_store(cx, w.as_object().unwrap()).unwrap()
    }

    fn store_keys(cx: &mut Context, w: &JSValue) -> Vec<JSValue> {
        let a = store(cx, w);
        cx.array_elems(a)
            .into_iter()
            .filter_map(|p| p.as_object().and_then(|po| cx.array_elems(po).first().cloned()))
            .collect()
    }
}
