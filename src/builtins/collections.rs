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
//!
//! ES2025 set methods (`union`, `intersection`, `difference`,
//! `symmetricDifference`, `isSubsetOf`, `isSupersetOf`, `isDisjointFrom`)
//! treat their argument as a *setlike*: read structurally — `.size` (finite
//! non-negative number; absent → TypeError, negative → RangeError, `NaN` →
//! TypeError, `±Infinity`/oversized → saturating probe size), `.has` and
//! `.keys` (must be callable). When the receiver is itself a `Set` its size
//! and membership come straight from the payload — `.has` on the argument is
//! never called for it and `.keys` never for the receiver. Which side is
//! iterated follows the spec/upstream size comparison: the smaller side
//! drives `intersection` / `difference` / `isSupersetOf` (argument when
//! `|this| > other`, `|this|` otherwise; equal sizes iterate `|this|`),
//! `isSubsetOf` short-circuits (`true` only on the tie path) without ever
//! touching the argument's iterator, and `symmetricDifference` always
//! iterates `.keys()`. Fresh results clone `|this|`'s members directly —
//! never through `add` — then extend.

use crate::context::{Context, NativeFn, Realm};
use crate::error::{JsError, JsResult};
use crate::object::{CollKey, FxMap, ObjKind, ObjectData, Prop, PropFlags, PropMap, PropKey, Shape, JSObject};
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

/// Collection key match: SameValueZero, extended to heap identities —
/// objects match by handle and symbols by identity (the spine's
/// `same_value_zero` only covers primitives).
#[inline]
fn key_eq(a: &JSValue, b: &JSValue) -> bool {
    match (a, b) {
        (JSValue::Object(x), JSValue::Object(y)) => x == y,
        (JSValue::Symbol(x), JSValue::Symbol(y)) => x == y,
        _ => a.same_value_zero(b),
    }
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

fn iter_self(_cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(this)
}

/// Push onto a live dense array owned by the hidden stores.
fn arr_push(cx: &mut Context, a: JSObject, v: JSValue) {
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(a) {
        let i = data.elems.len();
        data.elems.push(v);
        data.length = i as u32 + 1;
        data.holes.retain(|h| (*h as usize) < i);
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

fn map_recv(cx: &mut Context, this: &JSValue) -> JsResult<JSObject> {
    match this.as_object() {
        Some(o) if matches!(cx.heap.get(o), Some(ObjectData::Map { .. })) => Ok(o),
        _ => Err(type_err(cx, "Method Map.prototype.called on incompatible receiver")),
    }
}

fn map_pairs(cx: &mut Context, o: JSObject) -> Vec<(JSValue, JSValue)> {
    match cx.heap.get(o) {
        Some(ObjectData::Map { entries, .. }) => entries.iter().filter_map(|e| e.clone()).collect(),
        _ => Vec::new(),
    }
}

/// Index of the live slot holding `k` (O(1): SameValueZero hash index).
fn map_index(cx: &Context, o: JSObject, k: &JSValue) -> Option<usize> {
    match cx.heap.get(o) {
        Some(ObjectData::Map { index, .. }) => index.get(&CollKey::from(k)).copied(),
        _ => None,
    }
}

/// Insert-or-overwrite `k`→`v`: existing slot updates in place (keeps its
/// record position), new keys append at the end (spec record-list order).
fn map_put(cx: &mut Context, o: JSObject, k: JSValue, v: JSValue) {
    if let Some(ObjectData::Map { entries, index, size, .. }) = cx.heap.get_mut(o) {
        let ck = CollKey::from(&k);
        match index.get(&ck).copied() {
            Some(i) => {
                if let Some(Some(p)) = entries.get_mut(i) {
                    p.1 = v;
                }
            }
            None => {
                entries.push(Some((k, v)));
                index.insert(ck, entries.len() - 1);
                *size += 1;
            }
        }
    }
}

fn map_pair_value(cx: &Context, o: JSObject, i: usize) -> Option<JSValue> {
    match cx.heap.get(o) {
        Some(ObjectData::Map { entries, .. }) => entries.get(i).and_then(|e| e.as_ref()).map(|p| p.1.clone()),
        _ => None,
    }
}

fn map_new_on(cx: &mut Context, proto: Option<JSObject>) -> JSValue {
    let cls = cx.intern("Map");
    JSValue::Object(cx.heap.alloc(ObjectData::Map {
        shape: Shape::new(ObjKind::Map, cls),
        proto,
        props: PropMap::new(),
        entries: Vec::new(),
        index: FxMap::default(),
        size: 0,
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
        map_put(cx, m, k, v);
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
    let o = map_recv(cx, &this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let v = match map_index(cx, o, &k) {
        Some(i) => map_pair_value(cx, o, i).unwrap_or(JSValue::Undefined),
        None => JSValue::Undefined,
    };
    Ok(v)
}

fn map_set(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, &this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let v = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    map_put(cx, o, k, v);
    Ok(this)
}

/// Map.prototype.getOrInsert (proposal, ng parity): a present key answers
/// with the stored value and NOTHING is called or written; an absent key
/// stores `value` (`undefined` when the argument is absent) and returns it.
fn map_get_or_insert(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, &this)?;
    // spec step 3: CanonicalizeKeyedCollectionKey (-0 → +0)
    let k = canonical_key(args.first().cloned().unwrap_or(JSValue::Undefined));
    if let Some(i) = map_index(cx, o, &k) {
        return Ok(map_pair_value(cx, o, i).unwrap_or(JSValue::Undefined));
    }
    let v = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    map_put(cx, o, k, v.clone());
    Ok(v)
}

/// Map.prototype.getOrInsertComputed. Spec order: callable check (step 3)
/// comes BEFORE the presence lookup, so a present key with a non-callable
/// `value` still throws; the canonical key is what the callback sees.
fn map_get_or_insert_computed(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, &this)?;
    let cb = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    match cb.as_object() {
        Some(co) if cx.is_callable(co) => {}
        _ => return Err(type_err(cx, "value must be callable")),
    }
    let k = canonical_key(args.first().cloned().unwrap_or(JSValue::Undefined));
    if let Some(i) = map_index(cx, o, &k) {
        return Ok(map_pair_value(cx, o, i).unwrap_or(JSValue::Undefined));
    }
    let created = cx.call(cb, JSValue::Undefined, &[k.clone()])?;
    map_put(cx, o, k, created.clone());
    Ok(created)
}

fn map_delete(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, &this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let ck = CollKey::from(&k);
    if let Some(ObjectData::Map { entries, index, size, .. }) = cx.heap.get_mut(o) {
        match index.remove(&ck) {
            Some(i) => {
                // tombstone: the record list keeps its length (an iterator
                // mid-walk must still visit slots past the deleted one)
                entries[i] = None;
                *size -= 1;
                return Ok(JSValue::TRUE);
            }
            None => {}
        }
    }
    Ok(JSValue::FALSE)
}

fn map_clear(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, &this)?;
    if let Some(ObjectData::Map { entries, index, size, .. }) = cx.heap.get_mut(o) {
        entries.clear();
        index.clear();
        *size = 0;
    }
    Ok(JSValue::Undefined)
}

fn map_has(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, &this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    Ok(JSValue::Bool(map_index(cx, o, &k).is_some()))
}

fn size_getter(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // Shared by Map and Set protos; receiver kind decides the payload.
    if let Some(o) = this.as_object() {
        if let Some(ObjectData::Map { size, .. }) = cx.heap.get(o) {
            return Ok(JSValue::from(*size as f64));
        }
        if let Some(ObjectData::Set { size, .. }) = cx.heap.get(o) {
            return Ok(JSValue::from(*size as f64));
        }
    }
    Err(type_err(cx, "Method get size called on incompatible receiver"))
}

fn map_for_each(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, &this)?;
    let cb = callback_arg(cx, args)?;
    let ta = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    // live walk: tombstones skipped, appended records visited (the cursor
    // bounds re-read the payload each step)
    let mut i = 0usize;
    loop {
        let n = match cx.heap.get(o) {
            Some(ObjectData::Map { entries, .. }) => entries.len(),
            _ => 0,
        };
        if i >= n {
            break;
        }
        let entry = match cx.heap.get(o) {
            Some(ObjectData::Map { entries, .. }) => entries.get(i).cloned().flatten(),
            _ => None,
        };
        i += 1;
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
    // spec: %MapIteratorPrototype%/%SetIteratorPrototype% -> %Iterator
    // .prototype% (the iterator-helpers proposal rewired the chain, so
    // `.map`/`.filter` are reachable on a Map values-iterator; ng agrees)
    let proto = cx.realm().iterator_proto;
    let cls = cx.intern("Object");
    let it = cx.heap.alloc(ObjectData::Ordinary {
        shape: Shape::new(ObjKind::Ordinary, cls),
        proto: Some(proto),
        props: PropMap::new(),
    });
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
    // @@toStringTag: "Map Iterator" / "Set Iterator" / "Array Iterator"
    let tag = match kind {
        "values" | "keys" | "entries" if matches!(cx.heap.get(target), Some(ObjectData::Set { .. })) => "Set Iterator",
        "values" | "keys" | "entries" if matches!(cx.heap.get(target), Some(ObjectData::Array { .. })) => "Array Iterator",
        _ => "Map Iterator",
    };
    let tt = PropKey::symbol(cx.realm().wks.to_string_tag.as_symbol().unwrap());
    cx.define_value(it, tt, JSValue::from(tag), PropFlags { writable: false, enumerable: false, configurable: true });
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
    let mut i = cx.to_number(cur)? as usize;
    // walk physical slots forward, skipping tombstones; the payload is
    // re-read at every step so mid-walk deletes skip and appends extend
    let mut j = i;
    let found: Option<(JSValue, JSValue)> = loop {
        match cx.heap.get(to) {
            Some(ObjectData::Map { entries, .. }) => match entries.get(j) {
                Some(Some(p)) => break Some(p.clone()),
                Some(None) => j += 1,
                None => break None,
            },
            Some(ObjectData::Set { entries, .. }) => match entries.get(j) {
                Some(Some(v)) => break Some((v.clone(), v.clone())),
                Some(None) => j += 1,
                None => break None,
            },
            _ => break None,
        }
    };
    let (k, v0) = match found {
        Some(p) => p,
        None => return Ok(step(cx, true, JSValue::Undefined)),
    };
    j += 1;
    let v = match kind {
        "keys" => k,
        "values" => v0,
        _ => new_arr(cx, vec![k, v0]),
    };
    cx.define_value(it, ikey, JSValue::from(j as f64), PropFlags::DEFAULT);
    Ok(step(cx, false, v))
}

fn map_keys_m(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, &this)?;
    Ok(make_coll_iter(cx, o, "keys"))
}

fn map_values_m(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, &this)?;
    Ok(make_coll_iter(cx, o, "values"))
}

fn map_entries_m(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = map_recv(cx, &this)?;
    Ok(make_coll_iter(cx, o, "entries"))
}

// ——————————————————————————————————————————————————————————— Set ———

fn set_recv(cx: &mut Context, this: &JSValue) -> JsResult<JSObject> {
    match this.as_object() {
        Some(o) if matches!(cx.heap.get(o), Some(ObjectData::Set { .. })) => Ok(o),
        _ => Err(type_err(cx, "Method Set.prototype.called on incompatible receiver")),
    }
}

fn set_vals(cx: &mut Context, o: JSObject) -> Vec<JSValue> {
    match cx.heap.get(o) {
        Some(ObjectData::Set { entries, .. }) => entries.iter().filter_map(|e| e.clone()).collect(),
        _ => Vec::new(),
    }
}

/// Index of the live slot holding `v` (O(1): SameValueZero hash index).
fn set_index(cx: &Context, o: JSObject, v: &JSValue) -> Option<usize> {
    match cx.heap.get(o) {
        Some(ObjectData::Set { index, .. }) => index.get(&CollKey::from(v)).copied(),
        _ => None,
    }
}

/// Insert `v` if absent (spec record-list append; hash index keeps probes
/// O(1)).
fn set_put(cx: &mut Context, o: JSObject, v: JSValue) {
    if let Some(ObjectData::Set { entries, index, size, .. }) = cx.heap.get_mut(o) {
        let ck = CollKey::from(&v);
        if !index.contains_key(&ck) {
            entries.push(Some(v));
            index.insert(ck, entries.len() - 1);
            *size += 1;
        }
    }
}

fn set_ctor(cx: &mut Context, new_target_obj: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let proto = cx.heap.proto_of(new_target_obj).flatten();
    let cls = cx.intern("Set");
    let s = cx.heap.alloc(ObjectData::Set {
        shape: Shape::new(ObjKind::Set, cls),
        proto,
        props: PropMap::new(),
        entries: Vec::new(),
        index: FxMap::default(),
        size: 0,
    });
    let arg = args.first().cloned().unwrap_or(JSValue::Undefined);
    if !arg.is_nullish() {
        let it = cx.get_iterator(arg)?;
        loop {
            match cx.iter_step(it)? {
                Some(v) => set_put(cx, s, v),
                None => break,
            }
        }
    }
    Ok(JSValue::Object(s))
}

fn set_add(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, &this)?;
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    set_put(cx, o, v);
    Ok(this)
}

fn set_delete(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, &this)?;
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    let ck = CollKey::from(&v);
    if let Some(ObjectData::Set { entries, index, size, .. }) = cx.heap.get_mut(o) {
        if let Some(i) = index.remove(&ck) {
            entries[i] = None; // tombstone: walks past it stay live
            *size -= 1;
            return Ok(JSValue::TRUE);
        }
    }
    Ok(JSValue::FALSE)
}

fn set_clear(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, &this)?;
    if let Some(ObjectData::Set { entries, index, size, .. }) = cx.heap.get_mut(o) {
        entries.clear();
        index.clear();
        *size = 0;
    }
    Ok(JSValue::Undefined)
}

fn set_has(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, &this)?;
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    Ok(JSValue::Bool(set_index(cx, o, &v).is_some()))
}

fn set_for_each(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, &this)?;
    let cb = callback_arg(cx, args)?;
    let ta = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    // live walk: tombstones skipped, appended members visited
    let mut i = 0usize;
    loop {
        let n = match cx.heap.get(o) {
            Some(ObjectData::Set { entries, .. }) => entries.len(),
            _ => 0,
        };
        if i >= n {
            break;
        }
        let v = match cx.heap.get(o) {
            Some(ObjectData::Set { entries, .. }) => entries.get(i).cloned().flatten(),
            _ => None,
        };
        i += 1;
        let v = match v {
            Some(v) => v,
            None => continue,
        };
        // Set#forEach calls cb(value, value, set).
        cx.call(cb.clone(), ta.clone(), &[v.clone(), v.clone(), this.clone()])?;
    }
    Ok(JSValue::Undefined)
}

fn set_values_m(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, &this)?;
    Ok(make_coll_iter(cx, o, "values"))
}

fn set_entries_m(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, &this)?;
    Ok(make_coll_iter(cx, o, "entries"))
}

// ——————————————————————————————————————————— ES2025 Set methods ———

/// `MAX_SAFE_INTEGER`; `.size` past it saturates (upstream `UINT64_MAX`).
const MAX_SAFE_SIZE: f64 = 9007199254740991.0;

/// TypeError carried as a real `RangeError` object.
#[inline]
fn range_err(cx: &mut Context, msg: &str) -> JsError {
    cx.throw_err("RangeError", msg)
}

/// The argument read as a *setlike*, mirroring upstream
/// `js_setlike_get_props`: `size` (finite, non-negative; `±Infinity` or
/// oversized saturates to `u64::MAX`), plus `.has` / `.keys` — all three
/// read and validated up front even on paths that never invoke `.has`. A
/// real `Set` argument takes its count and membership from the payload, so
/// its `.size` is never read and its `.has` never called (both are still
/// required to be present and callable).
struct SetLike {
    obj: JSObject,
    size: u64,
    has: JSValue,
    keys: JSValue,
}

fn setlike(cx: &mut Context, arg: JSValue) -> JsResult<SetLike> {
    let obj = arg.as_object().ok_or_else(|| type_err(cx, "Set method argument must be an object"))?;
    let size = match cx.heap.get(obj) {
        Some(ObjectData::Set { entries, .. }) => entries.len() as u64,
        _ => {
            let v = cx.get(JSValue::Object(obj), JSValue::from("size"))?;
            if v.is_undefined() {
                return Err(type_err(cx, ".size is undefined"));
            }
            let d = cx.to_number(v)?;
            if d.is_nan() {
                return Err(type_err(cx, ".size is not a legal size"));
            }
            if d < 0.0 {
                return Err(range_err(cx, ".size is not a legal size"));
            }
            if !d.is_finite() || d > MAX_SAFE_SIZE {
                u64::MAX
            } else {
                d as u64
            }
        }
    };
    let has = cx.get(JSValue::Object(obj), JSValue::from("has"))?;
    let has_ok = matches!(has.as_object(), Some(o) if cx.is_callable(o));
    if !has_ok {
        return Err(type_err(cx, ".has is not a function"));
    }
    let keys = cx.get(JSValue::Object(obj), JSValue::from("keys"))?;
    let keys_ok = matches!(keys.as_object(), Some(o) if cx.is_callable(o));
    if !keys_ok {
        return Err(type_err(cx, ".keys is not a function"));
    }
    Ok(SetLike { obj, size, has, keys })
}

impl SetLike {
    /// `GetIterator(Call(keys, setLike))`.
    fn iter(&self, cx: &mut Context) -> JsResult<JSObject> {
        let kv = cx.call(self.keys.clone(), JSValue::Object(self.obj), &[])?;
        cx.get_iterator(kv)
    }

    /// Membership probe against a non-`Set` setlike: `Call(has, v)` then
    /// `ToBoolean`.
    fn probe(&self, cx: &mut Context, v: &JSValue) -> JsResult<bool> {
        let r = cx.call(self.has.clone(), JSValue::Object(self.obj), &[v.clone()])?;
        Ok(Context::to_boolean(r))
    }
}

/// `IteratorClose`: invoke `it.return` when callable; a throw propagates.
fn iter_close(cx: &mut Context, it: JSObject) -> JsResult<()> {
    let r = cx.get(JSValue::Object(it), JSValue::from("return"))?;
    if let Some(ro) = r.as_object() {
        if cx.is_callable(ro) {
            cx.call(r, JSValue::Object(it), &[])?;
        }
    }
    Ok(())
}

/// Walk `this`' members with a live index cursor, matching the engine
/// record-list walk: the payload is re-read at every step, so a member
/// deleted ahead of the cursor is skipped and a member appended during the
/// walk is visited (slot positions are stable — deletes tombstone, never
/// shift — so mid-walk mutation behaves identically for every observer).
/// `f` returning `false` stops the walk (the spec's early-return paths —
/// no `IteratorClose` needed, there is no JS iterator here).
fn walk_set(cx: &mut Context, o: JSObject, mut f: impl FnMut(&mut Context, JSValue) -> JsResult<bool>) -> JsResult<()> {
    let mut i = 0usize;
    loop {
        // fresh borrow per step (mutating callbacks may change the payload);
        // clone only the single element, never the whole list. `None` past
        // the end stops; a tombstone within the end is skipped (a member
        // re-added during the walk is visited again — spec re-reads size).
        let slot: Option<Option<JSValue>> = match cx.heap.get(o) {
            Some(ObjectData::Set { entries, .. }) => entries.get(i).cloned(),
            _ => None,
        };
        let v = match slot {
            Some(Some(v)) => v,
            Some(None) => {
                i += 1;
                continue;
            }
            None => break,
        };
        i += 1;
        if !f(cx, v)? {
            break;
        }
    }
    Ok(())
}

/// A fresh `Set` on the realm's `Set.prototype` — the exact payload
/// `install()`'s constructor allocates — seeded with `entries` in order.
/// Members are written straight into the payload, never through `add`, so a
/// subclass receiver's overridden `add` stays uninvoked.
fn set_fresh(cx: &mut Context, entries: Vec<JSValue>) -> JSValue {
    let proto = cx.realm().set_proto;
    let cls = cx.intern("Set");
    let size = entries.len();
    let mut index = FxMap::default();
    let mut slots = Vec::with_capacity(size);
    for (i, v) in entries.into_iter().enumerate() {
        index.insert(CollKey::from(&v), i);
        slots.push(Some(v));
    }
    JSValue::Object(cx.heap.alloc(ObjectData::Set {
        shape: Shape::new(ObjKind::Set, cls),
        proto: Some(proto),
        props: PropMap::new(),
        entries: slots,
        index,
        size,
    }))
}

/// Linear find over a fresh local member list (the Set-operation helpers
/// build compact live vectors; the live-receiver probes go through
/// `set_index` instead).
fn vals_find(vals: &[JSValue], v: &JSValue) -> Option<usize> {
    vals.iter().position(|e| key_eq(e, v))
}

/// `Set#union(other)` — a copy of `|this|` extended with every `.keys()`
/// member missing from it, in that order.
fn set_union(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, &this)?;
    let sl = setlike(cx, args.first().cloned().unwrap_or(JSValue::Undefined))?;
    let mut out = set_vals(cx, o);
    let it = sl.iter(cx)?;
    while let Some(v) = cx.iter_step(it)? {
        if vals_find(&out, &v).is_none() {
            out.push(v);
        }
    }
    Ok(set_fresh(cx, out))
}

/// `Set#intersection(other)` — the *smaller* side drives: above `other`'s
/// size, iterate `.keys()` and keep the hits in `|this|`; otherwise walk
/// `|this|` and probe `other.has`. Duplicates out of a setlike iterator
/// collapse to their first occurrence.
fn set_intersection(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, &this)?;
    let sl = setlike(cx, args.first().cloned().unwrap_or(JSValue::Undefined))?;
    let mut out: Vec<JSValue> = Vec::new();
    if (set_vals(cx, o).len() as u64) > sl.size {
        let it = sl.iter(cx)?;
        while let Some(v) = cx.iter_step(it)? {
            if set_index(cx, o, &v).is_some() && vals_find(&out, &v).is_none() {
                out.push(v);
            }
        }
    } else {
        let slo = &sl;
        walk_set(cx, o, |cx, v| {
            if slo.probe(cx, &v)? && vals_find(&out, &v).is_none() {
                out.push(v);
            }
            Ok(true)
        })?;
    }
    Ok(set_fresh(cx, out))
}

/// `Set#difference(other)` — above `other`'s size, clone `|this|` and delete
/// every `.keys()` member it still holds; otherwise walk `|this|` and keep
/// the `other.has` misses.
fn set_difference(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, &this)?;
    let sl = setlike(cx, args.first().cloned().unwrap_or(JSValue::Undefined))?;
    if (set_vals(cx, o).len() as u64) > sl.size {
        let mut out = set_vals(cx, o);
        let it = sl.iter(cx)?;
        while let Some(v) = cx.iter_step(it)? {
            if let Some(i) = vals_find(&out, &v) {
                out.remove(i);
            }
        }
        Ok(set_fresh(cx, out))
    } else {
        let mut out: Vec<JSValue> = Vec::new();
        let slo = &sl;
        walk_set(cx, o, |cx, v| {
            if !slo.probe(cx, &v)? && vals_find(&out, &v).is_none() {
                out.push(v);
            }
            Ok(true)
        })?;
        Ok(set_fresh(cx, out))
    }
}

/// `Set#symmetricDifference(other)` — clone `|this|`, then fold in every
/// `.keys()` member: present in `|this|` → remove from the copy; absent from
/// both → add; present only in the copy → leave alone (a mutating iterator
/// erased it from `|this|`, and the copy already models the symmetric
/// difference).
fn set_symmetric_difference(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, &this)?;
    let sl = setlike(cx, args.first().cloned().unwrap_or(JSValue::Undefined))?;
    let mut out = set_vals(cx, o);
    let it = sl.iter(cx)?;
    while let Some(v) = cx.iter_step(it)? {
        let present = set_index(cx, o, &v).is_some();
        let idx = vals_find(&out, &v);
        if present {
            if let Some(i) = idx {
                out.remove(i);
            }
        } else if idx.is_none() {
            out.push(v);
        }
    }
    Ok(set_fresh(cx, out))
}

/// `Set#isSubsetOf(other)` — an over-sized receiver answers `false` without
/// touching the argument's iterator at all; otherwise every member must pass
/// `other.has`, and the walk stops at the first miss.
fn set_is_subset_of(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, &this)?;
    let sl = setlike(cx, args.first().cloned().unwrap_or(JSValue::Undefined))?;
    if (set_vals(cx, o).len() as u64) > sl.size {
        return Ok(JSValue::FALSE);
    }
    let mut subset = true;
    let slo = &sl;
    walk_set(cx, o, |cx, v| {
        if slo.probe(cx, &v)? {
            Ok(true)
        } else {
            subset = false;
            Ok(false)
        }
    })?;
    Ok(JSValue::Bool(subset))
}

/// `Set#isSupersetOf(other)` — an under-sized receiver answers `false`
/// without iterating; otherwise every `.keys()` member must already be in
/// `|this|`, closing the iterator at the first miss.
fn set_is_superset_of(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, &this)?;
    let sl = setlike(cx, args.first().cloned().unwrap_or(JSValue::Undefined))?;
    if (set_vals(cx, o).len() as u64) < sl.size {
        return Ok(JSValue::FALSE);
    }
    let mut superset = true;
    let it = sl.iter(cx)?;
    loop {
        match cx.iter_step(it)? {
            None => break,
            Some(v) => {
                if vals_find(&set_vals(cx, o), &v).is_some() {
                    continue;
                }
                iter_close(cx, it)?;
                superset = false;
                break;
            }
        }
    }
    Ok(JSValue::Bool(superset))
}

/// `Set#isDisjointFrom(other)` — the smaller side walks, the larger side is
/// probed; the first hit closes the iterator and answers `false`.
fn set_is_disjoint_from(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = set_recv(cx, &this)?;
    let sl = setlike(cx, args.first().cloned().unwrap_or(JSValue::Undefined))?;
    if (set_vals(cx, o).len() as u64) > sl.size {
        let mut disjoint = true;
        let it = sl.iter(cx)?;
        loop {
            match cx.iter_step(it)? {
                None => break,
                Some(v) => {
                    if set_index(cx, o, &v).is_some() {
                        iter_close(cx, it)?;
                        disjoint = false;
                        break;
                    }
                }
            }
        }
        return Ok(JSValue::Bool(disjoint));
    }
    let mut disjoint = true;
    let slo = &sl;
    walk_set(cx, o, |cx, v| {
        if slo.probe(cx, &v)? {
            disjoint = false;
            Ok(false)
        } else {
            Ok(true)
        }
    })?;
    Ok(JSValue::Bool(disjoint))
}

// ——————————————————————————————————————————————————————————— Weak* ———

/// Receiver check + flavor (`"map"|"set"`). `$weak` is written by each weak
/// ctor, so cross-class calls (`WeakSet.prototype.add` on a WeakMap) throw.
fn weak_recv(cx: &mut Context, this: &JSValue) -> JsResult<(JSObject, &'static str)> {
    // flavor lives on the ObjectData variant (ng parity: NO own props leak
    // into getOwnPropertyNames)
    let o = match this.as_object() {
        Some(o) => o,
        None => return Err(type_err(cx, "Weak collection method called on incompatible receiver")),
    };
    let kind = match cx.heap.get(o) {
        Some(ObjectData::Weak { is_map, .. }) if *is_map => "map",
        Some(ObjectData::Weak { .. }) => "set",
        _ => return Err(type_err(cx, "Weak collection method called on incompatible receiver")),
    };
    Ok((o, kind))
}

/// Object-or-symbol-or-TypeError: primitives other than symbols are rejected
/// (symbols are valid WeakMap/WeakSet keys per spec).
fn weak_key(cx: &mut Context, k: &JSValue) -> JsResult<()> {
    match k {
        // registered symbols are NOT `CanBeHeldWeakly` (spec + ng): they
        // live in a strong global registry, so a WeakMap keyed by one would
        // never release — reject them
        JSValue::Symbol(_) if cx.symbol_key_for(k.clone()).is_some() => {
            Err(type_err(cx, "invalid value used as weak collection key"))
        }
        JSValue::Object(_) | JSValue::Symbol(_) => Ok(()),
        _ => Err(type_err(cx, "invalid value used as weak collection key")),
    }
}

/// `CanonicalizeKeyedCollectionKey`: -0 collapses to +0 so the Map/Set
/// identity matches the value a callback observes.
#[inline]
fn canonical_key(k: JSValue) -> JSValue {
    match k {
        JSValue::Number(n) if n == 0.0 => JSValue::Number(0.0),
        other => other,
    }
}

/// Weak-key identity: objects and symbols compare by reference.
fn same_weak_key(a: &JSValue, b: &JSValue) -> bool {
    match (a, b) {
        (JSValue::Object(x), JSValue::Object(y)) => x == y,
        (JSValue::Symbol(x), JSValue::Symbol(y)) => x == y,
        _ => false,
    }
}

/// Presence test for a weak key (identity index probe).
fn weak_contains(cx: &Context, o: JSObject, k: &JSValue) -> bool {
    match weak_bits(k) {
        Some(b) => matches!(cx.heap.get(o), Some(ObjectData::Weak { windex, .. }) if windex.contains_key(&b)),
        None => false,
    }
}

/// Handle of a valid weak key (`same_weak_key` keys exactly).
fn weak_bits(k: &JSValue) -> Option<u64> {
    match k {
        JSValue::Object(o) | JSValue::Symbol(o) => Some((o.idx as u64) << 32 | o.gen as u64),
        _ => None,
    }
}



/// Insert-or-overwrite under `k` (which must already pass `weak_key`):
/// O(1) via the identity index; the pair array holds `[key, value]` pairs
/// and order is unobservable through the Weak API, so frees swap-remove.
fn weak_put(cx: &mut Context, o: JSObject, k: JSValue, v: JSValue) {
    let kb = weak_bits(&k).unwrap_or(0);
    // one mutable heap borrow for the whole op: overwrite in place, or
    // push + index (no pair-array allocation, no props walk)
    if let Some(ObjectData::Weak { wmap, windex, .. }) = cx.heap.get_mut(o) {
        match windex.get(&kb).copied() {
            Some(i) => wmap[i].1 = v,
            None => {
                wmap.push((k, v));
                windex.insert(kb, wmap.len() - 1);
            }
        }
    }
}

/// Remove `k` from the store; returns whether it was present. Swap-remove
/// keeps the pair array compact (the Weak API exposes no order).
fn weak_take(cx: &mut Context, o: JSObject, k: &JSValue) -> bool {
    let kb = match weak_bits(k) {
        Some(b) => b,
        None => return false,
    };
    if let Some(ObjectData::Weak { wmap, windex, .. }) = cx.heap.get_mut(o) {
        let i = match windex.remove(&kb) {
            Some(i) => i,
            None => return false,
        };
        // swap-remove: slot order is unobservable; re-register the moved key
        let last = wmap.len() - 1;
        if i != last {
            wmap.swap(i, last);
            if let Some(mb) = wmap.get(i).and_then(|p| weak_bits(&p.0)) {
                windex.insert(mb, i);
            }
        }
        wmap.pop();
        true
    } else {
        false
    }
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
        is_map: kind == "map",
        wmap: Vec::new(),
        windex: FxMap::default(),
    });
    // NOTE: no `$weak`/`$entries` own props (ng parity: getOwnPropertyNames
    // of a fresh WeakMap is [])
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
                weak_key(cx, &k)?;
                weak_put(cx, o, k, v);
            } else {
                weak_key(cx, &item)?;
                if !weak_contains(cx, o, &item) {
                    weak_put(cx, o, item, JSValue::TRUE);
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
    let (o, kind) = weak_recv(cx, &this)?;
    if kind != "map" {
        return Err(type_err(cx, "WeakSet has no get"));
    }
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let v = match (&k, cx.heap.get(o)) {
        (JSValue::Object(ko), Some(ObjectData::Weak { wmap, windex, .. })) | (JSValue::Symbol(ko), Some(ObjectData::Weak { wmap, windex, .. })) => {
            let kb = (ko.idx as u64) << 32 | ko.gen as u64;
            match windex.get(&kb).copied().and_then(|i| wmap.get(i)) {
                Some((_, v)) => v.clone(),
                None => JSValue::Undefined,
            }
        }
        _ => JSValue::Undefined,
    };
    Ok(v)
}

fn weak_set_m(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, kind) = weak_recv(cx, &this)?;
    if kind != "map" {
        return Err(type_err(cx, "WeakMap method called on incompatible receiver"));
    }
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    let v = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    weak_key(cx, &k)?;
    weak_put(cx, o, k, v);
    Ok(this)
}

/// WeakMap.prototype.getOrInsert (proposal, ng parity): the key must be a
/// valid weak key; a present key answers with the stored value.
fn weak_get_or_insert(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, kind) = weak_recv(cx, &this)?;
    if kind != "map" {
        return Err(type_err(cx, "WeakMap method called on incompatible receiver"));
    }
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    weak_key(cx, &k)?;
    let found = match (&k, cx.heap.get(o)) {
        (JSValue::Object(ko), Some(ObjectData::Weak { wmap, windex, .. })) | (JSValue::Symbol(ko), Some(ObjectData::Weak { wmap, windex, .. })) => {
            let kb = (ko.idx as u64) << 32 | ko.gen as u64;
            windex.get(&kb).copied().and_then(|i| wmap.get(i)).map(|(_, v)| v.clone())
        }
        _ => None,
    };
    if let Some(v) = found {
        return Ok(v);
    }
    let v = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    weak_put(cx, o, k, v.clone());
    Ok(v)
}

/// WeakMap.prototype.getOrInsertComputed: absent key calls `value(key)`
/// once and stores the result.
fn weak_get_or_insert_computed(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, kind) = weak_recv(cx, &this)?;
    if kind != "map" {
        return Err(type_err(cx, "WeakMap method called on incompatible receiver"));
    }
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    weak_key(cx, &k)?;
    let cb = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    match cb.as_object() {
        Some(co) if cx.is_callable(co) => {}
        _ => return Err(type_err(cx, "value must be callable")),
    }
    let found = match (&k, cx.heap.get(o)) {
        (JSValue::Object(ko), Some(ObjectData::Weak { wmap, windex, .. })) | (JSValue::Symbol(ko), Some(ObjectData::Weak { wmap, windex, .. })) => {
            let kb = (ko.idx as u64) << 32 | ko.gen as u64;
            windex.get(&kb).copied().and_then(|i| wmap.get(i)).map(|(_, v)| v.clone())
        }
        _ => None,
    };
    if let Some(v) = found {
        return Ok(v);
    }
    let created = cx.call(cb, JSValue::Undefined, &[k.clone()])?;
    weak_put(cx, o, k, created.clone());
    Ok(created)
}

fn weak_add(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, kind) = weak_recv(cx, &this)?;
    if kind != "set" {
        return Err(type_err(cx, "WeakSet method called on incompatible receiver"));
    }
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    weak_key(cx, &k)?;
    weak_put(cx, o, k, JSValue::TRUE);
    Ok(this)
}

fn weak_delete(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, _kind) = weak_recv(cx, &this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    Ok(JSValue::Bool(weak_take(cx, o, &k)))
}

fn weak_has(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, _kind) = weak_recv(cx, &this)?;
    let k = args.first().cloned().unwrap_or(JSValue::Undefined);
    Ok(JSValue::Bool(weak_contains(cx, o, &k)))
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
    let tagk = PropKey::symbol(realm.wks.to_string_tag.as_symbol().unwrap());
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
        ("getOrInsert", 2, map_get_or_insert),
        ("getOrInsertComputed", 2, map_get_or_insert_computed),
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
        ("isDisjointFrom", 1, set_is_disjoint_from),
        ("isSubsetOf", 1, set_is_subset_of),
        ("isSupersetOf", 1, set_is_superset_of),
        ("intersection", 1, set_intersection),
        ("difference", 1, set_difference),
        ("symmetricDifference", 1, set_symmetric_difference),
        ("union", 1, set_union),
        ("values", 0, set_values_m),
        ("entries", 0, set_entries_m),
    ] {
        def_hidden(cx, set_proto, name, len, f);
    }
    def_size(cx, set_proto);
    // `keys` is an alias of `values` (same function object), and so is
    // `@@iterator`. The ES2025 set methods rely on `keys` being present:
    // the setlike protocol reads `.keys()` off the *argument*, including
    // when that argument is itself a Set.
    let vk = atom_key(cx, "values");
    let values_fn = match cx.heap.own_prop(set_proto, &vk) {
        Some(Prop::Data { value, .. }) => value.clone(),
        _ => JSValue::Undefined,
    };
    cx.define_value(set_proto, iterator_wk, values_fn.clone(), HIDDEN);
    let kk = atom_key(cx, "keys");
    cx.define_value(set_proto, kk, values_fn, HIDDEN);

    // ——— WeakMap ———
    let weak_map_ctor = cx.new_native_ctor("WeakMap", 0, weak_map_ctor, JSValue::Undefined, Some((ObjKind::WeakMap, "WeakMap.prototype")));
    wire_ctor(cx, realm, "WeakMap", weak_map_ctor, weak_map_proto);
    for (name, len, f) in [
        ("get", 1usize, weak_get as NativeFn),
        ("set", 2, weak_set_m),
        ("getOrInsert", 2, weak_get_or_insert),
        ("getOrInsertComputed", 2, weak_get_or_insert_computed),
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

    // ——— scaffolding ———

    fn ctx() -> Context {
        Context::new()
    }

    /// Structural equality (JSValue has no PartialEq).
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

    fn ok(r: JsResult<JSValue>) -> JSValue {
        r.unwrap_or_else(|e| panic!("unexpected throw: {e}"))
    }

    fn assert_v(a: JSValue, b: JSValue, msg: &str) {
        assert!(eqv(&a, &b), "{msg}: {a:?} vs {b:?}");
    }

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

    /// `new <Ctor>(...)` fetched off the global.
    fn new_coll(cx: &mut Context, ctor_name: &str, args: &[JSValue]) -> JSValue {
        let ctor = ok(cx.get(cx.global_value(), JSValue::from(ctor_name)));
        ok(cx.construct(ctor, args, None))
    }

    fn call_m(cx: &mut Context, r: JSValue, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let f = cx.get(r.clone(), JSValue::from(name))?;
        cx.call(f, r, args)
    }

    fn ok_m(cx: &mut Context, r: JSValue, name: &str, args: &[JSValue]) -> JSValue {
        ok(call_m(cx, r, name, args))
    }

    /// Property read (resolves accessors such as `size`).
    fn prop(cx: &mut Context, r: JSValue, name: &str) -> JSValue {
        ok(cx.get(r, JSValue::from(name)))
    }

    /// Property read under a value key (well-known symbols).
    fn propv(cx: &mut Context, r: JSValue, key: JSValue) -> JSValue {
        ok(cx.get(r, key))
    }

    fn drain(cx: &mut Context, iter_v: JSValue) -> Vec<JSValue> {
        let it = cx.to_object(iter_v).unwrap();
        let mut out = Vec::new();
        loop {
            match cx.iter_step(it) {
                Ok(Some(x)) => out.push(x),
                Ok(None) => break,
                Err(e) => panic!("iter_step threw: {e}"),
            }
        }
        out
    }

    fn pair(cx: &mut Context, p: JSValue) -> (JSValue, JSValue) {
        let o = cx.to_object(p).unwrap();
        let e = cx.array_elems(o);
        (e[0].clone(), e[1].clone())
    }

    fn obj(cx: &mut Context) -> JSValue {
        cx.new_plain()
    }

    fn arr(cx: &mut Context, elems: Vec<JSValue>) -> JSValue {
        new_arr(cx, elems)
    }

    /// `[[k, v], ...]` pair iterable. Build pairs one at a time to keep the
    /// `&mut cx` borrows sequential.
    fn pairs(cx: &mut Context, xs: Vec<(JSValue, JSValue)>) -> JSValue {
        let mut items: Vec<JSValue> = Vec::with_capacity(xs.len());
        for (k, v) in xs {
            let p = arr(cx, vec![k, v]);
            items.push(p);
        }
        arr(cx, items)
    }

    /// Append every callback argument to the sink object in `$data`.
    fn spy_fn(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        let sink = cx.fn_data(f).as_object().expect("spy sink");
        for a in args {
            arr_push(cx, sink, a.clone());
        }
        Ok(JSValue::Undefined)
    }

    fn spy(cx: &mut Context, sink: JSObject) -> JSValue {
        cx.new_native_fn("spy", 3, spy_fn, JSValue::Object(sink))
    }

    /// Count invocations on the `$data` object (thisArg assertions).
    fn count_fn(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        let data = cx.fn_data(f);
        assert_v(this, data.clone(), "callback thisArg");
        let o = data.as_object().unwrap();
        let k = atom_key(cx, "hits");
        let n = match cx.heap.own_prop(o, &k) {
            Some(Prop::Data { value: JSValue::Number(x), .. }) => *x,
            _ => 0.0,
        };
        cx.define_value(o, k, JSValue::from(n + 1.0), PropFlags::DEFAULT);
        Ok(JSValue::Undefined)
    }

    /// Delete the visited key from `$data`'s map while iterating.
    fn del_current_fn(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        let m = cx.fn_data(f);
        call_m(cx, m, "delete", &[args[1].clone()])?;
        Ok(JSValue::Undefined)
    }

    fn boom(cx: &mut Context, _this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        Err(cx.throw_err("TypeError", "boom"))
    }

    fn fn0(_cx: &mut Context, _this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        Ok(JSValue::Undefined)
    }

    /// live slot count of a weak collection (test-only; store is inline)
    fn store_len(cx: &mut Context, w: &JSValue) -> usize {
        match cx.heap.get(w.as_object().unwrap()) {
            Some(ObjectData::Weak { wmap, .. }) => wmap.len(),
            _ => usize::MAX,
        }
    }

    fn store_keys(cx: &mut Context, w: &JSValue) -> Vec<JSValue> {
        let _ = w;
        let out = match cx.heap.get(w.as_object().unwrap()) {
            Some(ObjectData::Weak { wmap, .. }) => wmap.iter().map(|p| p.0.clone()).collect::<Vec<_>>(),
            _ => Vec::new(),
        };
        out
    }
    // ———— Map ————

    #[test]
    fn map_empty_basics() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        let size0 = prop(&mut cx, m.clone(), "size");
        assert_v(size0, JSValue::from(0.0), "empty size");
        assert!(call_m(&mut cx, m.clone(), "size", &[]).is_err(), "size is a getter, not callable");
        let miss = ok_m(&mut cx, m.clone(), "get", &[JSValue::from("x")]);
        assert_v(miss, JSValue::Undefined, "miss → undefined");
    }

    #[test]
    fn map_set_returns_this_and_get_roundtrips() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        let r = ok_m(&mut cx, m.clone(), "set", &[JSValue::from("a"), JSValue::from(1.0)]);
        assert_v(r, m.clone(), "set returns this");
        let got = ok_m(&mut cx, m.clone(), "get", &[JSValue::from("a")]);
        assert_v(got, JSValue::from(1.0), "get");
        let size = prop(&mut cx, m, "size");
        assert_v(size, JSValue::from(1.0), "size after set");
    }

    #[test]
    fn map_has_delete() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("a"), JSValue::TRUE]);
        let has = ok_m(&mut cx, m.clone(), "has", &[JSValue::from("a")]);
        assert_v(has, JSValue::TRUE, "has present");
        let miss = ok_m(&mut cx, m.clone(), "has", &[JSValue::from("b")]);
        assert_v(miss, JSValue::FALSE, "has absent");
        let del = ok_m(&mut cx, m.clone(), "delete", &[JSValue::from("a")]);
        assert_v(del, JSValue::TRUE, "delete present");
        let again = ok_m(&mut cx, m.clone(), "delete", &[JSValue::from("a")]);
        assert_v(again, JSValue::FALSE, "delete absent");
        let size = prop(&mut cx, m, "size");
        assert_v(size, JSValue::from(0.0), "size after delete");
    }

    #[test]
    fn map_update_keeps_position() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("a"), JSValue::from(1.0)]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("b"), JSValue::from(2.0)]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("a"), JSValue::from(99.0)]);
        let size = prop(&mut cx, m.clone(), "size");
        assert_v(size, JSValue::from(2.0), "update adds no slot");
        let it_keys = ok_m(&mut cx, m.clone(), "keys", &[]);
        let keys = drain(&mut cx, it_keys);
        assert_seq(keys, &[JSValue::from("a"), JSValue::from("b")], "key order");
        let got = ok_m(&mut cx, m, "get", &[JSValue::from("a")]);
        assert_v(got, JSValue::from(99.0), "value updated");
    }

    #[test]
    fn map_nan_key() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::NAN, JSValue::from("nan-val")]);
        let got = ok_m(&mut cx, m.clone(), "get", &[JSValue::NAN]);
        assert_v(got, JSValue::from("nan-val"), "NaN round-trips");
        let has = ok_m(&mut cx, m.clone(), "has", &[JSValue::NAN]);
        assert_v(has, JSValue::TRUE, "has NaN");
        ok_m(&mut cx, m.clone(), "set", &[JSValue::NAN, JSValue::from("again")]);
        let size = prop(&mut cx, m.clone(), "size");
        assert_v(size, JSValue::from(1.0), "NaN not duplicated");
        let got2 = ok_m(&mut cx, m.clone(), "get", &[JSValue::NAN]);
        assert_v(got2, JSValue::from("again"), "NaN value replaced");
        let it_entries = ok_m(&mut cx, m, "entries", &[]);
        let es = drain(&mut cx, it_entries);
        assert_pair(pair(&mut cx, es[0].clone()), JSValue::NAN, JSValue::from("again"), "NaN entry");
    }

    #[test]
    fn map_zero_and_negative_zero_share_a_key() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::number(-0.0), JSValue::from("m")]);
        let got = ok_m(&mut cx, m.clone(), "get", &[JSValue::from(0.0)]);
        assert_v(got, JSValue::from("m"), "+0 finds -0 key");
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from(0.0), JSValue::from("p")]);
        let size = prop(&mut cx, m.clone(), "size");
        assert_v(size, JSValue::from(1.0), "one key");
        let got2 = ok_m(&mut cx, m, "get", &[JSValue::number(-0.0)]);
        assert_v(got2, JSValue::from("p"), "value replaced through -0");
    }

    #[test]
    fn map_object_identity_keys() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        let a = obj(&mut cx);
        let b = obj(&mut cx);
        ok_m(&mut cx, m.clone(), "set", &[a.clone(), JSValue::from("A")]);
        ok_m(&mut cx, m.clone(), "set", &[b.clone(), JSValue::from("B")]);
        let ga = ok_m(&mut cx, m.clone(), "get", &[a.clone()]);
        assert_v(ga, JSValue::from("A"), "obj key a");
        let gb = ok_m(&mut cx, m.clone(), "get", &[b.clone()]);
        assert_v(gb, JSValue::from("B"), "obj key b");
        let fresh = obj(&mut cx);
        let miss = ok_m(&mut cx, m.clone(), "has", &[fresh]);
        assert_v(miss, JSValue::FALSE, "fresh object misses");
        let del = ok_m(&mut cx, m.clone(), "delete", &[a.clone()]);
        assert_v(del, JSValue::TRUE, "delete by identity");
        let gone = ok_m(&mut cx, m.clone(), "has", &[a]);
        assert_v(gone, JSValue::FALSE, "gone after delete");
        let keep = ok_m(&mut cx, m, "has", &[b]);
        assert_v(keep, JSValue::TRUE, "other survives");
    }

    #[test]
    fn map_insertion_order() {
        let mut cx = ctx();
        let seed = pairs(&mut cx, vec![
            (JSValue::from("c"), JSValue::from(3.0)),
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
        ]);
        let m = new_coll(&mut cx, "Map", &[seed]);
        let it_keys = ok_m(&mut cx, m.clone(), "keys", &[]);
        let keys = drain(&mut cx, it_keys);
        assert_seq(keys, &[JSValue::from("c"), JSValue::from("a"), JSValue::from("b")], "ctor order");
        let it_values = ok_m(&mut cx, m.clone(), "values", &[]);
        let vals = drain(&mut cx, it_values);
        assert_seq(vals, &[JSValue::from(3.0), JSValue::from(1.0), JSValue::from(2.0)], "values order");
        ok_m(&mut cx, m.clone(), "delete", &[JSValue::from("c")]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("c"), JSValue::from(9.0)]);
        let it_keys = ok_m(&mut cx, m, "keys", &[]);
        let keys2 = drain(&mut cx, it_keys);
        assert_seq(keys2, &[JSValue::from("a"), JSValue::from("b"), JSValue::from("c")], "reinsert goes last");
    }

    #[test]
    fn map_ctor_iterable_collapses_duplicates() {
        let mut cx = ctx();
        let seed = pairs(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
            (JSValue::from("a"), JSValue::from(3.0)),
        ]);
        let m = new_coll(&mut cx, "Map", &[seed]);
        let size = prop(&mut cx, m.clone(), "size");
        assert_v(size, JSValue::from(2.0), "dup key collapses");
        let got = ok_m(&mut cx, m.clone(), "get", &[JSValue::from("a")]);
        assert_v(got, JSValue::from(3.0), "later value wins");
        let it_keys = ok_m(&mut cx, m, "keys", &[]);
        let keys = drain(&mut cx, it_keys);
        assert_seq(keys, &[JSValue::from("a"), JSValue::from("b")], "first-insert position kept");
    }

    #[test]
    fn map_ctor_arg_validation() {
        let mut cx = ctx();
        let map_ctor = ok(cx.get(cx.global_value(), JSValue::from("Map")));
        assert!(cx.construct(map_ctor.clone(), &[JSValue::from(42.0)], None).is_err(), "non-iterable throws");
        let bad = arr(&mut cx, vec![JSValue::from(5.0)]);
        assert!(cx.construct(map_ctor.clone(), &[bad], None).is_err(), "non-pair element throws");
        assert!(cx.call(map_ctor, JSValue::Undefined, &[]).is_err(), "Map() without new throws");
        let by_undef = new_coll(&mut cx, "Map", &[JSValue::Undefined]);
        let s1 = prop(&mut cx, by_undef, "size");
        assert_v(s1, JSValue::from(0.0), "undefined arg → empty");
        let by_null = new_coll(&mut cx, "Map", &[JSValue::Null]);
        let s2 = prop(&mut cx, by_null, "size");
        assert_v(s2, JSValue::from(0.0), "null arg → empty");
    }

    // ———— forEach ————

    #[test]
    fn map_for_each_arg_order_is_value_key_map() {
        let mut cx = ctx();
        let seed = pairs(&mut cx, vec![
            (JSValue::from("k1"), JSValue::from("v1")),
            (JSValue::from("k2"), JSValue::from("v2")),
        ]);
        let m = new_coll(&mut cx, "Map", &[seed]);
        let sink = cx.new_array().as_object().unwrap();
        let cb = spy(&mut cx, sink);
        let r = ok_m(&mut cx, m.clone(), "forEach", &[cb]);
        assert_v(r, JSValue::Undefined, "forEach → undefined");
        let got = cx.array_elems(sink);
        assert_seq(got[..2].to_vec(), &[JSValue::from("v1"), JSValue::from("k1")], "first call");
        assert!(eqv(&got[2], &m), "third arg is the map");
        assert_seq(got[3..5].to_vec(), &[JSValue::from("v2"), JSValue::from("k2")], "second call");
        assert!(eqv(&got[5], &m), "third arg is the map");
    }

    #[test]
    fn map_for_each_this_arg_and_callable_check() {
        let mut cx = ctx();
        let seed = pairs(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
        ]);
        let m = new_coll(&mut cx, "Map", &[seed]);
        let ta = obj(&mut cx);
        let cb = cx.new_native_fn("cb", 3, count_fn, ta.clone());
        ok_m(&mut cx, m.clone(), "forEach", &[cb, ta.clone()]);
        let hits = prop(&mut cx, ta, "hits");
        assert_v(hits, JSValue::from(2.0), "invoked once per entry with thisArg");
        assert!(call_m(&mut cx, m.clone(), "forEach", &[JSValue::from(1.0)]).is_err(), "non-callable → TypeError");
        assert!(call_m(&mut cx, m, "forEach", &[JSValue::Undefined]).is_err(), "missing callback → TypeError");
    }

    #[test]
    fn map_for_each_delete_during_iteration() {
        let mut cx = ctx();
        let seed = pairs(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
            (JSValue::from("c"), JSValue::from(3.0)),
        ]);
        let m = new_coll(&mut cx, "Map", &[seed]);
        let cb = cx.new_native_fn("del", 2, del_current_fn, m.clone());
        ok_m(&mut cx, m.clone(), "forEach", &[cb]);
        // self-deleting callback: every live record is visited; deleting the
        // current key tombstones its slot and the walk advances to the next
        // (node: seen a,b,c; the map ends empty).
        let it_keys = ok_m(&mut cx, m.clone(), "keys", &[]);
        let after = drain(&mut cx, it_keys);
        assert!(after.is_empty(), "map empty after self-delete walk");
        // deleting the *pending* slot skips it
        let seed2 = pairs(&mut cx, vec![
            (JSValue::from("x"), JSValue::from(1.0)),
            (JSValue::from("y"), JSValue::from(2.0)),
        ]);
        let m2 = new_coll(&mut cx, "Map", &[seed2]);
        let seen = cx.new_array().as_object().unwrap();
        let cb2 = cx.new_native_fn("cb", 1, spy_fn, JSValue::Object(seen));
        // pre-delete 'x' then forEach: slot 0 tombstoned, slot 1 live
        ok_m(&mut cx, m2.clone(), "delete", &[JSValue::from("x")]);
        ok_m(&mut cx, m2.clone(), "forEach", &[cb2]);
        // spy records every callback argument: (value, key, map) of the survivor
        let got = cx.array_elems(seen);
        assert_seq(got[..2].to_vec(), &[JSValue::from(2.0), JSValue::from("y")], "only survivor visited");
        assert!(eqv(&got[2], &m2), "third arg is the map");
    }

    #[test]
    fn map_clear() {
        let mut cx = ctx();
        let seed = pairs(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
        ]);
        let m = new_coll(&mut cx, "Map", &[seed]);
        let r = ok_m(&mut cx, m.clone(), "clear", &[]);
        assert_v(r, JSValue::Undefined, "clear → undefined");
        let size = prop(&mut cx, m.clone(), "size");
        assert_v(size, JSValue::from(0.0), "size 0");
        let it_entries = ok_m(&mut cx, m.clone(), "entries", &[]);
        let es = drain(&mut cx, it_entries);
        assert!(es.is_empty(), "iterators empty");
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("c"), JSValue::from(3.0)]);
        let size2 = prop(&mut cx, m, "size");
        assert_v(size2, JSValue::from(1.0), "usable after clear");
    }

    // ———— descriptors / shape ————

    #[test]
    fn size_is_hidden_accessor_on_both_protos() {
        let mut cx = ctx();
        let mp = cx.realm().map_proto;
        let sp = cx.realm().set_proto;
        for proto in [mp, sp] {
            let k = atom_key(&mut cx, "size");
            match cx.heap.own_prop(proto, &k).cloned() {
                Some(Prop::Accessor { get, set, flags }) => {
                    assert!(!get.is_undefined(), "getter present");
                    assert!(set.is_undefined(), "no setter");
                    assert!(!flags.enumerable, "non-enumerable");
                    assert!(flags.configurable, "configurable");
                }
                other => panic!("size must be accessor, got {other:?}"),
            }
        }
        let m = new_coll(&mut cx, "Map", &[]);
        assert!(cx.for_in_keys(m.as_object().unwrap()).is_empty(), "instance for-in empty");
        assert!(cx.own_keys(mp).is_empty(), "Map.prototype members hidden");
        assert!(cx.own_keys(sp).is_empty(), "Set.prototype members hidden");
    }

    #[test]
    fn map_proto_wiring() {
        let mut cx = ctx();
        let proto = cx.realm().map_proto;
        for n in ["get", "set", "delete", "clear", "has", "forEach", "keys", "values", "entries"] {
            let k = atom_key(&mut cx, n);
            assert!(matches!(cx.heap.own_prop(proto, &k), Some(Prop::Data { flags, .. }) if !flags.enumerable), "Map.prototype.{n}");
        }
        let map_ctor = ok(cx.get(cx.global_value(), JSValue::from("Map")));
        let ctor = prop(&mut cx, JSValue::Object(proto), "constructor");
        assert_v(ctor, map_ctor, "constructor === Map");
        let it_wk = cx.realm().wks.iterator.clone();
        let tag_wk = cx.realm().wks.to_string_tag.clone();
        let iter_v = propv(&mut cx, JSValue::Object(proto), it_wk);
        let entries_v = prop(&mut cx, JSValue::Object(proto), "entries");
        assert_v(iter_v, entries_v, "Map @@iterator === entries");
        let tag = propv(&mut cx, JSValue::Object(proto), tag_wk);
        assert_v(tag, JSValue::from("Map"), "@@toStringTag");
        let obj_proto = cx.realm().object_proto;
        let ts_here = prop(&mut cx, JSValue::Object(proto), "toString");
        let ts_obj = prop(&mut cx, JSValue::Object(obj_proto), "toString");
        assert_v(ts_here, ts_obj, "inherits Object.prototype.toString");
    }

    #[test]
    fn iterators_resume_restart_and_snapshot() {
        let mut cx = ctx();
        let seed = pairs(&mut cx, vec![
            (JSValue::from("a"), JSValue::from(1.0)),
            (JSValue::from("b"), JSValue::from(2.0)),
        ]);
        let m = new_coll(&mut cx, "Map", &[seed]);
        let iv_it = ok_m(&mut cx, m.clone(), "entries", &[]);
        let it = cx.to_object(iv_it).unwrap();
        let p1 = cx.iter_step(it).unwrap().unwrap();
        assert_pair(pair(&mut cx, p1), JSValue::from("a"), JSValue::from(1.0), "step 1");
        // resuming the same iterator continues at the next slot
        let p2 = cx.iter_step(it).unwrap().unwrap();
        assert_pair(pair(&mut cx, p2), JSValue::from("b"), JSValue::from(2.0), "step 2");
        // it[Symbol.iterator]() === it
        let it_wk = cx.realm().wks.iterator.clone();
        let self_m = ok(cx.get(JSValue::Object(it), it_wk));
        let again = ok(cx.call(self_m, JSValue::Object(it), &[]));
        assert_v(again, JSValue::Object(it), "iterator re-entry returns itself");
        // exhausted
        assert!(cx.iter_step(it).unwrap().is_none(), "done");
        // new iterator restarts
        let iv_fresh_it = ok_m(&mut cx, m, "keys", &[]);
        let fresh_it = cx.to_object(iv_fresh_it).unwrap();
        let k0 = cx.iter_step(fresh_it).unwrap().unwrap();
        assert_v(k0, JSValue::from("a"), "fresh iterator starts at 0");
    }

    #[test]
    fn iterator_is_live_and_resumes_after_growth() {
        let mut cx = ctx();
        let seed = pairs(&mut cx, vec![(JSValue::from("a"), JSValue::from(1.0))]);
        let m = new_coll(&mut cx, "Map", &[seed]);
        let iv_it = ok_m(&mut cx, m.clone(), "values", &[]);
        let it = cx.to_object(iv_it).unwrap();
        let v1 = cx.iter_step(it).unwrap().unwrap();
        assert_v(v1, JSValue::from(1.0), "first");
        ok_m(&mut cx, m.clone(), "set", &[JSValue::from("b"), JSValue::from(2.0)]);
        let v2 = cx.iter_step(it).unwrap().unwrap();
        assert_v(v2, JSValue::from(2.0), "growth visible live");
        assert!(cx.iter_step(it).unwrap().is_none(), "drained");
        // spec parity (V8/QuickJS): a done iterator resumes if the map grows
        ok_m(&mut cx, m, "set", &[JSValue::from("c"), JSValue::from(3.0)]);
        let v3 = cx.iter_step(it).unwrap().unwrap();
        assert_v(v3, JSValue::from(3.0), "resumes into growth");
        assert!(cx.iter_step(it).unwrap().is_none(), "drained again");
    }

    // ———— Set ————

    #[test]
    fn set_basics() {
        let mut cx = ctx();
        let s = new_coll(&mut cx, "Set", &[]);
        let size0 = prop(&mut cx, s.clone(), "size");
        assert_v(size0, JSValue::from(0.0), "empty");
        let a1 = ok_m(&mut cx, s.clone(), "add", &[JSValue::from(1.0)]);
        assert_v(a1, s.clone(), "add returns this");
        let a2 = ok_m(&mut cx, s.clone(), "add", &[JSValue::from(1.0)]);
        assert_v(a2, s.clone(), "second add returns this");
        let size1 = prop(&mut cx, s.clone(), "size");
        assert_v(size1, JSValue::from(1.0), "no duplicate");
        let has = ok_m(&mut cx, s.clone(), "has", &[JSValue::from(1.0)]);
        assert_v(has, JSValue::TRUE, "has");
        let del = ok_m(&mut cx, s.clone(), "delete", &[JSValue::from(1.0)]);
        assert_v(del, JSValue::TRUE, "delete hit");
        let del2 = ok_m(&mut cx, s, "delete", &[JSValue::from(1.0)]);
        assert_v(del2, JSValue::FALSE, "delete miss");
    }

    #[test]
    fn set_nan_zero_and_object_order() {
        let mut cx = ctx();
        let s = new_coll(&mut cx, "Set", &[]);
        ok_m(&mut cx, s.clone(), "add", &[JSValue::NAN]);
        ok_m(&mut cx, s.clone(), "add", &[JSValue::NAN]);
        ok_m(&mut cx, s.clone(), "add", &[JSValue::number(-0.0)]);
        ok_m(&mut cx, s.clone(), "add", &[JSValue::from(0.0)]);
        let size = prop(&mut cx, s.clone(), "size");
        assert_v(size, JSValue::from(2.0), "NaN + one zero");
        let a = obj(&mut cx);
        let b = obj(&mut cx);
        ok_m(&mut cx, s.clone(), "add", &[a.clone()]);
        ok_m(&mut cx, s.clone(), "add", &[b.clone()]);
        ok_m(&mut cx, s.clone(), "add", &[a.clone()]);
        let it_values = ok_m(&mut cx, s.clone(), "values", &[]);
        let vals = drain(&mut cx, it_values);
        assert_seq(vals, &[JSValue::NAN, JSValue::from(0.0), a.clone(), b.clone()], "insertion order");
        let it_entries = ok_m(&mut cx, s, "entries", &[]);
        let es = drain(&mut cx, it_entries);
        assert_pair(pair(&mut cx, es[0].clone()), JSValue::NAN, JSValue::NAN, "entries is [v, v]");
    }

    #[test]
    fn set_ctor_iterable_and_clear() {
        let mut cx = ctx();
        let seed = arr(&mut cx, vec![JSValue::from(1.0), JSValue::from(2.0), JSValue::from(1.0), JSValue::NAN, JSValue::NAN]);
        let s = new_coll(&mut cx, "Set", &[seed]);
        let size = prop(&mut cx, s.clone(), "size");
        assert_v(size, JSValue::from(3.0), "ctor dedups");
        let cleared = ok_m(&mut cx, s.clone(), "clear", &[]);
        assert_v(cleared, JSValue::Undefined, "clear");
        let size0 = prop(&mut cx, s, "size");
        assert_v(size0, JSValue::from(0.0), "cleared");
        let set_ctor = ok(cx.get(cx.global_value(), JSValue::from("Set")));
        assert!(cx.construct(set_ctor, &[JSValue::from(true)], None).is_err(), "non-iterable throws");
    }

    #[test]
    fn set_iterator_is_values_identity() {
        let mut cx = ctx();
        let sp = cx.realm().set_proto;
        let it_wk = cx.realm().wks.iterator.clone();
        let iter_v = propv(&mut cx, JSValue::Object(sp), it_wk);
        let values_v = prop(&mut cx, JSValue::Object(sp), "values");
        assert_v(iter_v.clone(), values_v, "Set @@iterator === values");
        let seed = arr(&mut cx, vec![JSValue::from("q")]);
        let s = new_coll(&mut cx, "Set", &[seed]);
        let it = ok(cx.call(iter_v, s, &[]));
        let vals = drain(&mut cx, it);
        assert_seq(vals, &[JSValue::from("q")], "iterate through @@iterator");
    }

    #[test]
    fn set_for_each_value_value_set() {
        let mut cx = ctx();
        let seed = arr(&mut cx, vec![JSValue::from("x"), JSValue::from("y")]);
        let s = new_coll(&mut cx, "Set", &[seed]);
        let sink = cx.new_array().as_object().unwrap();
        let cb = spy(&mut cx, sink);
        ok_m(&mut cx, s.clone(), "forEach", &[cb]);
        let got = cx.array_elems(sink);
        assert_seq(got[..2].to_vec(), &[JSValue::from("x"), JSValue::from("x")], "cb(v, v)");
        assert!(eqv(&got[2], &s), "third arg is the set");
        assert_seq(got[3..5].to_vec(), &[JSValue::from("y"), JSValue::from("y")], "second call");
        assert!(eqv(&got[5], &s), "third arg is the set");
        let ta = obj(&mut cx);
        let cb2 = cx.new_native_fn("cb", 3, count_fn, ta.clone());
        ok_m(&mut cx, s, "forEach", &[cb2, ta.clone()]);
        let hits = prop(&mut cx, ta, "hits");
        assert_v(hits, JSValue::from(2.0), "thisArg honored");
    }

    #[test]
    fn set_holes_in_iterable_collapse() {
        let mut cx = ctx();
        let array_ctor = ok(cx.get(cx.global_value(), JSValue::from("Array")));
        let holes = ok(cx.construct(array_ctor, &[JSValue::from(3.0)], None));
        let s = new_coll(&mut cx, "Set", &[holes]);
        let size = prop(&mut cx, s.clone(), "size");
        assert_v(size, JSValue::from(1.0), "three undefined holes → one member");
        let has = ok_m(&mut cx, s, "has", &[JSValue::Undefined]);
        assert_v(has, JSValue::TRUE, "undefined is the member");
    }

    // ———— receiver validation ————

    #[test]
    fn cross_class_receivers_throw() {
        let mut cx = ctx();
        let sp_ref = cx.realm().set_proto;
        let mp_ref = cx.realm().map_proto;
        let m = new_coll(&mut cx, "Map", &[]);
        let s = new_coll(&mut cx, "Set", &[]);
        assert!(call_m(&mut cx, s.clone(), "get", &[JSValue::from(1.0)]).is_err(), "Set has no get");
        assert!(call_m(&mut cx, m.clone(), "add", &[JSValue::from(1.0)]).is_err(), "Map has no add");
        let add = prop(&mut cx, JSValue::Object(sp_ref), "add");
        assert!(cx.call(add, m.clone(), &[JSValue::from(1.0)]).is_err(), "Set#add on Map receiver");
        let get = prop(&mut cx, JSValue::Object(mp_ref), "get");
        assert!(cx.call(get, JSValue::from("str"), &[]).is_err(), "Map#get on primitive");
        let fe = prop(&mut cx, JSValue::Object(mp_ref), "forEach");
        let cb = cx.new_native_fn("cb", 0, fn0, JSValue::Undefined);
        assert!(cx.call(fe, JSValue::from(7.0), &[cb]).is_err(), "forEach on primitive");
    }

    #[test]
    fn size_getter_receiver_check() {
        let mut cx = ctx();
        let proto = cx.realm().map_proto;
        let k = atom_key(&mut cx, "size");
        let getter = match cx.heap.own_prop(proto, &k) {
            Some(Prop::Accessor { get, .. }) => get.clone(),
            other => panic!("expected accessor: {other:?}"),
        };
        assert!(cx.call(getter.clone(), JSValue::from(1.0), &[]).is_err(), "primitive receiver throws");
        let plain = obj(&mut cx);
        assert!(cx.call(getter, plain, &[]).is_err(), "ordinary object receiver throws");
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
    fn weak_map_identity_semantics() {
        let mut cx = ctx();
        let wm = new_coll(&mut cx, "WeakMap", &[]);
        let a = obj(&mut cx);
        let b = obj(&mut cx);
        let r = ok_m(&mut cx, wm.clone(), "set", &[a.clone(), JSValue::from("A")]);
        assert_v(r, wm.clone(), "set returns this");
        let ga = ok_m(&mut cx, wm.clone(), "get", &[a.clone()]);
        assert_v(ga, JSValue::from("A"), "get");
        ok_m(&mut cx, wm.clone(), "set", &[b.clone(), JSValue::from("B")]);
        ok_m(&mut cx, wm.clone(), "set", &[a.clone(), JSValue::from("A2")]);
        let ga2 = ok_m(&mut cx, wm.clone(), "get", &[a.clone()]);
        assert_v(ga2, JSValue::from("A2"), "replace updates value");
        let keys = store_keys(&mut cx, &wm);
        assert_seq(keys, &[a.clone(), b.clone()], "no duplicate slot on replace");
        let has = ok_m(&mut cx, wm.clone(), "has", &[a.clone()]);
        assert_v(has, JSValue::TRUE, "has");
        let del = ok_m(&mut cx, wm.clone(), "delete", &[a.clone()]);
        assert_v(del, JSValue::TRUE, "delete");
        let del2 = ok_m(&mut cx, wm.clone(), "delete", &[a]);
        assert_v(del2, JSValue::FALSE, "delete twice");
        let keys2 = store_keys(&mut cx, &wm);
        assert_seq(keys2, &[b.clone()], "survivor keeps place");
    }

    #[test]
    fn weak_primitive_lookups_are_silent() {
        let mut cx = ctx();
        let wm = new_coll(&mut cx, "WeakMap", &[]);
        let g = ok_m(&mut cx, wm.clone(), "get", &[JSValue::from("x")]);
        assert_v(g, JSValue::Undefined, "primitive get → undefined");
        let h = ok_m(&mut cx, wm.clone(), "has", &[JSValue::Null]);
        assert_v(h, JSValue::FALSE, "primitive has → false");
        let d = ok_m(&mut cx, wm, "delete", &[JSValue::from(9.0)]);
        assert_v(d, JSValue::FALSE, "primitive delete → false");
    }

    #[test]
    fn weak_set_primitive_keys_throw() {
        let mut cx = ctx();
        let ws = new_coll(&mut cx, "WeakSet", &[]);
        for prim in [JSValue::from("x"), JSValue::from(1.0), JSValue::Undefined, JSValue::Null, JSValue::NAN] {
            assert!(call_m(&mut cx, ws.clone(), "add", &[prim.clone()]).is_err(), "primitive rejected: {prim:?}");
        }
        let k = obj(&mut cx);
        let r = ok_m(&mut cx, ws.clone(), "add", &[k.clone()]);
        assert_v(r, ws.clone(), "add returns this");
        let has = ok_m(&mut cx, ws.clone(), "has", &[k.clone()]);
        assert_v(has, JSValue::TRUE, "has");
        ok_m(&mut cx, ws.clone(), "add", &[k.clone()]);
        assert_eq!(store_len(&mut cx, &ws), 1, "identity dedup");
    }

    #[test]
    fn weak_ctor_iterables() {
        let mut cx = ctx();
        let a = obj(&mut cx);
        let b = obj(&mut cx);
        let seed = pairs(&mut cx, vec![
            (a.clone(), JSValue::from(1.0)),
            (b.clone(), JSValue::from(2.0)),
            (a.clone(), JSValue::from(3.0)),
        ]);
        let wm = new_coll(&mut cx, "WeakMap", &[seed]);
        let ga = ok_m(&mut cx, wm.clone(), "get", &[a]);
        assert_v(ga, JSValue::from(3.0), "later pair wins");
        let gb = ok_m(&mut cx, wm.clone(), "get", &[b.clone()]);
        assert_v(gb, JSValue::from(2.0), "b intact");
        assert_eq!(store_len(&mut cx, &wm), 2, "no dup slot");
        let seed2 = arr(&mut cx, vec![b.clone(), b.clone()]);
        let ws = new_coll(&mut cx, "WeakSet", &[seed2]);
        assert_eq!(store_len(&mut cx, &ws), 1, "WeakSet dedups");
        let wm_ctor = ok(cx.get(cx.global_value(), JSValue::from("WeakMap")));
        let ws_ctor = ok(cx.get(cx.global_value(), JSValue::from("WeakSet")));
        let bad = pairs(&mut cx, vec![(JSValue::from("p"), JSValue::from(1.0))]);
        assert!(cx.construct(wm_ctor, &[bad], None).is_err(), "primitive key in iterable throws");
        let bad2 = arr(&mut cx, vec![JSValue::from("p")]);
        assert!(cx.construct(ws_ctor, &[bad2], None).is_err(), "primitive element throws");
        let empty = new_coll(&mut cx, "WeakMap", &[]);
        assert_eq!(store_len(&mut cx, &empty), 0, "no-arg ctor → empty");
    }

    #[test]
    fn weak_protos_have_no_iteration_surface() {
        let mut cx = ctx();
        let wmp = cx.realm().weak_map_proto;
        let wsp = cx.realm().weak_set_proto;
        for n in ["forEach", "keys", "values", "entries", "size", "clear"] {
            assert!(prop(&mut cx, JSValue::Object(wmp), n).is_undefined(), "WeakMap.prototype.{n} absent");
            assert!(prop(&mut cx, JSValue::Object(wsp), n).is_undefined(), "WeakSet.prototype.{n} absent");
        }
        let wm_ctor = ok(cx.get(cx.global_value(), JSValue::from("WeakMap")));
        let ws_ctor = ok(cx.get(cx.global_value(), JSValue::from("WeakSet")));
        let wc = prop(&mut cx, JSValue::Object(wmp), "constructor");
        assert_v(wc, wm_ctor, "WeakMap ctor wired");
        let sc = prop(&mut cx, JSValue::Object(wsp), "constructor");
        assert_v(sc, ws_ctor, "WeakSet ctor wired");
        // cross-class: WeakMap#get on a WeakSet instance throws, WeakSet#add on WeakMap throws
        let wm = new_coll(&mut cx, "WeakMap", &[]);
        let ws = new_coll(&mut cx, "WeakSet", &[]);
        let k = obj(&mut cx);
        assert!(call_m(&mut cx, ws.clone(), "get", &[k.clone()]).is_err(), "WeakSet#get missing");
        assert!(call_m(&mut cx, ws.clone(), "set", &[k.clone(), JSValue::from(1.0)]).is_err(), "WeakSet#set missing");
        assert!(call_m(&mut cx, wm, "add", &[k]).is_err(), "WeakMap#add missing");
    }

    #[test]
    fn weak_store_is_hidden_but_functional() {
        let mut cx = ctx();
        let wm = new_coll(&mut cx, "WeakMap", &[]);
        let k = obj(&mut cx);
        ok_m(&mut cx, wm.clone(), "set", &[k.clone(), JSValue::from(1.0)]);
        assert!(cx.own_keys(wm.as_object().unwrap()).is_empty(), "nothing enumerable");
        assert!(cx.for_in_keys(wm.as_object().unwrap()).is_empty(), "for-in empty");
        assert!(cx.own_keys(wm.as_object().unwrap()).iter().all(|x| x.as_str() != Some("$entries")), "$entries non-enumerable");
        assert_eq!(store_len(&mut cx, &wm), 1, "store holds the pair");
    }

    #[test]
    fn weak_mixed_workload() {
        let mut cx = ctx();
        let wm = new_coll(&mut cx, "WeakMap", &[]);
        let mut keys = Vec::new();
        for i in 0..20i32 {
            let k = obj(&mut cx);
            ok_m(&mut cx, wm.clone(), "set", &[k.clone(), JSValue::from(i as f64)]);
            keys.push(k);
        }
        assert_eq!(store_len(&mut cx, &wm), 20);
        for (i, k) in keys.iter().enumerate() {
            let got = ok_m(&mut cx, wm.clone(), "get", &[k.clone()]);
            assert_v(got, JSValue::from(i as f64), "roundtrip");
        }
        for k in keys.iter().take(10) {
            ok_m(&mut cx, wm.clone(), "delete", &[k.clone()]);
        }
        assert_eq!(store_len(&mut cx, &wm), 10);
        let gone = ok_m(&mut cx, wm.clone(), "has", &[keys[0].clone()]);
        assert_v(gone, JSValue::FALSE, "deleted gone");
        let keep = ok_m(&mut cx, wm, "has", &[keys[19].clone()]);
        assert_v(keep, JSValue::TRUE, "survivor present");
    }

    // ———— global wiring ————

    #[test]
    fn ctors_registered_and_shaped() {
        let mut cx = ctx();
        let protos: [(&str, JSObject); 4] = [
            ("Map", cx.realm().map_proto),
            ("Set", cx.realm().set_proto),
            ("WeakMap", cx.realm().weak_map_proto),
            ("WeakSet", cx.realm().weak_set_proto),
        ];
        let global = cx.global_value();
        for (n, proto) in protos {
            let c = ok(cx.get(global.clone(), JSValue::from(n)));
            let co = c.as_object().unwrap();
            assert!(cx.is_ctor(co), "{n} constructible");
            let native_ctor = match cx.heap.get(co) {
                Some(ObjectData::Function { func, .. }) => matches!(func.flavor, crate::object::FnFlavor::NativeCtor { .. }),
                _ => false,
            };
            assert!(native_ctor, "{n} is a native ctor");
            let nm = ok(cx.get(c.clone(), JSValue::from("name")));
            assert_v(nm, JSValue::from(n), "{n}.name");
            let len = ok(cx.get(c.clone(), JSValue::from("length")));
            assert_v(len, JSValue::from(0.0), "{n}.length");
            assert!(cx.realm().ctors.contains_key(n), "{n} in realm.ctors");
            let pp = ok(cx.get(c, JSValue::from("prototype")));
            assert_v(pp, JSValue::Object(proto), "{n}.prototype is the realm proto");
        }
        // hidden on the global (non-enumerable)
        let keys = cx.own_keys(cx.realm().global);
        assert!(keys.iter().all(|k| k.as_str() != Some("Map")), "Map hidden on global");
    }

    #[test]
    fn instanceof_and_proto_chain() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        let map_ctor = ok(cx.get(cx.global_value(), JSValue::from("Map")));
        let in_map = cx.instance_of(m, map_ctor).unwrap();
        assert!(in_map, "instanceof Map");
        let set_ctor = ok(cx.get(cx.global_value(), JSValue::from("Set")));
        let m2 = new_coll(&mut cx, "Map", &[]);
        let not_set = cx.instance_of(m2, set_ctor).unwrap();
        assert!(!not_set, "Map !instanceof Set");
        assert_eq!(cx.heap.proto_of(cx.realm().map_proto).flatten(), Some(cx.realm().object_proto));
        assert_eq!(cx.heap.proto_of(cx.realm().weak_set_proto).flatten(), Some(cx.realm().object_proto));
    }

    #[test]
    fn instance_methods_resolve_via_proto_and_throw_on_call_without_new() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        let fv = prop(&mut cx, m.clone(), "get");
        assert_eq!(cx.typeof_value(fv), "function", "get via proto");
        let fv = prop(&mut cx, m, "forEach");
        assert_eq!(cx.typeof_value(fv), "function", "forEach via proto");
        let map_ctor = ok(cx.get(cx.global_value(), JSValue::from("Map")));
        assert!(cx.call(map_ctor, JSValue::Undefined, &[]).is_err(), "Map() without new throws");
        let ws_ctor = ok(cx.get(cx.global_value(), JSValue::from("WeakSet")));
        assert!(cx.call(ws_ctor, JSValue::Undefined, &[]).is_err(), "WeakSet() without new throws");
    }

    #[test]
    fn callback_throws_propagate() {
        let mut cx = ctx();
        let seed = pairs(&mut cx, vec![(JSValue::from("a"), JSValue::from(1.0))]);
        let m = new_coll(&mut cx, "Map", &[seed]);
        let cb = cx.new_native_fn("boom", 0, boom, JSValue::Undefined);
        assert!(call_m(&mut cx, m, "forEach", &[cb]).is_err(), "Map forEach propagates");
        let seed2 = arr(&mut cx, vec![JSValue::from("a")]);
        let s = new_coll(&mut cx, "Set", &[seed2]);
        let cb2 = cx.new_native_fn("boom", 0, boom, JSValue::Undefined);
        assert!(call_m(&mut cx, s, "forEach", &[cb2]).is_err(), "Set forEach propagates");
    }

    #[test]
    fn missing_args_are_undefined_and_stored() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        ok_m(&mut cx, m.clone(), "set", &[JSValue::Undefined, JSValue::from("u")]);
        let got = ok_m(&mut cx, m.clone(), "get", &[JSValue::Undefined]);
        assert_v(got, JSValue::from("u"), "undefined key round-trips");
        let noarg = ok_m(&mut cx, m.clone(), "get", &[]);
        assert_v(noarg, JSValue::from("u"), "missing arg reads undefined key");
        let ret = ok_m(&mut cx, m.clone(), "set", &[JSValue::from("k")]);
        assert_v(ret, m.clone(), "one-arg set returns this");
        let vk = ok_m(&mut cx, m.clone(), "get", &[JSValue::from("k")]);
        assert_v(vk, JSValue::Undefined, "missing value → undefined");
        let size = prop(&mut cx, m, "size");
        assert_v(size, JSValue::from(2.0), "two keys");
    }

    #[test]
    fn symbol_keys_identity() {
        let mut cx = ctx();
        let s1 = cx.new_symbol(Some("shared"));
        let s2 = cx.new_symbol(Some("shared"));
        let m = new_coll(&mut cx, "Map", &[]);
        ok_m(&mut cx, m.clone(), "set", &[s1.clone(), JSValue::from("one")]);
        let got = ok_m(&mut cx, m.clone(), "get", &[s1.clone()]);
        assert_v(got, JSValue::from("one"), "symbol key");
        let miss = ok_m(&mut cx, m.clone(), "has", &[s2]);
        assert_v(miss, JSValue::FALSE, "distinct symbols differ");
        let r1 = cx.symbol_for("reg");
        let r2 = cx.symbol_for("reg");
        ok_m(&mut cx, m.clone(), "set", &[r1.clone(), JSValue::from("two")]);
        let got2 = ok_m(&mut cx, m.clone(), "get", &[r2]);
        assert_v(got2, JSValue::from("two"), "registered symbol is one key");
        let size = prop(&mut cx, m, "size");
        assert_v(size, JSValue::from(2.0), "two keys");
    }

    #[test]
    fn large_mixed_workload() {
        let mut cx = ctx();
        let m = new_coll(&mut cx, "Map", &[]);
        for i in 0..50i32 {
            ok_m(&mut cx, m.clone(), "set", &[JSValue::from(i as f64), JSValue::from((i * 2) as f64)]);
        }
        let size = prop(&mut cx, m.clone(), "size");
        assert_v(size, JSValue::from(50.0), "50 inserted");
        ok_m(&mut cx, m.clone(), "delete", &[JSValue::from(25.0)]);
        let size2 = prop(&mut cx, m.clone(), "size");
        assert_v(size2, JSValue::from(49.0), "49 after delete");
        let it_keys = ok_m(&mut cx, m.clone(), "keys", &[]);
        let keys = drain(&mut cx, it_keys);
        assert_eq!(keys.len(), 49);
        assert!(keys.iter().all(|k| matches!(k, JSValue::Number(n) if *n >= 0.0)));
        let got = ok_m(&mut cx, m.clone(), "get", &[JSValue::from(49.0)]);
        assert_v(got, JSValue::from(98.0), "value");
        let w1 = obj(&mut cx);
        let w2 = obj(&mut cx);
        let ws_seed = arr(&mut cx, vec![w1, w2]);
        let ws = new_coll(&mut cx, "WeakSet", &[ws_seed]);
        assert_eq!(store_len(&mut cx, &ws), 2, "weak set built");
    }
}
