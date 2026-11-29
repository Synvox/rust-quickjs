//! Array builtins: constructor, statics, and the complete prototype.
//!
//! Dense arrays are `ObjectData::Array` (`ArrayData { elems, length }`).
//! Reads hit the dense payload directly (holes past `elems` read `undefined`);
//! bulk mutation takes a single `heap.get_mut` borrow on the dense vector;
//! per-index writes on generic (array-like) receivers route through
//! `Context::set` with `strict = false` so ordinary set rules still apply.

use crate::context::{Context, NativeFn, Realm};
use crate::error::{JsError, JsResult};
use crate::object::{ArrayData, ObjKind, ObjectData, Prop, PropFlags, PropMap, PropKey, Shape, JSObject};
use crate::value::{Atom, JSValue};
use std::rc::Rc;

// ——————————————————————————————————————————————————————————— helpers ———

#[inline]
fn is_array_v(cx: &Context, v: JSValue) -> bool {
    matches!(v.as_object().and_then(|o| cx.heap.get(o)), Some(ObjectData::Array { .. }))
}

fn recv(cx: &mut Context, this: JSValue) -> JsResult<JSObject> {
    cx.to_object(this)
}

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

/// Live length: dense `length`, else ToLength of the `.length` property.
fn len_of(cx: &mut Context, o: JSObject) -> JsResult<usize> {
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get(o) {
        return Ok(data.length as usize);
    }
    let l = cx.get(JSValue::Object(o), JSValue::from("length"))?;
    cx.to_len(l)
}

/// Element `i` (holes read `undefined`).
fn get_at(cx: &mut Context, o: JSObject, i: usize) -> JsResult<JSValue> {
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get(o) {
        return Ok(data.elems.get(i).cloned().unwrap_or(JSValue::Undefined));
    }
    cx.get(JSValue::Object(o), idx_val(i))
}

/// Numeric index as a JS string key value.
#[inline]
fn idx_val(i: usize) -> JSValue {
    JSValue::from(i.to_string().as_str())
}

/// `cx.define_value` with an interned string key (spine convention: intern
/// into a local before the mutable define call).
fn def(cx: &mut Context, o: JSObject, name: &str, value: JSValue, flags: PropFlags) {
    let k = PropKey::from_atom(cx.intern(name));
    cx.define_value(o, k, value, flags);
}

fn def_hidden(cx: &mut Context, o: JSObject, name: &str, value: JSValue) {
    def(cx, o, name, value, PropFlags::HIDDEN);
}

fn def_default(cx: &mut Context, o: JSObject, name: &str, value: JSValue) {
    def(cx, o, name, value, PropFlags::DEFAULT);
}

/// Own property value by interned name (or `None`).
fn own_data(cx: &Context, o: JSObject, name: &str) -> Option<JSValue> {
    let k = PropKey::from_atom(crate::value::Atom::from(name));
    match cx.heap.own_prop(o, &k) {
        Some(Prop::Data { value, .. }) => Some(value.clone()),
        _ => None,
    }
}

/// Per-index write through ordinary set rules (internal ⇒ non-strict).
fn set_at(cx: &mut Context, o: JSObject, i: usize, v: JSValue) -> JsResult<()> {
    cx.set(JSValue::Object(o), idx_val(i), v, false)
}

fn del_at(cx: &mut Context, o: JSObject, i: usize) {
    let _ = cx.delete(o, idx_val(i), false);
}

fn set_len(cx: &mut Context, o: JSObject, n: usize) -> JsResult<()> {
    cx.set(JSValue::Object(o), JSValue::from("length"), JSValue::from(n as f64), false)
}

/// ES `RelativeIndex` against `len`: absent/NaN → `nan_default`, negative
/// counts from the end, clamped to `[0, len]`.
fn rel(cx: &mut Context, v: Option<JSValue>, len: usize, nan_default: i64) -> JsResult<usize> {
    let d = match v {
        None | Some(JSValue::Undefined) => nan_default,
        Some(x) => {
            let n = cx.to_number(x)?;
            if n.is_nan() {
                0
            } else {
                crate::number::to_integer(n) as i64 // saturates ±inf
            }
        }
    };
    let i = if d >= 0 {
        d.min(len as i64)
    } else {
        (len as i64).saturating_add(d).max(0)
    };
    Ok(i as usize)
}

fn new_arr(cx: &mut Context, elems: Vec<JSValue>) -> JSValue {
    let proto = cx.realm().array_proto;
    let len = elems.len().min(u32::MAX as usize) as u32;
    JSValue::Object(cx.heap.alloc(ObjectData::Array {
        shape: Shape::new(ObjKind::Array, Atom::from("Array")),
        proto: Some(proto),
        props: PropMap::new(),
        data: ArrayData { elems, length: len },
    }))
}

/// Sparse array with an explicit length and no backing elements (holes).
fn new_arr_len(cx: &mut Context, length: u32) -> JSValue {
    let a = new_arr(cx, Vec::new());
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(a.as_object().unwrap()) {
        data.length = length;
    }
    a
}

/// `===` on arbitrary values (primitives by value, objects by identity).
fn seq(a: &JSValue, b: &JSValue) -> bool {
    match (a, b) {
        (JSValue::Object(x), JSValue::Object(y)) => x == y,
        (JSValue::Symbol(x), JSValue::Symbol(y)) => x == y,
        _ => JSValue::strict_eq_prim(a, b),
    }
}

fn step_obj(cx: &mut Context, done: bool, value: JSValue) -> JSValue {
    let o = cx.new_plain().as_object().unwrap();
    def(cx, o, "done", JSValue::Bool(done), PropFlags::DEFAULT);
    def(cx, o, "value", value, PropFlags::DEFAULT);
    JSValue::Object(o)
}

// ——————————————————————————————————————————————————————————— constructor ———

/// `Array(len)` / `Array(v0, ...)` — of-like values for every form.
/// `new Array(...)` reaches this callable native as a plain call whose `this`
/// is the constructed (empty, proto-derived) instance; we retag that instance
/// to the dense Array exotic in place when its prototype chain leads to
/// `Array.prototype` — preserving object identity for subclasses
/// (`class A extends Array`). Plain calls build fresh arrays instead.
fn array_ctor(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (elems, length) = if args.len() == 1 {
        if let JSValue::Number(n) = args[0] {
            let t = crate::number::to_integer(n);
            if t != n || n < 0.0 || t > 4294967295.0 {
                return Err(JsError::range_err("Invalid array length"));
            }
            (Vec::new(), t as u32) // sparse: holes
        } else {
            (vec![args[0].clone()], 1)
        }
    } else {
        (args.to_vec(), args.len() as u32)
    };
    if let JSValue::Object(o) = this {
        // constructed instance: Ordinary, untouched, chain → Array.prototype
        let constructed = matches!(cx.heap.get(o), Some(ObjectData::Ordinary { props, proto, .. }) if props.is_empty() && chain_has(cx, *proto));
        if constructed {
            let p = cx.heap.proto_of(o).unwrap_or(None);
            let arr_proto = cx.realm().array_proto;
            *cx.heap.get_mut(o).unwrap() = ObjectData::Array {
                shape: Shape::new(ObjKind::Array, Atom::from("Array")),
                proto: Some(p.unwrap_or(arr_proto)),
                props: PropMap::new(),
                data: ArrayData { elems, length },
            };
            return Ok(this);
        }
    }
    if length == elems.len() as u32 {
        Ok(new_arr(cx, elems))
    } else {
        Ok(new_arr_len(cx, length))
    }
}

/// Does this prototype chain reach `Array.prototype`?
fn chain_has(cx: &Context, start: Option<JSObject>) -> bool {
    let arr = cx.realm().array_proto;
    let mut cur = start;
    while let Some(p) = cur {
        if p == arr {
            return true;
        }
        cur = cx.heap.proto_of(p).flatten();
    }
    false
}

// ——————————————————————————————————————————————————————————— statics ———

fn array_is_array(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Bool(args.first().map_or(false, |a| is_array_v(cx, a.clone()))))
}

fn array_of(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(new_arr(cx, args.to_vec()))
}

fn array_from(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let src = args.first().cloned().unwrap_or(JSValue::Undefined);
    let mapfn = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let this_arg = args.get(2).cloned().unwrap_or(JSValue::Undefined);
    let calling = matches!(mapfn.as_object(), Some(o) if cx.is_callable(o));
    let mut out: Vec<JSValue> = Vec::new();
    let it = cx.get(src.clone(), cx.realm().wks.iterator.clone())?;
    if matches!(it.as_object(), Some(io) if cx.is_callable(io)) {
        let iter = cx.get_iterator(src)?;
        while let Some(v) = cx.iter_step(iter)? {
            if calling {
                out.push(cx.call(mapfn.clone(), this_arg.clone(), &[v, JSValue::from(out.len() as f64)])?);
            } else {
                out.push(v);
            }
        }
    } else {
        let obj = cx.to_object(src)?;
        let n = len_of(cx, obj)?;
        for i in 0..n {
            let v = get_at(cx, obj, i)?;
            if calling {
                out.push(cx.call(mapfn.clone(), this_arg.clone(), &[v, JSValue::from(i as f64)])?);
            } else {
                out.push(v);
            }
        }
    }
    Ok(new_arr(cx, out))
}

// ——————————————————————————————————————————————————————————— iterators ———

/// Array iterator `{ next, [Symbol.iterator] }` with hidden `$arr`/`$idx`
/// state in its own props and the kind (`"values"|"keys"|"entries"`) in the
/// next-function's `$data`. Length is re-read every `next`; holes → undefined.
fn make_iter(cx: &mut Context, arr: JSValue, kind: &'static str) -> JSValue {
    let it = cx.new_plain().as_object().unwrap();
    def(cx, it, "$arr", arr, PropFlags::DEFAULT);
    def(cx, it, "$idx", JSValue::from(0.0), PropFlags::DEFAULT);
    let next = cx.new_native_fn("next", 0, iter_next, JSValue::from(kind));
    def(cx, it, "next", next, PropFlags::DEFAULT);
    let selff = cx.new_native_fn("[Symbol.iterator]", 0, iter_self, JSValue::Undefined);
    let sik = PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap());
    cx.define_value(it, sik, selff, PropFlags::DEFAULT);
    JSValue::Object(it)
}

fn iter_self(_cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(this)
}

fn iter_next(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let thiso = recv(cx, this)?;
    let ak = PropKey::from_atom(cx.intern("$arr"));
    let ik = PropKey::from_atom(cx.intern("$idx"));
    let arr = match cx.heap.own_prop(thiso, &ak) {
        Some(Prop::Data { value, .. }) => value.clone(),
        _ => JSValue::Undefined,
    };
    let mut idx = match cx.heap.own_prop(thiso, &ik) {
        Some(Prop::Data { value, .. }) => cx.to_number(value.clone())? as i64,
        _ => 0,
    };
    let kindv = cx.fn_data(f);
    let kind: &'static str = match &kindv {
        JSValue::Str(s) if &**s == "keys" => "keys",
        JSValue::Str(s) if &**s == "entries" => "entries",
        _ => "values",
    };
    let ao = match arr.as_object() {
        Some(o) => o,
        None => return Ok(step_obj(cx, true, JSValue::Undefined)),
    };
    let len = len_of(cx, ao)? as i64;
    if idx >= len {
        return Ok(step_obj(cx, true, JSValue::Undefined));
    }
    let cur = idx.max(0) as usize;
    idx += 1;
    cx.define_value(thiso, ik, JSValue::from(idx as f64), PropFlags::DEFAULT);
    match kind {
        "keys" => Ok(step_obj(cx, false, JSValue::from(cur as f64))),
        "entries" => {
            let v = get_at(cx, ao, cur)?;
            Ok(step_obj(cx, false, new_arr(cx, vec![JSValue::from(cur as f64), v])))
        }
        _ => Ok(step_obj(cx, false, get_at(cx, ao, cur)?)),
    }
}

fn array_values_m(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    Ok(make_iter(cx, JSValue::Object(o), "values"))
}

fn array_keys_m(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    Ok(make_iter(cx, JSValue::Object(o), "keys"))
}

fn array_entries_m(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    Ok(make_iter(cx, JSValue::Object(o), "entries"))
}

// ——————————————————————————————————————————————————————————— lookups ———

fn array_at(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let len = len_of(cx, o)?;
    let k = match args.first() {
        None | Some(JSValue::Undefined) => 0i64,
        Some(x) => {
            let n = cx.to_number(x.clone())?;
            if n.is_nan() {
                0
            } else {
                crate::number::to_integer(n) as i64
            }
        }
    };
    let i = if k >= 0 { k } else { (len as i64).saturating_add(k) };
    if i < 0 || i >= len as i64 {
        return Ok(JSValue::Undefined);
    }
    get_at(cx, o, i as usize)
}

fn array_includes(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let len = len_of(cx, o)?;
    let search = args.first().cloned().unwrap_or(JSValue::Undefined);
    let start = rel(cx, args.get(1).cloned(), len, 0)?;
    for i in start..len {
        if get_at(cx, o, i)?.same_value_zero(&search) {
            return Ok(JSValue::Bool(true));
        }
    }
    Ok(JSValue::Bool(false))
}

fn array_index_of(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let len = len_of(cx, o)?;
    if len == 0 {
        return Ok(JSValue::int(-1));
    }
    let search = args.first().cloned().unwrap_or(JSValue::Undefined);
    let from = rel(cx, args.get(1).cloned(), len, 0)?;
    for i in from..len {
        if seq(&get_at(cx, o, i)?, &search) {
            return Ok(JSValue::from(i as f64));
        }
    }
    Ok(JSValue::int(-1))
}

fn array_last_index_of(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let len = len_of(cx, o)?;
    if len == 0 {
        return Ok(JSValue::int(-1));
    }
    let search = args.first().cloned().unwrap_or(JSValue::Undefined);
    // fromIndex = len-1 by default; NaN → 0; ≥0 → min(k, len-1); <0 → len+k
    let k: i64 = match args.get(1) {
        None | Some(JSValue::Undefined) => len as i64 - 1,
        Some(x) => {
            let n = cx.to_number(x.clone())?;
            let t = crate::number::to_integer(n) as i64;
            if n.is_nan() {
                0
            } else if t >= 0 {
                t.min(len as i64 - 1)
            } else {
                (len as i64).saturating_add(t)
            }
        }
    };
    let mut i = k;
    while i >= 0 {
        if seq(&get_at(cx, o, i as usize)?, &search) {
            return Ok(JSValue::from(i as f64));
        }
        i -= 1;
    }
    Ok(JSValue::int(-1))
}

// ——————————————————————————————————————————————————————————— iteration ———

/// Walk the live window (length re-read each step so mutations during
/// iteration are observed, per spec), invoking `f(cx, index, element)` whose
/// `false` return stops the walk.
fn for_each_window(cx: &mut Context, o: JSObject, mut f: impl FnMut(&mut Context, usize, JSValue) -> JsResult<bool>) -> JsResult<()> {
    let mut i = 0usize;
    loop {
        let len = len_of(cx, o)?;
        if i >= len {
            return Ok(());
        }
        let v = get_at(cx, o, i)?;
        if !f(cx, i, v)? {
            return Ok(());
        }
        i += 1;
    }
}

fn array_for_each(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let cb = callback_arg(cx, args)?;
    let ta = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    for_each_window(cx, o, |cx, i, v| {
        cx.call(cb.clone(), ta.clone(), &[v, JSValue::from(i as f64), JSValue::Object(o)])?;
        Ok(true)
    })?;
    Ok(JSValue::Undefined)
}

fn array_map(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let cb = callback_arg(cx, args)?;
    let ta = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let len = len_of(cx, o)?;
    let mut out: Vec<JSValue> = Vec::with_capacity(len);
    for_each_window(cx, o, |cx, i, v| {
        out.push(cx.call(cb.clone(), ta.clone(), &[v, JSValue::from(i as f64), JSValue::Object(o)])?);
        Ok(true)
    })?;
    Ok(new_arr(cx, out))
}

fn array_filter(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let cb = callback_arg(cx, args)?;
    let ta = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let mut out: Vec<JSValue> = Vec::new();
    for_each_window(cx, o, |cx, i, v| {
        if Context::to_boolean(cx.call(cb.clone(), ta.clone(), &[v.clone(), JSValue::from(i as f64), JSValue::Object(o)])?) {
            out.push(v);
        }
        Ok(true)
    })?;
    Ok(new_arr(cx, out))
}

fn array_every(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let cb = callback_arg(cx, args)?;
    let ta = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let mut keep = true;
    for_each_window(cx, o, |cx, i, v| {
        if !Context::to_boolean(cx.call(cb.clone(), ta.clone(), &[v, JSValue::from(i as f64), JSValue::Object(o)])?) {
            keep = false;
            return Ok(false);
        }
        Ok(true)
    })?;
    Ok(JSValue::Bool(keep))
}

fn array_some(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let cb = callback_arg(cx, args)?;
    let ta = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let mut hit = false;
    for_each_window(cx, o, |cx, i, v| {
        if Context::to_boolean(cx.call(cb.clone(), ta.clone(), &[v, JSValue::from(i as f64), JSValue::Object(o)])?) {
            hit = true;
            return Ok(false);
        }
        Ok(true)
    })?;
    Ok(JSValue::Bool(hit))
}

fn find_impl(cx: &mut Context, this: JSValue, args: &[JSValue]) -> JsResult<Option<(usize, JSValue)>> {
    let o = recv(cx, this)?;
    let cb = callback_arg(cx, args)?;
    let ta = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let mut found: Option<(usize, JSValue)> = None;
    for_each_window(cx, o, |cx, i, v| {
        if Context::to_boolean(cx.call(cb.clone(), ta.clone(), &[v.clone(), JSValue::from(i as f64), JSValue::Object(o)])?) {
            found = Some((i, v));
            return Ok(false);
        }
        Ok(true)
    })?;
    Ok(found)
}

fn array_find(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(match find_impl(cx, this, args)? {
        Some((_, v)) => v,
        None => JSValue::Undefined,
    })
}

fn array_find_index(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::from(match find_impl(cx, this, args)? {
        Some((i, _)) => i as f64,
        None => -1.0,
    }))
}

// ——————————————————————————————————————————————————————————— reduce ———

fn array_reduce(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let cb = callback_arg(cx, args)?;
    let len = len_of(cx, o)?;
    let mut acc: JSValue;
    let mut k = 0usize;
    match args.get(1) {
        Some(x) if !matches!(x, JSValue::Undefined) => acc = x.clone(),
        _ => {
            if len == 0 {
                return Err(type_err(cx, "Reduce of empty array with no initial value"));
            }
            acc = get_at(cx, o, 0)?;
            k = 1;
        }
    }
    while k < len {
        let v = get_at(cx, o, k)?;
        acc = cx.call(cb.clone(), JSValue::Undefined, &[acc, v, JSValue::from(k as f64), JSValue::Object(o)])?;
        k += 1;
    }
    Ok(acc)
}

fn array_reduce_right(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let cb = callback_arg(cx, args)?;
    let len = len_of(cx, o)?;
    let mut acc: JSValue;
    let mut k: i64;
    match args.get(1) {
        Some(x) if !matches!(x, JSValue::Undefined) => {
            acc = x.clone();
            k = len as i64 - 1;
        }
        _ => {
            if len == 0 {
                return Err(type_err(cx, "Reduce of empty array with no initial value"));
            }
            acc = get_at(cx, o, len - 1)?;
            k = len as i64 - 2;
        }
    }
    while k >= 0 {
        let v = get_at(cx, o, k as usize)?;
        acc = cx.call(cb.clone(), JSValue::Undefined, &[acc, v, JSValue::from(k as f64), JSValue::Object(o)])?;
        k -= 1;
    }
    Ok(acc)
}

// ——————————————————————————————————————————————————————————— strings out ———

fn join_impl(cx: &mut Context, this: JSValue, sep: Rc<str>) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let len = len_of(cx, o)?;
    let mut buf = String::new();
    for i in 0..len {
        if i > 0 {
            buf.push_str(&sep);
        }
        match get_at(cx, o, i)? {
            JSValue::Undefined | JSValue::Null => {}
            x => buf.push_str(&cx.to_string(x)?),
        }
    }
    Ok(JSValue::from(Rc::<str>::from(buf.as_str())))
}

fn array_join(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let sep = match args.first() {
        None | Some(JSValue::Undefined) => Rc::<str>::from(","),
        Some(v) => cx.to_string(v.clone())?,
    };
    join_impl(cx, this, sep)
}

fn array_to_string(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    join_impl(cx, this, Rc::<str>::from(","))
}

// ——————————————————————————————————————————————————————————— mutation ———

fn array_push(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(o) {
        while data.elems.len() < data.length as usize {
            data.elems.push(JSValue::Undefined);
        }
        let new_len = data.length as usize + args.len();
        if new_len > u32::MAX as usize {
            return Err(JsError::range_err("Invalid array length"));
        }
        data.elems.extend_from_slice(args);
        data.length = new_len as u32;
        return Ok(JSValue::from(data.length as f64));
    }
    let mut n = len_of(cx, o)?;
    for a in args {
        set_at(cx, o, n, a.clone())?;
        n += 1;
    }
    set_len(cx, o, n)?;
    Ok(JSValue::from(n as f64))
}

fn array_pop(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(o) {
        if data.length == 0 {
            return Ok(JSValue::Undefined);
        }
        let li = (data.length - 1) as usize;
        let v = data.elems.get(li).cloned().unwrap_or(JSValue::Undefined);
        data.elems.truncate(li);
        data.length -= 1;
        return Ok(v);
    }
    let len = len_of(cx, o)?;
    if len == 0 {
        return Ok(JSValue::Undefined);
    }
    let v = get_at(cx, o, len - 1)?;
    del_at(cx, o, len - 1);
    set_len(cx, o, len - 1)?;
    Ok(v)
}

fn array_shift(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(o) {
        if data.length == 0 {
            return Ok(JSValue::Undefined);
        }
        let head = if data.elems.is_empty() { JSValue::Undefined } else { data.elems.remove(0) };
        data.length -= 1;
        return Ok(head);
    }
    let len = len_of(cx, o)?;
    if len == 0 {
        return Ok(JSValue::Undefined);
    }
    let head = get_at(cx, o, 0)?;
    for i in 1..len {
        let v = get_at(cx, o, i)?;
        set_at(cx, o, i - 1, v)?;
    }
    del_at(cx, o, len - 1);
    set_len(cx, o, len - 1)?;
    Ok(head)
}

fn array_unshift(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let c = args.len();
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(o) {
        if c == 0 {
            return Ok(JSValue::from(data.length as f64));
        }
        while data.elems.len() < data.length as usize {
            data.elems.push(JSValue::Undefined);
        }
        if data.length as usize + c > u32::MAX as usize {
            return Err(JsError::range_err("Invalid array length"));
        }
        data.elems.splice(0..0, args.iter().cloned());
        data.length = data.elems.len() as u32;
        return Ok(JSValue::from(data.length as f64));
    }
    if c == 0 {
        let l = len_of(cx, o)?;
        return Ok(JSValue::from(l as f64));
    }
    let len = len_of(cx, o)?;
    let mut i = len;
    while i > 0 {
        i -= 1;
        let v = get_at(cx, o, i)?;
        set_at(cx, o, i + c, v)?;
    }
    for (j, a) in args.iter().enumerate() {
        set_at(cx, o, j, a.clone())?;
    }
    set_len(cx, o, len + c)?;
    Ok(JSValue::from((len + c) as f64))
}

fn array_slice(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let len = len_of(cx, o)?;
    let s = rel(cx, args.first().cloned(), len, 0)?;
    let e = rel(cx, args.get(1).cloned(), len, i64::MAX)?;
    let mut out = Vec::with_capacity(e.saturating_sub(s));
    for i in s..e {
        out.push(get_at(cx, o, i)?);
    }
    Ok(new_arr(cx, out))
}

/// @@isConcatSpreadable rules: arrays spread unless the symbol says false;
/// non-arrays spread only when it says true. Holes are skipped.
fn spread_into(cx: &mut Context, v: JSValue, out: &mut Vec<JSValue>) -> JsResult<()> {
    let oo = match v.as_object() {
        None => {
            out.push(v);
            return Ok(());
        }
        Some(o) => o,
    };
    let sc = cx.get(v.clone(), cx.realm().wks.is_concat_spreadable.clone())?;
    let spread = if sc.is_undefined() {
        is_array_v(cx, v)
    } else {
        Context::to_boolean(sc)
    };
    if !spread {
        out.push(v);
        return Ok(());
    }
    let mut i = 0usize;
    loop {
        let l = len_of(cx, oo)?;
        if i >= l {
            return Ok(());
        }
        if cx.has(JSValue::Object(oo), idx_val(i))? {
            out.push(get_at(cx, oo, i)?);
        }
        i += 1;
    }
}

fn array_concat(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let mut out: Vec<JSValue> = Vec::new();
    spread_into(cx, JSValue::Object(o), &mut out)?;
    for a in args {
        spread_into(cx, a.clone(), &mut out)?;
    }
    Ok(new_arr(cx, out))
}

fn array_reverse(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(o) {
        while data.elems.len() < data.length as usize {
            data.elems.push(JSValue::Undefined);
        }
        data.elems.reverse();
        return Ok(JSValue::Object(o));
    }
    let len = len_of(cx, o)?;
    let mut i = 0usize;
    let mut j = len;
    while i + 1 < j {
        j -= 1;
        let a = get_at(cx, o, i)?;
        let b = get_at(cx, o, j)?;
        set_at(cx, o, i, b)?;
        set_at(cx, o, j, a)?;
        i += 1;
    }
    Ok(JSValue::Object(o))
}

fn array_fill(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let len = len_of(cx, o)?;
    let s = rel(cx, args.get(1).cloned(), len, 0)?;
    let e = rel(cx, args.get(2).cloned(), len, i64::MAX)?;
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(o) {
        while data.elems.len() < data.length as usize {
            data.elems.push(JSValue::Undefined);
        }
        let hi = e.min(data.elems.len());
        for slot in data.elems.iter_mut().take(hi).skip(s) {
            *slot = v.clone();
        }
        return Ok(JSValue::Object(o));
    }
    for i in s..e {
        set_at(cx, o, i, v.clone())?;
    }
    Ok(JSValue::Object(o))
}

fn array_copy_within(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let len = len_of(cx, o)?;
    if len == 0 {
        return Ok(JSValue::Object(o));
    }
    let target = rel(cx, args.first().cloned(), len, 0)?;
    // spec: start defaults to target when absent/undefined
    let first = match args.get(1) {
        None | Some(JSValue::Undefined) => target,
        Some(x) => rel(cx, Some(x.clone()), len, 0)?,
    };
    let last = rel(cx, args.get(2).cloned(), len, i64::MAX)?;
    let count = last.saturating_sub(first).min(len.saturating_sub(target));
    if count == 0 {
        return Ok(JSValue::Object(o));
    }
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(o) {
        while data.elems.len() < data.length as usize {
            data.elems.push(JSValue::Undefined);
        }
        let hi_src = (first + count).min(data.elems.len());
        let chunk: Vec<JSValue> = data.elems[first.min(hi_src)..hi_src].to_vec();
        let mut chunk = chunk;
        chunk.resize(count, JSValue::Undefined);
        let hi_dst = (target + count).min(data.elems.len());
        data.elems[target.min(hi_dst)..hi_dst].clone_from_slice(&chunk[..hi_dst - target]);
        return Ok(JSValue::Object(o));
    }
    // overlap-aware copy: forward when disjoint-ish moving left, else backward
    if target < first {
        for i in 0..count {
            let v = get_at(cx, o, first + i)?;
            set_at(cx, o, target + i, v)?;
        }
    } else {
        let mut i = count;
        while i > 0 {
            i -= 1;
            let v = get_at(cx, o, first + i)?;
            set_at(cx, o, target + i, v)?;
        }
    }
    Ok(JSValue::Object(o))
}

fn array_splice(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let len = len_of(cx, o)?;
    let start = rel(cx, args.first().cloned(), len, 0)?;
    let ins = args.len().saturating_sub(2);
    let del: usize = match args.get(1) {
        None => len - start,
        Some(x) => {
            let t = crate::number::to_integer(cx.to_number(x.clone())?);
            if t <= 0.0 {
                0
            } else {
                (t as usize).min(len - start)
            }
        }
    };
    let mut removed: Vec<JSValue> = Vec::with_capacity(del);
    for i in 0..del {
        removed.push(get_at(cx, o, start + i)?);
    }
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(o) {
        while data.elems.len() < data.length as usize {
            data.elems.push(JSValue::Undefined);
        }
        let hi = (start + del).min(data.elems.len());
        data.elems.splice(start..hi, args.iter().skip(2).cloned());
        data.length = data.elems.len() as u32;
        return Ok(new_arr(cx, removed));
    }
    let mut i = len;
    while i > start + del {
        i -= 1;
        let v = get_at(cx, o, i)?;
        set_at(cx, o, i + ins - del, v)?;
    }
    for (j, a) in args.iter().skip(2).enumerate() {
        set_at(cx, o, start + j, a.clone())?;
    }
    let new_len = len + ins - del;
    let mut k = len;
    while k > new_len {
        k -= 1;
        del_at(cx, o, k);
    }
    set_len(cx, o, new_len)?;
    Ok(new_arr(cx, removed))
}

fn array_sort(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let cmpv = args.first().cloned().unwrap_or(JSValue::Undefined);
    let len = len_of(cx, o)?;
    let co = if cmpv.is_undefined() {
        None
    } else {
        match cmpv.as_object() {
            Some(co) if cx.is_callable(co) => Some(co),
            _ => return Err(type_err(cx, "comparator must be a function")),
        }
    };
    // materialize the window (holes read undefined, sorted last)
    let mut v: Vec<JSValue> = Vec::with_capacity(len);
    for i in 0..len {
        v.push(get_at(cx, o, i)?);
    }
    match co {
        Some(co) => {
            let mut err: Option<JsError> = None;
            v.sort_by(|a, b| {
                if err.is_some() {
                    return std::cmp::Ordering::Equal;
                }
                match cx.call(JSValue::Object(co), JSValue::Undefined, &[a.clone(), b.clone()]).and_then(|r| cx.to_number(r)) {
                    Ok(n) if n < 0.0 && !n.is_nan() => std::cmp::Ordering::Less,
                    Ok(n) if n > 0.0 => std::cmp::Ordering::Greater,
                    Ok(_) => std::cmp::Ordering::Equal,
                    Err(e) => {
                        err = Some(e);
                        std::cmp::Ordering::Equal
                    }
                }
            });
            if let Some(e) = err {
                return Err(e);
            }
        }
        None => {
            // default order: ToString byte compare; undefined sorts last
            let mut keys: Vec<Option<Rc<str>>> = Vec::with_capacity(len);
            for x in &v {
                if matches!(x, JSValue::Undefined) {
                    keys.push(None);
                } else {
                    keys.push(Some(cx.to_string(x.clone())?));
                }
            }
            let mut idx: Vec<usize> = (0..len).collect();
            idx.sort_by(|&i, &j| match (&keys[i], &keys[j]) {
                (None, None) => std::cmp::Ordering::Equal,
                (None, _) => std::cmp::Ordering::Greater,
                (_, None) => std::cmp::Ordering::Less,
                (Some(a), Some(b)) => a.as_bytes().cmp(b.as_bytes()),
            });
            let mut out: Vec<JSValue> = Vec::with_capacity(len);
            for i in idx {
                out.push(v[i].clone());
            }
            v = out;
        }
    }
    if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(o) {
        while data.elems.len() < data.length as usize {
            data.elems.push(JSValue::Undefined);
        }
        let hi = len.min(data.elems.len());
        data.elems[..hi].clone_from_slice(&v[..hi]);
        return Ok(JSValue::Object(o));
    }
    for i in 0..len {
        set_at(cx, o, i, v[i].clone())?;
    }
    Ok(JSValue::Object(o))
}

// ——————————————————————————————————————————————————————————— flattening ———

fn flatten_into(cx: &mut Context, src: JSValue, depth: usize, out: &mut Vec<JSValue>) -> JsResult<()> {
    if depth > 0 && is_array_v(cx, src) {
        let so = src.as_object().unwrap();
        let len = len_of(cx, so)?;
        for i in 0..len {
            let v = get_at(cx, so, i)?;
            flatten_into(cx, v, depth - 1, out)?;
        }
    } else {
        out.push(src);
    }
    Ok(())
}

fn array_flat(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    // depth = 1 default; undefined → 1 (default param); NaN → 0; +inf → deep
    let depth = match args.first() {
        None | Some(JSValue::Undefined) => 1usize,
        Some(x) => {
            let n = cx.to_number(x.clone())?;
            if n.is_nan() {
                0
            } else {
                let t = crate::number::to_integer(n);
                if t <= 0.0 {
                    0
                } else if t > 1e9 {
                    usize::MAX
                } else {
                    t as usize
                }
            }
        }
    };
    let mut out: Vec<JSValue> = Vec::new();
    flatten_into(cx, JSValue::Object(o), depth, &mut out)?;
    Ok(new_arr(cx, out))
}

fn array_flat_map(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, this)?;
    let cb = callback_arg(cx, args)?;
    let ta = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let len = len_of(cx, o)?;
    let mut out: Vec<JSValue> = Vec::with_capacity(len);
    for i in 0..len {
        let v = get_at(cx, o, i)?;
        let mapped = cx.call(cb.clone(), ta.clone(), &[v, JSValue::from(i as f64), JSValue::Object(o)])?;
        flatten_into(cx, mapped, 1, &mut out)?;
    }
    Ok(new_arr(cx, out))
}

// ——————————————————————————————————————————————————————————— install ———

fn species_get(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(this)
}

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let proto = realm.array_proto;

    // Constructor: native fn so `Array(x)` and `new Array(x)` both build
    // (the new path returns our array from `call`, which construct honors).
    let ctor = cx.new_native_fn("Array", 1, array_ctor, JSValue::Undefined);
    let ctor_o = ctor.as_object().unwrap();
    def(cx, ctor_o, "prototype", JSValue::Object(proto), PropFlags { writable: true, enumerable: false, configurable: false });
    def(cx, proto, "constructor", ctor.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);

    // Array.prototype.length === 0 (read-only); @@toStringTag "Array".
    def(cx, proto, "length", JSValue::from(0.0), PropFlags::READ_ONLY);
    let tt = PropKey::symbol(cx.realm().wks.to_string_tag.as_symbol().unwrap());
    cx.define_value(proto, tt, JSValue::from("Array"), PropFlags { writable: false, enumerable: false, configurable: true });

    // statics
    let m = cx.new_native_fn("isArray", 1, array_is_array, JSValue::Undefined);
    def_hidden(cx, ctor_o, "isArray", m);
    let m = cx.new_native_fn("of", 0, array_of, JSValue::Undefined);
    def_hidden(cx, ctor_o, "of", m);
    let m = cx.new_native_fn("from", 1, array_from, JSValue::Undefined);
    def_hidden(cx, ctor_o, "from", m);
    // @@species getter → this
    let sp = cx.new_native_fn("get [Symbol.species]", 0, species_get, JSValue::Undefined);
    let spk = PropKey::symbol(cx.realm().wks.species.as_symbol().unwrap());
    cx.define_accessor(ctor_o, spk, sp, JSValue::Undefined, PropFlags { writable: false, enumerable: false, configurable: true });

    // prototype methods (hidden: writable, non-enumerable, configurable)
    let methods: [(&str, usize, NativeFn); 31] = [
        ("at", 1, array_at),
        ("concat", 1, array_concat),
        ("copyWithin", 2, array_copy_within),
        ("entries", 0, array_entries_m),
        ("every", 1, array_every),
        ("fill", 1, array_fill),
        ("filter", 1, array_filter),
        ("find", 1, array_find),
        ("findIndex", 1, array_find_index),
        ("flat", 0, array_flat),
        ("flatMap", 1, array_flat_map),
        ("forEach", 1, array_for_each),
        ("includes", 1, array_includes),
        ("indexOf", 1, array_index_of),
        ("join", 1, array_join),
        ("keys", 0, array_keys_m),
        ("lastIndexOf", 1, array_last_index_of),
        ("map", 1, array_map),
        ("pop", 0, array_pop),
        ("push", 1, array_push),
        ("reduce", 1, array_reduce),
        ("reduceRight", 1, array_reduce_right),
        ("reverse", 0, array_reverse),
        ("shift", 0, array_shift),
        ("slice", 2, array_slice),
        ("some", 1, array_some),
        ("sort", 1, array_sort),
        ("splice", 2, array_splice),
        ("toString", 0, array_to_string),
        ("unshift", 1, array_unshift),
        ("values", 0, array_values_m),
    ];
    for (name, len, f) in methods {
        let func = cx.new_native_fn(name, len, f, JSValue::Undefined);
        def_hidden(cx, proto, "name", func);
    }
    // @@iterator is the same function object as values
    let k = PropKey::from_atom(cx.intern("values"));
    let vals = match cx.heap.own_prop(proto, &k) {
        Some(Prop::Data { value, .. }) => value.clone(),
        _ => JSValue::Undefined,
    };
    let ik = PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap());
    cx.define_value(proto, ik, vals, PropFlags::HIDDEN);

    // @@unscopables: non-enumerable, non-writable, non-configurable object
    // with the ES iteration-changed keys true.
    let unsc = cx.new_plain().as_object().unwrap();
    let uf = PropFlags { writable: false, enumerable: true, configurable: false };
    for k in ["copyWithin", "entries", "fill", "find", "findIndex", "flat", "flatMap", "includes", "keys", "values"] {
        let k = PropKey::from_atom(cx.intern(k));
        cx.define_value(unsc, k, JSValue::Bool(true), uf);
    }
    let uk = PropKey::symbol(cx.realm().wks.unscopables.as_symbol().unwrap());
    cx.define_value(proto, uk, JSValue::Object(unsc), PropFlags::READ_ONLY);

    crate::builtins::attach_ctor(cx, realm, "Array", ctor);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> Context {
        Context::new()
    }

    fn nums(cx: &mut Context, xs: &[f64]) -> JSValue {
        new_arr(cx, xs.iter().map(|n| JSValue::Number(*n)).collect())
    }

    fn call_m(cx: &mut Context, r: JSValue, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let f = cx.get(r.clone(), JSValue::from(name))?;
        cx.call(f, r, args)
    }

    fn call_s(cx: &mut Context, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let array = cx.get(cx.global_value(), JSValue::from("Array"))?;
        cx.call(array, array.clone(), args)
    }

    fn elems(cx: &mut Context, v: JSValue) -> Vec<JSValue> {
        cx.array_elems(v.as_object().unwrap())
    }

    fn native(cx: &mut Context, name: &str, f: NativeFn) -> JSValue {
        cx.new_native_fn(name, 2, f, JSValue::Undefined)
    }

    #[test]
    fn ctor_call_and_new() {
        let mut cx = ctx();
        let a = call_s("Array", &[JSValue::from(3.0)]).unwrap();
        assert_eq!(cx.array_len(a.as_object().unwrap()), 3);
        assert!(elems(&mut cx, a).is_empty()); // sparse holes
        let b = call_s("Array", &[JSValue::from(1.0), JSValue::from(2.0)]).unwrap();
        assert_eq!(elems(&mut cx, b), vec![JSValue::from(1.0), JSValue::from(2.0)]);
        let ctor = cx.get(cx.global_value(), JSValue::from("Array")).unwrap();
        let n = cx.construct(ctor.clone(), &[JSValue::from(4.0)], Some(ctor.clone())).unwrap();
        assert_eq!(cx.array_len(n.as_object().unwrap()), 4);
        assert!(is_array_v(&cx, n));
        assert!(matches!(call_s("Array", &[JSValue::from(-1.0)]), Err(JsError::Range(_))));
        assert!(matches!(call_s("Array", &[JSValue::from(1.5)]), Err(JsError::Range(_))));
        assert!(matches!(call_s("Array", &[JSValue::from(f64::INFINITY)]), Err(JsError::Range(_))));
        let single = call_s("Array", &[JSValue::from("x")]).unwrap();
        assert_eq!(elems(&mut cx, single), vec![JSValue::from("x")]);
    }

    #[test]
    fn statics() {
        let mut cx = ctx();
        let a = call_s("of", &[JSValue::from(1.0), JSValue::from(2.0)]).unwrap();
        assert!(matches!(call_s("isArray", &[a.clone()]).unwrap(), JSValue::Bool(true)));
        assert!(matches!(call_s("isArray", &[JSValue::from("x")]).unwrap(), JSValue::Bool(false)));
        // from array-like
        let like = cx.new_plain().as_object().unwrap();
        cx.set(JSValue::Object(like), JSValue::from("0"), JSValue::from(7.0), false).unwrap();
        cx.set(JSValue::Object(like), JSValue::from("1"), JSValue::Null, false).unwrap();
        cx.set(JSValue::Object(like), JSValue::from("length"), JSValue::from(2.0), false).unwrap();
        let f = call_s("from", &[JSValue::Object(like)]).unwrap();
        let e = elems(&mut cx, f);
        assert_eq!(e.len(), 2);
        assert_eq!(e[0], JSValue::from(7.0));
        assert!(matches!(e[1], JSValue::Null));
        // mapFn + thisArg
        let add = native(&mut cx, "wt", |cx, t, a, _f| Ok(JSValue::number(cx.to_number(t)? + cx.to_number(a[0].clone())?)));
        let f4 = call_s("from", &[nums(&mut cx, &[1.0, 2.0]), add, JSValue::from(100.0)]).unwrap();
        assert_eq!(elems(&mut cx, f4), vec![JSValue::from(101.0), JSValue::from(102.0)]);
    }

    #[test]
    fn iterator_values_holes_entries_keys() {
        let mut cx = ctx();
        // values over sparse Array(3): holes → undefined
        let a = call_s("Array", &[JSValue::from(3.0)]).unwrap();
        let it = cx.get_iterator(a).unwrap();
        for _ in 0..3 {
            let s = cx.iter_step(it).unwrap().unwrap();
            let so = cx.to_object(s).unwrap();
            assert!(matches!(cx.get(JSValue::Object(so), JSValue::from("value")).unwrap(), JSValue::Undefined));
        }
        assert!(cx.iter_step(it).unwrap().is_none());
        // @@iterator identity: it[Symbol.iterator]() === it
        let b = nums(&mut cx, &[8.0]);
        let it2 = cx.get_iterator(b).unwrap();
        let again = cx.call(cx.get(JSValue::Object(it2), cx.realm().wks.iterator.clone()).unwrap(), JSValue::Object(it2), &[]).unwrap();
        assert_eq!(cx.to_object(again).unwrap(), it2);
        // entries pair
        let pairv = cx.iter_step(it2).unwrap().unwrap();
        let pv = cx.get(cx.to_object(pairv).unwrap(), JSValue::from("value")).unwrap();
        assert_eq!(elems(&mut cx, pv), vec![JSValue::from(0.0), JSValue::from(8.0)]);
        // keys yield indices
        let itk = cx.to_object(call_m(nums(&mut cx, &[5.0, 6.0]), "keys", &[]).unwrap()).unwrap();
        assert_eq!(cx.get(cx.to_object(cx.iter_step(itk).unwrap().unwrap()).unwrap(), JSValue::from("value")).unwrap(), JSValue::from(0.0));
    }

    #[test]
    fn push_pop_shift_unshift() {
        let mut cx = ctx();
        let a = nums(&mut cx, &[1.0, 2.0]);
        assert_eq!(call_m(a.clone(), "push", &[JSValue::from(3.0)]).unwrap(), JSValue::from(3.0));
        assert_eq!(call_m(a.clone(), "pop", &[]).unwrap(), JSValue::from(3.0));
        assert_eq!(call_m(a.clone(), "shift", &[]).unwrap(), JSValue::from(1.0));
        assert_eq!(call_m(a.clone(), "unshift", &[JSValue::from(9.0), JSValue::from(8.0)]).unwrap(), JSValue::from(4.0));
        assert_eq!(elems(&mut cx, a), vec![JSValue::from(9.0), JSValue::from(8.0), JSValue::from(2.0)]);
        // push onto sparse materializes holes
        let b = call_s("Array", &[JSValue::from(2.0)]).unwrap();
        call_m(b.clone(), "push", &[JSValue::from(5.0)]).unwrap();
        assert_eq!(cx.array_len(b.as_object().unwrap()), 3);
        assert_eq!(elems(&mut cx, b)[2], JSValue::from(5.0));
        assert_eq!(call_m(call_s("Array", &[JSValue::from(0.0)]).unwrap(), "pop", &[]).unwrap(), JSValue::Undefined);
        // generic receiver push via set rules
        let like = cx.new_plain().as_object().unwrap();
        cx.set(JSValue::Object(like), JSValue::from("length"), JSValue::from(1.0), false).unwrap();
        let n = call_m(JSValue::Object(like), "push", &[JSValue::from("b")]).unwrap();
        assert_eq!(n, JSValue::from(2.0));
        assert_eq!(&*cx.get(JSValue::Object(like), JSValue::from("1")).unwrap().as_str().unwrap(), "b");
    }

    #[test]
    fn mutation() {
        let mut cx = ctx();
        let a = nums(&mut cx, &[1.0, 2.0, 3.0, 4.0]);
        call_m(a.clone(), "reverse", &[]).unwrap();
        assert_eq!(elems(&mut cx, a), vec![JSValue::from(4.0), JSValue::from(3.0), JSValue::from(2.0), JSValue::from(1.0)]);
        call_m(a.clone(), "fill", &[JSValue::from(0.0), JSValue::from(1.0), JSValue::from(3.0)]).unwrap();
        assert_eq!(elems(&mut cx, a), vec![JSValue::from(4.0), JSValue::from(0.0), JSValue::from(0.0), JSValue::from(1.0)]);
        let r = call_m(a.clone(), "copyWithin", &[JSValue::from(0.0), JSValue::from(-2.0)]).unwrap();
        assert_eq!(elems(&mut cx, r), vec![JSValue::from(0.0), JSValue::from(1.0), JSValue::from(0.0), JSValue::from(1.0)]);
        let removed = call_m(a.clone(), "splice", &[JSValue::from(1.0), JSValue::from(2.0), JSValue::from(7.0)]).unwrap();
        assert_eq!(elems(&mut cx, removed), vec![JSValue::from(0.0), JSValue::from(1.0)]);
        assert_eq!(elems(&mut cx, a), vec![JSValue::from(4.0), JSValue::from(7.0), JSValue::from(1.0)]);
        let sl = call_m(a.clone(), "slice", &[JSValue::from(-2.0)]).unwrap();
        assert_eq!(elems(&mut cx, sl), vec![JSValue::from(7.0), JSValue::from(1.0)]);
        // splice without deleteCount deletes to end
        let sp = nums(&mut cx, &[1.0, 2.0, 3.0]);
        let rem = call_m(sp.clone(), "splice", &[JSValue::from(1.0)]).unwrap();
        assert_eq!(elems(&mut cx, rem).len(), 2);
        assert_eq!(cx.array_len(sp.as_object().unwrap()), 1);
    }

    #[test]
    fn sort() {
        let mut cx = ctx();
        let a = new_arr(&mut cx, vec![JSValue::from(10.0), JSValue::from(9.0), JSValue::Undefined, JSValue::from(1.0)]);
        call_m(a.clone(), "sort", &[]).unwrap();
        assert_eq!(elems(&mut cx, a), vec![JSValue::from(1.0), JSValue::from(10.0), JSValue::from(9.0), JSValue::Undefined]);
        let cmp = native(&mut cx, "cmp", |cx, _t, args, _f| Ok(JSValue::number(cx.to_number(args[0].clone())? - cx.to_number(args[1].clone())?)));
        let b = nums(&mut cx, &[3.0, 1.0, 2.0]);
        call_m(b.clone(), "sort", &[cmp]).unwrap();
        assert_eq!(elems(&mut cx, b), vec![JSValue::from(1.0), JSValue::from(2.0), JSValue::from(3.0)]);
        // stable on ties
        let cmp0 = native(&mut cx, "cmp0", |_cx, _t, _a, _f| Ok(JSValue::from(0.0)));
        let c = nums(&mut cx, &[1.0, 2.0, 3.0]);
        call_m(c.clone(), "sort", &[cmp0]).unwrap();
        assert_eq!(elems(&mut cx, c), vec![JSValue::from(1.0), JSValue::from(2.0), JSValue::from(3.0)]);
        // comparator throws → propagates
        let boom = native(&mut cx, "boom", |_cx, _t, _a, _f| Err(JsError::type_err("nope")));
        assert!(call_m(nums(&mut cx, &[2.0, 1.0]), "sort", &[boom]).is_err());
        // non-callable non-undefined comparator → TypeError
        assert!(call_m(nums(&mut cx, &[1.0]), "sort", &[JSValue::from(5.0)]).is_err());
    }

    #[test]
    fn join_concat() {
        let mut cx = ctx();
        let a = new_arr(&mut cx, vec![JSValue::from("a"), JSValue::Undefined, JSValue::Null, JSValue::from("d")]);
        assert_eq!(&*cx.to_string(call_m(a.clone(), "join", &[]).unwrap()).unwrap(), "a,,null,d");
        assert_eq!(&*cx.to_string(call_m(a.clone(), "toString", &[]).unwrap()).unwrap(), "a,,null,d");
        assert_eq!(&*cx.to_string(call_m(a.clone(), "join", &[JSValue::from("-")]).unwrap()).unwrap(), "a--null-d");
        let c = call_m(new_arr(&mut cx, vec![JSValue::from("x")]), "concat", &[nums(&mut cx, &[1.0]), JSValue::from("y")]).unwrap();
        assert_eq!(elems(&mut cx, c).len(), 3);
        assert_eq!(elems(&mut cx, c)[1], JSValue::from(1.0));
        assert_eq!(elems(&mut cx, c)[2], JSValue::from("y"));
        // @@isConcatSpreadable true spreads an ordinary object
        let sp = cx.new_plain().as_object().unwrap();
        let wk = cx.realm().wks.is_concat_spreadable.clone();
        cx.define_value(sp, PropKey::symbol(wk.as_symbol().unwrap()), JSValue::Bool(true), PropFlags::DEFAULT);
        cx.set(JSValue::Object(sp), JSValue::from("0"), JSValue::from(42.0), false).unwrap();
        cx.set(JSValue::Object(sp), JSValue::from("length"), JSValue::from(1.0), false).unwrap();
        let c2 = call_m(new_arr(&mut cx, vec![]), "concat", &[JSValue::Object(sp)]).unwrap();
        assert_eq!(elems(&mut cx, c2), vec![JSValue::from(42.0)]);
    }

    #[test]
    fn lookups() {
        let mut cx = ctx();
        let a = new_arr(&mut cx, vec![JSValue::from("x"), JSValue::NAN, JSValue::from("z")]);
        assert!(matches!(call_m(a.clone(), "includes", &[JSValue::NAN]).unwrap(), JSValue::Bool(true)));
        assert!(matches!(call_m(a.clone(), "indexOf", &[JSValue::NAN]).unwrap(), JSValue::Number(n) if n == -1.0));
        assert_eq!(call_m(a.clone(), "indexOf", &[JSValue::from("z")]).unwrap(), JSValue::from(2.0));
        assert_eq!(call_m(a.clone(), "lastIndexOf", &[JSValue::from("x")]).unwrap(), JSValue::from(0.0));
        assert!(matches!(call_m(a.clone(), "lastIndexOf", &[JSValue::from("x"), JSValue::from(-1.0)]).unwrap(), JSValue::Number(n) if n == -1.0));
        assert_eq!(call_m(a.clone(), "at", &[JSValue::from(-1.0)]).unwrap(), JSValue::from("z"));
        assert!(matches!(call_m(a.clone(), "at", &[JSValue::from(99.0)]).unwrap(), JSValue::Undefined));
        assert!(matches!(call_m(a.clone(), "includes", &[JSValue::from("z"), JSValue::from(2.0)]).unwrap(), JSValue::Bool(true)));
        assert!(matches!(call_m(a.clone(), "includes", &[JSValue::from("x"), JSValue::from(1.0)]).unwrap(), JSValue::Bool(false)));
    }

    #[test]
    fn functional() {
        let mut cx = ctx();
        let v = nums(&mut cx, &[1.0, 2.0, 3.0, 4.0]);
        let dbl = native(&mut cx, "dbl", |cx, _t, a, _f| Ok(JSValue::number(cx.to_number(a[0].clone())? * 2.0)));
        assert_eq!(elems(&mut cx, call_m(v.clone(), "map", &[dbl]).unwrap())[3], JSValue::from(8.0));
        let even = native(&mut cx, "even", |_cx, _t, a, _f| Ok(JSValue::Bool(matches!(a[0], JSValue::Number(n) if n % 2.0 == 0.0))));
        assert!(matches!(call_m(v.clone(), "every", &[even.clone()]).unwrap(), JSValue::Bool(false)));
        assert!(matches!(call_m(v.clone(), "some", &[even.clone()]).unwrap(), JSValue::Bool(true)));
        assert_eq!(elems(&mut cx, call_m(v.clone(), "filter", &[even]).unwrap()).len(), 2);
        let add = native(&mut cx, "add", |cx, _t, a, _f| Ok(JSValue::number(cx.to_number(a[0].clone())? + cx.to_number(a[1].clone())?)));
        assert_eq!(call_m(v.clone(), "reduce", &[add.clone()]).unwrap(), JSValue::from(10.0));
        assert_eq!(call_m(v.clone(), "reduceRight", &[add.clone(), JSValue::from(100.0)]).unwrap(), JSValue::from(110.0));
        assert!(call_m(nums(&mut cx, &[]), "reduce", &[add]).is_err());
        let tru = native(&mut cx, "tru", |_cx, _t, _a, _f| Ok(JSValue::Bool(true)));
        assert_eq!(call_m(v.clone(), "find", &[tru]).unwrap(), JSValue::from(1.0));
        assert_eq!(call_m(v.clone(), "findIndex", &[tru]).unwrap(), JSValue::from(0.0));
    }

    #[test]
    fn flattening() {
        let mut cx = ctx();
        let outer = new_arr(&mut cx, vec![JSValue::from(1.0), new_arr(&mut cx, vec![JSValue::from(2.0)])]);
        assert_eq!(elems(&mut cx, call_m(outer.clone(), "flat", &[]).unwrap()).len(), 2);
        let deep = new_arr(&mut cx, vec![new_arr(&mut cx, vec![nums(&mut cx, &[3.0])])]);
        assert_eq!(elems(&mut cx, call_m(deep.clone(), "flat", &[JSValue::from(1.0)]).unwrap()).len(), 1);
        let flat1 = call_m(deep.clone(), "flat", &[JSValue::from(2.0)]).unwrap();
        assert_eq!(elems(&mut cx, flat1), vec![JSValue::from(3.0)]);
        assert_eq!(elems(&mut cx, call_m(deep.clone(), "flat", &[JSValue::from(0.0)]).unwrap()).len(), 1);
        let mkpair = native(&mut cx, "mkpair", |cx, _t, a, _f| {
            let n = cx.to_number(a[0].clone())?;
            Ok(new_arr(cx, vec![JSValue::number(n), JSValue::number(n)]))
        });
        assert_eq!(elems(&mut cx, call_m(nums(&mut cx, &[1.0, 2.0]), "flatMap", &[mkpair]).unwrap()).len(), 4);
    }

    #[test]
    fn install_shape_and_unscopables() {
        let mut cx = ctx();
        let proto = cx.realm().array_proto;
        let names = ["at", "concat", "copyWithin", "entries", "every", "fill", "filter", "find", "findIndex", "flat", "flatMap", "forEach", "includes", "indexOf", "join", "keys", "lastIndexOf", "map", "pop", "push", "reduce", "reduceRight", "reverse", "shift", "slice", "some", "sort", "splice", "toString", "unshift", "values"];
        for n in names {
            let k = PropKey::from_atom(cx.intern(n));
            assert!(cx.heap.own_prop(proto, &k).is_some(), "missing proto method {n}");
        }
        // @@iterator === values
        let ik = PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap());
        let vk = PropKey::from_atom(cx.intern("values"));
        match (cx.heap.own_prop(proto, &ik), cx.heap.own_prop(proto, &vk)) {
            (Some(Prop::Data { value: a, .. }), Some(Prop::Data { value: b, .. })) => assert_eq!(a, b),
            _ => panic!("iterator/values"),
        }
        // length 0 read-only
        let k = PropKey::from_atom(cx.intern("length"));
        match cx.heap.own_prop(proto, &k) {
            Some(Prop::Data { value, flags }) => {
                assert_eq!(*value, JSValue::from(0.0));
                assert!(!flags.writable && !flags.enumerable && !flags.configurable);
            }
            _ => panic!("length"),
        }
        // unscopables
        let uk = PropKey::symbol(cx.realm().wks.unscopables.as_symbol().unwrap());
        let uo = match cx.heap.own_prop(proto, &uk) {
            Some(Prop::Data { value: JSValue::Object(o), .. }) => *o,
            _ => panic!("unscopables"),
        };
        for k in ["copyWithin", "entries", "fill", "find", "findIndex", "flat", "flatMap", "includes", "keys", "values"] {
            let k = PropKey::from_atom(cx.intern(k));
            assert!(matches!(cx.heap.own_prop(uo, &k), Some(Prop::Data { value: JSValue::Bool(true), flags }) if flags.enumerable && !flags.writable));
        }
        assert!(cx.realm().ctors.contains_key("Array"));
    }

    #[test]
    fn dense_invariants() {
        let mut cx = ctx();
        let a = nums(&mut cx, &[1.0, 2.0, 3.0]);
        // engine length shrink truncates dense elems (relied on)
        cx.set(JSValue::Object(a.as_object().unwrap()), JSValue::from("length"), JSValue::from(1.0), false).unwrap();
        assert_eq!(elems(&mut cx, a).len(), 1);
        call_m(a.clone(), "push", &[JSValue::from(9.0)]).unwrap();
        assert_eq!(elems(&mut cx, a), vec![JSValue::from(1.0), JSValue::from(9.0)]);
        let same = call_m(a.clone(), "reverse", &[]).unwrap();
        assert_eq!(same.as_object().unwrap(), a.as_object().unwrap());
    }
}
