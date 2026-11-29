//! `%IteratorPrototype%` helpers and a reusable simple array iterator.
//!
//! Installs NOTHING global: `Realm::iterator_proto` is allocated and linked by
//! `builtins::create_realm`; this module only exposes the pieces other
//! builtins (and tests) need to hand out spec-shaped iterator objects —
//! `%IteratorPrototype%.next` (always done, so a bare iterator ends cleanly)
//! plus `make_simple_array_iterator`, a `{$arr, $idx}`-backed values iterator
//! whose prototype is `%IteratorPrototype%`.

use crate::context::{Context, NativeFn};
use crate::error::JsResult;
use crate::object::{Prop, PropFlags, PropKey, JSObject};
use crate::value::{Atom, JSValue};

#[inline]
fn key(cx: &mut Context, s: &str) -> PropKey {
    PropKey::from_atom(cx.intern(s))
}

/// Realm's `%IteratorPrototype%`.
#[inline]
pub fn iterator_proto(cx: &Context) -> JSObject {
    cx.realm().iterator_proto
}

/// `IteratorResult` step object `{done, value}` (ordinary object, per spec).
pub fn iterator_result(cx: &mut Context, done: bool, value: JSValue) -> JSValue {
    let o = cx.new_plain().as_object().unwrap();
    cx.define_value(o, key(cx, "done"), JSValue::Bool(done), PropFlags::DEFAULT);
    cx.define_value(o, key(cx, "value"), value, PropFlags::DEFAULT);
    JSValue::Object(o)
}

/// Install `%IteratorPrototype%.next` — a finished iterator (`done: true`),
/// which is what the bare intrinsic yields.
pub fn install_iterator_proto(cx: &mut Context) {
    let proto = cx.realm().iterator_proto;
    let next: NativeFn = |cx, _this, _args, _f| Ok(iterator_result(cx, true, JSValue::Undefined));
    let f = cx.new_native_fn("next", 0, next, JSValue::Undefined);
    let k = key(cx, "next");
    cx.define_value(proto, k, f, PropFlags::HIDDEN);
}

/// Values iterator over a dense array (or any `.length`-indexed receiver):
/// `{ next, [Symbol.iterator] }` with `%IteratorPrototype%` as its proto and
/// hidden `$arr`/`$idx` state. Length is re-read on every `next`, so items
/// appended mid-iteration are visited.
pub fn make_simple_array_iterator(cx: &mut Context, arr: JSValue) -> JSValue {
    let it = cx.heap.alloc(ObjectData::Ordinary {
        shape: crate::object::Shape::new(crate::object::ObjKind::Ordinary, Atom::from("Array Iterator")),
        proto: Some(cx.realm().iterator_proto),
        props: crate::object::PropMap::new(),
    });
    cx.define_value(it, key(cx, "$arr"), arr, PropFlags::HIDDEN);
    cx.define_value(it, key(cx, "$idx"), JSValue::from(0.0), PropFlags::HIDDEN);
    let next = cx.new_native_fn("next", 0, simple_iter_next, JSValue::Undefined);
    cx.define_value(it, key(cx, "next"), next, PropFlags::DEFAULT);
    let selff = cx.new_native_fn("[Symbol.iterator]", 0, iter_self, JSValue::Undefined);
    let sik = PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap());
    cx.define_value(it, sik, selff, PropFlags::DEFAULT);
    JSValue::Object(it)
}

fn iter_self(_cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(this)
}

fn simple_iter_next(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let thiso = cx.to_object(this)?;
    let arr = match cx.heap.own_prop(thiso, &PropKey::from_atom(Atom::from("$arr"))) {
        Some(Prop::Data { value, .. }) => value.clone(),
        _ => JSValue::Undefined,
    };
    let mut idx = cx.to_number(read(cx, thiso, "$idx"))?;
    let ao = match arr.as_object() {
        Some(o) => o,
        None => return Ok(iterator_result(cx, true, JSValue::Undefined)),
    };
    let len = match cx.heap.get(ao) {
        Some(crate::object::ObjectData::Array { data, .. }) => data.length as f64,
        _ => cx.to_number(cx.get(JSValue::Object(ao), JSValue::from("length"))?)?,
    };
    if idx >= len || idx < 0.0 {
        return Ok(iterator_result(cx, true, JSValue::Undefined));
    }
    let cur = idx as usize;
    idx += 1.0;
    cx.set(JSValue::Object(thiso), JSValue::from("$idx"), JSValue::from(idx), false)?;
    let v = if let Some(crate::object::ObjectData::Array { data, .. }) = cx.heap.get(ao) {
        data.elems.get(cur).cloned().unwrap_or(JSValue::Undefined)
    } else {
        let ks: std::rc::Rc<str> = std::rc::Rc::from(cur.to_string());
        cx.get(JSValue::Object(ao), JSValue::Str(ks))?
    };
    Ok(iterator_result(cx, false, v))
}

fn read(cx: &Context, o: JSObject, name: &str) -> JSValue {
    match cx.heap.own_prop(o, &PropKey::from_atom(Atom::from(name))) {
        Some(Prop::Data { value, .. }) => value.clone(),
        _ => JSValue::Undefined,
    }
}

/// `install` hook: only `%IteratorPrototype%.next`; no globals.
pub fn install(cx: &mut Context, _realm: &mut crate::context::Realm) {
    install_iterator_proto(cx);
}

use crate::object::ObjectData;
