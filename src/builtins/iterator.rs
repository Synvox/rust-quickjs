//! `%IteratorPrototype%` and a reusable simple array iterator.
//!
//! Installs NOTHING global: `Realm::iterator_proto` is allocated and linked by
//! `builtins::create_realm`; this module only supplies the pieces other
//! builtins (and tests) need to hand out spec-shaped iterator objects —
//! `%IteratorPrototype%.next` (always done, so a bare intrinsic ends cleanly)
//! and `make_simple_array_iterator`, a values iterator whose prototype is
//! `%IteratorPrototype%` and whose state lives in hidden `$arr`/`$idx` slots.

use crate::context::{Context, NativeFn, Realm};
use crate::error::JsResult;
use crate::object::{JSObject, ObjKind, ObjectData, Prop, PropFlags, PropKey, PropMap, Shape};
use crate::value::{Atom, JSValue};
use std::rc::Rc;

// ——————————————————————————————————————————————————————————— helpers ———

#[inline]
fn key(cx: &mut Context, s: &str) -> PropKey {
    PropKey::from_atom(cx.intern(s))
}

#[inline]
fn hkey(s: &str) -> PropKey {
    PropKey::from_atom(Atom::from(s))
}

/// Hidden-slot read (atoms compare by content, so no interning needed).
fn read_hidden(cx: &Context, o: JSObject, name: &str) -> JSValue {
    match cx.heap.own_prop(o, &hkey(name)) {
        Some(Prop::Data { value, .. }) => value.clone(),
        _ => JSValue::Undefined,
    }
}

/// `%IteratorPrototype%`.
#[inline]
pub fn iterator_proto(cx: &Context) -> JSObject {
    cx.realm().iterator_proto
}

/// `IteratorResult` step object `{done, value}` (ordinary, fresh per call).
pub fn iterator_result(cx: &mut Context, done: bool, value: JSValue) -> JSValue {
    let o = cx.new_plain().as_object().unwrap();
    let kd = key(cx, "done");
    let kv = key(cx, "value");
    cx.define_value(o, kd, JSValue::Bool(done), PropFlags::DEFAULT);
    cx.define_value(o, kv, value, PropFlags::DEFAULT);
    JSValue::Object(o)
}

/// Values iterator over a dense array (or any `.length`-indexed receiver):
/// `%IteratorPrototype%` as proto, `{next, [Symbol.iterator]}` own methods,
/// `{$arr, $idx}` hidden state. Length is re-read on every `next`, so items
/// appended mid-iteration are still visited; holes read as `undefined`.
pub fn make_simple_array_iterator(cx: &mut Context, arr: JSValue) -> JSValue {
    let it = cx.heap.alloc(ObjectData::Ordinary {
        shape: Shape::new(ObjKind::Ordinary, Atom::from("Array Iterator")),
        proto: Some(cx.realm().iterator_proto),
        props: PropMap::new(),
    });
    let k_next = key(cx, "next");
    let sik = PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap());
    cx.define_value(it, hkey("$arr"), arr, PropFlags::HIDDEN);
    cx.define_value(it, hkey("$idx"), JSValue::from(0.0), PropFlags::HIDDEN);
    let next = cx.new_native_fn("next", 0, simple_iter_next, JSValue::Undefined);
    cx.define_value(it, k_next, next, PropFlags::DEFAULT);
    let selff = cx.new_native_fn("[Symbol.iterator]", 0, iter_self, JSValue::Undefined);
    cx.define_value(it, sik, selff, PropFlags::DEFAULT);
    JSValue::Object(it)
}

/// `%IteratorPrototype%.next`: a bare intrinsic iterator is already done.
pub fn install_iterator_proto(cx: &mut Context) {
    let proto = cx.realm().iterator_proto;
    let next: NativeFn = |cx, _this, _args, _f| Ok(iterator_result(cx, true, JSValue::Undefined));
    let f = cx.new_native_fn("next", 0, next, JSValue::Undefined);
    let k = key(cx, "next");
    cx.define_value(proto, k, f, PropFlags::HIDDEN);
}

/// `install` hook: touches only `%IteratorPrototype%`, no globals.
pub fn install(cx: &mut Context, _realm: &mut Realm) {
    install_iterator_proto(cx);
}

// ———————————————————————————————————————————————————— trampolines ———

fn iter_self(
    _cx: &mut Context,
    this: JSValue,
    _args: &[JSValue],
    _f: JSObject,
) -> JsResult<JSValue> {
    Ok(this)
}

fn simple_iter_next(
    cx: &mut Context,
    this: JSValue,
    _args: &[JSValue],
    _f: JSObject,
) -> JsResult<JSValue> {
    let thiso = cx.to_object(this)?;
    let arr = read_hidden(cx, thiso, "$arr");
    let mut idx = cx.to_number(read_hidden(cx, thiso, "$idx"))?;
    let ao = match arr.as_object() {
        Some(o) => o,
        None => return Ok(iterator_result(cx, true, JSValue::Undefined)),
    };
    let len = match cx.heap.get(ao) {
        Some(ObjectData::Array { data, .. }) => data.length as f64,
        _ => {
            let len_name = JSValue::from("length");
            let len_v = cx.get(JSValue::Object(ao), len_name)?;
            cx.to_number(len_v)?
        }
    };
    if idx < 0.0 || idx >= len {
        return Ok(iterator_result(cx, true, JSValue::Undefined));
    }
    let cur = idx as usize;
    idx += 1.0;
    cx.set(
        JSValue::Object(thiso),
        JSValue::from("$idx"),
        JSValue::from(idx),
        false,
    )?;
    let v = match cx.heap.get(ao) {
        Some(ObjectData::Array { data, .. }) => {
            data.elems.get(cur).cloned().unwrap_or(JSValue::Undefined)
        }
        _ => {
            let ks: Rc<str> = Rc::from(cur.to_string());
            cx.get(JSValue::Object(ao), JSValue::Str(ks))?
        }
    };
    Ok(iterator_result(cx, false, v))
}


// ——————————————————————————————————————————————————————— tests ———

#[cfg(test)]
mod tests {
    use super::*;

    fn cx() -> Context {
        Context::new()
    }

    fn nums(cx: &mut Context, xs: &[f64]) -> JSValue {
        cx.new_array_of(xs.iter().map(|n| JSValue::Number(*n)).collect())
    }

    #[test]
    fn proto_next_is_installed_and_done() {
        let mut cx = cx();
        install_iterator_proto(&mut cx);
        let proto = cx.realm().iterator_proto;
        let next_name = JSValue::from("next");
        let next = cx.get(JSValue::Object(proto), next_name).unwrap();
        assert_eq!(cx.typeof_value(next.clone()), "function");
        let step = cx.call(next, JSValue::Object(proto), &[]).unwrap();
        let done = cx.get(step.clone(), JSValue::from("done")).unwrap();
        assert!(done.is_bool() && Context::to_boolean(done));
        let value = cx.get(step, JSValue::from("value")).unwrap();
        assert!(value.is_undefined());
    }

    #[test]
    fn proto_next_is_hidden() {
        let mut cx = cx();
        install_iterator_proto(&mut cx);
        let proto = cx.realm().iterator_proto;
        assert!(!cx.own_keys(proto).iter().any(|k| k.as_str() == Some("next")));
    }

    #[test]
    fn installs_no_globals() {
        // `install` runs during `Context::new`; it must not touch the global.
        let mut cx = cx();
        let g = cx.realm().global;
        let iter_ns = JSValue::from("Iterator");
        assert!(cx.get(JSValue::Object(g), iter_ns.clone()).unwrap().is_undefined());
        assert!(!cx.has(JSValue::Object(g), iter_ns).unwrap());
        // ... while %IteratorPrototype%.next is in place (hidden, so `has`)
        let proto = cx.realm().iterator_proto;
        assert!(cx.has(JSValue::Object(proto), JSValue::from("next")).unwrap());
    }

    #[test]
    fn iterator_walks_values_in_order() {
        let mut cx = cx();
        let a = nums(&mut cx, &[1.0, 2.0, 3.0]);
        let it = make_simple_array_iterator(&mut cx, a);
        let io = it.as_object().unwrap();
        let mut seen = Vec::new();
        while let Some(v) = cx.iter_step(io).unwrap() {
            seen.push(v.as_number().unwrap());
        }
        assert_eq!(seen, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn iterator_of_empty_is_immediately_done() {
        let mut cx = cx();
        let a = nums(&mut cx, &[]);
        let it = make_simple_array_iterator(&mut cx, a);
        assert!(cx.iter_step(it.as_object().unwrap()).unwrap().is_none());
    }

    #[test]
    fn iterator_prototype_is_iterator_proto() {
        let mut cx = cx();
        let a = nums(&mut cx, &[]);
        let it = make_simple_array_iterator(&mut cx, a);
        let p = cx.heap.proto_of(it.as_object().unwrap()).flatten().unwrap();
        assert_eq!(p, cx.realm().iterator_proto);
    }

    #[test]
    fn symbol_iterator_returns_itself() {
        let mut cx = cx();
        let a = nums(&mut cx, &[7.0]);
        let it = make_simple_array_iterator(&mut cx, a);
        let m = cx.get(it.clone(), cx.realm().wks.iterator.clone()).unwrap();
        let again = cx.call(m, it.clone(), &[]).unwrap();
        assert!(same_obj(&it, &again));
    }

    /// Handle identity for objects appearing in tests.
    fn same_obj(a: &JSValue, b: &JSValue) -> bool {
        match (a.as_object(), b.as_object()) {
            (Some(x), Some(y)) => x == y,
            _ => false,
        }
    }

    #[test]
    fn iterator_sees_appended_items() {
        let mut cx = cx();
        let a = nums(&mut cx, &[1.0]);
        let it = make_simple_array_iterator(&mut cx, a.clone());
        let io = it.as_object().unwrap();
        assert!(cx.iter_step(io).unwrap().is_some());
        // grow the source array: length grows -> the next() sees the new item
        cx.set(a.clone(), JSValue::from("1"), JSValue::from(2.0), false).unwrap();
        cx.set(a.clone(), JSValue::from("length"), JSValue::from(2.0), false).unwrap();
        assert_eq!(cx.iter_step(io).unwrap().unwrap().as_number(), Some(2.0));
        assert!(cx.iter_step(io).unwrap().is_none());
    }

    #[test]
    fn exhausted_iterator_stays_done() {
        let mut cx = cx();
        let a = nums(&mut cx, &[1.0]);
        let it = make_simple_array_iterator(&mut cx, a);
        let io = it.as_object().unwrap();
        assert!(cx.iter_step(io).unwrap().is_some());
        assert!(cx.iter_step(io).unwrap().is_none());
        assert!(cx.iter_step(io).unwrap().is_none());
    }

    #[test]
    fn non_object_receiver_yields_done() {
        let mut cx = cx();
        let it = make_simple_array_iterator(&mut cx, JSValue::Undefined);
        assert!(cx.iter_step(it.as_object().unwrap()).unwrap().is_none());
    }

    #[test]
    fn iterator_result_shape() {
        let mut cx = cx();
        let r = iterator_result(&mut cx, false, num(1.0));
        let done = cx.get(r.clone(), JSValue::from("done")).unwrap();
        assert!(!Context::to_boolean(done));
        let value = cx.get(r, JSValue::from("value")).unwrap();
        assert_eq!(value.as_number(), Some(1.0));
    }

    fn num(n: f64) -> JSValue {
        JSValue::Number(n)
    }
}
