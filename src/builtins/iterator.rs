//! `%IteratorPrototype%` and a reusable simple array iterator.
//!
//! Installs NOTHING global: `Realm::iterator_proto` is allocated and linked by
//! `builtins::create_realm`; this module only supplies the pieces other
//! builtins (and tests) need to hand out spec-shaped iterator objects —
//! `%IteratorPrototype%.next` (always done, so a bare intrinsic ends cleanly)
//! and `make_simple_array_iterator`, a values iterator whose prototype is
//! `%IteratorPrototype%` and whose state lives in hidden `$arr`/`$idx` slots.

use crate::context::{Context, NativeFn, Realm};
use crate::error::{JsError, JsResult};
use crate::object::{FnFlavor, JSObject, ObjKind, ObjectData, Prop, PropFlags, PropKey, PropMap, Shape};
use crate::value::{JsStr,Atom, JSValue};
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
/// Built in one shot: the two slots go straight into the `PropMap` at
/// alloc, no define round-trips (profiled hot: allocated every iteration).
pub fn iterator_result(cx: &mut Context, done: bool, value: JSValue) -> JSValue {
    let mut props = PropMap::new();
    // spec CreateIterResultObject inserts `value` FIRST — Reflect.ownKeys
    // order is observable (basic-{shortest,longest,strict} compareArray it)
    props.set(PropKey::from_atom(Atom::from("value")), Prop::data(value, PropFlags::DEFAULT));
    props.set(PropKey::from_atom(Atom::from("done")), Prop::data(JSValue::Bool(done), PropFlags::DEFAULT));
    let o = cx.heap.alloc(ObjectData::Ordinary {
        shape: Shape::new(ObjKind::Ordinary, Atom::from("Object")),
        proto: Some(cx.realm().object_proto),
        props,
    });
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
    // @@iterator identity: `class extends Iterator` instances are iterable
    let si = PropKey::Symbol(cx.realm().wks.iterator.as_symbol().unwrap());
    let selff = cx.new_native_fn("[Symbol.iterator]", 0, iter_self, JSValue::Undefined);
    cx.define_value(proto, si, selff, PropFlags::HIDDEN);
}

/// `install` hook: `%IteratorPrototype%` + the ES2025 `Iterator` global.
pub fn install(cx: &mut Context, realm: &mut Realm) {
    install_iterator_proto(cx);
    install_helper_proto(cx, realm).unwrap();
    install_iterator(cx, realm);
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

/// Outcome of the native values-iterator probe (tri-state: a plain
/// `Option<JSValue>` cannot tell "done" from "not ours, use generic path").
pub(crate) enum NativeStep {
    /// produced a value
    Value(JSValue),
    /// the iterator is exhausted (authoritative)
    Done,
    /// not our native values-iterator, or its shape was tampered with —
    /// the caller must run the generic `next` invocation
    Generic,
}

/// Native values-iterator fast step for `Context::iter_step_rec`: when the
/// captured `next` is *this* engine's array-iterator function (fn-pointer
/// identity pins the semantics; the kind lives in the function's `$data`
/// slot), advance the `$idx` cursor and read the dense element directly —
/// no call frame, no `{done,value}` object. keys yields the index; entries
/// and foreign/tampered shapes answer `Generic`.
pub(crate) fn values_iter_step(cx: &mut Context, it: JSObject, next: &JSValue) -> NativeStep {
    let nf = match next {
        JSValue::Object(o) => *o,
        _ => return NativeStep::Generic,
    };
    // resolve (fn-pointer, kind) with all heap borrows closed first
    let fast = match cx.heap.get(nf) {
        Some(ObjectData::Function { func: fd, .. }) => match &fd.flavor {
            FnFlavor::Native { call, .. } => {
                let p = *call as usize;
                if p == simple_iter_next as usize {
                    Some(true)
                } else if p == crate::builtins::array::iter_next as usize {
                    // `next` now lives on %ArrayIteratorPrototype% with NO
                    // fn-data: the KIND is the instance's `$k` slot. values
                    // fast-path ONLY when it really is a values iterator
                    // (entries/keys must take the generic path)
                    let is_values = match cx.fn_data(nf) {
                        JSValue::Str(s) => s.as_ref() == "values",
                        JSValue::Undefined => match cx.heap.get(it) {
                            Some(ObjectData::Ordinary { props, .. }) => {
                                match props.get(&hkey("$k")) {
                                    Some(Prop::Data { value: JSValue::Str(s), .. }) => s.as_ref() == "values",
                                    _ => false,
                                }
                            }
                            _ => false,
                        },
                        _ => false,
                    };
                    Some(is_values)
                } else {
                    None
                }
            }
            _ => None,
        },
        _ => None,
    };
    if fast != Some(true) {
        return NativeStep::Generic;
    }
    // iterator itself: $arr/$idx hidden slots; if either is missing or the
    // shape changed (user tampered), fall back to the generic invocation
    let (arr, idx) = match cx.heap.get(it) {
        Some(ObjectData::Ordinary { props, .. }) => {
            let a = match props.get(&hkey("$arr")) {
                Some(Prop::Data { value: v, .. }) => v.clone(),
                _ => return NativeStep::Done,
            };
            let i = match props.get(&hkey("$idx")) {
                Some(Prop::Data { value: v, .. }) => match v.as_number() {
                    Some(n) => n,
                    None => return NativeStep::Done,
                },
                _ => return NativeStep::Done,
            };
            (a, i)
        }
        _ => return NativeStep::Generic,
    };
    let ao = match arr.as_object() {
        Some(o) => o,
        None => return NativeStep::Done, // `$arr` cleared ⇒ iterator is spent
    };
    let len = match cx.heap.get(ao) {
        Some(ObjectData::Array { data, .. }) => data.length as f64,
        _ => return NativeStep::Generic, // non-dense target: generic path
    };
    if !(idx >= 0.0) || idx >= len {
        return NativeStep::Done;
    }
    let cur = idx as usize;
    if let Some(ObjectData::Ordinary { props, .. }) = cx.heap.get_mut(it) {
        if let Some(Prop::Data { value, .. }) = props.get_mut(&hkey("$idx")) {
            *value = JSValue::from(idx + 1.0);
        }
    }
    let v = match cx.heap.get(ao) {
        Some(ObjectData::Array { data, .. }) => data.elems.get(cur).cloned().unwrap_or(JSValue::Undefined),
        _ => JSValue::Undefined,
    };
    NativeStep::Value(v)
}

/// Values iterator's native `next` (exposed for `Context::iter_step_rec`'s
/// fn-pointer identity check — the fast driver).
pub(crate) fn simple_iter_next(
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
    // hidden cursor slot: in-place move (HIDDEN data slot), no generic set
    // machinery — profiled hot in for-of over arrays
    match cx.heap.own_prop_mut(thiso, &hkey("$idx")) {
        Some(Prop::Data { value, .. }) => *value = JSValue::from(idx),
        _ => {
            cx.set(
                JSValue::Object(thiso),
                JSValue::from("$idx"),
                JSValue::from(idx),
                false,
            )?;
        }
    }
    let v = match cx.heap.get(ao) {
        Some(ObjectData::Array { data, .. }) => {
            data.elems.get(cur).cloned().unwrap_or(JSValue::Undefined)
        }
        _ => {
            let ks: Rc<str> = Rc::from(cur.to_string());
            cx.get(JSValue::Object(ao), JSValue::Str(JsStr::from(ks)))?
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
        // The `Iterator` namespace IS a global since ES2025 (V8 ships it in
        // Node 22+; we install it in `install`), so this test asserts the
        // *namespace helpers* exist on global — nothing else about the global
        // may be touched by install: prototype plumbing is internal-only.
        let mut cx = cx();
        let g = cx.realm().global;
        let iter_ns = JSValue::from("Iterator");
        assert!(cx.has(JSValue::Object(g), iter_ns.clone()).unwrap(), "ES2025 Iterator global");
        let ns = cx.get(JSValue::Object(g), iter_ns).unwrap();
        assert!(cx.has(ns, JSValue::from("from")).unwrap());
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


// ————————————————————————————————— ES2025 `Iterator` namespace ———
//
// `Iterator` global + `Iterator.prototype` helper chain. Helper iterators are
// ordinary objects with %Iterator.prototype% as proto and hidden state slots
// (`$inner` inner iterator, `$kind` dispatch tag, `$fn` callback, `$n`
// numeric limit, `$idx` index counter, `$buf` flatMap inner iterator).
// `next` follows the spec's observable order: pull from inner, apply fn,
// bump `$idx`; errors close the inner iterator (so leaks are visible to GC).

fn hprop(cx: &mut Context, o: JSObject, name: &str, v: JSValue) {
    cx.define_value(o, hkey(name), v, PropFlags::HIDDEN);
}

fn call_next_opt(cx: &mut Context, it: JSValue) -> JsResult<Option<JSValue>> {
    let so = call_step_obj(cx, it)?;
    if Context::to_boolean(cx.get(JSValue::Object(so), JSValue::from("done"))?) {
        Ok(None)
    } else {
        Ok(Some(cx.get(JSValue::Object(so), JSValue::from("value"))?))
    }
}

/// `call(next)` + `ToObject(step)` only — `value` read lazily by caller
/// (spec drop semantics: dropped steps must NOT touch value, bug1916).
fn call_step_obj(cx: &mut Context, it: JSValue) -> JsResult<JSObject> {
    let m = cx.get(it.clone(), JSValue::from("next"))?;
    let step = cx.call(m, it.clone(), &[])?;
    cx.to_object(step)
}

fn close_it(cx: &mut Context, it: JSValue) {
    if let Some(o) = it.as_object() {
        if let Ok(r) = cx.get(JSValue::Object(o), JSValue::from("return")) {
            if cx.typeof_value(r.clone()) == "function" {
                let _ = cx.call(r, it.clone(), &[]);
            }
        }
    }
}

/// check_iterator for CONSUMERS (forEach/some/…): receiver object only;
/// argument validation happens BEFORE `next` is fetched (GetIteratorDirect
/// propagates as is — the object is closed only for a bad argument).
fn check_cons_rx(cx: &mut Context, this: JSValue) -> JsResult<JSValue> {
    direct_recv_lazy(cx, this)
}

/// callable check THEN fetch `next` (validation failure ⇒ caller closes the
/// receiver; a throwing `next` getter propagates WITHOUT closing).
fn validate_fn_then_next(cx: &mut Context, rx: &JSValue, f: &JSValue) -> JsResult<JSValue> {
    match f.as_object() {
        Some(o) if cx.is_callable(o) => {}
        _ => return Err(JsError::type_err("callback is not a function")),
    }
    let next = cx.get(rx.clone(), JSValue::from("next"))?;
    match next.as_object() {
        Some(o) if cx.is_callable(o) => Ok(next),
        _ => Err(JsError::type_err("callback is not a function")),
    }
}

/// `? IteratorClose` with PROPAGATION (ng JS_IteratorClose, normal path):
/// only nullish `return` is a no-op — any other value is CALLED (non-callable
/// → TypeError); a non-object step result is a TypeError; abrupt close
/// propagates as is.
fn close_it_r(cx: &mut Context, it: JSValue) -> JsResult<()> {
    let ret = cx.get(it.clone(), JSValue::from("return"))?;
    if ret.is_nullish() {
        return Ok(());
    }
    let r = cx.call(ret, it.clone(), &[])?;
    if !r.is_object() {
        return Err(JsError::type_err("Iterator return() returned non-object"));
    }
    Ok(())
}

/// IteratorClose on abrupt completion: the close error wins if it throws.
fn close_over_close(cx: &mut Context, rx: JSValue, e: JsError) -> JsError {
    match close_it_r(cx, rx) {
        Ok(()) => e,
        Err(e2) => e2,
    }
}

/// `%IteratorHelperPrototype%`: shared by EVERY helper (map/filter/take/…/
/// chunks/windows and concat) — `next`/`return` are the same function object
/// on every instance (identity tests), `@@toStringTag` is the data prop
/// "Iterator Helper", and the proto is NOT iterable (spec removed
/// `@@iterator` from helpers).
pub fn install_helper_proto(cx: &mut Context, realm: &mut Realm) -> JsResult<()> {
    let hp = realm.iterator_helper_proto;
    let ip = realm.iterator_proto;
    // proto chain: %IteratorHelperPrototype% -> %IteratorPrototype%
    if let Some(ObjectData::Ordinary { proto, .. }) = cx.heap.get_mut(hp) {
        *proto = Some(ip);
    }
    let nx = cx.new_native_fn("next", 0, helper_next, JSValue::Undefined);
    cx.define_value(hp, hkey("next"), nx, PropFlags::HIDDEN);
    let rt = cx.new_native_fn("return", 0, helper_return, JSValue::Undefined);
    cx.define_value(hp, hkey("return"), rt, PropFlags::HIDDEN);
    let tt = PropKey::symbol(realm.wks.to_string_tag.as_symbol().unwrap());
    cx.define_value(hp, tt, JSValue::from("Iterator Helper"), PropFlags { writable: false, enumerable: false, configurable: true });
    // @@iterator helpers stay iterable (ng parity): stepping forwards the
    // same single-pass state machine
    let si = PropKey::symbol(realm.wks.iterator.as_symbol().unwrap());
    let selff = cx.new_native_fn("[Symbol.iterator]", 0, iter_self, JSValue::Undefined);
    cx.define_value(hp, si, selff, PropFlags::HIDDEN);
    // intermediate collection iterator protos: shared next (kind-tagged),
    // @@iterator self, @@toStringTag "<Kind> Iterator"
    let tt = PropKey::symbol(realm.wks.to_string_tag.as_symbol().unwrap());
    let wflags = PropFlags { writable: false, enumerable: false, configurable: true };
    // fresh native/symbol values per proto (JSValue is not re-usable here)
    let hf = PropFlags { writable: true, enumerable: false, configurable: true };
    let mk = |cx: &mut Context, p: JSObject, nextf: NativeFn, tag: &'static str| {
        // spec: next/@@iterator hidden (enumerable:false), writable+configurable
        let nx = cx.new_native_fn("next", 0, nextf, JSValue::Undefined);
        cx.define_value(p, hkey("next"), nx, hf);
        let si = PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap());
        let sf = cx.new_native_fn("[Symbol.iterator]", 0, iter_self, JSValue::Undefined);
        cx.define_value(p, si, sf, hf);
        let tt = PropKey::symbol(cx.realm().wks.to_string_tag.as_symbol().unwrap());
        cx.define_value(p, tt, JSValue::from(tag), wflags);
    };
    mk(cx, realm.array_iterator_proto, crate::builtins::array::iter_next, "Array Iterator");
    mk(cx, realm.map_iterator_proto, crate::builtins::collections::coll_iter_next, "Map Iterator");
    mk(cx, realm.set_iterator_proto, crate::builtins::collections::coll_iter_next, "Set Iterator");
    // %WrapForValidIteratorPrototype%: next/return FORWARD to the wrapped
    // iterator (distinct identity from the helper next)
    let wn = cx.new_native_fn("next", 0, wrap_next, JSValue::Undefined);
    cx.define_value(realm.wrap_iterator_proto, hkey("next"), wn, PropFlags::HIDDEN);
    let wr = cx.new_native_fn("return", 0, wrap_return, JSValue::Undefined);
    cx.define_value(realm.wrap_iterator_proto, hkey("return"), wr, PropFlags::HIDDEN);
    let wsi = PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap());
    let wsf = cx.new_native_fn("[Symbol.iterator]", 0, iter_self, JSValue::Undefined);
    cx.define_value(realm.wrap_iterator_proto, wsi, wsf, PropFlags { writable: true, enumerable: false, configurable: true });
    Ok(())
}

/// Allocate a helper object of `kind` on %IteratorHelperPrototype%. `rx` is
/// the DIRECT receiver (spec GetIteratorDirect), `next` its captured `next`
/// method — fetched ONCE, so swapping `rx.next` mid-iteration does not
/// redirect the helper (get-next-method-only-once).
fn wrap_iter(cx: &mut Context, rx: JSValue, kind: &'static str, fnarg: JSValue) -> JsResult<JSValue> {
    // `next` is fetched here (AFTER argument validation by callers — a bad
    // limit never touches `next`; a throwing getter propagates now —
    // get-next-method-throws). Callability is checked at STEP time (
    // this-non-callable-next).
    let next = cx.get(rx.clone(), JSValue::from("next"))?;
    let p = cx.realm().iterator_helper_proto;
    let h = cx.heap.alloc(ObjectData::Ordinary {
        shape: Shape::new(ObjKind::Ordinary, Atom::from("Iterator Helper")),
        proto: Some(p),
        props: PropMap::new(),
    });
    hprop(cx, h, "$inner", rx);
    hprop(cx, h, "$next", next);
    hprop(cx, h, "$kind", JSValue::from(kind));
    hprop(cx, h, "$fn", fnarg);
    hprop(cx, h, "$idx", JSValue::from(0.0));
    hprop(cx, h, "$buf", JSValue::Undefined);
    hprop(cx, h, "$n", JSValue::number(f64::NAN));
    hprop(cx, h, "$partial", JSValue::Undefined);
    hprop(cx, h, "$done", JSValue::Bool(false));
    hprop(cx, h, "$exec", JSValue::Bool(false));
    Ok(JSValue::Object(h))
}

/// `return()`: close the inner exactly once, report done (spec helper return).
fn helper_return(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let th = cx.to_object(this)?;
    if Context::to_boolean(read_hidden(cx, th, "$exec")) {
        return Err(JsError::type_err("cannot invoke a running iterator"));
    }
    if Context::to_boolean(read_hidden(cx, th, "$done")) {
        return Ok(iterator_result(cx, true, JSValue::Undefined));
    }
    let kz = match read_hidden(cx, th, "$kind") {
        JSValue::Str(s) => s.as_ref().to_string(),
        _ => String::new(),
    };
    if kz == "zip" || kz == "zipKeyed" {
        // GeneratorResumeAbrupt on the zip closure. NEVER STARTED: the
        // abrupt entry completes the generator BEFORE closing — nested
        // next/return see done, no TypeError. STARTED (suspended-yield):
        // state is "executing" while closing — nested next/return throw a
        // TypeError (GeneratorValidate).
        let started = match read_hidden(cx, th, "$started") {
            JSValue::Bool(b) => b,
            _ => false,
        };
        if !started {
            hprop(cx, th, "$done", JSValue::Bool(true));
        } else {
            hprop(cx, th, "$exec", JSValue::Bool(true));
        }
        let open = zip_open_recs(cx, th);
        let cnt = match read_hidden(cx, th, "$recs").as_object().and_then(|o| cx.heap.get(o)) {
            Some(ObjectData::Array { data, .. }) => data.length as usize / 2,
            _ => 0,
        };
        for i in 0..cnt {
            zip_set_flag(cx, th, "$open", i, false);
        }
        let r = close_all(cx, &open, None);
        hprop(cx, th, "$exec", JSValue::Bool(false));
        hprop(cx, th, "$done", JSValue::Bool(true));
        r?;
        return Ok(iterator_result(cx, true, JSValue::Undefined));
    }
    let inner = read_hidden(cx, th, "$inner");
    hprop(cx, th, "$done", JSValue::Bool(true));
    hprop(cx, th, "$inner", JSValue::Undefined);
    if kind_is_concat(cx, th) {
        // concat: close the CURRENT source, then the remaining UNOPENED
        // sources too? spec concat return closes only the live source
        if !inner.is_undefined() {
            close_it_r(cx, inner)?;
        }
        return Ok(iterator_result(cx, true, JSValue::Undefined));
    }
    if !inner.is_undefined() {
        // normal completion → IteratorClose surfaces `return` failures
        close_it_r(cx, inner)?;
    }
    Ok(iterator_result(cx, true, JSValue::Undefined))
}

/// `IteratorStepValue` on the DIRECT receiver (spec helper consumer): call
/// `next` with `rx` as receiver, ToObject the step, read done — `value`
/// read lazily (`want_value=false` for drop, spec bug1916).
fn step_rx(cx: &mut Context, rx: JSValue, next: &JSValue, want_value: bool) -> JsResult<(bool, JSValue)> {
    let so = cx.call(next.clone(), rx.clone(), &[])?;
    let so = cx.to_object(so)?;
    let done = Context::to_boolean(cx.get(JSValue::Object(so), JSValue::from("done"))?);
    if done || !want_value {
        return Ok((done, JSValue::Undefined));
    }
    let v = cx.get(JSValue::Object(so), JSValue::from("value"))?;
    Ok((done, v))
}

fn kind_is_concat(cx: &Context, th: JSObject) -> bool {
    matches!(read_hidden(cx, th, "$kind"), JSValue::Str(s) if &*s == "concat")
}

/// Sticky-done bookkeeping around the helper step machine (ng parity): a
/// completed helper answers `{done:true}` forever; an abrupt completion
/// (step throw, callback throw) completes it too; only the CONSUMER
/// (`return`) closes the underlying. Reentry is a TypeError.
fn helper_next(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let th = cx.to_object(this)?;
    if Context::to_boolean(read_hidden(cx, th, "$done")) {
        return Ok(iterator_result(cx, true, JSValue::Undefined));
    }
    if Context::to_boolean(read_hidden(cx, th, "$exec")) {
        return Err(JsError::type_err("cannot invoke a running iterator"));
    }
    hprop(cx, th, "$exec", JSValue::Bool(true));
    let r = helper_next_impl(cx, JSValue::Object(th), args, f);
    hprop(cx, th, "$exec", JSValue::Bool(false));
    match &r {
        // the yielded/returned step object's own `done` decides stickiness
        Ok(step) => {
            let d = match step.as_object().and_then(|o| cx.heap.own_prop(o, &hkey("done"))) {
                Some(Prop::Data { value, .. }) => Context::to_boolean(value.clone()),
                _ => true,
            };
            if d {
                hprop(cx, th, "$done", JSValue::Bool(true));
            }
        }
        Err(_) => hprop(cx, th, "$done", JSValue::Bool(true)),
    }
    r
}

fn helper_next_impl(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let th = cx.to_object(this)?;
    let kind0 = match read_hidden(cx, th, "$kind") {
        JSValue::Str(s) => s.as_ref().to_string(),
        _ => "map".into(),
    };
    // zip/zipKeyed carry their own record arrays, no $inner at all
    if kind0 == "zip" || kind0 == "zipKeyed" {
        return zip_step(cx, th, kind0 == "zipKeyed");
    }
    // concat owns its inner binding: an unopened helper is NOT done
    let inner = read_hidden(cx, th, "$inner");
    if inner.is_undefined() && kind0 != "concat" {
        return Ok(iterator_result(cx, true, JSValue::Undefined));
    }
    let rx = inner.clone();
    // `next` is fetched LAZILY at first step (arguments validated at create
    // time happen BEFORE this — argument-validation-failure-closes-*) and
    // cached: fetched exactly once per helper (get-next-method-only-once)
    // fetch `next` once at first step, cache it (get-next-method-only-once;
    // a non-callable `next` → TypeError here, this-non-callable-next).
    // concat binds `next` per-source inside its own arm — skip the fetch.
    let next = read_hidden(cx, th, "$next");
    if kind0 != "concat" {
        match next.as_object() {
            Some(o) if cx.is_callable(o) => {}
            _ => return Err(JsError::type_err("iterator.next is not a function")),
        }
    }
    let kind = match read_hidden(cx, th, "$kind") {
        JSValue::Str(s) => s.as_ref().to_string(),
        _ => "map".into(),
    };
    let f = read_hidden(cx, th, "$fn");
    let idx = cx.to_number(read_hidden(cx, th, "$idx"))?;
    match kind.as_str() {
        "chunks" | "windows" => {
            let windows = kind == "windows";
            let n = cx.to_number(read_hidden(cx, th, "$n"))? as usize;
            let mut buf: Vec<JSValue> = match read_hidden(cx, th, "$buf") {
                JSValue::Object(bo) => drain_buf(cx, bo),
                _ => Vec::new(),
            };
            loop {
                let (done, v) = step_rx(cx, rx.clone(), &next, true)?;
                if done {
                    // underlying done: flush leftover buffer per undersized
                    // mode, then stop (exhaustion never closes with a flush
                    // already yielded)
                    hprop(cx, th, "$inner", JSValue::Undefined);
                    hprop(cx, th, "$buf", JSValue::Undefined);
                    // ng flushes leftover chunks too (chunks/this-plain-iterator)
                    let partial_ok = (!windows
                        || matches!(read_hidden(cx, th, "$partial"), JSValue::Str(s) if s.as_ref() == "allow-partial"))
                        && !buf.is_empty();
                    if !partial_ok || buf.is_empty() {
                        return Ok(iterator_result(cx, true, JSValue::Undefined));
                    }
                    let tail = cx.new_array_of(buf);
                    return Ok(iterator_result(cx, false, tail));
                }
                if windows && buf.len() == n {
                    buf.remove(0); // slide the window
                }
                buf.push(v);
                if buf.len() == n {
                    let out = buf.clone();
                    if windows {
                        // the window stays live: it slides on the next step
                        let keep = cx.new_array_of(buf.clone());
                        hprop(cx, th, "$buf", keep);
                    } else {
                        buf.clear();
                        hprop(cx, th, "$buf", JSValue::Undefined);
                    }
                    let yv = cx.new_array_of(out);
                    return Ok(iterator_result(cx, false, yv));
                }
            }
        }
        "take" => {
            let n = cx.to_number(read_hidden(cx, th, "$n"))?;
            if idx >= n {
                // limit spent: IteratorClose(rx, normal) — close failure
                // propagates (exhaustion-calls-return)
                close_it_r(cx, inner)?;
                return Ok(iterator_result(cx, true, JSValue::Undefined));
            }
            let (done, v) = step_rx(cx, rx.clone(), &next, true)?;
            if done {
                return Ok(iterator_result(cx, true, JSValue::Undefined));
            }
            hprop(cx, th, "$idx", JSValue::from(idx + 1.0));
            Ok(iterator_result(cx, false, v))
        }
        "drop" => {
            let mut n = cx.to_number(read_hidden(cx, th, "$n"))?;
            while n > 0.0 {
                // dropped steps consumed via done-check ONLY — spec says the
                // `value` getter must not fire for dropped steps (bug1916)
                let (done, _) = step_rx(cx, rx.clone(), &next, false)?;
                if done {
                    return Ok(iterator_result(cx, true, JSValue::Undefined));
                }
                n -= 1.0;
                hprop(cx, th, "$n", JSValue::from(n));
            }
            let (done, v) = step_rx(cx, rx.clone(), &next, true)?;
            if done {
                return Ok(iterator_result(cx, true, JSValue::Undefined));
            }
            Ok(iterator_result(cx, false, v))
        }
        "filter" => loop {
            let (done, v) = step_rx(cx, rx.clone(), &next, true)?;
            if done {
                return Ok(iterator_result(cx, true, JSValue::Undefined));
            }
            hprop(cx, th, "$idx", JSValue::from(idx + 1.0));
            // callback throw closes the underlying (ng `fail:`)
            let sel = match cx.call(f.clone(), JSValue::Undefined, &[v.clone(), JSValue::from(idx)]) {
                Ok(s) => s,
                Err(e) => {
                    close_it(cx, inner);
                    return Err(e);
                }
            };
            if Context::to_boolean(sel) {
                return Ok(iterator_result(cx, false, v));
            }
        },
        "takeWhile" => {
            let (done, v) = step_rx(cx, rx.clone(), &next, true)?;
            if done {
                return Ok(iterator_result(cx, true, JSValue::Undefined));
            }
            let sel = match cx.call(f.clone(), JSValue::Undefined, &[v.clone(), JSValue::from(idx)]) {
                Ok(s) => s,
                Err(e) => {
                    close_it(cx, inner);
                    return Err(e);
                }
            };
            if Context::to_boolean(sel) {
                hprop(cx, th, "$idx", JSValue::from(idx + 1.0));
                Ok(iterator_result(cx, false, v))
            } else {
                close_it_r(cx, inner)?;
                Ok(iterator_result(cx, true, JSValue::Undefined))
            }
        }
        "dropWhile" => loop {
            let (done, v) = step_rx(cx, rx.clone(), &next, true)?;
            if done {
                return Ok(iterator_result(cx, true, JSValue::Undefined));
            }
            let idx2 = cx.to_number(read_hidden(cx, th, "$idx"))?;
            hprop(cx, th, "$idx", JSValue::from(idx2 + 1.0));
            let sel = match cx.call(f.clone(), JSValue::Undefined, &[v.clone(), JSValue::from(idx2)]) {
                Ok(s) => s,
                Err(e) => {
                    close_it(cx, inner);
                    return Err(e);
                }
            };
            if Context::to_boolean(sel) {
                continue;
            }
            return Ok(iterator_result(cx, false, v));
        },
        "flatMap" => loop {
            let mut buf = read_hidden(cx, th, "$buf");
            if buf.is_undefined() {
                let (done, v) = step_rx(cx, rx.clone(), &next, true)?;
                if done {
                    return Ok(iterator_result(cx, true, JSValue::Undefined));
                }
                hprop(cx, th, "$idx", JSValue::from(idx + 1.0));
                let mapped = match cx.call(f.clone(), JSValue::Undefined, &[v, JSValue::from(idx)]) {
                    Ok(m) => m,
                    Err(e) => {
                        close_it(cx, inner);
                        return Err(e);
                    }
                };
                let itn = match cx.get_iterator(mapped) {
                    Ok(itn) => itn,
                    Err(e) => {
                        close_it(cx, inner);
                        return Err(e);
                    }
                };
                buf = JSValue::Object(itn);
                hprop(cx, th, "$buf", buf.clone());
            }
            match call_next_opt(cx, buf.clone()) {
                Ok(Some(v)) => return Ok(iterator_result(cx, false, v)),
                Ok(None) => {
                    // inner source done: close it, advance to the next item
                    close_it(cx, buf);
                    hprop(cx, th, "$buf", JSValue::Undefined);
                }
                Err(e) => {
                    hprop(cx, th, "$buf", JSValue::Undefined);
                    close_it(cx, inner);
                    return Err(e);
                }
            }
        },
        // concat: lazily open the iterable list; an empty/done source moves
        // to the next; step errors complete the helper WITHOUT closing the
        // current source (IteratorStepValue semantics)
        "concat" => loop {
            // state: $its validated arg list, $ci next source index,
            // $inner/$next the currently-open source iterator (opened via
            // its @@iterator at first step — sources may be plain iterables)
            let inner = read_hidden(cx, th, "$inner");
            let (inox, nx) = if inner.is_undefined() {
                let ci = cx.to_number(read_hidden(cx, th, "$ci"))?;
                let its = read_hidden(cx, th, "$its");
                let io = its.as_object().unwrap();
                let len = match cx.heap.get(io) {
                    Some(ObjectData::Array { data, .. }) => data.length as usize,
                    _ => 0,
                };
                if ci as usize >= len {
                    return Ok(iterator_result(cx, true, JSValue::Undefined));
                }
                let srcs = read_hidden(cx, th, "$src");
                let so = srcs.as_object().unwrap();
                let src = cx.get(JSValue::Object(so), JSValue::Str(JsStr::new(std::rc::Rc::from((ci as usize).to_string()))))?;
                let m = cx.get(JSValue::Object(io), JSValue::Str(JsStr::new(std::rc::Rc::from((ci as usize).to_string()))))?;
                hprop(cx, th, "$ci", JSValue::from(ci + 1.0));
                let opened = cx.call(m, src.clone(), &[]);
                let ino = match opened {
                    Ok(it) => match cx.to_object(it) {
                        Ok(ino) => JSValue::Object(ino),
                        Err(e) => return Err(e),
                    },
                    // abrupt open completes the helper; already-open sources
                    // stay open (step-failure is close-free)
                    Err(e) => return Err(e),
                };
                let nx = cx.get(ino.clone(), JSValue::from("next"))?;
                match nx.as_object() {
                    Some(o) if cx.is_callable(o) => {}
                    _ => {
                        hprop(cx, th, "$inner", ino.clone());
                        return Err(JsError::type_err("iterator.next is not a function"));
                    }
                }
                hprop(cx, th, "$inner", ino.clone());
                hprop(cx, th, "$next", nx.clone());
                (ino, nx)
            } else {
                let nx = read_hidden(cx, th, "$next");
                match nx.as_object() {
                    Some(o) if cx.is_callable(o) => {}
                    _ => return Err(JsError::type_err("iterator.next is not a function")),
                }
                (inner, nx)
            };
            match step_rx(cx, inox.clone(), &nx, true) {
                Ok((true, _)) => {
                    // source exhausted: IteratorClose it, advance to the next
                    close_it(cx, inox.clone());
                    hprop(cx, th, "$inner", JSValue::Undefined);
                    hprop(cx, th, "$next", JSValue::Undefined);
                    continue;
                }
                Ok((false, v)) => return Ok(iterator_result(cx, false, v)),
                // abrupt step: helper completes, source NOT closed
                Err(e) => {
                    hprop(cx, th, "$inner", JSValue::Undefined);
                    hprop(cx, th, "$next", JSValue::Undefined);
                    return Err(e);
                }
            }
        },
        // "map" / "from"
        _ => {
            let (done, v) = step_rx(cx, rx.clone(), &next, true)?;
            if done {
                return Ok(iterator_result(cx, true, JSValue::Undefined));
            }
            hprop(cx, th, "$idx", JSValue::from(idx + 1.0));
            if cx.typeof_value(f.clone()) == "function" {
                let nv = cx.call(f, JSValue::Undefined, &[v, JSValue::from(idx)]);
                match nv {
                    Ok(nv) => return Ok(iterator_result(cx, false, nv)),
                    Err(e) => {
                        close_it(cx, inner);
                        return Err(e);
                    }
                }
            }
            Ok(iterator_result(cx, false, v))
        }
    }
}

/// Copy a `$bufkeep` window buffer back into a fresh Vec (windows mode
/// keeps the sliding window live between steps in dense-array form).
fn drain_buf(cx: &mut Context, bo: JSObject) -> Vec<JSValue> {
    match cx.heap.get(bo) {
        Some(ObjectData::Array { data, .. }) => data.elems.clone(),
        _ => Vec::new(),
    }
}

fn from_iterable(cx: &mut Context, src: JSValue) -> JsResult<JSObject> {
    if let Some(o) = src.as_object() {
        let m = cx.get(src.clone(), cx.realm().wks.iterator.clone())?;
        if cx.typeof_value(m.clone()) == "function" {
            let it = cx.call(m, src.clone(), &[])?;
            return cx.to_object(it);
        }
        let nx = cx.get(JSValue::Object(o), JSValue::from("next"))?;
        if cx.typeof_value(nx) == "function" {
            return Ok(o);
        }
    }
    Err(JsError::type_err("value is not iterable"))
}

// ————————————————————————————— prototype helper methods ————————————————————

/// check_iterator without touching `next` (helper CREATORS: validation
/// first, `next` fetched lazily at first step by the machine)
fn direct_recv_lazy(cx: &mut Context, this: JSValue) -> JsResult<JSValue> {
    let JSValue::Object(rx) = this else {
        return Err(JsError::type_err("iterator is not an object"));
    };
    Ok(JSValue::Object(rx))
}

/// Validate `this` for an %Iterator.prototype% helper (spec `check_iterator`:
/// any object passes) and capture its `next` ONCE (GetIteratorDirect: the
/// receiver itself is stepped, never re-dispatched through `@@iterator`;
/// swapping `rx.next` mid-iteration does not redirect the helper).
fn direct_recv(cx: &mut Context, this: JSValue) -> JsResult<(JSValue, JSValue)> {
    // spec step 2: a NON-object `this` is a TypeError outright — boxed
    // primitives would consult Number.prototype.next through the chain
    // (this-non-object)
    let JSValue::Object(rx) = this else {
        return Err(JsError::type_err("iterator is not an object"));
    };
    let rxv = JSValue::Object(rx);
    let next = cx.get(rxv.clone(), JSValue::from("next"))?;
    match next.as_object() {
        Some(o) if cx.is_callable(o) => {}
        _ => return Err(JsError::type_err("iterator.next is not a function")),
    }
    Ok((rxv, next))
}

/// Steps left in a one-shot loop over the receiver: pull a step, read done,
/// optionally read value. `None` marks exhaustion.
fn next_opt(cx: &mut Context, rx: JSValue, next: &JSValue) -> JsResult<Option<JSValue>> {
    let (done, v) = step_rx(cx, rx, next, true)?;
    if done {
        Ok(None)
    } else {
        Ok(Some(v))
    }
}

fn m_map(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let fnarg = args.first().cloned().unwrap_or(JSValue::Undefined);
    let rx = direct_recv_lazy(cx, this)?;
    match fnarg.as_object() {
        Some(o) if cx.is_callable(o) => {}
        // argument validation failure closes the receiver (IfAbruptCloseIterator)
        _ => {
            close_it(cx, rx);
            return Err(JsError::type_err("callback is not a function"));
        }
    }
    wrap_iter(cx, rx, "map", fnarg)
}

fn m_filter(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let fnarg = args.first().cloned().unwrap_or(JSValue::Undefined);
    let rx = direct_recv_lazy(cx, this)?;
    match fnarg.as_object() {
        Some(o) if cx.is_callable(o) => {}
        // argument validation failure closes the receiver (IfAbruptCloseIterator)
        _ => {
            close_it(cx, rx);
            return Err(JsError::type_err("callback is not a function"));
        }
    }
    wrap_iter(cx, rx, "filter", fnarg)
}

/// ng parity: ToNumber limit; NaN/negative/> MAX_SAFE_INTEGER → RangeError.
fn limit_arg(cx: &mut Context, v: Option<JSValue>) -> JsResult<f64> {
    let n = cx.to_number(v.unwrap_or(JSValue::Undefined))?;
    if n.is_nan() || n < 0.0 || (n.is_finite() && n > 9007199254740991.0) {
        return Err(JsError::range_err("Invalid count value"));
    }
    Ok(if n.is_infinite() { f64::MAX } else { n })
}

fn m_take(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let rx = direct_recv_lazy(cx, this)?;
    let n = match limit_arg(cx, args.first().cloned()) {
        Ok(n) => n,
        Err(e) => {
            close_it(cx, rx);
            return Err(e);
        }
    };
    let h = wrap_iter(cx, rx, "take", JSValue::Undefined)?;
    let ho = h.as_object().unwrap();
    hprop(cx, ho, "$n", JSValue::from(n));
    Ok(h)
}

fn m_drop(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let rx = direct_recv_lazy(cx, this)?;
    let n = match limit_arg(cx, args.first().cloned()) {
        Ok(n) => n,
        Err(e) => {
            close_it(cx, rx);
            return Err(e);
        }
    };
    let h = wrap_iter(cx, rx, "drop", JSValue::Undefined)?;
    let ho = h.as_object().unwrap();
    // $idx counts consumed; drop yields everything after $n consumed
    hprop(cx, ho, "$n", JSValue::from(n));
    hprop(cx, ho, "$idx", JSValue::from(0.0));
    Ok(h)
}

/// `chunks(chunkSize)` / `windows(windowSize [, undersized])` — no coercion:
/// the size must ALREADY be an integral Number in [1, 2^32-1]; the
/// undersized option must be the string "allow-partial" or "only-full".
fn m_chunks(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // check_iterator FIRST, then argument validation — a bad chunkSize
    // closes the receiver, `next` is never touched (argument-validation-*)
    let rx = direct_recv_lazy(cx, this)?;
    let n = match size_arg(cx, args.first().cloned(), "chunkSize") {
        Ok(n) => n,
        Err(e) => {
            close_it(cx, rx);
            return Err(e);
        }
    };
    let h = wrap_iter(cx, rx, "chunks", JSValue::Undefined)?;
    let ho = h.as_object().unwrap();
    hprop(cx, ho, "$n", JSValue::from(n));
    Ok(h)
}

fn m_windows(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let rx0 = direct_recv_lazy(cx, this)?;
    let n = match size_arg(cx, args.first().cloned(), "windowSize") {
        Ok(n) => n,
        Err(e) => {
            close_it(cx, rx0.clone());
            return Err(e);
        }
    };
    let partial = match args.get(1) {
        None | Some(JSValue::Undefined) => "only-full",
        Some(JSValue::Str(s)) => {
            if s.as_ref() == "allow-partial" {
                "allow-partial"
            } else if s.as_ref() == "only-full" {
                "only-full"
            } else {
                close_it(cx, rx0);
                return Err(JsError::type_err("bad undersized option"));
            }
        }
        Some(_) => {
            close_it(cx, rx0);
            return Err(JsError::type_err("bad undersized option"));
        }
    };
    let h = wrap_iter(cx, rx0, "windows", JSValue::Undefined)?;
    let ho = h.as_object().unwrap();
    hprop(cx, ho, "$n", JSValue::from(n));
    hprop(cx, ho, "$partial", JSValue::from(partial));
    Ok(h)
}

fn size_arg(cx: &mut Context, v: Option<JSValue>, name: &str) -> JsResult<f64> {
    let n = match v {
        Some(JSValue::Number(n)) => n,
        _ => return Err(JsError::type_err(&format!("{name} is not an integral number"))),
    };
    if !n.is_finite() || n.trunc() != n {
        return Err(JsError::type_err(&format!("{name} is not an integral number")));
    }
    if n < 1.0 || n > u32::MAX as f64 {
        return Err(JsError::range_err(&format!("{name} out of range")));
    }
    Ok(n)
}

/// `includes(searchElement [, skippedElements])` — the NEW spec form:
/// skippedElements is NOT coerced (must be an integral Number / ±Infinity,
/// else TypeError + close); SameValueZero match closes the iterator.
fn m_includes(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let rx = check_cons_rx(cx, this)?;
    let to_skip: f64 = match args.get(1) {
        None | Some(JSValue::Undefined) => 0.0,
        Some(JSValue::Number(n)) => {
            if n.is_nan() || (n.is_finite() && n.trunc() != *n) {
                close_it(cx, rx);
                return Err(JsError::type_err("not an integral number"));
            }
            if *n < 0.0 || (n.is_finite() && *n > 9007199254740991.0) {
                close_it(cx, rx);
                return Err(JsError::range_err("must be positive"));
            }
            if n.is_infinite() {
                f64::MAX
            } else {
                *n
            }
        }
        Some(_) => {
            close_it(cx, rx);
            return Err(JsError::type_err("not a number"));
        }
    };
    let target = args.first().cloned().unwrap_or(JSValue::Undefined);
    // GetIteratorDirect AFTER validation; fetch failure propagates unclosed
    let next = match cx.get(rx.clone(), JSValue::from("next")) {
        Ok(n) => n,
        Err(e) => return Err(e),
    };
    match next.as_object() {
        Some(o) if cx.is_callable(o) => {}
        _ => {
            close_it(cx, rx);
            return Err(JsError::type_err("iterator.next is not a function"));
        }
    }
    let mut skipped: f64 = 0.0;
    loop {
        match next_opt(cx, rx.clone(), &next) {
            Ok(None) => return Ok(JSValue::FALSE),
            Err(e) => return Err(e),
            Ok(Some(v)) => {
                if skipped < to_skip {
                    skipped += 1.0;
                } else if v.same_value_zero(&target) {
                    // early hit: IteratorClose NORMAL propagates close errors
                    close_it_r(cx, rx)?;
                    return Ok(JSValue::TRUE);
                }
            }
        }
    }
}

/// `join(separator?)`: default ",", nullish elements contribute the empty
/// string, everything else ToString.
fn m_join(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let rx = check_cons_rx(cx, this)?;
    let sep = match args.first() {
        None | Some(JSValue::Undefined) => ",".to_string(),
        Some(v) => match cx.to_string(v.clone()) {
            Ok(s) => s.as_ref().to_string(),
            Err(e) => {
                close_it(cx, rx);
                return Err(e);
            }
        },
    };
    // `next` fetched after separator coercion; fetch failure propagates unclosed
    let next = cx.get(rx.clone(), JSValue::from("next"))?;
    match next.as_object() {
        Some(o) if cx.is_callable(o) => {}
        _ => {
            close_it(cx, rx);
            return Err(JsError::type_err("iterator.next is not a function"));
        }
    }
    let mut out = String::new();
    let mut first = true;
    loop {
        match next_opt(cx, rx.clone(), &next) {
            Ok(None) => break,
            Err(e) => {
                return Err(e);
            }
            Ok(Some(v)) => {
                if !first {
                    out.push_str(&sep);
                }
                first = false;
                if !matches!(v, JSValue::Null | JSValue::Undefined) {
                    match cx.to_string(v) {
                        Ok(s) => out.push_str(s.as_ref()),
                        Err(e) => {
                            close_it(cx, rx);
                            return Err(e);
                        }
                    }
                }
            }
        }
    }
    Ok(JSValue::from(Rc::<str>::from(out.as_str())))
}

/// `Iterator.prototype[Symbol.dispose]`: forward to `return()` when present.
fn it_dispose(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let rx = cx.to_object(this)?;
    let rxv = JSValue::Object(rx);
    let ret = cx.get(rxv.clone(), JSValue::from("return"))?;
    if ret.is_undefined() {
        return Ok(JSValue::Undefined);
    }
    cx.call(ret, rxv, &[])
}

fn m_flat_map(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let fnarg = args.first().cloned().unwrap_or(JSValue::Undefined);
    let rx = direct_recv_lazy(cx, this)?;
    match fnarg.as_object() {
        Some(o) if cx.is_callable(o) => {}
        // argument validation failure closes the receiver (IfAbruptCloseIterator)
        _ => {
            close_it(cx, rx);
            return Err(JsError::type_err("callback is not a function"));
        }
    }
    wrap_iter(cx, rx, "flatMap", fnarg)
}

fn m_take_while(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let fnarg = args.first().cloned().unwrap_or(JSValue::Undefined);
    let rx = direct_recv_lazy(cx, this)?;
    match fnarg.as_object() {
        Some(o) if cx.is_callable(o) => {}
        // argument validation failure closes the receiver (IfAbruptCloseIterator)
        _ => {
            close_it(cx, rx);
            return Err(JsError::type_err("callback is not a function"));
        }
    }
    wrap_iter(cx, rx, "takeWhile", fnarg)
}

fn m_drop_while(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let fnarg = args.first().cloned().unwrap_or(JSValue::Undefined);
    let rx = direct_recv_lazy(cx, this)?;
    match fnarg.as_object() {
        Some(o) if cx.is_callable(o) => {}
        // argument validation failure closes the receiver (IfAbruptCloseIterator)
        _ => {
            close_it(cx, rx);
            return Err(JsError::type_err("callback is not a function"));
        }
    }
    wrap_iter(cx, rx, "dropWhile", fnarg)
}

fn m_for_each(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let rx = check_cons_rx(cx, this)?;
    let f = args.first().cloned().unwrap_or(JSValue::Undefined);
    let next = match validate_fn_then_next(cx, &rx, &f) {
        Ok(n) => n,
        Err(e) => {
            close_it(cx, rx);
            return Err(e);
        }
    };
    let mut i = 0.0f64;
    loop {
        match next_opt(cx, rx.clone(), &next) {
            Ok(Some(v)) => {
                if let Err(e) = cx.call(f.clone(), JSValue::Undefined, &[v, JSValue::from(i)]) {
                    // callback throw closes; original error wins over close
                    close_it(cx, rx);
                    return Err(e);
                }
                i += 1.0;
            }
            Ok(None) => return Ok(JSValue::Undefined),
            // abrupt step propagates as is (IteratorStepValue marks done)
            Err(e) => return Err(e),
        }
    }
}

fn m_reduce(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let rx = check_cons_rx(cx, this)?;
    let f = args.first().cloned().unwrap_or(JSValue::Undefined);
    let next = match validate_fn_then_next(cx, &rx, &f) {
        Ok(n) => n,
        Err(e) => {
            close_it(cx, rx);
            return Err(e);
        }
    };
    let mut acc = match args.get(1) {
        Some(a) => a.clone(),
        None => match next_opt(cx, rx.clone(), &next) {
            Ok(Some(v)) => v,
            // already-done iterator: IteratorStepValue marked it done,
            // no close (empty-iterator-not-closed-without-initial-value)
            Ok(None) => return Err(JsError::type_err("Reduce of empty iterator with no initial value")),
            Err(e) => return Err(e),
        },
    };
    let mut i = 0.0f64;
    loop {
        match next_opt(cx, rx.clone(), &next) {
            Ok(Some(v)) => {
                match cx.call(f.clone(), JSValue::Undefined, &[acc, v, JSValue::from(i)]) {
                    Ok(a) => {
                        acc = a;
                        i += 1.0;
                    }
                    Err(e) => {
                        close_it(cx, rx);
                        return Err(e);
                    }
                }
            }
            Ok(None) => return Ok(acc),
            Err(e) => return Err(e),
        }
    }
}

fn m_find(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let rx = check_cons_rx(cx, this)?;
    let f = args.first().cloned().unwrap_or(JSValue::Undefined);
    let next = match validate_fn_then_next(cx, &rx, &f) {
        Ok(n) => n,
        Err(e) => {
            close_it(cx, rx);
            return Err(e);
        }
    };
    let mut i = 0.0f64;
    loop {
        match next_opt(cx, rx.clone(), &next) {
            Ok(Some(v)) => match cx.call(f.clone(), JSValue::Undefined, &[v.clone(), JSValue::from(i)]) {
                Ok(s) if { let b = Context::to_boolean(s.clone()); b } => {
                    // early exit closes NORMAL — close error surfaces
                    close_it_r(cx, rx)?;
                    return Ok(v);
                }
                Ok(_) => i += 1.0,
                Err(e) => {
                    close_it(cx, rx);
                    return Err(e);
                }
            },
            Ok(None) => return Ok(JSValue::Undefined),
            Err(e) => return Err(e),
        }
    }
}

fn m_some(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let rx = check_cons_rx(cx, this)?;
    let f = args.first().cloned().unwrap_or(JSValue::Undefined);
    let next = match validate_fn_then_next(cx, &rx, &f) {
        Ok(n) => n,
        Err(e) => {
            close_it(cx, rx);
            return Err(e);
        }
    };
    let mut i = 0.0f64;
    loop {
        match next_opt(cx, rx.clone(), &next) {
            Ok(Some(v)) => match cx.call(f.clone(), JSValue::Undefined, &[v, JSValue::from(i)]) {
                Ok(s) if { let b = Context::to_boolean(s.clone()); b } => {
                    close_it_r(cx, rx)?;
                    return Ok(JSValue::Bool(true));
                }
                Ok(_) => i += 1.0,
                Err(e) => {
                    close_it(cx, rx);
                    return Err(e);
                }
            },
            Ok(None) => return Ok(JSValue::Bool(false)),
            Err(e) => return Err(e),
        }
    }
}

fn m_every(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let rx = check_cons_rx(cx, this)?;
    let f = args.first().cloned().unwrap_or(JSValue::Undefined);
    let next = match validate_fn_then_next(cx, &rx, &f) {
        Ok(n) => n,
        Err(e) => {
            close_it(cx, rx);
            return Err(e);
        }
    };
    let mut i = 0.0f64;
    loop {
        match next_opt(cx, rx.clone(), &next) {
            Ok(Some(v)) => match cx.call(f.clone(), JSValue::Undefined, &[v, JSValue::from(i)]) {
                Ok(s) if { let b = Context::to_boolean(s.clone()); !b } => {
                    close_it_r(cx, rx)?;
                    return Ok(JSValue::Bool(false));
                }
                Ok(_) => i += 1.0,
                Err(e) => {
                    close_it(cx, rx);
                    return Err(e);
                }
            },
            Ok(None) => return Ok(JSValue::Bool(true)),
            Err(e) => return Err(e),
        }
    }
}

fn m_to_array(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let rx = check_cons_rx(cx, this)?;
    let next = cx.get(rx.clone(), JSValue::from("next"))?;
    match next.as_object() {
        Some(o) if cx.is_callable(o) => {}
        _ => {
            close_it(cx, rx);
            return Err(JsError::type_err("iterator.next is not a function"));
        }
    }
    let mut out: Vec<JSValue> = Vec::new();
    loop {
        match next_opt(cx, rx.clone(), &next)? {
            Some(v) => out.push(v),
            None => break,
        }
    }
    Ok(cx.new_array_of(out))
}

/// `Iterator.from(iterable)` (spec/quickjs `js_iterator_from`). Observable
/// order matters (bug1693): `@@iterator` is fetched and called, then
/// `"next"` is fetched EAGERLY from the resulting iterator (a throwing or
/// counting `next` getter is observable even on the passthrough path), then
/// `instanceof %Iterator%` decides: iterate record in → returned unchanged;
/// otherwise a fresh wrap object caching the iterator AND the fetched
/// `next`, so stepping never re-consults the getter (bug1693 tallies
/// `nextGets === 1`).
fn it_from(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let src = args.first().cloned().unwrap_or(JSValue::Undefined);
    if !matches!(src, JSValue::Object(_) | JSValue::Str(_)) {
        return Err(JsError::type_err("Iterator.from called on non-object"));
    }
    let m = cx.get(src.clone(), cx.realm().wks.iterator.clone())?;
    let iter = if m.is_nullish() {
        src.clone()
    } else {
        let it = cx.call(m, src.clone(), &[])?;
        if !matches!(it, JSValue::Object(_)) {
            return Err(JsError::type_err("Result of the Symbol.iterator method is not an object"));
        }
        it
    };
    let io = match iter.as_object() {
        Some(o) => o,
        None => return Err(JsError::type_err("value is not an object")),
    };
    let next = cx.get(iter.clone(), JSValue::from("next"))?;
    if ordinary_is_iterator(cx, io) {
        return Ok(iter);
    }
    Ok(wrap_obj(cx, iter, next))
}

/// quickjs `JS_OrdinaryIsInstanceOf(iter, %Iterator%)`: plain prototype-chain
/// walk to `%IteratorPrototype%` (no `Symbol.hasInstance` indirection).
fn ordinary_is_iterator(cx: &Context, o: JSObject) -> bool {
    let target = cx.realm().iterator_proto;
    let mut cur = cx.heap.proto_of(o).flatten();
    while let Some(c) = cur {
        if c == target {
            return true;
        }
        cur = cx.heap.proto_of(c).flatten();
    }
    false
}

/// quickjs `JS_CLASS_ITERATOR_WRAP`: ordinary object on `%IteratorPrototype%`
/// holding the wrapped iterator and its cached `next`; `next()` calls the
/// cached method (the `next` getter already ran exactly once, at wrap time).
fn wrap_obj(cx: &mut Context, iter: JSValue, next: JSValue) -> JSValue {
    // instance -> %WrapForValidIteratorPrototype% -> %Iterator.prototype%
    let w = cx.heap.alloc(ObjectData::Ordinary {
        shape: Shape::new(ObjKind::Ordinary, Atom::from("Iterator Wrap")),
        proto: Some(cx.realm().wrap_iterator_proto),
        props: PropMap::new(),
    });
    hprop(cx, w, "$witer", iter);
    hprop(cx, w, "$wnext", next);
    let nf = cx.new_native_fn("next", 0, wrap_next, JSValue::Undefined);
    cx.define_value(w, hkey("next"), nf, PropFlags::HIDDEN);
    let rf = cx.new_native_fn("return", 0, wrap_return, JSValue::Undefined);
    cx.define_value(w, hkey("return"), rf, PropFlags::HIDDEN);
    JSValue::Object(w)
}

fn wrap_next(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let th = cx.to_object(this)?;
    let iter = read_hidden(cx, th, "$witer");
    let next = read_hidden(cx, th, "$wnext");
    let step = cx.call(next, iter, args)?;
    let so = cx.to_object(step)?;
    Ok(JSValue::Object(so))
}

/// wrap `return()`: forward to the wrapped iterator's `return` when present,
/// report done otherwise (quickjs `js_iterator_wrap_next`, magic RETURN).
fn wrap_return(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let th = cx.to_object(this)?;
    let iter = read_hidden(cx, th, "$witer");
    let m = cx.get(iter.clone(), JSValue::from("return"))?;
    if m.is_nullish() {
        return Ok(iterator_result(cx, true, JSValue::Undefined));
    }
    let r = cx.call(m, iter, args)?;
    let ro = cx.to_object(r)?;
    Ok(JSValue::Object(ro))
}

fn it_concat(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // spec/Iterator.concat: arguments are validated EAGERLY IN ORDER (each
    // must be an Object with a callable @@iterator — step 2.a/2.b); the
    // sources are opened lazily on first step. The result is an ordinary
    // Iterator HELPER (shared proto identity) whose step machine dispatches
    // on kind "concat".
    // @@iterator fetched (exactly once) and callable-checked HERE; the step
    // machine CALLS the cached method when it opens each source
    // (get-iterator-method-only-once)
    let mut methods: Vec<JSValue> = Vec::with_capacity(args.len());
    for (i, a) in args.iter().enumerate() {
        if !a.is_object() {
            return Err(JsError::type_err(&format!("iterator.concat argument {i} is not an object")));
        }
        let m = cx.get(a.clone(), cx.realm().wks.iterator.clone())?;
        match m.as_object() {
            Some(o) if cx.is_callable(o) => methods.push(m),
            _ => return Err(JsError::type_err("argument is not iterable")),
        }
    }
    let p = cx.realm().iterator_helper_proto;
    let w = cx.heap.alloc(ObjectData::Ordinary {
        shape: Shape::new(ObjKind::Ordinary, Atom::from("Iterator Helper")),
        proto: Some(p),
        props: PropMap::new(),
    });
    let arr = cx.new_array_of(methods);
    let srcs = cx.new_array_of(args.to_vec());
    hprop(cx, w, "$its", arr);
    hprop(cx, w, "$src", srcs);
    hprop(cx, w, "$kind", JSValue::from("concat"));
    hprop(cx, w, "$ci", JSValue::from(0.0));
    hprop(cx, w, "$inner", JSValue::Undefined);
    hprop(cx, w, "$done", JSValue::Bool(false));
    hprop(cx, w, "$exec", JSValue::Bool(false));
    Ok(JSValue::Object(w))
}

// ——————————————————————————————————————————————— zip / zipKeyed ——————————————————

/// `GetIteratorFlattenable(v, ~reject-primitives~)` returning the full
/// iterator record (iterator + its `next` method, fetched exactly once).
fn gef_record(cx: &mut Context, v: JSValue) -> JsResult<(JSValue, JSValue)> {
    match v {
        JSValue::Object(_) => {
            let m = cx.get(v.clone(), cx.realm().wks.iterator.clone())?;
            if cx.typeof_value(m.clone()) == "function" {
                let it = cx.call(m, v.clone(), &[])?;
                let io = cx.to_object(it)?;
                let iv = JSValue::Object(io);
                let nx = cx.get(iv.clone(), JSValue::from("next"))?;
                Ok((iv, nx))
            } else {
                let nx = cx.get(v.clone(), JSValue::from("next"))?;
                Ok((v, nx))
            }
        }
        _ => Err(JsError::type_err("value is not an object")),
    }
}

/// `IteratorCloseAll(records, completion)`: REVERSE order; the first close
/// error turns the completion into a throw completion — every LATER iterator
/// still gets `return()` called, but any further error is swallowed (spec
/// IteratorClose steps 3-5: GetMethod + Call happen even when the completion
/// is already abrupt). With a normal completion the first close error
/// PROPAGATES.
fn close_all(cx: &mut Context, recs: &[(JSValue, JSValue)], pending: Option<JsError>) -> JsResult<()> {
    let mut err = pending;
    for (it, _) in recs.iter().rev() {
        match cx.get(it.clone(), JSValue::from("return")) {
            Ok(ret) => {
                if ret.is_nullish() {
                    continue;
                }
                let called = cx.call(ret, it.clone(), &[]);
                if err.is_none() {
                    match called {
                        Err(e) => err = Some(e),
                        Ok(v) if !v.is_object() => {
                            err = Some(JsError::type_err("Iterator return() returned non-object"))
                        }
                        Ok(_) => {}
                    }
                }
            }
            Err(e) => {
                // GetMethod abrupt (throwing `return` getter): consumed as
                // the completion only when none is pending yet
                if err.is_none() {
                    err = Some(e);
                }
            }
        }
    }
    match err {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Common option prologue of `Iterator.zip`/`zipKeyed` (spec steps 1-8):
/// iterables object check, GetOptionsObject, mode validation, and (longest
/// only) the padding option retrieval + object check.
fn zip_options(cx: &mut Context, args: &[JSValue]) -> JsResult<(JSValue, String, JSValue)> {
    let iterables = args.first().cloned().unwrap_or(JSValue::Undefined);
    if !iterables.is_object() {
        return Err(JsError::type_err("iterables is not an object"));
    }
    let options = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    let opts = match options {
        JSValue::Undefined => cx.new_plain().as_object().unwrap(),
        JSValue::Object(o) => o,
        _ => return Err(JsError::type_err("options is not an object")),
    };
    let mode = cx.get(JSValue::Object(opts), JSValue::from("mode"))?;
    let mode = match &mode {
        JSValue::Undefined => "shortest".to_string(),
        JSValue::Str(s)
            if s.as_ref() == "shortest" || s.as_ref() == "longest" || s.as_ref() == "strict" =>
        {
            s.as_ref().to_string()
        }
        _ => return Err(JsError::type_err("invalid zip mode")),
    };
    let mut padding_opt = JSValue::Undefined;
    if mode == "longest" {
        padding_opt = cx.get(JSValue::Object(opts), JSValue::from("padding"))?;
        if !padding_opt.is_undefined() && !padding_opt.is_object() {
            return Err(JsError::type_err("padding is not an object"));
        }
    }
    Ok((iterables, mode, padding_opt))
}

/// Allocate the zip helper (proto %IteratorHelperPrototype%; spec creates it
/// via CreateIteratorFromClosure, so next/return are fresh per instance):
/// interleaved records ($recs [it,next,…]), padding $pad, $mode, optional
/// $keys, and the open/spent masks.
fn zip_alloc(cx: &mut Context, mode: &str, recs: &[(JSValue, JSValue)], pad: Vec<JSValue>, keys: Option<Vec<JSValue>>, keyed: bool) -> JSValue {
    let _ = keyed;
    let p = cx.realm().iterator_helper_proto;
    let w = cx.heap.alloc(ObjectData::Ordinary {
        shape: Shape::new(ObjKind::Ordinary, Atom::from("Iterator Helper")),
        proto: Some(p),
        props: PropMap::new(),
    });
    let mut flat: Vec<JSValue> = Vec::with_capacity(recs.len() * 2);
    for (a, b) in recs {
        flat.push(a.clone());
        flat.push(b.clone());
    }
    let flatv = cx.new_array_of(flat);
    let padv = cx.new_array_of(pad);
    let openv = cx.new_array_of(vec![JSValue::Bool(true); recs.len()]);
    let spentv = cx.new_array_of(vec![JSValue::Bool(false); recs.len()]);
    hprop(cx, w, "$recs", flatv);
    hprop(cx, w, "$pad", padv);
    hprop(cx, w, "$open", openv);
    hprop(cx, w, "$spent", spentv);
    hprop(cx, w, "$mode", JSValue::from(mode));
    hprop(cx, w, "$kind", JSValue::from(if keyed { "zipKeyed" } else { "zip" }));
    hprop(cx, w, "$inner", JSValue::Undefined);
    if let Some(kv) = keys {
        let kvv = cx.new_array_of(kv);
        hprop(cx, w, "$keys", kvv);
    }
    hprop(cx, w, "$done", JSValue::Bool(false));
    hprop(cx, w, "$exec", JSValue::Bool(false));
    hprop(cx, w, "$started", JSValue::Bool(false));
    JSValue::Object(w)
}

/// `Iterator.zip(iterables [, options])` (Joint Iteration): ALL source
/// iterators plus the padding iterator open EAGERLY; the returned helper
/// steps them in lockstep per mode.
fn it_zip(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (iterables, mode, padding_opt) = zip_options(cx, args)?;
    // GetIterator(iterables, ~sync~): @@iterator required
    let m = cx.get(iterables.clone(), cx.realm().wks.iterator.clone())?;
    if cx.typeof_value(m.clone()) != "function" {
        return Err(JsError::type_err("iterables is not iterable"));
    }
    let ino = cx.call(m, iterables.clone(), &[])?;
    let ino = cx.to_object(ino)?;
    let inov = JSValue::Object(ino);
    let inext = cx.get(inov.clone(), JSValue::from("next"))?;
    let mut recs: Vec<(JSValue, JSValue)> = Vec::new();
    loop {
        match step_rx(cx, inov.clone(), &inext, true) {
            Err(e) => {
                // spec step 13.b: abrupt from the INPUT iterator's step
                // closes only the collected SOURCE records — inputIter is
                // not in `iters` yet (it is closed only by the flattenable
                // failure arm, «inputIter» ++ iters)
                return close_all_fail(cx, &recs, e);
            }
            Ok((true, _)) => break, // input done: never closed
            Ok((false, v)) => match gef_record(cx, v) {
                Ok(rec) => recs.push(rec),
                Err(e) => {
                    // list-concatenation of «inputIter» and iters, then
                    // REVERSE close: sources (reverse) first, inputIter last
                    let mut all: Vec<(JSValue, JSValue)> = Vec::with_capacity(recs.len() + 1);
                    all.push((inov.clone(), inext.clone()));
                    all.extend(recs);
                    return close_all_fail(cx, &all, e);
                }
            },
        }
    }
    // padding (longest only), eagerly consumed to a fixed iterCount list
    let n = recs.len();
    let mut pad: Vec<JSValue> = vec![JSValue::Undefined; n];
    if mode == "longest" && !padding_opt.is_undefined() {
        let pm = cx.get(padding_opt.clone(), cx.realm().wks.iterator.clone())?;
        if cx.typeof_value(pm.clone()) != "function" {
            return close_all_fail(cx, &recs, JsError::type_err("padding is not iterable"));
        }
        let pit = match cx.call(pm, padding_opt.clone(), &[]) {
            Ok(it) => match cx.to_object(it) {
                Ok(o) => JSValue::Object(o),
                Err(e) => return close_all_fail(cx, &recs, e),
            },
            Err(e) => return close_all_fail(cx, &recs, e),
        };
        let pnext = match cx.get(pit.clone(), JSValue::from("next")) {
            Ok(x) => x,
            Err(e) => return close_all_fail(cx, &recs, e),
        };
        let mut using = true;
        let mut idx = 0usize;
        while idx < n {
            if using {
                match step_rx(cx, pit.clone(), &pnext, true) {
                    Ok((true, _)) => using = false,
                    Ok((false, v)) => pad[idx] = v,
                    Err(e) => return close_all_fail(cx, &recs, e),
                }
            }
            idx += 1;
        }
        // exhausted early: remaining slots stay undefined; close padding
        // with a NORMAL completion — its error propagates AFTER the still
        // open iters are closed (completion turns throw, later close
        // errors swallowed)
        if using {
            if let Err(e) = close_it_r(cx, pit.clone()) {
                return close_all_fail(cx, &recs, e);
            }
        }
    }
    Ok(zip_alloc(cx, &mode, &recs, pad, None, false))
}

/// closeAll with a THROW completion (close errors swallowed), then surface
/// the original error (`close_all` guarantees it re-emerges).
fn close_all_fail(cx: &mut Context, recs: &[(JSValue, JSValue)], e: JsError) -> JsResult<JSValue> {
    match close_all(cx, recs, Some(e)) {
        Err(x) => Err(x),
        Ok(()) => Err(JsError::type_err("unreachable")),
    }
}

/// `Iterator.zipKeyed(iterables [, options])`: sources are the OWN
/// ENUMERABLE non-undefined properties of `iterables`, examined LIVE per
/// key ([[OwnPropertyKeys]] order); results are null-prototype objects.
fn it_zip_keyed(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (iterables, mode, padding_opt) = zip_options(cx, args)?;
    let io = iterables.as_object().unwrap();
    // raw [[OwnPropertyKeys]] (NO pre-filter — enumerability is observed
    // LIVE, per key, by the desc check below)
    let all = if crate::builtins::proxy::is_proxy(cx, io) {
        cx.own_keys_trap(io, false)?
    } else {
        cx.own_property_names(io)
    };
    let mut keys: Vec<JSValue> = Vec::new();
    let mut recs: Vec<(JSValue, JSValue)> = Vec::new();
    // snapshot key order; enumerability is re-observed LIVE per key (b's
    // getter may flip c off / d's may flip e on mid-loop)
    for k in all {
        let desc = match cx.get_own_descriptor(io, k.clone()) {
            Ok(d) => d,
            Err(e) => {
                let mut r: Vec<(JSValue, JSValue)> = Vec::new();
                r.extend(recs);
                return close_all_fail(cx, &r, e);
            }
        };
        if desc.is_undefined() {
            continue;
        }
        let en = Context::to_boolean(cx.get(desc.clone(), JSValue::from("enumerable"))?);
        if !en {
            continue;
        }
        let v = match cx.get(iterables.clone(), k.clone()) {
            Ok(v) => v,
            Err(e) => {
                let mut r: Vec<(JSValue, JSValue)> = Vec::new();
                r.extend(recs);
                return close_all_fail(cx, &r, e);
            }
        };
        if v.is_undefined() {
            continue;
        }
        match gef_record(cx, v) {
            Ok(rec) => {
                keys.push(k);
                recs.push(rec);
            }
            Err(e) => {
                return close_all_fail(cx, &recs, e);
            }
        }
    }
    let n = recs.len();
    let mut pad: Vec<JSValue> = vec![JSValue::Undefined; n];
    if mode == "longest" && !padding_opt.is_undefined() {
        for (i, k) in keys.iter().enumerate() {
            match cx.get(padding_opt.clone(), k.clone()) {
                Ok(v) => pad[i] = v,
                Err(e) => {
                    return close_all_fail(cx, &recs, e);
                }
            }
        }
    }
    Ok(zip_alloc(cx, &mode, &recs, pad, Some(keys), true))
}

/// Extract record `i` (iterator, next) from the interleaved `$recs`.
fn zip_rec(cx: &mut Context, th: JSObject, i: usize) -> Option<(JSValue, JSValue)> {
    let flat = read_hidden(cx, th, "$recs");
    let fo = flat.as_object()?;
    let elems = match cx.heap.get(fo) {
        Some(ObjectData::Array { data, .. }) => data.elems.clone(),
        _ => return None,
    };
    match (elems.get(i * 2), elems.get(i * 2 + 1)) {
        (Some(a), Some(b)) => Some((a.clone(), b.clone())),
        _ => None,
    }
}

fn zip_flag(cx: &mut Context, th: JSObject, slot: &str, i: usize) -> bool {
    let v = read_hidden(cx, th, slot);
    match v.as_object().and_then(|o| cx.heap.get(o)) {
        Some(ObjectData::Array { data, .. }) => data.elems.get(i).map_or(false, |x| Context::to_boolean(x.clone())),
        _ => false,
    }
}

fn zip_set_flag(cx: &mut Context, th: JSObject, slot: &str, i: usize, val: bool) {
    let v = read_hidden(cx, th, slot);
    if let Some(o) = v.as_object() {
        if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(o) {
            if let Some(e) = data.elems.get_mut(i) {
                *e = JSValue::Bool(val);
            }
        }
    }
}

/// openIters (ascending index): the records whose `return` still runs on
/// completion.
fn zip_open_recs(cx: &mut Context, th: JSObject) -> Vec<(JSValue, JSValue)> {
    let mut out = Vec::new();
    let cnt = match read_hidden(cx, th, "$recs").as_object().and_then(|o| cx.heap.get(o)) {
        Some(ObjectData::Array { data, .. }) => data.length as usize / 2,
        _ => 0,
    };
    for i in 0..cnt {
        if zip_flag(cx, th, "$open", i) {
            if let Some(r) = zip_rec(cx, th, i) {
                out.push(r);
            }
        }
    }
    out
}

fn zip_pad_slot(cx: &mut Context, th: JSObject, i: usize) -> JSValue {
    let pad = read_hidden(cx, th, "$pad");
    pad.as_object()
        .and_then(|o| cx.heap.get(o))
        .and_then(|od| match od {
            ObjectData::Array { data, .. } => data.elems.get(i).cloned(),
            _ => None,
        })
        .unwrap_or(JSValue::Undefined)
}

/// The `IteratorZip` closure body (spec): one full lockstep round per step.
fn zip_step(cx: &mut Context, th: JSObject, keyed: bool) -> JsResult<JSValue> {
    hprop(cx, th, "$started", JSValue::Bool(true));
    let mode = match read_hidden(cx, th, "$mode") {
        JSValue::Str(s) => s.as_ref().to_string(),
        _ => "shortest".into(),
    };
    let cnt = match read_hidden(cx, th, "$recs").as_object().and_then(|o| cx.heap.get(o)) {
        Some(ObjectData::Array { data, .. }) => data.length as usize / 2,
        _ => 0,
    };
    if cnt == 0 {
        return Ok(iterator_result(cx, true, JSValue::Undefined));
    }
    let mut results: Vec<JSValue> = Vec::with_capacity(cnt);
    for i in 0..cnt {
        if zip_flag(cx, th, "$spent", i) {
            results.push(zip_pad_slot(cx, th, i));
            continue;
        }
        let (it, nx) = match zip_rec(cx, th, i) {
            Some(r) => r,
            None => continue,
        };
        match step_rx(cx, it.clone(), &nx, true) {
            Err(e) => {
                // abrupt step: remove from openIters, closeAll (throw —
                // close errors swallowed, original wins)
                zip_set_flag(cx, th, "$open", i, false);
                let open = zip_open_recs(cx, th);
                return close_all_fail(cx, &open, e);
            }
            Ok((true, _)) => {
                zip_set_flag(cx, th, "$open", i, false);
                match mode.as_str() {
                    "shortest" => {
                        // closeAll(openIters, ReturnCompletion): normal —
                        // close errors propagate
                        let open = zip_open_recs(cx, th);
                        close_all(cx, &open, None)?;
                        return Ok(iterator_result(cx, true, JSValue::Undefined));
                    }
                    "strict" => {
                        if i != 0 {
                            let open = zip_open_recs(cx, th);
                            let te = JsError::type_err("strict mode: iterator lengths differ");
                            return close_all_fail(cx, &open, te);
                        }
                        // i == 0: verify every remaining source is done too
                        for k in 1..cnt {
                            let (kit, knx) = match zip_rec(cx, th, k) {
                                Some(r) => r,
                                None => continue,
                            };
                            match step_rx(cx, kit.clone(), &knx, false) {
                                Err(e) => {
                                    zip_set_flag(cx, th, "$open", k, false);
                                    let open = zip_open_recs(cx, th);
                                    return close_all_fail(cx, &open, e);
                                }
                                Ok((true, _)) => zip_set_flag(cx, th, "$open", k, false),
                                Ok((false, _)) => {
                                    let open = zip_open_recs(cx, th);
                                    let te = JsError::type_err("strict mode: iterator lengths differ");
                                    return close_all_fail(cx, &open, te);
                                }
                            }
                        }
                        return Ok(iterator_result(cx, true, JSValue::Undefined));
                    }
                    _ => {
                        // longest: still-open sources pad-substitute; all
                        // done → complete
                        if zip_open_recs(cx, th).is_empty() {
                            return Ok(iterator_result(cx, true, JSValue::Undefined));
                        }
                        zip_set_flag(cx, th, "$spent", i, true);
                        results.push(zip_pad_slot(cx, th, i));
                    }
                }
            }
            Ok((false, v)) => results.push(v),
        }
    }
    // finishResults: fresh array (zip) / null-proto keyed object (zipKeyed)
    let value = if keyed {
        let obj = cx.new_object(None);
        let oo = obj.as_object().unwrap();
        let keys = read_hidden(cx, th, "$keys");
        let kelems = keys.as_object().and_then(|o| cx.heap.get(o)).and_then(|od| match od {
            ObjectData::Array { data, .. } => Some(data.elems.clone()),
            _ => None,
        });
        if let Some(ks) = kelems {
            for (j, k) in ks.iter().enumerate() {
                let v = results.get(j).cloned().unwrap_or(JSValue::Undefined);
                let pk = match k {
                    JSValue::Str(s) => hkey(s.as_ref()),
                    JSValue::Symbol(sym) => PropKey::symbol(*sym),
                    _ => continue,
                };
                cx.define_value(oo, pk, v, PropFlags::DEFAULT);
            }
        }
        obj
    } else {
        cx.new_array_of(results)
    };
    Ok(iterator_result(cx, false, value))
}



/// SetterThatIgnoresPrototypeProperties-style setters for the two accessor
/// props on %Iterator.prototype% (spec ES2025): non-object receivers throw;
/// the intrinsic itself refuses redefinition; plain objects create an own
/// data property, honoring writability/extensibility failures.
fn ig_set(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let _ = f;
    let o = match this.as_object() {
        Some(o) => o,
        None => return Err(JsError::type_err("receiver is not an object")),
    };
    let tag = cx.fn_data(f);
    let it_proto = cx.realm().iterator_proto;
    let is_tag = matches!(&tag, JSValue::Str(s) if &**s == "tag");
    let key = if is_tag {
        PropKey::Symbol(cx.realm().wks.to_string_tag.as_symbol().unwrap())
    } else {
        hkey("constructor")
    };
    // intrinsic %Iterator.prototype% refuses redefinition of its accessors
    if o.idx == it_proto.idx {
        return Err(JsError::type_err("cannot redefine property on Iterator.prototype"));
    }
    if let Some(p) = cx.heap.own_prop(o, &key) {
        match p {
            Prop::Data { flags, .. } if !flags.writable => {
                return Err(JsError::type_err("property is not writable"));
            }
            Prop::Accessor { .. } => {
                return Err(JsError::type_err("cannot redefine property"));
            }
            _ => {}
        }
    } else {
        let sealed = cx.heap.get(o).map_or(true, |od| match od {
            ObjectData::Ordinary { shape, .. } => shape.sealed || shape.frozen,
            _ => false,
        });
        if sealed {
            return Err(JsError::type_err("object is not extensible"));
        }
    }
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    cx.define_value(o, key, v, PropFlags::DEFAULT);
    Ok(JSValue::Undefined)
}

fn ig_get(cx: &mut Context, _this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let tag = cx.fn_data(f);
    if matches!(&tag, JSValue::Str(s) if &**s == "tag") {
        Ok(JSValue::from("Iterator"))
    } else {
        Ok(cx.realm().ctors.get("Iterator").map(|o| JSValue::Object(*o)).unwrap_or(JSValue::Undefined))
    }
}

/// `Iterator` namespace + prototype helpers + global install.
pub fn install_iterator(cx: &mut Context, realm: &mut Realm) {
    let proto = realm.iterator_proto;
    // accessor toStringTag
    let tag_get = cx.new_native_fn("[Symbol.toStringTag]", 0, ig_get, JSValue::from("tag"));
    let tag_set = cx.new_native_fn("[Symbol.toStringTag]", 1, ig_set, JSValue::from("tag"));
    let tagk = PropKey::Symbol(realm.wks.to_string_tag.as_symbol().unwrap());
    cx.define_accessor(proto, tagk, tag_get, tag_set, PropFlags { writable: false, enumerable: false, configurable: true });
    // accessor constructor
    let ctor_get = cx.new_native_fn("get constructor", 0, ig_get, JSValue::from("ctor"));
    let ctor_set = cx.new_native_fn("set constructor", 1, ig_set, JSValue::from("ctor"));
    cx.define_accessor(proto, hkey("constructor"), ctor_get, ctor_set, PropFlags { writable: false, enumerable: false, configurable: true });

    // prototype helper chain
    for (name, len, f) in [
        ("map", 1, m_map as NativeFn),
        ("filter", 1, m_filter as NativeFn),
        ("take", 1, m_take as NativeFn),
        ("drop", 1, m_drop as NativeFn),
        ("flatMap", 1, m_flat_map as NativeFn),
        ("takeWhile", 1, m_take_while as NativeFn),
        ("dropWhile", 1, m_drop_while as NativeFn),
        ("chunks", 1, m_chunks as NativeFn),
        ("windows", 1, m_windows as NativeFn),
        ("forEach", 1, m_for_each as NativeFn),
        ("reduce", 1, m_reduce as NativeFn),
        ("find", 1, m_find as NativeFn),
        ("some", 1, m_some as NativeFn),
        ("every", 1, m_every as NativeFn),
        ("includes", 1, m_includes as NativeFn),
        ("join", 1, m_join as NativeFn),
        ("toArray", 0, m_to_array as NativeFn),
    ] {
        let nf = cx.new_native_fn(name, len, f, JSValue::Undefined);
        cx.define_value(proto, hkey(name), nf, PropFlags::HIDDEN);
    }
    // [Symbol.dispose]: forward to return() when present (explicit resource
    // management, `using` desugaring target)
    let dk = PropKey::symbol(realm.wks.dispose.as_symbol().unwrap());
    let disp = cx.new_native_fn("[Symbol.dispose]", 0, it_dispose, JSValue::Undefined);
    cx.define_value(proto, dk, disp, PropFlags::HIDDEN);
    // namespace object (callable ctor so `class extends Iterator` works)
    let ns_v = cx.new_native_ctor("Iterator", 0, it_ctor, JSValue::Undefined, None);
    let ns = ns_v.as_object().unwrap();
    // re-point the auto-created prototype to %Iterator.prototype%
    cx.define_value(ns, hkey("prototype"), JSValue::Object(proto), PropFlags { writable: false, enumerable: false, configurable: false });
    for (name, len, f) in [
        ("from", 1, m_from as NativeFn),
        ("concat", 0, it_concat as NativeFn),
        ("zip", 1, it_zip as NativeFn),
        ("zipKeyed", 1, it_zip_keyed as NativeFn),
    ] {
        let nf = cx.new_native_fn(name, len, f, JSValue::Undefined);
        cx.define_value(ns, hkey(name), nf, PropFlags::HIDDEN);
    }
    realm.ctors.insert("Iterator", ns);
    let g = realm.global;
    cx.define_value(g, hkey("Iterator"), ns_v, PropFlags { writable: true, enumerable: false, configurable: true });
}

fn it_ctor(cx: &mut Context, inst: JSObject, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    // spec %Iterator%.[[Construct]] always throws — but `class extends
    // Iterator` runs it as the super constructor with new_target = the
    // subclass: TypeError iff called directly, allocate otherwise (ng).
    if cx.new_target_is_direct(f) {
        return Err(JsError::type_err("Iterator cannot be instantiated directly"));
    }
    Ok(JSValue::Object(inst))
}

fn m_from(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    it_from(cx, this, args, f)
}
