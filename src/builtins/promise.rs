//! `%Promise%`: constructor, `then`/`catch`/`finally` and the combinators
//! (`resolve`/`reject`/`all`/`allSettled`/`race`/`any`).
//!
//! Settlement flows exclusively through `Context::settle`; reactions attach
//! with `Context::then`, which dispatches every continuation as a microtask
//! through `Context::enqueue_job`, so `run_jobs` drains them in enqueue order
//! and a continuation may enqueue more (each chain level costs one tick).
//!
//! Combinator bookkeeping lives in hidden `$data` payloads that the native
//! trampolines read with `Context::fn_data`:
//!   cap object — `{$p, $sink?, $remaining?, $errors?, $done}`
//!   per item   — `{$cap, $idx?, $reject?, $settled?}`
//! Counters bump in place through `Context::set` (internal ⇒ non-strict), so
//! bookkeeping never re-enters JS-owned code. `JSObject` is a generational
//! arena handle, so `==` on it is exact object identity.
//!
//! Thenable adoption is `Context::settle`'s job: `Promise.resolve(x)` and
//! every combinator's per-item wrap route through it, so a foreign `{then}`
//! object is adopted rather than boxed.
//!
//! Borrowing discipline: `Context` methods take `&mut self`, so every key
//! intern, allocation, and predicate is computed *before* the call it feeds —
//! no nested `cx` calls in argument position.

use crate::context::{Context, NativeFn, Realm};
use crate::error::{JsError, JsResult};
use crate::object::{JSObject, ObjectData, Prop, PropFlags, PropKey};
use crate::runtime::Flow;
use crate::value::JsStr;
use crate::value::{Atom, JSValue};
use std::rc::Rc;

// ——————————————————————————————————————————————————————————— helpers ———

/// Exact object identity (`JSObject` carries index + generation).
fn same(a: &JSValue, b: &JSValue) -> bool {
    match (a, b) {
        (JSValue::Object(x), JSValue::Object(y)) => x == y,
        (JSValue::Symbol(x), JSValue::Symbol(y)) => x == y,
        _ => false,
    }
}

/// Interned property key (hoist before any `&mut cx` call).
fn key(cx: &mut Context, s: &str) -> PropKey {
    PropKey::from_atom(cx.intern(s))
}

/// Hidden-slot read; atoms compare by content, so no interning needed.
fn read_hidden(cx: &Context, o: JSObject, name: &str) -> JSValue {
    match cx.heap.own_prop(o, &PropKey::from_atom(Atom::from(name))) {
        Some(Prop::Data { value, .. }) => value.clone(),
        _ => JSValue::Undefined,
    }
}

fn write_hidden(cx: &mut Context, o: JSObject, name: &str, v: JSValue) {
    let k = PropKey::from_atom(cx.intern(name));
    cx.define_value(o, k, v, PropFlags::HIDDEN);
}

fn flag(cx: &mut Context, o: JSObject, name: &str) {
    let t = JSValue::TRUE;
    write_hidden(cx, o, name, t);
}

fn is_flagged(cx: &Context, o: JSObject, name: &str) -> bool {
    Context::to_boolean(read_hidden(cx, o, name))
}

/// Counter bump in place; returns the new value.
fn bump(cx: &mut Context, cap: JSObject, name: &str, by: f64) -> JsResult<f64> {
    let cur = cx.to_number(read_hidden(cx, cap, name))?;
    let next = cur + by;
    let nv = JSValue::from(next);
    cx.set(JSValue::Object(cap), JSValue::from(name), nv, false)?;
    Ok(next)
}

/// Append to a dense array (internal ⇒ non-strict set).
fn push_elem(cx: &mut Context, arr: JSObject, v: JSValue) -> JsResult<()> {
    let n = cx.array_len(arr);
    let ks: Rc<str> = Rc::from(n.to_string());
    cx.set(JSValue::Object(arr), JSValue::Str(JsStr::from(ks)), v, false)
}

/// Write a dense slot by index.
fn set_elem(cx: &mut Context, arr: JSObject, i: usize, v: JSValue) -> JsResult<()> {
    let ks: Rc<str> = Rc::from(i.to_string());
    cx.set(JSValue::Object(arr), JSValue::Str(JsStr::from(ks)), v, false)
}

/// The value a rejected promise carries when the engine raised `e`.
fn to_thrown(cx: &mut Context, e: JsError) -> JSValue {
    match e {
        JsError::Throw(t) => t.0,
        JsError::Type(m) => cx.new_error("TypeError", &m),
        JsError::Range(m) => cx.new_error("RangeError", &m),
        JsError::Reference(m, _) => cx.new_error("ReferenceError", &m),
        JsError::Syntax(m, _) => cx.new_error("SyntaxError", &m),
        JsError::StackOverflow => cx.new_error("InternalError", "stack overflow"),
        JsError::OutOfMemory => cx.new_error("InternalError", "out of memory"),
        JsError::Flow(Flow::Throw(v)) => v,
        JsError::Flow(_) => JSValue::Undefined,
    }
}

/// `this` as a live native-promise handle.
fn this_promise(cx: &mut Context, this: JSValue) -> JsResult<JSObject> {
    match this {
        JSValue::Object(o) if matches!(cx.heap.get(o), Some(ObjectData::Promise { .. })) => Ok(o),
        _ => Err(cx.throw_err("TypeError", "Promise.prototype method requires a Promise receiver")),
    }
}

fn is_promise(cx: &Context, v: &JSValue) -> bool {
    matches!(v.as_object().and_then(|o| cx.heap.get(o)), Some(ObjectData::Promise { .. }))
}

fn is_callable(cx: &Context, v: &JSValue) -> bool {
    v.as_object().map_or(false, |o| cx.is_callable(o))
}

fn is_thenable(cx: &mut Context, v: &JSValue) -> JsResult<bool> {
    if !v.is_object() {
        return Ok(false);
    }
    let then_name = JSValue::from("then");
    let then = cx.get(v.clone(), then_name)?;
    Ok(is_callable(cx, &then))
}

/// Aggregate capability: target promise + result array + countdown.
fn sink_cap(cx: &mut Context, p: JSObject) -> JSObject {
    let o = cx.new_plain().as_object().unwrap();
    let empty = cx.new_array_of(Vec::new());
    write_hidden(cx, o, "$p", JSValue::Object(p));
    write_hidden(cx, o, "$sink", empty);
    write_hidden(cx, o, "$remaining", JSValue::from(0.0));
    o
}

/// First-settlement capability (`race`, `any`): no result array.
fn first_cap(cx: &mut Context, p: JSObject) -> JSObject {
    let o = cx.new_plain().as_object().unwrap();
    write_hidden(cx, o, "$p", JSValue::Object(p));
    o
}

/// Per-hook `$data` plain object pointing back at the capability.
fn cap_ref(cx: &mut Context, cap: JSObject) -> JSObject {
    let d = cx.new_plain().as_object().unwrap();
    write_hidden(cx, d, "$cap", JSValue::Object(cap));
    d
}

/// `{status:"fulfilled"|"rejected", value|reason}` record for `allSettled`.
fn settled_record(cx: &mut Context, rejected: bool, v: JSValue) -> JSValue {
    let o = cx.new_plain().as_object().unwrap();
    let status = JSValue::from(if rejected { "rejected" } else { "fulfilled" });
    let ks = key(cx, "status");
    let vk = key(cx, if rejected { "reason" } else { "value" });
    cx.define_value(o, ks, status, PropFlags::DEFAULT);
    cx.define_value(o, vk, v, PropFlags::DEFAULT);
    JSValue::Object(o)
}

/// Write one aggregate slot, then countdown-settle `$p` with the results.
/// Yields `Undefined` so the aggregate trampolines can tail-call it.
fn put_slot(cx: &mut Context, cap: JSObject, d: JSObject, val: JSValue) -> JsResult<JSValue> {
    if is_flagged(cx, cap, "$done") {
        return Ok(JSValue::Undefined);
    }
    let idx = cx.to_number(read_hidden(cx, d, "$idx"))?.max(0.0) as usize;
    if let Some(sink) = read_hidden(cx, cap, "$sink").as_object() {
        set_elem(cx, sink, idx, val)?;
    }
    let rem = bump(cx, cap, "$remaining", -1.0)?;
    if rem <= 0.0 {
        flag(cx, cap, "$done");
        let po = read_hidden(cx, cap, "$p").as_object();
        let snapshot = read_hidden(cx, cap, "$sink");
        if let Some(po) = po {
            cx.settle(po, true, snapshot)?;
        }
    }
    Ok(JSValue::Undefined)
}

/// `{$cap, ...}` payload of a combinator continuation.
fn hook_data(cx: &Context, f: JSObject) -> Option<(JSObject, JSObject)> {
    let d = cx.fn_data(f).as_object()?;
    let cap = read_hidden(cx, d, "$cap").as_object()?;
    Some((d, cap))
}

// ———————————————————————————————————————————————————— trampolines ———

/// Aggregate fulfillment: store the value in its slot (`allSettled` boxes it).
fn slot_fulfill_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let (d, cap) = match hook_data(cx, f) {
        Some(p) => p,
        None => return Ok(JSValue::Undefined),
    };
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    let val = if is_flagged(cx, d, "$settled") { settled_record(cx, false, v) } else { v };
    put_slot(cx, cap, d, val)
}

/// Aggregate rejection: `allSettled` boxes it into its slot; `all` rejects once.
fn slot_reject_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let (d, cap) = match hook_data(cx, f) {
        Some(p) => p,
        None => return Ok(JSValue::Undefined),
    };
    let reason = args.first().cloned().unwrap_or(JSValue::Undefined);
    if !is_flagged(cx, d, "$settled") {
        if is_flagged(cx, cap, "$done") {
            return Ok(JSValue::Undefined);
        }
        flag(cx, cap, "$done");
        let po = read_hidden(cx, cap, "$p").as_object();
        if let Some(po) = po {
            cx.settle(po, false, reason)?;
        }
        return Ok(JSValue::Undefined);
    }
    let rec = settled_record(cx, true, reason);
    put_slot(cx, cap, d, rec)
}

/// `race` / `any` first-settlement hook: `$reject` flips the polarity.
fn first_settle_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let (d, cap) = match hook_data(cx, f) {
        Some(p) => p,
        None => return Ok(JSValue::Undefined),
    };
    if is_flagged(cx, cap, "$done") {
        return Ok(JSValue::Undefined);
    }
    flag(cx, cap, "$done");
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    let reject = is_flagged(cx, d, "$reject");
    let po = read_hidden(cx, cap, "$p").as_object();
    if let Some(po) = po {
        cx.settle(po, !reject, v)?;
    }
    Ok(JSValue::Undefined)
}

/// `any` rejection hook: accumulate reasons, then reject with an
/// `AggregateError` once every tracked promise has rejected.
fn any_reject_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let (_d, cap) = match hook_data(cx, f) {
        Some(p) => p,
        None => return Ok(JSValue::Undefined),
    };
    if is_flagged(cx, cap, "$done") {
        return Ok(JSValue::Undefined);
    }
    let errs = match read_hidden(cx, cap, "$errors").as_object() {
        Some(o) => o,
        None => return Ok(JSValue::Undefined),
    };
    let reason = args.first().cloned().unwrap_or(JSValue::Undefined);
    push_elem(cx, errs, reason)?;
    let rem = bump(cx, cap, "$remaining", -1.0)?;
    if rem <= 0.0 {
        flag(cx, cap, "$done");
        let snapshot = cx.new_array_of(cx.array_elems(errs));
        let agg = cx.new_error("AggregateError", "All promises were rejected");
        let po = read_hidden(cx, cap, "$p").as_object();
        if let (Some(ao), Some(po)) = (agg.as_object(), po) {
            let ek = key(cx, "errors");
            cx.define_value(ao, ek, snapshot, PropFlags::HIDDEN);
            cx.settle(po, false, agg)?;
        }
    }
    Ok(JSValue::Undefined)
}

/// Fulfil `$p` with the captured `$value`: `finally` passthrough, released
/// once the callback's own promise has settled.
fn passthrough_tramp(cx: &mut Context, _this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let d = match cx.fn_data(f).as_object() {
        Some(o) => o,
        None => return Ok(JSValue::Undefined),
    };
    let v = read_hidden(cx, d, "$value");
    let po = read_hidden(cx, d, "$p").as_object();
    if let Some(po) = po {
        cx.settle(po, true, v)?;
    }
    Ok(JSValue::Undefined)
}

/// Reject `$p` with the captured `$value`: re-raise the original reason after
/// a `finally` callback's promise fulfilled.
fn reraise_tramp(cx: &mut Context, _this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let d = match cx.fn_data(f).as_object() {
        Some(o) => o,
        None => return Ok(JSValue::Undefined),
    };
    let v = read_hidden(cx, d, "$value");
    let po = read_hidden(cx, d, "$p").as_object();
    if let Some(po) = po {
        cx.settle(po, false, v)?;
    }
    Ok(JSValue::Undefined)
}

/// Settle `$p` with the argument a foreign thenable handed us (`finally`);
/// `$resolve` marks the positive side.
fn settle_with_arg_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let d = match cx.fn_data(f).as_object() {
        Some(o) => o,
        None => return Ok(JSValue::Undefined),
    };
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    let resolve = is_flagged(cx, d, "$resolve");
    let po = read_hidden(cx, d, "$p").as_object();
    if let Some(po) = po {
        cx.settle(po, resolve, v)?;
    }
    Ok(JSValue::Undefined)
}

/// `finally` on fulfillment: run `fn`, wait out a thenable result, then hand
/// the original value straight through.
fn finally_fulfilled_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let d = match cx.fn_data(f).as_object() {
        Some(o) => o,
        None => return Ok(JSValue::Undefined),
    };
    let arg = args.first().cloned().unwrap_or(JSValue::Undefined);
    let fnv = read_hidden(cx, d, "$fn");
    match cx.call(fnv, JSValue::Undefined, &[]) {
        Ok(v) => {
            if !is_thenable(cx, &v)? {
                return Ok(arg);
            }
            // hold the passthrough until the callback's promise settles
            let (inner, _, _) = cx.new_promise();
            let pf = cx.new_plain().as_object().unwrap();
            write_hidden(cx, pf, "$p", JSValue::Object(inner));
            write_hidden(cx, pf, "$value", arg);
            let on_f = cx.new_native_fn("finally.passthrough", 0, passthrough_tramp, JSValue::Object(pf));
            let pr = cx.new_plain().as_object().unwrap();
            write_hidden(cx, pr, "$p", JSValue::Object(inner));
            flag(cx, pr, "$reject");
            let on_r = cx.new_native_fn("finally.thenable", 1, settle_with_arg_tramp, JSValue::Object(pr));
            let then_name = JSValue::from("then");
            let then = cx.get(v.clone(), then_name)?;
            cx.call(then, v, &[on_f, on_r])?;
            Ok(JSValue::Object(inner))
        }
        Err(e) => Err(e),
    }
}

/// `finally` on rejection: run `fn`; a throw (or a rejecting thenable result)
/// replaces the reason, otherwise the original reason re-raises.
fn finally_rejected_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let d = match cx.fn_data(f).as_object() {
        Some(o) => o,
        None => return Err(cx.throw_err("TypeError", "finally receiver lost")),
    };
    let reason = args.first().cloned().unwrap_or(JSValue::Undefined);
    let fnv = read_hidden(cx, d, "$fn");
    match cx.call(fnv, JSValue::Undefined, &[]) {
        Ok(v) => {
            if !is_thenable(cx, &v)? {
                return Err(JsError::throw(reason));
            }
            let (inner, _, _) = cx.new_promise();
            // callback's promise fulfilled -> re-raise the ORIGINAL reason
            let pf = cx.new_plain().as_object().unwrap();
            write_hidden(cx, pf, "$p", JSValue::Object(inner));
            write_hidden(cx, pf, "$value", reason.clone());
            flag(cx, pf, "$reject");
            let on_f = cx.new_native_fn("finally.reraise", 0, reraise_tramp, JSValue::Object(pf));
            // callback's promise rejected -> the NEW reason wins
            let pr = cx.new_plain().as_object().unwrap();
            write_hidden(cx, pr, "$p", JSValue::Object(inner));
            let on_r = cx.new_native_fn("finally.thenable", 1, settle_with_arg_tramp, JSValue::Object(pr));
            let then_name = JSValue::from("then");
            let then = cx.get(v.clone(), then_name)?;
            cx.call(then, v, &[on_f, on_r])?;
            Ok(JSValue::Object(inner))
        }
        Err(e) => Err(e),
    }
}

// ————————————————————————————————————————— constructor / prototype ———

/// `new Promise(executor)`: a non-callable executor is a TypeError; the
/// executor runs synchronously with `(resolve, reject)`; a throwing executor
/// rejects the new promise.
fn promise_ctor(cx: &mut Context, _inst: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let executor = args.first().cloned().unwrap_or(JSValue::Undefined);
    if !is_callable(cx, &executor) {
        return Err(cx.throw_err("TypeError", "Promise resolver is not a function"));
    }
    let nt = cx.ctor_new_target.clone();
    let (po, resolve, reject) = cx.new_promise();
    // OrdinaryCreateFromConstructor: a subclass instance takes new.target's
    // prototype when it is an object
    if let JSValue::Object(_) = nt {
        if let Some(p) = cx.get(nt.clone(), JSValue::from("prototype"))?.as_object() {
            cx.set_prototype_of(po, Some(p))?;
        }
    }
    if let Err(e) = cx.call(executor, JSValue::Null, &[resolve, reject]) {
        let thrown = to_thrown(cx, e);
        cx.settle(po, false, thrown)?;
    }
    Ok(JSValue::Object(po))
}

/// A handler slot: only callable values become reactions; anything else
/// (missing or non-callable) is `Undefined`, which `Context::then` settles
/// directly — the spec's identity pass-through — instead of enqueueing a call
/// that would throw.
fn handler_slot(cx: &Context, args: &[JSValue], i: usize) -> JSValue {
    match args.get(i) {
        Some(v @ JSValue::Object(_)) if is_callable(cx, v) => v.clone(),
        _ => JSValue::Undefined,
    }
}

fn promise_then(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let po = this_promise(cx, this)?;
    let on_f = handler_slot(cx, args, 0);
    let on_r = handler_slot(cx, args, 1);
    cx.then(po, on_f, on_r)
}

fn promise_catch(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let po = this_promise(cx, this)?;
    let on_r = handler_slot(cx, args, 0);
    let none = JSValue::Undefined;
    cx.then(po, none, on_r)
}

fn promise_finally(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let po = this_promise(cx, this)?;
    let fnv = args.first().cloned().unwrap_or(JSValue::Undefined);
    if !is_callable(cx, &fnv) {
        // non-callable `finally`: identity reactions on both sides (the
        // spine settles the successor directly for `Undefined` handlers;
        // passing the raw value would enqueue a call that throws)
        let none = JSValue::Undefined;
        return cx.then(po, none.clone(), none);
    }
    let d = cx.new_plain().as_object().unwrap();
    write_hidden(cx, d, "$fn", fnv);
    let dv = JSValue::Object(d);
    let on_f = cx.new_native_fn("finally.onFulfilled", 1, finally_fulfilled_tramp, dv.clone());
    let on_r = cx.new_native_fn("finally.onRejected", 1, finally_rejected_tramp, dv);
    cx.then(po, on_f, on_r)
}

fn promise_class_get(_cx: &mut Context, _this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::from("Promise"))
}

fn species_get(_cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(this)
}

// ———————————————————————————————————————————————————— statics ———

/// `Promise.resolve(v)`: a promise built by this constructor comes back
/// untouched; anything else becomes a fresh promise settled with `v`, so
/// thenables are adopted by `Context::settle`.
fn promise_resolve(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    if is_promise(cx, &v) {
        let ctor_name = JSValue::from("constructor");
        let ctor = cx.get(v.clone(), ctor_name)?;
        if same(&ctor, &this) {
            return Ok(v);
        }
    }
    cx.promise_with(true, v)
}

fn promise_reject(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    cx.promise_with(false, v)
}

/// Attach every item of an `all`/`allSettled` iterable to the sink: wrap it
/// with `Promise.resolve` (thenable adoption), index it, count it up.
fn feed_sink(cx: &mut Context, cap: JSObject, iterable: JSValue, settled: bool) -> JsResult<()> {
    let it = cx.get_iterator(iterable)?;
    let mut idx: usize = 0;
    loop {
        let item = match cx.iter_step(it)? {
            Some(v) => v,
            None => break,
        };
        bump(cx, cap, "$remaining", 1.0)?;
        let wrapped = cx.promise_with(true, item)?;
        let wo = match wrapped.as_object() {
            Some(o) => o,
            None => {
                idx += 1;
                continue;
            }
        };
        let d = cap_ref(cx, cap);
        write_hidden(cx, d, "$idx", JSValue::from(idx as f64));
        if settled {
            flag(cx, d, "$settled");
        }
        let dv = JSValue::Object(d);
        let on_f = cx.new_native_fn(if settled { "allSettled.fulfilled" } else { "all.fulfilled" }, 1, slot_fulfill_tramp, dv.clone());
        let on_r = cx.new_native_fn(if settled { "allSettled.rejected" } else { "all.rejected" }, 1, slot_reject_tramp, dv);
        cx.then(wo, on_f, on_r)?;
        idx += 1;
    }
    Ok(())
}

fn promise_all(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let iterable = args.first().cloned().unwrap_or(JSValue::Undefined);
    let (po, _, _) = cx.new_promise();
    let cap = sink_cap(cx, po);
    if let Err(e) = feed_sink(cx, cap, iterable, false) {
        let thrown = to_thrown(cx, e);
        cx.settle(po, false, thrown)?;
        return Ok(JSValue::Object(po));
    }
    if cx.to_number(read_hidden(cx, cap, "$remaining"))? <= 0.0 {
        let sink = read_hidden(cx, cap, "$sink");
        cx.settle(po, true, sink)?;
    }
    Ok(JSValue::Object(po))
}

fn promise_all_settled(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let iterable = args.first().cloned().unwrap_or(JSValue::Undefined);
    let (po, _, _) = cx.new_promise();
    let cap = sink_cap(cx, po);
    if let Err(e) = feed_sink(cx, cap, iterable, true) {
        let thrown = to_thrown(cx, e);
        cx.settle(po, false, thrown)?;
        return Ok(JSValue::Object(po));
    }
    if cx.to_number(read_hidden(cx, cap, "$remaining"))? <= 0.0 {
        let sink = read_hidden(cx, cap, "$sink");
        cx.settle(po, true, sink)?;
    }
    Ok(JSValue::Object(po))
}

fn promise_race(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let iterable = args.first().cloned().unwrap_or(JSValue::Undefined);
    let (po, _, _) = cx.new_promise();
    let cap = first_cap(cx, po);
    let mut r: JsResult<()> = Ok(());
    let it = cx.get_iterator(iterable);
    match it {
        Ok(it) => {
            loop {
                let step = cx.iter_step(it);
                let item = match step {
                    Ok(Some(v)) => v,
                    Ok(None) => break,
                    Err(e) => {
                        r = Err(e);
                        break;
                    }
                };
                let wrapped = cx.promise_with(true, item)?;
                let wo = match wrapped.as_object() {
                    Some(o) => o,
                    None => continue,
                };
                let df = cap_ref(cx, cap);
                let dr = cap_ref(cx, cap);
                flag(cx, dr, "$reject");
                let fv = JSValue::Object(df);
                let rv = JSValue::Object(dr);
                let on_f = cx.new_native_fn("race.fulfilled", 1, first_settle_tramp, fv);
                let on_r = cx.new_native_fn("race.rejected", 1, first_settle_tramp, rv);
                cx.then(wo, on_f, on_r)?;
            }
        }
        Err(e) => r = Err(e),
    }
    if let Err(e) = r {
        let thrown = to_thrown(cx, e);
        cx.settle(po, false, thrown)?;
    }
    Ok(JSValue::Object(po))
}

fn promise_any(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let iterable = args.first().cloned().unwrap_or(JSValue::Undefined);
    let (po, _, _) = cx.new_promise();
    let cap = first_cap(cx, po);
    let errs = cx.new_array_of(Vec::new());
    write_hidden(cx, cap, "$errors", errs);
    write_hidden(cx, cap, "$remaining", JSValue::from(0.0));
    let mut r: JsResult<()> = Ok(());
    match cx.get_iterator(iterable) {
        Ok(it) => {
            loop {
                let step = cx.iter_step(it);
                let item = match step {
                    Ok(Some(v)) => v,
                    Ok(None) => break,
                    Err(e) => {
                        r = Err(e);
                        break;
                    }
                };
                bump(cx, cap, "$remaining", 1.0)?;
                let wrapped = cx.promise_with(true, item)?;
                let wo = match wrapped.as_object() {
                    Some(o) => o,
                    None => continue,
                };
                let df = cap_ref(cx, cap);
                let dr = cap_ref(cx, cap);
                let fv = JSValue::Object(df);
                let rv = JSValue::Object(dr);
                let on_f = cx.new_native_fn("any.fulfilled", 1, first_settle_tramp, fv);
                let on_r = cx.new_native_fn("any.rejected", 1, any_reject_tramp, rv);
                cx.then(wo, on_f, on_r)?;
            }
        }
        Err(e) => r = Err(e),
    }
    if let Err(e) = r {
        let thrown = to_thrown(cx, e);
        cx.settle(po, false, thrown)?;
    }
    // an empty iterable leaves the result pending forever, per spec
    Ok(JSValue::Object(po))
}

// ——————————————————————————————————————————————————— install ———

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let ctor = cx.new_native_ctor("Promise", 1, promise_ctor, JSValue::Undefined, None);
    let ctor_o = ctor.as_object().unwrap();
    let proto = realm.promise_proto;

    // `%Promise.prototype%` is the realm's, so promises allocated by
    // `Context::new_promise` inherit exactly these methods.
    let k_prototype = key(cx, "prototype");
    let k_constructor = key(cx, "constructor");
    cx.define_value(ctor_o, k_prototype, JSValue::Object(proto), PropFlags { writable: true, enumerable: false, configurable: false });
    cx.define_value(proto, k_constructor, ctor.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);

    let methods: [(&str, usize, NativeFn); 3] = [
        ("then", 2, promise_then),
        ("catch", 1, promise_catch),
        ("finally", 0, promise_finally),
    ];
    for (name, len, f) in methods {
        let k = key(cx, name);
        let func = cx.new_native_fn(name, len, f, JSValue::Undefined);
        cx.define_value(proto, k, func, PropFlags::HIDDEN);
    }

    // `Promise[@@toStringTag]` is "Promise"; instances report it through
    // their `ObjKind::Promise` shape (builtins::object::internal_class).
    let ttk = PropKey::symbol(cx.realm().wks.to_string_tag.as_symbol().unwrap());
    let tt_get = cx.new_native_fn("get [Symbol.toStringTag]", 0, promise_class_get, JSValue::Undefined);
    cx.define_accessor(ctor_o, ttk, tt_get, JSValue::Undefined, PropFlags { writable: false, enumerable: false, configurable: true });

    let statics: [(&str, usize, NativeFn); 6] = [
        ("resolve", 1, promise_resolve),
        ("reject", 1, promise_reject),
        ("all", 1, promise_all),
        ("allSettled", 1, promise_all_settled),
        ("race", 1, promise_race),
        ("any", 1, promise_any),
    ];
    for (name, len, f) in statics {
        let k = key(cx, name);
        let func = cx.new_native_fn(name, len, f, JSValue::Undefined);
        cx.define_value(ctor_o, k, func, PropFlags::HIDDEN);
    }
    let spk = PropKey::symbol(cx.realm().wks.species.as_symbol().unwrap());
    let sp = cx.new_native_fn("get [Symbol.species]", 0, species_get, JSValue::Undefined);
    cx.define_accessor(ctor_o, spk, sp, JSValue::Undefined, PropFlags { writable: false, enumerable: false, configurable: true });

    crate::builtins::attach_ctor(cx, realm, "Promise", ctor);
}


// ——————————————————————————————————————————————————————— tests ———
//
// `NativeFn` is a bare `fn` pointer, so test callbacks carry state in
// `$data`rather than capturing, and record call order into a dense
// array handed in as `$data` (no process-global statics). Consumers take
// `&JSValue` and clone internally so a handle stays reusable.

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::iterator::make_simple_array_iterator;

    // ————————————————————— scaffolding —————————————————————

    fn cx() -> Context {
        Context::new()
    }

    fn ctor(cx: &Context) -> JSValue {
        JSValue::Object(cx.realm().ctors["Promise"])
    }

    /// `Promise.<name>(args)`.
    fn stat(cx: &mut Context, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let p = ctor(cx);
        let f = cx.get(p.clone(), JSValue::from(name))?;
        cx.call(f, p, args)
    }

    /// `p.<name>(args)` on a promise receiver (`p` stays usable).
    fn call_m(cx: &mut Context, p: &JSValue, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let f = cx.get(p.clone(), JSValue::from(name))?;
        cx.call(f, p.clone(), args)
    }

    /// `new Promise(executor)`.
    fn construct(cx: &mut Context, executor: &JSValue) -> JsResult<JSValue> {
        let c = ctor(cx);
        let nt = c.clone();
        cx.construct(c, &[executor.clone()], Some(nt))
    }

    /// A pending promise plus its raw resolve/reject: a "gate" to open later.
    fn gate(cx: &mut Context) -> (JSValue, JSValue, JSValue) {
        let (po, resolve, reject) = cx.new_promise();
        (JSValue::Object(po), resolve, reject)
    }

    fn txt(s: &str) -> JSValue {
        JSValue::from(Rc::<str>::from(s))
    }

    fn num(n: f64) -> JSValue {
        JSValue::Number(n)
    }

    fn arr(cx: &mut Context, xs: &[JSValue]) -> JSValue {
        cx.new_array_of(xs.to_vec())
    }

    /// Drain microtasks to quiescence (`n` = iteration guard).
    fn drain(cx: &mut Context) {
        for _ in 0..64 {
            if !cx.has_jobs() {
                return;
            }
            cx.run_jobs().unwrap();
        }
        panic!("microtasks never quiesced");
    }

    // ————— reading results —————

    fn state(cx: &Context, p: &JSValue) -> u8 {
        match cx.heap.get(p.as_object().unwrap()) {
            Some(ObjectData::Promise { promise, .. }) => promise.state,
            other => panic!("not a promise: {other:?}"),
        }
    }

    fn val(cx: &Context, p: &JSValue) -> JSValue {
        match cx.heap.get(p.as_object().unwrap()) {
            Some(ObjectData::Promise { promise, .. }) => promise.result.clone(),
            _ => JSValue::Undefined,
        }
    }

    fn str_of(v: &JSValue) -> String {
        match v {
            JSValue::Str(rc) => rc.to_string(),
            JSValue::Undefined => "undefined".into(),
            JSValue::Null => "null".into(),
            JSValue::Bool(b) => b.to_string(),
            JSValue::Number(n) => n.to_string(),
            _ => "<non-primitive>".into(),
        }
    }

    fn err_kind(cx: &Context, v: &JSValue) -> String {
        match v.as_object().and_then(|o| cx.heap.get(o)) {
            Some(ObjectData::Error { err, .. }) => err.kind.to_string(),
            _ => "?".into(),
        }
    }

    fn elems_of(cx: &Context, v: &JSValue) -> Vec<JSValue> {
        cx.array_elems(v.as_object().unwrap())
    }

    fn nth_str(cx: &Context, v: &JSValue, i: usize) -> String {
        let e = cx.array_elems(v.as_object().unwrap());
        str_of(e.get(i).unwrap_or(&JSValue::Undefined))
    }

    /// Element `i` of a raw sink array, stringified.
    fn nth_in(cx: &Context, snk: JSObject, i: usize) -> String {
        let e = cx.array_elems(snk);
        str_of(e.get(i).unwrap_or(&JSValue::Undefined))
    }

    // ————— recorders (call-order sink arrays) —————

    fn sink(cx: &mut Context) -> JSObject {
        cx.new_array_of(Vec::new()).as_object().unwrap()
    }

    fn tags(cx: &Context, snk: JSObject) -> Vec<String> {
        cx.array_elems(snk).iter().map(|v| str_of(v)).collect()
    }

    fn logged(cx: &Context, snk: JSObject) -> usize {
        cx.array_len(snk) as usize
    }

    /// Callback: append `$data.$tag` to `$data.$sink`; pass arg through.
    fn tag_fn(cx: &mut Context, snk: JSObject, tag: &str) -> JSValue {
        let d = cx.new_plain().as_object().unwrap();
        write_hidden(cx, d, "$sink", JSValue::Object(snk));
        write_hidden(cx, d, "$tag", txt(tag));
        let dv = JSValue::Object(d);
        cx.new_native_fn("tagFn", 1, tag_tramp, dv)
    }

    fn tag_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        let d = cx.fn_data(f).as_object().unwrap();
        let snk = read_hidden(cx, d, "$sink").as_object().unwrap();
        let tag = read_hidden(cx, d, "$tag");
        push_elem(cx, snk, tag)?;
        Ok(args.first().cloned().unwrap_or(JSValue::Undefined))
    }

    /// Callback: return `$data` (pass / adopt a fixed promise or value).
    fn const_fn(cx: &mut Context, v: JSValue) -> JSValue {
        cx.new_native_fn("constFn", 0, const_tramp, v)
    }

    fn const_tramp(cx: &mut Context, _this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        Ok(cx.fn_data(f))
    }

    /// Callback: return `arg + $data`.
    fn add_fn(cx: &mut Context, k: f64) -> JSValue {
        cx.new_native_fn("addFn", 1, add_tramp, num(k))
    }

    fn add_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        let k = cx.fn_data(f).as_number().unwrap_or(0.0);
        let a = args.first().and_then(|v| v.as_number()).unwrap_or(0.0);
        Ok(num(a + k))
    }

    /// Callback: throw `$data` (a TypeError over the message, or the exact
    /// object handed in — `new_error` keeps the thrown identity).
    fn throw_fn(cx: &mut Context, v: JSValue) -> JSValue {
        cx.new_native_fn("throwFn", 1, throw_tramp, v)
    }

    fn throw_tramp(cx: &mut Context, _this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        let v = cx.fn_data(f);
        let payload = match &v {
            JSValue::Str(msg) => cx.new_error("TypeError", &msg.to_string()),
            _ => v.clone(),
        };
        Err(JsError::throw(payload))
    }

    /// Error kind of a `JsError`: `Throw` carries a real Error object,
    /// typed variants report their kind directly.
    fn err_kind_of(cx: &Context, e: &JsError) -> String {
        match e {
            JsError::Throw(t) => err_kind(cx, &t.0),
            other => other.kind_message().map(|(k, _)| k.to_string()).unwrap_or_else(|| "?".into()),
        }
    }

    /// Callback: record argc into `$data.$sink`; return arg.
    fn argc_fn(cx: &mut Context, snk: JSObject) -> JSValue {
        let d = cx.new_plain().as_object().unwrap();
        write_hidden(cx, d, "$sink", JSValue::Object(snk));
        let dv = JSValue::Object(d);
        cx.new_native_fn("argcFn", 1, argc_tramp, dv)
    }

    fn argc_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        let d = cx.fn_data(f).as_object().unwrap();
        let snk = read_hidden(cx, d, "$sink").as_object().unwrap();
        push_elem(cx, snk, num(args.len() as f64))?;
        Ok(args.first().cloned().unwrap_or(JSValue::Undefined))
    }

    /// Callback (executor): record `this === null`, return arg.
    fn this_null_fn(cx: &mut Context, snk: JSObject) -> JSValue {
        let d = cx.new_plain().as_object().unwrap();
        write_hidden(cx, d, "$sink", JSValue::Object(snk));
        let dv = JSValue::Object(d);
        cx.new_native_fn("thisNullFn", 2, this_null_tramp, dv)
    }

    fn this_null_tramp(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        let d = cx.fn_data(f).as_object().unwrap();
        let snk = read_hidden(cx, d, "$sink").as_object().unwrap();
        push_elem(cx, snk, JSValue::Bool(this.is_null()))?;
        Ok(JSValue::Undefined)
    }

    /// Executor: record arg types of `(resolve, reject)`, then resolve(7).
    fn two_fns_fn(cx: &mut Context, snk: JSObject) -> JSValue {
        let d = cx.new_plain().as_object().unwrap();
        write_hidden(cx, d, "$sink", JSValue::Object(snk));
        let dv = JSValue::Object(d);
        cx.new_native_fn("twoFnsFn", 2, two_fns_tramp, dv)
    }

    fn two_fns_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        let d = cx.fn_data(f).as_object().unwrap();
        let snk = read_hidden(cx, d, "$sink").as_object().unwrap();
        let t0 = cx.typeof_value(args[0].clone());
        let t1 = cx.typeof_value(args[1].clone());
        push_elem(cx, snk, txt(t0))?;
        push_elem(cx, snk, txt(t1))?;
        cx.call(args[0].clone(), JSValue::Undefined, &[num(7.0)])?;
        Ok(JSValue::Undefined)
    }

    // ————— foreign thenables —————

    fn thenable(cx: &mut Context, mode: Thenable, v: JSValue) -> JSValue {
        let tramp: NativeFn = match mode {
            Thenable::Fulfill => then_fulfill_tramp,
            Thenable::Reject => then_reject_tramp,
            Thenable::Silent => then_silent_tramp,
        };
        let th = cx.new_plain().as_object().unwrap();
        let then = cx.new_native_fn("then", 2, tramp, v);
        let kt = key(cx, "then");
        cx.define_value(th, kt, then, PropFlags::DEFAULT);
        JSValue::Object(th)
    }

    #[derive(Clone, Copy)]
    enum Thenable {
        Fulfill,
        Reject,
        Silent,
    }

    fn then_fulfill_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        let v = cx.fn_data(f);
        cx.call(args[0].clone(), JSValue::Undefined, &[v])
    }

    fn then_reject_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        let v = cx.fn_data(f);
        cx.call(args[1].clone(), JSValue::Undefined, &[v])
    }

    fn then_silent_tramp(_cx: &mut Context, _this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        Ok(JSValue::Undefined)
    }

    /// thenable that spies the two continuations into `$sink`, then adopts.
    fn spy_thenable(cx: &mut Context, snk: JSObject) -> JSValue {
        let th = cx.new_plain().as_object().unwrap();
        let then = cx.new_native_fn("then", 2, spy_then_tramp, JSValue::Object(snk));
        let kt = key(cx, "then");
        cx.define_value(th, kt, then, PropFlags::DEFAULT);
        JSValue::Object(th)
    }

    fn spy_then_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        let snk = cx.fn_data(f).as_object().unwrap();
        let t0 = cx.typeof_value(args[0].clone());
        let t1 = cx.typeof_value(args[1].clone());
        push_elem(cx, snk, txt(t0))?;
        push_elem(cx, snk, txt(t1))?;
        cx.call(args[0].clone(), JSValue::Undefined, &[txt("adopted")])
    }

    // ————————————————————— install shape —————————————————————

    #[test]
    fn ctor_is_a_named_function() {
        let mut cx = cx();
        let p = ctor(&cx);
        assert_eq!(cx.typeof_value(p.clone()), "function");
        assert_eq!(str_of(&cx.get(p.clone(), txt("name")).unwrap()), "Promise");
        assert_eq!(cx.get(p, txt("length")).unwrap().as_number(), Some(1.0));
    }

    #[test]
    fn ctor_to_string_tag_is_promise() {
        let mut cx = cx();
        let tt = cx.get(ctor(&cx), cx.realm().wks.to_string_tag.clone()).unwrap();
        assert_eq!(str_of(&tt), "Promise");
    }

    #[test]
    fn promise_is_a_hidden_global() {
        let mut cx = cx();
        let g = cx.global_value();
        assert!(cx.has(g.clone(), txt("Promise")).unwrap());
        assert!(!cx.own_keys(g.as_object().unwrap()).iter().any(|k| k.as_str() == Some("Promise")));
    }

    #[test]
    fn prototype_and_constructor_link() {
        let mut cx = cx();
        let proto = cx.get(ctor(&cx), txt("prototype")).unwrap();
        assert!(same(&proto, &JSValue::Object(cx.realm().promise_proto)));
        let back = cx.get(proto, txt("constructor")).unwrap();
        assert!(same(&back, &ctor(&cx)));
    }

    #[test]
    fn prototype_has_the_three_methods() {
        let mut cx = cx();
        let proto = JSValue::Object(cx.realm().promise_proto);
        for m in ["then", "catch", "finally", "constructor"] {
            let got = cx.get(proto.clone(), txt(m)).unwrap();
            assert_eq!(cx.typeof_value(got), "function", "{m}");
        }
    }

    #[test]
    fn statics_are_installed() {
        let mut cx = cx();
        let p = ctor(&cx);
        for m in ["resolve", "reject", "all", "allSettled", "race", "any", "prototype"] {
            assert!(cx.has(p.clone(), txt(m)).unwrap(), "{m}");
        }
    }

    #[test]
    fn members_are_non_enumerable() {
        let mut cx = cx();
        let keys = cx.own_keys(cx.realm().promise_proto);
        assert!(!keys.iter().any(|k| k.as_str() == Some("then")));
        assert!(!keys.iter().any(|k| k.as_str() == Some("finally")));
    }

    #[test]
    fn species_is_the_constructor() {
        let mut cx = cx();
        let p = ctor(&cx);
        let sp = cx.get(p.clone(), cx.realm().wks.species.clone()).unwrap();
        assert!(same(&sp, &p));
    }

    #[test]
    fn instances_are_of_the_constructor() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let c = ctor(&cx);
        assert!(matches!(cx.instance_of(p.clone(), c.clone()), Ok(true)));
        let ctor_of = cx.get(p, txt("constructor")).unwrap();
        assert!(same(&ctor_of, &c));
    }

    // ————————————————————— constructor —————————————————————

    #[test]
    fn ctor_requires_a_callable_executor() {
        let mut cx = cx();
        for bad in [JSValue::Undefined, JSValue::Null, num(3.0), txt("fn")] {
            let r = construct(&mut cx, &bad);
            match r {
                Err(e) => assert_eq!(err_kind_of(&cx, &e), "TypeError", "{bad:?}"),
                Ok(_) => panic!("non-callable executor accepted: {bad:?}"),
            }
        }
    }

    #[test]
    fn ctor_produces_a_pending_promise() {
        let mut cx = cx();
        let exec = const_fn(&mut cx, JSValue::Undefined);
        let p = construct(&mut cx, &exec).unwrap();
        assert_eq!(state(&cx, &p), 0);
    }

    #[test]
    fn executor_runs_synchronously_before_new_returns() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let exec = tag_fn(&mut cx, snk, "exec");
        let p = construct(&mut cx, &exec).unwrap();
        assert_eq!(tags(&cx, snk), vec!["exec"]);
        assert_eq!(state(&cx, &p), 0);
    }

    #[test]
    fn executor_receives_two_functions() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let exec = two_fns_fn(&mut cx, snk);
        construct(&mut cx, &exec).unwrap();
        assert_eq!(tags(&cx, snk), vec!["function", "function"]);
    }

    #[test]
    fn executor_this_is_null() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let exec = this_null_fn(&mut cx, snk);
        construct(&mut cx, &exec).unwrap();
        assert_eq!(nth_in(&cx, snk, 0), "true");
    }

    #[test]
    fn executor_receives_two_arguments() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let exec = argc_fn(&mut cx, snk);
        construct(&mut cx, &exec).unwrap();
        assert_eq!(nth_in(&cx, snk, 0), "2");
    }

    #[test]
    fn resolve_in_executor_fulfills_immediately() {
        let mut cx = cx();
        let exec = cx.new_native_fn("exec", 2, exec_resolve_tramp, JSValue::Undefined);
        let p = construct(&mut cx, &exec).unwrap();
        assert_eq!(state(&cx, &p), 1);
        assert_eq!(val(&cx, &p).as_number(), Some(7.0));
    }

    fn exec_resolve_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        cx.call(args[0].clone(), JSValue::Undefined, &[num(7.0)])?;
        Ok(JSValue::Undefined)
    }

    #[test]
    fn throwing_executor_rejects_with_error_object() {
        let mut cx = cx();
        let exec = cx.new_native_fn("exec", 2, exec_type_err_tramp, JSValue::Undefined);
        let p = construct(&mut cx, &exec).unwrap();
        assert_eq!(state(&cx, &p), 2);
        assert_eq!(err_kind(&cx, &val(&cx, &p)), "TypeError");
        let msg = cx.get(val(&cx, &p), txt("message")).unwrap();
        assert_eq!(str_of(&msg), "boom");
    }

    fn exec_type_err_tramp(_cx: &mut Context, _this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        Err(JsError::type_err("boom"))
    }

    #[test]
    fn thrown_value_keeps_identity() {
        let mut cx = cx();
        let obj = cx.new_plain();
        let thrown = obj.clone();
        let exec = throw_fn(&mut cx, thrown.clone());
        let p = construct(&mut cx, &exec).unwrap();
        assert_eq!(state(&cx, &p), 2);
        assert!(same(&val(&cx, &p), &thrown));
    }

    #[test]
    fn first_settlement_resolve_then_reject_wins() {
        let mut cx = cx();
        let (p, resolve, reject) = gate(&mut cx);
        cx.call(resolve, JSValue::Undefined, &[num(1.0)]).unwrap();
        cx.call(reject, JSValue::Undefined, &[num(2.0)]).unwrap();
        assert_eq!(state(&cx, &p), 1);
        assert_eq!(val(&cx, &p).as_number(), Some(1.0));
    }

    #[test]
    fn first_settlement_reject_then_resolve_wins() {
        let mut cx = cx();
        let (p, resolve, reject) = gate(&mut cx);
        cx.call(reject, JSValue::Undefined, &[txt("boom")]).unwrap();
        cx.call(resolve, JSValue::Undefined, &[num(1.0)]).unwrap();
        assert_eq!(state(&cx, &p), 2);
        assert_eq!(str_of(&val(&cx, &p)), "boom");
    }

    #[test]
    fn settle_is_idempotent() {
        let mut cx = cx();
        let (p, resolve, _) = gate(&mut cx);
        cx.call(resolve.clone(), JSValue::Undefined, &[num(1.0)]).unwrap();
        cx.call(resolve, JSValue::Undefined, &[num(2.0)]).unwrap();
        assert_eq!(val(&cx, &p).as_number(), Some(1.0));
    }

    // ————————————————————— resolve / reject —————————————————————

    #[test]
    fn resolve_fulfills_with_the_value() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[num(42.0)]).unwrap();
        assert_eq!(state(&cx, &p), 1);
        assert_eq!(val(&cx, &p).as_number(), Some(42.0));
    }

    #[test]
    fn resolve_no_argument_is_undefined() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[]).unwrap();
        assert_eq!(state(&cx, &p), 1);
        assert!(val(&cx, &p).is_undefined());
    }

    #[test]
    fn resolve_identity_for_own_promise() {
        let mut cx = cx();
        let (p, _, _) = gate(&mut cx);
        let r = stat(&mut cx, "resolve", &[p.clone()]).unwrap();
        assert!(same(&r, &p));
    }

    #[test]
    fn resolve_wraps_a_plain_object() {
        let mut cx = cx();
        let v = cx.new_plain();
        let r = stat(&mut cx, "resolve", &[v.clone()]).unwrap();
        assert_eq!(state(&cx, &r), 1);
        assert!(same(&val(&cx, &r), &v));
    }

    #[test]
    fn reject_keeps_reason_identity() {
        let mut cx = cx();
        let reason = cx.new_plain();
        let p = stat(&mut cx, "reject", &[reason.clone()]).unwrap();
        assert_eq!(state(&cx, &p), 2);
        assert!(same(&val(&cx, &p), &reason));
    }

    #[test]
    fn reject_undefined_reason() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[JSValue::Undefined]).unwrap();
        assert_eq!(state(&cx, &p), 2);
        assert!(val(&cx, &p).is_undefined());
    }

    #[test]
    fn reject_does_not_adopt_thenables() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Fulfill, num(1.0));
        let p = stat(&mut cx, "reject", &[th.clone()]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 2);
        assert!(same(&val(&cx, &p), &th));
    }

    // ————————————————————— thenable adoption —————————————————————

    #[test]
    fn resolve_thenable_adopts_fulfillment() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Fulfill, num(3.0));
        let p = stat(&mut cx, "resolve", &[th]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 1);
        assert_eq!(val(&cx, &p).as_number(), Some(3.0));
    }

    #[test]
    fn resolve_thenable_adopts_rejection() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Reject, txt("late"));
        let p = stat(&mut cx, "resolve", &[th]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 2);
        assert_eq!(str_of(&val(&cx, &p)), "late");
    }

    #[test]
    fn thenable_that_never_calls_back_leaves_pending() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Silent, JSValue::Undefined);
        let p = stat(&mut cx, "resolve", &[th]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 0);
    }

    #[test]
    fn adoption_passes_two_functions() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let th = spy_thenable(&mut cx, snk);
        let p = stat(&mut cx, "resolve", &[th]).unwrap();
        drain(&mut cx);
        assert_eq!(tags(&cx, snk), vec!["function", "function"]);
        assert_eq!(str_of(&val(&cx, &p)), "adopted");
    }

    #[test]
    fn non_callable_then_is_not_adopted() {
        let mut cx = cx();
        let obj = cx.new_plain().as_object().unwrap();
        let kt = key(&mut cx, "then");
        cx.define_value(obj, kt, num(5.0), PropFlags::DEFAULT);
        let ov = JSValue::Object(obj);
        let p = stat(&mut cx, "resolve", &[ov.clone()]).unwrap();
        assert_eq!(state(&cx, &p), 1);
        assert!(same(&val(&cx, &p), &ov));
    }

    #[test]
    fn adopted_thenable_feeds_the_chain() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Fulfill, num(1.0));
        let p = stat(&mut cx, "resolve", &[th]).unwrap();
        let add = add_fn(&mut cx, 1.0);
        let q = call_m(&mut cx, &p, "then", &[add]).unwrap();
        drain(&mut cx);
        assert_eq!(val(&cx, &q).as_number(), Some(2.0));
    }

    // ————————————————————— then —————————————————————

    #[test]
    fn then_returns_a_fresh_promise() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let add = add_fn(&mut cx, 1.0);
        let q = call_m(&mut cx, &p, "then", &[add]).unwrap();
        assert!(!same(&p, &q));
        // with a real handler the successor waits for the microtask queue
        assert_eq!(state(&cx, &q), 0);
        drain(&mut cx);
        assert_eq!(val(&cx, &q).as_number(), Some(2.0));
        // identity pass-through settles the fresh promise at once (spine)
        let r = call_m(&mut cx, &p, "then", &[JSValue::Undefined]).unwrap();
        assert!(!same(&p, &r));
        assert_eq!(val(&cx, &r).as_number(), Some(1.0));
    }

    #[test]
    fn then_is_deferred_to_run_jobs() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let cb = tag_fn(&mut cx, snk, "cb");
        call_m(&mut cx, &p, "then", &[cb]).unwrap();
        assert_eq!(logged(&cx, snk), 0);
        assert!(cx.has_jobs());
        cx.run_jobs().unwrap();
        assert_eq!(tags(&cx, snk), vec!["cb"]);
    }

    #[test]
    fn then_transforms_the_value() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[num(10.0)]).unwrap();
        let add = add_fn(&mut cx, 5.0);
        let q = call_m(&mut cx, &p, "then", &[add]).unwrap();
        drain(&mut cx);
        assert_eq!(val(&cx, &q).as_number(), Some(15.0));
    }

    #[test]
    fn then_chain_order_is_breadth_first() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[JSValue::Undefined]).unwrap();
        let cb = tag_fn(&mut cx, snk, "p1");
        let a = call_m(&mut cx, &p, "then", &[cb]).unwrap();
        let cb = tag_fn(&mut cx, snk, "p2");
        let b = call_m(&mut cx, &p, "then", &[cb]).unwrap();
        let cb = tag_fn(&mut cx, snk, "a1");
        let _c = call_m(&mut cx, &a, "then", &[cb]).unwrap();
        let cb = tag_fn(&mut cx, snk, "b1");
        let _d = call_m(&mut cx, &b, "then", &[cb]).unwrap();
        drain(&mut cx);
        assert_eq!(tags(&cx, snk), vec!["p1", "p2", "a1", "b1"]);
    }

    #[test]
    fn sibling_reactions_fire_in_registration_order() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let (p, resolve, _) = gate(&mut cx);
        let cb = tag_fn(&mut cx, snk, "first");
        call_m(&mut cx, &p, "then", &[cb]).unwrap();
        let cb = tag_fn(&mut cx, snk, "second");
        call_m(&mut cx, &p, "then", &[cb]).unwrap();
        let cb = tag_fn(&mut cx, snk, "third");
        call_m(&mut cx, &p, "then", &[cb]).unwrap();
        assert_eq!(logged(&cx, snk), 0);
        cx.call(resolve, JSValue::Undefined, &[num(1.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(tags(&cx, snk), vec!["first", "second", "third"]);
    }

    #[test]
    fn then_non_callable_passes_value_through() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[txt("x")]).unwrap();
        let q = call_m(&mut cx, &p, "then", &[num(99.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 1);
        assert_eq!(str_of(&val(&cx, &q)), "x");
    }

    #[test]
    fn then_forwards_rejection_when_handler_missing() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[txt("boom")]).unwrap();
        let q = call_m(&mut cx, &p, "then", &[num(1.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 2);
        assert_eq!(str_of(&val(&cx, &q)), "boom");
    }

    #[test]
    fn then_rejection_handler_recovers() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[num(1.0)]).unwrap();
        let add = add_fn(&mut cx, 1.0);
        let q = call_m(&mut cx, &p, "then", &[JSValue::Undefined, add]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 1);
        assert_eq!(val(&cx, &q).as_number(), Some(2.0));
    }

    #[test]
    fn then_handler_throw_rejects_successor() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let t = throw_fn(&mut cx, txt("oops"));
        let q = call_m(&mut cx, &p, "then", &[t]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 2);
        assert_eq!(err_kind(&cx, &val(&cx, &q)), "TypeError");
    }

    #[test]
    fn then_on_pending_settles_when_gate_opens() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let (p, resolve, _) = gate(&mut cx);
        let cb = tag_fn(&mut cx, snk, "late");
        let q = call_m(&mut cx, &p, "then", &[cb]).unwrap();
        assert_eq!(state(&cx, &q), 0);
        cx.call(resolve, JSValue::Undefined, &[num(5.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 1);
        assert_eq!(val(&cx, &q).as_number(), Some(5.0));
        assert_eq!(tags(&cx, snk), vec!["late"]);
    }

    #[test]
    fn deep_chain_drains_in_one_pass() {
        let mut cx = cx();
        let mut p = stat(&mut cx, "resolve", &[num(0.0)]).unwrap();
        for _ in 0..12 {
            let add = add_fn(&mut cx, 1.0);
            p = call_m(&mut cx, &p, "then", &[add]).unwrap();
        }
        drain(&mut cx);
        assert_eq!(val(&cx, &p).as_number(), Some(12.0));
    }

    #[test]
    fn then_receives_one_argument() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let spy = argc_fn(&mut cx, snk);
        call_m(&mut cx, &p, "then", &[spy]).unwrap();
        drain(&mut cx);
        assert_eq!(nth_in(&cx, snk, 0), "1");
    }

    // ————————————————————— catch —————————————————————

    #[test]
    fn catch_forwards_rejection_when_absent() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[txt("bad")]).unwrap();
        let q = call_m(&mut cx, &p, "catch", &[JSValue::Undefined]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 2);
        assert_eq!(str_of(&val(&cx, &q)), "bad");
    }

    #[test]
    fn catch_recovers_to_fulfilled() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[num(2.0)]).unwrap();
        let add = add_fn(&mut cx, 10.0);
        let q = call_m(&mut cx, &p, "catch", &[add]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 1);
        assert_eq!(val(&cx, &q).as_number(), Some(12.0));
    }

    #[test]
    fn catch_rethrow_stays_rejected() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[num(1.0)]).unwrap();
        let t = throw_fn(&mut cx, txt("b"));
        let q = call_m(&mut cx, &p, "catch", &[t]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 2);
        assert_eq!(err_kind(&cx, &val(&cx, &q)), "TypeError");
    }

    #[test]
    fn catch_skips_fulfillment() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let cb = tag_fn(&mut cx, snk, "never");
        let q = call_m(&mut cx, &p, "catch", &[cb]).unwrap();
        drain(&mut cx);
        assert_eq!(logged(&cx, snk), 0);
        assert_eq!(state(&cx, &q), 1);
    }

    #[test]
    fn catch_then_continues_chain() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[num(2.0)]).unwrap();
        let a = add_fn(&mut cx, 20.0);
        let q = call_m(&mut cx, &p, "catch", &[a]).unwrap();
        let b = add_fn(&mut cx, 1.0);
        let r = call_m(&mut cx, &q, "then", &[b]).unwrap();
        drain(&mut cx);
        assert_eq!(val(&cx, &r).as_number(), Some(23.0));
    }

    #[test]
    fn proto_methods_reject_bad_receivers() {
        let mut cx = cx();
        let proto = JSValue::Object(cx.realm().promise_proto);
        for m in ["then", "catch", "finally"] {
            let f = cx.get(proto.clone(), txt(m)).unwrap();
            match cx.call(f, num(1.0), &[]) {
                Err(e) => assert_eq!(err_kind_of(&cx, &e), "TypeError", "{m}"),
                Ok(_) => panic!("non-promise receiver accepted by {m}"),
            }
        }
    }

    // ————————————————————— finally —————————————————————

    #[test]
    fn finally_runs_before_downstream_then() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let fin = tag_fn(&mut cx, snk, "fin");
        let q = call_m(&mut cx, &p, "finally", &[fin]).unwrap();
        let nxt = tag_fn(&mut cx, snk, "then");
        call_m(&mut cx, &q, "then", &[nxt]).unwrap();
        drain(&mut cx);
        assert_eq!(tags(&cx, snk), vec!["fin", "then"]);
    }

    #[test]
    fn finally_passes_value_through() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[txt("keep")]).unwrap();
        let fin = const_fn(&mut cx, txt("ignored"));
        let q = call_m(&mut cx, &p, "finally", &[fin]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 1);
        assert_eq!(str_of(&val(&cx, &q)), "keep");
    }

    #[test]
    fn finally_callback_gets_no_arguments() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let spy = argc_fn(&mut cx, snk);
        call_m(&mut cx, &p, "finally", &[spy]).unwrap();
        drain(&mut cx);
        assert_eq!(nth_in(&cx, snk, 0), "0");
    }

    #[test]
    fn finally_rejects_when_callback_throws_on_fulfillment() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let fin = throw_fn(&mut cx, txt("late"));
        let q = call_m(&mut cx, &p, "finally", &[fin]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 2);
        assert_eq!(err_kind(&cx, &val(&cx, &q)), "TypeError");
    }

    #[test]
    fn finally_preserves_original_rejection() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[txt("orig")]).unwrap();
        let fin = const_fn(&mut cx, JSValue::Undefined);
        let q = call_m(&mut cx, &p, "finally", &[fin]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 2);
        assert_eq!(str_of(&val(&cx, &q)), "orig");
    }

    #[test]
    fn finally_overrides_rejection_when_callback_throws() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[txt("orig")]).unwrap();
        let fin = throw_fn(&mut cx, txt("new"));
        let q = call_m(&mut cx, &p, "finally", &[fin]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 2);
        assert_eq!(err_kind(&cx, &val(&cx, &q)), "TypeError");
    }

    #[test]
    fn finally_then_recover_keeps_replacement_value() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[txt("orig")]).unwrap();
        let fin = const_fn(&mut cx, JSValue::Undefined);
        let q = call_m(&mut cx, &p, "finally", &[fin]).unwrap();
        let c = const_fn(&mut cx, txt("rescued"));
        let r = call_m(&mut cx, &q, "catch", &[c]).unwrap();
        drain(&mut cx);
        assert_eq!(str_of(&val(&cx, &r)), "rescued");
    }

    #[test]
    fn finally_returning_pending_promise_delays_settlement() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[txt("keep")]).unwrap();
        let (g, gres, _) = gate(&mut cx);
        let fin = const_fn(&mut cx, g.clone());
        let q = call_m(&mut cx, &p, "finally", &[fin]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 0);
        cx.call(gres, JSValue::Undefined, &[]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 1);
        assert_eq!(str_of(&val(&cx, &q)), "keep");
    }

    #[test]
    fn finally_rejected_thenable_replaces_reason() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[txt("orig")]).unwrap();
        let (g, _, grej) = gate(&mut cx);
        let fin = const_fn(&mut cx, g.clone());
        let q = call_m(&mut cx, &p, "finally", &[fin]).unwrap();
        drain(&mut cx);
        cx.call(grej, JSValue::Undefined, &[txt("gate")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 2);
        assert_eq!(str_of(&val(&cx, &q)), "gate");
    }

    #[test]
    fn finally_fulfilled_thenable_reraises_original_reason() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[txt("orig")]).unwrap();
        let done = stat(&mut cx, "resolve", &[txt("ignored")]).unwrap();
        let fin = const_fn(&mut cx, done);
        let q = call_m(&mut cx, &p, "finally", &[fin]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q), 2);
        assert_eq!(str_of(&val(&cx, &q)), "orig");
    }

    #[test]
    fn finally_non_callable_passes_both_sides() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let q = call_m(&mut cx, &p, "finally", &[JSValue::Undefined]).unwrap();
        let r = call_m(&mut cx, &q, "finally", &[JSValue::Null]).unwrap();
        drain(&mut cx);
        assert_eq!(val(&cx, &r).as_number(), Some(1.0));
        let p2 = stat(&mut cx, "reject", &[txt("z")]).unwrap();
        let q2 = call_m(&mut cx, &p2, "finally", &[num(7.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &q2), 2);
        assert_eq!(str_of(&val(&cx, &q2)), "z");
    }

    #[test]
    fn finally_then_chain_keeps_value_across_ticks() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[num(3.0)]).unwrap();
        let fin = tag_fn(&mut cx, snk, "fin");
        let q = call_m(&mut cx, &p, "finally", &[fin]).unwrap();
        let add = add_fn(&mut cx, 1.0);
        let r = call_m(&mut cx, &q, "then", &[add]).unwrap();
        drain(&mut cx);
        assert_eq!(tags(&cx, snk), vec!["fin"]);
        assert_eq!(val(&cx, &r).as_number(), Some(4.0));
    }

    // ————————————————————— all —————————————————————

    #[test]
    fn all_of_empty_fulfills_empty_array() {
        let mut cx = cx();
        let in0 = arr(&mut cx, &[]);
        let p = stat(&mut cx, "all", &[in0]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 1);
        assert_eq!(cx.array_len(val(&cx, &p).as_object().unwrap()), 0u32);
    }

    #[test]
    fn all_keeps_index_order() {
        let mut cx = cx();
        let a = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let b = stat(&mut cx, "resolve", &[num(2.0)]).unwrap();
        let in0 = arr(&mut cx, &[b, a]);
        let p = stat(&mut cx, "all", &[in0]).unwrap();
        drain(&mut cx);
        assert_eq!(nth_str(&cx, &val(&cx, &p), 0), "2");
        assert_eq!(nth_str(&cx, &val(&cx, &p), 1), "1");
    }

    #[test]
    fn all_waits_for_slowest() {
        let mut cx = cx();
        let fast = stat(&mut cx, "resolve", &[txt("fast")]).unwrap();
        let (slow, sres, _) = gate(&mut cx);
        let in0 = arr(&mut cx, &[fast, slow]);
        let p = stat(&mut cx, "all", &[in0]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 0);
        cx.call(sres, JSValue::Undefined, &[txt("slow")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 1);
        assert_eq!(nth_str(&cx, &val(&cx, &p), 1), "slow");
    }

    #[test]
    fn all_rejects_with_first_reason() {
        let mut cx = cx();
        let ok = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let bad = stat(&mut cx, "reject", &[txt("first")]).unwrap();
        let in0 = arr(&mut cx, &[ok, bad]);
        let p = stat(&mut cx, "all", &[in0]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 2);
        assert_eq!(str_of(&val(&cx, &p)), "first");
    }

    #[test]
    fn all_ignores_later_rejections() {
        let mut cx = cx();
        let (a, _, arej) = gate(&mut cx);
        let (b, _, brej) = gate(&mut cx);
        let in0 = arr(&mut cx, &[a, b]);
        let p = stat(&mut cx, "all", &[in0]).unwrap();
        cx.call(arej, JSValue::Undefined, &[txt("A")]).unwrap();
        drain(&mut cx);
        cx.call(brej, JSValue::Undefined, &[txt("B")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 2);
        assert_eq!(str_of(&val(&cx, &p)), "A");
    }

    #[test]
    fn all_adopts_thenables() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Fulfill, num(8.0));
        let in0 = arr(&mut cx, &[th]);
        let p = stat(&mut cx, "all", &[in0]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 1);
        assert_eq!(nth_str(&cx, &val(&cx, &p), 0), "8");
    }

    #[test]
    fn all_resolves_plain_values() {
        let mut cx = cx();
        let in0 = arr(&mut cx, &[num(1.0), JSValue::TRUE, JSValue::Null]);
        let p = stat(&mut cx, "all", &[in0]).unwrap();
        drain(&mut cx);
        assert_eq!(elems_of(&cx, &val(&cx, &p)).len(), 3);
        assert!(elems_of(&cx, &val(&cx, &p))[2].is_null());
    }

    #[test]
    fn all_non_iterable_rejects_type_error() {
        let mut cx = cx();
        let p = stat(&mut cx, "all", &[num(1.0)]).unwrap();
        assert_eq!(state(&cx, &p), 2);
        assert_eq!(err_kind(&cx, &val(&cx, &p)), "TypeError");
    }

    #[test]
    fn all_accepts_custom_iterator() {
        let mut cx = cx();
        let a = arr(&mut cx, &[num(1.0), num(2.0)]);
        let it = make_simple_array_iterator(&mut cx, a);
        let p = stat(&mut cx, "all", &[it]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 1);
        assert_eq!(cx.array_len(val(&cx, &p).as_object().unwrap()), 2u32);
    }

    #[test]
    fn all_result_is_a_fresh_array() {
        let mut cx = cx();
        let in0 = arr(&mut cx, &[num(1.0)]);
        let p = stat(&mut cx, "all", &[in0.clone()]).unwrap();
        drain(&mut cx);
        let out = val(&cx, &p);
        assert!(!same(&out, &in0));
        assert_eq!(cx.array_len(out.as_object().unwrap()), 1u32);
    }

    #[test]
    fn all_rejects_when_a_thenable_rejects() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Reject, txt("nope"));
        let in0 = arr(&mut cx, &[th]);
        let p = stat(&mut cx, "all", &[in0]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 2);
        assert_eq!(str_of(&val(&cx, &p)), "nope");
    }

    // ————————————————————— allSettled —————————————————————

    #[test]
    fn all_settled_record_shape() {
        let mut cx = cx();
        let ok = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let bad = stat(&mut cx, "reject", &[txt("why")]).unwrap();
        let in0 = arr(&mut cx, &[ok, bad]);
        let p = stat(&mut cx, "allSettled", &[in0]).unwrap();
        drain(&mut cx);
        let recs = elems_of(&cx, &val(&cx, &p));
        assert_eq!(str_of(&cx.get(recs[0].clone(), txt("status")).unwrap()), "fulfilled");
        assert_eq!(cx.get(recs[0].clone(), txt("value")).unwrap().as_number(), Some(1.0));
        assert!(!cx.has(recs[0].clone(), txt("reason")).unwrap());
        assert_eq!(str_of(&cx.get(recs[1].clone(), txt("status")).unwrap()), "rejected");
        assert_eq!(str_of(&cx.get(recs[1].clone(), txt("reason")).unwrap()), "why");
        assert!(!cx.has(recs[1].clone(), txt("value")).unwrap());
    }

    #[test]
    fn all_settled_records_have_two_keys() {
        let mut cx = cx();
        let in0 = arr(&mut cx, &[num(4.0), JSValue::Null]);
        let p = stat(&mut cx, "allSettled", &[in0]).unwrap();
        drain(&mut cx);
        let recs = elems_of(&cx, &val(&cx, &p));
        assert_eq!(cx.own_keys(recs[0].as_object().unwrap()).len(), 2);
        assert_eq!(cx.own_keys(recs[1].as_object().unwrap()).len(), 2);
    }

    #[test]
    fn all_settled_of_empty() {
        let mut cx = cx();
        let in0 = arr(&mut cx, &[]);
        let p = stat(&mut cx, "allSettled", &[in0]).unwrap();
        drain(&mut cx);
        assert_eq!(cx.array_len(val(&cx, &p).as_object().unwrap()), 0u32);
    }

    #[test]
    fn all_settled_waits_for_every_member() {
        let mut cx = cx();
        let (a, _, arej) = gate(&mut cx);
        let (b, bres, _) = gate(&mut cx);
        let in0 = arr(&mut cx, &[a, b]);
        let p = stat(&mut cx, "allSettled", &[in0]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 0);
        cx.call(arej, JSValue::Undefined, &[txt("x")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 0);
        cx.call(bres, JSValue::Undefined, &[num(9.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 1);
        let recs = elems_of(&cx, &val(&cx, &p));
        assert_eq!(str_of(&cx.get(recs[0].clone(), txt("status")).unwrap()), "rejected");
        assert_eq!(str_of(&cx.get(recs[1].clone(), txt("status")).unwrap()), "fulfilled");
    }

    #[test]
    fn all_settled_keeps_index_order() {
        let mut cx = cx();
        let (a, _, arej) = gate(&mut cx);
        let (b, bres, _) = gate(&mut cx);
        let in0 = arr(&mut cx, &[a, b]);
        let p = stat(&mut cx, "allSettled", &[in0]).unwrap();
        cx.call(bres, JSValue::Undefined, &[num(2.0)]).unwrap();
        cx.call(arej, JSValue::Undefined, &[txt("a")]).unwrap();
        drain(&mut cx);
        let recs = elems_of(&cx, &val(&cx, &p));
        assert_eq!(str_of(&cx.get(recs[0].clone(), txt("status")).unwrap()), "rejected");
        assert_eq!(cx.get(recs[1].clone(), txt("value")).unwrap().as_number(), Some(2.0));
    }

    #[test]
    fn all_settled_plain_values_are_fulfilled() {
        let mut cx = cx();
        let in0 = arr(&mut cx, &[txt("v")]);
        let p = stat(&mut cx, "allSettled", &[in0]).unwrap();
        drain(&mut cx);
        let recs = elems_of(&cx, &val(&cx, &p));
        assert_eq!(str_of(&cx.get(recs[0].clone(), txt("value")).unwrap()), "v");
    }

    #[test]
    fn all_settled_non_iterable_rejects() {
        let mut cx = cx();
        let p = stat(&mut cx, "allSettled", &[JSValue::Null]).unwrap();
        assert_eq!(state(&cx, &p), 2);
    }

    // ————————————————————— race —————————————————————

    #[test]
    fn race_first_fulfillment_wins() {
        let mut cx = cx();
        let (slow, _, _) = gate(&mut cx);
        let fast = stat(&mut cx, "resolve", &[txt("fast")]).unwrap();
        let in0 = arr(&mut cx, &[slow, fast]);
        let p = stat(&mut cx, "race", &[in0]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 1);
        assert_eq!(str_of(&val(&cx, &p)), "fast");
    }

    #[test]
    fn race_first_rejection_wins() {
        let mut cx = cx();
        let (a, _, _) = gate(&mut cx);
        let (b, _, brej) = gate(&mut cx);
        let in0 = arr(&mut cx, &[a, b]);
        let p = stat(&mut cx, "race", &[in0]).unwrap();
        cx.call(brej, JSValue::Undefined, &[txt("B")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 2);
        assert_eq!(str_of(&val(&cx, &p)), "B");
    }

    #[test]
    fn race_later_settlement_cannot_change_result() {
        let mut cx = cx();
        let (a, ares, _) = gate(&mut cx);
        let (b, _, brej) = gate(&mut cx);
        let in0 = arr(&mut cx, &[a, b]);
        let p = stat(&mut cx, "race", &[in0]).unwrap();
        cx.call(brej, JSValue::Undefined, &[txt("B")]).unwrap();
        drain(&mut cx);
        cx.call(ares, JSValue::Undefined, &[txt("A")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 2);
        assert_eq!(str_of(&val(&cx, &p)), "B");
    }

    #[test]
    fn race_of_empty_never_settles() {
        let mut cx = cx();
        let in0 = arr(&mut cx, &[]);
        let p = stat(&mut cx, "race", &[in0]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 0);
    }

    #[test]
    fn race_non_iterable_rejects() {
        let mut cx = cx();
        let p = stat(&mut cx, "race", &[num(0.0)]).unwrap();
        assert_eq!(state(&cx, &p), 2);
    }

    #[test]
    fn race_adopts_thenables() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Fulfill, num(6.0));
        let in0 = arr(&mut cx, &[th]);
        let p = stat(&mut cx, "race", &[in0]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 1);
        assert_eq!(val(&cx, &p).as_number(), Some(6.0));
    }

    // ————————————————————— any —————————————————————

    #[test]
    fn any_first_fulfillment_wins() {
        let mut cx = cx();
        let bad = stat(&mut cx, "reject", &[txt("e1")]).unwrap();
        let good = stat(&mut cx, "resolve", &[txt("ok")]).unwrap();
        let in0 = arr(&mut cx, &[bad, good]);
        let p = stat(&mut cx, "any", &[in0]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 1);
        assert_eq!(str_of(&val(&cx, &p)), "ok");
    }

    #[test]
    fn any_ignores_rejections_while_one_pends() {
        let mut cx = cx();
        let (a, _, arej) = gate(&mut cx);
        let (b, _, _) = gate(&mut cx);
        let in0 = arr(&mut cx, &[a, b]);
        let p = stat(&mut cx, "any", &[in0]).unwrap();
        cx.call(arej, JSValue::Undefined, &[txt("A")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 0);
    }

    #[test]
    fn any_fulfillment_beats_pending_rejections() {
        let mut cx = cx();
        let (a, _, arej) = gate(&mut cx);
        let good = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let in0 = arr(&mut cx, &[a, good]);
        let p = stat(&mut cx, "any", &[in0]).unwrap();
        cx.call(arej, JSValue::Undefined, &[txt("A")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 1);
    }

    #[test]
    fn any_all_rejected_rejects_aggregate_error() {
        let mut cx = cx();
        let (a, _, arej) = gate(&mut cx);
        let (b, _, brej) = gate(&mut cx);
        let in0 = arr(&mut cx, &[a, b]);
        let p = stat(&mut cx, "any", &[in0]).unwrap();
        cx.call(arej, JSValue::Undefined, &[txt("A")]).unwrap();
        cx.call(brej, JSValue::Undefined, &[txt("B")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 2);
        let reason = val(&cx, &p);
        assert_eq!(err_kind(&cx, &reason), "AggregateError");
        let msg = cx.get(reason.clone(), txt("message")).unwrap();
        assert_eq!(str_of(&msg), "All promises were rejected");
        let errs = cx.get(reason, txt("errors")).unwrap();
        assert_eq!(nth_str(&cx, &errs, 0), "A");
        assert_eq!(nth_str(&cx, &errs, 1), "B");
    }

    #[test]
    fn any_aggregate_keeps_reason_identity() {
        let mut cx = cx();
        let e1 = cx.new_plain();
        let e2 = cx.new_plain();
        let r1 = stat(&mut cx, "reject", &[e1.clone()]).unwrap();
        let r2 = stat(&mut cx, "reject", &[e2.clone()]).unwrap();
        let in0 = arr(&mut cx, &[r1, r2]);
        let p = stat(&mut cx, "any", &[in0]).unwrap();
        drain(&mut cx);
        let errs = cx.get(val(&cx, &p), txt("errors")).unwrap();
        let el = elems_of(&cx, &errs);
        assert!(same(&el[0], &e1));
        assert!(same(&el[1], &e2));
    }

    #[test]
    fn any_single_rejection_aggregates() {
        let mut cx = cx();
        let (a, _, arej) = gate(&mut cx);
        let in0 = arr(&mut cx, &[a]);
        let p = stat(&mut cx, "any", &[in0]).unwrap();
        cx.call(arej, JSValue::Undefined, &[txt("only")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 2);
        let errs = cx.get(val(&cx, &p), txt("errors")).unwrap();
        assert_eq!(cx.array_len(errs.as_object().unwrap()), 1u32);
    }

    #[test]
    fn any_of_empty_never_settles() {
        let mut cx = cx();
        let in0 = arr(&mut cx, &[]);
        let p = stat(&mut cx, "any", &[in0]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 0);
    }

    #[test]
    fn any_non_iterable_rejects_type_error() {
        let mut cx = cx();
        let p = stat(&mut cx, "any", &[JSValue::Undefined]).unwrap();
        assert_eq!(state(&cx, &p), 2);
        assert_eq!(err_kind(&cx, &val(&cx, &p)), "TypeError");
    }

    #[test]
    fn any_late_fulfillment_after_aggregate_is_ignored() {
        let mut cx = cx();
        let (a, ares, arej) = gate(&mut cx);
        let (b, _, brej) = gate(&mut cx);
        let in0 = arr(&mut cx, &[a, b]);
        let p = stat(&mut cx, "any", &[in0]).unwrap();
        cx.call(brej, JSValue::Undefined, &[txt("B")]).unwrap();
        cx.call(arej, JSValue::Undefined, &[txt("A")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 2);
        cx.call(ares, JSValue::Undefined, &[num(1.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, &p), 2);
    }

    #[test]
    fn any_of_plain_values_fulfills_with_first() {
        let mut cx = cx();
        let in0 = arr(&mut cx, &[num(1.0), num(2.0)]);
        let p = stat(&mut cx, "any", &[in0]).unwrap();
        drain(&mut cx);
        assert_eq!(val(&cx, &p).as_number(), Some(1.0));
    }

    // ————————————————————— microtask plumbing —————————————————————

    #[test]
    fn jobs_drain_fifo() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        for _ in 0..3 {
            let rec = tag_fn(&mut cx, snk, "job");
            cx.enqueue_job(crate::context::Job { callback: rec, this: JSValue::Undefined, args: vec![], cap: None });
        }
        cx.run_jobs().unwrap();
        assert_eq!(logged(&cx, snk), 3);
    }

    #[test]
    fn reaction_precedes_later_enqueued_job() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[JSValue::Undefined]).unwrap();
        let cb = tag_fn(&mut cx, snk, "reaction");
        call_m(&mut cx, &p, "then", &[cb]).unwrap();
        let peer = tag_fn(&mut cx, snk, "peer");
        cx.enqueue_job(crate::context::Job { callback: peer, this: JSValue::Undefined, args: vec![], cap: None });
        cx.run_jobs().unwrap();
        cx.run_jobs().unwrap();
        assert_eq!(tags(&cx, snk), vec!["reaction", "peer"]);
    }

    #[test]
    fn queue_is_quiet_after_draining() {
        let mut cx = cx();
        let in0 = arr(&mut cx, &[num(1.0)]);
        let _p = stat(&mut cx, "all", &[in0]).unwrap();
        assert!(cx.has_jobs());
        drain(&mut cx);
        assert!(!cx.has_jobs());
    }

    #[test]
    fn settled_resolve_enqueues_nothing() {
        let mut cx = cx();
        let _p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        assert!(!cx.has_jobs());
    }

    #[test]
    fn combinator_chains_through_jobs() {
        let mut cx = cx();
        let in0 = arr(&mut cx, &[num(1.0), num(2.0)]);
        let p = stat(&mut cx, "all", &[in0]).unwrap();
        let add = add_fn(&mut cx, 100.0);
        let q = call_m(&mut cx, &p, "then", &[add]).unwrap();
        drain(&mut cx);
        // add on an array value returns 100 (arg had no number) but must be fulfilled
        assert_eq!(state(&cx, &q), 1);
    }

    // ————————————————————— shared iterator helper —————————————————————

    #[test]
    fn simple_iterator_visits_every_value() {
        let mut cx = cx();
        let a = arr(&mut cx, &[num(1.0), num(2.0), num(3.0)]);
        let it = make_simple_array_iterator(&mut cx, a);
        let io = it.as_object().unwrap();
        let mut seen = Vec::new();
        while let Some(v) = cx.iter_step(io).unwrap() {
            seen.push(v.as_number().unwrap());
        }
        assert_eq!(seen, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn simple_iterator_returns_itself() {
        let mut cx = cx();
        let a = arr(&mut cx, &[num(1.0)]);
        let it = make_simple_array_iterator(&mut cx, a);
        let m = cx.get(it.clone(), cx.realm().wks.iterator.clone()).unwrap();
        let again = cx.call(m, it.clone(), &[]).unwrap();
        assert!(same(&it, &again));
    }

    #[test]
    fn simple_iterator_prototype_is_iterator_proto() {
        let mut cx = cx();
        let a = arr(&mut cx, &[]);
        let it = make_simple_array_iterator(&mut cx, a);
        let p = cx.heap.proto_of(it.as_object().unwrap()).flatten().unwrap();
        assert_eq!(p, cx.realm().iterator_proto);
    }
}
