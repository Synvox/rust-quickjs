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

use crate::context::{Context, NativeFn, Realm};
use crate::error::{JsError, JsResult};
use crate::object::{JSObject, ObjectData, Prop, PropFlags, PropKey};
use crate::runtime::Flow;
use crate::value::{Atom, JSValue};
use std::rc::Rc;

// ——————————————————————————————————————————————————————————— helpers ———

/// Exact object identity (`JSObject` carries index + generation).
#[inline]
fn same(a: &JSValue, b: &JSValue) -> bool {
    match (a, b) {
        (JSValue::Object(x), JSValue::Object(y)) => x == y,
        (JSValue::Symbol(x), JSValue::Symbol(y)) => x == y,
        _ => false,
    }
}

#[inline]
fn key(cx: &mut Context, s: &str) -> PropKey {
    PropKey::from_atom(cx.intern(s))
}

/// Read a hidden data slot (atoms compare by content; no interning needed).
fn read_hidden(cx: &Context, o: JSObject, name: &str) -> JSValue {
    match cx.heap.own_prop(o, &PropKey::from_atom(Atom::from(name))) {
        Some(Prop::Data { value, .. }) => value.clone(),
        _ => JSValue::Undefined,
    }
}

fn write_hidden(cx: &mut Context, o: JSObject, name: &str, v: JSValue) {
    let k = key(cx, name);
    cx.define_value(o, k, v, PropFlags::HIDDEN);
}

fn flag(cx: &mut Context, o: JSObject, name: &str) {
    write_hidden(cx, o, name, JSValue::TRUE);
}

fn is_flagged(cx: &Context, o: JSObject, name: &str) -> bool {
    Context::to_boolean(read_hidden(cx, o, name))
}

/// Counter bump in place; returns the new value.
fn bump(cx: &mut Context, cap: JSObject, name: &str, by: f64) -> JsResult<f64> {
    let cur = cx.to_number(read_hidden(cx, cap, name))?;
    let next = cur + by;
    cx.set(
        JSValue::Object(cap),
        JSValue::from(name),
        JSValue::from(next),
        false,
    )?;
    Ok(next)
}

/// Append to a dense array (internal ⇒ non-strict set).
fn push_elem(cx: &mut Context, arr: JSObject, v: JSValue) -> JsResult<()> {
    let n = cx.array_len(arr);
    cx.set(
        JSValue::Object(arr),
        JSValue::from(Rc::<str>::from(n.to_string())),
        v,
        false,
    )
}

/// Write a dense slot by index.
fn set_elem(cx: &mut Context, arr: JSObject, i: usize, v: JSValue) -> JsResult<()> {
    cx.set(
        JSValue::Object(arr),
        JSValue::from(Rc::<str>::from(i.to_string())),
        v,
        false,
    )
}

/// The value a rejected promise carries when the engine raised `e`.
fn to_thrown(cx: &mut Context, e: JsError) -> JSValue {
    match e {
        JsError::Throw(t) => t.0,
        JsError::Type(m) => cx.new_error("TypeError", &m),
        JsError::Range(m) => cx.new_error("RangeError", &m),
        JsError::Reference(m) => cx.new_error("ReferenceError", &m),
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
        _ => Err(cx.throw_err(
            "TypeError",
            "Promise.prototype method requires a Promise receiver",
        )),
    }
}

#[inline]
fn is_promise(cx: &Context, v: JSValue) -> bool {
    matches!(
        v.as_object().and_then(|o| cx.heap.get(o)),
        Some(ObjectData::Promise { .. })
    )
}

fn is_thenable(cx: &mut Context, v: JSValue) -> JsResult<bool> {
    if !v.is_object() {
        return Ok(false);
    }
    let then = cx.get(v.clone(), JSValue::from("then"))?;
    Ok(then.as_object().map_or(false, |t| cx.is_callable(t)))
}

/// Aggregate capability: target promise + result array + countdown.
fn sink_cap(cx: &mut Context, p: JSObject) -> JSObject {
    let o = cx.new_plain().as_object().unwrap();
    write_hidden(cx, o, "$p", JSValue::Object(p));
    write_hidden(cx, o, "$sink", cx.new_array_of(Vec::new()));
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
    cx.define_value(
        o,
        key(cx, "status"),
        JSValue::from(if rejected { "rejected" } else { "fulfilled" }),
        PropFlags::DEFAULT,
    );
    let vk = key(cx, if rejected { "reason" } else { "value" });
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
        if let Some(po) = read_hidden(cx, cap, "$p").as_object() {
            let snapshot = read_hidden(cx, cap, "$sink");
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
fn slot_fulfill_tramp(
    cx: &mut Context,
    _this: JSValue,
    args: &[JSValue],
    f: JSObject,
) -> JsResult<JSValue> {
    let (d, cap) = match hook_data(cx, f) {
        Some(p) => p,
        None => return Ok(JSValue::Undefined),
    };
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    let val = if is_flagged(cx, d, "$settled") {
        settled_record(cx, false, v)
    } else {
        v
    };
    put_slot(cx, cap, d, val)
}

/// Aggregate rejection: `allSettled` boxes it into its slot; `all` rejects once.
fn slot_reject_tramp(
    cx: &mut Context,
    _this: JSValue,
    args: &[JSValue],
    f: JSObject,
) -> JsResult<JSValue> {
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
        if let Some(po) = read_hidden(cx, cap, "$p").as_object() {
            cx.settle(po, false, reason)?;
        }
        return Ok(JSValue::Undefined);
    }
    put_slot(cx, cap, d, settled_record(cx, true, reason))
}

/// `race` / `any` first-settlement hook: `$reject` flips the polarity.
fn first_settle_tramp(
    cx: &mut Context,
    _this: JSValue,
    args: &[JSValue],
    f: JSObject,
) -> JsResult<JSValue> {
    let (d, cap) = match hook_data(cx, f) {
        Some(p) => p,
        None => return Ok(JSValue::Undefined),
    };
    if is_flagged(cx, cap, "$done") {
        return Ok(JSValue::Undefined);
    }
    flag(cx, cap, "$done");
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    if let Some(po) = read_hidden(cx, cap, "$p").as_object() {
        cx.settle(po, !is_flagged(cx, d, "$reject"), v)?;
    }
    Ok(JSValue::Undefined)
}

/// `any` rejection hook: accumulate reasons, then reject with an
/// `AggregateError` once every tracked promise has rejected.
fn any_reject_tramp(
    cx: &mut Context,
    _this: JSValue,
    args: &[JSValue],
    f: JSObject,
) -> JsResult<JSValue> {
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
    push_elem(
        cx,
        errs,
        args.first().cloned().unwrap_or(JSValue::Undefined),
    )?;
    let rem = bump(cx, cap, "$remaining", -1.0)?;
    if rem <= 0.0 {
        flag(cx, cap, "$done");
        let agg = cx.new_error("AggregateError", "All promises were rejected");
        if let Some(ao) = agg.as_object() {
            // `errors` snapshots the accumulated reasons
            let snapshot = cx.new_array_of(cx.array_elems(errs));
            cx.define_value(ao, key(cx, "errors"), snapshot, PropFlags::HIDDEN);
        }
        if let Some(po) = read_hidden(cx, cap, "$p").as_object() {
            cx.settle(po, false, agg)?;
        }
    }
    Ok(JSValue::Undefined)
}

/// Fulfil `$p` with the captured `$value`: `finally` passthrough, released
/// once the callback's own promise has settled.
fn passthrough_tramp(
    cx: &mut Context,
    _this: JSValue,
    _args: &[JSValue],
    f: JSObject,
) -> JsResult<JSValue> {
    let d = match cx.fn_data(f).as_object() {
        Some(o) => o,
        None => return Ok(JSValue::Undefined),
    };
    if let Some(po) = read_hidden(cx, d, "$p").as_object() {
        let v = read_hidden(cx, d, "$value");
        cx.settle(po, true, v)?;
    }
    Ok(JSValue::Undefined)
}

/// Reject `$p` with the captured `$value`: re-raise the original reason after
/// a `finally` callback's promise fulfilled.
fn reraise_tramp(
    cx: &mut Context,
    _this: JSValue,
    _args: &[JSValue],
    f: JSObject,
) -> JsResult<JSValue> {
    let d = match cx.fn_data(f).as_object() {
        Some(o) => o,
        None => return Ok(JSValue::Undefined),
    };
    if let Some(po) = read_hidden(cx, d, "$p").as_object() {
        let v = read_hidden(cx, d, "$value");
        cx.settle(po, false, v)?;
    }
    Ok(JSValue::Undefined)
}

/// Settle `$p` with the argument a foreign thenable handed us (`finally`);
/// `$resolve` marks the positive side.
fn settle_with_arg_tramp(
    cx: &mut Context,
    _this: JSValue,
    args: &[JSValue],
    f: JSObject,
) -> JsResult<JSValue> {
    let d = match cx.fn_data(f).as_object() {
        Some(o) => o,
        None => return Ok(JSValue::Undefined),
    };
    if let Some(po) = read_hidden(cx, d, "$p").as_object() {
        let v = args.first().cloned().unwrap_or(JSValue::Undefined);
        cx.settle(po, is_flagged(cx, d, "$resolve"), v)?;
    }
    Ok(JSValue::Undefined)
}

/// `finally` on fulfillment: run `fn`, wait out a thenable result, then hand
/// the original value straight through.
fn finally_fulfilled_tramp(
    cx: &mut Context,
    _this: JSValue,
    args: &[JSValue],
    f: JSObject,
) -> JsResult<JSValue> {
    let d = match cx.fn_data(f).as_object() {
        Some(o) => o,
        None => return Ok(JSValue::Undefined),
    };
    let arg = args.first().cloned().unwrap_or(JSValue::Undefined);
    let fnv = read_hidden(cx, d, "$fn");
    match cx.call(fnv, JSValue::Undefined, &[]) {
        Ok(v) => {
            if is_thenable(cx, v)? {
                // hold the passthrough until the callback's promise settles
                let (inner, _, _) = cx.new_promise();
                let pf = cx.new_plain().as_object().unwrap();
                write_hidden(cx, pf, "$p", JSValue::Object(inner));
                write_hidden(cx, pf, "$value", arg);
                let on_f = cx.new_native_fn(
                    "finally.passthrough",
                    0,
                    passthrough_tramp,
                    JSValue::Object(pf),
                );
                let pr = cx.new_plain().as_object().unwrap();
                write_hidden(cx, pr, "$p", JSValue::Object(inner));
                flag(cx, pr, "$reject");
                let on_r = cx.new_native_fn(
                    "finally.thenable",
                    1,
                    settle_with_arg_tramp,
                    JSValue::Object(pr),
                );
                let then = cx.get(v.clone(), JSValue::from("then"))?;
                cx.call(then, v, &[on_f, on_r])?;
                return Ok(JSValue::Object(inner));
            }
            Ok(arg)
        }
        Err(e) => Err(e),
    }
}

/// `finally` on rejection: run `fn`; a throw (or a rejecting thenable result)
/// replaces the reason, otherwise the original reason re-raises.
fn finally_rejected_tramp(
    cx: &mut Context,
    _this: JSValue,
    args: &[JSValue],
    f: JSObject,
) -> JsResult<JSValue> {
    let d = match cx.fn_data(f).as_object() {
        Some(o) => o,
        None => return Err(cx.throw_err("TypeError", "finally receiver lost")),
    };
    let reason = args.first().cloned().unwrap_or(JSValue::Undefined);
    let fnv = read_hidden(cx, d, "$fn");
    match cx.call(fnv, JSValue::Undefined, &[]) {
        Ok(v) => {
            if is_thenable(cx, v)? {
                let (inner, _, _) = cx.new_promise();
                // callback's promise fulfilled -> re-raise the ORIGINAL reason
                let pf = cx.new_plain().as_object().unwrap();
                write_hidden(cx, pf, "$p", JSValue::Object(inner));
                write_hidden(cx, pf, "$value", reason);
                flag(cx, pf, "$reject");
                let on_f =
                    cx.new_native_fn("finally.reraise", 0, reraise_tramp, JSValue::Object(pf));
                // callback's promise rejected -> the NEW reason wins
                let pr = cx.new_plain().as_object().unwrap();
                write_hidden(cx, pr, "$p", JSValue::Object(inner));
                let on_r = cx.new_native_fn(
                    "finally.thenable",
                    1,
                    settle_with_arg_tramp,
                    JSValue::Object(pr),
                );
                let then = cx.get(v.clone(), JSValue::from("then"))?;
                cx.call(then, v, &[on_f, on_r])?;
                return Ok(JSValue::Object(inner));
            }
            Err(JsError::throw(reason))
        }
        Err(e) => Err(e),
    }
}

// ————————————————————————————————————————— constructor / prototype ———

/// `new Promise(executor)`: a non-callable executor is a TypeError; the
/// executor runs synchronously with `(resolve, reject)`; a throwing executor
/// rejects the new promise.
fn promise_ctor(
    cx: &mut Context,
    _inst: JSObject,
    args: &[JSValue],
    _f: JSObject,
) -> JsResult<JSValue> {
    let executor = args.first().cloned().unwrap_or(JSValue::Undefined);
    match executor.as_object() {
        Some(o) if cx.is_callable(o) => {}
        _ => return Err(cx.throw_err("TypeError", "Promise resolver is not a function")),
    }
    let (po, resolve, reject) = cx.new_promise();
    if let Err(e) = cx.call(executor, JSValue::Null, &[resolve, reject]) {
        cx.settle(po, false, to_thrown(cx, e))?;
    }
    Ok(JSValue::Object(po))
}

/// A handler slot: only callable values pass through as reactions; anything
/// else (missing or non-callable) becomes `Undefined`, which `Context::then`
/// settles directly — the spec's identity pass-through — rather than
/// enqueueing a call that would throw.
fn handler_slot(cx: &Context, args: &[JSValue], i: usize) -> JSValue {
    match args.get(i) {
        Some(v @ JSValue::Object(o)) if cx.is_callable(*o) => v.clone(),
        _ => JSValue::Undefined,
    }
}

fn promise_then(
    cx: &mut Context,
    this: JSValue,
    args: &[JSValue],
    _f: JSObject,
) -> JsResult<JSValue> {
    let po = this_promise(cx, this)?;
    let on_f = handler_slot(cx, args, 0);
    let on_r = handler_slot(cx, args, 1);
    cx.then(po, on_f, on_r)
}

fn promise_catch(
    cx: &mut Context,
    this: JSValue,
    args: &[JSValue],
    _f: JSObject,
) -> JsResult<JSValue> {
    let po = this_promise(cx, this)?;
    let on_r = handler_slot(cx, args, 0);
    cx.then(po, JSValue::Undefined, on_r)
}

fn promise_finally(
    cx: &mut Context,
    this: JSValue,
    args: &[JSValue],
    _f: JSObject,
) -> JsResult<JSValue> {
    let po = this_promise(cx, this)?;
    let fnv = args.first().cloned().unwrap_or(JSValue::Undefined);
    if !fnv.as_object().map_or(false, |o| cx.is_callable(o)) {
        // non-callable `finally`: identity reactions on both sides
        return cx.then(po, fnv.clone(), fnv);
    }
    let d = cx.new_plain().as_object().unwrap();
    write_hidden(cx, d, "$fn", fnv);
    let on_f = cx.new_native_fn(
        "finally.onFulfilled",
        1,
        finally_fulfilled_tramp,
        JSValue::Object(d),
    );
    let on_r = cx.new_native_fn(
        "finally.onRejected",
        1,
        finally_rejected_tramp,
        JSValue::Object(d),
    );
    cx.then(po, on_f, on_r)
}

fn promise_class_get(
    cx: &mut Context,
    _this: JSValue,
    _args: &[JSValue],
    _f: JSObject,
) -> JsResult<JSValue> {
    Ok(JSValue::from("Promise"))
}

fn species_get(
    cx: &mut Context,
    this: JSValue,
    _args: &[JSValue],
    _f: JSObject,
) -> JsResult<JSValue> {
    Ok(this)
}

// ———————————————————————————————————————————————————— statics ———

/// `Promise.resolve(v)`: a promise built by this constructor comes back
/// untouched; anything else becomes a fresh promise settled with `v`, so
/// thenables are adopted by `Context::settle`.
fn promise_resolve(
    cx: &mut Context,
    this: JSValue,
    args: &[JSValue],
    _f: JSObject,
) -> JsResult<JSValue> {
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    if is_promise(cx, v) {
        let ctor = cx.get(v.clone(), JSValue::from("constructor"))?;
        if same(&ctor, &this) {
            return Ok(v);
        }
    }
    cx.promise_with(true, v)
}

fn promise_reject(
    cx: &mut Context,
    _this: JSValue,
    args: &[JSValue],
    _f: JSObject,
) -> JsResult<JSValue> {
    cx.promise_with(false, args.first().cloned().unwrap_or(JSValue::Undefined))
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
        let on_f = cx.new_native_fn(
            if settled {
                "allSettled.fulfilled"
            } else {
                "all.fulfilled"
            },
            1,
            slot_fulfill_tramp,
            dv.clone(),
        );
        let on_r = cx.new_native_fn(
            if settled {
                "allSettled.rejected"
            } else {
                "all.rejected"
            },
            1,
            slot_reject_tramp,
            dv,
        );
        cx.then(wo, on_f, on_r)?;
        idx += 1;
    }
    Ok(())
}

fn promise_all(
    cx: &mut Context,
    _this: JSValue,
    args: &[JSValue],
    _f: JSObject,
) -> JsResult<JSValue> {
    let iterable = args.first().cloned().unwrap_or(JSValue::Undefined);
    let (po, _, _) = cx.new_promise();
    let cap = sink_cap(cx, po);
    if let Err(e) = feed_sink(cx, cap, iterable, false) {
        cx.settle(po, false, to_thrown(cx, e))?;
        return Ok(JSValue::Object(po));
    }
    if cx.to_number(read_hidden(cx, cap, "$remaining"))? <= 0.0 {
        let sink = read_hidden(cx, cap, "$sink");
        cx.settle(po, true, sink)?;
    }
    Ok(JSValue::Object(po))
}

fn promise_all_settled(
    cx: &mut Context,
    _this: JSValue,
    args: &[JSValue],
    _f: JSObject,
) -> JsResult<JSValue> {
    let iterable = args.first().cloned().unwrap_or(JSValue::Undefined);
    let (po, _, _) = cx.new_promise();
    let cap = sink_cap(cx, po);
    if let Err(e) = feed_sink(cx, cap, iterable, true) {
        cx.settle(po, false, to_thrown(cx, e))?;
        return Ok(JSValue::Object(po));
    }
    if cx.to_number(read_hidden(cx, cap, "$remaining"))? <= 0.0 {
        let sink = read_hidden(cx, cap, "$sink");
        cx.settle(po, true, sink)?;
    }
    Ok(JSValue::Object(po))
}

fn promise_race(
    cx: &mut Context,
    _this: JSValue,
    args: &[JSValue],
    _f: JSObject,
) -> JsResult<JSValue> {
    let iterable = args.first().cloned().unwrap_or(JSValue::Undefined);
    let (po, _, _) = cx.new_promise();
    let cap = first_cap(cx, po);
    let r = (|| -> JsResult<()> {
        let it = cx.get_iterator(iterable)?;
        loop {
            let item = match cx.iter_step(it)? {
                Some(v) => v,
                None => break,
            };
            let wrapped = cx.promise_with(true, item)?;
            let wo = match wrapped.as_object() {
                Some(o) => o,
                None => continue,
            };
            let df = cap_ref(cx, cap);
            let dr = cap_ref(cx, cap);
            flag(cx, dr, "$reject");
            let on_f =
                cx.new_native_fn("race.fulfilled", 1, first_settle_tramp, JSValue::Object(df));
            let on_r =
                cx.new_native_fn("race.rejected", 1, first_settle_tramp, JSValue::Object(dr));
            cx.then(wo, on_f, on_r)?;
        }
        Ok(())
    })();
    if let Err(e) = r {
        cx.settle(po, false, to_thrown(cx, e))?;
    }
    Ok(JSValue::Object(po))
}

fn promise_any(
    cx: &mut Context,
    _this: JSValue,
    args: &[JSValue],
    _f: JSObject,
) -> JsResult<JSValue> {
    let iterable = args.first().cloned().unwrap_or(JSValue::Undefined);
    let (po, _, _) = cx.new_promise();
    let cap = first_cap(cx, po);
    write_hidden(cx, cap, "$errors", cx.new_array_of(Vec::new()));
    write_hidden(cx, cap, "$remaining", JSValue::from(0.0));
    let r = (|| -> JsResult<()> {
        let it = cx.get_iterator(iterable)?;
        loop {
            let item = match cx.iter_step(it)? {
                Some(v) => v,
                None => break,
            };
            bump(cx, cap, "$remaining", 1.0)?;
            let wrapped = cx.promise_with(true, item)?;
            let wo = match wrapped.as_object() {
                Some(o) => o,
                None => continue,
            };
            let df = cap_ref(cx, cap);
            let dr = cap_ref(cx, cap);
            let on_f =
                cx.new_native_fn("any.fulfilled", 1, first_settle_tramp, JSValue::Object(df));
            let on_r = cx.new_native_fn("any.rejected", 1, any_reject_tramp, JSValue::Object(dr));
            cx.then(wo, on_f, on_r)?;
        }
        Ok(())
    })();
    if let Err(e) = r {
        cx.settle(po, false, to_thrown(cx, e))?;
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
    cx.define_value(
        ctor_o,
        key(cx, "prototype"),
        JSValue::Object(proto),
        PropFlags {
            writable: true,
            enumerable: false,
            configurable: false,
        },
    );
    cx.define_value(
        proto,
        key(cx, "constructor"),
        ctor.clone(),
        PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO,
    );

    let methods: [(&str, usize, NativeFn); 3] = [
        ("then", 2, promise_then),
        ("catch", 1, promise_catch),
        ("finally", 0, promise_finally),
    ];
    for (name, len, f) in methods {
        let func = cx.new_native_fn(name, len, f, JSValue::Undefined);
        cx.define_value(proto, key(cx, name), func, PropFlags::HIDDEN);
    }

    // `Promise[@@toStringTag]` is "Promise"; instances report it through
    // their `ObjKind::Promise` shape (builtins::object::internal_class).
    let tt_get = cx.new_native_fn(
        "get [Symbol.toStringTag]",
        0,
        promise_class_get,
        JSValue::Undefined,
    );
    let ttk = PropKey::symbol(cx.realm().wks.to_string_tag.as_symbol().unwrap());
    cx.define_accessor(
        ctor_o,
        ttk,
        tt_get,
        JSValue::Undefined,
        PropFlags {
            writable: false,
            enumerable: false,
            configurable: true,
        },
    );

    let statics: [(&str, usize, NativeFn); 6] = [
        ("resolve", 1, promise_resolve),
        ("reject", 1, promise_reject),
        ("all", 1, promise_all),
        ("allSettled", 1, promise_all_settled),
        ("race", 1, promise_race),
        ("any", 1, promise_any),
    ];
    for (name, len, f) in statics {
        let func = cx.new_native_fn(name, len, f, JSValue::Undefined);
        cx.define_value(ctor_o, key(cx, name), func, PropFlags::HIDDEN);
    }
    let sp = cx.new_native_fn("get [Symbol.species]", 0, species_get, JSValue::Undefined);
    let spk = PropKey::symbol(cx.realm().wks.species.as_symbol().unwrap());
    cx.define_accessor(
        ctor_o,
        spk,
        sp,
        JSValue::Undefined,
        PropFlags {
            writable: false,
            enumerable: false,
            configurable: true,
        },
    );

    crate::builtins::attach_ctor(cx, realm, "Promise", ctor);
}

// ——————————————————————————————————————————————————————— tests ———

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::iterator::make_simple_array_iterator;

    // ————————————————————————————— test scaffolding —————————————————————————————
    //
    // `NativeFn` is a bare `fn` pointer, so test callbacks carry their state
    // in `$data` (a JS value) rather than capturing, and record call order in
    // a plain dense array (no process-global statics).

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

    /// `p.<name>(args)` on a promise receiver.
    fn call_m(cx: &mut Context, p: JSValue, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let f = cx.get(p.clone(), JSValue::from(name))?;
        cx.call(f, p, args)
    }

    /// `new Promise(executor)`.
    fn construct(cx: &mut Context, executor: JSValue) -> JsResult<JSValue> {
        let c = ctor(cx);
        cx.construct(c, &[executor], Some(c))
    }

    /// A pending promise plus its raw resolve/reject: a "gate" the test opens.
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

    /// The sink array that ordered callbacks write their tags into.
    fn sink(cx: &mut Context) -> JSObject {
        cx.new_array_of(Vec::new()).as_object().unwrap()
    }

    fn logged(cx: &Context, sink: JSObject) -> usize {
        cx.array_len(sink)
    }

    fn tags(cx: &Context, sink: JSObject) -> Vec<String> {
        cx.array_elems(sink)
            .iter()
            .filter_map(|v| v.as_str().map(|s| s.to_string()))
            .collect()
    }

    /// Callback: append `$data.$tag` to `$data.$sink`, pass its argument on.
    fn tag_fn(cx: &mut Context, sink: JSObject, tag: &str) -> JSValue {
        let d = cx.new_plain().as_object().unwrap();
        write_hidden(cx, d, "$sink", JSValue::Object(sink));
        write_hidden(cx, d, "$tag", txt(tag));
        cx.new_native_fn("tagFn", 1, tag_tramp, JSValue::Object(d))
    }

    fn tag_tramp(
        cx: &mut Context,
        _this: JSValue,
        args: &[JSValue],
        f: JSObject,
    ) -> JsResult<JSValue> {
        let d = cx.fn_data(f).as_object().unwrap();
        let snk = read_hidden(cx, d, "$sink").as_object().unwrap();
        push_elem(cx, snk, read_hidden(cx, d, "$tag"))?;
        Ok(args.first().cloned().unwrap_or(JSValue::Undefined))
    }

    /// Callback: return `$data` (adopts / passes a fixed promise or value).
    fn const_fn(cx: &mut Context, v: JSValue) -> JSValue {
        cx.new_native_fn("constFn", 0, const_tramp, v)
    }

    fn const_tramp(
        cx: &mut Context,
        _this: JSValue,
        _args: &[JSValue],
        f: JSObject,
    ) -> JsResult<JSValue> {
        Ok(cx.fn_data(f))
    }

    /// Callback: return `argument + $data` (numbers only).
    fn add_fn(cx: &mut Context, k: f64) -> JSValue {
        cx.new_native_fn("addFn", 1, add_tramp, num(k))
    }

    fn add_tramp(
        cx: &mut Context,
        _this: JSValue,
        args: &[JSValue],
        f: JSObject,
    ) -> JsResult<JSValue> {
        let k = cx.fn_data(f).as_number().unwrap_or(0.0);
        Ok(num(
            args.first().and_then(|v| v.as_number()).unwrap_or(0.0) + k
        ))
    }

    /// Callback: throw `Throw($data)`.
    fn throw_fn(cx: &mut Context, v: JSValue) -> JSValue {
        cx.new_native_fn("throwFn", 1, throw_tramp, v)
    }

    fn throw_tramp(
        _cx: &mut Context,
        _this: JSValue,
        _args: &[JSValue],
        f: JSObject,
    ) -> JsResult<JSValue> {
        Err(JsError::type_err("threw"))
    }

    /// Callback: engine-level TypeError (upgraded to a real error object).
    fn type_err_fn(
        _cx: &mut Context,
        _this: JSValue,
        _args: &[JSValue],
        _f: JSObject,
    ) -> JsResult<JSValue> {
        Err(JsError::type_err("nope"))
    }

    /// Callback: record `this`/argc/arg-types into `$data.$sink`.
    fn spy_fn(cx: &mut Context, sink: JSObject, op: &'static str) -> JSValue {
        let d = cx.new_plain().as_object().unwrap();
        write_hidden(cx, d, "$sink", JSValue::Object(sink));
        write_hidden(cx, d, "$op", txt(op));
        cx.new_native_fn("spyFn", 2, spy_tramp, JSValue::Object(d))
    }

    fn spy_tramp(
        cx: &mut Context,
        this: JSValue,
        args: &[JSValue],
        f: JSObject,
    ) -> JsResult<JSValue> {
        let d = cx.fn_data(f).as_object().unwrap();
        let snk = read_hidden(cx, d, "$sink").as_object().unwrap();
        let op = read_hidden(cx, d, "$op");
        match op.as_str() {
            Some("argc") => push_elem(cx, snk, num(args.len() as f64))?,
            Some("thisNull") => push_elem(cx, snk, JSValue::Bool(this.is_null()))?,
            Some("fnTypes") => {
                push_elem(cx, snk, txt(cx.typeof_value(args[0].clone())))?;
                push_elem(cx, snk, txt(cx.typeof_value(args[1].clone())))?;
            }
            _ => {}
        }
        Ok(JSValue::Undefined)
    }

    /// Foreign thenable `{then}`: calls the resolve (`true`) or reject
    /// (`false`) continuation with `v`, or neither (`silent`).
    fn thenable(cx: &mut Context, mode: Thenable, v: JSValue) -> JSValue {
        let th = cx.new_plain().as_object().unwrap();
        let tramp: NativeFn = match mode {
            Thenable::Fulfill => then_fulfill_tramp,
            Thenable::Reject => then_reject_tramp,
            Thenable::Silent => then_silent_tramp,
            Thenable::Spy => spy_then_tramp,
        };
        let then = cx.new_native_fn("then", 2, tramp, v);
        cx.define_value(th, key(cx, "then"), then, PropFlags::DEFAULT);
        JSValue::Object(th)
    }

    #[derive(Clone, Copy)]
    enum Thenable {
        Fulfill,
        Reject,
        Silent,
        Spy,
    }

    fn then_fulfill_tramp(
        cx: &mut Context,
        _this: JSValue,
        args: &[JSValue],
        f: JSObject,
    ) -> JsResult<JSValue> {
        cx.call(args[0].clone(), JSValue::Undefined, &[cx.fn_data(f)])
    }

    fn then_reject_tramp(
        cx: &mut Context,
        _this: JSValue,
        args: &[JSValue],
        f: JSObject,
    ) -> JsResult<JSValue> {
        cx.call(args[1].clone(), JSValue::Undefined, &[cx.fn_data(f)])
    }

    fn then_silent_tramp(
        _cx: &mut Context,
        _this: JSValue,
        _args: &[JSValue],
        _f: JSObject,
    ) -> JsResult<JSValue> {
        Ok(JSValue::Undefined)
    }

    fn spy_then_tramp(
        cx: &mut Context,
        _this: JSValue,
        args: &[JSValue],
        f: JSObject,
    ) -> JsResult<JSValue> {
        // `$data` is the sink here; record both continuation types, then adopt
        let snk = cx.fn_data(f).as_object().unwrap();
        push_elem(cx, snk, txt(cx.typeof_value(args[0].clone())))?;
        push_elem(cx, snk, txt(cx.typeof_value(args[1].clone())))?;
        cx.call(args[0].clone(), JSValue::Undefined, &[txt("adopted")])
    }

    fn state(cx: &Context, p: JSValue) -> u8 {
        match cx.heap.get(p.as_object().unwrap()) {
            Some(ObjectData::Promise { promise, .. }) => promise.state,
            other => panic!("not a promise: {other:?}"),
        }
    }

    fn val(cx: &Context, p: JSValue) -> JSValue {
        match cx.heap.get(p.as_object().unwrap()) {
            Some(ObjectData::Promise { promise, .. }) => promise.result.clone(),
            _ => JSValue::Undefined,
        }
    }

    /// Drain the microtask queue until quiet (`n` = iteration guard).
    fn drain(cx: &mut Context) {
        for _ in 0..40 {
            if !cx.has_jobs() {
                return;
            }
            cx.run_jobs().unwrap();
        }
        panic!("microtasks never quiesced");
    }

    fn err_kind(cx: &Context, v: JSValue) -> &'static str {
        match cx.heap.get(v.as_object().unwrap()) {
            Some(ObjectData::Error { err, .. }) => err.kind,
            _ => "?",
        }
    }

    // ————————————————————————————— install shape —————————————————————————————

    #[test]
    fn ctor_is_a_function_named_promise() {
        let cx = cx();
        let p = ctor(&cx);
        assert_eq!(cx.typeof_value(p.clone()), "function");
        assert_eq!(
            s(cx.get(p.clone(), JSValue::from("name")).unwrap()),
            "Promise"
        );
        assert_eq!(
            cx.get(p.clone(), JSValue::from("length"))
                .unwrap()
                .as_number(),
            Some(1.0)
        );
    }

    #[test]
    fn ctor_to_string_tag_is_promise() {
        let mut cx = cx();
        let tt = cx
            .get(ctor(&cx), cx.realm().wks.to_string_tag.clone())
            .unwrap();
        assert_eq!(s(tt), "Promise");
    }

    #[test]
    fn promise_is_a_hidden_global() {
        let mut cx = cx();
        let g = cx.global_value();
        assert!(cx.has(g.clone(), JSValue::from("Promise")).unwrap());
        assert!(!cx
            .own_keys(g.as_object().unwrap())
            .iter()
            .any(|k| k.as_str() == Some("Promise")));
    }

    #[test]
    fn prototype_and_constructor_link() {
        let mut cx = cx();
        let proto = cx.get(ctor(&cx), JSValue::from("prototype")).unwrap();
        assert!(same(&proto, &JSValue::Object(cx.realm().promise_proto)));
        let back = cx.get(proto, JSValue::from("constructor")).unwrap();
        assert!(same(&back, &ctor(&cx)));
    }

    #[test]
    fn prototype_has_then_catch_finally() {
        let mut cx = cx();
        let proto = JSValue::Object(cx.realm().promise_proto);
        for m in ["then", "catch", "finally", "constructor"] {
            assert_eq!(
                cx.typeof_value(cx.get(proto.clone(), JSValue::from(m)).unwrap()),
                "function",
                "{m}"
            );
        }
    }

    #[test]
    fn statics_are_installed() {
        let mut cx = cx();
        let p = ctor(&cx);
        for m in [
            "resolve",
            "reject",
            "all",
            "allSettled",
            "race",
            "any",
            "prototype",
        ] {
            assert!(cx.has(p.clone(), JSValue::from(m)).unwrap(), "{m}");
        }
    }

    #[test]
    fn members_are_non_enumerable() {
        let cx = cx();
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
        assert!(matches!(cx.instance_of(p.clone(), ctor(&cx)), Ok(true)));
        assert_eq!(
            cx.typeof_value(cx.get(p, JSValue::from("constructor")).unwrap()),
            "function"
        );
    }

    // ————————————————————————————— constructor —————————————————————————————

    #[test]
    fn ctor_requires_a_callable_executor() {
        let mut cx = cx();
        for bad in [JSValue::Undefined, JSValue::Null, num(3.0), txt("fn")] {
            assert!(
                matches!(construct(&mut cx, bad), Err(JsError::Type(_))),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn ctor_produces_a_pending_promise() {
        let mut cx = cx();
        let p = construct(&mut cx, const_fn(&mut cx, JSValue::Undefined)).unwrap();
        assert_eq!(state(&cx, p), 0);
    }

    #[test]
    fn executor_runs_synchronously_before_new_returns() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = construct(&mut cx, tag_fn(&mut cx, snk, "exec")).unwrap();
        assert_eq!(tags(&cx, snk), vec!["exec"]);
        assert_eq!(state(&cx, p), 0);
    }

    #[test]
    fn executor_receives_two_functions() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        construct(&mut cx, spy_fn(&mut cx, snk, "fnTypes")).unwrap();
        assert_eq!(tags(&cx, snk), vec!["function", "function"]);
    }

    #[test]
    fn executor_this_is_null() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        construct(&mut cx, spy_fn(&mut cx, snk, "thisNull")).unwrap();
        assert_eq!(cx.array_elems(snk)[0], JSValue::TRUE);
    }

    #[test]
    fn executor_receives_one_argument() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        construct(&mut cx, spy_fn(&mut cx, snk, "argc")).unwrap();
        assert_eq!(cx.array_elems(snk)[0].as_number(), Some(2.0));
    }

    #[test]
    fn resolve_inside_executor_fulfills_immediately() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let exec = cx.new_native_fn(
            "exec",
            2,
            |cx, _t, a, _f| {
                let d = cx.new_plain().as_object().unwrap();
                write_hidden(cx, d, "$sink", JSValue::Object(snk));
                write_hidden(cx, d, "$tag", txt("executed"));
                let _ = d;
                cx.call(a[0].clone(), JSValue::Undefined, &[num(7.0)])?;
                Ok(JSValue::Undefined)
            },
            JSValue::Undefined,
        );
        let p = construct(&mut cx, exec).unwrap();
        assert_eq!(state(&cx, p), 1);
        assert_eq!(val(&cx, p).as_number(), Some(7.0));
    }

    #[test]
    fn throwing_executor_rejects_with_error_object() {
        let mut cx = cx();
        let p = construct(&mut cx, type_err_fn).unwrap();
        assert_eq!(state(&cx, p), 2);
        let r = val(&cx, p);
        assert_eq!(err_kind(&cx, r), "TypeError");
        assert_eq!(s(cx.get(r, JSValue::from("message")).unwrap()), "nope");
    }

    #[test]
    fn thrown_value_keeps_identity() {
        let mut cx = cx();
        let obj = cx.new_plain().as_object().unwrap();
        let p = construct(&mut cx, throw_fn(&mut cx, JSValue::Object(obj))).unwrap();
        assert_eq!(state(&cx, p), 2);
        assert!(same(&val(&cx, p), &JSValue::Object(obj)));
    }

    #[test]
    fn first_settlement_wins_resolve_then_reject() {
        let mut cx = cx();
        let (p, resolve, reject) = gate(&mut cx);
        cx.call(resolve, JSValue::Undefined, &[num(1.0)]).unwrap();
        cx.call(reject, JSValue::Undefined, &[num(2.0)]).unwrap();
        assert_eq!(state(&cx, p), 1);
        assert_eq!(val(&cx, p).as_number(), Some(1.0));
    }

    #[test]
    fn first_settlement_wins_reject_then_resolve() {
        let mut cx = cx();
        let (p, resolve, reject) = gate(&mut cx);
        cx.call(reject, JSValue::Undefined, &[txt("boom")]).unwrap();
        cx.call(resolve, JSValue::Undefined, &[num(1.0)]).unwrap();
        assert_eq!(state(&cx, p), 2);
        assert_eq!(s(val(&cx, p)), "boom");
    }

    #[test]
    fn settle_is_idempotent() {
        let mut cx = cx();
        let (p, resolve, _) = gate(&mut cx);
        cx.call(resolve, JSValue::Undefined, &[num(1.0)]).unwrap();
        cx.call(resolve, JSValue::Undefined, &[num(2.0)]).unwrap();
        assert_eq!(val(&cx, p).as_number(), Some(1.0));
    }

    // ————————————————————————————— resolve / reject —————————————————————————————

    #[test]
    fn resolve_fulfills_with_the_value() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[num(42.0)]).unwrap();
        assert_eq!(state(&cx, p), 1);
        assert_eq!(val(&cx, p).as_number(), Some(42.0));
    }

    #[test]
    fn resolve_no_argument_is_undefined() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[]).unwrap();
        assert_eq!(state(&cx, p), 1);
        assert!(val(&cx, p).is_undefined());
    }

    #[test]
    fn resolve_returns_same_promise_for_own_promise() {
        let mut cx = cx();
        let (p, _, _) = gate(&mut cx);
        let r = stat(&mut cx, "resolve", &[p.clone()]).unwrap();
        assert!(same(&r, &p));
    }

    #[test]
    fn resolve_wraps_plain_values_in_a_new_promise() {
        let mut cx = cx();
        let v = cx.new_plain();
        let r = stat(&mut cx, "resolve", &[v.clone()]).unwrap();
        assert_eq!(state(&cx, r), 1);
        assert!(same(&val(&cx, r), &v));
    }

    #[test]
    fn reject_keeps_reason_identity() {
        let mut cx = cx();
        let reason = cx.new_plain().as_object().unwrap();
        let p = stat(&mut cx, "reject", &[JSValue::Object(reason)]).unwrap();
        assert_eq!(state(&cx, p), 2);
        assert!(same(&val(&cx, p), &JSValue::Object(reason)));
    }

    #[test]
    fn reject_undefined_reason() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[JSValue::Undefined]).unwrap();
        assert_eq!(state(&cx, p), 2);
        assert!(val(&cx, p).is_undefined());
    }

    #[test]
    fn reject_does_not_adopt_thenables() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Fulfill, num(1.0));
        let p = stat(&mut cx, "reject", &[th]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 2);
        assert!(same(&val(&cx, p), &th));
    }

    // ————————————————————————————— thenable adoption —————————————————————————————

    #[test]
    fn resolve_thenable_adopts_fulfillment() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Fulfill, num(3.0));
        let p = stat(&mut cx, "resolve", &[th]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 1);
        assert_eq!(val(&cx, p).as_number(), Some(3.0));
    }

    #[test]
    fn resolve_thenable_adopts_rejection() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Reject, txt("late"));
        let p = stat(&mut cx, "resolve", &[th]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 2);
        assert_eq!(s(val(&cx, p)), "late");
    }

    #[test]
    fn resolve_thenable_that_never_calls_back_stays_pending() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Silent, JSValue::Undefined);
        let p = stat(&mut cx, "resolve", &[th]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 0);
    }

    #[test]
    fn adoption_passes_resolve_and_reject_functions() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let th = cx.new_plain().as_object().unwrap();
        let then = cx.new_native_fn("then", 2, spy_then_tramp, JSValue::Object(snk));
        cx.define_value(th, key(&mut cx, "then"), then, PropFlags::DEFAULT);
        let p = stat(&mut cx, "resolve", &[JSValue::Object(th)]).unwrap();
        drain(&mut cx);
        assert_eq!(tags(&cx, snk), vec!["function", "function"]);
        assert_eq!(s(val(&cx, p)), "adopted");
    }

    #[test]
    fn non_callable_then_is_not_adopted() {
        let mut cx = cx();
        let obj = cx.new_plain().as_object().unwrap();
        cx.define_value(obj, key(&mut cx, "then"), num(5.0), PropFlags::DEFAULT);
        let p = stat(&mut cx, "resolve", &[JSValue::Object(obj)]).unwrap();
        assert_eq!(state(&cx, p), 1);
        assert!(same(&val(&cx, p), &JSValue::Object(obj)));
    }

    #[test]
    fn adopted_thenable_feeds_the_rest_of_the_chain() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Fulfill, num(1.0));
        let p = stat(&mut cx, "resolve", &[th]).unwrap();
        let q = call_m(&mut cx, p, "then", &[add_fn(&mut cx, 1.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 1);
        assert_eq!(val(&cx, q).as_number(), Some(2.0));
    }

    // ————————————————————————————— then —————————————————————————————

    #[test]
    fn then_returns_a_fresh_pending_promise() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let q = call_m(
            &mut cx,
            p.clone(),
            "then",
            &[JSValue::Undefined, JSValue::Undefined],
        )
        .unwrap();
        assert!(!same(&p, &q));
        assert_eq!(state(&cx, q), 0);
        drain(&mut cx);
        assert_eq!(state(&cx, q), 1);
        assert_eq!(val(&cx, q).as_number(), Some(1.0));
    }

    #[test]
    fn then_is_deferred_to_run_jobs() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        call_m(&mut cx, p, "then", &[tag_fn(&mut cx, snk, "cb")]).unwrap();
        assert_eq!(logged(&cx, snk), 0);
        assert!(cx.has_jobs());
        cx.run_jobs().unwrap();
        assert_eq!(tags(&cx, snk), vec!["cb"]);
    }

    #[test]
    fn then_transforms_the_value() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[num(10.0)]).unwrap();
        let q = call_m(&mut cx, p, "then", &[add_fn(&mut cx, 5.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(val(&cx, q).as_number(), Some(15.0));
    }

    #[test]
    fn then_chain_order_is_breadth_first_per_tick() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[JSValue::Undefined]).unwrap();
        let a = call_m(&mut cx, p.clone(), "then", &[tag_fn(&mut cx, snk, "p1")]).unwrap();
        let b = call_m(&mut cx, p, "then", &[tag_fn(&mut cx, snk, "p2")]).unwrap();
        let _c = call_m(&mut cx, a, "then", &[tag_fn(&mut cx, snk, "a1")]).unwrap();
        let _d = call_m(&mut cx, b, "then", &[tag_fn(&mut cx, snk, "b1")]).unwrap();
        drain(&mut cx);
        assert_eq!(tags(&cx, snk), vec!["p1", "p2", "a1", "b1"]);
    }

    #[test]
    fn sibling_reactions_fire_in_registration_order() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let (p, resolve, _) = gate(&mut cx);
        call_m(&mut cx, p.clone(), "then", &[tag_fn(&mut cx, snk, "first")]).unwrap();
        call_m(
            &mut cx,
            p.clone(),
            "then",
            &[tag_fn(&mut cx, snk, "second")],
        )
        .unwrap();
        call_m(&mut cx, p, "then", &[tag_fn(&mut cx, snk, "third")]).unwrap();
        assert_eq!(logged(&cx, snk), 0);
        cx.call(resolve, JSValue::Undefined, &[num(1.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(tags(&cx, snk), vec!["first", "second", "third"]);
    }

    #[test]
    fn then_with_non_callable_passes_value_through() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[txt("x")]).unwrap();
        let q = call_m(&mut cx, p, "then", &[num(99.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 1);
        assert_eq!(s(val(&cx, q)), "x");
    }

    #[test]
    fn then_forwards_rejection_when_handler_is_missing() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[txt("boom")]).unwrap();
        let q = call_m(&mut cx, p, "then", &[num(1.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 2);
        assert_eq!(s(val(&cx, q)), "boom");
    }

    #[test]
    fn then_rejection_handler_recovers() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[num(1.0)]).unwrap();
        let q = call_m(
            &mut cx,
            p,
            "then",
            &[JSValue::Undefined, add_fn(&mut cx, 1.0)],
        )
        .unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 1);
        assert_eq!(val(&cx, q).as_number(), Some(2.0));
    }

    #[test]
    fn then_handler_throw_rejects_the_successor() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let q = call_m(&mut cx, p, "then", &[throw_fn(&mut cx, txt("oops"))]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 2);
        assert_eq!(err_kind(&cx, val(&cx, q)), "TypeError");
    }

    #[test]
    fn then_on_pending_settles_when_the_gate_opens() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let (p, resolve, _) = gate(&mut cx);
        let q = call_m(&mut cx, p, "then", &[tag_fn(&mut cx, snk, "late")]).unwrap();
        assert_eq!(state(&cx, q), 0);
        cx.call(resolve, JSValue::Undefined, &[num(5.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 1);
        assert_eq!(val(&cx, q).as_number(), Some(5.0));
        assert_eq!(tags(&cx, snk), vec!["late"]);
    }

    #[test]
    fn deep_chain_drains_in_one_pass() {
        let mut cx = cx();
        let mut p = stat(&mut cx, "resolve", &[num(0.0)]).unwrap();
        for _ in 0..12 {
            p = call_m(&mut cx, p, "then", &[add_fn(&mut cx, 1.0)]).unwrap();
        }
        drain(&mut cx);
        assert_eq!(state(&cx, p), 1);
        assert_eq!(val(&cx, p).as_number(), Some(12.0));
    }

    #[test]
    fn then_receives_exactly_one_argument() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        call_m(&mut cx, p, "then", &[spy_fn(&mut cx, snk, "argc")]).unwrap();
        drain(&mut cx);
        assert_eq!(cx.array_elems(snk)[0].as_number(), Some(1.0));
    }

    // ————————————————————————————— catch —————————————————————————————

    #[test]
    fn catch_forwards_rejection_untouched_when_absent() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[txt("bad")]).unwrap();
        let q = call_m(&mut cx, p, "catch", &[JSValue::Undefined]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 2);
        assert_eq!(s(val(&cx, q)), "bad");
    }

    #[test]
    fn catch_recovers_to_fulfilled() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[num(2.0)]).unwrap();
        let q = call_m(&mut cx, p, "catch", &[add_fn(&mut cx, 10.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 1);
        assert_eq!(val(&cx, q).as_number(), Some(12.0));
    }

    #[test]
    fn catch_rethrow_stays_rejected() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[num(1.0)]).unwrap();
        let q = call_m(&mut cx, p, "catch", &[throw_fn(&mut cx, txt("b"))]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 2);
        assert_eq!(err_kind(&cx, val(&cx, q)), "TypeError");
    }

    #[test]
    fn catch_skips_fulfillment() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let q = call_m(&mut cx, p, "catch", &[tag_fn(&mut cx, snk, "never")]).unwrap();
        drain(&mut cx);
        assert_eq!(logged(&cx, snk), 0);
        assert_eq!(state(&cx, q), 1);
    }

    #[test]
    fn catch_then_continues_the_chain() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[num(2.0)]).unwrap();
        let q = call_m(&mut cx, p, "catch", &[add_fn(&mut cx, 20.0)]).unwrap();
        let r = call_m(&mut cx, q, "then", &[add_fn(&mut cx, 1.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, r), 1);
        assert_eq!(val(&cx, r).as_number(), Some(23.0));
    }

    #[test]
    fn catch_is_then_with_only_a_rejection_handler() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let (p, resolve, _) = gate(&mut cx);
        let q = call_m(
            &mut cx,
            p.clone(),
            "catch",
            &[tag_fn(&mut cx, snk, "catch")],
        )
        .unwrap();
        cx.call(resolve, JSValue::Undefined, &[num(1.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(logged(&cx, snk), 0);
        assert_eq!(state(&cx, q), 1);
    }

    #[test]
    fn proto_methods_reject_non_promise_receivers() {
        let mut cx = cx();
        let proto = JSValue::Object(cx.realm().promise_proto);
        for m in ["then", "catch", "finally"] {
            let f = cx.get(proto.clone(), JSValue::from(m)).unwrap();
            assert!(
                matches!(cx.call(f, num(1.0), &[]), Err(JsError::Type(_))),
                "{m}"
            );
        }
    }

    // ————————————————————————————— finally —————————————————————————————

    #[test]
    fn finally_runs_before_the_downstream_then() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let q = call_m(&mut cx, p, "finally", &[tag_fn(&mut cx, snk, "fin")]).unwrap();
        call_m(&mut cx, q, "then", &[tag_fn(&mut cx, snk, "then")]).unwrap();
        drain(&mut cx);
        assert_eq!(tags(&cx, snk), vec!["fin", "then"]);
    }

    #[test]
    fn finally_passes_the_value_through() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[txt("keep")]).unwrap();
        let q = call_m(&mut cx, p, "finally", &[const_fn(&mut cx, txt("ignored"))]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 1);
        assert_eq!(s(val(&cx, q)), "keep");
    }

    #[test]
    fn finally_callback_receives_no_arguments() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        call_m(&mut cx, p, "finally", &[spy_fn(&mut cx, snk, "argc")]).unwrap();
        drain(&mut cx);
        assert_eq!(cx.array_elems(snk)[0].as_number(), Some(0.0));
    }

    #[test]
    fn finally_rejects_when_callback_throws_on_fulfillment() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let q = call_m(&mut cx, p, "finally", &[throw_fn(&mut cx, txt("late"))]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 2);
        assert_eq!(err_kind(&cx, val(&cx, q)), "TypeError");
    }

    #[test]
    fn finally_preserves_the_original_rejection() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[txt("orig")]).unwrap();
        let q = call_m(
            &mut cx,
            p,
            "finally",
            &[const_fn(&mut cx, JSValue::Undefined)],
        )
        .unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 2);
        assert_eq!(s(val(&cx, q)), "orig");
    }

    #[test]
    fn finally_overrides_the_rejection_when_callback_throws() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[txt("orig")]).unwrap();
        let q = call_m(&mut cx, p, "finally", &[throw_fn(&mut cx, txt("new"))]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 2);
        assert_eq!(err_kind(&cx, val(&cx, q)), "TypeError");
        let z = call_m(&mut cx, q, "catch", &[const_fn(&mut cx, txt("handled"))]).unwrap();
        drain(&mut cx);
        assert_eq!(s(val(&cx, z)), "handled");
    }

    #[test]
    fn finally_then_recover_keeps_the_replacement_value() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[txt("orig")]).unwrap();
        let q = call_m(
            &mut cx,
            p,
            "finally",
            &[const_fn(&mut cx, JSValue::Undefined)],
        )
        .unwrap();
        let r = call_m(&mut cx, q, "catch", &[const_fn(&mut cx, txt("rescued"))]).unwrap();
        drain(&mut cx);
        assert_eq!(s(val(&cx, r)), "rescued");
    }

    #[test]
    fn finally_returning_a_pending_promise_delays_settlement() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[txt("keep")]).unwrap();
        let (g, gres, _) = gate(&mut cx);
        let q = call_m(&mut cx, p, "finally", &[const_fn(&mut cx, g.clone())]).unwrap();
        drain(&mut cx);
        assert_eq!(
            state(&cx, q),
            0,
            "held while the callback's promise is pending"
        );
        cx.call(gres, JSValue::Undefined, &[]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 1);
        assert_eq!(s(val(&cx, q)), "keep");
    }

    #[test]
    fn finally_rejected_thenable_replaces_the_reason() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[txt("orig")]).unwrap();
        let (g, _, grej) = gate(&mut cx);
        let q = call_m(&mut cx, p, "finally", &[const_fn(&mut cx, g.clone())]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 0);
        cx.call(grej, JSValue::Undefined, &[txt("gate")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 2);
        assert_eq!(s(val(&cx, q)), "gate");
    }

    #[test]
    fn finally_fulfilled_thenable_reraises_the_original_reason() {
        let mut cx = cx();
        let p = stat(&mut cx, "reject", &[txt("orig")]).unwrap();
        let done = stat(&mut cx, "resolve", &[txt("ignored")]).unwrap();
        let q = call_m(&mut cx, p, "finally", &[const_fn(&mut cx, done)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q), 2);
        assert_eq!(s(val(&cx, q)), "orig");
    }

    #[test]
    fn finally_with_non_callable_passes_both_sides() {
        let mut cx = cx();
        let p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let q = call_m(&mut cx, p, "finally", &[JSValue::Undefined]).unwrap();
        let r = call_m(&mut cx, q, "finally", &[JSValue::Null]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, r), 1);
        assert_eq!(val(&cx, r).as_number(), Some(1.0));
        let p2 = stat(&mut cx, "reject", &[txt("z")]).unwrap();
        let q2 = call_m(&mut cx, p2, "finally", &[num(7.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, q2), 2);
        assert_eq!(s(val(&cx, q2)), "z");
    }

    #[test]
    fn finally_then_chain_keeps_value_across_ticks() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[num(3.0)]).unwrap();
        let q = call_m(&mut cx, p, "finally", &[tag_fn(&mut cx, snk, "fin")]).unwrap();
        let r = call_m(&mut cx, q, "then", &[add_fn(&mut cx, 1.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(tags(&cx, snk), vec!["fin"]);
        assert_eq!(val(&cx, r).as_number(), Some(4.0));
    }

    // ————————————————————————————— all —————————————————————————————

    #[test]
    fn all_of_empty_iterable_fulfills_empty_array() {
        let mut cx = cx();
        let p = stat(&mut cx, "all", &[arr(&mut cx, &[])]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 1);
        assert_eq!(cx.array_len(val(&cx, p).as_object().unwrap()), 0);
    }

    #[test]
    fn all_keeps_index_order_not_completion_order() {
        let mut cx = cx();
        let a = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let b = stat(&mut cx, "resolve", &[num(2.0)]).unwrap();
        let p = stat(&mut cx, "all", &[arr(&mut cx, &[b, a])]).unwrap();
        drain(&mut cx);
        let e = cx.array_elems(val(&cx, p).as_object().unwrap());
        assert_eq!(e[0].as_number(), Some(2.0));
        assert_eq!(e[1].as_number(), Some(1.0));
    }

    #[test]
    fn all_waits_for_the_slowest_member() {
        let mut cx = cx();
        let fast = stat(&mut cx, "resolve", &[txt("fast")]).unwrap();
        let (slow, sres, _) = gate(&mut cx);
        let p = stat(&mut cx, "all", &[arr(&mut cx, &[fast, slow])]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 0);
        cx.call(sres, JSValue::Undefined, &[txt("slow")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 1);
        let e = cx.array_elems(val(&cx, p).as_object().unwrap());
        assert_eq!(s(e[1].clone()), "slow");
    }

    #[test]
    fn all_rejects_with_the_first_reason() {
        let mut cx = cx();
        let ok = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let bad = stat(&mut cx, "reject", &[txt("first")]).unwrap();
        let p = stat(&mut cx, "all", &[arr(&mut cx, &[ok, bad])]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 2);
        assert_eq!(s(val(&cx, p)), "first");
    }

    #[test]
    fn all_ignores_later_rejections() {
        let mut cx = cx();
        let (a, _, arej) = gate(&mut cx);
        let (b, _, brej) = gate(&mut cx);
        let p = stat(&mut cx, "all", &[arr(&mut cx, &[a, b])]).unwrap();
        cx.call(arej, JSValue::Undefined, &[txt("A")]).unwrap();
        drain(&mut cx);
        cx.call(brej, JSValue::Undefined, &[txt("B")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 2);
        assert_eq!(s(val(&cx, p)), "A");
    }

    #[test]
    fn all_adopts_thenables() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Fulfill, num(8.0));
        let p = stat(&mut cx, "all", &[arr(&mut cx, &[th])]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 1);
        assert_eq!(
            cx.array_elems(val(&cx, p).as_object().unwrap())[0].as_number(),
            Some(8.0)
        );
    }

    #[test]
    fn all_resolves_plain_values() {
        let mut cx = cx();
        let p = stat(
            &mut cx,
            "all",
            &[arr(&mut cx, &[num(1.0), JSValue::TRUE, JSValue::Null])],
        )
        .unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 1);
        let e = cx.array_elems(val(&cx, p).as_object().unwrap());
        assert_eq!(e.len(), 3);
        assert!(e[2].is_null());
    }

    #[test]
    fn all_non_iterable_rejects_type_error() {
        let mut cx = cx();
        let p = stat(&mut cx, "all", &[num(1.0)]).unwrap();
        assert_eq!(state(&cx, p), 2);
        assert_eq!(err_kind(&cx, val(&cx, p)), "TypeError");
    }

    #[test]
    fn all_accepts_a_custom_iterator() {
        let mut cx = cx();
        let it = make_simple_array_iterator(&mut cx, arr(&mut cx, &[num(1.0), num(2.0)]));
        let p = stat(&mut cx, "all", &[it]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 1);
        assert_eq!(cx.array_len(val(&cx, p).as_object().unwrap()), 2);
    }

    #[test]
    fn all_result_is_a_fresh_array() {
        let mut cx = cx();
        let input = arr(&mut cx, &[num(1.0)]);
        let p = stat(&mut cx, "all", &[input.clone()]).unwrap();
        drain(&mut cx);
        let out = val(&cx, p);
        assert!(!same(&out, &input));
        assert_eq!(cx.array_len(out.as_object().unwrap()), 1);
    }

    #[test]
    fn all_rejects_thenables_that_reject() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Reject, txt("nope"));
        let p = stat(&mut cx, "all", &[arr(&mut cx, &[th])]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 2);
        assert_eq!(s(val(&cx, p)), "nope");
    }

    // ————————————————————————————— allSettled —————————————————————————————

    #[test]
    fn all_settled_record_shape() {
        let mut cx = cx();
        let ok = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let bad = stat(&mut cx, "reject", &[txt("why")]).unwrap();
        let p = stat(&mut cx, "allSettled", &[arr(&mut cx, &[ok, bad])]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 1);
        let recs = cx.array_elems(val(&cx, p).as_object().unwrap());
        assert_eq!(
            s(cx.get(recs[0].clone(), JSValue::from("status")).unwrap()),
            "fulfilled"
        );
        assert_eq!(
            cx.get(recs[0].clone(), JSValue::from("value"))
                .unwrap()
                .as_number(),
            Some(1.0)
        );
        assert!(!cx.has(recs[0].clone(), JSValue::from("reason")).unwrap());
        assert_eq!(
            s(cx.get(recs[1].clone(), JSValue::from("status")).unwrap()),
            "rejected"
        );
        assert_eq!(
            s(cx.get(recs[1].clone(), JSValue::from("reason")).unwrap()),
            "why"
        );
        assert!(!cx.has(recs[1].clone(), JSValue::from("value")).unwrap());
    }

    #[test]
    fn all_settled_records_have_exactly_two_keys() {
        let mut cx = cx();
        let p = stat(
            &mut cx,
            "allSettled",
            &[arr(&mut cx, &[num(4.0), JSValue::Null])],
        )
        .unwrap();
        drain(&mut cx);
        let recs = cx.array_elems(val(&cx, p).as_object().unwrap());
        assert_eq!(cx.own_keys(recs[0].as_object().unwrap()).len(), 2);
        assert_eq!(cx.own_keys(recs[1].as_object().unwrap()).len(), 2);
    }

    #[test]
    fn all_settled_of_empty_iterable() {
        let mut cx = cx();
        let p = stat(&mut cx, "allSettled", &[arr(&mut cx, &[])]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 1);
        assert_eq!(cx.array_len(val(&cx, p).as_object().unwrap()), 0);
    }

    #[test]
    fn all_settled_waits_for_every_member() {
        let mut cx = cx();
        let (a, _, arej) = gate(&mut cx);
        let (b, bres, _) = gate(&mut cx);
        let p = stat(&mut cx, "allSettled", &[arr(&mut cx, &[a, b])]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 0);
        cx.call(arej, JSValue::Undefined, &[txt("x")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 0);
        cx.call(bres, JSValue::Undefined, &[num(9.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 1);
        let recs = cx.array_elems(val(&cx, p).as_object().unwrap());
        assert_eq!(
            s(cx.get(recs[0].clone(), JSValue::from("status")).unwrap()),
            "rejected"
        );
        assert_eq!(
            s(cx.get(recs[1].clone(), JSValue::from("status")).unwrap()),
            "fulfilled"
        );
    }

    #[test]
    fn all_settled_keeps_index_order() {
        let mut cx = cx();
        let (a, _, arej) = gate(&mut cx);
        let (b, bres, _) = gate(&mut cx);
        let p = stat(&mut cx, "allSettled", &[arr(&mut cx, &[a, b])]).unwrap();
        cx.call(bres, JSValue::Undefined, &[num(2.0)]).unwrap();
        cx.call(arej, JSValue::Undefined, &[txt("a")]).unwrap();
        drain(&mut cx);
        let recs = cx.array_elems(val(&cx, p).as_object().unwrap());
        assert_eq!(
            s(cx.get(recs[0].clone(), JSValue::from("status")).unwrap()),
            "rejected"
        );
        assert_eq!(
            cx.get(recs[1].clone(), JSValue::from("value"))
                .unwrap()
                .as_number(),
            Some(2.0)
        );
    }

    #[test]
    fn all_settled_records_plain_values_as_fulfilled() {
        let mut cx = cx();
        let p = stat(&mut cx, "allSettled", &[arr(&mut cx, &[txt("v")])]).unwrap();
        drain(&mut cx);
        let rec = cx.array_elems(val(&cx, p).as_object().unwrap())[0].clone();
        assert_eq!(s(cx.get(rec, JSValue::from("value")).unwrap()), "v");
    }

    #[test]
    fn all_settled_non_iterable_rejects() {
        let mut cx = cx();
        let p = stat(&mut cx, "allSettled", &[JSValue::Null]).unwrap();
        assert_eq!(state(&cx, p), 2);
        assert_eq!(err_kind(&cx, val(&cx, p)), "TypeError");
    }

    // ————————————————————————————— race —————————————————————————————

    #[test]
    fn race_first_fulfillment_wins() {
        let mut cx = cx();
        let (slow, _, _) = gate(&mut cx);
        let fast = stat(&mut cx, "resolve", &[txt("fast")]).unwrap();
        let p = stat(&mut cx, "race", &[arr(&mut cx, &[slow, fast])]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 1);
        assert_eq!(s(val(&cx, p)), "fast");
    }

    #[test]
    fn race_first_rejection_wins() {
        let mut cx = cx();
        let (a, _, _) = gate(&mut cx);
        let (b, _, brej) = gate(&mut cx);
        let p = stat(&mut cx, "race", &[arr(&mut cx, &[a, b])]).unwrap();
        cx.call(brej, JSValue::Undefined, &[txt("B")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 2);
        assert_eq!(s(val(&cx, p)), "B");
    }

    #[test]
    fn race_settles_exactly_once() {
        let mut cx = cx();
        let a = stat(&mut cx, "resolve", &[txt("first")]).unwrap();
        let b = stat(&mut cx, "resolve", &[txt("second")]).unwrap();
        let p = stat(&mut cx, "race", &[arr(&mut cx, &[a, b])]).unwrap();
        drain(&mut cx);
        assert_eq!(s(val(&cx, p)), "first");
    }

    #[test]
    fn race_later_settlement_cannot_change_the_result() {
        let mut cx = cx();
        let (a, ares, _) = gate(&mut cx);
        let (b, _, brej) = gate(&mut cx);
        let p = stat(&mut cx, "race", &[arr(&mut cx, &[a, b])]).unwrap();
        cx.call(brej, JSValue::Undefined, &[txt("B")]).unwrap();
        drain(&mut cx);
        cx.call(ares, JSValue::Undefined, &[txt("A")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 2);
        assert_eq!(s(val(&cx, p)), "B");
    }

    #[test]
    fn race_of_empty_iterable_never_settles() {
        let mut cx = cx();
        let p = stat(&mut cx, "race", &[arr(&mut cx, &[])]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 0);
    }

    #[test]
    fn race_non_iterable_rejects() {
        let mut cx = cx();
        let p = stat(&mut cx, "race", &[num(0.0)]).unwrap();
        assert_eq!(state(&cx, p), 2);
    }

    #[test]
    fn race_adopts_thenables() {
        let mut cx = cx();
        let th = thenable(&mut cx, Thenable::Fulfill, num(6.0));
        let p = stat(&mut cx, "race", &[arr(&mut cx, &[th])]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 1);
        assert_eq!(val(&cx, p).as_number(), Some(6.0));
    }

    // ————————————————————————————— any —————————————————————————————

    #[test]
    fn any_first_fulfillment_wins() {
        let mut cx = cx();
        let bad = stat(&mut cx, "reject", &[txt("e1")]).unwrap();
        let good = stat(&mut cx, "resolve", &[txt("ok")]).unwrap();
        let p = stat(&mut cx, "any", &[arr(&mut cx, &[bad, good])]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 1);
        assert_eq!(s(val(&cx, p)), "ok");
    }

    #[test]
    fn any_ignores_rejections_while_one_pends() {
        let mut cx = cx();
        let (a, _, arej) = gate(&mut cx);
        let (b, _, _) = gate(&mut cx);
        let p = stat(&mut cx, "any", &[arr(&mut cx, &[a, b])]).unwrap();
        cx.call(arej, JSValue::Undefined, &[txt("A")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 0, "one still pending");
    }

    #[test]
    fn any_fulfillment_beats_pending_rejections() {
        let mut cx = cx();
        let (a, _, arej) = gate(&mut cx);
        let good = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        let p = stat(&mut cx, "any", &[arr(&mut cx, &[a, good])]).unwrap();
        cx.call(arej, JSValue::Undefined, &[txt("A")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 1);
        assert_eq!(val(&cx, p).as_number(), Some(1.0));
    }

    #[test]
    fn any_all_rejected_rejects_aggregate_error() {
        let mut cx = cx();
        let (a, _, arej) = gate(&mut cx);
        let (b, _, brej) = gate(&mut cx);
        let p = stat(&mut cx, "any", &[arr(&mut cx, &[a, b])]).unwrap();
        cx.call(arej, JSValue::Undefined, &[txt("A")]).unwrap();
        cx.call(brej, JSValue::Undefined, &[txt("B")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 2);
        let reason = val(&cx, p);
        assert_eq!(err_kind(&cx, reason), "AggregateError");
        assert_eq!(
            s(cx.get(reason.clone(), JSValue::from("message")).unwrap()),
            "All promises were rejected"
        );
        let errs = cx.get(reason, JSValue::from("errors")).unwrap();
        let e = cx.array_elems(errs.as_object().unwrap());
        assert_eq!(e.len(), 2);
        assert_eq!(s(e[0].clone()), "A");
        assert_eq!(s(e[1].clone()), "B");
    }

    #[test]
    fn any_aggregate_keeps_reason_identity() {
        let mut cx = cx();
        let e1 = cx.new_plain().as_object().unwrap();
        let e2 = cx.new_plain().as_object().unwrap();
        let r1 = stat(&mut cx, "reject", &[JSValue::Object(e1)]).unwrap();
        let r2 = stat(&mut cx, "reject", &[JSValue::Object(e2)]).unwrap();
        let p = stat(&mut cx, "any", &[arr(&mut cx, &[r1, r2])]).unwrap();
        drain(&mut cx);
        let errs = cx.get(val(&cx, p), JSValue::from("errors")).unwrap();
        let e = cx.array_elems(errs.as_object().unwrap());
        assert!(same(&e[0], &JSValue::Object(e1)));
        assert!(same(&e[1], &JSValue::Object(e2)));
    }

    #[test]
    fn any_single_rejection_aggregates() {
        let mut cx = cx();
        let (a, _, arej) = gate(&mut cx);
        let p = stat(&mut cx, "any", &[arr(&mut cx, &[a])]).unwrap();
        cx.call(arej, JSValue::Undefined, &[txt("only")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 2);
        let errs = cx.get(val(&cx, p), JSValue::from("errors")).unwrap();
        assert_eq!(cx.array_len(errs.as_object().unwrap()), 1);
    }

    #[test]
    fn any_of_empty_iterable_never_settles() {
        let mut cx = cx();
        let p = stat(&mut cx, "any", &[arr(&mut cx, &[])]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 0);
    }

    #[test]
    fn any_non_iterable_rejects_type_error() {
        let mut cx = cx();
        let p = stat(&mut cx, "any", &[JSValue::Undefined]).unwrap();
        assert_eq!(state(&cx, p), 2);
        assert_eq!(err_kind(&cx, val(&cx, p)), "TypeError");
    }

    #[test]
    fn any_late_fulfillment_after_aggregate_is_ignored() {
        let mut cx = cx();
        let (a, ares, arej) = gate(&mut cx);
        let (b, _, brej) = gate(&mut cx);
        let p = stat(&mut cx, "any", &[arr(&mut cx, &[a, b])]).unwrap();
        cx.call(brej, JSValue::Undefined, &[txt("B")]).unwrap();
        cx.call(arej, JSValue::Undefined, &[txt("A")]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 2);
        cx.call(ares, JSValue::Undefined, &[num(1.0)]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 2, "the aggregate already won");
    }

    #[test]
    fn any_of_plain_values_fulfills_with_the_first() {
        let mut cx = cx();
        let p = stat(&mut cx, "any", &[arr(&mut cx, &[num(1.0), num(2.0)])]).unwrap();
        drain(&mut cx);
        assert_eq!(state(&cx, p), 1);
        assert_eq!(val(&cx, p).as_number(), Some(1.0));
    }

    // ————————————————————————————— microtask plumbing —————————————————————————————

    #[test]
    fn jobs_drain_fifo() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        for _ in 0..3 {
            let rec = tag_fn(&mut cx, snk, "job");
            cx.enqueue_job(crate::context::Job {
                callback: rec,
                this: JSValue::Undefined,
                args: vec![],
                cap: None,
            });
        }
        cx.run_jobs().unwrap();
        assert_eq!(logged(&cx, snk), 3);
    }

    #[test]
    fn a_reaction_precedes_a_job_enqueued_after_it() {
        let mut cx = cx();
        let snk = sink(&mut cx);
        let p = stat(&mut cx, "resolve", &[JSValue::Undefined]).unwrap();
        call_m(&mut cx, p, "then", &[tag_fn(&mut cx, snk, "reaction")]).unwrap();
        let peer = tag_fn(&mut cx, snk, "peer");
        cx.enqueue_job(crate::context::Job {
            callback: peer,
            this: JSValue::Undefined,
            args: vec![],
            cap: None,
        });
        cx.run_jobs().unwrap();
        assert_eq!(tags(&cx, snk), vec!["reaction", "peer"]);
    }

    #[test]
    fn the_queue_is_quiet_after_draining() {
        let mut cx = cx();
        let _p = stat(&mut cx, "all", &[arr(&mut cx, &[num(1.0)])]).unwrap();
        assert!(cx.has_jobs());
        drain(&mut cx);
        assert!(!cx.has_jobs());
    }

    #[test]
    fn an_already_settled_resolve_enqueues_nothing() {
        let mut cx = cx();
        let _p = stat(&mut cx, "resolve", &[num(1.0)]).unwrap();
        assert!(!cx.has_jobs());
    }

    #[test]
    fn combinator_reactions_chain_through_jobs() {
        let mut cx = cx();
        let p = stat(&mut cx, "all", &[arr(&mut cx, &[num(1.0), num(2.0)])]).unwrap();
        let q = call_m(&mut cx, p, "then", &[add_fn(&mut cx, 100.0)]).unwrap();
        drain(&mut cx);
        let e = cx.array_elems(val(&cx, q).as_object().unwrap());
        assert_eq!(e.len(), 2);
    }

    // ————————————————————————————— shared iterator helper —————————————————————————————

    #[test]
    fn simple_iterator_visits_every_value() {
        let mut cx = cx();
        let it = make_simple_array_iterator(&mut cx, arr(&mut cx, &[num(1.0), num(2.0), num(3.0)]));
        let io = it.as_object().unwrap();
        let mut seen = Vec::new();
        while let Some(v) = cx.iter_step(io).unwrap() {
            seen.push(v);
        }
        assert_eq!(seen.len(), 3);
        assert_eq!(seen[2].as_number(), Some(3.0));
    }

    #[test]
    fn simple_iterator_returns_itself() {
        let mut cx = cx();
        let it = make_simple_array_iterator(&mut cx, arr(&mut cx, &[num(1.0)]));
        let again = cx.get(it.clone(), cx.realm().wks.iterator.clone()).unwrap();
        assert!(same(&it, &again));
    }

    #[test]
    fn simple_iterator_prototype_is_iterator_proto() {
        let mut cx = cx();
        let it = make_simple_array_iterator(&mut cx, arr(&mut cx, &[]));
        let p = cx.heap.proto_of(it.as_object().unwrap()).flatten().unwrap();
        assert_eq!(p, cx.realm().iterator_proto);
    }

    /// `Some(str)` for strings, `""` otherwise (keeps asserts terse).
    fn s(v: JSValue) -> String {
        match &v {
            JSValue::Str(rc) => rc.to_string(),
            other => format!("<{:?}>", std::mem::discriminant(other)),
        }
    }
}
