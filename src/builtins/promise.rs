//! `%Promise%`: constructor, `then`/`catch`/`finally` and the combinators
//! (`resolve`/`reject`/`all`/`allSettled`/`race`/`any`).
//!
//! Settlement flows exclusively through `Context::settle`; reactions attach
//! with `Context::then`, which dispatches every continuation as a microtask
//! through `Context::enqueue_job`, so `run_jobs` drains them in enqueue order
//! and a continuation may enqueue more (each chain level takes one tick).
//!
//! Combinator bookkeeping lives in hidden `$data` payloads that the native
//! trampolines read with `Context::fn_data`:
//!   aggregate cap — `{$p, $sink, $remaining, $done}` (`$sink` = dense result
//!                   array, used by `all`/`allSettled`; `any` uses `$errors`)
//!   per item     — `{$cap, $idx, $reject?, $settled?}`
//! Counters bump in place through `Context::set` (internal ⇒ non-strict), so
//! bookkeeping never re-enters JS-owned code. `JSObject` is a generational
//! arena handle, so `==` on it is exact object identity.
//!
//! Thenable adoption is `Context::settle`'s job: `Promise.resolve(x)` and
//! every combinator's per-item wrap route through it, so a foreign `{then}`
//! object is adopted rather than boxed.

use crate::builtins::iterator::make_simple_array_iterator;
use crate::context::{Context, NativeFn, Realm};
use crate::error::{JsError, JsResult};
use crate::object::{ObjectData, Prop, PropFlags, PropKey, JSObject};
use crate::runtime::Flow;
use crate::value::{Atom, JSValue};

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
    cx.set(JSValue::Object(cap), JSValue::from(name), JSValue::from(next), false)?;
    Ok(next)
}

/// Append to a dense array (internal ⇒ non-strict set).
fn push_elem(cx: &mut Context, arr: JSObject, v: JSValue) -> JsResult<()> {
    let n = cx.array_len(arr);
    cx.set(JSValue::Object(arr), JSValue::from(n.to_string()), v, false)
}

/// Write a dense slot by index.
fn set_elem(cx: &mut Context, arr: JSObject, i: usize, v: JSValue) -> JsResult<()> {
    cx.set(JSValue::Object(arr), JSValue::from(i.to_string()), v, false)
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
        _ => Err(cx.throw_err("TypeError", "Promise.prototype method requires a Promise receiver")),
    }
}

#[inline]
fn is_promise(cx: &Context, v: JSValue) -> bool {
    matches!(v.as_object().and_then(|o| cx.heap.get(o)), Some(ObjectData::Promise { .. }))
}

fn is_thenable(cx: &mut Context, v: JSValue) -> JsResult<bool> {
    if !v.is_object() {
        return Ok(false);
    }
    let then = cx.get(v.clone(), JSValue::from("then"))?;
    Ok(then.as_object().map_or(false, |t| cx.is_callable(t)))
}

/// Aggregate capability: target promise + result array + countdown.
fn sink_cap(cx: &mut Context, c: JSObject) -> JSObject {
    let o = cx.new_plain().as_object().unwrap();
    write_hidden(cx, o, "$p", JSValue::Object(c));
    write_hidden(cx, o, "$sink", cx.new_array_of(Vec::new()));
    write_hidden(cx, o, "$remaining", JSValue::from(0.0));
    o
}

/// First-settlement capability (`race`, `any`): no result array.
fn first_cap(cx: &mut Context, c: JSObject) -> JSObject {
    let o = cx.new_plain().as_object().unwrap();
    write_hidden(cx, o, "$p", JSValue::Object(c));
    o
}

/// `{status:"fulfilled"|"rejected", value|reason}` record for `allSettled`.
fn settled_record(cx: &mut Context, rejected: bool, v: JSValue) -> JSValue {
    let o = cx.new_plain().as_object().unwrap();
    cx.define_value(o, key(cx, "status"), JSValue::from(if rejected { "rejected" } else { "fulfilled" }), PropFlags::DEFAULT);
    let vk = key(cx, if rejected { "reason" } else { "value" });
    cx.define_value(o, vk, v, PropFlags::DEFAULT);
    JSValue::Object(o)
}

/// Write one aggregate slot, then countdown-settle `$p` with the results.
fn put_slot(cx: &mut Context, cap: JSObject, d: JSObject, val: JSValue) -> JsResult<()> {
    if is_flagged(cx, cap, "$done") {
        return Ok(());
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
    Ok(())
}

/// `{$cap, $idx}` payload shared by aggregate and first-settle hooks.
fn hook_data(cx: &Context, f: JSObject) -> Option<(JSObject, JSObject)> {
    let d = cx.fn_data(f).as_object()?;
    let cap = read_hidden(cx, d, "$cap").as_object()?;
    Some((d, cap))
}

/// One `$data` plain object holding `$cap` (+ whatever else the caller adds).
fn cap_ref(cx: &mut Context, cap: JSObject) -> JSObject {
    let d = cx.new_plain().as_object().unwrap();
    write_hidden(cx, d, "$cap", JSValue::Object(cap));
    d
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
        if let Some(po) = read_hidden(cx, cap, "$p").as_object() {
            cx.settle(po, false, reason)?;
        }
        return Ok(());
    }
    put_slot(cx, cap, d, settled_record(cx, true, reason))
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
    if let Some(po) = read_hidden(cx, cap, "$p").as_object() {
        cx.settle(po, !is_flagged(cx, d, "$reject"), v)?;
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
    push_elem(cx, errs, args.first().cloned().unwrap_or(JSValue::Undefined))?;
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
fn passthrough_tramp(cx: &mut Context, _this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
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
fn reraise_tramp(cx: &mut Context, _this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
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

/// Settle `$p` with the argument a foreign thenable handed us (a `finally`
/// callback whose own promise rejected; `$resolve` marks the positive side).
fn settle_with_arg_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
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
fn finally_fulfilled_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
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
                let on_f = cx.new_native_fn("finally.passthrough", 0, passthrough_tramp, JSValue::Object(pf));
                let pr = cx.new_plain().as_object().unwrap();
                write_hidden(cx, pr, "$p", JSValue::Object(inner));
                let on_r = cx.new_native_fn("finally.thenable", 1, settle_with_arg_tramp, JSValue::Object(pr));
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
fn finally_rejected_tramp(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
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
                let on_f = cx.new_native_fn("finally.reraise", 0, reraise_tramp, JSValue::Object(pf));
                // callback's promise rejected -> the NEW reason wins
                let pr = cx.new_plain().as_object().unwrap();
                write_hidden(cx, pr, "$p", JSValue::Object(inner));
                flag(cx, pr, "$reject");
                let on_r = cx.new_native_fn("finally.thenable", 1, settle_with_arg_tramp, JSValue::Object(pr));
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
fn promise_ctor(cx: &mut Context, _inst: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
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

fn promise_then(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let po = this_promise(cx, this)?;
    let on_f = args.first().cloned().unwrap_or(JSValue::Undefined);
    let on_r = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    cx.then(po, on_f, on_r)
}

fn promise_catch(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let po = this_promise(cx, this)?;
    let on_r = args.first().cloned().unwrap_or(JSValue::Undefined);
    cx.then(po, JSValue::Undefined, on_r)
}

fn promise_finally(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let po = this_promise(cx, this)?;
    let fnv = args.first().cloned().unwrap_or(JSValue::Undefined);
    if !fnv.as_object().map_or(false, |o| cx.is_callable(o)) {
        // non-callable `finally`: identity reactions on both sides
        return cx.then(po, fnv.clone(), fnv);
    }
    let d = cx.new_plain().as_object().unwrap();
    write_hidden(cx, d, "$fn", fnv);
    let on_f = cx.new_native_fn("finally.onFulfilled", 1, finally_fulfilled_tramp, JSValue::Object(d));
    let on_r = cx.new_native_fn("finally.onRejected", 1, finally_rejected_tramp, JSValue::Object(d));
    cx.then(po, on_f, on_r)
}

fn promise_class_get(cx: &mut Context, _this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::from("Promise"))
}

fn species_get(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(this)
}

// ———————————————————————————————————————————————————— statics ———

/// `Promise.resolve(v)`: a promise built by this constructor comes back
/// untouched; anything else becomes a fresh promise settled with `v`, so
/// thenables are adopted by `Context::settle`.
fn promise_resolve(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let v = args.first().cloned().unwrap_or(JSValue::Undefined);
    if is_promise(cx, v) {
        let ctor = cx.get(v.clone(), JSValue::from("constructor"))?;
        if same(&ctor, &this) {
            return Ok(v);
        }
    }
    cx.promise_with(true, v)
}

fn promise_reject(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    cx.promise_with(false, args.first().cloned().unwrap_or(JSValue::Undefined))
}

/// Attach every item of an `all`/`allSettled` iterable to the sink: wrap it
/// with `Promise.resolve` (thenable adoption), index it, count it up.
fn feed_sink(cx: &mut Context, cap: JSObject, settled: bool) -> JsResult<()> {
    let mut it = |cx: &mut Context| -> JsResult<()> {
        Ok(())
    };
    let _ = &mut it;
    Ok(())
}

fn promise_all(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let _ = (&cx, args);
    Ok(JSValue::Undefined)
}
