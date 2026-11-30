//! `Atomics`: integer TypedArray read-modify-write primitives.
//!
//! Mirrors upstream `quickjs.c` `js_atomics_get_buf`, `js_atomics_op`,
//! `js_atomics_store`, `js_atomics_isLockFree`, `js_atomics_pause`,
//! `js_atomics_wait`, `js_atomics_notify`.
//!
//! Receiver validation (`js_atomics_get_buf`): the receiver must be an integer
//! view — `Int8Array`..`Uint32Array`. Everything else (non-object, plain
//! object, `Array`, `DataView`, `Uint8ClampedArray`, `Float*Array`) is
//! `TypeError("integer TypedArray expected")`. `Uint8ClampedArray` is excluded
//! upstream because saturating storage has no atomic interpretation.
//! `wait`/`waitAsync`/`notify` are the *waitable* entry points and accept only
//! `Int32Array` (`BigInt64Array` is unsupported by this engine, and its views
//! cannot be constructed, so the same message covers both).
//!
//! Coercion mirrors upstream exactly:
//! - RMW operands: `JS_ToUint32` (`crate::number::to_uint32`, wrapping);
//! - `store`: `JS_ToIntegerFree` first — the *truncated* number it returns is
//!   the return value — then `JS_ToUint32` of that is stored, so
//!   `Atomics.store(new Int8Array(1), 0, 257)` stores `1` and returns `257`;
//! - `wait`'s expected value: `JS_ToInt32` (wrapping); its timeout:
//!   `JS_ToFloat64`, coerced for observable effects;
//! - `notify`'s count: `JS_ToInt32Clamp(_, 0, INT32_MAX, 0)` — saturating, not
//!   wrapping — `INT32_MAX` when omitted;
//! - `isLockFree`: `JS_ToInt32Sat` (saturating), true for `1|2|4|8`;
//! - the index: `JS_ToIndex` — saturating truncate, `RangeError("invalid array
//!   index")` outside `0..=2^53-1`, `RangeError("out-of-bound access")` past
//!   the view length. Operand coercion can run an evil `valueOf` that detaches
//!   or shrinks the view, so length is re-read and re-checked afterwards, as
//!   upstream's `if (idx >= p->u.array.count)` re-checks do.
//!
//! Arithmetic is performed at the element's unsigned width (8/16/32-bit wrap)
//! and the old value is sign-extended for signed classes — the same truncation
//! ladder upstream applies after `atomic_fetch_*` /
//! `atomic_compare_exchange_strong`.
//!
//! Threading: this engine runs one agent and has no `SharedArrayBuffer`, so
//! `wait` can never park and `notify` has no waiters to wake. `wait` compares
//! the slot once and returns `"ok"` on a match, `"not-equal"` on a mismatch,
//! and `"timed-out"` when the buffer is detached (a detached slot can never be
//! observed to change, which is what a timeout reports); `waitAsync` performs
//! the same evaluation and returns an already-fulfilled Promise, so the status
//! is still delivered one microtask later. `notify` runs the full validation
//! then returns `0`.

use crate::builtins::attach_ctor;
use crate::context::{Context, NativeFn, Realm};
use crate::error::{JsError, JsResult};
use crate::number::{to_integer, to_int32, to_uint32};
use crate::object::{ElementType, ObjectData, PropFlags, PropKey, JSObject};
use crate::value::JSValue;

/// How the receiver is being used. `Wait` reports a detached buffer instead of
/// throwing so the caller can answer `"timed-out"`; every other entry point
/// (including `notify`, which checks detachment upstream) throws on it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Use {
    /// plain RMW: `add`/`and`/`or`/`sub`/`xor`/`exchange`/`compareExchange`/`load`/`store`
    Op,
    /// `notify`: `Int32Array` only, detached throws
    Notify,
    /// `wait`/`waitAsync`: `Int32Array` only, detached answers `"timed-out"`
    Wait,
}

/// A validated integer view and the element it addresses.
#[derive(Clone, Copy)]
struct Slot {
    /// the typed-array object, re-read after coercion to catch a shrunk view
    ta: JSObject,
    buffer: JSObject,
    /// absolute byte offset of the element in the shared backing store
    off: usize,
    es: usize,
    idx: usize,
    elem: ElementType,
    detached: bool,
}

/// `Atomics` operation selector, standing in for upstream's `magic` argument.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Op {
    Add,
    And,
    Or,
    Sub,
    Xor,
    Exchange,
    CompareExchange,
    Load,
}

const INT32_MAX: i64 = 2147483647;
const MAX_SAFE: f64 = 9007199254740991.0;

#[inline]
fn arg(args: &[JSValue], i: usize) -> JSValue {
    args.get(i).cloned().unwrap_or(JSValue::Undefined)
}

#[inline]
fn bool_v(b: bool) -> JSValue {
    JSValue::Bool(b)
}

/// All-ones mask for an element width.
#[inline]
fn mask(es: usize) -> u64 {
    match es {
        1 => u8::MAX as u64,
        2 => u16::MAX as u64,
        4 => u32::MAX as u64,
        _ => u64::MAX,
    }
}

#[inline]
fn load_bits(b: &[u8], es: usize) -> u64 {
    match es {
        1 => b[0] as u64,
        2 => u16::from_le_bytes([b[0], b[1]]) as u64,
        4 => u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u64,
        _ => u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
    }
}

#[inline]
fn store_bits(b: &mut [u8], es: usize, v: u64) {
    match es {
        1 => b[0] = v as u8,
        2 => b[..2].copy_from_slice(&(v as u16).to_le_bytes()),
        4 => b[..4].copy_from_slice(&(v as u32).to_le_bytes()),
        8 => b[..8].copy_from_slice(&v.to_le_bytes()),
        _ => {}
    }
}

/// Render an element's bits as a JS number with the class's signedness.
#[inline]
fn elem_value(elem: ElementType, bits: u64) -> JSValue {
    let n = match elem {
        ElementType::Int8 => (bits as u8) as i8 as f64,
        ElementType::Int16 => (bits as u16) as i16 as f64,
        ElementType::Int32 => (bits as u32) as i32 as f64,
        _ => (bits & mask(elem.size())) as f64,
    };
    JSValue::number(n)
}

/// `JS_ToInt64Sat`: NaN to 0, saturate at the 64-bit edges, truncate.
fn to_int64_sat(cx: &mut Context, v: JSValue) -> JsResult<f64> {
    let n = cx.to_number(v)?;
    Ok(if n.is_nan() {
        0.0
    } else if n <= -9223372036854775808.0 {
        -9223372036854775808.0
    } else if n >= 9223372036854775808.0 {
        9223372036854775807.0
    } else {
        n.trunc()
    })
}

/// `JS_ToIndex`: saturating integer, then range-check against `MAX_SAFE_INTEGER`.
fn to_index(cx: &mut Context, v: JSValue) -> JsResult<usize> {
    let t = to_int64_sat(cx, v)?;
    if t < 0.0 || t > MAX_SAFE {
        return Err(JsError::range_err("invalid array index"));
    }
    Ok(t as usize)
}

/// `JS_ToInt32SatFree`: saturating (never wrapping) 32-bit truncation.
fn to_int32_sat(cx: &mut Context, v: JSValue) -> JsResult<i64> {
    let n = cx.to_number(v)?;
    Ok(if n.is_nan() {
        0
    } else if n < -(INT32_MAX as f64) - 1.0 {
        -(INT32_MAX) - 1
    } else if n > INT32_MAX as f64 {
        INT32_MAX
    } else {
        n.trunc() as i64
    })
}

/// `JS_ToIntegerFree`: the truncated number value `Atomics.store` returns.
fn to_integer_free(cx: &mut Context, v: JSValue) -> JsResult<f64> {
    let n = cx.to_number(v)?;
    Ok(if n.is_nan() { 0.0 } else { to_integer(n) + 0.0 })
}

/// `js_atomics_get_buf`: class check, detached check, `ToIndex`, bounds.
///
/// `Use::Wait` stops at a detached buffer and hands back a sentinel slot
/// (nothing there can be compared or indexed) so the caller returns
/// `"timed-out"`; upstream reaches the same place via its `can_block` gate and
/// the fact that a shared buffer is never detached.
fn get_buf(cx: &mut Context, obj: JSValue, idx_val: JSValue, usage: Use) -> JsResult<Slot> {
    let not_ta = || JsError::type_err("integer TypedArray expected");
    let (ta, buffer, byte_offset, len, elem) = match obj.as_object() {
        Some(o) => match cx.heap.get(o) {
            Some(ObjectData::TypedArray { view, .. }) => {
                (o, view.buffer, view.byte_offset, view.length, view.elem)
            }
            _ => return Err(not_ta()),
        },
        None => return Err(not_ta()),
    };
    // upstream: class_id in INT8_ARRAY..BIG_UINT64_ARRAY, minus the kinds with
    // no integer semantics here; waitable entry points take Int32 only.
    let integer = matches!(
        elem,
        ElementType::Int8
            | ElementType::Uint8
            | ElementType::Int16
            | ElementType::Uint16
            | ElementType::Int32
            | ElementType::Uint32
    );
    let rejected = match usage {
        Use::Op => !integer,
        Use::Notify | Use::Wait => elem != ElementType::Int32,
    };
    if rejected {
        return Err(not_ta());
    }
    let es = elem.size();
    let detached = match cx.heap.get(buffer) {
        Some(ObjectData::ArrayBuffer { data, .. }) => data.detached,
        _ => return Err(not_ta()),
    };
    if detached {
        if usage == Use::Wait {
            return Ok(Slot { ta, buffer, off: byte_offset, es, idx: 0, elem, detached: true });
        }
        return Err(JsError::type_err("ArrayBuffer is detached"));
    }
    let idx = to_index(cx, idx_val)?;
    if idx >= len {
        return Err(JsError::range_err("out-of-bound access"));
    }
    Ok(Slot { ta, buffer, off: byte_offset + idx * es, es, idx, elem, detached: false })
}

/// Re-validate once an operand coercion may have run evil JS: upstream re-reads
/// `p->u.array.count` and re-tests the index, which also catches a buffer
/// detached underneath us (`detach` zeroes the view length).
fn still_valid(cx: &Context, slot: &Slot) -> JsResult<()> {
    let len = match cx.heap.get(slot.ta) {
        Some(ObjectData::TypedArray { view, .. }) => match cx.heap.get(view.buffer) {
            // upstream zeroes `p->u.array.count` on detach, so a buffer that
            // went detached underneath us fails the very same index test
            Some(ObjectData::ArrayBuffer { data, .. }) if data.detached => 0,
            _ => view.length,
        },
        _ => 0,
    };
    if slot.idx >= len {
        return Err(JsError::range_err("out-of-bound access"));
    }
    Ok(())
}

/// Run `f` over the element's byte window of the *shared* backing store.
fn with_bytes<R>(cx: &mut Context, slot: &Slot, f: impl FnOnce(&mut [u8]) -> R) -> JsResult<R> {
    match cx.heap.get_mut(slot.buffer) {
        Some(ObjectData::ArrayBuffer { data, .. }) => {
            if data.detached {
                return Err(JsError::type_err("ArrayBuffer is detached"));
            }
            let end = slot.off + slot.es;
            if slot.off > end || end > data.bytes.len() {
                return Err(JsError::range_err("out-of-bound access"));
            }
            Ok(f(&mut data.bytes[slot.off..end]))
        }
        _ => Err(JsError::type_err("integer TypedArray expected")),
    }
}

// ————————————————————————————————————————— read-modify-write ———

/// `js_atomics_op`: operand coercion, post-coercion bounds re-check, then the
/// width-exact unsigned RMW. Returns the *old* element value.
fn atomics_op(cx: &mut Context, args: &[JSValue], op: Op) -> JsResult<JSValue> {
    let slot = get_buf(cx, arg(args, 0), arg(args, 1), Use::Op)?;
    let es = slot.es;
    let m = mask(es);
    let mut val = 0u64;
    let mut rep = 0u64;
    if op != Op::Load {
        val = (to_uint32(cx.to_number(arg(args, 2))?) as u64) & m;
        if op == Op::CompareExchange {
            rep = (to_uint32(cx.to_number(arg(args, 3))?) as u64) & m;
        }
        still_valid(cx, &slot)?;
    }
    let old = with_bytes(cx, &slot, |b| {
        let cur = load_bits(b, es);
        if op == Op::Load {
            return cur;
        }
        let next = match op {
            Op::Add => cur.wrapping_add(val),
            Op::Sub => cur.wrapping_sub(val),
            Op::And => cur & val,
            Op::Or => cur | val,
            Op::Xor => cur ^ val,
            Op::Exchange => val,
            Op::CompareExchange => {
                if (cur & m) == (val & m) {
                    rep
                } else {
                    cur
                }
            }
            Op::Load => cur,
        };
        store_bits(b, es, next & m);
        cur
    })?;
    Ok(elem_value(slot.elem, old))
}

fn atomic_add(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    atomics_op(cx, args, Op::Add)
}
fn atomic_and(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    atomics_op(cx, args, Op::And)
}
fn atomic_or(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    atomics_op(cx, args, Op::Or)
}
fn atomic_sub(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    atomics_op(cx, args, Op::Sub)
}
fn atomic_xor(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    atomics_op(cx, args, Op::Xor)
}
fn atomic_exchange(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    atomics_op(cx, args, Op::Exchange)
}
fn atomic_compare_exchange(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    atomics_op(cx, args, Op::CompareExchange)
}
fn atomic_load(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    atomics_op(cx, args, Op::Load)
}

/// `js_atomics_store`: stores `ToUint32` of the operand at the element width
/// and returns the operand's `ToInteger`.
fn atomic_store(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let slot = get_buf(cx, arg(args, 0), arg(args, 1), Use::Op)?;
    let ret = to_integer_free(cx, arg(args, 2))?;
    still_valid(cx, &slot)?;
    let es = slot.es;
    let bits = to_uint32(ret) as u64 & mask(es);
    with_bytes(cx, &slot, |b| store_bits(b, es, bits))?;
    Ok(JSValue::number(ret))
}

/// `js_atomics_isLockFree`: 1/2/4/8 are lock-free everywhere this engine runs.
fn atomics_is_lock_free(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let v = to_int32_sat(cx, arg(args, 0))?;
    Ok(bool_v(v == 1 || v == 2 || v == 4 || v == 8))
}

/// `js_atomics_pause`: a CPU hint. Never blocks, never yields, returns
/// `undefined`; accepts `undefined` and finite integral numbers only.
fn atomics_pause(_cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    if args.is_empty() {
        return Ok(JSValue::Undefined);
    }
    match args[0] {
        JSValue::Undefined => {}
        JSValue::Number(n) if n.is_finite() && n.trunc() == n => {}
        _ => return Err(JsError::type_err("not an integral number")),
    }
    Ok(JSValue::Undefined)
}

/// Shared body of `wait` / `waitAsync`, in upstream's order: view validation,
/// `ToInt32` expected value, `ToFloat64` timeout, bounds re-check, one compare.
///
/// The timeout is coerced and discarded — with a single agent there is nothing
/// to park, so a match is immediate and a mismatch can never become a match.
fn wait_impl(cx: &mut Context, args: &[JSValue]) -> JsResult<&'static str> {
    let slot = get_buf(cx, arg(args, 0), arg(args, 1), Use::Wait)?;
    // upstream's detached gate lives inside js_atomics_get_buf, ahead of the
    // operand coercion, so the answer comes back before ToInt32/ToFloat64 run
    if slot.detached {
        return Ok("timed-out");
    }
    let expect = to_int32(cx.to_number(arg(args, 2))?);
    let d = cx.to_number(arg(args, 3))?;
    let _timeout = if d.is_nan() || d >= 9223372036854775808.0 {
        i64::MAX
    } else if d < 0.0 {
        0
    } else {
        d as i64
    };
    still_valid(cx, &slot)?;
    let cur = with_bytes(cx, &slot, |b| load_bits(b, slot.es))?;
    Ok(if (cur as u32) as i32 == expect { "ok" } else { "not-equal" })
}

fn atomics_wait(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::from(wait_impl(cx, args)?))
}

/// `Atomics.waitAsync`: same single-shot evaluation, delivered as an already
/// fulfilled Promise so its reactions still run as microtasks.
fn atomics_wait_async(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let status = wait_impl(cx, args)?;
    cx.promise_with(true, JSValue::from(status))
}

/// `js_atomics_notify`: wake up to `count` agents parked on this slot. With no
/// waiter list the count is always `0`, but the checks still run upstream's
/// way — waitable view, saturated non-negative count, in-bounds index.
fn atomics_notify(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let slot = get_buf(cx, arg(args, 0), arg(args, 1), Use::Notify)?;
    let count = if arg(args, 2).is_undefined() {
        INT32_MAX
    } else {
        to_int32_sat(cx, arg(args, 2))?.clamp(0, INT32_MAX)
    };
    still_valid(cx, &slot)?;
    // `count > 0` would walk the waiter list upstream; this agent has none.
    let _ = count;
    Ok(JSValue::int(0))
}

/// Install `Atomics` on the global object as a hidden property
/// (`writable | configurable`, non-enumerable — upstream `JS_OBJECT_DEF`),
/// holding the namespace whose methods are likewise non-enumerable.
///
/// Standalone: callers own the `pub mod atomics;` declaration and the one
/// `atomics::install(cx, &mut realm);` call inside `create_realm`'s phase 3.
pub fn install(cx: &mut Context, realm: &mut Realm) {
    let ns = cx.new_plain();
    let ns_o = ns.as_object().unwrap();
    let flags = PropFlags { writable: true, enumerable: false, configurable: true };
    let methods: [(&str, usize, NativeFn); 14] = [
        ("add", 3, atomic_add),
        ("and", 3, atomic_and),
        ("or", 3, atomic_or),
        ("sub", 3, atomic_sub),
        ("xor", 3, atomic_xor),
        ("exchange", 3, atomic_exchange),
        ("compareExchange", 4, atomic_compare_exchange),
        ("load", 2, atomic_load),
        ("store", 3, atomic_store),
        ("isLockFree", 1, atomics_is_lock_free),
        ("pause", 0, atomics_pause),
        ("wait", 4, atomics_wait),
        ("waitAsync", 4, atomics_wait_async),
        ("notify", 3, atomics_notify),
    ];
    for (name, len, f) in methods {
        let fun = cx.new_native_fn(name, len, f, JSValue::Undefined);
        let k = PropKey::Atom(cx.intern(name));
        cx.define_value(ns_o, k, fun, flags);
    }
    let ttk = PropKey::symbol(realm.wks.to_string_tag.as_symbol().unwrap());
    cx.define_value(ns_o, ttk, JSValue::from("Atomics"), PropFlags { writable: false, enumerable: false, configurable: true });
    attach_ctor(cx, realm, "Atomics", ns);
}

// ——————————————————————————————————————————————————————————— tests ———

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builtins::typedarray::detach;
    use crate::object::Prop;

    fn cx() -> Context {
        Context::new()
    }
    fn num(x: f64) -> JSValue {
        JSValue::number(x)
    }
    fn ns(c: &mut Context) -> JSValue {
        c.get(c.global_value(), JSValue::from("Atomics")).unwrap()
    }
    /// `Atomics.<name>(...)` with the namespace as `this`.
    fn a(c: &mut Context, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let this = ns(c);
        let f = c.get(this.clone(), JSValue::from(name)).unwrap();
        c.call(f, this, args)
    }
    fn aok(c: &mut Context, name: &str, args: &[JSValue]) -> JSValue {
        a(c, name, args).unwrap_or_else(|e| panic!("Atomics.{name} threw {e}"))
    }
    fn an(c: &mut Context, name: &str, args: &[JSValue]) -> f64 {
        match aok(c, name, args) {
            JSValue::Number(k) => k,
            other => panic!("Atomics.{name} returned {other:?}"),
        }
    }
    fn as_(c: &mut Context, name: &str, args: &[JSValue]) -> String {
        match aok(c, name, args) {
            JSValue::Str(k) => k.to_string(),
            other => panic!("Atomics.{name} returned {other:?}"),
        }
    }
    fn ab(c: &mut Context, name: &str, args: &[JSValue]) -> bool {
        match aok(c, name, args) {
            JSValue::Bool(k) => k,
            other => panic!("Atomics.{name} returned {other:?}"),
        }
    }
    fn mk(c: &mut Context, tag: &str, args: &[JSValue]) -> JSValue {
        let ctor = c.get(c.global_value(), JSValue::from(tag)).unwrap();
        let nt = ctor.clone();
        c.construct(ctor, args, Some(nt)).unwrap_or_else(|e| panic!("new {tag} threw {e}"))
    }
    /// `new Int32Array(len)`
    fn len_ta(c: &mut Context, tag: &str, len: f64) -> JSValue {
        let l = num(len);
        mk(c, tag, &[l])
    }
    /// `new Int32Array([..])`
    fn src_ta(c: &mut Context, tag: &str, xs: &[f64]) -> JSValue {
        let items: Vec<JSValue> = xs.iter().map(|x| num(*x)).collect();
        let arr = c.new_array_of(items);
        mk(c, tag, &[arr])
    }
    fn elem(c: &mut Context, ta: JSValue, i: u32) -> f64 {
        let o = ta.as_object().unwrap();
        match c.ta_get(o, i).unwrap() {
            JSValue::Number(k) => k,
            other => panic!("elem {i} = {other:?}"),
        }
    }
    fn prop(c: &mut Context, recv: JSValue, key: &str) -> JSValue {
        c.get(recv, JSValue::from(key)).unwrap_or(JSValue::Undefined)
    }
    fn number_prop(c: &mut Context, recv: JSValue, key: &str) -> f64 {
        match prop(c, recv, key) {
            JSValue::Number(k) => k,
            other => panic!("{key} = {other:?}"),
        }
    }
    fn str_prop(c: &mut Context, recv: JSValue, key: &str) -> String {
        match prop(c, recv, key) {
            JSValue::Str(s) => s.to_string(),
            other => panic!("{key} = {other:?}"),
        }
    }
    /// Assert a throw of `kind` whose message mentions `msg`.
    fn throws(r: JsResult<JSValue>, kind: &str, msg: &str) {
        match r {
            Err(e) => {
                let (k, m) = e.kind_message().unwrap_or(("?", String::from("?")));
                assert_eq!(k, kind, "expected {kind}({msg:?}), got {e}");
                assert!(m.contains(msg), "message {m:?} lacks {msg:?}");
            }
            Ok(x) => panic!("expected {kind}({msg:?}), got {x:?}"),
        }
    }
    fn detached_view(c: &mut Context, ta: &JSValue) -> JSValue {
        let buf = prop(c, ta.clone(), "buffer").as_object().unwrap();
        detach(c, buf).unwrap();
        ta.clone()
    }

    #[test]
    fn namespace_is_installed_hidden_with_tag() {
        let mut c = cx();
        let at = ns(&mut c);
        assert!(at.is_object());
        assert_eq!(c.typeof_value(at.clone()), "object");
        let o = at.as_object().unwrap();
        // upstream JS_OBJECT_DEF: writable | configurable, not enumerable
        let k_add = PropKey::Atom(c.intern("add"));
        match c.heap.own_prop(o, &k_add) {
            Some(Prop::Data { flags, .. }) => {
                assert!(flags.writable && flags.configurable && !flags.enumerable, "method flags");
            }
            other => panic!("add is {other:?}"),
        }
        let ttk = PropKey::symbol(c.realm().wks.to_string_tag.as_symbol().unwrap());
        assert!(c.heap.own_prop(o, &ttk).is_some(), "own @@toStringTag");
        // hidden on the global: reachable but not enumerable
        assert!(c.has(c.global_value(), JSValue::from("Atomics")).unwrap());
        let names = c.own_keys(c.realm().global);
        assert!(!names.iter().any(|k| matches!(k, JSValue::Str(s) if s.as_ref() == "Atomics")), "Atomics must be non-enumerable on the global");
    }

    #[test]
    fn every_method_present_with_upstream_length() {
        let mut c = cx();
        let at = ns(&mut c);
        let expected: [(&str, f64); 14] = [
            ("add", 3.0), ("and", 3.0), ("or", 3.0), ("sub", 3.0), ("xor", 3.0),
            ("exchange", 3.0), ("compareExchange", 4.0), ("load", 2.0), ("store", 3.0),
            ("isLockFree", 1.0), ("pause", 0.0), ("wait", 4.0), ("waitAsync", 4.0), ("notify", 3.0),
        ];
        for (name, len) in expected {
            let f = prop(&mut c, at.clone(), name);
            let fo = f.as_object().unwrap_or_else(|| panic!("{name} is not a function"));
            assert!(c.is_callable(fo), "{name} callable");
            assert_eq!(number_prop(&mut c, f.clone(), "length"), len, "{name}.length");
            assert_eq!(str_prop(&mut c, f, "name"), name);
        }
        // @@toStringTag reaches the namespace through its own slot
        let tag = c.realm().wks.to_string_tag.clone();
        match c.get(at.clone(), tag).unwrap() {
            JSValue::Str(s) => assert_eq!(&*s, "Atomics"),
            other => panic!("@@toStringTag = {other:?}"),
        }
    }

    #[test]
    fn add_load_store_int32() {
        let mut c = cx();
        let ta = len_ta(&mut c, "Int32Array", 1.0);
        assert_eq!(an(&mut c, "add", &[ta.clone(), num(0.0), num(5.0)]), 0.0);
        assert_eq!(an(&mut c, "load", &[ta.clone(), num(0.0)]), 5.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 5.0);
        assert_eq!(an(&mut c, "add", &[ta.clone(), num(0.0), num(-2.0)]), 5.0);
        assert_eq!(an(&mut c, "load", &[ta.clone(), num(0.0)]), 3.0);
        assert_eq!(number_prop(&mut c, ta.clone(), "length"), 1.0);
    }

    #[test]
    fn store_returns_to_integer_and_stores_touint32() {
        let mut c = cx();
        let ta = len_ta(&mut c, "Int32Array", 1.0);
        // upstream: JS_ToIntegerFree decides the return value, JS_ToUint32 the bits
        assert_eq!(an(&mut c, "store", &[ta.clone(), num(0.0), num(1.9)]), 1.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 1.0);
        assert_eq!(an(&mut c, "store", &[ta.clone(), num(0.0), num(-0.4)]), 0.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 0.0);
        assert_eq!(an(&mut c, "store", &[ta.clone(), num(0.0), num(-1.5)]), -1.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), -1.0);
        assert_eq!(an(&mut c, "store", &[ta.clone(), num(0.0), JSValue::from("12")]), 12.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 12.0);
        assert_eq!(an(&mut c, "store", &[ta.clone(), num(0.0)]), 0.0);
        assert_eq!(an(&mut c, "load", &[ta.clone(), num(0.0)]), 0.0);
        assert_eq!(an(&mut c, "store", &[ta.clone(), num(0.0), num(f64::NAN)]), 0.0);
    }

    #[test]
    fn sub_or_and_xor_exchange_on_uint8() {
        let mut c = cx();
        let ta = src_ta(&mut c, "Uint8Array", &[200.0]);
        assert_eq!(an(&mut c, "sub", &[ta.clone(), num(0.0), num(100.0)]), 200.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 100.0);
        assert_eq!(an(&mut c, "or", &[ta.clone(), num(0.0), num(128.0)]), 100.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 228.0);
        assert_eq!(an(&mut c, "and", &[ta.clone(), num(0.0), num(0.0)]), 228.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 0.0);
        assert_eq!(an(&mut c, "xor", &[ta.clone(), num(0.0), num(255.0)]), 0.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 255.0);
        assert_eq!(an(&mut c, "exchange", &[ta.clone(), num(0.0), num(7.0)]), 255.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 7.0);
        // the operand is truncated to the element width: 0x0F00 acts as 0
        assert_eq!(an(&mut c, "and", &[ta.clone(), num(0.0), num(0x0F00 as f64)]), 7.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 0.0);
    }

    #[test]
    fn element_width_wrapping_and_sign_extension() {
        let mut c = cx();
        // Int8: 100 + 100 wraps mod 2^8 and reads back negative
        let i8 = len_ta(&mut c, "Int8Array", 1.0);
        assert_eq!(an(&mut c, "add", &[i8.clone(), num(0.0), num(100.0)]), 0.0);
        assert_eq!(an(&mut c, "add", &[i8.clone(), num(0.0), num(100.0)]), 100.0);
        assert_eq!(elem(&mut c, i8.clone(), 0), -56.0);
        assert_eq!(an(&mut c, "store", &[i8.clone(), num(0.0), num(257.0)]), 257.0);
        assert_eq!(elem(&mut c, i8.clone(), 0), 1.0);
        // Uint16: mod 2^16
        let u16 = len_ta(&mut c, "Uint16Array", 1.0);
        assert_eq!(an(&mut c, "store", &[u16.clone(), num(0.0), num(65535.0)]), 65535.0);
        assert_eq!(an(&mut c, "add", &[u16.clone(), num(0.0), num(2.0)]), 65535.0);
        assert_eq!(elem(&mut c, u16.clone(), 0), 1.0);
        // Int16 sign-extends both ways
        let i16 = len_ta(&mut c, "Int16Array", 1.0);
        assert_eq!(an(&mut c, "store", &[i16.clone(), num(0.0), num(-1.0)]), -1.0);
        assert_eq!(an(&mut c, "load", &[i16.clone(), num(0.0)]), -1.0);
        assert_eq!(an(&mut c, "sub", &[i16.clone(), num(0.0), num(1.0)]), -1.0);
        assert_eq!(elem(&mut c, i16.clone(), 0), -2.0);
        // Uint32: mod 2^32
        let u32 = len_ta(&mut c, "Uint32Array", 1.0);
        assert_eq!(an(&mut c, "store", &[u32.clone(), num(0.0), num(4294967295.0)]), 4294967295.0);
        assert_eq!(an(&mut c, "add", &[u32.clone(), num(0.0), num(1.0)]), 4294967295.0);
        assert_eq!(elem(&mut c, u32.clone(), 0), 0.0);
        // Int32: INT32_MIN + (-1) -> INT32_MAX
        let i32 = len_ta(&mut c, "Int32Array", 1.0);
        assert_eq!(an(&mut c, "store", &[i32.clone(), num(0.0), num(-2147483648.0)]), -2147483648.0);
        assert_eq!(an(&mut c, "add", &[i32.clone(), num(0.0), num(-1.0)]), -2147483648.0);
        assert_eq!(elem(&mut c, i32.clone(), 0), 2147483647.0);
        // operands wrap as ToUint32, not saturate: 2^32+1 acts as 1
        let i32b = len_ta(&mut c, "Int32Array", 1.0);
        assert_eq!(an(&mut c, "add", &[i32b.clone(), num(0.0), num(4294967297.0)]), 0.0);
        assert_eq!(elem(&mut c, i32b.clone(), 0), 1.0);
    }

    #[test]
    fn compare_exchange_success_and_failure() {
        let mut c = cx();
        let ta = src_ta(&mut c, "Int32Array", &[7.0, 8.0]);
        assert_eq!(an(&mut c, "compareExchange", &[ta.clone(), num(0.0), num(7.0), num(9.0)]), 7.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 9.0);
        // failing compare returns the actual value and leaves the slot alone
        assert_eq!(an(&mut c, "compareExchange", &[ta.clone(), num(0.0), num(7.0), num(11.0)]), 9.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 9.0);
        // second element untouched by the first slot's traffic
        assert_eq!(elem(&mut c, ta.clone(), 1), 8.0);
        // byteOffset views address the same bytes
        let buf = prop(&mut c, ta.clone(), "buffer").as_object().unwrap();
        let view = mk(&mut c, "Int32Array", &[JSValue::Object(buf), num(4.0), num(1.0)]);
        assert_eq!(an(&mut c, "load", &[view.clone(), num(0.0)]), 8.0);
        assert_eq!(an(&mut c, "compareExchange", &[view.clone(), num(0.0), num(8.0), num(42.0)]), 8.0);
        assert_eq!(elem(&mut c, ta.clone(), 1), 42.0);
        // comparison is on the element's unsigned bits, result shown as signed
        let i8 = src_ta(&mut c, "Int8Array", &[-1.0]);
        assert_eq!(an(&mut c, "compareExchange", &[i8.clone(), num(0.0), num(255.0), num(1.0)]), -1.0);
        assert_eq!(elem(&mut c, i8.clone(), 0), 1.0);
        assert_eq!(an(&mut c, "compareExchange", &[i8.clone(), num(0.0), num(255.0), num(2.0)]), 1.0);
        assert_eq!(elem(&mut c, i8.clone(), 0), 1.0);
        // a missing expected/replacement operand is 0
        let z = len_ta(&mut c, "Int32Array", 1.0);
        assert_eq!(an(&mut c, "compareExchange", &[z.clone(), num(0.0)]), 0.0);
        assert_eq!(an(&mut c, "compareExchange", &[z.clone(), num(0.0), num(0.0)]), 0.0);
    }

    #[test]
    fn operand_coercion() {
        let mut c = cx();
        let ta = src_ta(&mut c, "Uint8Array", &[10.0]);
        let nan = num(f64::NAN);
        assert_eq!(an(&mut c, "add", &[ta.clone(), num(0.0), nan.clone()]), 10.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 10.0);
        assert_eq!(an(&mut c, "store", &[ta.clone(), num(0.0), JSValue::from("258")]), 258.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 2.0);
        // index coercion truncates (JS_ToIndex), not rounds
        assert_eq!(an(&mut c, "exchange", &[ta.clone(), num(0.9), num(3.0)]), 2.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 3.0);
        assert_eq!(an(&mut c, "add", &[ta.clone(), JSValue::from("0"), num(1.0)]), 3.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 4.0);
        let sym = c.new_symbol(Some("s"));
        throws(a(&mut c, "add", &[ta.clone(), num(0.0), sym]), "TypeError", "Symbol");
        let sym2 = c.new_symbol(Some("i"));
        throws(a(&mut c, "load", &[ta.clone(), sym2]), "TypeError", "Symbol");
    }

    #[test]
    fn receiver_must_be_an_integer_typed_array() {
        let mut c = cx();
        let plain = c.new_plain();
        let arr = c.new_array_of(vec![num(1.0), num(2.0)]);
        let f64a = len_ta(&mut c, "Float64Array", 1.0);
        let f32a = len_ta(&mut c, "Float32Array", 1.0);
        let u8c = len_ta(&mut c, "Uint8ClampedArray", 1.0);
        let buf = mk(&mut c, "ArrayBuffer", &[num(8.0)]);
        let dv = mk(&mut c, "DataView", &[buf.clone()]);
        let cases: Vec<(&str, JSValue)> = vec![
            ("undefined", JSValue::Undefined),
            ("null", JSValue::Null),
            ("number", num(3.0)),
            ("string", JSValue::from("x")),
            ("bool", JSValue::Bool(true)),
            ("object", plain.clone()),
            ("array", arr.clone()),
            ("Float64Array", f64a.clone()),
            ("Float32Array", f32a.clone()),
            ("Uint8ClampedArray", u8c.clone()),
            ("DataView", dv.clone()),
        ];
        for (_tag, recv) in cases {
            throws(a(&mut c, "load", &[recv.clone(), num(0.0)]), "TypeError", "integer TypedArray expected");
            throws(a(&mut c, "store", &[recv.clone(), num(0.0), num(1.0)]), "TypeError", "integer TypedArray expected");
            throws(a(&mut c, "add", &[recv.clone(), num(0.0), num(1.0)]), "TypeError", "integer TypedArray expected");
            throws(a(&mut c, "compareExchange", &[recv.clone(), num(0.0), num(0.0), num(1.0)]), "TypeError", "integer TypedArray expected");
            throws(a(&mut c, "exchange", &[recv.clone(), num(0.0), num(1.0)]), "TypeError", "integer TypedArray expected");
        }
        // Uint8Clamped: saturating storage is not an atomic width
        throws(a(&mut c, "load", &[u8c.clone(), num(0.0)]), "TypeError", "integer TypedArray expected");
        // BigInt views exist but cannot produce an integer view here
        let gv = c.global_value();
        let big = prop(&mut c, gv, "BigInt64Array");
        throws(c.construct(big.clone(), &[num(8.0)], Some(big.clone())), "TypeError", "BigInt");
        throws(a(&mut c, "add", &[big, num(0.0), num(1.0)]), "TypeError", "integer TypedArray expected");
    }

    #[test]
    fn waitable_entry_points_take_only_int32() {
        let mut c = cx();
        let u8 = len_ta(&mut c, "Uint8Array", 2.0);
        let i16 = len_ta(&mut c, "Int16Array", 2.0);
        let u32 = len_ta(&mut c, "Uint32Array", 2.0);
        for ta in [u8.clone(), i16.clone(), u32.clone()] {
            throws(a(&mut c, "wait", &[ta.clone(), num(0.0), num(0.0), num(0.0)]), "TypeError", "integer TypedArray expected");
            throws(a(&mut c, "notify", &[ta.clone(), num(0.0)]), "TypeError", "integer TypedArray expected");
            throws(a(&mut c, "waitAsync", &[ta.clone(), num(0.0), num(0.0)]), "TypeError", "integer TypedArray expected");
        }
        // the plain ops do accept them
        assert_eq!(an(&mut c, "load", &[u8.clone(), num(0.0)]), 0.0);
        assert_eq!(an(&mut c, "load", &[i16.clone(), num(0.0)]), 0.0);
        assert_eq!(an(&mut c, "load", &[u32.clone(), num(0.0)]), 0.0);
        // Int32Array is waitable
        let i32 = len_ta(&mut c, "Int32Array", 2.0);
        assert_eq!(as_(&mut c, "wait", &[i32.clone(), num(0.0), num(0.0), num(0.0)]), "ok");
        assert_eq!(an(&mut c, "notify", &[i32.clone(), num(0.0)]), 0.0);
    }

    #[test]
    fn out_of_bounds_and_invalid_index() {
        let mut c = cx();
        let ta = src_ta(&mut c, "Int32Array", &[1.0, 2.0]);
        throws(a(&mut c, "load", &[ta.clone(), num(2.0)]), "RangeError", "out-of-bound access");
        throws(a(&mut c, "store", &[ta.clone(), num(9.0), num(1.0)]), "RangeError", "out-of-bound access");
        throws(a(&mut c, "add", &[ta.clone(), num(2.0), num(1.0)]), "RangeError", "out-of-bound access");
        throws(a(&mut c, "sub", &[ta.clone(), num(3.0), num(1.0)]), "RangeError", "out-of-bound access");
        throws(a(&mut c, "exchange", &[ta.clone(), num(5.0), num(1.0)]), "RangeError", "out-of-bound access");
        throws(a(&mut c, "compareExchange", &[ta.clone(), num(7.0), num(0.0), num(1.0)]), "RangeError", "out-of-bound access");
        throws(a(&mut c, "wait", &[ta.clone(), num(3.0), num(0.0), num(0.0)]), "RangeError", "out-of-bound access");
        throws(a(&mut c, "waitAsync", &[ta.clone(), num(3.0), num(0.0)]), "RangeError", "out-of-bound access");
        throws(a(&mut c, "notify", &[ta.clone(), num(2.0)]), "RangeError", "out-of-bound access");
        // JS_ToIndex rejects negatives and > MAX_SAFE_INTEGER
        throws(a(&mut c, "load", &[ta.clone(), num(-1.0)]), "RangeError", "invalid array index");
        throws(a(&mut c, "load", &[ta.clone(), num(1e300)]), "RangeError", "invalid array index");
        throws(a(&mut c, "load", &[ta.clone(), JSValue::from("-2")]), "RangeError", "invalid array index");
        throws(a(&mut c, "load", &[ta.clone(), JSValue::from("1e300")]), "RangeError", "invalid array index");
        // truncation makes -0.5, -0.4 and 0.9 land on slot 0
        assert_eq!(an(&mut c, "exchange", &[ta.clone(), num(-0.4), num(4.0)]), 1.0);
        assert_eq!(elem(&mut c, ta.clone(), 0), 4.0);
        // in-bounds neighbours still work
        assert_eq!(an(&mut c, "load", &[ta.clone(), num(1.0)]), 2.0);
        // an empty view rejects every index
        let empty = len_ta(&mut c, "Int32Array", 0.0);
        throws(a(&mut c, "load", &[empty.clone(), num(0.0)]), "RangeError", "out-of-bound access");
        throws(a(&mut c, "load", &[empty, num(0.5)]), "RangeError", "out-of-bound access");
    }

    #[test]
    fn detached_buffer_typeerror_then_wait_times_out() {
        let mut c = cx();
        let ta = len_ta(&mut c, "Int32Array", 2.0);
        assert_eq!(an(&mut c, "store", &[ta.clone(), num(0.0), num(1.0)]), 1.0);
        detached_view(&mut c, &ta);
        throws(a(&mut c, "load", &[ta.clone(), num(0.0)]), "TypeError", "ArrayBuffer is detached");
        throws(a(&mut c, "store", &[ta.clone(), num(0.0), num(1.0)]), "TypeError", "ArrayBuffer is detached");
        throws(a(&mut c, "add", &[ta.clone(), num(0.0), num(1.0)]), "TypeError", "ArrayBuffer is detached");
        throws(a(&mut c, "sub", &[ta.clone(), num(0.0), num(1.0)]), "TypeError", "ArrayBuffer is detached");
        throws(a(&mut c, "exchange", &[ta.clone(), num(0.0), num(1.0)]), "TypeError", "ArrayBuffer is detached");
        throws(a(&mut c, "compareExchange", &[ta.clone(), num(0.0), num(1.0), num(2.0)]), "TypeError", "ArrayBuffer is detached");
        // upstream checks detachment for notify too, before the index
        throws(a(&mut c, "notify", &[ta.clone(), num(0.0)]), "TypeError", "ArrayBuffer is detached");
        assert_eq!(number_prop(&mut c, ta.clone(), "byteLength"), 0.0);
    }

    #[test]
    fn wait_reports_ok_and_not_equal_without_blocking() {
        let mut c = cx();
        let ta = src_ta(&mut c, "Int32Array", &[5.0]);
        assert_eq!(as_(&mut c, "wait", &[ta.clone(), num(0.0), num(5.0), num(0.0)]), "ok");
        assert_eq!(as_(&mut c, "wait", &[ta.clone(), num(0.0), num(6.0), num(0.0)]), "not-equal");
        // no timeout argument at all, and a negative one, both fine
        assert_eq!(as_(&mut c, "wait", &[ta.clone(), num(0.0), num(5.0)]), "ok");
        assert_eq!(as_(&mut c, "wait", &[ta.clone(), num(0.0), num(5.0), num(-1.0)]), "ok");
        let nan = num(f64::NAN);
        assert_eq!(as_(&mut c, "wait", &[ta.clone(), num(0.0), num(5.0), nan]), "ok");
        let inf = num(f64::INFINITY);
        assert_eq!(as_(&mut c, "wait", &[ta.clone(), num(0.0), num(4.0), inf]), "not-equal");
        // the expected value is ToInt32: 2^32+5 wraps to 5
        assert_eq!(as_(&mut c, "wait", &[ta.clone(), num(0.0), num(4294967301.0), num(0.0)]), "ok");
        assert_eq!(as_(&mut c, "wait", &[ta.clone(), num(0.0), num(-4294967291.0), num(0.0)]), "ok");
        // a Symbol timeout surfaces the conversion TypeError
        let sym = c.new_symbol(Some("t"));
        throws(a(&mut c, "wait", &[ta.clone(), num(0.0), num(5.0), sym]), "TypeError", "Symbol");
        // a detached slot can never change: timed-out
        detached_view(&mut c, &ta);
        assert_eq!(as_(&mut c, "wait", &[ta.clone(), num(0.0), num(1.0), num(0.0)]), "timed-out");
        assert_eq!(as_(&mut c, "wait", &[ta.clone(), num(0.0), num(1.0)]), "timed-out");
    }

    #[test]
    fn notify_counts_zero_waiters_after_validating() {
        let mut c = cx();
        let ta = src_ta(&mut c, "Int32Array", &[5.0, 0.0]);
        assert_eq!(an(&mut c, "notify", &[ta.clone(), num(0.0)]), 0.0);
        assert_eq!(an(&mut c, "notify", &[ta.clone(), num(0.0), num(1.0)]), 0.0);
        assert_eq!(an(&mut c, "notify", &[ta.clone(), num(0.0), num(0.0)]), 0.0);
        assert_eq!(an(&mut c, "notify", &[ta.clone(), num(0.0), num(-5.0)]), 0.0);
        // count saturates rather than wraps
        assert_eq!(an(&mut c, "notify", &[ta.clone(), num(0.0), num(1e300)]), 0.0);
        assert_eq!(an(&mut c, "notify", &[ta.clone(), num(0.0), JSValue::from("4")]), 0.0);
        assert_eq!(an(&mut c, "notify", &[ta.clone(), num(1.0)]), 0.0);
        throws(a(&mut c, "notify", &[ta.clone(), num(2.0)]), "RangeError", "out-of-bound access");
        let sym = c.new_symbol(Some("n"));
        throws(a(&mut c, "notify", &[ta.clone(), num(0.0), sym]), "TypeError", "Symbol");
        // notify still reports 0 after the value changes underneath
        assert_eq!(an(&mut c, "store", &[ta.clone(), num(0.0), num(9.0)]), 9.0);
        assert_eq!(an(&mut c, "notify", &[ta.clone(), num(0.0), num(2.0)]), 0.0);
    }

    #[test]
    fn wait_async_resolves_asapromised_status() {
        let mut c = cx();
        let ta = src_ta(&mut c, "Int32Array", &[5.0]);
        let p = aok(&mut c, "waitAsync", &[ta.clone(), num(0.0), num(5.0)]);
        let po = p.as_object().unwrap();
        let state = match c.heap.get(po) {
            Some(ObjectData::Promise { promise, .. }) => (promise.state, promise.result.clone()),
            other => panic!("waitAsync gave {other:?}"),
        };
        assert_eq!(state.0, 1, "fulfilled immediately");
        assert_eq!(match state.1 {
            JSValue::Str(s) => s.to_string(),
            ref o => panic!("status {o:?}"),
        }, "ok");
        // the status still reaches reactions through the microtask queue
        let echo = c.new_native_fn("echo", 1, |_cx, _t, args: &[JSValue], _f| Ok(args.first().cloned().unwrap_or(JSValue::Undefined)), JSValue::Undefined);
        let chained = c.then(po, echo, JSValue::Undefined).unwrap();
        assert!(c.has_jobs(), "reaction runs as a microtask");
        c.run_jobs().unwrap();
        assert!(!c.has_jobs());
        let got = match c.heap.get(chained.as_object().unwrap()) {
            Some(ObjectData::Promise { promise, .. }) => match promise.result.clone() {
                JSValue::Str(s) => s.to_string(),
                ref o => panic!("chained {o:?}"),
            },
            other => panic!("{other:?}"),
        };
        assert_eq!(got, "ok");
        // mismatch and detachment
        let p2 = aok(&mut c, "waitAsync", &[ta.clone(), num(0.0), num(4.0)]);
        let s2 = match c.heap.get(p2.as_object().unwrap()) {
            Some(ObjectData::Promise { promise, .. }) => promise.result.clone(),
            _ => JSValue::Undefined,
        };
        assert_eq!(match s2 { JSValue::Str(s) => s.to_string(), ref o => panic!("{o:?}") }, "not-equal");
        detached_view(&mut c, &ta);
        let p3 = aok(&mut c, "waitAsync", &[ta.clone(), num(0.0), num(4.0)]);
        let s3 = match c.heap.get(p3.as_object().unwrap()) {
            Some(ObjectData::Promise { promise, .. }) => promise.result.clone(),
            _ => JSValue::Undefined,
        };
        assert_eq!(match s3 { JSValue::Str(s) => s.to_string(), ref o => panic!("{o:?}") }, "timed-out");
    }

    #[test]
    fn is_lock_free_widths() {
        let mut c = cx();
        for w in [1.0, 2.0, 4.0, 8.0] {
            assert!(ab(&mut c, "isLockFree", &[num(w)]), "{w} is lock-free");
        }
        for w in [0.0, 3.0, -1.0, 16.0, 64.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 1e100, -1e100] {
            assert!(!ab(&mut c, "isLockFree", &[num(w)]), "{w} is not lock-free");
        }
        // saturating coercion: 2^32+4 lands on INT32_MAX
        assert!(!ab(&mut c, "isLockFree", &[num(4294967300.0)]));
        assert!(ab(&mut c, "isLockFree", &[num(4.6)]), "trunc(4.6) == 4");
        assert!(!ab(&mut c, "isLockFree", &[]), "undefined -> 0");
        assert!(!ab(&mut c, "isLockFree", &[JSValue::from("eight")]), "NaN -> 0");
        assert!(ab(&mut c, "isLockFree", &[JSValue::from("8")]));
        assert!(ab(&mut c, "isLockFree", &[JSValue::Bool(true)]), "true -> 1");
        assert!(!ab(&mut c, "isLockFree", &[JSValue::Null]));
    }

    #[test]
    fn pause_is_a_non_blocking_hint() {
        let mut c = cx();
        assert!(aok(&mut c, "pause", &[]).is_undefined());
        assert!(aok(&mut c, "pause", &[num(0.0)]).is_undefined());
        assert!(aok(&mut c, "pause", &[num(-0.0)]).is_undefined());
        assert!(aok(&mut c, "pause", &[num(7.0)]).is_undefined());
        assert!(aok(&mut c, "pause", &[num(1e30)]).is_undefined());
        throws(a(&mut c, "pause", &[num(1.5)]), "TypeError", "not an integral number");
        throws(a(&mut c, "pause", &[num(f64::NAN)]), "TypeError", "not an integral number");
        throws(a(&mut c, "pause", &[num(f64::INFINITY)]), "TypeError", "not an integral number");
        throws(a(&mut c, "pause", &[JSValue::from("3")]), "TypeError", "not an integral number");
        throws(a(&mut c, "pause", &[JSValue::Null]), "TypeError", "not an integral number");
        throws(a(&mut c, "pause", &[JSValue::Bool(true)]), "TypeError", "not an integral number");
        let o = c.new_plain();
        throws(a(&mut c, "pause", &[o]), "TypeError", "not an integral number");
    }

    #[test]
    fn views_share_one_backing_store() {
        let mut c = cx();
        let buf = mk(&mut c, "ArrayBuffer", &[num(16.0)]);
        let a0 = mk(&mut c, "Int32Array", &[buf.clone(), num(0.0), num(2.0)]);
        let a1 = mk(&mut c, "Int32Array", &[buf.clone(), num(4.0), num(2.0)]);
        let u8 = mk(&mut c, "Uint8Array", &[buf.clone(), num(0.0), num(16.0)]);
        assert_eq!(an(&mut c, "add", &[a0.clone(), num(1.0), num(10.0)]), 0.0);
        assert_eq!(an(&mut c, "load", &[a1.clone(), num(0.0)]), 10.0);
        assert_eq!(an(&mut c, "exchange", &[a1.clone(), num(0.0), num(11.0)]), 10.0);
        assert_eq!(elem(&mut c, a0.clone(), 1), 11.0);
        // an 8-bit view sees the low byte of a 32-bit RMW, and back
        assert_eq!(an(&mut c, "load", &[u8.clone(), num(0.0)]), 0.0);
        assert_eq!(an(&mut c, "load", &[u8.clone(), num(4.0)]), 11.0);
        assert_eq!(an(&mut c, "add", &[u8.clone(), num(4.0), num(1.0)]), 11.0);
        assert_eq!(an(&mut c, "load", &[a0.clone(), num(1.0)]), 12.0);
        assert_eq!(number_prop(&mut c, a1.clone(), "byteOffset"), 4.0);
        assert_eq!(number_prop(&mut c, a1.clone(), "length"), 2.0);
        assert_eq!(number_prop(&mut c, a1.clone(), "byteLength"), 8.0);
    }

    #[test]
    fn evil_valueof_that_detaches_is_caught() {
        let mut c = cx();
        let ta = src_ta(&mut c, "Int32Array", &[1.0, 2.0]);
        let buf = prop(&mut c, ta.clone(), "buffer").as_object().unwrap();
        let proto = c.realm().object_proto;
        let evil = c.new_object(Some(proto));
        let eo = evil.as_object().unwrap();
        let detach_fn = c.new_native_fn(
            "valueOf",
            0,
            |cx, this, _args, _f| {
                let bk = PropKey::Atom(cx.intern("$buf"));
                let b = match cx.heap.own_prop(this.as_object().unwrap(), &bk) {
                    Some(Prop::Data { value: JSValue::Object(b), .. }) => *b,
                    _ => return Err(JsError::type_err("no buffer")),
                };
                detach(cx, b)?;
                Ok(JSValue::number(1.0))
            },
            JSValue::Undefined,
        );
        let k_vof = PropKey::Atom(c.intern("valueOf"));
        let k_buf = PropKey::Atom(c.intern("$buf"));
        c.define_value(eo, k_vof.clone(), detach_fn.clone(), PropFlags::DEFAULT);
        c.define_value(eo, k_buf.clone(), JSValue::Object(buf), PropFlags::DEFAULT);
        // one fresh buffer+view+operand per op: the first call's operand
        // coercion detaches the buffer under the validated index, and every op
        // answers with the same post-coercion RangeError
        for op in ["store", "add", "sub", "and", "or", "xor", "exchange", "compareExchange", "wait"] {
            let t = src_ta(&mut c, "Int32Array", &[1.0, 2.0]);
            let b = prop(&mut c, t.clone(), "buffer").as_object().unwrap();
            let obj = c.new_object(Some(proto));
            let oo = obj.as_object().unwrap();
            c.define_value(oo, k_vof.clone(), detach_fn.clone(), PropFlags::DEFAULT);
            c.define_value(oo, k_buf.clone(), JSValue::Object(b), PropFlags::DEFAULT);
            let mut call = vec![t.clone(), num(0.0), obj.clone()];
            if op == "compareExchange" {
                call.push(num(3.0));
            } else if op == "wait" {
                call.push(num(0.0));
            }
            throws(a(&mut c, op, &call), "RangeError", "out-of-bound access");
        }
        // the original fixture's operand detaches its own buffer too, so the
        // same post-coercion RangeError answers for it; on that now-detached
        // buffer a later op reports the up-front detachment TypeError instead
        throws(a(&mut c, "store", &[ta.clone(), num(0.0), evil.clone()]), "RangeError", "out-of-bound access");
        throws(a(&mut c, "load", &[ta.clone(), num(0.0)]), "TypeError", "ArrayBuffer is detached");
    }

    #[test]
    fn install_is_standalone_and_repeatable() {
        let mut c = cx();
        // a second install on the same realm must not corrupt the namespace
        let mut realm = c.realm().clone();
        install(&mut c, &mut realm);
        let at = ns(&mut c);
        let ta = len_ta(&mut c, "Int32Array", 1.0);
        assert_eq!(an(&mut c, "add", &[ta.clone(), num(0.0), num(5.0)]), 0.0);
        assert_eq!(an(&mut c, "load", &[ta.clone(), num(0.0)]), 5.0);
        assert_eq!(as_(&mut c, "wait", &[ta.clone(), num(0.0), num(5.0), num(0.0)]), "ok");
        assert!(c.realm().ctors.contains_key("Atomics"));
        assert!(!c.is_callable(at.as_object().unwrap()), "the namespace is not callable");
    }

    #[test]
    fn integer_semantics_across_all_integer_widths() {
        let mut c = cx();
        let cases: [(&str, f64, f64, f64); 6] = [
            // (tag, seed operand, addend, expected old value returned)
            ("Uint8Array", 255.0, 1.0, 255.0),
            ("Int8Array", -128.0, -1.0, -128.0),
            ("Uint16Array", 65535.0, 1.0, 65535.0),
            ("Int16Array", -32768.0, -1.0, -32768.0),
            ("Uint32Array", 4294967295.0, 1.0, 4294967295.0),
            ("Int32Array", -2147483648.0, -1.0, -2147483648.0),
        ];
        let expected_new: [f64; 6] = [0.0, 127.0, 0.0, 32767.0, 0.0, 2147483647.0];
        for (i, (tag, seed, add, old)) in cases.iter().enumerate() {
            let ta = len_ta(&mut c, tag, 1.0);
            assert_eq!(an(&mut c, "store", &[ta.clone(), num(0.0), num(*seed)]), *seed, "{tag} store");
            assert_eq!(an(&mut c, "add", &[ta.clone(), num(0.0), num(*add)]), *old, "{tag} add old");
            assert_eq!(elem(&mut c, ta.clone(), 0), expected_new[i], "{tag} wrapped result");
        }
    }
}
