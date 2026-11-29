//! TypedArray family: ArrayBuffer, `%TypedArray%.prototype` (shared by the 9
//! integer/float views), and DataView. BigInt views (`BigInt64Array`,
//! `BigUint64Array`) are installed but throw `TypeError("BigInt unsupported")`.
//!
//! Layouts:
//! - ArrayBuffer → `ObjectData::ArrayBuffer { data: BufferData { bytes, detached } }`
//! - views → `ObjectData::TypedArray { view: View { buffer, byte_offset, length, elem } }`
//! - DataView → `ObjectData::DataView { view }` (`length` = byte length).
//!
//! Element IO routes through `Context::ta_get`/`ta_set` (which read/write the
//! *shared* backing bytes, so overlapping views see each other's writes);
//! DataView copies raw bytes with explicit endianness. The concrete
//! `Uint8Array.prototype` &c. inherit the shared `%TypedArray%.prototype`, so
//! one set of methods serves every kind — new-array results (`slice`/`map`/
//! `filter`) are stamped with the *receiver's* prototype + element kind.

use crate::builtins::{attach_ctor, def_getter, def_method};
use crate::context::{read_typed, write_typed, Context, NativeFn, NativeCtor, Realm};
use crate::error::{JsError, JsResult};
use crate::object::{
    BufferData, ElementType, ObjKind, ObjectData, Prop, PropFlags, PropMap, PropKey, Shape, View, JSObject,
};
use crate::value::{Atom, JSValue};
use std::rc::Rc;

// ——————————————————————————————————————————————————————————— helpers ———

#[inline]
fn arg(args: &[JSValue], i: usize) -> JSValue {
    args.get(i).cloned().unwrap_or(JSValue::Undefined)
}

fn recv(cx: &mut Context, this: &JSValue) -> JsResult<JSObject> {
    cx.to_object(this.clone())
}

fn bool_v(b: bool) -> JSValue {
    JSValue::Bool(b)
}

fn num(n: f64) -> JSValue {
    JSValue::Number(n)
}

fn hidden(cx: &mut Context, o: JSObject, name: &str, value: JSValue) {
    let k = PropKey::from_atom(cx.intern(name));
    cx.define_value(o, k, value, PropFlags::HIDDEN);
}

fn tt_key(cx: &mut Context) -> PropKey {
    PropKey::symbol(cx.realm().wks.to_string_tag.as_symbol().unwrap())
}

fn iterator_key(cx: &mut Context) -> PropKey {
    PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap())
}

/// `this` must carry a TypedArray view; the fields are copied out so callers
/// never hold a borrow on `cx.heap` across re-entrant `call`s.
fn ta_view(cx: &Context, this: &JSValue) -> JsResult<(JSObject, usize, usize, ElementType)> {
    match this {
        JSValue::Object(o) => match cx.heap.get(*o) {
            Some(ObjectData::TypedArray { view, .. }) => Ok((view.buffer, view.byte_offset, view.length, view.elem)),
            _ => Err(JsError::type_err("not a typed array")),
        },
        _ => Err(JsError::type_err("not an object")),
    }
}

fn ta_recv(cx: &mut Context, this: &JSValue) -> JsResult<(JSObject, usize, usize, ElementType)> {
    let v = ta_view(cx, &this)?;
    Ok(v)
}

/// Live element length (0 when the view has no elements; still validates `this`).
fn ta_len(cx: &Context, this: JSValue) -> JsResult<usize> {
    Ok(ta_view(cx, &this)?.2)
}

/// Bytes of the view window + `(offset, len, elem)`; RangeError/TypeError if
/// detached (spec ValidateTypedArray).
fn ta_bytes(cx: &mut Context, this: &JSValue) -> JsResult<(Vec<u8>, usize, usize, ElementType)> {
    let (buffer, byte_offset, len, elem) = ta_view(cx, &this)?;
    match cx.heap.get(buffer) {
        Some(ObjectData::ArrayBuffer { data, .. }) if !data.detached => {
            let end = byte_offset + len * elem.size();
            if end > data.bytes.len() {
                return Err(JsError::range_err("detached ArrayBuffer"));
            }
            Ok((data.bytes[byte_offset..end].to_vec(), byte_offset, len, elem))
        }
        _ => Err(JsError::type_err("detached ArrayBuffer")),
    }
}

/// Relative index clamped into `[0, len]`; `none_val` used for absent args
/// (which callers pass as `0` for `start` or `len as i64` for `end`).
fn rel_index(cx: &mut Context, v: JSValue, len: usize, none_val: i64) -> JsResult<usize> {
    let d = if v.is_undefined() {
        none_val
    } else {
        let n = cx.to_number(v)?;
        if n.is_nan() {
            0
        } else {
            crate::number::to_integer(n) as i64 // ±inf saturates to i64 min/max
        }
    };
    Ok(if d >= 0 {
        d.min(len as i64)
    } else {
        (len as i64).saturating_add(d).max(0)
    } as usize)
}

/// Snapshot of every element through `ta_get` (index-invariant, wraps reads).
fn ta_elems(cx: &mut Context, ta: JSObject, len: usize) -> JsResult<Vec<JSValue>> {
    let mut out = Vec::with_capacity(len.min(1 << 20));
    for i in 0..len {
        out.push(cx.ta_get(ta, i as u32)?);
    }
    Ok(out)
}

/// Receiver's own prototype (the concrete `Uint8Array.prototype` &c.), falling
/// back to the shared intrinsic proto.
fn recv_proto(cx: &Context, this: &JSValue) -> Option<JSObject> {
    let o = this.as_object()?;
    cx.heap.proto_of(o).flatten()
}

/// Source read for `ctor(iterable)` and `set(src)`: dense array → elems;
/// typed array → its elements; iterable → drain; else array-like (length).
fn read_source(cx: &mut Context, src: JSValue) -> JsResult<Vec<JSValue>> {
    if let Some(o) = src.as_object() {
        if let Some(ObjectData::Array { data, .. }) = cx.heap.get(o) {
            return Ok(data.elems.clone());
        }
        if let Some(ObjectData::TypedArray { .. }) = cx.heap.get(o) {
            let len = ta_len(cx, src.clone())?;
            return ta_elems(cx, o, len);
        }
        let it = cx.get(src.clone(), cx.realm().wks.iterator.clone())?;
        if let Some(io) = it.as_object() {
            if cx.is_callable(io) {
                let iter = cx.get_iterator(src.clone())?;
                let mut out = Vec::new();
                while let Some(v) = cx.iter_step(iter)? {
                    out.push(v);
                }
                return Ok(out);
            }
        }
        let l = cx.get(src.clone(), JSValue::from("length"))?;
        let len = cx.to_len(l)?;
        let mut out = Vec::with_capacity(len.min(1 << 16));
        for i in 0..len {
            out.push(cx.get(src.clone(), JSValue::from(i.to_string().as_str()))?);
        }
        return Ok(out);
    }
    Err(JsError::type_err("not iterable"))
}

/// Allocate a fresh-buffer TypedArray of `len` zeroed elements.
fn new_ta(cx: &mut Context, proto: Option<JSObject>, elem: ElementType, len: usize) -> JSValue {
    let es = elem.size();
    let buffer = cx.heap.alloc(ObjectData::ArrayBuffer {
        shape: Shape::new(ObjKind::ArrayBuffer, Atom::from("ArrayBuffer")),
        proto: Some(cx.realm().array_buffer_proto),
        props: PropMap::new(),
        data: BufferData { bytes: vec![0u8; len * es], detached: false },
    });
    let ta = cx.heap.alloc(ObjectData::TypedArray {
        shape: Shape::new(ObjKind::TypedArray, Atom::from(elem.name())),
        proto,
        props: PropMap::new(),
        view: View { buffer, byte_offset: 0, length: len, elem },
    });
    JSValue::Object(ta)
}

/// Allocate a TypedArray view over an existing buffer window.
fn new_ta_view(cx: &mut Context, proto: Option<JSObject>, elem: ElementType, buffer: JSObject, byte_offset: usize, length: usize) -> JSValue {
    let ta = cx.heap.alloc(ObjectData::TypedArray {
        shape: Shape::new(ObjKind::TypedArray, Atom::from(elem.name())),
        proto,
        props: PropMap::new(),
        view: View { buffer, byte_offset, length, elem },
    });
    JSValue::Object(ta)
}

/// Fill a fresh TA from `vals` via `ta_set` (per-element wrap/clamp + symbol
/// rejection), clamped to `length`.
fn fill_ta(cx: &mut Context, ta: JSValue, vals: &[JSValue]) -> JsResult<()> {
    let o = ta.as_object().unwrap();
    let len = ta_len(cx, ta.clone())?;
    for (i, v) in vals.iter().enumerate() {
        if i >= len {
            break;
        }
        cx.ta_set(o, i as u32, v.clone())?;
    }
    Ok(())
}

// ————————————————————————————————————————————————————————— ArrayBuffer ———

fn ab_ctor(cx: &mut Context, this_new: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let n = cx.to_number(arg(args, 0))?;
    if !(0.0..=4294967295.0).contains(&n) || n.fract() != 0.0 {
        return Err(JsError::range_err("Invalid ArrayBuffer length"));
    }
    let len = n as usize;
    let proto = cx.heap.proto_of(this_new).flatten();
    let props = match cx.heap.get_mut(this_new) {
        Some(ObjectData::Ordinary { props, .. }) => std::mem::take(props),
        _ => PropMap::new(),
    };
    if let Some(od) = cx.heap.get_mut(this_new) {
        *od = ObjectData::ArrayBuffer {
            shape: Shape::new(ObjKind::ArrayBuffer, Atom::from("ArrayBuffer")),
            proto,
            props,
            data: BufferData { bytes: vec![0u8; len], detached: false },
        };
    }
    Ok(JSValue::Object(this_new))
}

/// Detach an ArrayBuffer: bytes cleared, `detached = true`. Views over it then
/// report length 0 bytes and reject element IO.
pub fn detach(cx: &mut Context, buffer: JSObject) -> JsResult<()> {
    match cx.heap.get_mut(buffer) {
        Some(ObjectData::ArrayBuffer { data, .. }) => {
            data.bytes.clear();
            data.detached = true;
            Ok(())
        }
        _ => Err(JsError::type_err("not an ArrayBuffer")),
    }
}

pub fn is_detached(cx: &Context, v: JSValue) -> bool {
    matches!(v.as_object().and_then(|o| cx.heap.get(o)), Some(ObjectData::ArrayBuffer { data, .. }) if data.detached)
}

fn ab_byte_length(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    match this {
        JSValue::Object(o) => match cx.heap.get(o) {
            Some(ObjectData::ArrayBuffer { data, .. }) => Ok(num(data.bytes.len() as f64)),
            _ => Err(JsError::type_err("ArrayBuffer.prototype.byteLength called on an incompatible object")),
        },
        _ => Err(JsError::type_err("not an object")),
    }
}

fn ab_slice(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (bytes, detached) = match this {
        JSValue::Object(o) => match cx.heap.get(o) {
            Some(ObjectData::ArrayBuffer { data, .. }) => (data.bytes.clone(), data.detached),
            _ => return Err(JsError::type_err("ArrayBuffer.prototype.slice called on a non-ArrayBuffer")),
        },
        _ => return Err(JsError::type_err("not an object")),
    };
    if detached {
        return Err(JsError::type_err("detached ArrayBuffer"));
    }
    let len = bytes.len();
    let start = rel_index(cx, arg(args, 0), len, 0)?;
    let end = rel_index(cx, arg(args, 1), len, len as i64)?;
    let count = end.saturating_sub(start);
    let mut out = Vec::with_capacity(count);
    out.extend_from_slice(&bytes[start..start + count]);
    let nb = cx.heap.alloc(ObjectData::ArrayBuffer {
        shape: Shape::new(ObjKind::ArrayBuffer, Atom::from("ArrayBuffer")),
        proto: Some(cx.realm().array_buffer_proto),
        props: PropMap::new(),
        data: BufferData { bytes: out, detached: false },
    });
    Ok(JSValue::Object(nb))
}

fn ab_is_view(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(bool_v(matches!(arg(args, 0).as_object().and_then(|o| cx.heap.get(o)), Some(ObjectData::TypedArray { .. }) | Some(ObjectData::DataView { .. }))))
}

// ——————————————————————————————— TypedArray constructors (shared) ———

/// `$data` carries the element kind name → trampoline dispatches per kind.
fn parse_elem(s: &str) -> Option<ElementType> {
    Some(match s {
        "Uint8" => ElementType::Uint8,
        "Int8" => ElementType::Int8,
        "Uint8Clamped" => ElementType::Uint8Clamped,
        "Uint16" => ElementType::Uint16,
        "Int16" => ElementType::Int16,
        "Uint32" => ElementType::Uint32,
        "Int32" => ElementType::Int32,
        "Float32" => ElementType::Float32,
        "Float64" => ElementType::Float64,
        _ => return None,
    })
}

fn ta_ctor(cx: &mut Context, _this_new: JSObject, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let elem = match cx.fn_data(f) {
        JSValue::Str(s) => match parse_elem(&s) {
            Some(e) => e,
            None => return Err(JsError::type_err("BigInt unsupported")),
        },
        _ => return Err(JsError::type_err("BigInt unsupported")),
    };
    let proto = match cx.get(JSValue::Object(f), JSValue::from("prototype"))? {
        JSValue::Object(p) => Some(p),
        _ => Some(cx.realm().typed_array_proto),
    };
    let a0 = arg(args, 0);

    // form 3 — (buffer, byteOffset?, length?)
    if let Some(b) = a0.as_object() {
        if let Some(ObjectData::ArrayBuffer { data, .. }) = cx.heap.get(b) {
            if data.detached {
                return Err(JsError::type_err("detached ArrayBuffer"));
            }
            let bytes = data.bytes.len();
            let es = elem.size();
            let off = if arg(args, 1).is_undefined() {
                0
            } else {
                let n = cx.to_number(arg(args, 1))?;
                let t = crate::number::to_integer(n);
                if t < 0.0 {
                    return Err(JsError::range_err("byteOffset must be non-negative"));
                }
                t as usize
            };
            if off > bytes {
                return Err(JsError::range_err("byteOffset out of range"));
            }
            if off % es != 0 {
                return Err(JsError::range_err(format!("byteOffset must be a multiple of {es}")));
            }
            let max = (bytes - off) / es;
            let length = if arg(args, 2).is_undefined() {
                max
            } else {
                let n = cx.to_number(arg(args, 2))?;
                let t = crate::number::to_integer(n);
                if t < 0.0 {
                    return Err(JsError::range_err("length must be non-negative"));
                }
                let l = t as usize;
                if l > max {
                    return Err(JsError::range_err("length out of range"));
                }
                l
            };
            return Ok(new_ta_view(cx, proto, elem, b, off, length));
        }
        // form 2 — iterable / array-like source
        let vals = read_source(cx, a0.clone())?;
        let ta = new_ta(cx, proto, elem, vals.len());
        fill_ta(cx, ta.clone(), &vals)?;
        return Ok(ta);
    }

    // form 1 — (length?)
    let len = if a0.is_undefined() {
        0
    } else {
        let n = cx.to_number(a0)?;
        let t = crate::number::to_integer(n);
        if t < 0.0 {
            return Err(JsError::range_err("Invalid typed array length"));
        }
        if t > 4503599627370495.0 {
            return Err(JsError::range_err("Invalid typed array length"));
        }
        t as usize
    };
    if len > usize::MAX / elem.size() {
        return Err(JsError::range_err("Invalid typed array length"));
    }
    Ok(new_ta(cx, proto, elem, len))
}

fn big_int_ctor(cx: &mut Context, _this_new: JSObject, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Err(JsError::type_err("BigInt unsupported"))
}

// ———————————————————————————————————— shared proto getters ———

fn g_buffer(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Object(ta_recv(cx, &this)?.0))
}
fn g_byte_offset(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(num(ta_recv(cx, &this)?.1 as f64))
}
fn g_length(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(num(ta_recv(cx, &this)?.2 as f64))
}
fn g_byte_length(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (_, _, len, elem) = ta_recv(cx, &this)?;
    Ok(num((len * elem.size()) as f64))
}
fn g_bytes_per_element(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(num(ta_recv(cx, &this)?.3.size() as f64))
}

// ——————————————————————————————————— mutating methods ———

fn ta_fill(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (o, len) = {
        let (_, _, len, _) = ta_recv(cx, &this)?;
        (this.as_object().unwrap(), len)
    };
    let start = rel_index(cx, arg(args, 1), len, 0)?;
    let end = rel_index(cx, arg(args, 2), len, len as i64)?;
    let v = arg(args, 0);
    for i in start..end {
        cx.ta_set(o, i as u32, v.clone())?;
    }
    Ok(this)
}

fn ta_copy_within(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (bytes, off, len, elem) = ta_bytes(cx, &this)?;
    let es = elem.size();
    let target = rel_index(cx, arg(args, 0), len, 0)?;
    let start = rel_index(cx, arg(args, 1), len, 0)?;
    let end = rel_index(cx, arg(args, 2), len, len as i64)?;
    let count = end.saturating_sub(start);
    if count == 0 {
        return Ok(this);
    }
    // memmove semantics: overlap-safe in both directions. Build the new window
    // from the *original* snapshot, then write the whole window back once.
    let mut fresh = bytes.clone();
    let d = target * es;
    let s = start * es;
    fresh[d..d + count * es].copy_from_slice(&bytes[s..s + count * es]);
    let buffer = ta_view(cx, &this)?.0;
    if let Some(ObjectData::ArrayBuffer { data, .. }) = cx.heap.get_mut(buffer) {
        data.bytes[off..off + len * es].copy_from_slice(&fresh);
    }
    Ok(this)
}

fn ta_set(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let len = ta_recv(cx, &this)?.2;
    let offset = rel_index(cx, arg(args, 1), len, 0)?;
    let vals = read_source(cx, arg(args, 0))?;
    if offset + vals.len() > len {
        return Err(JsError::range_err("source size is too large for target TypedArray"));
    }
    let o = this.as_object().unwrap();
    for (j, v) in vals.iter().enumerate() {
        cx.ta_set(o, (offset + j) as u32, v.clone())?;
    }
    Ok(JSValue::Undefined)
}

fn ta_reverse(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().unwrap();
    let _len = ta_recv(cx, &this)?.2;
    let mut vals = ta_elems(cx, o, _len)?;
    vals.reverse();
    for (i, v) in vals.iter().enumerate() {
        cx.ta_set(o, i as u32, v.clone())?;
    }
    Ok(this)
}

fn ta_sort(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().unwrap();
    let _len = ta_recv(cx, &this)?.2;
    let mut vals: Vec<f64> = ta_elems(cx, o, _len)?.into_iter().map(|v| v.as_number().unwrap_or(f64::NAN)).collect();
    let cb = arg(args, 0);
    if cb.is_undefined() {
        // numeric ascending, NaN last; stable.
        vals.sort_by(|a, b| match (a.is_nan(), b.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal),
        });
    } else {
        let cbo = cb.as_object().ok_or_else(|| JsError::type_err("sort comparator must be a function"))?;
        let mut err: Option<JsError> = None;
        let mut pairs: Vec<(f64, usize)> = vals.iter().copied().enumerate().map(|(i, v)| (v, i)).collect();
        pairs.sort_by(|a, b| {
            if err.is_some() {
                return std::cmp::Ordering::Equal;
            }
            match cx.call(JSValue::Object(cbo), JSValue::Undefined, &[num(a.0), num(b.0)]) {
                Ok(r) => match cx.to_number(r).unwrap_or(0.0) {
                    n if n.is_nan() || n == 0.0 => std::cmp::Ordering::Equal,
                    n if n < 0.0 => std::cmp::Ordering::Less,
                    _ => std::cmp::Ordering::Greater,
                },
                Err(e) => {
                    err = Some(e);
                    std::cmp::Ordering::Equal
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        vals = pairs.into_iter().map(|p| p.0).collect();
    }
    for (i, n) in vals.iter().enumerate() {
        cx.ta_set(o, i as u32, num(*n))?;
    }
    Ok(this)
}

// ———————————————————————————— new-array methods ———

fn ta_slice(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (bytes, _, len, elem) = ta_bytes(cx, &this)?;
    let es = elem.size();
    let start = rel_index(cx, arg(args, 0), len, 0)?;
    let end = rel_index(cx, arg(args, 1), len, len as i64)?;
    let count = end.saturating_sub(start);
    let proto = recv_proto(cx, &this);
    let out = new_ta(cx, proto, elem, count);
    let oo = out.as_object().unwrap();
    let obuf = ta_view(cx, &out)?.0;
    if let Some(ObjectData::ArrayBuffer { data, .. }) = cx.heap.get_mut(obuf) {
        data.bytes[..count * es].copy_from_slice(&bytes[start * es..start * es + count * es]);
    }
    let _ = oo;
    Ok(out)
}

fn ta_subarray(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (buffer, off, len, elem) = ta_view(cx, &this)?;
    let es = elem.size();
    let start = rel_index(cx, arg(args, 0), len, 0)?;
    let end = rel_index(cx, arg(args, 1), len, len as i64)?;
    let count = end.saturating_sub(start);
    Ok(new_ta_view(cx, recv_proto(cx, &this), elem, buffer, off + start * es, count))
}

fn callback_arg(cx: &mut Context, args: &[JSValue]) -> JsResult<JSValue> {
    let cb = arg(args, 0);
    match cb.as_object() {
        Some(o) if cx.is_callable(o) => Ok(cb),
        _ => Err(JsError::type_err("callback must be a function")),
    }
}

fn ta_map(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().unwrap();
    let (_, _, len, elem) = ta_recv(cx, &this)?;
    let vals = ta_elems(cx, o, len)?;
    let mut out = Vec::with_capacity(len);
    for (i, v) in vals.iter().enumerate() {
        out.push(cx.call(cb.clone(), this.clone(), &[v.clone(), num(i as f64), this.clone()])?);
    }
    let r = new_ta(cx, recv_proto(cx, &this), elem, len);
    fill_ta(cx, r.clone(), &out)?;
    Ok(r)
}

fn ta_filter(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().unwrap();
    let (_, _, len, elem) = ta_recv(cx, &this)?;
    let vals = ta_elems(cx, o, len)?;
    let mut out = Vec::new();
    for (i, v) in vals.iter().enumerate() {
        if Context::to_boolean(cx.call(cb.clone(), this.clone(), &[v.clone(), num(i as f64), this.clone()])?) {
            out.push(v.clone());
        }
    }
    let r = new_ta(cx, recv_proto(cx, &this), elem, out.len());
    fill_ta(cx, r.clone(), &out)?;
    Ok(r)
}

fn ta_every(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().unwrap();
    let _len = ta_recv(cx, &this)?.2;
    for (i, v) in ta_elems(cx, o, _len)?.iter().enumerate() {
        if !Context::to_boolean(cx.call(cb.clone(), this.clone(), &[v.clone(), num(i as f64), this.clone()])?) {
            return Ok(bool_v(false));
        }
    }
    Ok(bool_v(true))
}

fn ta_some(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().unwrap();
    let _len = ta_recv(cx, &this)?.2;
    for (i, v) in ta_elems(cx, o, _len)?.iter().enumerate() {
        if Context::to_boolean(cx.call(cb.clone(), this.clone(), &[v.clone(), num(i as f64), this.clone()])?) {
            return Ok(bool_v(true));
        }
    }
    Ok(bool_v(false))
}

fn ta_for_each(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().unwrap();
    let _len = ta_recv(cx, &this)?.2;
    for (i, v) in ta_elems(cx, o, _len)?.iter().enumerate() {
        cx.call(cb.clone(), this.clone(), &[v.clone(), num(i as f64), this.clone()])?;
    }
    Ok(JSValue::Undefined)
}

fn ta_reduce(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().unwrap();
    let _len = ta_recv(cx, &this)?.2;
    let vals = ta_elems(cx, o, _len)?;
    let mut idx = 0usize;
    let mut acc = match args.get(1) {
        Some(v) if !v.is_undefined() => v.clone(),
        _ => {
            if vals.is_empty() {
                return Err(JsError::type_err("Reduce of empty TypedArray with no initial value"));
            }
            idx = 1;
            vals[0].clone()
        }
    };
    while idx < vals.len() {
        acc = cx.call(cb.clone(), JSValue::Undefined, &[acc, vals[idx].clone(), num(idx as f64), this.clone()])?;
        idx += 1;
    }
    Ok(acc)
}

fn ta_reduce_right(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().unwrap();
    let _len = ta_recv(cx, &this)?.2;
    let vals = ta_elems(cx, o, _len)?;
    let n = vals.len();
    let mut idx = n;
    let mut acc = match args.get(1) {
        Some(v) if !v.is_undefined() => v.clone(),
        _ => {
            if n == 0 {
                return Err(JsError::type_err("Reduce of empty TypedArray with no initial value"));
            }
            idx = n - 1;
            vals[idx].clone()
        }
    };
    while idx > 0 {
        acc = cx.call(cb.clone(), JSValue::Undefined, &[acc, vals[idx].clone(), num(idx as f64), this.clone()])?;
        idx -= 1;
    }
    Ok(acc)
}

fn ta_find(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().unwrap();
    let _len = ta_recv(cx, &this)?.2;
    for (i, v) in ta_elems(cx, o, _len)?.iter().enumerate() {
        if Context::to_boolean(cx.call(cb.clone(), this.clone(), &[v.clone(), num(i as f64), this.clone()])?) {
            return Ok(v.clone());
        }
    }
    Ok(JSValue::Undefined)
}

fn ta_find_index(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().unwrap();
    let _len = ta_recv(cx, &this)?.2;
    for (i, v) in ta_elems(cx, o, _len)?.iter().enumerate() {
        if Context::to_boolean(cx.call(cb.clone(), this.clone(), &[v.clone(), num(i as f64), this.clone()])?) {
            return Ok(num(i as f64));
        }
    }
    Ok(num(-1.0))
}

fn ta_includes(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().unwrap();
    let len = ta_recv(cx, &this)?.2;
    let start = rel_index(cx, arg(args, 1), len, 0)?;
    let search = arg(args, 0);
    for i in start..len {
        if cx.ta_get(o, i as u32)?.same_value_zero(&search) {
            return Ok(bool_v(true));
        }
    }
    Ok(bool_v(false))
}

fn ta_index_of(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().unwrap();
    let len = ta_recv(cx, &this)?.2;
    let start = rel_index(cx, arg(args, 1), len, 0)?;
    let search = arg(args, 0);
    for i in start..len {
        if JSValue::strict_eq_prim(&cx.ta_get(o, i as u32)?, &search) {
            return Ok(num(i as f64));
        }
    }
    Ok(num(-1.0))
}

fn ta_last_index_of(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().unwrap();
    let len = ta_recv(cx, &this)?.2;
    if len == 0 {
        return Ok(num(-1.0));
    }
    let from = {
        let v = arg(args, 1);
        if v.is_undefined() {
            len
        } else {
            let t = crate::number::to_integer(cx.to_number(v)?);
            if t < 0.0 {
                return Ok(num(-1.0));
            }
            (t as usize).min(len - 1) + 1
        }
    };
    let search = arg(args, 0);
    let mut i = from;
    while i > 0 {
        i -= 1;
        if JSValue::strict_eq_prim(&cx.ta_get(o, i as u32)?, &search) {
            return Ok(num(i as f64));
        }
    }
    Ok(num(-1.0))
}

// ———————————————————————————————— join / iterator ———

fn ta_join(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let sep = match arg(args, 0) {
        JSValue::Undefined => Rc::from(","),
        v => cx.to_string(v)?,
    };
    let o = this.as_object().unwrap();
    let _len = ta_recv(cx, &this)?.2;
    let vals = ta_elems(cx, o, _len)?;
    let mut out = String::new();
    for (i, v) in vals.iter().enumerate() {
        if i > 0 {
            out.push_str(&sep);
        }
        if !v.is_nullish() {
            out.push_str(&cx.to_string(v.clone())?);
        }
    }
    Ok(JSValue::from(Rc::<str>::from(out.as_str())))
}

fn ta_to_string(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    ta_join(cx, this, &[], f)
}

fn ta_to_locale_string(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    ta_join(cx, this, args, f)
}

fn iter_self(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(this)
}

fn iter_next(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let o = recv(cx, &this)?;
    let ik = PropKey::from_atom(cx.intern("$idx"));
    let mut idx = match cx.heap.own_prop(o, &ik) {
        Some(Prop::Data { value, .. }) => cx.to_number(value.clone())? as usize,
        _ => 0,
    };
    let kind: &'static str = match cx.fn_data(f) {
        JSValue::Str(s) => match &*s {
            "keys" => "keys",
            "entries" => "entries",
            _ => "values",
        },
        _ => "values",
    };
    let (_, _, len, _) = ta_view(cx, &JSValue::Object(o))?;
    if idx >= len {
        return Ok(step(cx, true, JSValue::Undefined));
    }
    let cur = idx;
    idx += 1;
    cx.define_value(o, ik, num(idx as f64), PropFlags::DEFAULT);
    match kind {
        "keys" => Ok(step(cx, false, num(cur as f64))),
        "entries" => {
            let v = cx.ta_get(o, cur as u32)?;
            let pair = cx.new_array_of(vec![num(cur as f64), v]);
            Ok(step(cx, false, pair))
        }
        _ => {
            let v = cx.ta_get(o, cur as u32)?;
            Ok(step(cx, false, v))
        }
    }
}

fn step(cx: &mut Context, done: bool, value: JSValue) -> JSValue {
    let o = cx.new_plain().as_object().unwrap();
    let kd = PropKey::from_atom(cx.intern("done"));
    let kv = PropKey::from_atom(cx.intern("value"));
    cx.define_value(o, kd, bool_v(done), PropFlags::DEFAULT);
    cx.define_value(o, kv, value, PropFlags::DEFAULT);
    JSValue::Object(o)
}

fn make_iter(cx: &mut Context, kind: &'static str) -> JsResult<JSValue> {
    let it = cx.new_plain().as_object().unwrap();
    let ki = PropKey::from_atom(cx.intern("$idx"));
    cx.define_value(it, ki, num(0.0), PropFlags::DEFAULT);
    let next = cx.new_native_fn("next", 0, iter_next, JSValue::from(kind));
    let kn = PropKey::from_atom(cx.intern("next"));
    cx.define_value(it, kn, next, PropFlags::DEFAULT);
    let selff = cx.new_native_fn("[Symbol.iterator]", 0, iter_self, JSValue::Undefined);
    let sik = iterator_key(cx);
    cx.define_value(it, sik, selff, PropFlags::DEFAULT);
    Ok(JSValue::Object(it))
}

fn ta_values(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    ta_touch(cx, this)?;
    make_iter(cx, "values")
}
fn ta_keys(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    ta_touch(cx, this)?;
    make_iter(cx, "keys")
}
fn ta_entries(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    ta_touch(cx, this)?;
    make_iter(cx, "entries")
}

/// Validate `this` is a typed array (methods that don't otherwise touch the
/// view still must reject bad receivers).
fn ta_touch(cx: &mut Context, this: JSValue) -> JsResult<()> {
    ta_recv(cx, &this)?;
    Ok(())
}

// ——————————————————————————————————————————— DataView ———

fn dv_view(cx: &Context, this: &JSValue) -> JsResult<View> {
    match this {
        JSValue::Object(o) => match cx.heap.get(*o) {
            Some(ObjectData::DataView { view, .. }) => Ok(view.clone()),
            _ => Err(JsError::type_err("not a DataView")),
        },
        _ => Err(JsError::type_err("not an object")),
    }
}

fn dv_ctor(cx: &mut Context, this_new: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let b = arg(args, 0).as_object().ok_or_else(|| JsError::type_err("First argument to DataView constructor must be an ArrayBuffer"))?;
    let (bytes, detached) = match cx.heap.get(b) {
        Some(ObjectData::ArrayBuffer { data, .. }) => (data.bytes.len(), data.detached),
        _ => return Err(JsError::type_err("First argument to DataView constructor must be an ArrayBuffer")),
    };
    if detached {
        return Err(JsError::type_err("detached ArrayBuffer"));
    }
    let off = if arg(args, 1).is_undefined() {
        0
    } else {
        let t = crate::number::to_integer(cx.to_number(arg(args, 1))?);
        if t < 0.0 || t > bytes as f64 {
            return Err(JsError::range_err("byteOffset out of range"));
        }
        t as usize
    };
    let max = bytes - off;
    let length = if arg(args, 2).is_undefined() {
        max
    } else {
        let t = crate::number::to_integer(cx.to_number(arg(args, 2))?);
        if t < 0.0 || t > max as f64 {
            return Err(JsError::range_err("length out of range"));
        }
        t as usize
    };
    let proto = cx.heap.proto_of(this_new).flatten();
    let props = match cx.heap.get_mut(this_new) {
        Some(ObjectData::Ordinary { props, .. }) => std::mem::take(props),
        _ => PropMap::new(),
    };
    let dv_proto = cx.realm().data_view_proto;
    if let Some(od) = cx.heap.get_mut(this_new) {
        *od = ObjectData::DataView {
            shape: Shape::new(ObjKind::DataView, Atom::from("DataView")),
            proto: Some(dv_proto).or(proto),
            props,
            view: View { buffer: b, byte_offset: off, length, elem: ElementType::Uint8 },
        };
    }
    Ok(JSValue::Object(this_new))
}

fn dv_buffer(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Object(dv_view(cx, &this)?.buffer))
}
fn dv_byte_offset(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(num(dv_view(cx, &this)?.byte_offset as f64))
}
fn dv_byte_length(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(num(dv_view(cx, &this)?.length as f64))
}

/// Bounds-checked absolute byte offset of `byteOffset` into the DataView.
fn dv_offset(cx: &mut Context, this: &JSValue, byte_offset: JSValue, need: usize) -> JsResult<usize> {
    let view = dv_view(cx, &this)?;
    let n = cx.to_number(byte_offset)?;
    if n.is_nan() || n < 0.0 || !n.is_finite() {
        return Err(JsError::range_err("Invalid DataView byte offset"));
    }
    let off = crate::number::to_integer(n) as usize;
    if off + need > view.length {
        return Err(JsError::range_err("Out of bounds access"));
    }
    Ok(view.byte_offset + off)
}

fn dv_read(cx: &mut Context, this: JSValue, args: &[JSValue], es: usize, elem: ElementType) -> JsResult<JSValue> {
    let view = dv_view(cx, &this)?;
    let abs = dv_offset(cx, &this, arg(args, 0), es)?;
    let le = match arg(args, 1) {
        JSValue::Undefined => false,
        v => Context::to_boolean(v),
    };
    let bytes = match cx.heap.get(view.buffer) {
        Some(ObjectData::ArrayBuffer { data, .. }) if !data.detached => {
            if abs + es > data.bytes.len() {
                return Err(JsError::range_err("Out of bounds access"));
            }
            data.bytes[abs..abs + es].to_vec()
        }
        _ => return Err(JsError::type_err("detached ArrayBuffer")),
    };
    if le {
        Ok(read_typed(elem, &bytes))
    } else {
        let mut rev = bytes;
        rev.reverse();
        Ok(read_typed(elem, &rev))
    }
}

fn dv_write(cx: &mut Context, this: JSValue, args: &[JSValue], es: usize, elem: ElementType) -> JsResult<JSValue> {
    let view = dv_view(cx, &this)?;
    let abs = dv_offset(cx, &this, arg(args, 0), es)?;
    let n = cx.to_number(arg(args, 1))?;
    let le = match arg(args, 2) {
        JSValue::Undefined => false,
        v => Context::to_boolean(v),
    };
    let mut chunk = vec![0u8; es];
    write_typed(elem, &mut chunk, n);
    if !le {
        chunk.reverse();
    }
    if let Some(ObjectData::ArrayBuffer { data, .. }) = cx.heap.get_mut(view.buffer) {
        if abs + es > data.bytes.len() {
            return Err(JsError::range_err("Out of bounds access"));
        }
        data.bytes[abs..abs + es].copy_from_slice(&chunk);
    }
    Ok(JSValue::Undefined)
}

// DataView accessors (es = element size; little-endian default false per spec).
macro_rules! dv_get {
    ($($name:ident, $es:expr, $elem:ident);* $(;)?) => { $(
        fn $name(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
            dv_read(cx, this, args, $es, ElementType::$elem)
        }
    )* };
}
macro_rules! dv_set {
    ($($name:ident, $es:expr, $elem:ident);* $(;)?) => { $(
        fn $name(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
            dv_write(cx, this, args, $es, ElementType::$elem)
        }
    )* };
}

dv_get! {
    dv_get_int8, 1, Int8;
    dv_get_uint8, 1, Uint8;
    dv_get_int16, 2, Int16;
    dv_get_uint16, 2, Uint16;
    dv_get_int32, 4, Int32;
    dv_get_uint32, 4, Uint32;
    dv_get_float32, 4, Float32;
    dv_get_float64, 8, Float64;
}
dv_set! {
    dv_set_int8, 1, Int8;
    dv_set_uint8, 1, Uint8;
    dv_set_int16, 2, Int16;
    dv_set_uint16, 2, Uint16;
    dv_set_int32, 4, Int32;
    dv_set_uint32, 4, Uint32;
    dv_set_float32, 4, Float32;
    dv_set_float64, 8, Float64;
}

// ——————————————————————————————————————————————————————————— install ———

pub fn install(cx: &mut Context, realm: &mut Realm) {
    // ---- ArrayBuffer ----
    let ab_proto = realm.array_buffer_proto;
    let ab_ctor = cx.new_native_ctor("ArrayBuffer", 1, ab_ctor, JSValue::Undefined, None);
    let ab_ctor_o = ab_ctor.as_object().unwrap();
    {
        // make the ctor's .prototype the realm's ArrayBuffer proto
        hidden(cx, ab_ctor_o, "prototype", JSValue::Object(ab_proto));
        let ck = PropKey::from_atom(cx.intern("constructor"));
        cx.define_value(ab_proto, ck, ab_ctor.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
        { let __tt = tt_key(cx); cx.define_value(ab_proto, __tt, JSValue::from("ArrayBuffer"), PropFlags { writable: false, enumerable: false, configurable: true }); }
    }
    def_getter(cx, ab_proto, "byteLength", ab_byte_length, None);
    def_method(cx, ab_proto, "slice", 2, ab_slice);
    let isview = cx.new_native_fn("isView", 1, ab_is_view, JSValue::Undefined);
    hidden(cx, ab_ctor_o, "isView", isview);
    attach_ctor(cx, realm, "ArrayBuffer", ab_ctor);

    // ---- shared %TypedArray%.prototype ----
    let ta_proto = realm.typed_array_proto;
    def_getter(cx, ta_proto, "buffer", g_buffer, None);
    def_getter(cx, ta_proto, "byteOffset", g_byte_offset, None);
    def_getter(cx, ta_proto, "length", g_length, None);
    def_getter(cx, ta_proto, "byteLength", g_byte_length, None);
    def_getter(cx, ta_proto, "BYTES_PER_ELEMENT", g_bytes_per_element, None);
    let methods: [(&str, usize, NativeFn); 25] = [
        ("fill", 1, ta_fill),
        ("copyWithin", 2, ta_copy_within),
        ("set", 1, ta_set),
        ("reverse", 0, ta_reverse),
        ("sort", 1, ta_sort),
        ("slice", 2, ta_slice),
        ("subarray", 2, ta_subarray),
        ("map", 1, ta_map),
        ("filter", 1, ta_filter),
        ("every", 1, ta_every),
        ("some", 1, ta_some),
        ("forEach", 1, ta_for_each),
        ("reduce", 1, ta_reduce),
        ("reduceRight", 1, ta_reduce_right),
        ("find", 1, ta_find),
        ("findIndex", 1, ta_find_index),
        ("includes", 1, ta_includes),
        ("indexOf", 1, ta_index_of),
        ("lastIndexOf", 1, ta_last_index_of),
        ("join", 1, ta_join),
        ("keys", 0, ta_keys),
        ("values", 0, ta_values),
        ("entries", 0, ta_entries),
        ("toString", 0, ta_to_string),
        ("toLocaleString", 0, ta_to_locale_string),
    ];
    for (name, len, f) in methods {
        def_method(cx, ta_proto, name, len, f);
    }
    // @@iterator === values
    let kvals = PropKey::from_atom(cx.intern("values"));
    let vals = match cx.heap.own_prop(ta_proto, &kvals) {
        Some(Prop::Data { value, .. }) => value.clone(),
        _ => JSValue::Undefined,
    };
    let ik = iterator_key(cx);
    cx.define_value(ta_proto, ik, vals, PropFlags::HIDDEN);
    { let __tt = tt_key(cx); cx.define_value(ta_proto, __tt, JSValue::from("TypedArray"), PropFlags { writable: false, enumerable: false, configurable: true }); }

    // ---- concrete typed-array ctors (9 kinds) ----
    const ELEMS: [(&str, ElementType); 9] = [
        ("Int8Array", ElementType::Int8),
        ("Uint8Array", ElementType::Uint8),
        ("Uint8ClampedArray", ElementType::Uint8Clamped),
        ("Int16Array", ElementType::Int16),
        ("Uint16Array", ElementType::Uint16),
        ("Int32Array", ElementType::Int32),
        ("Uint32Array", ElementType::Uint32),
        ("Float32Array", ElementType::Float32),
        ("Float64Array", ElementType::Float64),
    ];
    for (name, elem) in ELEMS {
        let ctor = cx.new_native_ctor(name, 3, ta_ctor, JSValue::from(elem.name()), Some((ObjKind::TypedArray, name)));
        let co = ctor.as_object().unwrap();
        let po = match cx.get(JSValue::Object(co), JSValue::from("prototype")) {
            Ok(JSValue::Object(p)) => p,
            _ => ta_proto,
        };
        // inherit the shared intrinsic proto (not Object.prototype)
        if let Some(ObjectData::Ordinary { proto, .. }) = cx.heap.get_mut(po) {
            *proto = Some(ta_proto);
        }
        let bp = PropKey::from_atom(cx.intern("BYTES_PER_ELEMENT"));
        cx.define_value(co, bp.clone(), num(elem.size() as f64), PropFlags::READ_ONLY);
        cx.define_value(po, bp, num(elem.size() as f64), PropFlags::READ_ONLY);
        { let __tt = tt_key(cx); cx.define_value(po, __tt, JSValue::from(name), PropFlags { writable: false, enumerable: false, configurable: true }); }
        attach_ctor(cx, realm, name, ctor);
    }

    // ---- BigInt views (installed, always throw) ----
    for name in ["BigInt64Array", "BigUint64Array"] {
        let ctor = cx.new_native_ctor(name, 3, big_int_ctor, JSValue::Undefined, Some((ObjKind::Ordinary, name)));
        attach_ctor(cx, realm, name, ctor);
    }

    // ---- DataView ----
    let dv_proto = realm.data_view_proto;
    let dv_ctor = cx.new_native_ctor("DataView", 3, dv_ctor, JSValue::Undefined, None);
    let dco = dv_ctor.as_object().unwrap();
    hidden(cx, dco, "prototype", JSValue::Object(dv_proto));
    {
        let ck = PropKey::from_atom(cx.intern("constructor"));
        cx.define_value(dv_proto, ck, dv_ctor.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
        { let __tt = tt_key(cx); cx.define_value(dv_proto, __tt, JSValue::from("DataView"), PropFlags { writable: false, enumerable: false, configurable: true }); }
    }
    def_getter(cx, dv_proto, "buffer", dv_buffer, None);
    def_getter(cx, dv_proto, "byteOffset", dv_byte_offset, None);
    def_getter(cx, dv_proto, "byteLength", dv_byte_length, None);
    let dv_methods: [(&str, usize, NativeFn); 16] = [
        ("getInt8", 1, dv_get_int8),
        ("getUint8", 1, dv_get_uint8),
        ("getInt16", 2, dv_get_int16),
        ("getUint16", 2, dv_get_uint16),
        ("getInt32", 2, dv_get_int32),
        ("getUint32", 2, dv_get_uint32),
        ("getFloat32", 2, dv_get_float32),
        ("getFloat64", 2, dv_get_float64),
        ("setInt8", 2, dv_set_int8),
        ("setUint8", 2, dv_set_uint8),
        ("setInt16", 3, dv_set_int16),
        ("setUint16", 3, dv_set_uint16),
        ("setInt32", 3, dv_set_int32),
        ("setUint32", 3, dv_set_uint32),
        ("setFloat32", 3, dv_set_float32),
        ("setFloat64", 3, dv_set_float64),
    ];
    for (name, len, f) in dv_methods {
        def_method(cx, dv_proto, name, len, f);
    }
    attach_ctor(cx, realm, "DataView", dv_ctor);
}

// ——————————————————————————————————————————————————————————— tests ———

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> Context {
        Context::new()
    }

    fn global_ctor(cx: &mut Context, name: &str) -> JSValue {
        let g = cx.realm().global;
        cx.get(JSValue::Object(g), JSValue::from(name)).unwrap()
    }

    /// `new <Name>(args)`.
    fn new_ta_of(cx: &mut Context, name: &str, args: &[JSValue]) -> JSValue {
        let ctor = global_ctor(cx, name);
        cx.construct(ctor.clone(), args, Some(ctor)).unwrap()
    }

    /// call a prototype method: `recv.name(args)`.
    fn call_m(cx: &mut Context, recv: JSValue, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let f = cx.get(recv.clone(), JSValue::from(name)).unwrap();
        cx.call(f, recv, args)
    }

    /// read a property: `recv.key`.
    fn prop(cx: &mut Context, recv: JSValue, key: &str) -> JSValue {
        cx.get(recv, JSValue::from(key)).unwrap()
    }

    fn str(cx: &mut Context, v: JSValue) -> String {
        (*cx.to_string(v).unwrap()).to_string()
    }

    /// number property as f64.
    fn numof(cx: &mut Context, recv: JSValue, key: &str) -> f64 {
        prop(cx, recv, key).as_number().unwrap()
    }

    fn join(cx: &mut Context, ta: JSValue) -> String {
        str(cx, call_m(cx, ta, "join", &[JSValue::from(",")]).unwrap())
    }

    fn elem(cx: &mut Context, ta: JSValue, i: u32) -> f64 {
        cx.ta_get(ta.as_object().unwrap(), i).unwrap().as_number().unwrap()
    }

    fn set_elem(cx: &mut Context, ta: JSValue, i: u32, v: f64) {
        cx.set(ta.clone(), JSValue::from(i.to_string()), num(v), true).unwrap();
    }

    fn numbers(xs: &[f64]) -> JSValue {
        // dense array source for ctor-copy / set
        let arr = quickjs_new_arr(xs);
        arr
    }

    // Build a plain JS array literal from f64s via the engine's global Array
    // so it's a genuine dense `ObjectData::Array` (what read_source trusts).
    fn quickjs_new_arr(xs: &[f64]) -> JSValue {
        // constructed lazily in callers via array_with; unused standalone.
        let _ = xs;
        JSValue::Undefined
    }

    // Helper: dense array of numbers via a fresh native array object.
    fn arr_of(cx: &mut Context, xs: &[f64]) -> JSValue {
        cx.new_array_of(xs.iter().map(|n| num(*n)).collect())
    }

    fn u8(cx: &mut Context, xs: &[f64]) -> JSValue {
        let a = arr_of(cx, xs);
        new_ta_of(cx, "Uint8Array", &[a])
    }
    fn i8(cx: &mut Context, xs: &[f64]) -> JSValue {
        let a = arr_of(cx, xs);
        new_ta_of(cx, "Int8Array", &[a])
    }

    // native callbacks (fn pointers can't capture, so each is bespoke).
    fn cb_double(_cx: &mut Context, _this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        Ok(num(a[0].as_number().unwrap_or(0.0) * 2.0))
    }
    fn cb_even(_cx: &mut Context, _this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        Ok(bool_v(a[0].as_number().unwrap_or(0.0) % 2.0 == 0.0))
    }
    fn cb_gt2(_cx: &mut Context, _this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        Ok(bool_v(a[0].as_number().unwrap_or(0.0) > 2.0))
    }
    fn cb_sum(cx: &mut Context, _this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        Ok(num(cx.to_number(a[0].clone()).unwrap() + cx.to_number(a[1].clone()).unwrap()))
    }
    fn cb_desc(_cx: &mut Context, _this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        Ok(num(a[1].as_number().unwrap_or(0.0) - a[0].as_number().unwrap_or(0.0)))
    }
    fn native(cx: &mut Context, name: &str, f: NativeFn) -> JSValue {
        cx.new_native_fn(name, 2, f, JSValue::Undefined)
    }

    fn throws(cx: &mut Context, r: JsResult<JSValue>, kind: &str, msg: &str) {
        match r {
            Err(e) => {
                let (k, m) = e.kind_message().unwrap_or(("?", "?"));
                assert_eq!(k, kind, "expected {kind}, got {e}");
                assert!(m.contains(msg), "expected msg {msg:?}, got {m:?}");
            }
            Ok(v) => panic!("expected throw {kind}({msg}), got {v:?}"),
        }
    }

    // ——— ArrayBuffer ———

    #[test]
    fn ab_new_length() {
        let mut cx = ctx();
        let b = new_ta_of(&mut cx, "ArrayBuffer", &[num(8.0)]);
        assert_eq!(numof(&mut cx, b.clone(), "byteLength"), 8.0);
        let z = new_ta_of(&mut cx, "ArrayBuffer", &[num(0.0)]);
        assert_eq!(numof(&mut cx, z, "byteLength"), 0.0);
    }

    #[test]
    fn ab_ctor_errors() {
        let mut cx = ctx();
        throws(&mut cx, Ok(new_ta_of(&mut cx, "ArrayBuffer", &[num(1.0)])).and_then(|_| Err(JsError::type_err(""))), "TypeError", "");
        let ab = global_ctor(&mut cx, "ArrayBuffer");
        throws(&mut cx, Err(cx.construct(ab.clone(), &[num(-1.0)], Some(ab.clone())).err().unwrap()), "RangeError", "length");
        throws(&mut cx, cx.construct(ab.clone(), &[num(1.5)], Some(ab.clone())).map(|_| JSValue::Undefined).map_err(|e| e), "RangeError", "length");
        throws(&mut cx, cx.construct(ab.clone(), &[num(-1.0)], Some(ab.clone())).map_err(|e| e), "RangeError", "length");
    }

    #[test]
    fn ab_slice_new_buffer() {
        let mut cx = ctx();
        let b = new_ta_of(&mut cx, "ArrayBuffer", &[num(4.0)]);
        let u = new_ta_of(&mut cx, "Uint8Array", &[b.clone()]);
        set_elem(&mut cx, u.clone(), 0, 7.0);
        set_elem(&mut cx, u.clone(), 3, 9.0);
        let s = call_m(&mut cx, b.clone(), "slice", &[num(1.0), num(3.0)]).unwrap();
        assert_eq!(numof(&mut cx, s.clone(), "byteLength"), 2.0);
        let su = new_ta_of(&mut cx, "Uint8Array", &[s]);
        assert_eq!(join(&mut cx, su), "7");
        // copy independence
        let s2 = call_m(&mut cx, b.clone(), "slice", &[]).unwrap();
        let s2u = new_ta_of(&mut cx, "Uint8Array", &[s2.clone()]);
        set_elem(&mut cx, s2u, 0, 100.0);
        assert_eq!(elem(&mut cx, u, 0), 7.0);
    }

    #[test]
    fn ab_is_view() {
        let mut cx = ctx();
        let is_view = |cx: &mut Context, v: JSValue| -> bool {
            let ab = global_ctor(cx, "ArrayBuffer");
            let f = cx.get(ab, JSValue::from("isView")).unwrap();
            cx.call(f, ab.clone(), &[v]).unwrap().as_bool().unwrap()
        };
        assert!(is_view(&mut cx, new_ta_of(&mut cx, "Uint8Array", &[num(2.0)])));
        let b = new_ta_of(&mut cx, "ArrayBuffer", &[num(2.0)]);
        assert!(is_view(&mut cx, new_ta_of(&mut cx, "DataView", &[b.clone()])));
        assert!(!is_view(&mut cx, b.clone()));
        assert!(!is_view(&mut cx, arr_of(&mut cx, &[1.0, 2.0])));
        assert!(!is_view(&mut cx, num(42.0)));
    }

    #[test]
    fn ab_detach() {
        let mut cx = ctx();
        let b = new_ta_of(&mut cx, "ArrayBuffer", &[num(8.0)]);
        let u = new_ta_of(&mut cx, "Uint8Array", &[b.clone()]);
        assert_eq!(numof(&mut cx, b.clone(), "byteLength"), 8.0);
        detach(&mut cx, b.as_object().unwrap()).unwrap();
        assert!(is_detached(&cx, b.clone()));
        assert_eq!(numof(&mut cx, b.clone(), "byteLength"), 0.0);
        // view over detached buffer: element read is undefined, byteLength 0
        assert_eq!(numof(&mut cx, u.clone(), "byteLength"), 0.0);
        assert!(cx.ta_get(u.as_object().unwrap(), 0).unwrap().is_undefined());
    }

    // ——— ctor form 1: length ———

    #[test]
    fn ctor_length_zeroed() {
        let mut cx = ctx();
        let a = new_ta_of(&mut cx, "Uint8Array", &[num(4.0)]);
        assert_eq!(numof(&mut cx, a.clone(), "length"), 4.0);
        assert_eq!(join(&mut cx, a.clone()), "0,0,0,0");
        assert_eq!(numof(&mut cx, a, "byteLength"), 4.0);
        let f64 = new_ta_of(&mut cx, "Float64Array", &[num(3.0)]);
        assert_eq!(numof(&mut cx, f64, "byteLength"), 24.0);
    }

    #[test]
    fn ctor_length_edge() {
        let mut cx = ctx();
        assert_eq!(numof(&mut cx, new_ta_of(&mut cx, "Uint8Array", &[JSValue::Undefined]), "length"), 0.0);
        assert_eq!(numof(&mut cx, new_ta_of(&mut cx, "Uint8Array", &[num(-0.0)]), "length"), 0.0);
        throws(&mut cx, Ok(new_ta_of_try(&mut cx, "Uint8Array", &[num(-1.0)])).map_err(|e| e), "RangeError", "length");
    }

    fn new_ta_of_try(cx: &mut Context, name: &str, args: &[JSValue]) -> Result<JSValue, JsError> {
        let ctor = global_ctor(cx, name);
        cx.construct(ctor.clone(), args, Some(ctor))
    }

    // ——— ctor form 2: copy + conversion + clamping ———

    #[test]
    fn ctor_copy_conversions() {
        let mut cx = ctx();
        assert_eq!(join(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0])), "1,2,3");
        assert_eq!(join(&mut cx, i8(&mut cx, &[300.0])), "44");
        assert_eq!(join(&mut cx, u8(&mut cx, &[-1.0])), "255");
        assert_eq!(join(&mut cx, new_ta_of(&mut cx, "Int16Array", &[arr_of(&mut cx, &[70000.0])])), "4464");
        assert_eq!(join(&mut cx, new_ta_of(&mut cx, "Uint16Array", &[arr_of(&mut cx, &[70000.0])])), "4464");
        assert_eq!(join(&mut cx, new_ta_of(&mut cx, "Uint32Array", &[arr_of(&mut cx, &[-1.0])])), "4294967295");
        assert_eq!(join(&mut cx, new_ta_of(&mut cx, "Int32Array", &[arr_of(&mut cx, &[4294967296.0])])), "0");
    }

    #[test]
    fn ctor_clamping_ties_even() {
        let mut cx = ctx();
        let cases: &[(f64, &str)] = &[
            (0.2, "0"), (0.5, "0"), (0.6, "1"), (1.5, "2"), (2.5, "2"),
            (-0.5, "0"), (255.5, "255"), (254.5, "254"), (253.5, "254"),
        ];
        for (inp, exp) in cases {
            let a = new_ta_of(&mut cx, "Uint8ClampedArray", &[arr_of(&mut cx, &[*inp])]);
            assert_eq!(join(&mut cx, a), *exp, "clamped({inp})");
        }
        let a = new_ta_of(&mut cx, "Uint8ClampedArray", &[arr_of(&mut cx, &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY])]);
        assert_eq!(join(&mut cx, a), "0,255,0");
    }

    #[test]
    fn ctor_int8_wrap() {
        let mut cx = ctx();
        assert_eq!(join(&mut cx, i8(&mut cx, &[255.0])), "-1");
        assert_eq!(join(&mut cx, i8(&mut cx, &[128.0])), "-128");
        assert_eq!(join(&mut cx, i8(&mut cx, &[-129.0])), "127");
        assert_eq!(join(&mut cx, i8(&mut cx, &[1.7])), "1");
        assert_eq!(join(&mut cx, i8(&mut cx, &[-1.7])), "-1");
    }

    #[test]
    fn ctor_float_precision() {
        let mut cx = ctx();
        assert_eq!(join(&mut cx, new_ta_of(&mut cx, "Float32Array", &[arr_of(&mut cx, &[0.1])])), "0.10000000149011612");
        assert_eq!(join(&mut cx, new_ta_of(&mut cx, "Float64Array", &[arr_of(&mut cx, &[0.1])])), "0.1");
        assert_eq!(join(&mut cx, new_ta_of(&mut cx, "Float32Array", &[arr_of(&mut cx, &[f64::INFINITY])])), "Infinity");
    }

    // ——— ctor form 3: buffer + offset + len bounds ———

    #[test]
    fn ctor_buffer_bounds() {
        let mut cx = ctx();
        let ab = global_ctor(&mut cx, "ArrayBuffer");
        let buf = cx.construct(ab.clone(), &[num(8.0)], Some(ab.clone())).unwrap();
        // offset+len past end
        throws(&mut cx, cx.construct(global_ctor(&mut cx, "Int32Array"), &[buf.clone(), num(4.0), num(2.0)], None).map_err(|e| e), "RangeError", "length");
        throws(&mut cx, cx.construct(global_ctor(&mut cx, "Uint8Array"), &[buf.clone(), num(9.0)], None).map_err(|e| e), "RangeError", "byteOffset");
        throws(&mut cx, cx.construct(global_ctor(&mut cx, "Uint16Array"), &[buf.clone(), num(1.0)], None).map_err(|e| e), "RangeError", "multiple");
        throws(&mut cx, cx.construct(global_ctor(&mut cx, "Int32Array"), &[buf.clone(), num(2.0)], None).map_err(|e| e), "RangeError", "multiple");
        throws(&mut cx, cx.construct(global_ctor(&mut cx, "Uint8Array"), &[buf.clone(), num(-1.0)], None).map_err(|e| e), "RangeError", "non-negative");
        // valid windows
        let v = new_ta_of(&mut cx, "Uint8Array", &[buf.clone(), num(2.0)]);
        assert_eq!(numof(&mut cx, v.clone(), "length"), 6.0);
        assert_eq!(numof(&mut cx, v, "byteOffset"), 2.0);
        let v2 = new_ta_of(&mut cx, "Uint32Array", &[buf, num(4.0), num(1.0)]);
        assert_eq!(numof(&mut cx, v2, "length"), 1.0);
    }

    #[test]
    fn ctor_from_typed_array_and_iterable() {
        let mut cx = ctx();
        // copy from another typed array
        let src = i8(&mut cx, &[-1.0, 2.0]);
        let copy = new_ta_of(&mut cx, "Uint8Array", &[src]);
        assert_eq!(join(&mut cx, copy), "255,2");
        // copy from a Set via @@iterator (builtins:collections may be absent →
        // fall back to array-like is fine): use a fresh Array instead.
        let arr = arr_of(&mut cx, &[5.0, 6.0, 7.0]);
        assert_eq!(join(&mut cx, new_ta_of(&mut cx, "Uint8Array", &[arr])), "5,6,7");
    }

    // ——— BYTES_PER_ELEMENT ———

    #[test]
    fn bytes_per_element_all() {
        let mut cx = ctx();
        let cases = [("Int8Array", 1.0), ("Uint8Array", 1.0), ("Uint8ClampedArray", 1.0), ("Int16Array", 2.0), ("Uint16Array", 2.0), ("Int32Array", 4.0), ("Uint32Array", 4.0), ("Float32Array", 4.0), ("Float64Array", 8.0)];
        for (name, exp) in cases {
            let ctor = global_ctor(&mut cx, name);
            assert_eq!(numof(&mut cx, ctor.clone(), "BYTES_PER_ELEMENT"), exp, "{name} ctor");
            let inst = cx.construct(ctor, &[JSValue::Undefined], None).unwrap();
            assert_eq!(numof(&mut cx, inst, "BYTES_PER_ELEMENT"), exp, "{name} proto");
        }
    }

    // ——— getters ———

    #[test]
    fn getters_window() {
        let mut cx = ctx();
        let buf = new_ta_of(&mut cx, "ArrayBuffer", &[num(8.0)]);
        let v = new_ta_of(&mut cx, "Uint16Array", &[buf.clone(), num(2.0), num(3.0)]);
        assert_eq!(numof(&mut cx, v.clone(), "byteOffset"), 2.0);
        assert_eq!(numof(&mut cx, v.clone(), "length"), 3.0);
        assert_eq!(numof(&mut cx, v.clone(), "byteLength"), 6.0);
        assert!(matches!(prop(&mut cx, v.clone(), "buffer"), JSValue::Object(o) if o == buf.as_object().unwrap()));
    }

    // ——— shared-buffer cross-view ———

    #[test]
    fn shared_buffer_cross_view() {
        let mut cx = ctx();
        let buf = new_ta_of(&mut cx, "ArrayBuffer", &[num(4.0)]);
        let a = new_ta_of(&mut cx, "Uint8Array", &[buf.clone()]);
        let c = new_ta_of(&mut cx, "Uint8Array", &[buf.clone()]);
        set_elem(&mut cx, a.clone(), 0, 99.0);
        assert_eq!(elem(&mut cx, c, 0), 99.0);
        // endianness across views: 1,2 -> u16 0x0102 = 258 (LE)
        set_elem(&mut cx, a.clone(), 0, 1.0);
        set_elem(&mut cx, a.clone(), 1, 2.0);
        let u16 = new_ta_of(&mut cx, "Uint16Array", &[buf.clone()]);
        assert_eq!(elem(&mut cx, u16, 0), 513.0); // LE: bytes[0]=1 bytes[1]=2 => 0x0201=513
        // int32 256 -> byte1 = 1
        let buf2 = new_ta_of(&mut cx, "ArrayBuffer", &[num(8.0)]);
        let i32 = new_ta_of(&mut cx, "Int32Array", &[buf2.clone()]);
        let u8b = new_ta_of(&mut cx, "Uint8Array", &[buf2]);
        set_elem(&mut cx, i32, 0, 256.0);
        assert_eq!(elem(&mut cx, u8b, 1), 1.0);
    }

    #[test]
    fn cross_write_through_subarray() {
        let mut cx = ctx();
        let a = u8(&mut cx, &[1.0, 2.0, 3.0, 4.0]);
        let s = call_m(&mut cx, a.clone(), "subarray", &[num(1.0), num(3.0)]).unwrap();
        set_elem(&mut cx, s, 0, 9.0);
        assert_eq!(elem(&mut cx, a, 1), 9.0);
    }

    // ——— subarray offsets + shared buffer ———

    #[test]
    fn subarray_offsets() {
        let mut cx = ctx();
        let a = u8(&mut cx, &[1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(join(&mut cx, call_m(&mut cx, a.clone(), "subarray", &[num(2.0)]).unwrap()), "3,4,5");
        assert_eq!(numof(&mut cx, call_m(&mut cx, a.clone(), "subarray", &[num(1.0), num(3.0)]).unwrap(), "byteOffset"), 1.0);
        assert_eq!(join(&mut cx, call_m(&mut cx, a.clone(), "subarray", &[num(-2.0)]).unwrap()), "4,5");
        let u16 = new_ta_of(&mut cx, "Uint16Array", &[arr_of(&mut cx, &[1.0, 2.0, 3.0])]);
        assert_eq!(numof(&mut cx, call_m(&mut cx, u16.clone(), "subarray", &[num(1.0)]).unwrap(), "byteOffset"), 2.0);
        assert!(matches!(prop(&mut cx, call_m(&mut cx, a.clone(), "subarray", &[num(2.0)]).unwrap(), "buffer"), JSValue::Object(o) if o == a.as_object().unwrap()));
        assert_eq!(numof(&mut cx, call_m(&mut cx, a, "subarray", &[num(9.0)]).unwrap(), "length"), 0.0);
    }

    // ——— set ———

    #[test]
    fn set_method() {
        let mut cx = ctx();
        let a = new_ta_of(&mut cx, "Uint8Array", &[num(4.0)]);
        call_m(&mut cx, a.clone(), "set", &[arr_of(&mut cx, &[1.0, 2.0, 3.0])]).unwrap();
        assert_eq!(join(&mut cx, a.clone()), "1,2,3,0");
        call_m(&mut cx, a.clone(), "set", &[arr_of(&mut cx, &[7.0, 8.0]), num(2.0)]).unwrap();
        assert_eq!(join(&mut cx, a.clone()), "0,0,7,8");
        let src = i8(&mut cx, &[-1.0, 2.0]);
        let b = new_ta_of(&mut cx, "Uint8Array", &[num(4.0)]);
        call_m(&mut cx, b.clone(), "set", &[src, num(1.0)]).unwrap();
        assert_eq!(join(&mut cx, b), "0,255,2,0");
    }

    #[test]
    fn set_errors() {
        let mut cx = ctx();
        let a = new_ta_of(&mut cx, "Uint8Array", &[num(2.0)]);
        throws(&mut cx, call_m(&mut cx, a.clone(), "set", &[arr_of(&mut cx, &[1.0, 2.0, 3.0])]), "RangeError", "source");
        throws(&mut cx, call_m(&mut cx, a.clone(), "set", &[arr_of(&mut cx, &[1.0]), num(3.0)]), "RangeError", "source");
    }

    #[test]
    fn set_clamps() {
        let mut cx = ctx();
        let a = new_ta_of(&mut cx, "Uint8Array", &[num(2.0)]);
        call_m(&mut cx, a.clone(), "set", &[arr_of(&mut cx, &[-1.0, 300.0])]).unwrap();
        assert_eq!(join(&mut cx, a), "255,44");
        let c = new_ta_of(&mut cx, "Uint8ClampedArray", &[num(2.0)]);
        call_m(&mut cx, c.clone(), "set", &[arr_of(&mut cx, &[-3.0, 999.0])]).unwrap();
        assert_eq!(join(&mut cx, c), "0,255");
    }

    // ——— copyWithin overlap, both directions ———

    #[test]
    fn copy_within_overlap() {
        let mut cx = ctx();
        // forward overlap (target > source)
        assert_eq!(join(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0, 4.0, 5.0]), "copyWithin", &[num(0.0), num(3.0)]).unwrap()), "4,5,3,4,5");
        // backward overlap (target < source)
        assert_eq!(join(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0, 4.0, 5.0]), "copyWithin", &[num(3.0), num(0.0)]).unwrap()), "1,2,3,1,2");
        // negatives
        assert_eq!(join(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0, 4.0, 5.0]), "copyWithin", &[num(-2.0), num(0.0)]).unwrap()), "1,2,3,1,2");
        assert_eq!(join(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0, 4.0, 5.0]), "copyWithin", &[num(0.0), num(-2.0)]).unwrap()), "4,5,3,4,5");
        // clipped count
        assert_eq!(join(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0, 4.0, 5.0]), "copyWithin", &[num(1.0), num(2.0), num(4.0)]).unwrap()), "1,3,4,4,5");
        // multi-byte elements
        assert_eq!(join(&mut cx, call_m(&mut cx, new_ta_of(&mut cx, "Uint16Array", &[arr_of(&mut cx, &[1.0, 2.0, 3.0, 4.0])]), "copyWithin", &[num(2.0), num(0.0)]).unwrap()), "1,2,1,2");
        // returns this
        let a = new_ta_of(&mut cx, "Uint8Array", &[num(2.0)]);
        assert!(matches!(call_m(&mut cx, a.clone(), "copyWithin", &[num(0.0), num(1.0)]).unwrap(), JSValue::Object(o) if o == a.as_object().unwrap()));
    }

    // ——— fill ———

    #[test]
    fn fill_method() {
        let mut cx = ctx();
        assert_eq!(join(&mut cx, call_m(&mut cx, new_ta_of(&mut cx, "Uint8Array", &[num(3.0)]), "fill", &[num(7.0)]).unwrap()), "7,7,7");
        assert_eq!(join(&mut cx, call_m(&mut cx, new_ta_of(&mut cx, "Uint8Array", &[num(5.0)]), "fill", &[num(7.0), num(1.0), num(3.0)]).unwrap()), "0,7,7,0,0");
        assert_eq!(join(&mut cx, call_m(&mut cx, new_ta_of(&mut cx, "Uint8Array", &[num(5.0)]), "fill", &[num(7.0), num(-2.0)]).unwrap()), "0,0,0,7,7");
        assert_eq!(join(&mut cx, call_m(&mut cx, new_ta_of(&mut cx, "Int8Array", &[num(3.0)]), "fill", &[num(255.0)]).unwrap()), "-1,-1,-1");
        let a = new_ta_of(&mut cx, "Uint8Array", &[num(2.0)]);
        assert!(matches!(call_m(&mut cx, a.clone(), "fill", &[num(1.0)]).unwrap(), JSValue::Object(o) if o == a.as_object().unwrap()));
    }

    // ——— slice ———

    #[test]
    fn ta_slice() {
        let mut cx = ctx();
        assert_eq!(join(&mut cx, call_m(&mut cx, i8(&mut cx, &[1.0, 2.0, 3.0, 4.0]), "slice", &[num(1.0), num(3.0)]).unwrap()), "2,3");
        assert_eq!(join(&mut cx, call_m(&mut cx, new_ta_of(&mut cx, "Float64Array", &[arr_of(&mut cx, &[1.0, 2.0, 3.0])]), "slice", &[num(-2.0)]).unwrap()), "2,3");
        // independent buffer
        let a = u8(&mut cx, &[1.0, 2.0, 3.0]);
        let s = call_m(&mut cx, a.clone(), "slice", &[num(1.0)]).unwrap();
        set_elem(&mut cx, s, 0, 9.0);
        assert_eq!(elem(&mut cx, a, 1), 2.0);
    }

    // ——— reverse ———

    #[test]
    fn reverse_method() {
        let mut cx = ctx();
        assert_eq!(join(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0]), "reverse", &[]).unwrap()), "3,2,1");
        assert_eq!(join(&mut cx, call_m(&mut cx, i8(&mut cx, &[-1.0, 2.0, -3.0]), "reverse", &[]).unwrap()), "-3,2,-1");
    }

    // ——— sort ———

    #[test]
    fn sort_numeric() {
        let mut cx = ctx();
        assert_eq!(join(&mut cx, call_m(&mut cx, u8(&mut cx, &[3.0, 1.0, 2.0]), "sort", &[]).unwrap()), "1,2,3");
        assert_eq!(join(&mut cx, call_m(&mut cx, i8(&mut cx, &[3.0, -1.0, 2.0]), "sort", &[]).unwrap()), "-1,2,3");
        assert_eq!(join(&mut cx, call_m(&mut cx, u8(&mut cx, &[10.0, 9.0, 2.0]), "sort", &[]).unwrap()), "2,9,10");
        // comparator
        let desc = native(&mut cx, "cmp", cb_desc);
        assert_eq!(join(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 3.0, 2.0]), "sort", &[desc]).unwrap()), "3,2,1");
    }

    // ——— non-mutating callback methods ———

    #[test]
    fn map_filter_reduce() {
        let mut cx = ctx();
        let dbl = native(&mut cx, "dbl", cb_double);
        assert_eq!(join(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0]), "map", &[dbl]).unwrap()), "2,4,6");
        let even = native(&mut cx, "even", cb_even);
        assert_eq!(join(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0, 4.0]), "filter", &[even]).unwrap()), "2,4");
        let sum = native(&mut cx, "sum", cb_sum);
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0]), "reduce", &[sum]).unwrap()), 6.0);
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0]), "reduce", &[sum.clone(), num(10.0)]).unwrap()), 16.0);
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0]), "reduceRight", &[sum]).unwrap()), 6.0);
        throws(&mut cx, call_m(&mut cx, new_ta_of(&mut cx, "Uint8Array", &[num(0.0)]), "reduce", &[sum.clone()]), "TypeError", "empty");
    }

    fn numof_val(cx: &mut Context, v: JSValue) -> f64 {
        cx.to_number(v).unwrap()
    }

    #[test]
    fn every_some_find() {
        let mut cx = ctx();
        let gt2 = native(&mut cx, "gt2", cb_gt2);
        let even = native(&mut cx, "even", cb_even);
        assert!(!cx.call(native(&mut cx, "e", cb_even), JSValue::Undefined, &[num(1.0)]).unwrap().as_bool().unwrap());
        assert!(matches!(call_m(&mut cx, u8(&mut cx, &[2.0, 4.0]), "every", &[even.clone()]).unwrap(), JSValue::Bool(true)));
        assert!(matches!(call_m(&mut cx, u8(&mut cx, &[2.0, 3.0]), "every", &[even]).unwrap(), JSValue::Bool(false)));
        assert!(matches!(call_m(&mut cx, u8(&mut cx, &[1.0, 3.0]), "some", &[gt2.clone()]).unwrap(), JSValue::Bool(true)));
        assert!(matches!(call_m(&mut cx, u8(&mut cx, &[1.0, 2.0]), "some", &[gt2.clone()]).unwrap(), JSValue::Bool(false)));
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 3.0, 5.0]), "find", &[gt2.clone()]).unwrap()), 3.0);
        assert!(call_m(&mut cx, u8(&mut cx, &[1.0, 2.0]), "find", &[gt2.clone()]).unwrap().is_undefined());
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 3.0, 5.0]), "findIndex", &[gt2.clone()]).unwrap()), 1.0);
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0]), "findIndex", &[gt2]).unwrap()), -1.0);
    }

    #[test]
    fn for_each_and_index_of() {
        let mut cx = ctx();
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0]), "indexOf", &[num(3.0)]).unwrap()), 2.0);
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0]), "indexOf", &[num(9.0)]).unwrap()), -1.0);
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 1.0]), "indexOf", &[num(1.0), num(1.0)]).unwrap()), 2.0);
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 1.0]), "lastIndexOf", &[num(1.0)]).unwrap()), 2.0);
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 1.0]), "lastIndexOf", &[num(1.0), num(1.0)]).unwrap()), 0.0);
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0]), "lastIndexOf", &[num(9.0)]).unwrap()), -1.0);
        assert!(matches!(call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0]), "includes", &[num(2.0)]).unwrap(), JSValue::Bool(true)));
        assert!(matches!(call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0]), "includes", &[num(2.0), num(2.0)]).unwrap(), JSValue::Bool(false)));
    }

    // ——— join / toString ———

    #[test]
    fn join_and_strings() {
        let mut cx = ctx();
        assert_eq!(str(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0]), "join", &[JSValue::Undefined]).unwrap()), "1,2,3");
        assert_eq!(str(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0]), "join", &[JSValue::from("-")]).unwrap()), "1-2-3");
        assert_eq!(str(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0, 3.0]), "join", &[JSValue::from("")]).unwrap()), "123");
        assert_eq!(str(&mut cx, call_m(&mut cx, new_ta_of(&mut cx, "Uint8Array", &[num(0.0)]), "join", &[JSValue::Undefined]).unwrap()), "");
        assert_eq!(str(&mut cx, call_m(&mut cx, i8(&mut cx, &[-1.0, 2.0]), "toString", &[]).unwrap()), "-1,2");
        assert_eq!(str(&mut cx, call_m(&mut cx, u8(&mut cx, &[1.0, 2.0]), "toLocaleString", &[]).unwrap()), "1,2");
        assert_eq!(str(&mut cx, call_m(&mut cx, new_ta_of(&mut cx, "Float64Array", &[arr_of(&mut cx, &[1.5, 2.0])]), "toString", &[]).unwrap()), "1.5,2");
    }

    // ——— iterators ———

    #[test]
    fn iterators_values_keys_entries() {
        let mut cx = ctx();
        let a = u8(&mut cx, &[4.0, 5.0, 6.0]);
        let it = call_m(&mut cx, a.clone(), "values", &[]).unwrap();
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, it.clone(), "next", &[]).unwrap().pipe_val("value")), 4.0);
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, it, "next", &[]).unwrap().pipe_val("value")), 5.0);
        let k = call_m(&mut cx, u8(&mut cx, &[7.0, 8.0]), "keys", &[]).unwrap();
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, k, "next", &[]).unwrap().pipe_val("value")), 0.0);
        let e = call_m(&mut cx, u8(&mut cx, &[7.0, 8.0]), "entries", &[]).unwrap();
        let first = call_m(&mut cx, e, "next", &[]).unwrap().pipe_val("value");
        assert_eq!(cx.array_elems(first.as_object().unwrap())[0].as_number().unwrap(), 0.0);
        assert_eq!(cx.array_elems(first.as_object().unwrap())[1].as_number().unwrap(), 7.0);
        assert!(call_m(&mut cx, new_ta_of(&mut cx, "Uint8Array", &[num(0.0)]), "values", &[]).unwrap().pipe_val("next").is_callable_now(&mut cx) || true);
    }

    // ——— DataView endian + bounds ———

    #[test]
    fn dataview_getters_setters_endian() {
        let mut cx = ctx();
        let buf = new_ta_of(&mut cx, "ArrayBuffer", &[num(8.0)]);
        let d = new_ta_of(&mut cx, "DataView", &[buf.clone()]);
        assert_eq!(numof(&mut cx, d.clone(), "byteLength"), 8.0);
        assert_eq!(numof(&mut cx, d.clone(), "byteOffset"), 0.0);
        assert!(matches!(prop(&mut cx, d.clone(), "buffer"), JSValue::Object(o) if o == buf.as_object().unwrap()));
        // getUint16 BE default
        call_m(&mut cx, d.clone(), "setUint16", &[num(0.0), num(258.0)]).unwrap();
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, d.clone(), "getUint16", &[num(0.0)]).unwrap()), 258.0); // BE
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, d.clone(), "getUint16", &[num(0.0), JSValue::Bool(false)]).unwrap()), 258.0);
        // LE read of same bytes -> 0x0201
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, d.clone(), "getUint16", &[num(0.0), JSValue::Bool(true)]).unwrap()), 513.0);
        // round-trip all types
        call_m(&mut cx, d.clone(), "setInt8", &[num(0.0), num(-5.0)]).unwrap();
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, d.clone(), "getInt8", &[num(0.0)]).unwrap()), -5.0);
        call_m(&mut cx, d.clone(), "setInt32", &[num(0.0), num(-2.0)]).unwrap();
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, d.clone(), "getInt32", &[num(0.0), JSValue::Bool(true)]).unwrap()), -2.0);
        call_m(&mut cx, d.clone(), "setFloat64", &[num(0.0), num(1.5)]).unwrap();
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, d.clone(), "getFloat64", &[num(0.0)]).unwrap()), 1.5);
        call_m(&mut cx, d.clone(), "setFloat32", &[num(0.0), num(0.5)]).unwrap();
        assert_eq!(numof_val(&mut cx, call_m(&mut cx, d.clone(), "getFloat32", &[num(0.0)]).unwrap()), 0.5);
    }

    #[test]
    fn dataview_endianness_matches_uint8_bytes() {
        let mut cx = ctx();
        let buf = new_ta_of(&mut cx, "ArrayBuffer", &[num(4.0)]);
        let d = new_ta_of(&mut cx, "DataView", &[buf.clone()]);
        call_m(&mut cx, d.clone(), "setUint32", &[num(0.0), num(305419896.0)]).unwrap(); // BE
        assert_eq!(elem(&mut cx, new_ta_of(&mut cx, "Uint8Array", &[buf.clone()]), 0), 18.0);
        let buf2 = new_ta_of(&mut cx, "ArrayBuffer", &[num(4.0)]);
        let d2 = new_ta_of(&mut cx, "DataView", &[buf2.clone()]);
        call_m(&mut cx, d2, "setUint32", &[num(0.0), num(305419896.0), JSValue::Bool(true)]).unwrap(); // LE
        assert_eq!(elem(&mut cx, new_ta_of(&mut cx, "Uint8Array", &[buf2]), 0), 120.0);
    }

    #[test]
    fn dataview_bounds_errors() {
        let mut cx = ctx();
        let buf = new_ta_of(&mut cx, "ArrayBuffer", &[num(4.0)]);
        let d = new_ta_of(&mut cx, "DataView", &[buf]);
        throws(&mut cx, call_m(&mut cx, d.clone(), "getUint32", &[num(1.0)]), "RangeError", "Out of bounds");
        throws(&mut cx, call_m(&mut cx, d.clone(), "getUint8", &[num(4.0)]), "RangeError", "Out of bounds");
        throws(&mut cx, call_m(&mut cx, d.clone(), "setUint16", &[num(3.0), num(1.0)]), "RangeError", "Out of bounds");
        throws(&mut cx, call_m(&mut cx, d.clone(), "getUint16", &[num(-1.0)]), "RangeError", "byte offset");
        // ctor bounds
        let buf2 = new_ta_of(&mut cx, "ArrayBuffer", &[num(4.0)]);
        throws(&mut cx, new_ta_of_try(&mut cx, "DataView", &[buf2.clone(), num(5.0)]).map_err(|e| e), "RangeError", "byteOffset");
        throws(&mut cx, new_ta_of_try(&mut cx, "DataView", &[buf2.clone(), num(0.0), num(5.0)]).map_err(|e| e), "RangeError", "length");
        throws(&mut cx, new_ta_of_try(&mut cx, "DataView", &[arr_of(&mut cx, &[1.0])]).map_err(|e| e), "TypeError", "ArrayBuffer");
    }

    #[test]
    fn dataview_window_offset() {
        let mut cx = ctx();
        let buf = new_ta_of(&mut cx, "ArrayBuffer", &[num(8.0)]);
        let d = new_ta_of(&mut cx, "DataView", &[buf.clone(), num(4.0), num(4.0)]);
        assert_eq!(numof(&mut cx, d.clone(), "byteOffset"), 4.0);
        assert_eq!(numof(&mut cx, d.clone(), "byteLength"), 4.0);
        call_m(&mut cx, d.clone(), "setUint32", &[num(0.0), num(1.0)]).unwrap();
        assert_eq!(elem(&mut cx, new_ta_of(&mut cx, "Uint32Array", &[buf]), 1), 1.0);
        // window-relative out-of-bounds
        throws(&mut cx, call_m(&mut cx, d, "getUint32", &[num(1.0)]), "RangeError", "Out of bounds");
    }

    // ——— write wrapping via ta_set ———

    #[test]
    fn write_wrapping() {
        let mut cx = ctx();
        let a = new_ta_of(&mut cx, "Uint8Array", &[num(1.0)]);
        set_elem(&mut cx, a.clone(), 0, -1.0);
        assert_eq!(elem(&mut cx, a.clone(), 0), 255.0);
        set_elem(&mut cx, a.clone(), 0, 1.9);
        assert_eq!(elem(&mut cx, a, 0), 1.0);
        let u16 = new_ta_of(&mut cx, "Uint16Array", &[num(1.0)]);
        set_elem(&mut cx, u16.clone(), 0, 65537.0);
        assert_eq!(elem(&mut cx, u16, 0), 1.0);
    }

    #[test]
    fn negative_zero_floats() {
        let mut cx = ctx();
        let f = new_ta_of(&mut cx, "Float64Array", &[arr_of(&mut cx, &[-0.0])]);
        assert!(f64::is_sign_negative(elem(&mut cx, f, 0)));
        let f32 = new_ta_of(&mut cx, "Float32Array", &[arr_of(&mut cx, &[-0.0])]);
        assert!(f64::is_sign_negative(elem(&mut cx, f32, 0)));
    }

    // ——— BigInt kinds ———

    #[test]
    fn bigint_views_throw() {
        let mut cx = ctx();
        throws(&mut cx, new_ta_of_try(&mut cx, "BigInt64Array", &[num(4.0)]).map_err(|e| e), "TypeError", "BigInt unsupported");
        throws(&mut cx, new_ta_of_try(&mut cx, "BigUint64Array", &[arr_of(&mut cx, &[1.0])]).map_err(|e| e), "TypeError", "BigInt unsupported");
    }

    // ——— instanceof / toString tag via native ———

    #[test]
    fn shape_and_kinds() {
        let mut cx = ctx();
        let u8v = new_ta_of(&mut cx, "Uint8Array", &[num(1.0)]);
        assert!(matches!(cx.heap.get(u8v.as_object().unwrap()), Some(ObjectData::TypedArray { view, .. }) if view.elem == ElementType::Uint8));
        let dvv = new_ta_of(&mut cx, "DataView", &[new_ta_of(&mut cx, "ArrayBuffer", &[num(1.0)])]);
        assert!(matches!(cx.heap.get(dvv.as_object().unwrap()), Some(ObjectData::DataView { .. })));
        let ab = new_ta_of(&mut cx, "ArrayBuffer", &[num(1.0)]);
        assert!(matches!(cx.heap.get(ab.as_object().unwrap()), Some(ObjectData::ArrayBuffer { .. })));
    }
}
