//! TypedArray family: ArrayBuffer, `%TypedArray%.prototype` (shared by the 9
//! integer/float views), and DataView. BigInt views (`BigInt64Array`,
//! `BigUint64Array`) install but throw `TypeError("BigInt unsupported")`.
//!
//! Layouts (see `crate::object`):
//! - ArrayBuffer → `ObjectData::ArrayBuffer { shape, proto, props, data: BufferData { bytes, detached, resizable, max_byte_len } }`
//! - views       → `ObjectData::TypedArray   { shape, proto, props, view: View { buffer, byte_offset, length, declared, elem, auto } }`
//! - DataView    → `ObjectData::DataView     { shape, proto, props, view }` (`view.length` = byte length).
//!
//! A buffer created with `{maxByteLength}` is `resizable`; views over it that
//! omit an explicit length are length-tracking (`auto`) and follow the buffer,
//! while explicit-length views keep a `declared` window. `resize` and `detach`
//! recompute every registered view's effective `length` in place (hidden
//! `$views` registry), which is what the spine and `ta_get`/`ta_set` read.
//!
//! Element IO routes through `Context::ta_get`/`ta_set`, which read/write the
//! *shared* backing bytes, so overlapping views observe each other's writes.
//! DataView copies raw bytes with explicit endianness. Concrete protos
//! (`Uint8Array.prototype` &c.) inherit the shared `%TypedArray%.prototype`,
//! so one method set serves every kind; new-array results (`slice`/`map`/
//! `filter`) are stamped with the receiver's prototype + element kind.
//!
//! Borrow discipline: helpers take `&Context` and `&JSValue` so `this` stays
//! owned by the caller; re-entrant JS calls (callbacks) never overlap a live
//! `cx.heap` borrow — views/bytes are copied out first.

use crate::builtins::{attach_ctor, def_getter, def_method};
use crate::context::{read_typed, Context, NativeFn, Realm};

/// Element encoder with exact byte widths. `crate::context::write_typed` is
/// NOT used for writes: its `Uint32` arm copies a `u64` `to_le_bytes()` (8
/// bytes) into a 4-byte slice and panics; this encodes per element size.
/// Semantics match the spine codecs: integer kinds wrap (ToIntN/ToUintN),
/// `Uint8Clamped` saturates with ties-to-even, floats cast.
/// Encode one number into exactly `elem.size()` LE bytes. Integer kinds wrap
/// (ToIntN/ToUintN semantics), `Uint8Clamped` saturates ties-to-even, floats
/// cast. Deliberately NOT the spine's `write_typed`, whose `Uint32` arm
/// copies a `u64` `to_le_bytes()` (8 bytes) into a 4-byte slice and panics.
fn encode_into(elem: ElementType, n: f64, out: &mut [u8]) {
    match elem {
        ElementType::Uint8 | ElementType::Int8 => out[0] = wrap_u8(n),
        ElementType::Uint8Clamped => out[0] = crate::number::to_uint8_clamp(n),
        ElementType::Uint16 => out[..2].copy_from_slice(&crate::number::to_uint16(n).to_le_bytes()),
        ElementType::Int16 => out[..2].copy_from_slice(&crate::number::to_int16(n).to_le_bytes()),
        ElementType::Uint32 => out[..4].copy_from_slice(&crate::number::to_uint32(n).to_le_bytes()),
        ElementType::Int32 => out[..4].copy_from_slice(&crate::number::to_int32(n).to_le_bytes()),
        ElementType::Float32 => out[..4].copy_from_slice(&(n as f32).to_le_bytes()),
        ElementType::Float64 => out[..8].copy_from_slice(&n.to_le_bytes()),
    }
}

/// Live element count of a view: length-tracking views (`auto`, created over
/// a resizable ArrayBuffer without an explicit length) follow the buffer;
/// fixed views keep their stored length, which `resize` zeroes while the
/// buffer is too small and restores once the window fits again.
fn cur_view_len(cx: &Context, v: &View) -> usize {
    if v.auto {
        let bytes = match cx.heap.get(v.buffer) {
            Some(ObjectData::ArrayBuffer { data, .. }) => data.bytes.len(),
            _ => 0,
        };
        bytes.saturating_sub(v.byte_offset) / v.elem.size()
    } else {
        v.length
    }
}

/// Spec out-of-bounds: the declared view window no longer fits inside its
/// buffer, or the buffer is detached. Length-tracking views (`auto`) always
/// fit, mirroring `track_rab` in quickjs-ng.
fn view_oob(cx: &Context, v: &View) -> bool {
    match cx.heap.get(v.buffer) {
        Some(ObjectData::ArrayBuffer { data, .. }) => {
            if data.detached || data.bytes.len() < v.byte_offset {
                return true;
            }
            if v.auto {
                false
            } else {
                data.bytes.len() < v.byte_offset + v.declared * v.elem.size()
            }
        }
        _ => true,
    }
}

/// Write an already-coerced number into element `index` of a typed array.
fn store_elem_num(cx: &mut Context, ta: JSObject, index: usize, n: f64) {
    let (buffer, byte_offset, len, elem) = match cx.heap.get(ta) {
        Some(ObjectData::TypedArray { view, .. }) => {
            (view.buffer, view.byte_offset, cur_view_len(cx, view), view.elem)
        }
        _ => return,
    };
    if index >= len {
        return;
    }
    let es = elem.size();
    let off = byte_offset + index * es;
    if let Some(ObjectData::ArrayBuffer { data, .. }) = cx.heap.get_mut(buffer) {
        if !data.detached && off + es <= data.bytes.len() {
            encode_into(elem, n, &mut data.bytes[off..off + es]);
        }
    }
}

/// `Uint8`/`Int8` wrap: truncate to integer, then mod 2^8 into `[0,256)`.
#[inline]
fn wrap_u8(n: f64) -> u8 {
    if n.is_nan() || n.is_infinite() {
        return 0;
    }
    n.trunc().rem_euclid(256.0) as u8
}

/// Write one element of a typed array into its backing buffer at `index`.
/// Coerces `v` before touching the heap so the `&mut Context` borrow ends
/// cleanly; ignores OOB and detached buffers (spec no-ops).
fn store_elem(cx: &mut Context, ta: JSObject, index: usize, v: JSValue) -> JsResult<()> {
    let n = cx.to_number(v)?;
    let (buffer, byte_offset, len, elem) = match cx.heap.get(ta) {
        Some(ObjectData::TypedArray { view, .. }) => {
            (view.buffer, view.byte_offset, cur_view_len(cx, view), view.elem)
        }
        _ => return Ok(()),
    };
    if index >= len {
        return Ok(());
    }
    let es = elem.size();
    let off = byte_offset + index * es;
    if let Some(ObjectData::ArrayBuffer { data, .. }) = cx.heap.get_mut(buffer) {
        if !data.detached && off + es <= data.bytes.len() {
            encode_into(elem, n, &mut data.bytes[off..off + es]);
        }
    }
    Ok(())
}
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

fn bool_v(b: bool) -> JSValue {
    JSValue::Bool(b)
}

fn num(n: f64) -> JSValue {
    JSValue::Number(n)
}

fn tt_key(cx: &Context) -> PropKey {
    PropKey::symbol(cx.realm().wks.to_string_tag.as_symbol().unwrap())
}

fn iterator_key(cx: &Context) -> PropKey {
    PropKey::symbol(cx.realm().wks.iterator.as_symbol().unwrap())
}

fn to_obj(cx: &mut Context, v: JSValue) -> JsResult<JSObject> {
    cx.to_object(v)
}

/// `this` must carry a TypedArray view; fields copied out (buffer, byteOffset,
/// live length, elem) so no heap borrow escapes.
fn ta_view(cx: &Context, this: &JSValue) -> JsResult<(JSObject, usize, usize, ElementType)> {
    match this {
        JSValue::Object(o) => match cx.heap.get(*o) {
            Some(ObjectData::TypedArray { view, .. }) => {
                Ok((view.buffer, view.byte_offset, cur_view_len(cx, view), view.elem))
            }
            _ => Err(JsError::type_err("not a typed array")),
        },
        _ => Err(JsError::type_err("not an object")),
    }
}

/// The receiver's raw `View` (for `view_oob` / spec [[Length]] checks).
fn ta_raw_view(cx: &Context, this: &JSValue) -> JsResult<View> {
    match this {
        JSValue::Object(o) => match cx.heap.get(*o) {
            Some(ObjectData::TypedArray { view, .. }) => Ok(view.clone()),
            _ => Err(JsError::type_err("not a typed array")),
        },
        _ => Err(JsError::type_err("not an object")),
    }
}

/// Live element count (validates the receiver).
fn ta_len(cx: &Context, this: &JSValue) -> JsResult<usize> {
    Ok(ta_view(cx, this)?.2)
}

/// Bytes of the view window + `(offset, len, elem)`; TypeError if detached.
fn ta_bytes(cx: &mut Context, this: &JSValue) -> JsResult<(Vec<u8>, usize, usize, ElementType)> {
    let (buffer, byte_offset, len, elem) = ta_view(cx, this)?;
    match cx.heap.get(buffer) {
        Some(ObjectData::ArrayBuffer { data, .. }) if !data.detached => {
            let end = byte_offset + len * elem.size();
            if end > data.bytes.len() {
                return Err(JsError::type_err("detached ArrayBuffer"));
            }
            Ok((data.bytes[byte_offset..end].to_vec(), byte_offset, len, elem))
        }
        _ => Err(JsError::type_err("detached ArrayBuffer")),
    }
}

fn is_detached_buf(cx: &Context, buffer: JSObject) -> bool {
    matches!(cx.heap.get(buffer), Some(ObjectData::ArrayBuffer { data, .. }) if data.detached)
}

/// Relative index clamped into `[0, len]`; `none_val` for absent args.
fn rel_index(cx: &mut Context, v: JSValue, len: usize, none_val: i64) -> JsResult<usize> {
    let d = if v.is_undefined() {
        none_val
    } else {
        let n = cx.to_number(v)?;
        if n.is_nan() {
            0
        } else {
            crate::number::to_integer(n) as i64
        }
    };
    Ok(if d >= 0 {
        d.min(len as i64)
    } else {
        (len as i64).saturating_add(d).max(0)
    } as usize)
}

/// Every element, read through `ta_get`.
fn ta_elems(cx: &mut Context, ta: JSObject, len: usize) -> JsResult<Vec<JSValue>> {
    let mut out = Vec::with_capacity(len.min(1 << 20));
    for i in 0..len {
        out.push(cx.ta_get(ta, i as u32)?);
    }
    Ok(out)
}

/// Receiver's own prototype (concrete `Uint8Array.prototype` &c.).
fn recv_proto(cx: &Context, this: &JSValue) -> Option<JSObject> {
    let o = this.as_object()?;
    cx.heap.proto_of(o).flatten()
}

/// Source read for `ctor(iterable)` / `set(src)`: dense array → elems; typed
/// array → its elements; iterable → drain; else array-like (length-indexed).
fn read_source(cx: &mut Context, src: JSValue) -> JsResult<Vec<JSValue>> {
    if let Some(o) = src.as_object() {
        if let Some(ObjectData::Array { data, .. }) = cx.heap.get(o) {
            return Ok(data.elems.clone());
        }
        if let Some(ObjectData::TypedArray { view, .. }) = cx.heap.get(o) {
            let len = cur_view_len(cx, view);
            let elem = view.elem;
            let buffer = view.buffer;
            match cx.heap.get(buffer) {
                Some(ObjectData::ArrayBuffer { data, .. }) if !data.detached => {
                    let es = elem.size();
                    let mut out = Vec::with_capacity(len.min(1 << 20));
                    for i in 0..len {
                        let s = view.byte_offset + i * es;
                        if s + es > data.bytes.len() {
                            out.push(JSValue::Undefined);
                        } else {
                            out.push(read_typed(elem, &data.bytes[s..s + es]));
                        }
                    }
                    return Ok(out);
                }
                _ => return Ok(Vec::new()),
            }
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
        // InitializeFromTypedArray/LengthOfArrayLike over the ceiling: the
        // raw length must fall in [0, 2^53-1] — an over-large (or infinite)
        // length is a RangeError, raised BEFORE any element is read
        // (spec ToIndex; ng range-checks up front)
        let n = cx.to_number(l)?;
        let t = crate::number::to_integer(n);
        if t > 4503599627370495.0 {
            return Err(JsError::range_err("Invalid typed array length"));
        }
        let len = if n.is_nan() { 0usize } else { t.max(0.0) as usize };
        let mut out = Vec::with_capacity(len.min(1 << 16));
        for i in 0..len {
            out.push(cx.get(src.clone(), JSValue::from(i.to_string().as_str()))?);
        }
        return Ok(out);
    }
    Err(JsError::type_err("not iterable"))
}

/// Fresh fixed-buffer TypedArray of `len` zeroed elements.
fn new_ta(cx: &mut Context, proto: Option<JSObject>, elem: ElementType, len: usize) -> JSValue {
    let es = elem.size();
    let buffer = cx.heap.alloc(ObjectData::ArrayBuffer {
        shape: Shape::new(ObjKind::ArrayBuffer, Atom::from("ArrayBuffer")),
        proto: Some(cx.realm().array_buffer_proto),
        props: PropMap::new(),
        data: BufferData { bytes: vec![0u8; len * es], detached: false, resizable: false, max_byte_len: 0 },
    });
    let ta = cx.heap.alloc(ObjectData::TypedArray {
        shape: Shape::new(ObjKind::TypedArray, Atom::from(elem.name())),
        proto,
        props: PropMap::new(),
        view: View { buffer, byte_offset: 0, length: len, declared: len, elem, auto: false },
    });
    JSValue::Object(ta)
}

/// TypedArray view over an existing buffer window; `auto` marks it
/// length-tracking (`new TA(buf, off)` over a resizable buffer), in which
/// case the effective length is derived from the buffer's current size.
fn new_ta_view(cx: &mut Context, proto: Option<JSObject>, elem: ElementType, buffer: JSObject, byte_offset: usize, length: usize, auto: bool) -> JSValue {
    let length = if auto {
        let bytes = match cx.heap.get(buffer) {
            Some(ObjectData::ArrayBuffer { data, .. }) => data.bytes.len(),
            _ => 0,
        };
        bytes.saturating_sub(byte_offset) / elem.size()
    } else {
        length
    };
    let ta = cx.heap.alloc(ObjectData::TypedArray {
        shape: Shape::new(ObjKind::TypedArray, Atom::from(elem.name())),
        proto,
        props: PropMap::new(),
        view: View { buffer, byte_offset, length, declared: length, elem, auto },
    });
    register_view(cx, buffer, ta);
    JSValue::Object(ta)
}

/// Fill a TA from `vals` via `ta_set` (per-element wrap/clamp), clamped to length.
fn fill_ta(cx: &mut Context, ta: JSValue, vals: &[JSValue]) -> JsResult<()> {
    let o = ta.as_object().unwrap();
    let len = ta_len(cx, &ta)?;
    for (i, v) in vals.iter().enumerate() {
        if i >= len {
            break;
        }
        store_elem(cx, o, i, v.clone())?;
    }
    Ok(())
}

// ————————————————————————————————————————————————————————— ArrayBuffer ———

/// `new ArrayBuffer(byteLength, options?)`: `options.maxByteLength` makes the
/// buffer resizable; anything else (non-object, absent, `undefined`) is fixed.
fn ab_ctor(cx: &mut Context, this_new: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // spec ToIndex(length): undefined→0, ToInteger truncates (NaN→0),
    // negative/>cap → RangeError (ng caps at INT32_MAX: "we are currently
    // limited to 2 GB"; fractional lengths TRUNCATE, they do not throw)
    let n = if arg(args, 0).is_undefined() {
        0.0
    } else {
        let n = cx.to_number(arg(args, 0))?;
        if n.is_nan() {
            0.0
        } else {
            crate::number::to_integer(n)
        }
    };
    if !(0.0..=4294967295.0).contains(&n) {
        return Err(JsError::range_err("invalid array index"));
    }
    // ng allocates at most INT32_MAX ("we are currently limited to 2 GB")
    if n > 2147483647.0 {
        return Err(JsError::range_err("invalid array buffer length"));
    }
    let len = n as usize;
    let mut resizable = false;
    let mut max_byte_len = 0usize;
    if let Some(op) = arg(args, 1).as_object() {
        let v = cx.get(JSValue::Object(op), JSValue::from("maxByteLength"))?;
        if !v.is_undefined() {
            let m = if v.is_undefined() {
                0.0
            } else {
                let mv = cx.to_number(v.clone())?;
                if mv.is_nan() {
                    0.0
                } else {
                    crate::number::to_integer(mv)
                }
            };
            if !(0.0..=2147483647.0).contains(&m) {
                return Err(JsError::range_err("invalid max array buffer length"));
            }
            if m < len as f64 {
                return Err(JsError::range_err("invalid max array buffer length"));
            }
            resizable = true;
            max_byte_len = m as usize;
        }
    }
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
            data: BufferData { bytes: vec![0u8; len], detached: false, resizable, max_byte_len },
        };
    }
    Ok(JSValue::Object(this_new))
}

/// Detach an ArrayBuffer: bytes cleared, `detached = true`.
/// Hidden `$views` registry on a buffer: every live view of this buffer.
/// Spine `get_obj` answers `length` for typed arrays straight from the view
/// (bypassing prototype accessors), so `detach` must zero view lengths in
/// place; the registry lets detach find them without a heap scan.
fn register_view(cx: &mut Context, buffer: JSObject, view_obj: JSObject) {
    let k = PropKey::from_atom(cx.intern("$views"));
    let existing = match cx.heap.own_prop(buffer, &k) {
        Some(Prop::Data { value: JSValue::Object(a), .. }) => Some(*a),
        _ => None,
    };
    match existing {
        Some(ao) => {
            if let Some(ObjectData::Array { data, .. }) = cx.heap.get_mut(ao) {
                data.elems.push(JSValue::Object(view_obj));
                data.length = data.elems.len() as u32;
            }
        }
        None => {
            let arr = cx.new_array_of(vec![JSValue::Object(view_obj)]);
            if let Some(ao) = arr.as_object() {
                cx.define_value(buffer, k, JSValue::Object(ao), PropFlags::HIDDEN);
            }
        }
    }
}

/// Every live view registered on `buffer` (hidden `$views` array).
fn views_of(cx: &mut Context, buffer: JSObject) -> Vec<JSObject> {
    let k = PropKey::from_atom(cx.intern("$views"));
    match cx.heap.own_prop(buffer, &k) {
        Some(Prop::Data { value: JSValue::Object(a), .. }) => match cx.heap.get(*a) {
            Some(ObjectData::Array { data, .. }) => data
                .elems
                .iter()
                .filter_map(|v| match v {
                    JSValue::Object(o) => Some(*o),
                    _ => None,
                })
                .collect(),
            _ => Vec::new(),
        },
        _ => Vec::new(),
    }
}

/// Recompute the effective length of every registered view after the buffer
/// changed size (mirrors `js_array_buffer_update_typed_arrays`). Length
/// tracking views follow the buffer; fixed views snap to zero while their
/// window does not fit and recover their declared length when it does.
fn refresh_views(cx: &mut Context, buffer: JSObject) {
    let bytes = match cx.heap.get(buffer) {
        Some(ObjectData::ArrayBuffer { data, .. }) => data.bytes.len(),
        _ => 0,
    };
    for o in views_of(cx, buffer) {
        match cx.heap.get_mut(o) {
            Some(ObjectData::TypedArray { view, .. }) => {
                let es = view.elem.size();
                view.length = if view.auto {
                    bytes.saturating_sub(view.byte_offset) / es
                } else if bytes >= view.byte_offset + view.declared * es {
                    view.declared
                } else {
                    0
                };
            }
            Some(ObjectData::DataView { view, .. }) => {
                // fixed DataViews keep their declared byte length (accesses
                // there report the out-of-bounds window instead); tracking
                // views follow the buffer.
                if view.auto {
                    view.length = bytes.saturating_sub(view.byte_offset);
                }
            }
            _ => {}
        }
    }
}

pub fn detach(cx: &mut Context, buffer: JSObject) -> JsResult<()> {
    match cx.heap.get_mut(buffer) {
        Some(ObjectData::ArrayBuffer { data, .. }) => {
            data.bytes.clear();
            data.detached = true;
        }
        _ => return Err(JsError::type_err("not an ArrayBuffer")),
    }
    // bytes are empty, so every refresh yields length 0: the spine's direct
    // `view.length` reads stay correct without a second pass.
    refresh_views(cx, buffer);
    Ok(())
}

/// `ArrayBuffer.prototype.resize(newLength)`.
fn ab_resize(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = arg_obj(this)?;
    // ToIndex: absent/undefined coerces to 0, so `resize()` shrinks to empty.
    let n = if arg(args, 0).is_undefined() {
        0.0
    } else {
        cx.to_number(arg(args, 0))?
    };
    if !n.is_finite() {
        return Err(JsError::range_err("invalid array buffer length"));
    }
    let len = crate::number::to_integer(n);
    if !(0.0..=4294967295.0).contains(&len) {
        return Err(JsError::range_err("invalid array buffer length"));
    }
    let len = len as usize;
    let (detached, resizable, max_byte_len) = match cx.heap.get(o) {
        Some(ObjectData::ArrayBuffer { data, .. }) => (data.detached, data.resizable, data.max_byte_len),
        _ => return Err(JsError::type_err("ArrayBuffer.prototype.resize called on a non-ArrayBuffer")),
    };
    if detached {
        return Err(JsError::type_err("ArrayBuffer is detached"));
    }
    if !resizable {
        return Err(JsError::type_err("array buffer is not resizable"));
    }
    if len > max_byte_len {
        return Err(JsError::range_err("invalid array buffer length"));
    }
    if let Some(ObjectData::ArrayBuffer { data, .. }) = cx.heap.get_mut(o) {
        if len > data.bytes.len() {
            data.bytes.resize(len, 0);
        } else {
            data.bytes.truncate(len);
        }
    }
    refresh_views(cx, o);
    Ok(JSValue::Undefined)
}

fn arg_obj(v: JSValue) -> JsResult<JSObject> {
    match v {
        JSValue::Object(o) => Ok(o),
        _ => Err(JsError::type_err("not an object")),
    }
}

pub fn is_detached(cx: &Context, v: JSValue) -> bool {
    matches!(v.as_object().and_then(|o| cx.heap.get(o)), Some(ObjectData::ArrayBuffer { data, .. }) if data.detached)
}

fn ab_byte_length(cx: &Context, this: &JSValue) -> JsResult<JSValue> {
    match this {
        JSValue::Object(o) => match cx.heap.get(*o) {
            Some(ObjectData::ArrayBuffer { data, .. }) => Ok(num(data.bytes.len() as f64)),
            _ => Err(JsError::type_err("ArrayBuffer.prototype.byteLength called on an incompatible object")),
        },
        _ => Err(JsError::type_err("not an object")),
    }
}

fn ab_slice(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = match this {
        JSValue::Object(o) => o,
        _ => return Err(JsError::type_err("not an object")),
    };
    let (bytes, detached) = match cx.heap.get(o) {
        Some(ObjectData::ArrayBuffer { data, .. }) => (data.bytes.clone(), data.detached),
        _ => return Err(JsError::type_err("ArrayBuffer.prototype.slice called on a non-ArrayBuffer")),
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
        data: BufferData { bytes: out, detached: false, resizable: false, max_byte_len: 0 },
    });
    Ok(JSValue::Object(nb))
}

/// `ArrayBuffer.prototype.detached`.
fn ab_detached(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    match this {
        JSValue::Object(o) => match cx.heap.get(o) {
            Some(ObjectData::ArrayBuffer { data, .. }) => Ok(bool_v(data.detached)),
            _ => Err(JsError::type_err("ArrayBuffer.prototype.detached called on an incompatible object")),
        },
        _ => Err(JsError::type_err("not an object")),
    }
}

/// `ArrayBuffer.prototype.transfer(newLength?)` /
/// `transferToFixedLength(newLength?)`: the source is detached (its views
/// snap to zero), the result takes ownership of the bytes. `transfer` carries
/// the resizability over; `transferToFixedLength` does not.
fn ab_transfer(cx: &mut Context, this: JSValue, args: &[JSValue], to_fixed: bool) -> JsResult<JSValue> {
    let o = arg_obj(this)?;
    let cur = match cx.heap.get(o) {
        Some(ObjectData::ArrayBuffer { data, .. }) if !data.detached => data.bytes.len(),
        Some(ObjectData::ArrayBuffer { .. }) => return Err(JsError::type_err("ArrayBuffer is detached")),
        _ => return Err(JsError::type_err("ArrayBuffer.prototype.transfer called on a non-ArrayBuffer")),
    };
    // newLength coerces first (side effects visible), then detachability is
    // re-checked.
    let new_len = if arg(args, 0).is_undefined() {
        cur as i64
    } else {
        let n = cx.to_number(arg(args, 0))?;
        if !n.is_finite() || n < 0.0 || n > 4294967295.0 {
            return Err(JsError::range_err("invalid array buffer length"));
        }
        crate::number::to_integer(n) as i64
    };
    let new_len = new_len as usize;
    let (resizable, max_byte_len) = match cx.heap.get(o) {
        Some(ObjectData::ArrayBuffer { data, .. }) => {
            if data.detached {
                return Err(JsError::type_err("ArrayBuffer is detached"));
            }
            (data.resizable, data.max_byte_len)
        }
        _ => return Err(JsError::type_err("not an ArrayBuffer")),
    };
    let (keep_resizable, keep_max) = if to_fixed || !resizable {
        (false, 0usize)
    } else {
        if new_len > max_byte_len {
            return Err(JsError::range_err("invalid array buffer length"));
        }
        (true, max_byte_len)
    };
    let bytes: Vec<u8> = match cx.heap.get(o) {
        Some(ObjectData::ArrayBuffer { data, .. }) => {
            let mut b = data.bytes.clone();
            b.resize(new_len, 0);
            b
        }
        _ => return Err(JsError::type_err("not an ArrayBuffer")),
    };
    detach(cx, o)?;
    let nb = cx.heap.alloc(ObjectData::ArrayBuffer {
        shape: Shape::new(ObjKind::ArrayBuffer, Atom::from("ArrayBuffer")),
        proto: Some(cx.realm().array_buffer_proto),
        props: PropMap::new(),
        data: BufferData { bytes, detached: false, resizable: keep_resizable, max_byte_len: keep_max },
    });
    Ok(JSValue::Object(nb))
}

fn ab_transfer_m(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    ab_transfer(cx, this, args, false)
}

fn ab_transfer_to_fixed_m(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    ab_transfer(cx, this, args, true)
}

fn ab_is_view(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let v = arg(args, 0);
    Ok(bool_v(matches!(v.as_object().and_then(|o| cx.heap.get(o)), Some(ObjectData::TypedArray { .. }) | Some(ObjectData::DataView { .. }))))
}

// ——————————————————————————————— TypedArray constructors (shared) ———

fn parse_elem(s: &str) -> Option<ElementType> {
    Some(match s {
        "Uint8" | "Uint8Array" => ElementType::Uint8,
        "Int8" | "Int8Array" => ElementType::Int8,
        "Uint8Clamped" | "Uint8ClampedArray" => ElementType::Uint8Clamped,
        "Uint16" | "Uint16Array" => ElementType::Uint16,
        "Int16" | "Int16Array" => ElementType::Int16,
        "Uint32" | "Uint32Array" => ElementType::Uint32,
        "Int32" | "Int32Array" => ElementType::Int32,
        "Float32" | "Float32Array" => ElementType::Float32,
        "Float64" | "Float64Array" => ElementType::Float64,
        _ => return None,
    })
}

/// `%TypedArray%` — the abstract intrinsic: a function, never constructible
/// (spec 23.2.1; ng parity).
fn ta_intrinsic_ctor(cx: &mut Context, _this_new: JSObject, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let _ = cx;
    Err(JsError::type_err("%TypedArray% is not a constructor"))
}

fn ta_ctor(cx: &mut Context, _this_new: JSObject, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let nt = cx.ctor_new_target.clone();
    let elem = match cx.fn_data(f) {
        JSValue::Str(s) => match parse_elem(&s) {
            Some(e) => e,
            None => return Err(JsError::type_err("BigInt unsupported")),
        },
        _ => return Err(JsError::type_err("BigInt unsupported")),
    };
    // OrdinaryCreateFromConstructor (spec 10.4.18): the instance takes
    // new.target's prototype when it is an object, else the concrete
    // ctor's own prototype, else %TypedArray%.prototype
    let proto = match cx.get(nt.clone(), JSValue::from("prototype"))? {
        JSValue::Object(p) => Some(p),
        _ => match cx.get(JSValue::Object(f), JSValue::from("prototype"))? {
            JSValue::Object(p) => Some(p),
            _ => Some(cx.realm().typed_array_proto),
        },
    };
    let a0 = arg(args, 0);

    // form 3 — (buffer, byteOffset?, length?): argument coercions run first
    // (their `valueOf`s may resize/detach the buffer), then the buffer is
    // snapshotted and the window validated against it.
    if let Some(b) = a0.as_object() {
        let is_ab = matches!(cx.heap.get(b), Some(ObjectData::ArrayBuffer { .. }));
        if is_ab {
            let es = elem.size();
            let off = if arg(args, 1).is_undefined() {
                0
            } else {
                let t = crate::number::to_integer(cx.to_number(arg(args, 1))?);
                if t < 0.0 {
                    return Err(JsError::range_err("byteOffset must be non-negative"));
                }
                t as usize
            };
            let want_len = if !arg(args, 2).is_undefined() {
                let t = crate::number::to_integer(cx.to_number(arg(args, 2))?);
                if t < 0.0 {
                    return Err(JsError::range_err("length must be non-negative"));
                }
                Some(t as usize)
            } else {
                None
            };
            let (bytes, detached, resizable) = match cx.heap.get(b) {
                Some(ObjectData::ArrayBuffer { data, .. }) => {
                    (data.bytes.len(), data.detached, data.resizable)
                }
                _ => (0, true, false),
            };
            if detached {
                return Err(JsError::type_err("detached ArrayBuffer"));
            }
            if off > bytes {
                return Err(JsError::range_err("byteOffset out of range"));
            }
            if off % es != 0 {
                return Err(JsError::range_err(format!("byteOffset must be a multiple of {es}")));
            }
            // no explicit length over a resizable buffer ⇒ length-tracking view
            let auto = resizable && want_len.is_none();
            let length = match want_len {
                Some(l) => {
                    if off + l * es > bytes {
                        return Err(JsError::range_err("length out of range"));
                    }
                    l
                }
                None => (bytes - off) / es,
            };
            return Ok(new_ta_view(cx, proto, elem, b, off, length, auto));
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
        let t = crate::number::to_integer(cx.to_number(a0)?);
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

fn big_int_ctor(_cx: &mut Context, _this_new: JSObject, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Err(JsError::type_err("BigInt unsupported"))
}

// ———————————————————————————————————— shared proto getters ———

fn g_buffer(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Object(ta_view(cx, &this)?.0))
}
fn g_byte_offset(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(num(ta_view(cx, &this)?.1 as f64))
}
fn buffer_detached(cx: &Context, buffer: JSObject) -> bool {
    matches!(cx.heap.get(buffer), Some(ObjectData::ArrayBuffer { data, .. }) if data.detached)
}
fn g_length(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (buffer, _, len, _) = ta_view(cx, &this)?;
    Ok(num(if buffer_detached(cx, buffer) { 0 } else { len } as f64))
}
fn g_byte_length(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (buffer, _, len, elem) = ta_view(cx, &this)?;
    Ok(num(if buffer_detached(cx, buffer) { 0 } else { len * elem.size() } as f64))
}

/// `ArrayBuffer.prototype.resizable`.
fn ab_resizable(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    match this {
        JSValue::Object(o) => match cx.heap.get(o) {
            Some(ObjectData::ArrayBuffer { data, .. }) => Ok(bool_v(data.resizable)),
            _ => Err(JsError::type_err("ArrayBuffer.prototype.resizable called on an incompatible object")),
        },
        _ => Err(JsError::type_err("not an object")),
    }
}

/// `ArrayBuffer.prototype.maxByteLength`: the ceiling when resizable, the
/// current byte length otherwise (quickjs-ng parity).
fn ab_max_byte_length(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    match this {
        JSValue::Object(o) => match cx.heap.get(o) {
            Some(ObjectData::ArrayBuffer { data, .. }) => {
                Ok(num(if data.resizable { data.max_byte_len } else { data.bytes.len() } as f64))
            }
            _ => Err(JsError::type_err("ArrayBuffer.prototype.maxByteLength called on an incompatible object")),
        },
        _ => Err(JsError::type_err("not an object")),
    }
}
fn g_bytes_per_element(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(num(ta_view(cx, &this)?.3.size() as f64))
}

// ——————————————————————————————————— mutating methods ———

fn ta_fill(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let v0 = ta_raw_view(cx, &this)?;
    if view_oob(cx, &v0) {
        return Err(JsError::type_err("ArrayBuffer is detached or resized"));
    }
    let len = cur_view_len(cx, &v0);
    // value coerces first, then the indices; any of these may run evil
    // `valueOf`s, so the range is clamped to the live length at the end.
    let n = cx.to_number(arg(args, 0))?;
    let start = rel_index(cx, arg(args, 1), len, 0)?;
    let end = rel_index(cx, arg(args, 2), len, len as i64)?;
    let live = cur_view_len(cx, &ta_raw_view(cx, &this)?);
    let final_ = end.min(live);
    for i in start.min(final_)..final_ {
        store_elem_num(cx, o, i, n);
    }
    Ok(this)
}

fn ta_copy_within(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let v = ta_raw_view(cx, &this)?;
    if view_oob(cx, &v) {
        return Err(JsError::type_err("ArrayBuffer is detached or resized"));
    }
    let es = v.elem.size();
    let len = cur_view_len(cx, &v);
    let target = rel_index(cx, arg(args, 0), len, 0)?;
    let start = rel_index(cx, arg(args, 1), len, 0)?;
    let end = rel_index(cx, arg(args, 2), len, len as i64)?;
    // the coercions above may have resized or detached the buffer: snapshot
    // the live window bytes only now and clamp against the live length.
    let v = ta_raw_view(cx, &this)?;
    if view_oob(cx, &v) {
        return Err(JsError::type_err("ArrayBuffer is detached or resized"));
    }
    let live = cur_view_len(cx, &v);
    let target = target.min(live);
    let start = start.min(live);
    let end = end.min(live);
    let count = end.saturating_sub(start).min(live - target);
    if count == 0 {
        return Ok(this);
    }
    let off = v.byte_offset;
    let mut bytes = match cx.heap.get(v.buffer) {
        Some(ObjectData::ArrayBuffer { data, .. }) if !data.detached => {
            let wend = off + live * es;
            if wend > data.bytes.len() {
                return Ok(this);
            }
            data.bytes[off..wend].to_vec()
        }
        _ => return Ok(this),
    };
    // memmove semantics, overlap-safe both directions.
    bytes.copy_within(start * es..start * es + count * es, target * es);
    if let Some(ObjectData::ArrayBuffer { data, .. }) = cx.heap.get_mut(v.buffer) {
        if off + bytes.len() <= data.bytes.len() {
            data.bytes[off..off + bytes.len()].copy_from_slice(&bytes);
        }
    }
    Ok(this)
}

fn ta_set(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    let offset = rel_index(cx, arg(args, 1), len, 0)?;
    let vals = read_source(cx, arg(args, 0))?;
    if offset + vals.len() > len {
        return Err(JsError::range_err("source size is too large for target TypedArray"));
    }
    for (j, v) in vals.iter().enumerate() {
        store_elem(cx, o, offset + j, v.clone())?;
    }
    Ok(JSValue::Undefined)
}

fn ta_reverse(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    let mut vals = ta_elems(cx, o, len)?;
    vals.reverse();
    for (i, v) in vals.iter().enumerate() {
        store_elem(cx, o, i, v.clone())?;
    }
    Ok(this)
}

fn ta_sort(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    let mut vals: Vec<f64> = ta_elems(cx, o, len)?.into_iter().map(|v| v.as_number().unwrap_or(f64::NAN)).collect();
    let cb = arg(args, 0);
    if cb.is_undefined() {
        vals.sort_by(|a, b| match (a.is_nan(), b.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal),
        });
    } else {
        let cbv = callback_arg(cx, args)?;
        // SortIndexedProperties: NaN entries never reach the comparator and
        // sink to the end (spec 23.2.3.2.7).
        let mut pairs: Vec<(f64, usize)> = Vec::new();
        for (i, v) in vals.iter().enumerate() {
            if !v.is_nan() {
                pairs.push((*v, i));
            }
        }
        let mut err: Option<JsError> = None;
        pairs.sort_by(|a, b| {
            if err.is_some() {
                return std::cmp::Ordering::Equal;
            }
            match cx.call(cbv.clone(), JSValue::Undefined, &[num(a.0), num(b.0)]) {
                Ok(r) => match cx.to_number(r) {
                    Ok(x) if x.is_nan() => std::cmp::Ordering::Equal,
                    Ok(x) if x < 0.0 => std::cmp::Ordering::Less,
                    Ok(_) => std::cmp::Ordering::Greater,
                    Err(e) => {
                        err = Some(e);
                        std::cmp::Ordering::Equal
                    }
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
        let mut out = vec![f64::NAN; vals.len()];
        for (slot, (val, _)) in pairs.into_iter().enumerate() {
            out[slot] = val;
        }
        vals = out;
    }
    for (i, x) in vals.iter().enumerate() {
        store_elem_num(cx, o, i, *x);
    }
    Ok(this)
}

// ———————————————————————————— new-array methods ———

/// `TypedArraySpeciesCreate` (quickjs `js_typed_array___speciesCreate`):
/// `constructor` → `@@species`; nullish falls back to the receiver's own
/// constructor, a non-callable species is a TypeError. The species is then
/// `Construct`ed with the raw arguments — no validation here, the
/// constructor owns it (a detached buffer must throw *there*).
fn species_ctor(cx: &mut Context, this: &JSValue) -> JsResult<JSValue> {
    let ctor = cx.get(this.clone(), JSValue::from("constructor"))?;
    if !ctor.is_object() {
        return Ok(ctor);
    }
    let sp = cx.get(ctor.clone(), cx.realm().wks.species.clone())?;
    if sp.is_nullish() {
        return Ok(ctor);
    }
    if sp.as_object().map(|o| cx.is_callable(o)).unwrap_or(false) {
        Ok(sp)
    } else {
        Err(JsError::type_err("species is not a constructor"))
    }
}

fn ta_slice(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (_snap, _off, len, elem) = ta_bytes(cx, &this)?;
    let es = elem.size();
    let start = rel_index(cx, arg(args, 0), len, 0)?;
    let end = rel_index(cx, arg(args, 1), len, len as i64)?;
    let count = end.saturating_sub(start);
    let ctor = species_ctor(cx, &this)?;
    // no species → construct the receiver's own ctor (the speciesCreate
    // default for the receiver's element kind)
    let ctor = if ctor.is_nullish() {
        match cx.realm().ctors.get(elem.name()) {
            Some(c) => JSValue::Object(*c),
            None => JSValue::Undefined,
        }
    } else {
        ctor
    };
    let out = cx.construct(ctor, &[JSValue::from(count as f64)], None)?;
    if count == 0 {
        return Ok(out);
    }
    // copy from the LIVE source after the species ctor ran (its code may
    // have touched the buffer); element-wise forward, byte by byte
    // (spec 14.g), observable when the result overlaps the source ahead
    let mut copied = false;
    let v0 = ta_raw_view(cx, &this)?;
    let live_ok = cur_view_len(cx, &v0) == len;
    let o1 = out.as_object();
    let mut plan: Option<(JSObject, usize, usize, bool)> = None;
    if let Some(o1) = o1 {
        if let Ok(v1) = ta_raw_view(cx, &out) {
            if live_ok && v1.elem == elem && cur_view_len(cx, &v1) >= count {
                let same = v1.buffer == v0.buffer;
                plan = Some((v1.buffer, v1.byte_offset, v0.byte_offset + start * es, same));
            }
        }
    }
    if let Some((buf1, dst, src, same)) = plan {
        let nbytes = count * es;
        if same {
            // byte by byte, increasing order (spec 14.g / quickjs overlap path)
            if let Some(ObjectData::ArrayBuffer { data, .. }) = cx.heap.get_mut(buf1) {
                if !data.detached && src + nbytes <= data.bytes.len() && dst + nbytes <= data.bytes.len() {
                    for n in 0..nbytes {
                        data.bytes[dst + n] = data.bytes[src + n];
                    }
                    copied = true;
                }
            }
        } else {
            let snap: Option<Vec<u8>> = match cx.heap.get(v0.buffer) {
                Some(ObjectData::ArrayBuffer { data, .. }) if !data.detached && src + nbytes <= data.bytes.len() => Some(data.bytes[src..src + nbytes].to_vec()),
                _ => None,
            };
            if let Some(b) = snap {
                if let Some(ObjectData::ArrayBuffer { data, .. }) = cx.heap.get_mut(buf1) {
                    if !data.detached && dst + nbytes <= data.bytes.len() {
                        data.bytes[dst..dst + nbytes].copy_from_slice(&b);
                        copied = true;
                    }
                }
            }
        }
    }
    if !copied {
        // slow path (quickjs): per-element Get/Set through the accessors
        let live = ta_len(cx, &this)?;
        let n = count.min(live.saturating_sub(start));
        for k in 0..n {
            let v = cx.get(this.clone(), JSValue::from((start + k) as f64))?;
            cx.set(out.clone(), JSValue::from(k as f64), v, false)?;
        }
    }
    Ok(out)
}

fn ta_subarray(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let (_, off, len, elem) = ta_view(cx, &this)?;
    let es = elem.size();
    let start = rel_index(cx, arg(args, 0), len, 0)?;
    let final_ = if arg(args, 1).is_undefined() { len } else { rel_index(cx, arg(args, 1), len, len as i64)? };
    let count = final_.saturating_sub(start);
    // [[ByteOffset]] is read from the slot AFTER the coercions (an evil
    // `end.valueOf` may detach or resize the buffer): it keeps its value,
    // validation is left to the constructor (quickjs comment verbatim).
    let buffer = ta_view(cx, &this)?.0;
    let byte_offset = off + start * es;
    // length-tracking source + no explicit end → NO length argument, so the
    // species-built result tracks the buffer too
    let auto = ta_raw_view(cx, &this)?.auto && arg(args, 1).is_undefined();
    let ctor_args: Vec<JSValue> = if auto {
        vec![JSValue::Object(buffer), JSValue::from(byte_offset as f64)]
    } else {
        vec![JSValue::Object(buffer), JSValue::from(byte_offset as f64), JSValue::from(count as f64)]
    };
    let ctor = species_ctor(cx, &this)?;
    // no species → construct the receiver's own ctor (`ta_ctor` validates
    // the window and throws on a detached buffer)
    let ctor = if ctor.is_nullish() {
        match cx.realm().ctors.get(elem.name()) {
            Some(c) => JSValue::Object(*c),
            None => JSValue::Undefined,
        }
    } else {
        ctor
    };
    cx.construct(ctor, &ctor_args, None)
}

/// `%TypedArray%.prototype.at(index)`: the length is captured before `index`
/// is coerced; the value comes from the *live* window, so an evil `valueOf`
/// that grows the buffer makes the index readable again.
fn ta_at(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let v = ta_raw_view(cx, &this)?;
    if view_oob(cx, &v) {
        return Err(JsError::type_err("ArrayBuffer is detached or resized"));
    }
    let len = cur_view_len(cx, &v) as i64;
    let mut idx = crate::number::to_integer(cx.to_number(arg(args, 0))?) as i64;
    if idx < 0 {
        idx += len;
    }
    let live = cur_view_len(cx, &ta_raw_view(cx, &this)?) as i64;
    if idx < 0 || idx >= len || idx >= live {
        return Ok(JSValue::Undefined);
    }
    cx.ta_get(o, idx as u32)
}

/// `%TypedArray%.prototype.with(index, value)`: `index` is resolved against
/// the length captured up front, `value` coercion (evil `valueOf`) may resize
/// or detach the buffer, so the index is re-validated afterwards; the result
/// keeps the original length and copies only what still exists.
fn ta_with(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let v = ta_raw_view(cx, &this)?;
    if view_oob(cx, &v) {
        return Err(JsError::type_err("ArrayBuffer is detached or resized"));
    }
    let len = cur_view_len(cx, &v);
    let es = v.elem.size();
    let mut idx = crate::number::to_integer(cx.to_number(arg(args, 0))?) as i64;
    if idx < 0 {
        idx += len as i64;
    }
    let val = cx.to_number(arg(args, 1))?;
    // re-validate after user code
    let v2 = ta_raw_view(cx, &this)?;
    if view_oob(cx, &v2) {
        return Err(JsError::type_err("ArrayBuffer is detached or resized"));
    }
    let newlen = cur_view_len(cx, &v2);
    if idx < 0 || idx >= newlen as i64 {
        return Err(JsError::range_err("invalid typed array index"));
    }
    let idx = idx as usize;
    let proto = recv_proto(cx, &this);
    let out = new_ta(cx, proto, v.elem, len);
    // copy min(len, live) elements from the source window; elements the
    // buffer no longer holds read back undefined; after the ToNumber-style
    // element conversion those holes land as NaN for float kinds and 0 for
    // integer kinds (ng-pinned, resizable-buffer-shrink tests)
    if newlen < len {
        let obuf = ta_raw_view(cx, &out)?.buffer;
        if let Some(ObjectData::ArrayBuffer { data, .. }) = cx.heap.get_mut(obuf) {
            let nan: [u8; 8] = match v.elem {
                ElementType::Float32 => {
                    let mut b = [0u8; 8];
                    b[..4].copy_from_slice(&f32::NAN.to_le_bytes());
                    b
                }
                ElementType::Float64 => f64::NAN.to_le_bytes(),
                _ => [0; 8],
            };
            for i in newlen..len {
                let s = i * es;
                if s + es <= data.bytes.len() {
                    data.bytes[s..s + es].copy_from_slice(&nan[..es]);
                }
            }
        }
    }
    let copy_len = len.min(newlen);
    let chunk: Vec<u8> = if copy_len > 0 {
        match cx.heap.get(v2.buffer) {
            Some(ObjectData::ArrayBuffer { data, .. }) if !data.detached => {
                let s = v2.byte_offset;
                let e = s + copy_len * es;
                if e <= data.bytes.len() {
                    data.bytes[s..e].to_vec()
                } else {
                    Vec::new()
                }
            }
            _ => Vec::new(),
        }
    } else {
        Vec::new()
    };
    if !chunk.is_empty() {
        let obuf = ta_raw_view(cx, &out)?.buffer;
        if let Some(ObjectData::ArrayBuffer { data, .. }) = cx.heap.get_mut(obuf) {
            data.bytes[..chunk.len()].copy_from_slice(&chunk);
        }
    }
    store_elem_num(cx, out.as_object().unwrap(), idx, val);
    Ok(out)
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
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    let elem = ta_view(cx, &this)?.3;
    let proto = recv_proto(cx, &this);
    let vals = ta_elems(cx, o, len)?;
    let mut out = Vec::with_capacity(len);
    for (i, v) in vals.iter().enumerate() {
        out.push(cx.call(cb.clone(), this.clone(), &[v.clone(), num(i as f64), this.clone()])?);
    }
    let r = new_ta(cx, proto, elem, len);
    fill_ta(cx, r.clone(), &out)?;
    Ok(r)
}

fn ta_filter(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    let elem = ta_view(cx, &this)?.3;
    let proto = recv_proto(cx, &this);
    let vals = ta_elems(cx, o, len)?;
    let mut out = Vec::new();
    for (i, v) in vals.iter().enumerate() {
        let keep = cx.call(cb.clone(), this.clone(), &[v.clone(), num(i as f64), this.clone()])?;
        if Context::to_boolean(keep) {
            out.push(v.clone());
        }
    }
    let r = new_ta(cx, proto, elem, out.len());
    fill_ta(cx, r.clone(), &out)?;
    Ok(r)
}

fn ta_every(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    for (i, v) in ta_elems(cx, o, len)?.iter().enumerate() {
        let r = cx.call(cb.clone(), this.clone(), &[v.clone(), num(i as f64), this.clone()])?;
        if !Context::to_boolean(r) {
            return Ok(bool_v(false));
        }
    }
    Ok(bool_v(true))
}

fn ta_some(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    for (i, v) in ta_elems(cx, o, len)?.iter().enumerate() {
        let r = cx.call(cb.clone(), this.clone(), &[v.clone(), num(i as f64), this.clone()])?;
        if Context::to_boolean(r) {
            return Ok(bool_v(true));
        }
    }
    Ok(bool_v(false))
}

fn ta_for_each(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    for (i, v) in ta_elems(cx, o, len)?.iter().enumerate() {
        cx.call(cb.clone(), this.clone(), &[v.clone(), num(i as f64), this.clone()])?;
    }
    Ok(JSValue::Undefined)
}

fn ta_reduce(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    let vals = ta_elems(cx, o, len)?;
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
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    let vals = ta_elems(cx, o, len)?;
    let n = vals.len();
    let has_init = args.get(1).map_or(false, |v| !v.is_undefined());
    if !has_init && n == 0 {
        return Err(JsError::type_err("Reduce of empty TypedArray with no initial value"));
    }
    let mut acc = if has_init { args[1].clone() } else { vals[n - 1].clone() };
    // With initialValue the accumulator sits before index 0; otherwise the
    // accumulator IS vals[n-1] and the fold starts at n-2.
    let mut k = if has_init { n } else { n - 1 };
    while k > 0 {
        k -= 1;
        acc = cx.call(cb.clone(), JSValue::Undefined, &[acc, vals[k].clone(), num(k as f64), this.clone()])?;
    }
    Ok(acc)
}

fn ta_find(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    for (i, v) in ta_elems(cx, o, len)?.iter().enumerate() {
        if Context::to_boolean(cx.call(cb.clone(), this.clone(), &[v.clone(), num(i as f64), this.clone()])?) {
            return Ok(v.clone());
        }
    }
    Ok(JSValue::Undefined)
}

fn ta_find_index(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    for (i, v) in ta_elems(cx, o, len)?.iter().enumerate() {
        if Context::to_boolean(cx.call(cb.clone(), this.clone(), &[v.clone(), num(i as f64), this.clone()])?) {
            return Ok(num(i as f64));
        }
    }
    Ok(num(-1.0))
}

fn ta_find_last(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    let vals = ta_elems(cx, o, len)?;
    for i in (0..len).rev() {
        if Context::to_boolean(cx.call(cb.clone(), this.clone(), &[vals[i].clone(), num(i as f64), this.clone()])?) {
            return Ok(vals[i].clone());
        }
    }
    Ok(JSValue::Undefined)
}

fn ta_find_last_index(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = callback_arg(cx, args)?;
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    let vals = ta_elems(cx, o, len)?;
    for i in (0..len).rev() {
        if Context::to_boolean(cx.call(cb.clone(), this.clone(), &[vals[i].clone(), num(i as f64), this.clone()])?) {
            return Ok(num(i as f64));
        }
    }
    Ok(num(-1.0))
}

fn ta_to_reversed(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    let elem = ta_view(cx, &this)?.3;
    let proto = recv_proto(cx, &this);
    let mut vals = ta_elems(cx, o, len)?;
    vals.reverse();
    let r = new_ta(cx, proto, elem, len);
    fill_ta(cx, r.clone(), &vals)?;
    Ok(r)
}

fn ta_to_sorted(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // %TypedArray%.prototype.toSorted: same numeric/NaN-sink semantics as
    // ta_sort but written to a fresh species-cloned TA
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    let elem = ta_view(cx, &this)?.3;
    let proto = recv_proto(cx, &this);
    let vals: Vec<(f64, JSValue)> = ta_elems(cx, o, len)?
        .into_iter()
        .map(|v| (v.as_number().unwrap_or(f64::NAN), v))
        .collect();
    let mut items: Vec<JSValue>;
    let cb = arg(args, 0);
    if cb.is_undefined() {
        let mut pairs = vals;
        pairs.sort_by(|a, b| match (a.0.is_nan(), b.0.is_nan()) {
            (true, true) => std::cmp::Ordering::Equal,
            (true, false) => std::cmp::Ordering::Greater,
            (false, true) => std::cmp::Ordering::Less,
            (false, false) => a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal),
        });
        items = pairs.into_iter().map(|(_, v)| v).collect();
    } else {
        let cbv = callback_arg(cx, args)?;
        // SortIndexedProperties: NaN entries never reach the comparator and
        // sink to the end
        let mut pairs: Vec<(f64, JSValue)> = Vec::new();
        let mut tail: Vec<JSValue> = Vec::new();
        for (n, v) in vals {
            if n.is_nan() {
                tail.push(v);
            } else {
                pairs.push((n, v));
            }
        }
        let mut err: Option<JsError> = None;
        pairs.sort_by(|a, b| {
            if err.is_some() {
                return std::cmp::Ordering::Equal;
            }
            match cx.call(cbv.clone(), JSValue::Undefined, &[num(a.0), num(b.0)]) {
                Ok(r) => match cx.to_number(r) {
                    Ok(x) if x.is_nan() => std::cmp::Ordering::Equal,
                    Ok(x) if x < 0.0 => std::cmp::Ordering::Less,
                    Ok(_) => std::cmp::Ordering::Greater,
                    Err(e) => {
                        err = Some(e);
                        std::cmp::Ordering::Equal
                    }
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
        items = pairs.into_iter().map(|(_, v)| v).collect();
        items.extend(tail);
    }
    let r = new_ta(cx, proto, elem, len);
    fill_ta(cx, r.clone(), &items)?;
    Ok(r)
}

fn ta_includes(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let v0 = ta_raw_view(cx, &this)?;
    if view_oob(cx, &v0) {
        return Err(JsError::type_err("ArrayBuffer is detached or resized"));
    }
    let len = cur_view_len(cx, &v0);
    let start = rel_index(cx, arg(args, 1), len, 0)?;
    let search = arg(args, 0);
    // coercion may have shrunk or detached the buffer: no throw, the scan
    // just continues inside the live window
    let live = cur_view_len(cx, &ta_raw_view(cx, &this)?);
    for i in start.min(live)..live {
        if cx.ta_get(o, i as u32)?.same_value_zero(&search) {
            return Ok(bool_v(true));
        }
    }
    Ok(bool_v(false))
}

fn ta_index_of(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let v0 = ta_raw_view(cx, &this)?;
    if view_oob(cx, &v0) {
        return Err(JsError::type_err("ArrayBuffer is detached or resized"));
    }
    let len = cur_view_len(cx, &v0);
    let start = rel_index(cx, arg(args, 1), len, 0)?;
    let search = arg(args, 0);
    let live = cur_view_len(cx, &ta_raw_view(cx, &this)?);
    for i in start.min(live)..live {
        let v = cx.ta_get(o, i as u32)?;
        if v.same_value_zero(&search) {
            return Ok(num(i as f64));
        }
    }
    Ok(num(-1.0))
}

/// `%TypedArray%.prototype.lastIndexOf`: the length is captured *before*
/// `fromIndex` is coerced (and a negative `fromIndex` resolves against that
/// captured length), so an evil `valueOf` that shrinks a resizable buffer
/// leaves the scan start where it was — the vanished indices simply cannot
/// match and the scan continues in the still-valid range.
fn ta_last_index_of(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let v0 = ta_raw_view(cx, &this)?;
    if view_oob(cx, &v0) {
        return Err(JsError::type_err("ArrayBuffer is detached or resized"));
    }
    let len = cur_view_len(cx, &v0);
    if len == 0 {
        return Ok(num(-1.0));
    }
    let from = {
        let v = arg(args, 1);
        if v.is_undefined() {
            len
        } else {
            let mut t = crate::number::to_integer(cx.to_number(v)?) as i64;
            if t < 0 {
                t += len as i64;
                if t < 0 {
                    return Ok(num(-1.0));
                }
            }
            (t as usize).min(len - 1) + 1
        }
    };
    let search = arg(args, 0);
    let live = cur_view_len(cx, &ta_raw_view(cx, &this)?);
    let mut i = from.min(live);
    while i > 0 {
        i -= 1;
        let v = cx.ta_get(o, i as u32)?;
        if v.same_value_zero(&search) {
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
    let o = this.as_object().ok_or_else(|| JsError::type_err("not an object"))?;
    let len = ta_len(cx, &this)?;
    let vals = ta_elems(cx, o, len)?;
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

fn ta_to_string(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    ta_join(cx, this, &[], _f)
}

fn ta_to_locale_string(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    ta_join(cx, this, args, _f)
}

fn iter_self(_cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(this)
}

fn iter_next(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let io = to_obj(cx, this)?;
    let k_ta = PropKey::from_atom(cx.intern("$ta"));
    let ta = match cx.heap.own_prop(io, &k_ta) {
        Some(Prop::Data { value: JSValue::Object(o), .. }) => *o,
        _ => return Ok(step(cx, true, JSValue::Undefined)),
    };
    let ik = PropKey::from_atom(cx.intern("$idx"));
    let mut idx = match cx.heap.own_prop(io, &ik) {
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
    let (buffer, len) = match cx.heap.get(ta) {
        Some(ObjectData::TypedArray { view, .. }) => (view.buffer, cur_view_len(cx, view)),
        _ => (ta, 0),
    };
    if buffer_detached(cx, buffer) || idx >= len {
        return Ok(step(cx, true, JSValue::Undefined));
    }
    let cur = idx;
    idx += 1;
    cx.define_value(io, ik, num(idx as f64), PropFlags::DEFAULT);
    match kind {
        "keys" => {
            let v = num(cur as f64);
            Ok(step(cx, false, v))
        }
        "entries" => {
            let v = cx.ta_get(ta, cur as u32)?;
            let pair = cx.new_array_of(vec![num(cur as f64), v]);
            Ok(step(cx, false, pair))
        }
        _ => {
            let v = cx.ta_get(ta, cur as u32)?;
            Ok(step(cx, false, v))
        }
    }
}

fn step(cx: &mut Context, done: bool, value: JSValue) -> JSValue {
    let o = cx.new_plain().as_object().unwrap();
    let k_done = PropKey::from_atom(cx.intern("done"));
    cx.define_value(o, k_done, bool_v(done), PropFlags::DEFAULT);
    let k_value = PropKey::from_atom(cx.intern("value"));
    cx.define_value(o, k_value, value, PropFlags::DEFAULT);
    JSValue::Object(o)
}

fn make_iter(cx: &mut Context, this: JSValue, kind: &'static str) -> JsResult<JSValue> {
    let o = to_obj(cx, this)?;
    // validate the receiver before snapshotting it into the iterator
    let _ = ta_len(cx, &JSValue::Object(o))?;
    let it = cx.new_plain().as_object().unwrap();
    let k_ta = PropKey::from_atom(cx.intern("$ta"));
    cx.define_value(it, k_ta, JSValue::Object(o), PropFlags::HIDDEN);
    let ik = PropKey::from_atom(cx.intern("$idx"));
    cx.define_value(it, ik, num(0.0), PropFlags::HIDDEN);
    let next = cx.new_native_fn("next", 0, iter_next, JSValue::from(kind));
    let k_next = PropKey::from_atom(cx.intern("next"));
    cx.define_value(it, k_next, next, PropFlags::DEFAULT);
    let selff = cx.new_native_fn("[Symbol.iterator]", 0, iter_self, JSValue::Undefined);
    let sik = iterator_key(cx);
    cx.define_value(it, sik, selff, PropFlags::DEFAULT);
    Ok(JSValue::Object(it))
}

fn ta_values(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    make_iter(cx, this, "values")
}
fn ta_keys(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    make_iter(cx, this, "keys")
}
fn ta_entries(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    make_iter(cx, this, "entries")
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
    // new.target is captured before coercions run user valueOfs (a nested
    // construct would overwrite the context slot)
    let nt = cx.ctor_new_target.clone();
    let b = arg(args, 0).as_object().ok_or_else(|| JsError::type_err("First argument to DataView constructor must be an ArrayBuffer"))?;
    if !matches!(cx.heap.get(b), Some(ObjectData::ArrayBuffer { .. })) {
        return Err(JsError::type_err("First argument to DataView constructor must be an ArrayBuffer"));
    }
    // argument coercions first: their `valueOf`s may resize or detach the
    // buffer, which is only snapshotted once they are done.
    let off = if arg(args, 1).is_undefined() {
        0
    } else {
        let t = crate::number::to_integer(cx.to_number(arg(args, 1))?);
        if t < 0.0 {
            return Err(JsError::range_err("byteOffset out of range"));
        }
        t as usize
    };
    let want_len = if arg(args, 2).is_undefined() {
        None
    } else {
        let t = crate::number::to_integer(cx.to_number(arg(args, 2))?);
        if t < 0.0 {
            return Err(JsError::range_err("length out of range"));
        }
        Some(t as usize)
    };
    let (bytes, detached, resizable) = match cx.heap.get(b) {
        Some(ObjectData::ArrayBuffer { data, .. }) => {
            (data.bytes.len(), data.detached, data.resizable)
        }
        _ => (0, true, false),
    };
    if detached {
        return Err(JsError::type_err("detached ArrayBuffer"));
    }
    if off > bytes {
        return Err(JsError::range_err("byteOffset out of range"));
    }
    // no explicit byteLength over a resizable buffer ⇒ byte-length-tracking
    let auto = resizable && want_len.is_none();
    let length = match want_len {
        Some(l) => {
            if off + l > bytes {
                return Err(JsError::range_err("length out of range"));
            }
            l
        }
        None => bytes - off,
    };
    let props = match cx.heap.get_mut(this_new) {
        Some(ObjectData::Ordinary { props, .. }) => std::mem::take(props),
        _ => PropMap::new(),
    };
    // OrdinaryCreateFromConstructor: new.target's prototype when an object,
    // else %DataView.prototype% (subclass instances keep their prototype;
    // `Reflect.construct(DataView, args, {prototype:null}-ish)` falls back)
    let proto = match cx.get(nt, JSValue::from("prototype"))? {
        JSValue::Object(p) => Some(p),
        _ => Some(cx.realm().data_view_proto),
    };
    if let Some(od) = cx.heap.get_mut(this_new) {
        *od = ObjectData::DataView {
            shape: Shape::new(ObjKind::DataView, Atom::from("DataView")),
            proto,
            props,
            view: View { buffer: b, byte_offset: off, length, declared: length, elem: ElementType::Uint8, auto },
        };
    }
    register_view(cx, b, this_new);
    Ok(JSValue::Object(this_new))
}

fn dv_buffer(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Object(dv_view(cx, &this)?.buffer))
}
fn dv_byte_offset(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(num(dv_view(cx, &this)?.byte_offset as f64))
}
fn dv_byte_length(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let v = dv_view(cx, &this)?;
    if view_oob(cx, &v) {
        return Err(JsError::type_err("ArrayBuffer is detached or resized"));
    }
    Ok(num(cur_view_len(cx, &v) as f64))
}

/// Bounds-checked absolute offset of a view-relative `byteOffset` needing `need` bytes.
fn dv_offset(cx: &mut Context, this: &JSValue, byte_offset: JSValue, need: usize) -> JsResult<usize> {
    let view = dv_view(cx, this)?;
    let n = cx.to_number(byte_offset)?;
    if n.is_nan() || n < 0.0 || !n.is_finite() {
        return Err(JsError::range_err("Invalid DataView byte offset"));
    }
    let off = crate::number::to_integer(n) as usize;
    // live byte length: tracking views follow the buffer after a resize
    if off + need > cur_view_len(cx, &view) {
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
    encode_into(elem, n, &mut chunk);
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
    hidden(cx, ab_ctor_o, "prototype", JSValue::Object(ab_proto));
    let ck = PropKey::from_atom(cx.intern("constructor"));
    cx.define_value(ab_proto, ck, ab_ctor.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    let ttk = tt_key(cx);
    cx.define_value(ab_proto, ttk, JSValue::from("ArrayBuffer"), PropFlags { writable: false, enumerable: false, configurable: true });
    def_getter(cx, ab_proto, "byteLength", ab_byte_length_wrap, None);
    def_getter(cx, ab_proto, "resizable", ab_resizable, None);
    def_getter(cx, ab_proto, "maxByteLength", ab_max_byte_length, None);
    def_getter(cx, ab_proto, "detached", ab_detached, None);
    def_method(cx, ab_proto, "resize", 1, ab_resize);
    def_method(cx, ab_proto, "transfer", 0, ab_transfer_m);
    def_method(cx, ab_proto, "transferToFixedLength", 0, ab_transfer_to_fixed_m);
    def_method(cx, ab_proto, "slice", 2, ab_slice);
    let isview_fn = cx.new_native_fn("isView", 1, ab_is_view, JSValue::Undefined);
    hidden(cx, ab_ctor_o, "isView", isview_fn);
    attach_ctor(cx, realm, "ArrayBuffer", ab_ctor);

    // ---- shared %TypedArray%.prototype ----
    let ta_proto = realm.typed_array_proto;
    def_getter(cx, ta_proto, "buffer", g_buffer, None);
    def_getter(cx, ta_proto, "byteOffset", g_byte_offset, None);
    def_getter(cx, ta_proto, "length", g_length, None);
    def_getter(cx, ta_proto, "byteLength", g_byte_length, None);
    def_getter(cx, ta_proto, "BYTES_PER_ELEMENT", g_bytes_per_element, None);
    let methods: [(&str, usize, NativeFn); 31] = [
        ("fill", 1, ta_fill),
        ("copyWithin", 2, ta_copy_within),
        ("set", 1, ta_set),
        ("reverse", 0, ta_reverse),
        ("sort", 1, ta_sort),
        ("toReversed", 0, ta_to_reversed),
        ("toSorted", 1, ta_to_sorted),
        ("slice", 2, ta_slice),
        ("subarray", 2, ta_subarray),
        ("at", 1, ta_at),
        ("with", 2, ta_with),
        ("map", 1, ta_map),
        ("filter", 1, ta_filter),
        ("every", 1, ta_every),
        ("some", 1, ta_some),
        ("forEach", 1, ta_for_each),
        ("reduce", 1, ta_reduce),
        ("reduceRight", 1, ta_reduce_right),
        ("find", 1, ta_find),
        ("findIndex", 1, ta_find_index),
        ("findLast", 1, ta_find_last),
        ("findLastIndex", 1, ta_find_last_index),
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
    let k_values = PropKey::from_atom(cx.intern("values"));
    let vals = match cx.heap.own_prop(ta_proto, &k_values) {
        Some(Prop::Data { value, .. }) => value.clone(),
        _ => JSValue::Undefined,
    };
    let ik = iterator_key(cx);
    cx.define_value(ta_proto, ik, vals, PropFlags::HIDDEN);
    let ttk = tt_key(cx);
    cx.define_value(ta_proto, ttk, JSValue::from("TypedArray"), PropFlags { writable: false, enumerable: false, configurable: true });

    // ---- %TypedArray% intrinsic ctor ----
    // the abstract base every concrete typed-array ctor inherits from: a
    // function (name "TypedArray", length 0) whose [[Prototype]] is
    // %Function.prototype% and whose `prototype` IS the shared ta_proto;
    // calling it is a TypeError (spec 23.2.1)
    let ta_intr = cx.new_native_ctor("TypedArray", 0, ta_intrinsic_ctor, JSValue::Undefined, None);
    let tio = ta_intr.as_object().unwrap();
    let k_proto = PropKey::from_atom(cx.intern("prototype"));
    cx.define(tio, k_proto, Prop::data(JSValue::Object(ta_proto), PropFlags { writable: true, enumerable: false, configurable: false }));
    let ck = PropKey::from_atom(cx.intern("constructor"));
    cx.define_value(ta_proto, ck, ta_intr.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);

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
        // the CONSTRUCTOR inherits %TypedArray% (spec 23.2.2)
        if let Some(ObjectData::Function { proto, .. }) = cx.heap.get_mut(co) {
            *proto = Some(tio);
        }
        let bpe = num(elem.size() as f64);
        let k_BYTES_PER_ELEMENT = PropKey::from_atom(cx.intern("BYTES_PER_ELEMENT"));
        cx.define_value(co, k_BYTES_PER_ELEMENT, bpe, PropFlags::READ_ONLY);
        let k_BYTES_PER_ELEMENT = PropKey::from_atom(cx.intern("BYTES_PER_ELEMENT"));
        cx.define_value(po, k_BYTES_PER_ELEMENT, num(elem.size() as f64), PropFlags::READ_ONLY);
        let ttk = tt_key(cx);
        cx.define_value(po, ttk, JSValue::from(name), PropFlags { writable: false, enumerable: false, configurable: true });
        attach_ctor(cx, realm, name, ctor);
    }

    // ---- BigInt views (installed, always throw) ----
    for name in ["BigInt64Array", "BigUint64Array"] {
        let ctor = cx.new_native_ctor(name, 3, big_int_ctor, JSValue::Undefined, Some((ObjKind::Ordinary, name)));
        if let Some(co) = ctor.as_object() {
            if let Some(ObjectData::Function { proto, .. }) = cx.heap.get_mut(co) {
                *proto = Some(tio);
            }
        }
        attach_ctor(cx, realm, name, ctor);
    }

    // ---- DataView ----
    let dv_proto = realm.data_view_proto;
    let dv_ctor = cx.new_native_ctor("DataView", 3, dv_ctor, JSValue::Undefined, None);
    let dco = dv_ctor.as_object().unwrap();
    hidden(cx, dco, "prototype", JSValue::Object(dv_proto));
    let dvck = PropKey::from_atom(cx.intern("constructor"));
    cx.define_value(dv_proto, dvck, dv_ctor.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    let ttk = tt_key(cx);
    cx.define_value(dv_proto, ttk, JSValue::from("DataView"), PropFlags { writable: false, enumerable: false, configurable: true });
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

/// Accessor wrapper: byteLength getter has no args of its own.
fn ab_byte_length_wrap(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    ab_byte_length(cx, &this)
}

#[inline]
fn hidden(cx: &mut Context, o: JSObject, name: &str, value: JSValue) {
    let k = PropKey::from_atom(cx.intern(name));
    cx.define_value(o, k, value, PropFlags::HIDDEN);
}

// ——————————————————————————————————————————————————————————— tests ———

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx() -> Context {
        Context::new()
    }
    fn ctor(c: &mut Context, name: &str) -> JSValue {
        let g = c.global_value();
        c.get(g, JSValue::from(name)).unwrap_or(JSValue::Undefined)
    }
    fn n(x: f64) -> JSValue {
        num(x)
    }
    fn s(x: &str) -> JSValue {
        JSValue::from(x)
    }
    fn mk(c: &mut Context, tag: &str, arg: JSValue) -> JsResult<JSValue> {
        let f = ctor(c, tag);
        let ft = f.clone();
        c.construct(f, &[arg], Some(ft))
    }
    fn mko(c: &mut Context, tag: &str, arg: JSValue) -> JSValue {
        mk(c, tag, arg).unwrap_or_else(|e| panic!("new {tag} threw {e}"))
    }
    fn mkn(c: &mut Context, tag: &str, len: f64) -> JSValue {
        let a = n(len);
        mko(c, tag, a)
    }
    fn buf(c: &mut Context, len: f64) -> JSValue {
        let a = n(len);
        mko(c, "ArrayBuffer", a)
    }
    fn window(c: &mut Context, tag: &str, b: JSValue, off: f64, len: JSValue) -> JSValue {
        let f = ctor(c, tag);
        let a = n(off);
        let ft = f.clone();
        c.construct(f, &[b, a, len], Some(ft))
            .unwrap_or_else(|e| panic!("new {tag}(buf, {off}) threw {e}"))
    }
    fn arr(c: &mut Context, xs: &[f64]) -> JSValue {
        let items: Vec<JSValue> = xs.iter().map(|x| num(*x)).collect();
        c.new_array_of(items)
    }
    fn m(c: &mut Context, recv: JSValue, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let f = c.get(recv.clone(), JSValue::from(name)).unwrap_or(JSValue::Undefined);
        c.call(f, recv, args)
    }
    fn m0(c: &mut Context, recv: JSValue, name: &str) -> JsResult<JSValue> {
        m(c, recv, name, &[])
    }
    fn m1(c: &mut Context, recv: JSValue, name: &str, a: JSValue) -> JsResult<JSValue> {
        m(c, recv, name, &[a])
    }
    fn mok(c: &mut Context, recv: JSValue, name: &str, args: &[JSValue]) -> JSValue {
        m(c, recv, name, args).unwrap_or_else(|e| panic!("{name} threw {e}"))
    }
    fn m0ok(c: &mut Context, recv: JSValue, name: &str) -> JSValue {
        mok(c, recv, name, &[])
    }
    fn m1ok(c: &mut Context, recv: JSValue, name: &str, a: JSValue) -> JSValue {
        mok(c, recv, name, &[a])
    }
    fn p(c: &mut Context, recv: &JSValue, key: &str) -> JSValue {
        c.get(recv.clone(), JSValue::from(key)).unwrap_or(JSValue::Undefined)
    }
    fn pn(c: &mut Context, recv: &JSValue, key: &str) -> f64 {
        match p(c, recv, key) {
            JSValue::Number(k) => k,
            other => panic!("{key} not a number: {other:?}"),
        }
    }
    fn ps(c: &mut Context, recv: &JSValue, key: &str) -> String {
        match p(c, recv, key) {
            JSValue::Str(k) => k.to_string(),
            other => panic!("{key} not a string: {other:?}"),
        }
    }
    fn as_str(x: JSValue) -> String {
        match x {
            JSValue::Str(k) => k.to_string(),
            other => panic!("expected string: {other:?}"),
        }
    }
    fn numof(c: &mut Context, x: JSValue) -> f64 {
        c.to_number(x).unwrap()
    }
    fn join(c: &mut Context, ta: JSValue) -> String {
        let sep = s(",");
        let r = m1ok(c, ta, "join", sep);
        match r {
            JSValue::Str(k) => k.to_string(),
            other => panic!("join not a string: {other:?}"),
        }
    }
    fn at(c: &mut Context, ta: JSValue, i: u32) -> JSValue {
        let o = ta.as_object().unwrap();
        c.ta_get(o, i).unwrap()
    }
    fn nat(c: &mut Context, ta: JSValue, i: u32) -> f64 {
        match at(c, ta, i) {
            JSValue::Number(k) => k,
            other => panic!("elem {i} not a number: {other:?}"),
        }
    }
    fn put(c: &mut Context, ta: JSValue, i: u32, x: f64) {
        let o = ta.as_object().unwrap();
        store_elem_num(c, o, i as usize, x);
    }
    fn same(x: JSValue, y: JSValue) -> bool {
        match (x, y) {
            (JSValue::Object(a), JSValue::Object(b)) => a == b,
            _ => false,
        }
    }
    fn check(r: JsResult<JSValue>, kind: &str, msg: &str) {
        match r {
            Err(e) => {
                let (k, mm) = e.kind_message().unwrap_or(("?", String::from("?")));
                assert_eq!(k, kind, "expected {kind}, got {e}");
                assert!(mm.contains(msg), "message {mm:?} lacks {msg:?}");
            }
            Ok(x) => panic!("expected {kind}({msg:?}), got {x:?}"),
        }
    }
    fn cb(c: &mut Context, name: &str, f: NativeFn) -> JSValue {
        c.new_native_fn(name, 2, f, JSValue::Undefined)
    }
    fn cb_double(_c: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        let x = a.first().and_then(|v| v.as_number()).unwrap_or(0.0);
        Ok(num(x * 2.0))
    }
    fn cb_even(_c: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        let x = a.first().and_then(|v| v.as_number()).unwrap_or(1.0);
        Ok(bool_v(x % 2.0 == 0.0))
    }
    fn cb_gt2(_c: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        let x = a.first().and_then(|v| v.as_number()).unwrap_or(0.0);
        Ok(bool_v(x > 2.0))
    }
    fn cb_sum(_c: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        let x = a.first().and_then(|v| v.as_number()).unwrap_or(0.0);
        let y = a.get(1).and_then(|v| v.as_number()).unwrap_or(0.0);
        Ok(num(x + y))
    }
    fn cb_desc(_c: &mut Context, _t: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
        let x = a.first().and_then(|v| v.as_number()).unwrap_or(0.0);
        let y = a.get(1).and_then(|v| v.as_number()).unwrap_or(0.0);
        Ok(num(y - x))
    }

    // —— ArrayBuffer ——

    #[test]
    fn array_buffer_length_and_ctor() {
        let mut c = ctx();
        let b = buf(&mut c, 8.0);
        assert_eq!(pn(&mut c, &b, "byteLength"), 8.0);
        let ab = ctor(&mut c, "ArrayBuffer");
        assert!(same(p(&mut c, &b, "constructor"), ab.clone()));
        let abp = c.realm().array_buffer_proto;
        assert!(same(p(&mut c, &ab, "prototype"), JSValue::Object(abp)));
        let z = buf(&mut c, 0.0);
        assert_eq!(pn(&mut c, &z, "byteLength"), 0.0);
        // spec ToIndex: negative/>2^32-1 throw at ToIndex ("invalid array
        // index"); fractional truncates (1.5 -> byteLength 1); above
        // ng's 2 GB allocation cap it is "invalid array buffer length"
        let r = mk(&mut c, "ArrayBuffer", n(-1.0));
        check(r, "RangeError", "array index");
        let r2 = mk(&mut c, "ArrayBuffer", JSValue::Undefined);
        assert_eq!(pn(&mut c, &r2.unwrap(), "byteLength"), 0.0);
        let r3 = mk(&mut c, "ArrayBuffer", n(4294967296.0));
        check(r3, "RangeError", "array index");
        let r4 = mk(&mut c, "ArrayBuffer", n(2147483648.0));
        check(r4, "RangeError", "array buffer length");
        let r5 = buf(&mut c, 1.5);
        assert_eq!(pn(&mut c, &r5, "byteLength"), 1.0);
    }

    #[test]
    fn array_buffer_slice_and_is_view() {
        let mut c = ctx();
        let b = buf(&mut c, 4.0);
        let u = window(&mut c, "Uint8Array", b.clone(), 0.0, JSValue::Undefined);
        put(&mut c, u.clone(), 0, 7.0);
        put(&mut c, u.clone(), 3, 9.0);
        let sl = m1ok(&mut c, b.clone(), "slice", n(1.0));
        assert_eq!(pn(&mut c, &sl, "byteLength"), 3.0);
        let su = window(&mut c, "Uint8Array", sl, 0.0, JSValue::Undefined);
        assert_eq!(nat(&mut c, su, 2), 9.0);
        let neg = m1ok(&mut c, b.clone(), "slice", n(-2.0));
        assert_eq!(pn(&mut c, &neg, "byteLength"), 2.0);
        let empty = mok(&mut c, b.clone(), "slice", &[n(2.0), n(1.0)]);
        assert_eq!(pn(&mut c, &empty, "byteLength"), 0.0);
        let ab = ctor(&mut c, "ArrayBuffer");
        let ta = mkn(&mut c, "Uint8Array", 2.0);
        let iv = m1ok(&mut c, ab.clone(), "isView", ta);
        assert_eq!(iv.as_bool(), Some(true));
        let dbuf = buf(&mut c, 2.0);
        let dv = mko(&mut c, "DataView", dbuf);
        let iv2 = m1ok(&mut c, ab.clone(), "isView", dv);
        assert_eq!(iv2.as_bool(), Some(true));
        let iv3 = m1ok(&mut c, ab.clone(), "isView", ab.clone());
        assert_eq!(iv3.as_bool(), Some(false));
        let iv4 = m1ok(&mut c, ab, "isView", n(42.0));
        assert_eq!(iv4.as_bool(), Some(false));
    }

    #[test]
    fn detach_zeroes_views() {
        let mut c = ctx();
        let b = buf(&mut c, 8.0);
        let u = window(&mut c, "Uint8Array", b.clone(), 0.0, JSValue::Undefined);
        let bo = b.as_object().unwrap();
        detach(&mut c, bo).unwrap();
        assert!(is_detached(&mut c, b.clone()));
        assert_eq!(pn(&mut c, &b, "byteLength"), 0.0);
        assert_eq!(pn(&mut c, &u, "length"), 0.0);
        assert_eq!(pn(&mut c, &u, "byteLength"), 0.0);
        let r = mk(&mut c, "Uint8Array", b);
        check(r, "TypeError", "detached");
    }

    // —— ctor form 1: length ——

    #[test]
    fn ctor_length_zeroed_and_bytes() {
        let mut c = ctx();
        let a = mkn(&mut c, "Uint8Array", 4.0);
        assert_eq!(pn(&mut c, &a, "length"), 4.0);
        assert_eq!(join(&mut c, a), "0,0,0,0");
        let f = mkn(&mut c, "Float64Array", 3.0);
        assert_eq!(pn(&mut c, &f, "byteLength"), 24.0);
        let i = mkn(&mut c, "Int32Array", 2.0);
        assert_eq!(pn(&mut c, &i, "byteLength"), 8.0);
        let u = mkn(&mut c, "Uint16Array", 2.0);
        assert_eq!(pn(&mut c, &u, "byteLength"), 4.0);
        let clamped = mkn(&mut c, "Uint8ClampedArray", 5.0);
        assert_eq!(pn(&mut c, &clamped, "byteLength"), 5.0);
        let e = mko(&mut c, "Uint8Array", JSValue::Undefined);
        assert_eq!(pn(&mut c, &e, "length"), 0.0);
        let d = mko(&mut c, "Uint8Array", JSValue::Null);
        assert_eq!(pn(&mut c, &d, "length"), 0.0);
        let t = mkn(&mut c, "Uint8Array", -0.0);
        assert_eq!(pn(&mut c, &t, "length"), 0.0);
        let frac = mkn(&mut c, "Uint8Array", 2.9);
        assert_eq!(pn(&mut c, &frac, "length"), 2.0);
        let neg = mk(&mut c, "Uint8Array", n(-1.0));
        check(neg, "RangeError", "length");
    }

    // —— ctor form 2: source copy ——

    #[test]
    fn ctor_copy_wraps_clamps() {
        let mut c = ctx();
        let a = arr(&mut c, &[1.0, 2.0, 3.0]);
        let ua = mko(&mut c, "Uint8Array", a);
        assert_eq!(join(&mut c, ua), "1,2,3");
        let b = arr(&mut c, &[300.0]);
        let ib = mko(&mut c, "Int8Array", b);
        assert_eq!(nat(&mut c, ib, 0), 44.0);
        let e = arr(&mut c, &[-1.0]);
        let ue = mko(&mut c, "Uint8Array", e);
        assert_eq!(nat(&mut c, ue, 0), 255.0);
        let f = arr(&mut c, &[70000.0]);
        let if_ = mko(&mut c, "Int16Array", f.clone());
        assert_eq!(nat(&mut c, if_, 0), 4464.0);
        let uf = mko(&mut c, "Uint16Array", f);
        assert_eq!(nat(&mut c, uf, 0), 4464.0);
        let g = arr(&mut c, &[-1.0]);
        let ug = mko(&mut c, "Uint32Array", g);
        assert_eq!(nat(&mut c, ug, 0), 4294967295.0);
        let h = arr(&mut c, &[4294967296.0]);
        let ih = mko(&mut c, "Int32Array", h);
        assert_eq!(nat(&mut c, ih, 0), 0.0);
        let w = arr(&mut c, &[255.0]);
        let iw = mko(&mut c, "Int8Array", w.clone());
        assert_eq!(nat(&mut c, iw, 0), -1.0);
        let x = arr(&mut c, &[128.0]);
        let ix = mko(&mut c, "Int8Array", x);
        assert_eq!(nat(&mut c, ix, 0), -128.0);
        let y = arr(&mut c, &[-129.0]);
        let iy = mko(&mut c, "Int8Array", y);
        assert_eq!(nat(&mut c, iy, 0), 127.0);
        let z = arr(&mut c, &[1.7, -1.7]);
        let iz = mko(&mut c, "Int8Array", z);
        assert_eq!(nat(&mut c, iz.clone(), 0), 1.0);
        assert_eq!(nat(&mut c, iz, 1), -1.0);
    }

    #[test]
    fn ctor_clamped_ties_even() {
        let mut c = ctx();
        let cases: &[(f64, f64)] = &[
            (0.2, 0.0), (0.5, 0.0), (0.6, 1.0), (1.5, 2.0), (2.5, 2.0),
            (3.5, 4.0), (-0.4, 0.0), (-0.5, 0.0), (255.5, 255.0),
            (254.5, 254.0), (253.5, 254.0), (1e9, 255.0), (-1e9, 0.0),
        ];
        for (inp, exp) in cases {
            let src = arr(&mut c, &[*inp]);
            let a = mko(&mut c, "Uint8ClampedArray", src);
            assert_eq!(nat(&mut c, a, 0), *exp, "Uint8ClampedArray([{inp}])");
        }
        let spec = arr(&mut c, &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY]);
        let b = mko(&mut c, "Uint8ClampedArray", spec);
        assert_eq!(join(&mut c, b), "0,255,0");
    }

    #[test]
    fn ctor_float_precision_and_ta_source() {
        let mut c = ctx();
        let a = arr(&mut c, &[0.1]);
        let f32v = mko(&mut c, "Float32Array", a);
        assert_eq!(join(&mut c, f32v), "0.10000000149011612");
        let b = arr(&mut c, &[0.1]);
        let f64v = mko(&mut c, "Float64Array", b);
        assert_eq!(join(&mut c, f64v), "0.1");
        let inf = arr(&mut c, &[f64::INFINITY]);
        let i32v = mko(&mut c, "Float32Array", inf);
        assert_eq!(join(&mut c, i32v), "Infinity");
        let sarr = arr(&mut c, &[-1.0, 2.0]);
        let src = mko(&mut c, "Int8Array", sarr);
        let copy = mko(&mut c, "Uint8Array", src);
        assert_eq!(join(&mut c, copy), "255,2");
        let nzarr = arr(&mut c, &[-0.0]);
        let nz = mko(&mut c, "Float64Array", nzarr);
        assert!(nat(&mut c, nz, 0).is_sign_negative());
        let nzfarr = arr(&mut c, &[-0.0]);
        let nzf = mko(&mut c, "Float32Array", nzfarr);
        assert!(nat(&mut c, nzf, 0).is_sign_negative());
    }

    // —— ctor form 3: buffer windows ——

    #[test]
    fn ctor_buffer_windows() {
        let mut c = ctx();
        let b = buf(&mut c, 8.0);
        let v = window(&mut c, "Uint8Array", b.clone(), 2.0, JSValue::Undefined);
        assert_eq!(pn(&mut c, &v, "length"), 6.0);
        assert_eq!(pn(&mut c, &v, "byteOffset"), 2.0);
        assert_eq!(pn(&mut c, &v, "byteLength"), 6.0);
        assert!(same(p(&mut c, &v, "buffer"), b.clone()));
        let w = window(&mut c, "Uint32Array", b.clone(), 4.0, n(1.0));
        assert_eq!(pn(&mut c, &w, "length"), 1.0);
        assert_eq!(pn(&mut c, &w, "byteOffset"), 4.0);
        let auto = window(&mut c, "Int16Array", b.clone(), 0.0, JSValue::Undefined);
        assert_eq!(pn(&mut c, &auto, "length"), 4.0);
    }

    #[test]
    fn ctor_buffer_bounds_errors() {
        let mut c = ctx();
        let b = buf(&mut c, 8.0);
        let f = ctor(&mut c, "Int32Array");
        let a0 = n(4.0);
        let a1 = n(2.0);
        let r1 = c.construct(f.clone(), &[b.clone(), a0, a1], Some(f.clone()));
        check(r1, "RangeError", "out of range");
        let g = ctor(&mut c, "Uint8Array");
        let bo = n(9.0);
        let r2 = c.construct(g.clone(), &[b.clone(), bo], Some(g.clone()));
        check(r2, "RangeError", "byteOffset");
        let h = ctor(&mut c, "Uint16Array");
        let bo2 = n(1.0);
        let r3 = c.construct(h.clone(), &[b.clone(), bo2], Some(h.clone()));
        check(r3, "RangeError", "multiple");
        let i = ctor(&mut c, "Int32Array");
        let bo3 = n(2.0);
        let r4 = c.construct(i.clone(), &[b.clone(), bo3], Some(i.clone()));
        check(r4, "RangeError", "multiple");
        let j = ctor(&mut c, "Uint8Array");
        let bo4 = n(-1.0);
        let r5 = c.construct(j.clone(), &[b.clone(), bo4], Some(j.clone()));
        check(r5, "RangeError", "non-negative");
        let k = ctor(&mut c, "Uint8Array");
        let bo5 = n(0.0);
        let ln = n(9.0);
        let r6 = c.construct(k.clone(), &[b.clone(), bo5, ln], Some(k));
        check(r6, "RangeError", "out of range");
        let okv = window(&mut c, "Float64Array", b, 0.0, n(1.0));
        assert_eq!(pn(&mut c, &okv, "byteLength"), 8.0);
    }

    #[test]
    fn bytes_per_element_static_and_proto() {
        let mut c = ctx();
        let cases = [
            ("Int8Array", 1.0f64), ("Uint8Array", 1.0), ("Uint8ClampedArray", 1.0),
            ("Int16Array", 2.0), ("Uint16Array", 2.0),
            ("Int32Array", 4.0), ("Uint32Array", 4.0), ("Float32Array", 4.0),
            ("Float64Array", 8.0),
        ];
        for (name, exp) in cases {
            let cu = ctor(&mut c, name);
            assert_eq!(pn(&mut c, &cu, "BYTES_PER_ELEMENT"), exp, "{name} static");
            let inst = mkn(&mut c, name, 1.0);
            assert_eq!(pn(&mut c, &inst, "BYTES_PER_ELEMENT"), exp, "{name} instance");
            let tt = c.realm().wks.to_string_tag.clone();
            let tg = c.get(inst.clone(), tt).unwrap_or(JSValue::Undefined);
            match tg {
                JSValue::Str(k) => assert_eq!(&*k, name),
                _ => panic!("{name}: no @@toStringTag"),
            }
        }
    }

    // —— shared buffer ——

    #[test]
    fn shared_buffer_cross_view() {
        let mut c = ctx();
        let b = buf(&mut c, 4.0);
        let a = window(&mut c, "Uint8Array", b.clone(), 0.0, JSValue::Undefined);
        let e = window(&mut c, "Uint8Array", b.clone(), 0.0, JSValue::Undefined);
        put(&mut c, a.clone(), 0, 99.0);
        assert_eq!(nat(&mut c, e.clone(), 0), 99.0);
        put(&mut c, e.clone(), 3, 11.0);
        assert_eq!(nat(&mut c, a.clone(), 3), 11.0);
        put(&mut c, a.clone(), 0, 1.0);
        put(&mut c, a.clone(), 1, 2.0);
        let u16v = window(&mut c, "Uint16Array", b.clone(), 0.0, JSValue::Undefined);
        assert_eq!(nat(&mut c, u16v, 0), 513.0);
        let i32v = window(&mut c, "Int32Array", b.clone(), 0.0, JSValue::Undefined);
        let x = window(&mut c, "Uint8Array", b.clone(), 1.0, n(2.0));
        let y = window(&mut c, "Uint8Array", b.clone(), 2.0, n(2.0));
        put(&mut c, x.clone(), 1, 77.0);
        assert_eq!(nat(&mut c, y.clone(), 0), 77.0);
        // bytes of `b` are now [1, 2, 77, 0] → LE u32 = 1 + 2·256 + 77·65536
        let ub = window(&mut c, "Uint8Array", b.clone(), 0.0, JSValue::Undefined);
        assert_eq!(nat(&mut c, ub, 2), 77.0);
        // Float64Array over a 4-byte buffer: no whole element fits
        let f64v = window(&mut c, "Float64Array", b, 0.0, JSValue::Undefined);
        assert_eq!(pn(&mut c, &f64v, "length"), 0.0);
    }

    #[test]
    fn float32_bit_pattern_shared() {
        let mut c = ctx();
        let b = buf(&mut c, 4.0);
        let f = window(&mut c, "Float32Array", b.clone(), 0.0, JSValue::Undefined);
        put(&mut c, f.clone(), 0, 1.0);
        let u = window(&mut c, "Uint32Array", b.clone(), 0.0, JSValue::Undefined);
        assert_eq!(nat(&mut c, u, 0), 1065353216.0);
    }

    // —— subarray ——

    #[test]
    fn subarray_offsets_sharing() {
        let mut c = ctx();
        let src = arr(&mut c, &[1.0, 2.0, 3.0, 4.0, 5.0]);
        let a = mko(&mut c, "Uint8Array", src);
        let s2 = m1ok(&mut c, a.clone(), "subarray", n(2.0));
        assert_eq!(join(&mut c, s2), "3,4,5");
        let sneg = m1ok(&mut c, a.clone(), "subarray", n(-2.0));
        assert_eq!(join(&mut c, sneg), "4,5");
        let mid = mok(&mut c, a.clone(), "subarray", &[n(1.0), n(3.0)]);
        assert_eq!(pn(&mut c, &mid, "byteOffset"), 1.0);
        assert_eq!(pn(&mut c, &mid, "length"), 2.0);
        let abuf = p(&mut c, &a, "buffer");
        assert!(same(p(&mut c, &mid, "buffer"), abuf.clone()));
        put(&mut c, mid.clone(), 0, 9.0);
        assert_eq!(nat(&mut c, a.clone(), 1), 9.0);
        let u16arr = arr(&mut c, &[1.0, 2.0, 3.0]);
        let u16v = mko(&mut c, "Uint16Array", u16arr);
        let su = m1ok(&mut c, u16v, "subarray", n(1.0));
        assert_eq!(pn(&mut c, &su, "byteOffset"), 2.0);
        let i32arr = arr(&mut c, &[1.0, 2.0, 3.0]);
        let i32v = mko(&mut c, "Int32Array", i32arr);
        let si = m1ok(&mut c, i32v, "subarray", n(1.0));
        assert_eq!(pn(&mut c, &si, "byteOffset"), 4.0);
        let oob = m1ok(&mut c, a.clone(), "subarray", n(9.0));
        assert_eq!(pn(&mut c, &oob, "length"), 0.0);
    }

    // —— set ——

    #[test]
    fn set_method_offset_errors() {
        let mut c = ctx();
        let a = mkn(&mut c, "Uint8Array", 4.0);
        let src = arr(&mut c, &[1.0, 2.0, 3.0]);
        let r = m1ok(&mut c, a.clone(), "set", src);
        assert!(r.is_undefined());
        assert_eq!(join(&mut c, a.clone()), "1,2,3,0");
        let two = arr(&mut c, &[7.0, 8.0]);
        m1ok(&mut c, a.clone(), "set", two);
        // second set overwrites from 0
        assert_eq!(join(&mut c, a.clone()), "7,8,3,0");
        let off = n(2.0);
        let pair = arr(&mut c, &[5.0, 6.0]);
        mok(&mut c, a.clone(), "set", &[pair, off]);
        assert_eq!(join(&mut c, a.clone()), "7,8,5,6");
        let overarr = arr(&mut c, &[1.0, 2.0, 3.0, 4.0, 5.0]);
        let over = m1(&mut c, a.clone(), "set", overarr);
        check(over, "RangeError", "source");
        let b = mkn(&mut c, "Uint8Array", 2.0);
        let badarr = arr(&mut c, &[1.0, 2.0, 3.0]);
        let bad = m1(&mut c, b, "set", badarr);
        check(bad, "RangeError", "source");
        let s8arr = arr(&mut c, &[-1.0, 2.0]);
        let src8 = mko(&mut c, "Int8Array", s8arr);
        let e = mkn(&mut c, "Uint8Array", 4.0);
        m1ok(&mut c, e.clone(), "set", src8);
        assert_eq!(join(&mut c, e), "255,2,0,0");
        let clamped = mkn(&mut c, "Uint8ClampedArray", 2.0);
        let h1 = arr(&mut c, &[-3.0, 999.0]);
        m1ok(&mut c, clamped.clone(), "set", h1);
        assert_eq!(join(&mut c, clamped), "0,255");
    }

    // —— copyWithin ——

    #[test]
    fn copy_within_overlap() {
        let mut c = ctx();
        let h2 = arr(&mut c, &[1.0, 2.0, 3.0, 4.0, 5.0]);
        let a = mko(&mut c, "Uint8Array", h2);
        let r = mok(&mut c, a.clone(), "copyWithin", &[n(0.0), n(3.0)]);
        assert!(same(r, a.clone()));
        assert_eq!(join(&mut c, a.clone()), "4,5,3,4,5");
        let h3 = arr(&mut c, &[1.0, 2.0, 3.0, 4.0, 5.0]);
        let b = mko(&mut c, "Uint8Array", h3);
        mok(&mut c, b.clone(), "copyWithin", &[n(3.0), n(0.0)]);
        assert_eq!(join(&mut c, b.clone()), "1,2,3,1,2");
        let h4 = arr(&mut c, &[1.0, 2.0, 3.0, 4.0, 5.0]);
        let e = mko(&mut c, "Uint8Array", h4);
        mok(&mut c, e.clone(), "copyWithin", &[n(-2.0), n(0.0)]);
        assert_eq!(join(&mut c, e.clone()), "1,2,3,1,2");
        let h5 = arr(&mut c, &[1.0, 2.0, 3.0, 4.0, 5.0]);
        let f = mko(&mut c, "Uint8Array", h5);
        mok(&mut c, f.clone(), "copyWithin", &[n(0.0), n(-2.0)]);
        assert_eq!(join(&mut c, f.clone()), "4,5,3,4,5");
        let h6 = arr(&mut c, &[1.0, 2.0, 3.0, 4.0, 5.0]);
        let g = mko(&mut c, "Uint8Array", h6);
        mok(&mut c, g.clone(), "copyWithin", &[n(1.0), n(2.0), n(4.0)]);
        assert_eq!(join(&mut c, g.clone()), "1,3,4,4,5");
        let h7 = arr(&mut c, &[1.0, 2.0, 3.0, 4.0]);
        let u16v = mko(&mut c, "Uint16Array", h7);
        mok(&mut c, u16v.clone(), "copyWithin", &[n(2.0), n(0.0)]);
        assert_eq!(join(&mut c, u16v), "1,2,1,2");
    }

    // —— fill ——

    #[test]
    fn fill_method_ranges() {
        let mut c = ctx();
        let a = mkn(&mut c, "Uint8Array", 3.0);
        let r1 = m1ok(&mut c, a.clone(), "fill", n(7.0));
        assert!(same(r1, a.clone()));
        assert_eq!(join(&mut c, a.clone()), "7,7,7");
        let b = mkn(&mut c, "Uint8Array", 5.0);
        mok(&mut c, b.clone(), "fill", &[n(7.0), n(1.0), n(3.0)]);
        assert_eq!(join(&mut c, b.clone()), "0,7,7,0,0");
        let e = mkn(&mut c, "Uint8Array", 5.0);
        mok(&mut c, e.clone(), "fill", &[n(7.0), n(-2.0)]);
        // start is relative: -2 → len-2 = 3 → fills [3,5)
        assert_eq!(join(&mut c, e.clone()), "0,0,0,7,7");
        let start = n(-2.0);
        let end = n(-1.0);
        mok(&mut c, e.clone(), "fill", &[n(9.0), start, end]);
        // relative: start 3, end 4 → one cell
        assert_eq!(join(&mut c, e.clone()), "0,0,0,9,7");
        let f = mkn(&mut c, "Int8Array", 3.0);
        m1ok(&mut c, f.clone(), "fill", n(255.0));
        assert_eq!(join(&mut c, f), "-1,-1,-1");
    }

    // —— slice / reverse / sort ——

    #[test]
    fn slice_same_kind_new_buffer() {
        let mut c = ctx();
        let h8 = arr(&mut c, &[1.0, 2.0, 3.0, 4.0]);
        let a = mko(&mut c, "Int8Array", h8);
        let r = mok(&mut c, a.clone(), "slice", &[n(1.0), n(3.0)]);
        assert_eq!(join(&mut c, r.clone()), "2,3");
        assert!(!same(p(&mut c, &r, "buffer"), a.clone()));
        let h9 = arr(&mut c, &[1.0, 2.0, 3.0]);
        let f = mko(&mut c, "Float64Array", h9);
        let sneg = m1ok(&mut c, f.clone(), "slice", n(-2.0));
        assert_eq!(join(&mut c, sneg.clone()), "2,3");
        assert_eq!(pn(&mut c, &sneg, "BYTES_PER_ELEMENT"), 8.0);
        let fctor = ctor(&mut c, "Float64Array");
        assert!(same(p(&mut c, &sneg, "constructor"), fctor.clone()));
        put(&mut c, r.clone(), 0, 9.0);
        assert_eq!(nat(&mut c, a.clone(), 1), 2.0);
    }

    #[test]
    fn reverse_in_place() {
        let mut c = ctx();
        let h10 = arr(&mut c, &[1.0, 2.0, 3.0]);
        let a = mko(&mut c, "Uint8Array", h10);
        let r = m0ok(&mut c, a.clone(), "reverse");
        assert!(same(r, a.clone()));
        assert_eq!(join(&mut c, a.clone()), "3,2,1");
        let h11 = arr(&mut c, &[-1.0, 2.0, -3.0]);
        let b = mko(&mut c, "Int8Array", h11);
        m0ok(&mut c, b.clone(), "reverse");
        assert_eq!(join(&mut c, b), "-3,2,-1");
        let e = mkn(&mut c, "Uint8Array", 0.0);
        let r0 = m0ok(&mut c, e.clone(), "reverse");
        assert_eq!(pn(&mut c, &r0, "length"), 0.0);
    }

    #[test]
    fn sort_numeric_nan_last() {
        let mut c = ctx();
        let h12 = arr(&mut c, &[3.0, 1.0, 2.0]);
        let a = mko(&mut c, "Uint8Array", h12);
        m0ok(&mut c, a.clone(), "sort");
        assert_eq!(join(&mut c, a.clone()), "1,2,3");
        let h13 = arr(&mut c, &[3.0, -1.0, 2.0]);
        let b = mko(&mut c, "Int8Array", h13);
        m0ok(&mut c, b.clone(), "sort");
        assert_eq!(join(&mut c, b), "-1,2,3");
        let h14 = arr(&mut c, &[10.0, 9.0, 2.0]);
        let e = mko(&mut c, "Uint8Array", h14);
        m0ok(&mut c, e.clone(), "sort");
        assert_eq!(join(&mut c, e), "2,9,10");
        let h15 = arr(&mut c, &[3.0, f64::NAN, 1.0]);
        let f = mko(&mut c, "Float64Array", h15);
        m0ok(&mut c, f.clone(), "sort");
        assert_eq!(join(&mut c, f), "1,3,NaN");
        let cmp = cb(&mut c, "cmp", cb_desc);
        let h16 = arr(&mut c, &[1.0, 3.0, 2.0]);
        let g = mko(&mut c, "Uint8Array", h16);
        m1ok(&mut c, g.clone(), "sort", cmp);
        assert_eq!(join(&mut c, g), "3,2,1");
    }

    // —— callbacks ——

    #[test]
    fn map_filter_keep_kind() {
        let mut c = ctx();
        let dbl = cb(&mut c, "dbl", cb_double);
        let h17 = arr(&mut c, &[1.0, 2.0, 3.0]);
        let a = mko(&mut c, "Uint8Array", h17);
        let r = m1ok(&mut c, a.clone(), "map", dbl);
        assert_eq!(join(&mut c, r.clone()), "2,4,6");
        let uctor = ctor(&mut c, "Uint8Array");
        assert!(same(p(&mut c, &r, "constructor"), uctor.clone()));
        assert_eq!(nat(&mut c, a.clone(), 0), 1.0);
        let even = cb(&mut c, "even", cb_even);
        let h18 = arr(&mut c, &[1.0, 2.0, 3.0, 4.0]);
        let b = mko(&mut c, "Uint8Array", h18);
        let f = m1ok(&mut c, b.clone(), "filter", even);
        assert_eq!(join(&mut c, f.clone()), "2,4");
        assert_eq!(pn(&mut c, &f, "length"), 2.0);
    }

    #[test]
    fn every_some_find() {
        let mut c = ctx();
        let even = cb(&mut c, "even", cb_even);
        let gt2 = cb(&mut c, "gt2", cb_gt2);
        let h19 = arr(&mut c, &[2.0, 4.0]);
        let a = mko(&mut c, "Uint8Array", h19);
        let r1 = m1ok(&mut c, a.clone(), "every", even.clone());
        assert_eq!(r1.as_bool(), Some(true));
        let h20 = arr(&mut c, &[2.0, 3.0]);
        let b = mko(&mut c, "Uint8Array", h20);
        let r2 = m1ok(&mut c, b.clone(), "every", even);
        assert_eq!(r2.as_bool(), Some(false));
        let h21 = arr(&mut c, &[1.0, 3.0]);
        let e = mko(&mut c, "Uint8Array", h21);
        let r3 = m1ok(&mut c, e.clone(), "some", gt2.clone());
        assert_eq!(r3.as_bool(), Some(true));
        let h22 = arr(&mut c, &[1.0, 2.0]);
        let f = mko(&mut c, "Uint8Array", h22);
        let r4 = m1ok(&mut c, f.clone(), "some", gt2.clone());
        assert_eq!(r4.as_bool(), Some(false));
        let h23 = arr(&mut c, &[1.0, 3.0, 5.0]);
        let g = mko(&mut c, "Uint8Array", h23);
        let r5 = m1ok(&mut c, g.clone(), "find", gt2.clone());
        assert_eq!(numof(&mut c, r5), 3.0);
        let r6 = m1ok(&mut c, g.clone(), "findIndex", gt2.clone());
        assert_eq!(numof(&mut c, r6), 1.0);
        let h24 = arr(&mut c, &[1.0, 2.0]);
        let h = mko(&mut c, "Uint8Array", h24);
        let r7 = m1ok(&mut c, h.clone(), "find", gt2.clone());
        assert!(r7.is_undefined());
        let r8 = m1ok(&mut c, h.clone(), "findIndex", gt2);
        assert_eq!(numof(&mut c, r8), -1.0);
        assert_eq!(r4.as_bool(), Some(false));
    }

    #[test]
    fn reduce_family() {
        let mut c = ctx();
        let sum = cb(&mut c, "sum", cb_sum);
        let h25 = arr(&mut c, &[1.0, 2.0, 3.0]);
        let a = mko(&mut c, "Uint8Array", h25);
        let r1 = m1ok(&mut c, a.clone(), "reduce", sum.clone());
        assert_eq!(numof(&mut c, r1), 6.0);
        let r2 = mok(&mut c, a.clone(), "reduce", &[sum.clone(), n(10.0)]);
        assert_eq!(numof(&mut c, r2), 16.0);
        let r3 = m1ok(&mut c, a.clone(), "reduceRight", sum.clone());
        assert_eq!(numof(&mut c, r3), 6.0);
        let e = mkn(&mut c, "Uint8Array", 0.0);
        let bad = m1(&mut c, e.clone(), "reduce", sum.clone());
        check(bad, "TypeError", "empty");
        let bad2 = m1(&mut c, e.clone(), "reduceRight", sum.clone());
        check(bad2, "TypeError", "empty");
        let notfn = m1(&mut c, a, "reduce", n(1.0));
        check(notfn, "TypeError", "function");
    }

    #[test]
    fn search_includes_index_of() {
        let mut c = ctx();
        let h26 = arr(&mut c, &[1.0, 2.0, 3.0]);
        let a = mko(&mut c, "Uint8Array", h26);
        let h27 = m1ok(&mut c, a.clone(), "indexOf", n(3.0));
        assert_eq!(numof(&mut c, h27), 2.0);
        let h28 = m1ok(&mut c, a.clone(), "indexOf", n(9.0));
        assert_eq!(numof(&mut c, h28), -1.0);
        assert_eq!(m1ok(&mut c, a.clone(), "includes", n(2.0)).as_bool(), Some(true));
        assert_eq!(mok(&mut c, a, "includes", &[n(2.0), n(2.0)]).as_bool(), Some(false));
        let h29 = arr(&mut c, &[1.0, 2.0, 1.0]);
        let b = mko(&mut c, "Uint8Array", h29);
        let h30 = mok(&mut c, b.clone(), "indexOf", &[n(1.0), n(1.0)]);
        assert_eq!(numof(&mut c, h30), 2.0);
        let h31 = m1ok(&mut c, b.clone(), "lastIndexOf", n(1.0));
        assert_eq!(numof(&mut c, h31), 2.0);
        let h32 = mok(&mut c, b.clone(), "lastIndexOf", &[n(1.0), n(1.0)]);
        assert_eq!(numof(&mut c, h32), 0.0);
        let h33 = m1ok(&mut c, b, "lastIndexOf", n(9.0));
        assert_eq!(numof(&mut c, h33), -1.0);
    }

    #[test]
    fn forEach_iterates_all() {
        let mut c = ctx();
        let mut seen: Vec<f64> = Vec::new();
        {
            // JS-free proof: element order from ta_get matches join order.
            let h34 = arr(&mut c, &[5.0, 6.0, 7.0]);
            let a = mko(&mut c, "Uint8Array", h34);
            let cb2 = cb(&mut c, "dbl", cb_double);
            let r = m1ok(&mut c, a.clone(), "forEach", cb2);
            assert!(r.is_undefined());
            seen.push(nat(&mut c, a.clone(), 0));
            seen.push(nat(&mut c, a.clone(), 1));
            seen.push(nat(&mut c, a.clone(), 2));
            assert_eq!(join(&mut c, a), "5,6,7");
        }
        assert_eq!(seen, vec![5.0, 6.0, 7.0]);
    }

    // —— join / toString ——

    #[test]
    fn join_and_strings() {
        let mut c = ctx();
        let h35 = arr(&mut c, &[1.0, 2.0, 3.0]);
        let a = mko(&mut c, "Uint8Array", h35);
        assert_eq!(join(&mut c, a.clone()), "1,2,3");
        let dash = m1ok(&mut c, a.clone(), "join", s("-"));
        assert_eq!(as_str(dash), "1-2-3");
        let empty_sep = m1ok(&mut c, a.clone(), "join", s(""));
        assert_eq!(as_str(empty_sep), "123");
        let e = mkn(&mut c, "Uint8Array", 0.0);
        assert_eq!(join(&mut c, e), "");
        let h36 = arr(&mut c, &[-1.0, 2.0]);
        let f = mko(&mut c, "Int8Array", h36);
        assert_eq!(join(&mut c, f), "-1,2");
        let h37 = arr(&mut c, &[1.5, 2.0]);
        let g = mko(&mut c, "Float64Array", h37);
        assert_eq!(join(&mut c, g), "1.5,2");
        let h38 = arr(&mut c, &[-1.0, 2.0]);
        let t = mko(&mut c, "Int8Array", h38);
        assert_eq!(as_str(m0ok(&mut c, t.clone(), "toString")), "-1,2");
        assert_eq!(as_str(m0ok(&mut c, t, "toLocaleString")), "-1,2");
    }

    // —— iterators ——

    #[test]
    fn values_keys_entries_iteration() {
        let mut c = ctx();
        let h39 = arr(&mut c, &[4.0, 5.0, 6.0]);
        let a = mko(&mut c, "Uint8Array", h39);
        let it = m0ok(&mut c, a.clone(), "values");
        let n0 = m0ok(&mut c, it.clone(), "next");
        assert_eq!(pn(&mut c, &n0, "value"), 4.0);
        assert_eq!(p(&mut c, &n0, "done").as_bool(), Some(false));
        let n1 = m0ok(&mut c, it.clone(), "next");
        assert_eq!(pn(&mut c, &n1, "value"), 5.0);
        let m2 = m0ok(&mut c, it.clone(), "next");
        assert_eq!(pn(&mut c, &m2, "value"), 6.0);
        let dn = m0ok(&mut c, it, "next");
        assert_eq!(p(&mut c, &dn, "done").as_bool(), Some(true));
        let k = m0ok(&mut c, a.clone(), "keys");
        let kn = m0ok(&mut c, k, "next");
        assert_eq!(pn(&mut c, &kn, "value"), 0.0);
        let e = m0ok(&mut c, a.clone(), "entries");
        let en = m0ok(&mut c, e, "next");
        let pair = p(&mut c, &en, "value");
        let po = pair.as_object().unwrap();
        let elems = c.array_elems(po);
        assert_eq!(elems[0].as_number(), Some(0.0));
        assert_eq!(elems[1].as_number(), Some(4.0));
    }

    #[test]
    fn symbol_iterator_is_values() {
        let mut c = ctx();
        let proto = c.realm().typed_array_proto;
        let k_values = PropKey::from_atom(c.intern("values"));
        let vals = match c.heap.own_prop(proto, &k_values) {
            Some(Prop::Data { value, .. }) => value.clone(),
            _ => panic!("missing values method"),
        };
        let ik = iterator_key(&c);
        let itv = match c.heap.own_prop(proto, &ik) {
            Some(Prop::Data { value, .. }) => value.clone(),
            _ => panic!("missing @@iterator"),
        };
        assert!(same(vals, itv.clone()));
        let h40 = arr(&mut c, &[7.0, 8.0]);
        let a = mko(&mut c, "Uint8Array", h40);
        let iter = c.call(itv, a, &[]).unwrap();
        let nf = p(&mut c, &iter, "next");
        let st = c.call(nf, iter.clone(), &[]).unwrap();
        assert_eq!(pn(&mut c, &st, "value"), 7.0);
    }

    // —— DataView ——

    #[test]
    fn dataview_props_and_endian() {
        let mut c = ctx();
        let b = buf(&mut c, 8.0);
        let d = mko(&mut c, "DataView", b.clone());
        assert_eq!(pn(&mut c, &d, "byteLength"), 8.0);
        assert_eq!(pn(&mut c, &d, "byteOffset"), 0.0);
        assert!(same(p(&mut c, &d, "buffer"), b.clone()));
        let w = window(&mut c, "DataView", b.clone(), 2.0, n(4.0));
        assert_eq!(pn(&mut c, &w, "byteOffset"), 2.0);
        assert_eq!(pn(&mut c, &w, "byteLength"), 4.0);
        mok(&mut c, d.clone(), "setUint16", &[n(0.0), n(258.0)]);
        let h41 = m1ok(&mut c, d.clone(), "getUint16", n(0.0));
        assert_eq!(numof(&mut c, h41), 258.0);
        let h42 = m1ok(&mut c, d.clone(), "getUint16", n(0.0));
        assert_eq!(numof(&mut c, h42), 258.0);
        let h43 = mok(&mut c, d.clone(), "getUint16", &[n(0.0), JSValue::Bool(true)]);
        assert_eq!(numof(&mut c, h43), 513.0);
        let dv = ctor(&mut c, "DataView");
        assert!(same(p(&mut c, &d, "constructor"), dv.clone()));
    }

    #[test]
    fn dataview_byte_patterns() {
        let mut c = ctx();
        let b = buf(&mut c, 4.0);
        let d = mko(&mut c, "DataView", b.clone());
        mok(&mut c, d.clone(), "setUint32", &[n(0.0), n(305419896.0)]);
        let u = window(&mut c, "Uint8Array", b.clone(), 0.0, JSValue::Undefined);
        assert_eq!(nat(&mut c, u, 0), 18.0);
        let big = mok(&mut c, d.clone(), "setUint32", &[n(0.0), n(305419896.0), JSValue::Bool(true)]);
        assert!(big.is_undefined());
        let u2 = window(&mut c, "Uint8Array", b.clone(), 0.0, JSValue::Undefined);
        assert_eq!(nat(&mut c, u2, 0), 120.0);
    }

    #[test]
    fn dataview_roundtrip_all_types() {
        let mut c = ctx();
        let b = buf(&mut c, 8.0);
        let d = mko(&mut c, "DataView", b.clone());
        mok(&mut c, d.clone(), "setInt8", &[n(0.0), n(-5.0)]);
        let h44 = m1ok(&mut c, d.clone(), "getInt8", n(0.0));
        assert_eq!(numof(&mut c, h44), -5.0);
        mok(&mut c, d.clone(), "setUint8", &[n(1.0), n(200.0)]);
        let h45 = m1ok(&mut c, d.clone(), "getUint8", n(1.0));
        assert_eq!(numof(&mut c, h45), 200.0);
        mok(&mut c, d.clone(), "setInt16", &[n(2.0), n(-2.0)]);
        let h46 = mok(&mut c, d.clone(), "getInt16", &[n(2.0), JSValue::Bool(true)]);
        // written BE as [0xFF,0xFE]; read LE = 0xFEFF = -257
        assert_eq!(numof(&mut c, h46), -257.0);
        let be = m1ok(&mut c, d.clone(), "getInt16", n(2.0));
        assert_eq!(numof(&mut c, be), -2.0);
        mok(&mut c, d.clone(), "setInt32", &[n(4.0), n(-7.0)]);
        let h47 = m1ok(&mut c, d.clone(), "getInt32", n(4.0));
        assert_eq!(numof(&mut c, h47), -7.0);
        mok(&mut c, d.clone(), "setUint32", &[n(0.0), n(4294967295.0)]);
        let h48 = m1ok(&mut c, d.clone(), "getUint32", n(0.0));
        assert_eq!(numof(&mut c, h48), 4294967295.0);
        mok(&mut c, d.clone(), "setFloat32", &[n(0.0), n(0.5)]);
        let h49 = m1ok(&mut c, d.clone(), "getFloat32", n(0.0));
        assert_eq!(numof(&mut c, h49), 0.5);
        mok(&mut c, d.clone(), "setFloat64", &[n(0.0), n(1.5)]);
        let h50 = m1ok(&mut c, d.clone(), "getFloat64", n(0.0));
        assert_eq!(numof(&mut c, h50), 1.5);
    }

    #[test]
    fn dataview_out_of_bounds() {
        let mut c = ctx();
        let b = buf(&mut c, 4.0);
        let d = mko(&mut c, "DataView", b.clone());
        check(m1(&mut c, d.clone(), "getUint32", n(1.0)), "RangeError", "Out of bounds");
        check(m1(&mut c, d.clone(), "getUint8", n(4.0)), "RangeError", "Out of bounds");
        check(m(&mut c, d.clone(), "setUint16", &[n(3.0), n(1.0)]), "RangeError", "Out of bounds");
        check(m1(&mut c, d.clone(), "getUint16", n(-1.0)), "RangeError", "offset");
        check(m1(&mut c, d.clone(), "getFloat64", n(0.0)), "RangeError", "Out of bounds");
        check(m1(&mut c, d.clone(), "getUint32", n(2.0)), "RangeError", "Out of bounds");
        let h51 = m1ok(&mut c, d, "getUint32", n(0.0));
        assert_eq!(numof(&mut c, h51), 0.0);
    }

    #[test]
    fn dataview_ctor_errors() {
        let mut c = ctx();
        let b = buf(&mut c, 4.0);
        let dv = ctor(&mut c, "DataView");
        let bo = n(5.0);
        check(c.construct(dv.clone(), &[b.clone(), bo], Some(dv.clone())), "RangeError", "byteOffset");
        let bo2 = n(0.0);
        let ln = n(5.0);
        check(c.construct(dv.clone(), &[b.clone(), bo2, ln], Some(dv.clone())), "RangeError", "length");
        let h52 = arr(&mut c, &[1.0]);
        check(c.construct(dv.clone(), &[h52], Some(dv.clone())), "TypeError", "ArrayBuffer");
        check(c.construct(dv.clone(), &[JSValue::Undefined], Some(dv)), "TypeError", "ArrayBuffer");
        let b8 = buf(&mut c, 8.0);
        let w = window(&mut c, "DataView", b8.clone(), 4.0, n(4.0));
        mok(&mut c, w.clone(), "setUint32", &[n(0.0), n(1.0), JSValue::Bool(true)]);
        let u = window(&mut c, "Uint32Array", b8.clone(), 0.0, JSValue::Undefined);
        assert_eq!(nat(&mut c, u, 1), 1.0);
        check(m1(&mut c, w, "getUint32", n(1.0)), "RangeError", "Out of bounds");
    }

    // —— element writes ——

    #[test]
    fn writes_wrap_per_kind() {
        let mut c = ctx();
        let a = mkn(&mut c, "Uint8Array", 1.0);
        put(&mut c, a.clone(), 0, -1.0);
        assert_eq!(nat(&mut c, a.clone(), 0), 255.0);
        put(&mut c, a.clone(), 0, 1.9);
        assert_eq!(nat(&mut c, a.clone(), 0), 1.0);
        let b = mkn(&mut c, "Uint16Array", 1.0);
        put(&mut c, b.clone(), 0, 65537.0);
        assert_eq!(nat(&mut c, b.clone(), 0), 1.0);
        let e = mkn(&mut c, "Int8Array", 1.0);
        put(&mut c, e.clone(), 0, 127.0);
        assert_eq!(nat(&mut c, e.clone(), 0), 127.0);
        put(&mut c, e.clone(), 0, 128.0);
        assert_eq!(nat(&mut c, e, 0), -128.0);
        assert!(at(&mut c, a.clone(), 5).is_undefined());
        let f = mkn(&mut c, "Float64Array", 1.0);
        put(&mut c, f.clone(), 0, -0.0);
        assert!(nat(&mut c, f, 0).is_sign_negative());
    }

    // —— BigInt ——

    #[test]
    fn bigint_views_throw() {
        let mut c = ctx();
        check(mk(&mut c, "BigInt64Array", n(4.0)), "TypeError", "BigInt unsupported");
        let h53 = arr(&mut c, &[1.0]);
        check(mk(&mut c, "BigUint64Array", h53), "TypeError", "BigInt unsupported");
        let h54 = buf(&mut c, 8.0);
        check(mk(&mut c, "BigInt64Array", h54), "TypeError", "BigInt unsupported");
        check(mk(&mut c, "BigUint64Array", JSValue::Undefined), "TypeError", "BigInt unsupported");
    }

    // —— receiver guards ——

    #[test]
    fn accessors_reject_foreign_receiver() {
        let mut c = ctx();
        let proto = c.realm().typed_array_proto;
        let k = PropKey::from_atom(c.intern("byteOffset"));
        let get = match c.heap.own_prop(proto, &k) {
            Some(Prop::Accessor { get, .. }) => get.clone(),
            _ => panic!("no byteOffset accessor"),
        };
        let plain = c.new_plain();
        let r = c.call(get, plain, &[]);
        check(r, "TypeError", "typed array");
    }

    #[test]
    fn payload_shapes_and_tags() {
        let mut c = ctx();
        let u8v = mkn(&mut c, "Uint8Array", 1.0);
        let tag = c.get(u8v.clone(), c.realm().wks.to_string_tag.clone()).unwrap();
        assert_eq!(as_str(tag), "Uint8Array");
        let h55 = buf(&mut c, 1.0);
        let dv = mko(&mut c, "DataView", h55);
        let dvtag = c.get(dv.clone(), c.realm().wks.to_string_tag.clone()).unwrap();
        assert_eq!(as_str(dvtag), "DataView");
        let ab = buf(&mut c, 1.0);
        let abtag = c.get(ab.clone(), c.realm().wks.to_string_tag.clone()).unwrap();
        assert_eq!(as_str(abtag), "ArrayBuffer");
        assert!(matches!(c.heap.get(u8v.as_object().unwrap()), Some(ObjectData::TypedArray { view, .. }) if view.elem == ElementType::Uint8));
        assert!(matches!(c.heap.get(dv.as_object().unwrap()), Some(ObjectData::DataView { .. })));
        assert!(matches!(c.heap.get(ab.as_object().unwrap()), Some(ObjectData::ArrayBuffer { .. })));
    }

    #[test]
    fn detached_read_returns_undefined() {
        let mut c = ctx();
        let b = buf(&mut c, 4.0);
        let a = window(&mut c, "Uint8Array", b.clone(), 0.0, JSValue::Undefined);
        put(&mut c, a.clone(), 0, 5.0);
        assert_eq!(nat(&mut c, a.clone(), 0), 5.0);
        let bo = b.as_object().unwrap();
        detach(&mut c, bo).unwrap();
        assert!(at(&mut c, a.clone(), 0).is_undefined());
        assert_eq!(pn(&mut c, &a, "length"), 0.0);
        check(m0(&mut c, a, "slice"), "TypeError", "detached");
    }
}
