//! Late additions: `DOMException`, the base64 globals (`atob`/`btoa`) and
//! Explicit Resource Management (ES2026): `SuppressedError`, `DisposableStack`
//! and `AsyncDisposableStack`.
//!
//! DOMException follows the Web IDL shape quickjs-ng installs: the proto is
//! chained to `%Error.prototype`, carries enumerable+configurable get-only
//! accessors (`name`/`message`/`code`) plus the 25 legacy `*_ERR` code
//! constants, and instances store their `name`/`message` in `ErrorData.dom`
//! (own property list is exactly `["stack"]`, per node).
//!
//! The resource stacks mirror quickjs-ng (`js_disposable_stack_*`): records of
//! `(value, method, hint)` drain LIFO, a disposer that throws while another
//! error is pending becomes a `SuppressedError`'s primary `error` with the
//! pending reason as `suppressed`, and a disposed stack answers `use` /
//! `adopt` / `defer` / `move` with a ReferenceError. `disposeAsync` mirrors
//! `js_async_dispose_step`: the top-of-stack disposer runs synchronously and
//! every remaining one hangs off the chain through a **property lookup** of
//! `then` (quickjs-ng's `JS_Invoke`), so a replaced `Promise.prototype.then`
//! is observed exactly as upstream observes it.

use crate::builtins::{attach_ctor, def_getter};
use crate::context::{Context, NativeFn, Realm};
use crate::error::{JsError, JsResult};
use crate::object::*;
use crate::value::{JsStr,Atom, JSValue};
use std::rc::Rc;

/// `(name, CODE_NAME)` in spec index order; the index+1 *is* the legacy code.
/// Nameless slots (`NULL` in quickjs-ng) use `""` — they never match a
/// `name` string but their `CODE_NAME` constant still exists with code i+1.
const NAMES: &[(&str, &str)] = &[
    ("IndexSizeError", "INDEX_SIZE_ERR"),
    ("", "DOMSTRING_SIZE_ERR"),
    ("HierarchyRequestError", "HIERARCHY_REQUEST_ERR"),
    ("WrongDocumentError", "WRONG_DOCUMENT_ERR"),
    ("InvalidCharacterError", "INVALID_CHARACTER_ERR"),
    ("", "NO_DATA_ALLOWED_ERR"),
    ("NoModificationAllowedError", "NO_MODIFICATION_ALLOWED_ERR"),
    ("NotFoundError", "NOT_FOUND_ERR"),
    ("NotSupportedError", "NOT_SUPPORTED_ERR"),
    ("InUseAttributeError", "INUSE_ATTRIBUTE_ERR"),
    ("InvalidStateError", "INVALID_STATE_ERR"),
    ("SyntaxError", "SYNTAX_ERR"),
    ("InvalidModificationError", "INVALID_MODIFICATION_ERR"),
    ("NamespaceError", "NAMESPACE_ERR"),
    ("InvalidAccessError", "INVALID_ACCESS_ERR"),
    ("", "VALIDATION_ERR"),
    ("TypeMismatchError", "TYPE_MISMATCH_ERR"),
    ("SecurityError", "SECURITY_ERR"),
    ("NetworkError", "NETWORK_ERR"),
    ("AbortError", "ABORT_ERR"),
    ("URLMismatchError", "URL_MISMATCH_ERR"),
    ("QuotaExceededError", "QUOTA_EXCEEDED_ERR"),
    ("TimeoutError", "TIMEOUT_ERR"),
    ("InvalidNodeTypeError", "INVALID_NODE_TYPE_ERR"),
    ("DataCloneError", "DATA_CLONE_ERR"),
];

/// writable + hidden + configurable: instance `stack` shape (error.rs INSTANCE
/// is private, so the literal lives here).
const INSTANCE: PropFlags = PropFlags { writable: true, enumerable: false, configurable: true };

/// code constants: enumerable data ints, frozen otherwise (JS_PROP_ENUMERABLE).
const CODE_CONST: PropFlags = PropFlags { writable: false, enumerable: true, configurable: false };

pub fn install(cx: &mut Context, realm: &mut Realm) {
    install_dom_exception(cx, realm);
    install_base64(cx, realm);
    install_suppressed_error(cx, realm);
    install_stack(cx, realm, "DisposableStack");
    install_stack(cx, realm, "AsyncDisposableStack");
}

// ——— DOMException ———

fn install_dom_exception(cx: &mut Context, realm: &mut Realm) {
    let err_proto = realm.error_protos["Error"];
    let proto = cx.alloc_proto(ObjKind::Ordinary, "DOMException", Some(err_proto));

    // WebIDL accessors are enumerable (unlike ES built-in prototype
    // accessors, which `def_getter` makes non-enumerable)
    let webidl = PropFlags { writable: false, enumerable: true, configurable: true };
    let g = cx.new_native_fn("get name", 0, get_name, JSValue::Undefined);
    let k = PropKey::Atom(cx.intern("name"));
    cx.define_accessor(proto, k, g, JSValue::Undefined, webidl);
    let g = cx.new_native_fn("get message", 0, get_message, JSValue::Undefined);
    let k = PropKey::Atom(cx.intern("message"));
    cx.define_accessor(proto, k, g, JSValue::Undefined, webidl);
    let g = cx.new_native_fn("get code", 0, get_code, JSValue::Undefined);
    let k = PropKey::Atom(cx.intern("code"));
    cx.define_accessor(proto, k, g, JSValue::Undefined, webidl);

    let tt = PropKey::Symbol(realm.wks.to_string_tag.as_symbol().unwrap());
    cx.define_value(proto, tt, JSValue::from("DOMException"), PropFlags { writable: false, enumerable: false, configurable: true });

    // non-undefined data keeps the ctor callable without `new` (quickjs-ng:
    // constructor_or_func), like the error ctors.
    let ctor_v = cx.new_native_ctor("DOMException", 0, dom_construct, JSValue::from("domexception-ctor"), Some((ObjKind::Error, "DOMException")));
    let ctor = ctor_v.as_object().unwrap();
    // swap the auto-allocated prototype for the realm-owned proto
    let proto_key = PropKey::Atom(Atom::from("prototype"));
    if let Some(Prop::Data { value: JSValue::Object(auto), .. }) = cx.heap.own_prop(ctor, &proto_key) {
        let auto = *auto;
        cx.heap.free(auto);
    }
    cx.define_value(ctor, proto_key, JSValue::Object(proto), PropFlags { writable: true, enumerable: false, configurable: false });
    cx.define_value(proto, PropKey::Atom(Atom::from("constructor")), ctor_v.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);

    for (i, &(_, code_name)) in NAMES.iter().enumerate() {
        let k = PropKey::Atom(cx.intern(code_name));
        cx.define_value(proto, k.clone(), JSValue::int(i as i32 + 1), CODE_CONST);
        cx.define_value(ctor, k, JSValue::int(i as i32 + 1), CODE_CONST);
    }

    realm.error_protos.insert("DOMException", proto);
    attach_ctor(cx, realm, "DOMException", ctor_v);
}

/// The DOM slots of `this`, if it is a DOMException instance.
fn dom_slots(cx: &Context, this: JSValue) -> Option<&DomData> {
    match this.as_object().and_then(|o| cx.heap.get(o)) {
        Some(ObjectData::Error { err, .. }) if err.kind == "DOMException" => err.dom.as_ref(),
        _ => None,
    }
}

fn get_name(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(match dom_slots(cx, this) {
        Some(d) => JSValue::Str(JsStr::new(d.name.clone())),
        None => JSValue::from(""),
    })
}

fn get_message(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(match dom_slots(cx, this) {
        Some(d) => JSValue::Str(JsStr::new(d.message.clone())),
        None => JSValue::from(""),
    })
}

/// index+1 into `NAMES` for the instance's name; unknown names → 0.
fn get_code(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let name = match dom_slots(cx, this) {
        Some(d) => d.name.clone(),
        None => return Ok(JSValue::int(0)),
    };
    let code = NAMES.iter().position(|&(n, _)| !n.is_empty() && n == &*name).map_or(0, |i| i as i32 + 1);
    Ok(JSValue::int(code))
}

/// `new DOMException(message, name)`: slots land in `ErrorData.dom`; the
/// instance owns only `stack` (hidden, writable, configurable).
fn dom_construct(cx: &mut Context, inst: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let message = match args.first() {
        Some(v) if !v.is_undefined() => cx.to_string(v.clone())?,
        _ => Rc::from(""),
    };
    let name = match args.get(1) {
        Some(v) if !v.is_undefined() => cx.to_string(v.clone())?,
        _ => Rc::from("Error"),
    };
    let (proto, props) = match cx.heap.get_mut(inst) {
        Some(ObjectData::Ordinary { proto, props, .. }) => (*proto, std::mem::take(props)),
        _ => (None, PropMap::new()),
    };
    let realm_proto = cx.realm().err_proto("DOMException");
    let proto = proto.unwrap_or(realm_proto);
    if let Some(od) = cx.heap.get_mut(inst) {
        *od = ObjectData::Error {
            shape: Shape::new(ObjKind::Error, Atom::from("DOMException")),
            proto: Some(proto),
            props,
            err: ErrorData { kind: "DOMException", dom: Some(DomData { name, message: message.clone() }) },
        };
    }
    define_stack(cx, inst, &message);
    Ok(JSValue::Object(inst))
}

fn define_stack(cx: &mut Context, o: JSObject, message: &str) {
    let stack = if message.is_empty() {
        Rc::<str>::from("DOMException")
    } else {
        Rc::from(format!("DOMException: {message}").as_str())
    };
    let k = PropKey::Atom(cx.intern("stack"));
    cx.define_value(o, k, JSValue::from(stack), INSTANCE);
}

/// Throw a real DOMException object (keeps `instanceof` working) — used by
/// atob/btoa failures.
pub fn throw_dom(cx: &mut Context, name: &str, msg: &str) -> JsError {
    let proto = cx.realm().err_proto("DOMException");
    let o = cx.heap.alloc(ObjectData::Error {
        shape: Shape::new(ObjKind::Error, Atom::from("DOMException")),
        proto: Some(proto),
        props: PropMap::new(),
        err: ErrorData { kind: "DOMException", dom: Some(DomData { name: Rc::from(name), message: Rc::from(msg) }) },
    });
    define_stack(cx, o, msg);
    JsError::throw(JSValue::Object(o))
}

// ——— base64 ———

const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

const INVALID_CHAR: &str = "String contains an invalid character";
const BAD_BASE64: &str = "The string to be decoded is not correctly encoded";

/// K_VAL set of quickjs-ng's standard table (URL-safe `-`/`_` are *not*
/// valid for `atob`; only `+` and `/` are flagged).
fn b64_val(ch: u8) -> Option<u8> {
    match ch {
        b'A'..=b'Z' => Some(ch - b'A'),
        b'a'..=b'z' => Some(ch - b'a' + 26),
        b'0'..=b'9' => Some(ch - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn is_ws(ch: u8) -> bool {
    matches!(ch, b' ' | b'\t' | b'\n' | b'\x0c' | b'\r')
}

fn install_base64(cx: &mut Context, realm: &mut Realm) {
    let g = realm.global;
    let atob = cx.new_native_fn("atob", 1, js_atob, JSValue::Undefined);
    let k = PropKey::Atom(cx.intern("atob"));
    cx.define_value(g, k, atob, PropFlags::HIDDEN);
    let btoa = cx.new_native_fn("btoa", 1, js_btoa, JSValue::Undefined);
    let k = PropKey::Atom(cx.intern("btoa"));
    cx.define_value(g, k, btoa, PropFlags::HIDDEN);
}

fn js_btoa(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let s = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    let mut bytes: Vec<u8> = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let cp = ch as u32;
        if cp > 0xFF {
            return Err(throw_dom(cx, "InvalidCharacterError", INVALID_CHAR));
        }
        bytes.push(cp as u8);
    }
    Ok(JSValue::from(Rc::<str>::from(b64_encode(&bytes).as_str())))
}

fn js_atob(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let s = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    let mut src: Vec<u8> = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let cp = ch as u32;
        if cp > 0x7F {
            return Err(throw_dom(cx, "InvalidCharacterError", BAD_BASE64));
        }
        src.push(cp as u8);
    }
    let mut out: Vec<u8> = Vec::with_capacity(src.len() / 4 * 3 + 3);
    if b64_decode(&src, &mut out) {
        return Err(throw_dom(cx, "InvalidCharacterError", BAD_BASE64));
    }
    let units: Vec<u16> = out.iter().map(|&b| b as u16).collect();
    Ok(JSValue::from(Rc::<str>::from(String::from_utf16_lossy(&units).as_str())))
}

/// Standard base64 with `=` padding (quickjs-ng `b64_encode`).
fn b64_encode(src: &[u8]) -> String {
    let mut out = String::with_capacity((src.len() + 2) / 3 * 4);
    let mut i = 0;
    let main_len = src.len() / 3 * 3;
    while i < main_len {
        let v = ((src[i] as u32) << 16) | ((src[i + 1] as u32) << 8) | src[i + 2] as u32;
        out.push(B64[((v >> 18) & 63) as usize] as char);
        out.push(B64[((v >> 12) & 63) as usize] as char);
        out.push(B64[((v >> 6) & 63) as usize] as char);
        out.push(B64[(v & 63) as usize] as char);
        i += 3;
    }
    match src.len() - i {
        1 => {
            let v = (src[i] as u32) << 16;
            out.push(B64[((v >> 18) & 63) as usize] as char);
            out.push(B64[((v >> 12) & 63) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let v = ((src[i] as u32) << 16) | ((src[i + 1] as u32) << 8);
            out.push(B64[((v >> 18) & 63) as usize] as char);
            out.push(B64[((v >> 12) & 63) as usize] as char);
            out.push(B64[((v >> 6) & 63) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

/// Forgiving base64 decode with quickjs-ng's exact padding validation:
/// whitespace is ignored, invalid chars stop the scan, trailing padding must
/// complete the final quantum. Returns `true` on error.
fn b64_decode(src: &[u8], dst: &mut Vec<u8>) -> bool {
    let mut acc: u32 = 0;
    let mut seen: u32 = 0;
    let len = src.len();
    let mut i = 0;
    while i < len {
        let ch = src[i];
        if is_ws(ch) {
            i += 1;
            continue;
        }
        let Some(v) = b64_val(ch) else { break };
        acc = (acc << 6) | v as u32;
        seen += 1;
        if seen == 4 {
            dst.push(((acc >> 16) & 0xFF) as u8);
            dst.push(((acc >> 8) & 0xFF) as u8);
            dst.push((acc & 0xFF) as u8);
            seen = 0;
            acc = 0;
        }
        i += 1;
    }
    if seen != 0 {
        if seen == 3 {
            dst.push(((acc >> 10) & 0xFF) as u8);
            dst.push(((acc >> 2) & 0xFF) as u8);
        } else if seen == 2 {
            dst.push(((acc >> 4) & 0xFF) as u8);
        } else {
            return true;
        }
        let mut pad = 0;
        while i < len {
            let ch = src[i];
            if pad < 2 && ch == b'=' {
                pad += 1;
            } else if !is_ws(ch) {
                break;
            }
            i += 1;
        }
        if pad != 0 && seen + pad != 4 {
            return true;
        }
    }
    i < len
}

// ————————————————————————— explicit resource management —————————————————————————
//
// `SuppressedError` + `DisposableStack` / `AsyncDisposableStack`, modelled on
// quickjs-ng's `js_disposable_stack_*`: a stack is a record list
// `[value, method, hint]` drained LIFO; a disposer that throws while another
// error is pending becomes the *new* error with the pending one as
// `suppressed` (`js_new_suppressed_error`), and `disposeAsync` chains the
// remaining disposers off the first one's result through a `then` **property
// lookup** (`JS_Invoke`) so user-replaced `Promise.prototype.then` sees the
// same resolve/reject pair upstream hands it.

/// `Call(method, value)`: `use`.
const HINT_SYNC: i32 = 0;
/// `Call(method, undefined, [value])`: `adopt`.
const HINT_ADOPT: i32 = 1;
/// `Call(method, undefined)`: `defer`.
const HINT_DEFER: i32 = 2;

/// quickjs `JS_PROP_WRITABLE | JS_PROP_CONFIGURABLE`: record members,
/// `name`/`message`, prototype methods.
const RW_HID: PropFlags = PropFlags { writable: true, enumerable: false, configurable: true };

/// quickjs `JS_CGETSET_MAGIC_DEF`: configurable-only accessor.
const ACC_HID: PropFlags = PropFlags { writable: false, enumerable: false, configurable: true };

/// The class marker atom shared by both stacks' instances (`$dsp`).
const DSP: &str = "$dsp";
/// The live record list (`$recs`) and the drained latch (`$done`).
const RECS: &str = "$recs";
const DONE: &str = "$done";

fn install_suppressed_error(cx: &mut Context, realm: &mut Realm) {
    let err_proto = realm.error_protos["Error"];
    let proto = cx.alloc_proto(ObjKind::Error, "SuppressedError", Some(err_proto));
    let k_name = PropKey::Atom(cx.intern("name"));
    cx.define_value(proto, k_name, JSValue::from("SuppressedError"), RW_HID);
    let k_msg = PropKey::Atom(cx.intern("message"));
    cx.define_value(proto, k_msg, JSValue::from(""), RW_HID);

    // callable without `new`, like the other native error constructors
    let ctor_v = cx.new_native_ctor("SuppressedError", 3, suppressed_construct, JSValue::Undefined, Some((ObjKind::Error, "SuppressedError")));
    let ctor = ctor_v.as_object().unwrap();
    cx.mark_callable(ctor);
    // native error subclasses inherit the *constructor* `Error`
    if let Some(parent) = realm.ctors.get("Error") {
        if let Some(ObjectData::Function { proto: cp, .. }) = cx.heap.get_mut(ctor) {
            *cp = Some(*parent);
        }
    }
    let proto_key = PropKey::Atom(Atom::from("prototype"));
    if let Some(Prop::Data { value: JSValue::Object(auto), .. }) = cx.heap.own_prop(ctor, &proto_key) {
        let auto = *auto;
        cx.heap.free(auto);
    }
    cx.define_value(ctor, proto_key, JSValue::Object(proto), PropFlags { writable: true, enumerable: false, configurable: false });
    let k_ctor = PropKey::Atom(cx.intern("constructor"));
    cx.define_value(proto, k_ctor, ctor_v.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);

    realm.error_protos.insert("SuppressedError", proto);
    attach_ctor(cx, realm, "SuppressedError", ctor_v);
}

/// `SuppressedError(error, suppressed, message)`: `message` becomes own only
/// when supplied (quickjs reads `argv[2]`), `error`/`suppressed` are always
/// own (writable + configurable, non-enumerable).
fn suppressed_construct(cx: &mut Context, inst: JSObject, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let message = match args.get(2) {
        Some(v) if !v.is_undefined() => Some(cx.to_string(v.clone())?),
        _ => None,
    };
    let (proto, props) = match cx.heap.get_mut(inst) {
        Some(ObjectData::Ordinary { proto, props, .. }) => (*proto, std::mem::take(props)),
        _ => (None, PropMap::new()),
    };
    let realm_proto = cx.realm().err_proto("SuppressedError");
    let proto = proto.unwrap_or(realm_proto);
    if let Some(od) = cx.heap.get_mut(inst) {
        *od = ObjectData::Error {
            shape: Shape::new(ObjKind::Error, Atom::from("SuppressedError")),
            proto: Some(proto),
            props,
            err: ErrorData { kind: "SuppressedError", dom: None },
        };
    }
    let iv = JSValue::Object(inst);
    if let Some(m) = message {
        let k = PropKey::Atom(cx.intern("message"));
        cx.define(inst, k, Prop::data(JSValue::Str(JsStr::from(m)), RW_HID));
    }
    let k_err = PropKey::Atom(cx.intern("error"));
    cx.define(inst, k_err, Prop::data(args.first().cloned().unwrap_or(JSValue::Undefined), RW_HID));
    let k_sup = PropKey::Atom(cx.intern("suppressed"));
    cx.define(inst, k_sup, Prop::data(args.get(1).cloned().unwrap_or(JSValue::Undefined), RW_HID));
    cx.apply_stack(iv.clone(), "SuppressedError", "", None);
    Ok(iv)
}

/// A `SuppressedError` built on the intrinsic prototype directly — never
/// through `SuppressedError.prototype.constructor`, which is user-writable.
fn new_suppressed(cx: &mut Context, error: JSValue, suppressed: JSValue) -> JSValue {
    let proto = cx.realm().err_proto("SuppressedError");
    let o = cx.heap.alloc(ObjectData::Error {
        shape: Shape::new(ObjKind::Error, Atom::from("SuppressedError")),
        proto: Some(proto),
        props: PropMap::new(),
        err: ErrorData { kind: "SuppressedError", dom: None },
    });
    let iv = JSValue::Object(o);
    let k_err = PropKey::Atom(cx.intern("error"));
    cx.define(o, k_err, Prop::data(error, RW_HID));
    let k_sup = PropKey::Atom(cx.intern("suppressed"));
    cx.define(o, k_sup, Prop::data(suppressed, RW_HID));
    cx.apply_stack(iv.clone(), "SuppressedError", "", None);
    iv
}

/// One resource stack, sync or async; `class` is the global binding name and
/// doubles as the instance marker value.
fn install_stack(cx: &mut Context, realm: &mut Realm, class: &'static str) {
    let is_async = class == "AsyncDisposableStack";
    let proto = cx.alloc_proto(ObjKind::Ordinary, class, Some(realm.object_proto));
    let cls_v = JSValue::from(class);
    let methods: &[(&str, usize, NativeFn)] = if is_async {
        &[("adopt", 2, ds_adopt), ("defer", 1, ds_defer), ("disposeAsync", 0, ds_dispose), ("move", 0, ds_move), ("use", 1, ds_use)]
    } else {
        &[("adopt", 2, ds_adopt), ("defer", 1, ds_defer), ("dispose", 0, ds_dispose), ("move", 0, ds_move), ("use", 1, ds_use)]
    };
    for (name, len, f) in methods {
        let k = PropKey::Atom(cx.intern(name));
        let func = cx.new_native_fn(name, *len, *f, cls_v.clone());
        cx.define_value(proto, k, func, RW_HID);
    }
    // `disposed` is a configurable-only getter (quickjs CGETSET).
    let k_disp = PropKey::Atom(cx.intern("disposed"));
    let getter = cx.new_native_fn("get disposed", 0, ds_get_disposed, cls_v.clone());
    cx.define_accessor(proto, k_disp, getter, JSValue::Undefined, ACC_HID);

    // `[Symbol.dispose]` / `[Symbol.asyncDispose]` aliases + the tag.
    let wk = if is_async { realm.wks.async_dispose.clone() } else { realm.wks.dispose.clone() };
    if let Some(so) = wk.as_symbol() {
        let m = if is_async { "disposeAsync" } else { "dispose" };
        let name_key = PropKey::Atom(cx.intern(m));
        let target = match cx.heap.own_prop(proto, &name_key) {
            Some(Prop::Data { value, .. }) => value.clone(),
            _ => JSValue::Undefined,
        };
        cx.define_value(proto, PropKey::Symbol(so), target, RW_HID);
    }
    let tt = realm.wks.to_string_tag.as_symbol().unwrap();
    cx.define_value(proto, PropKey::Symbol(tt), JSValue::from(class), PropFlags { writable: false, enumerable: false, configurable: true });

    let ctor_v = cx.new_native_ctor(class, 0, ds_construct, cls_v.clone(), Some((ObjKind::Ordinary, class)));
    let ctor = ctor_v.as_object().unwrap();
    let proto_key = PropKey::Atom(Atom::from("prototype"));
    if let Some(Prop::Data { value: JSValue::Object(auto), .. }) = cx.heap.own_prop(ctor, &proto_key) {
        let auto = *auto;
        cx.heap.free(auto);
    }
    cx.define_value(ctor, proto_key, JSValue::Object(proto), PropFlags { writable: true, enumerable: false, configurable: false });
    let k_ctor = PropKey::Atom(cx.intern("constructor"));
    cx.define_value(proto, k_ctor, ctor_v.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);

    if is_async {
        realm.async_disposable_stack_proto = proto;
    } else {
        realm.disposable_stack_proto = proto;
    }
    attach_ctor(cx, realm, class, ctor_v);
}

/// A fresh stack instance on `proto` with its marker, record list and latch.
fn stack_alloc(cx: &mut Context, proto: JSObject, class: &'static str) -> JSValue {
    let o = cx.heap.alloc(ObjectData::Ordinary {
        shape: Shape::new(ObjKind::Ordinary, Atom::from(class)),
        proto: Some(proto),
        props: PropMap::new(),
    });
    let recs = cx.new_array().as_object().unwrap();
    let k_dsp = PropKey::Atom(cx.intern(DSP));
    cx.define_value(o, k_dsp, JSValue::from(class), PropFlags::HIDDEN);
    let k_recs = PropKey::Atom(cx.intern(RECS));
    cx.define_value(o, k_recs, JSValue::Object(recs), PropFlags::HIDDEN);
    let k_done = PropKey::Atom(cx.intern(DONE));
    cx.define_value(o, k_done, JSValue::FALSE, PropFlags::HIDDEN);
    JSValue::Object(o)
}

/// Fill the instance the engine allocated (its proto carries any subclass
/// link) with the marker, the empty record list and the spent latch.
fn ds_construct(cx: &mut Context, inst: JSObject, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let class: &'static str = match cx.fn_data(f) {
        JSValue::Str(s) if &*s == "AsyncDisposableStack" => "AsyncDisposableStack",
        _ => "DisposableStack",
    };
    if let Some(ObjectData::Ordinary { shape, .. }) = cx.heap.get_mut(inst) {
        *shape = Shape::new(ObjKind::Ordinary, Atom::from(class));
    }
    let recs = cx.new_array().as_object().unwrap();
    let k_dsp = PropKey::Atom(cx.intern(DSP));
    cx.define_value(inst, k_dsp, JSValue::from(class), PropFlags::HIDDEN);
    let k_recs = PropKey::Atom(cx.intern(RECS));
    cx.define_value(inst, k_recs, JSValue::Object(recs), PropFlags::HIDDEN);
    let k_done = PropKey::Atom(cx.intern(DONE));
    cx.define_value(inst, k_done, JSValue::FALSE, PropFlags::HIDDEN);
    Ok(JSValue::Object(inst))
}

/// Receiver check (`JS_GetOpaque` + `JS_GetOpaque2`): the class marker must
/// match the calling class, so `AsyncDisposableStack.prototype.disposeAsync`
/// on a sync stack throws `"<Class> object expected"`.
fn ds_recv(cx: &Context, this: JSValue, f: JSObject) -> JsResult<(JSObject, &'static str)> {
    let want: &'static str = match cx.fn_data(f) {
        JSValue::Str(s) if &*s == "AsyncDisposableStack" => "AsyncDisposableStack",
        _ => "DisposableStack",
    };
    match this.as_object().and_then(|o| cx.heap.own_prop(o, &PropKey::from_atom(Atom::from(DSP)))) {
        Some(Prop::Data { value: JSValue::Str(s), .. }) if &**s == want => Ok((this.as_object().unwrap(), want)),
        _ => Err(JsError::type_err(format!("{want} object expected"))),
    }
}

/// Live (`!disposed`) receiver; `use`/`adopt`/`defer`/`move` use this.
fn ds_live(cx: &mut Context, this: JSValue, f: JSObject) -> JsResult<(JSObject, &'static str)> {
    let (o, class) = ds_recv(cx, this, f)?;
    if done(cx, o) {
        return Err(JsError::reference_err("DisposableStack has been disposed"));
    }
    Ok((o, class))
}

fn done(cx: &Context, o: JSObject) -> bool {
    matches!(cx.heap.own_prop(o, &PropKey::from_atom(Atom::from(DONE))), Some(Prop::Data { value: JSValue::Bool(true), .. }))
}

fn mark_done(cx: &mut Context, o: JSObject) {
    let k = PropKey::Atom(cx.intern(DONE));
    cx.define_value(o, k, JSValue::TRUE, PropFlags::HIDDEN);
}

/// The receiver's live record list (a dense JS array).
fn recs(cx: &Context, o: JSObject) -> JsResult<JSObject> {
    match cx.heap.own_prop(o, &PropKey::from_atom(Atom::from(RECS))) {
        Some(Prop::Data { value: JSValue::Object(a), .. }) => Ok(*a),
        _ => Err(JsError::type_err("corrupt DisposableStack")),
    }
}

fn push_rec(cx: &mut Context, recs: JSObject, rec: JSValue) -> JsResult<()> {
    let n = cx.array_len(recs);
    let ks: Rc<str> = Rc::from(n.to_string());
    cx.set(JSValue::Object(recs), JSValue::Str(JsStr::new(ks)), rec, false)
}

/// Pop the top of the stack (LIFO), consuming the record.
fn pop_rec(cx: &mut Context, recs: JSObject) -> JsResult<Option<JSValue>> {
    let len = cx.array_len(recs);
    if len == 0 {
        return Ok(None);
    }
    let rec = cx.array_elems(recs)[(len - 1) as usize].clone();
    cx.set(JSValue::Object(recs), JSValue::from("length"), JSValue::int(len as i32 - 1), false)?;
    Ok(Some(rec))
}

/// `(value, method, hint)` of a record; a nullish resource has `method`
/// `undefined` so `disposeAsync` still performs its `Await(undefined)`.
fn rec_parts(cx: &Context, rec: JSValue) -> (JSValue, JSValue, i32) {
    match rec.as_object().map(|o| cx.array_elems(o)) {
        Some(e) => {
            let hint = e.get(2).and_then(|v| v.as_number()).unwrap_or(0.0) as i32;
            (e.first().cloned().unwrap_or(JSValue::Undefined), e.get(1).cloned().unwrap_or(JSValue::Undefined), hint)
        }
        None => (JSValue::Undefined, JSValue::Undefined, HINT_SYNC),
    }
}

/// `DisposeResource`: dispatch on the hint. A record with no method is a
/// nullish resource and completes normally.
fn call_disposer(cx: &mut Context, value: JSValue, method: JSValue, hint: i32) -> JsResult<JSValue> {
    if method.is_undefined() {
        return Ok(JSValue::Undefined);
    }
    match hint {
        HINT_ADOPT => cx.call(method, JSValue::Undefined, &[value]),
        HINT_DEFER => cx.call(method, JSValue::Undefined, &[]),
        _ => cx.call(method, value, &[]),
    }
}

/// The value a rejected step carries: engine-raised typed errors become real
/// Error objects, `throw v` keeps `v` (quickjs `JS_GetException`).
fn to_thrown(cx: &mut Context, e: JsError) -> JSValue {
    match e {
        JsError::Throw(t) => t.0,
        JsError::Flow(crate::runtime::Flow::Throw(v)) => v,
        JsError::Type(m) => cx.new_error("TypeError", &m),
        JsError::Range(m) => cx.new_error("RangeError", &m),
        JsError::Reference(m, _) => cx.new_error("ReferenceError", &m),
        JsError::Syntax(m, _) => cx.new_error("SyntaxError", &m),
        JsError::StackOverflow => cx.new_error("InternalError", "Maximum call stack size exceeded"),
        JsError::OutOfMemory => cx.new_error("InternalError", "out of memory"),
        JsError::Flow(_) => JSValue::Undefined,
    }
}

/// `DisposeResources` (sync): drain LIFO, folding every throw into the
/// pending error as `SuppressedError(new, previous)`.
fn dispose_resources(cx: &mut Context, o: JSObject) -> JsResult<()> {
    mark_done(cx, o);
    let list = recs(cx, o)?;
    let mut pending: Option<JSValue> = None;
    while let Some(rec) = pop_rec(cx, list)? {
        let (value, method, hint) = rec_parts(cx, rec.clone());
        let r = call_disposer(cx, value, method, hint);
        if let Err(e) = r {
            let new_err = to_thrown(cx, e);
            pending = Some(match pending.take() {
                Some(prev) => new_suppressed(cx, new_err, prev),
                None => new_err,
            });
        }
    }
    if let Some(v) = pending {
        return Err(JsError::throw(v));
    }
    Ok(())
}

fn ds_dispose(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    // `dispose` on a foreign receiver still has to reject on async stacks.
    let recv = ds_recv(cx, this, f);
    let is_async = matches!(cx.fn_data(f), JSValue::Str(ref s) if &**s == "AsyncDisposableStack");
    let o = match recv {
        Ok((o, _)) => o,
        Err(e) => {
            if is_async {
                let thrown = to_thrown(cx, e);
                return cx.promise_with(false, thrown);
            }
            return Err(e);
        }
    };
    if done(cx, o) {
        return if is_async { cx.promise_with(true, JSValue::Undefined) } else { Ok(JSValue::Undefined) };
    }
    if is_async {
        return dispose_async(cx, o);
    }
    dispose_resources(cx, o)?;
    Ok(JSValue::Undefined)
}

/// `AsyncDisposableStack.prototype.disposeAsync` (quickjs layout): the top of
/// the stack is called synchronously and its result seeds the chain; every
/// remaining record attaches a `step` pair **through `then` lookup**, so a
/// replaced `Promise.prototype.then` observes (resolve_fn, reject_fn) exactly
/// as upstream hands them over. A trailing `then(to_undef)` normalizes the
/// chain's completion value.
fn dispose_async(cx: &mut Context, o: JSObject) -> JsResult<JSValue> {
    mark_done(cx, o);
    let list = recs(cx, o)?;
    let count = cx.array_len(list);
    let mut chain = match pop_rec(cx, list)? {
        Some(rec) => {
            let (value, method, hint) = rec_parts(cx, rec);
            match call_disposer(cx, value, method, hint) {
                Ok(ret) => cx.promise_with(true, ret)?,
                Err(e) => {
                    let thrown = to_thrown(cx, e);
                    cx.promise_with(false, thrown)?
                }
            }
        }
        None => cx.promise_with(true, JSValue::Undefined)?,
    };
    while let Some(rec) = pop_rec(cx, list)? {
        let (value, method, hint) = rec_parts(cx, rec);
        chain = attach_step(cx, chain, value, method, hint)?;
    }
    if count > 0 {
        chain = attach_to_undef(cx, chain)?;
    }
    Ok(chain)
}

/// Attach `step` to `chain` as both handlers, via the *looked-up* `then`.
/// Each handler carries its own payload with its own polarity bit — quickjs
/// encodes that bit as `magic` on the two `CFunctionData` objects.
fn attach_step(cx: &mut Context, chain: JSValue, value: JSValue, method: JSValue, hint: i32) -> JsResult<JSValue> {
    let df = step_data(cx, value.clone(), method.clone(), hint, false);
    let dr = step_data(cx, value, method, hint, true);
    let on_f = cx.new_native_fn("disposeAsync.step", 1, async_step, df);
    let on_r = cx.new_native_fn("disposeAsync.step", 1, async_step, dr);
    let then = cx.get(chain.clone(), JSValue::from("then"))?;
    cx.call(then, chain, &[on_f, on_r])
}

/// A step payload: `{ $value, $method, $hint, $reject }`.
fn step_data(cx: &mut Context, value: JSValue, method: JSValue, hint: i32, reject: bool) -> JSValue {
    let d = cx.new_plain().as_object().unwrap();
    let k_v = PropKey::Atom(cx.intern("$value"));
    cx.define_value(d, k_v, value, PropFlags::HIDDEN);
    let k_m = PropKey::Atom(cx.intern("$method"));
    cx.define_value(d, k_m, method, PropFlags::HIDDEN);
    let k_h = PropKey::Atom(cx.intern("$hint"));
    cx.define_value(d, k_h, JSValue::int(hint), PropFlags::HIDDEN);
    let k_r = PropKey::Atom(cx.intern("$reject"));
    cx.define_value(d, k_r, JSValue::Bool(reject), PropFlags::HIDDEN);
    JSValue::Object(d)
}

/// A rethrow payload: `{ $prev, $reject }`.
fn rethrow_data(cx: &mut Context, prev: JSValue, reject: bool) -> JSValue {
    let d = cx.new_plain().as_object().unwrap();
    let k_p = PropKey::Atom(cx.intern("$prev"));
    cx.define_value(d, k_p, prev, PropFlags::HIDDEN);
    let k_r = PropKey::Atom(cx.intern("$reject"));
    cx.define_value(d, k_r, JSValue::Bool(reject), PropFlags::HIDDEN);
    JSValue::Object(d)
}

/// The chain's trailing normalizer: drops the value, settles `undefined`.
fn attach_to_undef(cx: &mut Context, chain: JSValue) -> JsResult<JSValue> {
    let then = cx.get(chain.clone(), JSValue::from("then"))?;
    let undef_fn = cx.new_native_fn("disposeAsync.toUndef", 1, async_to_undef, JSValue::Undefined);
    cx.call(then, chain, &[undef_fn])
}

fn ds_use(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let (o, class) = ds_live(cx, this, f)?;
    let value = args.first().cloned().unwrap_or(JSValue::Undefined);
    let is_async = class == "AsyncDisposableStack";
    if value.is_nullish() {
        // an async stack still records the nullish resource: `disposeAsync`
        // owes it the `Await(undefined)` step (quickjs `js_disposable_stack_use`).
        if is_async {
            let rec = cx.new_array_of(vec![value.clone(), JSValue::Undefined, JSValue::int(HINT_SYNC)]);
            push_rec(cx, recs(cx, o)?, rec)?;
        }
        return Ok(value);
    }
    if !value.is_object() {
        return Err(JsError::type_err("not an object"));
    }
    let method = get_dispose_method(cx, value.clone(), is_async)?;
    let rec = cx.new_array_of(vec![value.clone(), method, JSValue::int(HINT_SYNC)]);
    push_rec(cx, recs(cx, o)?, rec)?;
    Ok(value)
}

/// `GetDisposeMethod`: async stacks prefer `@@asyncDispose`, then fall back to
/// `@@dispose` wrapped so its result is *not* awaited; anything non-callable
/// is a TypeError (quickjs wording: "property is not a function").
fn get_dispose_method(cx: &mut Context, value: JSValue, is_async: bool) -> JsResult<JSValue> {
    if is_async {
        let wk = cx.realm().wks.async_dispose.clone();
        let m = cx.get(value.clone(), wk)?;
        if !m.is_undefined() && !m.is_null() {
            if !m.as_object().map_or(false, |o| cx.is_callable(o)) {
                return Err(JsError::type_err("property is not a function"));
            }
            return Ok(m);
        }
        let wk = cx.realm().wks.dispose.clone();
        let m = cx.get(value.clone(), wk)?;
        if m.is_undefined() || m.is_null() {
            return Err(JsError::type_err("property is not a function"));
        }
        if !m.as_object().map_or(false, |o| cx.is_callable(o)) {
            return Err(JsError::type_err("property is not a function"));
        }
        // the sync wrapper discards the return value (never adopted)
        return Ok(cx.new_native_fn("[Symbol.dispose]", 0, sync_dispose_wrapper, m));
    }
    let wk = cx.realm().wks.dispose.clone();
    let m = cx.get(value.clone(), wk)?;
    if m.is_undefined() || m.is_null() || !m.as_object().map_or(false, |o| cx.is_callable(o)) {
        return Err(JsError::type_err("property is not a function"));
    }
    Ok(m)
}

/// Call the wrapped `@@dispose` on `this` and drop its result.
fn sync_dispose_wrapper(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let m = cx.fn_data(f);
    cx.call(m, this, &[])?;
    Ok(JSValue::Undefined)
}

fn ds_adopt(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let (o, _) = ds_live(cx, this, f)?;
    let value = args.first().cloned().unwrap_or(JSValue::Undefined);
    let disposer = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    if !disposer.as_object().map_or(false, |x| cx.is_callable(x)) {
        return Err(JsError::type_err("not a function"));
    }
    let rec = cx.new_array_of(vec![value.clone(), disposer, JSValue::int(HINT_ADOPT)]);
    push_rec(cx, recs(cx, o)?, rec)?;
    Ok(value)
}

fn ds_defer(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let (o, _) = ds_live(cx, this, f)?;
    let disposer = args.first().cloned().unwrap_or(JSValue::Undefined);
    if !disposer.as_object().map_or(false, |x| cx.is_callable(x)) {
        return Err(JsError::type_err("not a function"));
    }
    let rec = cx.new_array_of(vec![JSValue::Undefined, disposer, JSValue::int(HINT_DEFER)]);
    push_rec(cx, recs(cx, o)?, rec)?;
    Ok(JSValue::Undefined)
}

/// `move()`: transfer the records to an instance of the *intrinsic* prototype
/// (a tampered global binding cannot redirect it) and mark the source spent.
fn ds_move(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let (o, class) = ds_live(cx, this, f)?;
    let src = recs(cx, o)?;
    let realm = cx.realm();
    let proto = if class == "AsyncDisposableStack" { realm.async_disposable_stack_proto } else { realm.disposable_stack_proto };
    let nv = stack_alloc(cx, proto, class);
    let dst = nv.as_object().unwrap();
    let dst_list = recs(cx, dst)?;
    // transfer in index order (quickjs swaps the buffer pointer); a
    // pop/push loop would flip the LIFO drain.
    let elems = cx.array_elems(src);
    for rec in elems {
        push_rec(cx, dst_list, rec)?;
    }
    cx.set(JSValue::Object(src), JSValue::from("length"), JSValue::int(0), false)?;
    mark_done(cx, o);
    Ok(nv)
}

fn ds_get_disposed(cx: &mut Context, this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let (o, _) = ds_recv(cx, this, f)?;
    Ok(JSValue::Bool(done(cx, o)))
}

/// `js_async_dispose_step`: one record's turn on the chain. As the fulfilled
/// handler (`$reject` false) it calls the disposer and forwards the result;
/// as the reject handler the argument is the pending error, which survives the
/// disposer's completion — wrapped as `SuppressedError` when the disposer
/// throws, re-raised untouched otherwise.
fn async_step(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let d = match cx.fn_data(f).as_object() {
        Some(o) => o,
        None => return Ok(JSValue::Undefined),
    };
    let arg = args.first().cloned().unwrap_or(JSValue::Undefined);
    let has_prev = flagged(cx, d, "$reject");
    let value = hidden(cx, d, "$value");
    let method = hidden(cx, d, "$method");
    let hint = hidden(cx, d, "$hint").as_number().unwrap_or(0.0) as i32;
    if method.is_undefined() {
        // a nullish resource still owes the chain its `Await(undefined)`
        if has_prev {
            return Err(JsError::throw(arg));
        }
        return Ok(JSValue::Undefined);
    }
    let ret = match call_disposer(cx, value, method, hint) {
        Ok(v) => v,
        Err(e) => {
            let new_err = to_thrown(cx, e);
            let thrown = if has_prev { new_suppressed(cx, new_err, arg) } else { new_err };
            return Err(JsError::throw(thrown));
        }
    };
    if !has_prev {
        // propagate the disposer's result; the next step awaits it
        return Ok(ret);
    }
    // await the disposer's result, then rethrow the pending error
    let settled = cx.promise_with(true, ret)?;
    let then = cx.get(settled.clone(), JSValue::from("then"))?;
    let rf = rethrow_data(cx, arg.clone(), false);
    let rr = rethrow_data(cx, arg, true);
    let on_f = cx.new_native_fn("disposeAsync.rethrow", 0, async_rethrow, rf);
    let on_r = cx.new_native_fn("disposeAsync.rethrow", 1, async_rethrow, rr);
    cx.call(then, settled, &[on_f, on_r])
}

/// `js_async_dispose_rethrow`: the positive side re-raises the stored error;
/// the negative side wraps it: `SuppressedError(new, previous)`.
fn async_rethrow(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    let d = match cx.fn_data(f).as_object() {
        Some(o) => o,
        None => return Err(JsError::type_err("disposeAsync lost its error")),
    };
    let prev = hidden(cx, d, "$prev");
    let reject = matches!(cx.heap.own_prop(d, &PropKey::from_atom(Atom::from("$reject"))), Some(Prop::Data { value: JSValue::Bool(true), .. }));
    if !reject {
        return Err(JsError::throw(prev));
    }
    let new_err = args.first().cloned().unwrap_or(JSValue::Undefined);
    Err(JsError::throw(new_suppressed(cx, new_err, prev)))
}

fn async_to_undef(_cx: &mut Context, _this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Undefined)
}

fn hidden(cx: &Context, o: JSObject, name: &str) -> JSValue {
    match cx.heap.own_prop(o, &PropKey::from_atom(Atom::from(name))) {
        Some(Prop::Data { value, .. }) => value.clone(),
        _ => JSValue::Undefined,
    }
}

/// Hidden boolean slot read (the `$reject` polarity bit).
fn flagged(cx: &Context, o: JSObject, name: &str) -> bool {
    matches!(hidden(cx, o, name), JSValue::Bool(true))
}
