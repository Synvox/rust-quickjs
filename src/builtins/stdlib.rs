//! Late additions: `DOMException` and the base64 globals (`atob`/`btoa`).
//!
//! DOMException follows the Web IDL shape quickjs-ng installs: the proto is
//! chained to `%Error.prototype`, carries enumerable+configurable get-only
//! accessors (`name`/`message`/`code`) plus the 25 legacy `*_ERR` code
//! constants, and instances store their `name`/`message` in `ErrorData.dom`
//! (own property list is exactly `["stack"]`, per node).

use crate::builtins::{attach_ctor, def_getter};
use crate::context::{Context, Realm};
use crate::error::{JsError, JsResult};
use crate::object::*;
use crate::value::{Atom, JSValue};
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
}

// ——— DOMException ———

fn install_dom_exception(cx: &mut Context, realm: &mut Realm) {
    let err_proto = realm.error_protos["Error"];
    let proto = cx.alloc_proto(ObjKind::Ordinary, "DOMException", Some(err_proto));

    def_getter(cx, proto, "name", get_name, None);
    def_getter(cx, proto, "message", get_message, None);
    def_getter(cx, proto, "code", get_code, None);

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
        Some(d) => JSValue::Str(d.name.clone()),
        None => JSValue::from(""),
    })
}

fn get_message(cx: &mut Context, this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(match dom_slots(cx, this) {
        Some(d) => JSValue::Str(d.message.clone()),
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
