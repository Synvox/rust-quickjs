//! Global function / value properties: `globalThis`, the numeric literals,
//! `eval`, number parsing, URI codecs, `console`, `queueMicrotask`, `performance`.
//!
//! `install` runs last in `create_realm`, so every intrinsic exists; protos are
//! still taken from the passed `realm` (during installs `cx.realm()` is the
//! unpatched skeleton). The number parsers are free functions reused by
//! `Number.parseInt` / `Number.parseFloat` (`super::number`). Property writes go
//! through `def`, hoisting `cx.intern` into its own statement — an inline
//! `cx.define_value(o, PropKey::Atom(cx.intern(k)), ..)` would borrow `cx`
//! mutably twice in one expression.

use crate::builtins::error::throw;
use crate::context::{Context, Job, Realm};
use crate::error::JsResult;
use crate::number as num;
use crate::object::*;
use crate::value::{Atom, JSValue};
use std::cell::Cell;
use std::rc::Rc;

const HIDDEN: PropFlags = PropFlags { writable: true, enumerable: false, configurable: true };

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let g = realm.global;
    let fproto = realm.function_proto;
    let obj_proto = realm.object_proto;

    // value properties
    def(cx, g, "globalThis", JSValue::Object(g), HIDDEN);
    let ro = PropFlags::READ_ONLY;
    def(cx, g, "undefined", JSValue::Undefined, ro);
    def(cx, g, "NaN", JSValue::number(f64::NAN), ro);
    def(cx, g, "Infinity", JSValue::number(f64::INFINITY), ro);

    for (name, len, f) in [
        ("eval", 1, eval_fn as crate::context::NativeFn),
        ("print", 0, print_fn as crate::context::NativeFn),
        ("parseInt", 2, parse_int),
        ("parseFloat", 1, parse_float),
        ("isNaN", 1, is_nan),
        ("isFinite", 1, is_finite),
        ("decodeURI", 1, decode_uri),
        ("decodeURIComponent", 1, decode_uri_component),
        ("encodeURI", 1, encode_uri),
        ("encodeURIComponent", 1, encode_uri_component),
        ("queueMicrotask", 1, queue_microtask),
        ("gc", 0, gc_fn as crate::context::NativeFn),
    ] {
        let fun = native(cx, name, len, f, fproto);
        def(cx, g, name, fun, HIDDEN);
    }

    // console: log/debug/info -> stdout, warn/error -> stderr
    let console = cx.new_object(Some(obj_proto));
    let co = console.as_object().unwrap();
    for (name, len, f) in [
        ("log", 1, console_log as crate::context::NativeFn),
        ("debug", 1, console_log),
        ("info", 1, console_log),
        ("warn", 1, console_warn),
        ("error", 1, console_error),
    ] {
        let fun = native(cx, name, len, f, fproto);
        def(cx, co, name, fun, HIDDEN);
    }
    def(cx, g, "console", console, HIDDEN);

    // performance.now(): milliseconds since the first call (monotonic).
    let perf = cx.new_object(Some(obj_proto));
    let po = perf.as_object().unwrap();
    let now_fn = native(cx, "now", 0, performance_now, fproto);
    def(cx, po, "now", now_fn, HIDDEN);
    def(cx, g, "performance", perf, HIDDEN);
}

fn def(cx: &mut Context, o: JSObject, key: &str, val: JSValue, flags: PropFlags) {
    let k = PropKey::Atom(cx.intern(key));
    cx.define_value(o, k, val, flags);
}

fn native(cx: &mut Context, name: &str, length: usize, call: crate::context::NativeFn, fproto: JSObject) -> JSValue {
    let f = cx.new_native_fn(name, length, call, JSValue::Undefined);
    // relink off the skeleton Function.prototype onto the real one
    if let Some(ObjectData::Function { proto, .. }) = cx.heap.get_mut(f.as_object().unwrap()) {
        *proto = Some(fproto);
    }
    f
}

// ——— eval ———

/// `eval(src)` — global-scope eval. A non-string argument is returned unchanged
/// (ECMA-262 §19.2.1.1 step 1).
/// quickjs-libc `print`: console.log to stdout.
fn print_fn(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let line = format_line(cx, args);
    println!("{line}");
    Ok(JSValue::Undefined)
}

fn eval_fn(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    match args.first() {
        Some(v @ JSValue::Str(_)) => {
            let src = v.as_str().unwrap().to_string();
            crate::runtime::eval_script(cx, &src, "<input>")
        }
        Some(v) => Ok(v.clone()),
        None => Ok(JSValue::Undefined),
    }
}

// ——— number parsing ———

fn first_as_string(cx: &mut Context, args: &[JSValue]) -> JsResult<Rc<str>> {
    match args.first() {
        Some(v) => cx.to_string(v.clone()),
        None => Ok(Rc::from("undefined")),
    }
}

/// `parseInt(string, radix)`. Omitted/undefined/NaN/0 radix autodetects
/// `0x`/`0b`/`0o` prefixes over base 10; explicit radix outside 2..=36 is NaN.
/// `0x` strips even at explicit radix 16 (spec quirk); `0b`/`0o` only autodetect.
pub fn parse_int_str(s: &str, radix: Option<f64>) -> f64 {
    let t = num::trim_js(s);
    if t.is_empty() {
        return f64::NAN;
    }
    let bytes = t.as_bytes();
    let mut i = 0usize;
    let negative = match bytes[0] {
        b'-' => {
            i = 1;
            true
        }
        b'+' => {
            i = 1;
            false
        }
        _ => false,
    };
    let mut explicit = false;
    let mut radix_u: u32 = 10;
    if let Some(r) = radix {
        if !r.is_nan() {
            let ri = num::to_integer(r);
            // radix 0 (and NaN) means "autodetecting base 10"; everything else
            // outside 2..=36 is NaN
            if ri == 0.0 {
                // keep autodetect default
            } else if (2.0..=36.0).contains(&ri) {
                explicit = true;
                radix_u = ri as u32;
            } else {
                return f64::NAN;
            }
        }
    }
    let rest = &t[i..];
    if rest.is_empty() {
        return f64::NAN;
    }
    let p = rest.as_bytes();
    let starts0 = p.first() == Some(&b'0');
    let second = p.get(1).copied();
    if starts0 && matches!(second, Some(b'x') | Some(b'X')) && (radix_u == 16 || !explicit) {
        radix_u = 16;
        i += 2;
    } else if !explicit && starts0 && matches!(second, Some(b'b') | Some(b'B')) {
        radix_u = 2;
        i += 2;
    } else if !explicit && starts0 && matches!(second, Some(b'o') | Some(b'O')) {
        radix_u = 8;
        i += 2;
    }
    let digits = &t[i..];
    let mut value: f64 = 0.0;
    let mut seen = 0usize;
    for c in digits.chars() {
        match c.to_digit(radix_u) {
            Some(d) => {
                value = value * radix_u as f64 + d as f64;
                seen += 1;
            }
            None => break,
        }
    }
    if seen == 0 {
        return f64::NAN;
    }
    if negative {
        -value
    } else {
        value
    }
}

/// `parseFloat(string)`: longest `StringNumericLiteral` prefix (decimal only —
/// `0x`/`0b`/`0o` parse as the leading `0`), else NaN.
pub fn parse_float_str(s: &str) -> f64 {
    let t = num::trim_js(s);
    if t.is_empty() {
        return f64::NAN;
    }
    let bytes = t.as_bytes();
    let mut i = 0usize;
    let negative = match bytes[0] {
        b'-' => {
            i = 1;
            true
        }
        b'+' => {
            i = 1;
            false
        }
        _ => false,
    };
    let rest = &t[i..];
    if rest.starts_with("Infinity") {
        return if negative { f64::NEG_INFINITY } else { f64::INFINITY };
    }
    let b = rest.as_bytes();
    let mut j = 0usize;
    while j < b.len() && b[j].is_ascii_digit() {
        j += 1;
    }
    let int_digits = j;
    let mut frac_digits = 0usize;
    if j < b.len() && b[j] == b'.' {
        j += 1;
        let fs = j;
        while j < b.len() && b[j].is_ascii_digit() {
            j += 1;
        }
        frac_digits = j - fs;
    }
    if int_digits == 0 && frac_digits == 0 {
        return f64::NAN;
    }
    let mut end = j;
    if j < b.len() && (b[j] == b'e' || b[j] == b'E') {
        let mut k = j + 1;
        if k < b.len() && (b[k] == b'+' || b[k] == b'-') {
            k += 1;
        }
        let es = k;
        while k < b.len() && b[k].is_ascii_digit() {
            k += 1;
        }
        if k > es {
            end = k;
        }
    }
    let v = rest[..end].parse::<f64>().unwrap_or(f64::NAN);
    if negative {
        -v
    } else {
        v
    }
}

fn parse_int(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let s = first_as_string(cx, args)?;
    let radix = match args.get(1) {
        None | Some(JSValue::Undefined) => None,
        Some(v) => Some(cx.to_number(v.clone())?),
    };
    Ok(JSValue::number(parse_int_str(&s, radix)))
}

fn parse_float(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let s = first_as_string(cx, args)?;
    Ok(JSValue::number(parse_float_str(&s)))
}

/// Global `isNaN` coerces through ToNumber (unlike `Number.isNaN`).
fn is_nan(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let n = cx.to_number(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    Ok(JSValue::Bool(n.is_nan()))
}

fn is_finite(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let n = cx.to_number(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    Ok(JSValue::Bool(n.is_finite()))
}

// ——— URI codecs ———

/// The `/URI-unescaped` set (kept by both encoders).
fn is_uri_unreserved(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.' | '!' | '~' | '*' | '\'' | '(' | ')')
}

/// The `/URI-reserved/` set (kept by `encodeURI`, escaped by component).
fn is_uri_reserved(c: char) -> bool {
    matches!(c, ';' | '/' | '?' | ':' | '@' | '&' | '=' | '+' | '$' | ',' | '#')
}

fn encode(s: &str, keep_reserved: bool) -> Result<String, ()> {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if is_uri_unreserved(c) || (keep_reserved && is_uri_reserved(c)) {
            out.push(c);
        } else {
            for byte in c.encode_utf8(&mut [0u8; 4]).bytes() {
                out.push('%');
                out.push_str(&format!("{byte:02X}"));
            }
        }
    }
    Ok(out)
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Decode exactly one complete percent-encoded UTF-8 sequence. Rejects lone
/// continuation bytes, wrong group lengths, overlong forms and surrogates
/// (all via the strict `from_utf8` check).
fn decode_seq(bytes: &[u8]) -> Result<char, ()> {
    let lead = bytes.first().copied().ok_or(())?;
    let wide = match lead {
        b if b < 0x80 => 1,
        b if (0xC0..0xE0).contains(&b) => 2,
        b if (0xE0..0xF0).contains(&b) => 3,
        b if (0xF0..0xF8).contains(&b) => 4,
        _ => return Err(()),
    };
    if bytes.len() != wide {
        return Err(());
    }
    let st = std::str::from_utf8(bytes).map_err(|_| ())?;
    let mut it = st.chars();
    match (it.next(), it.next()) {
        (Some(c), None) => Ok(c),
        _ => Err(()),
    }
}

/// Expected UTF-8 sequence length signalled by `lead` (0 for invalid leads).
fn seq_len(lead: u8) -> usize {
    match lead {
        0x00..=0x7F => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF7 => 4,
        _ => 0,
    }
}

/// `decodeURI` / `decodeURIComponent`. With `keep_reserved`, escapes that
/// decode to reserved characters stay escaped: the spec Decode step appends
/// the ORIGINAL escape text (`%2f` stays `%2f`, not `%2F` — ng-pinned).
fn decode(s: &str, keep_reserved: bool) -> Result<String, ()> {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < b.len() {
        if b[i] != b'%' {
            let start = i;
            while i < b.len() && b[i] != b'%' {
                i += 1;
            }
            out.push_str(std::str::from_utf8(&b[start..i]).map_err(|_| ())?);
            if i >= b.len() {
                break; // plain run can end the string
            }
        }
        let mut group: Vec<u8> = Vec::with_capacity(4);
        let esc_start = i;
        // read the lead escape, then consume exactly as many continuation
        // escapes as the UTF-8 sequence needs (so "%41%42" decodes to "AB")
        while i + 2 < b.len() || group.is_empty() {
            if b.get(i) != Some(&b'%') {
                return Err(());
            }
            let hi = hex_val(*b.get(i + 1).ok_or(())?);
            let lo = hex_val(*b.get(i + 2).ok_or(())?);
            match (hi, lo) {
                (Some(h), Some(l)) => {
                    group.push(h << 4 | l);
                    i += 3;
                }
                _ => return Err(()),
            }
            if group.len() == seq_len(group[0]) {
                break;
            }
            if group.len() == 4 {
                break;
            }
        }
        let c = decode_seq(&group)?;
        if keep_reserved && is_uri_reserved(c) {
            // reserved: re-emit the source escape text verbatim (case kept)
            out.push_str(&s[esc_start..i]);
        } else {
            out.push(c);
        }
    }
    Ok(out)
}

fn ok_str(s: String) -> JSValue {
    JSValue::from(Rc::<str>::from(s.as_str()))
}

fn fn_name(cx: &Context, f: JSObject) -> String {
    match cx.heap.get(f) {
        Some(ObjectData::Function { func, .. }) => func.name.as_ref().map(|a| a.as_str().to_string()).unwrap_or_else(|| "anonymous".into()),
        _ => "anonymous".into(),
    }
}

fn codec(cx: &mut Context, args: &[JSValue], f: JSObject, keep_reserved: bool, enc: bool) -> JsResult<JSValue> {
    let s = first_as_string(cx, args)?;
    let result = if enc {
        encode(&s, keep_reserved)
    } else {
        decode(&s, keep_reserved)
    };
    result.map(ok_str).map_err(|_| throw(cx, "URIError", &format!("{}: malformed URI", fn_name(cx, f))))
}

fn encode_uri(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    codec(cx, args, f, true, true)
}

fn encode_uri_component(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    codec(cx, args, f, false, true)
}

fn decode_uri(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    codec(cx, args, f, true, false)
}

fn decode_uri_component(cx: &mut Context, _this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
    codec(cx, args, f, false, false)
}

// ——— gc ———

/// `gc()`: quickjs-libc exposes `JS_RunGC` here. This engine owns its heap
/// through `Rc` + generational arena handles and never collects cycles, so
/// there is nothing to run: the global exists for test parity (`tests/*.js`
/// call it to flush pending garbage before an assertion) and is a documented
/// vacuous no-op.
fn gc_fn(cx: &mut Context, _this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let before = cx.heap.live;
    cx.gc_collect();
    Ok(JSValue::Number((before - cx.heap.live) as f64))
}

// ——— queueMicrotask ———

/// Enqueue `fn(...restArgs)` as a microtask on the realm's job queue.
fn queue_microtask(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let cb = args.first().cloned().unwrap_or(JSValue::Undefined);
    let callable = match cb.as_object() {
        Some(o) if cx.is_callable(o) => o,
        _ => return Err(throw(cx, "TypeError", "queueMicrotask requires a callback function")),
    };
    let rest = args.get(1..).map(<[JSValue]>::to_vec).unwrap_or_default();
    cx.enqueue_job(Job { callback: JSValue::Object(callable), this: JSValue::Undefined, args: rest, cap: None });
    Ok(JSValue::Undefined)
}

// ——— performance ———

thread_local! {
    /// First-call instant, so `performance.now()` counts up from 0 per thread.
    static START: Cell<Option<std::time::Instant>> = const { Cell::new(None) };
}

fn performance_now(_cx: &mut Context, _this: JSValue, _args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let ms = START.with(|c| {
        let base = c.get().unwrap_or_else(|| {
            let now = std::time::Instant::now();
            c.set(Some(now));
            now
        });
        base.elapsed().as_secs_f64() * 1000.0
    });
    Ok(JSValue::number(ms))
}

// ——— console ———

/// Compact JS-ish rendering: top-level strings raw, nested quoted, arrays
/// `[a, b]`, objects `{ a: 1 }`, errors `TypeError: msg`, functions
/// `[Function: name]`. Depth caps at 3 so deep/cyclic shapes terminate.
pub fn format(cx: &mut Context, v: JSValue, depth: usize) -> String {
    match v {
        JSValue::Undefined => "undefined".into(),
        JSValue::Null => "null".into(),
        JSValue::Bool(b) => (if b { "true" } else { "false" }).into(),
        JSValue::Number(n) => num::to_js_string(n),
        JSValue::Str(s) => {
            if depth == 0 {
                s.to_string()
            } else {
                format!("\"{}\"", s.escape_debug())
            }
        }
        JSValue::Symbol(o) => {
            let d = cx.symbol_desc(JSValue::Symbol(o)).map(|s| s.to_string()).unwrap_or_default();
            format!("Symbol({d})")
        }
        JSValue::Object(o) => format_object(cx, o, depth),
    }
}

/// Own payload copied out of the arena *before* re-entering `cx` to format
/// members (arena doctrine: never hold a heap borrow across a JS re-entry).
enum Shot {
    Prim(JSValue),
    Err(&'static str, Option<Rc<str>>),
    Func(String),
    Array(Vec<JSValue>),
    KV(Vec<(JSValue, JSValue)>),
    Vs(Vec<JSValue>),
    Lit(String),
    Tag(&'static str),
    Obj(Vec<(String, Prop)>),
}

fn snapshot(cx: &Context, o: JSObject) -> Option<Shot> {
    match cx.heap.get(o)? {
        ObjectData::Wrapper { prim, .. } => Some(Shot::Prim(prim.clone())),
        ObjectData::Error { err, props, .. } => Some(Shot::Err(
            err.kind,
            match props.get(&PropKey::Atom(Atom::from("message"))) {
                Some(Prop::Data { value: JSValue::Str(m), .. }) if !m.is_empty() => Some(m.rc().clone()),
                _ => None,
            },
        )),
        ObjectData::Function { func, .. } => Some(Shot::Func(match &func.flavor {
            FnFlavor::Native { name, .. } | FnFlavor::NativeCtor { name, .. } => name.as_str().to_string(),
            FnFlavor::Bound { .. } => "(bound)".into(),
            FnFlavor::Js(_) => func.name.as_ref().map(|a| a.as_str().to_string()).unwrap_or_default(),
        })),
        ObjectData::Array { data, .. } => Some(Shot::Array(data.elems.clone())),
        ObjectData::Map { entries, .. } => Some(Shot::KV(entries.iter().filter_map(|e| e.clone()).collect())),
        ObjectData::Set { entries, .. } => Some(Shot::Vs(entries.iter().filter_map(|e| e.clone()).collect())),
        ObjectData::RegExp { source, flags, .. } => Some(Shot::Lit(format!("/{source}/{flags}"))),
        ObjectData::Date { .. } => Some(Shot::Tag("[Date]")),
        ObjectData::Promise { .. } => Some(Shot::Lit("Promise { <pending> }".into())),
        ObjectData::ArrayBuffer { data, .. } => Some(Shot::Lit(format!("[ArrayBuffer byteLength={}]", data.bytes.len()))),
        ObjectData::TypedArray { view, .. } => Some(Shot::Lit(format!("[TypedArray length={}]", view.length))),
        ObjectData::DataView { .. } => Some(Shot::Tag("[DataView]")),
        ObjectData::SymbolObj { desc, .. } => Some(Shot::Lit(format!("Symbol({})", desc.as_deref().unwrap_or("")))),
        ObjectData::Proxy { .. } => Some(Shot::Tag("[object Proxy]")),
        ObjectData::Weak { .. } => Some(Shot::Tag("[WeakCollection]")),
        // render methods even though they are conventionally hidden (console.log
        // of a namespace-like object should be useful); skip `$` engine internals
        ObjectData::Ordinary { props, .. } => Some(Shot::Obj(
            props.iter().take(8).filter(|(k, _)| !matches!(k, PropKey::Atom(a) if a.starts_with('$'))).map(|(k, p)| (k.display().to_string(), p.clone())).collect(),
        )),
        ObjectData::Dead => Some(Shot::Tag("[Detached]")),
    }
}

fn format_object(cx: &mut Context, o: JSObject, depth: usize) -> String {
    let shot = match snapshot(cx, o) {
        Some(s) => s,
        None => return "[Detached]".into(),
    };
    match shot {
        Shot::Prim(p) => match p {
            JSValue::Number(n) => num::to_js_string(n),
            JSValue::Bool(b) => format!("[Boolean: {b}]"),
            JSValue::Str(s) => format!("\"{}\"", s.escape_debug()),
            other => format!("{other:?}"),
        },
        Shot::Err(kind, msg) => match msg {
            Some(m) => format!("{kind}: {m}"),
            None => kind.to_string(),
        },
        Shot::Func(name) => format!("[Function: {name}]"),
        Shot::Array(elems) => {
            if depth >= 3 {
                return "[Array]".into();
            }
            let parts: Vec<String> = elems.iter().map(|e| format(cx, e.clone(), depth + 1)).collect();
            format!("[{}]", parts.join(", "))
        }
        Shot::KV(entries) => {
            if depth >= 3 {
                return "[Map]".into();
            }
            let parts: Vec<String> = entries.iter().map(|(k, v)| format!("{} => {}", format(cx, k.clone(), depth + 1), format(cx, v.clone(), depth + 1))).collect();
            format!("Map({{ {} }})", parts.join(", "))
        }
        Shot::Vs(entries) => {
            if depth >= 3 {
                return "[Set]".into();
            }
            let parts: Vec<String> = entries.iter().map(|e| format(cx, e.clone(), depth + 1)).collect();
            format!("Set({{ {} }})", parts.join(", "))
        }
        Shot::Obj(props) => {
            if depth >= 3 {
                return "[Object]".into();
            }
            let parts: Vec<String> = props
                .iter()
                .map(|(k, p)| {
                    let v = match p {
                        Prop::Data { value, .. } => format(cx, value.clone(), depth + 1),
                        Prop::Accessor { .. } => "[Getter/Setter]".into(),
                    };
                    format!("{k}: {v}")
                })
                .collect();
            if parts.is_empty() {
                "{}".into()
            } else {
                format!("{{ {} }}", parts.join(", "))
            }
        }
        Shot::Lit(s) => s,
        Shot::Tag(t) => t.into(),
    }
}

/// One console line: arguments joined by a single space.
pub fn format_line(cx: &mut Context, args: &[JSValue]) -> String {
    args.iter().map(|a| format(cx, a.clone(), 0)).collect::<Vec<_>>().join(" ")
}

fn console_log(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    println!("{}", format_line(cx, args));
    Ok(JSValue::Undefined)
}

fn console_warn(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    eprintln!("{}", format_line(cx, args));
    Ok(JSValue::Undefined)
}

fn console_error(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    eprintln!("{}", format_line(cx, args));
    Ok(JSValue::Undefined)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;
    use crate::error::JsError;

    fn same(a: &JSValue, b: &JSValue) -> bool {
        match (a, b) {
            (JSValue::Object(x), JSValue::Object(y)) => x == y,
            _ => a.same_value(b),
        }
    }

    fn g(cx: &mut Context, n: &str) -> JSValue {
        cx.get(cx.global_value(), JSValue::from(n)).unwrap()
    }

    fn call(cx: &mut Context, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let f = g(cx, name);
        cx.call(f, cx.global_value(), args)
    }

    fn sv(v: JSValue) -> String {
        match v {
            JSValue::Str(r) => r.to_string(),
            other => format!("{other:?}"),
        }
    }

    fn n(v: JSValue) -> f64 {
        v.as_number().unwrap_or(f64::NAN)
    }

    fn neg_zero(v: f64) -> bool {
        v == 0.0 && v.is_sign_negative()
    }

    fn pi(s: &str) -> f64 {
        parse_int_str(s, None)
    }

    fn pir(s: &str, r: f64) -> f64 {
        parse_int_str(s, Some(r))
    }

    fn pf(s: &str) -> f64 {
        parse_float_str(s)
    }

    // ——— parseInt matrix ———

    #[test]
    fn parse_int_matrix() {
        let cases: &[(&str, f64)] = &[
            ("0", 0.0),
            ("42", 42.0),
            ("  42  ", 42.0),
            ("\t\n 7 \r", 7.0),
            ("-42", -42.0),
            ("+42", 42.0),
            ("42px", 42.0),
            ("px42", f64::NAN),
            ("", f64::NAN),
            ("   ", f64::NAN),
            ("0x10", 16.0),
            ("0X1f", 31.0),
            ("-0x10", -16.0),
            ("+0xff", 255.0),
            ("0x", f64::NAN),
            ("0x1g", 1.0),
            ("0b101", 5.0),
            ("0o17", 15.0),
            ("0777", 777.0),
            ("08", 8.0),
            ("1e3", 1.0),
            ("Infinity", f64::NAN),
            ("NaN", f64::NAN),
            ("null", f64::NAN),
            ("undefined", f64::NAN),
            ("3.9", 3.0),
            ("1_", 1.0),
            ("4294967296", 4294967296.0),
            ("0x1FFFFFFFFFFFFF", 9007199254740991.0),
            ("\u{00A0}5", 5.0),
            ("---5", f64::NAN),
        ];
        for (input, want) in cases {
            let got = pi(input);
            if want.is_nan() {
                assert!(got.is_nan(), "parseInt({input:?}) expected NaN, got {got}");
            } else {
                assert_eq!(got, *want, "parseInt({input:?})");
            }
        }
        assert!(neg_zero(pi("-0")), "parseInt(\"-0\") is -0");
        assert!(!neg_zero(pi("0")));
    }

    #[test]
    fn parse_int_radix_matrix() {
        let cases: &[(&str, f64, f64)] = &[
            ("ff", 16.0, 255.0),
            ("FF", 16.0, 255.0),
            ("0xff", 16.0, 255.0),
            ("0xFF", 16.0, 255.0),
            ("11", 2.0, 3.0),
            ("101", 2.0, 5.0),
            ("377", 8.0, 255.0),
            ("z", 36.0, 35.0),
            ("zz", 36.0, 1295.0),
            ("abc", 36.0, 13368.0),
            ("hello", 36.0, 29234652.0),
            ("10", 10.0, 10.0),
            ("10", 0.0, 10.0),
            ("0x10", 0.0, 16.0),
            ("0x10", 10.0, 0.0),
            ("8", 8.0, f64::NAN),
            ("3", 2.0, f64::NAN),
            ("2", 2.0, f64::NAN),
            ("-ff", 16.0, -255.0),
            ("  1f  ", 16.0, 31.0),
            ("0b11", 2.0, 0.0),
            ("0b11", 16.0, 2833.0),
            ("0o17", 8.0, 0.0),
            ("10", 5.9, 5.0),
            ("777", 8.0, 511.0),
            ("11", 4.0, 5.0),
        ];
        for (input, radix, want) in cases {
            let got = pir(input, *radix);
            if want.is_nan() {
                assert!(got.is_nan(), "parseInt({input:?}, {radix}) expected NaN, got {got}");
            } else {
                assert_eq!(got, *want, "parseInt({input:?}, {radix})");
            }
        }
        for bad in [1.0, 37.0, -1.0, 100.0] {
            assert!(pir("10", bad).is_nan(), "radix {bad} -> NaN");
        }
        assert_eq!(pir("42", f64::NAN), 42.0, "NaN radix -> autodetect base 10");
        assert_eq!(pir("0x10", f64::NAN), 16.0, "NaN radix autodetects hex");
    }

    // ——— parseFloat ———

    #[test]
    fn parse_float_matrix() {
        let cases: &[(&str, f64)] = &[
            ("3.14", 3.14),
            ("  2.5\t", 2.5),
            ("-1.5", -1.5),
            ("+1.5", 1.5),
            (".5", 0.5),
            ("5.", 5.0),
            ("1e3", 1000.0),
            ("1E+3", 1000.0),
            ("1e-3", 0.001),
            ("3.14abc", 3.14),
            ("abc", f64::NAN),
            ("", f64::NAN),
            (".", f64::NAN),
            ("-", f64::NAN),
            ("+", f64::NAN),
            ("e5", f64::NAN),
            ("1e", 1.0),
            ("1e+", 1.0),
            ("1.2.3", 1.2),
            ("Infinity", f64::INFINITY),
            ("-Infinity", f64::NEG_INFINITY),
            ("+Infinity", f64::INFINITY),
            ("infinity", f64::NAN),
            ("NaN", f64::NAN),
            ("0x10", 0.0),
            ("0b11", 0.0),
            ("0777", 777.0),
            ("0", 0.0),
            ("1_000", 1.0),
            ("null", f64::NAN),
            ("12abc34", 12.0),
            ("1.7976931348623157e+308", f64::MAX),
            ("1e400", f64::INFINITY),
            ("-1e400", f64::NEG_INFINITY),
        ];
        for (input, want) in cases {
            let got = pf(input);
            if want.is_nan() {
                assert!(got.is_nan(), "parseFloat({input:?}) expected NaN, got {got}");
            } else {
                assert_eq!(got, *want, "parseFloat({input:?})");
            }
        }
        assert!(neg_zero(pf("-0")), "parseFloat(\"-0\") is -0");
    }

    #[test]
    fn global_number_helpers() {
        let mut cx = Context::new();
        assert_eq!(n(call(&mut cx, "parseInt", &[JSValue::from("0x20")]).unwrap()), 32.0);
        assert_eq!(n(call(&mut cx, "parseInt", &[JSValue::from("77"), JSValue::from("8")]).unwrap()), 63.0);
        assert_eq!(n(call(&mut cx, "parseFloat", &[JSValue::from(" 6.02e23 ")]).unwrap()), 6.02e23);
        assert!(n(call(&mut cx, "parseFloat", &[]).unwrap()).is_nan(), "parseFloat() -> NaN");
        assert!(n(call(&mut cx, "parseInt", &[]).unwrap()).is_nan(), "parseInt() -> NaN");
        assert!(same(&call(&mut cx, "isNaN", &[JSValue::from("abc")]).unwrap(), &JSValue::TRUE), "isNaN coerces");
        assert!(same(&call(&mut cx, "isNaN", &[JSValue::int(1)]).unwrap(), &JSValue::FALSE));
        assert!(same(&call(&mut cx, "isNaN", &[JSValue::NAN]).unwrap(), &JSValue::TRUE));
        assert!(same(&call(&mut cx, "isNaN", &[JSValue::Undefined]).unwrap(), &JSValue::TRUE));
        assert!(same(&call(&mut cx, "isNaN", &[JSValue::from("5")]).unwrap(), &JSValue::FALSE));
        assert!(same(&call(&mut cx, "isFinite", &[JSValue::int(1)]).unwrap(), &JSValue::TRUE));
        assert!(same(&call(&mut cx, "isFinite", &[JSValue::from("1e400")]).unwrap(), &JSValue::FALSE), "isFinite coerces to Infinity");
        assert!(same(&call(&mut cx, "isFinite", &[JSValue::NAN]).unwrap(), &JSValue::FALSE));
        assert!(same(&call(&mut cx, "isFinite", &[JSValue::from("Infinity")]).unwrap(), &JSValue::FALSE));
    }

    // ——— global value properties ———

    #[test]
    fn global_values() {
        let mut cx = Context::new();
        let g = cx.global_value();
        let gt = cx.get(g.clone(), JSValue::from("globalThis")).unwrap();
        assert!(same(&gt, &g), "globalThis self-reference");
        let inf = cx.get(g.clone(), JSValue::from("Infinity")).unwrap();
        assert!(same(&inf, &JSValue::number(f64::INFINITY)));
        assert!(n(cx.get(g.clone(), JSValue::from("NaN")).unwrap()).is_nan());
        let und = cx.get(g.clone(), JSValue::from("undefined")).unwrap();
        assert!(same(&und, &JSValue::Undefined));
        let go = g.as_object().unwrap();
        for k in ["undefined", "NaN", "Infinity"] {
            let kown = PropKey::Atom(cx.intern(k));
            let p = cx.heap.own_prop(go, &kown).expect("own");
            assert!(!p.flags().writable, "{k} readonly");
            assert!(!p.flags().enumerable, "{k} hidden");
            assert!(!p.flags().configurable, "{k} non-configurable");
        }
        let kgt = PropKey::Atom(cx.intern("globalThis"));
        let gth = cx.heap.own_prop(go, &kgt).expect("globalThis own");
        assert!(gth.flags().writable && gth.flags().configurable && !gth.flags().enumerable, "globalThis hidden but writable");
        let gt2 = cx.get(g.clone(), JSValue::from("globalThis")).unwrap();
        assert_eq!(cx.typeof_value(gt2), "object");
        let _ = cx.set(g.clone(), JSValue::from("Infinity"), JSValue::int(0), true);
        let inf2 = cx.get(g.clone(), JSValue::from("Infinity")).unwrap();
        assert!(same(&inf2, &JSValue::number(f64::INFINITY)), "Infinity cannot be clobbered");
        let _ = cx.set(g.clone(), JSValue::from("undefined"), JSValue::int(1), false);
        let und2 = cx.get(g, JSValue::from("undefined")).unwrap();
        assert!(same(&und2, &JSValue::Undefined), "undefined cannot be clobbered");
    }

    // ——— URI codecs ———

    #[test]
    fn encode_uri_matrix() {
        assert_eq!(encode("hello world", true).unwrap(), "hello%20world");
        assert_eq!(encode("a/b?c=d&e#f", true).unwrap(), "a/b?c=d&e#f", "reserved kept");
        assert_eq!(encode("a/b?c=d&e#f", false).unwrap(), "a%2Fb%3Fc%3Dd%26e%23f", "component escapes reserved");
        assert_eq!(encode("~!*'()-_.", false).unwrap(), "~!*'()-_.", "unreserved kept");
        assert_eq!(encode("ä", false).unwrap(), "%C3%A4", "2-byte utf8");
        assert_eq!(encode("€", true).unwrap(), "%E2%82%AC", "3-byte utf8");
        assert_eq!(encode("😀", false).unwrap(), "%F0%9F%98%80", "4-byte utf8");
        assert_eq!(encode("%", false).unwrap(), "%25", "percent itself");
        assert_eq!(encode("", true).unwrap(), "");
        assert_eq!(encode("100%", true).unwrap(), "100%25");
        assert_eq!(encode("=", true).unwrap(), "=");
        assert_eq!(encode(",", true).unwrap(), ",");
        assert_eq!(encode("+", true).unwrap(), "+");
        assert_eq!(encode("@:", true).unwrap(), "@:");
        assert_eq!(encode(" ", false).unwrap(), "%20");
        assert_eq!(encode("<>", true).unwrap(), "%3C%3E");
        assert_eq!(encode(";", false).unwrap(), "%3B");
    }

    #[test]
    fn decode_uri_matrix() {
        assert_eq!(decode("a%20b", true).unwrap(), "a b");
        assert_eq!(decode("%C3%A4", false).unwrap(), "ä");
        assert_eq!(decode("%E2%82%AC", true).unwrap(), "€");
        assert_eq!(decode("%F0%9F%98%80", false).unwrap(), "😀");
        assert_eq!(decode("%2F", true).unwrap(), "%2F", "reserved stays escaped in decodeURI");
        assert_eq!(decode("%2f", true).unwrap(), "%2f", "reserved escape keeps its original case (spec Decode appends the source escape text)");
        assert_eq!(decode("%2F", false).unwrap(), "/", "decodeURIComponent unescapes reserved");
        assert_eq!(decode("%25", false).unwrap(), "%");
        assert_eq!(decode("plain", true).unwrap(), "plain");
        assert_eq!(decode("", false).unwrap(), "");
        assert_eq!(decode("%3Ca%3E", true).unwrap(), "<a>", "literal between escapes");
        assert_eq!(decode("%2B%3D%26", true).unwrap(), "%2B%3D%26", "reserved triple preserved");
        assert_eq!(decode("%2B", false).unwrap(), "+");
        assert!(decode("%", false).is_err(), "bare % -> URIError");
        assert!(decode("50%", true).is_err(), "trailing % throws");
        assert!(decode("%2", false).is_err(), "short escape");
        assert!(decode("%zz", false).is_err(), "non-hex");
        assert!(decode("%E2%82", false).is_err(), "truncated 3-byte");
        assert!(decode("%C0%80", false).is_err(), "overlong");
        assert!(decode("%FF", false).is_err(), "invalid lead");
        assert!(decode("%ED%A0%80", false).is_err(), "surrogate escape");
        assert!(decode("%80", false).is_err(), "continuation byte alone");
    }

    #[test]
    fn uri_roundtrip_and_errors() {
        let mut cx = Context::new();
        let src = "https://example.com/a b/c?q=ä&x=1#frag";
        let e = call(&mut cx, "encodeURI", &[JSValue::from(src)]).unwrap();
        assert_eq!(sv(e.clone()), "https://example.com/a%20b/c?q=%C3%A4&x=1#frag");
        let back = call(&mut cx, "decodeURI", &[e]).unwrap();
        assert_eq!(sv(back), src, "encodeURI roundtrip");
        let ec = call(&mut cx, "encodeURIComponent", &[JSValue::from(src)]).unwrap();
        assert_eq!(&sv(ec.clone())[..20], "https%3A%2F%2Fexampl", "component encodes ://");
        let back2 = call(&mut cx, "decodeURIComponent", &[ec]).unwrap();
        assert_eq!(sv(back2), src, "component roundtrip");
        let eqspace = call(&mut cx, "encodeURIComponent", &[JSValue::from("a=b c")]).unwrap();
        assert_eq!(sv(eqspace), "a%3Db%20c");
        let fortytwo = call(&mut cx, "encodeURIComponent", &[JSValue::number(42.0)]).unwrap();
        assert_eq!(sv(fortytwo), "42", "non-string arg coerced");
        let empty = call(&mut cx, "encodeURI", &[JSValue::from("")]).unwrap();
        assert_eq!(sv(empty), "");
        let bad = call(&mut cx, "decodeURIComponent", &[JSValue::from("%")]);
        assert!(matches!(bad, Err(JsError::Throw(_))), "decodeURIComponent('%') throws");
        let err = bad.unwrap_err().thrown_value();
        assert_eq!(sv(cx.get(err.clone(), JSValue::from("name")).unwrap()), "URIError");
        let uric = g(&mut cx, "URIError");
        assert!(cx.instance_of(err, uric).unwrap(), "URIError instanceof URIError");
        assert!(matches!(call(&mut cx, "decodeURI", &[JSValue::from("%zz")]), Err(JsError::Throw(_))));
        let noargs = call(&mut cx, "encodeURI", &[]).unwrap();
        assert_eq!(sv(noargs), "undefined", "missing arg coerces to \"undefined\"");
    }

    // ——— queueMicrotask ———

    /// Appends this function's own name to `data.order`, making job order observable.
    fn mark(cx: &mut Context, _this: JSValue, _args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        let box_o = cx.fn_data(f).as_object().unwrap();
        let tag = cx.fn_native_name(f).unwrap_or("x").to_string();
        let cur = match cx.get(JSValue::Object(box_o), JSValue::from("order")).unwrap() {
            JSValue::Str(r) => r.to_string(),
            _ => String::new(),
        };
        let next = format!("{cur}{tag}");
        let v = JSValue::from(Rc::<str>::from(next.as_str()));
        cx.set_obj(box_o, JSValue::from("order"), v, false)?;
        Ok(JSValue::Undefined)
    }

    /// `b` also enqueues `c`: nested microtasks append after the drained ones.
    fn mark_and_enqueue(cx: &mut Context, this: JSValue, args: &[JSValue], f: JSObject) -> JsResult<JSValue> {
        let data = cx.fn_data(f);
        mark(cx, this, args, f)?;
        let c = cx.new_native_fn("c", 0, mark, data);
        cx.enqueue_job(Job { callback: c, this: JSValue::Undefined, args: Vec::new(), cap: None });
        Ok(JSValue::Undefined)
    }

    fn order(cx: &mut Context, box_o: JSObject) -> String {
        match cx.get(JSValue::Object(box_o), JSValue::from("order")).unwrap() {
            JSValue::Str(r) => r.to_string(),
            _ => String::new(),
        }
    }

    #[test]
    fn microtask_order() {
        let mut cx = Context::new();
        let qm = g(&mut cx, "queueMicrotask");
        assert_eq!(cx.typeof_value(qm.clone()), "function");
        let len = cx.get(qm.clone(), JSValue::from("length")).unwrap();
        assert!(same(&len, &JSValue::int(1)));

        let box_v = cx.new_plain();
        let bo = box_v.as_object().unwrap();
        let a = cx.new_native_fn("a", 0, mark, box_v.clone());
        let b = cx.new_native_fn("b", 0, mark_and_enqueue, box_v.clone());

        // nothing enqueued yet
        assert!(!cx.has_jobs(), "queue starts empty");
        assert_eq!(order(&mut cx, bo), "");
        // queueMicrotask enqueues but never runs synchronously
        cx.call(qm.clone(), JSValue::Undefined, &[a.clone()]).unwrap();
        cx.call(qm.clone(), JSValue::Undefined, &[b.clone()]).unwrap();
        assert!(cx.has_jobs(), "two microtasks queued");
        assert_eq!(order(&mut cx, bo), "", "microtasks do not run synchronously");
        // FIFO: a then b; b enqueues c, which lands at the back
        cx.run_jobs().unwrap();
        assert_eq!(order(&mut cx, bo), "abc", "microtask FIFO with nested append");
        assert!(!cx.has_jobs(), "queue drained");

        // extra args are forwarded; callback name still records
        let box2 = cx.new_plain();
        let echo = cx.new_native_fn("d", 0, mark, box2.clone());
        cx.call(qm.clone(), JSValue::Undefined, &[echo, JSValue::int(7)]).unwrap();
        assert_eq!(order(&mut cx, box2.as_object().unwrap()), "");
        cx.run_jobs().unwrap();
        assert_eq!(order(&mut cx, box2.as_object().unwrap()), "d");

        // two queued in order survive a single drain
        let box3 = cx.new_plain();
        let fx = cx.new_native_fn("x", 0, mark, box3.clone());
        let fy = cx.new_native_fn("y", 0, mark, box3.clone());
        cx.call(qm.clone(), JSValue::Undefined, &[fx]).unwrap();
        cx.call(qm.clone(), JSValue::Undefined, &[fy]).unwrap();
        cx.run_jobs().unwrap();
        assert_eq!(order(&mut cx, box3.as_object().unwrap()), "xy");

        // non-callable -> real TypeError object
        for bad in [JSValue::int(1), JSValue::from("x"), JSValue::Undefined, JSValue::Null] {
            let r = cx.call(qm.clone(), JSValue::Undefined, &[bad.clone()]);
            assert!(matches!(r, Err(JsError::Throw(_))), "queueMicrotask({bad:?}) -> TypeError");
        }
        assert!(matches!(cx.call(qm.clone(), JSValue::Undefined, &[]), Err(JsError::Throw(_))));
        let e = cx.call(qm, JSValue::Undefined, &[JSValue::int(1)]).unwrap_err().thrown_value();
        assert_eq!(sv(cx.get(e.clone(), JSValue::from("name")).unwrap()), "TypeError");
        let te = g(&mut cx, "TypeError");
        assert!(cx.instance_of(e, te).unwrap(), "thrown TypeError is a real object");
    }

    // ——— console / format ———

    #[test]
    fn formatting() {
        let mut cx = Context::new();
        assert_eq!(format(&mut cx, JSValue::Undefined, 0), "undefined");
        assert_eq!(format(&mut cx, JSValue::Null, 0), "null");
        assert_eq!(format(&mut cx, JSValue::TRUE, 0), "true");
        assert_eq!(format(&mut cx, JSValue::FALSE, 0), "false");
        assert_eq!(format(&mut cx, JSValue::number(1.5), 0), "1.5");
        assert_eq!(format(&mut cx, JSValue::NAN, 0), "NaN");
        assert_eq!(format(&mut cx, JSValue::number(f64::INFINITY), 0), "Infinity");
        assert_eq!(format(&mut cx, JSValue::int(42), 0), "42");
        assert_eq!(format(&mut cx, JSValue::from("hi"), 0), "hi", "top-level string raw");
        assert_eq!(format(&mut cx, JSValue::from("hi"), 1), "\"hi\"", "nested string quoted");
        assert_eq!(format_line(&mut cx, &[JSValue::from("a"), JSValue::int(1)]), "a 1", "args joined by space");
        assert_eq!(format_line(&mut cx, &[]), "");
        let arr = cx.new_array_of(vec![JSValue::int(1), JSValue::from("x")]);
        assert_eq!(format(&mut cx, arr, 0), "[1, \"x\"]");
        let empty_arr = cx.new_array_of(Vec::new());
        assert_eq!(format(&mut cx, empty_arr, 0), "[]");
        let obj = cx.new_plain();
        cx.set(obj.clone(), JSValue::from("a"), JSValue::int(1), false).unwrap();
        assert_eq!(format(&mut cx, obj, 0), "{ a: 1 }");
        let empty_obj = cx.new_plain();
        assert_eq!(format(&mut cx, empty_obj, 0), "{}", "empty object");
        let err = cx.new_error("TypeError", "bad");
        assert_eq!(format(&mut cx, err, 0), "TypeError: bad");
        let plain_err = cx.new_error("Error", "");
        assert_eq!(format(&mut cx, plain_err, 0), "Error");
        let fnv = g(&mut cx, "parseInt");
        assert_eq!(format(&mut cx, fnv, 0), "[Function: parseInt]");
        let sym = cx.new_symbol(Some("tag"));
        assert_eq!(format(&mut cx, sym, 0), "Symbol(tag)");
        let nosym = cx.new_symbol(None);
        assert_eq!(format(&mut cx, nosym, 0), "Symbol()");
        let l1 = cx.new_array_of(vec![JSValue::int(1)]);
        let l2 = cx.new_array_of(vec![l1]);
        let l3 = cx.new_array_of(vec![l2]);
        let deep = cx.new_array_of(vec![l3]);
        assert_eq!(format(&mut cx, deep, 0), "[[[[Array]]]]", "depth capped at 3");
        let bo = g(&mut cx, "Boolean");
        let boxed = cx.construct(bo, &[JSValue::TRUE], None).unwrap();
        assert_eq!(format(&mut cx, boxed, 0), "[Boolean: true]");
        let console = g(&mut cx, "console");
        assert_eq!(format(&mut cx, console, 0), "{ log: [Function: log], debug: [Function: debug], info: [Function: info], warn: [Function: warn], error: [Function: error] }", "console renders methods");
    }

    #[test]
    fn console_and_performance() {
        let mut cx = Context::new();
        let console = g(&mut cx, "console");
        assert_eq!(cx.typeof_value(console.clone()), "object");
        for m in ["log", "error", "warn", "debug", "info"] {
            let f = cx.get(console.clone(), JSValue::from(m)).unwrap();
            assert_eq!(cx.typeof_value(f.clone()), "function", "console.{m}");
            let got = cx.call(f, console.clone(), &[JSValue::from("x"), JSValue::int(2)]).unwrap();
            assert!(same(&got, &JSValue::Undefined), "console.{m} returns undefined");
        }
        let err = cx.new_error("RangeError", "big");
        assert_eq!(format_line(&mut cx, &[JSValue::from("warn:"), err]), "warn: RangeError: big");
        let arr = cx.new_array_of(vec![JSValue::TRUE]);
        assert_eq!(format_line(&mut cx, &[arr]), "[true]");

        let perf = g(&mut cx, "performance");
        assert_eq!(cx.typeof_value(perf.clone()), "object");
        let now_fn = cx.get(perf.clone(), JSValue::from("now")).unwrap();
        assert_eq!(cx.typeof_value(now_fn.clone()), "function");
        let t0 = n(cx.call(now_fn.clone(), perf.clone(), &[]).unwrap());
        let t1 = n(cx.call(now_fn, perf, &[]).unwrap());
        assert!(t0 >= 0.0 && t1 >= t0, "performance.now is monotonic ({t0} -> {t1})");
    }

    #[test]
    fn eval_hook() {
        let mut cx = Context::new();
        let eval = g(&mut cx, "eval");
        assert_eq!(cx.typeof_value(eval.clone()), "function");
        let len = cx.get(eval.clone(), JSValue::from("length")).unwrap();
        assert!(same(&len, &JSValue::int(1)));
        // non-string arguments are returned untouched
        let seven = cx.call(eval.clone(), JSValue::Undefined, &[JSValue::int(7)]).unwrap();
        assert!(same(&seven, &JSValue::int(7)));
        let none = cx.call(eval.clone(), JSValue::Undefined, &[]).unwrap();
        assert!(same(&none, &JSValue::Undefined));
        let null = cx.call(eval.clone(), JSValue::Undefined, &[JSValue::Null]).unwrap();
        assert!(same(&null, &JSValue::Null));
        // string source goes through the script pipeline
        let r = cx.call(eval.clone(), JSValue::Undefined, &[JSValue::from("1+1")]);
        assert!(r.is_ok());
        assert!(!cx.has_jobs(), "eval leaves no stray jobs");
    }

    #[test]
    fn global_surface_wired() {
        let mut cx = Context::new();
        for name in ["parseInt", "parseFloat", "isNaN", "isFinite", "eval", "encodeURI", "encodeURIComponent", "decodeURI", "decodeURIComponent", "queueMicrotask", "console", "performance", "globalThis", "NaN", "Infinity", "undefined"] {
            assert!(cx.has(cx.global_value(), JSValue::from(name)).unwrap(), "{name} present on global");
        }
        let pi_v = g(&mut cx, "parseInt");
        let il = cx.get(pi_v, JSValue::from("length")).unwrap();
        assert!(same(&il, &JSValue::int(2)));
        let pf_v = g(&mut cx, "parseFloat");
        let fl = cx.get(pf_v, JSValue::from("length")).unwrap();
        assert!(same(&fl, &JSValue::int(1)));
        let dc_v = g(&mut cx, "decodeURIComponent");
        assert_eq!(sv(cx.get(dc_v, JSValue::from("name")).unwrap()), "decodeURIComponent");
        let isnan_o = g(&mut cx, "isNaN").as_object().unwrap();
        let fp = cx.realm().function_proto;
        assert_eq!(cx.heap.proto_of(isnan_o).flatten(), Some(fp), "helpers on Function.prototype");
        let con_o = g(&mut cx, "console").as_object().unwrap();
        let op = cx.realm().object_proto;
        assert_eq!(cx.heap.proto_of(con_o).flatten(), Some(op), "console has Object.prototype");
        let per_o = g(&mut cx, "performance").as_object().unwrap();
        assert_eq!(cx.heap.proto_of(per_o).flatten(), Some(cx.realm().object_proto));
    }
}
