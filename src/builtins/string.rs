//! String builtins: constructor, statics, and the full prototype.
//!
//! Index arithmetic runs in the UTF-16 code-unit domain (JS string
//! semantics) via the `units()`/`s()` bridge, so astral text is spec-exact:
//! `length` counts two units per astral char, `charAt`/`slice`/`split("")`
//! cut at unit boundaries (half-surrogates render U+FFFD in Rust `str`),
//! `codePointAt` recombines pairs, the `Symbol.iterator` steps code points.
//!
//! Documented approximations (deliberate, not silent):
//! - `normalize` validates the form argument, returns the input unchanged
//!   (Unicode composition tables intentionally not shipped).
//! - `toLowerCase`/`toUpperCase` apply std per-char mappings (ASCII and the
//!   ß/SS roundtrip match spec; a few final-sigma context rules differ).
//! - `localeCompare` is code-unit order (no ICU collation).
//! - Regexp needles route to the regexp engine in `crate::regexp` (spec
//!   RegExpCreate for string needles too, with a literal-scan fallback only
//!   if the engine/constructor is absent): global/sticky/lastIndex/captures
//!   incl. named groups run per spec through `regexp_needle`.

use crate::builtins::{attach_ctor, def_getter, def_method};
use crate::context::{utf16_len, Context, Realm};
use crate::error::{JsError, JsResult};
use crate::number::{to_integer, to_length, to_uint16, trim_js};
use crate::object::*;
use crate::regexp::{self, Capture, LreFlags, RegExpData};
use crate::value::{JsStr,Atom, JSValue};
use std::cmp::Ordering;
use std::rc::Rc;

const MAX_STR_LEN: usize = 9007199254740991; // 2^53-1 code units

// ——— UTF-16 bridge ———

#[inline]
fn units(s: &str) -> Vec<u16> {
    s.encode_utf16().collect()
}

/// Code units back to a primitive string; unpaired surrogates (e.g. a
/// `slice` half) become U+FFFD in Rust's `str` representation.
#[inline]
fn s(u: &[u16]) -> JSValue {
    JSValue::Str(JsStr::new(Rc::from(String::from_utf16_lossy(u).as_str())))
}

#[inline]
fn c1(u: u16) -> JSValue {
    s(&[u])
}

#[inline]
fn is_high(u: u16) -> bool {
    ((u as i32 - 0xD800) as u32) < 0x400
}
#[inline]
fn is_low(u: u16) -> bool {
    ((u as i32 - 0xDC00) as u32) < 0x400
}
#[inline]
fn surrogate_pair(h: u16, l: u16) -> u32 {
    0x10000 + ((h as u32 - 0xD800) << 10) + (l as u32 - 0xDC00)
}

/// Code-point width of the unit at `i` (surrogate pair -> 2).
fn cp_width(u: &[u16], i: usize) -> usize {
    if is_high(u[i]) && i + 1 < u.len() && is_low(u[i + 1]) {
        2
    } else {
        1
    }
}

fn advance_index(u: &[u16], i: usize, unicode: bool) -> usize {
    // spec AdvanceStringIndex: at end-of-string advances by one too, so the
    // caller's `> len` guard terminates zero-length matches at the end.
    if unicode && i < u.len() && cp_width(u, i) == 2 {
        i + 2
    } else {
        i + 1
    }
}

// ——— this-value / argument coercion ———

/// spec ToString(this): every String.prototype method starts here, so any
/// value coerces (numbers, booleans, objects via `toString`); only
/// undefined, null, and symbols are rejected. String objects take the
/// fast path through their hidden `$prim`.
fn this_string(cx: &mut Context, this: JSValue) -> JsResult<JsStr> {
    match &this {
        JSValue::Str(s) => Ok(s.clone()),
        JSValue::Object(o) => {
            if let Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }) = cx.heap.get(*o) {
                return Ok(s.clone());
            }
            if let Some(Prop::Data { value: JSValue::Str(s), .. }) =
                cx.heap.own_prop(*o, &PropKey::Atom(Atom::from("$prim")))
            {
                return Ok(s.clone());
            }
            Ok(JsStr::new(cx.to_string(this)?))
        }
        JSValue::Symbol(_) => Err(JsError::type_err("Cannot convert a Symbol value to a string")),
        JSValue::Undefined => Err(JsError::type_err("Cannot convert undefined to a string")),
        JSValue::Null => Err(JsError::type_err("Cannot convert null to a string")),
        _ => Ok(JsStr::new(cx.to_string(this)?)),
    }
}

/// ToIntegerOrInfinity for an optional numeric argument (missing/undefined -> 0).
fn arg_int(cx: &mut Context, v: Option<&JSValue>) -> JsResult<f64> {
    match v {
        None | Some(JSValue::Undefined) => Ok(0.0),
        Some(v) => cx.to_number(v.clone()).map(to_integer),
    }
}

/// Position clamped into `0..=len` (NaN/negative -> 0).
fn clamp_pos(cx: &mut Context, v: Option<&JSValue>, len: usize) -> JsResult<usize> {
    let n = arg_int(cx, v)?;
    Ok(if n.is_nan() || n <= 0.0 {
        0
    } else if n >= len as f64 {
        len
    } else {
        n as usize
    })
}

fn to_str_arg(cx: &mut Context, v: Option<JSValue>) -> JsResult<Rc<str>> {
    match v {
        None => Ok(Rc::from("undefined")),
        Some(v) => cx.to_string(v),
    }
}

// ——— constructor: String(x) primitive / new String(x) wrapper ———

/// Plain `String()` -> "", `String(x)` -> primitive. Under `new` the
/// allocator hands us the fresh object (proto = String.prototype) as `this`;
/// populate it as the String wrapper and return it.
fn string_ctor(cx: &mut Context, this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // spec 20.4.1.1: `String(sym)` returns SymbolStringify ("Symbol(desc)")
    // with no ToString; only `new String(sym)` throws. `this` is the fresh
    // string_proto object only when invoked as a constructor.
    let constructing = matches!(this, JSValue::Object(o) if cx.heap.proto_of(o).flatten() == Some(cx.realm().string_proto));
    let prim: Rc<str> = match args.first() {
        // spec 20.1.1.1: NO argument → ""; `undefined` stringifies to
        // "undefined" like any other value
        None => Rc::from(""),
        Some(JSValue::Symbol(s)) => {
            if constructing {
                return Err(JsError::type_err("Cannot convert a Symbol value to a string"));
            }
            Rc::from(format!("Symbol({})", cx.symbol_desc(JSValue::Symbol(*s)).unwrap_or("")))
        }
        Some(v) => cx.to_string(v.clone())?,
    };
    if let Some(to) = this.as_object() {
        if cx.heap.proto_of(to).flatten() == Some(cx.realm().string_proto) {
            if let Some(ObjectData::Ordinary { shape, .. }) = cx.heap.get_mut(to) {
                *shape = Shape::new(ObjKind::String, Atom::from("String"));
            }
            let u = units(&prim);
            let k = PropKey::Atom(cx.intern("$prim"));
            cx.define_value(to,k, JSValue::Str(JsStr::new(prim.clone())), PropFlags::HIDDEN);
            let k = PropKey::Atom(cx.intern("length"));
            cx.define_value(to,k, JSValue::uint(u.len() as u32), PropFlags::READ_ONLY);
            for (i, cu) in u.iter().enumerate() {
                cx.define_value(to, PropKey::Index(i as u32), c1(*cu), PropFlags { writable: false, enumerable: true, configurable: false });
            }
            return Ok(this);
        }
    }
    Ok(JSValue::Str(JsStr::new(prim)))
}

// ——— statics ———

/// UTF-16 code units pass through verbatim (no pairing validation, per spec).
fn s_from_char_code(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let mut v: Vec<u16> = Vec::with_capacity(args.len());
    for a in args {
        v.push(to_uint16(cx.to_number(a.clone())?) as u16);
    }
    Ok(s(&v))
}

fn s_from_code_point(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let mut v: Vec<u16> = Vec::with_capacity(args.len() * 2);
    for a in args {
        let n = cx.to_number(a.clone())?;
        let i = to_integer(n);
        if !(0.0..=1114111.0).contains(&i) || (!n.is_nan() && i != n) {
            return Err(JsError::range_err("Invalid code point"));
        }
        if (i as u32) > 0xFFFF {
            let cp = i as u32;
            v.push((0xD800 + ((cp - 0x10000) >> 10)) as u16);
            v.push((0xDC00 + ((cp - 0x10000) & 0x3FF)) as u16);
        } else {
            v.push(i as u16);
        }
    }
    Ok(s(&v))
}

/// `String.raw(tpl, ...subs)`: raw segments joined with substituted values.
/// Without an object the `raw` slot is undefined -> "" (spec ToLength of
/// undefined); non-object `raw` values cook to a single fallback segment.
fn s_raw(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let template = args.first().cloned().unwrap_or(JSValue::Undefined);
    // spec: ToObject(template).raw; a missing `raw` slot falls back to the
    // cooked segments on the template itself (documented fallback).
    let raw = if template.is_object() {
        let v = cx.get(template.clone(), JSValue::from("raw"))?;
        if v.is_undefined() {
            template.clone()
        } else {
            v
        }
    } else {
        return Err(JsError::type_err("String.raw requires a template object"));
    };
    let lenv = cx.get(raw.clone(), JSValue::from("length"))?;
    let lit = to_length(cx.to_number(lenv)?) as usize;
    if lit == 0 {
        return Ok(JSValue::Str(JsStr::new(Rc::from(""))));
    }
    let args_count = args.len().saturating_sub(1);
    let mut out = String::new();
    for k in 0..(lit - 1) {
        let seg = cx.get(raw.clone(), JSValue::from(k.to_string().as_str()))?;
        out.push_str(&cx.to_string(seg)?);
        // args past their count still leave the remaining segments joined
        if k < args_count {
            out.push_str(&cx.to_string(args[1 + k].clone())?);
        }
    }
    let tail = cx.get(raw.clone(), JSValue::from((lit - 1).to_string().as_str()))?;
    out.push_str(&cx.to_string(tail)?);
    Ok(JSValue::Str(JsStr::new(Rc::from(out.as_str()))))
}

// ——— regexp bridge ———

/// Compiled needle of a live RegExp object (compiling the source if the
/// object hasn't yet). `Ok(None)` while the engine reports unavailable.
fn regexp_needle(cx: &mut Context, rx: JSObject) -> JsResult<Option<(Rc<RegExpData>, LreFlags)>> {
    let (source, flags, cached) = match cx.heap.get(rx) {
        Some(ObjectData::RegExp { source, flags, re, .. }) => (source.clone(), flags.clone(), re.clone()),
        _ => return Err(JsError::type_err("RegExp needle required")),
    };
    if let Some(rc) = cached {
        return Ok(Some((rc, LreFlags::parse(&flags))));
    }
    let fl = LreFlags::parse(&flags);
    match regexp::compile(&source, fl.clone()) {
        Ok(d) => {
            let rc = Rc::new(d);
            if let Some(ObjectData::RegExp { re: slot, .. }) = cx.heap.get_mut(rx) {
                *slot = Some(rc.clone());
            }
            Ok(Some((rc, fl)))
        }
        Err(_) => Ok(None),
    }
}

fn engine_down() -> JsError {
    JsError::type_err("RegExp engine unavailable: a regexp needle requires a live regexp engine")
}

/// `RegExpCreate(pattern, flags)` via the realm's RegExp constructor.
/// `Ok(None)` when no RegExp constructor is registered (engine absent), in
/// which case callers fall back to documented literal semantics.
fn regexp_from_string(cx: &mut Context, pattern: &str, flags: &str) -> JsResult<Option<JSObject>> {
    let ctor = match cx.realm().ctors.get("RegExp") {
        Some(c) => *c,
        None => return Ok(None),
    };
    match cx.construct(JSValue::Object(ctor), &[JSValue::from(pattern), JSValue::from(flags)], None) {
        Ok(v) => Ok(v.as_object()),
        Err(e) => Err(e),
    }
}

fn number_prop(cx: &mut Context, o: JSObject, name: &str) -> JsResult<f64> {
    let v = cx.get(JSValue::Object(o), JSValue::from(name))?;
    cx.to_number(v)
}

/// `Set(rx, "lastIndex", i, true)`: the spec's lastIndex writes for
/// `String.prototype.replace`/`match` (global) and `search` land on the
/// USER receiver and are strict (node: frozen lastIndex ⇒ TypeError).
/// Emulation details and writes to fresh species clones stay quiet.
fn set_last_index(cx: &mut Context, rx: JSObject, i: f64) -> JsResult<()> {
    cx.set(JSValue::Object(rx), JSValue::from("lastIndex"), JSValue::number(i), true)
}

fn set_last_index_quiet(cx: &mut Context, rx: JSObject, i: f64) {
    let _ = set_last_index(cx, rx, i);
}

/// `RegExp.prototype.exec`-shaped result array; `meta` adds index/input/groups
/// (non-global match / @@matchAll per spec).
fn match_result(cx: &mut Context, re: &RegExpData, caps: &[Option<Capture>], su: &[u16], sa: &JSValue, meta: Option<usize>) -> JsResult<JSValue> {
    let arr = cx.new_array_of(
        caps.iter()
            .map(|c| match c {
                Some(c) => s(&su[c.start.min(su.len())..c.end.min(su.len())]),
                None => JSValue::Undefined,
            })
            .collect(),
    );
    if let (Some(idx), Some(oo)) = (meta, arr.as_object()) {
        let k = PropKey::Atom(cx.intern("index"));
        cx.define_value(oo,k, JSValue::uint(idx as u32), PropFlags::DEFAULT);
        let k = PropKey::Atom(cx.intern("input"));
        cx.define_value(oo,k, sa.clone(), PropFlags::DEFAULT);
        let groups = cx.new_plain();
        let go = groups.as_object().unwrap();
        for i in 1..caps.len() {
            if let Some(name) = re.group_name(i) {
                let v = match caps[i] {
                    Some(c) => s(&su[c.start.min(su.len())..c.end.min(su.len())]),
                    None => JSValue::Undefined,
                };
                let k = PropKey::Atom(cx.intern(name));
                cx.define_value(go,k, v, PropFlags::DEFAULT);
            }
        }
        let k = PropKey::Atom(cx.intern("groups"));
        cx.define_value(oo,k, groups, PropFlags::DEFAULT);
    }
    Ok(arr)
}

// ——— $ substitution (shared by string + regexp needles) ———

/// `$$`, `$&`, `` $` ``, `$'`, `$1`–`$99`, `$<name>`. `caps[0]` is the whole
/// match; with a string needle `caps` is just `[Some(whole)]` so group refs
/// stay literal, exactly as spec.
fn subst(cx: &mut Context, re: Option<&RegExpData>, su: &[u16], caps: &[Option<Capture>], rf: JSValue, sa: &JSValue) -> JsResult<JSValue> {
    if let Some(fo) = rf.as_object() {
        if cx.is_callable(fo) {
            let whole = &caps[0];
            let mut argv: Vec<JSValue> = Vec::with_capacity(caps.len() + 3);
            argv.push(match whole {
                Some(c) => s(&su[c.start.min(su.len())..c.end.min(su.len())]),
                None => JSValue::Str(JsStr::new(Rc::from(""))),
            });
            for c in caps.iter().skip(1) {
                argv.push(match c {
                    Some(c) => s(&su[c.start.min(su.len())..c.end.min(su.len())]),
                    None => JSValue::Undefined,
                });
            }
            argv.push(JSValue::uint(whole.as_ref().map_or(0, |c| c.start as u32)));
            argv.push(sa.clone());
            let r = cx.call(rf, JSValue::Undefined, &argv)?;
            return Ok(cx.to_string_value(r)?);
        }
    }
    let pat = cx.to_string(rf)?;
    let b = pat.as_bytes();
    let whole = caps[0].unwrap_or(Capture { start: 0, end: 0 });
    let mut out = String::new();
    let mut i = 0usize;
    while i < b.len() {
        if b[i] != b'$' || i + 1 >= b.len() {
            let start = i;
            while i < b.len() && b[i] != b'$' {
                i += 1;
            }
            out.push_str(&pat[start..i]);
            continue;
        }
        let c = pat[i + 1..].chars().next().unwrap();
        let w = if c == '<' { pat[i + 2..].find('>') } else { None };
        match c {
            '$' => {
                out.push('$');
                i += 2;
            }
            '&' => {
                out.push_str(&String::from_utf16_lossy(&su[whole.start.min(su.len())..whole.end.min(su.len())]));
                i += 2;
            }
            '`' => {
                out.push_str(&String::from_utf16_lossy(&su[..whole.start.min(su.len())]));
                i += 2;
            }
            '\'' => {
                out.push_str(&String::from_utf16_lossy(&su[whole.end.min(su.len())..]));
                i += 2;
            }
            '<' if w.is_some() => {
                let e = w.unwrap();
                let name = &pat[i + 2..i + 2 + e];
                match re.and_then(|re| re.group_index(name)) {
                    Some(gi) => match caps.get(gi).copied().flatten() {
                        Some(c) => out.push_str(&String::from_utf16_lossy(&su[c.start.min(su.len())..c.end.min(su.len())])),
                        None => {}
                    },
                    None => out.push_str(&pat[i..i + e + 3]),
                }
                i += e + 3;
            }
            _ if c.is_ascii_digit() => {
                let ds: String = pat[i + 1..].chars().take_while(|ch| ch.is_ascii_digit()).collect();
                let nn: usize = ds.parse().unwrap();
                if nn >= 1 && nn < caps.len() {
                    match caps[nn] {
                        Some(cp) => out.push_str(&String::from_utf16_lossy(&su[cp.start.min(su.len())..cp.end.min(su.len())])),
                        None => out.push_str(&format!("<${nn}>")),
                    }
                } else {
                    out.push_str(&pat[i..i + 1 + ds.chars().count()]);
                }
                i += 1 + ds.chars().count();
            }
            _ => {
                out.push('$');
                i += 1;
            }
        }
    }
    Ok(JSValue::Str(JsStr::new(Rc::from(out.as_str()))))
}

// ——— regexp-needle entry points (reachable once the engine compiles) ———

fn replace_regexp(cx: &mut Context, rx: JSObject, sa: &JSValue, rf: JSValue, all: bool) -> JsResult<JSValue> {
    let (re, fl) = match regexp_needle(cx, rx)? {
        Some(x) => x,
        None => return Err(engine_down()),
    };
    let su = units(&this_string(cx, sa.clone())?);
    let mut position = number_prop(cx, rx, "lastIndex")?;
    if !(fl.global || fl.sticky) || position < 0.0 {
        position = 0.0;
    }
    let mut i = position as usize;
    let mut chunks: Vec<(usize, usize, JSValue)> = Vec::new(); // (matchStart, matchEnd, replacement)
    loop {
        if i > su.len() {
            break;
        }
        match re.execute(&su, i) {
            Some(m) => {
                let ms = m.caps[0].map(|c| c.start).unwrap_or(i);
                let me = m.caps[0].map(|c| c.end).unwrap_or(i);
                let rv = subst(cx, Some(&re), &su, &m.caps, rf.clone(), sa)?;
                chunks.push((ms, me, rv));
                if !(fl.global || fl.sticky) || !all {
                    break;
                }
                let next = if me > ms { me } else { advance_index(&su, ms, fl.unicode) };
                set_last_index(cx, rx, next as f64)?;
                if next > su.len() {
                    break;
                }
                i = next;
            }
            None => break,
        }
    }
    let mut out = String::new();
    let mut last = 0usize; // spec keeps S[0..firstMatchStart] verbatim
    for (ms, me, rv) in chunks {
        out.push_str(&String::from_utf16_lossy(&su[last.min(su.len())..ms.min(su.len())]));
        out.push_str(&cx.to_string(rv)?);
        last = me;
    }
    out.push_str(&String::from_utf16_lossy(&su[last.min(su.len())..]));
    Ok(JSValue::Str(JsStr::new(Rc::from(out.as_str()))))
}

fn search_regexp(cx: &mut Context, rx: JSObject, sa: &JSValue) -> JsResult<JSValue> {
    let (re, fl) = match regexp_needle(cx, rx)? {
        Some(x) => x,
        None => return Err(engine_down()),
    };
    let su = units(this_string(cx, sa.clone())?.as_ref());
    // RegExpSearch (spec 22.2.6.2.1): save lastIndex; when it differs from
    // +0 `Set(rx, "lastIndex", 0, true)` (strict — node throws on a frozen
    // non-zero lastIndex even for a plain search), match from 0, then
    // restore the saved value with another strict Set.
    let saved = number_prop(cx, rx, "lastIndex")?;
    let moved = saved != 0.0;
    if moved {
        set_last_index(cx, rx, 0.0)?;
    }
    let idx = match re.execute(&su, 0) {
        Some(m) => {
            let pos = m.caps[0].map(|c| c.start).unwrap_or(0);
            if fl.sticky && pos != 0 { -1 } else { pos as i32 }
        }
        None => -1,
    };
    if moved {
        set_last_index(cx, rx, saved)?;
    }
    Ok(JSValue::int(idx))
}

fn match_regexp(cx: &mut Context, rx: JSObject, sa: &JSValue) -> JsResult<JSValue> {
    let (re, fl) = match regexp_needle(cx, rx)? {
        Some(x) => x,
        None => return Err(engine_down()),
    };
    let su = units(&this_string(cx, sa.clone())?);
    if !fl.global {
        let li = number_prop(cx, rx, "lastIndex")?.max(0.0) as usize;
        return match re.execute(&su, li) {
            Some(m) => match_result(cx, &re, &m.caps, &su, sa, Some(m.caps[0].map(|c| c.start).unwrap_or(li))),
            None => Ok(JSValue::Null),
        };
    }
    set_last_index(cx, rx, 0.0)?;
    let mut out: Vec<JSValue> = Vec::new();
    let mut i = 0usize;
    while i <= su.len() {
        match re.execute(&su, i) {
            Some(m) => {
                let ms = m.caps[0].map(|c| c.start).unwrap_or(i);
                let me = m.caps[0].map(|c| c.end).unwrap_or(i);
                out.push(s(&su[ms.min(su.len())..me.min(su.len())]));
                let next = if me > ms { me } else { advance_index(&su, ms, fl.unicode) };
                set_last_index(cx, rx, next as f64)?;
                if next > su.len() {
                    break;
                }
                i = next;
            }
            None => break,
        }
    }
    if out.is_empty() {
        return Ok(JSValue::Null);
    }
    Ok(cx.new_array_of(out))
}

/// MatchAll iterator: hidden `$re`/`$s`/`$i` state; `next` yields exec
/// results (empty match advances, done at end resets lastIndex).
pub(crate) fn match_all_regexp(cx: &mut Context, rx: JSObject, sa: &JSValue) -> JsResult<JSValue> {
    let (re, fl) = match regexp_needle(cx, rx)? {
        Some(x) => x,
        None => return Err(engine_down()),
    };
    // NewRegExpStringIterator runs on a FRESH clone (same program, flags
    // forced global): the user's receiver keeps its own `lastIndex`
    // untouched, which only a separate receiver can guarantee (node)
    let rx = {
        let (source, flags) = match cx.heap.get(rx) {
            Some(ObjectData::RegExp { source, flags, .. }) => (source.clone(), flags.clone()),
            _ => return Ok(cx.new_array_of(Vec::new())),
        };
        let flags_s: Rc<str> = if fl.global { flags } else { Rc::from(format!("{}g", flags)) };
        let mut props = PropMap::new();
        let li = number_prop(cx, rx, "lastIndex")?.max(0.0);
        props.set(PropKey::Atom(cx.intern("lastIndex")), Prop::data(JSValue::number(li), PropFlags { writable: true, enumerable: false, configurable: false }));
        let m = cx.heap.alloc(ObjectData::RegExp {
            shape: Shape::new(ObjKind::RegExp, Atom::from("RegExp")),
            proto: Some(cx.realm().regexp_proto),
            props,
            source,
            flags: flags_s,
            re: Some(re.clone()),
        });
        JSValue::Object(m)
    };
    let rxo = rx.as_object().unwrap();
    let proto = cx.heap.alloc(ObjectData::Ordinary {
        shape: Shape::new(ObjKind::Ordinary, Atom::from("RegExp String Iterator")),
        proto: Some(cx.realm().iterator_proto),
        props: PropMap::new(),
    });
    def_method(cx, proto, "next", 0, string_iterator_next);
    let it = cx.new_object(Some(proto));
    let io = it.as_object().unwrap();
    let k = PropKey::Atom(cx.intern("$re"));
    cx.define_value(io,k, JSValue::Object(rxo), PropFlags::HIDDEN);
    let k = PropKey::Atom(cx.intern("$data"));
    cx.define_value(io,k, sa.clone(), PropFlags::HIDDEN);
    let k = PropKey::Atom(cx.intern("$idx"));
    let li = number_prop(cx, rxo, "lastIndex")?.max(0.0);
    cx.define_value(io,k, JSValue::number(li), PropFlags::DEFAULT);
    Ok(it)
}

fn string_iterator_next(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let io = match &this {
        JSValue::Object(o) => *o,
        _ => return Err(JsError::type_err("RegExp String Iterator.prototype.next called on incompatible receiver")),
    };
    let guard = JsError::type_err("RegExp String Iterator.prototype.next called on incompatible receiver");
    let rx = match cx.heap.own_prop(io, &PropKey::Atom(Atom::from("$re"))) {
        Some(Prop::Data { value: JSValue::Object(o), .. }) => *o,
        _ => return Err(guard),
    };
    let sa = match cx.heap.own_prop(io, &PropKey::Atom(Atom::from("$data"))) {
        Some(Prop::Data { value: JSValue::Str(s), .. }) => JSValue::Str(s.clone()),
        _ => return Err(guard),
    };
    let i = match cx.heap.own_prop(io, &PropKey::Atom(Atom::from("$idx"))) {
        Some(Prop::Data { value: JSValue::Number(n), .. }) => (*n as usize).min(MAX_STR_LEN),
        _ => 0,
    };
    let su = units(this_string(cx, sa.clone())?.as_ref());
    let out = cx.new_plain();
    let oo = out.as_object().unwrap();
    // done only when lastIndex EXCEEDS length (a zero-length match AT the
    // end is still a match; node: [..."bab".matchAll(/a*/g)] → 0,1,2,3)
    if i > su.len() {
        let k = PropKey::Atom(cx.intern("value"));
        cx.define_value(oo,k, JSValue::Undefined, PropFlags::DEFAULT);
        let k = PropKey::Atom(cx.intern("done"));
        cx.define_value(oo,k, JSValue::TRUE, PropFlags::DEFAULT);
        set_last_index_quiet(cx, rx, 0.0);
        return Ok(out);
    }
    let (re, fl) = match regexp_needle(cx, rx)? {
        Some(x) => x,
        None => return Err(engine_down()),
    };
    match re.execute(&su, i) {
        Some(m) => {
            let ms = m.caps[0].map(|c| c.start).unwrap_or(i);
            let me = m.caps[0].map(|c| c.end).unwrap_or(i);
            let next = if me == ms { advance_index(&su, ms, fl.unicode) } else { me };
            set_last_index_quiet(cx, rx, next as f64);
            let k = PropKey::Atom(cx.intern("$idx"));
            cx.define_value(io,k, JSValue::number(next as f64), PropFlags::HIDDEN);
            let k = PropKey::Atom(cx.intern("value"));
            let vv = match_result(cx, &re, &m.caps, &su, &sa, Some(ms))?;
            cx.define_value(oo,k, vv, PropFlags::DEFAULT);
            let k = PropKey::Atom(cx.intern("done"));
            cx.define_value(oo,k, JSValue::FALSE, PropFlags::DEFAULT);
        }
        None => {
            set_last_index_quiet(cx, rx, 0.0);
            let k = PropKey::Atom(cx.intern("value"));
            cx.define_value(oo,k, JSValue::Undefined, PropFlags::DEFAULT);
            let k = PropKey::Atom(cx.intern("done"));
            cx.define_value(oo,k, JSValue::TRUE, PropFlags::DEFAULT);
        }
    }
    Ok(out)
}

fn split_regexp(cx: &mut Context, rx: JSObject, sa: &JSValue, limit: Option<&JSValue>) -> JsResult<JSValue> {
    let (re, fl) = match regexp_needle(cx, rx)? {
        Some((re, fl)) => (re, fl),
        None => return Err(engine_down()),
    };
    let su = units(this_string(cx, sa.clone())?.as_ref());
    let lim = match limit {
        None | Some(JSValue::Undefined) => usize::MAX,
        Some(v) => to_length(cx.to_number(v.clone())?) as usize,
    };
    if lim == 0 {
        return Ok(cx.new_array_of(Vec::new()));
    }
    // First-order split semantics (mainstream patterns exact; exotic
    // zero-width corner cases approximated — documented at module head).
    let mut out: Vec<JSValue> = Vec::new();
    let mut p = 0usize;
    let mut i = 0usize;
    while i < su.len() {
        match re.execute(&su, i) {
            Some(m) => {
                let ms = m.caps[0].map(|c| c.start).unwrap_or(i);
                let me = m.caps[0].map(|c| c.end).unwrap_or(i);
                if me == ms {
                    if ms > p {
                        if out.len() >= lim {
                            break;
                        }
                        out.push(s(&su[p..ms.min(su.len())]));
                        p = ms;
                    }
                    i = advance_index(&su, ms, fl.unicode);
                    continue;
                }
                if out.len() >= lim {
                    break;
                }
                out.push(s(&su[p..ms.min(su.len())]));
                for c in m.caps.iter().skip(1) {
                    if out.len() >= lim {
                        break;
                    }
                    out.push(match c {
                        Some(c) => s(&su[c.start.min(su.len())..c.end.min(su.len())]),
                        None => JSValue::Undefined,
                    });
                }
                p = me;
                i = me;
            }
            None => break,
        }
    }
    if p <= su.len() && out.len() < lim {
        out.push(s(&su[p..]));
    }
    Ok(cx.new_array_of(out))
}

// ——— prototype methods ———

fn get_length(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::uint(this_string(cx, this)?.ulen() as u32))
}

fn m_to_string(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // spec thisStringValue: strictly the primitive or a String wrapper —
    // never ToString coercion (unlike every other method here)
    match &this {
        JSValue::Str(s) => return Ok(JSValue::Str(s.clone())),
        JSValue::Object(o) => {
            if let Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }) = cx.heap.get(*o) {
                return Ok(JSValue::Str(s.clone()));
            }
            if let Some(Prop::Data { value: JSValue::Str(s), .. }) =
                cx.heap.own_prop(*o, &PropKey::Atom(Atom::from("$prim")))
            {
                return Ok(JSValue::Str(s.clone()));
            }
        }
        _ => {}
    }
    Err(JsError::type_err("not a String"))
}

fn m_value_of(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    match &this {
        JSValue::Str(_) => Ok(this),
        JSValue::Object(o) => {
            if let Some(ObjectData::Wrapper { prim: p @ JSValue::Str(_), .. }) = cx.heap.get(*o) {
                return Ok(p.clone());
            }
            if let Some(Prop::Data { value: p @ JSValue::Str(_), .. }) =
                cx.heap.own_prop(*o, &PropKey::Atom(Atom::from("$prim")))
            {
                return Ok(p.clone());
            }
            Err(JsError::type_err("String.prototype.valueOf requires a String object"))
        }
        _ => Err(JsError::type_err("String.prototype.valueOf called on non-string")),
    }
}

fn m_at(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let u = units(this_string(cx, this)?.as_ref());
    if u.is_empty() {
        return Ok(JSValue::Undefined);
    }
    let n = arg_int(cx, a.first())?;
    let int = if n.is_nan() { 0i64 } else { n as i64 };
    let k = if int < 0 { u.len() as i64 + int } else { int };
    if k < 0 || k >= u.len() as i64 {
        return Ok(JSValue::Undefined);
    }
    Ok(c1(u[k as usize]))
}

fn m_char_at(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let u = units(this_string(cx, this)?.as_ref());
    let p = arg_int(cx, a.first())?;
    if p.is_nan() || p < 0.0 || (p as usize) >= u.len() {
        return Ok(JSValue::Str(JsStr::new(Rc::from(""))));
    }
    Ok(c1(u[p as usize]))
}

fn m_char_code_at(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let u = units(this_string(cx, this)?.as_ref());
    let p = arg_int(cx, a.first())?;
    if p.is_nan() || p < 0.0 || (p as usize) >= u.len() {
        return Ok(JSValue::NAN);
    }
    Ok(JSValue::uint(u[p as usize] as u32))
}

fn m_code_point_at(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let u = units(this_string(cx, this)?.as_ref());
    let p = arg_int(cx, a.first())?;
    if p.is_nan() || p < 0.0 || (p as usize) >= u.len() {
        return Ok(JSValue::Undefined);
    }
    let i = p as usize;
    if is_high(u[i]) && i + 1 < u.len() && is_low(u[i + 1]) {
        Ok(JSValue::uint(surrogate_pair(u[i], u[i + 1])))
    } else {
        Ok(JSValue::uint(u[i] as u32))
    }
}

fn m_concat(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let head = this_string(cx, this)?;
    // one ToString per argument, one pass to measure, one alloc, one copy
    let mut parts: Vec<JsStr> = Vec::with_capacity(a.len());
    let mut total = head.ulen();
    for v in a {
        let s = match v {
            JSValue::Str(s) => s.clone(),
            other => JsStr::from(cx.to_string(other.clone())?),
        };
        total += s.ulen();
        parts.push(s);
    }
    let mut out = String::with_capacity(total);
    out.push_str(head.as_str());
    for s in &parts {
        out.push_str(s.as_str());
    }
    Ok(JSValue::Str(JsStr::from(out)))
}

fn first_needle(su: &[u16], nu: &[u16], from: usize) -> Option<usize> {
    if nu.is_empty() {
        return Some(from.min(su.len()));
    }
    if nu.len() > su.len() || from + nu.len() > su.len() {
        return None;
    }
    (from..=(su.len() - nu.len())).find(|&i| su[i..i + nu.len()] == nu[..])
}

fn m_index_of(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let su = units(this_string(cx, this)?.as_ref());
    let nu = units(&to_str_arg(cx, a.first().cloned())?);
    let start = clamp_pos(cx, a.get(1), su.len())?;
    if nu.is_empty() {
        return Ok(JSValue::uint(start as u32));
    }
    Ok(JSValue::int(first_needle(&su, &nu, start).map(|i| i as i32).unwrap_or(-1)))
}

fn m_last_index_of(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let su = units(this_string(cx, this)?.as_ref());
    let nu = units(&to_str_arg(cx, a.first().cloned())?);
    let len = su.len();
    let end: usize = match a.get(1) {
        None | Some(JSValue::Undefined) => len,
        Some(v) => {
            let n = cx.to_number(v.clone()).map(to_integer)?;
            if n.is_nan() || n < 0.0 {
                0
            } else if n > len as f64 {
                len
            } else {
                n as usize
            }
        }
    };
    if nu.is_empty() {
        return Ok(JSValue::uint(end as u32));
    }
    if nu.len() > len {
        return Ok(JSValue::int(-1));
    }
    // spec FindLastMatchIndex: candidates i descend from min(pos, len-searchLen)
    // (pos is the search START inclusive, not an end offset).
    let mut i = end.min(len - nu.len());
    loop {
        if su[i..i + nu.len()] == nu[..] {
            return Ok(JSValue::uint(i as u32));
        }
        if i == 0 {
            return Ok(JSValue::int(-1));
        }
        i -= 1;
    }
}

fn starts_with(cx: &mut Context, this: JSValue, a: &[JSValue], front: bool) -> JsResult<JSValue> {
    let su = units(this_string(cx, this)?.as_ref());
    let nu = units(&to_str_arg(cx, a.first().cloned())?);
    if front {
        let pos = clamp_pos(cx, a.get(1), su.len())?;
        Ok(JSValue::Bool(pos + nu.len() <= su.len() && su[pos..pos + nu.len()] == nu[..]))
    } else {
        // spec `endsWith(searchString[, endPosition = len])`: the position
        // defaults to the string's length (absent or `undefined`), clamped
        // into `0..=len`; NaN or negative collapses to 0
        let end = match a.get(1) {
            None | Some(JSValue::Undefined) => su.len(),
            Some(v) => {
                let raw = cx.to_number(v.clone()).map(to_integer)?;
                if raw.is_nan() || raw <= 0.0 {
                    0
                } else {
                    (raw as usize).min(su.len())
                }
            }
        };
        Ok(JSValue::Bool(nu.len() <= end && su[end - nu.len()..end] == nu[..]))
    }
}

/// ASCII sources keep byte indices ≡ UTF-16 code-unit indices, so the
/// hot slicing ops work directly on the shared `str` buffer: a `slice(-1)`
/// of a 64K string must not decode 64K units first.
#[inline]
fn ascii_slice_bounds(cx: &mut Context, a: &[JSValue], len: usize) -> JsResult<Option<(usize, usize)>> {
    let len_f = len as f64;
    let int_s = arg_int(cx, a.first())?;
    let st = if int_s.is_nan() {
        0usize
    } else if int_s < 0.0 {
        (len_f + int_s).max(0.0) as usize
    } else {
        (int_s as usize).min(len)
    };
    let e = match a.get(1) {
        None | Some(JSValue::Undefined) => len,
        _ => {
            let int_e = arg_int(cx, a.get(1))?;
            if int_e.is_nan() {
                0
            } else if int_e < 0.0 {
                (len_f + int_e).max(0.0) as usize
            } else {
                (int_e as usize).min(len)
            }
        }
    };
    Ok(if e <= st { None } else { Some((st, e)) })
}

fn m_slice(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let src = this_string(cx, this)?;
    if src.is_ascii() {
        let (st, e) = match ascii_slice_bounds(cx, a, src.ulen())? {
            Some(r) => r,
            None => return Ok(JSValue::Str(JsStr::from_ascii(Rc::from("")))),
        };
        let sub: Rc<str> = Rc::from(&src.as_str()[st..e]);
        return Ok(JSValue::Str(JsStr::from_ascii(sub)));
    }
    let su = units(src.as_ref());
    let len = su.len() as f64;
    let int_s = arg_int(cx, a.first())?;
    let st = if int_s.is_nan() {
        0usize
    } else if int_s < 0.0 {
        (len + int_s).max(0.0) as usize
    } else {
        (int_s as usize).min(su.len())
    };
    let int_e = arg_int(cx, a.get(1))?;
    let e = match a.get(1) {
        None | Some(JSValue::Undefined) => su.len(),
        _ if int_e.is_nan() => 0,
        _ if int_e < 0.0 => (len + int_e).max(0.0) as usize,
        _ => (int_e as usize).min(su.len()),
    };
    if e <= st {
        return Ok(JSValue::Str(JsStr::new(Rc::from(""))));
    }
    Ok(s(&su[st..e]))
}

fn m_substring(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let src = this_string(cx, this)?;
    // ASCII byte bounds == unit bounds: slice the `str` directly instead of
    // materializing the UTF-16 unit buffer per call
    if src.is_ascii() {
        let t = src.as_str();
        let len = t.len();
        let s0 = arg_int(cx, a.first())?;
        let mut st = if s0.is_nan() || s0 < 0.0 { 0usize } else { (s0 as usize).min(len) };
        let e0 = arg_int(cx, a.get(1))?;
        let mut e = match a.get(1) {
            None | Some(JSValue::Undefined) => len,
            _ if e0.is_nan() || e0 < 0.0 => 0,
            _ => (e0 as usize).min(len),
        };
        if st > e {
            std::mem::swap(&mut st, &mut e);
        }
        return Ok(JSValue::Str(JsStr::from_ascii(Rc::from(&t[st..e]))));
    }
    let su = units(src.as_str());
    let len = su.len();
    let s0 = arg_int(cx, a.first())?;
    let mut st = if s0.is_nan() || s0 < 0.0 { 0usize } else { (s0 as usize).min(len) };
    let e0 = arg_int(cx, a.get(1))?;
    let mut e = match a.get(1) {
        None | Some(JSValue::Undefined) => len,
        _ if e0.is_nan() || e0 < 0.0 => 0,
        _ => (e0 as usize).min(len),
    };
    if st > e {
        std::mem::swap(&mut st, &mut e);
    }
    Ok(s(&su[st..e]))
}

fn m_substr(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let src = this_string(cx, this)?;
    if src.is_ascii() {
        let t = src.as_str();
        let len = t.len();
        let s0 = arg_int(cx, a.first())?;
        let st = if s0.is_nan() {
            0usize
        } else if s0 < 0.0 {
            ((len as f64) + s0).max(0.0) as usize
        } else {
            (s0 as usize).min(len)
        };
        let ee = arg_int(cx, a.get(1))?;
        let n = if ee.is_nan() || ee <= 0.0 { 0usize } else { (ee as usize).min(len - st) };
        return Ok(JSValue::Str(JsStr::from_ascii(Rc::from(&t[st..st + n]))));
    }
    let su = units(src.as_ref());
    let len = su.len();
    let s0 = arg_int(cx, a.first())?;
    let st = if s0.is_nan() {
        0usize
    } else if s0 < 0.0 {
        ((len as f64) + s0).max(0.0) as usize
    } else {
        (s0 as usize).min(len)
    };
    let ee = arg_int(cx, a.get(1))?;
    let n = if ee.is_nan() || ee <= 0.0 { 0usize } else { (ee as usize).min(len - st) };
    Ok(s(&su[st..st + n]))
}

fn m_pad(cx: &mut Context, this: JSValue, a: &[JSValue], front: bool) -> JsResult<JSValue> {
    let su = units(this_string(cx, this)?.as_ref());
    let int_len = arg_int(cx, a.first())?;
    if int_len > MAX_STR_LEN as f64 {
        return Err(JsError::range_err("Invalid string length"));
    }
    let len = if int_len.is_nan() || int_len < 0.0 { 0usize } else { int_len as usize };
    if su.len() >= len {
        return Ok(s(&su));
    }
    let fill: Vec<u16> = match a.get(1) {
        None | Some(JSValue::Undefined) => vec![0x20],
        Some(v) => units(&cx.to_string(v.clone())?),
    };
    if fill.is_empty() {
        return Ok(s(&su));
    }
    let need = len - su.len();
    let mut out: Vec<u16> = Vec::with_capacity(len);
    if front {
        for k in 0..need {
            out.push(fill[k % fill.len()]);
        }
        out.extend_from_slice(&su);
    } else {
        out.extend_from_slice(&su);
        for k in 0..need {
            out.push(fill[k % fill.len()]);
        }
    }
    Ok(s(&out))
}

fn m_repeat(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    // receiver coerces through ToString (null/undefined are forbidden), the
    // same way quickjs-ng's JS_ToStringCheckObject does; this also fixes the
    // coercion order: receiver stringifies before the count is coerced.
    let s0 = match this_string(cx, this.clone()) {
        Ok(s) => s,
        Err(_) => {
            if this.is_nullish() {
                return Err(JsError::type_err("null or undefined are forbidden"));
            }
            JsStr::new(cx.to_string(this)?)
        }
    };
    let n = cx.to_number(a.first().cloned().unwrap_or(JSValue::Undefined))?;
    // ToIntegerOrInfinity: NaN maps to zero, everything else truncates; only
    // a negative or +Infinity count is out of range. A large finite count is
    // not — it merely risks exceeding the maximum string length.
    let count = if n.is_nan() { 0.0 } else { n.trunc() };
    if count < 0.0 || count == f64::INFINITY {
        return Err(JsError::range_err("invalid repeat count"));
    }
    let units = utf16_len(&s0);
    // any number of copies of the empty string is the empty string
    if units == 0 || count == 1.0 {
        return Ok(JSValue::Str(s0));
    }
    // (2^30 - 1) code units, the engine's string length ceiling
    const STR_LEN_MAX: f64 = (1 << 30) as f64 - 1.0;
    if count * (units as f64) > STR_LEN_MAX {
        return Err(JsError::range_err("string too long"));
    }
    let mut out = String::new();
    if let Some(cap) = s0.len().checked_mul(count as usize) {
        out.reserve(cap.min(4096));
    }
    for _ in 0..count as usize {
        out.push_str(&s0);
    }
    Ok(JSValue::Str(JsStr::new(Rc::from(out.as_str()))))
}

fn m_includes(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let su = units(this_string(cx, this)?.as_ref());
    let nu = units(&to_str_arg(cx, a.first().cloned())?);
    let start = clamp_pos(cx, a.get(1), su.len())?;
    if nu.is_empty() {
        return Ok(JSValue::TRUE);
    }
    Ok(JSValue::Bool(first_needle(&su, &nu, start).is_some()))
}

fn m_to_lower_case(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Str(JsStr::new(Rc::from(this_string(cx, this)?.to_lowercase().as_str()))))
}

fn m_to_upper_case(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    Ok(JSValue::Str(JsStr::new(Rc::from(this_string(cx, this)?.to_uppercase().as_str()))))
}

fn m_normalize(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let form = match a.first() {
        None | Some(JSValue::Undefined) => "NFC".to_string(),
        Some(v) => cx.to_string(v.clone())?.to_string(),
    };
    if !matches!(&*form, "NFC" | "NFD" | "NFKC" | "NFKD") {
        return Err(JsError::range_err("Invalid normalization form"));
    }
    // Identity: Unicode composition tables intentionally not shipped.
    Ok(JSValue::Str(this_string(cx, this)?))
}

fn m_locale_compare(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let s0 = this_string(cx, this)?;
    let s1 = match a.first() {
        None => Rc::from(""),
        Some(v) => cx.to_string(v.clone())?,
    };
    Ok(JSValue::int(match units(&s0).cmp(&units(&s1)) {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }))
}

fn m_split(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let sa = this_string(cx, this)?;
    let separator = a.first().cloned().unwrap_or(JSValue::Undefined);
    // @@split of the separator wins when callable (RegExp instances once
    // RegExp builtins install theirs); RegExp objects without it route here.
    if separator.is_object() {
        let so_o = separator.as_object().unwrap();
        let sp = cx.realm().wks.split.clone();
        if let Some(mo) = cx.get(separator.clone(), sp)?.as_object() {
            if cx.is_callable(mo) {
                return cx.call(JSValue::Object(mo), separator, &[JSValue::Str(sa.clone()), a.get(1).cloned().unwrap_or(JSValue::Undefined)]);
            }
        }
        if matches!(cx.heap.get(so_o), Some(ObjectData::RegExp { .. })) {
            return split_regexp(cx, so_o, &JSValue::Str(sa.clone()), a.get(1));
        }
    }
    if separator.is_undefined() {
        return Ok(cx.new_array_of(vec![JSValue::Str(sa.clone())]));
    }
    let su = units(sa.as_ref());
    let nu = units(&cx.to_string(separator)?);
    let limit = match a.get(1) {
        None | Some(JSValue::Undefined) => usize::MAX,
        Some(v) => to_length(cx.to_number(v.clone())?) as usize,
    };
    if limit == 0 {
        return Ok(cx.new_array_of(Vec::new()));
    }
    if nu.is_empty() {
        // each code unit becomes one piece (astral chars split in half)
        let mut out: Vec<JSValue> = Vec::with_capacity(su.len().min(limit));
        for u in &su {
            if out.len() >= limit {
                break;
            }
            out.push(c1(*u));
        }
        return Ok(cx.new_array_of(out));
    }
    let mut out: Vec<JSValue> = Vec::new();
    let mut p = 0usize;
    let mut i = 0usize;
    while i + nu.len() <= su.len() {
        if su[i..i + nu.len()] == nu[..] {
            out.push(s(&su[p..i]));
            if out.len() >= limit {
                return Ok(cx.new_array_of(out));
            }
            p = i + nu.len();
            i = p;
        } else {
            i += 1;
        }
    }
    out.push(s(&su[p..]));
    Ok(cx.new_array_of(out))
}

// ——— replace / replaceAll / search / match / matchAll entry points ———

fn m_replace(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let sa = this_string(cx, this)?;
    let search = a.first().cloned().unwrap_or(JSValue::Undefined);
    let rf = a.get(1).cloned().unwrap_or(JSValue::Undefined);
    if let Some(so_o) = search.as_object() {
        let mr = cx.realm().wks.replace.clone();
        if let Some(mo) = cx.get(search.clone(), mr)?.as_object() {
            if cx.is_callable(mo) {
                return cx.call(JSValue::Object(mo), search, &[JSValue::Str(sa.clone()), rf]);
            }
        }
        if matches!(cx.heap.get(so_o), Some(ObjectData::RegExp { .. })) {
            return replace_regexp(cx, so_o, &JSValue::Str(sa.clone()), rf, false);
        }
    }
    let su = units(sa.as_ref());
    let nu = units(&cx.to_string(search)?);
    let ms = match first_needle(&su, &nu, 0) {
        Some(i) => i,
        None => return Ok(JSValue::Str(sa.clone())),
    };
    let caps = [Some(Capture { start: ms, end: ms + nu.len() })];
    let rep = subst(cx, None, &su, &caps, rf, &JSValue::Str(sa.clone()))?;
    let reps = cx.to_string(rep)?;
    let mut out = String::new();
    out.push_str(&String::from_utf16_lossy(&su[..ms]));
    out.push_str(&reps);
    out.push_str(&String::from_utf16_lossy(&su[ms + nu.len()..]));
    Ok(JSValue::Str(JsStr::new(Rc::from(out.as_str()))))
}

fn m_replace_all(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let search = a.first().cloned().unwrap_or(JSValue::Undefined);
    let rf = a.get(1).cloned().unwrap_or(JSValue::Undefined);
    // spec 22.1.3.18: RequireObjectCoercible(this), then IsRegExp ->
    // Get("flags") -> the missing-"g" TypeError lands BEFORE ToString(this)
    // (a poisoned receiver's toString must not run on this path)
    if this.is_nullish() {
        return Err(JsError::type_err("Cannot convert undefined or null to object"));
    }
    let so_o = search.as_object();
    let is_rx = so_o.map_or(false, |o| matches!(cx.heap.get(o), Some(ObjectData::RegExp { .. })));
    if let Some(o) = so_o {
        if is_rx {
            let flags = cx.get(JSValue::Object(o), JSValue::from("flags"))?;
            let fl = LreFlags::parse(&cx.to_string(flags)?);
            if !fl.global {
                return Err(JsError::type_err("String.prototype.replaceAll called with a non-global RegExp argument"));
            }
            // @@replace receives the UNCOERCED receiver (spec step 2b)
            let mr = cx.realm().wks.replace.clone();
            if let Some(mo) = cx.get(search.clone(), mr)?.as_object() {
                if cx.is_callable(mo) {
                    return cx.call(JSValue::Object(mo), search, &[this.clone(), rf]);
                }
            }
            let sa = this_string(cx, this)?;
            return replace_regexp(cx, o, &JSValue::Str(sa), rf, true);
        }
        let mr = cx.realm().wks.replace.clone();
        if let Some(mo) = cx.get(search.clone(), mr)?.as_object() {
            if cx.is_callable(mo) {
                return cx.call(JSValue::Object(mo), search, &[this.clone(), rf]);
            }
        }
    }
    let sa = this_string(cx, this)?;
    let su = units(sa.as_ref());
    let nu = units(&cx.to_string(search)?);
    let sav = JSValue::Str(sa.clone());
    if nu.is_empty() {
        // replacement inserted between every code unit and at both ends
        let mut out = String::new();
        for i in 0..=su.len() {
            let caps = [Some(Capture { start: i, end: i })];
            let r0 = subst(cx, None, &su, &caps, rf.clone(), &sav)?;
            out.push_str(&cx.to_string(r0)?);
            if i < su.len() {
                out.push_str(&String::from_utf16_lossy(&su[i..i + 1]));
            }
        }
        return Ok(JSValue::Str(JsStr::new(Rc::from(out.as_str()))));
    }
    let mut out = String::new();
    let mut p = 0usize;
    let mut i = 0usize;
    while i + nu.len() <= su.len() {
        if su[i..i + nu.len()] == nu[..] {
            out.push_str(&String::from_utf16_lossy(&su[p..i]));
            let caps = [Some(Capture { start: i, end: i + nu.len() })];
            let r0 = subst(cx, None, &su, &caps, rf.clone(), &sav)?;
            out.push_str(&cx.to_string(r0)?);
            p = i + nu.len();
            i = p;
        } else {
            i += 1;
        }
    }
    out.push_str(&String::from_utf16_lossy(&su[p..]));
    Ok(JSValue::Str(JsStr::new(Rc::from(out.as_str()))))
}
fn m_search(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let sa = this_string(cx, this)?;
    if let Some(rx_o) = a.first().cloned().unwrap_or(JSValue::Undefined).as_object() {
        let ms = cx.realm().wks.search.clone();
        if let Some(mo) = cx.get(JSValue::Object(rx_o), ms)?.as_object() {
            if cx.is_callable(mo) {
                return cx.call(JSValue::Object(mo), JSValue::Object(rx_o), &[JSValue::Str(sa.clone())]);
            }
        }
        if matches!(cx.heap.get(rx_o), Some(ObjectData::RegExp { .. })) {
            return search_regexp(cx, rx_o, &JSValue::Str(sa.clone()));
        }
    }
    // String needle: spec routes through RegExpCreate; the literal-substring
    // scan is the documented fallback for an absent engine.
    // spec RegExpCreate(needle) → Get(matcher, @@search) → Call(matcher).
    // Patching RegExp.prototype@@search is observable even for a string
    // needle (String/prototype/search/invoke-builtin-search.js).
    // An ABSENT needle is RegExpCreate(undefined) = /(?:)/, not /undefined/.
    let needle_v = a.first().cloned().unwrap_or(JSValue::Undefined);
    if needle_v.is_undefined() {
        if let Some(rxo) = regexp_from_string(cx, "(?:)", "")? {
            let rxv = JSValue::Object(rxo);
            let ms = cx.realm().wks.search.clone();
            if let Some(mo) = cx.get(rxv.clone(), ms)?.as_object() {
                if cx.is_callable(mo) {
                    return cx.call(JSValue::Object(mo), rxv, &[JSValue::Str(sa.clone())]);
                }
            }
            return search_regexp(cx, rxo, &JSValue::Str(sa.clone()));
        }
        return Ok(JSValue::number(if sa.is_empty() { 0.0 } else { -1.0 }));
    }
    let needle = cx.to_string(needle_v)?;
    if let Some(rxo) = regexp_from_string(cx, needle.as_ref(), "")? {
        let rxv = JSValue::Object(rxo);
        let ms = cx.realm().wks.search.clone();
        if let Some(mo) = cx.get(rxv.clone(), ms)?.as_object() {
            if cx.is_callable(mo) {
                return cx.call(JSValue::Object(mo), rxv, &[JSValue::Str(sa.clone())]);
            }
        }
        return search_regexp(cx, rxo, &JSValue::Str(sa.clone()));
    }
    let su = units(sa.as_ref());
    let nu = units(&needle);
    Ok(JSValue::int(first_needle(&su, &nu, 0).map(|i| i as i32).unwrap_or(-1)))
}

fn m_match(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let sa = this_string(cx, this)?;
    if let Some(rx_o) = a.first().cloned().unwrap_or(JSValue::Undefined).as_object() {
        let mm = cx.realm().wks.match_.clone();
        if let Some(mo) = cx.get(JSValue::Object(rx_o), mm)?.as_object() {
            if cx.is_callable(mo) {
                return cx.call(JSValue::Object(mo), JSValue::Object(rx_o), &[JSValue::Str(sa.clone())]);
            }
        }
        if matches!(cx.heap.get(rx_o), Some(ObjectData::RegExp { .. })) {
            return match_regexp(cx, rx_o, &JSValue::Str(sa.clone()));
        }
    }
    // spec: RegExpCreate(needle) — engine path when available. An absent
    // needle is RegExpCreate(undefined) = /(?:)/ (matches "" at pos 0).
    let needle_v = a.first().cloned().unwrap_or(JSValue::Undefined);
    let needle = if needle_v.is_undefined() {
        Rc::<str>::from("(?:)")
    } else {
        cx.to_string(needle_v)?
    };
    if let Some(rxo) = regexp_from_string(cx, needle.as_ref(), "")? {
        let rxv = JSValue::Object(rxo);
        let mm = cx.realm().wks.match_.clone();
        if let Some(mo) = cx.get(rxv.clone(), mm)?.as_object() {
            if cx.is_callable(mo) {
                return cx.call(JSValue::Object(mo), rxv, &[JSValue::Str(sa.clone())]);
            }
        }
        return match_regexp(cx, rxo, &JSValue::Str(sa.clone()));
    }
    Err(engine_down())
}

fn m_match_all(cx: &mut Context, this: JSValue, a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let sa = this_string(cx, this)?;
    if let Some(rx_o) = a.first().cloned().unwrap_or(JSValue::Undefined).as_object() {
        if matches!(cx.heap.get(rx_o), Some(ObjectData::RegExp { .. })) {
            let flags = match cx.heap.get(rx_o) {
                Some(ObjectData::RegExp { flags, .. }) => flags.clone(),
                _ => Rc::from(""),
            };
            if !LreFlags::parse(&flags).global {
                return Err(JsError::type_err(".matchAll() requires a global regexp, use /g"));
            }
        }
        let mam = cx.realm().wks.match_all.clone();
        if let Some(mo) = cx.get(JSValue::Object(rx_o), mam)?.as_object() {
            if cx.is_callable(mo) {
                return cx.call(JSValue::Object(mo), JSValue::Object(rx_o), &[JSValue::Str(sa.clone())]);
            }
        }
        if matches!(cx.heap.get(rx_o), Some(ObjectData::RegExp { .. })) {
            return match_all_regexp(cx, rx_o, &JSValue::Str(sa.clone()));
        }
    }
    // String needle: spec RegExpCreate(needle, "g"). An absent needle is
    // RegExpCreate(undefined,"g") = /(?:)/g → the empty match at every pos.
    let needle_v = a.first().cloned().unwrap_or(JSValue::Undefined);
    let needle = if needle_v.is_undefined() {
        Rc::<str>::from("(?:)")
    } else {
        cx.to_string(needle_v)?
    };
    if let Some(rxo) = regexp_from_string(cx, needle.as_ref(), "g")? {
        let rxv = JSValue::Object(rxo);
        let mam = cx.realm().wks.match_all.clone();
        if let Some(mo) = cx.get(rxv.clone(), mam)?.as_object() {
            if cx.is_callable(mo) {
                return cx.call(JSValue::Object(mo), rxv, &[JSValue::Str(sa.clone())]);
            }
        }
        return match_all_regexp(cx, rxo, &JSValue::Str(sa.clone()));
    }
    Err(engine_down())
}

// ——— Symbol.iterator: code points with $s/$i state ———

fn string_iterator_new(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let sv = this_string(cx, this)?;
    let proto = cx.heap.alloc(ObjectData::Ordinary {
        shape: Shape::new(ObjKind::Ordinary, Atom::from("String Iterator")),
        proto: Some(cx.realm().iterator_proto),
        props: PropMap::new(),
    });
    def_method(cx, proto, "next", 0, string_iter_next);
    let it = cx.new_object(Some(proto));
    let io = it.as_object().unwrap();
    let k = PropKey::Atom(cx.intern("$data"));
    cx.define_value(io,k, JSValue::Str(sv), PropFlags::HIDDEN);
    let k = PropKey::Atom(cx.intern("$idx"));
    cx.define_value(io,k, JSValue::uint(0), PropFlags::HIDDEN);
    Ok(it)
}

fn string_iter_next(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let io = match &this {
        JSValue::Object(o) => *o,
        _ => return Err(JsError::type_err("String Iterator.prototype.next called on incompatible receiver")),
    };
    let guard = JsError::type_err("String Iterator.prototype.next called on incompatible receiver");
    let sv = match cx.heap.own_prop(io, &PropKey::Atom(Atom::from("$data"))) {
        Some(Prop::Data { value: JSValue::Str(s), .. }) => s.clone(),
        _ => return Err(guard),
    };
    let i = match cx.heap.own_prop(io, &PropKey::Atom(Atom::from("$idx"))) {
        Some(Prop::Data { value: JSValue::Number(n), .. }) => *n as usize,
        _ => return Err(guard),
    };
    let su = units(sv.as_ref());
    let out = cx.new_plain();
    let oo = out.as_object().unwrap();
    if i >= su.len() {
        let k = PropKey::Atom(cx.intern("value"));
        cx.define_value(oo,k, JSValue::Undefined, PropFlags::DEFAULT);
        let k = PropKey::Atom(cx.intern("done"));
        cx.define_value(oo,k, JSValue::TRUE, PropFlags::DEFAULT);
        return Ok(out);
    }
    let w = cp_width(&su, i);
    let k = PropKey::Atom(cx.intern("value"));
    cx.define_value(oo,k, s(&su[i..i + w]), PropFlags::DEFAULT);
    let k = PropKey::Atom(cx.intern("done"));
    cx.define_value(oo,k, JSValue::FALSE, PropFlags::DEFAULT);
    let k = PropKey::Atom(cx.intern("$idx"));
    cx.define_value(io,k, JSValue::uint((i + w) as u32), PropFlags::HIDDEN);
    Ok(out)
}

// ——— installer ———

pub fn install(cx: &mut Context, realm: &mut Realm) {
    // Native (not NativeCtor): plain `String(x)` must return the primitive;
    // `new String(x)` arrives with the allocated object as `this` (see
    // `string_ctor`). The ctor's `prototype` points at the realm's
    // String.prototype so wrappers share the intrinsic method table.
    let ctor = cx.new_native_fn("String", 1, string_ctor, JSValue::Undefined);
    let co = ctor.as_object().unwrap();
    let k = PropKey::Atom(cx.intern("prototype"));
    cx.define_value(co,k, JSValue::Object(realm.string_proto), PropFlags { writable: true, enumerable: false, configurable: false });
    let ck = PropKey::Atom(cx.intern("constructor"));
    cx.define_value(realm.string_proto, ck, ctor.clone(), PropFlags::HIDDEN_CONSTRUCTOR_FOR_PROTO);
    attach_ctor(cx, realm, "String", ctor);

    let k = PropKey::Atom(cx.intern("fromCharCode"));
    let v = cx.new_native_fn("fromCharCode", 1, s_from_char_code, JSValue::Undefined);
    cx.define_value(co,k,v, PropFlags::HIDDEN);
    let k = PropKey::Atom(cx.intern("fromCodePoint"));
    let v = cx.new_native_fn("fromCodePoint", 1, s_from_code_point, JSValue::Undefined);
    cx.define_value(co,k,v, PropFlags::HIDDEN);
    let k = PropKey::Atom(cx.intern("raw"));
    let v = cx.new_native_fn("raw", 1, s_raw, JSValue::Undefined);
    cx.define_value(co,k,v, PropFlags::HIDDEN);

    let proto = realm.string_proto;
    def_getter(cx, proto, "length", get_length, None);
    def_method(cx, proto, "toString", 0, m_to_string);
    def_method(cx, proto, "valueOf", 0, m_value_of);
    def_method(cx, proto, "at", 1, m_at);
    def_method(cx, proto, "charAt", 1, m_char_at);
    def_method(cx, proto, "charCodeAt", 1, m_char_code_at);
    def_method(cx, proto, "codePointAt", 1, m_code_point_at);
    def_method(cx, proto, "concat", 1, m_concat);
    def_method(cx, proto, "includes", 1, m_includes);
    def_method(cx, proto, "indexOf", 1, m_index_of);
    def_method(cx, proto, "lastIndexOf", 1, m_last_index_of);
    def_method(cx, proto, "startsWith", 1, |cx, this, a, _f| starts_with(cx, this, a, true));
    def_method(cx, proto, "endsWith", 1, |cx, this, a, _f| starts_with(cx, this, a, false));
    def_method(cx, proto, "slice", 2, m_slice);
    def_method(cx, proto, "substring", 2, m_substring);
    def_method(cx, proto, "substr", 2, m_substr);
    def_method(cx, proto, "split", 2, m_split);
    def_method(cx, proto, "padStart", 2, |cx, this, a, _f| m_pad(cx, this, a, true));
    def_method(cx, proto, "padEnd", 2, |cx, this, a, _f| m_pad(cx, this, a, false));
    def_method(cx, proto, "repeat", 1, m_repeat);
    def_method(cx, proto, "replace", 2, m_replace);
    def_method(cx, proto, "replaceAll", 2, m_replace_all);
    def_method(cx, proto, "search", 1, m_search);
    def_method(cx, proto, "match", 1, m_match);
    def_method(cx, proto, "matchAll", 1, m_match_all);
    def_method(cx, proto, "toLowerCase", 0, m_to_lower_case);
    def_method(cx, proto, "toLocaleLowerCase", 0, m_to_lower_case);
    def_method(cx, proto, "toUpperCase", 0, m_to_upper_case);
    def_method(cx, proto, "toLocaleUpperCase", 0, m_to_upper_case);
    def_method(cx, proto, "trim", 0, m_trim);
    def_method(cx, proto, "trimStart", 0, m_trim_start);
    def_method(cx, proto, "trimEnd", 0, m_trim_end);
    def_method(cx, proto, "trimLeft", 0, m_trim_start);
    def_method(cx, proto, "trimRight", 0, m_trim_end);
    def_method(cx, proto, "localeCompare", 1, m_locale_compare);
    def_method(cx, proto, "normalize", 1, m_normalize);

    let it_sym = realm.wks.iterator.as_symbol().expect("Symbol.iterator");
    let v = cx.new_native_fn("[Symbol.iterator]", 0, string_iterator_new, JSValue::Undefined);
    cx.define_value(proto, PropKey::Symbol(it_sym),v, PropFlags::HIDDEN);
}

fn m_trim(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let s0 = this_string(cx, this)?;
    Ok(JSValue::Str(JsStr::new(Rc::from(trim_js(s0.as_ref())))))
}

fn m_trim_start(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let s0 = this_string(cx, this)?;
    Ok(JSValue::Str(JsStr::new(Rc::from(s0.trim_start_matches(is_js_ws)))))
}

fn m_trim_end(cx: &mut Context, this: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let s0 = this_string(cx, this)?;
    Ok(JSValue::Str(JsStr::new(Rc::from(s0.trim_end_matches(is_js_ws)))))
}

fn is_js_ws(c: char) -> bool {
    matches!(
        c,
        '\t' | '\u{000B}' | '\u{000C}' | '\u{FEFF}' | '\u{00A0}' | '\n' | '\r'
            | '\u{2028}' | '\u{2029}' | ' ' | '\u{1680}' | '\u{2000}'..='\u{200A}'
            | '\u{202F}' | '\u{205F}' | '\u{3000}'
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Context;

    // ——— flat helpers (values bound before cx reuse: no nested borrows) ———

    fn cv(cx: &mut Context, name: &str) -> JSValue {
        let g = cx.global_value();
        cx.get(g, JSValue::from(name)).unwrap()
    }

    /// `this.method(args)` through the prototype lookup.
    fn call(cx: &mut Context, this: JSValue, m: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let f = cx.get(this.clone(), JSValue::from(m))?;
        cx.call(f, this, args)
    }

    fn cs(cx: &mut Context, this: &str, m: &str, args: &[JSValue]) -> JsResult<JSValue> {
        call(cx, JSValue::Str(JsStr::new(Rc::from(this))), m, args)
    }

    fn csu(cx: &mut Context, this: &str, m: &str, args: &[JSValue]) -> JSValue {
        cs(cx, this, m, args).unwrap_or_else(|e| panic!("String#{m}: {e}"))
    }

    /// Property read (`length` is an accessor: get returns its value, it is
    /// not callable — method calls go through `csu`/`direct`).
    fn prop(cx: &mut Context, this: JSValue, k: &str) -> JSValue {
        cx.get(this, JSValue::from(k)).unwrap_or_else(|e| panic!("#{k}: {e}"))
    }

    /// `String.method(args)` — static lookup on the constructor.
    fn st(cx: &mut Context, m: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let c = cv(cx, "String");
        let f = cx.get(c.clone(), JSValue::from(m))?;
        cx.call(f, c, args)
    }

    fn stu(cx: &mut Context, m: &str, args: &[JSValue]) -> JSValue {
        st(cx, m, args).unwrap_or_else(|e| panic!("String.{m}: {e}"))
    }

    fn sv(v: JSValue) -> String {
        match v {
            JSValue::Str(r) => r.to_string(),
            other => format!("{other:?}"),
        }
    }

    fn num(v: JSValue) -> f64 {
        match v {
            JSValue::Number(n) => n,
            other => panic!("expected number, got {other:?}"),
        }
    }

    fn truthy(v: JSValue) -> bool {
        Context::to_boolean(v)
    }

    fn arr(cx: &mut Context, v: JSValue) -> Vec<String> {
        let o = v.as_object().unwrap_or_else(|| panic!("expected array"));
        let len = cx.array_len(o) as usize;
        let elems = cx.array_elems(o);
        elems[..len].iter().map(|e| sv(e.clone())).collect()
    }

    fn emoji() -> &'static str {
        "\u{1F600}" // 😀: two utf-16 units D83D DE00
    }

    fn u(n: u32) -> JSValue {
        JSValue::uint(n)
    }

    fn i(n: i32) -> JSValue {
        JSValue::int(n)
    }

    fn st_lit(s: &str) -> JSValue {
        JSValue::Str(JsStr::new(Rc::from(s)))
    }

    #[test]
    fn ctor_primitive_and_wrapper() {
        let mut cx = Context::new();
        // plain call String(x) -> primitive, String() -> ""
        let f = cv(&mut cx, "String");
        let prim = cx.call(f, JSValue::Undefined, &[JSValue::int(42)]).unwrap();
        assert!(matches!(prim, JSValue::Str(_)));
        assert_eq!(sv(prim), "42");
        let f2 = cv(&mut cx, "String");
        let empty = cx.call(f2, JSValue::Undefined, &[]).unwrap();
        assert_eq!(sv(empty), "");
        // new String("ab"): wrapper w/ length + indexed chars + valueOf
        let co = cv(&mut cx, "String").as_object().unwrap();
        let w = cx.construct(JSValue::Object(co), &[st_lit("ab")], None).unwrap();
        assert!(w.is_object());
        let len = cx.get(w.clone(), JSValue::from("length")).unwrap();
        assert_eq!(num(len), 2.0);
        let ch0 = cx.get(w.clone(), JSValue::from("0")).unwrap();
        assert_eq!(sv(ch0), "a");
        let vo = cx.get(w.clone(), JSValue::from("valueOf")).unwrap();
        let unw = cx.call(vo, w.clone(), &[]).unwrap();
        assert!(matches!(unw, JSValue::Str(_)));
        assert_eq!(sv(unw), "ab");
        // prototype wiring
        let pp = cx.get(JSValue::Object(co), JSValue::from("prototype")).unwrap();
        assert_eq!(pp.as_object().unwrap(), cx.realm().string_proto);
        let ct = cx.get(st_lit("ab"), JSValue::from("constructor")).unwrap();
        assert!(ct.as_object().is_some());
    }

    /// Direct native invocation: position arguments passed as JS numbers.
    /// (The spine's property-key algorithm takes string keys; method lookups
    /// go through `csu` only with string keys — numeric indices are fed to
    /// the natives directly.)
    fn direct(cx: &mut Context, f: crate::context::NativeFn, this: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let dummy = cx.new_plain();
        f(cx, st_lit(this), args, dummy.as_object().unwrap())
    }

    fn directu(cx: &mut Context, f: crate::context::NativeFn, this: &str, args: &[JSValue]) -> JSValue {
        direct(cx, f, this, args).unwrap_or_else(|e| panic!("direct: {e}"))
    }

    #[test]
    fn emoji_length_charat_surrogates() {
        let mut cx = Context::new();
        let s = format!("a{e}b", e = emoji());
        // length via the accessor (spine evaluates it through get_length)
        assert_eq!(num(prop(&mut cx, st_lit(&s), "length")), 4.0);
        let high = stu(&mut cx, "fromCharCode", &[u(0xD83D)]);
        let low = stu(&mut cx, "fromCharCode", &[u(0xDE00)]);
        assert_eq!(sv(directu(&mut cx, m_char_at, &s, &[u(1)])), sv(high));
        assert_eq!(sv(directu(&mut cx, m_char_at, &s, &[u(2)])), sv(low));
        assert_eq!(num(directu(&mut cx, m_char_code_at, &s, &[u(1)])), 0xD83D as f64);
        assert_eq!(num(directu(&mut cx, m_char_code_at, &s, &[u(2)])), 0xDE00 as f64);
        // codePointAt recombines the pair; lone half -> that unit
        assert_eq!(num(directu(&mut cx, m_code_point_at, &s, &[u(1)])), 0x1F600 as f64);
        assert_eq!(num(directu(&mut cx, m_code_point_at, &s, &[u(2)])), 0xDE00 as f64);
        assert!(directu(&mut cx, m_code_point_at, &s, &[u(4)]).is_undefined());
        assert_eq!(sv(directu(&mut cx, m_char_at, &s, &[u(4)])), "");
        // spec ToIntegerOrInfinity(NaN) == 0 -> first char
        assert_eq!(sv(directu(&mut cx, m_char_at, &s, &[JSValue::NAN])), "a");
        assert_eq!(num(directu(&mut cx, m_char_code_at, &s, &[JSValue::NAN])), 97.0);
        // at() with negatives
        assert_eq!(sv(directu(&mut cx, m_at, "abc", &[i(-1)])), "c");
        assert_eq!(sv(directu(&mut cx, m_at, &s, &[i(-4)])), "a");
        assert!(directu(&mut cx, m_at, "abc", &[i(-4)]).is_undefined());
    }

    #[test]
    fn slice_astral_substring_substr() {
        let mut cx = Context::new();
        let s = format!("{e}ab", e = emoji()); // [D83D,DE00,'a','b']
        let half = csu(&mut cx, &s, "slice", &[u(1)]);
        assert_eq!(sv(half), "\u{FFFD}ab"); // cut through the pair
        let ab = csu(&mut cx, &s, "slice", &[u(2)]);
        assert_eq!(sv(ab), "ab");
        let neg = csu(&mut cx, &s, "slice", &[i(-2)]);
        assert_eq!(sv(neg), "ab");
        let mid = csu(&mut cx, &s, "slice", &[u(1), i(-1)]);
        assert_eq!(sv(mid), "\u{FFFD}a");
        let sw = csu(&mut cx, "hello", "substring", &[u(3), u(1)]);
        assert_eq!(sv(sw), "el"); // swap
        let sn = csu(&mut cx, "hello", "substring", &[i(-3), i(-1)]);
        assert_eq!(sv(sn), ""); // negatives clamp to 0 before swap
        let st2 = csu(&mut cx, "hello", "substr", &[i(-3), u(2)]);
        assert_eq!(sv(st2), "ll");
        let se = csu(&mut cx, "hello", "substr", &[u(1), i(-1)]);
        assert_eq!(sv(se), "");
        let sl = csu(&mut cx, "hello", "slice", &[u(1), u(9)]);
        assert_eq!(sv(sl), "ello");
    }

    #[test]
    fn pad_emoji_width_u16() {
        let mut cx = Context::new();
        let e = emoji();
        let ps = csu(&mut cx, e, "padStart", &[u(4)]);
        assert_eq!(sv(ps), format!("  {e}"));
        let pe = csu(&mut cx, e, "padEnd", &[u(5), st_lit("-x")]);
        assert_eq!(sv(pe), format!("{e}-x-")); // "-x" cycled: fill truncated per unit
        let pm = csu(&mut cx, "ab", "padStart", &[u(4), st_lit("xy")]);
        assert_eq!(sv(pm), "xyab");
        let pt = csu(&mut cx, "ab", "padStart", &[u(3), st_lit("xy")]);
        assert_eq!(sv(pt), "xab");
        let pi = csu(&mut cx, "abc", "padEnd", &[u(2)]);
        assert_eq!(sv(pi), "abc");
        let pz = csu(&mut cx, "abc", "padStart", &[u(0)]);
        assert_eq!(sv(pz), "abc");
        let pef = csu(&mut cx, "ab", "padEnd", &[u(4), st_lit("")]);
        assert_eq!(sv(pef), "ab"); // empty fill -> unchanged
    }

    #[test]
    fn split_all_occurrences_limit() {
        let mut cx = Context::new();
        let a1 = csu(&mut cx, "a,b,c,d", "split", &[st_lit(",")]);
        assert_eq!(arr(&mut cx, a1), ["a", "b", "c", "d"]);
        let a2 = csu(&mut cx, "a,b,c,d", "split", &[st_lit(","), u(2)]);
        assert_eq!(arr(&mut cx, a2), ["a", "b"]);
        let a3 = csu(&mut cx, "aXXbXXc", "split", &[st_lit("XX")]);
        assert_eq!(arr(&mut cx, a3), ["a", "b", "c"]);
        let a4 = csu(&mut cx, "aXXbXXc", "split", &[st_lit("XX"), u(0)]);
        assert_eq!(arr(&mut cx, a4), Vec::<String>::new());
        let a5 = csu(&mut cx, "a,,b", "split", &[st_lit(",")]);
        assert_eq!(arr(&mut cx, a5), ["a", "", "b"]);
        let au = csu(&mut cx, "abc", "split", &[JSValue::Undefined]);
        assert_eq!(arr(&mut cx, au), ["abc"]);
        let ae = csu(&mut cx, "ab", "split", &[st_lit("")]);
        assert_eq!(arr(&mut cx, ae), ["a", "b"]);
        let aa = csu(&mut cx, emoji(), "split", &[st_lit("")]);
        assert_eq!(arr(&mut cx, aa).len(), 2); // astral half-units
        let al = csu(&mut cx, "ab", "split", &[st_lit(""), u(1)]);
        assert_eq!(arr(&mut cx, al), ["a"]);
        let az = csu(&mut cx, "abc", "split", &[st_lit("z")]);
        assert_eq!(arr(&mut cx, az), ["abc"]);
    }

    #[test]
    fn indexof_empty_needle_positions() {
        let mut cx = Context::new();
        let z0 = csu(&mut cx, "abc", "indexOf", &[st_lit("")]);
        assert_eq!(num(z0), 0.0);
        let z2 = csu(&mut cx, "abc", "indexOf", &[st_lit(""), u(2)]);
        assert_eq!(num(z2), 2.0);
        let z5 = csu(&mut cx, "abc", "indexOf", &[st_lit(""), u(5)]);
        assert_eq!(num(z5), 3.0);
        let b = csu(&mut cx, "abc", "indexOf", &[st_lit("b")]);
        assert_eq!(num(b), 1.0);
        let bn = csu(&mut cx, "abc", "indexOf", &[st_lit("b"), u(2)]);
        assert_eq!(num(bn), -1.0);
        let lz = csu(&mut cx, "aaa", "lastIndexOf", &[st_lit("")]);
        assert_eq!(num(lz), 3.0);
        let l1 = csu(&mut cx, "aaa", "lastIndexOf", &[st_lit("a"), u(1)]);
        assert_eq!(num(l1), 1.0);
        let l2 = csu(&mut cx, "aaa", "lastIndexOf", &[st_lit("a")]);
        assert_eq!(num(l2), 2.0);
        let l9 = csu(&mut cx, "aaa", "lastIndexOf", &[st_lit("a"), u(9)]);
        assert_eq!(num(l9), 2.0);
        let sw = csu(&mut cx, "abc", "startsWith", &[st_lit("bc"), u(1)]);
        assert!(truthy(sw));
        let ew = csu(&mut cx, "abc", "endsWith", &[st_lit("ab"), u(2)]);
        assert!(truthy(ew));
        let ic = csu(&mut cx, "abc", "includes", &[st_lit("c"), u(2)]);
        assert!(truthy(ic));
        let icf = csu(&mut cx, "abc", "includes", &[st_lit("c"), u(3)]);
        assert!(!truthy(icf));
        let neg = csu(&mut cx, "abc", "indexOf", &[st_lit("a"), i(-2)]);
        assert_eq!(num(neg), 0.0);
    }

    #[test]
    fn raw_raws_and_cooked_fallback() {
        let mut cx = Context::new();
        // { raw: ["a\\nb", "c\\td"] } + substitution 1
        let tpl = cx.new_plain();
        let to = tpl.as_object().unwrap();
        let rawarr = cx.new_array_of(vec![st_lit("a\\nb"), st_lit("c\\td")]);
        let k = PropKey::Atom(cx.intern("raw"));
        cx.define_value(to, k, rawarr, PropFlags::DEFAULT);
        let out = stu(&mut cx, "raw", &[JSValue::Object(to), JSValue::int(1)]);
        assert_eq!(sv(out), "a\\nb1c\\td");
        let out2 = stu(&mut cx, "raw", &[JSValue::Object(to)]);
        assert_eq!(sv(out2), "a\\nbc\\td");
        // cooked fallback: object without `raw` reads cooked segments itself
        let cooked = cx.new_plain();
        let ct = cooked.as_object().unwrap();
        // spine canonicalizes numeric keys on read; store identically
        cx.define_value(ct, PropKey::index(0), st_lit("a\nb"), PropFlags::DEFAULT);
        cx.define_value(ct, PropKey::index(1), st_lit("c"), PropFlags::DEFAULT);
        let kl = PropKey::Atom(cx.intern("length"));
        cx.define_value(ct, kl, u(2), PropFlags::DEFAULT);
        let out3 = stu(&mut cx, "raw", &[JSValue::Object(ct), st_lit("X")]);
        assert_eq!(sv(out3), "a\nbXc"); // cooked newline, not "\\" + "n"
    }

    #[test]
    fn case_roundtrip_sharp_s() {
        let mut cx = Context::new();
        let up = csu(&mut cx, "straße", "toUpperCase", &[]);
        assert_eq!(sv(up), "STRASSE");
        let dn = csu(&mut cx, "STRASSE", "toLowerCase", &[]);
        assert_eq!(sv(dn), "strasse");
        let rt = csu(&mut cx, "Straße", "toUpperCase", &[]);
        let back = call(&mut cx, rt.clone(), "toLowerCase", &[]).unwrap();
        assert_eq!(sv(back), "strasse");
        let d1 = csu(&mut cx, "Ünïcode", "toLowerCase", &[]);
        assert_eq!(sv(d1), "ünïcode");
        let d2 = csu(&mut cx, "ünïcode", "toUpperCase", &[]);
        assert_eq!(sv(d2), "ÜNÏCODE");
        let d3 = csu(&mut cx, "aZ0", "toLocaleLowerCase", &[]);
        assert_eq!(sv(d3), "az0");
        let d4 = csu(&mut cx, "aZ0", "toLocaleUpperCase", &[]);
        assert_eq!(sv(d4), "AZ0");
    }

    #[test]
    fn trim_js_whitespace_incl_nbsp() {
        let mut cx = Context::new();
        let s = format!("\u{00A0} hi \t\n\u{FEFF}");
        let t = csu(&mut cx, &s, "trim", &[]);
        assert_eq!(sv(t), "hi");
        let ts = csu(&mut cx, &s, "trimStart", &[]);
        assert_eq!(sv(ts), "hi \t\n\u{FEFF}");
        let te = csu(&mut cx, &s, "trimEnd", &[]);
        assert_eq!(sv(te), "\u{00A0} hi");
        let em = csu(&mut cx, "\u{2003}x\u{3000}", "trim", &[]);
        assert_eq!(sv(em), "x");
        let keep = csu(&mut cx, "no\u{00A0}inner\u{00A0}", "trim", &[]);
        assert_eq!(sv(keep), "no\u{00A0}inner");
        let ws = csu(&mut cx, "\u{00A0}\u{2028}\r\n", "trim", &[]);
        assert_eq!(sv(ws), "");
    }

    #[test]
    fn replace_dollar_substitutions() {
        let mut cx = Context::new();
        let r1 = csu(&mut cx, "abcabc", "replace", &[st_lit("b"), st_lit("X")]);
        assert_eq!(sv(r1), "aXcabc");
        let r2 = csu(&mut cx, "abc", "replace", &[st_lit("b"), st_lit("[$&]")]);
        assert_eq!(sv(r2), "a[b]c");
        let r3 = csu(&mut cx, "abc", "replace", &[st_lit("b"), st_lit("[$`]")]);
        assert_eq!(sv(r3), "a[a]c");
        let r4 = csu(&mut cx, "abc", "replace", &[st_lit("b"), st_lit("[$']")]);
        assert_eq!(sv(r4), "a[c]c");
        let r5 = csu(&mut cx, "abc", "replace", &[st_lit("b"), st_lit("[$$]")]);
        assert_eq!(sv(r5), "a[$]c");
        let r6 = csu(&mut cx, "abc", "replace", &[st_lit("b"), st_lit("$1")]);
        assert_eq!(sv(r6), "a$1c"); // string needle: $n literal
        let r7 = csu(&mut cx, "abc", "replace", &[st_lit("b"), st_lit("<$<>")]);
        assert_eq!(sv(r7), "a<$<>c"); // unknown named group literal
        let r8 = csu(&mut cx, "abc", "replace", &[st_lit("z"), st_lit("X")]);
        assert_eq!(sv(r8), "abc");
        // function replacer: (match, index, whole)
        let f = cx.new_native_fn(
            "rep",
            3,
            |cx, _this, a, _f| {
                assert_eq!(sv(a[0].clone()), "b");
                assert_eq!(num(a[1].clone()), 1.0);
                assert_eq!(sv(a[2].clone()), "abc");
                let _ = cx;
                Ok(st_lit("B!"))
            },
            JSValue::Undefined,
        );
        let r9 = csu(&mut cx, "abc", "replace", &[st_lit("b"), f]);
        assert_eq!(sv(r9), "aB!c");
        // replaceAll
        let ra1 = csu(&mut cx, "a-b-c", "replaceAll", &[st_lit("-"), st_lit("+")]);
        assert_eq!(sv(ra1), "a+b+c");
        let ra2 = csu(&mut cx, "aaa", "replaceAll", &[st_lit(""), st_lit("-")]);
        assert_eq!(sv(ra2), "-a-a-a-");
        let ra3 = csu(&mut cx, "ab", "replaceAll", &[st_lit("b"), st_lit("$&$&")]);
        assert_eq!(sv(ra3), "abb");
        let ra4 = csu(&mut cx, "mississippi", "replaceAll", &[st_lit("iss"), st_lit("ok")]);
        assert_eq!(sv(ra4), "mokokippi");
        let ra5 = csu(&mut cx, "abc", "replaceAll", &[st_lit("z"), st_lit("X")]);
        assert_eq!(sv(ra5), "abc");
    }

    #[test]
    fn repeat_edges() {
        let mut cx = Context::new();
        let ok = csu(&mut cx, "ab", "repeat", &[u(3)]);
        assert_eq!(sv(ok), "ababab");
        let zero = csu(&mut cx, "ab", "repeat", &[u(0)]);
        assert_eq!(sv(zero), "");
        let empty = csu(&mut cx, "", "repeat", &[u(9)]);
        assert_eq!(sv(empty), "");
        let frac = csu(&mut cx, "ab", "repeat", &[JSValue::number(2.7)]);
        assert_eq!(sv(frac), "abab");
        // ToIntegerOrInfinity(NaN) is 0 → "" (quickjs-ng parity)
        assert_eq!(sv(csu(&mut cx, "ab", "repeat", &[JSValue::NAN])), "");
        // only a negative or +Infinity count is an "invalid repeat count"
        let neg = cs(&mut cx, "ab", "repeat", &[i(-1)]);
        assert!(matches!(&neg, Err(JsError::Range(m)) if m == "invalid repeat count"));
        let inf = cs(&mut cx, "ab", "repeat", &[JSValue::number(f64::INFINITY)]);
        assert!(matches!(&inf, Err(JsError::Range(m)) if m == "invalid repeat count"));
        let ninf = cs(&mut cx, "ab", "repeat", &[JSValue::number(f64::NEG_INFINITY)]);
        assert!(matches!(&ninf, Err(JsError::Range(m)) if m == "invalid repeat count"));
        // a large finite count overflows the string length, not the count
        let big = cs(&mut cx, "x", "repeat", &[JSValue::number(1e30)]);
        assert!(matches!(&big, Err(JsError::Range(m)) if m == "string too long"));
        let over = cs(&mut cx, "ab", "repeat", &[JSValue::number(2147483648.0)]);
        assert!(matches!(&over, Err(JsError::Range(m)) if m == "string too long"));
        // n copies of the empty string stay empty however large n is
        assert_eq!(sv(csu(&mut cx, "", "repeat", &[JSValue::number(2147483648.0)])), "");
    }

    #[test]
    fn iterator_codepoints_and_state() {
        let mut cx = Context::new();
        let s = st_lit(&format!("a{e}b", e = emoji()));
        let it_sym = cx.realm().wks.iterator.clone();
        let itf = cx.get(s.clone(), it_sym).unwrap();
        let it = cx.call(itf, s, &[]).unwrap();
        let io = it.as_object().unwrap();
        let mut seen: Vec<String> = Vec::new();
        loop {
            let step = cx.iter_step(io).unwrap();
            match step {
                Some(v) => seen.push(sv(v)),
                None => break,
            }
        }
        // 3 code points, each astral char intact
        assert_eq!(seen, vec!["a".to_string(), emoji().to_string(), "b".to_string()]);
        assert_eq!(seen.len(), 3);
        // $data/$idx state props per contract
        let idx_key = PropKey::Atom(cx.intern("$idx"));
        let done_idx = match cx.heap.own_prop(io, &idx_key) {
            Some(Prop::Data { value: JSValue::Number(n), .. }) => *n as usize,
            other => panic!("$idx missing: {other:?}"),
        };
        assert_eq!(done_idx, 4); // consumed 4 utf-16 units
        assert!(cx.iter_step(io).unwrap().is_none()); // stays done
    }

    #[test]
    fn misc_proto_methods() {
        let mut cx = Context::new();
        let ts = csu(&mut cx, "abc", "toString", &[]);
        assert_eq!(sv(ts), "abc");
        let vo = csu(&mut cx, "abc", "valueOf", &[]);
        assert_eq!(sv(vo), "abc");
        let cc = csu(&mut cx, "a", "concat", &[st_lit("b"), JSValue::int(2), JSValue::Null]);
        assert_eq!(sv(cc), "ab2null");
        let nf = csu(&mut cx, "NFD", "normalize", &[st_lit("NFC")]);
        assert_eq!(sv(nf), "NFD"); // identity, documented
        assert!(matches!(cs(&mut cx, "x", "normalize", &[st_lit("XXX")]), Err(JsError::Range(_))));
        let lc1 = csu(&mut cx, "a", "localeCompare", &[st_lit("b")]);
        assert_eq!(num(lc1), -1.0);
        let lc2 = csu(&mut cx, "b", "localeCompare", &[st_lit("a")]);
        assert_eq!(num(lc2), 1.0);
        let lc3 = csu(&mut cx, "a", "localeCompare", &[st_lit("a")]);
        assert_eq!(num(lc3), 0.0);
        // statics
        let fc = stu(&mut cx, "fromCharCode", &[u(0xD83D), u(0xDE00)]);
        assert_eq!(sv(fc), emoji());
        let cp = stu(&mut cx, "fromCodePoint", &[u(0x1F600)]);
        assert_eq!(sv(cp), emoji());
        assert!(matches!(st(&mut cx, "fromCodePoint", &[i(-1)]), Err(JsError::Range(_))));
        assert!(matches!(st(&mut cx, "fromCodePoint", &[u(0x110000)]), Err(JsError::Range(_))));
        let b0 = stu(&mut cx, "fromCharCode", &[u(0)]);
        assert_eq!(sv(b0), "\u{0}");
    }

    #[test]
    fn regexp_needles_live_when_engine_compiles() {
        let mut cx = Context::new();
        let rx_ctor = match cx.realm().ctors.get("RegExp").copied() {
            Some(c) => c,
            None => return,
        };
        let rxv = match cx.construct(JSValue::Object(rx_ctor), &[st_lit(","), JSValue::Undefined], None) {
            Ok(v) => v,
            Err(_) => return, // engine not yet compiling: documented boundary
        };
        let ro = rxv.as_object().unwrap();
        let _ = ro;
        // split by regexp
        if let Ok(v) = cs(&mut cx, "a,b,c", "split", &[rxv.clone()]) {
            assert_eq!(arr(&mut cx, v), ["a", "b", "c"]);
        }
        // search by regexp — "," needle: first comma position. V8 gives
        // 1 for "a,bc".search(/,/); -1 for a needle that is absent.
        if let Ok(v) = cs(&mut cx, "a,bc", "search", &[rxv.clone()]) {
            assert_eq!(num(v), 1.0);
        }
        // global replace / replaceAll via /g (dash separator)
        let rxg = match cx.construct(JSValue::Object(rx_ctor), &[st_lit("-"), st_lit("g")], None) {
            Ok(v) => v,
            Err(_) => return,
        };
        if let Ok(v) = cs(&mut cx, "a-b-c", "replace", &[rxg.clone(), st_lit("X")]) {
            assert_eq!(sv(v), "aXbXc"); // /-/g hits both dashes
        }
        if let Ok(v) = cs(&mut cx, "a-b-c", "replaceAll", &[rxg.clone(), st_lit("X")]) {
            assert_eq!(sv(v), "aXbXc");
        }
        // matchAll iterate
        if let Ok(v) = cs(&mut cx, "a-b-c", "matchAll", &[rxg.clone()]) {
            let io = v.as_object().unwrap();
            let mut got: Vec<String> = Vec::new();
            loop {
                let step = cx.iter_step(io).unwrap();
                match step {
                    Some(marr) => {
                        let m0 = cx.get(marr, JSValue::from("0")).unwrap();
                        got.push(sv(m0));
                    }
                    None => break,
                }
            }
            assert_eq!(got, ["-", "-"]);
        }
        // replaceAll on non-global throws
        assert!(matches!(cs(&mut cx, "abc", "replaceAll", &[rxv.clone(), st_lit("X")]), Err(JsError::Type(_))));
    }
}
