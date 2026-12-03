//! JSON.parse / JSON.stringify (ES §25.5).
//!
//! `parse` is a hand-written recursive descent. Whitespace follows the full
//! ECMAScript WhiteSpace + LineTerminator set (not just TAB/LF/CR/SP), the
//! string scanner implements every JSON escape including well-formed
//! `\uD800\uDC00` surrogate pairs, duplicate keys keep their first insertion
//! position and last value, numbers go through `crate::number::parse`, and
//! malformed input raises `SyntaxError` carrying a quickjs-shaped
//! `"… in JSON at position N (line L column C)"` message (byte offset).
//!
//! `stringify` implements the `toJSON` hook, function and array replacers,
//! the clamped `space` gap, `undefined`/function/symbol elision (`null` in
//! arrays), primitive-wrapper unwrapping and circular-reference detection.
//!
//! Documented gaps: strings are UTF-8 in this engine, so a *lone* surrogate
//! escape decodes to U+FFFD (escape pairs still combine); exotic key
//! enumeration (Proxy traps, typed arrays) follows the spine's `own_keys`.

use crate::context::{Context, Realm};
use crate::error::{JsError, JsResult};
use crate::object::*;
use crate::value::{JSValue, JsStr};
use std::rc::Rc;

pub fn install(cx: &mut Context, realm: &mut Realm) {
    let ns = cx.new_plain();
    let ns_o = ns.as_object().unwrap();
    crate::builtins::def_method(cx, ns_o, "parse", 2, json_parse);
    crate::builtins::def_method(cx, ns_o, "stringify", 3, json_stringify);
    let tt = PropKey::symbol(realm.wks.to_string_tag.as_symbol().unwrap());
    cx.define_value(
        ns_o,
        tt,
        JSValue::from("JSON"),
        PropFlags { writable: false, enumerable: false, configurable: true },
    );
    crate::builtins::attach_ctor(cx, realm, "JSON", ns);
}

// ——— parse ———

/// ECMAScript WhiteSpace + LineTerminator: the JSON whitespace set this
/// engine accepts (mirrors `crate::number::trim_js`).
fn is_json_ws(c: char) -> bool {
    matches!(
        c,
        '\u{0009}'..='\u{000D}' | '\u{0020}' | '\u{00A0}' | '\u{1680}'
            | '\u{2000}'..='\u{200A}' | '\u{2028}' | '\u{2029}' | '\u{202F}'
            | '\u{205F}' | '\u{3000}' | '\u{FEFF}'
    )
}

/// One decoded character of the source plus its byte offset: JSON error
/// offsets are byte-based (quickjs/V8 shape).
#[derive(Clone, Copy)]
struct Ch {
    c: char,
    off: usize,
}

struct JP<'a> {
    s: &'a [Ch],
    pos: usize,
    /// byte length of the full JSON text (span ends at EOF need it)
    text_len: usize,
}

/// Parse record (quickjs-ng `JSONParseRecord`): the source position spans of
/// every parsed primitive, mirrored on the value tree, so the reviver's
/// `context.source` can serve the exact source text of a value (reviver
/// specification: the third argument carries `source` for primitives).
pub enum JRec {
    /// a primitive: byte span [start, start+len) into the JSON text
    Prim { val: JSValue, start: usize, len: usize },
    /// an object: members in source order (duplicate keys keep both entries)
    Node { val: JSValue, children: Vec<(String, JRec)> },
    /// an array: elements positionally
    List { val: JSValue, children: Vec<JRec> },
}

/// The empty record (no source info): subs of replaced values.
const NO_REC: JRec = JRec::Prim { val: JSValue::Undefined, start: 0, len: 0 };

impl JRec {
    fn val(&self) -> &JSValue {
        match self {
            JRec::Prim { val, .. } | JRec::Node { val, .. } | JRec::List { val, .. } => val,
        }
    }

    /// The record of `key`'s value in this holder record: found by key,
    /// kept only while the slot still holds the parsed value (quickjs's
    /// identity check — a reviver that replaced the value voids the source
    /// info of everything it replaced).
    fn child<'r>(&'r self, key: &str, val: &JSValue) -> Option<&'r JRec> {
        let r = match self {
            JRec::Node { children, .. } => children.iter().rev().find(|(k, _)| k == key).map(|(_, r)| r),
            JRec::List { children, .. } => key.parse::<usize>().ok().and_then(|i| children.get(i)),
            JRec::Prim { .. } => None,
        };
        r.filter(|r| val.same_value(r.val()))
    }
}

impl<'a> JP<'a> {
    fn peek(&self) -> Option<char> {
        self.s.get(self.pos).map(|x| x.c)
    }

    fn byte_at(&self, i: usize) -> usize {
        match self.s.get(i) {
            Some(x) => x.off,
            None => self.s.last().map_or(0, |x| x.off),
        }
    }

    fn skip_ws(&mut self) {
        while self.peek().map_or(false, is_json_ws) {
            self.pos += 1;
        }
    }

    /// `msg in JSON at position <byte> (line <n> column <n>)`.
    fn err(&self, msg: &str, at: usize) -> JsError {
        let text: String = self.s.iter().map(|x| x.c).collect();
        let b = text.as_bytes();
        let (mut line, mut line_start, mut i) = (1usize, 0usize, 0usize);
        while i < at && i < b.len() {
            if b[i] == b'\r' || b[i] == b'\n' {
                i += 1 + usize::from(b[i] == b'\r' && b.get(i + 1) == Some(&b'\n'));
                line += 1;
                line_start = i;
            } else {
                i += 1;
            }
        }
        let col = at - line_start + 1;
        JsError::Syntax(
            format!("{msg} in JSON at position {at} (line {line} column {col})"),
            crate::ast::Loc { line: line as u32, col: col as u32 },
        )
    }

    fn err_here(&self, msg: &str) -> JsError {
        let at = self.byte_at(self.pos);
        self.err(msg, at)
    }

    fn parse_value(&mut self, cx: &mut Context) -> JsResult<JSValue> {
        let (_, v) = self.parse_value_rec(cx)?;
        Ok(v)
    }

    /// The reviving parse: the value plus its parse record. Every primitive
    /// records its byte span; containers mirror the value tree.
    fn parse_value_rec(&mut self, cx: &mut Context) -> JsResult<(JRec, JSValue)> {
        self.skip_ws();
        let start = self.byte_at(self.pos);
        match self.peek() {
            None => Err(self.err_here("Unexpected end of JSON input")),
            Some('{') => {
                let (children, v) = self.parse_object(cx)?;
                let len = self.byte_at(self.pos).saturating_sub(start);
                Ok((JRec::Node { val: v.clone(), children }, v))
            }
            Some('[') => {
                let (children, v) = self.parse_array(cx)?;
                let len = self.byte_at(self.pos).saturating_sub(start);
                Ok((JRec::List { val: v.clone(), children }, v))
            }
            Some('"') => {
                let v = JSValue::Str(JsStr::new(self.parse_string()?));
                let len = self.byte_at(self.pos).saturating_sub(start);
                Ok((JRec::Prim { val: v.clone(), start, len }, v))
            }
            Some('t') => {
                self.expect_word("true")?;
                let len = self.byte_at(self.pos).saturating_sub(start);
                Ok((JRec::Prim { val: JSValue::TRUE, start, len }, JSValue::TRUE))
            }
            Some('f') => {
                self.expect_word("false")?;
                let len = self.byte_at(self.pos).saturating_sub(start);
                Ok((JRec::Prim { val: JSValue::FALSE, start, len }, JSValue::FALSE))
            }
            Some('n') => {
                self.expect_word("null")?;
                let len = self.byte_at(self.pos).saturating_sub(start);
                Ok((JRec::Prim { val: JSValue::NULL, start, len }, JSValue::NULL))
            }
            Some(c) if c == '-' || c.is_ascii_digit() => {
                let v = JSValue::Number(self.parse_number()?);
                let len = self.byte_at(self.pos).saturating_sub(start);
                Ok((JRec::Prim { val: v.clone(), start, len }, v))
            }
            Some(c) => Err(self.err_here(&format!("Unexpected token '{}'", token_text(c)))),
        }
    }

    fn expect_word(&mut self, w: &str) -> JsResult<()> {
        for ch in w.chars() {
            if self.peek() == Some(ch) {
                self.pos += 1;
            } else {
                return Err(self.err_here(&format!("Unexpected token '{}'", token_text(ch))));
            }
        }
        Ok(())
    }

    fn parse_object(&mut self, cx: &mut Context) -> JsResult<(Vec<(String, JRec)>, JSValue)> {
        self.pos += 1; // '{'
        let o = cx.new_plain().as_object().unwrap();
        let mut children: Vec<(String, JRec)> = Vec::new();
        self.skip_ws();
        if self.peek() == Some('}') {
            self.pos += 1;
            return Ok((children, JSValue::Object(o)));
        }
        loop {
            self.skip_ws();
            if self.peek() != Some('"') {
                return Err(match self.peek() {
                    None => self.err_here("Unexpected end of JSON input"),
                    Some(_) => self.err_here("Expected double-quoted property name"),
                });
            }
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(':') {
                return Err(self.err_here("Expected ':' after property name"));
            }
            self.pos += 1;
            let (rec, v) = self.parse_value_rec(cx)?;
            // duplicate key: same slot, so the last value wins at the first
            // insertion position (PropMap::set overwrites in place); the
            // record keeps every entry, the last match lookup mirrors the
            // slot's final value.
            children.push((key.to_string(), rec));
            let k = PropKey::from_atom(cx.intern_rc(key));
            cx.define_value(o, k, v, PropFlags::DEFAULT);
            self.skip_ws();
            match self.peek() {
                Some(',') => self.pos += 1,
                Some('}') => {
                    self.pos += 1;
                    return Ok((children, JSValue::Object(o)));
                }
                None => return Err(self.err_here("Unexpected end of JSON input")),
                Some(_) => return Err(self.err_here("Expected ',' or '}' after property value")),
            }
        }
    }

    fn parse_array(&mut self, cx: &mut Context) -> JsResult<(Vec<JRec>, JSValue)> {
        self.pos += 1; // '['
        let mut elems: Vec<JSValue> = Vec::new();
        let mut children: Vec<JRec> = Vec::new();
        self.skip_ws();
        if self.peek() == Some(']') {
            self.pos += 1;
            return Ok((children, cx.new_array_of(elems)));
        }
        loop {
            let (rec, v) = self.parse_value_rec(cx)?;
            elems.push(v);
            children.push(rec);
            self.skip_ws();
            match self.peek() {
                Some(',') => self.pos += 1,
                Some(']') => {
                    self.pos += 1;
                    return Ok((children, cx.new_array_of(elems)));
                }
                None => return Err(self.err_here("Unexpected end of JSON input")),
                Some(_) => return Err(self.err_here("Expected ',' or ']' after array element")),
            }
        }
    }

    fn parse_string(&mut self) -> JsResult<Rc<str>> {
        self.pos += 1; // opening quote
        let mut out = String::new();
        loop {
            let start = self.pos;
            while self.pos < self.s.len() {
                let c = self.s[self.pos].c;
                if c == '"' || c == '\\' || (c as u32) < 0x20 {
                    break;
                }
                self.pos += 1;
            }
            for x in &self.s[start..self.pos] {
                out.push(x.c);
            }
            match self.s.get(self.pos) {
                None => return Err(self.err_here("Unexpected end of JSON input")),
                Some(x) if x.c == '"' => {
                    self.pos += 1;
                    return Ok(Rc::from(out.as_str()));
                }
                Some(x) if (x.c as u32) < 0x20 => {
                    return Err(self.err("Bad control character in string literal", x.off))
                }
                Some(_) => {}
            }
            // backslash escape
            self.pos += 1;
            let esc_at = self.byte_at(self.pos);
            let e = match self.s.get(self.pos) {
                None => return Err(self.err_here("Unexpected end of JSON input")),
                Some(x) => x.c,
            };
            self.pos += 1;
            match e {
                'b' => out.push('\u{0008}'),
                'f' => out.push('\u{000C}'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                '"' => out.push('"'),
                '\\' => out.push('\\'),
                '/' => out.push('/'),
                'u' => {
                    let hi = self.parse_hex4()?;
                    if (0xD800..=0xDBFF).contains(&hi) {
                        // join a following low-surrogate escape
                        let pairs = self.s.get(self.pos).map_or(false, |x| x.c == '\\')
                            && self.s.get(self.pos + 1).map_or(false, |x| x.c == 'u');
                        if pairs {
                            let save = self.pos;
                            self.pos += 2;
                            match self.parse_hex4() {
                                Ok(lo) if (0xDC00..=0xDFFF).contains(&lo) => {
                                    let cp = 0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00);
                                    out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                                }
                                _ => {
                                    self.pos = save;
                                    out.push('\u{FFFD}');
                                }
                            }
                        } else {
                            out.push('\u{FFFD}');
                        }
                    } else if (0xDC00..=0xDFFF).contains(&hi) {
                        out.push('\u{FFFD}');
                    } else {
                        out.push(char::from_u32(hi).unwrap_or('\u{FFFD}'));
                    }
                }
                _ => return Err(self.err("Bad escaped character", esc_at)),
            }
        }
    }

    fn parse_hex4(&mut self) -> JsResult<u32> {
        let mut v: u32 = 0;
        for _ in 0..4 {
            let x = *self.s.get(self.pos).ok_or_else(|| self.err_here("Unexpected end of JSON input"))?;
            let d = x.c.to_digit(16).ok_or_else(|| self.err("Bad Unicode escape", x.off))?;
            v = v * 16 + d;
            self.pos += 1;
        }
        Ok(v)
    }

    /// JSON number grammar: `-? (0 | [1-9][0-9]*) ('.' [0-9]+)? ([eE] [+-]? [0-9]+)?`
    fn parse_number(&mut self) -> JsResult<f64> {
        let start = self.pos;
        if self.peek() == Some('-') {
            self.pos += 1;
        }
        match self.peek() {
            Some('0') => {
                self.pos += 1;
                if matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                    return Err(self.err_here("Unexpected number"));
                }
            }
            Some(c) if c.is_ascii_digit() => {
                while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                    self.pos += 1;
                }
            }
            Some('+') => return Err(self.err_here("Unexpected token '+'")),
            _ => return Err(self.err_here("No number after minus sign")),
        }
        if self.peek() == Some('.') {
            self.pos += 1;
            if !matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                return Err(self.err_here("Unterminated fractional number"));
            }
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some('e') | Some('E')) {
            self.pos += 1;
            if matches!(self.peek(), Some('+') | Some('-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                return Err(self.err_here("Exponent part is missing a number"));
            }
            while matches!(self.peek(), Some(c) if c.is_ascii_digit()) {
                self.pos += 1;
            }
        }
        let text: String = self.s[start..self.pos].iter().map(|x| x.c).collect();
        let num_at = self.s[start].off;
        crate::number::parse(&text).ok_or_else(|| self.err("Unexpected number", num_at))
    }
}

/// Token text for error messages: `\uXXXX` for non-ASCII, like quickjs.
fn token_text(c: char) -> String {
    if (c as u32) < 0x80 {
        c.to_string()
    } else {
        format!("\\u{:04x}", c as u32)
    }
}

fn json_parse(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let text = cx.to_string(args.first().cloned().unwrap_or(JSValue::Undefined))?;
    let mut chars: Vec<Ch> = Vec::with_capacity(text.len());
    for (off, c) in text.char_indices() {
        chars.push(Ch { c, off });
    }
    let mut p = JP { s: &chars, pos: 0, text_len: text.len() };
    let (rec, val) = p.parse_value_rec(cx)?;
    p.skip_ws();
    if p.pos != p.s.len() {
        let c = p.s[p.pos].c;
        return Err(p.err_here(&format!("Unexpected token '{}'", token_text(c))));
    }
    // reviver: bottom-up internalization against a synthetic holder
    if let Some(rvo) = args.get(1).and_then(|v| v.as_object()) {
        if cx.is_callable(rvo) {
            let wrapper = cx.new_plain();
            let k = PropKey::Atom(cx.intern(""));
            cx.define_value(wrapper.as_object().unwrap(), k, val.clone(), PropFlags::DEFAULT);
            let text_v = JSValue::Str(JsStr::new(text));
            // quickjs's root layout: the holder record maps "" -> the root
            // record; internalize narrows by key at every level
            let holder_rec = JRec::Node { val: val.clone(), children: vec![(String::new(), rec)] };
            return internalize(cx, JSValue::Object(rvo), wrapper, "", Some(&holder_rec), &text_v);
        }
    }
    Ok(val)
}

/// InternalizeJSONProperty: children first, then `reviver(key, value,
/// context)`. `undefined` removes the property; dense arrays get an undefined
/// hole instead (the spine's array payload cannot punch a real hole).
/// `holder_rec` is the record of the HOLDER's own value (quickjs
/// `pr`); the first act is narrowing it by `key` to this property's record,
/// kept only while the slot still holds the parsed value. The `context`
/// object carries `source` for primitives (the parsed source text).
fn internalize(cx: &mut Context, reviver: JSValue, holder: JSValue, key: &str, holder_rec: Option<&JRec>, text_v: &JSValue) -> JsResult<JSValue> {
    let v = cx.get(holder.clone(), JSValue::from(key))?;
    // narrow the holder's record by `key` (identity check inside)
    let rec = holder_rec.and_then(|r| r.child(key, &v));
    if let Some(o) = v.as_object() {
        if matches!(cx.heap.get(o), Some(ObjectData::Array { .. })) {
            let len = cx.array_len(o);
            for i in 0..len {
                internalize(cx, reviver.clone(), v.clone(), &i.to_string(), rec, text_v)?;
            }
        } else {
            let keys: Vec<Rc<str>> = cx
                .own_keys(o)
                .into_iter()
                .filter_map(|k| match k {
                    JSValue::Str(s) => Some(s.rc().clone()),
                    _ => None,
                })
                .collect();
            for ks in keys {
                internalize(cx, reviver.clone(), v.clone(), &ks, rec, text_v)?;
            }
        }
    }
    // context.source: only primitives whose slot still holds the parsed value
    let ctx_o = cx.new_plain();
    if let Some(JRec::Prim { start, len, .. }) = rec {
        let b = match text_v {
            JSValue::Str(s) => s.as_bytes(),
            _ => &[],
        };
        let s = (*start).min(b.len());
        let e = (*start + *len).min(b.len());
        let src = String::from_utf8_lossy(&b[s..e]).to_string();
        let co = ctx_o.as_object().unwrap();
        let sk = PropKey::Atom(cx.intern("source"));
        cx.define_value(co, sk, JSValue::from(Rc::<str>::from(src)), PropFlags::DEFAULT);
    }
    let nv = cx.call(reviver.clone(), holder.clone(), &[JSValue::from(key), v.clone(), ctx_o])?;
    if nv.is_undefined() {
        if let Some(o) = holder.as_object() {
            if matches!(cx.heap.get(o), Some(ObjectData::Array { .. })) {
                cx.set(holder, JSValue::from(key), JSValue::Undefined, false)?;
            } else {
                cx.delete(o, JSValue::from(key), false)?;
            }
        }
    } else {
        cx.set(holder.clone(), JSValue::from(key), nv.clone(), false)?;
    }
    Ok(nv)
}

// ——— stringify ———

/// Per-call stringify state.
struct StrCtx {
    replacer: Option<JSObject>,
    /// replacer array → deduped PropertyList of key strings
    prop_list: Option<Vec<Rc<str>>>,
    gap: String,
    /// ancestors of the node being serialized (cycle guard)
    stack: Vec<JSObject>,
}

enum Emit {
    Done,
    Skip,
}

fn json_stringify(cx: &mut Context, _this: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
    let val = args.first().cloned().unwrap_or(JSValue::Undefined);
    let mut st = StrCtx { replacer: None, prop_list: None, gap: String::new(), stack: Vec::new() };

    // replacer: a function, or an array of String/Number (primitive or wrapper)
    let replacer = args.get(1).cloned().unwrap_or(JSValue::Undefined);
    if let Some(ro) = replacer.as_object() {
        if cx.is_callable(ro) {
            st.replacer = Some(ro);
        } else if matches!(cx.heap.get(ro), Some(ObjectData::Array { .. })) {
            let mut list: Vec<Rc<str>> = Vec::new();
            let n = cx.array_len(ro);
            for i in 0..n {
                let it = cx.get(JSValue::Object(ro), JSValue::uint(i))?;
                let s: Option<Rc<str>> = match it {
                    JSValue::Str(s) => Some(s.rc().clone()),
                    JSValue::Number(n) => Some(Rc::from(crate::number::to_js_string(n).as_str())),
                    JSValue::Object(oo) => match cx.heap.get(oo) {
                        Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }) => Some(s.rc().clone()),
                        Some(ObjectData::Wrapper { prim: JSValue::Number(n), .. }) => {
                            Some(Rc::from(crate::number::to_js_string(*n).as_str()))
                        }
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(s) = s {
                    if !list.iter().any(|e| &**e == &*s) {
                        list.push(s);
                    }
                }
            }
            st.prop_list = Some(list);
        }
    }

    // space: a number clamps to 0..=10 spaces, a string truncates to 10 chars
    match args.get(2).cloned().unwrap_or(JSValue::Undefined) {
        JSValue::Number(n) => st.gap = " ".repeat(space_len(n)),
        JSValue::Str(s) => st.gap = s.chars().take(10).collect(),
        JSValue::Object(o) => match cx.heap.get(o) {
            Some(ObjectData::Wrapper { prim: JSValue::Number(n), .. }) => st.gap = " ".repeat(space_len(*n)),
            Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }) => st.gap = s.chars().take(10).collect(),
            _ => {}
        },
        _ => {}
    }

    // the top level sits in a synthetic { "": value } holder
    let wrapper = cx.new_plain();
    let checked = json_check(cx, &mut st, wrapper.clone(), "", val)?;
    let mut out = String::new();
    match emit(cx, &mut st, checked, "", &mut out)? {
        Emit::Done => Ok(JSValue::Str(JsStr::new(Rc::from(out.as_str())))),
        Emit::Skip => Ok(JSValue::Undefined),
    }
}

fn space_len(n: f64) -> usize {
    if n.is_nan() {
        0
    } else {
        n.trunc().clamp(0.0, 10.0) as usize
    }
}

/// `toJSON` hook, then the replacer, then classification: the value to
/// serialize, or `undefined` when it must be elided.
fn json_check(cx: &mut Context, st: &mut StrCtx, holder: JSValue, key: &str, mut val: JSValue) -> JsResult<JSValue> {
    if val.is_object() {
        let f = cx.get(val.clone(), JSValue::from("toJSON"))?;
        if let Some(fo) = f.as_object() {
            if cx.is_callable(fo) {
                val = cx.call(f, val.clone(), &[JSValue::from(key)])?;
            }
        }
    }
    if let Some(ro) = st.replacer {
        val = cx.call(JSValue::Object(ro), holder, &[JSValue::from(key), val.clone()])?;
    }
    Ok(match &val {
        JSValue::Undefined | JSValue::Symbol(_) => JSValue::Undefined,
        JSValue::Object(o) if cx.is_callable(*o) => JSValue::Undefined,
        _ => val,
    })
}

fn emit(cx: &mut Context, st: &mut StrCtx, v: JSValue, indent: &str, out: &mut String) -> JsResult<Emit> {
    let o = match v {
        JSValue::Undefined | JSValue::Symbol(_) => return Ok(Emit::Skip),
        JSValue::Object(o) => o,
        ref prim => return emit_prim(prim, out),
    };
    if let Some(ObjectData::Wrapper { prim, .. }) = cx.heap.get(o) {
        let prim = prim.clone();
        return emit_prim(&prim, out);
    }
    if st.stack.contains(&o) {
        return Err(cx.throw_err("TypeError", "circular reference"));
    }
    st.stack.push(o);
    let r = emit_container(cx, st, o, indent, out);
    st.stack.pop();
    r
}

fn emit_container(cx: &mut Context, st: &mut StrCtx, o: JSObject, indent: &str, out: &mut String) -> JsResult<Emit> {
    let indent1 = format!("{indent}{}", st.gap);
    let sep = if st.gap.is_empty() { String::new() } else { format!("\n{indent1}") };
    let sep1 = if st.gap.is_empty() { "" } else { " " };

    // a proxy over an array serializes as an array (IsArray sees through);
    // member reads/enumeration still run the proxy's traps.
    let (array_like, len_src) = match crate::builtins::proxy::parts(cx, o) {
        Some((t, _)) => (matches!(cx.heap.get(t), Some(ObjectData::Array { .. })), t),
        None => (matches!(cx.heap.get(o), Some(ObjectData::Array { .. })), o),
    };
    if array_like {
        let len = cx.array_len(len_src);
        out.push('[');
        for i in 0..len {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&sep);
            let child = cx.get(JSValue::Object(o), JSValue::uint(i))?;
            let cv = json_check(cx, st, JSValue::Object(o), &i.to_string(), child)?;
            // elided members serialize as null inside arrays
            let cv = if cv.is_undefined() { JSValue::Null } else { cv };
            emit(cx, st, cv, &indent1, out)?;
        }
        if len > 0 && !st.gap.is_empty() {
            out.push('\n');
            out.push_str(indent);
        }
        out.push(']');
        return Ok(Emit::Done);
    }

    let keys: Vec<Rc<str>> = match &st.prop_list {
        Some(l) => l.clone(),
        None => cx
            .own_keys_trap(o, true)?
            .into_iter()
            .filter_map(|k| match k {
                JSValue::Str(s) => Some(s.rc().clone()),
                _ => None,
            })
            .collect(),
    };
    out.push('{');
    let mut has_content = false;
    for ks in keys {
        let child = cx.get(JSValue::Object(o), JSValue::Str(JsStr::new(ks.clone())))?;
        let cv = json_check(cx, st, JSValue::Object(o), &ks, child)?;
        if cv.is_undefined() {
            continue;
        }
        if has_content {
            out.push(',');
        }
        out.push_str(&sep);
        out.push('"');
        push_escaped(out, &ks);
        out.push('"');
        out.push(':');
        out.push_str(sep1);
        emit(cx, st, cv, &indent1, out)?;
        has_content = true;
    }
    if has_content && !st.gap.is_empty() {
        out.push('\n');
        out.push_str(indent);
    }
    out.push('}');
    Ok(Emit::Done)
}

fn emit_prim(v: &JSValue, out: &mut String) -> JsResult<Emit> {
    match v {
        JSValue::Str(s) => {
            out.push('"');
            push_escaped(out, s);
            out.push('"');
            Ok(Emit::Done)
        }
        JSValue::Number(n) => {
            let text = if n.is_finite() { crate::number::to_js_string(*n) } else { "null".to_string() };
            out.push_str(&text);
            Ok(Emit::Done)
        }
        JSValue::Bool(b) => {
            out.push_str(if *b { "true" } else { "false" });
            Ok(Emit::Done)
        }
        JSValue::Null => {
            out.push_str("null");
            Ok(Emit::Done)
        }
        JSValue::Undefined | JSValue::Symbol(_) | JSValue::Object(_) => Ok(Emit::Skip),
    }
}

/// JSON string escaping per spec: `"` `\` and the five short escapes, other
/// C0 controls as `\u00XX`. U+2028/U+2029 are *not* escaped (JSON.stringify
/// leaves them raw).
fn push_escaped(out: &mut String, s: &str) {
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Call a JSON static method: `JSON.parse` / `JSON.stringify`.
    fn call(cx: &mut Context, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let json = cx.get(cx.global_value(), JSValue::from("JSON"))?;
        let f = cx.get(json.clone(), JSValue::from(name))?;
        cx.call(f, json, args)
    }

    fn parse(cx: &mut Context, s: &str) -> JSValue {
        call(cx, "parse", &[JSValue::from(s)]).unwrap()
    }

    fn stringify(cx: &mut Context, v: JSValue) -> Option<String> {
        match call(cx, "stringify", &[v]) {
            Ok(JSValue::Str(s)) => Some(s.to_string()),
            Ok(JSValue::Undefined) => None,
            Ok(other) => panic!("stringify gave {other:?}"),
            Err(e) => panic!("stringify threw {e}"),
        }
    }

    fn str_of(v: JSValue) -> String {
        v.as_str().unwrap().to_string()
    }

    fn num_of(v: JSValue) -> f64 {
        match v {
            JSValue::Number(n) => n,
            other => panic!("expected number, got {other:?}"),
        }
    }

    fn is_syntax(r: JsResult<JSValue>) -> bool {
        match r {
            Err(JsError::Syntax(_, _)) => true,
            Err(e) => panic!("expected SyntaxError, got {e:?}"),
            Ok(v) => panic!("expected throw, got {v:?}"),
        }
    }

    fn add(cx: &mut Context, o: JSObject, k: &str, v: JSValue) {
        // canonicalize like every engine-internal path: "0" is Index(0),
        // a raw Atom would be invisible to canonical lookups
        let kk = PropKey::from_atom(cx.intern(k));
        cx.define_value(o, kk, v, PropFlags::DEFAULT);
    }

    fn keys(cx: &mut Context, o: JSObject) -> Vec<String> {
        cx.own_keys(o).iter().filter_map(|k| k.as_str().map(str::to_string)).collect()
    }

    // ——— parse: values ———

    #[test]
    fn parse_int() {
        assert_eq!(num_of(parse(&mut Context::new(), "42")), 42.0);
    }

    #[test]
    fn parse_negative_zero_keeps_sign() {
        let n = num_of(parse(&mut Context::new(), "-0"));
        assert_eq!(n, 0.0);
        assert!(n.is_sign_negative());
    }

    #[test]
    fn parse_float_and_exponent() {
        let mut cx = Context::new();
        assert_eq!(num_of(parse(&mut cx, "-3.25")), -3.25);
        assert_eq!(num_of(parse(&mut cx, "1.5e3")), 1500.0);
        assert_eq!(num_of(parse(&mut cx, "2E-2")), 0.02);
        assert_eq!(num_of(parse(&mut cx, "0.0")), 0.0);
    }

    #[test]
    fn parse_literals() {
        let mut cx = Context::new();
        assert!(matches!(parse(&mut cx, "true"), JSValue::Bool(true)));
        assert!(matches!(parse(&mut cx, "false"), JSValue::Bool(false)));
        assert!(matches!(parse(&mut cx, "null"), JSValue::Null));
    }

    #[test]
    fn parse_string_escapes() {
        let mut cx = Context::new();
        let v = parse(&mut cx, r#""\"\\\n\t\r\b\f\/""#);
        assert_eq!(str_of(v), "\"\\\n\t\r\u{0008}\u{000C}/");
    }

    #[test]
    fn parse_unicode_escape() {
        let mut cx = Context::new();
        assert_eq!(str_of(parse(&mut cx, r#""A\u00e9\u2713""#)), "A\u{00e9}\u{2713}");
    }

    #[test]
    fn parse_surrogate_pair_combines() {
        let mut cx = Context::new();
        assert_eq!(str_of(parse(&mut cx, r#""😀""#)), "\u{1F600}");
    }

    #[test]
    fn parse_lone_surrogate_becomes_replacement() {
        let mut cx = Context::new();
        assert_eq!(str_of(parse(&mut cx, r#""\ud800""#)), "\u{FFFD}");
    }

    #[test]
    fn parse_empty_containers() {
        let mut cx = Context::new();
        let o = parse(&mut cx, "{}");
        assert_eq!(keys(&mut cx, o.as_object().unwrap()), Vec::<String>::new());
        let a = parse(&mut cx, "[]");
        assert_eq!(cx.array_len(a.as_object().unwrap()), 0);
    }

    #[test]
    fn parse_preserves_key_order() {
        let mut cx = Context::new();
        let v = parse(&mut cx, r#"{"b":1,"a":2,"c":3}"#);
        assert_eq!(keys(&mut cx, v.as_object().unwrap()), ["b", "a", "c"]);
    }

    #[test]
    fn parse_duplicate_keys_last_wins() {
        let mut cx = Context::new();
        let v = parse(&mut cx, r#"{"k":1,"k":2,"k":3}"#);
        let o = v.as_object().unwrap();
        assert_eq!(num_of(cx.get(v.clone(), JSValue::from("k")).unwrap()), 3.0);
        assert_eq!(keys(&mut cx, o), ["k"]);
    }

    #[test]
    fn parse_array_mixed_types() {
        let mut cx = Context::new();
        let a = parse(&mut cx, r#"[1,"two",true,null,{},[]]"#);
        let o = a.as_object().unwrap();
        assert_eq!(cx.array_len(o), 6);
        assert!(matches!(cx.array_elems(o)[4], JSValue::Object(_)));
        assert_eq!(num_of(cx.array_elems(o)[0].clone()), 1.0);
    }

    #[test]
    fn parse_nested_roundtrip() {
        let mut cx = Context::new();
        let src = r#"{"x":1,"y":true,"z":null,"a":[1,2,3],"s":"str"}"#;
        let v = parse(&mut cx, src);
        assert_eq!(stringify(&mut cx, v).unwrap(), src);
    }

    #[test]
    fn parse_tolerates_full_js_whitespace() {
        let mut cx = Context::new();
        let src = "\u{0009}{\u{000b}\"a\"\u{000c}:\u{feff}1\u{00a0}\u{2028}\u{3000}}\u{205f}";
        let v = parse(&mut cx, src);
        assert_eq!(num_of(cx.get(v.clone(), JSValue::from("a")).unwrap()), 1.0);
    }

    #[test]
    fn parse_leading_and_trailing_whitespace() {
        let mut cx = Context::new();
        assert!(matches!(parse(&mut cx, "  \n\t{ \"a\" : [ ] } \r\n "), JSValue::Object(_)));
    }

    #[test]
    fn parse_deeply_nested_arrays() {
        let mut cx = Context::new();
        let n = 200usize;
        let src = format!("{}1{}", "[".repeat(n), "]".repeat(n));
        let mut cur = parse(&mut cx, &src);
        for _ in 0..n {
            let o = cur.as_object().unwrap();
            cur = cx.array_elems(o)[0].clone();
        }
        assert_eq!(num_of(cur), 1.0);
    }

    // ——— parse: SyntaxError ———

    #[test]
    fn parse_err_empty_input() {
        assert!(is_syntax(call(&mut Context::new(), "parse", &[JSValue::from("")])));
    }

    #[test]
    fn parse_err_trailing_comma_object() {
        assert!(is_syntax(call(&mut Context::new(), "parse", &[JSValue::from(r#"{"a":1,}"#)])));
    }

    #[test]
    fn parse_err_trailing_comma_array() {
        assert!(is_syntax(call(&mut Context::new(), "parse", &[JSValue::from("[1,2,]")])));
    }

    #[test]
    fn parse_err_leading_zero() {
        assert!(is_syntax(call(&mut Context::new(), "parse", &[JSValue::from("01")])));
    }

    #[test]
    fn parse_err_plus_prefixed_number() {
        assert!(is_syntax(call(&mut Context::new(), "parse", &[JSValue::from("+1")])));
    }

    #[test]
    fn parse_err_bare_minus() {
        assert!(is_syntax(call(&mut Context::new(), "parse", &[JSValue::from("-")])));
    }

    #[test]
    fn parse_err_dangling_fraction_and_exponent() {
        let mut cx = Context::new();
        assert!(is_syntax(call(&mut cx, "parse", &[JSValue::from("1.")])));
        assert!(is_syntax(call(&mut cx, "parse", &[JSValue::from("1e")])));
        assert!(is_syntax(call(&mut cx, "parse", &[JSValue::from("1e+")])));
    }

    #[test]
    fn parse_err_unterminated_string() {
        assert!(is_syntax(call(&mut Context::new(), "parse", &[JSValue::from("\"abc")])));
    }

    #[test]
    fn parse_err_control_char_in_string() {
        assert!(is_syntax(call(&mut Context::new(), "parse", &[JSValue::from("\"a\u{0001}b\"")])));
    }

    #[test]
    fn parse_err_bad_escape() {
        let mut cx = Context::new();
        assert!(is_syntax(call(&mut cx, "parse", &[JSValue::from(r#""\q""#)])));
        assert!(is_syntax(call(&mut cx, "parse", &[JSValue::from(r#""\uZZZZ""#)])));
        assert!(is_syntax(call(&mut cx, "parse", &[JSValue::from(r#""unterminated\"#)])));
    }

    #[test]
    fn parse_err_truncated_literals() {
        let mut cx = Context::new();
        assert!(is_syntax(call(&mut cx, "parse", &[JSValue::from("tru")])));
        assert!(is_syntax(call(&mut cx, "parse", &[JSValue::from("nul")])));
        assert!(is_syntax(call(&mut cx, "parse", &[JSValue::from("falsx")])));
    }

    #[test]
    fn parse_err_trailing_content() {
        let mut cx = Context::new();
        assert!(is_syntax(call(&mut cx, "parse", &[JSValue::from("{} x")])));
        assert!(is_syntax(call(&mut cx, "parse", &[JSValue::from("[1] [2]")])));
    }

    #[test]
    fn parse_err_single_quotes_and_comments() {
        let mut cx = Context::new();
        assert!(is_syntax(call(&mut cx, "parse", &[JSValue::from("'a'")])));
        assert!(is_syntax(call(&mut cx, "parse", &[JSValue::from("/* c */ {}")])));
        assert!(is_syntax(call(&mut cx, "parse", &[JSValue::from("{a:1}")])));
    }

    #[test]
    fn parse_err_message_carries_offset() {
        let mut cx = Context::new();
        match call(&mut cx, "parse", &[JSValue::from("123\n45x")]) {
            Err(JsError::Syntax(m, _)) => {
                assert!(m.contains("in JSON at position"), "{m}");
                assert!(m.contains("line 2"), "{m}");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn parse_non_string_arg_is_coerced() {
        let mut cx = Context::new();
        assert_eq!(num_of(call(&mut cx, "parse", &[JSValue::number(12.0)]).unwrap()), 12.0);
    }

    // ——— parse: reviver ———

    #[test]
    fn reviver_rewrites_values() {
        let mut cx = Context::new();
        fn rev(_cx: &mut Context, _t: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
            match args.get(1) {
                Some(JSValue::Number(n)) => Ok(JSValue::number(n * 2.0)),
                other => Ok(other.cloned().unwrap_or(JSValue::Undefined)),
            }
        }
        let r = cx.new_native_fn("rev", 2, rev, JSValue::Undefined);
        let v = call(&mut cx, "parse", &[JSValue::from(r#"{"a":1,"b":[2,3]}"#), r]).unwrap();
        assert_eq!(num_of(cx.get(v.clone(), JSValue::from("a")).unwrap()), 2.0);
        let arr = cx.get(v.clone(), JSValue::from("b")).unwrap();
        // bottom-up revival: [2,3] becomes [4,6] — every element doubled
        // exactly once (V8: JSON.parse(s, n=>n*2).b === [4,6])
        assert_eq!(num_of(cx.array_elems(arr.as_object().unwrap())[1].clone()), 6.0);
    }

    #[test]
    fn reviver_undefined_deletes_property() {
        let mut cx = Context::new();
        fn rev(_cx: &mut Context, _t: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
            if matches!(args.first(), Some(JSValue::Str(s)) if s.as_ref() == "b") {
                return Ok(JSValue::Undefined);
            }
            Ok(args.get(1).cloned().unwrap_or(JSValue::Undefined))
        }
        let r = cx.new_native_fn("rev", 2, rev, JSValue::Undefined);
        let v = call(&mut cx, "parse", &[JSValue::from(r#"{"a":1,"b":2,"c":3}"#), r]).unwrap();
        assert_eq!(keys(&mut cx, v.as_object().unwrap()), ["a", "c"]);
    }

    #[test]
    fn reviver_runs_bottom_up() {
        let mut cx = Context::new();
        // the inner array is revived before the outer object sees it
        fn rev(_cx: &mut Context, _t: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
            if let Some(JSValue::Object(o)) = args.get(1) {
                if _cx.array_len(*o) == 2 {
                    return Ok(JSValue::from("paired"));
                }
            }
            Ok(args.get(1).cloned().unwrap_or(JSValue::Undefined))
        }
        let r = cx.new_native_fn("rev", 2, rev, JSValue::Undefined);
        let v = call(&mut cx, "parse", &[JSValue::from(r#"{"a":[1,2],"b":7}"#), r]).unwrap();
        assert_eq!(str_of(cx.get(v.clone(), JSValue::from("a")).unwrap()), "paired");
    }

    // ——— stringify: primitives ———

    #[test]
    fn stringify_primitives() {
        let mut cx = Context::new();
        assert_eq!(stringify(&mut cx, JSValue::number(1.0)).unwrap(), "1");
        assert_eq!(stringify(&mut cx, JSValue::number(1.5)).unwrap(), "1.5");
        assert_eq!(stringify(&mut cx, JSValue::TRUE).unwrap(), "true");
        assert_eq!(stringify(&mut cx, JSValue::FALSE).unwrap(), "false");
        assert_eq!(stringify(&mut cx, JSValue::NULL).unwrap(), "null");
        assert_eq!(stringify(&mut cx, JSValue::from("hi")).unwrap(), "\"hi\"");
    }

    #[test]
    fn stringify_minus_zero_and_nonfinite() {
        let mut cx = Context::new();
        assert_eq!(stringify(&mut cx, JSValue::number(-0.0)).unwrap(), "0");
        assert_eq!(stringify(&mut cx, JSValue::number(f64::NAN)).unwrap(), "null");
        assert_eq!(stringify(&mut cx, JSValue::number(f64::INFINITY)).unwrap(), "null");
        assert_eq!(stringify(&mut cx, JSValue::number(f64::NEG_INFINITY)).unwrap(), "null");
    }

    #[test]
    fn stringify_top_level_undefined_symbol_function() {
        let mut cx = Context::new();
        assert_eq!(stringify(&mut cx, JSValue::Undefined), None);
        let s = cx.new_symbol(Some("x"));
        assert_eq!(stringify(&mut cx, s), None);
        fn noop(_cx: &mut Context, _t: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
            Ok(JSValue::Undefined)
        }
        let f = cx.new_native_fn("f", 0, noop, JSValue::Undefined);
        assert_eq!(stringify(&mut cx, f), None);
    }

    // ——— stringify: elision ———

    #[test]
    fn stringify_skips_undefined_and_function_in_object() {
        let mut cx = Context::new();
        let o = cx.new_plain().as_object().unwrap();
        add(&mut cx, o, "a", JSValue::number(1.0));
        add(&mut cx, o, "b", JSValue::Undefined);
        fn noop(_cx: &mut Context, _t: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
            Ok(JSValue::Undefined)
        }
        let f = cx.new_native_fn("f", 0, noop, JSValue::Undefined);
        add(&mut cx, o, "fn", f);
        add(&mut cx, o, "c", JSValue::number(2.0));
        assert_eq!(stringify(&mut cx, JSValue::Object(o)).unwrap(), r#"{"a":1,"c":2}"#);
    }

    #[test]
    fn stringify_skips_symbol_keys_and_symbol_values() {
        let mut cx = Context::new();
        let o = cx.new_plain().as_object().unwrap();
        add(&mut cx, o, "a", JSValue::number(1.0));
        let sym = cx.new_symbol(Some("z"));
        let sp = PropKey::Symbol(sym.as_symbol().unwrap());
        cx.define_value(o, sp, JSValue::TRUE, PropFlags::DEFAULT);
        assert_eq!(stringify(&mut cx, JSValue::Object(o)).unwrap(), r#"{"a":1}"#);
        // a symbol *value* under a string key is elided too
        let o2 = cx.new_plain().as_object().unwrap();
        add(&mut cx, o2, "s", sym);
        assert_eq!(stringify(&mut cx, JSValue::Object(o2)).unwrap(), "{}");
    }

    #[test]
    fn stringify_null_in_array_for_elided_values() {
        let mut cx = Context::new();
        fn noop(_cx: &mut Context, _t: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
            Ok(JSValue::Undefined)
        }
        let f = cx.new_native_fn("f", 0, noop, JSValue::Undefined);
        let sym = cx.new_symbol(Some("s"));
        let a = cx.new_array_of(vec![JSValue::number(1.0), JSValue::Undefined, f, sym, JSValue::number(2.0)]);
        assert_eq!(stringify(&mut cx, a).unwrap(), "[1,null,null,null,2]");
    }

    #[test]
    fn stringify_skips_non_enumerable() {
        let mut cx = Context::new();
        let o = cx.new_plain().as_object().unwrap();
        add(&mut cx, o, "shown", JSValue::number(1.0));
        let hid = PropKey::Atom(cx.intern("hidden"));
        cx.define_value(o, hid, JSValue::number(2.0), PropFlags { writable: true, enumerable: false, configurable: true });
        assert_eq!(stringify(&mut cx, JSValue::Object(o)).unwrap(), r#"{"shown":1}"#);
    }

    // ——— stringify: toJSON ———

    #[test]
    fn stringify_to_json_hook() {
        let mut cx = Context::new();
        fn hook(_cx: &mut Context, _t: JSValue, _a: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
            Ok(JSValue::from("hooked"))
        }
        let o = cx.new_plain().as_object().unwrap();
        let tj = cx.new_native_fn("toJSON", 1, hook, JSValue::Undefined);
        add(&mut cx, o, "toJSON", tj);
        add(&mut cx, o, "x", JSValue::number(9.0));
        assert_eq!(stringify(&mut cx, JSValue::Object(o)).unwrap(), "\"hooked\"");
    }

    #[test]
    fn stringify_to_json_receives_key() {
        let mut cx = Context::new();
        fn echo(_cx: &mut Context, _t: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
            Ok(args.first().cloned().unwrap_or(JSValue::Undefined))
        }
        let inner = cx.new_plain().as_object().unwrap();
        let tj = cx.new_native_fn("toJSON", 1, echo, JSValue::Undefined);
        add(&mut cx, inner, "toJSON", tj);
        let outer = cx.new_plain().as_object().unwrap();
        add(&mut cx, outer, "k", JSValue::Object(inner));
        assert_eq!(stringify(&mut cx, JSValue::Object(outer)).unwrap(), "{\"k\":\"k\"}");
    }

    // ——— stringify: cycles ———

    #[test]
    fn stringify_cycle_typeerror() {
        let mut cx = Context::new();
        let o = cx.new_plain().as_object().unwrap();
        add(&mut cx, o, "self", JSValue::Object(o));
        match call(&mut cx, "stringify", &[JSValue::Object(o)]) {
            Err(JsError::Throw(t)) => {
                let msg = cx.to_string(t.0).unwrap();
                assert!(msg.contains("circular"), "{msg}");
            }
            Err(JsError::Type(m)) => assert!(m.contains("circular"), "{m}"),
            other => panic!("expected TypeError, got {other:?}"),
        }
    }

    #[test]
    fn stringify_cycle_through_array() {
        let mut cx = Context::new();
        let a = cx.new_array_of(vec![]);
        let arr = cx.new_array_of(vec![a.clone()]);
        cx.set(a.clone(), JSValue::from("0"), arr, false).unwrap();
        assert!(matches!(
            call(&mut cx, "stringify", &[a]),
            Err(JsError::Throw(_)) | Err(JsError::Type(_))
        ));
    }

    #[test]
    fn stringify_shared_subtree_is_not_a_cycle() {
        let mut cx = Context::new();
        let shared = cx.new_plain().as_object().unwrap();
        add(&mut cx, shared, "v", JSValue::number(1.0));
        let o = cx.new_plain().as_object().unwrap();
        add(&mut cx, o, "a", JSValue::Object(shared));
        add(&mut cx, o, "b", JSValue::Object(shared));
        assert_eq!(stringify(&mut cx, JSValue::Object(o)).unwrap(), r#"{"a":{"v":1},"b":{"v":1}}"#);
    }

    // ——— stringify: space / indent ———

    fn sp(cx: &mut Context, v: JSValue, space: JSValue) -> String {
        str_of(call(cx, "stringify", &[v, JSValue::Undefined, space]).unwrap())
    }

    #[test]
    fn stringify_indent_two() {
        let mut cx = Context::new();
        let o = parse(&mut cx, r#"{"a":1,"b":{"c":2}}"#);
        assert_eq!(sp(&mut cx, o, JSValue::number(2.0)), "{\n  \"a\": 1,\n  \"b\": {\n    \"c\": 2\n  }\n}");
    }

    #[test]
    fn stringify_indent_one_corpus_case() {
        // upstream quickjs test_builtin.js test_json
        let mut cx = Context::new();
        let v = parse(&mut cx, "[[{\"x\":1,\"y\":{},\"z\":[]},2,3]]");
        assert_eq!(
            sp(&mut cx, v, JSValue::number(1.0)),
            "[\n [\n  {\n   \"x\": 1,\n   \"y\": {},\n   \"z\": []\n  },\n  2,\n  3\n ]\n]"
        );
    }

    #[test]
    fn stringify_indent_string_gap() {
        let mut cx = Context::new();
        let o = parse(&mut cx, r#"{"x":1}"#);
        assert_eq!(sp(&mut cx, o, JSValue::from("\t")), "{\n\t\"x\": 1\n}");
    }

    #[test]
    fn stringify_space_clamped_to_ten() {
        let mut cx = Context::new();
        let o = parse(&mut cx, r#"{"x":1}"#);
        assert_eq!(sp(&mut cx, o.clone(), JSValue::number(100.0)), format!("{{\n{}\"x\": 1\n}}", " ".repeat(10)));
        let gap = "x".repeat(50);
        assert_eq!(sp(&mut cx, o.clone(), JSValue::from(std::rc::Rc::from(gap.as_str()))), format!("{{\n{}\"x\": 1\n}}", "x".repeat(10)));
    }

    #[test]
    fn stringify_space_zero_and_negative_and_nan() {
        let mut cx = Context::new();
        let o = parse(&mut cx, r#"{"x":1}"#);
        assert_eq!(sp(&mut cx, o.clone(), JSValue::number(0.0)), "{\"x\":1}");
        assert_eq!(sp(&mut cx, o.clone(), JSValue::number(-5.0)), "{\"x\":1}");
        assert_eq!(sp(&mut cx, o.clone(), JSValue::NAN), "{\"x\":1}");
        assert_eq!(sp(&mut cx, o, JSValue::from("")), "{\"x\":1}");
    }

    #[test]
    fn stringify_space_fractional_truncates() {
        let mut cx = Context::new();
        let o = parse(&mut cx, r#"{"x":1}"#);
        assert_eq!(sp(&mut cx, o, JSValue::number(2.9)), "{\n  \"x\": 1\n}");
    }

    #[test]
    fn stringify_empty_containers_stay_compact() {
        let mut cx = Context::new();
        let o = parse(&mut cx, "{\"a\":{},\"b\":[]}");
        assert_eq!(sp(&mut cx, o, JSValue::number(2.0)), "{\n  \"a\": {},\n  \"b\": []\n}");
    }

    #[test]
    fn stringify_nested_array_indent() {
        let mut cx = Context::new();
        let v = parse(&mut cx, r#"[{"a":1}]"#);
        assert_eq!(sp(&mut cx, v, JSValue::number(1.0)), "[\n {\n  \"a\": 1\n }\n]");
    }

    // ——— stringify: replacer ———

    #[test]
    fn replacer_function_filters_and_rewrites() {
        let mut cx = Context::new();
        fn rep(_cx: &mut Context, _t: JSValue, args: &[JSValue], _f: JSObject) -> JsResult<JSValue> {
            // drop "b", double every number
            if matches!(args.first(), Some(JSValue::Str(s)) if s.as_ref() == "b") {
                return Ok(JSValue::Undefined);
            }
            match args.get(1) {
                Some(JSValue::Number(n)) => Ok(JSValue::number(n * 2.0)),
                other => Ok(other.cloned().unwrap_or(JSValue::Undefined)),
            }
        }
        let r = cx.new_native_fn("rep", 2, rep, JSValue::Undefined);
        let o = parse(&mut cx, r#"{"a":1,"b":2,"c":3}"#);
        let out = call(&mut cx, "stringify", &[o, r, JSValue::Undefined]).unwrap();
        assert_eq!(str_of(out), r#"{"a":2,"c":6}"#);
    }

    #[test]
    fn replacer_array_selects_and_orders_keys() {
        let mut cx = Context::new();
        let arr = cx.new_array_of(vec![JSValue::from("c"), JSValue::from("a")]);
        let o = parse(&mut cx, r#"{"a":1,"b":2,"c":3}"#);
        let out = call(&mut cx, "stringify", &[o, arr, JSValue::Undefined]).unwrap();
        assert_eq!(str_of(out), r#"{"c":3,"a":1}"#);
    }

    #[test]
    fn replacer_array_dedups_and_coerces() {
        let mut cx = Context::new();
        let arr = cx.new_array_of(vec![JSValue::from("a"), JSValue::from("a"), JSValue::number(0.0)]);
        let o = cx.new_plain().as_object().unwrap();
        add(&mut cx, o, "a", JSValue::number(1.0));
        add(&mut cx, o, "0", JSValue::from("zero"));
        add(&mut cx, o, "skip", JSValue::number(9.0));
        let out = call(&mut cx, "stringify", &[JSValue::Object(o), arr, JSValue::Undefined]).unwrap();
        assert_eq!(str_of(out), r#"{"a":1,"0":"zero"}"#);
    }

    #[test]
    fn replacer_array_applies_nested() {
        // PropertyList is reused at every depth (25.5.2.3.5 k / SerializeJSONObject):
        // keys not in the list never appear, at ANY level. "n" isn't in
        // ["a","c"], so the nested object must not be emitted at all; V8
        // agrees: JSON.stringify(v, ["a","c"]) === '{"a":1}'.
        let mut cx = Context::new();
        let arr = cx.new_array_of(vec![JSValue::from("a"), JSValue::from("c")]);
        let v = parse(&mut cx, r#"{"a":1,"b":2,"n":{"a":3,"b":4}}"#);
        let out = call(&mut cx, "stringify", &[v.clone(), arr, JSValue::Undefined]).unwrap();
        assert_eq!(str_of(out), r#"{"a":1}"#);
        // with "n" listed, the nested object serializes its own listed keys
        let arr2 = cx.new_array_of(vec![JSValue::from("a"), JSValue::from("n")]);
        let out2 = call(&mut cx, "stringify", &[v, arr2, JSValue::Undefined]).unwrap();
        assert_eq!(str_of(out2), r#"{"a":1,"n":{"a":3}}"#);
    }

    // ——— stringify: escaping ———

    #[test]
    fn stringify_escapes_quote_and_backslash() {
        let mut cx = Context::new();
        assert_eq!(stringify(&mut cx, JSValue::from("a\"b\\c")).unwrap(), "\"a\\\"b\\\\c\"");
    }

    #[test]
    fn stringify_escapes_control_chars() {
        let mut cx = Context::new();
        assert_eq!(stringify(&mut cx, JSValue::from("a\tb\u{0000}c")).unwrap(), "\"a\\tb\\u0000c\"");
        assert_eq!(stringify(&mut cx, JSValue::from("\u{001f}")).unwrap(), "\"\\u001f\"");
    }

    #[test]
    fn stringify_leaves_line_separators_raw() {
        let mut cx = Context::new();
        assert_eq!(stringify(&mut cx, JSValue::from("a\u{2028}b\u{2029}c")).unwrap(), "\"a\u{2028}b\u{2029}c\"");
    }

    #[test]
    fn stringify_escapes_key_strings() {
        let mut cx = Context::new();
        let o = cx.new_plain().as_object().unwrap();
        add(&mut cx, o, "a\nb", JSValue::number(1.0));
        assert_eq!(stringify(&mut cx, JSValue::Object(o)).unwrap(), "{\"a\\nb\":1}");
    }

    #[test]
    fn stringify_utf8_passthrough() {
        let mut cx = Context::new();
        assert_eq!(stringify(&mut cx, JSValue::from("héllo ✓")).unwrap(), "\"héllo ✓\"");
    }

    // ——— stringify: wrappers + plumbing ———

    #[test]
    fn stringify_primitive_wrapper_unwraps() {
        let mut cx = Context::new();
        let n = cx.heap.alloc(ObjectData::Wrapper {
            shape: Shape::new(ObjKind::Number, crate::value::Atom::from("Number")),
            proto: Some(cx.realm().number_proto),
            props: PropMap::new(),
            prim: JSValue::number(7.5),
        });
        assert_eq!(stringify(&mut cx, JSValue::Object(n)).unwrap(), "7.5");
    }

    #[test]
    fn stringify_number_object_via_valueof() {
        let mut cx = Context::new();
        let s = cx.heap.alloc(ObjectData::Wrapper {
            shape: Shape::new(ObjKind::String, crate::value::Atom::from("String")),
            proto: Some(cx.realm().string_proto),
            props: PropMap::new(),
            prim: JSValue::from("wrapped"),
        });
        assert_eq!(stringify(&mut cx, JSValue::Object(s)).unwrap(), "\"wrapped\"");
    }

    #[test]
    fn json_namespace_shape() {
        let mut cx = Context::new();
        let json = cx.get(cx.global_value(), JSValue::from("JSON")).unwrap();
        let tag = cx.get(json.clone(), cx.realm().wks.to_string_tag.clone()).unwrap();
        assert_eq!(str_of(tag), "JSON");
        // parse/stringify are callable functions with spec lengths
        let p = cx.get(json.clone(), JSValue::from("parse")).unwrap();
        let sf = cx.get(json.clone(), JSValue::from("stringify")).unwrap();
        assert_eq!(num_of(cx.get(p.clone(), JSValue::from("length")).unwrap()), 2.0);
        assert_eq!(num_of(cx.get(sf.clone(), JSValue::from("length")).unwrap()), 3.0);
        assert_eq!(num_of(cx.call(p, json.clone(), &[JSValue::from("1")]).unwrap()), 1.0);
        assert_eq!(str_of(cx.call(sf, json, &[JSValue::number(2.0)]).unwrap()), "2");
    }
}
