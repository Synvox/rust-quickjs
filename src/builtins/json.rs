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
use crate::value::JSValue;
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
        self.skip_ws();
        match self.peek() {
            None => Err(self.err_here("Unexpected end of JSON input")),
            Some('{') => self.parse_object(cx),
            Some('[') => self.parse_array(cx),
            Some('"') => Ok(JSValue::Str(self.parse_string()?)),
            Some('t') => {
                self.expect_word("true")?;
                Ok(JSValue::TRUE)
            }
            Some('f') => {
                self.expect_word("false")?;
                Ok(JSValue::FALSE)
            }
            Some('n') => {
                self.expect_word("null")?;
                Ok(JSValue::NULL)
            }
            Some(c) if c == '-' || c.is_ascii_digit() => Ok(JSValue::Number(self.parse_number()?)),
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

    fn parse_object(&mut self, cx: &mut Context) -> JsResult<JSValue> {
        self.pos += 1; // '{'
        let o = cx.new_plain().as_object().unwrap();
        self.skip_ws();
        if self.peek() == Some('}') {
            self.pos += 1;
            return Ok(JSValue::Object(o));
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
            let v = self.parse_value(cx)?;
            // duplicate key: same slot, so the last value wins at the first
            // insertion position (PropMap::set overwrites in place).
            let k = PropKey::from_atom(cx.intern_rc(key));
            cx.define_value(o, k, v, PropFlags::DEFAULT);
            self.skip_ws();
            match self.peek() {
                Some(',') => self.pos += 1,
                Some('}') => {
                    self.pos += 1;
                    return Ok(JSValue::Object(o));
                }
                None => return Err(self.err_here("Unexpected end of JSON input")),
                Some(_) => return Err(self.err_here("Expected ',' or '}' after property value")),
            }
        }
    }

    fn parse_array(&mut self, cx: &mut Context) -> JsResult<JSValue> {
        self.pos += 1; // '['
        let mut elems: Vec<JSValue> = Vec::new();
        self.skip_ws();
        if self.peek() == Some(']') {
            self.pos += 1;
            return Ok(cx.new_array_of(elems));
        }
        loop {
            elems.push(self.parse_value(cx)?);
            self.skip_ws();
            match self.peek() {
                Some(',') => self.pos += 1,
                Some(']') => {
                    self.pos += 1;
                    return Ok(cx.new_array_of(elems));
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
    let mut p = JP { s: &chars, pos: 0 };
    let val = p.parse_value(cx)?;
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
            cx.define_value(wrapper.as_object().unwrap(), k, val, PropFlags::DEFAULT);
            return internalize(cx, JSValue::Object(rvo), wrapper, "");
        }
    }
    Ok(val)
}

/// InternalizeJSONProperty: children first, then `reviver(key, value)`.
/// `undefined` removes the property; dense arrays get an undefined hole
/// instead (the spine's array payload cannot punch a real hole).
fn internalize(cx: &mut Context, reviver: JSValue, holder: JSValue, key: &str) -> JsResult<JSValue> {
    let v = cx.get(holder.clone(), JSValue::from(key))?;
    if let Some(o) = v.as_object() {
        if matches!(cx.heap.get(o), Some(ObjectData::Array { .. })) {
            let len = cx.array_len(o);
            for i in 0..len {
                internalize(cx, reviver.clone(), v.clone(), &i.to_string())?;
            }
        } else {
            let keys: Vec<Rc<str>> = cx
                .own_keys(o)
                .into_iter()
                .filter_map(|k| match k {
                    JSValue::Str(s) => Some(s),
                    _ => None,
                })
                .collect();
            for ks in keys {
                internalize(cx, reviver.clone(), v.clone(), &ks)?;
            }
        }
    }
    let nv = cx.call(reviver.clone(), holder.clone(), &[JSValue::from(key), v.clone()])?;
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
                    JSValue::Str(s) => Some(s),
                    JSValue::Number(n) => Some(Rc::from(crate::number::to_js_string(n).as_str())),
                    JSValue::Object(oo) => match cx.heap.get(oo) {
                        Some(ObjectData::Wrapper { prim: JSValue::Str(s), .. }) => Some(s.clone()),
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
        Emit::Done => Ok(JSValue::Str(Rc::from(out.as_str()))),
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

    if matches!(cx.heap.get(o), Some(ObjectData::Array { .. })) {
        let len = cx.array_len(o);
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
            .own_keys(o)
            .into_iter()
            .filter_map(|k| match k {
                JSValue::Str(s) => Some(s),
                _ => None,
            })
            .collect(),
    };
    out.push('{');
    let mut has_content = false;
    for ks in keys {
        let child = cx.get(JSValue::Object(o), JSValue::Str(ks.clone()))?;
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
