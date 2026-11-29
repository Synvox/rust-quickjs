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

#[cfg(test)]
mod tests {
    use super::*;

    fn cx() -> Context {
        Context::new()
    }

    /// Call a JSON static: JSON.parse / JSON.stringify.
    fn call(cx: &mut Context, name: &str, args: &[JSValue]) -> JsResult<JSValue> {
        let json = cx.get(cx.global_value(), JSValue::from("JSON"))?;
        cx.call(json, json.clone(), args)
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

    fn stringify3(cx: &mut Context, v: JSValue, rep: JSValue, space: JSValue) -> JsResult<JSValue> {
        call(cx, "stringify", &[v, rep, space])
    }

    fn is_syntax(r: JsResult<JSValue>) -> bool {
        match r {
            Err(JsError::Syntax(_, _)) => true,
            Err(e) => panic!("expected SyntaxError, got {e:?}"),
            Ok(v) => panic!("expected throw, got {v:?}"),
        }
    }

    // ——— parse: values ———

    #[test]
    fn parse_number_int() {
        assert!(matches!(parse(&mut cx(), "42"), JSValue::Number(n) if n == 42.0));
    }

    #[test]
    fn parse_number_negative_and_zero() {
        assert!(matches!(parse(&mut cx(), "-0"), JSValue::Number(n) if n == 0.0 && n.is_sign_negative()));
        assert!(matches!(parse(&mut cx(), "0"), JSValue::Number(n) if n == 0.0));
    }

    #[test]
    fn parse_number_float() {
        assert!(matches!(parse(&mut cx(), "-3.25"), JSValue::Number(n) if n == -3.25));
    }

    #[test]
    fn parse_number_exponent() {
        assert!(matches!(parse(&mut cx(), "1.5e3"), JSValue::Number(n) if n == 1500.0));
        assert!(matches!(parse(&mut cx(), "2E-2"), JSValue::Number(n) if n == 0.02));
    }

    #[test]
    fn parse_bool_true_false_null() {
        assert!(matches!(parse(&mut cx(), "true"), JSValue::Bool(true)));
        assert!(matches!(parse(&mut cx(), "false"), JSValue::Bool(false)));
        assert!(matches!(parse(&mut cx(), "null"), JSValue::Null));
    }

    #[test]
    fn parse_plain_string() {
        match parse(&mut cx(), "\"hello\"") {
            JSValue::Str(s) => assert_eq!(&*s, "hello"),
            v => panic!("{v:?}"),
        }
    }

    #[test]
    fn parse_string_escapes() {
        match parse(&mut cx(), r#""\"\\\n\t\r\b\f\/""#) {
            JSValue::Str(s) => assert_eq!(&*s, "\"\\\n\t\r\u{0008}\u{000C}/"),
            v => panic!("{v:?}"),
        }
    }

    #[test]
    fn parse_string_unicode_escape() {
        match parse(&mut cx(), r#""A\u00e9\u2713""#) {
            JSValue::Str(s) => assert_eq!(&*s, "A\u{00e9}\u{2713}"),
            v => panic!("{v:?}"),
        }
    }

    #[test]
    fn parse_surrogate_pair() {
        // U+1F600 encoded as a surrogate escape pair
        match parse(&mut cx(), r#""\uD83D\uDE00""#) {
            JSValue::Str(s) => assert_eq!(s.chars().count(), 1),
            v => panic!("{v:?}"),
        }
    }

    #[test]
    fn parse_lone_surrogate_becomes_replacement() {
        match parse(&mut cx(), r#""\ud800""#) {
            JSValue::Str(s) => assert_eq!(&*s, "\u{FFFD}"),
            v => panic!("{v:?}"),
        }
    }

    #[test]
    fn parse_empty_object_and_array() {
        assert!(parse(&mut cx(), "{}").is_object());
        let a = parse(&mut cx(), "[]");
        assert_eq!(cx.array_len(a.as_object().unwrap()), 0);
    }

    #[test]
    fn parse_object_property_order_preserved() {
        let v = parse(&mut cx(), r#"{"b":1,"a":2,"c":3}"#);
        let o = v.as_object().unwrap();
        let keys: Vec<String> = cx.own_keys(o).iter().map(|k| k.as_str().unwrap().to_string()).collect();
        assert_eq!(keys, ["b", "a", "c"]);
    }

    #[test]
    fn parse_duplicate_keys_last_wins() {
        let v = parse(&mut cx(), r#"{"k":1,"k":2,"k":3}"#);
        let o = v.as_object().unwrap();
        assert!(matches!(cx.get(v.clone(), JSValue::from("k")).unwrap(), JSValue::Number(n) if n == 3.0));
        // single slot, first position
        assert_eq!(cx.own_keys(o).len(), 1);
    }

    #[test]
    fn parse_nested_roundtrip() {
        let src = r#"{"x":1,"y":true,"z":null,"a":[1,2,3],"s":"str"}"#;
        let v = parse(&mut cx(), src);
        assert_eq!(stringify(&mut cx(), v).unwrap(), src);
    }

    #[test]
    fn parse_whitespace_full_js_set() {
        // tab, LF, CR, VT, FF, NBSP, thin, ideographic all separate tokens
        let src = "\u{0009}{\u{000b}\"a\"\u{000c}:\u{feff}1\u{00a0}\u{2028}\u{3000}}\u{205f}";
        let v = parse(&mut cx(), src);
        assert!(matches!(cx.get(v, JSValue::from("a")).unwrap(), JSValue::Number(n) if n == 1.0));
    }

    #[test]
    fn parse_array_of_mixed() {
        let v = parse(&mut cx(), "[1,\"two\",true,null,{},[]]");
        let o = v.as_object().unwrap();
        assert_eq!(cx.array_len(o), 6);
        assert!(matches!(cx.array_elems(o)[4], JSValue::Object(_)));
    }

    #[test]
    fn parse_leading_ws_and_trailing_ws() {
        assert!(matches!(parse(&mut cx(), "   \n\t {\"a\":[ ]} \r\n "), JSValue::Object(_)));
    }

    #[test]
    fn parse_deep_nesting() {
        let n = 200;
        let src = format!("{}1{}", "[".repeat(n), "]".repeat(n));
        let v = parse(&mut cx(), &src);
        let mut cur = v;
        for _ in 0..n {
            cur = cx.get(cur, JSValue::from("0")).unwrap();
        }
        assert!(matches!(cur, JSValue::Number(1.0)));
    }

    // ——— parse: SyntaxError ———

    #[test]
    fn parse_err_empty() {
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from("")])));
    }

    #[test]
    fn parse_err_trailing_comma_object() {
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from(r#"{"a":1,}"#)])));
    }

    #[test]
    fn parse_err_trailing_comma_array() {
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from("[1,2,]")])));
    }

    #[test]
    fn parse_err_leading_zero() {
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from("01")])));
    }

    #[test]
    fn parse_err_plus_number() {
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from("+1")])));
    }

    #[test]
    fn parse_err_no_digit_after_minus() {
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from("-")])));
    }

    #[test]
    fn parse_err_unterminated_string() {
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from("\"abc")]));
    }

    #[test]
    fn parse_err_control_char_in_string() {
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from("\"a\u{0001}b\"")])));
    }

    #[test]
    fn parse_err_bad_escape() {
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from(r#""\q""#)])));
    }

    #[test]
    fn parse_err_bad_unicode_escape() {
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from(r#""\uZZZZ""#)])));
    }

    #[test]
    fn parse_err_unterminated_fraction() {
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from("1.")]));
    }

    #[test]
    fn parse_err_exponent_missing_digits() {
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from("1e+")]));
    }

    #[test]
    fn parse_err_bad_literal() {
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from("tru")]));
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from("nul")]));
    }

    #[test]
    fn parse_err_trailing_content() {
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from("{} x")])));
    }

    #[test]
    fn parse_err_message_has_offset() {
        match call(&mut cx(), "parse", &[JSValue::from("123\n45x")]) {
            Err(JsError::Syntax(m, _)) => {
                assert!(m.contains("in JSON at position"), "{m}");
                assert!(m.contains("line 2"), "{m}");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn parse_err_single_quotes_rejected() {
        assert!(is_syntax(call(&mut cx(), "parse", &[JSValue::from("'a'")])));
    }

    // ——— parse: reviver ———

    #[test]
    fn parse_reviver_doubles_scalars() {
        let rev = cx.new_native_fn(
            "rev",
            2,
            |_cx, _this, args, _f| match args.get(1) {
                Some(JSValue::Number(n)) => Ok(JSValue::number(n * 2.0)),
                other => Ok(other.cloned().unwrap_or(JSValue::Undefined)),
            },
            JSValue::Undefined,
        );
        let v = call(&mut cx(), "parse", &[JSValue::from(r#"{"a":1,"b":2}"#), rev]).unwrap();
        assert!(matches!(cx.get(v.clone(), JSValue::from("a")).unwrap(), JSValue::Number(n) if n == 2.0));
        assert!(matches!(cx.get(v, JSValue::from("b")).unwrap(), JSValue::Number(n) if n == 4.0));
    }

    #[test]
    fn parse_reviver_undefined_deletes() {
        let rev = cx.new_native_fn(
            "rev",
            2,
            |_cx, _this, args, _f| {
                // drop key "b"
                if matches!(args.first(), Some(JSValue::Str(s)) if s.as_ref() == "b") {
                    return Ok(JSValue::Undefined);
                }
                Ok(args.get(1).cloned().unwrap_or(JSValue::Undefined))
            },
            JSValue::Undefined,
        );
        let v = call(&mut cx(), "parse", &[JSValue::from(r#"{"a":1,"b":2,"c":3}"#), rev]).unwrap();
        let o = v.as_object().unwrap();
        let keys: Vec<String> = cx.own_keys(o).iter().map(|k| k.as_str().unwrap().to_string()).collect();
        assert_eq!(keys, ["a", "c"]);
    }

    // ——— stringify ———

    #[test]
    fn stringify_primitives() {
        assert_eq!(stringify(&mut cx(), JSValue::number(1)), Some("1".into()));
        assert_eq!(stringify(&mut cx(), JSValue::number(1.5)), Some("1.5".into()));
        assert_eq!(stringify(&mut cx(), JSValue::TRUE), Some("true".into()));
        assert_eq!(stringify(&mut cx(), JSValue::FALSE), Some("false".into()));
        assert_eq!(stringify(&mut cx(), JSValue::NULL), Some("null".into()));
    }

    #[test]
    fn stringify_number_minus_zero_is_zero() {
        assert_eq!(stringify(&mut cx(), JSValue::number(-0.0)), Some("0".into()));
    }

    #[test]
    fn stringify_nonfinite_numbers_become_null() {
        assert_eq!(stringify(&mut cx(), JSValue::number(f64::NAN)), Some("null".into()));
        assert_eq!(stringify(&mut cx(), JSValue::number(f64::INFINITY)), Some("null".into()));
        assert_eq!(stringify(&mut cx(), JSValue::number(f64::NEG_INFINITY)), Some("null".into()));
    }

    #[test]
    fn stringify_top_level_undefined_is_undefined() {
        assert_eq!(stringify(&mut cx(), JSValue::Undefined), None);
    }

    #[test]
    fn stringify_top_level_symbol_is_undefined() {
        let mut cx = cx();
        let s = cx.new_symbol(Some("x"));
        assert_eq!(stringify(&mut cx, s), None);
    }

    #[test]
    fn stringify_top_level_function_is_undefined() {
        let mut cx = cx();
        let f = cx.new_native_fn("f", 0, |_cx, _t, _a, _fl| Ok(JSValue::Undefined), JSValue::Undefined);
        assert_eq!(stringify(&mut cx, f), None);
    }

    #[test]
    fn stringify_skips_undefined_in_object() {
        let mut cx = cx();
        let o = cx.new_plain().as_object().unwrap();
        cx.define_value(o, PropKey::Atom(cx.intern("a")), JSValue::number(1), PropFlags::DEFAULT);
        cx.define_value(o, PropKey::Atom(cx.intern("b")), JSValue::Undefined, PropFlags::DEFAULT);
        assert_eq!(stringify(&mut cx, JSValue::Object(o)), Some(r#"{"a":1}"#.into()));
    }

    #[test]
    fn stringify_skips_function_in_object() {
        let mut cx = cx();
        let o = cx.new_plain().as_object().unwrap();
        let f = cx.new_native_fn("f", 0, |_cx, _t, _a, _fl| Ok(JSValue::Undefined), JSValue::Undefined);
        cx.define_value(o, PropKey::Atom(cx.intern("g")), JSValue::number(2), PropFlags::DEFAULT);
        cx.define_value(o, PropKey::Atom(cx.intern("fn")), f, PropFlags::DEFAULT);
        assert_eq!(stringify(&mut cx, JSValue::Object(o)), Some(r#"{"g":2}"#.into()));
    }

    #[test]
    fn stringify_skips_symbol_in_object() {
        let mut cx = cx();
        let o = cx.new_plain().as_object().unwrap();
        let s = cx.new_symbol(Some("z"));
        cx.define_value(o, PropKey::Atom(cx.intern("a")), JSValue::number(1), PropFlags::DEFAULT);
        cx.define_value(o, PropKey::Symbol(s.as_symbol().unwrap()), JSValue::TRUE, PropFlags::DEFAULT);
        assert_eq!(stringify(&mut cx, JSValue::Object(o)), Some(r#"{"a":1}"#.into()));
    }

    #[test]
    fn stringify_null_in_array_for_elided() {
        let mut cx = cx();
        let f = cx.new_native_fn("f", 0, |_cx, _t, _a, _fl| Ok(JSValue::Undefined), JSValue::Undefined);
        let a = cx.new_array_of(vec![JSValue::number(1), JSValue::Undefined, f, cx.new_symbol(Some("s")), JSValue::number(2)]);
        assert_eq!(stringify(&mut cx, a), Some("[1,null,null,null,2]".into()));
    }

    #[test]
    fn stringify_toJSON_hook_called() {
        let mut cx = cx();
        let o = cx.new_plain().as_object().unwrap();
        let tj = cx.new_native_fn(
            "toJSON",
            1,
            |_cx, _t, _a, _f| Ok(JSValue::from("hooked")),
            JSValue::Undefined,
        );
        cx.define_value(o, PropKey::Atom(cx.intern("toJSON")), tj, PropFlags::DEFAULT);
        cx.define_value(o, PropKey::Atom(cx.intern("x")), JSValue::number(9), PropFlags::DEFAULT);
        assert_eq!(stringify(&mut cx, JSValue::Object(o)), Some("\"hooked\"".into()));
    }

    #[test]
    fn stringify_toJSON_receives_key() {
        let mut cx = cx();
        let inner = cx.new_plain().as_object().unwrap();
        // toJSON records the key it got via a closure-free data slot is not
        // possible; instead return the key string itself.
        let tj = cx.new_native_fn(
            "toJSON",
            1,
            |_cx, _t, args, _f| Ok(args.first().cloned().unwrap_or(JSValue::Undefined)),
            JSValue::Undefined,
        );
        cx.define_value(inner, PropKey::Atom(cx.intern("toJSON")), tj, PropFlags::DEFAULT);
        let outer = cx.new_plain().as_object().unwrap();
        cx.define_value(outer, PropKey::Atom(cx.intern("k")), JSValue::Object(inner), PropFlags::DEFAULT);
        assert_eq!(stringify(&mut cx, JSValue::Object(outer)), Some("{\"k\":\"k\"}".into()));
    }

    #[test]
    fn stringify_cycle_throws_typeerror() {
        let mut cx = cx();
        let o = cx.new_plain().as_object().unwrap();
        cx.define_value(o, PropKey::Atom(cx.intern("self")), JSValue::Object(o), PropFlags::DEFAULT);
        match call(&mut cx, "stringify", &[JSValue::Object(o)]) {
            Err(JsError::Throw(t)) => {
                let s = cx.to_string(t.0.clone()).unwrap();
                assert!(s.contains("circular"), "{s}");
            }
            Err(JsError::Type(m)) => assert!(m.contains("circular"), "{m}"),
            other => panic!("expected TypeError, got {other:?}"),
        }
    }

    #[test]
    fn stringify_cycle_in_array_throws() {
        let mut cx = cx();
        let a = cx.new_array_of(Vec::new());
        cx.set(a.clone(), JSValue::from("0"), a.clone(), false).unwrap();
        assert!(matches!(
            call(&mut cx, "stringify", &[a]),
            Err(JsError::Throw(_)) | Err(JsError::Type(_))
        ));
    }

    #[test]
    fn stringify_indent_two() {
        let mut cx = cx();
        let o = parse(&mut cx, r#"{"a":1,"b":{"c":2}}"#);
        let out = stringify3(&mut cx, o, JSValue::Undefined, JSValue::number(2)).unwrap();
        assert_eq!(out.as_str(), "{\n  \"a\": 1,\n  \"b\": {\n    \"c\": 2\n  }\n}");
    }

    #[test]
    fn stringify_indent_three_corpus() {
        // the upstream quickjs indentation case
        let mut cx = cx();
        let v = parse(&mut cx, "[[{\"x\":1,\"y\":{},\"z\":[]},2,3]]");
        let out = stringify3(&mut cx, v, JSValue::Undefined, JSValue::number(1)).unwrap();
        assert_eq!(
            out.as_str(),
            "[\n [\n  {\n   \"x\": 1,\n   \"y\": {},\n   \"z\": []\n  },\n  2,\n  3\n ]\n]"
        );
    }

    #[test]
    fn stringify_indent_string_gap() {
        let mut cx = cx();
        let o = parse(&mut cx, r#"{"x":1}"#);
        let out = stringify3(&mut cx, o, JSValue::Undefined, JSValue::from("\t")).unwrap();
        assert_eq!(out.as_str(), "{\n\t\"x\": 1\n}");
    }

    #[test]
    fn stringify_space_clamped_to_ten() {
        let mut cx = cx();
        let o = parse(&mut cx, r#"{"x":1}"#);
        let out = stringify3(&mut cx, o, JSValue::Undefined, JSValue::number(100)).unwrap();
        assert_eq!(out.as_str(), "{\n          \"x\": 1\n}");
    }

    #[test]
    fn stringify_space_string_clamped_to_ten() {
        let mut cx = cx();
        let o = parse(&mut cx, r#"{"x":1}"#);
        let out = stringify3(&mut cx, o, JSValue::Undefined, JSValue::from("....................")).unwrap();
        // gap is 10 dots
        assert_eq!(out.as_str(), "{\n" + &".".repeat(10) + "\"x\": 1\n}");
    }

    #[test]
    fn stringify_replacer_function_filters() {
        let mut cx = cx();
        // drop key "b"
        let rep = cx.new_native_fn(
            "rep",
            2,
            |_cx, _t, args, _f| {
                if matches!(args.first(), Some(JSValue::Str(s)) if s.as_ref() == "b") {
                    return Ok(JSValue::Undefined);
                }
                Ok(args.get(1).cloned().unwrap_or(JSValue::Undefined))
            },
            JSValue::Undefined,
        );
        let o = parse(&mut cx, r#"{"a":1,"b":2}"#);
        let out = stringify3(&mut cx, o, rep, JSValue::Undefined).unwrap();
        assert_eq!(out.as_str(), r#"{"a":1}"#);
    }

    #[test]
    fn stringify_replacer_array_filters_keys() {
        let mut cx = cx();
        let arr = cx.new_array_of(vec![JSValue::from("a"), JSValue::from("c")]);
        let o = parse(&mut cx, r#"{"a":1,"b":2,"c":3}"#);
        let out = stringify3(&mut cx, o, arr, JSValue::Undefined).unwrap();
        assert_eq!(out.as_str(), r#"{"a":1,"c":3}"#);
    }

    #[test]
    fn stringify_replacer_array_dedups() {
        let mut cx = cx();
        let arr = cx.new_array_of(vec![JSValue::from("a"), JSValue::from("a")]);
        let o = parse(&mut cx, r#"{"a":1}"#);
        let out = stringify3(&mut cx, o, arr, JSValue::Undefined).unwrap();
        assert_eq!(out.as_str(), r#"{"a":1}"#);
    }

    #[test]
    fn stringify_replacer_array_coerces_numbers() {
        let mut cx = cx();
        // replacer item 0 coerces to "0" which selects index/prop "0"
        let arr = cx.new_array_of(vec![JSValue::number(0)]);
        let o = cx.new_plain().as_object().unwrap();
        cx.define_value(o, PropKey::Atom(cx.intern("0")), JSValue::from("zero"), PropFlags::DEFAULT);
        cx.define_value(o, PropKey::Atom(cx.intern("x")), JSValue::from("skip"), PropFlags::DEFAULT);
        let out = stringify3(&mut cx, JSValue::Object(o), arr, JSValue::Undefined).unwrap();
        assert_eq!(out.as_str(), r#"{"0":"zero"}"#);
    }

    #[test]
    fn stringify_escapes_quotes_backslash() {
        let mut cx = cx();
        let out = stringify(&mut cx, JSValue::from("a\"b\\c"));
        assert_eq!(out.unwrap(), "\"a\\\"b\\\\c\"");
    }

    #[test]
    fn stringify_escapes_controls() {
        let mut cx = cx();
        let out = stringify(&mut cx, JSValue::from("a\tb\u{0000}c"));
        assert_eq!(out.unwrap(), "\"a\\tb\\u0000c\"");
    }

    #[test]
    fn stringify_does_not_escape_line_separators() {
        let mut cx = cx();
        let out = stringify(&mut cx, JSValue::from("a\u{2028}b\u{2029}c"));
        assert_eq!(out.unwrap(), "\"a\u{2028}b\u{2029}c\"");
    }

    #[test]
    fn stringify_escapes_key_strings() {
        let mut cx = cx();
        let o = cx.new_plain().as_object().unwrap();
        cx.define_value(o, PropKey::Atom(cx.intern("a\nb")), JSValue::number(1), PropFlags::DEFAULT);
        assert_eq!(stringify(&mut cx, JSValue::Object(o)), Some("{\"a\\nb\":1}".into()));
    }

    #[test]
    fn stringify_wrapper_primitives() {
        let mut cx = cx();
        let n = cx.heap.alloc(ObjectData::Wrapper {
            shape: Shape::new(ObjKind::Number, Atom::from("Number")),
            proto: Some(cx.realm().number_proto),
            props: PropMap::new(),
            prim: JSValue::number(7.5),
        });
        assert_eq!(stringify(&mut cx, JSValue::Object(n)), Some("7.5".into()));
    }

    #[test]
    fn stringify_array_of_objects_indent() {
        let mut cx = cx();
        let v = parse(&mut cx, r#"[{"a":1}]"#);
        let out = stringify3(&mut cx, v, JSValue::Undefined, JSValue::number(1)).unwrap();
        assert_eq!(out.as_str(), "[\n {\n  \"a\": 1\n }\n]");
    }

    #[test]
    fn stringify_empty_containers_indent() {
        let mut cx = cx();
        let o = parse(&mut cx, "{\"a\":{},\"b\":[]}");
        let out = stringify3(&mut cx, o, JSValue::Undefined, JSValue::number(2)).unwrap();
        assert_eq!(out.as_str(), "{\n  \"a\": {},\n  \"b\": []\n}");
    }

    #[test]
    fn json_namespace_has_toStringTag() {
        let cx = cx();
        let json = cx.get(cx.global_value(), JSValue::from("JSON")).unwrap();
        let tt = cx.get(json, cx.realm().wks.to_string_tag.clone()).unwrap();
        assert_eq!(tt.as_str().unwrap(), "JSON");
    }
}
